//! Spreadsheet bridge — cell-to-root mapping, formula tracking and pattern harvesting.
//!
//! Trimmed pure-logic port of cudaclaw's `src/spreadsheet_bridge.rs`. What
//! stays: the `CellRoot` map keyed by `(row, col)`, formula dependency
//! tracking, pattern classification/harvesting, fiber-efficiency assessment and
//! the ramification event producer. Cell values are kept in a `Machine` keyed by
//! `row * cols + col` (the same row-major index the CUDA CRDT kernels use).
//!
//! Contract note: this is metadata and dependency tracking only. It does not
//! evaluate formulas or recalculate dependents; cell edits are applied to the
//! bridge's private `Machine` through a `SetCellValue` command. Edits and
//! queries use bounds-checked cell addressing: coordinates outside
//! `row < rows && col < cols` are ignored / return `None` rather than aliasing
//! an in-grid cell.
//!
//! Dropped as CUDA/runtime-only (see `docs/PHASE1.md`): `serde` derives,
//! `CellAgentGrid`, `GeometricTwinMap`, `FiberRegistry`, `export_report` /
//! `BridgeReport`, the CLI helpers (`run_demo`, `show_status`,
//! `parse_spreadsheet_args`, `print_spreadsheet_help`) and `FormulaChange`
//! (declared but never constructed in cudaclaw).

use std::collections::{HashMap, HashSet, VecDeque};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::command::{Command, CommandType};
use crate::machine::Machine;

/// A single Root node mapped to a spreadsheet cell.
#[derive(Debug, Clone)]
pub struct CellRoot {
    pub row: u32,
    pub col: u32,
    pub root_id: String,
    pub current_fiber: String,
    pub detected_pattern: DataPattern,
    pub formula: String,
    pub dependency_count: u32,
    pub dependent_count: u32,
    pub access_count: u64,
    pub recent_access_times: Vec<u64>,
    pub is_hot: bool,
    pub ramification_active: bool,
    pub fiber_efficiency: f64,
    pub last_fiber_change_epoch: u64,
}

impl CellRoot {
    pub fn new(row: u32, col: u32) -> Self {
        CellRoot {
            row,
            col,
            root_id: format!("root_{row}_{col}"),
            current_fiber: "cell_update".into(),
            detected_pattern: DataPattern::Isolated,
            formula: String::new(),
            dependency_count: 0,
            dependent_count: 0,
            access_count: 0,
            recent_access_times: Vec::new(),
            is_hot: false,
            ramification_active: false,
            fiber_efficiency: 1.0,
            last_fiber_change_epoch: 0,
        }
    }

    /// Record an access event, updating hotness detection.
    pub fn record_access(&mut self) {
        self.access_count += 1;
        let now = now_epoch_ms();
        self.recent_access_times.push(now);

        // Keep a rolling window of 100 accesses.
        if self.recent_access_times.len() > 100 {
            self.recent_access_times.remove(0);
        }

        // Hot = more than 50 accesses in the last 1000ms.
        let cutoff = now.saturating_sub(1000);
        let recent_count = self
            .recent_access_times
            .iter()
            .filter(|&&t| t >= cutoff)
            .count();
        self.is_hot = recent_count > 50;
    }

    pub fn has_formula(&self) -> bool {
        !self.formula.is_empty()
    }
}

/// The detected data access pattern for a cell or region.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DataPattern {
    Isolated,
    Sequential,
    Columnar,
    Random,
    BlockUpdate,
    FormulaChain,
    MassiveRecalc,
}

impl DataPattern {
    /// Recommend the best Muscle Fiber type for this pattern.
    pub fn recommended_fiber(&self) -> &str {
        match self {
            DataPattern::Isolated => "cell_update",
            DataPattern::Sequential => "cell_update",
            DataPattern::Columnar => "batch_process",
            DataPattern::Random => "crdt_merge",
            DataPattern::BlockUpdate => "batch_process",
            DataPattern::FormulaChain => "formula_eval",
            DataPattern::MassiveRecalc => "formula_eval",
        }
    }

    /// Whether this pattern warrants a Ramification event.
    pub fn needs_ramification(&self) -> bool {
        matches!(self, DataPattern::MassiveRecalc | DataPattern::FormulaChain)
    }
}

/// An event emitted by the bridge to trigger system actions.
#[derive(Debug, Clone)]
pub enum RamificationEvent {
    FiberReassignment {
        row: u32,
        col: u32,
        old_fiber: String,
        new_fiber: String,
        reason: String,
    },
    SpawnRecalcThreads {
        root_row: u32,
        root_col: u32,
        chain_length: u32,
        recommended_threads: u32,
        recommended_block_size: u32,
    },
    FormulaHarvested {
        row: u32,
        col: u32,
        formula: String,
        detected_pattern: DataPattern,
        dependency_count: u32,
    },
    HotCellDetected {
        row: u32,
        col: u32,
        access_rate: f64,
    },
    CellCooledDown {
        row: u32,
        col: u32,
    },
    BulkRegionUpdate {
        start_row: u32,
        start_col: u32,
        end_row: u32,
        end_col: u32,
        cell_count: u32,
    },
}

/// Assessment of whether the current fiber is optimal.
#[derive(Debug, Clone)]
pub struct FiberAssessment {
    pub current_fiber: String,
    pub recommended_fiber: String,
    pub current_efficiency: f64,
    pub recommended_efficiency: f64,
    pub should_switch: bool,
    pub reason: String,
}

/// Configuration for the SpreadsheetBridge.
#[derive(Debug, Clone)]
pub struct BridgeConfig {
    pub ramification_threshold: u32,
    pub hot_cell_rate_threshold: f64,
    pub fiber_switch_threshold: f64,
    pub max_spawn_threads: u32,
    pub min_block_size: u32,
    pub fiber_cooldown_ms: u64,
    pub edit_batch_size: usize,
}

impl Default for BridgeConfig {
    fn default() -> Self {
        BridgeConfig {
            ramification_threshold: 16,
            hot_cell_rate_threshold: 50.0,
            fiber_switch_threshold: 0.2,
            max_spawn_threads: 1024,
            min_block_size: 32,
            fiber_cooldown_ms: 5000,
            edit_batch_size: 8,
        }
    }
}

/// Bridge statistics.
#[derive(Debug, Clone)]
pub struct BridgeStats {
    pub rows: u32,
    pub cols: u32,
    pub total_cells: u32,
    pub formula_cells: usize,
    pub hot_cells: usize,
    pub ramified_cells: usize,
    pub total_dependencies: usize,
    pub tick_count: u64,
    pub total_events: u64,
    pub fiber_distribution: HashMap<String, usize>,
    pub pattern_distribution: HashMap<String, usize>,
    pub uptime_ms: u64,
}

/// The main bridge between a spreadsheet grid and the engine's cell map.
pub struct SpreadsheetBridge {
    rows: u32,
    cols: u32,
    /// All cell roots, keyed by (row, col) as "row_col".
    roots: HashMap<String, CellRoot>,
    /// Dependency graph: cell -> list of cells it depends on.
    dependency_graph: HashMap<String, Vec<String>>,
    /// Reverse dependency graph: cell -> list of cells that depend on it.
    reverse_deps: HashMap<String, Vec<String>>,
    /// Formula tracker: cell -> current formula string.
    formulas: HashMap<String, String>,
    /// Recent cell edits in the current tick window.
    recent_edits: Vec<(u32, u32, f64)>,
    /// Cell values, keyed by row-major index `row * cols + col`.
    machine: Machine,
    config: BridgeConfig,
    tick_count: u64,
    total_events: u64,
    start_time: Instant,
    pending_events: Vec<RamificationEvent>,
}

impl SpreadsheetBridge {
    pub fn new(rows: u32, cols: u32) -> Self {
        Self::with_config(rows, cols, BridgeConfig::default())
    }

    pub fn with_config(rows: u32, cols: u32, config: BridgeConfig) -> Self {
        let mut roots = HashMap::new();
        for r in 0..rows {
            for c in 0..cols {
                roots.insert(cell_key(r, c), CellRoot::new(r, c));
            }
        }

        SpreadsheetBridge {
            rows,
            cols,
            roots,
            dependency_graph: HashMap::new(),
            reverse_deps: HashMap::new(),
            formulas: HashMap::new(),
            recent_edits: Vec::new(),
            machine: Machine::new(),
            config,
            tick_count: 0,
            total_events: 0,
            start_time: Instant::now(),
            pending_events: Vec::new(),
        }
    }

    // --------------------------------------------------------
    // Cell Editing
    // --------------------------------------------------------

    /// Called when a spreadsheet cell value is edited.
    ///
    /// Records the access, writes the value into the `Machine`, and buffers the
    /// edit for pattern analysis.
    pub fn on_cell_edit(&mut self, row: u32, col: u32, value: f64) {
        // Out-of-grid coordinates are ignored: they never alias an in-grid
        // cell and never reach the Machine or the edit buffer.
        let Some(cell_id) = self.cell_index(row, col) else {
            return;
        };
        let key = cell_key(row, col);

        // Update root access tracking.
        if let Some(root) = self.roots.get_mut(&key) {
            let was_hot = root.is_hot;
            root.record_access();

            if root.is_hot && !was_hot {
                let rate = root.recent_access_times.len() as f64;
                self.pending_events
                    .push(RamificationEvent::HotCellDetected {
                        row,
                        col,
                        access_rate: rate,
                    });
            }
        }

        // Write the value through the cell map (row-major cell id).
        let mut cmd = Command::new(CommandType::SetCellValue, cell_id).with_data(value, 0.0);
        self.machine.apply(&mut cmd);

        // Buffer for pattern analysis.
        self.recent_edits.push((row, col, value));
    }

    /// Row-major cell id matching the CUDA CRDT kernel's `get_index`, or
    /// `None` when `(row, col)` is outside the grid or the id would overflow
    /// `u32`. No saturating arithmetic: coordinates cannot collide.
    fn cell_index(&self, row: u32, col: u32) -> Option<u32> {
        if row >= self.rows || col >= self.cols {
            return None;
        }
        row.checked_mul(self.cols)?.checked_add(col)
    }

    /// Current value stored in the `Machine` for a cell position, or `None`
    /// when the position is outside the grid or has no value.
    pub fn cell_value(&self, row: u32, col: u32) -> Option<f64> {
        self.cell_index(row, col)
            .and_then(|id| self.machine.cell(id))
    }

    /// The underlying cell map.
    pub fn machine(&self) -> &Machine {
        &self.machine
    }

    // --------------------------------------------------------
    // Formula Management
    // --------------------------------------------------------

    /// Register or update a formula for a cell.
    ///
    /// Parses dependencies, updates the forward and reverse dependency graphs,
    /// classifies the data pattern and emits harvest/switch/ramification events.
    pub fn register_formula(&mut self, row: u32, col: u32, formula: &str) {
        let key = cell_key(row, col);

        // Parse dependencies from the formula.
        let deps = parse_formula_dependencies(formula, self.rows, self.cols);

        // Remove this cell from the reverse deps of its OLD dependencies first.
        // (cudaclaw inserted the new deps before reading the old ones, leaving
        // stale reverse edges to dependencies that were dropped; fixed here.)
        if let Some(old_deps) = self.dependency_graph.get(&key) {
            for dep_key in old_deps {
                if let Some(rev) = self.reverse_deps.get_mut(dep_key) {
                    rev.retain(|k| k != &key);
                }
            }
        }
        // Update dependency graph and add new reverse deps.
        self.dependency_graph.insert(key.clone(), deps.clone());
        for dep_key in &deps {
            self.reverse_deps
                .entry(dep_key.clone())
                .or_default()
                .push(key.clone());
        }

        let rev_count = self.reverse_deps.get(&key).map(|v| v.len()).unwrap_or(0) as u32;
        let pattern = self.classify_pattern(row, col);
        let chain_len = self.compute_dependency_chain_length(row, col);
        let spawn_params = self.compute_spawn_params(chain_len);
        let fiber_cooldown = self.config.fiber_cooldown_ms;
        let ramification_threshold = self.config.ramification_threshold;

        // Update root's pattern FIRST so assess_fiber_efficiency sees it.
        if let Some(root) = self.roots.get_mut(&key) {
            root.detected_pattern = pattern;
        }
        let assessment = self.assess_fiber_efficiency(row, col);

        if let Some(root) = self.roots.get_mut(&key) {
            root.formula = formula.to_string();
            root.dependency_count = deps.len() as u32;
            root.dependent_count = rev_count;

            self.pending_events
                .push(RamificationEvent::FormulaHarvested {
                    row,
                    col,
                    formula: formula.to_string(),
                    detected_pattern: pattern,
                    dependency_count: deps.len() as u32,
                });

            // Check fiber efficiency.
            root.fiber_efficiency = assessment.current_efficiency;

            if assessment.should_switch {
                let now = now_epoch_ms();
                let since_last = now.saturating_sub(root.last_fiber_change_epoch);
                if since_last >= fiber_cooldown {
                    let old_fiber = root.current_fiber.clone();
                    root.current_fiber = assessment.recommended_fiber.clone();
                    root.last_fiber_change_epoch = now;

                    self.pending_events
                        .push(RamificationEvent::FiberReassignment {
                            row,
                            col,
                            old_fiber,
                            new_fiber: assessment.recommended_fiber,
                            reason: assessment.reason,
                        });
                }
            }

            // Check if Ramification is needed.
            if pattern.needs_ramification() && chain_len >= ramification_threshold {
                let (threads, block_size) = spawn_params;
                root.ramification_active = true;

                self.pending_events
                    .push(RamificationEvent::SpawnRecalcThreads {
                        root_row: row,
                        root_col: col,
                        chain_length: chain_len,
                        recommended_threads: threads,
                        recommended_block_size: block_size,
                    });
            }
        }

        // Store formula.
        self.formulas.insert(key, formula.to_string());
    }

    /// Remove a formula from a cell (revert to literal value).
    pub fn clear_formula(&mut self, row: u32, col: u32) {
        let key = cell_key(row, col);

        if let Some(old_deps) = self.dependency_graph.remove(&key) {
            for dep_key in &old_deps {
                if let Some(rev) = self.reverse_deps.get_mut(dep_key) {
                    rev.retain(|k| k != &key);
                }
            }
        }

        self.formulas.remove(&key);

        if let Some(root) = self.roots.get_mut(&key) {
            root.formula.clear();
            root.dependency_count = 0;
            root.detected_pattern = DataPattern::Isolated;
            root.ramification_active = false;
        }
    }

    // --------------------------------------------------------
    // Bulk Operations
    // --------------------------------------------------------

    /// Notify the bridge of a bulk region update (e.g., paste).
    pub fn on_bulk_update(
        &mut self,
        start_row: u32,
        start_col: u32,
        end_row: u32,
        end_col: u32,
        values: &[(u32, u32, f64)],
    ) {
        for &(r, c, v) in values {
            self.on_cell_edit(r, c, v);
        }

        let cell_count = values.len() as u32;
        self.pending_events
            .push(RamificationEvent::BulkRegionUpdate {
                start_row,
                start_col,
                end_row,
                end_col,
                cell_count,
            });

        // Bulk updates may change patterns of all affected cells.
        for &(r, c, _) in values {
            let key = cell_key(r, c);
            if let Some(root) = self.roots.get_mut(&key) {
                if root.detected_pattern == DataPattern::Isolated {
                    root.detected_pattern = DataPattern::BlockUpdate;
                }
            }
        }
    }

    // --------------------------------------------------------
    // Tick — periodic evaluation
    // --------------------------------------------------------

    /// Evaluate the bridge state, analyze buffered edits, and return any
    /// events generated this tick.
    pub fn tick(&mut self) -> Vec<RamificationEvent> {
        self.tick_count += 1;

        // Analyze recent edit patterns if we have enough.
        if self.recent_edits.len() >= self.config.edit_batch_size {
            self.analyze_edit_batch();
        }

        // Check for cells that have cooled down.
        let now = now_epoch_ms();
        let mut cooled = Vec::new();
        for (key, root) in &self.roots {
            if root.is_hot {
                let cutoff = now.saturating_sub(1000);
                let recent = root
                    .recent_access_times
                    .iter()
                    .filter(|&&t| t >= cutoff)
                    .count();
                if recent <= 10 {
                    cooled.push((key.clone(), root.row, root.col));
                }
            }
        }
        for (key, r, c) in cooled {
            if let Some(root) = self.roots.get_mut(&key) {
                root.is_hot = false;
                root.ramification_active = false;
            }
            self.pending_events
                .push(RamificationEvent::CellCooledDown { row: r, col: c });
        }

        // Drain and return events.
        let events: Vec<_> = std::mem::take(&mut self.pending_events);
        self.total_events += events.len() as u64;
        events
    }

    // --------------------------------------------------------
    // Pattern Classification
    // --------------------------------------------------------

    /// Classify the data access pattern for a given cell.
    fn classify_pattern(&self, row: u32, col: u32) -> DataPattern {
        let key = cell_key(row, col);

        let dep_count = self
            .dependency_graph
            .get(&key)
            .map(|d| d.len())
            .unwrap_or(0);

        if dep_count == 0 {
            return DataPattern::Isolated;
        }

        let chain_len = self.compute_dependency_chain_length(row, col);

        if chain_len >= self.config.ramification_threshold {
            return DataPattern::MassiveRecalc;
        }

        if dep_count > 8 {
            return DataPattern::FormulaChain;
        }

        if let Some(deps) = self.dependency_graph.get(&key) {
            let same_col = deps.iter().all(|d| {
                if let Some((_, dc)) = parse_cell_key(d) {
                    dc == col
                } else {
                    false
                }
            });
            if same_col && dep_count > 1 {
                return DataPattern::Columnar;
            }

            let same_row = deps.iter().all(|d| {
                if let Some((dr, _)) = parse_cell_key(d) {
                    dr == row
                } else {
                    false
                }
            });
            if same_row && dep_count > 1 {
                return DataPattern::Sequential;
            }
        }

        if dep_count > 3 {
            return DataPattern::Random;
        }

        DataPattern::Isolated
    }

    /// Compute the total dependency chain length (BFS over unique cells).
    fn compute_dependency_chain_length(&self, row: u32, col: u32) -> u32 {
        let key = cell_key(row, col);
        let mut visited = HashSet::new();
        let mut queue = VecDeque::new();

        visited.insert(key.clone());
        queue.push_back(key);

        while let Some(current) = queue.pop_front() {
            if let Some(deps) = self.dependency_graph.get(&current) {
                for dep in deps {
                    if visited.insert(dep.clone()) {
                        queue.push_back(dep.clone());
                    }
                }
            }
        }

        // Chain length = total unique cells visited (minus the root).
        visited.len().saturating_sub(1) as u32
    }

    // --------------------------------------------------------
    // Fiber Efficiency
    // --------------------------------------------------------

    /// Assess whether the current fiber is efficient for a cell's pattern.
    fn assess_fiber_efficiency(&self, row: u32, col: u32) -> FiberAssessment {
        let key = cell_key(row, col);
        let root = match self.roots.get(&key) {
            Some(r) => r,
            None => {
                return FiberAssessment {
                    current_fiber: "unknown".into(),
                    recommended_fiber: "cell_update".into(),
                    current_efficiency: 0.0,
                    recommended_efficiency: 1.0,
                    should_switch: false,
                    reason: "Cell not found".into(),
                };
            }
        };

        let recommended = root.detected_pattern.recommended_fiber();
        let current = &root.current_fiber;

        let current_efficiency = compute_fiber_efficiency(current, &root.detected_pattern);
        let recommended_efficiency = compute_fiber_efficiency(recommended, &root.detected_pattern);

        let should_switch = current != recommended
            && (recommended_efficiency - current_efficiency) >= self.config.fiber_switch_threshold;

        let reason = if should_switch {
            format!(
                "Pattern '{}' detected; '{}' (eff={:.0}%) is better than '{}' (eff={:.0}%)",
                pattern_name(root.detected_pattern),
                recommended,
                recommended_efficiency * 100.0,
                current,
                current_efficiency * 100.0,
            )
        } else {
            format!(
                "Current fiber '{}' is adequate for pattern '{}'",
                current,
                pattern_name(root.detected_pattern),
            )
        };

        FiberAssessment {
            current_fiber: current.clone(),
            recommended_fiber: recommended.to_string(),
            current_efficiency,
            recommended_efficiency,
            should_switch,
            reason,
        }
    }

    // --------------------------------------------------------
    // Ramification Thread Calculation
    // --------------------------------------------------------

    /// Compute how many threads and what block size to recommend for a chain.
    fn compute_spawn_params(&self, chain_length: u32) -> (u32, u32) {
        let raw_threads = chain_length;
        let warp_size = 32u32;

        let threads = raw_threads
            .div_ceil(warp_size)
            .saturating_mul(warp_size)
            .min(self.config.max_spawn_threads);

        let block_size = if threads <= self.config.min_block_size {
            self.config.min_block_size
        } else if threads <= 256 {
            threads
        } else {
            256
        };

        (threads, block_size)
    }

    // --------------------------------------------------------
    // Edit Batch Analysis
    // --------------------------------------------------------

    /// Analyze the buffered recent edits for spatial patterns.
    fn analyze_edit_batch(&mut self) {
        let edits: Vec<(u32, u32, f64)> = std::mem::take(&mut self.recent_edits);

        if edits.is_empty() {
            return;
        }

        // Block update: densely filled rectangle.
        if edits.len() >= 4 {
            let min_row = edits.iter().map(|e| e.0).min().unwrap();
            let max_row = edits.iter().map(|e| e.0).max().unwrap();
            let min_col = edits.iter().map(|e| e.1).min().unwrap();
            let max_col = edits.iter().map(|e| e.1).max().unwrap();

            // Checked arithmetic: span and area are computed in u64/u128 so an
            // extreme edit coordinate can never overflow or panic.
            let span_rows = u64::from(max_row) - u64::from(min_row) + 1;
            let span_cols = u64::from(max_col) - u64::from(min_col) + 1;
            let region_area = u128::from(span_rows) * u128::from(span_cols);
            let fill_ratio = edits.len() as f64 / region_area as f64;

            if fill_ratio > 0.5 && region_area > 1 {
                for &(r, c, _) in &edits {
                    let key = cell_key(r, c);
                    if let Some(root) = self.roots.get_mut(&key) {
                        if !root.has_formula() {
                            root.detected_pattern = DataPattern::BlockUpdate;
                        }
                    }
                }
            }
        }

        // Sequential (same-row) edits.
        let mut row_counts: HashMap<u32, usize> = HashMap::new();
        for &(r, _, _) in &edits {
            *row_counts.entry(r).or_default() += 1;
        }
        for (&row, &count) in &row_counts {
            if count >= 3 {
                for &(r, c, _) in &edits {
                    if r == row {
                        let key = cell_key(r, c);
                        if let Some(root) = self.roots.get_mut(&key) {
                            if root.detected_pattern == DataPattern::Isolated {
                                root.detected_pattern = DataPattern::Sequential;
                            }
                        }
                    }
                }
            }
        }

        // Columnar edits.
        let mut col_counts: HashMap<u32, usize> = HashMap::new();
        for &(_, c, _) in &edits {
            *col_counts.entry(c).or_default() += 1;
        }
        for (&col, &count) in &col_counts {
            if count >= 3 {
                for &(r, c, _) in &edits {
                    if c == col {
                        let key = cell_key(r, c);
                        if let Some(root) = self.roots.get_mut(&key) {
                            if root.detected_pattern == DataPattern::Isolated {
                                root.detected_pattern = DataPattern::Columnar;
                            }
                        }
                    }
                }
            }
        }
    }

    // --------------------------------------------------------
    // Query API
    // --------------------------------------------------------

    pub fn get_root(&self, row: u32, col: u32) -> Option<&CellRoot> {
        self.roots.get(&cell_key(row, col))
    }

    pub fn all_roots(&self) -> Vec<&CellRoot> {
        self.roots.values().collect()
    }

    pub fn hot_roots(&self) -> Vec<&CellRoot> {
        self.roots.values().filter(|r| r.is_hot).collect()
    }

    pub fn ramified_roots(&self) -> Vec<&CellRoot> {
        self.roots
            .values()
            .filter(|r| r.ramification_active)
            .collect()
    }

    pub fn formula_roots(&self) -> Vec<&CellRoot> {
        self.roots.values().filter(|r| r.has_formula()).collect()
    }

    /// Direct dependencies of a cell.
    pub fn dependency_chain(&self, row: u32, col: u32) -> Vec<String> {
        self.dependency_graph
            .get(&cell_key(row, col))
            .cloned()
            .unwrap_or_default()
    }

    /// Cells that depend on a given cell.
    pub fn dependents(&self, row: u32, col: u32) -> Vec<String> {
        self.reverse_deps
            .get(&cell_key(row, col))
            .cloned()
            .unwrap_or_default()
    }

    pub fn grid_size(&self) -> (u32, u32) {
        (self.rows, self.cols)
    }

    /// Bridge statistics snapshot.
    pub fn stats(&self) -> BridgeStats {
        let formula_count = self.formulas.len();
        let hot_count = self.roots.values().filter(|r| r.is_hot).count();
        let ramified_count = self
            .roots
            .values()
            .filter(|r| r.ramification_active)
            .count();
        let total_deps: usize = self.dependency_graph.values().map(|d| d.len()).sum();

        let mut fiber_dist: HashMap<String, usize> = HashMap::new();
        for root in self.roots.values() {
            *fiber_dist.entry(root.current_fiber.clone()).or_default() += 1;
        }

        let mut pattern_dist: HashMap<String, usize> = HashMap::new();
        for root in self.roots.values() {
            *pattern_dist
                .entry(pattern_name(root.detected_pattern).to_string())
                .or_default() += 1;
        }

        BridgeStats {
            rows: self.rows,
            cols: self.cols,
            total_cells: self.rows * self.cols,
            formula_cells: formula_count,
            hot_cells: hot_count,
            ramified_cells: ramified_count,
            total_dependencies: total_deps,
            tick_count: self.tick_count,
            total_events: self.total_events,
            fiber_distribution: fiber_dist,
            pattern_distribution: pattern_dist,
            uptime_ms: self.start_time.elapsed().as_millis() as u64,
        }
    }
}

// ============================================================
// Helper Functions
// ============================================================

/// Create a hashmap key for a cell position.
fn cell_key(row: u32, col: u32) -> String {
    format!("{row}_{col}")
}

/// Parse a cell key back to (row, col).
fn parse_cell_key(key: &str) -> Option<(u32, u32)> {
    let parts: Vec<&str> = key.split('_').collect();
    if parts.len() == 2 {
        let r = parts[0].parse().ok()?;
        let c = parts[1].parse().ok()?;
        Some((r, c))
    } else {
        None
    }
}

/// Current epoch time in milliseconds.
fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

/// Parse formula dependencies from a formula string.
///
/// Supports single cell refs (`A1`, `B2`), range refs (`A1:A100`, `B2:D5`)
/// and mixed expressions (`=SUM(A1:A100) + B2`).
fn parse_formula_dependencies(formula: &str, max_rows: u32, max_cols: u32) -> Vec<String> {
    let mut deps = Vec::new();

    let chars: Vec<char> = formula.chars().collect();
    let len = chars.len();
    let mut i = 0;

    while i < len {
        if chars[i].is_ascii_alphabetic() && chars[i].is_ascii_uppercase() {
            let col_start = i;
            while i < len && chars[i].is_ascii_uppercase() {
                i += 1;
            }
            let col_str: String = chars[col_start..i].iter().collect();

            if i < len && chars[i].is_ascii_digit() {
                let row_start = i;
                while i < len && chars[i].is_ascii_digit() {
                    i += 1;
                }
                let row_str: String = chars[row_start..i].iter().collect();

                if let Ok(row_1based) = row_str.parse::<u32>() {
                    let col_0based = col_letters_to_index(&col_str);
                    let row_0based = row_1based.saturating_sub(1);

                    // Range (e.g., A1:A100).
                    if i + 1 < len && chars[i] == ':' {
                        i += 1;
                        if i < len && chars[i].is_ascii_uppercase() {
                            let end_col_start = i;
                            while i < len && chars[i].is_ascii_uppercase() {
                                i += 1;
                            }
                            let end_col_str: String = chars[end_col_start..i].iter().collect();

                            if i < len && chars[i].is_ascii_digit() {
                                let end_row_start = i;
                                while i < len && chars[i].is_ascii_digit() {
                                    i += 1;
                                }
                                let end_row_str: String = chars[end_row_start..i].iter().collect();

                                if let Ok(end_row_1based) = end_row_str.parse::<u32>() {
                                    let end_col = col_letters_to_index(&end_col_str);
                                    let end_row = end_row_1based.saturating_sub(1);

                                    if let (Some(col_0based), Some(end_col)) = (col_0based, end_col)
                                    {
                                        let start_r = row_0based.min(end_row);
                                        let end_r = row_0based.max(end_row);
                                        let start_c = col_0based.min(end_col);
                                        let end_c = col_0based.max(end_col);

                                        if max_rows > 0 && max_cols > 0 {
                                            for r in start_r..=end_r.min(max_rows - 1) {
                                                for c in start_c..=end_c.min(max_cols - 1) {
                                                    let key = cell_key(r, c);
                                                    if !deps.contains(&key) {
                                                        deps.push(key);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    continue;
                                }
                            }
                        }
                    }

                    // Single cell reference.
                    if let Some(col_0based) = col_0based {
                        if row_0based < max_rows && col_0based < max_cols {
                            let key = cell_key(row_0based, col_0based);
                            if !deps.contains(&key) {
                                deps.push(key);
                            }
                        }
                    }
                    continue;
                }
            }
        }

        i += 1;
    }

    deps
}

/// Convert column letters (A, B, ..., Z, AA, ...) to a 0-based index.
///
/// Returns `None` when the string is empty, contains a non-uppercase letter,
/// or the index would exceed `u32::MAX`. Checked arithmetic: no panic and no
/// wrapping on any input length.
fn col_letters_to_index(letters: &str) -> Option<u32> {
    let mut index = 0u32;
    for ch in letters.chars() {
        if !ch.is_ascii_uppercase() {
            return None;
        }
        let digit = ch as u32 - 'A' as u32 + 1;
        index = index.checked_mul(26)?.checked_add(digit)?;
    }
    index.checked_sub(1)
}

/// Convert a 0-based column index to spreadsheet column letters.
///
/// Uses wider arithmetic internally, so every `u32` (including `u32::MAX`)
/// converts without overflow or panic.
pub fn col_index_to_letters(col: u32) -> String {
    let mut result = String::new();
    let mut c = u64::from(col) + 1;
    while c > 0 {
        c -= 1;
        result.insert(0, (b'A' + (c % 26) as u8) as char);
        c /= 26;
    }
    result
}

/// Compute a fiber efficiency score for a given fiber + pattern combination.
fn compute_fiber_efficiency(fiber_name: &str, pattern: &DataPattern) -> f64 {
    let recommended = pattern.recommended_fiber();
    if fiber_name == recommended {
        return 1.0;
    }

    match (fiber_name, pattern) {
        ("cell_update", DataPattern::Sequential) => 0.85,
        ("cell_update", DataPattern::Columnar) => 0.5,
        ("cell_update", DataPattern::Random) => 0.4,
        ("cell_update", DataPattern::FormulaChain) => 0.3,
        ("cell_update", DataPattern::MassiveRecalc) => 0.15,
        ("cell_update", DataPattern::BlockUpdate) => 0.5,

        ("batch_process", DataPattern::Isolated) => 0.6,
        ("batch_process", DataPattern::Sequential) => 0.8,
        ("batch_process", DataPattern::Columnar) => 0.9,
        ("batch_process", DataPattern::Random) => 0.5,
        ("batch_process", DataPattern::FormulaChain) => 0.4,
        ("batch_process", DataPattern::MassiveRecalc) => 0.6,

        ("formula_eval", DataPattern::Isolated) => 0.4,
        ("formula_eval", DataPattern::Sequential) => 0.5,
        ("formula_eval", DataPattern::Columnar) => 0.7,
        ("formula_eval", DataPattern::Random) => 0.5,
        ("formula_eval", DataPattern::BlockUpdate) => 0.6,

        ("crdt_merge", DataPattern::Isolated) => 0.5,
        ("crdt_merge", DataPattern::Sequential) => 0.4,
        ("crdt_merge", DataPattern::Columnar) => 0.3,
        ("crdt_merge", DataPattern::FormulaChain) => 0.4,
        ("crdt_merge", DataPattern::MassiveRecalc) => 0.3,
        ("crdt_merge", DataPattern::BlockUpdate) => 0.4,

        ("idle_poll", _) => 0.1,

        _ => 0.5,
    }
}

/// Get a human-readable name for a data pattern.
fn pattern_name(pattern: DataPattern) -> &'static str {
    match pattern {
        DataPattern::Isolated => "isolated",
        DataPattern::Sequential => "sequential",
        DataPattern::Columnar => "columnar",
        DataPattern::Random => "random",
        DataPattern::BlockUpdate => "block_update",
        DataPattern::FormulaChain => "formula_chain",
        DataPattern::MassiveRecalc => "massive_recalc",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::machine::Outcome;

    #[test]
    fn test_cell_root_creation() {
        let root = CellRoot::new(3, 5);
        assert_eq!(root.root_id, "root_3_5");
        assert_eq!(root.row, 3);
        assert_eq!(root.col, 5);
        assert_eq!(root.current_fiber, "cell_update");
        assert_eq!(root.detected_pattern, DataPattern::Isolated);
        assert!(!root.is_hot);
        assert!(!root.has_formula());
    }

    #[test]
    fn test_cell_key_roundtrip() {
        let key = cell_key(10, 20);
        let (r, c) = parse_cell_key(&key).unwrap();
        assert_eq!(r, 10);
        assert_eq!(c, 20);
    }

    #[test]
    fn test_col_letters_to_index() {
        assert_eq!(col_letters_to_index("A"), Some(0));
        assert_eq!(col_letters_to_index("B"), Some(1));
        assert_eq!(col_letters_to_index("Z"), Some(25));
        assert_eq!(col_letters_to_index("AA"), Some(26));
    }

    #[test]
    fn test_col_letters_overflow_returns_none() {
        // "ABCDEFG" still fits in u32, but 8 letters (and seven Z's) exceed
        // u32::MAX; they must return None, not panic or wrap.
        assert_eq!(col_letters_to_index("ABCDEFG"), Some(334_123_302));
        assert_eq!(col_letters_to_index("ZZZZZZZ"), None);
        assert_eq!(col_letters_to_index("ABCDEFGH"), None);
        assert_eq!(col_letters_to_index(""), None);
        assert_eq!(col_letters_to_index("a"), None);
        assert_eq!(col_letters_to_index(&"A".repeat(1000)), None);
    }

    #[test]
    fn test_col_index_to_letters_max_does_not_overflow() {
        let letters = col_index_to_letters(u32::MAX);
        assert!(!letters.is_empty());
        assert!(letters.chars().all(|c| c.is_ascii_uppercase()));
        assert_eq!(letters, "MWLQKWV");
    }

    #[test]
    fn test_analyze_edit_batch_extreme_coords_do_not_overflow() {
        let mut bridge = SpreadsheetBridge::new(4, 4);
        // Inject extreme coordinates directly (bypassing on_cell_edit bounds
        // checks) to exercise the region-area arithmetic itself.
        bridge.recent_edits = vec![
            (0, 0, 1.0),
            (0, u32::MAX, 2.0),
            (u32::MAX, 0, 3.0),
            (u32::MAX, u32::MAX, 4.0),
        ];
        bridge.analyze_edit_batch();
        assert!(bridge.recent_edits.is_empty());
    }

    #[test]
    fn test_col_index_to_letters() {
        assert_eq!(col_index_to_letters(0), "A");
        assert_eq!(col_index_to_letters(1), "B");
        assert_eq!(col_index_to_letters(25), "Z");
        assert_eq!(col_index_to_letters(26), "AA");
    }

    #[test]
    fn test_parse_formula_single_refs() {
        let deps = parse_formula_dependencies("=A1+B2", 100, 100);
        assert!(deps.contains(&cell_key(0, 0)));
        assert!(deps.contains(&cell_key(1, 1)));
        assert_eq!(deps.len(), 2);
    }

    #[test]
    fn test_parse_formula_range() {
        let deps = parse_formula_dependencies("=SUM(A1:A4)", 100, 100);
        assert_eq!(deps.len(), 4);
        assert!(deps.contains(&cell_key(0, 0)));
        assert!(deps.contains(&cell_key(1, 0)));
        assert!(deps.contains(&cell_key(2, 0)));
        assert!(deps.contains(&cell_key(3, 0)));
    }

    #[test]
    fn test_parse_formula_2d_range() {
        let deps = parse_formula_dependencies("=SUM(A1:B2)", 100, 100);
        assert_eq!(deps.len(), 4);
        assert!(deps.contains(&cell_key(0, 0)));
        assert!(deps.contains(&cell_key(0, 1)));
        assert!(deps.contains(&cell_key(1, 0)));
        assert!(deps.contains(&cell_key(1, 1)));
    }

    #[test]
    fn test_bridge_creation() {
        let bridge = SpreadsheetBridge::new(8, 8);
        assert_eq!(bridge.grid_size(), (8, 8));
        assert_eq!(bridge.all_roots().len(), 64);
    }

    #[test]
    fn test_cell_edit() {
        let mut bridge = SpreadsheetBridge::new(4, 4);
        bridge.on_cell_edit(0, 0, 42.0);

        let root = bridge.get_root(0, 0).unwrap();
        assert_eq!(root.access_count, 1);
    }

    #[test]
    fn test_cell_edit_writes_machine() {
        let mut bridge = SpreadsheetBridge::new(4, 4);
        bridge.on_cell_edit(1, 2, 7.5);
        // row-major index for (1, 2) in a 4-wide grid is 6.
        assert_eq!(bridge.cell_value(1, 2), Some(7.5));
        assert_eq!(bridge.machine().cell(6), Some(7.5));
        assert_eq!(bridge.machine().cell_count(), 1);
        assert_eq!(bridge.cell_value(0, 0), None);

        // The same write through a plain Machine yields the same outcome.
        let mut m = Machine::new();
        let mut cmd = Command::new(CommandType::SetCellValue, 6).with_data(7.5, 0.0);
        assert_eq!(m.apply(&mut cmd), Outcome::Cell { id: 6, value: 7.5 });
        assert_eq!(m.cell(6), bridge.cell_value(1, 2));
    }

    #[test]
    fn test_formula_registration() {
        let mut bridge = SpreadsheetBridge::new(8, 8);
        bridge.register_formula(4, 0, "=SUM(A1:A4)");

        let root = bridge.get_root(4, 0).unwrap();
        assert_eq!(root.dependency_count, 4);
        assert!(root.has_formula());
        assert_eq!(root.formula, "=SUM(A1:A4)");
    }

    #[test]
    fn test_pattern_columnar() {
        let mut bridge = SpreadsheetBridge::new(32, 32);
        bridge.register_formula(16, 0, "=SUM(A1:A16)");

        let root = bridge.get_root(16, 0).unwrap();
        assert!(matches!(
            root.detected_pattern,
            DataPattern::FormulaChain | DataPattern::Columnar | DataPattern::MassiveRecalc
        ));
    }

    #[test]
    fn test_fiber_efficiency_assessment() {
        let mut bridge = SpreadsheetBridge::new(8, 8);
        bridge.register_formula(0, 5, "=A1+B1+C1+D1+E1+F1+G1+H1+A2");

        let root = bridge.get_root(0, 5).unwrap();
        if root.detected_pattern == DataPattern::FormulaChain {
            assert!(root.fiber_efficiency < 1.0);
        }
    }

    #[test]
    fn test_ramification_trigger() {
        let mut bridge = SpreadsheetBridge::with_config(
            32,
            32,
            BridgeConfig {
                ramification_threshold: 4,
                ..BridgeConfig::default()
            },
        );

        // Each cell depends on the one above: 1 -> ... -> 9.
        for r in 1..10u32 {
            bridge.register_formula(r, 0, &format!("=A{r}"));
        }

        let events = bridge.tick();
        let has_spawn = events
            .iter()
            .any(|e| matches!(e, RamificationEvent::SpawnRecalcThreads { .. }));
        assert!(has_spawn);
        assert!(bridge.get_root(9, 0).unwrap().ramification_active);
    }

    #[test]
    fn test_clear_formula() {
        let mut bridge = SpreadsheetBridge::new(8, 8);
        bridge.register_formula(0, 0, "=B1+C1");

        let root = bridge.get_root(0, 0).unwrap();
        assert!(root.has_formula());

        bridge.clear_formula(0, 0);
        let root = bridge.get_root(0, 0).unwrap();
        assert!(!root.has_formula());
        assert_eq!(root.dependency_count, 0);
    }

    #[test]
    fn test_bulk_update() {
        let mut bridge = SpreadsheetBridge::new(8, 8);
        let values: Vec<(u32, u32, f64)> = (0..4)
            .flat_map(|r| (0..4).map(move |c| (r, c, 1.0)))
            .collect();
        bridge.on_bulk_update(0, 0, 3, 3, &values);

        let events = bridge.tick();
        let has_bulk = events
            .iter()
            .any(|e| matches!(e, RamificationEvent::BulkRegionUpdate { .. }));
        assert!(has_bulk);
    }

    #[test]
    fn test_dependency_chain_length() {
        let mut bridge = SpreadsheetBridge::new(8, 8);
        bridge.register_formula(1, 0, "=A1");
        bridge.register_formula(2, 0, "=A2");
        bridge.register_formula(3, 0, "=A3");

        let chain_len = bridge.compute_dependency_chain_length(3, 0);
        assert_eq!(chain_len, 3);
    }

    #[test]
    fn test_pattern_recommended_fiber() {
        assert_eq!(DataPattern::Isolated.recommended_fiber(), "cell_update");
        assert_eq!(
            DataPattern::FormulaChain.recommended_fiber(),
            "formula_eval"
        );
        assert_eq!(
            DataPattern::MassiveRecalc.recommended_fiber(),
            "formula_eval"
        );
        assert_eq!(
            DataPattern::BlockUpdate.recommended_fiber(),
            "batch_process"
        );
        assert_eq!(DataPattern::Random.recommended_fiber(), "crdt_merge");
    }

    #[test]
    fn test_spawn_params() {
        let bridge = SpreadsheetBridge::new(8, 8);
        let (threads, block_size) = bridge.compute_spawn_params(100);
        assert!(threads >= 100);
        assert!(threads % 32 == 0);
        assert!(block_size >= 32);
    }

    #[test]
    fn test_bridge_stats() {
        let mut bridge = SpreadsheetBridge::new(4, 4);
        bridge.register_formula(0, 0, "=B1");
        bridge.on_cell_edit(1, 1, 99.0);

        let stats = bridge.stats();
        assert_eq!(stats.total_cells, 16);
        assert_eq!(stats.formula_cells, 1);
    }

    #[test]
    fn test_fiber_efficiency_scores() {
        assert_eq!(
            compute_fiber_efficiency("cell_update", &DataPattern::Isolated),
            1.0
        );
        assert_eq!(
            compute_fiber_efficiency("formula_eval", &DataPattern::FormulaChain),
            1.0
        );

        let eff = compute_fiber_efficiency("cell_update", &DataPattern::MassiveRecalc);
        assert!(eff < 0.5);
    }

    #[test]
    fn test_reverse_dependency_tracking() {
        let mut bridge = SpreadsheetBridge::new(8, 8);
        bridge.register_formula(2, 0, "=A1+A2");

        let dependents = bridge.dependents(0, 0);
        assert!(dependents.contains(&cell_key(2, 0)));
    }

    #[test]
    fn test_reverse_deps_cleared_when_formula_changes() {
        let mut bridge = SpreadsheetBridge::new(8, 8);
        bridge.register_formula(2, 0, "=A1+A2");
        assert!(bridge.dependents(0, 0).contains(&cell_key(2, 0)));

        // Drop the dependency on A1; only A2 (1,0) should stay.
        bridge.register_formula(2, 0, "=A2");
        assert!(!bridge.dependents(0, 0).contains(&cell_key(2, 0)));
        assert!(bridge.dependents(1, 0).contains(&cell_key(2, 0)));
        assert_eq!(bridge.get_root(2, 0).unwrap().dependency_count, 1);
    }

    #[test]
    fn test_hot_cell_detected() {
        let mut bridge = SpreadsheetBridge::new(4, 4);
        for i in 0..51 {
            bridge.on_cell_edit(0, 0, i as f64);
        }
        let root = bridge.get_root(0, 0).unwrap();
        assert!(root.is_hot);
        assert_eq!(root.access_count, 51);
        let events = bridge.tick();
        assert!(events
            .iter()
            .any(|e| matches!(e, RamificationEvent::HotCellDetected { .. })));
    }
}
