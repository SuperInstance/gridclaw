# Phase 1 — porting cudaclaw's host logic

Status: **in progress**. Delivered so far: the `Backend` trait + generic `Engine`, the
trimmed host-side `Dispatcher`, the trimmed `SpreadsheetBridge` and the new LWW `crdt`
module. The remaining ported tests are still open (see checklist).

## Module map (from the all-night plan §3(e))

| cudaclaw file | Phase 1 disposition |
|---|---|
| `src/dispatcher.rs` (GpuDispatcher: priority/backpressure/batch) | **PORT (trimmed)** → `Dispatcher` over `Producer<N>`; drop `#[cfg(cuda)]` UnifiedBuffer/PendingCommand |
| `src/spreadsheet_bridge.rs` (CellRootMap/FormulaTracker/PatternHarvester) | **PORT (trimmed)** → `SpreadsheetBridge` over `Machine` (pure logic; header is CUDA-free) |
| (CRDT cell merge — only in `kernels/crdt_engine.cuh`) | **WRITE NEW** `crdt.rs` LWW merge, documented vs cuh semantics |
| `src/runtime.rs` (Ramify/NVRTC/DNA manager) | **DROP** (CUDA+NVRTC+DNA; no Phase 1 value) |
| `src/lock_free_queue.rs` (CUDA atomic host fns) | **DROP** (superseded by gridclaw `queue.rs`) |
| `src/bridge.rs` (cust UnifiedBuffer allocator) | **DROP** (CUDA) |
| `src/cuda_claw.rs`, `src/cuda_claw/ptx.rs` | **DROP** (CUDA) |
| `src/volatile_dispatcher.rs` | **DROP** (stale cuda-gated, per surface audit) |
| `src/gpu_metrics.rs` | **DEFER** → Phase 3 (`gpu-metrics` feature) |
| `src/gpu_cell_agent/*`, `src/agent.rs` | **DEFER** (agent-per-cell GPU model) |
| `src/{dna,alignment,monitor,ramify_monitor}.rs`, `src/ramify/*`, `src/constraint_theory/*`, `src/installer/*`, `src/ml_feedback/*` | **DROP** (LLM/DNA/NVRTC/simulation; openai-api-rs/nvcc) |

Port order: dispatcher → spreadsheet_bridge → crdt → port tests.

## Checklist

- [x] `Backend` trait (`fn apply(&mut self, cmd: &mut Command) -> Outcome`) and
  `Engine<N, B: Backend = Machine>`; `Engine::new(consumer)` still builds a `Machine` engine.
- [x] `src/dispatcher.rs`: trimmed host-side `Dispatcher<N>` over `Producer<N>`
  (priority-ordered batches, batch submission, backpressure, stats, command constructors)
  with adapted unit tests.
- [x] `src/spreadsheet_bridge.rs` → `src/bridge.rs` `SpreadsheetBridge` over `Machine`
  (pure logic only, adapted unit tests).
- [x] `src/crdt.rs` LWW cell merge (new code, `kernels/crdt_engine.cuh` semantics,
  deviations documented below).
- [ ] Port the remaining non-CUDA cudaclaw unit tests.
- [ ] Keep the 48-byte `Command` and 49,192-byte queue-size invariants (DESIGN.md §6).

## Dispatcher port notes

Ported (genuinely CUDA-free host logic):

- `DispatchPriority` ordering (`Low < Normal < High < Critical`).
- `DispatchStats` shape and default.
- `Dispatcher<N>` over `Producer<N>`: monotonic command ids, microsecond timestamp stamping,
  `dispatch_batch` with sequential ids, `dispatch_batch_prioritized` (stable sort, highest
  priority first), backpressure (blocking retry with 1 µs → 100 µs exponential backoff and a
  queue-full counter), peak queue depth, `get_stats` / `reset_stats`.
- Convenience constructors `create_add_command`, `create_add_batch`,
  `create_noop_command`, `create_noop_batch`.

Adapted:

- `dispatch` / `dispatch_batch` return the assigned command ids (`u32`) instead of
  `DispatchResult`. Gridclaw's SPSC ring has no completion channel, so completion-side stats
  (`commands_completed`, `commands_failed`, `total_latency_us`, `average_latency_us`)
  stay zero on the dispatcher side; completion is observed by the consumer (`Engine`).
- `dispatch_with_priority` accepts the priority and submits like `dispatch`, matching the
  original: its own comment says priority does not yet order single commands and that a full
  implementation would use multiple priority queues (there is no priority queue in the original).
- Backpressure retries until space frees (the original `submit_to_queue` also loops without a
  timeout). Batch commands are pushed one at a time, so a batch larger than the ring cannot
  deadlock; the original reserved whole-batch space and would block forever if
  `commands.len() > QUEUE_SIZE`.

Dropped as CUDA / GPU-only (not ported):

- `GpuDispatcher` and `AsyncGpuDispatcher` (`UnifiedBuffer<CommandQueueHost>`, tokio).
- `SpinLockDispatcher`, `LockFreeDispatcher` (raw `*mut CommandQueueHost`,
  `write_volatile`, GPU status signaling).
- `DispatchResult`, `calculate_batch_stats`, `wait_for_completion` and
  `DEFAULT_TIMEOUT_MS` — tied to GPU completion polling.
- `BenchmarkConfig`, `BenchmarkResult`, `benchmark_dispatch_to_execution` — measure GPU
  dispatch timing.
- `enable_batching` / `batch_size` / `set_batching` and `MAX_QUEUE_DEPTH` — verified by
  grep that these fields are set but never read by the original dispatch path.
- `PendingCommand` callback queue — CUDA-gated only.

## Spreadsheet bridge port notes

Ported from cudaclaw `src/spreadsheet_bridge.rs` into `src/bridge.rs` (pure logic, `std`
only, no `serde`):

- `CellRoot` + `CellRoot::record_access` (rolling 100-access window, hot = >50 accesses in
  the last 1000 ms) and `has_formula`.
- `DataPattern` with `recommended_fiber` / `needs_ramification`.
- `RamificationEvent` variants and `FiberAssessment`.
- `BridgeConfig` (same defaults) and `BridgeStats`.
- `SpreadsheetBridge`: `new` / `with_config`, `on_cell_edit`, `register_formula`,
  `clear_formula`, `on_bulk_update`, `tick` (edit-batch analysis + cool-down),
  `classify_pattern`, `compute_dependency_chain_length` (BFS), `assess_fiber_efficiency`,
  `compute_spawn_params`, `analyze_edit_batch`, `get_root`, `all_roots`, `hot_roots`,
  `ramified_roots`, `formula_roots`, `dependency_chain`, `dependents`, `grid_size`,
  `stats`.
- Helpers: `cell_key`, `parse_cell_key`, `now_epoch_ms`, `parse_formula_dependencies`
  (single refs, ranges, 2-D ranges), `col_letters_to_index`, `col_index_to_letters`
  (kept public), `compute_fiber_efficiency`, `pattern_name`.

Adapted:

- Cell values (the reference's `agent_grid.set_cell_value`) are now written through a
  `Machine` owned by the bridge, keyed by the row-major cell id `row * cols + col` — the
  same `get_index` layout the CUDA CRDT kernels use. `machine()` and `cell_value(row, col)`
  expose it.
- `register_formula` fixes a reference ordering bug: cudaclaw inserted the new dependency
  list before reading the "old" list, so reverse-dependency edges to deps dropped from an
  edited formula were never removed. gridclaw removes the old reverse edges first
  (`test_reverse_deps_cleared_when_formula_changes`). The old-formula lookup was also dead
  in the reference and is gone.
- `tick`'s cool-down loop collects keys instead of re-deriving them while iterating.
- `parse_formula_dependencies` guards the range branch on `max_rows > 0 && max_cols > 0`
  to avoid the reference's `max_rows - 1` underflow on a zero-sized grid.

Dropped as CUDA / runtime / binary-only (not ported):

- `serde` / `serde_json` derives, `BridgeReport`, `export_report` (JSON export to disk).
- `CellAgentGrid`, `GeometricTwinMap`, `FiberRegistry` (from `gpu_cell_agent` and
  `constraint_theory`, deferred/not in Phase 1); `agent_grid()` / `twin_map()` getters and
  the matching `set_cell_value`, `touch`, `assign_fiber`, `set_fiber_affinity` calls.
- CLI helpers `run_demo`, `show_status`, `parse_spreadsheet_args`,
  `print_spreadsheet_help`, `SpreadsheetCliAction` (binary/demo only).
- `FormulaChange` — declared in cudaclaw but never constructed anywhere.
- Unit tests `test_cli_parsing` and `test_export_report` (tested dropped CLI / serde
  export); replaced by `test_cell_edit_writes_machine`,
  `test_reverse_deps_cleared_when_formula_changes` and `test_hot_cell_detected`. All other
  bridge tests are adapted from the reference.

## CRDT notes (`src/crdt.rs`)

New code; cudaclaw has cell merge only in CUDA (`kernels/crdt_engine.cuh`,
`kernels/smart_crdt.cuh`). `crdt_write_cell` / `crdt_merge_conflict` are declared in
`kernels/crdt_functions.cuh` but never defined in the repo, so the port mirrors the
semantics that are actually visible: `compare_timestamps` (higher `timestamp` wins; on a
tie, higher `node_id` wins) and `merge_op`'s accept/reject rule.

- `LwwCell { value: f64, timestamp: u64, node_id: u32 }`, `LwwCell::outranks`.
- `CrdtState`: `set(cell, value, timestamp, node_id) -> bool` (true if it became the cell's
  state), `merge(&mut self, &CrdtState) -> usize` (number of cells changed),
  `get(cell) -> Option<f64>`, `get_cell(cell) -> Option<&LwwCell>`, `len`, `is_empty`,
  `cells() -> &HashMap<u32, LwwCell>`. Cells are keyed by `u32` cell id, matching
  `Machine`.
- Deliberate deviation: the kernels' `merge_op` overwrites on an exact
  `(timestamp, node_id)` tie (order-dependent if a node reuses a timestamp with a different
  value). gridclaw breaks the exact tie by comparing values with `f64::total_cmp` (higher
  wins), which makes `merge` a true join: commutative, associative and idempotent, so
  replicas merging the same updates always converge. Identical updates are no-ops.
- Not ported from the kernels: `CellState` (deleted/conflict/merged/pending/locked
  tombstones and conflict marking), the 32-byte cell layout / CAS spin loops, warp
  aggregation (`warp_aggregate_updates`), statistics counters and the dependency-graph
  recalculation kernels — those belong to the GPU execution tiers.


## Dependencies

No new dependencies: `std` only. `src/queue.rs` already provides the SPSC ring and is
unchanged.
