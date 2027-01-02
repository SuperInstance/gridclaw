# Phase 1 — porting cudaclaw's host logic

Status: **complete (0.2.0: 74 tests; 0.3.0: 93 tests = 66 unit + 12 ported + 15 regression)**.
Delivered: the `Backend` trait + generic `Engine`, the trimmed host-side `Dispatcher`, the
trimmed `SpreadsheetBridge`, the new LWW `crdt` module and the ported CUDA-free cudaclaw tests
(`tests/ported_cudaclaw.rs`). See "0.3.0 correctness updates" at the end for the changes since
the initial port.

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
- [x] Port the remaining non-CUDA cudaclaw unit tests (`tests/ported_cudaclaw.rs`, 12 tests).
- [x] Keep the 48-byte `Command` layout and `QUEUE_SIZE = 1024` invariants; the 49,192-byte
  figure is cudaclaw's C-ABI framing mirrored only by a test-local struct (DESIGN.md §6,
  `test_memory_alignment`).

## Dispatcher port notes

Ported (genuinely CUDA-free host logic):

- `DispatchPriority` ordering (`Low < Normal < High < Critical`).
- `DispatchStats` shape and default.
- `Dispatcher<N>` over `Producer<N>`: sequential (wrapping) dispatch ids returned to the
  caller, microsecond timestamp stamping from an injectable `Clock` (strictly increasing per
  dispatcher; 0.3.0), `dispatch_batch` with sequential ids, `dispatch_batch_prioritized`
  (stable sort, highest priority first), backpressure (blocking retry with 1 µs → 100 µs
  exponential backoff and a queue-full counter), peak queue depth, `get_stats` /
  `reset_stats`. 0.3.0: cell commands (`SetCellValue`, `SpreadsheetEdit`) keep their target
  `cmd.id`; non-cell commands are stamped with the dispatch id as in 0.2.0. `try_dispatch` /
  `try_dispatch_batch` are non-blocking, and blocking dispatch panics if the consumer was
  dropped instead of spinning forever.
- Convenience constructors `create_add_command`, `create_add_batch`,
  `create_noop_command`, `create_noop_batch`.

Adapted:

- `dispatch` / `dispatch_batch` return the assigned command ids (`u32`) instead of
  `DispatchResult`. Gridclaw's SPSC ring has no completion channel, so 0.3.0 removed the four
  always-zero completion-side stats fields (`commands_completed`, `commands_failed`,
  `total_latency_us`, `average_latency_us`); completion is observed by the consumer (`Engine`).
- `dispatch_with_priority` accepts the priority and submits like `dispatch`, matching the
  original: its own comment says priority does not yet order single commands and that a full
  implementation would use multiple priority queues (there is no priority queue in the original).
- Backpressure retries until space frees (the original `submit_to_queue` also loops without a
  timeout). Batch commands are pushed one at a time, so a batch larger than the ring cannot
  deadlock; the original reserved whole-batch space and would block forever if
  `commands.len() > QUEUE_SIZE`. 0.3.0: the retry loop detects a dropped `Consumer` (ring
  closed flag) and panics with a clear message instead of spinning; `try_dispatch` returns
  `Err(cmd)` for full or closed rings without consuming a dispatch id.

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


## Ported cudaclaw tests (`tests/ported_cudaclaw.rs`)

12 integration tests adapted from cudaclaw's `tests/unit_tests.rs` and the CUDA-free parts
of `tests/integration_test.rs`. No new dependencies.

From `tests/unit_tests.rs` (nine placeholder tests expanded into real checks over the
gridclaw API):

- `test_command_creation` — `Command::new`, builder fields, dispatcher constructors.
- `test_command_validation` — pins host `CommandType` discriminants 0..=9; unknown wire
  values return `None` rather than `NoOp`.
- `test_queue_operations` — bounded SPSC push/pop, full-ring rejection, wraparound FIFO.
- `test_state_transitions` — `Machine` outcomes (`NoOp`/`Value`/`Cell`/`Unsupported`)
  and `Engine` `step`/`processed` transitions.
- `test_error_codes` — gridclaw has no numeric error-code table, so adapted to the two
  real failure paths: unknown command ids are reported via `Outcome::Unsupported`, and a
  full ring returns the command intact (`Err(cmd)`) instead of dropping it.
- `test_timestamp_generation` — dispatcher stamps nonzero microsecond timestamps that
  never move backwards, including across batch submission.
- `test_batch_operations` — `create_add_batch`/`create_noop_batch`, prioritized batch
  dispatch, and end-to-end `Engine` execution in priority order.
- `test_memory_alignment` — primitive alignment, plus the 48-byte host `Command` size,
  alignment and field offsets (0/4/8/16/24/32/40), and the cudaclaw 49,192-byte queue
  framing invariant (`QUEUE_SIZE = 1024` × 48-byte commands + 40 metadata bytes, via a
  test-local `repr(C, packed(8))` mirror). This pins DESIGN.md §6 without adding a C ABI.
- `test_serialization` — no serde in the crate, so "serialization" is the raw 48-byte
  representation: copy out/in and compare fields and little-endian field bytes.

From `tests/integration_test.rs` (CUDA-free portions):

- Ported `LatencyResult`, `analyze_latencies` and `print_latency_results`. Adaptation:
  sort with `f64::total_cmp` so a NaN sample cannot panic, and clamp percentile indices
  for small sample counts.
- `test_cell_update_latency` — the original measured a mocked GPU executor with
  `wait_for_completion`; adapted to the CPU reference path (`Dispatcher::dispatch` +
  `Engine::step`), checking the final cell value and the latency sample invariants. The
  original's 10 µs GPU target is reported but only enforced as a loose 1 ms sanity bound
  on the CPU path.
- `test_concurrent_updates` — 4 threads × 100 cell updates, each owning its own ring,
  dispatcher, engine and cell map (as the original gave each thread its own executor);
  each thread checks its final cell value and analyzes its latencies.
- Added `test_bridge_engine_and_crdt_agree_on_row_major_cells` (not in the reference) to
  exercise `SpreadsheetBridge`, `Engine`/`Machine` and `CrdtState` together on the
  shared row-major `row * cols + col` cell index, including stale-write rejection and
  merge idempotence.

Skipped as CUDA/GPU-only:

- `test_adaptive_polling` and `test_polling_strategies_comparison` — they exercise
  `KernelVariant::{Spin, Adaptive, Timed}` GPU persistent-kernel polling strategies.
  gridclaw's CPU `Engine` is host-pulled (`step`/`drain`) with no adaptive/timed
  polling; the replacement batching model is in `docs/PHASE2.md`.
- The `MockExecutor` / `MockCommand` / `MockStats` / `KernelVariant` scaffolding and the
  `#[ignore]` gates (which existed only because the reference needed CUDA hardware). The
  adapted tests are real CPU tests and run by default.
- The reference's `MockExecutor::wait_for_completion` / `get_stats` completion-polling
  API and `total_cycles`/`idle_cycles` measurement (left zero, as in the reference).

## Dependencies

No new dependencies: `std` only. `src/queue.rs` provides the SPSC ring (0.3.0 adds the
consumer-drop close flag).

## 0.3.0 correctness updates (T1)

Applied in a working copy per the 0.2.0 baseline audit; `Command` layout, enum numbering and
`QUEUE_SIZE` are unchanged and dependencies remain zero.

- **B1:** `Dispatcher` preserves `cmd.id` for `SetCellValue`/`SpreadsheetEdit`; returns the
  dispatch sequence id from `dispatch`/`dispatch_batch`/`try_dispatch`. Four ported tests that
  asserted the old clobbering were rewritten to assert correct addressing.
- **B2:** `Clock` trait + `SystemClock` (default) + `LogicalClock`; `Dispatcher::with_clock`
  injects a clock; timestamps are strictly increasing per dispatcher (non-decreasing at
  `u64::MAX`), stamped before backpressure sleep.
- **B3:** `Consumer::drop` closes the ring; `Producer::is_closed`, `push` returns `Err(cmd)`
  when closed; `try_dispatch`/`try_dispatch_batch`/`is_closed`; blocking dispatch panics if
  the consumer was dropped.
- **B4:** `col_letters_to_index` returns `Option<u32>` with checked arithmetic;
  `col_index_to_letters` uses `u64` internally so `u32::MAX` works.
- **B5:** `analyze_edit_batch` computes spans/area in `u64`/`u128` (no overflow).
- **B8:** `cell_index` returns `Option<u32>` with bounds + checked arithmetic; out-of-grid
  edits are ignored and `cell_value` returns `None`; no aliasing/saturating collisions.
- Docs: DESIGN §6 queue-size framing corrected; PHASE2 §5 line ref and §9 bridge contract
  corrected; README/CHANGELOG test counts updated; 4 clippy style warnings fixed.
- Tests: 93 total (66 unit + 12 ported + 15 `t1_regressions`), 0 doctests; clippy and doc
  clean with `-D warnings` in debug and release. Not addressed here: B6, B7, B9, B10, B11,
  R5, R6.
