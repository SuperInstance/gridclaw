# Phase 1 — porting cudaclaw's host logic

Status: **in progress**. This slice delivers the `Backend` trait + a generic `Engine` and the
trimmed host-side `Dispatcher`. Spreadsheet bridge, CRDT and the remaining ported tests are
still open (see checklist).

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
- [ ] `src/spreadsheet_bridge.rs` → `SpreadsheetBridge` over `Machine`.
- [ ] `src/crdt.rs` LWW cell merge (new code, `kernels/crdt_engine.cuh` semantics).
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

## Dependencies

No new dependencies: `std` only. `src/queue.rs` already provides the SPSC ring and is
unchanged.
