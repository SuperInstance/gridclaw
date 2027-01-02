# Phase 2 — portable GPU backend (design)

Status: **design only**. No GPU dependency or implementation lands in this slice; the default
build stays `std`-only. Everything about cubecl's API below that is not marked verified is
**unverified** and must be proven by a spike before it is relied on.

**Update (2026-12-29):** the spike has been run — see [PHASE2-FEASIBILITY.md](PHASE2-FEASIBILITY.md).
cubecl 0.12.0-pre.4 does not build (cudarc rejects CUDA 13.5; pliron-llvm is broken against
LLVM 23), and wgpu is ruled out because WGSL has no `f64`. The first GPU backend should be
cudarc 0.19.10 + an nvcc-precompiled SASS cubin, with the portable seam landed in pure Rust
first. Read §13 before relying on anything below about cubecl.

**Landed (2026-12-29):** §12 steps 2–3 are implemented in pure Rust — the defaulted
`Backend::apply_batch` / `Backend::flush` hooks, the batched `Engine::drain` path
(`Engine::with_backend_and_batch_max`, default `QUEUE_SIZE`, clamped to ring capacity), and the
canonical schema tests. The default build stays `std`-only with no dependencies. Steps 4–6
(staging encoder/decoder, GPU backend, conformance) are not started.

## 1. Goal and non-goals

Goal: a second `Backend` implementation for gridclaw that runs the same command semantics as the
CPU reference on a portable GPU stack — kernels written once, executed on CUDA/Vulkan/Metal via
[cubecl](https://crates.io/crates/cubecl) 0.12 / `cubecl-cuda` (candidate) — without a persistent
kernel, unified memory, or the broken C ABI shared by cudaclaw.

Non-goals for Phase 2:

- CUDA-only extras (`cudarc`, NVML metrics): Phase 3, feature-gated.
- Making the core crate depend on a GPU stack by default.
- Changing the 48-byte `Command` size, the 1024-slot `QUEUE_SIZE`, or the published 0..=9
  `CommandType` numbering (DESIGN.md §6).
- Formula evaluation on the GPU. `SpreadsheetBridge` stays host-side and emits commands.

## 2. What gridclaw provides today (grounded)

- `src/command.rs`: `#[repr(C)] Command` = 48 bytes (`cmd_type: u32`, `id: u32`,
  `timestamp: u64`, `data_a: f64`, `data_b: f64`, `result: f64`, `batch_data: u64`);
  `CommandType` = `NoOp=0 .. SpreadsheetEdit=9`; `CommandType::from_u32` returns `Option`
  (unknown ids are never silently `NoOp`); `QUEUE_SIZE = 1024`.
- `src/queue.rs`: bounded SPSC ring `Producer<N>`/`Consumer<N>` over an `Arc` of atomic
  head/tail indices and `Command` slots. Push/pop only; no completion channel, no GPU visibility.
- `src/machine.rs`: `Backend` trait with `fn apply(&mut self, cmd: &mut Command) -> Outcome`;
  `Outcome::{Value(f64), Cell { id, value }, NoOp, Unsupported(u32)}`; `Machine` (CPU reference
  `HashMap<u32, f64>`); `Engine<N, B: Backend = Machine>` with `step()`, `drain()`,
  `processed()`, `with_backend`.
- `src/dispatcher.rs`: host-side `Dispatcher<N, C = SystemClock>` over `Producer<N>`:
  returns a sequential dispatch `id`, stamps a per-dispatcher strictly increasing microsecond
  `timestamp` from an injectable `Clock`, batch submission, stable priority ordering for
  batches, backpressure retry with closed-consumer detection, non-blocking `try_dispatch`.
  0.3.0: cell commands (`SetCellValue`, `SpreadsheetEdit`) keep their target `cmd.id`; other
  commands receive the dispatch id in `cmd.id`.
- `src/crdt.rs`: `CrdtState`/`LwwCell` LWW merge keyed by `u32` cell id; higher `timestamp`,
  then higher `node_id`, then higher value by `f64::total_cmp` (gridclaw's deliberate
  order-independent tie-break); `set`/`merge`/`get`/`cells`.
- `src/bridge.rs`: `SpreadsheetBridge` is metadata + dependency tracking only (no formula
  evaluation/recalculation); it writes cell values into its own `Machine` keyed by
  bounds-checked row-major `row * cols + col` — the same index `smart_crdt.cuh:92` uses
  (`get_index`). Out-of-grid edits are ignored.

## 3. Verified cudaclaw facts Phase 2 must fix

All checked on 2026-12-28/29 in `/home/caseydigennaro/cartography-verify/cudaclaw`:

1. **Two incompatible command vocabularies.** Host `src/cuda_claw.rs:10-20` numbers
   `NoOp=0, Add=1, Subtract=2, Multiply=3, Divide=4, MatrixMultiply=5, MemoryCopy=6, Custom=7,
   SetCellValue=8, SpreadsheetEdit=9`. `kernels/shared_types.h:39-44` numbers
   `NOOP=0, EDIT_CELL=1, SYNC_CRDT=2, SHUTDOWN=3`. A host `Add` (1) arrives as `EDIT_CELL` (1).
2. **Two incompatible command layouts.** Host `src/cuda_claw.rs:47-56` uses `f64 data_a`,
   `data_b`, `result` at offsets 16/24/32 and `batch_data: u64` at 40.
   `kernels/shared_types.h:54-67` (`#pragma pack(push, 4)`) uses `float data_a`@16,
   `data_b`@20, `result`@24, `batch_data: u64`@28, `batch_count`@36, `_padding`@40,
   `result_code`@44. Both total 48 bytes; only `cmd_type`/`id`/`timestamp` line up.
3. **`node_id` has no channel on the host.** `kernels/executor.cu:479` reads
   `uint32_t node_id = cmd_rcode;` where `cmd_rcode = cmd.result_code` (`executor.cu:389`),
   but the Rust `Command` has no `result_code` field at all.
4. **The kernel's edit is a 32-cell burst, not one edit.** `kernels/executor.cu:83-110`
   (`smartcrdt_edit_cell`) has every lane write `cell_id + lane_id` with the same value.
   `Machine::apply` writes only `cmd.id`. The burst is a kernel artifact and must not be
   reproduced; batching (below) is where parallelism belongs.
5. **Persistent single-warp spin loop.** `kernels/executor.cu:300-600` launches one block, uses
   only warp 0, loops `while (true)` (`:339`), polls `queue->head`/`tail` through unified
   memory with `__threadfence_system()` (`:365`, `:553`), sleeps 100 ns when idle
   (`:431`), broadcasts each command field with `__shfl_sync` (`:399-453`), and exits on
   `is_running == false` or an in-band `SHUTDOWN` command. One command is processed per loop
   iteration; there is no batch path despite the `batch_data`/`batch_count` fields.
6. **Reference header drift inside cudaclaw itself.** `kernels/lock_free_queue.cuh:109,112`
   references `queue->commands` and `queue->commands_popped`, which do not exist in
   `shared_types.h` (fields are `buffer`, `commands_sent`, `commands_processed`). The
   commented offset checks in `shared_types.h:148-150` claim `head`@48992, `tail`@48996,
   `is_running`@49000, which does not match the 49,192-byte struct declaration
   (`static_assert` at `:132`). `kernels/crdt_functions.cuh` declares
   `crdt_write_cell`/`crdt_merge_conflict`/`crdt_read_cell`/`crdt_delete_cell` that are
   never defined. `kernels/executor.cu:485-493` disables recalculation because
   `warp_recalculate_cells` corrupts values.
7. **LWW merge differs from gridclaw's CRDT choice.** `kernels/smart_crdt.cuh:117-127` uses
   `(timestamp, node_id)`; `merge_op` (`:166-230`) spins up to 1000 rounds of CAS on a
   32-byte cell (`:33-43`). gridclaw's `CrdtState` adds a value tie-break and is the reference.

## 4. Candidate stack and isolation (partly unverified)

Verified on crates.io on 2026-12-29: `cubecl` and `cubecl-cuda` both have
`max_version = newest_version = 0.12.0-pre.4` and `default_version = max_stable_version =
0.11.4`. So "cubecl 0.12" is currently a pre-release line, not a stable release. **Unverified**:
cubecl's concrete types for runtime/client, tensor handles, element traits, kernel launch,
buffer copies, and whether `f64` and atomics/CAS are available on every backend. Nothing in this
document should be read as a compiled API contract until a Phase 2 spike pins an exact version
and records what compiled.

Isolation: keep the default `gridclaw` build dependency-free. The implementation should live in
either a feature-gated module (`gpu-cubecl`) or, preferably, a separate workspace/binary crate
(e.g. `gridclaw-cubecl`) that depends on `gridclaw` and `cubecl`. A separate crate keeps
`Cargo.lock`, build times and the published core crate free of GPU dependencies; the
`Backend` trait is the seam, so no core API change is needed beyond the additive default
method in §5.

## 5. Backend trait evolution

Current trait (`src/machine.rs:27-33`):

```rust
pub trait Backend {
    fn apply(&mut self, cmd: &mut Command) -> Outcome;
}
```

Phase 2 adds batch and lifecycle hooks **with defaults**, so `Machine` and any existing
`Backend` keep working unchanged:

```rust
pub trait Backend {
    fn apply(&mut self, cmd: &mut Command) -> Outcome;

    /// Apply a drained batch in submission order. Default keeps per-command semantics.
    fn apply_batch(&mut self, cmds: &mut [Command]) -> Vec<Outcome> {
        cmds.iter_mut().map(|c| self.apply(c)).collect()
    }

    /// Finish any deferred device work before results are observed.
    fn flush(&mut self) {}
}
```

- `Engine::drain` grows a batched path: pop up to `BATCH_MAX` (proposed: `QUEUE_SIZE` = 1024,
  configurable via a constructor, never exceeding the ring) into a caller-owned `Vec<Command>`
  (or fixed array) and call `backend.apply_batch(&mut batch)` once, then fall back to the
  existing per-command `step`/`apply` for the remainder. Outcomes stay one-per-command and in
  submission order, so `processed()` and existing tests are unchanged. `Engine::drain` returns
  the number of commands run, as today.
- GPU backends implement `apply` by submitting a batch of one, and `apply_batch` with real
  staging/launch. `flush` lets the backend wait for the last batch; `Machine` uses the default
  no-op.
- The trait stays infallible in this slice: device allocation/launch failures surface as
  `Outcome::Unsupported(cmd.cmd_type)` only if that is acceptable, otherwise a follow-up adds
  `Backend::init(&GridDescriptor) -> Result<(), BackendError>`. **Unverified / open**: the
  error model for a GPU backend (panic vs `Result`) should be decided in the spike; the default
  CPU API must not change.

**Landed (2026-12-29).** Implemented in `src/machine.rs`: the constructor is
`Engine::with_backend_and_batch_max(consumer, backend, bound)` (`with_backend` uses
`QUEUE_SIZE`; the bound is clamped to the ring capacity `N`, and `0` disables batching so
everything takes the per-command path). `Engine::drain` pops up to the bound into an
engine-owned reusable `Vec<Command>`, calls `apply_batch` once, then runs any remainder through
`step`/`apply`. `apply_batch` must return one `Outcome` per command (debug-asserted);
`processed()` counts both paths. `flush` exists with a no-op default; `Engine` does not call it
automatically, so a backend with deferred work is flushed explicitly via
`engine.backend_mut().flush()`.

## 6. Canonical command enum and layout (fixes DESIGN.md §2)

The fix is one canonical schema owned by Rust (`src/command.rs`), with no C header and no
`memcpy` of the 48-byte record across an ABI boundary. Cubecl kernels are generated from Rust
and receive decoded scalars/arrays, not a shared C struct.

**Enum.** Keep gridclaw's published host numbering as canonical:

| value | canonical `CommandType` | cudaclaw CUDA meaning (retired) |
|---|---|---|
| 0 | `NoOp` | `NOOP` |
| 1 | `Add` | `EDIT_CELL` (collision — must never be sent as 1 to a legacy kernel) |
| 2 | `Subtract` | `SYNC_CRDT` |
| 3 | `Multiply` | `SHUTDOWN` |
| 4 | `Divide` | — |
| 5 | `MatrixMultiply` | — |
| 6 | `MemoryCopy` | — |
| 7 | `Custom` | — |
| 8 | `SetCellValue` | — |
| 9 | `SpreadsheetEdit` | — |

- Do **not** reuse values 10+ for lifecycle commands. `SHUTDOWN` and `SYNC_CRDT` become
  host/backend lifecycle calls (`flush`, backend `drop`, and an explicit
  `CrdtState`-to-backend `sync` entry point) rather than in-band queue records. This avoids a
  second meaning for `data_a`/`id` and preserves `from_u32(10) == None` and the existing
  `type_round_trip` test.
- `CommandType::from_u32` remains the only wire decoder; unknown values decode to `None` and
  `Machine` reports `Outcome::Unsupported(raw)`. The backend's staging decoder must use the same
  `from_u32` so there is one enum, not two.
- The CUDA header's `EDIT_CELL`/`SYNC_CRDT`/`SHUTDOWN` names are retired with
  `kernels/shared_types.h`; if legacy interop is ever needed it goes through an explicit adapter
  that translates both the enum and the layout (documented, tested, not a shared header).

**Layout.** The host `Command` stays exactly 48 bytes with the existing offsets
(`cmd_type`@0, `id`@4, `timestamp`@8, `data_a`@16, `data_b`@24, `result`@32,
`batch_data`@40), pinned by `tests/ported_cudaclaw.rs::test_memory_alignment`. Semantic
cleanup happens in how the staging layer decodes fields, not by changing the struct:

- **Values are `f64`.** `data_a`, `data_b`, `result` are 64-bit IEEE floats everywhere. The
  cudaclaw header's `float` fields silently narrowed host `f64`s; Phase 2 must not. If a
  selected cubecl backend lacks `f64` (unverified), the backend must reject arithmetic/cell
  commands with an explicit unsupported outcome/init error rather than silently truncate. A
  future opt-in `f32` mode would be a separate, documented backend setting, not a layout change.
- **`batch_data` is reserved.** It stays 0 in canonical phase-2 usage. Batch membership and
  batch counts live in the host staging batch descriptor (a `BatchHeader`/slice length), not in
  the 48-byte record. Pointers are never packed into a command field.
- **`node_id` is backend session state.** Since the canonical 48-byte `Command` has no
  `result_code` field, the CRDT node id is configured on the backend/CRDT session (e.g.
  `GpuBackend::with_node_id`), with `timestamp` still per command. This replaces cudaclaw's
  read of an unpopulated `result_code`.
- **Timestamp units** are documented as the dispatcher's microsecond clock for ordering and as
  the LWW key for CRDT operations; `CrdtState` tie-breaking (value `total_cmp` after timestamp
  and node) is the GPU reference rule too.
- **No generated C header.** If a schema artifact is wanted later, generate it from the Rust
  definition and test round-trip/offset parity in the build; do not hand-maintain
  `shared_types.h`.

**Landed (2026-12-29).** Canonical schema tests live in `tests/canonical_schema.rs`: the
published 0..=9 `CommandType` table, unknown-id rejection above 9 (and large ids), `Command`
construction/decoding through `CommandType::from_u32`, the 48-byte size/align and field offsets,
and a byte-range check for each field. `src/command.rs` numbering and layout are unchanged;
nothing in `src/` or the tests relied on cudaclaw's retired CUDA numbering.

## 7. Batching and host→device staging

The engine is a command queue plus batches, not a device spin loop. One batch lifecycle:

1. **Drain.** The engine (host thread) pops up to `BATCH_MAX` commands from the SPSC
   `Consumer<N>` into a host batch buffer. If the ring is empty, the engine sleeps/yields and
   polls again; there is no device-side poll. (A short coalescing window is an optional future
   tuning knob; v1 launches as soon as at least one command is available.)
2. **Decode to SoA.** Convert the 48-byte AoS records into typed, contiguous staging arrays:
   `cmd_type: Vec<u32>`, `id: Vec<u32>`, `timestamp: Vec<u64>`, `data_a: Vec<f64>`,
   `data_b: Vec<f64>`, plus `result: Vec<f64>` for write-back. Packed `Command` imports do not
   map efficiently to cubecl array arguments; SoA also lets each kernel take only the arrays it
   needs. Unknown `cmd_type` values are rejected here (mapped to `Outcome::Unsupported`) before
   any upload.
3. **Upload (H2D).** Copy the needed arrays into device buffers in one set of transfers per
   batch. This replaces unified-memory zero-copy: host and device no longer share the ring.
4. **Launch.** Run one or more cubecl kernels per batch, depending on which command groups are
   present:
   - arithmetic (`Add`/`Subtract`/`Multiply`/`Divide`): elementwise map over the batch slice,
     writing `result`;
   - cell write (`SetCellValue`/`SpreadsheetEdit`): gather/scatter into the GPU cell buffer keyed
     by row-major cell id, one cell per command (no cudaclaw 32-lane burst);
   - CRDT merge/sync: a dedicated merge pass using the same LWW rule as `CrdtState`
     (timestamp → node id → value `total_cmp`); whether this uses device atomics/CAS in cubecl is
     **unverified** — the fallback is deterministic partitioned ownership plus a merge pass, and
     the kernel must still match `CrdtState` results.
   Ordering: commands in a batch are decoded and applied in submission order. For operations that
   touch the same cell, Phase 2 must explicitly choose and test one rule: ordered last-write-wins
   (matching `Machine` today) or CRDT LWW (matching `CrdtState`). The reference is `Machine`
   for `SetCellValue`/`SpreadsheetEdit` and `CrdtState` for explicit merges; the spike must
   confirm the GPU path reproduces the chosen CPU result for conflicting timestamps, including
   the tie-break.
5. **Download (D2H) and map back.** Copy `result` and any changed cell values back; fill each
   input `Command::result`, produce `Vec<Outcome>` in submission order, and apply the same cell
   map / CRDT state snapshot the CPU reference would hold.
6. **Complete.** `apply_batch` returns; `flush` waits for outstanding device work. Batches are
   synchronous per batch in v1; double-buffered overlap is future tuning and must not change
   observable semantics.

Backpressure: the ring remains the bounded queue between producer and engine. If the GPU is
slower than the producer, `Dispatcher`'s existing backpressure loop blocks the producer; the
engine drains at most `BATCH_MAX` per call so a slow device cannot grow host memory unboundedly.

## 8. Dropping the persistent-kernel spin loop

Removed with the cudaclaw kernel:

- single-block/warp-0 `persistent_worker` (`executor.cu:300`), its `while (true)` (`:339`),
  `__threadfence_system()` polling over PCIe (`:365`), `__nanosleep(100ns)` idle loop
  (`:431`), and `__shfl_sync` command broadcast (`:399-453`);
- unified-memory `CommandQueue` / `CommandQueueHost` and volatile head/tail indices;
- `is_running` flag, `init_command_queue`/`start_persistent_worker`/
  `stop_persistent_worker` helper kernels, and the in-band `SHUTDOWN` command;
- the 100 ns idle-poll latency trick and the `warp` command broadcast.

Replaced by: host-driven queue drain + batch staging + kernel launch per batch (§7). The engine
thread polls the host ring (sleep/yield when empty, matching the CPU `Engine::drain` loop);
shutdown is backend `flush`/drop, not a queue command. What is lost is sub-microsecond
dispatch-to-execution latency and persistent device occupancy; what is gained is portability
across cubecl backends, batching amortised over uploads/launches, and no PCIe-visible shared
structs. Latency figures must be measured in the Phase 2 spike; no target is claimed here.

## 9. What stays CPU-reference

- `Machine` stays the reference `Backend` and the default; every GPU result must match it for
  arithmetic and cell writes (bit-exact where verified; otherwise a documented ULP tolerance for
  ops like division across devices — **unverified** until measured).
- `CrdtState`/`LwwCell` stays the merge reference; the GPU merge path must match its
  commutative/associative/idempotent results including the value tie-break.
- `SpreadsheetBridge` (formula graphs, roots, hotness, ramification events) stays CPU-only
  and is metadata-only: it applies `Command`s internally to its own `Machine`
  (`machine()` / `cell_value()`), does not evaluate formulas or recalculate dependents, and
  does not emit commands to an external queue/`Backend`. `Dispatcher`, `queue`,
  `command` remain `std`-only.
- The default build (`cargo test`, no features) must remain dependency-free. Conformance tests
  live in the GPU crate/feature and are skipped when no GPU backend/device is available; the CPU
  suite is the oracle.

## 10. Function-loss table update (supersedes DESIGN.md §5 where they differ)

| capability in cudaclaw | Phase 2 replacement | what is lost |
|---|---|---|
| persistent single-warp kernel polling a unified-memory queue | host `Engine` drains the SPSC ring in batches and launches cubecl kernels per batch | sub-microsecond dispatch-to-execution latency, persistent device occupancy, warp-shuffle command broadcast; latency becomes launch+copy bound and must be measured |
| unified memory zero-copy `CommandQueue` (48-byte shared structs, volatile head/tail) | host `Command` + explicit SoA staging (H2D) and read-back (D2H) per batch | zero-copy host/device sharing and cross-PCIe direct polling; adds a copy step amortised by batching |
| warp intrinsics (`__shfl_sync`, `__ballot_sync`, lane-0 broadcast) | cubecl data-parallel kernels over batch arrays (exact intrinsics/atomics unverified) | warp-mask/lane-specific tricks and 32-lane command broadcast; algorithms must not assume a warp size |
| `EDIT_CELL` 32-lane adjacent-cell burst | one command = one cell update on the canonical cell id | the burst was a defect, not a feature: adjacent cells no longer receive the same value spuriously |
| in-band `SHUTDOWN` + `is_running` | backend `flush` / drop | nothing functionally; lifecycle is no longer a queue record |
| hand-maintained C ABI (`shared_types.h` enum + packed struct, `result_code` node id) | one canonical Rust enum/layout (`src/command.rs`) + explicit staging decoder; node id in backend session | the illusion of zero-copy C interop and any external C consumer of the old header; legacy interop needs an explicit adapter |
| `float` fields in the kernel header | `f64` end-to-end; backend rejects rather than silently narrowing (unverified backend support) | potential 2× bandwidth vs `f32`; no precision truncation |
| NVRTC JIT / PTX templates | precompiled cubecl kernels per backend | runtime code specialization by unroll factor/template |
| NVML metrics | optional `gpu-metrics` feature (Phase 3) | nothing when the feature is off |
| `cust` 0.3.2 | cubecl / cubecl-cuda (candidate) in Phase 2; optional `cudarc` in Phase 3 | the existing `cust` binding (which cannot build today) |
| 32-byte CRDT cell CAS spin (`smart_crdt.cuh`) | Phase 2 CRDT merge kernel/partition matching `CrdtState` (atomics availability unverified) | the CAS spin-loop implementation detail; semantics move to the tested CPU reference rule |

## 11. Unverified claims and open questions

- cubecl 0.12 is a pre-release at the time of writing (0.12.0-pre.4; stable is 0.11.4). The
  exact version to pin, its runtime/client/handle types, kernel attribute macros, and launch
  APIs are unverified; a spike must compile a trivial add kernel before this design is treated
  as implementable.
- `f64` support per cubecl backend (CUDA yes in hardware; whether cubecl exposes it everywhere
  is unverified) and whether absent-`f64` backends can be detected at init.
- Atomics/compare-exchange availability in cubecl for a parallel CRDT merge, and the cost of
  device-side LWW versus a host merge fallback.
- Numeric conformance: whether GPU add/sub/mul/div are bit-exact with the CPU `Machine` (CUDA
  division rounding flags may differ); the conformance tolerance policy is not yet fixed.
- Batch size `BATCH_MAX`, coalescing window, and double-buffering need benchmarks on real
  hardware; no throughput or latency numbers are claimed here.
- Error handling model for backend init/upload/launch (infallible `Outcome::Unsupported` vs
  `Result`) is unresolved; the CPU API stays unchanged either way.
- Whether the implementation is a feature in `gridclaw` or a sibling crate: recommended sibling
  crate to keep the core dependency-free; confirm before coding.
- `CommandType` numbering and 48-byte layout cannot change without a breaking release; §6 keeps
  both. Any future need for per-command `node_id` or batch metadata must be solved by a
  versioned canonical schema, not by repurposing fields silently.

## 12. Phase 2 implementation checklist (proposed, in order)

1. [x] Spike: pin cubecl/cubecl-cuda pre-release, compile an add kernel, verify `f64` arrays and
   copy/launch APIs; record exact versions and any API gaps in this doc.
   *Done, answered negatively: cubecl 0.12.0-pre.4 does not build; see §13 and
   [PHASE2-FEASIBILITY.md](PHASE2-FEASIBILITY.md).*
2. [x] Extend `Backend` with default `apply_batch`/`flush` and add `Engine` batch draining;
   keep all 74 current tests green and the default build `std`-only.
   *Landed 2026-12-29 (`src/machine.rs`, `tests/batch_drain.rs`). The 74 pre-existing tests stay
   green; 7 unit and 7 integration tests cover the batched path. Still `std`-only, no deps.*
3. [x] Add the canonical schema tests (layout/offset already in `tests/ported_cudaclaw.rs`; add
   enum-mapping/decoding tests) and remove any reliance on cudaclaw's CUDA numbering.
   *Landed 2026-12-29 (`tests/canonical_schema.rs`): canonical 0..=9 numbering, unknown-id
   rejection, and 48-byte layout/offset assertions. No numbering changed; nothing relied on the
   retired CUDA numbering.*
4. [ ] Implement the staging encoder/decoder (SoA, `f64`, node id in session) and a GPU backend
   behind the sibling crate/feature.
5. [ ] Port arithmetic kernels, then cell write (one cell per command), then CRDT merge; add CPU-vs-
   GPU conformance tests against `Machine`/`CrdtState` with conflict cases and tie-breaks.
6. [ ] Add a batch benchmark and replace this doc's performance unknowns with measured numbers;
   finalize the function-loss table.
7. [ ] Non-CUDA backends (wgpu/naga) remain out of scope unless the cubecl spike shows a portability
   blocker.

## 13. Feasibility result (2026-12-29)

The §12 step 1 spike was run on the fleet's Thor (sm_110a, driver 595.113, nvcc 13.5.79). Full
record: [PHASE2-FEASIBILITY.md](PHASE2-FEASIBILITY.md). Summary of what it changes here:

- **cubecl is out for now.** `cubecl-cuda 0.12.0-pre.4` does not build: its `cudarc 0.19.10`
  rejects CUDA toolkit 13.5 in `build.rs`, and `pliron-llvm 0.20.0` imports `llvm_sys` symbols
  that LLVM 23 removed. Both verified by building. Stable `cubecl 0.11.4` was not probed.
- **The first GPU backend is cudarc 0.19.10 + a precompiled SASS cubin**, which does build and
  launch on Thor (needs `CUDARC_CUDA_VERSION=13040` at build time). f64 arithmetic through that
  path was bit-exact with the host.
- **PTX JIT is unavailable on this box.** Toolkit 13.5 emits PTX ISA 9.5; driver 595.113 returns
  `CUDA_ERROR_UNSUPPORTED_PTX_VERSION`. Kernels must be compiled to `sm_110a` SASS at build time.
- **wgpu/naga stays out of scope permanently for the f64 payload**, not conditionally: WGSL has
  no `f64` scalar.
- The portable seam (step 2: `apply_batch`/`flush` defaults, canonical ABI, conformance harness)
  is unaffected and should land first, in pure Rust, with no GPU dependency.
