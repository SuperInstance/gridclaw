# Changelog

## Unreleased — on top of 0.2.1

Phase 2 steps 2–3: portable batch/lifecycle seam and canonical schema tests. `Cargo.toml` stays at
0.2.1 until a publish is decided; no GPU dependency, still `std` only.

- `Backend` gains defaulted `apply_batch(&mut [Command]) -> Vec<Outcome>` (per-command default)
  and `flush(&mut self)` (no-op default); existing backends keep compiling unchanged.
- `Engine<N, B>` adds a batched `drain` path: pops up to `batch_max` commands into an engine-owned
  buffer, calls `apply_batch` once, then falls back to `step`/`apply` for any remainder. The
  bound defaults to `QUEUE_SIZE` (1024), is clamped to the ring capacity `N`, and is configurable
  via `Engine::with_backend_and_batch_max` (`0` disables batching). Outcomes stay one-per-command
  in submission order; `processed()` and `drain()`'s return value are unchanged.
- New `tests/canonical_schema.rs`: pins the published 0..=9 `CommandType` numbering, rejects
  unknown ids, and asserts the 48-byte `Command` layout/offsets from `docs/PHASE2.md` §6. No
  numbering or layout changed.
- New `tests/batch_drain.rs` plus unit tests: order preservation vs `step`, mixed batch sizes,
  clamped bounds, a custom backend recording batch lengths, default `apply_batch` matching
  per-command behaviour, and `flush` default/override.
- `docs/PHASE2.md` §12 steps 2–3 marked landed (step 1 already answered in §13).
- 74 → 93 tests, std only, no dependencies.

## 0.2.1 — 2026-12-29

Republish from HEAD so the crate on crates.io matches the repository, plus the Phase 2 probe result.

- The published 0.2.0 tarball predated two commits and was missing `tests/ported_cudaclaw.rs` and
  `docs/PHASE2.md`, which the README links to. 0.2.1 is cut from HEAD and contains both.
- New `docs/PHASE2-FEASIBILITY.md`: cubecl 0.12.0-pre.4 does not build (cudarc 0.19.10 rejects
  CUDA 13.5; `pliron-llvm` is broken against LLVM 23), wgpu/naga is ruled out because WGSL has no
  `f64`, and cudarc 0.19.10 + an nvcc-precompiled SASS cubin works on Thor. PTX JIT does not:
  toolkit 13.5 emits PTX ISA 9.5, which driver 595.113 cannot JIT.
- `docs/PHASE2.md` gained a status update and §13 pointing at the probe result.
- No code changes: same 74 tests, `std` only, no dependencies.

## 0.2.0 — 2026-12-29

Phase 1: cudaclaw's CUDA-free host logic ported behind a backend trait.

- `Backend` trait; `Engine<N, B: Backend = Machine>` generic over the backend.
- `Dispatcher`: trimmed host-side dispatch (priority, batching, backpressure) over `Producer`/`Consumer`.
- `SpreadsheetBridge`: cell roots and formula tracking ported from cudaclaw.
- `CrdtState` / `LwwCell`: last-writer-wins cell merge (higher timestamp wins, higher node id breaks ties).
- Ported cudaclaw's CUDA-free tests as `tests/ported_cudaclaw.rs` (12 integration tests).
- 74 tests, std only, no dependencies.
- Phase 2 design doc (portable cubecl GPU backend, canonical command ABI): `docs/PHASE2.md`.

## 0.1.0 — 2026-12-29

Phase 0: 48-byte `Command` and `CommandType`, bounded lock-free SPSC ring
(`Producer`/`Consumer`), CPU `Machine` + `Engine`, 10 tests.
