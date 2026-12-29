# Changelog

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
