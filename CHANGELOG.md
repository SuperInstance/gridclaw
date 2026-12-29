# Changelog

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
