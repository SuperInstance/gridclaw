# gridclaw

**gridclaw** is the pure-Rust successor to [cudaclaw](https://github.com/SuperInstance/cudaclaw).
Where cudaclaw is a CUDA-coupled persistent-kernel worker whose CUDA path cannot build today
(see [docs/DESIGN.md](docs/DESIGN.md) for the verified list), gridclaw keeps the same job — a
command queue feeding a cell grid — and does it in Rust first: no CUDA, no native libraries, no
build script.

The name: **grid** is the cell grid the engine dispatches commands over, and **claw** is the
worker that holds on to it — carried over from cudaclaw so the lineage is obvious.

## Status: Phase 1 — host logic ported, 93 tests

| piece | state |
|---|---|
| `command` — 48-byte `Command`, `CommandType` | done (Phase 0) |
| `queue` — bounded lock-free SPSC ring, pure `std` (acquire/release) | done (Phase 0) |
| `machine` — CPU execution over a cell map, `Backend` trait, generic `Engine<N, B>` | done (Phase 0/1) |
| `dispatcher` — trimmed host-side dispatch (priority, batch, backpressure) | done (Phase 1) |
| `bridge` — `SpreadsheetBridge`: cell roots and formula tracking | done (Phase 1) |
| `crdt` — LWW cell merge with timestamp and node tie-break | done (Phase 1) |
| portable seam — default `apply_batch`/`flush`, batched `Engine::drain`, canonical schema tests | done (Phase 2 steps 2–3) |
| portable GPU backend | Phase 2 — design in [docs/PHASE2.md](docs/PHASE2.md); probe result in [docs/PHASE2-FEASIBILITY.md](docs/PHASE2-FEASIBILITY.md) (cubecl does not build today; cudarc + SASS cubin is the first backend) |
| CUDA extras (cudarc), optional | Phase 3 |

## Quick start

```rust
use gridclaw::{bounded, Command, CommandType, Engine};

let (mut tx, rx) = bounded::<16>();
tx.push(Command::new(CommandType::Add, 1).with_data(2.0, 3.0)).unwrap();
tx.push(Command::new(CommandType::SetCellValue, 7).with_data(42.0, 0.0)).unwrap();

let mut engine = Engine::new(rx);
assert_eq!(engine.drain(), 2);
assert_eq!(engine.machine().cell(7), Some(42.0));
```

## License

MIT — see [LICENSE](LICENSE).
