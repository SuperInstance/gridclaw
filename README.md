# gridclaw

**gridclaw** is the pure-Rust successor to [cudaclaw](https://github.com/SuperInstance/cudaclaw).
Where cudaclaw is a CUDA-coupled persistent-kernel worker whose CUDA path cannot build today
(see [docs/DESIGN.md](docs/DESIGN.md) for the verified list), gridclaw keeps the same job — a
command queue feeding a cell grid — and does it in Rust first: no CUDA, no native libraries, no
build script.

The name: **grid** is the cell grid the engine dispatches commands over, and **claw** is the
worker that holds on to it — carried over from cudaclaw so the lineage is obvious.

## Status: Phase 1 + 0.3.0 correctness slice — 93 tests

Tests: 66 unit + 12 ported-cudaclaw integration + 15 `t1_regressions` integration = **93**
(`cargo test`, debug and release; 0 doctests). 0.3.0 is a **breaking correctness release**:
see [CHANGELOG.md](CHANGELOG.md) for migration notes.

| piece | state |
|---|---|
| `command` — 48-byte `Command`, `CommandType` | done (Phase 0) |
| `queue` — bounded lock-free SPSC ring, pure `std` (acquire/release), close detection when the consumer is dropped | done (Phase 0, updated 0.3.0) |
| `machine` — CPU execution over a cell map, `Backend` trait, generic `Engine<N, B>`. Cell commands write the map; arithmetic writes `cmd.result` only | done (Phase 0/1) |
| `dispatcher` — host-side dispatch (priority, batch, backpressure); cell commands keep their target cell id, timestamps are monotonic from an injectable `Clock`, non-blocking `try_dispatch`, closed-consumer detection | done (Phase 1, updated 0.3.0) |
| `bridge` — `SpreadsheetBridge`: cell roots and formula dependency metadata; **no formula evaluation or recalculation**; bounds-checked cell addressing | done (Phase 1, updated 0.3.0) |
| `crdt` — LWW cell merge with timestamp and node tie-break | done (Phase 1) |
| portable GPU backend (cubecl) | Phase 2 — design in [docs/PHASE2.md](docs/PHASE2.md) |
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
