# gridclaw

**gridclaw** is the pure-Rust successor to [cudaclaw](https://github.com/SuperInstance/cudaclaw).
Where cudaclaw is a CUDA-coupled persistent-kernel worker whose CUDA path cannot build today
(see [docs/DESIGN.md](docs/DESIGN.md) for the verified list), gridclaw keeps the same job — a
command queue feeding a cell grid — and does it in Rust first: no CUDA, no native libraries, no
build script.

The name: **grid** is the cell grid the engine dispatches commands over, and **claw** is the
worker that holds on to it — carried over from cudaclaw so the lineage is obvious.

## Status: Phase 0 — core in place, tested

| piece | state |
|---|---|
| `command` — 48-byte `Command`, `CommandType` | done |
| `queue` — bounded lock-free SPSC ring, pure `std` (acquire/release) | done |
| `machine` — CPU execution over a cell map, plus an `Engine` drain loop | done |
| portable GPU backend (cubecl) | Phase 2 |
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
