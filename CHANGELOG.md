# Changelog

## 0.3.0 — 2026-12-29

Correctness slice from the independent 0.2.0 baseline audit (B1–B5, B8 + dead stats + doc fixes).
Zero dependencies, `Command` ABI unchanged (48 bytes, align 8, offsets 0/4/8/16/24/32/40;
`CommandType` 0..=9 + `from_u32`; `QUEUE_SIZE = 1024`).

**Breaking changes (migration notes below):**

- **Dispatcher no longer overwrites `cmd.id` for cell commands (B1).** `SetCellValue` and
  `SpreadsheetEdit` now keep the caller's `cmd.id` as the target cell id; `dispatch` /
  `dispatch_batch` / `try_dispatch` still return the sequential dispatch id(s). Other commands
  keep the 0.2.0 behaviour (their `id` is stamped with the dispatch id). Migrate by passing the
  target cell id in the command (already required by `Machine`/`CrdtState`); code that relied on
  dispatch ids becoming cell ids must assign explicit cell ids. The four ported tests that
  asserted the old behaviour were rewritten (`test_cell_update_latency`,
  `test_bridge_engine_and_crdt_agree_on_row_major_cells`, `test_batch_operations`,
  `test_concurrent_updates`).
- **`DispatchStats` dropped four always-zero completion fields** (`commands_completed`,
  `commands_failed`, `total_latency_us`, `average_latency_us`); remaining fields are
  `commands_submitted`, `peak_queue_depth`, `queue_full_count`. Completion is observed by
  the consumer (`Engine`).
- **Blocking dispatch panics if the consumer is dropped** instead of spinning forever; use
  `try_dispatch`/`try_dispatch_batch` or check `Dispatcher::is_closed()` to handle a closed ring.
- **`Producer::push` returns `Err(cmd)` once the matching `Consumer` is dropped** (new
  `Producer::is_closed()`).

**Fixes and additions:**

- **B1 cell addressing:** cell commands preserve their target cell id through single, batch and
  prioritized dispatch; dispatch ids remain sequential and are returned to the caller.
- **B2 timestamps (additive API):** new `Clock` trait, default `SystemClock` (wall-clock µs)
  and deterministic `LogicalClock`; `Dispatcher::with_clock` injects a clock. The dispatcher
  clamps timestamps to a strictly increasing per-dispatcher sequence (non-decreasing at
  `u64::MAX`), so a backwards clock or equal-µs wall stamp cannot move timestamps backwards.
  Timestamp is stamped once before any backpressure sleep.
- **B3 backpressure / closed consumer:** ring gains a closed flag set on `Consumer::drop`;
  new `Dispatcher::try_dispatch` (non-blocking, returns `Err(cmd)` on full/closed without
  consuming a dispatch id), `try_dispatch_batch`, `is_closed()`; `queue_full_count` counts
  failed full-ring push attempts (blocking retries and `try_dispatch`).
- **B4 column overflow:** `col_letters_to_index` returns `Option<u32>` with checked
  arithmetic (formulas with overflowing column runs are rejected, no debug panic / release
  wrap); `col_index_to_letters` uses `u64` internally and handles `u32::MAX` (`"MWLQKWV"`).
- **B5 edit-batch overflow:** `analyze_edit_batch` computes span/area in `u64`/`u128`
  (checked, no overflow panic or wrap).
- **B8 bridge bounds:** `cell_index` returns `Option<u32>` with bounds and checked
  arithmetic; out-of-grid `on_cell_edit` / `on_bulk_update` entries are ignored and
  `cell_value` returns `None`; no aliasing of in-grid cells and no saturating collision at
  `u32::MAX`.
- clippy `-D warnings` clean (4 style warnings fixed); docs corrected (DESIGN §6 queue-size
  framing, PHASE2 "emits Commands" and `Backend` line ref, PHASE1 notes, test counts).
- Tests: **93** total (66 unit + 12 ported + 15 new `tests/t1_regressions.rs`), 0 doctests.

Not changed in 0.3.0 (documented remaining work): B6 formula evaluation/recalculation,
B7 `dependent_count` staleness, B9 out-of-grid/empty-formula stats, B10 cycle detection and
parser edge cases (`A0` alias, lowercase/`$`, function-like tokens), B11 unbounded range
expansion / O(n²) dedup, ring counter-wrap alignment for non-power-of-two N (R5) and cache
padding (R6).

## 0.2.0 — 2026-12-29

Phase 1: cudaclaw's CUDA-free host logic ported behind a backend trait.

- `Backend` trait; `Engine<N, B: Backend = Machine>` generic over the backend.
- `Dispatcher`: trimmed host-side dispatch (priority, batching, backpressure) over `Producer`/`Consumer`.
- `SpreadsheetBridge`: cell roots and formula tracking ported from cudaclaw.
- `CrdtState` / `LwwCell`: last-writer-wins cell merge (higher timestamp wins, higher node id breaks ties).
- Ported cudaclaw's CUDA-free tests as `tests/ported_cudaclaw.rs` (12 integration tests).
- 74 tests (repo HEAD: 62 unit + 12 integration; 0 doctests), std only, no dependencies.
- Phase 2 design doc (portable cubecl GPU backend, canonical command ABI): `docs/PHASE2.md`.
- Note: the crates.io 0.2.0 tarball was packed from an earlier tree (no `tests/`, no
  `docs/PHASE2.md`, README/CHANGELOG said 62 tests, PHASE1 said "in progress"). `src/` is
  identical to repo HEAD; use repo HEAD or 0.3.0 for the 74-test baseline.

## 0.1.0 — 2026-12-29

Phase 0: 48-byte `Command` and `CommandType`, bounded lock-free SPSC ring
(`Producer`/`Consumer`), CPU `Machine` + `Engine`, 10 tests.
