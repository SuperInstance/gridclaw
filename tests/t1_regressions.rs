//! 0.3.0 regression tests for the T1 correctness slice.
//!
//! Each test targets one baseline-audit finding:
//! B1 cell-id preservation, B2 monotonic/injectable timestamps,
//! B3 closed-consumer detection and `try_dispatch`, B4 column overflow,
//! B5 edit-batch region overflow, B8 bounds-checked bridge addressing.

use std::panic::{catch_unwind, AssertUnwindSafe};

use gridclaw::bridge::col_index_to_letters;
use gridclaw::{
    bounded, BridgeConfig, Clock, Command, CommandType, Dispatcher, Engine, LogicalClock, Outcome,
    SpreadsheetBridge,
};

// ---------------------------------------------------------------------------
// B1 — dispatcher preserves target cell ids for cell commands
// ---------------------------------------------------------------------------

#[test]
fn b1_dispatch_preserves_target_cell_id_for_cell_commands() {
    let (tx, rx) = bounded::<8>();
    let mut dispatcher = Dispatcher::new(tx);
    let mut engine = Engine::new(rx);

    let dispatch_id =
        dispatcher.dispatch(Command::new(CommandType::SetCellValue, 7).with_data(42.0, 0.0));
    assert_eq!(dispatch_id, 0);
    assert_eq!(engine.step(), Some(Outcome::Cell { id: 7, value: 42.0 }));
    assert_eq!(engine.machine().cell(7), Some(42.0));
    assert_eq!(engine.machine().cell(0), None);

    let dispatch_id =
        dispatcher.dispatch(Command::new(CommandType::SpreadsheetEdit, 12).with_data(1.5, 0.0));
    assert_eq!(dispatch_id, 1);
    assert_eq!(engine.step(), Some(Outcome::Cell { id: 12, value: 1.5 }));

    // Non-cell commands still receive the dispatch sequence id (legacy 0.2.0
    // behaviour), and dispatch returns the same sequence id.
    let (tx2, mut rx2) = bounded::<8>();
    let mut dispatcher2 = Dispatcher::new(tx2);
    assert_eq!(dispatcher2.dispatch(Command::new(CommandType::Add, 99)), 0);
    let add = rx2.pop().unwrap();
    assert_eq!(add.id, 0);
    assert_eq!(
        dispatcher2.dispatch(Command::new(CommandType::SetCellValue, 5)),
        1
    );
    let cell = rx2.pop().unwrap();
    assert_eq!(cell.id, 5);
}

#[test]
fn b1_dispatch_batch_preserves_cell_ids_and_returns_sequential_ids() {
    let (tx, mut rx) = bounded::<8>();
    let mut dispatcher = Dispatcher::new(tx);
    let commands = vec![
        Command::new(CommandType::SetCellValue, 10).with_data(1.0, 0.0),
        Command::new(CommandType::SetCellValue, 30).with_data(2.0, 0.0),
        Command::new(CommandType::SpreadsheetEdit, 20).with_data(3.0, 0.0),
    ];
    let dispatch_ids = dispatcher.dispatch_batch(commands);
    assert_eq!(dispatch_ids, vec![0, 1, 2]);
    let popped: Vec<u32> = std::iter::from_fn(|| rx.pop()).map(|c| c.id).collect();
    assert_eq!(popped, vec![10, 30, 20]);
}

#[test]
fn b1_try_dispatch_preserves_target_cell_id() {
    let (tx, mut rx) = bounded::<4>();
    let mut dispatcher = Dispatcher::new(tx);
    assert_eq!(
        dispatcher.try_dispatch(Command::new(CommandType::SetCellValue, 9).with_data(3.0, 0.0)),
        Ok(0)
    );
    let cmd = rx.pop().unwrap();
    assert_eq!(cmd.id, 9);
    assert_eq!(cmd.data_a, 3.0);
    assert!(cmd.timestamp > 0);
}

// ---------------------------------------------------------------------------
// B2 — injectable clock and no-backwards guarantee
// ---------------------------------------------------------------------------

/// A deliberately hostile clock: starts at 1,000,000 and moves backwards by
/// one microsecond on every call.
struct BackwardsClock {
    steps: u64,
}

impl Clock for BackwardsClock {
    fn now_micros(&mut self) -> u64 {
        let value = 1_000_000u64.saturating_sub(self.steps);
        self.steps = self.steps.wrapping_add(1);
        value
    }
}

#[test]
fn b2_timestamps_stay_strictly_increasing_under_million_backwards_steps() {
    let (tx, mut rx) = bounded::<64>();
    let mut dispatcher = Dispatcher::with_clock(tx, BackwardsClock { steps: 0 });
    let mut previous = 0u64;
    for i in 0..1_000_000u64 {
        dispatcher.dispatch(Command::new(CommandType::NoOp, 0));
        let cmd = rx.pop().unwrap();
        if i == 0 {
            assert_eq!(cmd.timestamp, 1_000_000);
        } else {
            assert!(cmd.timestamp > previous, "step {i} moved backwards");
        }
        previous = cmd.timestamp;
    }
    // First stamp is the raw clock value; each of the remaining 999,999 calls
    // is clamped to last + 1.
    assert_eq!(previous, 1_000_000 + 999_999);
}

#[test]
fn b2_logical_clock_is_injectable_and_deterministic() {
    let (tx, mut rx) = bounded::<4>();
    let mut dispatcher = Dispatcher::with_clock(tx, LogicalClock::new(10));
    dispatcher.dispatch(Command::new(CommandType::NoOp, 0));
    dispatcher.dispatch(Command::new(CommandType::NoOp, 0));
    assert_eq!(rx.pop().unwrap().timestamp, 10);
    assert_eq!(rx.pop().unwrap().timestamp, 11);
}

#[test]
fn b2_default_system_clock_timestamps_strictly_increase() {
    let (tx, mut rx) = bounded::<128>();
    let mut dispatcher = Dispatcher::new(tx);
    let mut previous = 0u64;
    for _ in 0..100 {
        dispatcher.dispatch(Command::new(CommandType::NoOp, 0));
        let cmd = rx.pop().unwrap();
        assert!(cmd.timestamp > 0);
        assert!(cmd.timestamp > previous);
        previous = cmd.timestamp;
    }
}

// ---------------------------------------------------------------------------
// B3 — closed-consumer detection and try_dispatch
// ---------------------------------------------------------------------------

#[test]
fn b3_try_dispatch_full_ring_returns_original_and_does_not_consume_id() {
    let (tx, mut rx) = bounded::<2>();
    let mut dispatcher = Dispatcher::new(tx);
    assert_eq!(
        dispatcher.try_dispatch(Command::new(CommandType::NoOp, 1)),
        Ok(0)
    );
    assert_eq!(
        dispatcher.try_dispatch(Command::new(CommandType::NoOp, 2)),
        Ok(1)
    );

    let command = Command::new(CommandType::SetCellValue, 9).with_data(3.5, 0.0);
    assert_eq!(dispatcher.try_dispatch(command), Err(command));
    let stats = dispatcher.get_stats();
    assert_eq!(stats.commands_submitted, 2);
    assert_eq!(stats.peak_queue_depth, 2);
    assert_eq!(stats.queue_full_count, 1);

    assert_eq!(rx.pop().unwrap().id, 0);
    assert_eq!(rx.pop().unwrap().id, 1);
    // The failed attempt did not consume dispatch id 2; the next success gets 2.
    assert_eq!(
        dispatcher.try_dispatch(Command::new(CommandType::SetCellValue, 9).with_data(3.5, 0.0)),
        Ok(2)
    );
    let cmd = rx.pop().unwrap();
    assert_eq!(cmd.id, 9);
    assert_eq!(cmd.data_a, 3.5);
}

#[test]
fn b3_try_dispatch_batch_stops_at_first_failure() {
    let (tx, _rx) = bounded::<2>();
    let mut dispatcher = Dispatcher::new(tx);
    let batch = vec![
        Command::new(CommandType::NoOp, 0),
        Command::new(CommandType::NoOp, 1),
        Command::new(CommandType::NoOp, 2),
    ];
    let (ids, unqueued) = dispatcher.try_dispatch_batch(batch);
    assert_eq!(ids, vec![0, 1]);
    assert_eq!(unqueued, Some(Command::new(CommandType::NoOp, 2)));
}

#[test]
fn b3_dropped_consumer_closes_ring_and_try_dispatch_errors() {
    let (tx, rx) = bounded::<4>();
    let mut dispatcher = Dispatcher::new(tx);
    assert!(!dispatcher.is_closed());
    drop(rx);
    assert!(dispatcher.is_closed());

    let command = Command::new(CommandType::SetCellValue, 3).with_data(1.0, 0.0);
    assert_eq!(dispatcher.try_dispatch(command), Err(command));
    assert_eq!(dispatcher.get_stats().commands_submitted, 0);

    let (mut tx2, rx2) = bounded::<2>();
    assert!(!tx2.is_closed());
    drop(rx2);
    assert!(tx2.is_closed());
    let cmd = Command::new(CommandType::NoOp, 0);
    assert_eq!(tx2.push(cmd), Err(cmd));
}

#[test]
fn b3_blocking_dispatch_panics_instead_of_hanging_when_consumer_dropped() {
    let (tx, rx) = bounded::<1>();
    let mut dispatcher = Dispatcher::new(tx);
    dispatcher.dispatch(Command::new(CommandType::NoOp, 0)); // fill the ring
    drop(rx);
    let result = catch_unwind(AssertUnwindSafe(|| {
        dispatcher.dispatch(Command::new(CommandType::NoOp, 0));
    }));
    assert!(result.is_err());

    // Closed ring with free space also fails fast instead of queueing into a
    // ring nobody will ever read.
    let (tx2, rx2) = bounded::<2>();
    let mut dispatcher2 = Dispatcher::new(tx2);
    drop(rx2);
    let result = catch_unwind(AssertUnwindSafe(|| {
        dispatcher2.dispatch(Command::new(CommandType::NoOp, 0));
    }));
    assert!(result.is_err());
}

// ---------------------------------------------------------------------------
// B4 — column letter/index overflow returns errors, never panics or wraps
// ---------------------------------------------------------------------------

#[test]
fn b4_formula_column_overflow_is_rejected_without_panic() {
    let mut bridge = SpreadsheetBridge::new(8, 8);

    bridge.register_formula(0, 0, "=ABCDEFGH1");
    assert_eq!(bridge.dependency_chain(0, 0).len(), 0);
    assert_eq!(bridge.get_root(0, 0).unwrap().dependency_count, 0);

    bridge.register_formula(1, 0, "=SUM(A1:ABCDEFGH1)");
    assert_eq!(bridge.dependency_chain(1, 0).len(), 0);

    let huge = format!("={}1", "A".repeat(1000));
    bridge.register_formula(2, 0, &huge);
    assert_eq!(bridge.dependency_chain(2, 0).len(), 0);

    // Valid references still parse normally after the rejected ones.
    bridge.register_formula(3, 0, "=A1+B2");
    assert_eq!(bridge.dependency_chain(3, 0).len(), 2);
}

#[test]
fn b4_col_index_to_letters_handles_u32_max_without_panic() {
    assert_eq!(col_index_to_letters(u32::MAX), "MWLQKWV");
    for col in [0u32, 1, 25, 26, 27, 701, u32::MAX] {
        let letters = col_index_to_letters(col);
        assert!(!letters.is_empty());
        assert!(letters.chars().all(|c| c.is_ascii_uppercase()));
    }
}

// ---------------------------------------------------------------------------
// B5 — edit-batch region area overflow is checked
// ---------------------------------------------------------------------------

#[test]
fn b5_extreme_edit_coordinates_do_not_overflow_tick() {
    let mut bridge = SpreadsheetBridge::with_config(
        4,
        4,
        BridgeConfig {
            edit_batch_size: 1,
            ..BridgeConfig::default()
        },
    );
    bridge.on_cell_edit(0, 0, 1.0);
    bridge.on_cell_edit(u32::MAX, u32::MAX, 2.0);
    bridge.on_cell_edit(0, u32::MAX, 3.0);
    let _ = bridge.tick();
    // Only the in-grid edit reached the Machine.
    assert_eq!(bridge.machine().cell_count(), 1);
    assert_eq!(bridge.cell_value(0, 0), Some(1.0));
}

// ---------------------------------------------------------------------------
// B8 — out-of-grid coordinates never alias in-grid cells
// ---------------------------------------------------------------------------

#[test]
fn b8_out_of_grid_edits_do_not_alias_in_grid_cells() {
    let mut bridge = SpreadsheetBridge::new(4, 4);
    bridge.on_cell_edit(1, 1, 7.0);
    assert_eq!(bridge.machine().cell(5), Some(7.0));

    // (0, 5) used to saturate/alias to row-major index 5 == the in-grid cell
    // (1, 1). It must be ignored completely.
    bridge.on_cell_edit(0, 5, 99.0);
    assert_eq!(bridge.machine().cell(5), Some(7.0));
    assert_eq!(bridge.cell_value(0, 5), None);
    assert!(bridge.get_root(0, 5).is_none());
    assert_eq!(bridge.get_root(1, 1).unwrap().access_count, 1);
    assert_eq!(bridge.machine().cell_count(), 1);

    for (row, col) in [
        (4, 0),
        (0, 4),
        (u32::MAX, 0),
        (0, u32::MAX),
        (u32::MAX, u32::MAX),
    ] {
        bridge.on_cell_edit(row, col, 5.0);
        assert_eq!(bridge.cell_value(row, col), None);
        assert!(bridge.get_root(row, col).is_none());
    }
    assert_eq!(bridge.machine().cell_count(), 1);
    assert_eq!(bridge.machine().cell(u32::MAX), None);

    // Bulk updates skip out-of-grid entries too.
    bridge.on_bulk_update(0, 0, 4, 4, &[(0, 0, 1.0), (9, 9, 2.0)]);
    assert_eq!(bridge.machine().cell(0), Some(1.0));
    assert_eq!(bridge.machine().cell_count(), 2);
}

#[test]
fn b8_zero_sized_grid_ignores_edits() {
    let mut bridge = SpreadsheetBridge::new(4, 0);
    bridge.on_cell_edit(0, 0, 1.0);
    assert_eq!(bridge.cell_value(0, 0), None);
    assert_eq!(bridge.machine().cell_count(), 0);
    assert!(bridge.get_root(0, 0).is_none());
}
