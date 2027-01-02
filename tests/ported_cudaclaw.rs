//! Integration tests ported from cudaclaw's `tests/` suite.
//!
//! Sources (read-only reference in the cudaclaw tree):
//! - `tests/unit_tests.rs`: nine placeholder tests, expanded here into real
//!   tests over gridclaw's `Command`, `queue`, `Machine`/`Engine`,
//!   `Dispatcher` and the 48-byte layout invariants.
//! - `tests/integration_test.rs`: the CUDA-free pieces — `LatencyResult`,
//!   `analyze_latencies`, the cell-update latency harness and the concurrent
//!   update harness — adapted to the CPU reference `Dispatcher` + `Engine`.
//!
//! Skipped because they only exercise CUDA persistent-kernel machinery:
//! `test_adaptive_polling` and `test_polling_strategies_comparison`
//! (`KernelVariant::{Spin, Adaptive, Timed}`). The original suite was entirely
//! `#[ignore]`d behind CUDA hardware; the CPU reference needs no GPU, so the
//! adapted tests run by default. See `docs/PHASE1.md`.

use std::time::Instant;

use gridclaw::dispatcher::{
    create_add_batch, create_add_command, create_noop_batch, create_noop_command,
};
use gridclaw::{
    bounded, Command, CommandType, CrdtState, DispatchPriority, Dispatcher, Engine, Machine,
    Outcome, SpreadsheetBridge, QUEUE_SIZE,
};

// ---------------------------------------------------------------------------
// Adapted from tests/unit_tests.rs
// ---------------------------------------------------------------------------

/// `test_command_creation`: the original was a placeholder; this checks the
/// command constructors and builder fields that every backend receives.
#[test]
fn test_command_creation() {
    let cmd = Command::new(CommandType::Add, 7);
    assert_eq!(cmd.cmd_type, CommandType::Add as u32);
    assert_eq!(cmd.id, 7);
    assert_eq!(cmd.timestamp, 0);
    assert_eq!((cmd.data_a, cmd.data_b, cmd.result), (0.0, 0.0, 0.0));
    assert_eq!(cmd.batch_data, 0);

    let cmd = Command::new(CommandType::SetCellValue, 3)
        .with_data(42.5, -1.0)
        .with_timestamp(1234)
        .with_batch_data(9);
    assert_eq!(cmd.kind(), Some(CommandType::SetCellValue));
    assert_eq!((cmd.data_a, cmd.data_b), (42.5, -1.0));
    assert_eq!(cmd.timestamp, 1234);
    assert_eq!(cmd.batch_data, 9);

    let add = create_add_command(1.5, 2.5);
    assert_eq!(add.kind(), Some(CommandType::Add));
    assert_eq!((add.data_a, add.data_b), (1.5, 2.5));

    let noop = create_noop_command(42);
    assert_eq!(noop.kind(), Some(CommandType::NoOp));
    assert_eq!(noop.id, 42);
}

/// `test_command_validation`: pins the host `CommandType` discriminants and
/// verifies unknown wire values are rejected rather than mapped to `NoOp`.
#[test]
fn test_command_validation() {
    let all = [
        (0u32, CommandType::NoOp),
        (1, CommandType::Add),
        (2, CommandType::Subtract),
        (3, CommandType::Multiply),
        (4, CommandType::Divide),
        (5, CommandType::MatrixMultiply),
        (6, CommandType::MemoryCopy),
        (7, CommandType::Custom),
        (8, CommandType::SetCellValue),
        (9, CommandType::SpreadsheetEdit),
    ];
    for (raw, kind) in all {
        assert_eq!(kind as u32, raw);
        assert_eq!(CommandType::from_u32(raw), Some(kind));
    }
    for invalid in [10u32, 11, 42, u32::MAX] {
        assert_eq!(CommandType::from_u32(invalid), None);
    }

    let mut cmd = Command::new(CommandType::Add, 0);
    cmd.cmd_type = 10;
    assert_eq!(cmd.kind(), None);
}

/// `test_queue_operations`: bounded SPSC ring push/pop, full rejection and
/// wraparound order, through the public `bounded` API.
#[test]
fn test_queue_operations() {
    let (mut tx, mut rx) = bounded::<4>();
    assert!(tx.is_empty());
    for id in 0..4u32 {
        tx.push(Command::new(CommandType::Add, id).with_data(id as f64, 1.0))
            .unwrap();
    }
    assert!(tx.is_full());
    let rejected = tx.push(Command::new(CommandType::Add, 99));
    assert_eq!(rejected, Err(Command::new(CommandType::Add, 99)));

    for id in 0..4u32 {
        let cmd = rx.pop().expect("queued command");
        assert_eq!(cmd.id, id);
        assert_eq!(cmd.data_a, id as f64);
    }
    assert_eq!(rx.pop(), None);
    assert!(rx.is_empty());

    // Wraparound: many laps keep FIFO order.
    let (mut tx, mut rx) = bounded::<4>();
    let mut next = 0u32;
    for _ in 0..10 {
        for _ in 0..4 {
            tx.push(Command::new(CommandType::NoOp, next)).unwrap();
            next += 1;
        }
        for id in (next - 4)..next {
            assert_eq!(rx.pop().unwrap().id, id);
        }
    }
}

/// `test_state_transitions`: `Machine` outcome transitions and `Engine`
/// processing state, including the unimplemented-command reporting path.
#[test]
fn test_state_transitions() {
    let (mut tx, rx) = bounded::<8>();
    tx.push(Command::new(CommandType::NoOp, 0)).unwrap();
    tx.push(Command::new(CommandType::Add, 1).with_data(2.0, 3.0))
        .unwrap();
    tx.push(Command::new(CommandType::SetCellValue, 5).with_data(10.0, 0.0))
        .unwrap();
    tx.push(Command::new(CommandType::SpreadsheetEdit, 6).with_data(11.0, 0.0))
        .unwrap();

    let mut engine = Engine::new(rx);
    assert_eq!(engine.step(), Some(Outcome::NoOp));
    assert_eq!(engine.step(), Some(Outcome::Value(5.0)));
    assert_eq!(engine.step(), Some(Outcome::Cell { id: 5, value: 10.0 }));
    assert_eq!(engine.step(), Some(Outcome::Cell { id: 6, value: 11.0 }));
    assert_eq!(engine.step(), None);
    assert_eq!(engine.processed(), 4);
    assert_eq!(engine.machine().cell(5), Some(10.0));
    assert_eq!(engine.machine().cell(6), Some(11.0));
    assert_eq!(engine.machine().cell_count(), 2);

    let mut machine = Machine::new();
    let mut cmd = Command::new(CommandType::MatrixMultiply, 0);
    assert_eq!(
        machine.apply(&mut cmd),
        Outcome::Unsupported(CommandType::MatrixMultiply as u32)
    );
}

/// `test_error_codes`: gridclaw has no numeric error-code table, so the
/// equivalent failure paths are unknown command ids (reported, never executed)
/// and a full ring returning the command intact instead of dropping it.
#[test]
fn test_error_codes() {
    let mut machine = Machine::new();
    for raw in [10u32, 77, u32::MAX] {
        assert_eq!(CommandType::from_u32(raw), None);
        let mut cmd = Command::new(CommandType::NoOp, 0);
        cmd.cmd_type = raw;
        assert_eq!(machine.apply(&mut cmd), Outcome::Unsupported(raw));
        assert_eq!(machine.cell_count(), 0);
    }

    let (mut tx, _rx) = bounded::<1>();
    let first = Command::new(CommandType::Add, 1).with_data(1.0, 2.0);
    tx.push(first).unwrap();
    let second = Command::new(CommandType::SetCellValue, 2).with_data(9.0, 0.0);
    match tx.push(second) {
        Err(returned) => assert_eq!(returned, second),
        Ok(()) => panic!("ring should be full"),
    }
}

/// `test_timestamp_generation`: the dispatcher stamps nonzero microsecond
/// timestamps that never move backwards, including across batch submission.
#[test]
fn test_timestamp_generation() {
    let (tx, mut rx) = bounded::<8>();
    let mut dispatcher = Dispatcher::new(tx);

    let first_id = dispatcher.dispatch(Command::new(CommandType::Add, 0).with_data(1.0, 2.0));
    let second_id = dispatcher.dispatch(Command::new(CommandType::Add, 0).with_data(3.0, 4.0));
    assert_eq!((first_id, second_id), (0, 1));

    let first = rx.pop().unwrap();
    let second = rx.pop().unwrap();
    assert!(first.timestamp > 0);
    assert!(second.timestamp >= first.timestamp);
    assert_eq!((first.id, second.id), (0, 1));

    let ids = dispatcher.dispatch_batch(create_noop_batch(3));
    assert_eq!(ids, vec![2, 3, 4]);
    let mut last = second.timestamp;
    for _ in 0..3 {
        let cmd = rx.pop().unwrap();
        assert!(cmd.timestamp >= last);
        last = cmd.timestamp;
    }
}

/// `test_batch_operations`: batch constructors plus prioritized dispatch
/// running end-to-end through an `Engine`.
#[test]
fn test_batch_operations() {
    let commands = create_add_batch(vec![(1.0, 2.0), (3.0, 4.0), (5.0, 6.0)]);
    assert_eq!(commands.len(), 3);
    assert_eq!(
        commands
            .iter()
            .map(|c| (c.data_a, c.data_b))
            .collect::<Vec<_>>(),
        vec![(1.0, 2.0), (3.0, 4.0), (5.0, 6.0)]
    );
    assert_eq!(
        commands.iter().map(|c| c.id).collect::<Vec<_>>(),
        vec![0, 1, 2]
    );

    let noops = create_noop_batch(100);
    assert_eq!(noops.len(), 100);
    assert_eq!(noops[0].id, 0);
    assert_eq!(noops[99].id, 99);

    // `dispatch_batch_prioritized` sorts Critical > High > Normal > Low and
    // returns sequential dispatch ids while preserving each cell command's
    // target cell id (0.3.0: cell commands are no longer clobbered with the
    // dispatch sequence id).
    let (tx, rx) = bounded::<8>();
    let mut dispatcher = Dispatcher::new(tx);
    let batch = vec![
        (
            Command::new(CommandType::SetCellValue, 10).with_data(1.0, 0.0),
            DispatchPriority::Low,
        ),
        (
            Command::new(CommandType::SetCellValue, 20).with_data(2.0, 0.0),
            DispatchPriority::Critical,
        ),
        (
            Command::new(CommandType::SetCellValue, 30).with_data(3.0, 0.0),
            DispatchPriority::Normal,
        ),
        (
            Command::new(CommandType::SetCellValue, 40).with_data(4.0, 0.0),
            DispatchPriority::High,
        ),
    ];
    let ids = dispatcher.dispatch_batch_prioritized(batch);
    assert_eq!(ids, vec![0, 1, 2, 3]);

    let mut engine = Engine::new(rx);
    assert_eq!(engine.drain(), 4);
    // Priority order Critical(2.0@20), High(4.0@40), Normal(3.0@30),
    // Low(1.0@10) lands in each command's own target cell; dispatch ids
    // 0..=3 never become cell ids.
    assert_eq!(engine.machine().cell(20), Some(2.0));
    assert_eq!(engine.machine().cell(40), Some(4.0));
    assert_eq!(engine.machine().cell(30), Some(3.0));
    assert_eq!(engine.machine().cell(10), Some(1.0));
    for clobbered in 0..4u32 {
        assert_eq!(engine.machine().cell(clobbered), None);
    }
}

/// `test_memory_alignment`: primitive alignment, the 48-byte host `Command`
/// layout (DESIGN.md §2/§6) and cudaclaw's 49,192-byte queue framing invariant.
#[test]
fn test_memory_alignment() {
    use std::mem::{align_of, size_of};

    assert_eq!(align_of::<u32>(), 4);
    assert_eq!(align_of::<u64>(), 8);
    assert_eq!(size_of::<u32>(), 4);
    assert_eq!(size_of::<u64>(), 8);

    assert_eq!(size_of::<Command>(), 48);
    assert_eq!(align_of::<Command>(), 8);

    let cmd = Command::new(CommandType::SpreadsheetEdit, 0x1122_3344).with_data(1.5, 2.5);
    let base = &cmd as *const Command as usize;
    let offset = |field: *const u8| field as usize - base;
    assert_eq!(offset(&cmd.cmd_type as *const u32 as *const u8), 0);
    assert_eq!(offset(&cmd.id as *const u32 as *const u8), 4);
    assert_eq!(offset(&cmd.timestamp as *const u64 as *const u8), 8);
    assert_eq!(offset(&cmd.data_a as *const f64 as *const u8), 16);
    assert_eq!(offset(&cmd.data_b as *const f64 as *const u8), 24);
    assert_eq!(offset(&cmd.result as *const f64 as *const u8), 32);
    assert_eq!(offset(&cmd.batch_data as *const u64 as *const u8), 40);

    // cudaclaw's CommandQueueHost framing: 1024 × 48-byte commands + 40 bytes
    // of queue metadata = 49,192 bytes. This test-local mirror pins the legacy
    // C-ABI framing only; gridclaw's live ring is an internal Arc<Inner>
    // allocation with a different layout (see DESIGN.md §6).
    assert_eq!(QUEUE_SIZE, 1024);
    #[repr(C, packed(8))]
    struct LegacyCommandQueue {
        buffer: [Command; QUEUE_SIZE],
        status: u32,
        head: u32,
        tail: u32,
        is_running: bool,
        _padding: [u8; 3],
        commands_sent: u64,
        commands_processed: u64,
        _stats_padding: [u8; 8],
    }
    assert_eq!(size_of::<LegacyCommandQueue>(), 49_192);
}

/// `test_serialization`: the shared-memory record has no serde impl;
/// "serialization" is its raw 48-byte representation, which must round-trip.
#[test]
fn test_serialization() {
    let cmd = Command::new(CommandType::SpreadsheetEdit, 0xA1B2_C3D4)
        .with_data(1.5, -2.25)
        .with_timestamp(0x0102_0304_0506_0708)
        .with_batch_data(0xDEAD_BEEF);
    let mut bytes = [0u8; 48];
    unsafe {
        std::ptr::copy_nonoverlapping(&cmd as *const Command as *const u8, bytes.as_mut_ptr(), 48);
    }
    let mut restored = Command::new(CommandType::NoOp, 0);
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), &mut restored as *mut Command as *mut u8, 48);
    }
    assert_eq!(restored, cmd);
    assert_eq!(&bytes[8..16], &cmd.timestamp.to_ne_bytes()[..]);
    assert_eq!(&bytes[16..24], &cmd.data_a.to_ne_bytes()[..]);
    assert_eq!(&bytes[24..32], &cmd.data_b.to_ne_bytes()[..]);
    assert_eq!(&bytes[32..40], &[0u8; 8][..]);
    assert_eq!(&bytes[40..48], &cmd.batch_data.to_ne_bytes()[..]);
}

// ---------------------------------------------------------------------------
// Adapted from tests/integration_test.rs (CUDA-free portions)
// ---------------------------------------------------------------------------

/// Target from the original GPU latency suite. Reported for the CPU reference
/// but only enforced as a loose sanity bound (see `test_cell_update_latency`).
const TARGET_LATENCY_US: f64 = 10.0;

/// Ported verbatim in shape from `tests/integration_test.rs`.
#[derive(Debug)]
#[allow(dead_code)]
struct LatencyResult {
    min_us: f64,
    max_us: f64,
    mean_us: f64,
    median_us: f64,
    p90_us: f64,
    p95_us: f64,
    p99_us: f64,
    std_dev_us: f64,
    total_samples: usize,
    below_target: usize,
    above_target: usize,
    total_cycles: u64,
    idle_cycles: u64,
}

/// Ported `analyze_latencies`, using `f64::total_cmp` so a NaN sample cannot
/// panic the sort, and clamping percentile indices for small sample counts.
fn analyze_latencies(latencies: &[f64]) -> LatencyResult {
    assert!(
        !latencies.is_empty(),
        "latency analysis needs at least one sample"
    );
    let mut sorted = latencies.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));

    let n = sorted.len();
    let min = sorted[0];
    let max = sorted[n - 1];
    let mean = sorted.iter().sum::<f64>() / n as f64;
    let median = sorted[n / 2];
    let percentile = |p: usize| sorted[((n * p) / 100).min(n - 1)];
    let p90 = percentile(90);
    let p95 = percentile(95);
    let p99 = percentile(99);

    let variance = sorted.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / n as f64;
    let std_dev = variance.sqrt();

    let below_target = sorted.iter().filter(|&&x| x < TARGET_LATENCY_US).count();
    let above_target = n - below_target;

    LatencyResult {
        min_us: min,
        max_us: max,
        mean_us: mean,
        median_us: median,
        p90_us: p90,
        p95_us: p95,
        p99_us: p99,
        std_dev_us: std_dev,
        total_samples: n,
        below_target,
        above_target,
        total_cycles: 0,
        idle_cycles: 0,
    }
}

/// Ported `print_latency_results`.
fn print_latency_results(result: &LatencyResult) {
    println!(
        "\n=== Latency Analysis ({} samples) ===",
        result.total_samples
    );
    println!("  Min:       {:8.2} us", result.min_us);
    println!("  Max:       {:8.2} us", result.max_us);
    println!("  Mean:      {:8.2} us", result.mean_us);
    println!("  Median:    {:8.2} us", result.median_us);
    println!("  Std Dev:   {:8.2} us", result.std_dev_us);
    println!("  P90:       {:8.2} us", result.p90_us);
    println!(
        "  P95:       {:8.2} us  (target < {} us)",
        result.p95_us, TARGET_LATENCY_US
    );
    println!("  P99:       {:8.2} us", result.p99_us);
}

/// Adapted from `test_cell_update_latency`. The original measured a mocked
/// GPU executor with `wait_for_completion`; here the measured path is the
/// CPU reference: `Dispatcher::dispatch` (ring push) + `Engine::step`
/// (`Machine::apply`). The GPU replacement is Phase 2.
///
/// 0.3.0: this test previously relied on the B1 defect (the dispatcher
/// overwrote `cmd.id`, so target cell 0 became cell N). It now asserts correct
/// addressing: the command keeps its target cell id and the dispatch sequence
/// id never becomes a cell id.
#[test]
fn test_cell_update_latency() {
    const WARMUP_ITERATIONS: usize = 50;
    const TEST_ITERATIONS: usize = 1000;

    let (tx, rx) = bounded::<QUEUE_SIZE>();
    let mut dispatcher = Dispatcher::new(tx);
    let mut engine = Engine::new(rx);

    for i in 0..WARMUP_ITERATIONS {
        dispatcher.dispatch(Command::new(CommandType::SetCellValue, 0).with_data(i as f64, 0.0));
        assert!(engine.step().is_some());
    }

    let mut latencies = Vec::with_capacity(TEST_ITERATIONS);
    for i in 0..TEST_ITERATIONS {
        let start = Instant::now();
        dispatcher.dispatch(Command::new(CommandType::SetCellValue, 0).with_data(i as f64, 0.0));
        let outcome = engine.step();
        let latency_us = start.elapsed().as_secs_f64() * 1_000_000.0;
        assert!(outcome.is_some());
        latencies.push(latency_us);
    }

    // Cell commands keep their target cell id (0.3.0): every update targeted
    // cell 0, so cell 0 holds the final value and the dispatch sequence ids
    // never become cell ids.
    assert_eq!(engine.machine().cell(0), Some((TEST_ITERATIONS - 1) as f64));
    assert_eq!(engine.machine().cell_count(), 1);
    let last_dispatch_id = (WARMUP_ITERATIONS + TEST_ITERATIONS - 1) as u32;
    assert_eq!(engine.machine().cell(last_dispatch_id), None);

    let result = analyze_latencies(&latencies);
    print_latency_results(&result);

    assert_eq!(result.total_samples, TEST_ITERATIONS);
    assert_eq!(result.below_target + result.above_target, TEST_ITERATIONS);
    assert!(result.min_us >= 0.0);
    assert!(result.min_us <= result.median_us);
    assert!(result.median_us <= result.p90_us);
    assert!(result.p90_us <= result.p95_us);
    assert!(result.p95_us <= result.p99_us);
    assert!(result.p99_us <= result.max_us);
    assert!(result.std_dev_us >= 0.0);
    // The original asserted P95 < 2 × 10 µs against GPU hardware. On the CPU
    // reference the 10 µs target is informational; keep only a loose bound so
    // a stalled CI runner cannot fail the suite spuriously.
    assert!(
        result.p95_us < 1_000.0,
        "P95 latency ({:.2} us) exceeds 1 ms",
        result.p95_us
    );
}

/// Adapted from `test_concurrent_updates`. Each thread owns its own ring,
/// dispatcher, engine and cell map (the original gave each thread its own
/// mock executor), performs 100 cell updates and analyses its latencies.
#[test]
fn test_concurrent_updates() {
    const THREAD_COUNT: u32 = 4;
    const UPDATES_PER_THREAD: u32 = 100;

    let handles: Vec<_> = (0..THREAD_COUNT)
        .map(|thread_id| {
            std::thread::spawn(move || {
                let (tx, rx) = bounded::<256>();
                let mut dispatcher = Dispatcher::new(tx);
                let mut engine = Engine::new(rx);
                let mut latencies = Vec::with_capacity(UPDATES_PER_THREAD as usize);

                for i in 0..UPDATES_PER_THREAD {
                    let value = thread_id as f64 * 1000.0 + i as f64;
                    let cmd = Command::new(CommandType::SetCellValue, thread_id * 100 + i)
                        .with_data(value, 0.0);
                    let start = Instant::now();
                    dispatcher.dispatch(cmd);
                    assert!(engine.step().is_some());
                    latencies.push(start.elapsed().as_secs_f64() * 1_000_000.0);
                }

                // 0.3.0: each command keeps its explicit target cell id
                // (thread_id * 100 + i) instead of the dispatch id 0..99.
                let last_cell = thread_id * 100 + (UPDATES_PER_THREAD - 1);
                assert_eq!(
                    engine.machine().cell(last_cell),
                    Some(thread_id as f64 * 1000.0 + (UPDATES_PER_THREAD - 1) as f64)
                );
                assert_eq!(engine.machine().cell_count(), UPDATES_PER_THREAD as usize);
                let result = analyze_latencies(&latencies);
                (thread_id, result, engine.processed())
            })
        })
        .collect();

    for handle in handles {
        let (thread_id, result, processed) = handle.join().unwrap();
        println!("Thread {thread_id}: P95 = {:.2} us", result.p95_us);
        assert_eq!(processed, UPDATES_PER_THREAD as u64);
        assert_eq!(result.total_samples, UPDATES_PER_THREAD as usize);
        assert!(result.p95_us.is_finite());
        assert!(
            result.p95_us < 1_000.0,
            "thread {thread_id} P95 ({:.2} us) exceeds 1 ms",
            result.p95_us
        );
    }
}

/// Integration across the Phase 1 pieces: `Dispatcher` → `Engine`/`Machine`
/// uses the same row-major cell ids as `SpreadsheetBridge` and the CUDA CRDT
/// kernels (`row * cols + col`), and `CrdtState` merge converges on the same
/// key space. 0.3.0: the grid is 2×3 and edits hit non-sequential cell ids
/// (0, 4, 2) so the test proves the dispatcher preserves the target cell id
/// instead of overwriting it with dispatch ids 0, 1, 2 (B1).
#[test]
fn test_bridge_engine_and_crdt_agree_on_row_major_cells() {
    let (rows, cols) = (2u32, 3u32);
    let (tx, rx) = bounded::<16>();
    let mut dispatcher = Dispatcher::new(tx);
    let mut engine = Engine::new(rx);
    let mut bridge = SpreadsheetBridge::new(rows, cols);
    let mut crdt = CrdtState::new();

    let edits = [(0u32, 0u32, 1.5f64), (1, 1, 9.0), (0, 2, -4.25)];
    for &(row, col, value) in &edits {
        let cell = row * cols + col;
        bridge.on_cell_edit(row, col, value);
        dispatcher.dispatch(Command::new(CommandType::SetCellValue, cell).with_data(value, 0.0));
        assert!(engine.step().is_some());
        assert!(crdt.set(cell, value, 10 + cell as u64, 1));
    }
    assert_eq!(engine.drain(), 0);

    for &(row, col, value) in &edits {
        let cell = row * cols + col;
        assert_eq!(engine.machine().cell(cell), Some(value));
        assert_eq!(bridge.cell_value(row, col), Some(value));
        assert_eq!(bridge.machine().cell(cell), Some(value));
        assert_eq!(crdt.get(cell), Some(value));
    }

    // Stale CRDT write is rejected; a newer replica merges in and converges.
    assert!(!crdt.set(0, 999.0, 1, 99));
    let mut replica = CrdtState::new();
    assert!(replica.set(1, 99.0, 100, 2));
    assert_eq!(crdt.merge(&replica), 1);
    assert_eq!(crdt.get(1), Some(99.0));
    assert_eq!(crdt.merge(&replica), 0); // idempotent
    assert_eq!(replica.merge(&crdt), 3); // cells 0, 4 and 2 filled in
    assert_eq!(replica.get(1), Some(99.0));
}
