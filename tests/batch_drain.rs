//! Phase 2 step 2 integration tests: batched `Engine::drain` and the default
//! `Backend::apply_batch` / `Backend::flush` seam.

use gridclaw::{bounded, Backend, Command, CommandType, Engine, Machine, Outcome, QUEUE_SIZE};

/// Backend that records every batch and single command it receives. It returns
/// one `Outcome` per command, tagged with the command id, so outcome alignment
/// can be checked directly.
#[derive(Debug, Default)]
struct RecordingBackend {
    batch_lengths: Vec<usize>,
    batch_ids: Vec<Vec<u32>>,
    single_ids: Vec<u32>,
    flushes: u32,
}

impl Backend for RecordingBackend {
    fn apply(&mut self, cmd: &mut Command) -> Outcome {
        self.single_ids.push(cmd.id);
        cmd.result = cmd.id as f64;
        Outcome::Value(cmd.id as f64)
    }

    fn apply_batch(&mut self, cmds: &mut [Command]) -> Vec<Outcome> {
        self.batch_lengths.push(cmds.len());
        self.batch_ids.push(cmds.iter().map(|c| c.id).collect());
        cmds.iter_mut()
            .map(|c| {
                c.result = c.id as f64;
                Outcome::Value(c.id as f64)
            })
            .collect()
    }

    fn flush(&mut self) {
        self.flushes += 1;
    }
}

fn push_ids<const N: usize>(tx: &mut gridclaw::Producer<N>, ids: &[u32]) {
    for &id in ids {
        tx.push(Command::new(CommandType::Add, id).with_data(id as f64, 1.0))
            .unwrap();
    }
}

#[test]
fn default_apply_batch_matches_per_command_behaviour() {
    let mut commands = vec![
        Command::new(CommandType::Add, 1).with_data(1.5, 2.25),
        Command::new(CommandType::Subtract, 2).with_data(10.0, 4.0),
        Command::new(CommandType::Multiply, 3).with_data(-3.0, 2.0),
        Command::new(CommandType::Divide, 4).with_data(7.0, 2.0),
        Command::new(CommandType::SetCellValue, 5).with_data(99.5, 0.0),
        Command::new(CommandType::SpreadsheetEdit, 6).with_data(-1.25, 0.0),
        Command::new(CommandType::NoOp, 7),
        Command::new(CommandType::MatrixMultiply, 8),
    ];
    let mut unknown = Command::new(CommandType::Add, 9);
    unknown.cmd_type = 77;
    commands.push(unknown);

    let mut sequential = Machine::new();
    let mut one_by_one = commands.clone();
    let expected: Vec<Outcome> = one_by_one
        .iter_mut()
        .map(|cmd| sequential.apply(cmd))
        .collect();

    let mut batched_machine = Machine::new();
    let mut batched = commands.clone();
    let outcomes = <Machine as Backend>::apply_batch(&mut batched_machine, &mut batched);

    assert_eq!(outcomes.len(), commands.len());
    assert_eq!(outcomes, expected);
    assert_eq!(batched, one_by_one);
    for id in 1..=10 {
        assert_eq!(batched_machine.cell(id), sequential.cell(id));
    }
    assert_eq!(batched_machine.cell_count(), sequential.cell_count());
}

#[test]
fn custom_backend_receives_batches_and_single_remainder() {
    let (mut tx, rx) = bounded::<16>();
    let ids: Vec<u32> = (0..12).collect();
    push_ids(&mut tx, &ids);

    let mut engine = Engine::with_backend_and_batch_max(rx, RecordingBackend::default(), 5);
    assert_eq!(engine.batch_max(), 5);
    assert_eq!(engine.drain(), 12);
    assert_eq!(engine.processed(), 12);

    let backend = engine.backend();
    // One apply_batch call of exactly the bound; the rest per-command.
    assert_eq!(backend.batch_lengths, vec![5]);
    assert_eq!(backend.batch_ids, vec![vec![0, 1, 2, 3, 4]]);
    assert_eq!(backend.single_ids, vec![5, 6, 7, 8, 9, 10, 11]);
    assert_eq!(backend.flushes, 0);
}

#[test]
fn custom_backend_apply_batch_outcomes_align_with_commands() {
    let mut backend = RecordingBackend::default();
    let mut cmds = vec![
        Command::new(CommandType::Add, 11),
        Command::new(CommandType::Add, 22),
        Command::new(CommandType::Add, 33),
    ];
    let outcomes = backend.apply_batch(&mut cmds);
    assert_eq!(backend.batch_lengths, vec![3]);
    assert_eq!(
        outcomes,
        vec![
            Outcome::Value(11.0),
            Outcome::Value(22.0),
            Outcome::Value(33.0)
        ]
    );
    assert_eq!(
        cmds.iter().map(|c| c.result).collect::<Vec<_>>(),
        vec![11.0, 22.0, 33.0]
    );
}

#[test]
fn drain_handles_mixed_batch_sizes() {
    // (queued commands, configured bound, expected batch lengths, singles)
    let cases: &[(usize, usize, &[usize], usize)] = &[
        (0, 4, &[], 0),
        (1, 4, &[1], 0),
        (3, 4, &[3], 0),
        (4, 4, &[4], 0),
        (5, 4, &[4], 1),
        (9, 4, &[4], 5),
    ];
    for &(count, bound, expected_batches, expected_singles) in cases {
        let (mut tx, rx) = bounded::<16>();
        let ids: Vec<u32> = (0..count as u32).collect();
        push_ids(&mut tx, &ids);

        let mut engine = Engine::with_backend_and_batch_max(rx, RecordingBackend::default(), bound);
        assert_eq!(engine.drain(), count, "count={count} bound={bound}");
        assert_eq!(engine.processed(), count as u64);
        assert_eq!(
            engine.backend().batch_lengths,
            expected_batches,
            "count={count} bound={bound}"
        );
        assert_eq!(engine.backend().single_ids.len(), expected_singles);
        // Submission order across batch + remainder.
        let mut seen: Vec<u32> = engine
            .backend()
            .batch_ids
            .iter()
            .flatten()
            .copied()
            .collect();
        seen.extend(engine.backend().single_ids.iter().copied());
        assert_eq!(seen, ids);
        // A second drain finds nothing.
        assert_eq!(engine.drain(), 0);
        assert_eq!(engine.processed(), count as u64);
    }
}

#[test]
fn batched_drain_preserves_order_and_matches_step_reference() {
    let commands = vec![
        Command::new(CommandType::Add, 0).with_data(1.0, 2.0),
        Command::new(CommandType::SetCellValue, 10).with_data(1.0, 0.0),
        Command::new(CommandType::SetCellValue, 11).with_data(2.0, 0.0),
        Command::new(CommandType::SpreadsheetEdit, 10).with_data(3.0, 0.0),
        Command::new(CommandType::NoOp, 0),
        Command::new(CommandType::SetCellValue, 11).with_data(4.0, 0.0),
    ];

    // Reference: the per-command path (`step`), one command at a time.
    let (mut tx, rx) = bounded::<16>();
    for cmd in commands.iter().copied() {
        tx.push(cmd).unwrap();
    }
    let mut step_engine = Engine::new(rx);
    let mut step_outcomes = Vec::new();
    while let Some(outcome) = step_engine.step() {
        step_outcomes.push(outcome);
    }
    assert_eq!(
        step_outcomes,
        vec![
            Outcome::Value(3.0),
            Outcome::Cell { id: 10, value: 1.0 },
            Outcome::Cell { id: 11, value: 2.0 },
            Outcome::Cell { id: 10, value: 3.0 },
            Outcome::NoOp,
            Outcome::Cell { id: 11, value: 4.0 },
        ]
    );

    // Batched: one `apply_batch` of 4, then the 2-command remainder.
    let (mut tx, rx) = bounded::<16>();
    for cmd in commands.iter().copied() {
        tx.push(cmd).unwrap();
    }
    let mut batch_engine = Engine::with_backend_and_batch_max(rx, Machine::new(), 4);
    assert_eq!(batch_engine.drain(), commands.len());
    assert_eq!(batch_engine.processed(), step_engine.processed());
    assert_eq!(
        batch_engine.machine().cell_count(),
        step_engine.machine().cell_count()
    );
    for id in 0..=12 {
        assert_eq!(
            batch_engine.machine().cell(id),
            step_engine.machine().cell(id)
        );
    }
    assert_eq!(batch_engine.machine().cell(10), Some(3.0)); // later edit wins
    assert_eq!(batch_engine.machine().cell(11), Some(4.0));
    assert_eq!(batch_engine.drain(), 0);
}

#[test]
fn full_queue_size_drains_in_one_batch_by_default() {
    let (mut tx, rx) = bounded::<QUEUE_SIZE>();
    for id in 0..QUEUE_SIZE as u32 {
        tx.push(Command::new(CommandType::NoOp, id)).unwrap();
    }
    let mut engine = Engine::with_backend(rx, RecordingBackend::default());
    assert_eq!(engine.batch_max(), QUEUE_SIZE);
    assert_eq!(engine.drain(), QUEUE_SIZE);
    assert_eq!(engine.backend().batch_lengths, vec![QUEUE_SIZE]);
    assert!(engine.backend().single_ids.is_empty());
    assert_eq!(engine.drain(), 0);
}

#[test]
fn flush_default_is_noop_and_override_is_reachable() {
    // Machine relies on the default no-op flush.
    let mut machine = Machine::new();
    machine.flush();

    let (mut tx, rx) = bounded::<4>();
    tx.push(Command::new(CommandType::NoOp, 0)).unwrap();
    let mut engine = Engine::with_backend(rx, RecordingBackend::default());
    assert_eq!(engine.drain(), 1);
    assert_eq!(engine.backend().flushes, 0);
    engine.backend_mut().flush();
    assert_eq!(engine.backend().flushes, 1);
}
