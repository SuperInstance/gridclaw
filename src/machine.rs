//! CPU execution of commands over a cell map.

use std::collections::HashMap;

use crate::command::{Command, CommandType, QUEUE_SIZE};
use crate::queue::Consumer;

/// What `Machine::apply` did with one command.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Outcome {
    /// An arithmetic command; the value is also in `Command::result`.
    Value(f64),
    /// A cell write: the cell `id` now holds `value`.
    Cell {
        id: u32,
        value: f64,
    },
    NoOp,
    /// A command this CPU machine does not execute yet.
    Unsupported(u32),
}

/// A command executor behind the engine.
///
/// `Machine` is the CPU reference implementation; Phase 2 GPU backends
/// implement the same trait so `Engine` stays backend-agnostic.
pub trait Backend {
    fn apply(&mut self, cmd: &mut Command) -> Outcome;

    /// Apply a batch of commands in submission order.
    ///
    /// Returns one [`Outcome`] per command, in the same order as `cmds`.
    /// The default keeps per-command semantics by calling [`Backend::apply`]
    /// for each command; staging backends override it to upload/launch once.
    fn apply_batch(&mut self, cmds: &mut [Command]) -> Vec<Outcome> {
        cmds.iter_mut().map(|c| self.apply(c)).collect()
    }

    /// Finish any deferred device work before results are observed.
    ///
    /// The default is a no-op for synchronous backends such as `Machine`.
    fn flush(&mut self) {}
}

/// A cell map driven by commands. This is the reference the GPU backends must match.
#[derive(Debug, Default)]
pub struct Machine {
    cells: HashMap<u32, f64>,
}

impl Machine {
    pub fn new() -> Self {
        Self::default()
    }

    /// Apply one command. Arithmetic writes `cmd.result`; cell commands update
    /// the cell map. Unknown command ids are reported, never executed silently.
    pub fn apply(&mut self, cmd: &mut Command) -> Outcome {
        <Self as Backend>::apply(self, cmd)
    }

    pub fn cell(&self, id: u32) -> Option<f64> {
        self.cells.get(&id).copied()
    }

    pub fn cell_count(&self) -> usize {
        self.cells.len()
    }
}

impl Backend for Machine {
    /// Apply one command. Arithmetic writes `cmd.result`; cell commands update
    /// the cell map. Unknown command ids are reported, never executed silently.
    fn apply(&mut self, cmd: &mut Command) -> Outcome {
        match CommandType::from_u32(cmd.cmd_type) {
            Some(CommandType::NoOp) => Outcome::NoOp,
            Some(CommandType::Add) => arith(cmd, cmd.data_a + cmd.data_b),
            Some(CommandType::Subtract) => arith(cmd, cmd.data_a - cmd.data_b),
            Some(CommandType::Multiply) => arith(cmd, cmd.data_a * cmd.data_b),
            Some(CommandType::Divide) => arith(cmd, cmd.data_a / cmd.data_b),
            Some(CommandType::SetCellValue) | Some(CommandType::SpreadsheetEdit) => {
                self.cells.insert(cmd.id, cmd.data_a);
                cmd.result = cmd.data_a;
                Outcome::Cell {
                    id: cmd.id,
                    value: cmd.data_a,
                }
            }
            _ => Outcome::Unsupported(cmd.cmd_type),
        }
    }
}

fn arith(cmd: &mut Command, value: f64) -> Outcome {
    cmd.result = value;
    Outcome::Value(value)
}

/// A consumer plus a backend: drain a queue and execute what it holds.
///
/// `Engine<N>` runs the CPU `Machine`; `Engine<N, B>` runs any `Backend`.
pub struct Engine<const N: usize, B: Backend = Machine> {
    consumer: Consumer<N>,
    backend: B,
    processed: u64,
    /// Maximum commands popped into one `apply_batch` call; clamped to `N`.
    batch_max: usize,
    /// Reusable engine-owned buffer handed to `Backend::apply_batch`.
    batch: Vec<Command>,
}

impl<const N: usize, B: Backend> Engine<N, B> {
    /// Build an engine around an existing backend.
    ///
    /// The batch bound defaults to [`QUEUE_SIZE`], clamped to the ring
    /// capacity `N`.
    pub fn with_backend(consumer: Consumer<N>, backend: B) -> Self {
        Self::with_backend_and_batch_max(consumer, backend, QUEUE_SIZE)
    }

    /// Build an engine around an existing backend with an explicit batch
    /// bound. The bound is clamped to the ring capacity `N`; `0` disables
    /// batching, so `drain` always takes the per-command path.
    pub fn with_backend_and_batch_max(consumer: Consumer<N>, backend: B, batch_max: usize) -> Self {
        let batch_max = batch_max.min(N);
        Self {
            consumer,
            backend,
            processed: 0,
            batch_max,
            batch: Vec::with_capacity(batch_max),
        }
    }

    /// Effective batch bound (already clamped to the ring capacity).
    pub fn batch_max(&self) -> usize {
        self.batch_max
    }

    /// Run the oldest command, if any.
    pub fn step(&mut self) -> Option<Outcome> {
        let mut cmd = self.consumer.pop()?;
        let outcome = self.backend.apply(&mut cmd);
        self.processed += 1;
        Some(outcome)
    }

    /// Run everything currently queued. Returns how many commands ran.
    ///
    /// Pops up to `batch_max` commands into the engine-owned buffer and
    /// applies them with a single [`Backend::apply_batch`] call, preserving
    /// submission order. Commands still queued after that batch fall back to
    /// the per-command `step`/`apply` path.
    pub fn drain(&mut self) -> usize {
        let mut n = 0;

        self.batch.clear();
        while self.batch.len() < self.batch_max {
            match self.consumer.pop() {
                Some(cmd) => self.batch.push(cmd),
                None => break,
            }
        }
        if !self.batch.is_empty() {
            let outcomes = self.backend.apply_batch(&mut self.batch);
            debug_assert_eq!(
                outcomes.len(),
                self.batch.len(),
                "Backend::apply_batch must return one Outcome per command"
            );
            n += self.batch.len();
            self.processed += self.batch.len() as u64;
            self.batch.clear();
        }

        while self.step().is_some() {
            n += 1;
        }
        n
    }

    pub fn backend(&self) -> &B {
        &self.backend
    }

    pub fn backend_mut(&mut self) -> &mut B {
        &mut self.backend
    }

    pub fn processed(&self) -> u64 {
        self.processed
    }
}

impl<const N: usize> Engine<N, Machine> {
    /// Build a CPU engine: a consumer drained by a fresh `Machine`.
    pub fn new(consumer: Consumer<N>) -> Self {
        Self::with_backend(consumer, Machine::new())
    }

    pub fn machine(&self) -> &Machine {
        &self.backend
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::command::{Command, CommandType};
    use crate::queue::bounded;

    #[test]
    fn arithmetic_writes_result() {
        let mut m = Machine::new();
        let mut c = Command::new(CommandType::Add, 1).with_data(2.0, 3.0);
        assert_eq!(m.apply(&mut c), Outcome::Value(5.0));
        assert_eq!(c.result, 5.0);

        let mut c = Command::new(CommandType::Subtract, 2).with_data(2.0, 3.0);
        assert_eq!(m.apply(&mut c), Outcome::Value(-1.0));

        let mut c = Command::new(CommandType::Multiply, 3).with_data(4.0, 2.5);
        assert_eq!(m.apply(&mut c), Outcome::Value(10.0));

        let mut c = Command::new(CommandType::Divide, 4).with_data(1.0, 0.0);
        match m.apply(&mut c) {
            Outcome::Value(v) => assert!(v.is_infinite()),
            other => panic!("unexpected {other:?}"),
        }
    }

    #[test]
    fn cell_commands_write_the_map() {
        let mut m = Machine::new();
        let mut c = Command::new(CommandType::SetCellValue, 7).with_data(42.0, 0.0);
        assert_eq!(m.apply(&mut c), Outcome::Cell { id: 7, value: 42.0 });
        assert_eq!(m.cell(7), Some(42.0));
        assert_eq!(m.cell(8), None);
        assert_eq!(m.cell_count(), 1);

        let mut c = Command::new(CommandType::SpreadsheetEdit, 8).with_data(1.25, 0.0);
        assert_eq!(m.apply(&mut c), Outcome::Cell { id: 8, value: 1.25 });
        assert_eq!(m.cell_count(), 2);
    }

    #[test]
    fn unknown_commands_are_reported() {
        let mut m = Machine::new();
        let mut c = Command::new(CommandType::Add, 0);
        c.cmd_type = 77;
        assert_eq!(m.apply(&mut c), Outcome::Unsupported(77));
    }

    #[test]
    fn engine_drains_in_order() {
        let (mut tx, rx) = bounded::<8>();
        tx.push(Command::new(CommandType::Add, 0).with_data(1.0, 2.0))
            .unwrap();
        tx.push(Command::new(CommandType::SetCellValue, 9).with_data(3.5, 0.0))
            .unwrap();
        tx.push(Command::new(CommandType::NoOp, 1)).unwrap();

        let mut engine = Engine::new(rx);
        assert_eq!(engine.step(), Some(Outcome::Value(3.0)));
        assert_eq!(engine.step(), Some(Outcome::Cell { id: 9, value: 3.5 }));
        assert_eq!(engine.step(), Some(Outcome::NoOp));
        assert_eq!(engine.step(), None);
        assert_eq!(engine.processed(), 3);
        assert_eq!(engine.machine().cell(9), Some(3.5));
        assert_eq!(engine.drain(), 0);
    }

    #[test]
    fn engine_runs_a_custom_backend() {
        struct Doubler {
            calls: u32,
        }

        impl Backend for Doubler {
            fn apply(&mut self, cmd: &mut Command) -> Outcome {
                self.calls += 1;
                cmd.result = cmd.data_a * 2.0;
                Outcome::Value(cmd.result)
            }
        }

        let (mut tx, rx) = bounded::<4>();
        tx.push(Command::new(CommandType::Add, 0).with_data(2.0, 0.0))
            .unwrap();
        tx.push(Command::new(CommandType::Add, 1).with_data(5.0, 0.0))
            .unwrap();

        let mut engine = Engine::with_backend(rx, Doubler { calls: 0 });
        assert_eq!(engine.drain(), 2);
        assert_eq!(engine.backend().calls, 2);
        assert_eq!(engine.processed(), 2);
    }

    /// Records what the engine hands to the backend so the batched path is
    /// observable: batch contents, per-command ids and flush calls.
    #[derive(Default)]
    struct Recording {
        batches: Vec<Vec<u32>>,
        singles: Vec<u32>,
        flushes: u32,
    }

    impl Backend for Recording {
        fn apply(&mut self, cmd: &mut Command) -> Outcome {
            self.singles.push(cmd.id);
            Outcome::Value(cmd.id as f64)
        }

        fn apply_batch(&mut self, cmds: &mut [Command]) -> Vec<Outcome> {
            self.batches.push(cmds.iter().map(|c| c.id).collect());
            cmds.iter_mut()
                .map(|c| Outcome::Value(c.id as f64))
                .collect()
        }

        fn flush(&mut self) {
            self.flushes += 1;
        }
    }

    #[test]
    fn default_apply_batch_matches_per_command() {
        let mut commands = vec![
            Command::new(CommandType::Add, 1).with_data(2.0, 3.0),
            Command::new(CommandType::SetCellValue, 7).with_data(42.0, 0.0),
            Command::new(CommandType::SpreadsheetEdit, 8).with_data(-1.5, 0.0),
            Command::new(CommandType::NoOp, 2),
            Command::new(CommandType::MatrixMultiply, 3),
        ];
        let mut unknown = Command::new(CommandType::Add, 4);
        unknown.cmd_type = 99;
        commands.push(unknown);

        let mut per_command_machine = Machine::new();
        let mut per_command = commands.clone();
        let expected: Vec<Outcome> = per_command
            .iter_mut()
            .map(|c| per_command_machine.apply(c))
            .collect();

        let mut batched_machine = Machine::new();
        let mut batched = commands.clone();
        let outcomes = <Machine as Backend>::apply_batch(&mut batched_machine, &mut batched);

        assert_eq!(outcomes.len(), commands.len());
        assert_eq!(outcomes, expected);
        assert_eq!(batched, per_command);
        assert_eq!(
            batched_machine.cell_count(),
            per_command_machine.cell_count()
        );
        for id in 0..=10 {
            assert_eq!(batched_machine.cell(id), per_command_machine.cell(id));
        }
    }

    #[test]
    fn drain_batches_in_order_and_falls_back_for_remainder() {
        let (mut tx, rx) = bounded::<8>();
        for id in 0..5u32 {
            tx.push(Command::new(CommandType::Add, id).with_data(id as f64, 1.0))
                .unwrap();
        }
        let mut engine = Engine::with_backend_and_batch_max(rx, Recording::default(), 3);
        assert_eq!(engine.batch_max(), 3);
        assert_eq!(engine.drain(), 5);
        assert_eq!(engine.processed(), 5);
        assert_eq!(engine.backend().batches, vec![vec![0, 1, 2]]);
        assert_eq!(engine.backend().singles, vec![3, 4]);

        // An empty second drain calls nothing.
        assert_eq!(engine.drain(), 0);
        assert_eq!(engine.backend().batches, vec![vec![0, 1, 2]]);
        assert_eq!(engine.backend().singles, vec![3, 4]);
        assert_eq!(engine.processed(), 5);
    }

    #[test]
    fn drain_clamps_batch_bound_to_ring() {
        // Explicit bound larger than the ring: never more than N per batch.
        let (mut tx, rx) = bounded::<4>();
        for id in 0..4u32 {
            tx.push(Command::new(CommandType::NoOp, id)).unwrap();
        }
        let mut engine = Engine::with_backend_and_batch_max(rx, Recording::default(), 100);
        assert_eq!(engine.batch_max(), 4);
        assert_eq!(engine.drain(), 4);
        assert_eq!(engine.backend().batches, vec![vec![0, 1, 2, 3]]);
        assert!(engine.backend().singles.is_empty());

        // Default bound is QUEUE_SIZE, clamped to the ring capacity.
        let (mut tx, rx) = bounded::<4>();
        for id in 0..4u32 {
            tx.push(Command::new(CommandType::NoOp, id)).unwrap();
        }
        let mut engine = Engine::with_backend(rx, Recording::default());
        assert_eq!(engine.batch_max(), 4);
        assert_eq!(engine.drain(), 4);
        assert_eq!(engine.backend().batches, vec![vec![0, 1, 2, 3]]);

        // A full-size ring uses QUEUE_SIZE as the bound.
        let (mut tx, rx) = bounded::<QUEUE_SIZE>();
        for id in 0..QUEUE_SIZE as u32 {
            tx.push(Command::new(CommandType::NoOp, id)).unwrap();
        }
        let mut engine = Engine::with_backend(rx, Recording::default());
        assert_eq!(engine.batch_max(), QUEUE_SIZE);
        assert_eq!(engine.drain(), QUEUE_SIZE);
        assert_eq!(engine.backend().batches.len(), 1);
        assert_eq!(engine.backend().batches[0].len(), QUEUE_SIZE);
    }

    #[test]
    fn zero_batch_bound_uses_per_command_path() {
        let (mut tx, rx) = bounded::<4>();
        for id in 0..3u32 {
            tx.push(Command::new(CommandType::NoOp, id)).unwrap();
        }
        let mut engine = Engine::with_backend_and_batch_max(rx, Recording::default(), 0);
        assert_eq!(engine.batch_max(), 0);
        assert_eq!(engine.drain(), 3);
        assert!(engine.backend().batches.is_empty());
        assert_eq!(engine.backend().singles, vec![0, 1, 2]);
    }

    #[test]
    fn empty_drain_does_not_call_apply_batch() {
        let (_tx, rx) = bounded::<4>();
        let mut engine = Engine::with_backend(rx, Recording::default());
        assert_eq!(engine.drain(), 0);
        assert_eq!(engine.processed(), 0);
        assert!(engine.backend().batches.is_empty());
        assert!(engine.backend().singles.is_empty());
    }

    #[test]
    fn drain_batched_preserves_order_for_machine() {
        let (mut tx, rx) = bounded::<8>();
        tx.push(Command::new(CommandType::SetCellValue, 1).with_data(10.0, 0.0))
            .unwrap();
        tx.push(Command::new(CommandType::Add, 2).with_data(2.0, 3.0))
            .unwrap();
        tx.push(Command::new(CommandType::SetCellValue, 1).with_data(20.0, 0.0))
            .unwrap();
        tx.push(Command::new(CommandType::SpreadsheetEdit, 3).with_data(30.0, 0.0))
            .unwrap();
        tx.push(Command::new(CommandType::SetCellValue, 1).with_data(40.0, 0.0))
            .unwrap();

        let mut engine = Engine::with_backend_and_batch_max(rx, Machine::new(), 4);
        assert_eq!(engine.drain(), 5);
        assert_eq!(engine.processed(), 5);
        // Batch of 4 covered commands 1-4 in order; the 5th fell back to step.
        assert_eq!(engine.machine().cell(1), Some(40.0));
        assert_eq!(engine.machine().cell(3), Some(30.0));
        assert_eq!(engine.machine().cell_count(), 2);
        assert_eq!(engine.drain(), 0);
    }

    #[test]
    fn flush_default_is_noop() {
        // The CPU Machine uses the default no-op flush.
        let mut machine = Machine::new();
        machine.flush();

        let (mut tx, rx) = bounded::<4>();
        tx.push(Command::new(CommandType::NoOp, 0)).unwrap();
        let mut engine = Engine::with_backend(rx, Recording::default());
        assert_eq!(engine.drain(), 1);
        assert_eq!(engine.backend().flushes, 0);
        engine.backend_mut().flush();
        assert_eq!(engine.backend().flushes, 1);
    }
}
