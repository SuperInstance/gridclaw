//! CPU execution of commands over a cell map.

use std::collections::HashMap;

use crate::command::{Command, CommandType};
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
        match CommandType::from_u32(cmd.cmd_type) {
            Some(CommandType::NoOp) => Outcome::NoOp,
            Some(CommandType::Add) => Self::arith(cmd, cmd.data_a + cmd.data_b),
            Some(CommandType::Subtract) => Self::arith(cmd, cmd.data_a - cmd.data_b),
            Some(CommandType::Multiply) => Self::arith(cmd, cmd.data_a * cmd.data_b),
            Some(CommandType::Divide) => Self::arith(cmd, cmd.data_a / cmd.data_b),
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

    fn arith(cmd: &mut Command, value: f64) -> Outcome {
        cmd.result = value;
        Outcome::Value(value)
    }

    pub fn cell(&self, id: u32) -> Option<f64> {
        self.cells.get(&id).copied()
    }

    pub fn cell_count(&self) -> usize {
        self.cells.len()
    }
}

/// A consumer plus a `Machine`: drain a queue and execute what it holds.
pub struct Engine<const N: usize> {
    consumer: Consumer<N>,
    machine: Machine,
    processed: u64,
}

impl<const N: usize> Engine<N> {
    pub fn new(consumer: Consumer<N>) -> Self {
        Self {
            consumer,
            machine: Machine::new(),
            processed: 0,
        }
    }

    /// Run the oldest command, if any.
    pub fn step(&mut self) -> Option<Outcome> {
        let mut cmd = self.consumer.pop()?;
        let outcome = self.machine.apply(&mut cmd);
        self.processed += 1;
        Some(outcome)
    }

    /// Run everything currently queued. Returns how many commands ran.
    pub fn drain(&mut self) -> usize {
        let mut n = 0;
        while self.step().is_some() {
            n += 1;
        }
        n
    }

    pub fn machine(&self) -> &Machine {
        &self.machine
    }

    pub fn processed(&self) -> u64 {
        self.processed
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
}
