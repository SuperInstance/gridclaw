//! Command records shared by every backend.

/// Number of slots in a ring queue. Matches cudaclaw's `QUEUE_SIZE`.
pub const QUEUE_SIZE: usize = 1024;

/// Kinds of work a backend can be asked to do.
///
/// The numeric values are the canonical schema fixed by `docs/PHASE2.md` §6 at
/// 0..=9. They match cudaclaw's host-side `CommandType`; the retired CUDA
/// header (`kernels/shared_types.h`) numbered its commands differently
/// (EDIT_CELL = 1, SYNC_CRDT = 2, SHUTDOWN = 3) and must never be used as a
/// wire decoder. Unknown values decode to `None`, never silently to `NoOp`.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CommandType {
    NoOp = 0,
    Add = 1,
    Subtract = 2,
    Multiply = 3,
    Divide = 4,
    MatrixMultiply = 5,
    MemoryCopy = 6,
    Custom = 7,
    SetCellValue = 8,
    SpreadsheetEdit = 9,
}

impl CommandType {
    /// Decode a wire value. Values outside the enum return `None` instead of
    /// silently becoming `NoOp`.
    pub fn from_u32(value: u32) -> Option<Self> {
        Some(match value {
            0 => Self::NoOp,
            1 => Self::Add,
            2 => Self::Subtract,
            3 => Self::Multiply,
            4 => Self::Divide,
            5 => Self::MatrixMultiply,
            6 => Self::MemoryCopy,
            7 => Self::Custom,
            8 => Self::SetCellValue,
            9 => Self::SpreadsheetEdit,
            _ => return None,
        })
    }
}

/// A 48-byte command record.
///
/// Layout: `cmd_type` (4) + `id` (4) + `timestamp` (8) + `data_a` (8) +
/// `data_b` (8) + `result` (8) + `batch_data` (8) = 48 bytes, no padding.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Command {
    pub cmd_type: u32,
    pub id: u32,
    pub timestamp: u64,
    pub data_a: f64,
    pub data_b: f64,
    pub result: f64,
    pub batch_data: u64,
}

const _: [(); 48] = [(); std::mem::size_of::<Command>()];

impl Command {
    /// A zeroed command of the given kind and id.
    pub fn new(kind: CommandType, id: u32) -> Self {
        Self {
            cmd_type: kind as u32,
            id,
            timestamp: 0,
            data_a: 0.0,
            data_b: 0.0,
            result: 0.0,
            batch_data: 0,
        }
    }

    pub fn kind(&self) -> Option<CommandType> {
        CommandType::from_u32(self.cmd_type)
    }

    pub fn with_data(mut self, data_a: f64, data_b: f64) -> Self {
        self.data_a = data_a;
        self.data_b = data_b;
        self
    }

    pub fn with_timestamp(mut self, timestamp: u64) -> Self {
        self.timestamp = timestamp;
        self
    }

    pub fn with_batch_data(mut self, batch_data: u64) -> Self {
        self.batch_data = batch_data;
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn command_is_48_bytes() {
        assert_eq!(std::mem::size_of::<Command>(), 48);
    }

    #[test]
    fn type_round_trip() {
        for value in 0..=9 {
            assert_eq!(CommandType::from_u32(value).map(|t| t as u32), Some(value));
        }
        assert_eq!(CommandType::from_u32(10), None);
    }

    #[test]
    fn builder_sets_fields() {
        let c = Command::new(CommandType::Add, 7)
            .with_data(1.5, 2.5)
            .with_timestamp(99)
            .with_batch_data(4);
        assert_eq!(c.kind(), Some(CommandType::Add));
        assert_eq!(c.id, 7);
        assert_eq!((c.data_a, c.data_b), (1.5, 2.5));
        assert_eq!(c.timestamp, 99);
        assert_eq!(c.batch_data, 4);
    }
}
