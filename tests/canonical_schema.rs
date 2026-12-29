//! Phase 2 step 3: canonical command schema tests (`docs/PHASE2.md` §6,
//! `docs/DESIGN.md` §6).
//!
//! The published 0..=9 `CommandType` numbering and the 48-byte `Command`
//! layout are fixed; unknown wire values are rejected, never turned into NoOp.

use gridclaw::{Command, CommandType};

/// The canonical numbering from `docs/PHASE2.md` §6, written out by hand so a
/// renumbering of the enum breaks this table instead of hiding behind it.
const CANONICAL: [(u32, CommandType); 10] = [
    (0, CommandType::NoOp),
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

#[test]
fn command_type_numbering_is_fixed_at_0_to_9() {
    for (raw, kind) in CANONICAL {
        assert_eq!(kind as u32, raw, "{kind:?} must keep its published value");
        assert_eq!(CommandType::from_u32(raw), Some(kind));
    }
}

#[test]
fn command_constructs_and_decodes_with_canonical_type() {
    for (raw, kind) in CANONICAL {
        let cmd = Command::new(kind, 7);
        assert_eq!(cmd.cmd_type, raw);
        assert_eq!(cmd.kind(), Some(kind));
        assert_eq!(CommandType::from_u32(cmd.cmd_type), Some(kind));
    }
}

#[test]
fn unknown_command_type_ids_are_rejected() {
    // Every value above the published range must decode to None. Values 10+
    // are never lifecycle commands (PHASE2.md §6), and the retired cudaclaw
    // CUDA meanings (EDIT_CELL/SYNC_CRDT/SHUTDOWN) are not reused anywhere.
    for raw in 10..=1024u32 {
        assert_eq!(CommandType::from_u32(raw), None, "raw={raw}");
        let mut cmd = Command::new(CommandType::NoOp, 0);
        cmd.cmd_type = raw;
        assert_eq!(cmd.kind(), None);
        assert_eq!(
            cmd.cmd_type, raw,
            "decoding must not rewrite the wire field"
        );
    }
    for raw in [u32::MAX - 1, u32::MAX] {
        assert_eq!(CommandType::from_u32(raw), None);
    }

    // Across the scanned range there are exactly ten valid ids: 0..=9.
    let valid: Vec<u32> = (0u32..=1024)
        .filter(|&value| CommandType::from_u32(value).is_some())
        .collect();
    assert_eq!(valid, (0..=9).collect::<Vec<u32>>());
}

#[test]
fn command_layout_is_48_bytes_with_published_offsets() {
    use std::mem::{align_of, size_of};

    assert_eq!(size_of::<Command>(), 48);
    assert_eq!(align_of::<Command>(), 8);

    let cmd = Command::new(CommandType::SpreadsheetEdit, 0x1122_3344)
        .with_data(1.5, 2.5)
        .with_timestamp(0x0102_0304_0506_0708)
        .with_batch_data(0xDEAD_BEEF);
    let base = &cmd as *const Command as usize;
    let offset = |field: *const u8| field as usize - base;

    assert_eq!(offset(&cmd.cmd_type as *const u32 as *const u8), 0);
    assert_eq!(offset(&cmd.id as *const u32 as *const u8), 4);
    assert_eq!(offset(&cmd.timestamp as *const u64 as *const u8), 8);
    assert_eq!(offset(&cmd.data_a as *const f64 as *const u8), 16);
    assert_eq!(offset(&cmd.data_b as *const f64 as *const u8), 24);
    assert_eq!(offset(&cmd.result as *const f64 as *const u8), 32);
    assert_eq!(offset(&cmd.batch_data as *const u64 as *const u8), 40);
}

#[test]
fn command_field_bytes_line_up_with_canonical_offsets() {
    let cmd = Command::new(CommandType::SpreadsheetEdit, 0xA1B2_C3D4)
        .with_data(1.5, -2.25)
        .with_timestamp(0x0102_0304_0506_0708)
        .with_batch_data(0xDEAD_BEEF);
    let mut bytes = [0u8; 48];
    unsafe {
        std::ptr::copy_nonoverlapping(&cmd as *const Command as *const u8, bytes.as_mut_ptr(), 48);
    }

    assert_eq!(
        &bytes[0..4],
        &(CommandType::SpreadsheetEdit as u32).to_ne_bytes()
    );
    assert_eq!(&bytes[4..8], &0xA1B2_C3D4u32.to_ne_bytes());
    assert_eq!(&bytes[8..16], &0x0102_0304_0506_0708u64.to_ne_bytes());
    assert_eq!(&bytes[16..24], &1.5f64.to_ne_bytes());
    assert_eq!(&bytes[24..32], &(-2.25f64).to_ne_bytes());
    assert_eq!(&bytes[32..40], &0.0f64.to_ne_bytes());
    assert_eq!(&bytes[40..48], &0xDEAD_BEEFu64.to_ne_bytes());
}
