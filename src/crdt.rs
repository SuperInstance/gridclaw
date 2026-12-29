//! Last-writer-wins (LWW) cell CRDT.
//!
//! New pure-Rust code for gridclaw, mirroring the cell-merge semantics that
//! cudaclaw only ever had in CUDA (`kernels/crdt_engine.cuh` and
//! `kernels/smart_crdt.cuh`):
//!
//! - each cell is an LWW register holding `(value, timestamp, node_id)`;
//! - `compare_timestamps(ts1, node1, ts2, node2)` in the kernels says: higher
//!   `timestamp` wins; on a tie, higher `node_id` wins;
//! - `smart_crdt.cuh`'s `merge_op` rejects an update only when the current
//!   entry has strictly higher priority, so an update with *equal*
//!   `(timestamp, node_id)` overwrites whatever is stored.
//!
//! Deviation from the kernels (deliberate): gridclaw breaks an exact
//! `(timestamp, node_id)` tie by comparing the values with `f64::total_cmp`
//! (higher wins). Overwriting on an exact tie makes the kernel order-dependent
//! when a node ever reuses a timestamp with a different value; comparing the
//! value keeps `merge` a true join (commutative, associative, idempotent), so
//! two replicas that merge the same updates always converge to the same state.
//! Identical `(timestamp, node_id, value)` updates are no-ops.
//! `total_cmp` also gives a deterministic order for `-0.0`/`+0.0` and NaN.

use std::collections::HashMap;

/// The winning write for one cell: a value plus its LWW priority key.
#[derive(Debug, Clone, Copy)]
pub struct LwwCell {
    pub value: f64,
    pub timestamp: u64,
    pub node_id: u32,
}

impl LwwCell {
    pub fn new(value: f64, timestamp: u64, node_id: u32) -> Self {
        Self {
            value,
            timestamp,
            node_id,
        }
    }

    /// Priority comparison. True when `self` strictly outranks `other`.
    ///
    /// Order: `timestamp`, then `node_id` (as in the CUDA kernels), then
    /// `value` by `f64::total_cmp` (gridclaw tie-break, see module docs).
    pub fn outranks(&self, other: &LwwCell) -> bool {
        match self.timestamp.cmp(&other.timestamp) {
            std::cmp::Ordering::Greater => true,
            std::cmp::Ordering::Less => false,
            std::cmp::Ordering::Equal => match self.node_id.cmp(&other.node_id) {
                std::cmp::Ordering::Greater => true,
                std::cmp::Ordering::Less => false,
                std::cmp::Ordering::Equal => self.value.total_cmp(&other.value).is_gt(),
            },
        }
    }
}

/// A replica of the cell grid: cell id -> LWW register.
#[derive(Debug, Clone, Default)]
pub struct CrdtState {
    cells: HashMap<u32, LwwCell>,
}

impl CrdtState {
    pub fn new() -> Self {
        Self::default()
    }

    /// Offer a write for `cell`. Returns `true` if it became the cell's state.
    pub fn set(&mut self, cell: u32, value: f64, timestamp: u64, node_id: u32) -> bool {
        let incoming = LwwCell::new(value, timestamp, node_id);
        match self.cells.get(&cell) {
            Some(current) if !incoming.outranks(current) => false,
            _ => {
                self.cells.insert(cell, incoming);
                true
            }
        }
    }

    /// Merge another replica into this one, cell by cell. Returns how many
    /// cells changed. Commutative, associative and idempotent.
    pub fn merge(&mut self, other: &CrdtState) -> usize {
        let mut changed = 0;
        for (&cell, incoming) in &other.cells {
            match self.cells.get(&cell) {
                Some(current) if !incoming.outranks(current) => {}
                _ => {
                    self.cells.insert(cell, *incoming);
                    changed += 1;
                }
            }
        }
        changed
    }

    /// Winning value for `cell`, if any replica has written it.
    pub fn get(&self, cell: u32) -> Option<f64> {
        self.cells.get(&cell).map(|c| c.value)
    }

    /// Winning register (value + timestamp + node) for `cell`.
    pub fn get_cell(&self, cell: u32) -> Option<&LwwCell> {
        self.cells.get(&cell)
    }

    pub fn len(&self) -> usize {
        self.cells.len()
    }

    pub fn is_empty(&self) -> bool {
        self.cells.is_empty()
    }

    /// All registers keyed by cell id.
    pub fn cells(&self) -> &HashMap<u32, LwwCell> {
        &self.cells
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn same(a: &CrdtState, b: &CrdtState) -> bool {
        if a.len() != b.len() {
            return false;
        }
        a.cells().iter().all(|(cell, x)| {
            b.get_cell(*cell)
                .map(|y| {
                    x.value.to_bits() == y.value.to_bits()
                        && x.timestamp == y.timestamp
                        && x.node_id == y.node_id
                })
                .unwrap_or(false)
        })
    }

    fn from_updates(updates: &[(u32, f64, u64, u32)]) -> CrdtState {
        let mut s = CrdtState::new();
        for &(cell, value, ts, node) in updates {
            s.set(cell, value, ts, node);
        }
        s
    }

    #[test]
    fn empty_state_reads_none() {
        let s = CrdtState::new();
        assert!(s.is_empty());
        assert_eq!(s.len(), 0);
        assert_eq!(s.get(1), None);
        assert!(s.get_cell(1).is_none());
    }

    #[test]
    fn set_and_get_round_trip() {
        let mut s = CrdtState::new();
        assert!(s.set(7, 42.0, 10, 1));
        assert_eq!(s.get(7), Some(42.0));
        let c = s.get_cell(7).unwrap();
        assert_eq!((c.value, c.timestamp, c.node_id), (42.0, 10, 1));
        assert_eq!(s.len(), 1);
    }

    #[test]
    fn higher_timestamp_wins() {
        let mut s = CrdtState::new();
        assert!(s.set(1, 1.0, 100, 1));
        assert!(s.set(1, 2.0, 200, 1));
        assert_eq!(s.get(1), Some(2.0));

        // Older write is rejected, even from a higher node id.
        assert!(!s.set(1, 0.5, 150, 999));
        assert_eq!(s.get(1), Some(2.0));
    }

    #[test]
    fn tie_breaks_on_higher_node_id() {
        let mut s = CrdtState::new();
        assert!(s.set(1, 1.0, 100, 3));
        assert!(s.set(1, 2.0, 100, 5));
        assert_eq!(s.get(1), Some(2.0));

        // Lower node id loses the tie.
        assert!(!s.set(1, 3.0, 100, 2));
        assert_eq!(s.get(1), Some(2.0));
    }

    #[test]
    fn identical_update_is_idempotent() {
        let mut s = CrdtState::new();
        assert!(s.set(1, 5.0, 10, 2));
        assert!(!s.set(1, 5.0, 10, 2));
        assert_eq!(s.get(1), Some(5.0));
    }

    #[test]
    fn exact_key_tie_is_deterministic_by_value() {
        // Deviation from the kernel: equal (ts, node) with different values
        // resolves by f64::total_cmp, independent of arrival order.
        let a = from_updates(&[(1, 1.0, 10, 2), (1, 9.0, 10, 2)]);
        let b = from_updates(&[(1, 9.0, 10, 2), (1, 1.0, 10, 2)]);
        assert_eq!(a.get(1), Some(9.0));
        assert!(same(&a, &b));

        // Negative values and -0.0/0.0 are ordered by total_cmp too.
        let c = from_updates(&[(2, -0.0, 10, 2), (2, 0.0, 10, 2)]);
        let d = from_updates(&[(2, 0.0, 10, 2), (2, -0.0, 10, 2)]);
        assert_eq!(c.get(2).unwrap().to_bits(), 0.0f64.to_bits());
        assert!(same(&c, &d));
    }

    #[test]
    fn merge_into_empty_and_empty_merge() {
        let a = from_updates(&[(1, 1.0, 10, 1), (2, 2.0, 20, 1)]);
        let empty = CrdtState::new();

        let mut b = CrdtState::new();
        assert_eq!(b.merge(&a), 2);
        assert!(same(&b, &a));

        let mut c = a.clone();
        assert_eq!(c.merge(&empty), 0);
        assert!(same(&c, &a));
    }

    #[test]
    fn merge_commutes() {
        let a = from_updates(&[(1, 1.0, 10, 1), (2, 2.0, 10, 4), (3, 3.0, 5, 1)]);
        let b = from_updates(&[(1, 9.0, 10, 2), (2, 8.0, 20, 1), (4, 4.0, 1, 1)]);

        let mut ab = a.clone();
        ab.merge(&b);
        let mut ba = b.clone();
        ba.merge(&a);

        assert!(same(&ab, &ba));
        assert_eq!(ab.get(1), Some(9.0)); // ts tie, node 2 > node 1
        assert_eq!(ab.get(2), Some(8.0)); // ts 20 > 10
        assert_eq!(ab.get(3), Some(3.0)); // only in a
        assert_eq!(ab.get(4), Some(4.0)); // only in b
    }

    #[test]
    fn merge_is_idempotent() {
        let a = from_updates(&[(1, 1.0, 10, 1), (2, 2.0, 20, 2)]);
        let mut m = a.clone();
        assert_eq!(m.merge(&a), 0);
        assert_eq!(m.merge(&a), 0);
        assert!(same(&m, &a));
    }

    #[test]
    fn merge_is_associative() {
        let a = from_updates(&[(1, 1.0, 10, 1), (2, 2.0, 5, 1)]);
        let b = from_updates(&[(1, 3.0, 10, 2), (3, 7.0, 1, 1)]);
        let c = from_updates(&[(2, 9.0, 5, 5), (3, 8.0, 2, 1)]);

        let mut left = a.clone();
        left.merge(&b);
        left.merge(&c);

        let mut bc = b.clone();
        bc.merge(&c);
        let mut right = a.clone();
        right.merge(&bc);

        let mut ac = a.clone();
        ac.merge(&c);
        let mut acb = ac;
        acb.merge(&b);

        assert!(same(&left, &right));
        assert!(same(&left, &acb));
        assert_eq!(left.get(1), Some(3.0));
        assert_eq!(left.get(2), Some(9.0));
        assert_eq!(left.get(3), Some(8.0));
    }

    #[test]
    fn merge_reports_changed_cells_only() {
        let mut a = from_updates(&[(1, 1.0, 10, 1), (2, 2.0, 10, 1)]);
        let b = from_updates(&[(1, 5.0, 20, 1), (2, 0.0, 5, 1), (3, 3.0, 1, 1)]);
        // cell 1 changes, cell 2 loses (older), cell 3 is new -> 2 changes.
        assert_eq!(a.merge(&b), 2);
        assert_eq!(a.get(1), Some(5.0));
        assert_eq!(a.get(2), Some(2.0));
        assert_eq!(a.get(3), Some(3.0));
        // Same merge again changes nothing.
        assert_eq!(a.merge(&b), 0);
    }

    #[test]
    fn concurrent_edits_on_different_cells_do_not_conflict() {
        let mut a = CrdtState::new();
        a.set(1, 10.0, 100, 1);
        let mut b = CrdtState::new();
        b.set(2, 20.0, 90, 2);

        let mut ab = a.clone();
        ab.merge(&b);
        let mut ba = b.clone();
        ba.merge(&a);

        assert!(same(&ab, &ba));
        assert_eq!(ab.get(1), Some(10.0));
        assert_eq!(ab.get(2), Some(20.0));
    }

    #[test]
    fn concurrent_edits_on_same_cell_converge() {
        // Two nodes edit cell 1 at the same Lamport time: node 2 wins.
        let mut a = CrdtState::new();
        a.set(1, 111.0, 50, 1);
        let mut b = CrdtState::new();
        b.set(1, 222.0, 50, 2);

        let mut ab = a.clone();
        ab.merge(&b);
        let mut ba = b.clone();
        ba.merge(&a);

        assert!(same(&ab, &ba));
        assert_eq!(ab.get(1), Some(222.0));
        assert_eq!(ba.get(1), Some(222.0));
    }

    #[test]
    fn three_replicas_gossip_to_same_state() {
        let r1 = from_updates(&[(1, 1.0, 10, 1), (2, 2.0, 30, 1)]);
        let r2 = from_updates(&[(1, 5.0, 20, 2), (3, 3.0, 10, 2)]);
        let r3 = from_updates(&[(2, 9.0, 30, 3), (3, 4.0, 40, 3)]);

        // Gossip in a ring: each replica merges the other two in some order.
        let mut s1 = r1.clone();
        s1.merge(&r2);
        s1.merge(&r3);

        let mut s2 = r2.clone();
        s2.merge(&r3);
        s2.merge(&r1);

        let mut s3 = r3.clone();
        s3.merge(&r1);
        s3.merge(&r2);

        assert!(same(&s1, &s2));
        assert!(same(&s2, &s3));
        assert_eq!(s1.get(1), Some(5.0)); // ts 20 > 10
        assert_eq!(s1.get(2), Some(9.0)); // ts 30 tie -> node 3 > node 1
        assert_eq!(s1.get(3), Some(4.0)); // ts 40 > 10
    }

    #[test]
    fn merge_order_permutation_independent() {
        let updates: Vec<(u32, f64, u64, u32)> = vec![
            (1, 1.0, 10, 1),
            (1, 2.0, 10, 2),
            (1, 3.0, 9, 9),
            (2, 4.0, 7, 1),
            (2, 5.0, 7, 1),
            (3, 6.0, 0, 0),
            (4, 7.0, u64::MAX, 0),
        ];

        // Deterministic LCG permutations.
        let expected = from_updates(&updates);
        for variant in 0..16u64 {
            let mut order = updates.clone();
            let mut seed = variant.wrapping_mul(6364136223846793005).wrapping_add(1);
            for i in (1..order.len()).rev() {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let j = (seed >> 33) as usize % (i + 1);
                order.swap(i, j);
            }
            let s = from_updates(&order);
            assert!(same(&s, &expected), "variant {variant} diverged");
        }
        assert_eq!(expected.get(1), Some(2.0));
        assert_eq!(expected.get(2), Some(5.0));
    }

    #[test]
    fn nan_values_merge_deterministically() {
        let mut a = CrdtState::new();
        a.set(1, f64::NAN, 10, 1);
        let mut b = CrdtState::new();
        b.set(1, 1.0, 10, 1);

        let mut ab = a.clone();
        ab.merge(&b);
        let mut ba = b.clone();
        ba.merge(&a);
        assert!(same(&ab, &ba));
        // total_cmp orders positive NaN above 1.0.
        assert!(ab.get(1).unwrap().is_nan());
    }
}
