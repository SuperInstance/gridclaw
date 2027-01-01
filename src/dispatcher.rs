//! Host-side command dispatch on top of the bounded SPSC ring.
//!
//! Trimmed port of cudaclaw's `src/dispatcher.rs`: the pure host logic — priority
//! ordering for batches, batch submission and backpressure — with every
//! CUDA/UnifiedBuffer path (`GpuDispatcher`, `AsyncGpuDispatcher`,
//! `SpinLockDispatcher`, `LockFreeDispatcher`) dropped. See `docs/PHASE1.md`.
//!
//! 0.3.0 semantics:
//! - Cell-addressed commands (`SetCellValue`, `SpreadsheetEdit`) keep the
//!   caller's `cmd.id` as their target cell. Other commands receive the
//!   sequential dispatch id in `cmd.id`, as before.
//! - `dispatch`/`dispatch_batch` return the sequential dispatch id(s).
//! - Every dispatched command gets a timestamp from an injectable `Clock`;
//!   the dispatcher enforces a strictly increasing sequence per instance
//!   (non-decreasing only if the clock reaches `u64::MAX`). The timestamp is
//!   stamped once before any backpressure sleep.
//! - Blocking dispatch panics if the `Consumer` has been dropped; use
//!   `try_dispatch`/`try_dispatch_batch` or `is_closed` to handle a closed
//!   ring without panicking.

use std::cmp::Reverse;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::command::{Command, CommandType};
use crate::queue::Producer;

/// Source of command timestamps.
///
/// Implementations need not be monotonic: `Dispatcher` clamps each command's
/// timestamp so timestamps from one dispatcher never move backwards.
pub trait Clock {
    /// Current time in microseconds since an arbitrary epoch.
    fn now_micros(&mut self) -> u64;
}

/// Default wall-clock source: microseconds since the Unix epoch.
#[derive(Debug, Clone, Copy, Default)]
pub struct SystemClock;

impl Clock for SystemClock {
    fn now_micros(&mut self) -> u64 {
        let micros = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_micros();
        micros.min(u64::MAX as u128) as u64
    }
}

/// Deterministic logical clock: returns `next` and increments it by one.
#[derive(Debug, Clone, Copy)]
pub struct LogicalClock {
    next: u64,
}

impl LogicalClock {
    pub fn new(start: u64) -> Self {
        Self { next: start }
    }
}

impl Default for LogicalClock {
    fn default() -> Self {
        Self::new(0)
    }
}

impl Clock for LogicalClock {
    fn now_micros(&mut self) -> u64 {
        let value = self.next;
        self.next = self.next.wrapping_add(1);
        value
    }
}

/// Initial backoff when the ring is full (microseconds). From cudaclaw.
const BACKOFF_INITIAL_US: u64 = 1;
/// Maximum backoff when the ring is full (microseconds). From cudaclaw.
const BACKOFF_MAX_US: u64 = 100;

/// Command priority levels for ordered dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum DispatchPriority {
    Low = 0,
    Normal = 1,
    High = 2,
    Critical = 3,
}

/// Dispatch statistics for monitoring performance.
///
/// Gridclaw's ring has no completion channel, so the dispatcher reports only
/// submission-side counters. The four always-zero completion-side fields that
/// existed in 0.2.0 (`commands_completed`, `commands_failed`,
/// `total_latency_us`, `average_latency_us`) were removed in 0.3.0; completion
/// is observed by the consumer (`Engine`).
///
/// `queue_full_count` counts failed push attempts caused by a full ring
/// (blocking backpressure retries and failed `try_dispatch` calls).
#[derive(Debug, Clone, Default)]
pub struct DispatchStats {
    pub commands_submitted: u64,
    pub peak_queue_depth: u32,
    pub queue_full_count: u64,
}

/// Host-side dispatcher that pushes commands into a bounded ring.
///
/// `C` is the timestamp source; it defaults to `SystemClock`.
pub struct Dispatcher<const N: usize, C: Clock = SystemClock> {
    producer: Producer<N>,
    clock: C,
    last_timestamp: u64,
    has_timestamp: bool,
    next_id: u32,
    commands_submitted: u64,
    peak_queue_depth: u32,
    queue_full_count: u64,
}

impl<const N: usize> Dispatcher<N, SystemClock> {
    pub fn new(producer: Producer<N>) -> Self {
        Self::with_clock(producer, SystemClock)
    }
}

impl<const N: usize, C: Clock> Dispatcher<N, C> {
    /// Build a dispatcher with a custom timestamp source. The dispatcher still
    /// enforces a strictly increasing timestamp sequence.
    pub fn with_clock(producer: Producer<N>, clock: C) -> Self {
        Self {
            producer,
            clock,
            last_timestamp: 0,
            has_timestamp: false,
            next_id: 0,
            commands_submitted: 0,
            peak_queue_depth: 0,
            queue_full_count: 0,
        }
    }

    /// Dispatch a single command, waiting for ring space with exponential
    /// backoff (the original's `dispatch_sync` without the completion wait).
    /// Returns the assigned command id.
    pub fn dispatch(&mut self, cmd: Command) -> u32 {
        let cmd_id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1);
        self.submit_to_queue(cmd, cmd_id);
        cmd_id
    }

    /// Dispatch a single command with a priority tag.
    ///
    /// As in cudaclaw, priority only orders batches
    /// (`dispatch_batch_prioritized`); a single command is submitted directly.
    pub fn dispatch_with_priority(&mut self, cmd: Command, _priority: DispatchPriority) -> u32 {
        self.dispatch(cmd)
    }

    /// Non-blocking dispatch: one push attempt. Returns `Err(cmd)` (the
    /// original command, unstamped) when the ring is full or the consumer has
    /// been dropped. A failed attempt does not consume a dispatch id; a
    /// full-ring failure increments `queue_full_count`.
    pub fn try_dispatch(&mut self, cmd: Command) -> Result<u32, Command> {
        if self.producer.is_closed() {
            return Err(cmd);
        }
        if self.producer.is_full() {
            self.queue_full_count += 1;
            return Err(cmd);
        }
        let cmd_id = self.next_id;
        let mut prepared = cmd;
        if !is_cell_command(&prepared) {
            prepared.id = cmd_id;
        }
        prepared.timestamp = self.next_timestamp();
        match self.producer.push(prepared) {
            Ok(()) => {
                self.next_id = cmd_id.wrapping_add(1);
                self.commands_submitted += 1;
                self.update_peak_queue_depth(self.producer.len() as u32);
                Ok(cmd_id)
            }
            // Defensive: the ring can only become less full when the consumer
            // drains; if it changed anyway return the original command.
            Err(_) => Err(cmd),
        }
    }

    /// Non-blocking batch dispatch: submits commands in order until the first
    /// failure and returns the commands that were queued, the number queued,
    /// and the first unqueued command (if any). Ids of queued commands are
    /// sequential.
    pub fn try_dispatch_batch(&mut self, commands: Vec<Command>) -> (Vec<u32>, Option<Command>) {
        let mut ids = Vec::with_capacity(commands.len());
        for cmd in commands {
            match self.try_dispatch(cmd) {
                Ok(id) => ids.push(id),
                Err(cmd) => return (ids, Some(cmd)),
            }
        }
        (ids, None)
    }

    /// True once the consumer half of the ring has been dropped.
    pub fn is_closed(&self) -> bool {
        self.producer.is_closed()
    }

    /// Dispatch multiple commands in batch. Command ids are assigned in order.
    pub fn dispatch_batch(&mut self, commands: Vec<Command>) -> Vec<u32> {
        let start_id = self.next_id;
        self.next_id = self.next_id.wrapping_add(commands.len() as u32);
        let mut ids = Vec::with_capacity(commands.len());
        for (i, cmd) in commands.into_iter().enumerate() {
            let cmd_id = start_id.wrapping_add(i as u32);
            self.submit_to_queue(cmd, cmd_id);
            ids.push(cmd_id);
        }
        ids
    }

    /// Dispatch a batch sorted by priority, highest first. The sort is stable,
    /// so equal priorities keep their input order.
    pub fn dispatch_batch_prioritized(
        &mut self,
        commands: Vec<(Command, DispatchPriority)>,
    ) -> Vec<u32> {
        let mut sorted = commands;
        sorted.sort_by_key(|(_, priority)| Reverse(*priority));
        let cmds_only: Vec<Command> = sorted.into_iter().map(|(cmd, _)| cmd).collect();
        self.dispatch_batch(cmds_only)
    }

    /// Snapshot dispatch statistics.
    pub fn get_stats(&self) -> DispatchStats {
        DispatchStats {
            commands_submitted: self.commands_submitted,
            peak_queue_depth: self.peak_queue_depth,
            queue_full_count: self.queue_full_count,
        }
    }

    /// Reset dispatch statistics.
    pub fn reset_stats(&mut self) {
        self.commands_submitted = 0;
        self.peak_queue_depth = 0;
        self.queue_full_count = 0;
    }

    /// Submit one command with backpressure: stamp id/timestamp once, then
    /// retry while the ring is full using exponential backoff. Panics if the
    /// consumer is dropped, because the command could never be delivered.
    fn submit_to_queue(&mut self, mut cmd: Command, cmd_id: u32) {
        if !is_cell_command(&cmd) {
            cmd.id = cmd_id;
        }
        cmd.timestamp = self.next_timestamp();

        let mut backoff = BACKOFF_INITIAL_US;
        loop {
            match self.producer.push(cmd) {
                Ok(()) => {
                    self.commands_submitted += 1;
                    self.update_peak_queue_depth(self.producer.len() as u32);
                    return;
                }
                Err(returned) => {
                    // Closed ring: the consumer is gone, so retrying can never
                    // succeed. Fail fast instead of spinning forever.
                    if self.producer.is_closed() {
                        panic!(
                            "gridclaw: Dispatcher consumer dropped; command {cmd_id} cannot be delivered (use try_dispatch or keep the Consumer alive)"
                        );
                    }
                    // Queue full - apply backpressure.
                    cmd = returned;
                    self.queue_full_count += 1;
                    std::thread::sleep(Duration::from_micros(backoff));
                    backoff = (backoff * 2).min(BACKOFF_MAX_US);
                }
            }
        }
    }

    /// Read the clock and clamp to a strictly increasing sequence (saturating
    /// at `u64::MAX`), so an injected backwards clock cannot reorder writes.
    fn next_timestamp(&mut self) -> u64 {
        let now = self.clock.now_micros();
        let stamp = if !self.has_timestamp || now > self.last_timestamp {
            now
        } else if self.last_timestamp == u64::MAX {
            u64::MAX
        } else {
            self.last_timestamp + 1
        };
        self.last_timestamp = stamp;
        self.has_timestamp = true;
        stamp
    }

    /// Update peak queue depth.
    fn update_peak_queue_depth(&mut self, depth: u32) {
        if depth > self.peak_queue_depth {
            self.peak_queue_depth = depth;
        }
    }
}

/// Cell-addressed commands keep the caller's `cmd.id` as the target cell.
#[inline]
fn is_cell_command(cmd: &Command) -> bool {
    let kind = cmd.cmd_type;
    kind == CommandType::SetCellValue as u32 || kind == CommandType::SpreadsheetEdit as u32
}

/// Create a simple add command for testing.
pub fn create_add_command(a: f32, b: f32) -> Command {
    Command::new(CommandType::Add, 0).with_data(a as f64, b as f64)
}

/// Create a batch of add commands.
pub fn create_add_batch(pairs: Vec<(f32, f32)>) -> Vec<Command> {
    pairs
        .into_iter()
        .enumerate()
        .map(|(i, (a, b))| Command::new(CommandType::Add, i as u32).with_data(a as f64, b as f64))
        .collect()
}

/// Create a NOOP command.
pub fn create_noop_command(id: u32) -> Command {
    Command::new(CommandType::NoOp, id)
}

/// Create a batch of NOOP commands.
pub fn create_noop_batch(count: u64) -> Vec<Command> {
    (0..count)
        .map(|i| Command::new(CommandType::NoOp, i as u32))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::command::CommandType;
    use crate::queue::bounded;

    #[test]
    fn test_stats_initialization() {
        let stats = DispatchStats::default();
        assert_eq!(stats.commands_submitted, 0);
        assert_eq!(stats.peak_queue_depth, 0);
        assert_eq!(stats.queue_full_count, 0);
    }

    #[test]
    fn test_priority_ordering() {
        assert!(DispatchPriority::Critical > DispatchPriority::High);
        assert!(DispatchPriority::High > DispatchPriority::Normal);
        assert!(DispatchPriority::Normal > DispatchPriority::Low);
    }

    #[test]
    fn test_create_add_command() {
        let cmd = create_add_command(1.0, 2.0);
        assert_eq!(cmd.cmd_type, CommandType::Add as u32);
        let data_a = cmd.data_a;
        let data_b = cmd.data_b;
        assert_eq!(data_a, 1.0);
        assert_eq!(data_b, 2.0);
    }

    #[test]
    fn test_create_add_batch() {
        let pairs = vec![(1.0, 2.0), (3.0, 4.0), (5.0, 6.0)];
        let commands = create_add_batch(pairs);

        assert_eq!(commands.len(), 3);
        let data_a_0 = commands[0].data_a;
        assert_eq!(data_a_0, 1.0);
        let data_a_1 = commands[1].data_a;
        assert_eq!(data_a_1, 3.0);
        let data_a_2 = commands[2].data_a;
        assert_eq!(data_a_2, 5.0);
    }

    #[test]
    fn test_create_noop_command() {
        let cmd = create_noop_command(42);
        assert_eq!(cmd.cmd_type, CommandType::NoOp as u32);
        assert_eq!(cmd.id, 42);
    }

    #[test]
    fn test_create_noop_batch() {
        let commands = create_noop_batch(100);
        assert_eq!(commands.len(), 100);
        assert_eq!(commands[0].id, 0);
        assert_eq!(commands[99].id, 99);
    }

    #[test]
    fn dispatch_stamps_id_and_timestamp() {
        let (tx, mut rx) = bounded::<8>();
        let mut dispatcher = Dispatcher::new(tx);
        let id = dispatcher.dispatch(Command::new(CommandType::Add, 99).with_data(1.0, 2.0));
        assert_eq!(id, 0);
        let cmd = rx.pop().unwrap();
        assert_eq!(cmd.id, 0);
        assert!(cmd.timestamp > 0);
        assert_eq!((cmd.data_a, cmd.data_b), (1.0, 2.0));
        let stats = dispatcher.get_stats();
        assert_eq!(stats.commands_submitted, 1);
        assert_eq!(stats.peak_queue_depth, 1);
        assert_eq!(stats.queue_full_count, 0);
    }

    #[test]
    fn dispatch_batch_assigns_sequential_ids() {
        let (tx, mut rx) = bounded::<8>();
        let mut dispatcher = Dispatcher::new(tx);
        let ids = dispatcher.dispatch_batch(create_add_batch(vec![(1.0, 2.0), (3.0, 4.0)]));
        assert_eq!(ids, vec![0, 1]);
        let first = rx.pop().unwrap();
        let second = rx.pop().unwrap();
        assert_eq!(first.id, 0);
        assert_eq!(second.id, 1);
        assert_eq!(dispatcher.get_stats().commands_submitted, 2);
    }

    #[test]
    fn dispatch_batch_prioritized_runs_highest_first() {
        let (tx, mut rx) = bounded::<8>();
        let mut dispatcher = Dispatcher::new(tx);
        let batch = vec![
            (
                Command::new(CommandType::Add, 0).with_data(1.0, 0.0),
                DispatchPriority::Low,
            ),
            (
                Command::new(CommandType::Add, 0).with_data(2.0, 0.0),
                DispatchPriority::Critical,
            ),
            (
                Command::new(CommandType::Add, 0).with_data(3.0, 0.0),
                DispatchPriority::Normal,
            ),
            (
                Command::new(CommandType::Add, 0).with_data(5.0, 0.0),
                DispatchPriority::Normal,
            ),
            (
                Command::new(CommandType::Add, 0).with_data(4.0, 0.0),
                DispatchPriority::High,
            ),
        ];
        let ids = dispatcher.dispatch_batch_prioritized(batch);
        assert_eq!(ids, vec![0, 1, 2, 3, 4]);
        let order: Vec<f64> = std::iter::from_fn(|| rx.pop()).map(|c| c.data_a).collect();
        assert_eq!(order, vec![2.0, 4.0, 3.0, 5.0, 1.0]);
    }

    #[test]
    fn dispatch_waits_when_queue_is_full() {
        let (tx, mut rx) = bounded::<2>();
        let mut dispatcher = Dispatcher::new(tx);
        dispatcher.dispatch(Command::new(CommandType::NoOp, 0));
        dispatcher.dispatch(Command::new(CommandType::NoOp, 0));
        assert_eq!(dispatcher.get_stats().peak_queue_depth, 2);

        // A batch of three blocks until the consumer drains the full ring.
        let handle = std::thread::spawn(move || {
            let ids = dispatcher.dispatch_batch(create_noop_batch(3));
            (dispatcher, ids)
        });
        // Give the producer time to observe the full ring, then drain.
        std::thread::sleep(Duration::from_millis(20));
        let mut received = 0usize;
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while received < 5 {
            if rx.pop().is_some() {
                received += 1;
            } else if std::time::Instant::now() > deadline {
                break;
            } else {
                std::thread::yield_now();
            }
        }
        let (dispatcher, ids) = handle.join().unwrap();
        assert_eq!(received, 5);
        assert_eq!(ids, vec![2, 3, 4]);
        let stats = dispatcher.get_stats();
        assert_eq!(stats.commands_submitted, 5);
        assert!(stats.queue_full_count >= 1);
        assert_eq!(stats.peak_queue_depth, 2);
    }

    #[test]
    fn reset_stats_clears_counters() {
        let (tx, _rx) = bounded::<4>();
        let mut dispatcher = Dispatcher::new(tx);
        dispatcher.dispatch(Command::new(CommandType::NoOp, 0));
        dispatcher.reset_stats();
        let stats = dispatcher.get_stats();
        assert_eq!(stats.commands_submitted, 0);
        assert_eq!(stats.peak_queue_depth, 0);
        assert_eq!(stats.queue_full_count, 0);
    }
}
