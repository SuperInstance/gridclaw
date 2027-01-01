//! Bounded single-producer / single-consumer (SPSC) ring queue.
//!
//! Pure Rust, no locks, no unsafe outside the slot access in this module.
//! One `Producer` and one `Consumer` share a ring of `N` commands.

use std::cell::UnsafeCell;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

use crate::command::Command;

#[repr(C)]
struct Inner<const N: usize> {
    /// Set when the consumer half is dropped: no command can ever be consumed.
    /// Kept at the front (away from the hot head/tail line) so reading it on
    /// every push does not contend with the consumer's head updates.
    closed: AtomicBool,
    slots: UnsafeCell<[MaybeUninit<Command>; N]>,
    /// Next slot the consumer may read. Only the consumer stores to it.
    head: AtomicUsize,
    /// Next slot the producer may write. Only the producer stores to it.
    tail: AtomicUsize,
}

// SAFETY: exactly one producer and one consumer share an `Inner`. The producer
// writes `slots[tail % N]` only while `tail - head < N`, and the consumer reads
// `slots[head % N]` only while `head != tail`, so the two never touch the same
// slot concurrently. `Command` is `Copy`, so reading a slot cannot double-free.
// Producers and consumers require `&mut self`, so no two can run on one ring.
unsafe impl<const N: usize> Sync for Inner<N> {}

/// The write half of a bounded ring queue.
pub struct Producer<const N: usize> {
    inner: Arc<Inner<N>>,
}

/// The read half of a bounded ring queue.
pub struct Consumer<const N: usize> {
    inner: Arc<Inner<N>>,
}

/// Create a ring queue with `N` slots: one producer, one consumer.
pub fn bounded<const N: usize>() -> (Producer<N>, Consumer<N>) {
    assert!(N > 0, "a ring queue needs at least one slot");
    let inner = Arc::new(Inner {
        slots: UnsafeCell::new(std::array::from_fn(|_| MaybeUninit::<Command>::uninit())),
        head: AtomicUsize::new(0),
        tail: AtomicUsize::new(0),
        closed: AtomicBool::new(false),
    });
    (
        Producer {
            inner: Arc::clone(&inner),
        },
        Consumer { inner },
    )
}

impl<const N: usize> Producer<N> {
    /// Try to enqueue `cmd`. Returns the command back when the ring is full
    /// or when the consumer half has been dropped (the ring is closed).
    pub fn push(&mut self, cmd: Command) -> Result<(), Command> {
        if self.is_closed() {
            return Err(cmd);
        }
        let tail = self.inner.tail.load(Ordering::Relaxed);
        let head = self.inner.head.load(Ordering::Acquire);
        if tail.wrapping_sub(head) >= N {
            return Err(cmd);
        }
        // SAFETY: the producer owns the tail slot; the consumer cannot see it
        // until the `Release` store below, and it is not occupied because
        // `tail - head < N`.
        unsafe {
            (*self.inner.slots.get())[tail % N].write(cmd);
        }
        self.inner
            .tail
            .store(tail.wrapping_add(1), Ordering::Release);
        Ok(())
    }

    /// Number of commands currently waiting.
    pub fn len(&self) -> usize {
        let tail = self.inner.tail.load(Ordering::Relaxed);
        let head = self.inner.head.load(Ordering::Acquire);
        tail.wrapping_sub(head)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// True when the ring has no free slot.
    pub fn is_full(&self) -> bool {
        self.len() >= N
    }

    /// True once the matching `Consumer` has been dropped. A closed ring can
    /// never accept another command: `push` returns `Err(cmd)` immediately.
    pub fn is_closed(&self) -> bool {
        self.inner.closed.load(Ordering::Acquire)
    }
}

impl<const N: usize> Drop for Consumer<N> {
    fn drop(&mut self) {
        self.inner.closed.store(true, Ordering::Release);
    }
}

impl<const N: usize> Consumer<N> {
    /// Pop the oldest command, if one is waiting.
    pub fn pop(&mut self) -> Option<Command> {
        let head = self.inner.head.load(Ordering::Relaxed);
        let tail = self.inner.tail.load(Ordering::Acquire);
        if head == tail {
            return None;
        }
        // SAFETY: `head != tail` with Acquire ordering means the producer has
        // finished writing this slot; only the consumer reads it, and the ring
        // does not reuse it until the `Release` store of `head` below.
        let cmd = unsafe { (*self.inner.slots.get())[head % N].assume_init() };
        self.inner
            .head
            .store(head.wrapping_add(1), Ordering::Release);
        Some(cmd)
    }

    /// Number of commands currently waiting.
    pub fn len(&self) -> usize {
        let head = self.inner.head.load(Ordering::Relaxed);
        let tail = self.inner.tail.load(Ordering::Acquire);
        tail.wrapping_sub(head)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::command::{Command, CommandType};

    fn add(id: u32) -> Command {
        Command::new(CommandType::Add, id)
    }

    #[test]
    fn fifo_order_and_capacity() {
        let (mut tx, mut rx) = bounded::<4>();
        for id in 0..4 {
            assert!(tx.push(add(id)).is_ok());
        }
        assert!(tx.is_full());
        assert_eq!(tx.push(add(99)), Err(add(99)));
        for id in 0..4 {
            assert_eq!(rx.pop().unwrap().id, id);
        }
        assert_eq!(rx.pop(), None);
        assert!(rx.is_empty());
        assert!(tx.is_empty());
    }

    #[test]
    fn wraps_around_many_times() {
        let (mut tx, mut rx) = bounded::<8>();
        let mut next_in = 0u32;
        let mut next_out = 0u32;
        for _round in 0..1000u32 {
            for _ in 0..3 {
                assert!(tx.push(add(next_in)).is_ok());
                next_in += 1;
            }
            while let Some(cmd) = rx.pop() {
                assert_eq!(cmd.id, next_out);
                next_out += 1;
            }
        }
        assert_eq!(next_out, 3000);
    }

    #[test]
    fn dropping_consumer_closes_the_ring() {
        let (mut tx, rx) = bounded::<4>();
        assert!(!tx.is_closed());
        drop(rx);
        assert!(tx.is_closed());
        let cmd = add(7);
        assert_eq!(tx.push(cmd), Err(cmd));
        assert!(tx.is_empty());
    }

    #[test]
    fn threaded_producer_and_consumer_keep_order() {
        let (mut tx, mut rx) = bounded::<64>();
        const N: u32 = 50_000;
        let producer = std::thread::spawn(move || {
            for id in 0..N {
                let mut cmd = add(id);
                loop {
                    match tx.push(cmd) {
                        Ok(()) => break,
                        Err(back) => {
                            cmd = back;
                            std::thread::yield_now();
                        }
                    }
                }
            }
        });
        let mut expected = 0u32;
        while expected < N {
            match rx.pop() {
                Some(cmd) => {
                    assert_eq!(cmd.id, expected);
                    expected += 1;
                }
                None => std::thread::yield_now(),
            }
        }
        producer.join().unwrap();
        assert_eq!(rx.pop(), None);
    }
}
