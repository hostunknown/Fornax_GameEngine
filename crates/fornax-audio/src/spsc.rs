use core::cell::{Cell, UnsafeCell};
use core::marker::PhantomData;
use core::mem::MaybeUninit;
use core::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

/// Cache-line padded atomic index to eliminate false sharing between producer and consumer cores.
#[repr(align(64))]
struct CachePaddedAtomic {
    value: AtomicUsize,
}

impl CachePaddedAtomic {
    const fn new(v: usize) -> Self {
        Self {
            value: AtomicUsize::new(v),
        }
    }
}

struct SpscShared<T> {
    buffer: Box<[UnsafeCell<MaybeUninit<T>>]>,
    capacity: usize,
    mask: usize,
    /// Consumer read cursor (written exclusively by consumer, read by producer).
    head: CachePaddedAtomic,
    /// Producer write cursor (written exclusively by producer, read by consumer).
    tail: CachePaddedAtomic,
}

// SAFETY: Slots are strictly partitioned by monotonic Acquire/Release indices `head` and `tail`:
// only the single producer writes to `[tail, head + capacity)` and only the single consumer reads
// from `[head, tail)`. Thus transferring `T: Send` across threads is sound.
unsafe impl<T: Send> Sync for SpscShared<T> {}

impl<T> Drop for SpscShared<T> {
    fn drop(&mut self) {
        let mut head = self.head.value.load(Ordering::Relaxed);
        let tail = self.tail.value.load(Ordering::Relaxed);
        while head != tail {
            let slot = &self.buffer[head & self.mask];
            // SAFETY: Every element in `[head, tail)` was initialized by the producer and not yet
            // consumed. We have exclusive `&mut self` access in `Drop`.
            unsafe {
                (*slot.get()).assume_init_drop();
            }
            head = head.wrapping_add(1);
        }
    }
}

/// Wait-free Single-Producer Single-Consumer (SPSC) lock-free ring buffer.
///
/// Uses `Acquire`/`Release` atomic memory ordering with cache-line padded indices and cached
/// shadow cursors so steady-state audio rendering never blocks or locks a mutex.
pub struct SpscRing<T> {
    shared: Arc<SpscShared<T>>,
}

impl<T> SpscRing<T> {
    /// Creates a new SPSC ring buffer with capacity rounded up to the next power of two (min 2).
    pub fn new(min_capacity: usize) -> Self {
        let capacity = min_capacity.max(2).next_power_of_two();
        let mut storage = Vec::with_capacity(capacity);
        for _ in 0..capacity {
            storage.push(UnsafeCell::new(MaybeUninit::uninit()));
        }
        Self {
            shared: Arc::new(SpscShared {
                buffer: storage.into_boxed_slice(),
                capacity,
                mask: capacity - 1,
                head: CachePaddedAtomic::new(0),
                tail: CachePaddedAtomic::new(0),
            }),
        }
    }

    /// Creates and immediately splits a new SPSC ring into `(SpscProducer, SpscConsumer)`.
    pub fn channel(min_capacity: usize) -> (SpscProducer<T>, SpscConsumer<T>) {
        Self::new(min_capacity).split()
    }

    /// Splits this ring into its exclusive producer and consumer endpoints.
    pub fn split(self) -> (SpscProducer<T>, SpscConsumer<T>) {
        let producer = SpscProducer {
            shared: Arc::clone(&self.shared),
            cached_head: 0,
            _not_sync: PhantomData,
        };
        let consumer = SpscConsumer {
            shared: self.shared,
            cached_tail: 0,
            _not_sync: PhantomData,
        };
        (producer, consumer)
    }

    /// Returns the total usable capacity of the ring buffer.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.shared.capacity
    }
}

/// Wait-free producer half of an [`SpscRing`].
///
/// `Send` when `T: Send`, intentionally `!Sync` to enforce single-producer ownership at compile time.
pub struct SpscProducer<T> {
    shared: Arc<SpscShared<T>>,
    cached_head: usize,
    _not_sync: PhantomData<Cell<()>>,
}

impl<T> SpscProducer<T> {
    /// Attempts to push `value` without blocking.
    ///
    /// Returns `Err(value)` if the ring buffer is currently full.
    #[inline]
    pub fn push(&mut self, value: T) -> Result<(), T> {
        let tail = self.shared.tail.value.load(Ordering::Relaxed);
        if tail.wrapping_sub(self.cached_head) == self.shared.capacity {
            self.cached_head = self.shared.head.value.load(Ordering::Acquire);
            if tail.wrapping_sub(self.cached_head) == self.shared.capacity {
                return Err(value);
            }
        }

        let slot = &self.shared.buffer[tail & self.shared.mask];
        // SAFETY: `tail - head < capacity`, so this slot is not readable by the consumer and has
        // already been released by any prior consumer read synchronized via `head` Acquire load.
        unsafe {
            (*slot.get()).write(value);
        }
        self.shared
            .tail
            .value
            .store(tail.wrapping_add(1), Ordering::Release);
        Ok(())
    }

    /// Returns the maximum number of elements this ring can hold simultaneously.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.shared.capacity
    }

    /// Returns an approximate count of items currently queued.
    #[inline]
    pub fn len(&self) -> usize {
        let tail = self.shared.tail.value.load(Ordering::Relaxed);
        let head = self.shared.head.value.load(Ordering::Acquire);
        tail.wrapping_sub(head)
    }

    /// Returns `true` if the ring appears empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns `true` if the ring appears full.
    #[inline]
    pub fn is_full(&self) -> bool {
        self.len() == self.shared.capacity
    }
}

/// Wait-free consumer half of an [`SpscRing`].
///
/// `Send` when `T: Send`, intentionally `!Sync` to enforce single-consumer ownership at compile time.
pub struct SpscConsumer<T> {
    shared: Arc<SpscShared<T>>,
    cached_tail: usize,
    _not_sync: PhantomData<Cell<()>>,
}

impl<T> SpscConsumer<T> {
    /// Attempts to pop the oldest element without blocking.
    ///
    /// Returns `None` if the ring buffer is empty.
    #[inline]
    pub fn pop(&mut self) -> Option<T> {
        let head = self.shared.head.value.load(Ordering::Relaxed);
        if head == self.cached_tail {
            self.cached_tail = self.shared.tail.value.load(Ordering::Acquire);
            if head == self.cached_tail {
                return None;
            }
        }

        let slot = &self.shared.buffer[head & self.shared.mask];
        // SAFETY: `head != cached_tail`, and `cached_tail` was populated by an `Acquire` load of
        // `tail`, synchronizing with the producer's `Release` store after initializing this slot.
        let value = unsafe { (*slot.get()).assume_init_read() };
        self.shared
            .head
            .value
            .store(head.wrapping_add(1), Ordering::Release);
        Some(value)
    }

    /// Returns the maximum number of elements this ring can hold simultaneously.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.shared.capacity
    }

    /// Returns an approximate count of items currently available to pop.
    #[inline]
    pub fn len(&self) -> usize {
        let tail = self.shared.tail.value.load(Ordering::Acquire);
        let head = self.shared.head.value.load(Ordering::Relaxed);
        tail.wrapping_sub(head)
    }

    /// Returns `true` if no items are currently available.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}
