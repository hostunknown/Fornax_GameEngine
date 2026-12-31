use core::alloc::Layout;
use core::mem::{align_of, size_of};
use core::ptr::NonNull;

/// Ultra-fast linear bump allocator for per-frame scratch data.
///
/// Allocates objects in O(1) pointer arithmetic with zero individual frees.
/// Call [`FrameArena::reset`] once at the end of every frame to reclaim all memory
/// without returning pages to the OS allocator.
pub struct FrameArena {
    chunks: Vec<Chunk>,
    current: usize,
    chunk_size: usize,
    bytes_allocated: usize,
}

struct Chunk {
    ptr: NonNull<u8>,
    layout: Layout,
    offset: usize,
}

// SAFETY: FrameArena owns its raw allocations exclusively; no aliasing occurs across threads.
unsafe impl Send for FrameArena {}

impl Drop for Chunk {
    fn drop(&mut self) {
        unsafe {
            std::alloc::dealloc(self.ptr.as_ptr(), self.layout);
        }
    }
}

impl Chunk {
    fn new(capacity: usize) -> Self {
        let cap = capacity.max(4096);
        let layout = Layout::from_size_align(cap, 64).expect("valid arena layout");
        let raw = unsafe { std::alloc::alloc(layout) };
        let ptr = NonNull::new(raw).expect("arena allocation failed");
        Self { ptr, layout, offset: 0 }
    }

    #[inline(always)]
    fn alloc_raw(&mut self, size: usize, align: usize) -> Option<NonNull<u8>> {
        let base = self.ptr.as_ptr() as usize;
        let current = base + self.offset;
        let aligned = (current + align - 1) & !(align - 1);
        let end = aligned + size;
        if end > base + self.layout.size() {
            return None;
        }
        self.offset = end - base;
        NonNull::new(aligned as *mut u8)
    }
}

impl FrameArena {
    /// Creates a new arena with an initial backing chunk of `initial_bytes` (default >= 64 KiB).
    pub fn new(initial_bytes: usize) -> Self {
        let chunk_size = initial_bytes.max(64 * 1024);
        Self {
            chunks: vec![Chunk::new(chunk_size)],
            current: 0,
            chunk_size,
            bytes_allocated: 0,
        }
    }

    #[inline]
    fn alloc_raw(&mut self, size: usize, align: usize) -> NonNull<u8> {
        let align = align.max(1);
        if let Some(p) = self.chunks[self.current].alloc_raw(size, align) {
            self.bytes_allocated += size;
            return p;
        }
        // Try next pre-allocated chunk before requesting a fresh OS block.
        while self.current + 1 < self.chunks.len() {
            self.current += 1;
            if let Some(p) = self.chunks[self.current].alloc_raw(size, align) {
                self.bytes_allocated += size;
                return p;
            }
        }
        let next_cap = self.chunk_size.max(size + align + 64);
        self.chunks.push(Chunk::new(next_cap));
        self.current = self.chunks.len() - 1;
        let p = self.chunks[self.current]
            .alloc_raw(size, align)
            .expect("fresh chunk fits allocation");
        self.bytes_allocated += size;
        p
    }

    /// Allocates a `Copy` value in the arena and returns a mutable reference valid until `reset()`.
    #[inline]
    #[allow(clippy::mut_from_ref)]
    pub fn alloc<T: Copy>(&mut self, value: T) -> &mut T {
        let ptr = self.alloc_raw(size_of::<T>().max(1), align_of::<T>()).as_ptr() as *mut T;
        unsafe {
            ptr.write(value);
            &mut *ptr
        }
    }

    /// Copies a slice into arena memory in a single `memcpy`.
    #[inline]
    pub fn alloc_slice_copy<T: Copy>(&mut self, src: &[T]) -> &mut [T] {
        if src.is_empty() {
            return &mut [];
        }
        let bytes = core::mem::size_of_val(src);
        let ptr = self.alloc_raw(bytes, align_of::<T>()).as_ptr() as *mut T;
        unsafe {
            core::ptr::copy_nonoverlapping(src.as_ptr(), ptr, src.len());
            core::slice::from_raw_parts_mut(ptr, src.len())
        }
    }

    /// Resets all chunk offsets to zero in O(chunks) without deallocating backing pages.
    #[inline]
    pub fn reset(&mut self) {
        for chunk in &mut self.chunks {
            chunk.offset = 0;
        }
        self.current = 0;
        self.bytes_allocated = 0;
    }

    #[inline(always)]
    pub fn bytes_allocated(&self) -> usize {
        self.bytes_allocated
    }

    #[inline(always)]
    pub fn total_capacity(&self) -> usize {
        self.chunks.iter().map(|c| c.layout.size()).sum()
    }
}

impl Default for FrameArena {
    fn default() -> Self {
        Self::new(256 * 1024)
    }
}
