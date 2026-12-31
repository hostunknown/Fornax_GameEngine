/// Double-buffered zero-allocation per-frame event channel.
#[derive(Debug)]
pub struct EventQueue<T> {
    current: Vec<T>,
    previous: Vec<T>,
}

impl<T> Default for EventQueue<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> EventQueue<T> {
    pub fn new() -> Self {
        Self { current: Vec::new(), previous: Vec::new() }
    }

    #[inline]
    pub fn send(&mut self, event: T) {
        self.current.push(event);
    }

    /// Swaps frame buffers: events written this frame remain readable for one full frame.
    #[inline]
    pub fn swap(&mut self) {
        self.previous.clear();
        core::mem::swap(&mut self.previous, &mut self.current);
    }

    #[inline]
    pub fn read(&self) -> impl Iterator<Item = &T> {
        self.previous.iter().chain(self.current.iter())
    }

    #[inline]
    pub fn clear(&mut self) {
        self.current.clear();
        self.previous.clear();
    }
}
