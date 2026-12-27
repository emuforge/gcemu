//! Nintendo GameCube disc container readers and Drive Interface (DI) (M3).
#![forbid(unsafe_code)]

use gc_types::{Cycle, DiscSpeed, NEVER, Timed};

/// GameCube Drive Interface (DI) register and timing controller.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DvdInterface {
    /// Active disc speed mode (`Console` or `Fast`).
    pub speed: DiscSpeed,
    /// Last cycle to which DI timing was caught up.
    pub at: Cycle,
}

impl DvdInterface {
    /// Creates a new Drive Interface controller.
    #[must_use]
    pub fn new(speed: DiscSpeed) -> Self {
        Self { speed, at: 0 }
    }

    /// Resets DI register and transfer state.
    pub fn reset(&mut self) {
        self.at = 0;
    }
}

impl Timed for DvdInterface {
    fn next_event(&self) -> Cycle {
        NEVER
    }

    fn catch_up(&mut self, to: Cycle) {
        if to > self.at {
            self.at = to;
        }
    }
}
