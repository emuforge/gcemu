//! Nintendo GameCube Gekko PowerPC 750CXe interpreter (M2).
#![forbid(unsafe_code)]

use gc_types::{Bus, Cycle};

/// Gekko PowerPC 750CXe processor state.
#[derive(Clone, Debug, Default)]
pub struct Gekko {
    /// Current instruction pointer (`NIA` / `PC`).
    pub pc: u32,
    /// Total Gekko cycles executed since reset.
    pub cycles: Cycle,
}

impl Gekko {
    /// Creates a power-on Gekko CPU instance.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Resets the Gekko CPU to the standard GameCube reset vector (`0xFFF0_0100`).
    pub fn reset(&mut self) {
        self.pc = 0xFFF0_0100;
        self.cycles = 0;
    }

    /// Executes instructions until `self.cycles >= deadline`.
    pub fn run_until<B: Bus>(&mut self, _bus: &mut B, deadline: Cycle) {
        if self.cycles < deadline {
            self.cycles = deadline;
        }
    }
}
