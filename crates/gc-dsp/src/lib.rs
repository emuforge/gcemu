//! Nintendo GameCube Macronix 16-bit DSP (LLE default + HLE) and ARAM DMA (M5).
#![forbid(unsafe_code)]

use gc_types::{Cycle, DmaMemory, DspInterface, DspMode, NEVER};

/// Macronix DSP subsystem hosting LLE (default) and optional HLE backends.
#[derive(Clone, Debug, Default)]
pub struct Dsp {
    /// Active DSP mode (`DspMode::Lle` by default).
    pub mode: DspMode,
    /// Last Gekko cycle caught up to.
    pub at: Cycle,
}

impl Dsp {
    /// Creates a new DSP instance in the selected execution mode.
    #[must_use]
    pub fn new(mode: DspMode) -> Self {
        Self { mode, at: 0 }
    }

    /// Resets DSP state.
    pub fn reset(&mut self) {
        self.at = 0;
    }
}

impl DspInterface for Dsp {
    fn read_mmio16(&mut self, _offset: u16, _now: Cycle) -> u16 {
        0
    }

    fn write_mmio16(&mut self, _offset: u16, _value: u16, _now: Cycle, _dma: &mut dyn DmaMemory) {}

    fn catch_up(&mut self, to: Cycle, _dma: &mut dyn DmaMemory) {
        if to > self.at {
            self.at = to;
        }
    }

    fn next_event(&self) -> Cycle {
        NEVER
    }

    fn irq_pending(&self) -> bool {
        false
    }

    fn drain_audio(&mut self, _out: &mut Vec<i16>) {}
}
