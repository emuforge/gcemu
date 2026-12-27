//! GameCube Audio Interface (`0xCC00_6C00`) MMIO registers and streaming clock.
//!
//! Reference: Dolphin `Core/HW/AudioInterface.{cpp,h}` (GPL-2.0-or-later).
//!
//! Controls the AIS (DVD streaming / DTK) sample counter, interrupt timing
//! threshold, stereo streaming volume, and both AIS and AID (Audio DMA)
//! sample rates (32 kHz or 48 kHz).

use forge_state::state_struct;
use gc_types::{AUDIO_32KHZ, AUDIO_48KHZ, Cycle, Domain, NEVER, Timed};

/// AI Control Register offset (`0x0C00_6C00`).
pub const AI_CONTROL: u16 = 0x0000;
/// AI Volume Register offset (`0x0C00_6C04`).
pub const AI_VOLUME: u16 = 0x0004;
/// AI Sample Counter offset (`0x0C00_6C08`).
pub const AI_SAMPLE_COUNTER: u16 = 0x0008;
/// AI Interrupt Timing Register offset (`0x0C00_6C0C`).
pub const AI_INTERRUPT_TIMING: u16 = 0x000C;

// AI_CONTROL bit masks.
/// Sample counter / DTK playback enable (`bit 0`).
pub const AICR_PSTAT: u32 = 1 << 0;
/// AIS (streaming) frequency (`bit 1`: `0` = 32 kHz, `1` = 48 kHz).
pub const AICR_AISFR: u32 = 1 << 1;
/// AI interrupt mask (`bit 2`: `1` = enabled).
pub const AICR_AIINTMSK: u32 = 1 << 2;
/// AI interrupt status (`bit 3`; write 1 to clear).
pub const AICR_AIINT: u32 = 1 << 3;
/// AI interrupt valid gate (`bit 4`).
pub const AICR_AIINTVLD: u32 = 1 << 4;
/// Reset sample counter (`bit 5`; write 1 to clear counter).
pub const AICR_SCRESET: u32 = 1 << 5;
/// AID (Audio DMA) frequency (`bit 6`: `0` = 48 kHz, `1` = 32 kHz).
pub const AICR_AIDFR: u32 = 1 << 6;

/// GameCube Audio Interface (`0x0C00_6C00`) register and timing state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AudioInterface {
    /// `AI_CONTROL` (`0x0C00_6C00`).
    pub control: u32,
    /// `AI_VOLUME` (`0x0C00_6C04`): bits 0..8 = left, bits 8..16 = right.
    pub volume: u32,
    /// `AI_SAMPLE_COUNTER` (`0x0C00_6C08`).
    pub sample_counter: u32,
    /// `AI_INTERRUPT_TIMING` (`0x0C00_6C0C`).
    pub interrupt_timing: u32,
    /// Last Gekko cycle caught up to.
    pub at: Cycle,
    /// Sub-sample Gekko cycle anchor (cycle when playback started / counter reset).
    pub stream_origin: Cycle,
    /// Number of AIS sample ticks already folded into `sample_counter` since `stream_origin`.
    pub stream_ticks: u64,
}

state_struct!(AudioInterface {
    control,
    volume,
    sample_counter,
    interrupt_timing,
    at,
    stream_origin,
    stream_ticks,
});

impl Default for AudioInterface {
    fn default() -> Self {
        Self::new()
    }
}

impl AudioInterface {
    /// Creates a power-on Audio Interface (AIS = 48 kHz, AID = 32 kHz, paused).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            // Match Dolphin's Init: AISFR = 48 kHz (1), AIDFR = 32 kHz (1).
            control: AICR_AISFR | AICR_AIDFR,
            volume: 0,
            sample_counter: 0,
            interrupt_timing: 0,
            at: 0,
            stream_origin: 0,
            stream_ticks: 0,
        }
    }

    /// Resets the Audio Interface to power-on state.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Returns true if AIS (DTK) sample counting is enabled (`PSTAT = 1`).
    #[must_use]
    pub const fn is_playing(&self) -> bool {
        (self.control & AICR_PSTAT) != 0
    }

    /// Returns the active Audio DMA (AID) sample rate in Hz (`32_000` or `48_000`).
    #[must_use]
    pub const fn aid_sample_rate(&self) -> u32 {
        if (self.control & AICR_AIDFR) != 0 { AUDIO_32KHZ } else { AUDIO_48KHZ }
    }

    /// Returns the active Audio Streaming (AIS) sample rate in Hz (`32_000` or `48_000`).
    #[must_use]
    pub const fn ais_sample_rate(&self) -> u32 {
        if (self.control & AICR_AISFR) != 0 { AUDIO_48KHZ } else { AUDIO_32KHZ }
    }

    /// Returns the exact Gekko clock [`Domain`] for AIS sample counting.
    #[must_use]
    pub const fn ais_domain(&self) -> Domain {
        if (self.control & AICR_AISFR) != 0 { Domain::AI_48KHZ } else { Domain::AI_32KHZ }
    }

    /// Returns the Gekko cycles per 8-sample (32-byte) Audio DMA block.
    ///
    /// Exact integer values: `121_500` at 32 kHz (4 kHz block rate) and
    /// `81_000` at 48 kHz (6 kHz block rate).
    #[must_use]
    pub const fn aid_cycles_per_block(&self) -> Cycle {
        if (self.control & AICR_AIDFR) != 0 { 121_500 } else { 81_000 }
    }

    /// Returns the streaming volume `(left, right)` in `0..=255`.
    #[must_use]
    pub const fn streaming_volume(&self) -> (u8, u8) {
        ((self.volume & 0xff) as u8, ((self.volume >> 8) & 0xff) as u8)
    }

    /// Returns true if the Audio Interface is asserting `PiIrq::AI`.
    #[must_use]
    pub const fn irq_pending(&self) -> bool {
        (self.control & AICR_AIINT) != 0 && (self.control & AICR_AIINTMSK) != 0
    }

    /// Raises `AIINT` explicitly (e.g., from DVD streaming completion).
    pub fn raise_ais_interrupt(&mut self) {
        self.control |= AICR_AIINT;
    }

    /// Reads a 32-bit AI MMIO register at offset `offset` from `0x0C00_6C00`.
    pub fn read32(&mut self, offset: u16, now: Cycle) -> u32 {
        self.catch_up(now);
        match offset & 0x000f {
            AI_CONTROL => self.control,
            AI_VOLUME => self.volume,
            AI_SAMPLE_COUNTER => self.sample_counter,
            AI_INTERRUPT_TIMING => self.interrupt_timing,
            _ => 0,
        }
    }

    /// Writes a 32-bit AI MMIO register at offset `offset` from `0x0C00_6C00`.
    pub fn write32(&mut self, offset: u16, value: u32, now: Cycle) {
        self.catch_up(now);
        match offset & 0x000f {
            AI_CONTROL => {
                // Preserve sticky AIINT unless explicitly cleared by writing 1 to bit 3.
                let mut next = self.control;

                // Update mask and valid bits.
                if (value & AICR_AIINTMSK) != 0 {
                    next |= AICR_AIINTMSK;
                } else {
                    next &= !AICR_AIINTMSK;
                }
                if (value & AICR_AIINTVLD) != 0 {
                    next |= AICR_AIINTVLD;
                } else {
                    next &= !AICR_AIINTVLD;
                }

                // Update AISFR (reset sub-sample phase anchor if rate changes).
                let old_aisfr = (self.control & AICR_AISFR) != 0;
                let new_aisfr = (value & AICR_AISFR) != 0;
                if old_aisfr != new_aisfr {
                    if new_aisfr {
                        next |= AICR_AISFR;
                    } else {
                        next &= !AICR_AISFR;
                    }
                    self.stream_origin = self.at;
                    self.stream_ticks = 0;
                }

                // Update AIDFR.
                if (value & AICR_AIDFR) != 0 {
                    next |= AICR_AIDFR;
                } else {
                    next &= !AICR_AIDFR;
                }

                // Update PSTAT (start/stop streaming counter).
                let old_pstat = (self.control & AICR_PSTAT) != 0;
                let new_pstat = (value & AICR_PSTAT) != 0;
                if old_pstat != new_pstat {
                    if new_pstat {
                        next |= AICR_PSTAT;
                    } else {
                        next &= !AICR_PSTAT;
                    }
                    self.stream_origin = self.at;
                    self.stream_ticks = 0;
                }

                // Clear AIINT on write of 1.
                if (value & AICR_AIINT) != 0 {
                    next &= !AICR_AIINT;
                }

                // Reset sample counter on write of 1 to SCRESET.
                if (value & AICR_SCRESET) != 0 {
                    self.sample_counter = 0;
                    self.stream_origin = self.at;
                    self.stream_ticks = 0;
                }

                self.control = next;
            }
            AI_VOLUME => {
                self.volume = value & 0x0000_ffff;
            }
            AI_SAMPLE_COUNTER => {
                self.sample_counter = value;
                self.stream_origin = self.at;
                self.stream_ticks = 0;
            }
            AI_INTERRUPT_TIMING => {
                self.interrupt_timing = value;
            }
            _ => {}
        }
    }

    fn advance_samples(&mut self, amount: u32) {
        if amount == 0 || !self.is_playing() {
            return;
        }
        let old_plus_one = self.sample_counter.wrapping_add(1);
        self.sample_counter = self.sample_counter.wrapping_add(amount);

        // Matches Dolphin's wrap-safe range comparison for hitting `interrupt_timing`.
        if self.interrupt_timing.wrapping_sub(old_plus_one)
            <= self.sample_counter.wrapping_sub(old_plus_one)
        {
            self.control |= AICR_AIINT;
        }
    }
}

impl Timed for AudioInterface {
    fn next_event(&self) -> Cycle {
        if !self.is_playing() {
            return NEVER;
        }
        // Compute exact number of samples until `sample_counter` hits `interrupt_timing`.
        let delta = self.interrupt_timing.wrapping_sub(self.sample_counter);
        let samples_until_irq = if delta == 0 {
            // Next wrap-around (2^32 samples); clamp to 1 second period to avoid u64 overflow.
            u64::from(self.ais_sample_rate())
        } else {
            u64::from(delta).min(u64::from(self.ais_sample_rate()))
        };
        let target_ticks = self.stream_ticks.saturating_add(samples_until_irq);
        let target_cycle =
            self.stream_origin.saturating_add(self.ais_domain().gekko_at(target_ticks));
        target_cycle.max(self.at.saturating_add(1))
    }

    fn catch_up(&mut self, to: Cycle) {
        if to <= self.at {
            return;
        }
        self.at = to;
        if !self.is_playing() {
            return;
        }
        let elapsed = self.at.saturating_sub(self.stream_origin);
        let total_ticks = self.ais_domain().own_at(elapsed);
        if total_ticks > self.stream_ticks {
            let delta = (total_ticks - self.stream_ticks) as u32;
            self.stream_ticks = total_ticks;
            self.advance_samples(delta);
        }
    }
}
