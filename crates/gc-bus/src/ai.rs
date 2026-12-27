//! Flipper Audio Interface (AI, `0x0C00_6C00`).
//!
//! Controls disc streaming audio (AIS) sample counting and interrupts, volume
//! attenuation, and the DMA audio output rate selector (`AIDFR`: 32 kHz / 48 kHz).
//! Advances lazily on the 486 MHz master clock via [`Timed`].

use forge_state::{StateIo, Stateful};
use gc_types::{AUDIO_32KHZ, AUDIO_48KHZ, Cycle, Domain, NEVER, Timed};

/// AI register offsets relative to `0x0C00_6C00`.
pub mod reg {
    /// AI Control Register (`0x00`).
    pub const CONTROL: u32 = 0x00;
    /// AI Volume Register (`0x04`, left = bits 0..7, right = bits 8..15).
    pub const VOLUME: u32 = 0x04;
    /// AI Streaming Sample Counter (`0x08`).
    pub const SAMPLE_COUNTER: u32 = 0x08;
    /// AI Streaming Interrupt Timing threshold (`0x0C`).
    pub const INTERRUPT_TIMING: u32 = 0x0C;
}

/// Bitmasks for `AI_CONTROL_REGISTER` (`0x00`).
pub mod ctrl {
    /// Streaming playback / sample counter enable (`bit 0`).
    pub const PSTAT: u32 = 1 << 0;
    /// AIS streaming sample rate (`bit 1`: `0` = 32 kHz, `1` = 48 kHz).
    pub const AISFR: u32 = 1 << 1;
    /// AI interrupt mask (`bit 2`: `1` = enabled).
    pub const AIINTMSK: u32 = 1 << 2;
    /// AI interrupt status (`bit 3`, write 1 to clear).
    pub const AIINT: u32 = 1 << 3;
    /// AI interrupt valid (`bit 4`).
    pub const AIINTVLD: u32 = 1 << 4;
    /// Sample counter reset (`bit 5`, write 1 resets counter).
    pub const SCRESET: u32 = 1 << 5;
    /// AID DMA sample rate (`bit 6`: `0` = 48 kHz, `1` = 32 kHz).
    pub const AIDFR: u32 = 1 << 6;
}

/// Flipper Audio Interface state (`0x0C00_6C00`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AudioInterface {
    /// `AI_CONTROL_REGISTER` (`0x00`).
    pub control: u32,
    /// `AI_VOLUME_REGISTER` (`0x04`).
    pub volume: u32,
    /// `AI_SAMPLE_COUNTER` (`0x08`).
    pub sample_counter: u32,
    /// `AI_INTERRUPT_TIMING` (`0x0C`).
    pub interrupt_timing: u32,
    /// Last Gekko cycle timestamp at which `sample_counter` was synced.
    pub last_cycle: Cycle,
    /// Sub-sample cycle remainder when `PSTAT == 1`.
    pub cycle_remainder: u64,
}

impl Default for AudioInterface {
    fn default() -> Self {
        Self::new()
    }
}

impl AudioInterface {
    /// Creates a powered-on Audio Interface (AIS 48 kHz, AID 32 kHz, stopped).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            control: ctrl::AISFR | ctrl::AIDFR,
            volume: 0,
            sample_counter: 0,
            interrupt_timing: 0,
            last_cycle: 0,
            cycle_remainder: 0,
        }
    }

    /// Resets AI registers to power-on state.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Returns true if disc streaming audio (`PSTAT`) is active.
    #[inline]
    #[must_use]
    pub const fn is_playing(&self) -> bool {
        (self.control & ctrl::PSTAT) != 0
    }

    /// Returns the configured DSP DMA (`AID`) output sample rate in Hz (`32_000` or `48_000`).
    #[inline]
    #[must_use]
    pub const fn aid_sample_rate_hz(&self) -> u32 {
        if (self.control & ctrl::AIDFR) != 0 { AUDIO_32KHZ } else { AUDIO_48KHZ }
    }

    /// Returns the configured disc streaming (`AIS`) sample rate in Hz (`32_000` or `48_000`).
    #[inline]
    #[must_use]
    pub const fn ais_sample_rate_hz(&self) -> u32 {
        if (self.control & ctrl::AISFR) != 0 { AUDIO_48KHZ } else { AUDIO_32KHZ }
    }

    /// Returns left and right streaming volume bytes (`0..=255`).
    #[inline]
    #[must_use]
    pub const fn streaming_volume(&self) -> (u8, u8) {
        ((self.volume & 0xFF) as u8, ((self.volume >> 8) & 0xFF) as u8)
    }

    /// Returns true when the AI streaming interrupt line is asserted and unmasked.
    #[inline]
    #[must_use]
    pub const fn irq_pending(&self) -> bool {
        (self.control & ctrl::AIINT) != 0 && (self.control & ctrl::AIINTMSK) != 0
    }

    /// Returns the active AIS clock [`Domain`].
    #[inline]
    const fn ais_domain(&self) -> Domain {
        if (self.control & ctrl::AISFR) != 0 { Domain::AI_48KHZ } else { Domain::AI_32KHZ }
    }

    /// Gekko cycles per single AIS stereo sample (integer ceiling for 32 kHz).
    #[inline]
    const fn cycles_per_sample(&self) -> u64 {
        let d = self.ais_domain();
        d.gekko / d.own
    }

    /// Reads a 32-bit AI register at byte offset `offset`.
    pub fn read32(&mut self, offset: u32, now: Cycle) -> u32 {
        self.catch_up(now);
        match offset & 0xFFFC {
            reg::CONTROL => self.control,
            reg::VOLUME => self.volume,
            reg::SAMPLE_COUNTER => self.sample_counter,
            reg::INTERRUPT_TIMING => self.interrupt_timing,
            _ => 0,
        }
    }

    /// Writes a 32-bit AI register at byte offset `offset`.
    pub fn write32(&mut self, offset: u32, val: u32, now: Cycle) {
        self.catch_up(now);
        match offset & 0xFFFC {
            reg::CONTROL => {
                let was_playing = self.is_playing();
                let now_playing = (val & ctrl::PSTAT) != 0;
                // Update writable configuration bits.
                let writable =
                    ctrl::PSTAT | ctrl::AISFR | ctrl::AIINTMSK | ctrl::AIINTVLD | ctrl::AIDFR;
                let prev_int = self.control & ctrl::AIINT;
                self.control = (val & writable) | prev_int;

                if (val & ctrl::AIINT) != 0 {
                    self.control &= !ctrl::AIINT;
                }
                if (val & ctrl::SCRESET) != 0 {
                    self.sample_counter = 0;
                    self.cycle_remainder = 0;
                    self.last_cycle = now;
                }
                if now_playing && !was_playing {
                    self.last_cycle = now;
                    self.cycle_remainder = 0;
                }
            }
            reg::VOLUME => {
                self.volume = val & 0xFFFF;
            }
            reg::SAMPLE_COUNTER => {
                self.sample_counter = val;
                self.cycle_remainder = 0;
                self.last_cycle = now;
            }
            reg::INTERRUPT_TIMING => {
                self.interrupt_timing = val;
            }
            _ => {}
        }
    }
}

impl Timed for AudioInterface {
    fn next_event(&self) -> Cycle {
        if !self.is_playing() {
            return NEVER;
        }
        let samples_until = self.interrupt_timing.wrapping_sub(self.sample_counter);
        let samples = if samples_until == 0 {
            u64::from(self.ais_sample_rate_hz())
        } else {
            u64::from(samples_until)
        };
        let cps = self.cycles_per_sample();
        let needed = samples.saturating_mul(cps).saturating_sub(self.cycle_remainder);
        self.last_cycle.saturating_add(needed.max(1))
    }

    fn catch_up(&mut self, to: Cycle) {
        if to <= self.last_cycle {
            return;
        }
        let elapsed = to - self.last_cycle;
        self.last_cycle = to;
        if !self.is_playing() {
            return;
        }
        let cps = self.cycles_per_sample();
        let total = self.cycle_remainder.saturating_add(elapsed);
        let samples = total / cps;
        self.cycle_remainder = total % cps;
        if samples == 0 {
            return;
        }
        let old = self.sample_counter.wrapping_add(1);
        self.sample_counter = self.sample_counter.wrapping_add(samples as u32);
        let target_dist = self.interrupt_timing.wrapping_sub(old);
        let moved = self.sample_counter.wrapping_sub(old);
        if target_dist <= moved {
            self.control |= ctrl::AIINT;
        }
    }
}

impl Stateful for AudioInterface {
    fn state(&mut self, io: &mut StateIo) {
        self.control.state(io);
        self.volume.state(io);
        self.sample_counter.state(io);
        self.interrupt_timing.state(io);
        self.last_cycle.state(io);
        self.cycle_remainder.state(io);
    }
}

#[cfg(test)]
mod tests {
    use gc_types::lazy_matches_stepped;

    use super::*;

    #[test]
    fn ai_lazy_matches_stepped_and_fires_interrupt() {
        let mut ai = AudioInterface::new();
        ai.write32(reg::INTERRUPT_TIMING, 3, 0);
        ai.write32(reg::CONTROL, ctrl::PSTAT | ctrl::AISFR | ctrl::AIINTMSK, 0);
        assert!(lazy_matches_stepped(&ai, 0, 35_000));

        ai.catch_up(35_000);
        assert_eq!(ai.sample_counter, 3);
        assert!(ai.irq_pending());
    }
}
