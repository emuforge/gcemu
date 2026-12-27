//! GameCube DSP ARAM streaming & ADPCM accelerator (`0xFFD1..0xFFDF`).
//!
//! Reference: Dolphin `Core/DSP/DSPAccelerator.{cpp,h}` (GPL-2.0-or-later).
//! Shared between DSP LLE (IFX registers) and DSP HLE (AX voice decoding).

use forge_state::state_struct;
use gc_types::DmaMemory;

const START_END_ADDRESS_MASK: u32 = 0x3fff_ffff;
const CURRENT_ADDRESS_MASK: u32 = 0xbfff_ffff;

/// Exception events raised by the DSP accelerator on address wrap/overflow.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AccelEvent {
    /// Raw ARAM read hit `end_address` (DSP Exception 3).
    RawReadEnd,
    /// Raw ARAM write completed (DSP Exception 4).
    RawWriteEnd,
    /// Sample read hit loop end (`end_address + step_size - 1`, DSP Exception 5 / ACCOV).
    SampleReadEnd,
}

/// Hardware DSP ARAM sample & ADPCM accelerator.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Accelerator {
    /// Loop / buffer start address (`ACSAH`/`ACSAL`).
    pub start_address: u32,
    /// Loop / buffer end address (`ACEAH`/`ACEAL`).
    pub end_address: u32,
    /// Current playback address (`ACCAH`/`ACCAL`).
    pub current_address: u32,
    /// Sample format register (`DSP_FORMAT`, `0xFFD1`).
    pub sample_format: u16,
    /// PCM gain multiplier (`DSP_GAIN`, `0xFFDE`).
    pub gain: i16,
    /// ADPCM / filter previous sample `y[n-1]` (`DSP_YN1`, `0xFFDB`).
    pub yn1: i16,
    /// ADPCM / filter previous sample `y[n-2]` (`DSP_YN2`, `0xFFDC`).
    pub yn2: i16,
    /// ADPCM predictor index (bits 4..6) and scale exponent (bits 0..3) (`0xFFDA`).
    pub pred_scale: u16,
    /// MMIO PCM input sample (`DSP_ACIN`, `0xFFDF`).
    pub input: u16,
    /// Internal ACCOV latch: stops reads until `YN2` is written.
    pub reads_stopped: bool,
}

state_struct!(Accelerator {
    start_address,
    end_address,
    current_address,
    sample_format,
    gain,
    yn1,
    yn2,
    pred_scale,
    input,
    reads_stopped,
});

impl Accelerator {
    /// Creates a zero-initialized accelerator.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            start_address: 0,
            end_address: 0,
            current_address: 0,
            sample_format: 0,
            gain: 0,
            yn1: 0,
            yn2: 0,
            pred_scale: 0,
            input: 0,
            reads_stopped: false,
        }
    }

    /// Resets all accelerator registers to zero.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Sets `start_address` masked to 30 bits.
    pub fn set_start_address(&mut self, addr: u32) {
        self.start_address = addr & START_END_ADDRESS_MASK;
    }

    /// Sets `end_address` masked to 30 bits.
    pub fn set_end_address(&mut self, addr: u32) {
        self.end_address = addr & START_END_ADDRESS_MASK;
    }

    /// Sets `current_address` masked to hardware bits (`0xBFFF_FFFF`).
    pub fn set_current_address(&mut self, addr: u32) {
        self.current_address = addr & CURRENT_ADDRESS_MASK;
    }

    /// Writes `YN2` and clears the internal `reads_stopped` latch.
    pub fn set_yn2(&mut self, yn2: i16) {
        self.yn2 = yn2;
        self.reads_stopped = false;
    }

    /// Writes `pred_scale` masked to 7 bits (`0x7F`).
    pub fn set_pred_scale(&mut self, pred_scale: u16) {
        self.pred_scale = pred_scale & 0x7f;
    }

    #[inline]
    fn format_size(&self) -> u16 {
        self.sample_format & 0x3
    }

    #[inline]
    fn format_decode(&self) -> u16 {
        (self.sample_format >> 2) & 0x3
    }

    #[inline]
    fn format_gain_scale(&self) -> u16 {
        (self.sample_format >> 4) & 0x3
    }

    #[inline]
    fn read_aram_u8(dma: &dyn DmaMemory, addr: u32) -> u8 {
        let mut b = [0u8; 1];
        dma.read_aram(addr & 0x00ff_ffff, &mut b);
        b[0]
    }

    #[inline]
    fn write_aram_u8(dma: &mut dyn DmaMemory, addr: u32, val: u8) {
        let b = [val];
        dma.write_aram(addr & 0x00ff_ffff, &b);
    }

    fn get_current_sample(&self, dma: &dyn DmaMemory) -> u16 {
        match self.format_size() {
            // 4-bit nibbles
            0 => {
                let byte = Self::read_aram_u8(dma, self.current_address >> 1);
                if (self.current_address & 1) != 0 {
                    u16::from(byte & 0x0f)
                } else {
                    u16::from(byte >> 4)
                }
            }
            // 8-bit
            1 => u16::from(Self::read_aram_u8(dma, self.current_address)),
            // 16-bit big-endian
            2 => {
                let base = self.current_address.wrapping_mul(2);
                let hi = Self::read_aram_u8(dma, base);
                let lo = Self::read_aram_u8(dma, base.wrapping_add(1));
                u16::from_be_bytes([hi, lo])
            }
            // Invalid format size
            _ => 0,
        }
    }

    /// Raw accelerator read (`DSP_ACDRAW`, `0xFFD3`).
    pub fn read_raw(&mut self, dma: &dyn DmaMemory) -> (u16, Option<AccelEvent>) {
        let val = self.get_current_sample(dma);
        if self.format_size() != 3 {
            self.current_address = self.current_address.wrapping_add(1);
        } else {
            self.current_address =
                (self.current_address & !3) | (self.current_address.wrapping_add(1) & 3);
        }

        let mut ev = None;
        if self.current_address.wrapping_sub(1) == self.end_address {
            self.current_address = self.start_address;
            ev = Some(AccelEvent::RawReadEnd);
        }

        self.set_current_address(self.current_address);
        (val, ev)
    }

    /// Raw accelerator write (`DSP_ACDRAW`, `0xFFD3`).
    pub fn write_raw(&mut self, value: u16, dma: &mut dyn DmaMemory) -> Option<AccelEvent> {
        // Writes are only accepted when bit 31 of `current_address` is set.
        if (self.current_address & 0x8000_0000) != 0 {
            let base = self.current_address.wrapping_mul(2);
            let [hi, lo] = value.to_be_bytes();
            Self::write_aram_u8(dma, base, hi);
            Self::write_aram_u8(dma, base.wrapping_add(1), lo);
            self.current_address = self.current_address.wrapping_add(1);
            self.set_current_address(self.current_address);
            Some(AccelEvent::RawWriteEnd)
        } else {
            None
        }
    }

    /// Decoded sample read (`DSP_ACDSAMP`, `0xFFDD`).
    ///
    /// `coefs` supplies the 16 signed ADPCM predictor coefficients (from IFX
    /// `0xFFA0..0xFFAF` in LLE, or `pb.adpcm.coefs` in AX HLE).
    pub fn read_sample(
        &mut self,
        coefs: &[i16; 16],
        dma: &dyn DmaMemory,
    ) -> (u16, Option<AccelEvent>) {
        if self.reads_stopped {
            return (0, None);
        }

        let decode_mode = self.format_decode();
        let raw_sample: i16 = if decode_mode == 1 || decode_mode == 3 {
            self.input as i16
        } else {
            self.get_current_sample(dma) as i16
        };

        let coef_idx = usize::from((self.pred_scale >> 4) & 0x7);
        let coef1 = i32::from(coefs[coef_idx * 2]);
        let coef2 = i32::from(coefs[coef_idx * 2 + 1]);

        let val: u16;
        let mut step_size: u32 = 2;

        if decode_mode == 0 {
            // ADPCM decoding
            let mut nibble = i32::from(raw_sample & 0x0f);
            if nibble >= 8 {
                nibble -= 16;
            }
            let scale = 1i32 << (self.pred_scale & 0x0f);
            let pred = (0x400 + coef1 * i32::from(self.yn1) + coef2 * i32::from(self.yn2)) >> 11;
            let sample = (scale * nibble + pred).clamp(-0x8000, 0x7fff) as i16;
            val = sample as u16;

            self.yn2 = self.yn1;
            self.yn1 = sample;
            self.current_address = self.current_address.wrapping_add(1);

            if (self.end_address & 0x0f) == 0 && self.current_address == self.end_address {
                self.current_address = self.start_address.wrapping_add(1);
            } else if (self.end_address & 0x0f) == 1
                && self.current_address == self.end_address.wrapping_sub(1)
            {
                self.current_address = self.start_address;
            } else if (self.current_address & 15) == 0 {
                let ps = Self::read_aram_u8(dma, (self.current_address & !15) >> 1);
                self.pred_scale = u16::from(ps);
                self.current_address = self.current_address.wrapping_add(2);
                step_size += 2;
            }
        } else {
            // PCM (ARAM or MMIO ACIN)
            let gain_shift: u32 = match self.format_gain_scale() {
                0 => 11,
                1 => 0,
                2 => 16,
                _ => 0,
            };
            let val32 = ((i32::from(self.gain) * i32::from(raw_sample)) >> gain_shift)
                .wrapping_add((coef1 * i32::from(self.yn1)) >> gain_shift)
                .wrapping_add((coef2 * i32::from(self.yn2)) >> gain_shift);
            let sample = val32 as i16;
            val = sample as u16;
            self.yn2 = self.yn1;
            self.yn1 = sample;
            if decode_mode != 1 {
                // Not MMIOPCMNoInc
                self.current_address = self.current_address.wrapping_add(1);
            }
        }

        let mut ev = None;
        if self.current_address == self.end_address.wrapping_add(step_size).wrapping_sub(1) {
            self.current_address = self.start_address;
            self.reads_stopped = true;
            ev = Some(AccelEvent::SampleReadEnd);
        }

        self.set_current_address(self.current_address);
        (val, ev)
    }
}
