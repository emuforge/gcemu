//! Nintendo GameCube Macronix 16-bit DSP (LLE with legal `free_dsp_rom` v0.4
//! default + optional HLE), ARAM DMA, Audio DMA, and Audio Interface (`AI`).
//!
//! Reference: Dolphin `Core/DSP/*`, `Core/HW/DSP.{cpp,h}`, `Core/HW/DSPLLE/*`,
//! `Core/HW/DSPHLE/*`, `Core/HW/AudioInterface.{cpp,h}`, and
//! `Core/HW/StreamADPCM.{cpp,h}` (GPL-2.0-or-later -> GPL-3.0-or-later).
//! Covers retail GameCube hardware ONLY (all Wii and Triforce paths excluded).
#![forbid(unsafe_code)]

pub mod accelerator;
pub mod adpcm;
pub mod ai;
pub mod hle;
pub mod lle;
pub mod roms;

#[cfg(test)]
mod tests;

use std::collections::VecDeque;

use forge_state::{StateIo, Stateful, state_struct};
use gc_types::{
    AudioSink, Cycle, DmaMemory, Domain, DspInterface, DspMode, NEVER, TIMER_RATIO, Timed,
    map::ARAM_SIZE,
};

use crate::adpcm::{ONE_BLOCK_SIZE, SAMPLES_PER_BLOCK, StreamAdpcmDecoder};
use crate::ai::AudioInterface;
use crate::hle::DspHle;
use crate::lle::{CR_HALT, DspLle, Mailbox};

// DSP MMIO register offsets relative to `0x0C00_5000`.
/// CPU-to-DSP mailbox high 16 bits (`0xCC00_5000`).
pub const DSP_MAIL_TO_DSP_HI: u16 = 0x0000;
/// CPU-to-DSP mailbox low 16 bits (`0xCC00_5002`).
pub const DSP_MAIL_TO_DSP_LO: u16 = 0x0002;
/// DSP-to-CPU mailbox high 16 bits (`0xCC00_5004`).
pub const DSP_MAIL_FROM_DSP_HI: u16 = 0x0004;
/// DSP-to-CPU mailbox low 16 bits (`0xCC00_5006`).
pub const DSP_MAIL_FROM_DSP_LO: u16 = 0x0006;
/// DSP control and status register (`0xCC00_500A`).
pub const DSP_CONTROL: u16 = 0x000a;
/// ARAM size/layout info register (`0xCC00_5012`).
pub const AR_INFO: u16 = 0x0012;
/// ARAM mode / init-ready status register (`0xCC00_5016`, read-only).
pub const AR_MODE: u16 = 0x0016;
/// ARAM refresh timing register (`0xCC00_501A`).
pub const AR_REFRESH: u16 = 0x001a;
/// ARAM DMA MEM1 address high (`0xCC00_5020`).
pub const AR_DMA_MMADDR_H: u16 = 0x0020;
/// ARAM DMA MEM1 address low (`0xCC00_5022`).
pub const AR_DMA_MMADDR_L: u16 = 0x0022;
/// ARAM DMA ARAM address high (`0xCC00_5024`).
pub const AR_DMA_ARADDR_H: u16 = 0x0024;
/// ARAM DMA ARAM address low (`0xCC00_5026`).
pub const AR_DMA_ARADDR_L: u16 = 0x0026;
/// ARAM DMA transfer count / direction high (`0xCC00_5028`).
pub const AR_DMA_CNT_H: u16 = 0x0028;
/// ARAM DMA transfer count low (`0xCC00_502A`, write starts DMA).
pub const AR_DMA_CNT_L: u16 = 0x002a;
/// Audio DMA source address high (`0xCC00_5030`).
pub const AUDIO_DMA_START_HI: u16 = 0x0030;
/// Audio DMA source address low (`0xCC00_5032`).
pub const AUDIO_DMA_START_LO: u16 = 0x0032;
/// Audio DMA control & block length (`0xCC00_5036`).
pub const AUDIO_DMA_CONTROL_LEN: u16 = 0x0036;
/// Audio DMA blocks remaining (`0xCC00_503A`, read-only, zero-based).
pub const AUDIO_DMA_BLOCKS_LEFT: u16 = 0x003a;

// `DSP_CONTROL` (`0xCC00_500A`) bit definitions.
/// Mask of `DSP_CONTROL` bits owned by the DSP core (`CR_RESET | CR_EXTERNAL_INT | CR_HALT | CR_INIT_CODE | CR_INIT`).
pub const DSP_CONTROL_MASK: u16 = 0x0c07;
/// Audio DMA interrupt status bit (`0x0008`).
pub const INT_AID: u16 = 0x0008;
/// Audio DMA interrupt mask bit (`0x0010`).
pub const INT_AID_MASK: u16 = 0x0010;
/// ARAM DMA interrupt status bit (`0x0020`).
pub const INT_ARAM: u16 = 0x0020;
/// ARAM DMA interrupt mask bit (`0x0040`).
pub const INT_ARAM_MASK: u16 = 0x0040;
/// DSP interrupt status bit (`0x0080`).
pub const INT_DSP: u16 = 0x0080;
/// DSP interrupt mask bit (`0x0100`).
pub const INT_DSP_MASK: u16 = 0x0100;
/// ARAM DMA active flag (`0x0200`).
pub const DSP_CTRL_DMA_STATE: u16 = 0x0200;

/// Gekko cycles between LLE DSP catch-up slices while actively executing (`12,600` = 2,100 DSP cycles).
const LLE_SLICE_CYCLES: Cycle = 12_600;
/// Hardware delay before `CR_INIT_CODE` clears (`130` timebase ticks = `1,560` Gekko cycles).
const INIT_CODE_CLEAR_CYCLES: Cycle = 130 * TIMER_RATIO;
/// Delay before initial `INT_AID` fires when Audio DMA is enabled.
const AID_START_DELAY_CYCLES: Cycle = 200;
/// Gekko cycles per 32-byte ARAM DMA block (measured on real hardware).
const ARAM_CYCLES_PER_32B: Cycle = 246;
/// Maximum buffered DTK stereo sample pairs (`2,048` stereo frames = `4,096` `i16` values).
const DTK_FIFO_MAX_SAMPLES: usize = 4_096;

/// Masks a GameCube virtual or physical MEM1 address (`0x8000_0000` / `0xC000_0000` / `0x0000_0000`)
/// to its 25-bit physical MEM1 offset (`0x0000_0000..0x01FF_FFFF`).
#[inline]
#[must_use]
pub(crate) const fn mem1_phys(addr: u32) -> u32 {
    addr & 0x01ff_ffff
}

/// ARAM DMA controller register and schedule state.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AramDma {
    /// MEM1 physical address (`AR_DMA_MMADDR`).
    pub mm_addr: u32,
    /// ARAM address (`AR_DMA_ARADDR`).
    pub ar_addr: u32,
    /// Transfer count (bits 0..31) and direction (bit 31: `0` = MRAM->ARAM, `1` = ARAM->MRAM).
    pub cnt: u32,
    /// Gekko cycle at which the active ARAM DMA completes (`NEVER` if idle).
    pub complete_at: Cycle,
}

state_struct!(AramDma { mm_addr, ar_addr, cnt, complete_at });

/// Audio DMA (AID) streaming controller register and schedule state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AudioDma {
    /// Configured start address in MEM1 (`AUDIO_DMA_START`).
    pub source_addr: u32,
    /// Active MEM1 read cursor.
    pub current_addr: u32,
    /// `AUDIO_DMA_CONTROL_LEN` (bit 15 = Enable, bits 0..15 = NumBlocks of 32 bytes).
    pub control_len: u16,
    /// Remaining 32-byte blocks in the active transfer.
    pub remaining_blocks: u16,
    /// Gekko cycle of the next 32-byte (8 stereo frame) fetch (`NEVER` when disabled).
    pub next_block_at: Cycle,
}

state_struct!(AudioDma { source_addr, current_addr, control_len, remaining_blocks, next_block_at });

impl Default for AudioDma {
    fn default() -> Self {
        Self {
            source_addr: 0,
            current_addr: 0,
            control_len: 0,
            remaining_blocks: 0,
            next_block_at: NEVER,
        }
    }
}

impl AudioDma {
    /// Returns true if Audio DMA is enabled (`bit 15`).
    #[inline]
    #[must_use]
    pub const fn enabled(&self) -> bool {
        (self.control_len & 0x8000) != 0
    }

    /// Returns the configured transfer length in 32-byte blocks (`bits 0..15`).
    #[inline]
    #[must_use]
    pub const fn num_blocks(&self) -> u16 {
        self.control_len & 0x7fff
    }
}

/// Complete Nintendo GameCube Macronix DSP, ARAM DMA, Audio DMA, and Audio
/// Interface (`AI`) subsystem.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Dsp {
    /// Active DSP execution mode (`DspMode::Lle` by default).
    pub mode: DspMode,
    /// Last Gekko cycle caught up to.
    pub at: Cycle,
    /// Non-DSP-core bits of `DSP_CONTROL` (`INT_AID`, `INT_ARAM`, `INT_DSP`, masks, `DMAState`).
    pub dsp_control: u16,
    /// `AR_INFO` (`0xCC00_5012`).
    pub aram_info: u16,
    /// `AR_MODE` (`0xCC00_5016`, read-only `1` = ARAM initialized).
    pub aram_mode: u16,
    /// `AR_REFRESH` (`0xCC00_501A`, default `156`).
    pub aram_refresh: u16,
    /// ARAM DMA engine.
    pub aram_dma: AramDma,
    /// Audio DMA (AID) streaming engine.
    pub audio_dma: AudioDma,
    /// Cycle when `CR_INIT_CODE` clears (`NEVER` if inactive).
    pub init_code_clear_at: Cycle,
    /// Cycle when delayed `INT_DSP` fires (`NEVER` if none).
    pub pending_int_dsp_at: Cycle,
    /// Cycle when delayed `INT_AID` fires (`NEVER` if none).
    pub pending_int_aid_at: Cycle,
    /// Low-level Macronix 16-bit DSP core (with embedded `free_dsp_rom` v0.4).
    pub lle: DspLle,
    /// Optional high-level GameCube ucode DSP backend (`ROM`, `INIT`, `Zelda`, `AX`, `CARD`, `GBA`).
    pub hle: DspHle,
    /// Audio Interface (`0xCC00_6C00`) streaming registers and clock.
    pub ai: AudioInterface,
    /// DTK DVD streaming ADPCM decoder (`StreamADPCM`).
    pub dtk_adpcm: StreamAdpcmDecoder,
    /// Decoded DTK stereo sample queue (`[L, R, ...]`).
    pub dtk_fifo: VecDeque<i16>,
    /// Output stereo PCM ring buffer drained via [`DspInterface::drain_audio`].
    pub audio_out: Vec<i16>,
    /// Transient 48 kHz <-> 32 kHz DTK resampler phase (not savestate).
    dtk_resample_phase: u8,
    /// Transient previous DTK stereo frame for linear interpolation (not savestate).
    dtk_prev_frame: [i16; 2],
}

impl Default for Dsp {
    fn default() -> Self {
        Self::new(DspMode::default())
    }
}

impl Stateful for Dsp {
    fn state(&mut self, io: &mut StateIo) {
        self.mode.state(io);
        self.at.state(io);
        self.dsp_control.state(io);
        self.aram_info.state(io);
        self.aram_mode.state(io);
        self.aram_refresh.state(io);
        self.aram_dma.state(io);
        self.audio_dma.state(io);
        self.init_code_clear_at.state(io);
        self.pending_int_dsp_at.state(io);
        self.pending_int_aid_at.state(io);
        self.lle.state(io);
        self.hle.state(io);
        self.ai.state(io);
        self.dtk_adpcm.state(io);
        self.dtk_fifo.state(io);
        // `audio_out` is transient host playback output drained every frame.
        if io.loading() {
            self.audio_out.clear();
            self.dtk_resample_phase = 0;
            self.dtk_prev_frame = [0, 0];
        }
    }
}

impl Dsp {
    /// Savestate section four-byte tag (`DSP0`).
    pub const STATE_TAG: [u8; 4] = *b"DSP0";
    /// Savestate section format version.
    pub const STATE_VERSION: u32 = 1;

    /// Creates a new GameCube DSP subsystem in the selected execution mode
    /// (`DspMode::Lle` by default, booted with legal `free_dsp_rom` v0.4).
    #[must_use]
    pub fn new(mode: DspMode) -> Self {
        Self {
            mode,
            at: 0,
            dsp_control: CR_HALT,
            aram_info: 0,
            aram_mode: 1,
            aram_refresh: 156,
            aram_dma: AramDma { mm_addr: 0, ar_addr: 0, cnt: 0, complete_at: NEVER },
            audio_dma: AudioDma::default(),
            init_code_clear_at: NEVER,
            pending_int_dsp_at: NEVER,
            pending_int_aid_at: NEVER,
            lle: DspLle::new(),
            hle: DspHle::new(),
            ai: AudioInterface::new(),
            dtk_adpcm: StreamAdpcmDecoder::new(),
            dtk_fifo: VecDeque::with_capacity(DTK_FIFO_MAX_SAMPLES),
            audio_out: Vec::with_capacity(2048),
            dtk_resample_phase: 0,
            dtk_prev_frame: [0, 0],
        }
    }

    /// Resets the DSP, ARAM DMA, Audio DMA, Audio Interface, and DTK state.
    pub fn reset(&mut self) {
        self.at = 0;
        self.dsp_control = CR_HALT;
        self.aram_info = 0;
        self.aram_mode = 1;
        self.aram_refresh = 156;
        self.aram_dma = AramDma { mm_addr: 0, ar_addr: 0, cnt: 0, complete_at: NEVER };
        self.audio_dma = AudioDma::default();
        self.init_code_clear_at = NEVER;
        self.pending_int_dsp_at = NEVER;
        self.pending_int_aid_at = NEVER;
        self.lle.hard_reset();
        self.hle.reset();
        self.ai.reset();
        self.dtk_adpcm.reset();
        self.dtk_fifo.clear();
        self.audio_out.clear();
        self.dtk_resample_phase = 0;
        self.dtk_prev_frame = [0, 0];
    }

    /// Switches execution mode (`DspMode::Lle` vs `DspMode::Hle`) and resets
    /// the active DSP backend cleanly.
    pub fn set_mode(&mut self, mode: DspMode) {
        if self.mode != mode {
            self.mode = mode;
            self.reset();
        }
    }

    /// Saves or loads this DSP subsystem wrapped in its versioned `DSP0` section.
    pub fn state_section(&mut self, io: &mut StateIo) {
        io.section(Self::STATE_TAG, Self::STATE_VERSION, |io, _| self.state(io));
    }

    /// Returns the active Audio DMA output sample rate in Hz (`32_000` or `48_000`).
    #[must_use]
    pub const fn sample_rate(&self) -> u32 {
        self.ai.aid_sample_rate()
    }

    /// Reads a 32-bit Audio Interface (`0x0C00_6C00`) MMIO register.
    pub fn read_ai_mmio32(&mut self, offset: u16, now: Cycle) -> u32 {
        self.ai.read32(offset, now)
    }

    /// Writes a 32-bit Audio Interface (`0x0C00_6C00`) MMIO register.
    pub fn write_ai_mmio32(&mut self, offset: u16, value: u32, now: Cycle) {
        self.ai.write32(offset, value, now);
    }

    /// Returns true if the Audio Interface (`0x0C00_6C00`) is asserting `PiIrq::AI`.
    #[must_use]
    pub const fn ai_irq_pending(&self) -> bool {
        self.ai.irq_pending()
    }

    /// Decodes a 32-byte DVD DTK ADPCM block, resamples between `AIS` (`48/32 kHz`)
    /// and `AID` (`32/48 kHz`) when the two clocks differ, and queues stereo frames
    /// for mixing (or emits directly when Audio DMA is disabled).
    pub fn push_dtk_adpcm_block(&mut self, block: &[u8; ONE_BLOCK_SIZE]) {
        let mut pcm = [0i16; SAMPLES_PER_BLOCK * 2];
        self.dtk_adpcm.decode_block(block, &mut pcm);
        let ais_hz = self.ai.ais_sample_rate();
        let aid_hz = self.ai.aid_sample_rate();
        let direct_out = !self.audio_dma.enabled() && self.ai.is_playing();
        let (vol_l, vol_r) = self.ai.streaming_volume();
        let vol_l = i32::from(vol_l);
        let vol_r = i32::from(vol_r);

        let mut emit_pair = |l: i16, r: i16| {
            if direct_out {
                let sl = ((i32::from(l) * vol_l) >> 8).clamp(-0x8000, 0x7fff) as i16;
                let sr = ((i32::from(r) * vol_r) >> 8).clamp(-0x8000, 0x7fff) as i16;
                self.audio_out.push(sl);
                self.audio_out.push(sr);
            } else {
                if self.dtk_fifo.len() + 2 > DTK_FIFO_MAX_SAMPLES {
                    let _ = self.dtk_fifo.pop_front();
                    let _ = self.dtk_fifo.pop_front();
                }
                self.dtk_fifo.push_back(l);
                self.dtk_fifo.push_back(r);
            }
        };

        if ais_hz == aid_hz {
            for &[l, r] in pcm.as_chunks::<2>().0 {
                emit_pair(l, r);
                self.dtk_prev_frame = [l, r];
            }
        } else if ais_hz == 48_000 && aid_hz == 32_000 {
            // Exact 3:2 downsampling (48 kHz DTK -> 32 kHz AID):
            // phase 0: emit s0; phase 1: store s1; phase 2: emit midpoint(s1, s2).
            for &[l, r] in pcm.as_chunks::<2>().0 {
                match self.dtk_resample_phase {
                    0 => {
                        emit_pair(l, r);
                        self.dtk_resample_phase = 1;
                    }
                    1 => {
                        self.dtk_resample_phase = 2;
                    }
                    _ => {
                        let ml = ((i32::from(self.dtk_prev_frame[0]) + i32::from(l)) >> 1) as i16;
                        let mr = ((i32::from(self.dtk_prev_frame[1]) + i32::from(r)) >> 1) as i16;
                        emit_pair(ml, mr);
                        self.dtk_resample_phase = 0;
                    }
                }
                self.dtk_prev_frame = [l, r];
            }
        } else {
            // Exact 2:3 upsampling (32 kHz DTK -> 48 kHz AID):
            // phase 0: emit s0; phase 1: emit midpoint(s0, s1) and s1.
            for &[l, r] in pcm.as_chunks::<2>().0 {
                if self.dtk_resample_phase == 0 {
                    emit_pair(l, r);
                    self.dtk_resample_phase = 1;
                } else {
                    let ml = ((i32::from(self.dtk_prev_frame[0]) + i32::from(l)) >> 1) as i16;
                    let mr = ((i32::from(self.dtk_prev_frame[1]) + i32::from(r)) >> 1) as i16;
                    emit_pair(ml, mr);
                    emit_pair(l, r);
                    self.dtk_resample_phase = 0;
                }
                self.dtk_prev_frame = [l, r];
            }
        }
    }

    /// Drains all produced interleaved stereo samples directly into an [`AudioSink`].
    pub fn drain_to_sink(&mut self, sink: &mut dyn AudioSink) {
        for &[l, r] in self.audio_out.as_chunks::<2>().0 {
            sink.push_stereo_frame(l, r);
        }
        self.audio_out.clear();
    }

    /// Returns the combined `DSP_CONTROL` (`0xCC00_500A`) register value.
    fn read_dsp_control(&self) -> u16 {
        let core_bits = match self.mode {
            DspMode::Lle => self.lle.read_control_register(),
            DspMode::Hle => self.hle.read_control_register(),
        };
        (self.dsp_control & !DSP_CONTROL_MASK) | (core_bits & DSP_CONTROL_MASK)
    }

    fn raise_dsp_interrupt(&mut self, int_bits: u16) {
        self.dsp_control |= int_bits & (INT_DSP | INT_ARAM | INT_AID);
    }

    fn schedule_dsp_irq(&mut self, at: Cycle) {
        self.pending_int_dsp_at = self.pending_int_dsp_at.min(at);
    }

    fn schedule_aid_irq(&mut self, at: Cycle) {
        self.pending_int_aid_at = self.pending_int_aid_at.min(at);
    }

    fn sync_backend_irqs(&mut self, now: Cycle) {
        match self.mode {
            DspMode::Lle => {
                if self.lle.take_irq_request() {
                    self.raise_dsp_interrupt(INT_DSP);
                }
            }
            DspMode::Hle => {
                if let Some(delay) = self.hle.take_irq_delay() {
                    if delay == 0 {
                        self.raise_dsp_interrupt(INT_DSP);
                    } else {
                        self.schedule_dsp_irq(now.saturating_add(delay));
                    }
                }
            }
        }
    }

    /// Executes an ARAM <-> MEM1 DMA transfer (32-byte chunked, zero-alloc) and
    /// schedules completion (`INT_ARAM`).
    fn do_aram_dma(&mut self, now: Cycle, dma: &mut dyn DmaMemory) {
        let dir_aram_to_mram = (self.aram_dma.cnt & 0x8000_0000) != 0;
        let mut count = self.aram_dma.cnt & 0x7fff_ffff;
        let ticks = u64::from(count / 32).saturating_mul(ARAM_CYCLES_PER_32B);

        self.dsp_control |= DSP_CTRL_DMA_STATE;

        // Addresses mirror every 64 MiB on GameCube hardware.
        self.aram_dma.ar_addr &= 0x03ff_ffff;
        self.aram_dma.mm_addr &= 0x03ff_ffff;

        let aram_size = ARAM_SIZE as u32;
        let aram_mask = aram_size - 1;
        let ar_info_mode = self.aram_info & 0x000f;
        let mut buf = [0u8; 32];

        if self.aram_dma.ar_addr < aram_size {
            while count > 0 {
                let chunk = (count as usize).min(buf.len());
                if dir_aram_to_mram {
                    dma.read_aram(self.aram_dma.ar_addr & aram_mask, &mut buf[..chunk]);
                    dma.write_mem1(mem1_phys(self.aram_dma.mm_addr), &buf[..chunk]);
                } else {
                    dma.read_mem1(mem1_phys(self.aram_dma.mm_addr), &mut buf[..chunk]);
                    if ar_info_mode == 4 && self.aram_dma.ar_addr < 0x0040_0000 {
                        dma.write_aram(
                            self.aram_dma.ar_addr.wrapping_add(0x0040_0000) & aram_mask,
                            &buf[..chunk],
                        );
                    }
                    dma.write_aram(self.aram_dma.ar_addr & aram_mask, &buf[..chunk]);
                }
                self.aram_dma.mm_addr = self.aram_dma.mm_addr.wrapping_add(chunk as u32);
                self.aram_dma.ar_addr = self.aram_dma.ar_addr.wrapping_add(chunk as u32);
                count -= chunk as u32;
            }
        } else {
            // GameCube expansion / HSP space (`>= 16 MiB`, unpopulated): reads return zeros
            // into MEM1 and writes are no-ops, advancing both DMA address registers (matching
            // Dolphin `HW/DSP.cpp` so `ARInit` expansion-RAM probing observes zeroed MEM1).
            while count > 0 {
                let chunk = (count as usize).min(buf.len());
                if dir_aram_to_mram {
                    dma.write_mem1(mem1_phys(self.aram_dma.mm_addr), &buf[..chunk]);
                }
                self.aram_dma.mm_addr = self.aram_dma.mm_addr.wrapping_add(chunk as u32);
                self.aram_dma.ar_addr = self.aram_dma.ar_addr.wrapping_add(chunk as u32);
                count -= chunk as u32;
            }
        }
        self.aram_dma.cnt &= 0x8000_0000;

        if ticks == 0 {
            self.dsp_control &= !DSP_CTRL_DMA_STATE;
            self.aram_dma.complete_at = NEVER;
            self.raise_dsp_interrupt(INT_ARAM);
        } else {
            self.aram_dma.complete_at = now.saturating_add(ticks);
        }
    }

    /// Fetches one 32-byte (8 stereo frame) Audio DMA block from MEM1, mixes any
    /// queued DTK streaming audio with `AI_VOLUME`, and reloads / raises `INT_AID`
    /// when `remaining_blocks` hits zero.
    fn step_audio_dma_block(&mut self, dma: &dyn DmaMemory) {
        if !self.audio_dma.enabled() {
            self.audio_dma.next_block_at = NEVER;
            return;
        }

        let mut raw = [0u8; 32];
        dma.read_mem1(mem1_phys(self.audio_dma.current_addr), &mut raw);

        let (vol_l, vol_r) = self.ai.streaming_volume();
        let vol_l = i32::from(vol_l);
        let vol_r = i32::from(vol_r);

        // GameCube MEM1 Audio DMA buffer is big-endian interleaved [Right, Left].
        for &[r_hi, r_lo, l_hi, l_lo] in raw.as_chunks::<4>().0 {
            let mut right = i32::from(i16::from_be_bytes([r_hi, r_lo]));
            let mut left = i32::from(i16::from_be_bytes([l_hi, l_lo]));

            if self.ai.is_playing()
                && let (Some(dtk_l), Some(dtk_r)) =
                    (self.dtk_fifo.pop_front(), self.dtk_fifo.pop_front())
            {
                left += (i32::from(dtk_l) * vol_l) >> 8;
                right += (i32::from(dtk_r) * vol_r) >> 8;
            }

            self.audio_out.push(left.clamp(-0x8000, 0x7fff) as i16);
            self.audio_out.push(right.clamp(-0x8000, 0x7fff) as i16);
        }

        if self.audio_dma.remaining_blocks != 0 {
            self.audio_dma.remaining_blocks -= 1;
            self.audio_dma.current_addr = self.audio_dma.current_addr.wrapping_add(32);
        }

        if self.audio_dma.remaining_blocks == 0 {
            self.audio_dma.current_addr = self.audio_dma.source_addr;
            self.audio_dma.remaining_blocks = self.audio_dma.num_blocks();
            self.raise_dsp_interrupt(INT_AID);
        }

        let period = self.ai.aid_cycles_per_block();
        self.audio_dma.next_block_at = self.audio_dma.next_block_at.saturating_add(period);
    }

    /// Advances the DSP subsystem lazily up to Gekko cycle `to` with DMA access.
    pub fn catch_up(&mut self, to: Cycle, dma: &mut dyn DmaMemory) {
        self.catch_up_inner(to, dma);
    }

    /// Returns the earliest upcoming scheduled event cycle (or [`NEVER`] when idle).
    #[must_use]
    pub fn next_event(&self) -> Cycle {
        self.next_event_cycle()
    }

    /// Computes the earliest upcoming scheduled event cycle (or `NEVER` when idle).
    #[must_use]
    pub fn next_event_cycle(&self) -> Cycle {
        let mut next = NEVER;
        next = next.min(self.init_code_clear_at);
        next = next.min(self.aram_dma.complete_at);
        next = next.min(self.pending_int_dsp_at);
        next = next.min(self.pending_int_aid_at);
        next = next.min(self.audio_dma.next_block_at);
        next = next.min(self.ai.next_event());

        if self.mode == DspMode::Lle
            && !self.lle.is_halted()
            && !self.lle.is_in_verified_idle_loop()
        {
            next = next.min(self.at.saturating_add(LLE_SLICE_CYCLES));
        }

        next
    }

    fn next_discrete_event(&self) -> Cycle {
        let mut next = NEVER;
        next = next.min(self.init_code_clear_at);
        next = next.min(self.aram_dma.complete_at);
        next = next.min(self.pending_int_dsp_at);
        next = next.min(self.pending_int_aid_at);
        next = next.min(self.audio_dma.next_block_at);
        next
    }

    fn catch_up_inner(&mut self, to: Cycle, dma: &mut dyn DmaMemory) {
        self.catch_up_with_lle(to, dma, |lle, cycles, dma| lle.run_cycles(cycles, dma));
    }

    /// Advances the DSP lazily up to Gekko cycle `to`, executing any LLE cycles
    /// through `run_lle` (for example `gc_dsp_jit::DspJit::run_cycles`).
    pub fn catch_up_with_lle<F>(&mut self, to: Cycle, dma: &mut dyn DmaMemory, mut run_lle: F)
    where
        F: FnMut(&mut DspLle, u64, &mut dyn DmaMemory),
    {
        if to <= self.at {
            return;
        }

        while self.at < to {
            let step_to = self.next_discrete_event().min(to);

            // Advance LLE DSP core across `[self.at, step_to)` using exact 81 MHz domain ratio.
            if self.mode == DspMode::Lle && !self.lle.is_halted() {
                let old_dsp = Domain::DSP.own_at(self.at);
                let new_dsp = Domain::DSP.own_at(step_to);
                let dsp_cycles = new_dsp.saturating_sub(old_dsp);
                if dsp_cycles > 0 {
                    run_lle(&mut self.lle, dsp_cycles, dma);
                    self.sync_backend_irqs(step_to);
                }
            }

            self.at = step_to;
            self.ai.catch_up(step_to);

            if self.init_code_clear_at <= self.at {
                self.init_code_clear_at = NEVER;
                match self.mode {
                    DspMode::Lle => self.lle.clear_init_code(),
                    DspMode::Hle => self.hle.clear_init_code(),
                }
            }

            if self.aram_dma.complete_at <= self.at {
                self.aram_dma.complete_at = NEVER;
                self.dsp_control &= !DSP_CTRL_DMA_STATE;
                self.raise_dsp_interrupt(INT_ARAM);
            }

            if self.pending_int_aid_at <= self.at {
                self.pending_int_aid_at = NEVER;
                self.raise_dsp_interrupt(INT_AID);
            }

            if self.pending_int_dsp_at <= self.at {
                self.pending_int_dsp_at = NEVER;
                self.raise_dsp_interrupt(INT_DSP);
            }

            if self.audio_dma.next_block_at <= self.at {
                self.step_audio_dma_block(dma);
            }

            if self.mode == DspMode::Hle {
                self.hle.update();
                self.sync_backend_irqs(self.at);
            }
        }
    }

    /// Catches up non-DMA timers up to `now` during `read_mmio16` (which has no `DmaMemory`).
    fn catch_up_timers_only(&mut self, now: Cycle) {
        if now <= self.at {
            return;
        }
        if self.init_code_clear_at <= now {
            self.init_code_clear_at = NEVER;
            match self.mode {
                DspMode::Lle => self.lle.clear_init_code(),
                DspMode::Hle => self.hle.clear_init_code(),
            }
        }
        if self.aram_dma.complete_at <= now {
            self.aram_dma.complete_at = NEVER;
            self.dsp_control &= !DSP_CTRL_DMA_STATE;
            self.raise_dsp_interrupt(INT_ARAM);
        }
        if self.pending_int_aid_at <= now {
            self.pending_int_aid_at = NEVER;
            self.raise_dsp_interrupt(INT_AID);
        }
        if self.pending_int_dsp_at <= now {
            self.pending_int_dsp_at = NEVER;
            self.raise_dsp_interrupt(INT_DSP);
        }
    }
}

impl DspInterface for Dsp {
    fn read_mmio16(&mut self, offset: u16, now: Cycle) -> u16 {
        self.catch_up_timers_only(now);
        match offset & 0x0fff {
            DSP_MAIL_TO_DSP_HI => match self.mode {
                DspMode::Lle => self.lle.read_mailbox_high(Mailbox::Cpu),
                DspMode::Hle => self.hle.read_mailbox_high(true),
            },
            DSP_MAIL_TO_DSP_LO => match self.mode {
                DspMode::Lle => self.lle.read_mailbox_low(Mailbox::Cpu),
                DspMode::Hle => self.hle.read_mailbox_low(true),
            },
            DSP_MAIL_FROM_DSP_HI => match self.mode {
                DspMode::Lle => self.lle.read_mailbox_high(Mailbox::Dsp),
                DspMode::Hle => self.hle.read_mailbox_high(false),
            },
            DSP_MAIL_FROM_DSP_LO => {
                let val = match self.mode {
                    DspMode::Lle => self.lle.read_mailbox_low(Mailbox::Dsp),
                    DspMode::Hle => self.hle.read_mailbox_low(false),
                };
                self.sync_backend_irqs(now);
                val
            }
            DSP_CONTROL => self.read_dsp_control(),
            AR_INFO => self.aram_info,
            AR_MODE => self.aram_mode,
            AR_REFRESH => self.aram_refresh,
            AR_DMA_MMADDR_H => (self.aram_dma.mm_addr >> 16) as u16,
            AR_DMA_MMADDR_L => self.aram_dma.mm_addr as u16,
            AR_DMA_ARADDR_H => (self.aram_dma.ar_addr >> 16) as u16,
            AR_DMA_ARADDR_L => self.aram_dma.ar_addr as u16,
            AR_DMA_CNT_H => (self.aram_dma.cnt >> 16) as u16,
            AR_DMA_CNT_L => self.aram_dma.cnt as u16,
            AUDIO_DMA_START_HI => (self.audio_dma.source_addr >> 16) as u16,
            AUDIO_DMA_START_LO => self.audio_dma.source_addr as u16,
            AUDIO_DMA_CONTROL_LEN => self.audio_dma.control_len,
            AUDIO_DMA_BLOCKS_LEFT => self.audio_dma.remaining_blocks.saturating_sub(1),
            _ => 0,
        }
    }

    fn write_mmio16(&mut self, offset: u16, value: u16, now: Cycle, dma: &mut dyn DmaMemory) {
        self.catch_up_inner(now, dma);
        match offset & 0x0fff {
            DSP_MAIL_TO_DSP_HI => match self.mode {
                DspMode::Lle => self.lle.write_mailbox_high(Mailbox::Cpu, value),
                DspMode::Hle => self.hle.write_mailbox_high(value),
            },
            DSP_MAIL_TO_DSP_LO => {
                match self.mode {
                    DspMode::Lle => self.lle.write_mailbox_low(Mailbox::Cpu, value),
                    DspMode::Hle => self.hle.write_mailbox_low(value, dma),
                }
                self.sync_backend_irqs(now);
            }
            DSP_CONTROL => {
                let core_write = value & DSP_CONTROL_MASK;
                let started_init = match self.mode {
                    DspMode::Lle => self.lle.write_control_register(core_write, dma),
                    DspMode::Hle => self.hle.write_control_register(core_write),
                };
                if started_init {
                    self.init_code_clear_at = now.saturating_add(INIT_CODE_CLEAR_CYCLES);
                }

                // Resetting the DSP also clears Audio DMA control (matching Dolphin).
                if (value & 1) != 0 {
                    self.audio_dma.control_len = 0;
                    self.audio_dma.next_block_at = NEVER;
                }

                let core_bits = match self.mode {
                    DspMode::Lle => self.lle.read_control_register(),
                    DspMode::Hle => self.hle.read_control_register(),
                };

                // Update mask bits (`AID_mask`, `ARAM_mask`, `DSP_mask`) and preserve `DMAState`.
                let masks = value & (INT_AID_MASK | INT_ARAM_MASK | INT_DSP_MASK);
                let mut ints = self.dsp_control & (INT_AID | INT_ARAM | INT_DSP);
                // Write-1-to-clear interrupt status bits.
                ints &= !(value & (INT_AID | INT_ARAM | INT_DSP));
                let dma_state = self.dsp_control & DSP_CTRL_DMA_STATE;

                self.dsp_control = (core_bits & DSP_CONTROL_MASK) | masks | ints | dma_state;
                self.sync_backend_irqs(now);
            }
            AR_INFO => self.aram_info = value & 0x007f,
            AR_REFRESH => self.aram_refresh = value & 0x07ff,
            AR_DMA_MMADDR_H => {
                self.aram_dma.mm_addr =
                    (self.aram_dma.mm_addr & 0x0000_ffff) | (u32::from(value & 0x03ff) << 16);
            }
            AR_DMA_MMADDR_L => {
                self.aram_dma.mm_addr =
                    (self.aram_dma.mm_addr & 0xffff_0000) | u32::from(value & 0xffe0);
            }
            AR_DMA_ARADDR_H => {
                self.aram_dma.ar_addr =
                    (self.aram_dma.ar_addr & 0x0000_ffff) | (u32::from(value & 0x03ff) << 16);
            }
            AR_DMA_ARADDR_L => {
                self.aram_dma.ar_addr =
                    (self.aram_dma.ar_addr & 0xffff_0000) | u32::from(value & 0xffe0);
            }
            AR_DMA_CNT_H => {
                self.aram_dma.cnt =
                    (self.aram_dma.cnt & 0x0000_ffff) | (u32::from(value & 0x83ff) << 16);
            }
            AR_DMA_CNT_L => {
                self.aram_dma.cnt = (self.aram_dma.cnt & 0xffff_0000) | u32::from(value & 0xffe0);
                self.do_aram_dma(now, dma);
            }
            AUDIO_DMA_START_HI => {
                self.audio_dma.source_addr =
                    (self.audio_dma.source_addr & 0x0000_ffff) | (u32::from(value & 0x03ff) << 16);
            }
            AUDIO_DMA_START_LO => {
                self.audio_dma.source_addr =
                    (self.audio_dma.source_addr & 0xffff_0000) | u32::from(value & 0xffe0);
            }
            AUDIO_DMA_CONTROL_LEN => {
                let was_enabled = self.audio_dma.enabled();
                self.audio_dma.control_len = value;
                if !was_enabled && self.audio_dma.enabled() {
                    self.audio_dma.current_addr = self.audio_dma.source_addr;
                    self.audio_dma.remaining_blocks = self.audio_dma.num_blocks();
                    self.schedule_aid_irq(now.saturating_add(AID_START_DELAY_CYCLES));
                    self.audio_dma.next_block_at =
                        now.saturating_add(self.ai.aid_cycles_per_block());
                } else if !self.audio_dma.enabled() {
                    self.audio_dma.next_block_at = NEVER;
                }
            }
            _ => {}
        }
    }

    fn catch_up(&mut self, to: Cycle, dma: &mut dyn DmaMemory) {
        self.catch_up_inner(to, dma);
    }

    fn next_event(&self) -> Cycle {
        self.next_event_cycle()
    }

    fn irq_pending(&self) -> bool {
        // Each interrupt status bit's mask sits 1 bit to its left in `DSP_CONTROL`.
        (((self.dsp_control >> 1) & self.dsp_control) & (INT_DSP | INT_ARAM | INT_AID)) != 0
    }

    fn drain_audio(&mut self, out: &mut Vec<i16>) {
        out.extend_from_slice(&self.audio_out);
        self.audio_out.clear();
    }
}

/// Zero-sized dummy [`DmaMemory`] used by the standalone [`Timed`] trait impl.
struct NullDmaMemory;

impl DmaMemory for NullDmaMemory {
    fn read_mem1(&self, _addr: u32, dst: &mut [u8]) {
        dst.fill(0);
    }
    fn write_mem1(&mut self, _addr: u32, _src: &[u8]) {}
    fn read_aram(&self, _addr: u32, dst: &mut [u8]) {
        dst.fill(0);
    }
    fn write_aram(&mut self, _addr: u32, _src: &[u8]) {}
}

impl Timed for Dsp {
    fn next_event(&self) -> Cycle {
        self.next_event_cycle()
    }

    fn catch_up(&mut self, to: Cycle) {
        self.catch_up_inner(to, &mut NullDmaMemory);
    }
}
