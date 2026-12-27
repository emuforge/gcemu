//! High-level emulation of the GameCube Zelda / JAudio DSP microcode.
//!
//! Reference: Dolphin `Core/HW/DSPHLE/UCodes/Zelda.{cpp,h}` (GPL-2.0-or-later).
//! GameCube-only (all Wii `NO_ARAM` ucodes excluded). Required for
//! *Mario Kart: Double Dash!!* (`0x2FCDF1EC`), *The Wind Waker*, *Super Mario
//! Sunshine*, *Luigi's Mansion*, *Pikmin 1/2*, *Twilight Princess GC*, and GC IPL.

use forge_state::{StateIo, Stateful, state_enum, state_struct};
use gc_types::DmaMemory;

use crate::hle::ucodes::process_gba_crypto;
use crate::hle::{
    DSP_FRAME_END, DSP_INIT, DSP_SYNC, HleAction, MAIL_CONTINUE, MAIL_NEW_UCODE, MAIL_RESET,
    MAIL_RESUME, MailHandler, TASK_MAIL_MASK, TASK_MAIL_TO_DSP, UCODE_ROM, read_mem1_be_i16s,
    read_mem1_be_u16s, write_mem1_be_i16s, write_mem1_be_u16s,
};

// GameCube Zelda ucode variant flags (Wii `NO_ARAM` excluded).
const MAKE_DOLBY_LOUDER: u32 = 0x0002;
const LIGHT_PROTOCOL: u32 = 0x0004;
const FOUR_MIXING_DESTS: u32 = 0x0008;
const TINY_VPB: u32 = 0x0010;
const VOLUME_EXPLICIT_STEP: u32 = 0x0020;
const SYNC_PER_FRAME: u32 = 0x0040;
const NO_CMD_0D: u32 = 0x0080;
const SUPPORTS_GBA_CRYPTO: u32 = 0x0100;
const WEIRD_CMD_0C: u32 = 0x0200;
const COMBINED_CMD_0D: u32 = 0x0400;

/// Returns the GameCube-only Zelda ucode feature flags for `crc`.
#[must_use]
pub const fn zelda_flags_for_crc(crc: u32) -> u32 {
    match crc {
        // GC IPL NTSC
        0x24b2_2038 => {
            LIGHT_PROTOCOL
                | FOUR_MIXING_DESTS
                | TINY_VPB
                | VOLUME_EXPLICIT_STEP
                | NO_CMD_0D
                | WEIRD_CMD_0C
        }
        // GC IPL PAL
        0x6ba3_b3ea => LIGHT_PROTOCOL | FOUR_MIXING_DESTS | NO_CMD_0D,
        // Pikmin 1 GC NTSC Demo / Pikmin 1 GC NTSC / Animal Crossing
        0xdf05_9f68 | 0x4be6_a5cb => LIGHT_PROTOCOL | NO_CMD_0D | SUPPORTS_GBA_CRYPTO,
        // Luigi's Mansion
        0x42f6_4ac4 => LIGHT_PROTOCOL | NO_CMD_0D | WEIRD_CMD_0C,
        // Pikmin 1 GC PAL / Super Mario Sunshine
        0x267f_d05a | 0x56d3_6052 => SYNC_PER_FRAME | NO_CMD_0D,
        // Zelda: The Wind Waker
        0x8684_0740 => 0,
        // Mario Kart: Double Dash!! / Zelda FSA / Pikmin 2 GC / Zelda CE
        0x2fcd_f1ec => MAKE_DOLBY_LOUDER,
        // Zelda: Twilight Princess GC / DK Jungle Beat GC
        0x6ca3_3a6d => MAKE_DOLBY_LOUDER | COMBINED_CMD_0D,
        _ => MAKE_DOLBY_LOUDER,
    }
}

const FRAME_SAMPLES: usize = 0x50; // 80 samples per Zelda audio frame
type MixingBuffer = [i16; FRAME_SAMPLES];

// Zelda mixing buffer indices inside `ZeldaAudioRenderer::bufs`.
const BUF_FRONT_L: usize = 0;
const BUF_FRONT_R: usize = 1;
const BUF_BACK_L: usize = 2;
const BUF_BACK_R: usize = 3;
const BUF_FRONT_L_REV: usize = 4;
const BUF_FRONT_R_REV: usize = 5;
const BUF_BACK_L_REV: usize = 6;
const BUF_BACK_R_REV: usize = 7;
const BUF_UNK0_REV: usize = 8;
const BUF_UNK1_REV: usize = 9;
const BUF_UNK0: usize = 10;
const BUF_UNK1: usize = 11;
const BUF_UNK2: usize = 12;

/// Zelda HLE mail state machine.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ZeldaMailState {
    /// Idle / waiting for command header or sync mail.
    #[default]
    Waiting,
    /// Receiving per-voice or per-frame sync mails while rendering.
    Rendering,
    /// Receiving command argument words into circular command queue.
    WritingCmd,
    /// Halted after `MAIL_RESUME` or invalid command.
    Halted,
}

state_enum!(ZeldaMailState { Waiting, Rendering, WritingCmd, Halted });

/// Audio renderer for GameCube Zelda / JAudio DSP HLE.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ZeldaAudioRenderer {
    /// Active ucode variant flags.
    pub flags: u32,
    /// True once `prepare_frame` has initialized the current frame buffers.
    pub prepared: bool,
    /// Output left buffer MEM1 address (advances `0xA0` bytes per frame).
    pub output_lbuf_addr: u32,
    /// Output right buffer MEM1 address (advances `0xA0` bytes per frame).
    pub output_rbuf_addr: u32,
    /// Output master volume (4.12 fixed point).
    pub output_volume: u16,
    /// 13 internal 80-sample mixing buffers.
    pub bufs: [MixingBuffer; 13],
    /// Base MEM1 address of the linear VPB table.
    pub vpb_base_addr: u32,
    /// Base MEM1 address of the 4 Reverb Parameter Blocks.
    pub reverb_pb_base_addr: u32,
    /// Dolby positional sine table (`0x80` entries, 1.15 fixed point).
    pub sine_table: [i16; 0x80],
    /// 4 x 64 sample constant/dynamic waveform patterns.
    pub const_patterns: [i16; 0x100],
    /// 4-tap polyphase resampling coefficients (`0x40 x 4`).
    pub resampling_coeffs: [i16; 0x100],
    /// 16 x 2 AFC ADPCM predictor coefficients.
    pub afc_coeffs: [i16; 0x20],
    /// Per-RPB circular buffer frame index.
    pub reverb_pb_frames_count: [u16; 4],
    /// Last 8 samples of each reverb channel for 8-tap FIR continuity.
    pub reverb_last8: [[i16; 8]; 4],
}

state_struct!(ZeldaAudioRenderer {
    flags,
    prepared,
    output_lbuf_addr,
    output_rbuf_addr,
    output_volume,
    bufs,
    vpb_base_addr,
    reverb_pb_base_addr,
    sine_table,
    const_patterns,
    resampling_coeffs,
    afc_coeffs,
    reverb_pb_frames_count,
    reverb_last8,
});

impl ZeldaAudioRenderer {
    /// Creates a zero-initialized renderer for the given variant flags.
    #[must_use]
    pub const fn new(flags: u32) -> Self {
        Self {
            flags,
            prepared: false,
            output_lbuf_addr: 0,
            output_rbuf_addr: 0,
            output_volume: 0,
            bufs: [[0; FRAME_SAMPLES]; 13],
            vpb_base_addr: 0,
            reverb_pb_base_addr: 0,
            sine_table: [0; 0x80],
            const_patterns: [0; 0x100],
            resampling_coeffs: [0; 0x100],
            afc_coeffs: [0; 0x20],
            reverb_pb_frames_count: [0; 4],
            reverb_last8: [[0; 8]; 4],
        }
    }

    /// Resets renderer state for a new ucode variant.
    pub fn reset(&mut self, flags: u32) {
        *self = Self::new(flags);
    }

    fn buffer_idx_for_id(id: u16) -> Option<usize> {
        match id {
            0x0d00 => Some(BUF_FRONT_L),
            0x0d60 => Some(BUF_FRONT_R),
            0x0f40 => Some(BUF_BACK_L),
            0x0ca0 => Some(BUF_BACK_R),
            0x0e80 => Some(BUF_FRONT_L_REV),
            0x0ee0 => Some(BUF_FRONT_R_REV),
            0x0c00 => Some(BUF_BACK_L_REV),
            0x0c50 => Some(BUF_BACK_R_REV),
            0x0dc0 => Some(BUF_UNK0_REV),
            0x0e20 => Some(BUF_UNK1_REV),
            0x09a0 => Some(BUF_UNK0),
            0x0fa0 => Some(BUF_UNK1),
            0x0b00 => Some(BUF_UNK2),
            _ => None,
        }
    }

    fn apply_volume_in_place(buf: &mut MixingBuffer, vol: u16, shift: u32) {
        let v = u32::from(vol);
        for s in buf.iter_mut() {
            // Matches Dolphin's `(u32)(*buf)[i] * (u32)vol` cast to signed i32 then arithmetic shift.
            let tmp = ((i32::from(*s) as u32).wrapping_mul(v) as i32) >> shift;
            *s = tmp.clamp(-0x8000, 0x7fff) as i16;
        }
    }

    fn add_buffers_with_volume_ramp(
        dst: &mut MixingBuffer,
        src: &MixingBuffer,
        mut vol: i32,
        step: i32,
    ) -> i32 {
        if vol == 0 && step == 0 {
            return vol;
        }
        for i in 0..FRAME_SAMPLES {
            let scaled = ((vol >> 16).wrapping_mul(i32::from(src[i]))) >> 16;
            dst[i] = dst[i].wrapping_add(scaled as i16);
            vol = vol.wrapping_add(step);
        }
        vol
    }

    fn add_buffers_with_volume(dst: &mut [i16], src: &[i16], vol: u16) {
        let v = i32::from(vol);
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            let scaled = ((i32::from(s) * v) >> 15).clamp(-0x8000, 0x7fff) as i16;
            *d = d.wrapping_add(scaled);
        }
    }

    /// Clears front buffers, runs pre-reverb pass, and updates dynamic patterns 2 & 3.
    pub fn prepare_frame(&mut self, dma: &mut dyn DmaMemory) {
        if self.prepared {
            return;
        }

        self.bufs[BUF_FRONT_L].fill(0);
        self.bufs[BUF_FRONT_R].fill(0);

        Self::apply_volume_in_place(&mut self.bufs[BUF_BACK_L], 0x6784, 15);
        Self::apply_volume_in_place(&mut self.bufs[BUF_BACK_R], 0x6784, 15);

        self.apply_reverb(false, dma);

        let back_l_rev = self.bufs[BUF_BACK_L_REV];
        let back_r_rev = self.bufs[BUF_BACK_R_REV];
        Self::add_buffers_with_volume(&mut self.bufs[BUF_FRONT_L_REV], &back_l_rev, 0x7fff);
        Self::add_buffers_with_volume(&mut self.bufs[BUF_FRONT_R_REV], &back_l_rev, 0xb820);
        Self::add_buffers_with_volume(
            &mut self.bufs[BUF_FRONT_L_REV][..0x28],
            &back_r_rev[0x28..],
            0xb820,
        );
        Self::add_buffers_with_volume(
            &mut self.bufs[BUF_FRONT_R_REV][..0x28],
            &back_r_rev[0x28..],
            0x7fff,
        );
        self.bufs[BUF_BACK_L_REV].fill(0);
        self.bufs[BUF_BACK_R_REV].fill(0);

        // Update dynamic const pattern 2.
        let p2_off = 2 * 0x40;
        let mut yn2 = i32::from(self.const_patterns[p2_off + 0x3e]);
        let mut yn1 = i32::from(self.const_patterns[p2_off + 0x3f]);
        for i in (0..0x40).step_by(2) {
            let cur0 = i32::from(self.const_patterns[p2_off + i]);
            let v0 = yn2.wrapping_mul(yn1).wrapping_sub(cur0 << 16);
            yn2 = yn1;
            yn1 = cur0;
            self.const_patterns[p2_off + i] = (v0 >> 16) as i16;

            let cur1 = i32::from(self.const_patterns[p2_off + i + 1]);
            let v1 = 2i32.wrapping_mul(yn2.wrapping_mul(yn1).wrapping_add(cur1 << 16));
            yn2 = yn1;
            yn1 = cur1;
            self.const_patterns[p2_off + i + 1] = (v1 >> 16) as i16;
        }

        // Update dynamic const pattern 3.
        let p3_off = 3 * 0x40;
        let yn2 = i32::from(self.const_patterns[p3_off + 0x3e]);
        let yn1 = i32::from(self.const_patterns[p3_off + 0x3f]);
        let acc = yn1 as i16;
        let step_raw = i32::from(self.const_patterns[p3_off])
            .wrapping_add(yn1.wrapping_mul(yn2).wrapping_add((yn2 << 16).wrapping_add(yn1)) >> 16);
        let step = ((step_raw as i16) & 0x1ff) | 0x2000;
        for i in 0..0x40i32 {
            self.const_patterns[p3_off + i as usize] =
                acc.wrapping_add(((i + 1).wrapping_mul(i32::from(step))) as i16);
        }

        self.prepared = true;
    }

    fn apply_reverb(&mut self, post_rendering: bool, dma: &mut dyn DmaMemory) {
        if self.reverb_pb_base_addr == 0 {
            return;
        }
        const REV_BUFS: [usize; 4] = [BUF_UNK0_REV, BUF_UNK1_REV, BUF_FRONT_L_REV, BUF_FRONT_R_REV];

        for (rpb_idx, &rev_buf_idx) in REV_BUFS.iter().enumerate() {
            let mut rpb = [0u16; 16];
            let rpb_addr = self.reverb_pb_base_addr.wrapping_add((rpb_idx * 32) as u32);
            read_mem1_be_u16s(dma, rpb_addr, &mut rpb);

            let enabled = rpb[0];
            let circ_size = rpb[1];
            if enabled == 0 || circ_size == 0 {
                continue;
            }
            let circ_base = (u32::from(rpb[2]) << 16) | u32::from(rpb[3]);
            let frame_idx = self.reverb_pb_frames_count[rpb_idx];
            let mram_addr =
                circ_base.wrapping_add(u32::from(frame_idx) * (FRAME_SAMPLES * 2) as u32);

            if !post_rendering {
                let mut buffer = [0i16; FRAME_SAMPLES + 8];
                buffer[..8].copy_from_slice(&self.reverb_last8[rpb_idx]);
                read_mem1_be_i16s(dma, mram_addr, &mut buffer[8..]);
                self.reverb_last8[rpb_idx].copy_from_slice(&buffer[FRAME_SAMPLES..]);

                let coeffs = [
                    rpb[8] as i16,
                    rpb[9] as i16,
                    rpb[10] as i16,
                    rpb[11] as i16,
                    rpb[12] as i16,
                    rpb[13] as i16,
                    rpb[14] as i16,
                    rpb[15] as i16,
                ];
                let apply_filter = |buf: &mut [i16; FRAME_SAMPLES + 8]| {
                    for i in 0..FRAME_SAMPLES {
                        let mut sample: i32 = 0;
                        for (j, &c) in coeffs.iter().enumerate() {
                            sample = sample.wrapping_add(i32::from(buf[i + j]) * i32::from(c));
                        }
                        buf[i] = (sample >> 15).clamp(-0x8000, 0x7fff) as i16;
                    }
                };

                if (enabled & 1) != 0 {
                    apply_filter(&mut buffer);
                }

                for d in 0..2 {
                    let dest_id = rpb[4 + d * 2];
                    let dest_vol = rpb[5 + d * 2];
                    if dest_id != 0
                        && let Some(dst_idx) = Self::buffer_idx_for_id(dest_id)
                    {
                        Self::add_buffers_with_volume(
                            &mut self.bufs[dst_idx],
                            &buffer[..FRAME_SAMPLES],
                            dest_vol,
                        );
                    }
                }

                if (enabled & 2) != 0 {
                    apply_filter(&mut buffer);
                }

                self.bufs[rev_buf_idx].copy_from_slice(&buffer[..FRAME_SAMPLES]);
            } else {
                write_mem1_be_i16s(dma, mram_addr, &self.bufs[rev_buf_idx]);
                self.reverb_pb_frames_count[rpb_idx] = (frame_idx + 1) % circ_size;
            }
        }
    }

    fn fetch_vpb(&self, voice_id: u16, vpb: &mut [u16; 0xc0], dma: &dyn DmaMemory) {
        let tiny = (self.flags & TINY_VPB) != 0;
        let word_count = if tiny { 0x80usize } else { 0xc0usize };
        let base = self.vpb_base_addr.wrapping_add(u32::from(voice_id) * (word_count * 2) as u32);
        vpb.fill(0);
        read_mem1_be_u16s(dma, base, &mut vpb[..word_count]);
        if tiny {
            // Uncompress 0x80-word NTSC-IPL VPB into 0xC0-word layout.
            for i in 0..0x40 {
                vpb[0x80 + i] = vpb[0x40 + i];
                vpb[0x40 + i] = 0;
            }
            for i in 0..0x10 {
                vpb[0x58 + i] = vpb[0x30 + i];
                vpb[0x30 + i] = 0;
            }
            for i in 0..0x18 {
                vpb[0x30 + i] = vpb[0x18 + i];
                vpb[0x18 + i] = 0;
            }
        }
    }

    fn store_vpb(&self, voice_id: u16, vpb: &mut [u16; 0xc0], dma: &mut dyn DmaMemory) {
        let tiny = (self.flags & TINY_VPB) != 0;
        let word_count = if tiny { 0x80usize } else { 0xc0usize };
        let rw_words = word_count - 0x40; // 0x40 words for tiny, 0x80 words for standard
        let base = self.vpb_base_addr.wrapping_add(u32::from(voice_id) * (word_count * 2) as u32);
        if tiny {
            for i in 0..0x18 {
                vpb[0x18 + i] = vpb[0x30 + i];
                vpb[0x30 + i] = 0;
            }
            for i in 0..0x10 {
                vpb[0x30 + i] = vpb[0x58 + i];
                vpb[0x58 + i] = 0;
            }
            for i in 0..0x40 {
                vpb[0x40 + i] = vpb[0x80 + i];
                vpb[0x80 + i] = 0;
            }
        }
        write_mem1_be_u16s(dma, base, &vpb[..rw_words]);
    }

    /// Processes and mixes one voice (`voice_id`) into the internal 80-sample buffers.
    pub fn add_voice(&mut self, voice_id: u16, dma: &mut dyn DmaMemory) {
        let mut vpb = [0u16; 0xc0];
        self.fetch_vpb(voice_id, &mut vpb, dma);

        // enabled == 0 || done != 0
        if vpb[0] == 0 || vpb[1] != 0 {
            return;
        }

        let mut input = [0i16; FRAME_SAMPLES];
        self.load_input_samples(&mut input, &mut vpb, dma);

        // Low-pass filter (low_pass_coeff at word 0xA8).
        if vpb[0xa8] != 0 {
            let mut yn1 = if vpb[4] != 0 { 0 } else { i32::from(vpb[0x68] as i16) };
            let mut xn1 = if vpb[4] != 0 { 0 } else { i32::from(vpb[0x69] as i16) };
            let coeff = i64::from(vpb[0xa8]);
            for s in &mut input {
                let xn0 = i32::from(*s);
                let tmp = ((i64::from(xn0 - xn1) * coeff) >> 7) + i64::from(yn1);
                let yn0 = tmp.clamp(-0x8000, 0x7fff) as i16;
                *s = yn0;
                yn1 = i32::from(yn0);
                xn1 = xn0;
            }
            vpb[0x68] = (yn1 as i16) as u16;
            vpb[0x69] = (xn1 as i16) as u16;
        }

        // Biquad filter (enable bit 5 of word 0x84; coeffs at 0xA4..0xA8; hist at 0x54..0x58).
        let enable_biquad = ((vpb[0x84] >> 5) & 1) != 0;
        let bn1 = vpb[0xa4] as i16;
        let bn2 = vpb[0xa5] as i16;
        let an1 = vpb[0xa6] as i16;
        let an2 = vpb[0xa7] as i16;
        if enable_biquad && (an2 != 0 || an1 != 0 || bn2 != 0 || bn1 != 0x7fff) {
            let mut xn1 = i64::from(vpb[0x54] as i16);
            let mut xn2 = i64::from(vpb[0x55] as i16);
            let mut yn1 = i64::from(vpb[0x56] as i16);
            let mut yn2 = i64::from(vpb[0x57] as i16);
            for s in &mut input {
                let xn0 = i64::from(*s);
                let tmp = i64::from(bn1) * xn1
                    + i64::from(bn2) * xn2
                    + i64::from(an1) * yn1
                    + i64::from(an2) * yn2;
                let yn0 = (tmp >> 15).clamp(-0x8000, 0x7fff) as i16;
                *s = yn0;
                xn2 = xn1;
                xn1 = xn0;
                yn2 = yn1;
                yn1 = i64::from(yn0);
            }
            vpb[0x54] = (xn1 as i16) as u16;
            vpb[0x55] = (xn2 as i16) as u16;
            vpb[0x56] = (yn1 as i16) as u16;
            vpb[0x57] = (yn2 as i16) as u16;
        }

        // Mixing: Dolby positional (`use_dolby_volume` = word 0x2C) vs explicit channels (`0x08..0x20`).
        let end_requested = vpb[0x85] != 0;
        if vpb[0x2c] != 0 {
            let mut cur_vol = vpb[0x2a] as i16;
            let mut target_vol = vpb[0x2b] as i16;
            if end_requested {
                target_vol = cur_vol / 2;
                vpb[0x2b] = target_vol as u16;
                if target_vol == 0 {
                    vpb[1] = 1; // done
                }
            }

            let pos = vpb[0x28];
            let x = usize::from((pos >> 8) & 0x7f);
            let y = usize::from(pos & 0x7f);
            let reverb_factor = i32::from(vpb[0x29] as i16);

            let right_vol = i32::from(self.sine_table[x]);
            let back_vol = i32::from(self.sine_table[y]);
            let left_vol = i32::from(self.sine_table[x ^ 0x7f]);
            let front_vol = i32::from(self.sine_table[y ^ 0x7f]);

            let shift = if (self.flags & MAKE_DOLBY_LOUDER) != 0 { 15 } else { 16 };
            let mut q_vols = [
                ((left_vol * front_vol) >> shift) as i16,
                ((left_vol * back_vol) >> shift) as i16,
                ((right_vol * front_vol) >> shift) as i16,
                ((right_vol * back_vol) >> shift) as i16,
            ];

            let delta = i32::from(target_vol.wrapping_sub(cur_vol));
            let mut q_deltas = [0i16; 4];
            for i in 0..4 {
                q_deltas[i] = ((i32::from(q_vols[i] as u16) * delta) >> shift) as i16;
                q_vols[i] = ((i32::from(q_vols[i]) * i32::from(cur_vol)) >> shift) as i16;
            }

            let mut rev_vols = [0i16; 4];
            let mut rev_deltas = [0i16; 4];
            for i in 0..4 {
                rev_vols[i] = ((i32::from(q_vols[i]) * reverb_factor) >> shift) as i16;
                rev_deltas[i] = ((i32::from(q_deltas[i]) * reverb_factor) >> shift) as i16;
            }

            let targets: [(usize, i16, i16); 8] = [
                (BUF_FRONT_L, q_vols[0], q_deltas[0]),
                (BUF_BACK_L, q_vols[1], q_deltas[1]),
                (BUF_FRONT_R, q_vols[2], q_deltas[2]),
                (BUF_BACK_R, q_vols[3], q_deltas[3]),
                (BUF_FRONT_L_REV, rev_vols[0], rev_deltas[0]),
                (BUF_BACK_L_REV, rev_vols[1], rev_deltas[1]),
                (BUF_FRONT_R_REV, rev_vols[2], rev_deltas[2]),
                (BUF_BACK_R_REV, rev_vols[3], rev_deltas[3]),
            ];
            for (buf_idx, v, d) in targets {
                let step = (i32::from(d) << 16) / (FRAME_SAMPLES as i32);
                Self::add_buffers_with_volume_ramp(
                    &mut self.bufs[buf_idx],
                    &input,
                    i32::from(v) << 16,
                    step,
                );
            }

            cur_vol = target_vol;
            vpb[0x2a] = cur_vol as u16;
        } else {
            let num_channels = if (self.flags & FOUR_MIXING_DESTS) != 0 { 4 } else { 6 };
            if end_requested {
                let mut all_mute = true;
                for i in 0..num_channels {
                    let cur = vpb[0x08 + i * 4 + 2] as i16;
                    let tgt = cur / 2;
                    vpb[0x08 + i * 4 + 1] = tgt as u16;
                    all_mute &= tgt == 0;
                }
                if all_mute {
                    vpb[1] = 1; // done
                }
            }

            for i in 0..num_channels {
                let base = 0x08 + i * 4;
                let id = vpb[base];
                if id == 0 {
                    continue;
                }
                let tgt = vpb[base + 1] as i16;
                let cur = vpb[base + 2] as i16;
                let vol_delta = if (self.flags & VOLUME_EXPLICIT_STEP) != 0 {
                    tgt
                } else {
                    tgt.wrapping_sub(cur)
                };
                let vol_step = (i32::from(vol_delta) << 16) / (FRAME_SAMPLES as i32);
                if cur == 0 && vol_step == 0 {
                    continue;
                }
                if let Some(dst_idx) = Self::buffer_idx_for_id(id) {
                    let new_vol = Self::add_buffers_with_volume_ramp(
                        &mut self.bufs[dst_idx],
                        &input,
                        i32::from(cur) << 16,
                        vol_step,
                    );
                    vpb[base + 2] = ((new_vol >> 16) as i16) as u16;
                }
            }
        }

        // Clear `reset_vpb` unless using constant sample silence mode.
        if vpb[6] == 0 {
            vpb[4] = 0;
        }

        self.store_vpb(voice_id, &mut vpb, dma);
    }

    /// Finalizes the 80-sample frame, applies master volume, writes L/R buffers
    /// to MEM1, and executes post-reverb upload.
    pub fn finalize_frame(&mut self, dma: &mut dyn DmaMemory) {
        Self::apply_volume_in_place(&mut self.bufs[BUF_FRONT_L], self.output_volume, 12);
        Self::apply_volume_in_place(&mut self.bufs[BUF_FRONT_R], self.output_volume, 12);

        write_mem1_be_i16s(dma, self.output_lbuf_addr, &self.bufs[BUF_FRONT_L]);
        write_mem1_be_i16s(dma, self.output_rbuf_addr, &self.bufs[BUF_FRONT_R]);
        self.output_lbuf_addr = self.output_lbuf_addr.wrapping_add((FRAME_SAMPLES * 2) as u32);
        self.output_rbuf_addr = self.output_rbuf_addr.wrapping_add((FRAME_SAMPLES * 2) as u32);

        self.apply_reverb(true, dma);
        self.prepared = false;
    }

    fn load_input_samples(
        &self,
        buffer: &mut MixingBuffer,
        vpb: &mut [u16; 0xc0],
        dma: &dyn DmaMemory,
    ) {
        if vpb[6] != 0 {
            buffer.fill(vpb[0x33] as i16);
            return;
        }

        let src_type = vpb[0x80];
        match src_type {
            // SRC_SQUARE_WAVE / SRC_SQUARE_WAVE_25PCT
            0 | 3 => {
                let shift: u32 = if src_type == 0 { 1 } else { 2 };
                let mask: u32 = (1 << shift) - 1;
                let ratio = u32::from(vpb[2]) << (shift - 1);
                let mut pos = u32::from(vpb[0x30]) << shift;
                for s in buffer.iter_mut() {
                    *s = if ((pos >> 16) & mask) != 0 { -0x4000 } else { 0x4000 };
                    pos = pos.wrapping_add(ratio);
                }
                vpb[0x30] = ((pos >> shift) & 0xffff) as u16;
            }
            // SRC_SAW_WAVE
            1 => {
                let mut pos = u32::from(vpb[0x30]);
                let step = u32::from(vpb[2] >> 1);
                for s in buffer.iter_mut() {
                    *s = (pos & 0xffff) as i16;
                    pos = pos.wrapping_add(step);
                }
                vpb[0x30] = (pos & 0xffff) as u16;
            }
            // SRC_CONST_PATTERN_0..3
            4 | 7 | 10 | 11 | 12 => {
                const PATTERN_SIZE: usize = 0x40;
                let (idx, variable_step) = match src_type {
                    7 => (0usize, false),
                    10 => (0, true),
                    4 => (1, false),
                    11 => (2, false),
                    _ => (3, false),
                };
                let pat = &self.const_patterns[idx * PATTERN_SIZE..(idx + 1) * PATTERN_SIZE];
                let mut pos = u32::from(vpb[0x30]) << 6;
                let step = u32::from(vpb[2]) << 5;
                let ratio = i32::from(vpb[2]);
                for (i, s) in buffer.iter_mut().enumerate() {
                    *s = pat[((pos >> 16) as usize) & (PATTERN_SIZE - 1)];
                    pos = pos.wrapping_add(step) % ((PATTERN_SIZE as u32) << 16);
                    if variable_step {
                        let back = i32::from(self.bufs[BUF_BACK_R][i]);
                        let shifted = (pos << 10).wrapping_add((back.wrapping_mul(ratio)) as u32);
                        pos = shifted >> 10;
                    }
                }
                vpb[0x30] = (pos >> 6) as u16;
            }
            // ARAM/MRAM sample sources with resampling
            5 | 8 | 9 | 16 | 33 => {
                let mut raw = [0i16; 4 + 0x500 + 0x10];
                for i in 0..4 {
                    raw[i] = vpb[0x3c + i] as i16;
                }
                let needed = Self::needed_raw_samples(vpb);
                match src_type {
                    8 => self.download_pcm8_aram(&mut raw[4..], vpb, needed, dma),
                    16 => self.download_pcm16_aram(&mut raw[4..], vpb, needed, dma),
                    5 | 9 => self.download_afc_aram(&mut raw[4..], vpb, needed, dma),
                    33 => self.download_pcm16_mram(&mut raw[4..], vpb, needed, dma),
                    _ => {}
                }
                self.resample(vpb, &raw, buffer);
            }
            _ => {
                buffer.fill(0);
            }
        }
    }

    #[inline]
    fn needed_raw_samples(vpb: &[u16; 0xc0]) -> usize {
        ((u32::from(vpb[0x30]) + (FRAME_SAMPLES as u32) * u32::from(vpb[2])) >> 12) as usize
    }

    fn resample(&self, vpb: &mut [u16; 0xc0], src: &[i16], dst: &mut MixingBuffer) {
        let ratio = u32::from(vpb[2]);
        let mut pos = u32::from(vpb[0x30]);

        if (ratio >> 12) >= 4 {
            for s in dst.iter_mut() {
                pos = pos.wrapping_add(ratio);
                let idx = (pos >> 12) as usize;
                *s = src.get(idx).copied().unwrap_or(0);
            }
        } else {
            for s in dst.iter_mut() {
                let c_idx = (((pos & 0xfff) >> 6) * 4) as usize;
                let in_idx = (pos >> 12) as usize;
                let mut acc: i64 = 0;
                for i in 0..4 {
                    let inp = i64::from(src.get(in_idx + i).copied().unwrap_or(0));
                    acc += 2 * i64::from(self.resampling_coeffs[c_idx + i]) * inp;
                }
                *s = (acc >> 16).clamp(-0x8000, 0x7fff) as i16;
                pos = pos.wrapping_add(ratio);
            }
        }

        let base = (pos >> 12) as usize;
        for i in 0..4 {
            vpb[0x3c + i] = src.get(base + i).copied().unwrap_or(0) as u16;
        }
        vpb[0x33] = dst[FRAME_SAMPLES - 1] as u16;
        vpb[0x30] = (pos & 0xfff) as u16;
    }

    fn download_pcm8_aram(
        &self,
        dst: &mut [i16],
        vpb: &mut [u16; 0xc0],
        mut requested: usize,
        dma: &dyn DmaMemory,
    ) {
        if vpb[1] != 0 {
            let n = requested.min(dst.len());
            dst[..n].fill(0);
            return;
        }
        if vpb[4] != 0 {
            let rem = vpb_u32(vpb, 0x8a).wrapping_sub(vpb_u32(vpb, 0x34));
            set_vpb_u32(vpb, 0x3a, rem);
            let addr = vpb_u32(vpb, 0x8c).wrapping_add(vpb_u32(vpb, 0x34));
            set_vpb_u32(vpb, 0x38, addr);
        }

        let mut out_pos = 0usize;
        vpb[5] = 0; // end_reached
        let mut buf = [0u8; 64];

        while requested > 0 && out_pos < dst.len() {
            if vpb[5] != 0 {
                vpb[5] = 0;
                if vpb[0x81] == 0 {
                    let fill = requested.min(dst.len() - out_pos);
                    dst[out_pos..out_pos + fill].fill(0);
                    vpb[1] = 1;
                    break;
                }
                let loop_addr = vpb_u32(vpb, 0x88);
                set_vpb_u32(vpb, 0x34, loop_addr);
                let rem = vpb_u32(vpb, 0x8a).wrapping_sub(loop_addr);
                set_vpb_u32(vpb, 0x3a, rem);
                let addr = vpb_u32(vpb, 0x8c).wrapping_add(loop_addr);
                set_vpb_u32(vpb, 0x38, addr);
            }

            let rem = vpb_u32(vpb, 0x3a) as usize;
            let to_dl = rem.min(requested).min(dst.len() - out_pos);
            if to_dl == 0 {
                vpb[5] = 1;
                if vpb[0x81] == 0 {
                    let fill = requested.min(dst.len() - out_pos);
                    dst[out_pos..out_pos + fill].fill(0);
                    vpb[1] = 1;
                    break;
                }
                continue;
            }

            let mut aram_addr = vpb_u32(vpb, 0x38);
            let mut done = 0usize;
            while done < to_dl {
                let chunk = (to_dl - done).min(buf.len());
                dma.read_aram(aram_addr & 0x00ff_ffff, &mut buf[..chunk]);
                for &b in &buf[..chunk] {
                    dst[out_pos] = i16::from(b as i8) << 8;
                    out_pos += 1;
                }
                aram_addr = aram_addr.wrapping_add(chunk as u32);
                done += chunk;
            }

            set_vpb_u32(vpb, 0x3a, (rem - to_dl) as u32);
            set_vpb_u32(vpb, 0x38, aram_addr);
            requested -= to_dl;
            if vpb_u32(vpb, 0x3a) == 0 {
                vpb[5] = 1;
            }
        }
    }

    fn download_pcm16_aram(
        &self,
        dst: &mut [i16],
        vpb: &mut [u16; 0xc0],
        mut requested: usize,
        dma: &dyn DmaMemory,
    ) {
        if vpb[1] != 0 {
            let n = requested.min(dst.len());
            dst[..n].fill(0);
            return;
        }
        if vpb[4] != 0 {
            let rem = vpb_u32(vpb, 0x8a).wrapping_sub(vpb_u32(vpb, 0x34));
            set_vpb_u32(vpb, 0x3a, rem);
            let addr = vpb_u32(vpb, 0x8c).wrapping_add(vpb_u32(vpb, 0x34).wrapping_mul(2));
            set_vpb_u32(vpb, 0x38, addr);
        }

        let mut out_pos = 0usize;
        vpb[5] = 0;
        let mut buf = [0u8; 128];

        while requested > 0 && out_pos < dst.len() {
            if vpb[5] != 0 {
                vpb[5] = 0;
                if vpb[0x81] == 0 {
                    let fill = requested.min(dst.len() - out_pos);
                    dst[out_pos..out_pos + fill].fill(0);
                    vpb[1] = 1;
                    break;
                }
                let loop_addr = vpb_u32(vpb, 0x88);
                set_vpb_u32(vpb, 0x34, loop_addr);
                let rem = vpb_u32(vpb, 0x8a).wrapping_sub(loop_addr);
                set_vpb_u32(vpb, 0x3a, rem);
                let addr = vpb_u32(vpb, 0x8c).wrapping_add(loop_addr.wrapping_mul(2));
                set_vpb_u32(vpb, 0x38, addr);
            }

            let rem = vpb_u32(vpb, 0x3a) as usize;
            let to_dl = rem.min(requested).min(dst.len() - out_pos);
            if to_dl == 0 {
                vpb[5] = 1;
                if vpb[0x81] == 0 {
                    let fill = requested.min(dst.len() - out_pos);
                    dst[out_pos..out_pos + fill].fill(0);
                    vpb[1] = 1;
                    break;
                }
                continue;
            }

            let mut aram_addr = vpb_u32(vpb, 0x38);
            let mut done = 0usize;
            while done < to_dl {
                let chunk = (to_dl - done).min(64);
                dma.read_aram(aram_addr & 0x00ff_ffff, &mut buf[..chunk * 2]);
                for i in 0..chunk {
                    dst[out_pos] = i16::from_be_bytes([buf[i * 2], buf[i * 2 + 1]]);
                    out_pos += 1;
                }
                aram_addr = aram_addr.wrapping_add((chunk * 2) as u32);
                done += chunk;
            }

            set_vpb_u32(vpb, 0x3a, (rem - to_dl) as u32);
            set_vpb_u32(vpb, 0x38, aram_addr);
            requested -= to_dl;
            if vpb_u32(vpb, 0x3a) == 0 {
                vpb[5] = 1;
            }
        }
    }

    fn download_afc_aram(
        &self,
        dst: &mut [i16],
        vpb: &mut [u16; 0xc0],
        mut requested: usize,
        dma: &dyn DmaMemory,
    ) {
        if vpb[4] != 0 {
            vpb[0x58 + 0xe] = 0; // AFCYN2
            vpb[0x58 + 0xf] = 0; // AFCYN1
            vpb[0x32] = 0; // afc_remaining_decoded_samples
            set_vpb_u32(vpb, 0x3a, vpb_u32(vpb, 0x8a));
            set_vpb_u32(vpb, 0x38, vpb_u32(vpb, 0x8c));
        }

        if vpb[1] != 0 {
            let n = requested.min(dst.len());
            dst[..n].fill(0);
            return;
        }

        if vpb[0x32] > 0x10 {
            vpb[0x32] = 0x10;
        }

        let mut out_pos = 0usize;
        let mut loop_guard = 0usize;
        while loop_guard < 128 {
            loop_guard += 1;
            let cached = usize::from(vpb[0x32]);
            let to_push = cached.min(requested).min(dst.len() - out_pos);
            let base = 0x10 - cached;
            for i in 0..to_push {
                dst[out_pos + i] = vpb[0x58 + base + i] as i16;
            }
            out_pos += to_push;
            vpb[0x32] -= to_push as u16;
            requested -= to_push;

            if requested == 0 || out_pos >= dst.len() {
                return;
            }

            let rem_len = vpb_u32(vpb, 0x3a) as usize;
            if requested <= rem_len {
                let blocks = (requested + 0xf) >> 4;
                let decoded = blocks << 4;
                if decoded < rem_len {
                    vpb[0x32] = (decoded - requested) as u16;
                    set_vpb_u32(vpb, 0x3a, (rem_len - decoded) as u32);
                } else {
                    vpb[0x32] = (rem_len - requested) as u16;
                    set_vpb_u32(vpb, 0x3a, 0);
                }

                self.decode_afc(vpb, &mut dst[out_pos..], blocks, dma);

                if vpb[0x32] != 0 && out_pos + decoded <= dst.len() {
                    for i in 0..0x10 {
                        vpb[0x58 + i] = dst[out_pos + decoded - 0x10 + i] as u16;
                    }
                    let loop_start = vpb_u32(vpb, 0x8a);
                    if vpb_u32(vpb, 0x3a) == 0 && loop_start != 0 {
                        let mut src_i = ((loop_start + 0xf) & 0xf) as usize;
                        let saved = [
                            vpb[0x58], vpb[0x59], vpb[0x5a], vpb[0x5b], vpb[0x5c], vpb[0x5d],
                            vpb[0x5e], vpb[0x5f], vpb[0x60], vpb[0x61], vpb[0x62], vpb[0x63],
                            vpb[0x64], vpb[0x65], vpb[0x66], vpb[0x67],
                        ];
                        for i in 0..usize::from(vpb[0x32]) {
                            vpb[0x58 + 0x10 - i - 1] = saved[src_i];
                            src_i = src_i.saturating_sub(1);
                        }
                    }
                }
                return;
            }

            if rem_len > 0 {
                let blocks = (rem_len + 0xf) >> 4;
                let avail = rem_len.min(dst.len() - out_pos);
                self.decode_afc(vpb, &mut dst[out_pos..], blocks, dma);
                out_pos += avail;
                requested = requested.saturating_sub(rem_len);
            }

            if vpb[0x81] == 0 {
                vpb[1] = 1;
                let fill = requested.min(dst.len() - out_pos);
                dst[out_pos..out_pos + fill].fill(0);
                return;
            }

            // Loop AFC stream.
            let loop_pos = vpb_u32(vpb, 0x88);
            let block_bytes = u32::from(vpb[0x80]); // 5 (LQ) or 9 (HQ)
            let loop_off_bytes = (loop_pos >> 4).wrapping_mul(block_bytes);
            let loop_start_addr = vpb_u32(vpb, 0x8c).wrapping_add(loop_off_bytes);
            set_vpb_u32(vpb, 0x38, loop_start_addr);

            vpb[0x58 + 0xe] = vpb[0x83]; // loop_yn2
            vpb[0x58 + 0xf] = vpb[0x82]; // loop_yn1

            let mut blk = [0i16; 16];
            self.decode_afc(vpb, &mut blk, 1, dma);
            for i in 0..16 {
                vpb[0x58 + i] = blk[i] as u16;
            }

            let rem_decoded = 0x10u16 - (loop_pos & 0xf) as u16;
            vpb[0x32] = rem_decoded;
            let rem =
                vpb_u32(vpb, 0x8a).wrapping_sub(u32::from(rem_decoded)).wrapping_sub(loop_pos);
            set_vpb_u32(vpb, 0x3a, rem);
        }
    }

    fn decode_afc(
        &self,
        vpb: &mut [u16; 0xc0],
        dst: &mut [i16],
        block_count: usize,
        dma: &dyn DmaMemory,
    ) {
        let block_bytes = usize::from(vpb[0x80]); // 5 or 9
        let mut addr = vpb_u32(vpb, 0x38);
        set_vpb_u32(vpb, 0x38, addr.wrapping_add((block_count * block_bytes) as u32));

        let mut raw_blk = [0u8; 9];
        let mut out_pos = 0usize;

        for _ in 0..block_count {
            let len = block_bytes.min(9);
            dma.read_aram(addr & 0x00ff_ffff, &mut raw_blk[..len]);
            addr = addr.wrapping_add(block_bytes as u32);

            let delta = 1i32 << ((raw_blk[0] >> 4) & 0xf);
            let idx = usize::from(raw_blk[0] & 0xf);
            let mut nibbles = [0i16; 16];

            if vpb[0x80] == 9 {
                // AFC HQ: 4-bit samples
                for i in 0..8 {
                    let b = raw_blk[1 + i];
                    nibbles[i * 2] = (i16::from(b >> 4) << 12) >> 1;
                    nibbles[i * 2 + 1] = (i16::from(b & 0xf) << 12) >> 1;
                }
            } else {
                // AFC LQ: 2-bit samples
                for i in 0..4 {
                    let b = raw_blk[1 + i];
                    nibbles[i * 4] = (i16::from((b >> 6) & 3) << 14) >> 1;
                    nibbles[i * 4 + 1] = (i16::from((b >> 4) & 3) << 14) >> 1;
                    nibbles[i * 4 + 2] = (i16::from((b >> 2) & 3) << 14) >> 1;
                    nibbles[i * 4 + 3] = (i16::from(b & 3) << 14) >> 1;
                }
            }

            let c0 = i32::from(self.afc_coeffs[idx * 2]);
            let c1 = i32::from(self.afc_coeffs[idx * 2 + 1]);
            let mut yn1 = i32::from(vpb[0x58 + 0xf] as i16);
            let mut yn2 = i32::from(vpb[0x58 + 0xe] as i16);

            for &nib in &nibbles {
                let sample =
                    ((delta * i32::from(nib) + yn1 * c0 + yn2 * c1) >> 11).clamp(-0x8000, 0x7fff);
                if out_pos < dst.len() {
                    dst[out_pos] = sample as i16;
                }
                out_pos += 1;
                yn2 = yn1;
                yn1 = sample;
            }

            vpb[0x58 + 0xe] = (yn2 as i16) as u16;
            vpb[0x58 + 0xf] = (yn1 as i16) as u16;
        }
    }

    fn download_pcm16_mram(
        &self,
        dst: &mut [i16],
        vpb: &mut [u16; 0xc0],
        requested: usize,
        dma: &dyn DmaMemory,
    ) {
        let addr = vpb_u32(vpb, 0x8c).wrapping_add(u32::from(vpb[0x34]) * 2);
        let rem = vpb_u32(vpb, 0x3a) as usize;
        let capped_req = requested.min(dst.len());

        if capped_req > rem {
            let mut last_sample = 0i16;
            if rem > 0 {
                read_mem1_be_i16s(dma, addr, &mut dst[..rem]);
                last_sample = dst[rem - 1];
            }
            dst[rem..capped_req].fill(last_sample);
            vpb[0x34] = vpb[0x34].wrapping_add(rem as u16);
            set_vpb_u32(vpb, 0x3a, 0);
            vpb[1] = 1;
        } else {
            set_vpb_u32(vpb, 0x3a, (rem - capped_req) as u32);
            let before_loop = vpb[0x8a].wrapping_sub(vpb[0x34]);
            vpb[0x36] = before_loop;
            let before_loop_usize = usize::from(before_loop);
            if capped_req <= before_loop_usize {
                read_mem1_be_i16s(dma, addr, &mut dst[..capped_req]);
                vpb[0x34] = vpb[0x34].wrapping_add(capped_req as u16);
            } else {
                read_mem1_be_i16s(dma, addr, &mut dst[..before_loop_usize]);
                let loop_addr = vpb_u32(vpb, 0x88);
                set_vpb_u32(vpb, 0x8c, loop_addr);
                let after = capped_req - before_loop_usize;
                vpb[0x34] = after as u16;
                read_mem1_be_i16s(dma, loop_addr, &mut dst[before_loop_usize..capped_req]);
            }
        }
    }
}

/// GameCube Zelda / JAudio HLE microcode state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ZeldaUCode {
    /// Active Zelda ucode variant flags.
    pub flags: u32,
    /// Current mail protocol state.
    pub mail_state: ZeldaMailState,
    /// Remaining argument mails expected for the current command.
    pub expected_cmd_mails: u32,
    /// Highest voice ID unlocked by sync mails so far.
    pub sync_max_voice_id: u32,
    /// Per-16-voice skip bitmasks (`256 x 16 = 4096` voices max).
    pub sync_voice_skip_flags: [u16; 256],
    /// Tracks first vs second half of `SYNC_PER_FRAME` mail pair.
    pub sync_flags_second_half: bool,
    /// Circular 64-word command buffer.
    pub cmd_buffer: [u32; 64],
    /// Read cursor into `cmd_buffer`.
    pub read_offset: u32,
    /// Write cursor into `cmd_buffer`.
    pub write_offset: u32,
    /// Number of complete commands queued in `cmd_buffer`.
    pub pending_commands_count: u32,
    /// False while awaiting post-render `MAIL_CONTINUE` / `MAIL_NEW_UCODE`.
    pub cmd_can_execute: bool,
    /// Number of 80-sample frames requested by command `0x02`.
    pub rendering_requested_frames: u32,
    /// Number of voices per frame configured by command `0x01`.
    pub rendering_voices_per_frame: u16,
    /// Current frame index (`0..rendering_requested_frames`).
    pub rendering_curr_frame: u32,
    /// Current voice index (`0..rendering_voices_per_frame`).
    pub rendering_curr_voice: u32,
    /// Zelda audio renderer state.
    pub renderer: ZeldaAudioRenderer,
}

impl Stateful for ZeldaUCode {
    fn state(&mut self, io: &mut StateIo) {
        self.flags.state(io);
        self.mail_state.state(io);
        self.expected_cmd_mails.state(io);
        self.sync_max_voice_id.state(io);
        self.sync_voice_skip_flags.state(io);
        self.sync_flags_second_half.state(io);
        self.cmd_buffer.state(io);
        self.read_offset.state(io);
        self.write_offset.state(io);
        self.pending_commands_count.state(io);
        self.cmd_can_execute.state(io);
        self.rendering_requested_frames.state(io);
        self.rendering_voices_per_frame.state(io);
        self.rendering_curr_frame.state(io);
        self.rendering_curr_voice.state(io);
        self.renderer.state(io);
    }
}

impl ZeldaUCode {
    /// Creates a new GameCube Zelda HLE instance for `crc`.
    #[must_use]
    pub const fn new(crc: u32) -> Self {
        let flags = zelda_flags_for_crc(crc);
        Self {
            flags,
            mail_state: ZeldaMailState::Waiting,
            expected_cmd_mails: 0,
            sync_max_voice_id: 0,
            sync_voice_skip_flags: [0; 256],
            sync_flags_second_half: false,
            cmd_buffer: [0; 64],
            read_offset: 0,
            write_offset: 0,
            pending_commands_count: 0,
            cmd_can_execute: true,
            rendering_requested_frames: 0,
            rendering_voices_per_frame: 0,
            rendering_curr_frame: 0,
            rendering_curr_voice: 0,
            renderer: ZeldaAudioRenderer::new(flags),
        }
    }

    /// Resets Zelda ucode state for `crc`.
    pub fn reset(&mut self, crc: u32) {
        *self = Self::new(crc);
    }

    /// Sends the initial handshake mail (`0x8888_1111` light, or `DSP_INIT` + `0xF355_1111`).
    pub fn initialize(&self, mail_handler: &mut MailHandler) {
        if (self.flags & LIGHT_PROTOCOL) != 0 {
            mail_handler.push_mail(0x8888_1111, false, 0);
        } else {
            mail_handler.push_mail(DSP_INIT, true, 0);
            mail_handler.push_mail(0xf355_1111, false, 0);
        }
    }

    #[inline]
    const fn rendering_in_progress(&self) -> bool {
        self.rendering_curr_frame != self.rendering_requested_frames
    }

    fn read32(&mut self) -> u32 {
        if self.read_offset == self.write_offset {
            return 0;
        }
        let val = self.cmd_buffer[self.read_offset as usize];
        self.read_offset = (self.read_offset + 1) % (self.cmd_buffer.len() as u32);
        val
    }

    fn write32(&mut self, val: u32) {
        self.cmd_buffer[self.write_offset as usize] = val;
        self.write_offset = (self.write_offset + 1) % (self.cmd_buffer.len() as u32);
    }

    /// Processes a CPU-to-DSP mail using either the default or light protocol.
    pub fn handle_mail(
        &mut self,
        mail: u32,
        mail_handler: &mut MailHandler,
        dma: &mut dyn DmaMemory,
    ) -> HleAction {
        if (self.flags & LIGHT_PROTOCOL) != 0 {
            self.handle_mail_light(mail, mail_handler, dma)
        } else {
            self.handle_mail_default(mail, mail_handler, dma)
        }
    }

    fn handle_mail_default(
        &mut self,
        mut mail: u32,
        mail_handler: &mut MailHandler,
        dma: &mut dyn DmaMemory,
    ) -> HleAction {
        match self.mail_state {
            ZeldaMailState::Waiting => {
                if (mail & 0x8000_0000) != 0 {
                    if (mail & TASK_MAIL_MASK) != TASK_MAIL_TO_DSP {
                        mail = TASK_MAIL_TO_DSP | (mail & !TASK_MAIL_MASK);
                    }
                    match mail {
                        MAIL_NEW_UCODE => {
                            self.cmd_can_execute = true;
                            self.run_pending_commands(mail_handler, dma);
                            self.mail_state = ZeldaMailState::Waiting;
                            HleAction::StartBootUpload
                        }
                        MAIL_RESET => {
                            self.mail_state = ZeldaMailState::Halted;
                            HleAction::SetUCode(UCODE_ROM)
                        }
                        MAIL_CONTINUE => {
                            self.cmd_can_execute = true;
                            self.run_pending_commands(mail_handler, dma);
                            HleAction::None
                        }
                        MAIL_RESUME => {
                            self.mail_state = ZeldaMailState::Halted;
                            HleAction::None
                        }
                        _ => {
                            self.mail_state = ZeldaMailState::Halted;
                            HleAction::None
                        }
                    }
                } else if (mail & 0xffff) == 0 {
                    if self.rendering_in_progress() {
                        self.mail_state = ZeldaMailState::Rendering;
                    } else {
                        self.mail_state = ZeldaMailState::Halted;
                    }
                    HleAction::None
                } else {
                    self.mail_state = ZeldaMailState::WritingCmd;
                    self.expected_cmd_mails = mail & 0xffff;
                    HleAction::None
                }
            }
            ZeldaMailState::Rendering => {
                if (self.flags & SYNC_PER_FRAME) != 0 {
                    let base = if self.sync_flags_second_half { 2 } else { 0 };
                    self.sync_voice_skip_flags[base] = (mail >> 16) as u16;
                    self.sync_voice_skip_flags[base + 1] = (mail & 0xffff) as u16;
                    if self.sync_flags_second_half {
                        self.sync_max_voice_id = 0xffff;
                    }
                    self.render_audio(mail_handler, dma);
                    if self.sync_flags_second_half {
                        self.mail_state = ZeldaMailState::Waiting;
                    }
                    self.sync_flags_second_half = !self.sync_flags_second_half;
                } else {
                    self.sync_max_voice_id = (((mail >> 16) & 0xf) + 1) << 4;
                    let idx = ((mail >> 16) & 0xff) as usize;
                    self.sync_voice_skip_flags[idx] = (mail & 0xffff) as u16;
                    self.render_audio(mail_handler, dma);
                    self.mail_state = ZeldaMailState::Waiting;
                }
                HleAction::None
            }
            ZeldaMailState::WritingCmd => {
                self.write32(mail);
                self.expected_cmd_mails = self.expected_cmd_mails.saturating_sub(1);
                if self.expected_cmd_mails == 0 {
                    self.pending_commands_count += 1;
                    self.mail_state = ZeldaMailState::Waiting;
                    self.run_pending_commands(mail_handler, dma);
                }
                HleAction::None
            }
            ZeldaMailState::Halted => HleAction::None,
        }
    }

    fn handle_mail_light(
        &mut self,
        mail: u32,
        mail_handler: &mut MailHandler,
        dma: &mut dyn DmaMemory,
    ) -> HleAction {
        match self.mail_state {
            ZeldaMailState::Waiting => {
                self.write32(mail);
                let mut add_command = true;
                match (mail >> 24) & 0x7f {
                    0x00 => self.expected_cmd_mails = 0,
                    0x01 => self.expected_cmd_mails = 4,
                    0x02 => self.expected_cmd_mails = 2,
                    0x03 => {
                        self.expected_cmd_mails = 0;
                        add_command = false;
                    }
                    0x0c => {
                        if (self.flags & SUPPORTS_GBA_CRYPTO) != 0 {
                            self.expected_cmd_mails = 1;
                        } else if (self.flags & WEIRD_CMD_0C) != 0 {
                            self.expected_cmd_mails = 2;
                        } else {
                            self.expected_cmd_mails = 0;
                        }
                    }
                    _ => {
                        self.expected_cmd_mails = 0;
                        add_command = false;
                    }
                }
                if self.expected_cmd_mails > 0 {
                    self.mail_state = ZeldaMailState::WritingCmd;
                } else if add_command {
                    self.pending_commands_count += 1;
                    self.run_pending_commands(mail_handler, dma);
                }
                HleAction::None
            }
            ZeldaMailState::WritingCmd => {
                self.write32(mail);
                self.expected_cmd_mails = self.expected_cmd_mails.saturating_sub(1);
                if self.expected_cmd_mails == 0 {
                    self.pending_commands_count += 1;
                    self.mail_state = ZeldaMailState::Waiting;
                    self.run_pending_commands(mail_handler, dma);
                }
                HleAction::None
            }
            ZeldaMailState::Rendering => {
                self.sync_max_voice_id = u32::MAX;
                self.sync_voice_skip_flags.fill(0xffff);
                self.render_audio(mail_handler, dma);
                mail_handler.request_irq(0);
                HleAction::None
            }
            ZeldaMailState::Halted => HleAction::None,
        }
    }

    fn run_pending_commands(&mut self, mail_handler: &mut MailHandler, dma: &mut dyn DmaMemory) {
        if self.rendering_in_progress() || !self.cmd_can_execute {
            return;
        }

        while self.pending_commands_count > 0 {
            let cmd_mail = self.read32();
            if (cmd_mail & 0x8000_0000) == 0 {
                continue;
            }
            let command = (cmd_mail >> 24) & 0x7f;
            let sync = (cmd_mail >> 16) as u16;
            let extra_data = (cmd_mail & 0xffff) as u16;
            self.pending_commands_count -= 1;

            match command {
                0x00 | 0x0a | 0x0b | 0x0f => {
                    self.send_command_ack(mail_handler, false, sync);
                }
                0x03 => {
                    if (self.flags & LIGHT_PROTOCOL) == 0 {
                        self.send_command_ack(mail_handler, false, sync);
                    }
                }
                0x04..=0x09 => {
                    self.mail_state = ZeldaMailState::Halted;
                    return;
                }
                // Command 01: Setup VPB base, resampling coeffs, patterns, sine table, AFC coeffs, reverb PBs.
                0x01 => {
                    self.rendering_voices_per_frame = extra_data;
                    self.renderer.vpb_base_addr = self.read32();
                    let table_addr = self.read32();

                    read_mem1_be_i16s(dma, table_addr, &mut self.renderer.resampling_coeffs);
                    read_mem1_be_i16s(
                        dma,
                        table_addr.wrapping_add(0x200),
                        &mut self.renderer.const_patterns,
                    );
                    if (self.flags & LIGHT_PROTOCOL) == 0 {
                        read_mem1_be_i16s(
                            dma,
                            table_addr.wrapping_add(0x400),
                            &mut self.renderer.sine_table,
                        );
                    }

                    let afc_addr = self.read32();
                    read_mem1_be_i16s(dma, afc_addr, &mut self.renderer.afc_coeffs);

                    self.renderer.reverb_pb_base_addr = self.read32();
                    self.send_command_ack(mail_handler, false, sync);
                }
                // Command 02: Render N audio frames.
                0x02 => {
                    self.rendering_requested_frames = (cmd_mail >> 16) & 0xff;
                    self.renderer.output_volume = extra_data;
                    self.renderer.output_lbuf_addr = self.read32();
                    self.renderer.output_rbuf_addr = self.read32();
                    if (self.flags & COMBINED_CMD_0D) != 0 {
                        let _ = self.read32();
                        let _ = self.read32();
                    }
                    self.rendering_curr_frame = 0;
                    self.rendering_curr_voice = 0;

                    if (self.flags & LIGHT_PROTOCOL) != 0 {
                        self.send_command_ack(
                            mail_handler,
                            false,
                            self.rendering_requested_frames as u16,
                        );
                        self.mail_state = ZeldaMailState::Rendering;
                    } else {
                        self.render_audio(mail_handler, dma);
                    }
                    return;
                }
                // Command 0C: GBA crypto or legacy/NOP.
                0x0c => {
                    if (self.flags & SUPPORTS_GBA_CRYPTO) != 0 {
                        let addr = self.read32();
                        process_gba_crypto(dma, addr);
                    } else if (self.flags & WEIRD_CMD_0C) != 0 {
                        let _ = self.read32();
                        let _ = self.read32();
                    }
                    self.send_command_ack(mail_handler, false, sync);
                }
                // Command 0D: Wind Waker / Double Dash extra param.
                0x0d => {
                    if (self.flags & NO_CMD_0D) == 0 {
                        let _ = self.read32();
                    }
                    self.send_command_ack(mail_handler, false, sync);
                }
                _ => {
                    self.mail_state = ZeldaMailState::Halted;
                    return;
                }
            }
        }
    }

    fn send_command_ack(&self, mail_handler: &mut MailHandler, done_rendering: bool, sync: u16) {
        if (self.flags & LIGHT_PROTOCOL) != 0 {
            let val = 2 * ((sync >> 8) & 0x7f) + 0x62;
            mail_handler.push_mail(0x8000_0000 | u32::from(val), false, 0);
        } else if done_rendering {
            mail_handler.push_mail(DSP_FRAME_END, true, 0);
        } else {
            mail_handler.push_mail(DSP_SYNC, true, 0);
            mail_handler.push_mail(0xf355_0000 | u32::from(sync), false, 0);
        }
    }

    fn render_audio(&mut self, mail_handler: &mut MailHandler, dma: &mut dyn DmaMemory) {
        if !self.rendering_in_progress() {
            return;
        }

        let max_voices = u32::from(self.rendering_voices_per_frame)
            .min((self.sync_voice_skip_flags.len() as u32) << 4);

        while self.rendering_curr_frame < self.rendering_requested_frames {
            if self.rendering_curr_voice == 0 {
                self.renderer.prepare_frame(dma);
            }

            while self.rendering_curr_voice < max_voices {
                if self.rendering_curr_voice >= self.sync_max_voice_id {
                    return;
                }
                let flags = self.sync_voice_skip_flags[(self.rendering_curr_voice >> 4) as usize];
                let bit = 0xf - (self.rendering_curr_voice & 0xf);
                if (flags & (1u16 << bit)) != 0 {
                    self.renderer.add_voice(self.rendering_curr_voice as u16, dma);
                }
                self.rendering_curr_voice += 1;
            }

            if (self.flags & LIGHT_PROTOCOL) == 0 {
                self.send_command_ack(
                    mail_handler,
                    false,
                    0xff00 | (self.rendering_curr_frame as u16),
                );
            }

            self.renderer.finalize_frame(dma);

            self.rendering_curr_voice = 0;
            self.sync_max_voice_id = 0;
            self.rendering_curr_frame += 1;
        }

        if (self.flags & LIGHT_PROTOCOL) == 0 {
            self.send_command_ack(mail_handler, true, 0);
            self.cmd_can_execute = false;
        } else {
            self.mail_state = ZeldaMailState::Waiting;
        }
    }
}

#[inline]
const fn vpb_u32(vpb: &[u16; 0xc0], hi_idx: usize) -> u32 {
    ((vpb[hi_idx] as u32) << 16) | (vpb[hi_idx + 1] as u32)
}

#[inline]
fn set_vpb_u32(vpb: &mut [u16; 0xc0], hi_idx: usize, val: u32) {
    vpb[hi_idx] = (val >> 16) as u16;
    vpb[hi_idx + 1] = (val & 0xffff) as u16;
}
