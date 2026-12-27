//! High-level emulation of the GameCube AX audio DSP microcode.
//!
//! Reference: Dolphin `Core/HW/DSPHLE/UCodes/{AX,AXStructs,AXVoice}.{cpp,h}`
//! (GPL-2.0-or-later). GameCube-only (all Wii / AXWii code excluded).
//!
//! Uses voice-outer 32-sample (1 ms x 5 ms = 160 samples) chunked zero-allocation
//! mixing with Dolphin's embedded legal free `dsp_coef.bin` polyphase table.

use forge_state::{StateIo, Stateful, state_enum};
use gc_types::DmaMemory;

use crate::accelerator::{AccelEvent, Accelerator};
use crate::hle::{
    DSP_INIT, DSP_RESUME, DSP_YIELD, HleAction, MAIL_CONTINUE, MAIL_NEW_UCODE, MAIL_RESET,
    MAIL_RESUME, MailHandler, TASK_MAIL_MASK, TASK_MAIL_TO_DSP, UCODE_ROM, read_mem1_be_i32s,
    read_mem1_be_u16s, write_mem1_be_i32s, write_mem1_be_u16s,
};
use crate::roms::{DSP_COEF_WORDS, load_coef_i16};

const MAIL_CMDLIST: u32 = 0xbabe_0000;
const MAIL_CMDLIST_MASK: u32 = 0xffff_0000;
const AX_EMPTY_COMMAND_LIST_CYCLES: u64 = 2_500;

const SAMPLES_PER_MS: usize = 32;
const FRAME_MS: usize = 5;
const FRAME_SAMPLES: usize = SAMPLES_PER_MS * FRAME_MS; // 160

const AXPB_WORDS: usize = 122;
const AXPB_LPF_WORD: usize = 93;
const AXPB_LOOP_COUNTER_WORD: usize = 97;

// Normalized AX mixer control bitflags (matching Dolphin's AXMixControl).
const MIX_MAIN_L: u32 = 0x00_0001;
const MIX_MAIN_L_RAMP: u32 = 0x00_0002;
const MIX_MAIN_R: u32 = 0x00_0004;
const MIX_MAIN_R_RAMP: u32 = 0x00_0008;
const MIX_MAIN_S: u32 = 0x00_0010;
const MIX_MAIN_S_RAMP: u32 = 0x00_0020;
const MIX_AUXA_L: u32 = 0x00_0040;
const MIX_AUXA_L_RAMP: u32 = 0x00_0080;
const MIX_AUXA_R: u32 = 0x00_0100;
const MIX_AUXA_R_RAMP: u32 = 0x00_0200;
const MIX_AUXA_S: u32 = 0x00_0400;
const MIX_AUXA_S_RAMP: u32 = 0x00_0800;
const MIX_AUXB_L: u32 = 0x00_1000;
const MIX_AUXB_L_RAMP: u32 = 0x00_2000;
const MIX_AUXB_R: u32 = 0x00_4000;
const MIX_AUXB_R_RAMP: u32 = 0x00_8000;
const MIX_AUXB_S: u32 = 0x01_0000;
const MIX_AUXB_S_RAMP: u32 = 0x02_0000;
const MIX_ALL_RAMPS: u32 = 0xaa_aaaa;

const SRCTYPE_POLYPHASE: u16 = 0;
const SRCTYPE_LINEAR: u16 = 1;

/// AX HLE mail state machine.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AxMailState {
    /// Waiting for `0xBABE_xxxx` command list size mail.
    #[default]
    WaitingForCmdListSize,
    /// Waiting for MEM1 address of the command list.
    WaitingForCmdListAddress,
    /// Waiting for `0xCDD1_xxxx` next task mail (`CONTINUE`, `NEW_UCODE`, `RESET`, `RESUME`).
    WaitingForNextTask,
}

state_enum!(AxMailState { WaitingForCmdListSize, WaitingForCmdListAddress, WaitingForNextTask });

/// GameCube AX HLE microcode state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AxUCode {
    /// Active AX ucode CRC (distinguishes early `0x4e8a8b21` layout).
    pub crc: u32,
    /// Current mail protocol state.
    pub mail_state: AxMailState,
    /// 9 mixing buffers (main L/R/S, auxA L/R/S, auxB L/R/S), 160 samples each.
    pub buffers: [[i32; FRAME_SAMPLES]; 9],
    /// Command list staging buffer (up to 512 halfwords).
    pub cmdlist: [u16; 512],
    /// Pending command list word count.
    pub cmdlist_size: u32,
    /// Compressor release position.
    pub compressor_pos: u16,
    /// Shared hardware ARAM/ADPCM accelerator for voice sample reads.
    pub accelerator: Accelerator,
    /// Embedded polyphase resampling coefficients (`dsp_coef.bin`, immutable).
    pub coeffs: Box<[i16; DSP_COEF_WORDS]>,
}

impl Stateful for AxUCode {
    fn state(&mut self, io: &mut StateIo) {
        self.crc.state(io);
        self.mail_state.state(io);
        self.buffers.state(io);
        self.cmdlist.state(io);
        self.cmdlist_size.state(io);
        self.compressor_pos.state(io);
        self.accelerator.state(io);
        // `coeffs` is immutable from `dsp_coef.bin`.
    }
}

impl AxUCode {
    /// Creates a new GameCube AX HLE instance with embedded resampling coefficients.
    #[must_use]
    pub fn new(crc: u32) -> Self {
        Self {
            crc,
            mail_state: AxMailState::WaitingForCmdListSize,
            buffers: [[0; FRAME_SAMPLES]; 9],
            cmdlist: [0; 512],
            cmdlist_size: 0,
            compressor_pos: 0,
            accelerator: Accelerator::new(),
            coeffs: load_coef_i16(),
        }
    }

    /// Resets AX state for a newly loaded ucode CRC.
    pub fn reset(&mut self, crc: u32) {
        self.crc = crc;
        self.mail_state = AxMailState::WaitingForCmdListSize;
        self.buffers = [[0; FRAME_SAMPLES]; 9];
        self.cmdlist = [0; 512];
        self.cmdlist_size = 0;
        self.compressor_pos = 0;
        self.accelerator.reset();
    }

    /// Sends `DSP_INIT` mail with interrupt.
    pub fn initialize(&self, mail_handler: &mut MailHandler) {
        mail_handler.push_mail(DSP_INIT, true, 0);
    }

    /// Processes a CPU-to-DSP mail.
    pub fn handle_mail(
        &mut self,
        mut mail: u32,
        mail_handler: &mut MailHandler,
        dma: &mut dyn DmaMemory,
    ) -> HleAction {
        match self.mail_state {
            AxMailState::WaitingForCmdListSize => {
                if (mail & MAIL_CMDLIST_MASK) == MAIL_CMDLIST {
                    self.cmdlist_size = mail & !MAIL_CMDLIST_MASK;
                    self.mail_state = AxMailState::WaitingForCmdListAddress;
                }
                HleAction::None
            }
            AxMailState::WaitingForCmdListAddress => {
                self.copy_cmdlist(mail, self.cmdlist_size as u16, dma);
                self.handle_command_list(dma);
                self.cmdlist_size = 0;
                mail_handler.push_mail(DSP_YIELD, true, AX_EMPTY_COMMAND_LIST_CYCLES);
                self.mail_state = AxMailState::WaitingForNextTask;
                HleAction::None
            }
            AxMailState::WaitingForNextTask => {
                if (mail & TASK_MAIL_MASK) != TASK_MAIL_TO_DSP {
                    mail = TASK_MAIL_TO_DSP | (mail & !TASK_MAIL_MASK);
                }
                match mail {
                    MAIL_RESUME => {
                        mail_handler.push_mail(DSP_RESUME, true, 0);
                        self.mail_state = AxMailState::WaitingForCmdListSize;
                        HleAction::None
                    }
                    MAIL_NEW_UCODE => {
                        self.mail_state = AxMailState::WaitingForCmdListSize;
                        HleAction::StartBootUpload
                    }
                    MAIL_RESET => HleAction::SetUCode(UCODE_ROM),
                    MAIL_CONTINUE => {
                        self.mail_state = AxMailState::WaitingForCmdListSize;
                        HleAction::None
                    }
                    _ => HleAction::None,
                }
            }
        }
    }

    fn copy_cmdlist(&mut self, addr: u32, size: u16, dma: &dyn DmaMemory) {
        let count = usize::from(size);
        if count >= self.cmdlist.len() {
            return;
        }
        read_mem1_be_u16s(dma, addr, &mut self.cmdlist[..count]);
    }

    #[inline]
    fn has_lpf(&self) -> bool {
        self.crc != 0x4e8a_8b21
    }

    fn convert_mixer_control(&self, mixer_control: u16) -> u32 {
        let mut ret = 0u32;
        if self.crc == 0x4e8a_8b21 {
            if (mixer_control & 0x0010) != 0 {
                ret |= MIX_MAIN_L | MIX_MAIN_R;
                if (mixer_control & 0x0006) == 0 {
                    ret |= MIX_AUXB_L | MIX_AUXB_R;
                }
                if (mixer_control & 0x0007) == 1 {
                    ret |= MIX_AUXA_L | MIX_AUXA_R | MIX_AUXA_S;
                }
            } else {
                ret |= MIX_MAIN_L | MIX_MAIN_R;
                if (mixer_control & 0x0001) != 0 {
                    ret |= MIX_AUXA_L | MIX_AUXA_R;
                }
                if (mixer_control & 0x0002) != 0 {
                    ret |= MIX_AUXB_L | MIX_AUXB_R;
                }
                if (mixer_control & 0x0004) != 0 {
                    ret |= MIX_MAIN_S;
                    if (ret & MIX_AUXA_L) != 0 {
                        ret |= MIX_AUXA_S;
                    }
                    if (ret & MIX_AUXB_L) != 0 {
                        ret |= MIX_AUXB_S;
                    }
                }
            }
            if (mixer_control & 0x0008) != 0 {
                ret |= MIX_ALL_RAMPS;
            }
        } else {
            if (mixer_control & 0x0001) != 0 {
                ret |= MIX_MAIN_L;
            }
            if (mixer_control & 0x0002) != 0 {
                ret |= MIX_MAIN_R;
            }
            if (mixer_control & 0x0004) != 0 {
                ret |= MIX_MAIN_S;
            }
            if (mixer_control & 0x0008) != 0 {
                ret |= MIX_MAIN_L_RAMP | MIX_MAIN_R_RAMP | MIX_MAIN_S_RAMP;
            }
            if (mixer_control & 0x0010) != 0 {
                ret |= MIX_AUXA_L;
            }
            if (mixer_control & 0x0020) != 0 {
                ret |= MIX_AUXA_R;
            }
            if (mixer_control & 0x0040) != 0 {
                ret |= MIX_AUXA_L_RAMP | MIX_AUXA_R_RAMP;
            }
            if (mixer_control & 0x0080) != 0 {
                ret |= MIX_AUXA_S;
            }
            if (mixer_control & 0x0100) != 0 {
                ret |= MIX_AUXA_S_RAMP;
            }
            if (mixer_control & 0x0200) != 0 {
                ret |= MIX_AUXB_L;
            }
            if (mixer_control & 0x0400) != 0 {
                ret |= MIX_AUXB_R;
            }
            if (mixer_control & 0x0800) != 0 {
                ret |= MIX_AUXB_L_RAMP | MIX_AUXB_R_RAMP;
            }
            if (mixer_control & 0x1000) != 0 {
                ret |= MIX_AUXB_S;
            }
            if (mixer_control & 0x2000) != 0 {
                ret |= MIX_AUXB_S_RAMP;
            }
        }
        ret
    }

    fn handle_command_list(&mut self, dma: &mut dyn DmaMemory) {
        let mut pb_addr: u32 = 0;
        let mut idx: usize = 0;
        let mut guard: usize = 0;

        while idx < self.cmdlist.len() && guard < 1024 {
            guard += 1;
            let cmd = self.cmdlist[idx];
            idx += 1;
            match cmd {
                // CMD_SETUP
                0x00 => {
                    let addr = hilo(&self.cmdlist, &mut idx);
                    self.setup_processing(addr, dma);
                }
                // CMD_DL_AND_VOL_MIX
                0x01 => {
                    let addr = hilo(&self.cmdlist, &mut idx);
                    let vol_main = next_u16(&self.cmdlist, &mut idx);
                    let vol_auxa = next_u16(&self.cmdlist, &mut idx);
                    let vol_auxb = next_u16(&self.cmdlist, &mut idx);
                    self.download_and_mix_with_volume(addr, [vol_main, vol_auxa, vol_auxb], dma);
                }
                // CMD_PB_ADDR
                0x02 => {
                    pb_addr = hilo(&self.cmdlist, &mut idx);
                }
                // CMD_PROCESS
                0x03 => {
                    self.process_pb_list(pb_addr, dma);
                }
                // CMD_MIX_AUXA / CMD_MIX_AUXB
                0x04 | 0x05 => {
                    let write_addr = hilo(&self.cmdlist, &mut idx);
                    let read_addr = hilo(&self.cmdlist, &mut idx);
                    self.mix_aux_samples(usize::from(cmd - 0x04), write_addr, read_addr, dma);
                }
                // CMD_UPLOAD_LRS
                0x06 => {
                    let dst = hilo(&self.cmdlist, &mut idx);
                    self.upload_lrs(dst, dma);
                }
                // CMD_SET_LR
                0x07 => {
                    let src = hilo(&self.cmdlist, &mut idx);
                    self.set_main_lr(src, dma);
                }
                // CMD_UNK_08
                0x08 => {
                    idx = idx.saturating_add(10);
                }
                // CMD_MIX_AUXB_NOWRITE
                0x09 => {
                    let read_addr = hilo(&self.cmdlist, &mut idx);
                    self.mix_aux_samples(1, 0, read_addr, dma);
                }
                // CMD_UNK_0A..0C (nops)
                0x0a..=0x0c => {}
                // CMD_MORE
                0x0d => {
                    let addr = hilo(&self.cmdlist, &mut idx);
                    let size = next_u16(&self.cmdlist, &mut idx);
                    self.copy_cmdlist(addr, size, dma);
                    idx = 0;
                }
                // CMD_OUTPUT
                0x0e => {
                    let surround_addr = hilo(&self.cmdlist, &mut idx);
                    let lr_addr = hilo(&self.cmdlist, &mut idx);
                    self.output_samples(lr_addr, surround_addr, dma);
                }
                // CMD_END
                0x0f => break,
                // CMD_MIX_AUXB_LR
                0x10 => {
                    let ul_addr = hilo(&self.cmdlist, &mut idx);
                    let dl_addr = hilo(&self.cmdlist, &mut idx);
                    self.mix_auxb_lr(ul_addr, dl_addr, dma);
                }
                // CMD_SET_OPPOSITE_LR
                0x11 => {
                    let src_addr = hilo(&self.cmdlist, &mut idx);
                    self.set_opposite_lr(src_addr, dma);
                }
                // CMD_COMPRESSOR
                0x12 => {
                    let threshold = next_u16(&self.cmdlist, &mut idx);
                    let frames = next_u16(&self.cmdlist, &mut idx);
                    let table_addr = hilo(&self.cmdlist, &mut idx);
                    self.run_compressor(threshold, frames, table_addr, dma);
                }
                // CMD_SEND_AUX_AND_MIX
                0x13 => {
                    let auxa_lrs_up = hilo(&self.cmdlist, &mut idx);
                    let auxb_s_up = hilo(&self.cmdlist, &mut idx);
                    let main_l_dl = hilo(&self.cmdlist, &mut idx);
                    let main_r_dl = hilo(&self.cmdlist, &mut idx);
                    let auxb_l_dl = hilo(&self.cmdlist, &mut idx);
                    let auxb_r_dl = hilo(&self.cmdlist, &mut idx);
                    self.send_aux_and_mix(
                        auxa_lrs_up,
                        auxb_s_up,
                        [main_l_dl, main_r_dl, auxb_l_dl, auxb_r_dl],
                        dma,
                    );
                }
                _ => break,
            }
        }
    }

    fn setup_processing(&mut self, init_addr: u32, dma: &dyn DmaMemory) {
        let mut init_words = [0u16; 9 * 3];
        read_mem1_be_u16s(dma, init_addr, &mut init_words);
        for i in 0..9 {
            let value =
                ((u32::from(init_words[3 * i]) << 16) | u32::from(init_words[3 * i + 1])) as i32;
            let delta = i32::from(init_words[3 * i + 2] as i16);
            if value == 0 {
                self.buffers[i].fill(0);
            } else {
                for (j, slot) in self.buffers[i].iter_mut().enumerate() {
                    *slot = value.wrapping_add((j as i32).wrapping_mul(delta));
                }
            }
        }
    }

    fn download_and_mix_with_volume(&mut self, addr: u32, volumes: [u16; 3], dma: &dyn DmaMemory) {
        let mut tmp = [0i32; FRAME_SAMPLES];
        for (group, &vol) in volumes.iter().enumerate() {
            for ch in 0..3 {
                let byte_off = (ch * FRAME_SAMPLES * 4) as u32;
                read_mem1_be_i32s(dma, addr.wrapping_add(byte_off), &mut tmp);
                let dst = &mut self.buffers[group * 3 + ch];
                for k in 0..FRAME_SAMPLES {
                    let s = (i64::from(tmp[k]) * i64::from(vol)) >> 15;
                    dst[k] = dst[k].wrapping_add(s as i32);
                }
            }
        }
    }

    fn read_pb(&self, addr: u32, pb: &mut [u16; AXPB_WORDS], dma: &dyn DmaMemory) {
        if self.has_lpf() {
            read_mem1_be_u16s(dma, addr, pb);
        } else {
            read_mem1_be_u16s(dma, addr, &mut pb[..AXPB_LPF_WORD]);
            pb[AXPB_LPF_WORD..AXPB_LOOP_COUNTER_WORD].fill(0);
            read_mem1_be_u16s(
                dma,
                addr.wrapping_add((AXPB_LPF_WORD * 2) as u32),
                &mut pb[AXPB_LOOP_COUNTER_WORD..],
            );
        }
    }

    fn write_pb(&self, addr: u32, pb: &[u16; AXPB_WORDS], dma: &mut dyn DmaMemory) {
        if self.has_lpf() {
            write_mem1_be_u16s(dma, addr, pb);
        } else {
            write_mem1_be_u16s(dma, addr, &pb[..AXPB_LPF_WORD]);
            write_mem1_be_u16s(
                dma,
                addr.wrapping_add((AXPB_LPF_WORD * 2) as u32),
                &pb[AXPB_LOOP_COUNTER_WORD..],
            );
        }
    }

    fn process_pb_list(&mut self, mut pb_addr: u32, dma: &mut dyn DmaMemory) {
        let mut pb = [0u16; AXPB_WORDS];
        let mut updates = [0u16; 64]; // 32 (offset, value) pairs
        let mut voice_count = 0usize;

        while pb_addr != 0 && voice_count < 256 {
            voice_count += 1;
            self.read_pb(pb_addr, &mut pb, dma);

            let updates_addr = (u32::from(pb[39]) << 16) | u32::from(pb[40]);
            if updates_addr != 0 {
                read_mem1_be_u16s(dma, updates_addr, &mut updates);
            } else {
                updates.fill(0);
            }

            let num_updates = [pb[34], pb[35], pb[36], pb[37], pb[38]];
            let mut update_cursor = 0usize;

            for (ms, &num_upd) in num_updates.iter().enumerate() {
                let count = usize::from(num_upd);
                if update_cursor < 32 && count <= 32 - update_cursor {
                    for u in update_cursor..update_cursor + count {
                        let off = usize::from(updates[u * 2]);
                        let val = updates[u * 2 + 1];
                        if off < AXPB_WORDS {
                            pb[off] = val;
                        }
                    }
                }
                update_cursor += count;

                let mctrl = self.convert_mixer_control(pb[6]);
                self.process_voice(&mut pb, ms * SAMPLES_PER_MS, mctrl, dma);
            }

            self.write_pb(pb_addr, &pb, dma);
            pb_addr = (u32::from(pb[0]) << 16) | u32::from(pb[1]);
        }
    }

    fn process_voice(
        &mut self,
        pb: &mut [u16; AXPB_WORDS],
        sample_offset: usize,
        mctrl: u32,
        dma: &dyn DmaMemory,
    ) {
        // pb[7] == running
        if pb[7] != 1 {
            return;
        }

        // Decode + resample 32 samples (voice-outer, zero-alloc).
        let mut samples = [0i16; SAMPLES_PER_MS];
        self.get_input_samples(pb, &mut samples, dma);

        // Apply global volume envelope (pb[50] cur_volume, pb[51] delta; signed on GC).
        let mut env_vol = pb[50] as i16;
        let env_delta = pb[51] as i16;
        for s in &mut samples {
            let scaled = (i32::from(*s) * i32::from(env_vol)) >> 15;
            *s = scaled.clamp(-0x8000, 0x7fff) as i16;
            env_vol = env_vol.wrapping_add(env_delta);
        }
        pb[50] = env_vol as u16;

        // Optional low-pass filter (pb[93..97]: on, yn1, a0, b0).
        if pb[93] != 0 {
            let mut yn1 = pb[94] as i16;
            let a0 = i32::from(pb[95]);
            let b0 = i32::from(pb[96] as i16);
            for s in &mut samples {
                let out = (a0 * i32::from(*s) + b0 * i32::from(yn1)) >> 15;
                yn1 = out.clamp(-0x8000, 0x7fff) as i16;
                *s = yn1;
            }
            pb[94] = yn1 as u16;
        }

        // Mix into the 9 channels according to `mctrl`.
        // PBMixer word offsets: main_l(9), main_r(11), auxA_l(13), auxA_r(15),
        // auxB_l(17), auxB_r(19), auxB_s(21), main_s(23), auxA_s(25).
        // PBDpop word offsets: main_l(41), auxA_l(42), auxB_l(43),
        // main_r(44), auxA_r(45), auxB_r(46), main_s(47), auxA_s(48), auxB_s(49).
        const CHANNEL_MAP: &[(usize, u32, u32, usize, usize)] = &[
            (0, MIX_MAIN_L, MIX_MAIN_L_RAMP, 9, 41),
            (1, MIX_MAIN_R, MIX_MAIN_R_RAMP, 11, 44),
            (2, MIX_MAIN_S, MIX_MAIN_S_RAMP, 23, 47),
            (3, MIX_AUXA_L, MIX_AUXA_L_RAMP, 13, 42),
            (4, MIX_AUXA_R, MIX_AUXA_R_RAMP, 15, 45),
            (5, MIX_AUXA_S, MIX_AUXA_S_RAMP, 25, 48),
            (6, MIX_AUXB_L, MIX_AUXB_L_RAMP, 17, 43),
            (7, MIX_AUXB_R, MIX_AUXB_R_RAMP, 19, 46),
            (8, MIX_AUXB_S, MIX_AUXB_S_RAMP, 21, 49),
        ];

        for &(buf_idx, on_bit, ramp_bit, vol_word, dpop_word) in CHANNEL_MAP {
            if (mctrl & on_bit) != 0 {
                let ramp = (mctrl & ramp_bit) != 0;
                let mut vol = pb[vol_word];
                let delta = if ramp { pb[vol_word + 1] } else { 0 };
                let mut last_dpop = pb[dpop_word] as i16;
                let out = &mut self.buffers[buf_idx][sample_offset..sample_offset + SAMPLES_PER_MS];
                for i in 0..SAMPLES_PER_MS {
                    let s = ((i64::from(samples[i]) * i64::from(vol)) >> 15).clamp(-0x8000, 0x7fff)
                        as i16;
                    out[i] = out[i].wrapping_add(i32::from(s));
                    vol = vol.wrapping_add(delta);
                    last_dpop = s;
                }
                pb[vol_word] = vol;
                pb[dpop_word] = last_dpop as u16;
            }
        }
    }

    fn get_input_samples(
        &mut self,
        pb: &mut [u16; AXPB_WORDS],
        output: &mut [i16; SAMPLES_PER_MS],
        dma: &dyn DmaMemory,
    ) {
        // Setup accelerator from PB audio_addr (55..63) & adpcm (63..83).
        let loop_addr = (u32::from(pb[57]) << 16) | u32::from(pb[58]);
        let end_addr = (u32::from(pb[59]) << 16) | u32::from(pb[60]);
        let cur_addr = (u32::from(pb[61]) << 16) | u32::from(pb[62]);

        self.accelerator.set_start_address(loop_addr);
        self.accelerator.set_end_address(end_addr);
        self.accelerator.set_current_address(cur_addr);
        self.accelerator.sample_format = pb[56];
        self.accelerator.gain = pb[79] as i16;
        self.accelerator.set_pred_scale(pb[80]);
        self.accelerator.yn1 = pb[81] as i16;
        self.accelerator.set_yn2(pb[82] as i16);

        let mut adpcm_coefs = [0i16; 16];
        for (i, dst) in adpcm_coefs.iter_mut().enumerate() {
            *dst = pb[63 + i] as i16;
        }

        let src_type = pb[4];
        let coef_select = usize::from(pb[5]);
        let ratio = (u32::from(pb[83]) << 16) | u32::from(pb[84]);
        let mut curr_pos = u32::from(pb[85]);
        let mut last_samples = [pb[86] as i16, pb[87] as i16, pb[88] as i16, pb[89] as i16];

        let read_next = |acc: &mut Accelerator, pb: &mut [u16; AXPB_WORDS]| -> i16 {
            let (val, ev) = acc.read_sample(&adpcm_coefs, dma);
            if ev == Some(AccelEvent::SampleReadEnd) {
                if pb[55] != 0 {
                    // Looping voice
                    acc.set_pred_scale(pb[90]);
                    if pb[8] != 1 {
                        // One-shot loop
                        acc.yn1 = pb[91] as i16;
                        acc.set_yn2(pb[92] as i16);
                    } else {
                        // Streaming loop: refresh YN2 to resume reads + bump loop_counter
                        let yn2 = acc.yn2;
                        acc.set_yn2(yn2);
                        pb[97] = pb[97].wrapping_add(1);
                    }
                } else {
                    pb[7] = 0; // running = 0
                }
            }
            val as i16
        };

        if src_type == SRCTYPE_POLYPHASE && coef_select < 4 {
            let coef_base = coef_select * 0x200;
            let mut temp = last_samples;
            let mut idx: usize = 4;

            for dst in output.iter_mut() {
                curr_pos = curr_pos.wrapping_add(ratio);
                while curr_pos >= 0x1_0000 {
                    temp[idx & 3] = read_next(&mut self.accelerator, pb);
                    idx = idx.wrapping_add(1);
                    curr_pos -= 0x1_0000;
                }
                let frac_idx = coef_base + (((curr_pos & 0xffff) >> 9) << 2) as usize;
                let t0 = i64::from(temp[idx & 3]);
                let t1 = i64::from(temp[idx.wrapping_add(1) & 3]);
                let t2 = i64::from(temp[idx.wrapping_add(2) & 3]);
                let t3 = i64::from(temp[idx.wrapping_add(3) & 3]);
                let samp = (t0 * i64::from(self.coeffs[frac_idx])
                    + t1 * i64::from(self.coeffs[frac_idx + 1])
                    + t2 * i64::from(self.coeffs[frac_idx + 2])
                    + t3 * i64::from(self.coeffs[frac_idx + 3]))
                    >> 15;
                *dst = samp.clamp(-0x8000, 0x7fff) as i16;
            }

            last_samples[3] = temp[idx.wrapping_sub(1) & 3];
            last_samples[2] = temp[idx.wrapping_sub(2) & 3];
            last_samples[1] = temp[idx.wrapping_sub(3) & 3];
            last_samples[0] = temp[idx.wrapping_sub(4) & 3];
        } else if src_type == SRCTYPE_LINEAR || src_type == SRCTYPE_POLYPHASE {
            let mut temp = last_samples;
            let mut idx: usize = 4;

            for dst in output.iter_mut() {
                curr_pos = curr_pos.wrapping_add(ratio);
                while curr_pos >= 0x1_0000 {
                    temp[idx & 3] = read_next(&mut self.accelerator, pb);
                    idx = idx.wrapping_add(1);
                    curr_pos -= 0x1_0000;
                }
                let curr_frac = (curr_pos & 0xffff) as u16;
                let inv_frac = curr_frac.wrapping_neg();
                let sample = if curr_frac != 0 {
                    let s0 = i32::from(temp[idx & 3]);
                    let s1 = i32::from(temp[idx.wrapping_add(1) & 3]);
                    ((s0 * i32::from(inv_frac) + s1 * i32::from(curr_frac)) >> 16) as i16
                } else {
                    temp[idx & 3]
                };
                *dst = sample;
            }

            last_samples[3] = temp[idx.wrapping_sub(1) & 3];
            last_samples[2] = temp[idx.wrapping_sub(2) & 3];
            last_samples[1] = temp[idx.wrapping_sub(3) & 3];
            last_samples[0] = temp[idx.wrapping_sub(4) & 3];
        } else {
            // SRCTYPE_NEAREST
            for dst in output.iter_mut() {
                *dst = read_next(&mut self.accelerator, pb);
            }
            last_samples.copy_from_slice(&output[SAMPLES_PER_MS - 4..]);
        }

        // Write back updated SRC and accelerator state into PB.
        pb[85] = (curr_pos & 0xffff) as u16;
        pb[86] = last_samples[0] as u16;
        pb[87] = last_samples[1] as u16;
        pb[88] = last_samples[2] as u16;
        pb[89] = last_samples[3] as u16;

        pb[61] = (self.accelerator.current_address >> 16) as u16;
        pb[62] = self.accelerator.current_address as u16;
        pb[80] = self.accelerator.pred_scale;
        pb[81] = self.accelerator.yn1 as u16;
        pb[82] = self.accelerator.yn2 as u16;
    }

    fn mix_aux_samples(
        &mut self,
        aux_id: usize,
        mut write_addr: u32,
        read_addr: u32,
        dma: &mut dyn DmaMemory,
    ) {
        let base = if aux_id == 0 { 3 } else { 6 };
        if write_addr != 0 {
            for ch in 0..3 {
                write_mem1_be_i32s(dma, write_addr, &self.buffers[base + ch]);
                write_addr = write_addr.wrapping_add((FRAME_SAMPLES * 4) as u32);
            }
        }
        let mut tmp = [0i32; FRAME_SAMPLES];
        for (ch, buf) in self.buffers.iter_mut().enumerate().take(3) {
            let off = (ch * FRAME_SAMPLES * 4) as u32;
            read_mem1_be_i32s(dma, read_addr.wrapping_add(off), &mut tmp);
            for (dst, &src) in buf.iter_mut().zip(tmp.iter()) {
                *dst = dst.wrapping_add(src);
            }
        }
    }

    fn upload_lrs(&self, mut dst_addr: u32, dma: &mut dyn DmaMemory) {
        for buf in self.buffers.iter().take(3) {
            write_mem1_be_i32s(dma, dst_addr, buf);
            dst_addr = dst_addr.wrapping_add((FRAME_SAMPLES * 4) as u32);
        }
    }

    fn set_main_lr(&mut self, src_addr: u32, dma: &dyn DmaMemory) {
        let mut tmp = [0i32; FRAME_SAMPLES];
        read_mem1_be_i32s(dma, src_addr, &mut tmp);
        self.buffers[0].copy_from_slice(&tmp);
        self.buffers[1].copy_from_slice(&tmp);
        self.buffers[2].fill(0);
    }

    fn run_compressor(
        &mut self,
        threshold: u16,
        release_frames: u16,
        table_addr: u32,
        dma: &dyn DmaMemory,
    ) {
        let thresh = i32::from(threshold);
        let triggered = (0..FRAME_SAMPLES).any(|i| {
            self.buffers[0][i].saturating_abs() > thresh
                || self.buffers[1][i].saturating_abs() > thresh
        });

        let frame_bytes = (FRAME_SAMPLES * 2) as u32;
        let table_offset = if triggered {
            let off = u32::from(self.compressor_pos) * frame_bytes;
            self.compressor_pos = release_frames;
            off
        } else if self.compressor_pos > 0 {
            self.compressor_pos -= 1;
            const ATTACK_ENTRY_COUNT: u32 = 11;
            (ATTACK_ENTRY_COUNT + u32::from(self.compressor_pos)) * frame_bytes
        } else {
            return;
        };

        let mut ramp = [0u16; FRAME_SAMPLES];
        read_mem1_be_u16s(dma, table_addr.wrapping_add(table_offset), &mut ramp);
        for (i, &coef) in ramp.iter().enumerate() {
            self.buffers[0][i] = ((i64::from(self.buffers[0][i]) * i64::from(coef)) >> 15) as i32;
            self.buffers[1][i] = ((i64::from(self.buffers[1][i]) * i64::from(coef)) >> 15) as i32;
        }
    }

    fn output_samples(&self, lr_addr: u32, surround_addr: u32, dma: &mut dyn DmaMemory) {
        write_mem1_be_i32s(dma, surround_addr, &self.buffers[2]);

        // Output interleaved big-endian RL stereo samples (matching GC Audio DMA hardware).
        let mut out = [0u16; FRAME_SAMPLES * 2];
        for i in 0..FRAME_SAMPLES {
            let left = self.buffers[0][i].clamp(-0x8000, 0x7fff) as i16;
            let right = self.buffers[1][i].clamp(-0x8000, 0x7fff) as i16;
            out[2 * i] = right as u16;
            out[2 * i + 1] = left as u16;
        }
        write_mem1_be_u16s(dma, lr_addr, &out);
    }

    fn mix_auxb_lr(&mut self, ul_addr: u32, dl_addr: u32, dma: &mut dyn DmaMemory) {
        write_mem1_be_i32s(dma, ul_addr, &self.buffers[6]);
        write_mem1_be_i32s(dma, ul_addr.wrapping_add((FRAME_SAMPLES * 4) as u32), &self.buffers[7]);

        let mut tmp = [0i32; FRAME_SAMPLES];
        read_mem1_be_i32s(dma, dl_addr, &mut tmp);
        for i in 0..FRAME_SAMPLES {
            self.buffers[6][i] = tmp[i];
            self.buffers[0][i] = self.buffers[0][i].wrapping_add(tmp[i]);
        }
        read_mem1_be_i32s(dma, dl_addr.wrapping_add((FRAME_SAMPLES * 4) as u32), &mut tmp);
        for i in 0..FRAME_SAMPLES {
            self.buffers[7][i] = tmp[i];
            self.buffers[1][i] = self.buffers[1][i].wrapping_sub(tmp[i]);
        }
    }

    fn set_opposite_lr(&mut self, src_addr: u32, dma: &dyn DmaMemory) {
        let mut tmp = [0i32; FRAME_SAMPLES];
        read_mem1_be_i32s(dma, src_addr, &mut tmp);
        for i in 0..FRAME_SAMPLES {
            self.buffers[0][i] = tmp[i].wrapping_neg();
            self.buffers[1][i] = tmp[i];
            self.buffers[2][i] = 0;
        }
    }

    fn send_aux_and_mix(
        &mut self,
        auxa_lrs_up: u32,
        auxb_s_up: u32,
        dl_addrs: [u32; 4],
        dma: &mut dyn DmaMemory,
    ) {
        for ch in 0..3 {
            let off = (ch * FRAME_SAMPLES * 4) as u32;
            write_mem1_be_i32s(dma, auxa_lrs_up.wrapping_add(off), &self.buffers[3 + ch]);
        }
        write_mem1_be_i32s(dma, auxb_s_up, &self.buffers[8]);

        let targets = [0usize, 1, 6, 7];
        let mut tmp = [0i32; FRAME_SAMPLES];
        for (i, &buf_idx) in targets.iter().enumerate() {
            read_mem1_be_i32s(dma, dl_addrs[i], &mut tmp);
            for k in 0..FRAME_SAMPLES {
                self.buffers[buf_idx][k] = self.buffers[buf_idx][k].wrapping_add(tmp[k]);
            }
        }
    }
}

#[inline]
fn next_u16(list: &[u16], idx: &mut usize) -> u16 {
    let val = list.get(*idx).copied().unwrap_or(0);
    *idx += 1;
    val
}

#[inline]
fn hilo(list: &[u16], idx: &mut usize) -> u32 {
    let hi = next_u16(list, idx);
    let lo = next_u16(list, idx);
    (u32::from(hi) << 16) | u32::from(lo)
}
