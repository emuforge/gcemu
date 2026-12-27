//! GameCube HLE `ROM`, `CARD`, and `GBA` microcodes (plus shared GBA crypto).
//!
//! Reference: Dolphin `Core/HW/DSPHLE/UCodes/{ROM,CARD,GBA}.cpp` (GPL-2.0-or-later).

use forge_state::{state_enum, state_struct};
use gc_types::DmaMemory;

use crate::hle::{
    DSP_DONE, DSP_INIT, HleAction, MAIL_NEW_UCODE, MAIL_RESET, MailHandler, UCODE_ROM,
    hash_mem1_ucode, read_mem1_be_u32, write_mem1_be_u32,
};
use crate::mem1_phys;

/// GameCube boot ROM HLE ucode (`0x8071_FEED` handshake and `0x80F3_xxxx` loader).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RomUCode {
    /// MEM1 address of incoming ucode (`0x80F3_A001`).
    pub ram_address: u32,
    /// IRAM byte length (`0x80F3_A002`).
    pub length: u16,
    /// DRAM byte length (`0x80F3_B002`).
    pub dmem_length: u16,
    /// Destination IRAM word address (`0x80F3_C002`).
    pub imem_address: u16,
    /// Start PC in IRAM (`0x80F3_D001`).
    pub start_pc: u16,
    /// Pending `0x80F3_xxxx` command awaiting its value mail.
    pub next_parameter: u32,
}

state_struct!(RomUCode {
    ram_address,
    length,
    dmem_length,
    imem_address,
    start_pc,
    next_parameter
});

impl RomUCode {
    /// Resets boot loader state.
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Sends the boot ROM `0x8071_FEED` handshake mail.
    pub fn initialize(&self, mail_handler: &mut MailHandler) {
        mail_handler.push_mail(0x8071_feed, false, 0);
    }

    /// Processes a CPU-to-DSP mail during ROM boot.
    pub fn handle_mail(
        &mut self,
        mail: u32,
        mail_handler: &mut MailHandler,
        dma: &dyn DmaMemory,
    ) -> HleAction {
        if self.next_parameter == 0 {
            if (mail & 0xffff_0000) != 0x80f3_0000 {
                mail_handler.push_mail(0xfeee_0000 | (mail & 0xffff), false, 0);
            } else {
                self.next_parameter = mail;
            }
            return HleAction::None;
        }

        match self.next_parameter {
            0x80f3_a001 => self.ram_address = mail,
            0x80f3_a002 => self.length = (mail & 0xffff) as u16,
            0x80f3_b002 => self.dmem_length = (mail & 0xffff) as u16,
            0x80f3_c002 => self.imem_address = (mail & 0xffff) as u16,
            0x80f3_d001 => {
                self.start_pc = (mail & 0xffff) as u16;
                self.next_parameter = 0;
                let crc =
                    hash_mem1_ucode(dma, mem1_phys(self.ram_address), usize::from(self.length));
                return HleAction::SetUCode(crc);
            }
            _ => {}
        }

        self.next_parameter = 0;
        HleAction::None
    }
}

/// GameCube Memory Card unlock HLE ucode (`0x65d6cc6f`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CardUCode {
    /// Internal state tag (kept for savestate compatibility).
    pub state: u32,
}

state_struct!(CardUCode { state });

impl CardUCode {
    /// Resets CARD ucode state.
    pub fn reset(&mut self) {
        self.state = 0;
    }

    /// Pushes `DSP_INIT` mail.
    pub fn initialize(&self, mail_handler: &mut MailHandler) {
        mail_handler.push_mail(DSP_INIT, false, 0);
    }

    /// Handles unlock mail (`0xFF00_0000`), replies `DSP_DONE`, and returns to `ROM`.
    pub fn handle_mail(&mut self, _mail: u32, mail_handler: &mut MailHandler) -> HleAction {
        mail_handler.push_mail(DSP_DONE, false, 0);
        HleAction::SetUCode(UCODE_ROM)
    }
}

/// GBA JoyBoot crypto ucode state machine.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GbaMailState {
    /// Waiting for `0xabba_0000` request mail.
    #[default]
    WaitingForRequest,
    /// Waiting for MEM1 parameter block address.
    WaitingForAddress,
    /// Waiting for `MAIL_NEW_UCODE` or `MAIL_RESET`.
    WaitingForNextTask,
}

state_enum!(GbaMailState { WaitingForRequest, WaitingForAddress, WaitingForNextTask });

/// GameCube GBA JoyBoot crypto HLE ucode (`0xdd7e72d5`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GbaUCode {
    /// Current protocol state.
    pub mail_state: GbaMailState,
}

state_struct!(GbaUCode { mail_state });

impl GbaUCode {
    const REQUEST_MAIL: u32 = 0xabba_0000;

    /// Resets GBA ucode state.
    pub fn reset(&mut self) {
        self.mail_state = GbaMailState::WaitingForRequest;
    }

    /// Pushes `DSP_INIT` mail.
    pub fn initialize(&self, mail_handler: &mut MailHandler) {
        mail_handler.push_mail(DSP_INIT, false, 0);
    }

    /// Handles GBA JoyBoot request, crypto address, and next-task mails.
    pub fn handle_mail(
        &mut self,
        mail: u32,
        mail_handler: &mut MailHandler,
        dma: &mut dyn DmaMemory,
    ) -> HleAction {
        match self.mail_state {
            GbaMailState::WaitingForRequest => {
                if mail == Self::REQUEST_MAIL {
                    self.mail_state = GbaMailState::WaitingForAddress;
                }
                HleAction::None
            }
            GbaMailState::WaitingForAddress => {
                let address = mail & 0x0fff_ffff;
                process_gba_crypto(dma, address);
                mail_handler.push_mail(DSP_DONE, false, 0);
                self.mail_state = GbaMailState::WaitingForNextTask;
                HleAction::None
            }
            GbaMailState::WaitingForNextTask => match mail {
                MAIL_NEW_UCODE => HleAction::StartBootUpload,
                MAIL_RESET => HleAction::SetUCode(UCODE_ROM),
                _ => HleAction::None,
            },
        }
    }
}

/// Computes GBA JoyBoot authentication key and packed transmission parameters
/// in MEM1 (shared by `GBA` ucode and early `Zelda` light-protocol ucodes).
pub fn process_gba_crypto(dma: &mut dyn DmaMemory, address: u32) {
    // Nonce challenge is stored little-endian in MEM1.
    let challenge = read_mem1_be_u32(dma, address).swap_bytes();
    let logo_palette = read_mem1_be_u32(dma, address.wrapping_add(4));
    let logo_speed_32 = read_mem1_be_u32(dma, address.wrapping_add(8));
    let length = read_mem1_be_u32(dma, address.wrapping_add(12));
    let dest_addr = read_mem1_be_u32(dma, address.wrapping_add(16));

    // Unwrap key with 'sedo'.
    let key = challenge ^ 0x6f64_6573;
    write_mem1_be_u32(dma, dest_addr, key);

    let logo_speed = i16::from((logo_speed_32 as u8) as i8);
    let mut palette_speed_coded: u16 = if logo_speed < 0 {
        (((-logo_speed + 2) * 2) as u16) | ((logo_palette as u16) << 4)
    } else if logo_speed == 0 {
        ((logo_palette as u16) * 2) | 0x70
    } else {
        (((logo_speed - 1) * 2) as u16) | ((logo_palette as u16) << 4)
    };

    let aligned_len = (length.wrapping_add(7)) & !7;
    let length_no_header = (aligned_len as i32).wrapping_sub(0x200);
    let packet_pair_count: u16 =
        if length_no_header < 0 { 0 } else { (length_no_header / 8) as u16 };
    palette_speed_coded |= (packet_pair_count & 0x4000) >> 14;

    let mut t1 = (((u32::from(packet_pair_count) << 16) | 0x3f80) & 0x3f80_ffff).wrapping_mul(2);
    let sign_mask = (i16::from(((t1 >> 8) as u8) as i8) as u16) & packet_pair_count;
    t1 = t1.wrapping_add(u32::from(sign_mask) << 16);
    let t2 = ((u32::from(palette_speed_coded) & 0xff) << 16)
        .wrapping_add(t1 & 0x00ff_0000)
        .wrapping_add((t1 >> 8) & 0x00ff_ff00);
    let mut t3 = (u32::from(palette_speed_coded) << 16)
        | ((t2 << 8) & 0xff00_0000)
        | (t1 >> 16)
        | 0x8080_8080;

    t3 ^= if (t3 & 0x200) != 0 { 0x6f64_6573 } else { 0x6177_614b };
    write_mem1_be_u32(dma, dest_addr.wrapping_add(4), t3);
}
