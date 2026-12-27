//! Optional high-level emulation (HLE) of GameCube DSP microcodes.
//!
//! Reference: Dolphin `Core/HW/DSPHLE/*` (GPL-2.0-or-later).
//! Covers GameCube microcodes ONLY (`ROM`, `INIT`, `Zelda`, `AX`, `CARD`, `GBA`).
//! All Wii (`AXWii`, `NO_ARAM` Zelda) and Triforce code is excluded.

pub mod ax;
pub mod ucodes;
pub mod zelda;

use std::collections::VecDeque;

use forge_state::{StateIo, Stateful, state_enum, state_struct};
use gc_types::DmaMemory;

use crate::hle::ax::AxUCode;
use crate::hle::ucodes::{CardUCode, GbaUCode, RomUCode};
use crate::hle::zelda::ZeldaUCode;
use crate::lle::{CR_HALT, CR_INIT, CR_INIT_CODE, CR_RESET};
use crate::mem1_phys;
use crate::roms::hash_ector;

/// Synthetic CRC identifying the boot ROM ucode.
pub const UCODE_ROM: u32 = 0x0000_0000;
/// Synthetic CRC identifying the `DSPInit` audio system boot ucode.
pub const UCODE_INIT_AUDIO_SYSTEM: u32 = 0x0000_0001;
/// Synthetic CRC for no active ucode.
pub const UCODE_NULL: u32 = 0xffff_ffff;

/// High-word mask for task-management mails (`0xDCD1_xxxx` / `0xCDD1_xxxx`).
pub const TASK_MAIL_MASK: u32 = 0xffff_0000;
/// Prefix for task-management mails sent from DSP to CPU.
pub const TASK_MAIL_TO_CPU: u32 = 0xdcd1_0000;
/// DSP ucode initialized (`0xDCD1_0000`).
pub const DSP_INIT: u32 = TASK_MAIL_TO_CPU;
/// DSP ucode resumed (`0xDCD1_0001`).
pub const DSP_RESUME: u32 = TASK_MAIL_TO_CPU | 0x0001;
/// DSP ucode yielded (`0xDCD1_0002`).
pub const DSP_YIELD: u32 = TASK_MAIL_TO_CPU | 0x0002;
/// DSP ucode finished (`0xDCD1_0003`).
pub const DSP_DONE: u32 = TASK_MAIL_TO_CPU | 0x0003;
/// DSP sync acknowledgment (`0xDCD1_0004`).
pub const DSP_SYNC: u32 = TASK_MAIL_TO_CPU | 0x0004;
/// Zelda ucode audio frame rendering finished (`0xDCD1_0005`).
pub const DSP_FRAME_END: u32 = TASK_MAIL_TO_CPU | 0x0005;

/// Prefix for task-management mails sent from CPU to DSP.
pub const TASK_MAIL_TO_DSP: u32 = 0xcdd1_0000;
/// CPU requests ucode resume (`0xCDD1_0000`).
pub const MAIL_RESUME: u32 = TASK_MAIL_TO_DSP;
/// CPU initiates 10-mail new ucode upload (`0xCDD1_0001`).
pub const MAIL_NEW_UCODE: u32 = TASK_MAIL_TO_DSP | 0x0001;
/// CPU requests reset back to ROM ucode (`0xCDD1_0002`).
pub const MAIL_RESET: u32 = TASK_MAIL_TO_DSP | 0x0002;
/// CPU tells ucode to continue its main loop (`0xCDD1_0003`).
pub const MAIL_CONTINUE: u32 = TASK_MAIL_TO_DSP | 0x0003;

/// Active GameCube HLE microcode selector.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum UCodeKind {
    /// Boot ROM ucode (`0x8071_FEED` handshake and IRAM boot).
    #[default]
    Rom,
    /// `DSPInit` audio initialization ucode (`0x8054_4348`).
    Init,
    /// Memory card unlock ucode (`0x65d6cc6f`).
    Card,
    /// GBA JoyBoot crypto ucode (`0xdd7e72d5`).
    Gba,
    /// GameCube AX audio ucode (`0x3ad3b7ac`, `0x3daf59b9`, `0x4e8a8b21`, etc.).
    Ax,
    /// GameCube Zelda / JAudio ucode (`0x2fcdf1ec` Double Dash, `0x86840740` TWW, etc.).
    Zelda,
}

state_enum!(UCodeKind { Rom, Init, Card, Gba, Ax, Zelda });

/// Maps a GameCube `HashEctor` microcode CRC to its [`UCodeKind`].
#[must_use]
pub fn classify_gc_ucode(crc: u32) -> UCodeKind {
    match crc {
        UCODE_ROM => UCodeKind::Rom,
        UCODE_INIT_AUDIO_SYSTEM => UCodeKind::Init,
        0x65d6_cc6f => UCodeKind::Card,
        0xdd7e_72d5 => UCodeKind::Gba,
        0x8684_0740 // Zelda Wind Waker
        | 0x6ca3_3a6d // Zelda Twilight Princess GC / DK Jungle Beat GC
        | 0x6ba3_b3ea // GC IPL PAL
        | 0x24b2_2038 // GC IPL NTSC
        | 0x2fcd_f1ec // Mario Kart: Double Dash!! / Zelda FSA / Pikmin 2 GC / Zelda CE
        | 0xdf05_9f68 // Pikmin 1 GC NTSC Demo
        | 0x4be6_a5cb // Pikmin 1 GC NTSC / Animal Crossing
        | 0x267f_d05a // Pikmin 1 GC PAL
        | 0x42f6_4ac4 // Luigi's Mansion
        | 0x56d3_6052 // Super Mario Sunshine
        => UCodeKind::Zelda,
        // All known GameCube AX CRCs.
        0x3ad3_b7ac
        | 0x3daf_59b9
        | 0x4e8a_8b21
        | 0x07f8_8145
        | 0xe213_6399
        | 0x3389_a79e => UCodeKind::Ax,
        // Fallback for unrecognized GameCube ucodes.
        _ => UCodeKind::Ax,
    }
}

/// DSP-to-CPU HLE mail queue matching Dolphin's `CMailHandler`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MailHandler {
    /// Queued `(mail_word, raise_irq_on_pop)` pairs.
    pub pending_mails: VecDeque<(u32, bool)>,
    /// Last mail presented to the CPU (MSB cleared once low word is read).
    pub last_mail: u32,
    /// When halted, pending mails stay queued and `last_mail` is returned.
    pub halted: bool,
    /// Pending `INT_DSP` request (`Some(delay_gekko_cycles)`), consumed by `Dsp`.
    pub pending_irq_delay: Option<u64>,
}

state_struct!(MailHandler { pending_mails, last_mail, halted, pending_irq_delay });

impl MailHandler {
    /// Creates an empty mail handler.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Resets the mail handler to power-on state.
    pub fn reset(&mut self) {
        self.pending_mails.clear();
        self.last_mail = 0;
        self.halted = false;
        self.pending_irq_delay = None;
    }

    /// Enqueues a 32-bit mail from DSP HLE to the CPU.
    pub fn push_mail(&mut self, mail: u32, interrupt: bool, delay_cycles: u64) {
        if interrupt {
            if self.pending_mails.is_empty() {
                self.request_irq(delay_cycles);
            } else if let Some(front) = self.pending_mails.front_mut() {
                front.1 = true;
            }
        }
        self.pending_mails.push_back((mail, false));
    }

    /// Requests `INT_DSP` after `delay_cycles` Gekko cycles.
    pub fn request_irq(&mut self, delay_cycles: u64) {
        self.pending_irq_delay = Some(match self.pending_irq_delay {
            Some(prev) => prev.min(delay_cycles),
            None => delay_cycles,
        });
    }

    /// Consumes any pending `INT_DSP` request delay.
    pub fn take_irq_delay(&mut self) -> Option<u64> {
        self.pending_irq_delay.take()
    }

    /// Updates halted status.
    pub fn set_halted(&mut self, halted: bool) {
        self.halted = halted;
    }

    /// Clears pending mails (preserves `last_mail` per Dolphin's `ClearPending`).
    pub fn clear_pending(&mut self) {
        self.pending_mails.clear();
    }

    /// Returns true if there are unread mails queued for the CPU.
    #[must_use]
    pub fn has_pending(&self) -> bool {
        !self.pending_mails.is_empty()
    }

    /// Reads the high 16 bits of the DSP-to-CPU mailbox.
    pub fn read_high(&mut self) -> u16 {
        if !self.halted
            && let Some(&(mail, _)) = self.pending_mails.front()
        {
            self.last_mail = mail;
        }
        (self.last_mail >> 16) as u16
    }

    /// Reads the low 16 bits of the DSP-to-CPU mailbox, popping the front mail
    /// and clearing bit 31 on `last_mail`.
    pub fn read_low(&mut self) -> u16 {
        if !self.halted
            && let Some((mail, gen_irq)) = self.pending_mails.pop_front()
        {
            self.last_mail = mail;
            if gen_irq {
                self.request_irq(0);
            }
        }
        self.last_mail &= !0x8000_0000;
        (self.last_mail & 0xffff) as u16
    }
}

/// Parameters collected across the 10-mail `PrepareBootUCode` handoff.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NextUCodeInfo {
    /// Destination MRAM address for DRAM download.
    pub mram_dest_addr: u32,
    /// DRAM download byte size.
    pub mram_size: u16,
    /// Source DRAM address.
    pub mram_dram_addr: u16,
    /// Source MRAM address for new IRAM image.
    pub iram_mram_addr: u32,
    /// IRAM image byte length.
    pub iram_size: u16,
    /// Destination IRAM word address.
    pub iram_dest: u16,
    /// Initial PC in IRAM.
    pub iram_startpc: u16,
    /// Source MRAM address for DRAM upload.
    pub dram_mram_addr: u32,
    /// DRAM upload byte size.
    pub dram_size: u16,
    /// Destination DRAM word address.
    pub dram_dest: u16,
}

state_struct!(NextUCodeInfo {
    mram_dest_addr,
    mram_size,
    mram_dram_addr,
    iram_mram_addr,
    iram_size,
    iram_dest,
    iram_startpc,
    dram_mram_addr,
    dram_size,
    dram_dest,
});

/// Shared state for 10-mail dynamic ucode switching (`PrepareBootUCode`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BootUploadState {
    /// True while receiving the 10 `PrepareBootUCode` parameters.
    pub in_progress: bool,
    /// Number of parameter mails received so far (`0..=9`).
    pub steps: u8,
    /// Accumulated ucode upload parameters.
    pub info: NextUCodeInfo,
}

state_struct!(BootUploadState { in_progress, steps, info });

/// Action requested by an HLE ucode back to the [`DspHle`] dispatcher.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HleAction {
    /// No ucode transition.
    None,
    /// Replace the active ucode cleanly (e.g., `ROM -> AX`, `CARD -> ROM`).
    SetUCode(u32),
    /// Begin 10-mail `PrepareBootUCode` sequence.
    StartBootUpload,
}

/// High-level GameCube DSP emulator hosting `ROM`, `INIT`, `CARD`, `GBA`, `AX`,
/// and `Zelda` ucodes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DspHle {
    /// DSP-to-CPU mail handler queue.
    pub mail_handler: MailHandler,
    /// Shared DSP control register bits (`0x0C07`).
    pub control_reg: u16,
    /// Last CPU-to-DSP 32-bit mail word.
    pub cpu_mailbox: u32,
    /// Currently active microcode kind.
    pub active_ucode: UCodeKind,
    /// CRC of the currently active microcode.
    pub active_crc: u32,
    /// Saved persistent ucode `(kind, crc)` across temporary `SwapUCode` switches.
    pub saved_ucode_crc: u32,
    /// Whether `saved_ucode_crc` is populated.
    pub has_saved_ucode: bool,
    /// Shared 10-mail ucode switch upload state.
    pub upload: BootUploadState,
    /// True if the saved persistent ucode must send `DSP_RESUME` when restored.
    pub saved_needs_resume: bool,
    /// Boot ROM ucode state.
    pub rom: RomUCode,
    /// Memory card ucode state.
    pub card: CardUCode,
    /// GBA crypto ucode state.
    pub gba: GbaUCode,
    /// GameCube AX audio ucode state.
    pub ax: Box<AxUCode>,
    /// GameCube Zelda audio ucode state (used by *Mario Kart: Double Dash!!*).
    pub zelda: Box<ZeldaUCode>,
}

impl Default for DspHle {
    fn default() -> Self {
        Self::new()
    }
}

impl Stateful for DspHle {
    fn state(&mut self, io: &mut StateIo) {
        self.mail_handler.state(io);
        self.control_reg.state(io);
        self.cpu_mailbox.state(io);
        self.active_ucode.state(io);
        self.active_crc.state(io);
        self.saved_ucode_crc.state(io);
        self.has_saved_ucode.state(io);
        self.upload.state(io);
        self.saved_needs_resume.state(io);
        self.rom.state(io);
        self.card.state(io);
        self.gba.state(io);
        self.ax.state(io);
        self.zelda.state(io);
    }
}

impl DspHle {
    /// Creates a new GameCube DSP HLE instance initialized to the `ROM` ucode.
    #[must_use]
    pub fn new() -> Self {
        let mut hle = Self {
            mail_handler: MailHandler::new(),
            control_reg: CR_HALT | CR_INIT,
            cpu_mailbox: 0,
            active_ucode: UCodeKind::Rom,
            active_crc: UCODE_ROM,
            saved_ucode_crc: UCODE_NULL,
            has_saved_ucode: false,
            upload: BootUploadState::default(),
            saved_needs_resume: false,
            rom: RomUCode::default(),
            card: CardUCode::default(),
            gba: GbaUCode::default(),
            ax: Box::new(AxUCode::new(0)),
            zelda: Box::new(ZeldaUCode::new(0x2fcd_f1ec)),
        };
        hle.reset();
        hle
    }

    /// Resets DSP HLE to power-on state (`ROM` ucode, halted, `CR_INIT` set).
    pub fn reset(&mut self) {
        self.mail_handler.reset();
        self.control_reg = CR_HALT | CR_INIT;
        self.cpu_mailbox = 0;
        self.saved_ucode_crc = UCODE_NULL;
        self.has_saved_ucode = false;
        self.upload = BootUploadState::default();
        self.saved_needs_resume = false;
        self.set_ucode(UCODE_ROM);
        self.mail_handler.set_halted(true);
    }

    /// Switches to the ucode identified by `crc` and initializes it.
    pub fn set_ucode(&mut self, crc: u32) {
        self.mail_handler.clear_pending();
        self.upload = BootUploadState::default();
        let kind = classify_gc_ucode(crc);
        self.active_ucode = kind;
        self.active_crc = crc;
        match kind {
            UCodeKind::Rom => {
                self.rom.reset();
                self.rom.initialize(&mut self.mail_handler);
            }
            UCodeKind::Init => {
                self.mail_handler.push_mail(0x8054_4348, false, 0);
            }
            UCodeKind::Card => {
                self.card.reset();
                self.card.initialize(&mut self.mail_handler);
            }
            UCodeKind::Gba => {
                self.gba.reset();
                self.gba.initialize(&mut self.mail_handler);
            }
            UCodeKind::Ax => {
                self.ax.reset(crc);
                self.ax.initialize(&mut self.mail_handler);
            }
            UCodeKind::Zelda => {
                self.zelda.reset(crc);
                self.zelda.initialize(&mut self.mail_handler);
            }
        }
    }

    /// Swaps ucode via `PrepareBootUCode`, restoring the persistent audio ucode
    /// if `crc` matches the previously saved one.
    pub fn swap_ucode(&mut self, crc: u32) {
        self.mail_handler.clear_pending();
        self.upload = BootUploadState::default();

        if self.has_saved_ucode && self.saved_ucode_crc == crc {
            let kind = classify_gc_ucode(crc);
            self.active_ucode = kind;
            self.active_crc = crc;
            self.has_saved_ucode = false;
            self.saved_ucode_crc = UCODE_NULL;
            if self.saved_needs_resume {
                self.saved_needs_resume = false;
                self.mail_handler.push_mail(DSP_RESUME, true, 0);
            }
        } else {
            if !self.has_saved_ucode {
                self.has_saved_ucode = true;
                self.saved_ucode_crc = self.active_crc;
                self.saved_needs_resume = true;
            }
            self.set_ucode(crc);
        }
    }

    /// Reads the CPU->DSP or DSP->CPU mailbox high 16 bits.
    pub fn read_mailbox_high(&mut self, cpu_mailbox: bool) -> u16 {
        if cpu_mailbox { (self.cpu_mailbox >> 16) as u16 } else { self.mail_handler.read_high() }
    }

    /// Reads the CPU->DSP or DSP->CPU mailbox low 16 bits.
    pub fn read_mailbox_low(&mut self, cpu_mailbox: bool) -> u16 {
        if cpu_mailbox { (self.cpu_mailbox & 0xffff) as u16 } else { self.mail_handler.read_low() }
    }

    /// Writes the CPU->DSP mailbox high 16 bits.
    pub fn write_mailbox_high(&mut self, value: u16) {
        self.cpu_mailbox = (self.cpu_mailbox & 0x0000_ffff) | (u32::from(value) << 16);
    }

    /// Writes the CPU->DSP mailbox low 16 bits and dispatches the 32-bit mail to
    /// the active HLE microcode.
    pub fn write_mailbox_low(&mut self, value: u16, dma: &mut dyn DmaMemory) {
        self.cpu_mailbox = (self.cpu_mailbox & 0xffff_0000) | u32::from(value);
        let mail = self.cpu_mailbox;
        self.handle_mail(mail, dma);
        // Mail processed: clear MSB so CPU sees mailbox empty.
        self.cpu_mailbox &= 0x7fff_ffff;
    }

    /// Handles a write to DSP-owned bits (`0x0C07`) of `DSP_CONTROL`.
    /// Returns true if `CR_INIT_CODE` was freshly asserted.
    pub fn write_control_register(&mut self, mut value: u16) -> bool {
        value &= crate::DSP_CONTROL_MASK;
        let mut started_init = false;
        let old_halt = (self.control_reg & CR_HALT) != 0;
        let new_halt = (value & CR_HALT) != 0;
        if old_halt != new_halt {
            self.mail_handler.set_halted(new_halt);
        }

        if (value & CR_RESET) != 0 {
            self.set_ucode(UCODE_ROM);
            value &= !CR_RESET;
        }

        if (self.control_reg & CR_INIT) != 0 && (value & CR_INIT) == 0 {
            self.set_ucode(UCODE_INIT_AUDIO_SYSTEM);
            value &= !CR_INIT;
            value |= CR_INIT_CODE;
            started_init = true;
        }

        self.control_reg = value;
        started_init
    }

    /// Reads the DSP-owned control register bits.
    #[must_use]
    pub const fn read_control_register(&self) -> u16 {
        self.control_reg
    }

    /// Clears `CR_INIT_CODE` once the init timer expires.
    pub fn clear_init_code(&mut self) {
        self.control_reg &= !CR_INIT_CODE;
    }

    /// Periodic update tick for active ucode (`CARD`/`GBA` pending mail interrupts
    /// and `Zelda`/`AX` deferred `DSP_RESUME` delivery).
    pub fn update(&mut self) {
        match self.active_ucode {
            UCodeKind::Card | UCodeKind::Gba => {
                if self.mail_handler.has_pending() {
                    self.mail_handler.request_irq(0);
                }
            }
            UCodeKind::Zelda | UCodeKind::Ax => {
                if self.saved_needs_resume && !self.has_saved_ucode {
                    self.saved_needs_resume = false;
                    self.mail_handler.push_mail(DSP_RESUME, true, 0);
                }
            }
            UCodeKind::Rom | UCodeKind::Init => {}
        }
    }

    /// Consumes any pending `INT_DSP` request delay from the mail handler.
    pub fn take_irq_delay(&mut self) -> Option<u64> {
        self.mail_handler.take_irq_delay()
    }

    fn handle_mail(&mut self, mail: u32, dma: &mut dyn DmaMemory) {
        if self.upload.in_progress {
            self.prepare_boot_ucode(mail, dma);
            return;
        }

        let action = match self.active_ucode {
            UCodeKind::Rom => self.rom.handle_mail(mail, &mut self.mail_handler, dma),
            UCodeKind::Init => HleAction::None,
            UCodeKind::Card => self.card.handle_mail(mail, &mut self.mail_handler),
            UCodeKind::Gba => self.gba.handle_mail(mail, &mut self.mail_handler, dma),
            UCodeKind::Ax => self.ax.handle_mail(mail, &mut self.mail_handler, dma),
            UCodeKind::Zelda => self.zelda.handle_mail(mail, &mut self.mail_handler, dma),
        };

        match action {
            HleAction::None => {}
            HleAction::SetUCode(crc) => self.set_ucode(crc),
            HleAction::StartBootUpload => {
                self.upload =
                    BootUploadState { in_progress: true, steps: 0, info: NextUCodeInfo::default() };
            }
        }
    }

    fn prepare_boot_ucode(&mut self, mail: u32, dma: &dyn DmaMemory) {
        match self.upload.steps {
            0 => self.upload.info.mram_dest_addr = mail,
            1 => self.upload.info.mram_size = (mail & 0xffff) as u16,
            2 => self.upload.info.mram_dram_addr = (mail & 0xffff) as u16,
            3 => self.upload.info.iram_mram_addr = mail,
            4 => self.upload.info.iram_size = (mail & 0xffff) as u16,
            5 => self.upload.info.iram_dest = (mail & 0xffff) as u16,
            6 => self.upload.info.iram_startpc = (mail & 0xffff) as u16,
            7 => self.upload.info.dram_mram_addr = mail,
            8 => self.upload.info.dram_size = (mail & 0xffff) as u16,
            9 => self.upload.info.dram_dest = (mail & 0xffff) as u16,
            _ => {}
        }
        self.upload.steps += 1;

        if self.upload.steps == 10 {
            let addr = mem1_phys(self.upload.info.iram_mram_addr);
            let len = usize::from(self.upload.info.iram_size);
            let crc = hash_mem1_ucode(dma, addr, len);
            self.upload.steps = 0;
            self.upload.in_progress = false;
            self.swap_ucode(crc);
        }
    }
}

/// Computes Dolphin's `HashEctor` over a MEM1 microcode image without heap
/// allocation (stack-chunked).
pub(crate) fn hash_mem1_ucode(dma: &dyn DmaMemory, phys_addr: u32, len: usize) -> u32 {
    let mut crc: u32 = 0;
    let mut buf = [0u8; 256];
    let mut offset = 0usize;
    while offset < len {
        let chunk = (len - offset).min(buf.len());
        dma.read_mem1(phys_addr.wrapping_add(offset as u32), &mut buf[..chunk]);
        // Continue HashEctor across chunks identically to a single contiguous pass.
        if offset == 0 && chunk == len {
            return hash_ector(&buf[..chunk]);
        }
        for &b in &buf[..chunk] {
            crc ^= u32::from(b);
            crc = crc.rotate_left(3);
        }
        offset += chunk;
    }
    crc
}

/// Reads a big-endian `u32` from MEM1 at `addr` (masked to physical MEM1).
#[inline]
pub(crate) fn read_mem1_be_u32(dma: &dyn DmaMemory, addr: u32) -> u32 {
    let mut b = [0u8; 4];
    dma.read_mem1(mem1_phys(addr), &mut b);
    u32::from_be_bytes(b)
}

/// Writes a big-endian `u32` to MEM1 at `addr` (masked to physical MEM1).
#[inline]
pub(crate) fn write_mem1_be_u32(dma: &mut dyn DmaMemory, addr: u32, val: u32) {
    dma.write_mem1(mem1_phys(addr), &val.to_be_bytes());
}

/// Reads big-endian `u16` words from MEM1 into `dst` (zero heap allocation).
pub(crate) fn read_mem1_be_u16s(dma: &dyn DmaMemory, addr: u32, dst: &mut [u16]) {
    let base = mem1_phys(addr);
    let mut buf = [0u8; 128];
    let mut done = 0usize;
    while done < dst.len() {
        let count = (dst.len() - done).min(64);
        let bytes = count * 2;
        dma.read_mem1(base.wrapping_add((done * 2) as u32), &mut buf[..bytes]);
        for i in 0..count {
            dst[done + i] = u16::from_be_bytes([buf[i * 2], buf[i * 2 + 1]]);
        }
        done += count;
    }
}

/// Writes `u16` words as big-endian bytes to MEM1 (zero heap allocation).
pub(crate) fn write_mem1_be_u16s(dma: &mut dyn DmaMemory, addr: u32, src: &[u16]) {
    let base = mem1_phys(addr);
    let mut buf = [0u8; 128];
    let mut done = 0usize;
    while done < src.len() {
        let count = (src.len() - done).min(64);
        let bytes = count * 2;
        for i in 0..count {
            let [hi, lo] = src[done + i].to_be_bytes();
            buf[i * 2] = hi;
            buf[i * 2 + 1] = lo;
        }
        dma.write_mem1(base.wrapping_add((done * 2) as u32), &buf[..bytes]);
        done += count;
    }
}

/// Reads big-endian `i16` samples from MEM1 into `dst` (zero heap allocation).
pub(crate) fn read_mem1_be_i16s(dma: &dyn DmaMemory, addr: u32, dst: &mut [i16]) {
    let base = mem1_phys(addr);
    let mut buf = [0u8; 128];
    let mut done = 0usize;
    while done < dst.len() {
        let count = (dst.len() - done).min(64);
        let bytes = count * 2;
        dma.read_mem1(base.wrapping_add((done * 2) as u32), &mut buf[..bytes]);
        for i in 0..count {
            dst[done + i] = i16::from_be_bytes([buf[i * 2], buf[i * 2 + 1]]);
        }
        done += count;
    }
}

/// Writes `i16` samples as big-endian bytes to MEM1 (zero heap allocation).
pub(crate) fn write_mem1_be_i16s(dma: &mut dyn DmaMemory, addr: u32, src: &[i16]) {
    let base = mem1_phys(addr);
    let mut buf = [0u8; 128];
    let mut done = 0usize;
    while done < src.len() {
        let count = (src.len() - done).min(64);
        let bytes = count * 2;
        for i in 0..count {
            let [hi, lo] = src[done + i].to_be_bytes();
            buf[i * 2] = hi;
            buf[i * 2 + 1] = lo;
        }
        dma.write_mem1(base.wrapping_add((done * 2) as u32), &buf[..bytes]);
        done += count;
    }
}

/// Writes `i32` samples as big-endian bytes to MEM1 (zero heap allocation).
pub(crate) fn write_mem1_be_i32s(dma: &mut dyn DmaMemory, addr: u32, src: &[i32]) {
    let base = mem1_phys(addr);
    let mut buf = [0u8; 128];
    let mut done = 0usize;
    while done < src.len() {
        let count = (src.len() - done).min(32);
        let bytes = count * 4;
        for i in 0..count {
            let b = src[done + i].to_be_bytes();
            buf[i * 4..i * 4 + 4].copy_from_slice(&b);
        }
        dma.write_mem1(base.wrapping_add((done * 4) as u32), &buf[..bytes]);
        done += count;
    }
}

/// Reads big-endian `i32` samples from MEM1 into `dst` (zero heap allocation).
pub(crate) fn read_mem1_be_i32s(dma: &dyn DmaMemory, addr: u32, dst: &mut [i32]) {
    let base = mem1_phys(addr);
    let mut buf = [0u8; 128];
    let mut done = 0usize;
    while done < dst.len() {
        let count = (dst.len() - done).min(32);
        let bytes = count * 4;
        dma.read_mem1(base.wrapping_add((done * 4) as u32), &mut buf[..bytes]);
        for i in 0..count {
            dst[done + i] =
                i32::from_be_bytes([buf[i * 4], buf[i * 4 + 1], buf[i * 4 + 2], buf[i * 4 + 3]]);
        }
        done += count;
    }
}
