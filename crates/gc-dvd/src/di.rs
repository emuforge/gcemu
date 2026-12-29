//! GameCube Drive Interface (DI, `0x0C00_6000` / `0xCC00_6000`) register and
//! DMA state machine.
//!
//! Ported from Dolphin `Core/HW/DVD/DVDInterface.{h,cpp}` (GameCube only,
//! excluding Wii IOS/DVD-R commands and Triforce AMMediaboard).

use forge_state::{StateIo, Stateful, state_enum};
use gc_types::{Cycle, DiscDrive, DiscSpeed, DmaMemory, GEKKO_HZ, NEVER, Timed};

use crate::metadata::GC_DISC_SIZE;
use crate::timing;

/// DI register offsets relative to `0x0C00_6000`.
pub mod reg {
    /// DI Status Register (`DI_SR`).
    pub const SR: u32 = 0x00;
    /// DI Cover Register (`DI_CVR`).
    pub const CVR: u32 = 0x04;
    /// DI Command Buffer 0 (`DI_CMDBUF0`).
    pub const CMDBUF0: u32 = 0x08;
    /// DI Command Buffer 1 (`DI_CMDBUF1`).
    pub const CMDBUF1: u32 = 0x0C;
    /// DI Command Buffer 2 (`DI_CMDBUF2`).
    pub const CMDBUF2: u32 = 0x10;
    /// DI DMA Memory Address Register (`DI_MAR`).
    pub const MAR: u32 = 0x14;
    /// DI DMA Transfer Length Register (`DI_LENGTH`).
    pub const LENGTH: u32 = 0x18;
    /// DI Control Register (`DI_CR`).
    pub const CR: u32 = 0x1C;
    /// DI Immediate Data Buffer (`DI_IMMBUF`).
    pub const IMMBUF: u32 = 0x20;
    /// DI Configuration Register (`DI_CFG`, read-only).
    pub const CFG: u32 = 0x24;
}

/// Bitmasks inside `DI_SR` (`0x00`).
pub mod sr_bits {
    /// Stop active transfer (`bit 0`).
    pub const BREAK: u32 = 1 << 0;
    /// Device Error Interrupt Mask (`bit 1`).
    pub const DEINTMASK: u32 = 1 << 1;
    /// Device Error Interrupt Status (`bit 2`, write 1 to clear).
    pub const DEINT: u32 = 1 << 2;
    /// Transfer Complete Interrupt Mask (`bit 3`).
    pub const TCINTMASK: u32 = 1 << 3;
    /// Transfer Complete Interrupt Status (`bit 4`, write 1 to clear).
    pub const TCINT: u32 = 1 << 4;
    /// Break Complete Interrupt Mask (`bit 5`).
    pub const BRKINTMASK: u32 = 1 << 5;
    /// Break Complete Interrupt Status (`bit 6`, write 1 to clear).
    pub const BRKINT: u32 = 1 << 6;
}

/// Bitmasks inside `DI_CVR` (`0x04`).
pub mod cvr_bits {
    /// Cover state: `0` = closed, `1` = open (`bit 0`, read-only).
    pub const CVR: u32 = 1 << 0;
    /// Cover Interrupt Mask (`bit 1`).
    pub const CVRINTMASK: u32 = 1 << 1;
    /// Cover Interrupt Status (`bit 2`, write 1 to clear).
    pub const CVRINT: u32 = 1 << 2;
}

/// Bitmasks inside `DI_CR` (`0x1C`).
pub mod cr_bits {
    /// Transfer Start (`bit 0`: write 1 to start, clears to 0 on completion).
    pub const TSTART: u32 = 1 << 0;
    /// DMA Mode (`bit 1`: 1 = DMA, 0 = Immediate).
    pub const DMA: u32 = 1 << 1;
    /// Read/Write direction (`bit 2`: 0 = Read from DVD, 1 = Write to DVD).
    pub const RW: u32 = 1 << 2;
}

/// Minimum DI command latency in `Console` timing mode (300 us).
const MINIMUM_COMMAND_LATENCY_CYCLES: Cycle = (GEKKO_HZ / 1_000_000) * 300;
/// Read command startup latency in `Console` timing mode (600 us).
const READ_COMMAND_LATENCY_CYCLES: Cycle = (GEKKO_HZ / 1_000_000) * 600;
/// Minimum completion latency in `Fast` timing mode (`300 us`, matching
/// `MINIMUM_COMMAND_LATENCY_CYCLES` so async DVD readers such as GameCube DSP
/// ADPCM audio streamers do not drop streams from sub-100 us `TCINT` delivery).
const FAST_COMMAND_LATENCY_CYCLES: Cycle = MINIMUM_COMMAND_LATENCY_CYCLES;
/// Drive internal read-ahead streaming buffer size (1 MiB).
const STREAMING_BUFFER_SIZE: u64 = 1024 * 1024;
/// Single DVD ECC block size (16 * 2048 = 32 KiB).
const DVD_ECC_BLOCK_SIZE: u64 = 0x8000;
/// Retained window before the end of the most recently read ECC block
/// (most recently accessed block + immediately preceding block = 64 KiB,
/// matching Dolphin `DVDInterface.cpp` `BUFFER_BACKWARD_SEEK_LIMIT`).
const BUFFER_BACKWARD_SEEK_LIMIT: u64 = DVD_ECC_BLOCK_SIZE * 2;
/// Buffered drive-to-MEM1 DMA transfer rate (32 MiB/s).
const BUFFER_TRANSFER_RATE: u64 = 32 * 1024 * 1024;
/// GameCube `DI_MAR` write mask (clears top 6 bits and bottom 5 alignment bits).
const GC_DIMAR_MASK: u32 = !0xFC00_001F;
/// GameCube `DI_LENGTH` write mask (32-byte aligned).
const GC_DILENGTH_MASK: u32 = !0x0000_001F;

/// Size in bytes of one GameCube DVD DTK ADPCM block.
pub const DTK_BLOCK_SIZE: usize = 32;
/// Stereo PCM sample frames decoded per 32-byte DTK ADPCM block.
pub const DTK_SAMPLES_PER_BLOCK: u64 = 28;
/// Exact 486 MHz Gekko cycles per DTK ADPCM block at 48 kHz (`486_000_000 * 28 / 48_000`).
pub const DTK_BLOCK_CYCLES_48KHZ: Cycle = (GEKKO_HZ / 48_000) * DTK_SAMPLES_PER_BLOCK;
/// Exact 486 MHz Gekko cycles per DTK ADPCM block at 32 kHz (`486_000_000 * 28 / 32_000`).
pub const DTK_BLOCK_CYCLES_32KHZ: Cycle = (GEKKO_HZ / 32_000) * DTK_SAMPLES_PER_BLOCK;

/// Side effects produced when catching up [`DvdInterface`] with DMA and disc access.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DiCatchUpResult {
    /// Exact `(mem1_phys_addr, byte_len)` range written to MEM1 on async DMA completion.
    pub completed_dma: Option<(u32, u32)>,
    /// Raw 32-byte DTK ADPCM blocks ready to feed to `Dsp::push_dtk_adpcm_block`.
    pub dtk_blocks: Vec<[u8; DTK_BLOCK_SIZE]>,
    /// True if a DTK track started or looped, signaling ADPCM filter reset.
    pub dtk_filter_reset: bool,
}

/// GameCube Drive Interface command opcodes (`DI_CMDBUF0 >> 24`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum DiCommand {
    /// Drive hardware inquiry (`0x12`).
    Inquiry = 0x12,
    /// Read data or Disc ID (`0xA8`).
    Read = 0xA8,
    /// Alternate low-level read (`0xA9`).
    ReadAlt = 0xA9,
    /// Seek read head (`0xAB`).
    Seek = 0xAB,
    /// Request last drive state and error code (`0xE0`).
    RequestError = 0xE0,
    /// Start/stop DTK ADPCM audio streaming (`0xE1`).
    AudioStream = 0xE1,
    /// Query DTK streaming status/offset/length (`0xE2`).
    RequestAudioStatus = 0xE2,
    /// Stop spindle motor and optionally request eject (`0xE3`).
    StopMotor = 0xE3,
    /// Enable/disable DTK streaming buffer (`0xE4`).
    AudioBufferConfig = 0xE4,
    /// Drive debug unlock handshake (`0xFF`).
    DebugUnlock = 0xFF,
}

impl DiCommand {
    /// Decodes the opcode byte from `DI_CMDBUF0 >> 24`.
    #[must_use]
    pub const fn from_u8(op: u8) -> Option<Self> {
        match op {
            0x12 => Some(Self::Inquiry),
            0xA8 => Some(Self::Read),
            0xA9 => Some(Self::ReadAlt),
            0xAB => Some(Self::Seek),
            0xE0 => Some(Self::RequestError),
            0xE1 => Some(Self::AudioStream),
            0xE2 => Some(Self::RequestAudioStatus),
            0xE3 => Some(Self::StopMotor),
            0xE4 => Some(Self::AudioBufferConfig),
            0xFF => Some(Self::DebugUnlock),
            _ => None,
        }
    }
}

/// DI interrupt source raised on completion or lid change.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DiInterrupt {
    /// Device Error Interrupt (`DEINT`).
    DeInt,
    /// Transfer Complete Interrupt (`TCINT`).
    #[default]
    TcInt,
    /// Break Complete Interrupt (`BRKINT`).
    BrkInt,
    /// Cover Open/Close Interrupt (`CVRINT`).
    CvrInt,
}

/// Internal GameCube optical drive state reported by `RequestError` (`0xE0`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum DriveState {
    /// Ready for normal reads (`0`).
    #[default]
    Ready = 0,
    /// Disc ID has been read, no normal reads yet (DTK config permitted; reported as `0`).
    ReadyNoReadsMade = 1,
    /// Lid/cover is open (`2`, reported as `1`).
    CoverOpened = 2,
    /// Disc changed; motor stopped (`3`, reported as `2`).
    DiscChangeDetected = 3,
    /// No disc inside drive (`4`, reported as `3`).
    NoMediumPresent = 4,
    /// Spindle motor stopped (`5`, reported as `4`).
    MotorStopped = 5,
    /// Disc inserted but Disc ID not yet read (`6`, reported as `5`).
    DiscIdNotRead = 6,
}

impl DriveState {
    const fn status_byte(self) -> u32 {
        match self {
            Self::Ready => 0,
            _ => (self as u32) - 1,
        }
    }
}

/// 24-bit drive error codes returned in the lower 3 bytes of `RequestError`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u32)]
pub enum DriveError {
    /// No error (`0x00000`).
    #[default]
    None = 0x00000,
    /// Motor stopped (`0x20400`).
    MotorStopped = 0x20400,
    /// Disc ID has not been read (`0x20401`).
    NoDiscId = 0x20401,
    /// Medium not present / cover open (`0x23A00`).
    MediumNotPresent = 0x23A00,
    /// Unrecovered read error (`0x31100`).
    ReadError = 0x31100,
    /// Invalid command opcode (`0x52000`).
    InvalidCommand = 0x52000,
    /// Audio buffer not configured (`0x52001`).
    NoAudioBuf = 0x52001,
    /// Logical block address out of bounds (`0x52100`).
    BlockOob = 0x52100,
    /// Invalid audio subcommand (`0x52401`).
    InvalidAudioCommand = 0x52401,
    /// DTK config issued outside permitted period (`0x52402`).
    InvalidPeriod = 0x52402,
    /// Medium changed (`0x62800`).
    MediumChanged = 0x62800,
}

state_enum!(DiInterrupt { DeInt, TcInt, BrkInt, CvrInt });
state_enum!(DriveState {
    Ready,
    ReadyNoReadsMade,
    CoverOpened,
    DiscChangeDetected,
    NoMediumPresent,
    MotorStopped,
    DiscIdNotRead,
});
state_enum!(DriveError {
    None,
    MotorStopped,
    NoDiscId,
    MediumNotPresent,
    ReadError,
    InvalidCommand,
    NoAudioBuf,
    BlockOob,
    InvalidAudioCommand,
    InvalidPeriod,
    MediumChanged,
});

/// GameCube Drive Interface (DI) hardware registers, timing, and state machine.
///
/// Savestate serialization covers all registers, pending completion timing,
/// read-ahead buffer tracking, DTK stream cursors, and drive state while
/// intentionally excluding the attached disc image bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DvdInterface {
    /// Active disc speed mode (`Console` or `Fast`).
    pub speed: DiscSpeed,
    /// Last Gekko cycle to which DI timing was caught up.
    pub at: Cycle,

    // Hardware MMIO registers
    disr: u32,
    dicvr: u32,
    cmdbuf: [u32; 3],
    dimar: u32,
    dilength: u32,
    dicr: u32,
    diimmbuf: u32,
    dicfg: u32,

    // Drive & error status
    disc_inserted: bool,
    disc_end_offset: u64,
    drive_state: DriveState,
    error_code: DriveError,

    // Pending command completion (scheduled on `Timed`)
    pending_active: bool,
    pending_complete_at: Cycle,
    pending_interrupt: DiInterrupt,
    pending_transfer_len: u32,

    // Deferred DMA staging buffer (committed to MEM1 on completion, discarded on BREAK)
    pending_dma_addr: u32,
    pending_dma_data: Vec<u8>,
    ready_dma_addr: u32,
    ready_dma_data: Vec<u8>,
    last_completed_dma: Option<(u32, u32)>,

    // 1 MiB read-ahead streaming buffer model (Console speed mode)
    read_buf_start_time: Cycle,
    read_buf_end_time: Cycle,
    read_buf_start_offset: u64,
    read_buf_end_offset: u64,

    // DTK audio stream state
    dtk_enabled: bool,
    dtk_buffer_len: u8,
    dtk_streaming: bool,
    dtk_stop_at_end: bool,
    dtk_audio_pos: u64,
    dtk_current_start: u64,
    dtk_current_len: u32,
    dtk_next_start: u64,
    dtk_next_len: u32,
    dtk_next_block_at: Cycle,
    dtk_block_cycles: Cycle,
    dtk_reset_filter_pending: bool,
    /// Mirrors `AI_CONTROL.PSTAT` (not savestate; refreshed by `CoreBus` before DI catch-up).
    dtk_ai_playing: bool,
}

impl Default for DvdInterface {
    fn default() -> Self {
        Self::new(DiscSpeed::Console)
    }
}

impl DvdInterface {
    /// Creates a new Drive Interface controller with an empty closed tray.
    #[must_use]
    pub fn new(speed: DiscSpeed) -> Self {
        Self {
            speed,
            at: 0,
            disr: 0,
            dicvr: 0,
            cmdbuf: [0; 3],
            dimar: 0,
            dilength: 0,
            dicr: 0,
            diimmbuf: 0,
            dicfg: 1,
            disc_inserted: false,
            disc_end_offset: GC_DISC_SIZE,
            drive_state: DriveState::NoMediumPresent,
            error_code: DriveError::None,
            pending_active: false,
            pending_complete_at: NEVER,
            pending_interrupt: DiInterrupt::TcInt,
            pending_transfer_len: 0,
            pending_dma_addr: 0,
            pending_dma_data: Vec::new(),
            ready_dma_addr: 0,
            ready_dma_data: Vec::new(),
            last_completed_dma: None,
            read_buf_start_time: 0,
            read_buf_end_time: 0,
            read_buf_start_offset: 0,
            read_buf_end_offset: 0,
            dtk_enabled: false,
            dtk_buffer_len: 0,
            dtk_streaming: false,
            dtk_stop_at_end: false,
            dtk_audio_pos: 0,
            dtk_current_start: 0,
            dtk_current_len: 0,
            dtk_next_start: 0,
            dtk_next_len: 0,
            dtk_next_block_at: NEVER,
            dtk_block_cycles: DTK_BLOCK_CYCLES_48KHZ,
            dtk_reset_filter_pending: false,
            dtk_ai_playing: true,
        }
    }

    /// Resets DI registers and drive state (preserving whether a disc is mounted).
    ///
    /// Matches Dolphin `DVDInterface::ResetDrive(spinup=true)`: when a disc is
    /// inserted, the drive enters [`DriveState::DiscIdNotRead`] until `ReadDiscID`
    /// (`0xA8` subcommand `0x40`) completes.
    pub fn reset(&mut self) {
        self.at = 0;
        self.disr = 0;
        self.dicvr = if self.disc_inserted { 0 } else { cvr_bits::CVR };
        self.cmdbuf = [0; 3];
        self.dimar = 0;
        self.dilength = 0;
        self.dicr = 0;
        self.diimmbuf = 0;
        self.dicfg = 1;
        self.drive_state = if self.disc_inserted {
            DriveState::DiscIdNotRead
        } else {
            DriveState::NoMediumPresent
        };
        self.error_code = DriveError::None;
        self.pending_active = false;
        self.pending_complete_at = NEVER;
        self.pending_interrupt = DiInterrupt::TcInt;
        self.pending_transfer_len = 0;
        self.pending_dma_addr = 0;
        self.pending_dma_data.clear();
        self.ready_dma_addr = 0;
        self.ready_dma_data.clear();
        self.last_completed_dma = None;
        self.read_buf_start_time = 0;
        self.read_buf_end_time = 0;
        self.read_buf_start_offset = 0;
        self.read_buf_end_offset = 0;
        self.dtk_enabled = false;
        self.dtk_buffer_len = 0;
        self.dtk_streaming = false;
        self.dtk_stop_at_end = false;
        self.dtk_audio_pos = 0;
        self.dtk_current_start = 0;
        self.dtk_current_len = 0;
        self.dtk_next_start = 0;
        self.dtk_next_len = 0;
        self.dtk_next_block_at = NEVER;
        self.dtk_reset_filter_pending = false;
    }

    /// Resets the internal optical drive controller (`PI_RESET_CODE` bit 2 = 0)
    /// while preserving all DI MMIO registers (`DISR`, `DICVR`, interrupt masks,
    /// `DICFG`, etc.) and the current `at` cycle clock, matching Dolphin
    /// `DVDInterface::ResetDrive(spinup)`.
    pub fn reset_drive(&mut self, spinup: bool) {
        self.dtk_streaming = false;
        self.dtk_stop_at_end = false;
        self.dtk_audio_pos = 0;
        self.dtk_current_start = 0;
        self.dtk_current_len = 0;
        self.dtk_next_start = 0;
        self.dtk_next_len = 0;
        self.dtk_enabled = false;
        self.dtk_buffer_len = 0;
        self.dtk_next_block_at = NEVER;
        self.dtk_reset_filter_pending = false;

        self.drive_state = if !self.disc_inserted {
            DriveState::CoverOpened
        } else if !spinup {
            DriveState::DiscChangeDetected
        } else {
            DriveState::DiscIdNotRead
        };
        self.error_code = DriveError::None;

        // Cancel any in-flight transfer and clear the streaming read buffer.
        self.pending_active = false;
        self.pending_complete_at = NEVER;
        self.pending_transfer_len = 0;
        self.pending_dma_addr = 0;
        self.pending_dma_data.clear();
        self.ready_dma_addr = 0;
        self.ready_dma_data.clear();
        self.clear_read_buffer();
    }

    /// Notifies DI that a disc of logical length `disc_size` is inserted and
    /// ready (e.g. after HLE BS2 boot).
    pub fn mount_disc(&mut self, disc_size: u64) {
        let was_open = (self.dicvr & cvr_bits::CVR) != 0;
        self.disc_inserted = true;
        self.disc_end_offset = disc_size.max(GC_DISC_SIZE);
        self.dicvr &= !cvr_bits::CVR;
        self.drive_state = DriveState::Ready;
        self.error_code = DriveError::None;
        if was_open {
            self.dicvr |= cvr_bits::CVRINT;
        }
    }

    /// Notifies DI that a new disc was swapped in while powered on (requiring
    /// `ReadDiscID` before normal reads, matching hardware).
    pub fn swap_disc(&mut self, disc_size: u64) {
        self.disc_inserted = true;
        self.disc_end_offset = disc_size.max(GC_DISC_SIZE);
        self.dicvr &= !cvr_bits::CVR;
        self.dicvr |= cvr_bits::CVRINT;
        self.drive_state = DriveState::DiscIdNotRead;
        self.error_code = DriveError::None;
        self.clear_read_buffer();
    }

    /// Simulates opening the lid and ejecting the current disc.
    pub fn eject_disc(&mut self) {
        self.disc_inserted = false;
        self.dicvr |= cvr_bits::CVR | cvr_bits::CVRINT;
        self.drive_state = DriveState::CoverOpened;
        self.dtk_streaming = false;
        self.dtk_stop_at_end = false;
        self.dtk_next_block_at = NEVER;
        self.clear_read_buffer();
    }

    /// Configures DTK audio buffer settings directly (used by HLE BS2 from `boot.bin`).
    pub fn set_audio_buffer_config(&mut self, enable: bool, buffer_len: u8) {
        self.dtk_enabled = enable;
        self.dtk_buffer_len = buffer_len & 0x0F;
    }

    /// Configures the active AI streaming sample rate (`32_000` or `48_000` Hz)
    /// used to schedule DTK ADPCM block callbacks.
    pub const fn set_dtk_sample_rate(&mut self, sample_rate_hz: u32) {
        self.dtk_block_cycles =
            if sample_rate_hz == 32_000 { DTK_BLOCK_CYCLES_32KHZ } else { DTK_BLOCK_CYCLES_48KHZ };
    }

    /// Updates whether `AI_CONTROL.PSTAT` is active so DTK playback pauses cleanly
    /// when AI streaming is paused (matching Dolphin `DVDInterface.cpp`).
    pub const fn set_dtk_ai_playing(&mut self, playing: bool) {
        self.dtk_ai_playing = playing;
    }

    /// Returns true if DTK audio streaming is currently active.
    #[must_use]
    pub const fn is_dtk_streaming(&self) -> bool {
        self.dtk_streaming
    }

    /// Returns the current byte offset of the DTK audio stream cursor on disc.
    #[must_use]
    pub const fn dtk_audio_pos(&self) -> u64 {
        self.dtk_audio_pos
    }

    /// Returns true if a DI command transfer is currently in flight.
    #[must_use]
    pub const fn has_pending_transfer(&self) -> bool {
        self.pending_active
    }

    /// Takes and clears the exact `(mem1_phys_addr, byte_len)` range written to
    /// MEM1 by the most recently completed DI DMA transfer (for JIT SMC invalidation).
    pub fn take_completed_dma(&mut self) -> Option<(u32, u32)> {
        self.last_completed_dma.take()
    }

    /// Flushes any completed DI DMA payload that finished during a DMA-less
    /// [`Timed::catch_up`] call into `dma` and returns the written `(mar, len)` range.
    pub fn flush_completed_dma(&mut self, dma: &mut dyn DmaMemory) -> Option<(u32, u32)> {
        if self.ready_dma_data.is_empty() {
            return None;
        }
        let addr = self.ready_dma_addr;
        let len = self.ready_dma_data.len() as u32;
        dma.write_mem1(addr, &self.ready_dma_data);
        self.ready_dma_data.clear();
        self.ready_dma_addr = 0;
        self.last_completed_dma = Some((addr, len));
        Some((addr, len))
    }

    /// Advances DI timing up to `to`, committing completed DMA transfers directly
    /// into `dma` at their exact completion cycle and stepping scheduled DTK
    /// audio blocks from `drive`.
    pub fn catch_up_with_dma(
        &mut self,
        to: Cycle,
        dma: &mut dyn DmaMemory,
        mut drive: Option<&mut dyn DiscDrive>,
    ) -> DiCatchUpResult {
        let mut result = DiCatchUpResult::default();
        if let Some(range) = self.flush_completed_dma(dma) {
            result.completed_dma = Some(range);
        }
        if to <= self.at {
            return result;
        }
        let mut dma_opt = Some(dma);
        self.catch_up_inner(to, &mut dma_opt, &mut drive, &mut result);
        result
    }

    /// Returns true if any enabled DI interrupt source is currently asserted
    /// (wired to `PiIrq::DI`).
    #[must_use]
    pub const fn irq_pending(&self) -> bool {
        let de = (self.disr & sr_bits::DEINT) != 0 && (self.disr & sr_bits::DEINTMASK) != 0;
        let tc = (self.disr & sr_bits::TCINT) != 0 && (self.disr & sr_bits::TCINTMASK) != 0;
        let brk = (self.disr & sr_bits::BRKINT) != 0 && (self.disr & sr_bits::BRKINTMASK) != 0;
        let cvr = (self.dicvr & cvr_bits::CVRINT) != 0 && (self.dicvr & cvr_bits::CVRINTMASK) != 0;
        de || tc || brk || cvr
    }

    /// Returns the current internal [`DriveState`].
    #[must_use]
    pub const fn drive_state(&self) -> DriveState {
        self.drive_state
    }

    /// Returns the last recorded [`DriveError`].
    #[must_use]
    pub const fn error_code(&self) -> DriveError {
        self.error_code
    }

    /// Reads a 32-bit DI MMIO register at `offset` (`0x00..=0x24`), catching up
    /// timing to `now` first.
    pub fn read_reg32(&mut self, offset: u32, now: Cycle) -> u32 {
        self.catch_up(now);
        match offset & 0x3C {
            reg::SR => self.disr,
            reg::CVR => self.dicvr,
            reg::CMDBUF0 => self.cmdbuf[0],
            reg::CMDBUF1 => self.cmdbuf[1],
            reg::CMDBUF2 => self.cmdbuf[2],
            reg::MAR => self.dimar,
            reg::LENGTH => self.dilength,
            reg::CR => self.dicr,
            reg::IMMBUF => self.diimmbuf,
            reg::CFG => self.dicfg,
            _ => 0,
        }
    }

    /// Writes a 32-bit DI MMIO register at `offset` (`0x00..=0x24`), executing
    /// DMA or immediate commands when `DI_CR.TSTART` is asserted.
    pub fn write_reg32(
        &mut self,
        offset: u32,
        value: u32,
        now: Cycle,
        dma: &mut dyn DmaMemory,
        mut drive: Option<&mut dyn DiscDrive>,
    ) {
        let mut result = DiCatchUpResult::default();
        let _ = self.flush_completed_dma(dma);
        if now > self.at {
            let mut dma_opt = Some(dma);
            self.catch_up_inner(now, &mut dma_opt, &mut drive, &mut result);
        }
        match offset & 0x3C {
            reg::SR => {
                // Masks and BREAK are directly written; DEINT/TCINT/BRKINT are W1C.
                let mask_bits =
                    sr_bits::BREAK | sr_bits::DEINTMASK | sr_bits::TCINTMASK | sr_bits::BRKINTMASK;
                let clear_bits = value & (sr_bits::DEINT | sr_bits::TCINT | sr_bits::BRKINT);
                self.disr = (self.disr & !mask_bits & !clear_bits) | (value & mask_bits);

                if (value & sr_bits::BREAK) != 0 {
                    // Abort active command, discard any staged DMA payload, and assert BRKINT.
                    self.pending_active = false;
                    self.pending_complete_at = NEVER;
                    self.pending_transfer_len = 0;
                    self.pending_dma_addr = 0;
                    self.pending_dma_data.clear();
                    self.dicr &= !cr_bits::TSTART;
                    self.disr &= !sr_bits::BREAK;
                    self.disr |= sr_bits::BRKINT;
                }
            }
            reg::CVR => {
                let clear = value & cvr_bits::CVRINT;
                self.dicvr =
                    (self.dicvr & !cvr_bits::CVRINTMASK & !clear) | (value & cvr_bits::CVRINTMASK);
            }
            reg::CMDBUF0 => self.cmdbuf[0] = value,
            reg::CMDBUF1 => self.cmdbuf[1] = value,
            reg::CMDBUF2 => self.cmdbuf[2] = value,
            reg::MAR => self.dimar = value & GC_DIMAR_MASK,
            reg::LENGTH => self.dilength = value & GC_DILENGTH_MASK,
            reg::CR => {
                self.dicr = value & 0x7;
                if (self.dicr & cr_bits::TSTART) != 0 {
                    self.execute_command(now, drive);
                }
            }
            reg::IMMBUF => self.diimmbuf = value,
            reg::CFG => {
                // DI_CFG is read-only on hardware.
            }
            _ => {}
        }
    }

    fn clear_read_buffer(&mut self) {
        self.read_buf_start_time = 0;
        self.read_buf_end_time = 0;
        self.read_buf_start_offset = 0;
        self.read_buf_end_offset = 0;
    }

    fn check_read_preconditions(&mut self) -> bool {
        if !self.disc_inserted {
            self.error_code = DriveError::MediumNotPresent;
            return false;
        }
        match self.drive_state {
            DriveState::DiscChangeDetected => {
                self.error_code = DriveError::MediumChanged;
                false
            }
            DriveState::MotorStopped => {
                self.error_code = DriveError::MotorStopped;
                false
            }
            DriveState::DiscIdNotRead => {
                self.error_code = DriveError::NoDiscId;
                false
            }
            _ => true,
        }
    }

    fn execute_command(&mut self, now: Cycle, drive: Option<&mut dyn DiscDrive>) {
        let opcode_byte = (self.cmdbuf[0] >> 24) as u8;
        let cmd = DiCommand::from_u8(opcode_byte);

        // RequestError reads the previous error before clearing it.
        if cmd != Some(DiCommand::RequestError) {
            self.error_code = DriveError::None;
        }

        // Clear any leftover staged DMA payload from a previous command.
        self.pending_dma_addr = 0;
        self.pending_dma_data.clear();

        let mut interrupt = DiInterrupt::TcInt;
        let transfer_len;
        let mut latency = self.min_cmd_latency();

        match cmd {
            Some(DiCommand::Inquiry) => {
                // Standard GameCube optical drive inquiry response (32 bytes, big-endian).
                let mut resp = [0u8; 32];
                resp[0..4].copy_from_slice(&0x0000_0002u32.to_be_bytes()); // rev & device code
                resp[4..8].copy_from_slice(&0x2002_0402u32.to_be_bytes()); // GC release date
                resp[8..12].copy_from_slice(&0x4100_0000u32.to_be_bytes()); // version
                let write_len = (self.dilength as usize).min(resp.len());
                if write_len > 0 {
                    self.pending_dma_addr = self.dimar;
                    self.pending_dma_data.extend_from_slice(&resp[..write_len]);
                }
                transfer_len = write_len as u32;
            }
            Some(DiCommand::Read | DiCommand::ReadAlt) => {
                let subcmd = (self.cmdbuf[0] & 0xFF) as u8;
                match subcmd {
                    0x00 => {
                        let dvd_offset = u64::from(self.cmdbuf[1]) << 2;
                        let req_len = self.cmdbuf[2].min(self.dilength);
                        if self.drive_state == DriveState::ReadyNoReadsMade {
                            self.drive_state = DriveState::Ready;
                        }
                        let (ir, lat) = self.stage_read(now, dvd_offset, req_len, drive);
                        interrupt = ir;
                        latency = lat;
                        transfer_len = if interrupt == DiInterrupt::TcInt { req_len } else { 0 };
                    }
                    0x40 => {
                        // Read Disc ID (32 bytes from disc offset 0).
                        if self.drive_state == DriveState::DiscIdNotRead {
                            self.drive_state = DriveState::ReadyNoReadsMade;
                        } else if self.drive_state == DriveState::ReadyNoReadsMade {
                            self.drive_state = DriveState::Ready;
                        }
                        let req_len = 0x20u32.min(self.dilength);
                        let (ir, lat) = self.stage_read(now, 0, req_len, drive);
                        interrupt = ir;
                        latency = lat;
                        transfer_len = if interrupt == DiInterrupt::TcInt { req_len } else { 0 };
                    }
                    _ => {
                        self.error_code = DriveError::InvalidCommand;
                        interrupt = DiInterrupt::DeInt;
                        transfer_len = 0;
                    }
                }
            }
            Some(DiCommand::Seek) => {
                if !self.check_read_preconditions() {
                    interrupt = DiInterrupt::DeInt;
                    transfer_len = 0;
                } else {
                    let target = u64::from(self.cmdbuf[1]) << 2;
                    if target > self.disc_end_offset {
                        self.error_code = DriveError::BlockOob;
                        interrupt = DiInterrupt::DeInt;
                    } else if self.speed == DiscSpeed::Console {
                        let seek_s = timing::seek_time_secs(self.read_buf_end_offset, target);
                        latency = latency.max(timing::secs_to_gekko_cycles(seek_s));
                        self.read_buf_start_offset = target;
                        self.read_buf_end_offset = target;
                        self.read_buf_start_time = now;
                        self.read_buf_end_time = now + latency;
                    }
                    transfer_len = 0;
                }
            }
            Some(DiCommand::RequestError) => {
                let code = (self.drive_state.status_byte() << 24) | (self.error_code as u32);
                self.diimmbuf = code;
                self.error_code = DriveError::None;
                transfer_len = 0;
            }
            Some(DiCommand::AudioStream) => {
                transfer_len = 0;
                if !self.check_read_preconditions() {
                    interrupt = DiInterrupt::DeInt;
                } else if !self.dtk_enabled {
                    self.error_code = DriveError::NoAudioBuf;
                    interrupt = DiInterrupt::DeInt;
                } else {
                    if self.drive_state == DriveState::ReadyNoReadsMade {
                        self.drive_state = DriveState::Ready;
                    }
                    match (self.cmdbuf[0] >> 16) & 0xFF {
                        0x00 => {
                            let offset = u64::from(self.cmdbuf[1]) << 2;
                            let length = self.cmdbuf[2];
                            if offset == 0 && length == 0 {
                                self.dtk_stop_at_end = true;
                            } else if !self.dtk_stop_at_end {
                                self.dtk_next_start = offset;
                                self.dtk_next_len = length;
                                if !self.dtk_streaming {
                                    self.dtk_current_start = offset;
                                    self.dtk_current_len = length;
                                    self.dtk_audio_pos = offset;
                                    self.dtk_streaming = true;
                                    self.dtk_reset_filter_pending = true;
                                    self.dtk_next_block_at =
                                        now.saturating_add(self.dtk_block_cycles);
                                }
                            }
                        }
                        0x01 => {
                            self.dtk_stop_at_end = false;
                            self.dtk_streaming = false;
                            self.dtk_next_block_at = NEVER;
                        }
                        _ => {
                            self.error_code = DriveError::InvalidAudioCommand;
                            interrupt = DiInterrupt::DeInt;
                        }
                    }
                }
            }
            Some(DiCommand::RequestAudioStatus) => {
                transfer_len = 0;
                if !self.check_read_preconditions() {
                    interrupt = DiInterrupt::DeInt;
                } else if !self.dtk_enabled {
                    self.error_code = DriveError::NoAudioBuf;
                    interrupt = DiInterrupt::DeInt;
                } else {
                    match (self.cmdbuf[0] >> 16) & 0xFF {
                        0x00 => self.diimmbuf = u32::from(self.dtk_streaming),
                        0x01 => {
                            self.diimmbuf = ((self.dtk_audio_pos & !0x7FFF) >> 2) as u32;
                        }
                        0x02 => self.diimmbuf = (self.dtk_current_start >> 2) as u32,
                        0x03 => self.diimmbuf = self.dtk_current_len,
                        _ => {
                            self.error_code = DriveError::InvalidAudioCommand;
                            interrupt = DiInterrupt::DeInt;
                        }
                    }
                }
            }
            Some(DiCommand::StopMotor) => {
                transfer_len = 0;
                let eject = (self.cmdbuf[0] & (1 << 17)) != 0;
                let kill = (self.cmdbuf[0] & (1 << 20)) != 0;
                if matches!(
                    self.drive_state,
                    DriveState::Ready | DriveState::ReadyNoReadsMade | DriveState::DiscIdNotRead
                ) {
                    self.drive_state = DriveState::MotorStopped;
                }
                self.dtk_streaming = false;
                self.dtk_stop_at_end = false;
                self.dtk_next_block_at = NEVER;
                if eject && !kill {
                    self.eject_disc();
                }
            }
            Some(DiCommand::AudioBufferConfig) => {
                transfer_len = 0;
                if !self.check_read_preconditions() {
                    interrupt = DiInterrupt::DeInt;
                } else if self.drive_state == DriveState::Ready {
                    self.error_code = DriveError::InvalidPeriod;
                    interrupt = DiInterrupt::DeInt;
                } else {
                    let enable = ((self.cmdbuf[0] >> 16) & 1) != 0;
                    let buf_len = (self.cmdbuf[0] & 0x0F) as u8;
                    self.set_audio_buffer_config(enable, buf_len);
                }
            }
            Some(DiCommand::DebugUnlock) => {
                transfer_len = 0;
            }
            None => {
                self.error_code = DriveError::InvalidCommand;
                interrupt = DiInterrupt::DeInt;
                transfer_len = 0;
            }
        }

        self.pending_active = true;
        self.pending_complete_at = now.saturating_add(latency.max(1));
        self.pending_interrupt = interrupt;
        self.pending_transfer_len = transfer_len;
    }

    fn stage_read(
        &mut self,
        now: Cycle,
        dvd_offset: u64,
        length: u32,
        drive: Option<&mut dyn DiscDrive>,
    ) -> (DiInterrupt, Cycle) {
        if !self.check_read_preconditions() {
            return (DiInterrupt::DeInt, self.min_cmd_latency());
        }
        let end = dvd_offset.saturating_add(u64::from(length));
        if end > self.disc_end_offset {
            self.error_code = DriveError::BlockOob;
            return (DiInterrupt::DeInt, self.min_cmd_latency());
        }

        if length > 0 {
            let Some(drv) = drive else {
                self.error_code = DriveError::MediumNotPresent;
                return (DiInterrupt::DeInt, self.min_cmd_latency());
            };
            let mut buf = vec![0u8; length as usize];
            if drv.read_bytes(dvd_offset, &mut buf).is_err() {
                self.error_code = DriveError::ReadError;
                return (DiInterrupt::DeInt, self.min_cmd_latency());
            }
            self.pending_dma_addr = self.dimar;
            self.pending_dma_data = buf;
        }

        let latency = self.compute_read_latency(now, dvd_offset, length);
        (DiInterrupt::TcInt, latency)
    }

    fn compute_read_latency(&mut self, now: Cycle, offset: u64, length: u32) -> Cycle {
        if self.speed == DiscSpeed::Fast {
            return FAST_COMMAND_LATENCY_CYCLES;
        }

        let first_block = offset & !(DVD_ECC_BLOCK_SIZE - 1);
        let (mut buffer_start, mut buffer_end, head_position) =
            if self.read_buf_start_time == self.read_buf_end_time {
                (0u64, 0u64, 0u64)
            } else {
                let b_start = self.read_buf_end_offset.saturating_sub(STREAMING_BUFFER_SIZE);
                let b_end = if now >= self.read_buf_end_time {
                    self.read_buf_end_offset
                } else {
                    let elapsed = now.saturating_sub(self.read_buf_start_time) as u128;
                    let span = (self.read_buf_end_time - self.read_buf_start_time) as u128;
                    let bytes = (self.read_buf_end_offset - self.read_buf_start_offset) as u128;
                    let filled = ((elapsed * bytes) / span) as u64;
                    self.read_buf_start_offset + (filled & !(DVD_ECC_BLOCK_SIZE - 1))
                };
                (b_start, b_end, b_end)
            };

        if first_block < buffer_start {
            buffer_start = 0;
            buffer_end = 0;
        }

        let mut cycles = READ_COMMAND_LATENCY_CYCLES;
        let mut cur_off = offset;
        let mut cur_block = first_block;
        let mut remaining = length;
        let mut cur_head = head_position;
        let mut seek = false;

        loop {
            let next_block = (cur_off & !(DVD_ECC_BLOCK_SIZE - 1)) + DVD_ECC_BLOCK_SIZE;
            let chunk = ((next_block - cur_off) as u32).min(remaining);

            if cur_block >= buffer_start && cur_block < buffer_end {
                cycles += (u64::from(chunk) * GEKKO_HZ) / BUFFER_TRANSFER_RATE;
            } else {
                if cur_block != cur_head {
                    seek = true;
                    let seek_s = timing::seek_time_secs(cur_head, cur_block);
                    cycles += timing::secs_to_gekko_cycles(seek_s);
                    let time_after = (now + cycles) as f64 / (GEKKO_HZ as f64);
                    let rot_s = timing::rotational_latency_secs(cur_block, time_after);
                    cycles += timing::secs_to_gekko_cycles(rot_s);
                } else {
                    let read_s = timing::raw_read_time_secs(cur_block, DVD_ECC_BLOCK_SIZE);
                    cycles += timing::secs_to_gekko_cycles(read_s);
                }
                cur_head = cur_block + DVD_ECC_BLOCK_SIZE;
            }

            cur_off += u64::from(chunk);
            cur_block += DVD_ECC_BLOCK_SIZE;
            remaining -= chunk;
            if remaining == 0 {
                break;
            }
        }

        // Retain the most recently accessed ECC block, the block immediately before it
        // (`BUFFER_BACKWARD_SEEK_LIMIT`), and all already-prefetched blocks after it
        // (matching Dolphin `DVDInterface::ScheduleReads`).
        let last_block = cur_block;
        if last_block.saturating_sub(buffer_start) <= BUFFER_BACKWARD_SEEK_LIMIT
            && buffer_start != buffer_end
        {
            // Reading within the first two blocks of the active buffer preserves buffer state.
        } else {
            if last_block >= buffer_end {
                self.read_buf_start_offset = last_block;
            } else {
                self.read_buf_start_offset = buffer_end;
            }

            let mut new_end = last_block
                .saturating_add(STREAMING_BUFFER_SIZE)
                .saturating_sub(BUFFER_BACKWARD_SEEK_LIMIT);
            if seek {
                // After a seek, the block preceding `first_block` was never read into the buffer.
                new_end = new_end.max(first_block.saturating_add(STREAMING_BUFFER_SIZE));
            }
            self.read_buf_end_offset = new_end;

            let ahead_len = self.read_buf_end_offset.saturating_sub(self.read_buf_start_offset);
            let ahead_cycles = timing::secs_to_gekko_cycles(timing::raw_read_time_secs(
                self.read_buf_start_offset,
                ahead_len,
            ));
            self.read_buf_start_time = now + cycles;
            self.read_buf_end_time = now + cycles + ahead_cycles;
        }

        cycles
    }

    const fn min_cmd_latency(&self) -> Cycle {
        match self.speed {
            DiscSpeed::Console => MINIMUM_COMMAND_LATENCY_CYCLES,
            DiscSpeed::Fast => FAST_COMMAND_LATENCY_CYCLES,
        }
    }

    fn catch_up_inner(
        &mut self,
        to: Cycle,
        dma: &mut Option<&mut dyn DmaMemory>,
        drive: &mut Option<&mut dyn DiscDrive>,
        result: &mut DiCatchUpResult,
    ) {
        while self.at < to {
            let next = self.next_event().min(to);
            self.at = next;

            if self.pending_active && self.at >= self.pending_complete_at {
                self.complete_pending(dma, drive, result);
            }

            if self.dtk_streaming && self.at >= self.dtk_next_block_at {
                self.step_dtk_block(drive, result);
            }
        }
    }

    fn complete_pending(
        &mut self,
        dma: &mut Option<&mut dyn DmaMemory>,
        drive: &mut Option<&mut dyn DiscDrive>,
        result: &mut DiCatchUpResult,
    ) {
        self.pending_active = false;
        self.pending_complete_at = NEVER;

        if self.pending_interrupt == DiInterrupt::TcInt {
            // Re-materialize staged bytes if a savestate was loaded mid-transfer.
            if self.pending_dma_data.is_empty() && self.pending_transfer_len > 0 {
                self.rebuild_staged_dma(drive);
            }

            if !self.pending_dma_data.is_empty() {
                let addr = self.pending_dma_addr;
                let data = std::mem::take(&mut self.pending_dma_data);
                let len = data.len() as u32;
                self.pending_dma_addr = 0;
                if let Some(mem) = dma.as_deref_mut() {
                    mem.write_mem1(addr, &data);
                    self.last_completed_dma = Some((addr, len));
                    result.completed_dma = Some((addr, len));
                } else {
                    self.ready_dma_addr = addr;
                    self.ready_dma_data = data;
                }
            }

            // Match Dolphin `DVDInterface::FinishExecutingCommand`: advance `DI_MAR`
            // by `DI_LENGTH` and zero `DI_LENGTH` on DMA transfer completion.
            if (self.dicr & cr_bits::DMA) != 0 || self.pending_transfer_len > 0 {
                let transfer_size = self.dilength;
                self.dimar = self.dimar.wrapping_add(transfer_size) & GC_DIMAR_MASK;
                self.dilength = 0;
            }
        } else {
            self.pending_dma_addr = 0;
            self.pending_dma_data.clear();
        }

        self.pending_transfer_len = 0;

        if (self.dicr & cr_bits::TSTART) != 0 {
            self.dicr &= !cr_bits::TSTART;
            match self.pending_interrupt {
                DiInterrupt::DeInt => self.disr |= sr_bits::DEINT,
                DiInterrupt::TcInt => self.disr |= sr_bits::TCINT,
                DiInterrupt::BrkInt => self.disr |= sr_bits::BRKINT,
                DiInterrupt::CvrInt => self.dicvr |= cvr_bits::CVRINT,
            }
        }
    }

    fn rebuild_staged_dma(&mut self, drive: &mut Option<&mut dyn DiscDrive>) {
        let len = self.pending_transfer_len as usize;
        if len == 0 {
            return;
        }
        let opcode = (self.cmdbuf[0] >> 24) as u8;
        match DiCommand::from_u8(opcode) {
            Some(DiCommand::Inquiry) => {
                let mut resp = [0u8; 32];
                resp[0..4].copy_from_slice(&0x0000_0002u32.to_be_bytes());
                resp[4..8].copy_from_slice(&0x2002_0402u32.to_be_bytes());
                resp[8..12].copy_from_slice(&0x4100_0000u32.to_be_bytes());
                let n = len.min(resp.len());
                self.pending_dma_addr = self.dimar;
                self.pending_dma_data = resp[..n].to_vec();
            }
            Some(DiCommand::Read | DiCommand::ReadAlt) => {
                let Some(drv) = drive.as_deref_mut() else {
                    return;
                };
                let offset = match (self.cmdbuf[0] & 0xFF) as u8 {
                    0x00 => u64::from(self.cmdbuf[1]) << 2,
                    0x40 => 0,
                    _ => return,
                };
                let mut buf = vec![0u8; len];
                if drv.read_bytes(offset, &mut buf).is_ok() {
                    self.pending_dma_addr = self.dimar;
                    self.pending_dma_data = buf;
                }
            }
            _ => {}
        }
    }

    fn step_dtk_block(
        &mut self,
        drive: &mut Option<&mut dyn DiscDrive>,
        result: &mut DiCatchUpResult,
    ) {
        if !self.dtk_ai_playing {
            return;
        }
        let track_end = self.dtk_current_start.saturating_add(u64::from(self.dtk_current_len));
        if self.dtk_audio_pos >= track_end {
            self.dtk_audio_pos = self.dtk_next_start;
            self.dtk_current_start = self.dtk_next_start;
            self.dtk_current_len = self.dtk_next_len;

            if self.dtk_stop_at_end || self.dtk_current_len == 0 {
                self.dtk_stop_at_end = false;
                self.dtk_streaming = false;
                self.dtk_next_block_at = NEVER;
                return;
            }

            self.dtk_reset_filter_pending = true;
        }

        if self.dtk_reset_filter_pending {
            self.dtk_reset_filter_pending = false;
            result.dtk_filter_reset = true;
        }

        let block_off = self.dtk_audio_pos;
        if let Some(drv) = drive.as_deref_mut()
            && block_off.saturating_add(DTK_BLOCK_SIZE as u64) <= self.disc_end_offset
        {
            let mut block = [0u8; DTK_BLOCK_SIZE];
            if drv.read_bytes(block_off, &mut block).is_ok() {
                result.dtk_blocks.push(block);
            }
        }

        self.dtk_audio_pos = self.dtk_audio_pos.saturating_add(DTK_BLOCK_SIZE as u64);
        self.dtk_next_block_at = self.dtk_next_block_at.saturating_add(self.dtk_block_cycles);
    }
}

impl Timed for DvdInterface {
    fn next_event(&self) -> Cycle {
        let mut next = NEVER;
        if self.pending_active {
            next = next.min(self.pending_complete_at);
        }
        if self.dtk_streaming {
            next = next.min(self.dtk_next_block_at);
        }
        next
    }

    fn catch_up(&mut self, to: Cycle) {
        if to <= self.at {
            return;
        }
        let mut result = DiCatchUpResult::default();
        let mut no_dma = None;
        let mut no_drive = None;
        self.catch_up_inner(to, &mut no_dma, &mut no_drive, &mut result);
    }
}

impl Stateful for DvdInterface {
    fn state(&mut self, io: &mut StateIo) {
        self.speed.state(io);
        self.at.state(io);
        self.disr.state(io);
        self.dicvr.state(io);
        self.cmdbuf.state(io);
        self.dimar.state(io);
        self.dilength.state(io);
        self.dicr.state(io);
        self.diimmbuf.state(io);
        self.dicfg.state(io);
        self.disc_inserted.state(io);
        self.disc_end_offset.state(io);
        self.drive_state.state(io);
        self.error_code.state(io);
        self.pending_active.state(io);
        self.pending_complete_at.state(io);
        self.pending_interrupt.state(io);
        self.pending_transfer_len.state(io);
        self.read_buf_start_time.state(io);
        self.read_buf_end_time.state(io);
        self.read_buf_start_offset.state(io);
        self.read_buf_end_offset.state(io);
        self.dtk_enabled.state(io);
        self.dtk_buffer_len.state(io);
        self.dtk_streaming.state(io);
        self.dtk_stop_at_end.state(io);
        self.dtk_audio_pos.state(io);
        self.dtk_current_start.state(io);
        self.dtk_current_len.state(io);
        self.dtk_next_start.state(io);
        self.dtk_next_len.state(io);

        if io.loading() {
            self.pending_dma_addr = self.dimar;
            self.pending_dma_data.clear();
            self.ready_dma_addr = 0;
            self.ready_dma_data.clear();
            self.last_completed_dma = None;
            self.dtk_block_cycles = DTK_BLOCK_CYCLES_48KHZ;
            self.dtk_reset_filter_pending = false;
            self.dtk_next_block_at = if self.dtk_streaming {
                self.at.saturating_add(self.dtk_block_cycles)
            } else {
                NEVER
            };
        }
    }
}

/// Computes the deterministic `forge_state` shape hash for [`DvdInterface`].
#[must_use]
pub fn state_shape_hash() -> u64 {
    let mut probe = StateIo::probe();
    probe.section(*b"DI00", 1, |io, _| DvdInterface::default().state(io));
    probe.shape_hash()
}
