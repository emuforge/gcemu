//! EXI Channel 0 Device 1: IPL ROM, RTC, SRAM, and UART/EUART.
//!
//! Emulates the Nintendo GameCube's EXI IPL/RTC/SRAM device (`EXI0`, Device 1)
//! without requiring any proprietary Nintendo IPL ROM dump:
//! - `0x0000_0000..0x0020_0000` (2 MiB IPL ROM): serves region banner at
//!   `0x0000`, legal Shift-JIS Yay0 font at `0x001A_FF00`, and legal
//!   Windows-1252 Yay0 font at `0x001F_CF00`.
//! - `0x0080_0000..0x0080_0044` (68 B): 4-byte RTC + 64-byte SRAM.
//! - `0x0080_0400..0x0080_0450`: UART `OSReport` FIFO.
//! - `0x00C0_0000..0x00C0_0008`: EUART handshake + FIFO.
//!
//! Wii-only RTC flag registers (`0x840000`) are intentionally omitted.

use forge_state::{StateIo, Stateful};
use gc_types::{Cycle, GEKKO_HZ, PowerOn, VideoStandard};

use crate::fonts::{FONT_ANSI_OFFSET, FONT_JAPANESE, FONT_SJIS_OFFSET, FONT_WESTERN, IPL_ROM_SIZE};
use crate::sram::{SRAM_TOTAL_SIZE, Sram};

/// Base EXI address of the 2 MiB IPL ROM window.
pub const ROM_BASE: u32 = 0x0000_0000;
/// Base EXI address of the 68-byte RTC + SRAM window (`cmd = 0x2000_0000`).
pub const SRAM_BASE: u32 = 0x0080_0000;
/// Base EXI address of the UART window.
pub const UART_BASE: u32 = 0x0080_0400;
/// Size of the UART register window.
pub const UART_SIZE: u32 = 0x50;
/// Base EXI address of the EUART window.
pub const EUART_BASE: u32 = 0x00C0_0000;
/// Size of the EUART register window.
pub const EUART_SIZE: u32 = 0x08;

/// Byte offset inside the 256-byte IPL ROM header where the region revision
/// banner sits (`"PAL  Revision 1.0  "` vs `"NTSC Revision 1.0  "`).
const IPL_HEADER_REVISION_OFFSET: usize = 0x56;

/// Maximum buffered UART `OSReport` lines retained in memory.
const MAX_UART_LINES: usize = 4096;

/// Maximum bytes retained in an unterminated UART line.
const MAX_UART_LINE_BYTES: usize = 512;

/// Decoded EXI Channel 0 Device 1 target address range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExiIplRange {
    /// 2 MiB IPL ROM space (`0x0000_0000..0x0020_0000`).
    Rom(u32),
    /// 68-byte RTC + SRAM block (`0x0080_0000..0x0080_0044`).
    Sram(u32),
    /// UART `OSReport` FIFO (`0x0080_0400..0x0080_0450`).
    Uart(u32),
    /// EUART (`0x00C0_0000..0x00C0_0008`).
    Euart(u32),
    /// Unmapped address.
    Unknown(u32),
}

/// EXI Channel 0 Device 1 (IPL ROM, RTC, SRAM, UART/EUART) state machine.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExiIplDevice {
    /// 68-byte RTC + SRAM image.
    pub sram: Sram,
    /// Base GameCube RTC timestamp (seconds since 2000-01-01 at `Cycle = 0`).
    pub rtc_base_secs: u32,
    /// Whether this IPL ROM presents a PAL revision header (`true`) or NTSC (`false`).
    pub pal_header: bool,
    /// Latched 32-bit big-endian EXI command word.
    command: u32,
    /// Number of command header bytes received since CS assertion (`0..=4`).
    command_bytes: u8,
    /// Sequential byte offset within the addressed device since command latch.
    cursor: u32,
    /// In-progress UART `OSReport` line buffer.
    uart_line: Vec<u8>,
    /// Completed UART `OSReport` lines captured for diagnostics.
    uart_log: Vec<String>,
}

impl Default for ExiIplDevice {
    fn default() -> Self {
        Self::new(PowerOn::default(), VideoStandard::Ntsc)
    }
}

impl ExiIplDevice {
    /// Creates a new EXI IPL/RTC/SRAM device initialized from `power_on` and `video`.
    #[must_use]
    pub fn new(power_on: PowerOn, video: VideoStandard) -> Self {
        Self {
            sram: Sram::from_power_on(power_on, video),
            rtc_base_secs: power_on.rtc_gc_secs,
            pal_header: matches!(video, VideoStandard::Pal | VideoStandard::Pal60),
            command: 0,
            command_bytes: 0,
            cursor: 0,
            uart_line: Vec::new(),
            uart_log: Vec::new(),
        }
    }

    /// Resets the device state cleanly for a new console boot.
    pub fn reset(&mut self, power_on: PowerOn, video: VideoStandard) {
        self.sram = Sram::from_power_on(power_on, video);
        self.rtc_base_secs = power_on.rtc_gc_secs;
        self.pal_header = matches!(video, VideoStandard::Pal | VideoStandard::Pal60);
        self.command = 0;
        self.command_bytes = 0;
        self.cursor = 0;
        self.uart_line.clear();
        self.uart_log.clear();
    }

    /// Encodes a 32-bit big-endian EXI IPL command word for tests and callers.
    ///
    /// Bit 31 selects write (`1`) vs read (`0`); bits `30..=6` hold the 25-bit
    /// device address.
    #[must_use]
    pub const fn encode_command(is_write: bool, address: u32) -> u32 {
        ((is_write as u32) << 31) | ((address & 0x01FF_FFFF) << 6)
    }

    /// Decodes a 25-bit device address into its [`ExiIplRange`].
    #[must_use]
    pub const fn decode_address(address: u32) -> ExiIplRange {
        if (address as usize) < IPL_ROM_SIZE {
            ExiIplRange::Rom(address)
        } else if address >= SRAM_BASE && address < SRAM_BASE + SRAM_TOTAL_SIZE as u32 {
            ExiIplRange::Sram(address - SRAM_BASE)
        } else if address >= UART_BASE && address < UART_BASE + UART_SIZE {
            ExiIplRange::Uart(address - UART_BASE)
        } else if address >= EUART_BASE && address < EUART_BASE + EUART_SIZE {
            ExiIplRange::Euart(address - EUART_BASE)
        } else {
            ExiIplRange::Unknown(address)
        }
    }

    /// Asserts or deasserts chip select (`CS`) on EXI Channel 0 Device 1.
    pub fn set_cs(&mut self, selected: bool) {
        if selected {
            self.command = 0;
            self.command_bytes = 0;
            self.cursor = 0;
        }
    }

    /// Computes the deterministic GameCube RTC value (seconds since 2000-01-01)
    /// at Gekko cycle `now`.
    #[must_use]
    pub const fn current_rtc(&self, now: Cycle) -> u32 {
        self.rtc_base_secs.wrapping_add((now / GEKKO_HZ) as u32)
    }

    /// Reads one byte from the 2 MiB virtual IPL ROM address space.
    #[must_use]
    pub fn read_rom_byte(&self, addr: u32) -> u8 {
        let offset = (addr as usize) % IPL_ROM_SIZE;
        if offset < 0x100 {
            return self.read_header_byte(offset);
        }
        if offset >= FONT_SJIS_OFFSET && offset < FONT_SJIS_OFFSET + FONT_JAPANESE.len() {
            return FONT_JAPANESE[offset - FONT_SJIS_OFFSET];
        }
        if offset >= FONT_ANSI_OFFSET && offset < FONT_ANSI_OFFSET + FONT_WESTERN.len() {
            return FONT_WESTERN[offset - FONT_ANSI_OFFSET];
        }
        0
    }

    fn read_header_byte(&self, offset: usize) -> u8 {
        const PREFIX: &[u8] = b"gcemu HLE IPL (GPL-3.0-or-later)";
        const REV_PAL: &[u8] = b"PAL  Revision 1.0  ";
        const REV_NTSC: &[u8] = b"NTSC Revision 1.0  ";
        if offset < PREFIX.len() {
            return PREFIX[offset];
        }
        let rev = if self.pal_header { REV_PAL } else { REV_NTSC };
        if offset >= IPL_HEADER_REVISION_OFFSET && offset < IPL_HEADER_REVISION_OFFSET + rev.len() {
            return rev[offset - IPL_HEADER_REVISION_OFFSET];
        }
        0
    }

    /// Transfers one byte over the EXI serial shift register.
    ///
    /// During the first 4 bytes after `set_cs(true)`, latches the big-endian
    /// command word and returns `0xFF`. Subsequent bytes read from or write to
    /// the targeted IPL ROM, RTC/SRAM, UART, or EUART region.
    pub fn transfer_byte(&mut self, byte: u8, now: Cycle) -> u8 {
        if self.command_bytes < 4 {
            self.command = (self.command << 8) | u32::from(byte);
            self.command_bytes += 1;
            if self.command_bytes == 4 {
                let rtc = self.current_rtc(now);
                self.sram.set_rtc(rtc);
            }
            return 0xFF;
        }

        let is_write = (self.command >> 31) != 0;
        let address = (self.command >> 6) & 0x01FF_FFFF;

        match Self::decode_address(address) {
            ExiIplRange::Rom(base) => {
                let pos = base.wrapping_add(self.cursor);
                self.cursor = self.cursor.wrapping_add(1);
                if is_write { byte } else { self.read_rom_byte(pos) }
            }
            ExiIplRange::Sram(base) => {
                let idx = (base.wrapping_add(self.cursor) as usize) % SRAM_TOTAL_SIZE;
                self.cursor = self.cursor.wrapping_add(1);
                if is_write {
                    self.sram.raw[idx] = byte;
                    // If guest software explicitly updates RTC bytes 0..4, sync base.
                    if idx < 4 {
                        let written = self.sram.rtc();
                        self.rtc_base_secs = written.wrapping_sub((now / GEKKO_HZ) as u32);
                    }
                    byte
                } else {
                    self.sram.raw[idx]
                }
            }
            ExiIplRange::Uart(reg) => {
                if reg == 0 {
                    self.uart_fifo_access(is_write, byte)
                } else {
                    byte
                }
            }
            ExiIplRange::Euart(reg) => {
                if reg == 4 {
                    self.uart_fifo_access(is_write, byte)
                } else {
                    // EUART init expects non-zero echo on reg 0.
                    byte
                }
            }
            ExiIplRange::Unknown(_) => 0xFF,
        }
    }

    /// Transfers an entire slice for EXI DMA or multi-byte immediate accesses.
    pub fn transfer_slice(&mut self, buf: &mut [u8], now: Cycle) {
        for slot in buf.iter_mut() {
            *slot = self.transfer_byte(*slot, now);
        }
    }

    fn uart_fifo_access(&mut self, is_write: bool, byte: u8) -> u8 {
        if !is_write {
            // Queue length = 0 (instant drain).
            return 0;
        }
        if byte == b'\r' || byte == b'\n' {
            if !self.uart_line.is_empty() {
                let line = String::from_utf8_lossy(&self.uart_line).into_owned();
                if self.uart_log.len() >= MAX_UART_LINES {
                    self.uart_log.remove(0);
                }
                self.uart_log.push(line);
                self.uart_line.clear();
            }
        } else if byte != 0 && self.uart_line.len() < MAX_UART_LINE_BYTES {
            self.uart_line.push(byte);
        }
        byte
    }

    /// Returns captured UART `OSReport` lines.
    #[must_use]
    pub fn uart_log(&self) -> &[String] {
        &self.uart_log
    }

    /// Drains all captured UART `OSReport` lines into `out`.
    pub fn drain_uart_log(&mut self, out: &mut Vec<String>) {
        out.append(&mut self.uart_log);
    }
}

impl Stateful for ExiIplDevice {
    fn state(&mut self, io: &mut StateIo) {
        io.section(*b"EIPL", 1, |io, _| {
            self.sram.state(io);
            io.io(&mut self.rtc_base_secs);
            io.io(&mut self.pal_header);
            io.io(&mut self.command);
            io.io(&mut self.command_bytes);
            io.io(&mut self.cursor);
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fonts::descramble;

    fn send_cmd(dev: &mut ExiIplDevice, is_write: bool, addr: u32, now: Cycle) {
        dev.set_cs(true);
        let cmd = ExiIplDevice::encode_command(is_write, addr).to_be_bytes();
        for b in cmd {
            assert_eq!(dev.transfer_byte(b, now), 0xFF);
        }
    }

    #[test]
    fn exi_ipl_reads_ansi_and_sjis_replacement_fonts_and_descramble_round_trips() {
        let mut dev = ExiIplDevice::new(PowerOn::default(), VideoStandard::Ntsc);

        // Read Shift-JIS Yay0 header + payload slice via EXI at 0x001A_FF00.
        send_cmd(&mut dev, false, FONT_SJIS_OFFSET as u32, 0);
        let mut sjis_head = [0u8; 64];
        dev.transfer_slice(&mut sjis_head, 0);
        assert_eq!(&sjis_head[..4], b"Yay0");
        assert_eq!(sjis_head, FONT_JAPANESE[..64]);

        // Verify descrambler round-trip on the read font bytes.
        let mut scrambled = sjis_head;
        descramble(&mut scrambled);
        assert_ne!(scrambled, sjis_head);
        descramble(&mut scrambled);
        assert_eq!(scrambled, sjis_head);

        // Read Windows-1252 (ANSI) Yay0 header + payload slice via EXI at 0x001F_CF00.
        send_cmd(&mut dev, false, FONT_ANSI_OFFSET as u32, 0);
        let mut ansi_head = [0u8; 64];
        dev.transfer_slice(&mut ansi_head, 0);
        assert_eq!(&ansi_head[..4], b"Yay0");
        assert_eq!(ansi_head, FONT_WESTERN[..64]);

        let mut ansi_scrambled = ansi_head;
        descramble(&mut ansi_scrambled);
        descramble(&mut ansi_scrambled);
        assert_eq!(ansi_scrambled, ansi_head);
    }

    #[test]
    fn exi_ipl_reads_and_writes_rtc_and_sram_over_exi() {
        let power = PowerOn { rtc_gc_secs: 1_000, ..PowerOn::default() };
        let mut dev = ExiIplDevice::new(power, VideoStandard::Ntsc);

        // Read RTC after 5 seconds of Gekko cycles (5 * 486 MHz).
        let now = 5 * GEKKO_HZ;
        send_cmd(&mut dev, false, SRAM_BASE, now);
        let mut rtc_bytes = [0u8; 4];
        dev.transfer_slice(&mut rtc_bytes, now);
        assert_eq!(u32::from_be_bytes(rtc_bytes), 1_005);

        // Write a new RTC value over EXI and verify subsequent read advances from it.
        send_cmd(&mut dev, true, SRAM_BASE, now);
        let mut new_rtc = 50_000u32.to_be_bytes();
        dev.transfer_slice(&mut new_rtc, now);

        let later = now + 10 * GEKKO_HZ;
        send_cmd(&mut dev, false, SRAM_BASE, later);
        let mut read_back = [0u8; 4];
        dev.transfer_slice(&mut read_back, later);
        assert_eq!(u32::from_be_bytes(read_back), 50_010);

        // Read SRAM language byte at SRAM_BASE + 0x16.
        send_cmd(&mut dev, false, SRAM_BASE + 0x16, later);
        let lang = dev.transfer_byte(0, later);
        assert_eq!(lang, gc_types::Language::English.to_sram_byte());
    }

    #[test]
    fn exi_ipl_captures_uart_osreport_lines() {
        let mut dev = ExiIplDevice::default();
        send_cmd(&mut dev, true, UART_BASE, 0);
        let mut msg = *b"Hello GC!\r";
        dev.transfer_slice(&mut msg, 0);
        assert_eq!(dev.uart_log(), &["Hello GC!".to_owned()]);
    }

    #[test]
    fn exi_ipl_state_round_trips_with_pinned_shape() {
        let mut orig = ExiIplDevice::new(PowerOn::default(), VideoStandard::Pal60);
        send_cmd(&mut orig, false, SRAM_BASE + 4, 2 * GEKKO_HZ);
        let _ = orig.transfer_byte(0, 2 * GEKKO_HZ);

        let mut save = StateIo::save();
        let mut copy = orig.clone();
        copy.state(&mut save);

        let mut loaded = ExiIplDevice::default();
        let mut load = StateIo::load(save.into_bytes());
        loaded.state(&mut load);
        assert_eq!(load.failed(), None);
        assert_eq!(loaded.sram, orig.sram);
        assert_eq!(loaded.rtc_base_secs, orig.rtc_base_secs);
        assert_eq!(loaded.pal_header, orig.pal_header);
        assert_eq!(loaded.command, orig.command);
        assert_eq!(loaded.command_bytes, orig.command_bytes);
        assert_eq!(loaded.cursor, orig.cursor);

        let mut probe = StateIo::probe();
        ExiIplDevice::default().state(&mut probe);
        assert_eq!(probe.shape_hash(), 0x6C5C_2D80_96C8_D850);
    }

    #[test]
    fn exi_ipl_header_reports_pal_or_ntsc_revision_without_proprietary_text() {
        let mut pal = ExiIplDevice::new(PowerOn::default(), VideoStandard::Pal);
        send_cmd(&mut pal, false, 0, 0);
        let mut hdr = [0u8; 0x80];
        pal.transfer_slice(&mut hdr, 0);
        assert!(hdr[0x56..].starts_with(b"PAL  Revision 1.0"));
        assert!(!String::from_utf8_lossy(&hdr).contains("Nintendo"));

        let mut ntsc = ExiIplDevice::new(PowerOn::default(), VideoStandard::Ntsc);
        send_cmd(&mut ntsc, false, 0, 0);
        ntsc.transfer_slice(&mut hdr, 0);
        assert!(hdr[0x56..].starts_with(b"NTSC Revision 1.0"));
    }
}
