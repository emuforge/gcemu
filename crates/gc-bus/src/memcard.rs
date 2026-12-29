//! 16 MiB (128 Mbit, 2043 usable blocks) raw GameCube Memory Card flash
//! emulation for EXI Slot A (Ch0 Dev0) and Slot B (Ch1 Dev0).
//!
//! Implements Nintendo's EXI flash command protocol (ID, read, sector erase,
//! chip erase, 128-byte page program, status, unlock, interrupt control) and
//! produces validly checksummed blank 16 MiB formatted card images.
//!
//! Per Commandment 6, [`Stateful`] serializes only the card's register and
//! protocol state, explicitly excluding the 16 MiB flash backing array so
//! `forge-app` persists `cards/slot_a.sav` and `cards/slot_b.sav` outside
//! savestates.

use forge_state::{StateIo, Stateful};
use gc_types::map::MEMCARD_16MB_BYTES;
use gc_types::{Cycle, DmaMemory, NEVER};

/// Memory card flash erase sector (block) size: 8 KiB (`0x2000` bytes).
pub const MEMCARD_BLOCK_SIZE: usize = 0x2000;

/// Memory card page program buffer size: 128 bytes.
pub const MEMCARD_PAGE_SIZE: usize = 128;

/// Standard 16 MiB (128 Mbit) card EXI size ID (`0x0000_0080`).
pub const MEMCARD_16MB_EXI_ID: u32 = 0x0000_0080;

/// Nintendo brand flash manufacturer/device ID returned by `ReadID` (`0x85`).
const NINTENDO_FLASH_ID: u16 = 0xC221;

/// Status register bitmasks.
pub mod status {
    /// Card busy (`0x80`).
    pub const BUSY: u8 = 0x80;
    /// Card unlocked (`0x40`).
    pub const UNLOCKED: u8 = 0x40;
    /// Card in sleep mode (`0x20`).
    pub const SLEEP: u8 = 0x20;
    /// Erase error (`0x10`).
    pub const ERASE_ERROR: u8 = 0x10;
    /// Program error (`0x08`).
    pub const PROGRAM_ERROR: u8 = 0x08;
    /// Card ready (`0x01`).
    pub const READY: u8 = 0x01;
}

/// EXI Memory Card command opcodes.
pub mod cmd {
    /// Query Nintendo EXI device ID (`0x00`).
    pub const NINTENDO_ID: u8 = 0x00;
    /// Sequential array read (`0x52`).
    pub const READ_ARRAY: u8 = 0x52;
    /// Copy array to internal buffer (`0x53`).
    pub const ARRAY_TO_BUFFER: u8 = 0x53;
    /// Enable/disable command-done EXI interrupt (`0x81`).
    pub const SET_INTERRUPT: u8 = 0x81;
    /// Write internal buffer (`0x82`).
    pub const WRITE_BUFFER: u8 = 0x82;
    /// Read status byte (`0x83`).
    pub const READ_STATUS: u8 = 0x83;
    /// Read manufacturer/device flash ID (`0x85`).
    pub const READ_ID: u8 = 0x85;
    /// Read error buffer (`0x86`).
    pub const READ_ERROR_BUFFER: u8 = 0x86;
    /// Wake from sleep (`0x87`).
    pub const WAKE_UP: u8 = 0x87;
    /// Enter sleep (`0x88`).
    pub const SLEEP: u8 = 0x88;
    /// Clear status error flags and interrupt (`0x89`).
    pub const CLEAR_STATUS: u8 = 0x89;
    /// Erase 8 KiB sector (`0xF1`).
    pub const SECTOR_ERASE: u8 = 0xF1;
    /// Program 128-byte page (`0xF2`).
    pub const PAGE_PROGRAM: u8 = 0xF2;
    /// Extra byte program (`0xF3`).
    pub const EXTRA_BYTE_PROGRAM: u8 = 0xF3;
    /// Erase entire flash chip (`0xF4`).
    pub const CHIP_ERASE: u8 = 0xF4;
}

/// Default delayed command completion latency in Gekko cycles (matching Dolphin).
const CMD_DONE_DELAY_CYCLES: Cycle = 5_000;

/// Approximate GameCube Memory Card DMA read bandwidth (512 KiB/s -> cycles/byte).
const READ_CYCLES_PER_BYTE: Cycle = gc_types::GEKKO_HZ / (512 * 1024);

/// Approximate GameCube Memory Card DMA write bandwidth (~96.125 KiB/s -> cycles/byte).
const WRITE_CYCLES_PER_BYTE: Cycle = gc_types::GEKKO_HZ / 98_432;

/// Nintendo additive and inverse 16-bit checksum pair used across Memory Card
/// Header, Directory, and Block Allocation Table blocks.
#[must_use]
pub fn calculate_memcard_checksums(data: &[u8]) -> (u16, u16) {
    let mut csum: u16 = 0;
    let mut inv_csum: u16 = 0;
    for &[hi, lo] in data.as_chunks::<2>().0 {
        let d = u16::from_be_bytes([hi, lo]);
        csum = csum.wrapping_add(d);
        inv_csum = inv_csum.wrapping_add(d ^ 0xFFFF);
    }
    if csum == 0xFFFF {
        csum = 0;
    }
    if inv_csum == 0xFFFF {
        inv_csum = 0;
    }
    (csum, inv_csum)
}

/// Generates a freshly formatted, checksum-valid 16 MiB (128 Mbit, 2043 free
/// blocks) raw GameCube Memory Card image.
#[must_use]
pub fn format_16mb_image(
    flash_id: &[u8; 12],
    shift_jis: bool,
    rtc_bias: u32,
    sram_language: u32,
    format_time: u64,
) -> Vec<u8> {
    let mut image = vec![0xFFu8; MEMCARD_16MB_BYTES];

    // Block 0: Header (0x0000..0x2000).
    let hdr = &mut image[0..MEMCARD_BLOCK_SIZE];
    let mut rand = format_time;
    for (i, &fid) in flash_id.iter().enumerate() {
        rand = (rand.wrapping_mul(0x41C6_4E6D).wrapping_add(0x3039)) >> 16;
        hdr[i] = fid.wrapping_add(rand as u8);
        rand = ((rand.wrapping_mul(0x41C6_4E6D).wrapping_add(0x3039)) >> 16) & 0x7FFF;
    }
    hdr[0x0C..0x14].copy_from_slice(&format_time.to_be_bytes());
    hdr[0x14..0x18].copy_from_slice(&rtc_bias.to_be_bytes());
    hdr[0x18..0x1C].copy_from_slice(&sram_language.to_be_bytes());
    hdr[0x1C..0x20].copy_from_slice(&0u32.to_be_bytes()); // dtv_status
    hdr[0x20..0x22].copy_from_slice(&0u16.to_be_bytes()); // device_id
    hdr[0x22..0x24].copy_from_slice(&(MEMCARD_16MB_EXI_ID as u16).to_be_bytes()); // 128 Mbit
    hdr[0x24..0x26].copy_from_slice(&u16::from(shift_jis).to_be_bytes());
    let (h_sum, h_inv) = calculate_memcard_checksums(&hdr[0..0x01FC]);
    hdr[0x01FC..0x01FE].copy_from_slice(&h_sum.to_be_bytes());
    hdr[0x01FE..0x0200].copy_from_slice(&h_inv.to_be_bytes());

    // Blocks 1 & 2: Empty Directory + Backup Directory (all 0xFF except update_ctr=0 & checksums).
    let mut dir = vec![0xFFu8; MEMCARD_BLOCK_SIZE];
    dir[0x1FFA..0x1FFC].copy_from_slice(&0u16.to_be_bytes());
    let (d_sum, d_inv) = calculate_memcard_checksums(&dir[0..0x1FFC]);
    dir[0x1FFC..0x1FFE].copy_from_slice(&d_sum.to_be_bytes());
    dir[0x1FFE..0x2000].copy_from_slice(&d_inv.to_be_bytes());
    image[MEMCARD_BLOCK_SIZE..MEMCARD_BLOCK_SIZE * 2].copy_from_slice(&dir);
    image[MEMCARD_BLOCK_SIZE * 2..MEMCARD_BLOCK_SIZE * 3].copy_from_slice(&dir);

    // Blocks 3 & 4: Empty Block Allocation Table (BAT) + Backup BAT.
    // Layout: [0..2] checksum, [2..4] inv_checksum, [4..6] update_ctr (0),
    // [6..8] free_blocks (2043), [8..10] last_allocated_block (4), [10..0x2000] map (0).
    let mut bat = vec![0u8; MEMCARD_BLOCK_SIZE];
    let free_blocks: u16 = 2043;
    bat[0x04..0x06].copy_from_slice(&0u16.to_be_bytes());
    bat[0x06..0x08].copy_from_slice(&free_blocks.to_be_bytes());
    bat[0x08..0x0A].copy_from_slice(&4u16.to_be_bytes());
    let (b_sum, b_inv) = calculate_memcard_checksums(&bat[0x04..MEMCARD_BLOCK_SIZE]);
    bat[0x00..0x02].copy_from_slice(&b_sum.to_be_bytes());
    bat[0x02..0x04].copy_from_slice(&b_inv.to_be_bytes());
    image[MEMCARD_BLOCK_SIZE * 3..MEMCARD_BLOCK_SIZE * 4].copy_from_slice(&bat);
    image[MEMCARD_BLOCK_SIZE * 4..MEMCARD_BLOCK_SIZE * 5].copy_from_slice(&bat);

    image
}

/// 16 MiB GameCube Memory Card device mounted on EXI Slot A or Slot B.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemoryCard {
    /// Whether a card is physically inserted in this slot.
    pub present: bool,
    /// Interrupt enable switch set by command `0x81`.
    pub interrupt_switch: u8,
    /// Latched command-done EXI interrupt flag.
    pub interrupt_set: bool,
    /// Active command opcode byte.
    pub command: u8,
    /// Hardware status register byte (`status::*`).
    pub status: u8,
    /// Byte counter within the active chip-select transaction.
    pub position: u32,
    /// 128-byte page program staging buffer.
    pub programming_buffer: [u8; MEMCARD_PAGE_SIZE],
    /// Current 24-bit flash byte address.
    pub address: u32,
    /// Scheduled cycle at which an async erase/program command completes (`NEVER` if idle).
    pub cmd_done_at: Cycle,
    /// Scheduled cycle at which an async DMA transfer completes (`NEVER` if idle).
    pub dma_done_at: Cycle,
    /// Monotonic counter incremented on every flash write/erase for `forge-app` persistence.
    dirty_generation: u64,
    /// 16 MiB raw flash backing storage (excluded from savestates per Commandment 6).
    flash: Vec<u8>,
}

impl Default for MemoryCard {
    fn default() -> Self {
        Self::empty_unplugged()
    }
}

impl MemoryCard {
    /// Creates an empty (unplugged) memory card slot with no allocated flash storage.
    #[must_use]
    pub fn empty_unplugged() -> Self {
        Self {
            present: false,
            interrupt_switch: 0,
            interrupt_set: false,
            command: cmd::NINTENDO_ID,
            status: status::BUSY | status::UNLOCKED | status::READY,
            position: 0,
            programming_buffer: [0; MEMCARD_PAGE_SIZE],
            address: 0,
            cmd_done_at: NEVER,
            dma_done_at: NEVER,
            dirty_generation: 0,
            flash: Vec::new(),
        }
    }

    /// Creates a plugged-in, freshly formatted 16 MiB Memory Card.
    #[must_use]
    pub fn new_formatted_16mb(
        shift_jis: bool,
        rtc_bias: u32,
        language: u32,
        format_time: u64,
    ) -> Self {
        let mut card = Self::empty_unplugged();
        card.present = true;
        card.flash =
            format_16mb_image(b"GCEMUSLOT__A", shift_jis, rtc_bias, language, format_time);
        card
    }

    /// Loads an existing 16 MiB raw memory card image into this slot.
    ///
    /// # Errors
    /// Returns an error if `bytes.len() != MEMCARD_16MB_BYTES`.
    pub fn load_image(&mut self, bytes: Vec<u8>) -> Result<(), String> {
        if bytes.len() != MEMCARD_16MB_BYTES {
            return Err(format!(
                "expected a {MEMCARD_16MB_BYTES}-byte GameCube memory card image, got {} bytes",
                bytes.len()
            ));
        }
        self.flash = bytes;
        self.present = true;
        self.position = 0;
        self.interrupt_set = false;
        self.cmd_done_at = NEVER;
        self.dma_done_at = NEVER;
        Ok(())
    }

    /// Returns the raw 16 MiB flash bytes when a card is plugged in.
    #[must_use]
    pub fn data(&self) -> Option<&[u8]> {
        if self.present && self.flash.len() == MEMCARD_16MB_BYTES {
            Some(&self.flash)
        } else {
            None
        }
    }

    /// Returns the monotonic dirty generation counter bumped on every flash mutation.
    #[inline]
    #[must_use]
    pub const fn dirty_generation(&self) -> u64 {
        self.dirty_generation
    }

    /// Returns true when the card is asserting its EXI device interrupt line.
    #[inline]
    #[must_use]
    pub const fn is_interrupt_set(&self) -> bool {
        self.present && self.interrupt_switch != 0 && self.interrupt_set
    }

    /// Returns the earliest pending async completion timestamp (`cmd_done_at` or `dma_done_at`).
    #[inline]
    #[must_use]
    pub const fn next_event(&self) -> Cycle {
        if self.cmd_done_at < self.dma_done_at { self.cmd_done_at } else { self.dma_done_at }
    }

    /// Processes any due delayed command or DMA completion at or before `to`.
    /// Returns `(cmd_completed, dma_completed)`.
    pub fn catch_up(&mut self, to: Cycle) -> (bool, bool) {
        let mut cmd_done = false;
        let mut dma_done = false;
        if self.cmd_done_at <= to {
            self.cmd_done_at = NEVER;
            self.status |= status::READY;
            self.status &= !status::BUSY;
            self.interrupt_set = true;
            cmd_done = true;
        }
        if self.dma_done_at <= to {
            self.dma_done_at = NEVER;
            dma_done = true;
        }
        (cmd_done, dma_done)
    }

    /// Handles EXI chip-select transitions (`selected == true` starts a new
    /// command; `selected == false` commits pending erase/program operations).
    pub fn set_cs(&mut self, selected: bool, now: Cycle) {
        if !self.present {
            return;
        }
        if selected {
            self.position = 0;
            return;
        }
        let mask = (self.flash.len().saturating_sub(1)) as u32;
        match self.command {
            cmd::SECTOR_ERASE if self.position > 2 && !self.flash.is_empty() => {
                let block_start = ((self.address & mask) as usize) & !(MEMCARD_BLOCK_SIZE - 1);
                let end = (block_start + MEMCARD_BLOCK_SIZE).min(self.flash.len());
                self.flash[block_start..end].fill(0xFF);
                self.dirty_generation = self.dirty_generation.wrapping_add(1);
                self.status |= status::BUSY;
                self.status &= !status::READY;
                self.cmd_done_at = now.saturating_add(CMD_DONE_DELAY_CYCLES);
            }
            cmd::CHIP_ERASE if self.position > 2 && !self.flash.is_empty() => {
                self.flash.fill(0xFF);
                self.dirty_generation = self.dirty_generation.wrapping_add(1);
                self.status &= !status::BUSY;
                self.status |= status::READY;
            }
            cmd::PAGE_PROGRAM if self.position >= 5 && !self.flash.is_empty() => {
                let count = self.position - 5;
                self.status &= !status::BUSY;
                for i in 0..count {
                    let dst = (self.address & mask) as usize;
                    self.flash[dst] = self.programming_buffer[(i as usize) & 0x7F];
                    self.address = (self.address & !0x1FF) | ((self.address + 1) & 0x1FF);
                }
                self.dirty_generation = self.dirty_generation.wrapping_add(1);
                self.cmd_done_at = now.saturating_add(CMD_DONE_DELAY_CYCLES);
            }
            _ => {}
        }
    }

    /// Transfers one byte over the EXI serial shift register.
    pub fn transfer_byte(&mut self, byte: &mut u8) {
        if !self.present {
            *byte = 0xFF;
            return;
        }
        let mask = (self.flash.len().saturating_sub(1)) as u32;
        if self.position == 0 {
            self.command = *byte;
            *byte = 0xFF;
            if self.command == cmd::CLEAR_STATUS {
                self.status &= !(status::PROGRAM_ERROR | status::ERASE_ERROR);
                self.status |= status::READY;
                self.interrupt_set = false;
                self.position = 0;
                return;
            }
            if self.command == cmd::WAKE_UP {
                self.status &= !status::SLEEP;
                self.status |= status::READY;
            } else if self.command == cmd::SLEEP {
                self.status |= status::SLEEP;
            }
        } else {
            match self.command {
                cmd::NINTENDO_ID => {
                    if self.position == 1 {
                        *byte = 0x80;
                    } else {
                        let shift = 24 - (((self.position - 2) & 3) * 8);
                        *byte = (MEMCARD_16MB_EXI_ID >> shift) as u8;
                    }
                }
                cmd::READ_ARRAY => {
                    match self.position {
                        1 => {
                            self.address = u32::from(*byte) << 17;
                            *byte = 0xFF;
                        }
                        2 => self.address |= u32::from(*byte) << 9,
                        3 => self.address |= u32::from(*byte & 0x3) << 7,
                        4 => self.address |= u32::from(*byte & 0x7F),
                        _ => {}
                    }
                    if self.position > 1 && !self.flash.is_empty() {
                        *byte = self.flash[(self.address & mask) as usize];
                        if self.position >= 9 {
                            self.address = (self.address & !0x1FF) | ((self.address + 1) & 0x1FF);
                        }
                    }
                }
                cmd::READ_STATUS => {
                    *byte = self.status;
                }
                cmd::READ_ID => {
                    if self.position == 1 || (self.position & 1) == 0 {
                        *byte = (NINTENDO_FLASH_ID >> 8) as u8;
                    } else {
                        *byte = NINTENDO_FLASH_ID as u8;
                    }
                }
                cmd::SECTOR_ERASE => {
                    match self.position {
                        1 => self.address = u32::from(*byte) << 17,
                        2 => self.address |= u32::from(*byte) << 9,
                        _ => {}
                    }
                    *byte = 0xFF;
                }
                cmd::SET_INTERRUPT => {
                    if self.position == 1 {
                        self.interrupt_switch = *byte;
                    }
                    *byte = 0xFF;
                }
                cmd::PAGE_PROGRAM => {
                    match self.position {
                        1 => self.address = u32::from(*byte) << 17,
                        2 => self.address |= u32::from(*byte) << 9,
                        3 => self.address |= u32::from(*byte & 0x3) << 7,
                        4 => self.address |= u32::from(*byte & 0x7F),
                        _ => {}
                    }
                    if self.position >= 5 {
                        self.programming_buffer[((self.position - 5) & 0x7F) as usize] = *byte;
                    }
                    *byte = 0xFF;
                }
                _ => {
                    *byte = 0xFF;
                }
            }
        }
        self.position = self.position.wrapping_add(1);
    }

    /// Executes an EXI DMA read from flash into MEM1 and schedules delayed TC completion.
    pub fn dma_read(&mut self, mem: &mut dyn DmaMemory, dst_addr: u32, len: u32, now: Cycle) {
        if !self.present || self.flash.is_empty() || len == 0 {
            self.dma_done_at = now.saturating_add(1);
            return;
        }
        let mask = self.flash.len() - 1;
        let start = (self.address as usize) & mask;
        let count = len as usize;
        if start + count <= self.flash.len() {
            mem.write_mem1(dst_addr, &self.flash[start..start + count]);
        } else {
            let first = self.flash.len() - start;
            mem.write_mem1(dst_addr, &self.flash[start..]);
            let rem = (count - first).min(self.flash.len());
            mem.write_mem1(dst_addr.wrapping_add(first as u32), &self.flash[..rem]);
        }
        let delay = (u64::from(len)).saturating_mul(READ_CYCLES_PER_BYTE).max(1);
        self.dma_done_at = now.saturating_add(delay);
    }

    /// Executes an EXI DMA write from MEM1 into flash and schedules delayed TC completion.
    pub fn dma_write(&mut self, mem: &dyn DmaMemory, src_addr: u32, len: u32, now: Cycle) {
        if !self.present || self.flash.is_empty() || len == 0 {
            self.dma_done_at = now.saturating_add(1);
            return;
        }
        let mask = self.flash.len() - 1;
        let start = (self.address as usize) & mask;
        let count = len as usize;
        if start + count <= self.flash.len() {
            mem.read_mem1(src_addr, &mut self.flash[start..start + count]);
        } else {
            let first = self.flash.len() - start;
            mem.read_mem1(src_addr, &mut self.flash[start..]);
            let rem = (count - first).min(self.flash.len());
            mem.read_mem1(src_addr.wrapping_add(first as u32), &mut self.flash[..rem]);
        }
        self.dirty_generation = self.dirty_generation.wrapping_add(1);
        let delay = (u64::from(len)).saturating_mul(WRITE_CYCLES_PER_BYTE).max(1);
        self.dma_done_at = now.saturating_add(delay);
    }
}

impl Stateful for MemoryCard {
    fn state(&mut self, io: &mut StateIo) {
        // Note: 16 MiB flash storage and dirty_generation are intentionally excluded
        // from savestates per Commandment 6 (persisted separately in cards/slot_*.sav).
        self.present.state(io);
        self.interrupt_switch.state(io);
        self.interrupt_set.state(io);
        self.command.state(io);
        self.status.state(io);
        self.position.state(io);
        self.programming_buffer.state(io);
        self.address.state(io);
        self.cmd_done_at.state(io);
        self.dma_done_at.state(io);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formatted_16mb_card_has_valid_header_dir_and_bat_checksums() {
        let img = format_16mb_image(&[0x11; 12], false, 0, 0, 126_230_400);
        assert_eq!(img.len(), MEMCARD_16MB_BYTES);

        // Verify Header checksums.
        let (h_sum, h_inv) = calculate_memcard_checksums(&img[0..0x01FC]);
        assert_eq!(u16::from_be_bytes([img[0x01FC], img[0x01FD]]), h_sum);
        assert_eq!(u16::from_be_bytes([img[0x01FE], img[0x01FF]]), h_inv);
        assert_eq!(u16::from_be_bytes([img[0x22], img[0x23]]), 128);

        // Verify Directory and Backup Directory checksums.
        for block in [1usize, 2] {
            let b = &img[block * MEMCARD_BLOCK_SIZE..(block + 1) * MEMCARD_BLOCK_SIZE];
            let (sum, inv) = calculate_memcard_checksums(&b[0..0x1FFC]);
            assert_eq!(u16::from_be_bytes([b[0x1FFC], b[0x1FFD]]), sum);
            assert_eq!(u16::from_be_bytes([b[0x1FFE], b[0x1FFF]]), inv);
        }

        // Verify BAT and Backup BAT checksums and 2043 free blocks.
        for block in [3usize, 4] {
            let b = &img[block * MEMCARD_BLOCK_SIZE..(block + 1) * MEMCARD_BLOCK_SIZE];
            let (sum, inv) = calculate_memcard_checksums(&b[0x04..MEMCARD_BLOCK_SIZE]);
            assert_eq!(u16::from_be_bytes([b[0x00], b[0x01]]), sum);
            assert_eq!(u16::from_be_bytes([b[0x02], b[0x03]]), inv);
            assert_eq!(u16::from_be_bytes([b[0x06], b[0x07]]), 2043);
        }
    }

    #[test]
    fn memcard_page_program_read_and_sector_erase_bump_generation() {
        let mut card = MemoryCard::new_formatted_16mb(false, 0, 0, 126_230_400);
        assert_eq!(card.dirty_generation(), 0);

        // Query Nintendo ID (0x00 -> dummy 0x80, then 0x0000_0080).
        card.set_cs(true, 0);
        let mut req = [cmd::NINTENDO_ID, 0, 0, 0, 0, 0];
        for b in &mut req {
            card.transfer_byte(b);
        }
        assert_eq!(req[1..6], [0x80, 0x00, 0x00, 0x00, 0x80]);
        card.set_cs(false, 10);

        // Enable command-done interrupt.
        card.set_cs(true, 20);
        for mut b in [cmd::SET_INTERRUPT, 1] {
            card.transfer_byte(&mut b);
        }
        card.set_cs(false, 30);

        // Program 4 bytes at sector 5 (address = 5 * 0x2000 = 0xA000 -> AD1=0, AD2=0x50, AD3=0, BA=0).
        card.set_cs(true, 100);
        for mut b in [cmd::PAGE_PROGRAM, 0x00, 0x50, 0x00, 0x00, 0xDE, 0xAD, 0xBE, 0xEF] {
            card.transfer_byte(&mut b);
        }
        card.set_cs(false, 100);
        assert_eq!(card.dirty_generation(), 1);
        assert_eq!(card.catch_up(5_100), (true, false));
        assert!(card.is_interrupt_set());

        // Read back via ReadArray (0x52, 4 addr bytes, 4 dummy bytes, then data).
        card.set_cs(true, 6_000);
        let mut read_seq = [cmd::READ_ARRAY, 0x00, 0x50, 0x00, 0x00, 0, 0, 0, 0, 0, 0, 0, 0];
        for b in &mut read_seq {
            card.transfer_byte(b);
        }
        assert_eq!(&read_seq[9..13], &[0xDE, 0xAD, 0xBE, 0xEF]);
        card.set_cs(false, 6_100);

        // Sector erase block 5 (0xF1, AD1=0, AD2=0x50).
        card.set_cs(true, 7_000);
        for mut b in [cmd::SECTOR_ERASE, 0x00, 0x50] {
            card.transfer_byte(&mut b);
        }
        card.set_cs(false, 7_000);
        assert_eq!(card.dirty_generation(), 2);
        assert_eq!(card.data().unwrap()[0xA000..0xA004], [0xFF, 0xFF, 0xFF, 0xFF]);
    }
}
