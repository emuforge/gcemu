//! Flipper Expansion Interface (EXI, `0x0C00_6800`).
//!
//! Manages EXI channels 0, 1, and 2 with immediate and DMA transfers against
//! MEM1, `PiIrq::EXI` interrupt aggregation (`EXIINT`, `TCINT`, `EXTINT`),
//! built-in 16 MiB GameCube Memory Cards on Slot A (Ch0 Dev0) and Slot B
//! (Ch1 Dev0), and the [`ExiDevice`] trait allowing `gc-ipl` (MaskROM, SRAM,
//! RTC, UART) to attach cleanly to Channel 0 Device 1 without cross-crate
//! coupling.

use forge_state::{StateIo, Stateful};
use gc_types::{Cycle, DmaMemory, NEVER};

use crate::memcard::MemoryCard;

/// Register stride per EXI channel (5 x 32-bit registers = `0x14` bytes).
pub const EXI_CHANNEL_STRIDE: u32 = 0x14;

/// EXI per-channel register offsets relative to `channel_id * 0x14`.
pub mod reg {
    /// Channel Parameter / Status Register (`0x00`).
    pub const CSR: u32 = 0x00;
    /// DMA Memory Address Register (`0x04`).
    pub const MAR: u32 = 0x04;
    /// DMA Transfer Length Register (`0x08`).
    pub const LENGTH: u32 = 0x08;
    /// Control Register (`0x0C`).
    pub const CR: u32 = 0x0C;
    /// Immediate Data Register (`0x10`).
    pub const DATA: u32 = 0x10;
}

/// Bitmasks for `EXI_CSR` (`0x00`).
pub mod csr {
    /// EXI device interrupt mask (`bit 0`).
    pub const EXIINTMASK: u32 = 1 << 0;
    /// EXI device interrupt status (`bit 1`, W1C).
    pub const EXIINT: u32 = 1 << 1;
    /// Transfer complete interrupt mask (`bit 2`).
    pub const TCINTMASK: u32 = 1 << 2;
    /// Transfer complete interrupt status (`bit 3`, W1C).
    pub const TCINT: u32 = 1 << 3;
    /// Clock frequency select (`bits 4..6`).
    pub const CLK_MASK: u32 = 0x7 << 4;
    /// Chip select bitmask (`bits 7..9`: `1` = Dev0, `2` = Dev1, `4` = Dev2).
    pub const CS_SHIFT: u32 = 7;
    /// Chip select mask (`bits 7..9`).
    pub const CS_MASK: u32 = 0x7 << 7;
    /// External device insert/remove interrupt mask (`bit 10`, Ch0/Ch1 only).
    pub const EXTINTMASK: u32 = 1 << 10;
    /// External device insert/remove interrupt status (`bit 11`, W1C, Ch0/Ch1 only).
    pub const EXTINT: u32 = 1 << 11;
    /// External device present live status (`bit 12`, read-only, Ch0/Ch1 only).
    pub const EXT: u32 = 1 << 12;
    /// IPL MaskROM disable (`bit 13`, Ch0 only).
    pub const ROMDIS: u32 = 1 << 13;
}

/// External EXI peripheral device trait (implemented by `gc-ipl` for Channel 0
/// Device 1 MaskROM/SRAM/RTC).
pub trait ExiDevice: Send {
    /// Returns true if the device is physically present.
    fn is_present(&self) -> bool {
        true
    }

    /// Notifies the device of a chip-select edge (`selected == true` asserts CS).
    fn set_cs(&mut self, _selected: bool) {}

    /// Transfers one byte over the EXI shift register.
    fn transfer_byte(&mut self, byte: &mut u8);

    /// Performs a 1..=4 byte immediate read (big-endian MSB-first).
    fn imm_read(&mut self, len: u32) -> u32 {
        let mut out = 0u32;
        for pos in 0..len.min(4) {
            let mut b = 0u8;
            self.transfer_byte(&mut b);
            out |= u32::from(b) << (24 - pos * 8);
        }
        out
    }

    /// Performs a 1..=4 byte immediate write (big-endian MSB-first).
    fn imm_write(&mut self, mut data: u32, len: u32) {
        for _ in 0..len.min(4) {
            let mut b = (data >> 24) as u8;
            self.transfer_byte(&mut b);
            data <<= 8;
        }
    }

    /// Performs a 1..=4 byte simultaneous immediate read/write.
    fn imm_read_write(&mut self, data: &mut u32, len: u32) {
        let mut out = 0u32;
        let mut src = *data;
        for pos in 0..len.min(4) {
            let mut b = (src >> 24) as u8;
            self.transfer_byte(&mut b);
            out |= u32::from(b) << (24 - pos * 8);
            src <<= 8;
        }
        *data = out;
    }

    /// Executes a DMA read from device into MEM1.
    fn dma_read(&mut self, mem: &mut dyn DmaMemory, addr: u32, len: u32) {
        let mut buf = [0u8; 256];
        let mut offset = 0u32;
        while offset < len {
            let chunk = ((len - offset) as usize).min(buf.len());
            for byte in &mut buf[..chunk] {
                *byte = 0;
                self.transfer_byte(byte);
            }
            mem.write_mem1(addr.wrapping_add(offset), &buf[..chunk]);
            offset += chunk as u32;
        }
    }

    /// Executes a DMA write from MEM1 into device.
    fn dma_write(&mut self, mem: &dyn DmaMemory, addr: u32, len: u32) {
        let mut buf = [0u8; 256];
        let mut offset = 0u32;
        while offset < len {
            let chunk = ((len - offset) as usize).min(buf.len());
            mem.read_mem1(addr.wrapping_add(offset), &mut buf[..chunk]);
            for byte in &mut buf[..chunk] {
                self.transfer_byte(byte);
            }
            offset += chunk as u32;
        }
    }

    /// Returns true if the device is asserting its EXI interrupt pin.
    fn is_interrupt_set(&self) -> bool {
        false
    }
}

/// Register state for one of the three EXI channels (`0..3`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ExiChannel {
    /// Channel Parameter / Status Register (`0x00`).
    pub csr: u32,
    /// DMA Memory Address Register (`0x04`).
    pub mar: u32,
    /// DMA Transfer Length Register (`0x08`).
    pub length: u32,
    /// Control Register (`0x0C`).
    pub cr: u32,
    /// Immediate Data Register (`0x10`).
    pub data: u32,
}

impl ExiChannel {
    /// Creates a powered-on EXI channel (`channel_id` = `0`, `1`, or `2`).
    #[must_use]
    pub const fn new(channel_id: usize) -> Self {
        let mut csr = 0;
        if channel_id == 0 || channel_id == 1 {
            csr |= csr::EXTINT;
        }
        if channel_id == 1 {
            csr |= 1 << csr::CS_SHIFT;
        }
        Self { csr, mar: 0, length: 0, cr: 0, data: 0 }
    }

    /// Returns the active chip-select 3-bit mask (`1`, `2`, or `4`).
    #[inline]
    #[must_use]
    pub const fn chip_select(&self) -> u8 {
        ((self.csr & csr::CS_MASK) >> csr::CS_SHIFT) as u8
    }

    /// Returns true if any enabled interrupt bit is active on this channel.
    #[inline]
    #[must_use]
    pub const fn irq_pending(&self) -> bool {
        let exi = (self.csr & csr::EXIINT) != 0 && (self.csr & csr::EXIINTMASK) != 0;
        let tc = (self.csr & csr::TCINT) != 0 && (self.csr & csr::TCINTMASK) != 0;
        let ext = (self.csr & csr::EXTINT) != 0 && (self.csr & csr::EXTINTMASK) != 0;
        exi || tc || ext
    }
}

impl Stateful for ExiChannel {
    fn state(&mut self, io: &mut StateIo) {
        self.csr.state(io);
        self.mar.state(io);
        self.length.state(io);
        self.cr.state(io);
        self.data.state(io);
    }
}

/// Flipper Expansion Interface (`0x0C00_6800`) owning all 3 channels and Memory
/// Card Slots A & B.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpansionInterface {
    /// EXI channels 0, 1, and 2.
    pub channels: [ExiChannel; 3],
    /// Memory Card Slot A (Ch0 Dev0) and Slot B (Ch1 Dev0).
    pub memcards: [MemoryCard; 2],
}

impl Default for ExpansionInterface {
    fn default() -> Self {
        Self::new()
    }
}

impl ExpansionInterface {
    /// Creates a powered-on Expansion Interface with empty memory card slots.
    #[must_use]
    pub fn new() -> Self {
        Self {
            channels: [ExiChannel::new(0), ExiChannel::new(1), ExiChannel::new(2)],
            memcards: [MemoryCard::empty_unplugged(), MemoryCard::empty_unplugged()],
        }
    }

    /// Resets EXI channel registers while preserving plugged-in memory card flash images.
    pub fn reset(&mut self) {
        self.channels = [ExiChannel::new(0), ExiChannel::new(1), ExiChannel::new(2)];
        for card in &mut self.memcards {
            card.position = 0;
            card.interrupt_set = false;
            card.cmd_done_at = NEVER;
            card.dma_done_at = NEVER;
        }
    }

    /// Plugs a memory card into slot `slot` (`0` = Slot A, `1` = Slot B) and raises `EXTINT`.
    pub fn insert_memcard(&mut self, slot: usize, card: MemoryCard) {
        if slot < 2 {
            self.memcards[slot] = card;
            self.channels[slot].csr |= csr::EXTINT;
        }
    }

    /// Removes the memory card from slot `slot` (`0` = Slot A, `1` = Slot B) and raises `EXTINT`.
    pub fn remove_memcard(&mut self, slot: usize) {
        if slot < 2 {
            self.memcards[slot] = MemoryCard::empty_unplugged();
            self.channels[slot].csr |= csr::EXTINT;
        }
    }

    /// Returns the earliest scheduled Memory Card event across Slots A and B.
    #[must_use]
    pub const fn next_event(&self) -> Cycle {
        let a = self.memcards[0].next_event();
        let b = self.memcards[1].next_event();
        if a < b { a } else { b }
    }

    /// Advances delayed Memory Card command/DMA completions up to `to`.
    pub fn catch_up(&mut self, to: Cycle) {
        for slot in 0..2 {
            let (cmd_done, dma_done) = self.memcards[slot].catch_up(to);
            if cmd_done && self.memcards[slot].is_interrupt_set() {
                self.channels[slot].csr |= csr::EXIINT;
            }
            if dma_done {
                self.channels[slot].csr |= csr::TCINT;
            }
        }
    }

    /// Evaluates aggregated `PiIrq::EXI` status across all 3 channels and devices.
    #[must_use]
    pub fn irq_pending(&mut self, ipl_device: Option<&(dyn ExiDevice + '_)>) -> bool {
        let mut any = false;
        for ch in 0..3 {
            if ch < 2 && self.memcards[ch].is_interrupt_set() {
                self.channels[ch].csr |= csr::EXIINT;
            } else if ch == 0
                && self.channels[0].chip_select() == 2
                && ipl_device.is_some_and(ExiDevice::is_interrupt_set)
            {
                self.channels[0].csr |= csr::EXIINT;
            }
            if self.channels[ch].irq_pending() {
                any = true;
            }
        }
        any
    }

    /// Reads a 32-bit EXI register at byte offset `offset` from `0x0C00_6800`.
    pub fn read32(&mut self, offset: u32) -> u32 {
        let off = offset & 0xFFFC;
        let ch = (off / EXI_CHANNEL_STRIDE) as usize;
        if ch >= 3 {
            return 0;
        }
        let reg_off = off % EXI_CHANNEL_STRIDE;
        match reg_off {
            reg::CSR => {
                if ch == 2 {
                    self.channels[ch].csr &= !csr::EXT;
                } else if self.memcards[ch].present {
                    self.channels[ch].csr |= csr::EXT;
                } else {
                    self.channels[ch].csr &= !csr::EXT;
                }
                self.channels[ch].csr
            }
            reg::MAR => self.channels[ch].mar,
            reg::LENGTH => self.channels[ch].length,
            reg::CR => self.channels[ch].cr,
            reg::DATA => self.channels[ch].data,
            _ => 0,
        }
    }

    /// Writes a 32-bit EXI register at byte offset `offset` from `0x0C00_6800`.
    pub fn write32(
        &mut self,
        offset: u32,
        val: u32,
        now: Cycle,
        mem: &mut dyn DmaMemory,
        ipl_device: Option<&mut (dyn ExiDevice + '_)>,
    ) {
        let off = offset & 0xFFFC;
        let ch = (off / EXI_CHANNEL_STRIDE) as usize;
        if ch >= 3 {
            return;
        }
        let reg_off = off % EXI_CHANNEL_STRIDE;
        match reg_off {
            reg::CSR => self.write_csr(ch, val, now, ipl_device),
            reg::MAR => self.channels[ch].mar = val,
            reg::LENGTH => self.channels[ch].length = val,
            reg::CR => self.write_cr(ch, val, now, mem, ipl_device),
            reg::DATA => self.channels[ch].data = val,
            _ => {}
        }
    }

    fn write_csr(
        &mut self,
        ch: usize,
        val: u32,
        now: Cycle,
        ipl_device: Option<&mut (dyn ExiDevice + '_)>,
    ) {
        let old_cs = self.channels[ch].chip_select();
        let new_cs = ((val & csr::CS_MASK) >> csr::CS_SHIFT) as u8;

        // Update interrupt masks & clock.
        let mut next = self.channels[ch].csr;
        next = (next & !(csr::EXIINTMASK | csr::TCINTMASK | csr::CLK_MASK | csr::CS_MASK))
            | (val & (csr::EXIINTMASK | csr::TCINTMASK | csr::CLK_MASK | csr::CS_MASK));

        // Write-1-to-clear interrupt flags.
        if (val & csr::EXIINT) != 0 {
            next &= !csr::EXIINT;
        }
        if (val & csr::TCINT) != 0 {
            next &= !csr::TCINT;
        }
        if ch < 2 {
            next = (next & !csr::EXTINTMASK) | (val & csr::EXTINTMASK);
            if (val & csr::EXTINT) != 0 {
                next &= !csr::EXTINT;
            }
        }
        if ch == 0 {
            next = (next & !csr::ROMDIS) | (val & csr::ROMDIS);
        }
        self.channels[ch].csr = next;

        // Notify toggled chip-select device(s).
        let changed = old_cs ^ new_cs;
        if (changed & 1) != 0 && ch < 2 {
            self.memcards[ch].set_cs((new_cs & 1) != 0, now);
        }
        if (changed & 2) != 0
            && ch == 0
            && let Some(ipl) = ipl_device
        {
            ipl.set_cs((new_cs & 2) != 0);
        }
    }

    fn write_cr(
        &mut self,
        ch: usize,
        val: u32,
        now: Cycle,
        mem: &mut dyn DmaMemory,
        ipl_device: Option<&mut (dyn ExiDevice + '_)>,
    ) {
        self.channels[ch].cr = val;
        if (val & 1) == 0 {
            return;
        }

        let cs = self.channels[ch].chip_select();
        let is_dma = (val & (1 << 1)) != 0;
        let rw = (val >> 2) & 0x3;
        let tlen = ((val >> 4) & 0x3) + 1;
        let mar = self.channels[ch].mar;
        let dma_len = self.channels[ch].length;
        let mut delayed_tc = false;

        match (ch, cs) {
            (0 | 1, 1) if self.memcards[ch].present => {
                // Match Dolphin `EXI_Channel.cpp` (`CEXIMemoryCard::UseDelayedTransferCompletion`):
                // Memory cards suppress immediate `TCINT` on IMM transfers and only assert `TCINT`
                // when scheduled DMA transfers complete. Asserting `TCINT` on IMM leaves a stale
                // `TCINT` flag latched when Nintendo SDK `EXIDma` later enables `TCINTMASK`
                // (without clearing W1C status bits), causing a spurious transfer-complete IRQ
                // before the DMA transfer runs.
                delayed_tc = true;
                let card = &mut self.memcards[ch];
                if !is_dma {
                    match rw {
                        0 => {
                            let mut out = 0u32;
                            for pos in 0..tlen {
                                let mut b = 0u8;
                                card.transfer_byte(&mut b);
                                out |= u32::from(b) << (24 - pos * 8);
                            }
                            self.channels[ch].data = out;
                        }
                        1 => {
                            let mut src = self.channels[ch].data;
                            for _ in 0..tlen {
                                let mut b = (src >> 24) as u8;
                                card.transfer_byte(&mut b);
                                src <<= 8;
                            }
                        }
                        2 => {
                            let mut src = self.channels[ch].data;
                            let mut out = 0u32;
                            for pos in 0..tlen {
                                let mut b = (src >> 24) as u8;
                                card.transfer_byte(&mut b);
                                out |= u32::from(b) << (24 - pos * 8);
                                src <<= 8;
                            }
                            self.channels[ch].data = out;
                        }
                        _ => {}
                    }
                } else {
                    match rw {
                        0 => card.dma_read(mem, mar, dma_len, now),
                        1 => card.dma_write(mem, mar, dma_len, now),
                        _ => delayed_tc = false,
                    }
                }
            }
            (0, 2) => {
                if let Some(ipl) = ipl_device {
                    if !is_dma {
                        match rw {
                            0 => self.channels[0].data = ipl.imm_read(tlen),
                            1 => ipl.imm_write(self.channels[0].data, tlen),
                            2 => ipl.imm_read_write(&mut self.channels[0].data, tlen),
                            _ => {}
                        }
                    } else {
                        match rw {
                            0 => ipl.dma_read(mem, mar, dma_len),
                            1 => ipl.dma_write(mem, mar, dma_len),
                            _ => {}
                        }
                    }
                } else if !is_dma && rw == 0 {
                    self.channels[0].data = 0xFFFF_FFFF;
                }
            }
            _ => {
                // Unpopulated chip select returns all-ones on immediate reads.
                if !is_dma && rw == 0 {
                    self.channels[ch].data = 0xFFFF_FFFF;
                }
            }
        }

        // Clear TSTART.
        self.channels[ch].cr &= !1;
        if !delayed_tc {
            self.channels[ch].csr |= csr::TCINT;
        }
    }
}

impl Stateful for ExpansionInterface {
    fn state(&mut self, io: &mut StateIo) {
        self.channels.state(io);
        self.memcards.state(io);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TestMem {
        mem1: Vec<u8>,
    }

    impl DmaMemory for TestMem {
        fn read_mem1(&self, addr: u32, dst: &mut [u8]) {
            let start = addr as usize;
            dst.copy_from_slice(&self.mem1[start..start + dst.len()]);
        }

        fn write_mem1(&mut self, addr: u32, src: &[u8]) {
            let start = addr as usize;
            self.mem1[start..start + src.len()].copy_from_slice(src);
        }

        fn read_aram(&self, _addr: u32, _dst: &mut [u8]) {}
        fn write_aram(&mut self, _addr: u32, _src: &[u8]) {}
    }

    #[test]
    fn exi_dma_write_and_read_round_trip_on_slot_a_memcard() {
        let mut exi = ExpansionInterface::new();
        exi.insert_memcard(0, MemoryCard::new_formatted_16mb(false, 0, 0, 126_230_400));
        let mut mem = TestMem { mem1: vec![0u8; 0x20000] };

        // Write pattern into MEM1 at 0x1000.
        let payload = [0x12u8, 0x34, 0x56, 0x78, 0x9A, 0xBC, 0xDE, 0xF0];
        mem.mem1[0x1000..0x1008].copy_from_slice(&payload);

        // Select Slot A (Ch0 Dev0, CS=1) with TCINTMASK enabled.
        exi.write32(reg::CSR, (1 << csr::CS_SHIFT) | csr::TCINTMASK, 0, &mut mem, None);
        assert_ne!(exi.read32(reg::CSR) & csr::EXT, 0);

        // Send PAGE_PROGRAM command (0xF2) + address 0x00A000 (AD1=0, AD2=0x50, AD3=0, BA=0).
        exi.write32(reg::DATA, 0xF200_5000, 10, &mut mem, None);
        exi.write32(reg::CR, 1 | (1 << 2) | (3 << 4), 10, &mut mem, None); // 4-byte imm write
        exi.write32(reg::DATA, 0x0000_0000, 20, &mut mem, None);
        exi.write32(reg::CR, 1 | (1 << 2), 20, &mut mem, None); // 1-byte imm write (BA=0)
        // Immediate transfers on a Memory Card must NOT assert TCINT (matching Dolphin
        // `CEXIMemoryCard::UseDelayedTransferCompletion`), otherwise EXIDma gets a
        // premature TC interrupt as soon as TCINTMASK is enabled.
        assert_eq!(exi.read32(reg::CSR) & csr::TCINT, 0);
        assert!(!exi.irq_pending(None));

        // DMA write 8 bytes from MEM1 0x1000 to Memory Card flash.
        exi.write32(reg::MAR, 0x1000, 30, &mut mem, None);
        exi.write32(reg::LENGTH, 8, 30, &mut mem, None);
        exi.write32(reg::CR, 1 | (1 << 1) | (1 << 2), 30, &mut mem, None); // DMA write
        assert_eq!(exi.memcards[0].dirty_generation(), 1);

        // Wait for delayed DMA TC completion.
        let done_at = exi.next_event();
        assert_ne!(done_at, NEVER);
        exi.catch_up(done_at);
        assert!(exi.irq_pending(None));

        // Deselect, reselect, and DMA read 8 bytes back into MEM1 0x2000.
        exi.write32(reg::CSR, csr::TCINT, done_at + 10, &mut mem, None);
        exi.write32(reg::CSR, (1 << csr::CS_SHIFT) | csr::TCINTMASK, done_at + 20, &mut mem, None);
        exi.write32(reg::DATA, 0x5200_5000, done_at + 30, &mut mem, None);
        exi.write32(reg::CR, 1 | (1 << 2) | (3 << 4), done_at + 30, &mut mem, None);
        exi.write32(reg::DATA, 0x0000_0000, done_at + 40, &mut mem, None);
        exi.write32(reg::CR, 1 | (1 << 2), done_at + 40, &mut mem, None);

        exi.write32(reg::MAR, 0x2000, done_at + 50, &mut mem, None);
        exi.write32(reg::LENGTH, 8, done_at + 50, &mut mem, None);
        exi.write32(reg::CR, 1 | (1 << 1), done_at + 50, &mut mem, None); // DMA read
        let rd_done = exi.next_event();
        exi.catch_up(rd_done);

        assert_eq!(&mem.mem1[0x2000..0x2008], &payload);
    }
}
