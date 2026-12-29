//! Flipper Memory Interface (MI, `0x0C00_4000`).
//!
//! Tracks the four protected MEM1 page regions, protection access modes,
//! MI interrupt mask/flag registers, violation address, and 10 hardware
//! performance counter timers.

use forge_state::{StateIo, Stateful};

/// MI register offsets relative to `0x0C00_4000`.
pub mod reg {
    /// Region 0 first page (`0x000`).
    pub const REGION0_FIRST: u32 = 0x000;
    /// Region 3 last page (`0x00E`).
    pub const REGION3_LAST: u32 = 0x00E;
    /// Protection type for regions 0..3 (2 bits each, `0x010`).
    pub const PROT_TYPE: u32 = 0x010;
    /// MI interrupt mask (`0x01C`).
    pub const IRQ_MASK: u32 = 0x01C;
    /// MI interrupt flag (`0x01E`).
    pub const IRQ_FLAG: u32 = 0x01E;
    /// Unknown register 1 (`0x020`).
    pub const UNKNOWN1: u32 = 0x020;
    /// Protected address upper half (`0x022`, named `MI_PROT_ADDR_LO` in YAGCD).
    pub const PROT_ADDR_HI: u32 = 0x022;
    /// Protected address lower half (`0x024`, named `MI_PROT_ADDR_HI` in YAGCD).
    pub const PROT_ADDR_LO: u32 = 0x024;
    /// First performance counter upper half (`0x032`).
    pub const TIMER0_HI: u32 = 0x032;
    /// Last performance counter lower half (`0x058`).
    pub const TIMER9_LO: u32 = 0x058;
    /// Unknown register 2 (`0x05A`).
    pub const UNKNOWN2: u32 = 0x05A;
}

/// One of four hardware-protected MEM1 page ranges.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MiRegion {
    /// Inclusive starting 1 KiB MEM1 page index.
    pub first_page: u16,
    /// Inclusive ending 1 KiB MEM1 page index.
    pub last_page: u16,
}

impl Stateful for MiRegion {
    fn state(&mut self, io: &mut StateIo) {
        self.first_page.state(io);
        self.last_page.state(io);
    }
}

/// Flipper Memory Interface register file (`0x0C00_4000`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MemoryInterface {
    /// Protected memory regions 0..3.
    pub regions: [MiRegion; 4],
    /// Protection mode per region (`0` = none, `1` = read, `2` = write, `3` = RW).
    pub prot_type: u16,
    /// Interrupt enable mask (`0x01C`).
    pub irq_mask: u16,
    /// Interrupt status flags (`0x01E`).
    pub irq_flag: u16,
    /// Reserved / unknown register (`0x020`).
    pub unknown1: u16,
    /// Last protection-fault physical address (`0x022`/`0x024`).
    pub prot_addr: u32,
    /// Ten 32-bit MI performance timers (`0x032..=0x058`).
    pub timers: [u32; 10],
    /// Reserved / unknown register (`0x05A`).
    pub unknown2: u16,
}

impl MemoryInterface {
    /// Creates a zeroed Memory Interface.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            regions: [MiRegion { first_page: 0, last_page: 0 }; 4],
            prot_type: 0,
            irq_mask: 0,
            irq_flag: 0,
            unknown1: 0,
            prot_addr: 0,
            timers: [0; 10],
            unknown2: 0,
        }
    }

    /// Resets all MI registers to zero.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Returns true if any enabled MI protection interrupt flag is asserted.
    #[inline]
    #[must_use]
    pub const fn irq_pending(&self) -> bool {
        (self.irq_flag & self.irq_mask & 0x001F) != 0
    }

    /// Reads a 16-bit MI register at offset `offset`.
    #[must_use]
    pub fn read16(&self, offset: u32) -> u16 {
        let off = offset & 0xFFFE;
        match off {
            reg::REGION0_FIRST..=reg::REGION3_LAST => {
                let idx = (off / 4) as usize;
                if (off & 2) == 0 {
                    self.regions[idx].first_page
                } else {
                    self.regions[idx].last_page
                }
            }
            reg::PROT_TYPE => self.prot_type,
            reg::IRQ_MASK => self.irq_mask,
            reg::IRQ_FLAG => self.irq_flag,
            reg::UNKNOWN1 => self.unknown1,
            reg::PROT_ADDR_HI => (self.prot_addr >> 16) as u16,
            reg::PROT_ADDR_LO => self.prot_addr as u16,
            reg::TIMER0_HI..=reg::TIMER9_LO => {
                let rel = off - reg::TIMER0_HI;
                let idx = (rel / 4) as usize;
                if (rel & 2) == 0 {
                    (self.timers[idx] >> 16) as u16
                } else {
                    self.timers[idx] as u16
                }
            }
            reg::UNKNOWN2 => self.unknown2,
            _ => 0,
        }
    }

    /// Writes a 16-bit MI register at offset `offset`.
    pub fn write16(&mut self, offset: u32, val: u16) {
        let off = offset & 0xFFFE;
        match off {
            reg::REGION0_FIRST..=reg::REGION3_LAST => {
                let idx = (off / 4) as usize;
                if (off & 2) == 0 {
                    self.regions[idx].first_page = val;
                } else {
                    self.regions[idx].last_page = val;
                }
            }
            reg::PROT_TYPE => self.prot_type = val,
            reg::IRQ_MASK => self.irq_mask = val,
            reg::IRQ_FLAG => self.irq_flag &= !val,
            reg::UNKNOWN1 => self.unknown1 = val,
            reg::PROT_ADDR_HI => {
                self.prot_addr = (self.prot_addr & 0x0000_FFFF) | (u32::from(val) << 16);
            }
            reg::PROT_ADDR_LO => {
                self.prot_addr = (self.prot_addr & 0xFFFF_0000) | u32::from(val);
            }
            reg::TIMER0_HI..=reg::TIMER9_LO => {
                let rel = off - reg::TIMER0_HI;
                let idx = (rel / 4) as usize;
                if (rel & 2) == 0 {
                    self.timers[idx] = (self.timers[idx] & 0x0000_FFFF) | (u32::from(val) << 16);
                } else {
                    self.timers[idx] = (self.timers[idx] & 0xFFFF_0000) | u32::from(val);
                }
            }
            reg::UNKNOWN2 => self.unknown2 = val,
            _ => {}
        }
    }

    /// Reads a 32-bit MI register by splitting into two big-endian 16-bit reads.
    #[must_use]
    pub fn read32(&self, offset: u32) -> u32 {
        let hi = u32::from(self.read16(offset));
        let lo = u32::from(self.read16(offset + 2));
        (hi << 16) | lo
    }

    /// Writes a 32-bit MI register by splitting into two big-endian 16-bit writes.
    pub fn write32(&mut self, offset: u32, val: u32) {
        self.write16(offset, (val >> 16) as u16);
        self.write16(offset + 2, val as u16);
    }
}

impl Stateful for MemoryInterface {
    fn state(&mut self, io: &mut StateIo) {
        self.regions.state(io);
        self.prot_type.state(io);
        self.irq_mask.state(io);
        self.irq_flag.state(io);
        self.unknown1.state(io);
        self.prot_addr.state(io);
        self.timers.state(io);
        self.unknown2.state(io);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mi_regions_timers_and_irq_mask_round_trip() {
        let mut mi = MemoryInterface::new();
        mi.write32(reg::REGION0_FIRST, 0x0010_0020);
        assert_eq!(mi.regions[0].first_page, 0x0010);
        assert_eq!(mi.regions[0].last_page, 0x0020);

        mi.write32(reg::TIMER0_HI, 0xDEAD_BEEF);
        assert_eq!(mi.read32(reg::TIMER0_HI), 0xDEAD_BEEF);

        mi.write16(reg::IRQ_MASK, 0x0001);
        assert!(!mi.irq_pending());
        // Writing 1 to IRQ_FLAG clears pending flag bits (W1C) without raising a spurious IRQ.
        mi.write16(reg::IRQ_FLAG, 0x0001);
        assert!(!mi.irq_pending());
        mi.irq_flag = 0x0001;
        assert!(mi.irq_pending());
        mi.write16(reg::IRQ_FLAG, 0x0001);
        assert!(!mi.irq_pending());
    }
}
