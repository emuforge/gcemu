//! Flipper Processor Interface (PI, `0x0C00_3000`).
//!
//! Aggregates peripheral interrupt lines onto the Gekko external interrupt pin,
//! exposes the GX CPU FIFO pointer registers, reset control, and Flipper
//! hardware revision (`FLIPPER_REV_C = 0x2465_00B1`).

use forge_state::{StateIo, Stateful};
use gc_types::{IrqLine, PiIrq};

/// Retail GameCube Flipper Rev C hardware ID returned at `PI_FLIPPER_REV` (`0x2C`).
pub const FLIPPER_REV_C: u32 = 0x2465_00B1;

/// Standard retail GameCube console type value (`0x0000_0001`).
pub const RETAIL_CONSOLE_TYPE: u32 = 0x0000_0001;

/// Physical address mask for GameCube PI/CP FIFO pointers (32-byte aligned, 24 MiB window).
const PI_FIFO_ADDR_MASK: u32 = 0x03FF_FFE0;

/// PI register offsets relative to `0x0C00_3000`.
pub mod reg {
    /// Interrupt Cause (`0x00`, write-1-to-clear maskable bits).
    pub const INTERRUPT_CAUSE: u32 = 0x00;
    /// Interrupt Mask (`0x04`, RW).
    pub const INTERRUPT_MASK: u32 = 0x04;
    /// CPU GX FIFO base physical address (`0x0C`).
    pub const FIFO_BASE: u32 = 0x0C;
    /// CPU GX FIFO end physical address (`0x10`).
    pub const FIFO_END: u32 = 0x10;
    /// CPU GX FIFO write pointer (`0x14`).
    pub const FIFO_WPTR: u32 = 0x14;
    /// CPU GX FIFO reset (`0x18`, write bit 0).
    pub const FIFO_RESET: u32 = 0x18;
    /// PI error cause (`0x1C`, 3 bits).
    pub const ERROR_CAUSE: u32 = 0x1C;
    /// PI error address (`0x20`, read-only).
    pub const ERROR_ADDRESS: u32 = 0x20;
    /// Reset control / reset code (`0x24`).
    pub const RESET_CODE: u32 = 0x24;
    /// Hardware unknown / misc register (`0x28`, default `0x0000_01FF`).
    pub const UNKNOWN: u32 = 0x28;
    /// Flipper hardware revision ID (`0x2C`, read-only).
    pub const FLIPPER_REV: u32 = 0x2C;
    /// Flipper bus signal strength (`0x30`, default `0x0249_2492`).
    pub const FLIPPER_BUS_STRENGTH: u32 = 0x30;
}

/// Side effect signaled to the bus when a PI write triggers a subsystem action.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PiAction {
    /// No external side effect.
    None,
    /// Software wrote bit 0 of `PI_FIFO_RESET` (`GXAbortFrame`).
    ResetFifo,
    /// Software cleared bit 2 of `PI_RESET_CODE` to reset the DVD drive.
    ResetDvdDrive,
}

/// Flipper Processor Interface state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProcessorInterface {
    /// `PI_INTERRUPT_CAUSE` (`0x00`).
    pub cause: u32,
    /// `PI_INTERRUPT_MASK` (`0x04`).
    pub mask: u32,
    /// `PI_FIFO_BASE` (`0x0C`).
    pub fifo_base: u32,
    /// `PI_FIFO_END` (`0x10`).
    pub fifo_end: u32,
    /// `PI_FIFO_WPTR` (`0x14`).
    pub fifo_wptr: u32,
    /// `PI_ERROR_CAUSE` (`0x1C`).
    pub error_cause: u32,
    /// `PI_ERROR_ADDRESS` (`0x20`).
    pub error_address: u32,
    /// `PI_RESET_CODE` (`0x24`).
    pub reset_code: u32,
    /// `PI_UNKNOWN` (`0x28`).
    pub unknown: u32,
    /// `PI_FLIPPER_BUS_STRENGTH` (`0x30`).
    pub flipper_bus_strength: u32,
    /// Retail hardware revision returned by `PI_FLIPPER_REV` (`0x2C`).
    pub flipper_rev: u32,
}

impl Default for ProcessorInterface {
    fn default() -> Self {
        Self::new()
    }
}

impl ProcessorInterface {
    /// Creates a powered-on Processor Interface for a retail GameCube.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            cause: PiIrq::RST_BUTTON | PiIrq::VI,
            mask: 0,
            fifo_base: 0,
            fifo_end: 0,
            fifo_wptr: 0,
            error_cause: 0,
            error_address: 0,
            reset_code: 0,
            unknown: 0x0000_01FF,
            flipper_bus_strength: 0x0249_2492,
            flipper_rev: FLIPPER_REV_C,
        }
    }

    /// Resets all PI registers to power-on state.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Updates the live hardware reset button state (`pressed == true` clears
    /// bit 16 and asserts `PiIrq::RSW`).
    pub fn set_reset_button_pressed(&mut self, pressed: bool) {
        if pressed {
            self.cause &= !PiIrq::RST_BUTTON;
            self.cause |= PiIrq::RSW;
        } else {
            self.cause |= PiIrq::RST_BUTTON;
        }
    }

    /// Advances `PI_FIFO_WPTR` by 32 bytes (wrapping from `fifo_end` back to
    /// `fifo_base` and setting the hardware wrap bit `1 << 29`).
    pub fn advance_fifo_wptr(&mut self) -> u32 {
        let write_addr = self.fifo_wptr & PI_FIFO_ADDR_MASK;
        let next = if write_addr == (self.fifo_end & PI_FIFO_ADDR_MASK) {
            (self.fifo_base & PI_FIFO_ADDR_MASK) | (1 << 29)
        } else {
            ((write_addr.wrapping_add(32)) & PI_FIFO_ADDR_MASK) | (self.fifo_wptr & (1 << 29))
        };
        self.fifo_wptr = next;
        write_addr
    }

    /// Reads a 32-bit PI register at byte offset `offset`.
    #[must_use]
    pub fn read32(&self, offset: u32) -> u32 {
        match offset & 0xFFFC {
            reg::INTERRUPT_CAUSE => self.cause,
            reg::INTERRUPT_MASK => self.mask,
            reg::FIFO_BASE => self.fifo_base,
            reg::FIFO_END => self.fifo_end,
            reg::FIFO_WPTR => self.fifo_wptr,
            reg::ERROR_CAUSE => self.error_cause,
            reg::ERROR_ADDRESS => self.error_address,
            reg::RESET_CODE => self.reset_code,
            reg::UNKNOWN => self.unknown,
            reg::FLIPPER_REV => self.flipper_rev,
            reg::FLIPPER_BUS_STRENGTH => self.flipper_bus_strength,
            _ => 0,
        }
    }

    /// Reads a 16-bit slice of a 32-bit PI register (matching Dolphin's `ReadToLarger`).
    #[must_use]
    pub fn read16(&self, offset: u32) -> u16 {
        let word = self.read32(offset & !3);
        if (offset & 2) == 0 { (word >> 16) as u16 } else { word as u16 }
    }

    /// Writes a 32-bit PI register at byte offset `offset`.
    pub fn write32(&mut self, offset: u32, val: u32) -> PiAction {
        match offset & 0xFFFC {
            reg::INTERRUPT_CAUSE => {
                // Only maskable cause bits are write-1-to-clear; RST_BUTTON is read-only.
                self.cause &= !(val & PiIrq::MASKABLE_BITS);
                PiAction::None
            }
            reg::INTERRUPT_MASK => {
                self.mask = val & PiIrq::MASKABLE_BITS;
                PiAction::None
            }
            reg::FIFO_BASE => {
                self.fifo_base = val & PI_FIFO_ADDR_MASK;
                PiAction::None
            }
            reg::FIFO_END => {
                self.fifo_end = val & PI_FIFO_ADDR_MASK;
                PiAction::None
            }
            reg::FIFO_WPTR => {
                self.fifo_wptr = val & PI_FIFO_ADDR_MASK;
                PiAction::None
            }
            reg::FIFO_RESET => {
                if (val & 1) != 0 {
                    PiAction::ResetFifo
                } else {
                    PiAction::None
                }
            }
            reg::ERROR_CAUSE => {
                self.error_cause = val & 0x7;
                PiAction::None
            }
            reg::RESET_CODE => {
                self.reset_code = val;
                if (val & 0x4) == 0 { PiAction::ResetDvdDrive } else { PiAction::None }
            }
            reg::UNKNOWN => {
                self.unknown = val & 0x0000_03FF;
                PiAction::None
            }
            reg::FLIPPER_BUS_STRENGTH => {
                self.flipper_bus_strength = val & 0x07FF_FFFF;
                PiAction::None
            }
            _ => PiAction::None,
        }
    }
}

impl IrqLine for ProcessorInterface {
    #[inline]
    fn set_irq(&mut self, mask: u32, asserted: bool) {
        let bits = mask & PiIrq::MASKABLE_BITS;
        if asserted {
            self.cause |= bits;
        } else {
            self.cause &= !bits;
        }
    }

    #[inline]
    fn irq_pending(&self) -> bool {
        (self.cause & self.mask & PiIrq::MASKABLE_BITS) != 0
    }
}

impl Stateful for ProcessorInterface {
    fn state(&mut self, io: &mut StateIo) {
        self.cause.state(io);
        self.mask.state(io);
        self.fifo_base.state(io);
        self.fifo_end.state(io);
        self.fifo_wptr.state(io);
        self.error_cause.state(io);
        self.error_address.state(io);
        self.reset_code.state(io);
        self.unknown.state(io);
        self.flipper_bus_strength.state(io);
        self.flipper_rev.state(io);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pi_irq_masking_and_write_one_to_clear() {
        let mut pi = ProcessorInterface::new();
        assert_eq!(pi.read32(reg::FLIPPER_REV), FLIPPER_REV_C);
        assert!(!pi.irq_pending());

        // VI bit starts set, unmasking immediately asserts external IRQ.
        pi.write32(reg::INTERRUPT_MASK, PiIrq::VI | PiIrq::SI);
        assert!(pi.irq_pending());

        // Writing 1 to VI clears VI while preserving RST_BUTTON bit 16.
        pi.write32(reg::INTERRUPT_CAUSE, PiIrq::VI | PiIrq::RST_BUTTON);
        assert!(!pi.irq_pending());
        assert_ne!(pi.read32(reg::INTERRUPT_CAUSE) & PiIrq::RST_BUTTON, 0);

        pi.set_irq(PiIrq::SI, true);
        assert!(pi.irq_pending());
        pi.set_irq(PiIrq::SI, false);
        assert!(!pi.irq_pending());
    }

    #[test]
    fn pi_fifo_wptr_wraps_and_sets_wrap_bit() {
        let mut pi = ProcessorInterface::new();
        pi.write32(reg::FIFO_BASE, 0x0010_0000);
        pi.write32(reg::FIFO_END, 0x0010_0020);
        pi.write32(reg::FIFO_WPTR, 0x0010_0000);

        assert_eq!(pi.advance_fifo_wptr(), 0x0010_0000);
        assert_eq!(pi.fifo_wptr, 0x0010_0020);
        assert_eq!(pi.advance_fifo_wptr(), 0x0010_0020);
        assert_eq!(pi.fifo_wptr, 0x2010_0000);
    }
}
