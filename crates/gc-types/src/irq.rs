//! Processor Interface (PI) interrupt cause bitmasks and signaling traits.
//!
//! Bit positions match Nintendo GameCube Flipper `PI_INTERRUPT_CAUSE`
//! (`0x0C00_3000`) and `PI_INTERRUPT_MASK` (`0x0C00_3004`).

/// Bitmasks for the GameCube Processor Interface (PI) interrupt controller.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PiIrq(pub u32);

impl PiIrq {
    /// GP runtime / PI error (`0x0001`).
    pub const PI: u32 = 1 << 0;
    /// Hardware reset switch (`0x0002`).
    pub const RSW: u32 = 1 << 1;
    /// DVD Drive Interface (`0x0004`).
    pub const DI: u32 = 1 << 2;
    /// Serial Interface (`0x0008`).
    pub const SI: u32 = 1 << 3;
    /// Expansion Interface (`0x0010`).
    pub const EXI: u32 = 1 << 4;
    /// Audio Interface streaming (`0x0020`).
    pub const AI: u32 = 1 << 5;
    /// Digital Signal Processor (`0x0040`).
    pub const DSP: u32 = 1 << 6;
    /// Memory Interface (`0x0080`).
    pub const MI: u32 = 1 << 7;
    /// Video Interface (`0x0100`).
    pub const VI: u32 = 1 << 8;
    /// Pixel Engine token (`0x0200`).
    pub const PE_TOKEN: u32 = 1 << 9;
    /// Pixel Engine draw finish (`0x0400`).
    pub const PE_FINISH: u32 = 1 << 10;
    /// Command Processor FIFO (`0x0800`).
    pub const CP: u32 = 1 << 11;
    /// Development debugger (`0x1000`).
    pub const DEBUG: u32 = 1 << 12;
    /// High Speed Port (`0x2000`).
    pub const HSP: u32 = 1 << 13;
    /// Reset button live state bit (`1` = unpressed, `0` = pressed; non-maskable).
    pub const RST_BUTTON: u32 = 1 << 16;

    /// Mask of all GameCube maskable interrupt bits (`0x3FFF`).
    pub const MASKABLE_BITS: u32 = 0x0000_3FFF;
}

/// Sink for peripheral subsystems asserting or clearing PI interrupt lines.
pub trait IrqLine {
    /// Asserts or clears the interrupt line(s) specified in `mask`.
    fn set_irq(&mut self, mask: u32, asserted: bool);

    /// Returns true if any unmasked PI interrupt line is currently active.
    fn irq_pending(&self) -> bool;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pi_irq_maskable_bits_cover_all_gc_lines_without_rst_button() {
        let all_maskable = PiIrq::PI
            | PiIrq::RSW
            | PiIrq::DI
            | PiIrq::SI
            | PiIrq::EXI
            | PiIrq::AI
            | PiIrq::DSP
            | PiIrq::MI
            | PiIrq::VI
            | PiIrq::PE_TOKEN
            | PiIrq::PE_FINISH
            | PiIrq::CP
            | PiIrq::DEBUG
            | PiIrq::HSP;
        assert_eq!(all_maskable, PiIrq::MASKABLE_BITS);
        assert_eq!(PiIrq::RST_BUTTON & PiIrq::MASKABLE_BITS, 0);
    }
}
