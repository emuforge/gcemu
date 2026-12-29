//! Integer, floating-point, byte-reversed, multiple, string, atomic, and cache
//! load/store instructions.

use gc_types::Bus;

use crate::Gekko;
use crate::decode;
use crate::fpu::{convert_to_double, convert_to_single};
use crate::regs::{cr_bits, hid0_bits, hid2_bits, msr_bits, prog_cause, spr, xer_bits};

/// Addressing mode for PowerPC load/store instructions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AddrMode {
    /// `D`-form: `(rA | 0) + SIMM16`.
    D,
    /// `DU`-form (update): `rA + SIMM16`, writes EA back to `rA`.
    U,
    /// `X`-form (indexed): `(rA | 0) + rB`.
    X,
    /// `XU`-form (indexed with update): `rA + rB`, writes EA back to `rA`.
    Ux,
}

impl Gekko {
    /// Computes the effective address for `mode`.
    #[inline(always)]
    pub(crate) fn effective_addr(&self, inst: u32, mode: AddrMode) -> u32 {
        let ra = decode::ra(inst);
        match mode {
            AddrMode::D => {
                let d = decode::simm16(inst) as u32;
                if ra == 0 { d } else { self.gpr[ra].wrapping_add(d) }
            }
            AddrMode::U => self.gpr[ra].wrapping_add(decode::simm16(inst) as u32),
            AddrMode::X => {
                let rb = self.gpr[decode::rb(inst)];
                if ra == 0 { rb } else { self.gpr[ra].wrapping_add(rb) }
            }
            AddrMode::Ux => self.gpr[ra].wrapping_add(self.gpr[decode::rb(inst)]),
        }
    }

    // --- Integer loads ---

    pub(crate) fn op_lbz<B: Bus>(&mut self, bus: &mut B, inst: u32, mode: AddrMode) {
        let ea = self.effective_addr(inst, mode);
        if let Some(val) = self.read8(bus, ea) {
            self.gpr[decode::rd(inst)] = u32::from(val);
            if matches!(mode, AddrMode::U | AddrMode::Ux) {
                self.gpr[decode::ra(inst)] = ea;
            }
        }
    }

    pub(crate) fn op_lhz<B: Bus>(&mut self, bus: &mut B, inst: u32, mode: AddrMode) {
        let ea = self.effective_addr(inst, mode);
        if let Some(val) = self.read16(bus, ea) {
            self.gpr[decode::rd(inst)] = u32::from(val);
            if matches!(mode, AddrMode::U | AddrMode::Ux) {
                self.gpr[decode::ra(inst)] = ea;
            }
        }
    }

    pub(crate) fn op_lha<B: Bus>(&mut self, bus: &mut B, inst: u32, mode: AddrMode) {
        let ea = self.effective_addr(inst, mode);
        if let Some(val) = self.read16(bus, ea) {
            self.gpr[decode::rd(inst)] = (val as i16) as i32 as u32;
            if matches!(mode, AddrMode::U | AddrMode::Ux) {
                self.gpr[decode::ra(inst)] = ea;
            }
        }
    }

    pub(crate) fn op_lwz<B: Bus>(&mut self, bus: &mut B, inst: u32, mode: AddrMode) {
        let ea = self.effective_addr(inst, mode);
        if let Some(val) = self.read32(bus, ea) {
            self.gpr[decode::rd(inst)] = val;
            if matches!(mode, AddrMode::U | AddrMode::Ux) {
                self.gpr[decode::ra(inst)] = ea;
            }
        }
    }

    pub(crate) fn op_lhbrx<B: Bus>(&mut self, bus: &mut B, inst: u32) {
        let ea = self.effective_addr(inst, AddrMode::X);
        if let Some(val) = self.read16(bus, ea) {
            self.gpr[decode::rd(inst)] = u32::from(val.swap_bytes());
        }
    }

    pub(crate) fn op_lwbrx<B: Bus>(&mut self, bus: &mut B, inst: u32) {
        let ea = self.effective_addr(inst, AddrMode::X);
        if let Some(val) = self.read32(bus, ea) {
            self.gpr[decode::rd(inst)] = val.swap_bytes();
        }
    }

    // --- Integer stores ---

    pub(crate) fn op_stb<B: Bus>(&mut self, bus: &mut B, inst: u32, mode: AddrMode) {
        let ea = self.effective_addr(inst, mode);
        let val = self.gpr[decode::rs(inst)] as u8;
        if self.write8(bus, ea, val) && matches!(mode, AddrMode::U | AddrMode::Ux) {
            self.gpr[decode::ra(inst)] = ea;
        }
    }

    pub(crate) fn op_sth<B: Bus>(&mut self, bus: &mut B, inst: u32, mode: AddrMode) {
        let ea = self.effective_addr(inst, mode);
        let val = self.gpr[decode::rs(inst)] as u16;
        if self.write16(bus, ea, val) && matches!(mode, AddrMode::U | AddrMode::Ux) {
            self.gpr[decode::ra(inst)] = ea;
        }
    }

    pub(crate) fn op_stw<B: Bus>(&mut self, bus: &mut B, inst: u32, mode: AddrMode) {
        let ea = self.effective_addr(inst, mode);
        let val = self.gpr[decode::rs(inst)];
        if self.write32(bus, ea, val) && matches!(mode, AddrMode::U | AddrMode::Ux) {
            self.gpr[decode::ra(inst)] = ea;
        }
    }

    pub(crate) fn op_sthbrx<B: Bus>(&mut self, bus: &mut B, inst: u32) {
        let ea = self.effective_addr(inst, AddrMode::X);
        let val = (self.gpr[decode::rs(inst)] as u16).swap_bytes();
        let _ = self.write16(bus, ea, val);
    }

    pub(crate) fn op_stwbrx<B: Bus>(&mut self, bus: &mut B, inst: u32) {
        let ea = self.effective_addr(inst, AddrMode::X);
        let val = self.gpr[decode::rs(inst)].swap_bytes();
        let _ = self.write32(bus, ea, val);
    }

    // --- Load/Store Multiple ---

    pub(crate) fn op_lmw<B: Bus>(&mut self, bus: &mut B, inst: u32) {
        let mut ea = self.effective_addr(inst, AddrMode::D);
        if (ea & 3) != 0 || (self.msr & msr_bits::LE) != 0 {
            self.raise_alignment(ea);
            return;
        }
        for reg in decode::rd(inst)..=31 {
            let Some(val) = self.read32(bus, ea) else {
                return;
            };
            self.gpr[reg] = val;
            ea = ea.wrapping_add(4);
        }
    }

    pub(crate) fn op_stmw<B: Bus>(&mut self, bus: &mut B, inst: u32) {
        let mut ea = self.effective_addr(inst, AddrMode::D);
        if (ea & 3) != 0 || (self.msr & msr_bits::LE) != 0 {
            self.raise_alignment(ea);
            return;
        }
        for reg in decode::rs(inst)..=31 {
            let val = self.gpr[reg];
            if !self.write32(bus, ea, val) {
                return;
            }
            ea = ea.wrapping_add(4);
        }
    }

    // --- Load/Store String ---

    fn load_string<B: Bus>(&mut self, bus: &mut B, mut ea: u32, count: u32, start_reg: usize) {
        if (self.msr & msr_bits::LE) != 0 {
            self.raise_alignment(ea);
            return;
        }
        for n in 0..count {
            let reg = (start_reg + (n >> 2) as usize) & 31;
            let shift = 24 - ((n & 3) * 8);
            if (n & 3) == 0 {
                self.gpr[reg] = 0;
            }
            let Some(byte) = self.read8(bus, ea) else {
                return;
            };
            self.gpr[reg] |= u32::from(byte) << shift;
            ea = ea.wrapping_add(1);
        }
    }

    fn store_string<B: Bus>(&mut self, bus: &mut B, mut ea: u32, count: u32, start_reg: usize) {
        if (self.msr & msr_bits::LE) != 0 {
            self.raise_alignment(ea);
            return;
        }
        for n in 0..count {
            let reg = (start_reg + (n >> 2) as usize) & 31;
            let shift = 24 - ((n & 3) * 8);
            let byte = (self.gpr[reg] >> shift) as u8;
            if !self.write8(bus, ea, byte) {
                return;
            }
            ea = ea.wrapping_add(1);
        }
    }

    pub(crate) fn op_lswi<B: Bus>(&mut self, bus: &mut B, inst: u32) {
        let ra = decode::ra(inst);
        let ea = if ra == 0 { 0 } else { self.gpr[ra] };
        self.load_string(bus, ea, decode::nb(inst), decode::rd(inst));
    }

    pub(crate) fn op_lswx<B: Bus>(&mut self, bus: &mut B, inst: u32) {
        let ea = self.effective_addr(inst, AddrMode::X);
        let count = self.xer & xer_bits::BYTE_COUNT_MASK;
        self.load_string(bus, ea, count, decode::rd(inst));
    }

    pub(crate) fn op_stswi<B: Bus>(&mut self, bus: &mut B, inst: u32) {
        let ra = decode::ra(inst);
        let ea = if ra == 0 { 0 } else { self.gpr[ra] };
        self.store_string(bus, ea, decode::nb(inst), decode::rs(inst));
    }

    pub(crate) fn op_stswx<B: Bus>(&mut self, bus: &mut B, inst: u32) {
        let ea = self.effective_addr(inst, AddrMode::X);
        let count = self.xer & xer_bits::BYTE_COUNT_MASK;
        self.store_string(bus, ea, count, decode::rs(inst));
    }

    // --- Atomic reservation instructions ---

    pub(crate) fn op_lwarx<B: Bus>(&mut self, bus: &mut B, inst: u32) {
        let ea = self.effective_addr(inst, AddrMode::X);
        if (ea & 3) != 0 {
            self.raise_alignment(ea);
            return;
        }
        if let Some(val) = self.read32(bus, ea) {
            self.gpr[decode::rd(inst)] = val;
            self.reserve = true;
            self.reserve_address = ea;
        }
    }

    pub(crate) fn op_stwcx<B: Bus>(&mut self, bus: &mut B, inst: u32) {
        let ea = self.effective_addr(inst, AddrMode::X);
        if (ea & 3) != 0 {
            self.raise_alignment(ea);
            return;
        }
        let mut cr0 = if self.xer_so() { cr_bits::SO } else { 0 };
        if self.reserve && self.reserve_address == ea {
            let val = self.gpr[decode::rs(inst)];
            if !self.write32(bus, ea, val) {
                return;
            }
            self.reserve = false;
            cr0 |= cr_bits::EQ;
        } else {
            self.reserve = false;
        }
        self.set_cr_field(0, cr0);
    }

    // --- Floating-Point loads/stores ---

    pub(crate) fn op_lfs<B: Bus>(&mut self, bus: &mut B, inst: u32, mode: AddrMode) {
        let ea = self.effective_addr(inst, mode);
        if (ea & 3) != 0 {
            self.raise_alignment(ea);
            return;
        }
        if let Some(raw) = self.read32(bus, ea) {
            self.fpr[decode::rd(inst)].fill_u64(convert_to_double(raw));
            if matches!(mode, AddrMode::U | AddrMode::Ux) {
                self.gpr[decode::ra(inst)] = ea;
            }
        }
    }

    pub(crate) fn op_lfd<B: Bus>(&mut self, bus: &mut B, inst: u32, mode: AddrMode) {
        let ea = self.effective_addr(inst, mode);
        if (ea & 3) != 0 {
            self.raise_alignment(ea);
            return;
        }
        if let Some(raw) = self.read64(bus, ea) {
            self.fpr[decode::rd(inst)].ps0 = raw;
            if matches!(mode, AddrMode::U | AddrMode::Ux) {
                self.gpr[decode::ra(inst)] = ea;
            }
        }
    }

    pub(crate) fn op_stfs<B: Bus>(&mut self, bus: &mut B, inst: u32, mode: AddrMode) {
        let ea = self.effective_addr(inst, mode);
        if (ea & 3) != 0 {
            self.raise_alignment(ea);
            return;
        }
        let raw = convert_to_single(self.fpr[decode::rs(inst)].ps0);
        if self.write32(bus, ea, raw) && matches!(mode, AddrMode::U | AddrMode::Ux) {
            self.gpr[decode::ra(inst)] = ea;
        }
    }

    pub(crate) fn op_stfd<B: Bus>(&mut self, bus: &mut B, inst: u32, mode: AddrMode) {
        let ea = self.effective_addr(inst, mode);
        if (ea & 3) != 0 {
            self.raise_alignment(ea);
            return;
        }
        let raw = self.fpr[decode::rs(inst)].ps0;
        if self.write64(bus, ea, raw) && matches!(mode, AddrMode::U | AddrMode::Ux) {
            self.gpr[decode::ra(inst)] = ea;
        }
    }

    pub(crate) fn op_stfiwx<B: Bus>(&mut self, bus: &mut B, inst: u32) {
        let ea = self.effective_addr(inst, AddrMode::X);
        if (ea & 3) != 0 {
            self.raise_alignment(ea);
            return;
        }
        let raw = self.fpr[decode::rs(inst)].ps0_u32();
        let _ = self.write32(bus, ea, raw);
    }

    // --- External control instructions ---

    pub(crate) fn op_eciwx<B: Bus>(&mut self, bus: &mut B, inst: u32) {
        let ea = self.effective_addr(inst, AddrMode::X);
        if (self.spr[spr::EAR] & 0x8000_0000) == 0 {
            self.raise_dsi(ea, false, false);
            return;
        }
        if (ea & 3) != 0 {
            self.raise_alignment(ea);
            return;
        }
        if let Some(val) = self.read32(bus, ea) {
            self.gpr[decode::rd(inst)] = val;
        }
    }

    pub(crate) fn op_ecowx<B: Bus>(&mut self, bus: &mut B, inst: u32) {
        let ea = self.effective_addr(inst, AddrMode::X);
        if (self.spr[spr::EAR] & 0x8000_0000) == 0 {
            self.raise_dsi(ea, true, false);
            return;
        }
        if (ea & 3) != 0 {
            self.raise_alignment(ea);
            return;
        }
        let val = self.gpr[decode::rs(inst)];
        let _ = self.write32(bus, ea, val);
    }

    // --- Cache & synchronization instructions ---

    pub(crate) fn op_dcbi(&mut self, _inst: u32) {
        self.wait_watch.mark_dirty();
        if (self.msr & msr_bits::PR) != 0 {
            self.raise_program(prog_cause::PRIVILEGED);
        }
    }

    pub(crate) fn op_dcbz<B: Bus>(&mut self, bus: &mut B, inst: u32) {
        let ea = self.effective_addr(inst, AddrMode::X);
        if (self.spr[spr::HID0] & hid0_bits::DCE) == 0 {
            self.raise_alignment(ea);
            return;
        }
        self.clear_cache_line(bus, ea);
    }

    pub(crate) fn op_dcbz_l<B: Bus>(&mut self, bus: &mut B, inst: u32) {
        if (self.spr[spr::HID2] & hid2_bits::LCE) == 0 {
            self.raise_program(prog_cause::ILLEGAL);
            return;
        }
        let ea = self.effective_addr(inst, AddrMode::X);
        if (self.spr[spr::HID0] & hid0_bits::DCE) == 0 {
            self.raise_alignment(ea);
            return;
        }
        self.clear_cache_line(bus, ea);
    }

    pub(crate) fn op_icbi<B: Bus>(&mut self, bus: &mut B, inst: u32) {
        self.wait_watch.mark_dirty();
        let ea = self.effective_addr(inst, AddrMode::X);
        if let crate::mmu::Translation::Mapped { phys, .. } =
            self.translate(bus, ea, crate::mmu::AccessKind::Read)
        {
            let line = phys & !31;
            self.icache.invalidate_set(line);
            self.record_jit_inval_range(line, 32);
        }
    }

    pub(crate) fn op_tlbie(&mut self, inst: u32) {
        self.wait_watch.mark_dirty();
        if (self.msr & msr_bits::PR) != 0 {
            self.raise_program(prog_cause::PRIVILEGED);
            return;
        }
        let ea = self.gpr[decode::rb(inst)];
        self.invalidate_tlb_entry(ea);
        self.jit_inval_tlb_sets |= 1u64 << ((ea >> 12) & 0x3F);
    }

    pub(crate) fn op_tlbsync(&mut self) {
        self.wait_watch.mark_dirty();
        if (self.msr & msr_bits::PR) != 0 {
            self.raise_program(prog_cause::PRIVILEGED);
        }
    }
}
