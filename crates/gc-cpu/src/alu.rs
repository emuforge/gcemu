//! Integer ALU, logical, shift, rotate/mask, compare, and trap instructions.

use crate::Gekko;
use crate::decode;
use crate::regs::{cr_bits, prog_cause, xer_bits};

impl Gekko {
    /// Updates `CR0` from signed comparison of `value` against `0`, copying `XER.SO`.
    #[inline(always)]
    pub(crate) fn update_cr0(&mut self, value: u32) {
        let s = value as i32;
        let mut flags = if s < 0 {
            cr_bits::LT
        } else if s > 0 {
            cr_bits::GT
        } else {
            cr_bits::EQ
        };
        if self.xer_so() {
            flags |= cr_bits::SO;
        }
        self.set_cr_field(0, flags);
    }

    /// Core 32-bit add helper (`a + b + carry_in`), shared by all add/sub/neg forms.
    #[inline(always)]
    fn add_core(&mut self, inst: u32, a: u32, b: u32, carry_in: u32, set_ca: bool, xo_form: bool) {
        let sum = u64::from(a) + u64::from(b) + u64::from(carry_in);
        let result = sum as u32;
        self.gpr[decode::rd(inst)] = result;

        if set_ca {
            self.set_xer_ca((sum >> 32) != 0);
        }
        if xo_form {
            if decode::oe(inst) {
                let overflow = (((a ^ result) & (b ^ result)) >> 31) != 0;
                self.set_xer_ov(overflow);
            }
            if decode::rc(inst) {
                self.update_cr0(result);
            }
        }
    }

    /// Sets CR field `crfd` from an ordered integer comparison.
    #[inline(always)]
    fn int_compare<T: Ord>(&mut self, crfd: u32, a: T, b: T) {
        let mut flags = match a.cmp(&b) {
            core::cmp::Ordering::Less => cr_bits::LT,
            core::cmp::Ordering::Greater => cr_bits::GT,
            core::cmp::Ordering::Equal => cr_bits::EQ,
        };
        if self.xer_so() {
            flags |= cr_bits::SO;
        }
        self.set_cr_field(crfd, flags);
    }

    /// Checks trap condition bits (`TO`) and raises a Program Trap exception if met.
    #[inline]
    fn check_trap(&mut self, a: u32, b: u32, to: u32) {
        let sa = a as i32;
        let sb = b as i32;
        let hit = (sa < sb && (to & 0x10) != 0)
            || (sa > sb && (to & 0x08) != 0)
            || (sa == sb && (to & 0x04) != 0)
            || (a < b && (to & 0x02) != 0)
            || (a > b && (to & 0x01) != 0);
        if hit {
            self.raise_program(prog_cause::TRAP);
        }
    }

    // --- D-form / immediate integer instructions ---

    pub(crate) fn op_twi(&mut self, inst: u32) {
        let a = self.gpr[decode::ra(inst)];
        let b = decode::simm16(inst) as u32;
        self.check_trap(a, b, decode::to(inst));
    }

    pub(crate) fn op_mulli(&mut self, inst: u32) {
        let a = self.gpr[decode::ra(inst)] as i32;
        let b = decode::simm16(inst);
        self.gpr[decode::rd(inst)] = a.wrapping_mul(b) as u32;
    }

    pub(crate) fn op_subfic(&mut self, inst: u32) {
        let a = !self.gpr[decode::ra(inst)];
        let b = decode::simm16(inst) as u32;
        self.add_core(inst, a, b, 1, true, false);
    }

    pub(crate) fn op_cmpli(&mut self, inst: u32) {
        let a = self.gpr[decode::ra(inst)];
        let b = decode::uimm16(inst);
        self.int_compare(decode::crfd(inst), a, b);
    }

    pub(crate) fn op_cmpi(&mut self, inst: u32) {
        let a = self.gpr[decode::ra(inst)] as i32;
        let b = decode::simm16(inst);
        self.int_compare(decode::crfd(inst), a, b);
    }

    pub(crate) fn op_addic(&mut self, inst: u32) {
        let a = self.gpr[decode::ra(inst)];
        let b = decode::simm16(inst) as u32;
        self.add_core(inst, a, b, 0, true, false);
    }

    pub(crate) fn op_addic_rc(&mut self, inst: u32) {
        self.op_addic(inst);
        let res = self.gpr[decode::rd(inst)];
        self.update_cr0(res);
    }

    pub(crate) fn op_addi(&mut self, inst: u32) {
        let ra = decode::ra(inst);
        let imm = decode::simm16(inst) as u32;
        self.gpr[decode::rd(inst)] = if ra == 0 { imm } else { self.gpr[ra].wrapping_add(imm) };
    }

    pub(crate) fn op_addis(&mut self, inst: u32) {
        let ra = decode::ra(inst);
        let imm = (decode::simm16(inst) as u32) << 16;
        self.gpr[decode::rd(inst)] = if ra == 0 { imm } else { self.gpr[ra].wrapping_add(imm) };
    }

    pub(crate) fn op_ori(&mut self, inst: u32) {
        self.gpr[decode::ra(inst)] = self.gpr[decode::rs(inst)] | decode::uimm16(inst);
    }

    pub(crate) fn op_oris(&mut self, inst: u32) {
        self.gpr[decode::ra(inst)] = self.gpr[decode::rs(inst)] | (decode::uimm16(inst) << 16);
    }

    pub(crate) fn op_xori(&mut self, inst: u32) {
        self.gpr[decode::ra(inst)] = self.gpr[decode::rs(inst)] ^ decode::uimm16(inst);
    }

    pub(crate) fn op_xoris(&mut self, inst: u32) {
        self.gpr[decode::ra(inst)] = self.gpr[decode::rs(inst)] ^ (decode::uimm16(inst) << 16);
    }

    pub(crate) fn op_andi_rc(&mut self, inst: u32) {
        let res = self.gpr[decode::rs(inst)] & decode::uimm16(inst);
        self.gpr[decode::ra(inst)] = res;
        self.update_cr0(res);
    }

    pub(crate) fn op_andis_rc(&mut self, inst: u32) {
        let res = self.gpr[decode::rs(inst)] & (decode::uimm16(inst) << 16);
        self.gpr[decode::ra(inst)] = res;
        self.update_cr0(res);
    }

    // --- Rotate and mask instructions ---

    pub(crate) fn op_rlwimi(&mut self, inst: u32) {
        let mask = decode::make_rotation_mask(decode::mb(inst), decode::me(inst));
        let rotated = self.gpr[decode::rs(inst)].rotate_left(decode::sh(inst));
        let ra = decode::ra(inst);
        let res = (self.gpr[ra] & !mask) | (rotated & mask);
        self.gpr[ra] = res;
        if decode::rc(inst) {
            self.update_cr0(res);
        }
    }

    pub(crate) fn op_rlwinm(&mut self, inst: u32) {
        let mask = decode::make_rotation_mask(decode::mb(inst), decode::me(inst));
        let res = self.gpr[decode::rs(inst)].rotate_left(decode::sh(inst)) & mask;
        self.gpr[decode::ra(inst)] = res;
        if decode::rc(inst) {
            self.update_cr0(res);
        }
    }

    pub(crate) fn op_rlwnm(&mut self, inst: u32) {
        let mask = decode::make_rotation_mask(decode::mb(inst), decode::me(inst));
        let shift = self.gpr[decode::rb(inst)] & 0x1F;
        let res = self.gpr[decode::rs(inst)].rotate_left(shift) & mask;
        self.gpr[decode::ra(inst)] = res;
        if decode::rc(inst) {
            self.update_cr0(res);
        }
    }

    // --- Table 31 integer ALU / logical / shift / compare instructions ---

    pub(crate) fn op_cmp(&mut self, inst: u32) {
        let a = self.gpr[decode::ra(inst)] as i32;
        let b = self.gpr[decode::rb(inst)] as i32;
        self.int_compare(decode::crfd(inst), a, b);
    }

    pub(crate) fn op_cmpl(&mut self, inst: u32) {
        let a = self.gpr[decode::ra(inst)];
        let b = self.gpr[decode::rb(inst)];
        self.int_compare(decode::crfd(inst), a, b);
    }

    pub(crate) fn op_tw(&mut self, inst: u32) {
        let a = self.gpr[decode::ra(inst)];
        let b = self.gpr[decode::rb(inst)];
        self.check_trap(a, b, decode::to(inst));
    }

    pub(crate) fn op_add(&mut self, inst: u32) {
        let a = self.gpr[decode::ra(inst)];
        let b = self.gpr[decode::rb(inst)];
        self.add_core(inst, a, b, 0, false, true);
    }

    pub(crate) fn op_addc(&mut self, inst: u32) {
        let a = self.gpr[decode::ra(inst)];
        let b = self.gpr[decode::rb(inst)];
        self.add_core(inst, a, b, 0, true, true);
    }

    pub(crate) fn op_adde(&mut self, inst: u32) {
        let a = self.gpr[decode::ra(inst)];
        let b = self.gpr[decode::rb(inst)];
        let ca = u32::from(self.xer_ca());
        self.add_core(inst, a, b, ca, true, true);
    }

    pub(crate) fn op_addme(&mut self, inst: u32) {
        let a = self.gpr[decode::ra(inst)];
        let ca = u32::from(self.xer_ca());
        self.add_core(inst, a, 0xFFFF_FFFF, ca, true, true);
    }

    pub(crate) fn op_addze(&mut self, inst: u32) {
        let a = self.gpr[decode::ra(inst)];
        let ca = u32::from(self.xer_ca());
        self.add_core(inst, a, 0, ca, true, true);
    }

    pub(crate) fn op_subf(&mut self, inst: u32) {
        let a = !self.gpr[decode::ra(inst)];
        let b = self.gpr[decode::rb(inst)];
        self.add_core(inst, a, b, 1, false, true);
    }

    pub(crate) fn op_subfc(&mut self, inst: u32) {
        let a = !self.gpr[decode::ra(inst)];
        let b = self.gpr[decode::rb(inst)];
        self.add_core(inst, a, b, 1, true, true);
    }

    pub(crate) fn op_subfe(&mut self, inst: u32) {
        let a = !self.gpr[decode::ra(inst)];
        let b = self.gpr[decode::rb(inst)];
        let ca = u32::from(self.xer_ca());
        self.add_core(inst, a, b, ca, true, true);
    }

    pub(crate) fn op_subfme(&mut self, inst: u32) {
        let a = !self.gpr[decode::ra(inst)];
        let ca = u32::from(self.xer_ca());
        self.add_core(inst, a, 0xFFFF_FFFF, ca, true, true);
    }

    pub(crate) fn op_subfze(&mut self, inst: u32) {
        let a = !self.gpr[decode::ra(inst)];
        let ca = u32::from(self.xer_ca());
        self.add_core(inst, a, 0, ca, true, true);
    }

    pub(crate) fn op_neg(&mut self, inst: u32) {
        let a = !self.gpr[decode::ra(inst)];
        self.add_core(inst, a, 0, 1, false, true);
    }

    pub(crate) fn op_mullw(&mut self, inst: u32) {
        let a = i64::from(self.gpr[decode::ra(inst)] as i32);
        let b = i64::from(self.gpr[decode::rb(inst)] as i32);
        let prod = a * b;
        let res = prod as u32;
        self.gpr[decode::rd(inst)] = res;
        if decode::oe(inst) {
            self.set_xer_ov(prod < i64::from(i32::MIN) || prod > i64::from(i32::MAX));
        }
        if decode::rc(inst) {
            self.update_cr0(res);
        }
    }

    pub(crate) fn op_mulhw(&mut self, inst: u32) {
        let a = i64::from(self.gpr[decode::ra(inst)] as i32);
        let b = i64::from(self.gpr[decode::rb(inst)] as i32);
        let res = ((a * b) >> 32) as u32;
        self.gpr[decode::rd(inst)] = res;
        if decode::rc(inst) {
            self.update_cr0(res);
        }
    }

    pub(crate) fn op_mulhwu(&mut self, inst: u32) {
        let a = u64::from(self.gpr[decode::ra(inst)]);
        let b = u64::from(self.gpr[decode::rb(inst)]);
        let res = ((a * b) >> 32) as u32;
        self.gpr[decode::rd(inst)] = res;
        if decode::rc(inst) {
            self.update_cr0(res);
        }
    }

    pub(crate) fn op_divw(&mut self, inst: u32) {
        let a = self.gpr[decode::ra(inst)] as i32;
        let b = self.gpr[decode::rb(inst)] as i32;
        let overflow = b == 0 || (a == i32::MIN && b == -1);
        let res = if overflow { if a < 0 { u32::MAX } else { 0 } } else { (a / b) as u32 };
        self.gpr[decode::rd(inst)] = res;
        if decode::oe(inst) {
            self.set_xer_ov(overflow);
        }
        if decode::rc(inst) {
            self.update_cr0(res);
        }
    }

    pub(crate) fn op_divwu(&mut self, inst: u32) {
        let a = self.gpr[decode::ra(inst)];
        let b = self.gpr[decode::rb(inst)];
        let overflow = b == 0;
        let res = if overflow { 0 } else { a / b };
        self.gpr[decode::rd(inst)] = res;
        if decode::oe(inst) {
            self.set_xer_ov(overflow);
        }
        if decode::rc(inst) {
            self.update_cr0(res);
        }
    }

    pub(crate) fn op_and(&mut self, inst: u32) {
        let res = self.gpr[decode::rs(inst)] & self.gpr[decode::rb(inst)];
        self.gpr[decode::ra(inst)] = res;
        if decode::rc(inst) {
            self.update_cr0(res);
        }
    }

    pub(crate) fn op_andc(&mut self, inst: u32) {
        let res = self.gpr[decode::rs(inst)] & !self.gpr[decode::rb(inst)];
        self.gpr[decode::ra(inst)] = res;
        if decode::rc(inst) {
            self.update_cr0(res);
        }
    }

    pub(crate) fn op_or(&mut self, inst: u32) {
        let res = self.gpr[decode::rs(inst)] | self.gpr[decode::rb(inst)];
        self.gpr[decode::ra(inst)] = res;
        if decode::rc(inst) {
            self.update_cr0(res);
        }
    }

    pub(crate) fn op_orc(&mut self, inst: u32) {
        let res = self.gpr[decode::rs(inst)] | !self.gpr[decode::rb(inst)];
        self.gpr[decode::ra(inst)] = res;
        if decode::rc(inst) {
            self.update_cr0(res);
        }
    }

    pub(crate) fn op_xor(&mut self, inst: u32) {
        let res = self.gpr[decode::rs(inst)] ^ self.gpr[decode::rb(inst)];
        self.gpr[decode::ra(inst)] = res;
        if decode::rc(inst) {
            self.update_cr0(res);
        }
    }

    pub(crate) fn op_nand(&mut self, inst: u32) {
        let res = !(self.gpr[decode::rs(inst)] & self.gpr[decode::rb(inst)]);
        self.gpr[decode::ra(inst)] = res;
        if decode::rc(inst) {
            self.update_cr0(res);
        }
    }

    pub(crate) fn op_nor(&mut self, inst: u32) {
        let res = !(self.gpr[decode::rs(inst)] | self.gpr[decode::rb(inst)]);
        self.gpr[decode::ra(inst)] = res;
        if decode::rc(inst) {
            self.update_cr0(res);
        }
    }

    pub(crate) fn op_eqv(&mut self, inst: u32) {
        let res = !(self.gpr[decode::rs(inst)] ^ self.gpr[decode::rb(inst)]);
        self.gpr[decode::ra(inst)] = res;
        if decode::rc(inst) {
            self.update_cr0(res);
        }
    }

    pub(crate) fn op_cntlzw(&mut self, inst: u32) {
        let res = self.gpr[decode::rs(inst)].leading_zeros();
        self.gpr[decode::ra(inst)] = res;
        if decode::rc(inst) {
            self.update_cr0(res);
        }
    }

    pub(crate) fn op_extsb(&mut self, inst: u32) {
        let res = (self.gpr[decode::rs(inst)] as i8) as i32 as u32;
        self.gpr[decode::ra(inst)] = res;
        if decode::rc(inst) {
            self.update_cr0(res);
        }
    }

    pub(crate) fn op_extsh(&mut self, inst: u32) {
        let res = (self.gpr[decode::rs(inst)] as i16) as i32 as u32;
        self.gpr[decode::ra(inst)] = res;
        if decode::rc(inst) {
            self.update_cr0(res);
        }
    }

    pub(crate) fn op_slw(&mut self, inst: u32) {
        let amount = self.gpr[decode::rb(inst)];
        let res =
            if (amount & 0x20) != 0 { 0 } else { self.gpr[decode::rs(inst)] << (amount & 0x1F) };
        self.gpr[decode::ra(inst)] = res;
        if decode::rc(inst) {
            self.update_cr0(res);
        }
    }

    pub(crate) fn op_srw(&mut self, inst: u32) {
        let amount = self.gpr[decode::rb(inst)];
        let res =
            if (amount & 0x20) != 0 { 0 } else { self.gpr[decode::rs(inst)] >> (amount & 0x1F) };
        self.gpr[decode::ra(inst)] = res;
        if decode::rc(inst) {
            self.update_cr0(res);
        }
    }

    pub(crate) fn op_sraw(&mut self, inst: u32) {
        let rb = self.gpr[decode::rb(inst)];
        let rs_val = self.gpr[decode::rs(inst)];
        let res = if (rb & 0x20) != 0 {
            if (rs_val & 0x8000_0000) != 0 {
                self.set_xer_ca(true);
                0xFFFF_FFFF
            } else {
                self.set_xer_ca(false);
                0
            }
        } else {
            let amount = rb & 0x1F;
            let s = rs_val as i32;
            let shifted = (s >> amount) as u32;
            let carry = s < 0 && amount > 0 && (rs_val << (32 - amount)) != 0;
            self.set_xer_ca(carry);
            shifted
        };
        self.gpr[decode::ra(inst)] = res;
        if decode::rc(inst) {
            self.update_cr0(res);
        }
    }

    pub(crate) fn op_srawi(&mut self, inst: u32) {
        let amount = decode::sh(inst);
        let rs_val = self.gpr[decode::rs(inst)];
        let s = rs_val as i32;
        let res = (s >> amount) as u32;
        let carry = s < 0 && amount > 0 && (rs_val << (32 - amount)) != 0;
        self.set_xer_ca(carry);
        self.gpr[decode::ra(inst)] = res;
        if decode::rc(inst) {
            self.update_cr0(res);
        }
    }

    /// Returns `XER.SO`.
    #[inline(always)]
    #[must_use]
    pub const fn xer_so(&self) -> bool {
        (self.xer & xer_bits::SO) != 0
    }

    /// Returns `XER.OV`.
    #[inline(always)]
    #[must_use]
    pub const fn xer_ov(&self) -> bool {
        (self.xer & xer_bits::OV) != 0
    }

    /// Returns `XER.CA`.
    #[inline(always)]
    #[must_use]
    pub const fn xer_ca(&self) -> bool {
        (self.xer & xer_bits::CA) != 0
    }

    /// Sets or clears `XER.CA`.
    #[inline(always)]
    pub const fn set_xer_ca(&mut self, ca: bool) {
        if ca {
            self.xer |= xer_bits::CA;
        } else {
            self.xer &= !xer_bits::CA;
        }
    }

    /// Sets `XER.OV` and latches `XER.SO` when `ov` is true.
    #[inline(always)]
    pub const fn set_xer_ov(&mut self, ov: bool) {
        if ov {
            self.xer |= xer_bits::OV | xer_bits::SO;
        } else {
            self.xer &= !xer_bits::OV;
        }
    }
}
