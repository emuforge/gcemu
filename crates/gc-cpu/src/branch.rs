//! PowerPC branch (`b`, `bc`, `bclr`, `bcctr`) and Condition Register logical ops.

use crate::Gekko;
use crate::decode;
use crate::regs::spr;

/// BO bit: branch when CTR == 0 (otherwise when CTR != 0).
const BO_BRANCH_IF_CTR_ZERO: u32 = 1 << 1;
/// BO bit: do not decrement or test CTR.
const BO_DONT_DECREMENT_CTR: u32 = 1 << 2;
/// BO bit: branch if CR[BI] == 1 (otherwise if CR[BI] == 0).
const BO_BRANCH_IF_TRUE: u32 = 1 << 3;
/// BO bit: ignore CR[BI] condition.
const BO_DONT_CHECK_CR: u32 = 1 << 4;

impl Gekko {
    /// Returns the 4-bit CR field `field` (`0..=7`), with bit 3 = LT and bit 0 = SO.
    #[inline(always)]
    #[must_use]
    pub const fn cr_field(&self, field: u32) -> u32 {
        (self.cr >> (28 - 4 * field)) & 0xF
    }

    /// Sets the 4-bit CR field `field` (`0..=7`).
    #[inline(always)]
    pub const fn set_cr_field(&mut self, field: u32, val: u32) {
        let shift = 28 - 4 * field;
        self.cr = (self.cr & !(0xF << shift)) | ((val & 0xF) << shift);
    }

    /// Returns CR bit `bit` (`0..=31`, PowerPC MSB-0 numbering: `0` = CR0.LT).
    #[inline(always)]
    #[must_use]
    pub const fn cr_bit(&self, bit: u32) -> bool {
        ((self.cr >> (31 - bit)) & 1) != 0
    }

    /// Sets CR bit `bit` (`0..=31`, PowerPC MSB-0 numbering).
    #[inline(always)]
    pub const fn set_cr_bit(&mut self, bit: u32, val: bool) {
        let mask = 1u32 << (31 - bit);
        if val {
            self.cr |= mask;
        } else {
            self.cr &= !mask;
        }
    }

    // --- Branch instructions ---

    pub(crate) fn op_b(&mut self, inst: u32) {
        if decode::lk(inst) {
            self.spr[spr::LR] = self.pc.wrapping_add(4);
        }
        let disp = decode::branch_li(inst);
        self.npc = if decode::aa(inst) { disp } else { self.pc.wrapping_add(disp) };
    }

    pub(crate) fn op_bc(&mut self, inst: u32) {
        let bo = decode::bo(inst);
        if (bo & BO_DONT_DECREMENT_CTR) == 0 {
            self.spr[spr::CTR] = self.spr[spr::CTR].wrapping_sub(1);
        }
        let ctr_ok = (bo & BO_DONT_DECREMENT_CTR) != 0
            || ((self.spr[spr::CTR] != 0) ^ ((bo & BO_BRANCH_IF_CTR_ZERO) != 0));
        let cond_ok = (bo & BO_DONT_CHECK_CR) != 0
            || (self.cr_bit(decode::bi(inst)) == ((bo & BO_BRANCH_IF_TRUE) != 0));

        if ctr_ok && cond_ok {
            let disp = decode::branch_bd(inst);
            self.npc = if decode::aa(inst) { disp } else { self.pc.wrapping_add(disp) };
        }
        if decode::lk(inst) {
            self.spr[spr::LR] = self.pc.wrapping_add(4);
        }
    }

    pub(crate) fn op_bclr(&mut self, inst: u32) {
        let bo = decode::bo(inst);
        if (bo & BO_DONT_DECREMENT_CTR) == 0 {
            self.spr[spr::CTR] = self.spr[spr::CTR].wrapping_sub(1);
        }
        let ctr_ok = (bo & BO_DONT_DECREMENT_CTR) != 0
            || ((self.spr[spr::CTR] != 0) ^ ((bo & BO_BRANCH_IF_CTR_ZERO) != 0));
        let cond_ok = (bo & BO_DONT_CHECK_CR) != 0
            || (self.cr_bit(decode::bi(inst)) == ((bo & BO_BRANCH_IF_TRUE) != 0));

        let target = self.spr[spr::LR] & !3;
        if decode::lk(inst) {
            self.spr[spr::LR] = self.pc.wrapping_add(4);
        }
        if ctr_ok && cond_ok {
            self.npc = target;
        }
    }

    pub(crate) fn op_bcctr(&mut self, inst: u32) {
        let bo = decode::bo(inst);
        let cond_ok = (bo & BO_DONT_CHECK_CR) != 0
            || (self.cr_bit(decode::bi(inst)) == ((bo & BO_BRANCH_IF_TRUE) != 0));

        if cond_ok {
            self.npc = self.spr[spr::CTR] & !3;
        }
        if decode::lk(inst) {
            self.spr[spr::LR] = self.pc.wrapping_add(4);
        }
    }

    // --- Condition Register logical operations (Table 19) ---

    pub(crate) fn op_mcrf(&mut self, inst: u32) {
        let val = self.cr_field(decode::crfs(inst));
        self.set_cr_field(decode::crfd(inst), val);
    }

    pub(crate) fn op_crand(&mut self, inst: u32) {
        let v = self.cr_bit(decode::crba(inst)) && self.cr_bit(decode::crbb(inst));
        self.set_cr_bit(decode::crbd(inst), v);
    }

    pub(crate) fn op_crandc(&mut self, inst: u32) {
        let v = self.cr_bit(decode::crba(inst)) && !self.cr_bit(decode::crbb(inst));
        self.set_cr_bit(decode::crbd(inst), v);
    }

    pub(crate) fn op_creqv(&mut self, inst: u32) {
        let v = self.cr_bit(decode::crba(inst)) == self.cr_bit(decode::crbb(inst));
        self.set_cr_bit(decode::crbd(inst), v);
    }

    pub(crate) fn op_crnand(&mut self, inst: u32) {
        let v = !(self.cr_bit(decode::crba(inst)) && self.cr_bit(decode::crbb(inst)));
        self.set_cr_bit(decode::crbd(inst), v);
    }

    pub(crate) fn op_crnor(&mut self, inst: u32) {
        let v = !(self.cr_bit(decode::crba(inst)) || self.cr_bit(decode::crbb(inst)));
        self.set_cr_bit(decode::crbd(inst), v);
    }

    pub(crate) fn op_cror(&mut self, inst: u32) {
        let v = self.cr_bit(decode::crba(inst)) || self.cr_bit(decode::crbb(inst));
        self.set_cr_bit(decode::crbd(inst), v);
    }

    pub(crate) fn op_crorc(&mut self, inst: u32) {
        let v = self.cr_bit(decode::crba(inst)) || !self.cr_bit(decode::crbb(inst));
        self.set_cr_bit(decode::crbd(inst), v);
    }

    pub(crate) fn op_crxor(&mut self, inst: u32) {
        let v = self.cr_bit(decode::crba(inst)) ^ self.cr_bit(decode::crbb(inst));
        self.set_cr_bit(decode::crbd(inst), v);
    }
}
