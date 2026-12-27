//! IBM Gekko Paired Singles SIMD arithmetic and `GQR0..7` quantized load/store ops.

use gc_types::Bus;

use crate::Gekko;
use crate::decode;
use crate::fpu::{
    approximate_reciprocal, approximate_reciprocal_sqrt, convert_to_double, convert_to_single_ftz,
    force_25bit, force_single, is_snan,
};
use crate::regs::{Gqr, fpscr_bits, spr};

const DOUBLE_SIGN: u64 = 0x8000_0000_0000_0000;

/// Gekko dequantization scale factors (`2^(-scale)` where `scale` is 6-bit signed).
const DEQUANTIZE_TABLE: [f32; 64] = [
    1.0 / (1u64 << 0) as f32,
    1.0 / (1u64 << 1) as f32,
    1.0 / (1u64 << 2) as f32,
    1.0 / (1u64 << 3) as f32,
    1.0 / (1u64 << 4) as f32,
    1.0 / (1u64 << 5) as f32,
    1.0 / (1u64 << 6) as f32,
    1.0 / (1u64 << 7) as f32,
    1.0 / (1u64 << 8) as f32,
    1.0 / (1u64 << 9) as f32,
    1.0 / (1u64 << 10) as f32,
    1.0 / (1u64 << 11) as f32,
    1.0 / (1u64 << 12) as f32,
    1.0 / (1u64 << 13) as f32,
    1.0 / (1u64 << 14) as f32,
    1.0 / (1u64 << 15) as f32,
    1.0 / (1u64 << 16) as f32,
    1.0 / (1u64 << 17) as f32,
    1.0 / (1u64 << 18) as f32,
    1.0 / (1u64 << 19) as f32,
    1.0 / (1u64 << 20) as f32,
    1.0 / (1u64 << 21) as f32,
    1.0 / (1u64 << 22) as f32,
    1.0 / (1u64 << 23) as f32,
    1.0 / (1u64 << 24) as f32,
    1.0 / (1u64 << 25) as f32,
    1.0 / (1u64 << 26) as f32,
    1.0 / (1u64 << 27) as f32,
    1.0 / (1u64 << 28) as f32,
    1.0 / (1u64 << 29) as f32,
    1.0 / (1u64 << 30) as f32,
    1.0 / (1u64 << 31) as f32,
    (1u64 << 32) as f32,
    (1u64 << 31) as f32,
    (1u64 << 30) as f32,
    (1u64 << 29) as f32,
    (1u64 << 28) as f32,
    (1u64 << 27) as f32,
    (1u64 << 26) as f32,
    (1u64 << 25) as f32,
    (1u64 << 24) as f32,
    (1u64 << 23) as f32,
    (1u64 << 22) as f32,
    (1u64 << 21) as f32,
    (1u64 << 20) as f32,
    (1u64 << 19) as f32,
    (1u64 << 18) as f32,
    (1u64 << 17) as f32,
    (1u64 << 16) as f32,
    (1u64 << 15) as f32,
    (1u64 << 14) as f32,
    (1u64 << 13) as f32,
    (1u64 << 12) as f32,
    (1u64 << 11) as f32,
    (1u64 << 10) as f32,
    (1u64 << 9) as f32,
    (1u64 << 8) as f32,
    (1u64 << 7) as f32,
    (1u64 << 6) as f32,
    (1u64 << 5) as f32,
    (1u64 << 4) as f32,
    (1u64 << 3) as f32,
    (1u64 << 2) as f32,
    (1u64 << 1) as f32,
];

/// Gekko quantization scale factors (`2^(+scale)` where `scale` is 6-bit signed).
const QUANTIZE_TABLE: [f32; 64] = [
    (1u64 << 0) as f32,
    (1u64 << 1) as f32,
    (1u64 << 2) as f32,
    (1u64 << 3) as f32,
    (1u64 << 4) as f32,
    (1u64 << 5) as f32,
    (1u64 << 6) as f32,
    (1u64 << 7) as f32,
    (1u64 << 8) as f32,
    (1u64 << 9) as f32,
    (1u64 << 10) as f32,
    (1u64 << 11) as f32,
    (1u64 << 12) as f32,
    (1u64 << 13) as f32,
    (1u64 << 14) as f32,
    (1u64 << 15) as f32,
    (1u64 << 16) as f32,
    (1u64 << 17) as f32,
    (1u64 << 18) as f32,
    (1u64 << 19) as f32,
    (1u64 << 20) as f32,
    (1u64 << 21) as f32,
    (1u64 << 22) as f32,
    (1u64 << 23) as f32,
    (1u64 << 24) as f32,
    (1u64 << 25) as f32,
    (1u64 << 26) as f32,
    (1u64 << 27) as f32,
    (1u64 << 28) as f32,
    (1u64 << 29) as f32,
    (1u64 << 30) as f32,
    (1u64 << 31) as f32,
    1.0 / (1u64 << 32) as f32,
    1.0 / (1u64 << 31) as f32,
    1.0 / (1u64 << 30) as f32,
    1.0 / (1u64 << 29) as f32,
    1.0 / (1u64 << 28) as f32,
    1.0 / (1u64 << 27) as f32,
    1.0 / (1u64 << 26) as f32,
    1.0 / (1u64 << 25) as f32,
    1.0 / (1u64 << 24) as f32,
    1.0 / (1u64 << 23) as f32,
    1.0 / (1u64 << 22) as f32,
    1.0 / (1u64 << 21) as f32,
    1.0 / (1u64 << 20) as f32,
    1.0 / (1u64 << 19) as f32,
    1.0 / (1u64 << 18) as f32,
    1.0 / (1u64 << 17) as f32,
    1.0 / (1u64 << 16) as f32,
    1.0 / (1u64 << 15) as f32,
    1.0 / (1u64 << 14) as f32,
    1.0 / (1u64 << 13) as f32,
    1.0 / (1u64 << 12) as f32,
    1.0 / (1u64 << 11) as f32,
    1.0 / (1u64 << 10) as f32,
    1.0 / (1u64 << 9) as f32,
    1.0 / (1u64 << 8) as f32,
    1.0 / (1u64 << 7) as f32,
    1.0 / (1u64 << 6) as f32,
    1.0 / (1u64 << 5) as f32,
    1.0 / (1u64 << 4) as f32,
    1.0 / (1u64 << 3) as f32,
    1.0 / (1u64 << 2) as f32,
    1.0 / (1u64 << 1) as f32,
];

#[inline]
fn clamp_u8(val: f64, scale: usize) -> u8 {
    let v = (val as f32) * QUANTIZE_TABLE[scale];
    if v.is_nan() { 0 } else { v.clamp(0.0, 255.0) as u8 }
}

#[inline]
fn clamp_i8(val: f64, scale: usize) -> u8 {
    let v = (val as f32) * QUANTIZE_TABLE[scale];
    if v.is_nan() { 0 } else { (v.clamp(-128.0, 127.0) as i8) as u8 }
}

#[inline]
fn clamp_u16(val: f64, scale: usize) -> u16 {
    let v = (val as f32) * QUANTIZE_TABLE[scale];
    if v.is_nan() { 0 } else { v.clamp(0.0, 65535.0) as u16 }
}

#[inline]
fn clamp_i16(val: f64, scale: usize) -> u16 {
    let v = (val as f32) * QUANTIZE_TABLE[scale];
    if v.is_nan() { 0 } else { (v.clamp(-32768.0, 32767.0) as i16) as u16 }
}

impl Gekko {
    // --- Paired Singles non-arithmetic moves / merges / select ---

    pub(crate) fn op_ps_sel(&mut self, inst: u32) {
        let a = self.fpr[decode::ra(inst)];
        let b = self.fpr[decode::rb(inst)];
        let c = self.fpr[decode::fc(inst)];
        let r0 = if a.ps0_f64() >= -0.0 { c.ps0 } else { b.ps0 };
        let r1 = if a.ps1_f64() >= -0.0 { c.ps1 } else { b.ps1 };
        self.fpr[decode::rd(inst)].set_both_u64(r0, r1);
        if decode::rc(inst) {
            self.update_cr1();
        }
    }

    pub(crate) fn op_ps_mr(&mut self, inst: u32) {
        self.fpr[decode::rd(inst)] = self.fpr[decode::rb(inst)];
        if decode::rc(inst) {
            self.update_cr1();
        }
    }

    pub(crate) fn op_ps_neg(&mut self, inst: u32) {
        let b = self.fpr[decode::rb(inst)];
        self.fpr[decode::rd(inst)].set_both_u64(b.ps0 ^ DOUBLE_SIGN, b.ps1 ^ DOUBLE_SIGN);
        if decode::rc(inst) {
            self.update_cr1();
        }
    }

    pub(crate) fn op_ps_abs(&mut self, inst: u32) {
        let b = self.fpr[decode::rb(inst)];
        self.fpr[decode::rd(inst)].set_both_u64(b.ps0 & !DOUBLE_SIGN, b.ps1 & !DOUBLE_SIGN);
        if decode::rc(inst) {
            self.update_cr1();
        }
    }

    pub(crate) fn op_ps_nabs(&mut self, inst: u32) {
        let b = self.fpr[decode::rb(inst)];
        self.fpr[decode::rd(inst)].set_both_u64(b.ps0 | DOUBLE_SIGN, b.ps1 | DOUBLE_SIGN);
        if decode::rc(inst) {
            self.update_cr1();
        }
    }

    pub(crate) fn op_ps_merge00(&mut self, inst: u32) {
        let a = self.fpr[decode::ra(inst)].ps0;
        let b = self.fpr[decode::rb(inst)].ps0;
        self.fpr[decode::rd(inst)].set_both_u64(a, b);
        if decode::rc(inst) {
            self.update_cr1();
        }
    }

    pub(crate) fn op_ps_merge01(&mut self, inst: u32) {
        let a = self.fpr[decode::ra(inst)].ps0;
        let b = self.fpr[decode::rb(inst)].ps1;
        self.fpr[decode::rd(inst)].set_both_u64(a, b);
        if decode::rc(inst) {
            self.update_cr1();
        }
    }

    pub(crate) fn op_ps_merge10(&mut self, inst: u32) {
        let a = self.fpr[decode::ra(inst)].ps1;
        let b = self.fpr[decode::rb(inst)].ps0;
        self.fpr[decode::rd(inst)].set_both_u64(a, b);
        if decode::rc(inst) {
            self.update_cr1();
        }
    }

    pub(crate) fn op_ps_merge11(&mut self, inst: u32) {
        let a = self.fpr[decode::ra(inst)].ps1;
        let b = self.fpr[decode::rb(inst)].ps1;
        self.fpr[decode::rd(inst)].set_both_u64(a, b);
        if decode::rc(inst) {
            self.update_cr1();
        }
    }

    // --- Paired Singles comparisons ---

    pub(crate) fn op_ps_cmpu0(&mut self, inst: u32) {
        let a = self.fpr[decode::ra(inst)].ps0_f64();
        let b = self.fpr[decode::rb(inst)].ps0_f64();
        self.fp_compare_unordered(decode::crfd(inst), a, b);
    }

    pub(crate) fn op_ps_cmpo0(&mut self, inst: u32) {
        let a = self.fpr[decode::ra(inst)].ps0_f64();
        let b = self.fpr[decode::rb(inst)].ps0_f64();
        self.fp_compare_ordered(decode::crfd(inst), a, b);
    }

    pub(crate) fn op_ps_cmpu1(&mut self, inst: u32) {
        let a = self.fpr[decode::ra(inst)].ps1_f64();
        let b = self.fpr[decode::rb(inst)].ps1_f64();
        self.fp_compare_unordered(decode::crfd(inst), a, b);
    }

    pub(crate) fn op_ps_cmpo1(&mut self, inst: u32) {
        let a = self.fpr[decode::ra(inst)].ps1_f64();
        let b = self.fpr[decode::rb(inst)].ps1_f64();
        self.fp_compare_ordered(decode::crfd(inst), a, b);
    }

    // --- Paired Singles arithmetic ---

    pub(crate) fn op_ps_add(&mut self, inst: u32) {
        let a = self.fpr[decode::ra(inst)];
        let b = self.fpr[decode::rb(inst)];
        let r0 = self.fp_add(a.ps0_f64(), b.ps0_f64()).value;
        let r1 = self.fp_add(a.ps1_f64(), b.ps1_f64()).value;
        let ps0 = force_single(self.fpscr, r0);
        let ps1 = force_single(self.fpscr, r1);
        self.fpr[decode::rd(inst)].set_both_f32(ps0, ps1);
        self.update_fprf_single(ps0);
        if decode::rc(inst) {
            self.update_cr1();
        }
    }

    pub(crate) fn op_ps_sub(&mut self, inst: u32) {
        let a = self.fpr[decode::ra(inst)];
        let b = self.fpr[decode::rb(inst)];
        let r0 = self.fp_sub(a.ps0_f64(), b.ps0_f64()).value;
        let r1 = self.fp_sub(a.ps1_f64(), b.ps1_f64()).value;
        let ps0 = force_single(self.fpscr, r0);
        let ps1 = force_single(self.fpscr, r1);
        self.fpr[decode::rd(inst)].set_both_f32(ps0, ps1);
        self.update_fprf_single(ps0);
        if decode::rc(inst) {
            self.update_cr1();
        }
    }

    pub(crate) fn op_ps_mul(&mut self, inst: u32) {
        let a = self.fpr[decode::ra(inst)];
        let c = self.fpr[decode::fc(inst)];
        let c0 = force_25bit(c.ps0_f64());
        let c1 = force_25bit(c.ps1_f64());
        let r0 = self.fp_mul(a.ps0_f64(), c0).value;
        let r1 = self.fp_mul(a.ps1_f64(), c1).value;
        let ps0 = force_single(self.fpscr, r0);
        let ps1 = force_single(self.fpscr, r1);
        self.fpr[decode::rd(inst)].set_both_f32(ps0, ps1);
        self.update_fprf_single(ps0);
        if decode::rc(inst) {
            self.update_cr1();
        }
    }

    pub(crate) fn op_ps_div(&mut self, inst: u32) {
        let a = self.fpr[decode::ra(inst)];
        let b = self.fpr[decode::rb(inst)];
        let r0 = self.fp_div(a.ps0_f64(), b.ps0_f64()).value;
        let r1 = self.fp_div(a.ps1_f64(), b.ps1_f64()).value;
        let ps0 = force_single(self.fpscr, r0);
        let ps1 = force_single(self.fpscr, r1);
        self.fpr[decode::rd(inst)].set_both_f32(ps0, ps1);
        self.update_fprf_single(ps0);
        if decode::rc(inst) {
            self.update_cr1();
        }
    }

    pub(crate) fn op_ps_madd(&mut self, inst: u32) {
        let a = self.fpr[decode::ra(inst)];
        let b = self.fpr[decode::rb(inst)];
        let c = self.fpr[decode::fc(inst)];
        let r0 = self.fp_madd_msub::<false, true>(a.ps0_f64(), c.ps0_f64(), b.ps0_f64()).value;
        let r1 = self.fp_madd_msub::<false, true>(a.ps1_f64(), c.ps1_f64(), b.ps1_f64()).value;
        let ps0 = force_single(self.fpscr, r0);
        let ps1 = force_single(self.fpscr, r1);
        self.fpr[decode::rd(inst)].set_both_f32(ps0, ps1);
        self.update_fprf_single(ps0);
        if decode::rc(inst) {
            self.update_cr1();
        }
    }

    pub(crate) fn op_ps_msub(&mut self, inst: u32) {
        let a = self.fpr[decode::ra(inst)];
        let b = self.fpr[decode::rb(inst)];
        let c = self.fpr[decode::fc(inst)];
        let r0 = self.fp_madd_msub::<true, true>(a.ps0_f64(), c.ps0_f64(), b.ps0_f64()).value;
        let r1 = self.fp_madd_msub::<true, true>(a.ps1_f64(), c.ps1_f64(), b.ps1_f64()).value;
        let ps0 = force_single(self.fpscr, r0);
        let ps1 = force_single(self.fpscr, r1);
        self.fpr[decode::rd(inst)].set_both_f32(ps0, ps1);
        self.update_fprf_single(ps0);
        if decode::rc(inst) {
            self.update_cr1();
        }
    }

    pub(crate) fn op_ps_nmadd(&mut self, inst: u32) {
        let a = self.fpr[decode::ra(inst)];
        let b = self.fpr[decode::rb(inst)];
        let c = self.fpr[decode::fc(inst)];
        let r0 = self.fp_madd_msub::<false, true>(a.ps0_f64(), c.ps0_f64(), b.ps0_f64()).value;
        let r1 = self.fp_madd_msub::<false, true>(a.ps1_f64(), c.ps1_f64(), b.ps1_f64()).value;
        let t0 = force_single(self.fpscr, r0);
        let t1 = force_single(self.fpscr, r1);
        let ps0 = if t0.is_nan() { t0 } else { -t0 };
        let ps1 = if t1.is_nan() { t1 } else { -t1 };
        self.fpr[decode::rd(inst)].set_both_f32(ps0, ps1);
        self.update_fprf_single(ps0);
        if decode::rc(inst) {
            self.update_cr1();
        }
    }

    pub(crate) fn op_ps_nmsub(&mut self, inst: u32) {
        let a = self.fpr[decode::ra(inst)];
        let b = self.fpr[decode::rb(inst)];
        let c = self.fpr[decode::fc(inst)];
        let r0 = self.fp_madd_msub::<true, true>(a.ps0_f64(), c.ps0_f64(), b.ps0_f64()).value;
        let r1 = self.fp_madd_msub::<true, true>(a.ps1_f64(), c.ps1_f64(), b.ps1_f64()).value;
        let t0 = force_single(self.fpscr, r0);
        let t1 = force_single(self.fpscr, r1);
        let ps0 = if t0.is_nan() { t0 } else { -t0 };
        let ps1 = if t1.is_nan() { t1 } else { -t1 };
        self.fpr[decode::rd(inst)].set_both_f32(ps0, ps1);
        self.update_fprf_single(ps0);
        if decode::rc(inst) {
            self.update_cr1();
        }
    }

    pub(crate) fn op_ps_muls0(&mut self, inst: u32) {
        let a = self.fpr[decode::ra(inst)];
        let c0 = force_25bit(self.fpr[decode::fc(inst)].ps0_f64());
        let r0 = self.fp_mul(a.ps0_f64(), c0).value;
        let r1 = self.fp_mul(a.ps1_f64(), c0).value;
        let ps0 = force_single(self.fpscr, r0);
        let ps1 = force_single(self.fpscr, r1);
        self.fpr[decode::rd(inst)].set_both_f32(ps0, ps1);
        self.update_fprf_single(ps0);
        if decode::rc(inst) {
            self.update_cr1();
        }
    }

    pub(crate) fn op_ps_muls1(&mut self, inst: u32) {
        let a = self.fpr[decode::ra(inst)];
        let c1 = force_25bit(self.fpr[decode::fc(inst)].ps1_f64());
        let r0 = self.fp_mul(a.ps0_f64(), c1).value;
        let r1 = self.fp_mul(a.ps1_f64(), c1).value;
        let ps0 = force_single(self.fpscr, r0);
        let ps1 = force_single(self.fpscr, r1);
        self.fpr[decode::rd(inst)].set_both_f32(ps0, ps1);
        self.update_fprf_single(ps0);
        if decode::rc(inst) {
            self.update_cr1();
        }
    }

    pub(crate) fn op_ps_madds0(&mut self, inst: u32) {
        let a = self.fpr[decode::ra(inst)];
        let b = self.fpr[decode::rb(inst)];
        let c0 = self.fpr[decode::fc(inst)].ps0_f64();
        let r0 = self.fp_madd_msub::<false, true>(a.ps0_f64(), c0, b.ps0_f64()).value;
        let r1 = self.fp_madd_msub::<false, true>(a.ps1_f64(), c0, b.ps1_f64()).value;
        let ps0 = force_single(self.fpscr, r0);
        let ps1 = force_single(self.fpscr, r1);
        self.fpr[decode::rd(inst)].set_both_f32(ps0, ps1);
        self.update_fprf_single(ps0);
        if decode::rc(inst) {
            self.update_cr1();
        }
    }

    pub(crate) fn op_ps_madds1(&mut self, inst: u32) {
        let a = self.fpr[decode::ra(inst)];
        let b = self.fpr[decode::rb(inst)];
        let c1 = self.fpr[decode::fc(inst)].ps1_f64();
        let r0 = self.fp_madd_msub::<false, true>(a.ps0_f64(), c1, b.ps0_f64()).value;
        let r1 = self.fp_madd_msub::<false, true>(a.ps1_f64(), c1, b.ps1_f64()).value;
        let ps0 = force_single(self.fpscr, r0);
        let ps1 = force_single(self.fpscr, r1);
        self.fpr[decode::rd(inst)].set_both_f32(ps0, ps1);
        self.update_fprf_single(ps0);
        if decode::rc(inst) {
            self.update_cr1();
        }
    }

    pub(crate) fn op_ps_sum0(&mut self, inst: u32) {
        let a = self.fpr[decode::ra(inst)];
        let b = self.fpr[decode::rb(inst)];
        let c = self.fpr[decode::fc(inst)];
        let r0 = self.fp_add(a.ps0_f64(), b.ps1_f64()).value;
        let ps0 = force_single(self.fpscr, r0);
        let ps1 = force_single(self.fpscr, c.ps1_f64());
        self.fpr[decode::rd(inst)].set_both_f32(ps0, ps1);
        self.update_fprf_single(ps0);
        if decode::rc(inst) {
            self.update_cr1();
        }
    }

    pub(crate) fn op_ps_sum1(&mut self, inst: u32) {
        let a = self.fpr[decode::ra(inst)];
        let b = self.fpr[decode::rb(inst)];
        let c = self.fpr[decode::fc(inst)];
        let ps0 = force_single(self.fpscr, c.ps0_f64());
        let r1 = self.fp_add(a.ps0_f64(), b.ps1_f64()).value;
        let ps1 = force_single(self.fpscr, r1);
        self.fpr[decode::rd(inst)].set_both_f32(ps0, ps1);
        self.update_fprf_single(ps1);
        if decode::rc(inst) {
            self.update_cr1();
        }
    }

    pub(crate) fn op_ps_res(&mut self, inst: u32) {
        let a = self.fpr[decode::rb(inst)].ps0_f64();
        let b = self.fpr[decode::rb(inst)].ps1_f64();
        if a == 0.0 || b == 0.0 {
            self.set_fp_exception(fpscr_bits::ZX);
            self.clear_fi_fr();
        }
        if a.is_nan() || a.is_infinite() || b.is_nan() || b.is_infinite() {
            self.clear_fi_fr();
        }
        if is_snan(a) || is_snan(b) {
            self.set_fp_exception(fpscr_bits::VXSNAN);
        }
        let ps0 = approximate_reciprocal(a);
        let ps1 = approximate_reciprocal(b);
        self.fpr[decode::rd(inst)].set_both_f64(ps0, ps1);
        self.update_fprf_single(ps0 as f32);
        if decode::rc(inst) {
            self.update_cr1();
        }
    }

    pub(crate) fn op_ps_rsqrte(&mut self, inst: u32) {
        let a = self.fpr[decode::rb(inst)].ps0_f64();
        let b = self.fpr[decode::rb(inst)].ps1_f64();
        if a == 0.0 || b == 0.0 {
            self.set_fp_exception(fpscr_bits::ZX);
            self.clear_fi_fr();
        }
        if a < 0.0 || b < 0.0 {
            self.set_fp_exception(fpscr_bits::VXSQRT);
            self.clear_fi_fr();
        }
        if a.is_nan() || a.is_infinite() || b.is_nan() || b.is_infinite() {
            self.clear_fi_fr();
        }
        if is_snan(a) || is_snan(b) {
            self.set_fp_exception(fpscr_bits::VXSNAN);
        }
        let ps0 = force_single(self.fpscr, approximate_reciprocal_sqrt(a));
        let ps1 = force_single(self.fpscr, approximate_reciprocal_sqrt(b));
        self.fpr[decode::rd(inst)].set_both_f32(ps0, ps1);
        self.update_fprf_single(ps0);
        if decode::rc(inst) {
            self.update_cr1();
        }
    }

    // --- Quantized Paired Single Loads / Stores (`psq_l*`, `psq_st*`) ---

    fn dequantize_load<B: Bus>(
        &mut self,
        bus: &mut B,
        ea: u32,
        gqr_idx: usize,
        fd: usize,
        scalar: bool,
    ) -> bool {
        let gqr = Gqr(self.spr[spr::GQR0 + gqr_idx]);
        let ld_type = gqr.ld_type();
        let scale = DEQUANTIZE_TABLE[gqr.ld_scale()];

        let (ps0, ps1) = match ld_type {
            0 => {
                // Single-precision float (ignores scale).
                if scalar {
                    let Some(v0) = self.read32(bus, ea) else {
                        return false;
                    };
                    (convert_to_double(v0), 1.0_f64.to_bits())
                } else {
                    let Some(raw) = self.read64(bus, ea) else {
                        return false;
                    };
                    (convert_to_double((raw >> 32) as u32), convert_to_double(raw as u32))
                }
            }
            4 => {
                // u8
                if scalar {
                    let Some(v0) = self.read8(bus, ea) else {
                        return false;
                    };
                    ((f64::from(f32::from(v0) * scale)).to_bits(), 1.0_f64.to_bits())
                } else {
                    let Some(raw) = self.read16(bus, ea) else {
                        return false;
                    };
                    let v0 = (raw >> 8) as u8;
                    let v1 = raw as u8;
                    (
                        f64::from(f32::from(v0) * scale).to_bits(),
                        f64::from(f32::from(v1) * scale).to_bits(),
                    )
                }
            }
            5 => {
                // u16
                if scalar {
                    let Some(v0) = self.read16(bus, ea) else {
                        return false;
                    };
                    (f64::from(f32::from(v0) * scale).to_bits(), 1.0_f64.to_bits())
                } else {
                    let Some(raw) = self.read32(bus, ea) else {
                        return false;
                    };
                    let v0 = (raw >> 16) as u16;
                    let v1 = raw as u16;
                    (
                        f64::from(f32::from(v0) * scale).to_bits(),
                        f64::from(f32::from(v1) * scale).to_bits(),
                    )
                }
            }
            6 => {
                // i8
                if scalar {
                    let Some(v0) = self.read8(bus, ea) else {
                        return false;
                    };
                    (f64::from(f32::from(v0 as i8) * scale).to_bits(), 1.0_f64.to_bits())
                } else {
                    let Some(raw) = self.read16(bus, ea) else {
                        return false;
                    };
                    let v0 = (raw >> 8) as i8;
                    let v1 = raw as i8;
                    (
                        f64::from(f32::from(v0) * scale).to_bits(),
                        f64::from(f32::from(v1) * scale).to_bits(),
                    )
                }
            }
            7 => {
                // i16
                if scalar {
                    let Some(v0) = self.read16(bus, ea) else {
                        return false;
                    };
                    (f64::from(f32::from(v0 as i16) * scale).to_bits(), 1.0_f64.to_bits())
                } else {
                    let Some(raw) = self.read32(bus, ea) else {
                        return false;
                    };
                    let v0 = (raw >> 16) as i16;
                    let v1 = raw as i16;
                    (
                        f64::from(f32::from(v0) * scale).to_bits(),
                        f64::from(f32::from(v1) * scale).to_bits(),
                    )
                }
            }
            _ => (0, 0),
        };

        self.fpr[fd].set_both_u64(ps0, ps1);
        true
    }

    fn quantize_store<B: Bus>(
        &mut self,
        bus: &mut B,
        ea: u32,
        gqr_idx: usize,
        fs: usize,
        scalar: bool,
    ) -> bool {
        let gqr = Gqr(self.spr[spr::GQR0 + gqr_idx]);
        let st_type = gqr.st_type();
        let st_scale = gqr.st_scale();
        let src = self.fpr[fs];

        match st_type {
            0 => {
                // Single-precision float (with FTZ).
                let c0 = convert_to_single_ftz(src.ps0);
                if scalar {
                    self.write32(bus, ea, c0)
                } else {
                    let c1 = convert_to_single_ftz(src.ps1);
                    self.write64(bus, ea, (u64::from(c0) << 32) | u64::from(c1))
                }
            }
            4 => {
                let c0 = clamp_u8(src.ps0_f64(), st_scale);
                if scalar {
                    self.write8(bus, ea, c0)
                } else {
                    let c1 = clamp_u8(src.ps1_f64(), st_scale);
                    self.write16(bus, ea, (u16::from(c0) << 8) | u16::from(c1))
                }
            }
            5 => {
                let c0 = clamp_u16(src.ps0_f64(), st_scale);
                if scalar {
                    self.write16(bus, ea, c0)
                } else {
                    let c1 = clamp_u16(src.ps1_f64(), st_scale);
                    self.write32(bus, ea, (u32::from(c0) << 16) | u32::from(c1))
                }
            }
            6 => {
                let c0 = clamp_i8(src.ps0_f64(), st_scale);
                if scalar {
                    self.write8(bus, ea, c0)
                } else {
                    let c1 = clamp_i8(src.ps1_f64(), st_scale);
                    self.write16(bus, ea, (u16::from(c0) << 8) | u16::from(c1))
                }
            }
            7 => {
                let c0 = clamp_i16(src.ps0_f64(), st_scale);
                if scalar {
                    self.write16(bus, ea, c0)
                } else {
                    let c1 = clamp_i16(src.ps1_f64(), st_scale);
                    self.write32(bus, ea, (u32::from(c0) << 16) | u32::from(c1))
                }
            }
            _ => true,
        }
    }

    pub(crate) fn op_psq_l<B: Bus>(&mut self, bus: &mut B, inst: u32, update: bool) {
        let ra = decode::ra(inst);
        let disp = decode::simm12(inst) as u32;
        let ea = if update || ra != 0 { self.gpr[ra].wrapping_add(disp) } else { disp };
        if self.dequantize_load(bus, ea, decode::psq_i(inst), decode::rd(inst), decode::psq_w(inst))
            && update
        {
            self.gpr[ra] = ea;
        }
    }

    pub(crate) fn op_psq_st<B: Bus>(&mut self, bus: &mut B, inst: u32, update: bool) {
        let ra = decode::ra(inst);
        let disp = decode::simm12(inst) as u32;
        let ea = if update || ra != 0 { self.gpr[ra].wrapping_add(disp) } else { disp };
        if self.quantize_store(bus, ea, decode::psq_i(inst), decode::rs(inst), decode::psq_w(inst))
            && update
        {
            self.gpr[ra] = ea;
        }
    }

    pub(crate) fn op_psq_lx<B: Bus>(&mut self, bus: &mut B, inst: u32, update: bool) {
        let ra = decode::ra(inst);
        let rb = self.gpr[decode::rb(inst)];
        let ea = if update || ra != 0 { self.gpr[ra].wrapping_add(rb) } else { rb };
        if self.dequantize_load(
            bus,
            ea,
            decode::psq_ix(inst),
            decode::rd(inst),
            decode::psq_wx(inst),
        ) && update
        {
            self.gpr[ra] = ea;
        }
    }

    pub(crate) fn op_psq_stx<B: Bus>(&mut self, bus: &mut B, inst: u32, update: bool) {
        let ra = decode::ra(inst);
        let rb = self.gpr[decode::rb(inst)];
        let ea = if update || ra != 0 { self.gpr[ra].wrapping_add(rb) } else { rb };
        if self.quantize_store(
            bus,
            ea,
            decode::psq_ix(inst),
            decode::rs(inst),
            decode::psq_wx(inst),
        ) && update
        {
            self.gpr[ra] = ea;
        }
    }
}
