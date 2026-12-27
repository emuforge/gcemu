//! IEEE-754 double and single precision Gekko Floating-Point Unit (FPU).
//!
//! Implements all PowerPC 750CXe scalar floating-point instructions, exact
//! `FPSCR` flags (`FX`, `FEX`, `VX*`, `OX`, `UX`, `ZX`, `XX`, `FR`, `FI`,
//! `FPRF`), Non-IEEE (`NI`) flush-to-zero mode, all four IEEE-754 rounding
//! modes in safe Rust (`#![forbid(unsafe_code)]`), Gekko single-precision FMA
//! single-rounding error correction, and exact hardware lookup tables for
//! `fres` / `frsqrte`.

use crate::Gekko;
use crate::decode;
use crate::regs::{fpscr_bits, msr_bits, prog_cause};

/// Canonical PowerPC quiet NaN (`0x7FF8_0000_0000_0000`).
pub(crate) const PPC_NAN: f64 = f64::from_bits(0x7FF8_0000_0000_0000);

const DOUBLE_SIGN: u64 = 0x8000_0000_0000_0000;
const DOUBLE_EXP: u64 = 0x7FF0_0000_0000_0000;
const DOUBLE_FRAC: u64 = 0x000F_FFFF_FFFF_FFFF;
const DOUBLE_QBIT: u64 = 0x0008_0000_0000_0000;

const FLOAT_SIGN: u32 = 0x8000_0000;
const FLOAT_EXP: u32 = 0x7F80_0000;
const FLOAT_FRAC: u32 = 0x007F_FFFF;

/// PowerPC `FPRF` 5-bit result class constants.
mod fp_class {
    pub const QNAN: u32 = 0x11;
    pub const NINF: u32 = 0x09;
    pub const NN: u32 = 0x08;
    pub const ND: u32 = 0x18;
    pub const NZ: u32 = 0x12;
    pub const PZ: u32 = 0x02;
    pub const PD: u32 = 0x14;
    pub const PN: u32 = 0x04;
    pub const PINF: u32 = 0x05;
}

/// PowerPC 4-bit FPCC comparison flags (`<`, `>`, `=`, `?`).
mod fpcc {
    pub const FL: u32 = 8;
    pub const FG: u32 = 4;
    pub const FE: u32 = 2;
    pub const FU: u32 = 1;
}

/// Hardware lookup table for `frsqrte` / `ps_rsqrte` (Dolphin reference, GPL-2.0-or-later).
const FRSQRTE_TABLE: [(i32, i32); 32] = [
    (0x1a7_e800, -0x568),
    (0x17c_b800, -0x4f3),
    (0x155_2800, -0x48d),
    (0x130_c000, -0x435),
    (0x10f_2000, -0x3e7),
    (0x0ef_f000, -0x3a2),
    (0x0d2_e000, -0x365),
    (0x0b7_c000, -0x32e),
    (0x09e_5000, -0x2fc),
    (0x086_7000, -0x2d0),
    (0x06f_f000, -0x2a8),
    (0x05a_b800, -0x283),
    (0x046_a000, -0x261),
    (0x033_9800, -0x243),
    (0x021_8800, -0x226),
    (0x010_5800, -0x20b),
    (0x3ff_a000, -0x7a4),
    (0x3c2_9000, -0x700),
    (0x38a_a000, -0x670),
    (0x357_2000, -0x5f2),
    (0x327_9000, -0x584),
    (0x2fb_7000, -0x524),
    (0x2d2_6000, -0x4cc),
    (0x2ac_0000, -0x47e),
    (0x288_1000, -0x43a),
    (0x266_5000, -0x3fa),
    (0x246_8000, -0x3c2),
    (0x228_7000, -0x38e),
    (0x20c_1000, -0x35e),
    (0x1f1_2000, -0x332),
    (0x1d7_9000, -0x30a),
    (0x1bf_4000, -0x2e6),
];

/// Hardware lookup table for `fres` / `ps_res` (Dolphin reference, GPL-2.0-or-later).
const FRES_TABLE: [(i32, i32); 32] = [
    (0x7f_f800, 0x3e1),
    (0x78_3800, 0x3a7),
    (0x70_ea00, 0x371),
    (0x6a_0800, 0x340),
    (0x63_8800, 0x313),
    (0x5d_6200, 0x2ea),
    (0x57_9000, 0x2c4),
    (0x52_0800, 0x2a0),
    (0x4c_c800, 0x27f),
    (0x47_ca00, 0x261),
    (0x43_0800, 0x245),
    (0x3e_8000, 0x22a),
    (0x3a_2c00, 0x212),
    (0x36_0800, 0x1fb),
    (0x32_1400, 0x1e5),
    (0x2e_4a00, 0x1d1),
    (0x2a_a800, 0x1be),
    (0x27_2c00, 0x1ac),
    (0x23_d600, 0x19b),
    (0x20_9e00, 0x18b),
    (0x1d_8800, 0x17c),
    (0x1a_9000, 0x16e),
    (0x17_ae00, 0x15b),
    (0x14_f800, 0x15b),
    (0x12_4400, 0x143),
    (0x0f_be00, 0x143),
    (0x0d_3800, 0x12d),
    (0x0a_de00, 0x12d),
    (0x08_8400, 0x11a),
    (0x06_5000, 0x11a),
    (0x04_1c00, 0x108),
    (0x02_0c00, 0x106),
];

/// Returns `true` if `d` is an IEEE-754 signaling NaN.
#[inline(always)]
#[must_use]
pub(crate) const fn is_snan(d: f64) -> bool {
    let bits = d.to_bits();
    (bits & DOUBLE_EXP) == DOUBLE_EXP && (bits & DOUBLE_FRAC) != 0 && (bits & DOUBLE_QBIT) == 0
}

/// Converts a signaling NaN to a quiet NaN (preserving sign and payload).
#[inline(always)]
#[must_use]
pub(crate) const fn make_quiet(d: f64) -> f64 {
    f64::from_bits(d.to_bits() | DOUBLE_QBIT)
}

/// Flushes a subnormal `f32` to signed zero.
#[inline(always)]
#[must_use]
pub(crate) const fn flush_to_zero_f32(f: f32) -> f32 {
    let mut bits = f.to_bits();
    if (bits & FLOAT_EXP) == 0 {
        bits &= FLOAT_SIGN;
    }
    f32::from_bits(bits)
}

/// Flushes a subnormal `f64` to signed zero.
#[inline(always)]
#[must_use]
pub(crate) const fn flush_to_zero_f64(d: f64) -> f64 {
    let mut bits = d.to_bits();
    if (bits & DOUBLE_EXP) == 0 {
        bits &= DOUBLE_SIGN;
    }
    f64::from_bits(bits)
}

/// Computes the 5-bit PowerPC `FPRF` classification for an `f64`.
#[inline]
#[must_use]
pub(crate) const fn classify_double(d: f64) -> u32 {
    let bits = d.to_bits();
    let neg = (bits & DOUBLE_SIGN) != 0;
    let exp = bits & DOUBLE_EXP;
    if exp > 0 && exp < DOUBLE_EXP {
        return if neg { fp_class::NN } else { fp_class::PN };
    }
    let frac = bits & DOUBLE_FRAC;
    if frac != 0 {
        if exp != 0 {
            return fp_class::QNAN;
        }
        return if neg { fp_class::ND } else { fp_class::PD };
    }
    if exp != 0 {
        return if neg { fp_class::NINF } else { fp_class::PINF };
    }
    if neg { fp_class::NZ } else { fp_class::PZ }
}

/// Computes the 5-bit PowerPC `FPRF` classification for an `f32`.
#[inline]
#[must_use]
pub(crate) const fn classify_float(f: f32) -> u32 {
    let bits = f.to_bits();
    let neg = (bits & FLOAT_SIGN) != 0;
    let exp = bits & FLOAT_EXP;
    if exp > 0 && exp < FLOAT_EXP {
        return if neg { fp_class::NN } else { fp_class::PN };
    }
    let frac = bits & FLOAT_FRAC;
    if frac != 0 {
        if exp != 0 {
            return fp_class::QNAN;
        }
        return if neg { fp_class::ND } else { fp_class::PD };
    }
    if exp != 0 {
        return if neg { fp_class::NINF } else { fp_class::PINF };
    }
    if neg { fp_class::NZ } else { fp_class::PZ }
}

/// Converts a 64-bit FPR bit pattern into a 32-bit IEEE-754 single for `stfs*`.
#[inline]
#[must_use]
pub(crate) const fn convert_to_single(x: u64) -> u32 {
    let exp = ((x >> 52) & 0x7FF) as u32;
    if exp > 896 || (x & !DOUBLE_SIGN) == 0 {
        (((x >> 32) & 0xC000_0000) | ((x >> 29) & 0x3FFF_FFFF)) as u32
    } else if exp >= 874 {
        let mut t = (0x8000_0000u64 | ((x & DOUBLE_FRAC) >> 21)) as u32;
        t >>= 905 - exp;
        t |= ((x >> 32) & 0x8000_0000) as u32;
        t
    } else {
        (((x >> 32) & 0xC000_0000) | ((x >> 29) & 0x3FFF_FFFF)) as u32
    }
}

/// Converts a 64-bit FPR bit pattern into a 32-bit float with FTZ (used by `psq_st*`).
#[inline]
#[must_use]
pub(crate) const fn convert_to_single_ftz(x: u64) -> u32 {
    let exp = ((x >> 52) & 0x7FF) as u32;
    if exp > 896 || (x & !DOUBLE_SIGN) == 0 {
        (((x >> 32) & 0xC000_0000) | ((x >> 29) & 0x3FFF_FFFF)) as u32
    } else {
        ((x >> 32) & 0x8000_0000) as u32
    }
}

/// Widens a 32-bit IEEE-754 single from memory into a 64-bit FPR representation
/// (`lfs*` and `psq_l*` float mode), preserving NaN payloads bit-for-bit.
#[inline]
#[must_use]
pub(crate) const fn convert_to_double(value: u32) -> u64 {
    let x = value as u64;
    let mut exp = (x >> 23) & 0xFF;
    let mut frac = x & 0x007F_FFFF;

    if exp > 0 && exp < 255 {
        let y = if (exp >> 7) == 0 { 1u64 } else { 0u64 };
        let z = (y << 61) | (y << 60) | (y << 59);
        ((x & 0xC000_0000) << 32) | z | ((x & 0x3FFF_FFFF) << 29)
    } else if exp == 0 && frac != 0 {
        exp = 1023 - 126;
        while (frac & 0x0080_0000) == 0 {
            frac <<= 1;
            exp -= 1;
        }
        ((x & 0x8000_0000) << 32) | (exp << 52) | ((frac & 0x007F_FFFF) << 29)
    } else {
        let y = exp >> 7;
        let z = (y << 61) | (y << 60) | (y << 59);
        ((x & 0xC000_0000) << 32) | z | ((x & 0x3FFF_FFFF) << 29)
    }
}

/// Rounds `frC` operand mantissa to 25 bits as Gekko hardware does for single-precision multiply/FMA.
#[inline]
#[must_use]
pub(crate) fn force_25bit(d: f64) -> f64 {
    let mut integral = d.to_bits();
    let exp = integral & DOUBLE_EXP;
    let frac = integral & DOUBLE_FRAC;
    if exp == 0 && frac != 0 {
        let mut keep_mask: i64 = -0x0800_0000i64; // 0xFFFF_FFFF_F800_0000
        let mut round: u64 = 0x0800_0000;
        let shift = frac.leading_zeros() - (63 - 52);
        keep_mask >>= shift;
        round >>= shift;
        integral = (integral & (keep_mask as u64)).wrapping_add(integral & round);
    } else {
        integral = (integral & 0xFFFF_FFFF_F800_0000).wrapping_add(integral & 0x0800_0000);
    }
    f64::from_bits(integral)
}

/// Adjusts a round-to-nearest `f64` result for directed rounding modes (`RN != 0`).
#[inline]
fn adjust_directed_f64(rn: u32, nearest: f64, rem_sign: i32, finite_inputs: bool) -> f64 {
    if rn == 0 || nearest.is_nan() {
        return nearest;
    }
    if nearest.is_infinite() && finite_inputs {
        let neg = nearest.is_sign_negative();
        return match rn {
            1 => {
                if neg {
                    f64::MIN
                } else {
                    f64::MAX
                }
            }
            2 if neg => f64::MIN,
            3 if !neg => f64::MAX,
            _ => nearest,
        };
    }
    if rem_sign == 0 {
        return nearest;
    }
    match rn {
        1 => {
            // Towards zero.
            if nearest > 0.0 && rem_sign < 0 {
                nearest.next_down()
            } else if nearest < 0.0 && rem_sign > 0 {
                nearest.next_up()
            } else {
                nearest
            }
        }
        2 => {
            // Towards +infinity.
            if rem_sign > 0 { nearest.next_up() } else { nearest }
        }
        3 => {
            // Towards -infinity.
            if rem_sign < 0 { nearest.next_down() } else { nearest }
        }
        _ => nearest,
    }
}

/// Converts an `f64` to `f32` honoring `FPSCR.RN` and `FPSCR.NI` (including
/// Gekko's pre-rounding subnormal flush quirk).
#[inline]
#[must_use]
pub(crate) fn force_single(fpscr: u32, value: f64) -> f32 {
    let ni = (fpscr & fpscr_bits::NI) != 0;
    if ni {
        const SMALLEST_NORMAL_SINGLE: u64 = 0x3810_0000_0000_0000;
        let mag = value.to_bits() & (DOUBLE_EXP | DOUBLE_FRAC);
        if mag < SMALLEST_NORMAL_SINGLE {
            let sign_f32 = ((value.to_bits() & DOUBLE_SIGN) >> 32) as u32;
            return f32::from_bits(sign_f32);
        }
    }

    let rn = fpscr & fpscr_bits::RN_MASK;
    let mut x = value as f32;
    if rn != 0 && value.is_finite() {
        if x.is_infinite() {
            let neg = x.is_sign_negative();
            x = match rn {
                1 => {
                    if neg {
                        f32::MIN
                    } else {
                        f32::MAX
                    }
                }
                2 if neg => f32::MIN,
                3 if !neg => f32::MAX,
                _ => x,
            };
        } else {
            let diff = value - f64::from(x);
            if diff != 0.0 {
                x = match rn {
                    1 => {
                        if x > 0.0 && diff < 0.0 {
                            x.next_down()
                        } else if x < 0.0 && diff > 0.0 {
                            x.next_up()
                        } else {
                            x
                        }
                    }
                    2 if diff > 0.0 => x.next_up(),
                    3 if diff < 0.0 => x.next_down(),
                    _ => x,
                };
            }
        }
    }

    if ni { flush_to_zero_f32(x) } else { x }
}

/// Applies `FPSCR.NI` flush-to-zero to a double-precision result.
#[inline(always)]
#[must_use]
pub(crate) fn force_double(fpscr: u32, value: f64) -> f64 {
    if (fpscr & fpscr_bits::NI) != 0 { flush_to_zero_f64(value) } else { value }
}

/// Exact Gekko hardware `frsqrte` / `ps_rsqrte` approximation.
#[must_use]
pub(crate) fn approximate_reciprocal_sqrt(val: f64) -> f64 {
    let mut integral = val.to_bits() as i64;
    let mut mantissa = integral & ((1i64 << 52) - 1);
    let sign = integral & (i64::MIN);
    let mut exponent = integral & (0x7FFi64 << 52);

    if mantissa == 0 && exponent == 0 {
        return if sign != 0 { f64::NEG_INFINITY } else { f64::INFINITY };
    }
    if exponent == (0x7FFi64 << 52) {
        if mantissa == 0 {
            return if sign != 0 { PPC_NAN } else { 0.0 };
        }
        return make_quiet(val);
    }
    if sign != 0 {
        return PPC_NAN;
    }

    if exponent == 0 {
        while (mantissa & (1i64 << 52)) == 0 {
            exponent -= 1i64 << 52;
            mantissa <<= 1;
        }
        mantissa &= (1i64 << 52) - 1;
        exponent += 1i64 << 52;
    }

    let exp_lsb = exponent & (1i64 << 52);
    exponent = ((0x3FFi64 << 52) - ((exponent - (0x3FEi64 << 52)) / 2)) & (0x7FFi64 << 52);
    integral = sign | exponent;

    let idx = ((exp_lsb | mantissa) >> 37) as usize;
    let (base, dec) = FRSQRTE_TABLE[idx / 2048];
    let entry = i64::from(base + dec * (idx % 2048) as i32);
    integral |= entry << 26;
    f64::from_bits(integral as u64)
}

/// Exact Gekko hardware `fres` / `ps_res` approximation.
#[must_use]
pub(crate) fn approximate_reciprocal(val: f64) -> f64 {
    let mut integral = val.to_bits() as i64;
    let mantissa = integral & ((1i64 << 52) - 1);
    let sign = integral & i64::MIN;
    let mut exponent = integral & (0x7FFi64 << 52);

    if mantissa == 0 && exponent == 0 {
        return f64::INFINITY.copysign(val);
    }
    if exponent == (0x7FFi64 << 52) {
        if mantissa == 0 {
            return 0.0_f64.copysign(val);
        }
        return make_quiet(val);
    }
    if exponent < (895i64 << 52) {
        return f64::from(f32::MAX).copysign(val);
    }
    if exponent >= (1149i64 << 52) {
        return 0.0_f64.copysign(val);
    }

    exponent = (0x7FDi64 << 52) - exponent;
    let idx = (mantissa >> 37) as usize;
    let (base, dec) = FRES_TABLE[idx / 1024];
    let entry = i64::from(base - (dec * (idx % 1024) as i32 + 1) / 2);
    integral = sign | exponent | (entry << 29);
    f64::from_bits(integral as u64)
}

/// Outcome of an elementary FP arithmetic operation, including raised exception bit.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FpResult {
    pub value: f64,
    pub exception: u32,
}

impl FpResult {
    #[inline(always)]
    pub const fn has_no_invalid(self) -> bool {
        (self.exception & fpscr_bits::VX_ANY) == 0
    }
}

impl Gekko {
    /// Updates `CR1` from `FPSCR[FX, FEX, VX, OX]`.
    #[inline(always)]
    pub(crate) fn update_cr1(&mut self) {
        self.set_cr_field(1, self.fpscr >> 28);
    }

    /// Raises a Floating-Point Program exception if `FPSCR.FEX` and (`MSR.FE0 || MSR.FE1`).
    #[inline(always)]
    pub(crate) fn check_fp_exceptions(&mut self) {
        if (self.fpscr & fpscr_bits::FEX) != 0 && (self.msr & (msr_bits::FE0 | msr_bits::FE1)) != 0
        {
            self.raise_program(prog_cause::FLOATING_POINT);
        }
    }

    /// Recomputes `FPSCR.VX` and `FPSCR.FEX` summary bits and checks `MSR.FE0/FE1`.
    #[inline(always)]
    pub(crate) fn update_fp_exception_summary(&mut self) {
        if (self.fpscr & fpscr_bits::VX_ANY) != 0 {
            self.fpscr |= fpscr_bits::VX;
        } else {
            self.fpscr &= !fpscr_bits::VX;
        }
        let enabled = ((self.fpscr >> 22) & (self.fpscr & fpscr_bits::ANY_E)) != 0;
        if enabled {
            self.fpscr |= fpscr_bits::FEX;
        } else {
            self.fpscr &= !fpscr_bits::FEX;
        }
        self.check_fp_exceptions();
    }

    /// Latches `mask` into `FPSCR`, setting sticky `FX` if any bit transitioned 0 -> 1.
    #[inline(always)]
    pub(crate) fn set_fp_exception(&mut self, mask: u32) {
        if (self.fpscr & mask) != mask {
            self.fpscr |= fpscr_bits::FX;
        }
        self.fpscr |= mask & fpscr_bits::WRITE_MASK;
        self.update_fp_exception_summary();
    }

    /// Clears non-sticky `FPSCR.FI` and `FPSCR.FR`.
    #[inline(always)]
    pub(crate) fn clear_fi_fr(&mut self) {
        self.fpscr &= !(fpscr_bits::FI | fpscr_bits::FR);
    }

    /// Sets `FPSCR.FI` (and latches `FPSCR.XX` if `inexact`).
    #[inline(always)]
    fn set_fi(&mut self, inexact: bool) {
        if inexact {
            self.set_fp_exception(fpscr_bits::XX);
            self.fpscr |= fpscr_bits::FI;
        } else {
            self.fpscr &= !fpscr_bits::FI;
        }
    }

    /// Sets `FPSCR.FR`.
    #[inline(always)]
    fn set_fr(&mut self, rounded_up: bool) {
        if rounded_up {
            self.fpscr |= fpscr_bits::FR;
        } else {
            self.fpscr &= !fpscr_bits::FR;
        }
    }

    /// Sets the 5-bit `FPSCR.FPRF` field from a double-precision result.
    #[inline(always)]
    pub(crate) fn update_fprf_double(&mut self, val: f64) {
        let class = classify_double(val);
        self.fpscr = (self.fpscr & !fpscr_bits::FPRF_MASK) | (class << fpscr_bits::FPRF_SHIFT);
    }

    /// Sets the 5-bit `FPSCR.FPRF` field from a single-precision result.
    #[inline(always)]
    pub(crate) fn update_fprf_single(&mut self, val: f32) {
        let class = classify_float(val);
        self.fpscr = (self.fpscr & !fpscr_bits::FPRF_MASK) | (class << fpscr_bits::FPRF_SHIFT);
    }

    /// Returns `true` when `FPSCR.VE == 1`.
    #[inline(always)]
    const fn fp_ve(&self) -> bool {
        (self.fpscr & fpscr_bits::VE) != 0
    }

    /// Returns `true` when `FPSCR.ZE == 1`.
    #[inline(always)]
    const fn fp_ze(&self) -> bool {
        (self.fpscr & fpscr_bits::ZE) != 0
    }

    // --- Core arithmetic helpers (shared with paired.rs) ---

    pub(crate) fn fp_add(&mut self, a: f64, b: f64) -> FpResult {
        let rn = self.fpscr & fpscr_bits::RN_MASK;
        let mut val = a + b;
        if val.is_nan() {
            let mut exc = 0;
            if is_snan(a) || is_snan(b) {
                exc = fpscr_bits::VXSNAN;
                self.set_fp_exception(exc);
            }
            self.clear_fi_fr();
            if a.is_nan() {
                return FpResult { value: make_quiet(a), exception: exc };
            }
            if b.is_nan() {
                return FpResult { value: make_quiet(b), exception: exc };
            }
            exc = fpscr_bits::VXISI;
            self.set_fp_exception(exc);
            return FpResult { value: PPC_NAN, exception: exc };
        }
        if rn != 0 && a.is_finite() && b.is_finite() {
            if val == 0.0 && (a != 0.0 || b != 0.0) {
                val = if rn == 3 { -0.0 } else { 0.0 };
            } else if val.is_infinite() {
                val = adjust_directed_f64(rn, val, 0, true);
            } else {
                let v = val - a;
                let e = (a - (val - v)) + (b - v);
                let rem_sign = if e > 0.0 {
                    1
                } else if e < 0.0 {
                    -1
                } else {
                    0
                };
                val = adjust_directed_f64(rn, val, rem_sign, true);
            }
        }
        if a.is_infinite() || b.is_infinite() {
            self.clear_fi_fr();
        }
        FpResult { value: val, exception: 0 }
    }

    pub(crate) fn fp_sub(&mut self, a: f64, b: f64) -> FpResult {
        let rn = self.fpscr & fpscr_bits::RN_MASK;
        let mut val = a - b;
        if val.is_nan() {
            let mut exc = 0;
            if is_snan(a) || is_snan(b) {
                exc = fpscr_bits::VXSNAN;
                self.set_fp_exception(exc);
            }
            self.clear_fi_fr();
            if a.is_nan() {
                return FpResult { value: make_quiet(a), exception: exc };
            }
            if b.is_nan() {
                return FpResult { value: make_quiet(b), exception: exc };
            }
            exc = fpscr_bits::VXISI;
            self.set_fp_exception(exc);
            return FpResult { value: PPC_NAN, exception: exc };
        }
        if rn != 0 && a.is_finite() && b.is_finite() {
            let nb = -b;
            if val == 0.0 && (a != 0.0 || nb != 0.0) {
                val = if rn == 3 { -0.0 } else { 0.0 };
            } else if val.is_infinite() {
                val = adjust_directed_f64(rn, val, 0, true);
            } else {
                let v = val - a;
                let e = (a - (val - v)) + (nb - v);
                let rem_sign = if e > 0.0 {
                    1
                } else if e < 0.0 {
                    -1
                } else {
                    0
                };
                val = adjust_directed_f64(rn, val, rem_sign, true);
            }
        }
        if a.is_infinite() || b.is_infinite() {
            self.clear_fi_fr();
        }
        FpResult { value: val, exception: 0 }
    }

    pub(crate) fn fp_mul(&mut self, a: f64, b: f64) -> FpResult {
        let rn = self.fpscr & fpscr_bits::RN_MASK;
        let mut val = a * b;
        if val.is_nan() {
            let mut exc = 0;
            if is_snan(a) || is_snan(b) {
                exc = fpscr_bits::VXSNAN;
                self.set_fp_exception(exc);
            }
            self.clear_fi_fr();
            if a.is_nan() {
                return FpResult { value: make_quiet(a), exception: exc };
            }
            if b.is_nan() {
                return FpResult { value: make_quiet(b), exception: exc };
            }
            exc = fpscr_bits::VXIMZ;
            self.set_fp_exception(exc);
            return FpResult { value: PPC_NAN, exception: exc };
        }
        if rn != 0 && a.is_finite() && b.is_finite() {
            if val.is_infinite() {
                val = adjust_directed_f64(rn, val, 0, true);
            } else if val == 0.0 && a != 0.0 && b != 0.0 {
                let neg = a.is_sign_negative() ^ b.is_sign_negative();
                let rem_sign = if neg { -1 } else { 1 };
                val = adjust_directed_f64(rn, val, rem_sign, true);
            } else {
                let e = a.mul_add(b, -val);
                let rem_sign = if e > 0.0 {
                    1
                } else if e < 0.0 {
                    -1
                } else {
                    0
                };
                val = adjust_directed_f64(rn, val, rem_sign, true);
            }
        }
        FpResult { value: val, exception: 0 }
    }

    pub(crate) fn fp_div(&mut self, a: f64, b: f64) -> FpResult {
        let rn = self.fpscr & fpscr_bits::RN_MASK;
        let mut val = a / b;
        if val.is_infinite() && b == 0.0 {
            let exc = fpscr_bits::ZX;
            self.set_fp_exception(exc);
            return FpResult { value: val, exception: exc };
        }
        if val.is_nan() {
            let mut exc = 0;
            if is_snan(a) || is_snan(b) {
                exc = fpscr_bits::VXSNAN;
                self.set_fp_exception(exc);
            }
            self.clear_fi_fr();
            if a.is_nan() {
                return FpResult { value: make_quiet(a), exception: exc };
            }
            if b.is_nan() {
                return FpResult { value: make_quiet(b), exception: exc };
            }
            if b == 0.0 {
                exc = fpscr_bits::VXZDZ;
                self.set_fp_exception(exc);
            } else if a.is_infinite() && b.is_infinite() {
                exc = fpscr_bits::VXIDI;
                self.set_fp_exception(exc);
            }
            return FpResult { value: PPC_NAN, exception: exc };
        }
        if rn != 0 && a.is_finite() && b.is_finite() && b != 0.0 {
            if val.is_infinite() {
                val = adjust_directed_f64(rn, val, 0, true);
            } else if val == 0.0 && a != 0.0 {
                let neg = a.is_sign_negative() ^ b.is_sign_negative();
                let rem_sign = if neg { -1 } else { 1 };
                val = adjust_directed_f64(rn, val, rem_sign, true);
            } else {
                let r_rem = (-val).mul_add(b, a);
                let rem_sign = if r_rem == 0.0 {
                    0
                } else if r_rem.is_sign_negative() ^ b.is_sign_negative() {
                    -1
                } else {
                    1
                };
                val = adjust_directed_f64(rn, val, rem_sign, true);
            }
        }
        FpResult { value: val, exception: 0 }
    }

    /// Fused multiply-add (`a * c + b`) or multiply-sub (`a * c - b`) with
    /// Gekko NaN precedence (`a`, `b`, `c`) and single-precision single-round tie fix.
    pub(crate) fn fp_madd_msub<const SUB: bool, const SINGLE: bool>(
        &mut self,
        a: f64,
        c: f64,
        b: f64,
    ) -> FpResult {
        let b_sign = if SUB { -b } else { b };
        let c_eff = if SINGLE { force_25bit(c) } else { c };
        let mut val = a.mul_add(c_eff, b_sign);

        if SINGLE {
            // Dolphin's Ole Moller 2Sum tie-breaking adjustment so single-precision
            // FMA only rounds once instead of double-rounding through f64.
            let bits = val.to_bits();
            const D_MASK: u64 = 0x0000_0000_1FFF_FFFF;
            const EVEN_TIE: u64 = 0x0000_0000_1000_0000;
            if (bits & D_MASK) == EVEN_TIE {
                let a_prime = b_sign - val;
                let b_prime = val + a_prime;
                let delta_a = a.mul_add(c_eff, a_prime);
                let delta_b = b_sign - b_prime;
                let error = delta_a + delta_b;
                if error != 0.0 {
                    if (error > 0.0) == (val > 0.0) {
                        val = f64::from_bits(bits + 1);
                    } else {
                        val = f64::from_bits(bits - 1);
                    }
                }
            }
        }

        if val.is_nan() {
            let mut exc = 0;
            if is_snan(a) || is_snan(b) || is_snan(c) {
                exc = fpscr_bits::VXSNAN;
                self.set_fp_exception(exc);
            }
            self.clear_fi_fr();
            if a.is_nan() {
                return FpResult { value: make_quiet(a), exception: exc };
            }
            if b.is_nan() {
                return FpResult { value: make_quiet(b), exception: exc };
            }
            if c.is_nan() {
                return FpResult { value: make_quiet(c), exception: exc };
            }
            exc = if (a * c).is_nan() { fpscr_bits::VXIMZ } else { fpscr_bits::VXISI };
            self.set_fp_exception(exc);
            return FpResult { value: PPC_NAN, exception: exc };
        }

        if a.is_infinite() || b.is_infinite() || c.is_infinite() {
            self.clear_fi_fr();
        }
        FpResult { value: val, exception: 0 }
    }

    // --- Comparison helpers (shared with paired.rs) ---

    pub(crate) fn fp_compare_ordered(&mut self, crfd: u32, fa: f64, fb: f64) {
        let res = if fa.is_nan() || fb.is_nan() {
            if is_snan(fa) || is_snan(fb) {
                self.set_fp_exception(fpscr_bits::VXSNAN);
                if !self.fp_ve() {
                    self.set_fp_exception(fpscr_bits::VXVC);
                }
            } else {
                self.set_fp_exception(fpscr_bits::VXVC);
            }
            fpcc::FU
        } else if fa < fb {
            fpcc::FL
        } else if fa > fb {
            fpcc::FG
        } else {
            fpcc::FE
        };
        // PowerPC FP compares write only the 4-bit FPCC field and preserve FPSCR.C (bit 16).
        self.fpscr = (self.fpscr & !fpscr_bits::FPCC_MASK) | (res << fpscr_bits::FPRF_SHIFT);
        self.set_cr_field(crfd, res);
    }

    pub(crate) fn fp_compare_unordered(&mut self, crfd: u32, fa: f64, fb: f64) {
        let res = if fa.is_nan() || fb.is_nan() {
            if is_snan(fa) || is_snan(fb) {
                self.set_fp_exception(fpscr_bits::VXSNAN);
            }
            fpcc::FU
        } else if fa < fb {
            fpcc::FL
        } else if fa > fb {
            fpcc::FG
        } else {
            fpcc::FE
        };
        // PowerPC FP compares write only the 4-bit FPCC field and preserve FPSCR.C (bit 16).
        self.fpscr = (self.fpscr & !fpscr_bits::FPCC_MASK) | (res << fpscr_bits::FPRF_SHIFT);
        self.set_cr_field(crfd, res);
    }

    // --- Table 59: Single-Precision Arithmetic ---

    pub(crate) fn op_fdivs(&mut self, inst: u32) {
        let a = self.fpr[decode::ra(inst)].ps0_f64();
        let b = self.fpr[decode::rb(inst)].ps0_f64();
        let q = self.fp_div(a, b);
        let ok_z = !self.fp_ze() || q.exception != fpscr_bits::ZX;
        let ok_v = !self.fp_ve() || q.has_no_invalid();
        if ok_z && ok_v {
            let res = force_single(self.fpscr, q.value);
            self.fpr[decode::rd(inst)].fill_f32(res);
            self.update_fprf_single(res);
        }
        if decode::rc(inst) {
            self.update_cr1();
        }
    }

    pub(crate) fn op_fsubs(&mut self, inst: u32) {
        let a = self.fpr[decode::ra(inst)].ps0_f64();
        let b = self.fpr[decode::rb(inst)].ps0_f64();
        let diff = self.fp_sub(a, b);
        if !self.fp_ve() || diff.has_no_invalid() {
            let res = force_single(self.fpscr, diff.value);
            self.fpr[decode::rd(inst)].fill_f32(res);
            self.update_fprf_single(res);
        }
        if decode::rc(inst) {
            self.update_cr1();
        }
    }

    pub(crate) fn op_fadds(&mut self, inst: u32) {
        let a = self.fpr[decode::ra(inst)].ps0_f64();
        let b = self.fpr[decode::rb(inst)].ps0_f64();
        let sum = self.fp_add(a, b);
        if !self.fp_ve() || sum.has_no_invalid() {
            let res = force_single(self.fpscr, sum.value);
            self.fpr[decode::rd(inst)].fill_f32(res);
            self.update_fprf_single(res);
        }
        if decode::rc(inst) {
            self.update_cr1();
        }
    }

    pub(crate) fn op_fres(&mut self, inst: u32) {
        let b = self.fpr[decode::rb(inst)].ps0_f64();
        let fd = decode::rd(inst);
        let write_est = |cpu: &mut Self, v: f64| {
            let res = approximate_reciprocal(v);
            cpu.fpr[fd].fill_f64(res);
            cpu.update_fprf_single(res as f32);
        };
        if b == 0.0 {
            self.set_fp_exception(fpscr_bits::ZX);
            self.clear_fi_fr();
            if !self.fp_ze() {
                write_est(self, b);
            }
        } else if is_snan(b) {
            self.set_fp_exception(fpscr_bits::VXSNAN);
            self.clear_fi_fr();
            if !self.fp_ve() {
                write_est(self, b);
            }
        } else {
            if b.is_nan() || b.is_infinite() {
                self.clear_fi_fr();
            }
            write_est(self, b);
        }
        if decode::rc(inst) {
            self.update_cr1();
        }
    }

    pub(crate) fn op_fmuls(&mut self, inst: u32) {
        let a = self.fpr[decode::ra(inst)].ps0_f64();
        let c = force_25bit(self.fpr[decode::fc(inst)].ps0_f64());
        let prod = self.fp_mul(a, c);
        if !self.fp_ve() || prod.has_no_invalid() {
            let res = force_single(self.fpscr, prod.value);
            self.fpr[decode::rd(inst)].fill_f32(res);
            self.clear_fi_fr();
            self.update_fprf_single(res);
        }
        if decode::rc(inst) {
            self.update_cr1();
        }
    }

    pub(crate) fn op_fmsubs(&mut self, inst: u32) {
        let a = self.fpr[decode::ra(inst)].ps0_f64();
        let b = self.fpr[decode::rb(inst)].ps0_f64();
        let c = self.fpr[decode::fc(inst)].ps0_f64();
        let prod = self.fp_madd_msub::<true, true>(a, c, b);
        if !self.fp_ve() || prod.has_no_invalid() {
            let res = force_single(self.fpscr, prod.value);
            self.fpr[decode::rd(inst)].fill_f32(res);
            self.update_fprf_single(res);
        }
        if decode::rc(inst) {
            self.update_cr1();
        }
    }

    pub(crate) fn op_fmadds(&mut self, inst: u32) {
        let a = self.fpr[decode::ra(inst)].ps0_f64();
        let b = self.fpr[decode::rb(inst)].ps0_f64();
        let c = self.fpr[decode::fc(inst)].ps0_f64();
        let prod = self.fp_madd_msub::<false, true>(a, c, b);
        if !self.fp_ve() || prod.has_no_invalid() {
            let res = force_single(self.fpscr, prod.value);
            self.fpr[decode::rd(inst)].fill_f32(res);
            self.set_fi(prod.value != f64::from(res));
            self.set_fr(false);
            self.update_fprf_single(res);
        }
        if decode::rc(inst) {
            self.update_cr1();
        }
    }

    pub(crate) fn op_fnmsubs(&mut self, inst: u32) {
        let a = self.fpr[decode::ra(inst)].ps0_f64();
        let b = self.fpr[decode::rb(inst)].ps0_f64();
        let c = self.fpr[decode::fc(inst)].ps0_f64();
        let prod = self.fp_madd_msub::<true, true>(a, c, b);
        if !self.fp_ve() || prod.has_no_invalid() {
            let tmp = force_single(self.fpscr, prod.value);
            let res = if tmp.is_nan() { tmp } else { -tmp };
            self.fpr[decode::rd(inst)].fill_f32(res);
            self.update_fprf_single(res);
        }
        if decode::rc(inst) {
            self.update_cr1();
        }
    }

    pub(crate) fn op_fnmadds(&mut self, inst: u32) {
        let a = self.fpr[decode::ra(inst)].ps0_f64();
        let b = self.fpr[decode::rb(inst)].ps0_f64();
        let c = self.fpr[decode::fc(inst)].ps0_f64();
        let prod = self.fp_madd_msub::<false, true>(a, c, b);
        if !self.fp_ve() || prod.has_no_invalid() {
            let tmp = force_single(self.fpscr, prod.value);
            let res = if tmp.is_nan() { tmp } else { -tmp };
            self.fpr[decode::rd(inst)].fill_f32(res);
            self.update_fprf_single(res);
        }
        if decode::rc(inst) {
            self.update_cr1();
        }
    }

    // --- Table 63: Double-Precision Arithmetic, Conversion, Moves, FPSCR ---

    pub(crate) fn op_fcmpu(&mut self, inst: u32) {
        let fa = self.fpr[decode::ra(inst)].ps0_f64();
        let fb = self.fpr[decode::rb(inst)].ps0_f64();
        self.fp_compare_unordered(decode::crfd(inst), fa, fb);
    }

    pub(crate) fn op_fcmpo(&mut self, inst: u32) {
        let fa = self.fpr[decode::ra(inst)].ps0_f64();
        let fb = self.fpr[decode::rb(inst)].ps0_f64();
        self.fp_compare_ordered(decode::crfd(inst), fa, fb);
    }

    pub(crate) fn op_frsp(&mut self, inst: u32) {
        let b = self.fpr[decode::rb(inst)].ps0_f64();
        let rounded = force_single(self.fpscr, b);
        let fd = decode::rd(inst);
        if b.is_nan() {
            let snan = is_snan(b);
            if snan {
                self.set_fp_exception(fpscr_bits::VXSNAN);
            }
            if !snan || !self.fp_ve() {
                self.fpr[fd].fill_f32(rounded);
                self.update_fprf_single(rounded);
            }
            self.clear_fi_fr();
        } else {
            self.set_fi(b != f64::from(rounded));
            self.set_fr(f64::from(rounded).abs() > b.abs());
            self.update_fprf_single(rounded);
            self.fpr[fd].fill_f32(rounded);
        }
        if decode::rc(inst) {
            self.update_cr1();
        }
    }

    fn convert_to_int(&mut self, inst: u32, rn: u32) {
        let b = self.fpr[decode::rb(inst)].ps0_f64();
        let rounded = match rn {
            0 => b.round_ties_even(),
            1 => b.trunc(),
            2 => b.ceil(),
            _ => b.floor(),
        };

        let (value, exc) = if b.is_nan() {
            if is_snan(b) {
                self.set_fp_exception(fpscr_bits::VXSNAN);
            }
            self.set_fp_exception(fpscr_bits::VXCVI);
            (0x8000_0000u32, true)
        } else if rounded >= 2_147_483_648.0 {
            self.set_fp_exception(fpscr_bits::VXCVI);
            (0x7FFF_FFFFu32, true)
        } else if rounded < -2_147_483_648.0 {
            self.set_fp_exception(fpscr_bits::VXCVI);
            (0x8000_0000u32, true)
        } else {
            let signed = rounded as i32;
            let di = f64::from(signed);
            if di == b {
                self.clear_fi_fr();
            } else {
                self.set_fi(true);
                self.set_fr(di.abs() > b.abs());
            }
            (signed as u32, false)
        };

        if exc {
            self.clear_fi_fr();
        }
        if !exc || !self.fp_ve() {
            let mut result = 0xFFF8_0000_0000_0000u64 | u64::from(value);
            if value == 0 && b.is_sign_negative() {
                result |= 0x0000_0001_0000_0000u64;
            }
            self.fpr[decode::rd(inst)].ps0 = result;
        }
        if decode::rc(inst) {
            self.update_cr1();
        }
    }

    pub(crate) fn op_fctiw(&mut self, inst: u32) {
        let rn = self.fpscr & fpscr_bits::RN_MASK;
        self.convert_to_int(inst, rn);
    }

    pub(crate) fn op_fctiwz(&mut self, inst: u32) {
        self.convert_to_int(inst, 1);
    }

    pub(crate) fn op_fmr(&mut self, inst: u32) {
        self.fpr[decode::rd(inst)].ps0 = self.fpr[decode::rb(inst)].ps0;
        if decode::rc(inst) {
            self.update_cr1();
        }
    }

    pub(crate) fn op_fabs(&mut self, inst: u32) {
        self.fpr[decode::rd(inst)].ps0 = self.fpr[decode::rb(inst)].ps0 & !DOUBLE_SIGN;
        if decode::rc(inst) {
            self.update_cr1();
        }
    }

    pub(crate) fn op_fnabs(&mut self, inst: u32) {
        self.fpr[decode::rd(inst)].ps0 = self.fpr[decode::rb(inst)].ps0 | DOUBLE_SIGN;
        if decode::rc(inst) {
            self.update_cr1();
        }
    }

    pub(crate) fn op_fneg(&mut self, inst: u32) {
        self.fpr[decode::rd(inst)].ps0 = self.fpr[decode::rb(inst)].ps0 ^ DOUBLE_SIGN;
        if decode::rc(inst) {
            self.update_cr1();
        }
    }

    pub(crate) fn op_fsel(&mut self, inst: u32) {
        let a = self.fpr[decode::ra(inst)].ps0_f64();
        let res =
            if a >= -0.0 { self.fpr[decode::fc(inst)].ps0 } else { self.fpr[decode::rb(inst)].ps0 };
        self.fpr[decode::rd(inst)].ps0 = res;
        if decode::rc(inst) {
            self.update_cr1();
        }
    }

    pub(crate) fn op_fdiv(&mut self, inst: u32) {
        let a = self.fpr[decode::ra(inst)].ps0_f64();
        let b = self.fpr[decode::rb(inst)].ps0_f64();
        let q = self.fp_div(a, b);
        let ok_z = !self.fp_ze() || q.exception != fpscr_bits::ZX;
        let ok_v = !self.fp_ve() || q.has_no_invalid();
        if ok_z && ok_v {
            let res = force_double(self.fpscr, q.value);
            self.fpr[decode::rd(inst)].set_ps0_f64(res);
            self.update_fprf_double(res);
        }
        if decode::rc(inst) {
            self.update_cr1();
        }
    }

    pub(crate) fn op_fsub(&mut self, inst: u32) {
        let a = self.fpr[decode::ra(inst)].ps0_f64();
        let b = self.fpr[decode::rb(inst)].ps0_f64();
        let diff = self.fp_sub(a, b);
        if !self.fp_ve() || diff.has_no_invalid() {
            let res = force_double(self.fpscr, diff.value);
            self.fpr[decode::rd(inst)].set_ps0_f64(res);
            self.update_fprf_double(res);
        }
        if decode::rc(inst) {
            self.update_cr1();
        }
    }

    pub(crate) fn op_fadd(&mut self, inst: u32) {
        let a = self.fpr[decode::ra(inst)].ps0_f64();
        let b = self.fpr[decode::rb(inst)].ps0_f64();
        let sum = self.fp_add(a, b);
        if !self.fp_ve() || sum.has_no_invalid() {
            let res = force_double(self.fpscr, sum.value);
            self.fpr[decode::rd(inst)].set_ps0_f64(res);
            self.update_fprf_double(res);
        }
        if decode::rc(inst) {
            self.update_cr1();
        }
    }

    pub(crate) fn op_fmul(&mut self, inst: u32) {
        let a = self.fpr[decode::ra(inst)].ps0_f64();
        let c = self.fpr[decode::fc(inst)].ps0_f64();
        let prod = self.fp_mul(a, c);
        if !self.fp_ve() || prod.has_no_invalid() {
            let res = force_double(self.fpscr, prod.value);
            self.fpr[decode::rd(inst)].set_ps0_f64(res);
            self.clear_fi_fr();
            self.update_fprf_double(res);
        }
        if decode::rc(inst) {
            self.update_cr1();
        }
    }

    pub(crate) fn op_frsqrte(&mut self, inst: u32) {
        let b = self.fpr[decode::rb(inst)].ps0_f64();
        let fd = decode::rd(inst);
        let write_est = |cpu: &mut Self, v: f64| {
            let res = approximate_reciprocal_sqrt(v);
            cpu.fpr[fd].set_ps0_f64(res);
            cpu.update_fprf_double(res);
        };
        if b < 0.0 {
            self.set_fp_exception(fpscr_bits::VXSQRT);
            self.clear_fi_fr();
            if !self.fp_ve() {
                write_est(self, b);
            }
        } else if b == 0.0 {
            self.set_fp_exception(fpscr_bits::ZX);
            self.clear_fi_fr();
            if !self.fp_ze() {
                write_est(self, b);
            }
        } else if is_snan(b) {
            self.set_fp_exception(fpscr_bits::VXSNAN);
            self.clear_fi_fr();
            if !self.fp_ve() {
                write_est(self, b);
            }
        } else {
            if b.is_nan() || b.is_infinite() {
                self.clear_fi_fr();
            }
            write_est(self, b);
        }
        if decode::rc(inst) {
            self.update_cr1();
        }
    }

    pub(crate) fn op_fmsub(&mut self, inst: u32) {
        let a = self.fpr[decode::ra(inst)].ps0_f64();
        let b = self.fpr[decode::rb(inst)].ps0_f64();
        let c = self.fpr[decode::fc(inst)].ps0_f64();
        let prod = self.fp_madd_msub::<true, false>(a, c, b);
        if !self.fp_ve() || prod.has_no_invalid() {
            let res = force_double(self.fpscr, prod.value);
            self.fpr[decode::rd(inst)].set_ps0_f64(res);
            self.update_fprf_double(res);
        }
        if decode::rc(inst) {
            self.update_cr1();
        }
    }

    pub(crate) fn op_fmadd(&mut self, inst: u32) {
        let a = self.fpr[decode::ra(inst)].ps0_f64();
        let b = self.fpr[decode::rb(inst)].ps0_f64();
        let c = self.fpr[decode::fc(inst)].ps0_f64();
        let prod = self.fp_madd_msub::<false, false>(a, c, b);
        if !self.fp_ve() || prod.has_no_invalid() {
            let res = force_double(self.fpscr, prod.value);
            self.fpr[decode::rd(inst)].set_ps0_f64(res);
            self.update_fprf_double(res);
        }
        if decode::rc(inst) {
            self.update_cr1();
        }
    }

    pub(crate) fn op_fnmsub(&mut self, inst: u32) {
        let a = self.fpr[decode::ra(inst)].ps0_f64();
        let b = self.fpr[decode::rb(inst)].ps0_f64();
        let c = self.fpr[decode::fc(inst)].ps0_f64();
        let prod = self.fp_madd_msub::<true, false>(a, c, b);
        if !self.fp_ve() || prod.has_no_invalid() {
            let tmp = force_double(self.fpscr, prod.value);
            let res = if tmp.is_nan() { tmp } else { -tmp };
            self.fpr[decode::rd(inst)].set_ps0_f64(res);
            self.update_fprf_double(res);
        }
        if decode::rc(inst) {
            self.update_cr1();
        }
    }

    pub(crate) fn op_fnmadd(&mut self, inst: u32) {
        let a = self.fpr[decode::ra(inst)].ps0_f64();
        let b = self.fpr[decode::rb(inst)].ps0_f64();
        let c = self.fpr[decode::fc(inst)].ps0_f64();
        let prod = self.fp_madd_msub::<false, false>(a, c, b);
        if !self.fp_ve() || prod.has_no_invalid() {
            let tmp = force_double(self.fpscr, prod.value);
            let res = if tmp.is_nan() { tmp } else { -tmp };
            self.fpr[decode::rd(inst)].set_ps0_f64(res);
            self.update_fprf_double(res);
        }
        if decode::rc(inst) {
            self.update_cr1();
        }
    }

    // --- FPSCR manipulation instructions ---

    pub(crate) fn op_mcrfs(&mut self, inst: u32) {
        let shift = 4 * (7 - decode::crfs(inst));
        let flags = (self.fpscr >> shift) & 0xF;
        self.fpscr &= !((0xFu32 << shift) & (fpscr_bits::FX | fpscr_bits::ANY_X));
        self.update_fp_exception_summary();
        self.set_cr_field(decode::crfd(inst), flags);
    }

    pub(crate) fn op_mffs(&mut self, inst: u32) {
        self.fpr[decode::rd(inst)].ps0 = 0xFFF8_0000_0000_0000u64 | u64::from(self.fpscr);
        if decode::rc(inst) {
            self.update_cr1();
        }
    }

    pub(crate) fn op_mtfsb0(&mut self, inst: u32) {
        let bit = 0x8000_0000u32 >> decode::crbd(inst);
        self.fpscr &= !bit;
        self.update_fp_exception_summary();
        if decode::rc(inst) {
            self.update_cr1();
        }
    }

    pub(crate) fn op_mtfsb1(&mut self, inst: u32) {
        let bit = 0x8000_0000u32 >> decode::crbd(inst);
        if (bit & fpscr_bits::ANY_X) != 0 {
            self.set_fp_exception(bit);
        } else {
            self.fpscr |= bit & fpscr_bits::WRITE_MASK;
            self.update_fp_exception_summary();
        }
        if decode::rc(inst) {
            self.update_cr1();
        }
    }

    pub(crate) fn op_mtfsfi(&mut self, inst: u32) {
        let field = decode::crfd(inst);
        let shift = 4 * (7 - field);
        let mask = 0xFu32 << shift;
        let imm = decode::mtfsfi_imm(inst) << shift;
        self.fpscr = ((self.fpscr & !mask) | imm) & fpscr_bits::WRITE_MASK;
        self.update_fp_exception_summary();
        if decode::rc(inst) {
            self.update_cr1();
        }
    }

    pub(crate) fn op_mtfsf(&mut self, inst: u32) {
        let fm = decode::fm(inst);
        let mut mask = 0u32;
        for i in 0..8 {
            if (fm & (1 << i)) != 0 {
                mask |= 0xFu32 << (i * 4);
            }
        }
        let val = self.fpr[decode::rb(inst)].ps0_u32();
        self.fpscr = ((self.fpscr & !mask) | (val & mask)) & fpscr_bits::WRITE_MASK;
        self.update_fp_exception_summary();
        if decode::rc(inst) {
            self.update_cr1();
        }
    }
}
