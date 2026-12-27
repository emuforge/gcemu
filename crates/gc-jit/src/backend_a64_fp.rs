//! Floating-Point and NEON Paired Singles lowering for `gc-jit`'s `AArch64` backend.
//!
//! Uses 24 cached 128-bit NEON registers (`V8..=V31`) with `V0..=V7` as scratch,
//! direct embedded `[x19 + fp_consts]` loads, native ARM64 FMA (`fmadd`/`fnmsub`/
//! `fmla.2d`), branchless `fcsel`/`bsl` selects, out-of-line Ole Moller 2Sum FMA
//! tie-breakers, and deferred `FPSCR.FPRF` updates.

use core::mem::offset_of;

use gc_cpu::decode;
use gc_cpu::regs::{Fpr, fpscr_bits};

use crate::a64::{Cond, Label64, Reg64, Shift, VReg};
use crate::backend_a64::{BlockCompiler, LowerOutcome};
use crate::context::{FpConsts, JitContext};
use crate::regcache_a64::R_CTX;

macro_rules! off {
    ($field:ident) => {
        offset_of!(JitContext, $field) as u32
    };
}

pub(crate) const FP_SIGN_MASK: u32 =
    (offset_of!(JitContext, fp_consts) + offset_of!(FpConsts, sign_mask)) as u32;
pub(crate) const FP_MIN_NORM_F32: u32 =
    (offset_of!(JitContext, fp_consts) + offset_of!(FpConsts, min_norm_f32)) as u32;
pub(crate) const FP_MAX_NORM_F32: u32 =
    (offset_of!(JitContext, fp_consts) + offset_of!(FpConsts, max_norm_f32)) as u32;
pub(crate) const FP_MIN_NORM_F64: u32 =
    (offset_of!(JitContext, fp_consts) + offset_of!(FpConsts, min_norm_f64)) as u32;
pub(crate) const FP_MASK_29BIT: u32 =
    (offset_of!(JitContext, fp_consts) + offset_of!(FpConsts, mask_29bit)) as u32;
pub(crate) const FP_HALF_29BIT: u32 =
    (offset_of!(JitContext, fp_consts) + offset_of!(FpConsts, half_29bit)) as u32;
pub(crate) const FP_MASK_25BIT_KEEP: u32 =
    (offset_of!(JitContext, fp_consts) + offset_of!(FpConsts, mask_25bit_keep)) as u32;
pub(crate) const FP_MASK_25BIT_ROUND: u32 =
    (offset_of!(JitContext, fp_consts) + offset_of!(FpConsts, mask_25bit_round)) as u32;

const X0: Reg64 = Reg64::X0;
const X1: Reg64 = Reg64::X1;
const X2: Reg64 = Reg64::X2;
const X3: Reg64 = Reg64::X3;
const X16: Reg64 = Reg64::X16;
const X17: Reg64 = Reg64::X17;
const ZR: Reg64 = Reg64::ZR;

const V0: VReg = VReg::V0;
const V1: VReg = VReg::V1;
const V2: VReg = VReg::V2;
const V3: VReg = VReg::V3;
const V4: VReg = VReg::V4;
const V5: VReg = VReg::V5;

/// Deferred out-of-line Ole Moller 2Sum FMA 29-bit halfway-tie fixup stub.
pub(crate) struct FmaTieStub {
    pub stub_label: Label64,
    pub resume_label: Label64,
    pub va: VReg,
    pub vb: VReg,
    pub v_mul: VReg,
    pub is_sub: bool,
    pub is_packed: bool,
    pub reload_abs_in_v2: bool,
}

/// Collection of out-of-line FP stubs owned by one [`BlockCompiler`].
#[derive(Default)]
pub(crate) struct FpStubs {
    pub fma_ties: Vec<FmaTieStub>,
}

impl BlockCompiler {
    /// Emits all deferred out-of-line 2Sum FMA tie-breaker stubs.
    pub(crate) fn emit_fp_stubs(&mut self) {
        for tie in core::mem::take(&mut self.fp_stubs.fma_ties) {
            self.a.bind(tie.stub_label);
            if !tie.is_packed {
                // Scalar 2Sum: V0 = val, va/vb/v_mul live.
                self.a.fmov_x_d(X0, V0); // save val.to_bits()
                if tie.is_sub {
                    self.a.fneg(true, V2, tie.vb);
                } else {
                    self.a.fmov_d(V2, tie.vb);
                }
                self.a.fsub(true, V3, V2, V0); // a_prime = b_sign - val
                self.a.fadd(true, V4, V0, V3); // b_prime = val + a_prime
                self.a.fsub(true, V2, V2, V4); // delta_b = b_sign - b_prime
                self.a.fmadd(true, V4, tie.va, tie.v_mul, V3); // delta_a = a*c + a_prime
                self.a.fadd(true, V4, V4, V2); // error = delta_a + delta_b

                self.a.fmov_x_d(X1, V4);
                self.a.lsl64_imm(X2, X1, 1);
                let done = self.a.label();
                self.a.cbz(true, X2, done);
                self.a.eor_rs(true, X1, X1, X0, Shift::Lsl, 0);
                self.a.add_imm(true, X2, X0, 1, false);
                self.a.sub_imm(true, X3, X0, 1, false);
                self.a.subs_imm(true, ZR, X1, 0, false);
                self.a.csel(true, X0, X3, X2, Cond::Mi);
                self.a.bind(done);
                self.a.fmov_d_x(V0, X0);
                if tie.reload_abs_in_v2 {
                    self.a.fabs(true, V2, V0);
                }
                self.a.b(tie.resume_label);
            } else {
                // Vectorized 2-lane 2Sum: V0 = val, X1 = lane0 tie mask, X2 = lane1 tie mask.
                // Save V0 in V5 (no stack touch!).
                self.a.mov_16b(V5, V0);
                if tie.is_sub {
                    self.a.fneg_2d(V2, tie.vb);
                } else {
                    self.a.mov_16b(V2, tie.vb);
                }
                self.a.fsub_2d(V3, V2, V0); // a_prime = b_sign - val
                self.a.fadd_2d(V4, V0, V3); // b_prime = val + a_prime
                self.a.fsub_2d(V2, V2, V4); // delta_b = b_sign - b_prime
                self.a.mov_16b(V4, V3);
                self.a.fmla_2d(V4, tie.va, tie.v_mul); // delta_a = a*c + a_prime
                self.a.fadd_2d(V4, V4, V2); // error = delta_a + delta_b

                // Lane 0 adjustment if X1 != 0.
                let l0_done = self.a.label();
                self.a.cbz(true, X1, l0_done);
                self.a.fmov_x_d(X0, V4);
                self.a.lsl64_imm(X3, X0, 1);
                self.a.cbz(true, X3, l0_done);
                self.a.fmov_x_d(X3, V5);
                self.a.eor_rs(true, X0, X0, X3, Shift::Lsl, 0);
                self.a.add_imm(true, X16, X3, 1, false);
                self.a.sub_imm(true, X17, X3, 1, false);
                self.a.subs_imm(true, ZR, X0, 0, false);
                self.a.csel(true, X3, X17, X16, Cond::Mi);
                self.a.ins_d_x(V5, 0, X3);
                self.a.bind(l0_done);

                // Lane 1 adjustment if X2 != 0.
                let l1_done = self.a.label();
                self.a.cbz(true, X2, l1_done);
                self.a.umov_x_d(X0, V4, 1);
                self.a.lsl64_imm(X3, X0, 1);
                self.a.cbz(true, X3, l1_done);
                self.a.umov_x_d(X3, V5, 1);
                self.a.eor_rs(true, X0, X0, X3, Shift::Lsl, 0);
                self.a.add_imm(true, X16, X3, 1, false);
                self.a.sub_imm(true, X17, X3, 1, false);
                self.a.subs_imm(true, ZR, X0, 0, false);
                self.a.csel(true, X3, X17, X16, Cond::Mi);
                self.a.ins_d_x(V5, 1, X3);
                self.a.bind(l1_done);

                self.a.mov_16b(V0, V5);
                if tie.reload_abs_in_v2 {
                    self.a.fabs_2d(V2, V0);
                }
                self.a.b(tie.resume_label);
            }
        }
    }

    /// Computes exact Gekko hardware `approximate_reciprocal` (`fres` / `ps_res`) on
    /// `x0` -> `x0`. Clobbers `x1..x3`, `x16`, `x17`.
    fn emit_approx_recip_normal(&mut self, slow_lbl: Label64) {
        self.a.ubfx(true, X1, X0, 52, 11);
        self.a.sub_imm(false, X2, X1, 895, false);
        self.a.subs_imm(false, ZR, X2, 253, false);
        self.a.b_cond(Cond::Hi, slow_lbl);

        // X3 = sign | ((0x7FD - exp) << 52)
        self.a.mov_imm32(X2, 0x7FD);
        self.a.sub32(X2, X2, X1);
        self.a.and_rs(true, X3, X0, X0, Shift::Lsl, 0);
        let ok = self.a.try_and_imm(true, X3, X3, 0x8000_0000_0000_0000);
        debug_assert!(ok);
        self.a.orr_rs(true, X3, X3, X2, Shift::Lsl, 52);

        // idx = (x0 >> 37) & 0x7FFF; table_idx = idx >> 10; sub = idx & 0x3FF.
        self.a.ubfx(true, X0, X0, 37, 15);
        self.a.lsr32_imm(X1, X0, 10);
        self.a.and32_const(X0, X0, 0x3FF, X16);
        self.a.ldr64(X16, R_CTX, off!(fres_table_ptr));
        self.a.add_rs(true, X16, X16, X1, Shift::Lsl, 3);
        self.a.ldr32(X2, X16, 4); // dec
        self.a.mul32(X0, X0, X2);
        self.a.add_imm(false, X0, X0, 1, false);
        self.a.asr32_imm(X0, X0, 1);
        self.a.ldr32(X2, X16, 0); // base
        self.a.sub32(X2, X2, X0);
        self.a.orr_rs(true, X0, X3, X2, Shift::Lsl, 29);
    }

    /// Computes exact Gekko hardware `approximate_reciprocal_sqrt` (`frsqrte` / `ps_rsqrte`)
    /// on positive normal `x0` -> `x0`. Clobbers `x1..x3`, `x16`, `x17`.
    fn emit_approx_rsqrt_normal(&mut self, slow_lbl: Label64) {
        self.a.tbnz(X0, 63, slow_lbl);
        self.a.ubfx(true, X1, X0, 52, 11);
        self.a.sub_imm(false, X2, X1, 1, false);
        self.a.subs_imm(false, ZR, X2, 0x7FD, false);
        self.a.b_cond(Cond::Hi, slow_lbl);

        // X3 = ((3068 - exp) >> 1) << 52
        self.a.mov_imm32(X2, 3068);
        self.a.sub32(X2, X2, X1);
        self.a.lsr32_imm(X2, X2, 1);
        self.a.lsl64_imm(X3, X2, 52);

        // idx = (x0 >> 37) & 0xFFFF; table_idx = idx >> 11; sub = idx & 0x7FF.
        self.a.ubfx(true, X0, X0, 37, 16);
        self.a.lsr32_imm(X1, X0, 11);
        self.a.and32_const(X0, X0, 0x7FF, X16);
        self.a.ldr64(X16, R_CTX, off!(frsqrte_table_ptr));
        self.a.add_rs(true, X16, X16, X1, Shift::Lsl, 3);
        self.a.ldr32(X2, X16, 4); // dec (signed i32)
        self.a.mul32(X0, X0, X2);
        self.a.ldr32(X2, X16, 0); // base
        self.a.add32(X0, X0, X2);
        self.a.orr_rs(true, X0, X3, X0, Shift::Lsl, 26);
    }

    /// Applies exact Gekko `force_25bit` mantissa rounding in-place to `reg` (`V1`),
    /// falling back to `slow_lbl` only on `f64` subnormals (`0 < |x| < 2^-1022`).
    /// Clobbers `X16`, `V2`, `V3`, `V4`; preserves `V0` and all cached FPRs.
    fn emit_force_25bit_vreg(&mut self, reg: VReg, both_lanes: bool, slow_lbl: Label64) {
        self.a.fabs_2d(V3, reg);
        self.a.ldr_q(V4, R_CTX, FP_MIN_NORM_F64);
        self.a.fcmgt_2d(V3, V4, V3); // |x| < min_norm_f64
        self.a.fcmeq_zero_2d(V2, reg);
        self.a.bic_16b(V3, V3, V2); // subnormal iff nonzero & < min_norm_f64
        if both_lanes {
            self.a.addp_d(V3, V3);
        }
        self.a.fmov_x_d(X16, V3);
        self.a.cbnz(true, X16, slow_lbl);

        self.a.ldr_q(V2, R_CTX, FP_MASK_25BIT_ROUND);
        self.a.and_16b(V2, reg, V2);
        self.a.ldr_q(V3, R_CTX, FP_MASK_25BIT_KEEP);
        self.a.and_16b(reg, reg, V3);
        self.a.add_2d(reg, reg, V2);
    }

    /// Pre-rounding checks for both `f64` lanes in `V0`: computes `|V0|` in `V2`,
    /// verifies `|V0| < max_norm_f32`, and dispatches exact 29-bit FMA ties to 2Sum.
    fn emit_guard_ps_both_lanes_pre(
        &mut self,
        slow_lbl: Label64,
        fma_tie: Option<(VReg, VReg, VReg, bool)>,
    ) {
        self.a.fabs_2d(V2, V0);
        self.a.ldr_q(V4, R_CTX, FP_MAX_NORM_F32);
        self.a.fcmgt_2d(V3, V4, V2);
        self.a.fmov_x_d(X16, V3);
        self.a.umov_x_d(X17, V3, 1);
        self.a.and_rs(true, X16, X16, X17, Shift::Lsl, 0);
        self.a.cbz(true, X16, slow_lbl);

        if let Some((va, vb, v_mul, is_sub)) = fma_tie {
            self.a.ldr_q(V3, R_CTX, FP_MASK_29BIT);
            self.a.and_16b(V3, V0, V3);
            self.a.ldr_q(V4, R_CTX, FP_HALF_29BIT);
            self.a.cmeq_2d(V3, V3, V4);
            self.a.fmov_x_d(X1, V3);
            self.a.umov_x_d(X2, V3, 1);
            self.a.orr_rs(true, X16, X1, X2, Shift::Lsl, 0);
            let tie_stub = self.a.label();
            let tie_resume = self.a.label();
            self.a.cbnz(true, X16, tie_stub);
            self.a.bind(tie_resume);
            self.fp_stubs.fma_ties.push(FmaTieStub {
                stub_label: tie_stub,
                resume_label: tie_resume,
                va,
                vb,
                v_mul,
                is_sub,
                is_packed: true,
                reload_abs_in_v2: self.cfg.fp_ni,
            });
        }
    }

    /// Finishes `FPSCR.NI == 1` rounding + branchless FTZ directly into `vd`.
    fn emit_guard_ps_finish_ni(&mut self, vd: VReg, negate: bool) {
        debug_assert_ne!(vd, V2);
        self.a.fcvtn_2s_2d(vd, V0);
        self.a.fcvtl_2d_2s(vd, vd);
        self.a.ldr_q(V4, R_CTX, FP_MIN_NORM_F32);
        self.a.fcmge_2d(V2, V2, V4);
        self.a.ldr_q(V4, R_CTX, FP_SIGN_MASK);
        self.a.orr_16b(V2, V2, V4);
        self.a.and_16b(vd, vd, V2);
        if negate {
            self.a.fneg_2d(vd, vd);
        }
    }

    fn emit_guard_ps_both_lanes(
        &mut self,
        slow_lbl: Label64,
        fma_tie: Option<(VReg, VReg, VReg, bool)>,
        negate: bool,
    ) {
        self.emit_guard_ps_both_lanes_pre(slow_lbl, fma_tie);
        if self.cfg.fp_ni {
            self.emit_guard_ps_finish_ni(V3, negate);
            self.a.mov_16b(V2, V3);
        } else {
            self.a.fcvtn_2s_2d(V2, V0);
            self.a.fcvtl_2d_2s(V2, V2);
            // Fall back only if ps0 is subnormal so FPRF records PD/ND.
            self.a.fmov_x_d(X1, V2);
            self.a.lsl64_imm(X1, X1, 1);
            let ps0_ok = self.a.label();
            self.a.cbz(true, X1, ps0_ok);
            self.a.lsr64_imm(X1, X1, 53);
            self.a.subs_imm(false, ZR, X1, 897, false);
            self.a.b_cond(Cond::Cc, slow_lbl);
            self.a.bind(ps0_ok);
            if negate {
                self.a.fneg_2d(V2, V2);
            }
        }
    }

    /// Writes `FPSCR.FPCC` (preserving `FPSCR.C` bit 16!) and `cr_fields[crfd]`
    /// from ordered `fcmp` NZCV flags. Clobbers `X16`, `X17`.
    fn emit_fp_compare_result(&mut self, crfd: u32) {
        self.deferred_fprf = None;
        // After ordered fcmp (V=0): EQ -> 2 (FE), GT -> 4 (FG), LT (Mi) -> 8 (FL).
        self.a.cset32(X16, Cond::Ne);
        self.a.csinc(false, X16, X16, X16, Cond::Pl);
        self.a.mov_imm32(X17, 2);
        self.a.lslv(false, X16, X17, X16);
        if !self.is_cr_dead(crfd) {
            self.a.strb(X16, R_CTX, off!(cr_fields) + crfd);
        }
        self.a.ldr32(X17, R_CTX, off!(fpscr));
        self.a.bfi(false, X17, X16, fpscr_bits::FPRF_SHIFT, 4);
        self.a.str32(X17, R_CTX, off!(fpscr));
    }

    /// Helper for checking `f64` normal-or-zero (`exp == 0 && mant == 0` or `1 <= exp <= 0x7FE`)
    /// on `x0`. Clobbers `x1`.
    fn emit_check_f64_normal_or_zero(&mut self, slow_lbl: Label64) {
        self.a.lsl64_imm(X1, X0, 1);
        let ok = self.a.label();
        self.a.cbz(true, X1, ok);
        self.a.lsr64_imm(X1, X1, 53);
        self.a.sub_imm(false, X1, X1, 1, false);
        self.a.subs_imm(false, ZR, X1, 0x7FD, false);
        self.a.b_cond(Cond::Hi, slow_lbl);
        self.a.bind(ok);
    }

    /// Rejects zero or Inf/NaN in `x1` (divisor lane check). Clobbers `x1`.
    fn emit_check_divisor_nonzero_finite(&mut self, slow_lbl: Label64) {
        self.a.lsl64_imm(X1, X1, 1);
        self.a.cbz(true, X1, slow_lbl);
        self.a.lsr64_imm(X1, X1, 53);
        self.a.subs_imm(false, ZR, X1, 0x7FF, false);
        self.a.b_cond(Cond::Eq, slow_lbl);
    }

    #[allow(clippy::too_many_lines)]
    pub(crate) fn lower_table4(
        &mut self,
        pc: u32,
        inst: u32,
        prior_cycles: u32,
        _cost: u32,
    ) -> LowerOutcome {
        if !self.cfg.ps_enabled || decode::rc(inst) {
            return LowerOutcome::Fallback;
        }
        let packed_layout = core::mem::size_of::<Fpr>() == 16
            && offset_of!(Fpr, ps0) == 0
            && offset_of!(Fpr, ps1) == 8;
        if !packed_layout {
            return LowerOutcome::Fallback;
        }
        let fd = decode::rd(inst);
        let fa = decode::ra(inst);
        let fb = decode::rb(inst);
        let fc = decode::fc(inst);
        let fpr_nu = *self.fpr_next_use();

        match decode::subop5(inst) {
            10 | 11 if self.cfg.fp_arith_fast => {
                // ps_sum0 (10): [a.ps0 + b.ps1, c.ps1], FPRF from ps0
                // ps_sum1 (11): [c.ps0, a.ps0 + b.ps1], FPRF from ps1
                let is_sum1 = decode::subop5(inst) == 11;
                let va = self.fpr.lock_read(&mut self.a, fa, &fpr_nu);
                let vb = self.fpr.lock_read(&mut self.a, fb, &fpr_nu);
                let vc = self.fpr.lock_read(&mut self.a, fc, &fpr_nu);
                let slow_lbl = self.make_slow_exit(pc, prior_cycles);

                self.a.dup_2d_lane(V1, vb, 1);
                self.a.fadd(true, V0, va, V1); // sum in V0.d[0]
                if is_sum1 {
                    self.a.fmov_d(V1, vc);
                } else {
                    self.a.dup_2d_lane(V1, vc, 1);
                }

                for vr in [V0, V1] {
                    self.a.fmov_x_d(X1, vr);
                    self.a.lsl64_imm(X1, X1, 1);
                    let ok = self.a.label();
                    self.a.cbz(true, X1, ok);
                    self.a.lsr64_imm(X1, X1, 53);
                    self.a.sub_imm(false, X1, X1, 897, false);
                    self.a.subs_imm(false, ZR, X1, 252, false);
                    self.a.b_cond(Cond::Hi, slow_lbl);
                    self.a.bind(ok);
                }

                self.a.fcvt_s_d(V0, V0);
                self.a.fcvt_d_s(V0, V0);
                self.a.fcvt_s_d(V1, V1);
                self.a.fcvt_d_s(V1, V1);
                let vd = self.fpr.lock_write_both(&mut self.a, fd, &fpr_nu);
                if is_sum1 {
                    self.a.trn1_2d(vd, V1, V0);
                } else {
                    self.a.trn1_2d(vd, V0, V1);
                }
                self.fpr.set_is_single(fd, true);
                if !self.can_defer_fprf() {
                    self.a.fmov_x_d(X0, V0);
                }
                self.finish_fprf(fd, is_sum1);
                return LowerOutcome::Continue;
            }
            18 if self.cfg.fp_arith_fast => {
                // ps_div
                let va = self.fpr.lock_read(&mut self.a, fa, &fpr_nu);
                let vb = self.fpr.lock_read(&mut self.a, fb, &fpr_nu);
                let slow_lbl = self.make_slow_exit(pc, prior_cycles);

                self.a.fmov_x_d(X1, vb);
                self.emit_check_divisor_nonzero_finite(slow_lbl);
                self.a.umov_x_d(X1, vb, 1);
                self.emit_check_divisor_nonzero_finite(slow_lbl);

                self.a.fdiv_2d(V0, va, vb);
                self.emit_guard_ps_both_lanes(slow_lbl, None, false);
                let vd = self.fpr.lock_write_both(&mut self.a, fd, &fpr_nu);
                self.a.mov_16b(vd, V2);
                self.fpr.set_is_single(fd, true);
                if self.cfg.fp_ni {
                    self.fpr.set_no_subnormal_f32(fd, true);
                }
                if !self.can_defer_fprf() {
                    self.a.fmov_x_d(X0, vd);
                }
                self.finish_fprf(fd, false);
                return LowerOutcome::Continue;
            }
            24 | 26 if self.cfg.fp_arith_fast => {
                // ps_res (24) / ps_rsqrte (26)
                let is_rsqrte = decode::subop5(inst) == 26;
                let vb = self.fpr.lock_read(&mut self.a, fb, &fpr_nu);
                let slow_lbl = self.make_slow_exit(pc, prior_cycles);

                // Lane 1 first into V1, then lane 0 into V0 (atomic fallback!).
                self.a.umov_x_d(X0, vb, 1);
                if is_rsqrte {
                    self.emit_approx_rsqrt_normal(slow_lbl);
                    self.a.lsr64_imm(X1, X0, 52);
                    self.a.sub_imm(false, X1, X1, 897, false);
                    self.a.subs_imm(false, ZR, X1, 252, false);
                    self.a.b_cond(Cond::Hi, slow_lbl);
                    self.a.fmov_d_x(V1, X0);
                    self.a.fcvt_s_d(V1, V1);
                    self.a.fcvt_d_s(V1, V1);
                } else {
                    self.emit_approx_recip_normal(slow_lbl);
                    self.a.fmov_d_x(V1, X0);
                }

                self.a.fmov_x_d(X0, vb);
                if is_rsqrte {
                    self.emit_approx_rsqrt_normal(slow_lbl);
                    self.a.lsr64_imm(X1, X0, 52);
                    self.a.sub_imm(false, X1, X1, 897, false);
                    self.a.subs_imm(false, ZR, X1, 252, false);
                    self.a.b_cond(Cond::Hi, slow_lbl);
                    self.a.fmov_d_x(V0, X0);
                    self.a.fcvt_s_d(V0, V0);
                    self.a.fcvt_d_s(V0, V0);
                    if !self.can_defer_fprf() {
                        self.a.fmov_x_d(X0, V0);
                    }
                } else {
                    self.emit_approx_recip_normal(slow_lbl);
                    self.a.fmov_d_x(V0, X0);
                }

                let vd = self.fpr.lock_write_both(&mut self.a, fd, &fpr_nu);
                self.a.trn1_2d(vd, V0, V1);
                self.fpr.set_is_single(fd, true);
                self.finish_fprf(fd, false);
                return LowerOutcome::Continue;
            }
            20 | 21 | 25 | 12 | 13 if self.cfg.fp_arith_fast => {
                let op5 = decode::subop5(inst);
                let va = self.fpr.lock_read(&mut self.a, fa, &fpr_nu);
                let v_rhs = if matches!(op5, 20 | 21) {
                    self.fpr.lock_read(&mut self.a, fb, &fpr_nu)
                } else {
                    self.fpr.lock_read(&mut self.a, fc, &fpr_nu)
                };
                let slow_lbl = self.make_slow_exit(pc, prior_cycles);

                match op5 {
                    21 => self.a.fadd_2d(V0, va, v_rhs),
                    20 => self.a.fsub_2d(V0, va, v_rhs),
                    25 => {
                        if self.fpr.is_single(fc) {
                            self.a.fmul_2d(V0, va, v_rhs);
                        } else {
                            self.a.mov_16b(V1, v_rhs);
                            self.emit_force_25bit_vreg(V1, true, slow_lbl);
                            self.a.fmul_2d(V0, va, V1);
                        }
                    }
                    12 | 13 => {
                        self.a.dup_2d_lane(V1, v_rhs, u32::from(op5 == 13));
                        if !self.fpr.is_single(fc) {
                            self.emit_force_25bit_vreg(V1, false, slow_lbl);
                        }
                        self.a.fmul_2d(V0, va, V1);
                    }
                    _ => unreachable!(),
                }

                let vd = if self.cfg.fp_ni {
                    self.emit_guard_ps_both_lanes_pre(slow_lbl, None);
                    let vd = self.fpr.lock_write_both(&mut self.a, fd, &fpr_nu);
                    self.emit_guard_ps_finish_ni(vd, false);
                    vd
                } else {
                    self.emit_guard_ps_both_lanes(slow_lbl, None, false);
                    let vd = self.fpr.lock_write_both(&mut self.a, fd, &fpr_nu);
                    self.a.mov_16b(vd, V2);
                    vd
                };
                self.fpr.set_is_single(fd, true);
                if self.cfg.fp_ni {
                    self.fpr.set_no_subnormal_f32(fd, true);
                }
                if !self.can_defer_fprf() {
                    self.a.fmov_x_d(X0, vd);
                }
                self.finish_fprf(fd, false);
                return LowerOutcome::Continue;
            }
            14 | 15 | 28..=31 if self.cfg.fp_arith_fast => {
                let op5 = decode::subop5(inst);
                let va = self.fpr.lock_read(&mut self.a, fa, &fpr_nu);
                let vb = self.fpr.lock_read(&mut self.a, fb, &fpr_nu);
                let vc = self.fpr.lock_read(&mut self.a, fc, &fpr_nu);
                let slow_lbl = self.make_slow_exit(pc, prior_cycles);

                let v_mul = match op5 {
                    14 | 15 => {
                        self.a.dup_2d_lane(V1, vc, u32::from(op5 == 15));
                        if !self.fpr.is_single(fc) {
                            self.emit_force_25bit_vreg(V1, false, slow_lbl);
                        }
                        V1
                    }
                    _ => {
                        if self.fpr.is_single(fc) {
                            vc
                        } else {
                            self.a.mov_16b(V1, vc);
                            self.emit_force_25bit_vreg(V1, true, slow_lbl);
                            V1
                        }
                    }
                };

                let is_sub = matches!(op5, 28 | 30);
                if is_sub {
                    self.a.fneg_2d(V0, vb);
                } else {
                    self.a.mov_16b(V0, vb);
                }
                self.a.fmla_2d(V0, va, v_mul);

                let negate = matches!(op5, 30 | 31);
                let vd = if self.cfg.fp_ni {
                    self.emit_guard_ps_both_lanes_pre(slow_lbl, Some((va, vb, v_mul, is_sub)));
                    let vd = self.fpr.lock_write_both(&mut self.a, fd, &fpr_nu);
                    self.emit_guard_ps_finish_ni(vd, negate);
                    vd
                } else {
                    self.emit_guard_ps_both_lanes(slow_lbl, Some((va, vb, v_mul, is_sub)), negate);
                    let vd = self.fpr.lock_write_both(&mut self.a, fd, &fpr_nu);
                    self.a.mov_16b(vd, V2);
                    vd
                };
                self.fpr.set_is_single(fd, true);
                if self.cfg.fp_ni {
                    self.fpr.set_no_subnormal_f32(fd, true);
                }
                if !self.can_defer_fprf() {
                    self.a.fmov_x_d(X0, vd);
                }
                self.finish_fprf(fd, false);
                return LowerOutcome::Continue;
            }
            23 => {
                // ps_sel: 2-instruction NEON `fcmge.2d #0.0` + `bsl.16b`!
                self.before_non_fprf_write(fd);
                let va = self.fpr.lock_read(&mut self.a, fa, &fpr_nu);
                let vb = self.fpr.lock_read(&mut self.a, fb, &fpr_nu);
                let vc = self.fpr.lock_read(&mut self.a, fc, &fpr_nu);
                self.a.fcmge_zero_2d(V0, va);
                self.a.bsl_16b(V0, vc, vb);
                let vd = self.fpr.lock_write_both(&mut self.a, fd, &fpr_nu);
                self.a.mov_16b(vd, V0);
                let both_single = self.fpr.is_single(fb) && self.fpr.is_single(fc);
                let both_no_sub =
                    self.fpr.is_no_subnormal_f32(fb) && self.fpr.is_no_subnormal_f32(fc);
                self.fpr.set_is_single(fd, both_single);
                self.fpr.set_no_subnormal_f32(fd, both_no_sub);
                return LowerOutcome::Continue;
            }
            _ => {}
        }

        match decode::subop10(inst) {
            0 | 32 | 64 | 96 => {
                // ps_cmpu0 (0), ps_cmpo0 (32), ps_cmpu1 (64), ps_cmpo1 (96)
                let hi_lane = matches!(decode::subop10(inst), 64 | 96);
                let va = self.fpr.lock_read(&mut self.a, fa, &fpr_nu);
                let vb = self.fpr.lock_read(&mut self.a, fb, &fpr_nu);
                let slow_lbl = self.make_slow_exit(pc, prior_cycles);
                if hi_lane {
                    self.a.dup_2d_lane(V0, va, 1);
                    self.a.dup_2d_lane(V1, vb, 1);
                    self.a.fcmp(true, V0, V1);
                } else {
                    self.a.fcmp(true, va, vb);
                }
                self.a.b_cond(Cond::Vs, slow_lbl);
                self.emit_fp_compare_result(decode::crfd(inst));
                LowerOutcome::Continue
            }
            72 => {
                // ps_mr
                self.before_non_fprf_write(fd);
                if fd != fb {
                    let vb = self.fpr.lock_read(&mut self.a, fb, &fpr_nu);
                    let vd = self.fpr.lock_write_both(&mut self.a, fd, &fpr_nu);
                    self.a.mov_16b(vd, vb);
                    let s = self.fpr.is_single(fb);
                    let ns = self.fpr.is_no_subnormal_f32(fb);
                    self.fpr.set_is_single(fd, s);
                    self.fpr.set_no_subnormal_f32(fd, ns);
                }
                LowerOutcome::Continue
            }
            40 | 136 | 264 => {
                // ps_neg, ps_nabs, ps_abs
                self.before_non_fprf_write(fd);
                let sub = decode::subop10(inst);
                let vb = self.fpr.lock_read(&mut self.a, fb, &fpr_nu);
                let vd = self.fpr.lock_write_both(&mut self.a, fd, &fpr_nu);
                match sub {
                    40 => self.a.fneg_2d(vd, vb),
                    136 => {
                        self.a.fabs_2d(vd, vb);
                        self.a.fneg_2d(vd, vd);
                    }
                    _ => self.a.fabs_2d(vd, vb),
                }
                let s = self.fpr.is_single(fb);
                let ns = self.fpr.is_no_subnormal_f32(fb);
                self.fpr.set_is_single(fd, s);
                self.fpr.set_no_subnormal_f32(fd, ns);
                LowerOutcome::Continue
            }
            528 | 560 | 592 | 624 => {
                // ps_merge00, ps_merge01, ps_merge10, ps_merge11
                self.before_non_fprf_write(fd);
                let sub = decode::subop10(inst);
                let va = self.fpr.lock_read(&mut self.a, fa, &fpr_nu);
                let vb = self.fpr.lock_read(&mut self.a, fb, &fpr_nu);
                let vd = self.fpr.lock_write_both(&mut self.a, fd, &fpr_nu);
                match sub {
                    528 => self.a.trn1_2d(vd, va, vb),
                    624 => self.a.trn2_2d(vd, va, vb),
                    592 => self.a.ext_8(vd, va, vb),
                    _ => {
                        // ps_merge01: [a.ps0, b.ps1]
                        if vd == va {
                            self.a.ins_d_lane(vd, 1, vb, 1);
                        } else if vd == vb {
                            self.a.ins_d_lane(vd, 0, va, 0);
                        } else {
                            self.a.mov_16b(vd, va);
                            self.a.ins_d_lane(vd, 1, vb, 1);
                        }
                    }
                }
                let both_single = self.fpr.is_single(fa) && self.fpr.is_single(fb);
                let both_no_sub =
                    self.fpr.is_no_subnormal_f32(fa) && self.fpr.is_no_subnormal_f32(fb);
                self.fpr.set_is_single(fd, both_single);
                self.fpr.set_no_subnormal_f32(fd, both_no_sub);
                LowerOutcome::Continue
            }
            _ => LowerOutcome::Fallback,
        }
    }

    #[allow(clippy::too_many_lines)]
    pub(crate) fn lower_table59(&mut self, pc: u32, inst: u32, prior_cycles: u32) -> LowerOutcome {
        if !self.cfg.fp_arith_fast || decode::rc(inst) {
            return LowerOutcome::Fallback;
        }
        let op5 = decode::subop5(inst);
        let fd = decode::rd(inst);
        let fa = decode::ra(inst);
        let fb = decode::rb(inst);
        let fc = decode::fc(inst);
        let fpr_nu = *self.fpr_next_use();

        if op5 == 24 {
            // fres
            let vb = self.fpr.lock_read(&mut self.a, fb, &fpr_nu);
            let slow_lbl = self.make_slow_exit(pc, prior_cycles);
            self.a.fmov_x_d(X0, vb);
            self.emit_approx_recip_normal(slow_lbl);
            let vd = self.fpr.lock_write_both(&mut self.a, fd, &fpr_nu);
            self.a.fmov_d_x(vd, X0);
            self.a.dup_2d_lane(vd, vd, 0);
            self.fpr.set_is_single(fd, true);
            self.finish_fprf(fd, false);
            return LowerOutcome::Continue;
        }

        let is_fma = matches!(op5, 28..=31);
        if !matches!(op5, 18 | 20 | 21 | 25) && !is_fma {
            return LowerOutcome::Fallback;
        }

        let va = self.fpr.lock_read(&mut self.a, fa, &fpr_nu);
        let v_op2 = if matches!(op5, 18 | 20 | 21) {
            self.fpr.lock_read(&mut self.a, fb, &fpr_nu)
        } else {
            self.fpr.lock_read(&mut self.a, fc, &fpr_nu)
        };
        let v_add = if is_fma { Some(self.fpr.lock_read(&mut self.a, fb, &fpr_nu)) } else { None };
        let slow_lbl = self.make_slow_exit(pc, prior_cycles);

        let mut fma_mul_reg = v_op2;
        match op5 {
            21 => self.a.fadd(true, V0, va, v_op2),
            20 => self.a.fsub(true, V0, va, v_op2),
            25 => {
                if self.fpr.is_single(fc) {
                    self.a.fmul(true, V0, va, v_op2);
                } else {
                    self.a.fmov_d(V1, v_op2);
                    self.emit_force_25bit_vreg(V1, false, slow_lbl);
                    self.a.fmul(true, V0, va, V1);
                }
            }
            18 => {
                self.a.fmov_x_d(X1, v_op2);
                self.emit_check_divisor_nonzero_finite(slow_lbl);
                self.a.fdiv(true, V0, va, v_op2);
            }
            28..=31 => {
                if !self.fpr.is_single(fc) {
                    self.a.fmov_d(V1, v_op2);
                    self.emit_force_25bit_vreg(V1, false, slow_lbl);
                    fma_mul_reg = V1;
                }
                let vb = v_add.expect("fma addend");
                if matches!(op5, 29 | 31) {
                    self.a.fmadd(true, V0, va, fma_mul_reg, vb);
                } else {
                    self.a.fnmsub(true, V0, va, fma_mul_reg, vb);
                }
            }
            _ => unreachable!(),
        }

        // Scalar single overflow/NaN/Inf guard: |V0| < max_norm_f32 (keeps |V0| in V2!).
        self.a.fabs(true, V2, V0);
        self.a.ldr_q(V4, R_CTX, FP_MAX_NORM_F32);
        self.a.fcmgt_2d(V3, V4, V2);
        self.a.fmov_x_d(X16, V3);
        self.a.cbz(true, X16, slow_lbl);

        if is_fma {
            self.a.ldr_q(V3, R_CTX, FP_MASK_29BIT);
            self.a.and_16b(V3, V0, V3);
            self.a.ldr_q(V4, R_CTX, FP_HALF_29BIT);
            self.a.cmeq_2d(V3, V3, V4);
            self.a.fmov_x_d(X1, V3);
            let tie_stub = self.a.label();
            let tie_resume = self.a.label();
            self.a.cbnz(true, X1, tie_stub);
            self.a.bind(tie_resume);
            self.fp_stubs.fma_ties.push(FmaTieStub {
                stub_label: tie_stub,
                resume_label: tie_resume,
                va,
                vb: v_add.expect("fma addend"),
                v_mul: fma_mul_reg,
                is_sub: matches!(op5, 28 | 30),
                is_packed: false,
                reload_abs_in_v2: self.cfg.fp_ni,
            });
        }

        self.a.fcvt_s_d(V1, V0);
        self.a.fcvt_d_s(V1, V1);

        if self.cfg.fp_ni {
            self.a.ldr_q(V4, R_CTX, FP_MIN_NORM_F32);
            self.a.fcmge_2d(V2, V2, V4);
            self.a.ldr_q(V4, R_CTX, FP_SIGN_MASK);
            self.a.orr_16b(V2, V2, V4);
            self.a.and_16b(V1, V1, V2);
        } else {
            self.a.fmov_x_d(X1, V1);
            self.a.lsl64_imm(X1, X1, 1);
            let not_sub = self.a.label();
            self.a.cbz(true, X1, not_sub);
            self.a.lsr64_imm(X1, X1, 53);
            self.a.subs_imm(false, ZR, X1, 897, false);
            self.a.b_cond(Cond::Cc, slow_lbl);
            self.a.bind(not_sub);
        }

        if op5 == 29 {
            // `fmadds` sets FI/FR/XX/FX (matches `gc_cpu::fpu::op_fmadds`).
            self.a.ldr32(X2, R_CTX, off!(fpscr));
            self.a.fcmp(true, V0, V1);
            let exact = self.a.label();
            let done_fi = self.a.label();
            self.a.b_cond(Cond::Eq, exact);
            self.a.tst32_const(X2, fpscr_bits::XE, X16);
            self.a.b_cond(Cond::Ne, slow_lbl);
            self.a.and32_const(X2, X2, !fpscr_bits::FR, X16);
            self.a.orr32_const(X2, X2, fpscr_bits::FI | fpscr_bits::XX | fpscr_bits::FX, X16);
            self.a.b(done_fi);
            self.a.bind(exact);
            self.a.and32_const(X2, X2, !(fpscr_bits::FI | fpscr_bits::FR), X16);
            self.a.bind(done_fi);
            self.a.str32(X2, R_CTX, off!(fpscr));
        }

        if matches!(op5, 30 | 31) {
            self.a.fneg(true, V1, V1);
        }
        let vd = self.fpr.lock_write_both(&mut self.a, fd, &fpr_nu);
        self.a.dup_2d_lane(vd, V1, 0);
        self.fpr.set_is_single(fd, true);
        if self.cfg.fp_ni {
            self.fpr.set_no_subnormal_f32(fd, true);
        }
        if op5 == 25 {
            self.a.ldr32(X2, R_CTX, off!(fpscr));
            self.a.and32_const(X2, X2, !(fpscr_bits::FI | fpscr_bits::FR), X16);
            self.a.str32(X2, R_CTX, off!(fpscr));
        }
        if !self.can_defer_fprf() {
            self.a.fmov_x_d(X0, vd);
        }
        self.finish_fprf(fd, false);
        LowerOutcome::Continue
    }

    #[allow(clippy::too_many_lines)]
    pub(crate) fn lower_table63(&mut self, pc: u32, inst: u32, prior_cycles: u32) -> LowerOutcome {
        if !self.cfg.fp_enabled || decode::rc(inst) {
            return LowerOutcome::Fallback;
        }
        let fd = decode::rd(inst);
        let fa = decode::ra(inst);
        let fb = decode::rb(inst);
        let fc = decode::fc(inst);
        let fpr_nu = *self.fpr_next_use();

        match decode::subop5(inst) {
            18 | 20 | 21 | 25 if self.cfg.fp_arith_fast => {
                let op5 = decode::subop5(inst);
                let va = self.fpr.lock_read(&mut self.a, fa, &fpr_nu);
                let v_rhs = if op5 == 25 {
                    self.fpr.lock_read(&mut self.a, fc, &fpr_nu)
                } else {
                    self.fpr.lock_read(&mut self.a, fb, &fpr_nu)
                };
                let slow_lbl = self.make_slow_exit(pc, prior_cycles);
                match op5 {
                    21 => self.a.fadd(true, V0, va, v_rhs),
                    20 => self.a.fsub(true, V0, va, v_rhs),
                    25 => self.a.fmul(true, V0, va, v_rhs),
                    18 => {
                        self.a.fmov_x_d(X1, v_rhs);
                        self.emit_check_divisor_nonzero_finite(slow_lbl);
                        self.a.fdiv(true, V0, va, v_rhs);
                    }
                    _ => unreachable!(),
                }
                self.a.fmov_x_d(X0, V0);
                self.emit_check_f64_normal_or_zero(slow_lbl);
                let vd = self.fpr.lock_read_write(&mut self.a, fd, &fpr_nu);
                self.a.ins_d_lane(vd, 0, V0, 0);
                self.fpr.set_is_single(fd, false);
                if op5 == 25 {
                    self.a.ldr32(X2, R_CTX, off!(fpscr));
                    self.a.and32_const(X2, X2, !(fpscr_bits::FI | fpscr_bits::FR), X16);
                    self.a.str32(X2, R_CTX, off!(fpscr));
                }
                self.finish_fprf(fd, false);
                return LowerOutcome::Continue;
            }
            28..=31 if self.cfg.fp_arith_fast => {
                let op5 = decode::subop5(inst);
                let va = self.fpr.lock_read(&mut self.a, fa, &fpr_nu);
                let vb = self.fpr.lock_read(&mut self.a, fb, &fpr_nu);
                let vc = self.fpr.lock_read(&mut self.a, fc, &fpr_nu);
                let slow_lbl = self.make_slow_exit(pc, prior_cycles);
                if matches!(op5, 28 | 30) {
                    self.a.fnmsub(true, V0, va, vc, vb);
                } else {
                    self.a.fmadd(true, V0, va, vc, vb);
                }
                self.a.fmov_x_d(X0, V0);
                self.emit_check_f64_normal_or_zero(slow_lbl);
                if matches!(op5, 30 | 31) {
                    self.a.fneg(true, V0, V0);
                    self.a.fmov_x_d(X0, V0);
                }
                let vd = self.fpr.lock_read_write(&mut self.a, fd, &fpr_nu);
                self.a.ins_d_lane(vd, 0, V0, 0);
                self.fpr.set_is_single(fd, false);
                self.finish_fprf(fd, false);
                return LowerOutcome::Continue;
            }
            26 if self.cfg.fp_arith_fast => {
                // frsqrte
                let vb = self.fpr.lock_read(&mut self.a, fb, &fpr_nu);
                let slow_lbl = self.make_slow_exit(pc, prior_cycles);
                self.a.fmov_x_d(X0, vb);
                self.emit_approx_rsqrt_normal(slow_lbl);
                let vd = self.fpr.lock_read_write(&mut self.a, fd, &fpr_nu);
                self.a.ins_d_x(vd, 0, X0);
                self.fpr.set_is_single(fd, false);
                self.finish_fprf(fd, false);
                return LowerOutcome::Continue;
            }
            23 => {
                // fsel: `(fa.ps0 >= -0.0) ? fc.ps0 : fb.ps0` (NaN -> fb.ps0, preserves ps1).
                self.before_non_fprf_write(fd);
                let va = self.fpr.lock_read(&mut self.a, fa, &fpr_nu);
                let vb = self.fpr.lock_read(&mut self.a, fb, &fpr_nu);
                let vc = self.fpr.lock_read(&mut self.a, fc, &fpr_nu);
                self.a.fcmp_zero(true, va);
                self.a.fcsel(true, V0, vc, vb, Cond::Ge);
                let vd = self.fpr.lock_read_write(&mut self.a, fd, &fpr_nu);
                self.a.ins_d_lane(vd, 0, V0, 0);
                self.fpr.set_is_single(fd, false);
                return LowerOutcome::Continue;
            }
            _ => {}
        }

        match decode::subop10(inst) {
            12 if self.cfg.fp_arith_fast => {
                // frsp (duplicates rounded result into both ps0 & ps1!)
                let vb = self.fpr.lock_read(&mut self.a, fb, &fpr_nu);
                let slow_lbl = self.make_slow_exit(pc, prior_cycles);
                self.a.fmov_x_d(X1, vb);
                self.a.lsl64_imm(X1, X1, 1);
                let ok = self.a.label();
                self.a.cbz(true, X1, ok);
                self.a.lsr64_imm(X1, X1, 53);
                self.a.sub_imm(false, X1, X1, 897, false);
                self.a.subs_imm(false, ZR, X1, 252, false);
                self.a.b_cond(Cond::Hi, slow_lbl);
                self.a.bind(ok);

                self.a.fcvt_s_d(V1, vb);
                self.a.fcvt_d_s(V1, V1);
                self.a.ldr32(X2, R_CTX, off!(fpscr));
                self.a.fcmp(true, vb, V1);
                let exact = self.a.label();
                let write_fpscr = self.a.label();
                self.a.b_cond(Cond::Eq, exact);

                self.a.tst32_const(X2, fpscr_bits::XE, X16);
                self.a.b_cond(Cond::Ne, slow_lbl);
                self.a.and32_const(X2, X2, !fpscr_bits::FR, X16);
                self.a.orr32_const(X2, X2, fpscr_bits::FI | fpscr_bits::XX | fpscr_bits::FX, X16);
                self.a.fabs(true, V0, vb);
                self.a.fabs(true, V2, V1);
                self.a.fcmp(true, V2, V0);
                let no_fr = self.a.label();
                self.a.b_cond(Cond::Le, no_fr);
                self.a.orr32_const(X2, X2, fpscr_bits::FR, X16);
                self.a.bind(no_fr);
                self.a.b(write_fpscr);

                self.a.bind(exact);
                self.a.and32_const(X2, X2, !(fpscr_bits::FI | fpscr_bits::FR), X16);
                self.a.bind(write_fpscr);
                self.a.str32(X2, R_CTX, off!(fpscr));

                let vd = self.fpr.lock_write_both(&mut self.a, fd, &fpr_nu);
                self.a.dup_2d_lane(vd, V1, 0);
                self.fpr.set_is_single(fd, true);
                if !self.can_defer_fprf() {
                    self.a.fmov_x_d(X0, vd);
                }
                self.finish_fprf(fd, false);
                LowerOutcome::Continue
            }
            15 if self.cfg.fp_arith_fast => {
                // fctiwz (preserves fd.ps1!)
                self.before_non_fprf_write(fd);
                let vb = self.fpr.lock_read(&mut self.a, fb, &fpr_nu);
                let slow_lbl = self.make_slow_exit(pc, prior_cycles);
                self.a.fmov_d(V0, vb);
                self.a.fcvtzs_w_d(X0, V0);
                // Reject saturation to i32::MIN or i32::MAX (handles Inf / out-of-range).
                self.a.mov_imm32(X16, 0x8000_0000);
                self.a.cmp32(X0, X16);
                self.a.b_cond(Cond::Eq, slow_lbl);
                self.a.mov_imm32(X16, 0x7FFF_FFFF);
                self.a.cmp32(X0, X16);
                self.a.b_cond(Cond::Eq, slow_lbl);

                self.a.scvtf_d_w(V1, X0);
                self.a.ldr32(X2, R_CTX, off!(fpscr));
                self.a.fcmp(true, V0, V1);
                // Reject NaN (which fcvtzs converts to 0).
                self.a.b_cond(Cond::Vs, slow_lbl);
                let exact = self.a.label();
                let write_fpscr = self.a.label();
                self.a.b_cond(Cond::Eq, exact);
                self.a.tst32_const(X2, fpscr_bits::XE, X16);
                self.a.b_cond(Cond::Ne, slow_lbl);
                self.a.and32_const(X2, X2, !fpscr_bits::FR, X16);
                self.a.orr32_const(X2, X2, fpscr_bits::FI | fpscr_bits::XX | fpscr_bits::FX, X16);
                self.a.b(write_fpscr);
                self.a.bind(exact);
                self.a.and32_const(X2, X2, !(fpscr_bits::FI | fpscr_bits::FR), X16);
                self.a.bind(write_fpscr);
                self.a.str32(X2, R_CTX, off!(fpscr));

                // Assemble `0xFFF8_0000_0000_0000 | (w0 as u64)` (+ bit 32 if `w0 == 0 && b < -0.0`).
                self.a.mov_imm32(X1, 0xFFF8_0000);
                let hi_done = self.a.label();
                self.a.cbnz(false, X0, hi_done);
                self.a.fmov_x_d(X2, V0);
                self.a.orr_rs(true, X1, X1, X2, Shift::Lsr, 63);
                self.a.bind(hi_done);
                self.a.orr_rs(true, X0, X0, X1, Shift::Lsl, 32);
                let vd = self.fpr.lock_read_write(&mut self.a, fd, &fpr_nu);
                self.a.ins_d_x(vd, 0, X0);
                self.fpr.set_is_single(fd, false);
                LowerOutcome::Continue
            }
            0 | 32 => {
                // fcmpu / fcmpo
                let va = self.fpr.lock_read(&mut self.a, fa, &fpr_nu);
                let vb = self.fpr.lock_read(&mut self.a, fb, &fpr_nu);
                let slow_lbl = self.make_slow_exit(pc, prior_cycles);
                self.a.fcmp(true, va, vb);
                self.a.b_cond(Cond::Vs, slow_lbl);
                self.emit_fp_compare_result(decode::crfd(inst));
                LowerOutcome::Continue
            }
            72 => {
                // fmr (updates fd.ps0, preserves fd.ps1)
                self.before_non_fprf_write(fd);
                if fd != fb {
                    let vb = self.fpr.lock_read(&mut self.a, fb, &fpr_nu);
                    let vd = self.fpr.lock_read_write(&mut self.a, fd, &fpr_nu);
                    self.a.ins_d_lane(vd, 0, vb, 0);
                    let both_single = self.fpr.is_single(fd) && self.fpr.is_single(fb);
                    self.fpr.set_is_single(fd, both_single);
                }
                LowerOutcome::Continue
            }
            40 | 136 | 264 => {
                // fneg, fnabs, fabs (updates fd.ps0, preserves fd.ps1)
                self.before_non_fprf_write(fd);
                let sub = decode::subop10(inst);
                let vb = self.fpr.lock_read(&mut self.a, fb, &fpr_nu);
                match sub {
                    40 => self.a.fneg(true, V0, vb),
                    136 => {
                        self.a.fabs(true, V0, vb);
                        self.a.fneg(true, V0, V0);
                    }
                    _ => self.a.fabs(true, V0, vb),
                }
                let vd = self.fpr.lock_read_write(&mut self.a, fd, &fpr_nu);
                self.a.ins_d_lane(vd, 0, V0, 0);
                let both_single = self.fpr.is_single(fd) && self.fpr.is_single(fb);
                self.fpr.set_is_single(fd, both_single);
                LowerOutcome::Continue
            }
            _ => LowerOutcome::Fallback,
        }
    }
}
