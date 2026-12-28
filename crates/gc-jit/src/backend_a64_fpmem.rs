//! Floating-Point and Quantized Paired Singles (`psq_l*` / `psq_st*`) memory
//! lowering for `gc-jit`'s `AArch64` backend with Hardware Fastmem, WGP staging,
//! and out-of-line quantized integer (`u8`/`u16`/`i8`/`i16`) stubs.

use core::mem::offset_of;

use gc_cpu::decode;
use gc_cpu::regs::spr;

use crate::a64::{Asm64, Cond, Label64, Reg64, Shift, VReg};
use crate::backend_a64::{
    BlockCompiler, FastmemStoreStub, LowerOutcome, PendingFastmemSite, SmcL2Check, StoreStubKind,
    WgpStoreStub, emit_ftz_conv_be,
};
use crate::backend_a64_fp::{FP_MIN_NORM_F32, FP_SIGN_MASK};
use crate::context::JitContext;
use crate::regcache_a64::{R_CTX, R_MEM};

macro_rules! off {
    ($field:ident) => {
        offset_of!(JitContext, $field) as u32
    };
}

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

/// Deferred out-of-line quantized integer `psq_l*` stub (GQR types 4..=7).
pub(crate) struct PsqIntLoadStub {
    pub stub_label: Label64,
    pub done_label: Label64,
    pub slow_label: Label64,
    pub ea_reg: Reg64,
    pub gqr_idx: usize,
    pub scalar: bool,
    pub update: bool,
}

/// Deferred out-of-line quantized integer `psq_st*` stub (GQR types 4..=7).
pub(crate) struct PsqIntStoreStub {
    pub stub_label: Label64,
    pub resume_label: Label64,
    pub slow_label: Label64,
    pub smc_exit_label: Label64,
    pub ea_reg: Reg64,
    pub gqr_idx: usize,
    pub scalar: bool,
    pub update: bool,
    pub v_fs: VReg,
}

/// Deferred out-of-line fault handler for FP/PS loads (`lfs`, `lfd`, `psq_l*` type 0):
/// handles 16 KiB Locked L1 Data Cache (`0xE000_0000..=0xE000_3FFF`) and polymorphic
/// MEM1 accesses without poisoning a shared load site to the interpreter.
pub(crate) struct FpLoadFaultStub {
    pub stub_label: Label64,
    pub resume_label: Label64,
    pub slow_label: Label64,
    pub ea_reg: Reg64,
    pub size: u32,
    pub check_align: bool,
    pub check_mem1: bool,
}

/// Collection of out-of-line FP/PS memory stubs owned by one [`BlockCompiler`].
#[derive(Default)]
pub(crate) struct FpMemStubs {
    pub fp_loads: Vec<FpLoadFaultStub>,
    pub psq_loads: Vec<PsqIntLoadStub>,
    pub psq_stores: Vec<PsqIntStoreStub>,
}

/// SWAR Inf/NaN check across two `f32` lanes packed in `x2` (clobbers `x3`, `x16`).
/// Branches to `slow_lbl` iff either lane has exponent `0xFF`.
fn emit_check_f32_pair_finite(a: &mut Asm64, slow_lbl: Label64) {
    a.mov_imm64(X16, 0x7F80_0000_7F80_0000);
    a.and_rs(true, X3, X2, X16, Shift::Lsl, 0);
    a.mov_imm64(X16, 0x0080_0000_0080_0000);
    a.add64(X3, X3, X16);
    a.mov_imm64(X16, 0x8000_0000_8000_0000);
    a.ands_rs(true, ZR, X3, X16, Shift::Lsl, 0);
    a.b_cond(Cond::Ne, slow_lbl);
}

/// Clamps non-NaN `f32` in `src` (`s` lane) to `[lo, hi]` and truncates to `i32` in `dst`.
/// Clobbers `V3`, `X16`.
fn emit_clamp_f32_to_i32(a: &mut Asm64, src: VReg, dst: Reg64, lo: f32, hi: f32) {
    a.mov_imm32(X16, lo.to_bits());
    a.fmov_s_w(V3, X16);
    a.fcmp(false, src, V3);
    a.fcsel(false, src, V3, src, Cond::Lt);
    a.mov_imm32(X16, hi.to_bits());
    a.fmov_s_w(V3, X16);
    a.fcmp(false, src, V3);
    a.fcsel(false, src, V3, src, Cond::Gt);
    a.fcvtzs_w_s(dst, src);
}

impl BlockCompiler {
    /// Lowers fast inline MEM1 floating-point loads (`lfs*` and `lfd*`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lower_fp_load(
        &mut self,
        pc: u32,
        prior_cycles: u32,
        _cost: u32,
        inst: u32,
        double: bool,
        indexed: bool,
        update: bool,
    ) -> LowerOutcome {
        if !self.cfg.fp_enabled || self.cfg.fast_mem1_mode == 0 || self.cfg.mem1_len < 4096 {
            return LowerOutcome::Fallback;
        }
        let fd = decode::rd(inst);
        let ra = decode::ra(inst);
        let size = if double { 8 } else { 4 };
        let gpr_nu = *self.gpr_next_use();
        let fpr_nu = *self.fpr_next_use();
        let simm = if !indexed { decode::simm16(inst) } else { 0 };

        self.before_non_fprf_write(fd);

        let (ea_reg, known_ea) = self.emit_ea(inst, indexed, update, None);
        let slow_lbl = self.make_slow_exit(pc, prior_cycles);

        if self.fastmem_active() {
            let skip_high = known_ea.is_some_and(|ea| ea >= 0x8000_0000)
                || (!indexed && ra != 0 && self.gpr.is_high_base(ra));
            if !skip_high {
                self.a.tbz(ea_reg, 31, slow_lbl);
            }
            let skip_align = known_ea.is_some_and(|ea| (ea & 3) == 0)
                || (!indexed && ra != 0 && self.gpr.is_aligned4(ra) && (simm & 3) == 0);
            if !skip_align {
                self.a.tst32_const(ea_reg, 3, X16);
                self.a.b_cond(Cond::Ne, slow_lbl);
            }
            let fault_stub_lbl = self.a.label();
            let resume_lbl = self.a.label();
            let fault_word = self.a.word_len();
            if double {
                self.a.ldr64_uxtw(X2, R_MEM, ea_reg);
            } else {
                self.a.ldr32_uxtw(X2, R_MEM, ea_reg);
            }
            self.a.bind(resume_lbl);
            self.pending_fastmem_sites.push(PendingFastmemSite {
                fault_word,
                stub_label: fault_stub_lbl,
                is_store: false,
            });
            self.fpmem_stubs.fp_loads.push(FpLoadFaultStub {
                stub_label: fault_stub_lbl,
                resume_label: resume_lbl,
                slow_label: slow_lbl,
                ea_reg,
                size,
                check_align: false,
                check_mem1: true,
            });
            if double {
                self.a.rev64(X2, X2);
            } else {
                self.a.rev32(X2, X2);
            }
        } else {
            if ea_reg != X0 {
                self.a.mov32(X0, ea_reg);
            }
            let l1_load_lbl = self.a.label();
            let resume_lbl = self.a.label();
            self.emit_soft_mem1_check(size, l1_load_lbl);
            self.a.tst32_const(X1, 3, X16);
            self.a.b_cond(Cond::Ne, slow_lbl);
            if double {
                self.a.ldr64_uxtw(X2, R_MEM, X1);
                self.a.bind(resume_lbl);
                self.a.rev64(X2, X2);
            } else {
                self.a.ldr32_uxtw(X2, R_MEM, X1);
                self.a.bind(resume_lbl);
                self.a.rev32(X2, X2);
            }
            self.fpmem_stubs.fp_loads.push(FpLoadFaultStub {
                stub_label: l1_load_lbl,
                resume_label: resume_lbl,
                slow_label: slow_lbl,
                ea_reg: X0,
                size,
                check_align: true,
                check_mem1: false,
            });
        }

        if double {
            // `lfd` updates `ps0` only and preserves `ps1`.
            let vd = self.fpr.lock_read_write(&mut self.a, fd, &fpr_nu);
            self.a.ins_d_x(vd, 0, X2);
            self.fpr.set_is_single(fd, false);
        } else {
            // Fall back on Inf/NaN (`exp == 0xFF`) so sNaN payloads stay bit-exact.
            self.a.ubfx(false, X3, X2, 23, 8);
            self.a.subs_imm(false, ZR, X3, 0xFF, false);
            self.a.b_cond(Cond::Eq, slow_lbl);
            let vd = self.fpr.lock_write_both(&mut self.a, fd, &fpr_nu);
            self.a.fmov_s_w(vd, X2);
            self.a.fcvt_d_s(vd, vd);
            self.a.dup_2d_lane(vd, vd, 0);
            self.fpr.set_is_single(fd, true);
        }

        if update {
            let r_ra = self.gpr.lock_write(&mut self.a, ra, &gpr_nu);
            self.a.mov32(r_ra, ea_reg);
            if self.fastmem_active() {
                self.gpr.mark_high_base(ra);
            }
            self.gpr.mark_aligned4(ra);
        } else if !indexed && ra != 0 {
            if self.fastmem_active() {
                self.gpr.mark_high_base(ra);
            }
            if (simm & 3) == 0 {
                self.gpr.mark_aligned4(ra);
            }
        }
        LowerOutcome::Continue
    }

    /// Lowers fast inline MEM1 floating-point stores (`stfs*`, `stfd*`, `stfiwx`)
    /// with hardware fastmem + WGP + SMC support.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lower_fp_store(
        &mut self,
        pc: u32,
        prior_cycles: u32,
        cost: u32,
        inst: u32,
        double: bool,
        raw_word: bool,
        indexed: bool,
        update: bool,
    ) -> LowerOutcome {
        if !self.cfg.fp_enabled || self.cfg.fast_mem1_mode == 0 || self.cfg.mem1_len < 4096 {
            return LowerOutcome::Fallback;
        }
        let fs = decode::rs(inst);
        let ra = decode::ra(inst);
        let size = if double { 8 } else { 4 };
        let gpr_nu = *self.gpr_next_use();
        let fpr_nu = *self.fpr_next_use();
        let simm = if !indexed { decode::simm16(inst) } else { 0 };

        let (ea_reg, known_ea) = self.emit_ea(inst, indexed, update, None);
        let v_fs = self.fpr.lock_read(&mut self.a, fs, &fpr_nu);
        let fs_src = self.capture_fpr_src(fs);
        let stub_kind = if double {
            StoreStubKind::Stfd { src: fs_src }
        } else if raw_word {
            StoreStubKind::Stfiwx { src: fs_src }
        } else {
            StoreStubKind::Stfs { src: fs_src }
        };
        let slow_lbl = self.make_slow_exit(pc, prior_cycles);
        let resume_lbl = self.a.label();

        if self.fastmem_active() {
            let smc_exit_lbl = self.make_smc_exit(pc, prior_cycles);
            let snap = self.capture_snapshot();
            let fault_stub_lbl = self.a.label();

            let skip_high = known_ea.is_some_and(|ea| ea >= 0x8000_0000)
                || (!indexed && ra != 0 && self.gpr.is_high_base(ra));
            if !skip_high {
                self.a.tbz(ea_reg, 31, slow_lbl);
            }
            let skip_align = known_ea.is_some_and(|ea| (ea & 3) == 0)
                || (!indexed && ra != 0 && self.gpr.is_aligned4(ra) && (simm & 3) == 0);
            if !skip_align {
                self.a.tst32_const(ea_reg, 3, X16);
                self.a.b_cond(Cond::Ne, slow_lbl);
            }

            if !double && !raw_word {
                if self.fpr.is_single(fs) {
                    self.a.fcvt_s_d(V0, v_fs);
                    self.a.fmov_w_s(X2, V0);
                } else {
                    self.a.fmov_x_d(X2, v_fs);
                    self.a.lsl64_imm(X3, X2, 1);
                    let conv_ok = self.a.label();
                    self.a.cbz(true, X3, conv_ok);
                    self.a.lsr64_imm(X3, X3, 53);
                    self.a.subs_imm(false, ZR, X3, 896, false);
                    self.a.b_cond(Cond::Ls, slow_lbl);
                    self.a.bind(conv_ok);
                    self.a.lsr64_imm(X3, X2, 32);
                    self.a.and32_const(X3, X3, 0xC000_0000, X16);
                    self.a.ubfx(true, X2, X2, 29, 30);
                    self.a.orr32(X2, X2, X3);
                }
                self.a.rev32(X2, X2);
            } else if double {
                self.a.fmov_x_d(X2, v_fs);
                self.a.rev64(X2, X2);
            } else {
                self.a.fmov_w_s(X2, v_fs);
                self.a.rev32(X2, X2);
            }

            let fault_word = self.a.word_len();
            if double {
                self.a.str64_uxtw(X2, R_MEM, ea_reg);
            } else {
                self.a.str32_uxtw(X2, R_MEM, ea_reg);
            }
            self.pending_fastmem_sites.push(PendingFastmemSite {
                fault_word,
                stub_label: fault_stub_lbl,
                is_store: true,
            });
            self.a.bind(resume_lbl);

            let can_be_mmio_or_wgp = !matches!(ra, 1 | 2 | 13) && (indexed || ra != 0);
            self.fastmem_store_stubs.push(FastmemStoreStub {
                stub_label: fault_stub_lbl,
                resume_label: resume_lbl,
                slow_label: slow_lbl,
                smc_exit_label: smc_exit_lbl,
                pc,
                prior_cycles,
                cost,
                update,
                ra,
                can_be_mmio_or_wgp,
                ea_reg,
                kind: stub_kind,
                snap,
            });

            if update {
                let r_ra = self.gpr.lock_write(&mut self.a, ra, &gpr_nu);
                self.a.mov32(r_ra, ea_reg);
                self.gpr.mark_high_base(ra);
                self.gpr.mark_aligned4(ra);
            } else if !indexed && ra != 0 {
                self.gpr.mark_high_base(ra);
                if (simm & 3) == 0 {
                    self.gpr.mark_aligned4(ra);
                }
            }
            return LowerOutcome::Continue;
        }

        // Software-fastmem path.
        if ea_reg != X0 {
            self.a.mov32(X0, ea_reg);
        }
        let snap = self.capture_snapshot();
        let addr_fail_lbl = if !raw_word {
            let wgp_lbl = self.a.label();
            self.wgp_stubs.push(WgpStoreStub {
                wgp_label: wgp_lbl,
                resume_label: resume_lbl,
                slow_label: slow_lbl,
                pc,
                prior_cycles,
                cost,
                update,
                ra,
                kind: stub_kind,
                snap,
            });
            wgp_lbl
        } else {
            slow_lbl
        };
        self.emit_soft_mem1_check(size, addr_fail_lbl);
        self.a.tst32_const(X1, 3, X16);
        self.a.b_cond(Cond::Ne, slow_lbl);
        if size == 8 {
            self.a.and32_const(X2, X1, 0xFFF, X16);
            self.a.cmp32_const(X2, 4088, X16);
            self.a.b_cond(Cond::Hi, slow_lbl);
        }

        if !double && !raw_word {
            self.a.fmov_x_d(X2, v_fs);
            self.a.lsl64_imm(X3, X2, 1);
            let conv_ok = self.a.label();
            self.a.cbz(true, X3, conv_ok);
            self.a.lsr64_imm(X3, X3, 53);
            self.a.subs_imm(false, ZR, X3, 896, false);
            self.a.b_cond(Cond::Ls, slow_lbl);
            self.a.bind(conv_ok);

            self.emit_smc_guard(pc, prior_cycles, 4);
            self.a.fmov_x_d(X2, v_fs);
            self.a.lsr64_imm(X3, X2, 32);
            self.a.and32_const(X3, X3, 0xC000_0000, X16);
            self.a.ubfx(true, X2, X2, 29, 30);
            self.a.orr32(X2, X2, X3);
            self.a.rev32(X2, X2);
            self.a.str32_uxtw(X2, R_MEM, X1);
        } else {
            self.emit_smc_guard(pc, prior_cycles, size);
            if double {
                self.a.fmov_x_d(X2, v_fs);
                self.a.rev64(X2, X2);
                self.a.str64_uxtw(X2, R_MEM, X1);
            } else {
                self.a.fmov_w_s(X2, v_fs);
                self.a.rev32(X2, X2);
                self.a.str32_uxtw(X2, R_MEM, X1);
            }
        }
        self.a.bind(resume_lbl);
        if update {
            let r_ra = self.gpr.lock_write(&mut self.a, ra, &gpr_nu);
            self.a.mov32(r_ra, X0);
        }
        LowerOutcome::Continue
    }

    /// Lowers `psq_l`, `psq_lu`, `psq_lx`, and `psq_lux` across all valid GQR types.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lower_psq_load(
        &mut self,
        pc: u32,
        prior_cycles: u32,
        _cost: u32,
        inst: u32,
        indexed: bool,
        update: bool,
    ) -> LowerOutcome {
        let enabled = if indexed { self.cfg.ps_enabled } else { self.cfg.psq_enabled };
        if !enabled || self.cfg.fast_mem1_mode == 0 || self.cfg.mem1_len < 4096 {
            return LowerOutcome::Fallback;
        }
        let gqr_idx = if indexed { decode::psq_ix(inst) } else { decode::psq_i(inst) };
        let scalar = if indexed { decode::psq_wx(inst) } else { decode::psq_w(inst) };
        let ra = decode::ra(inst);
        let fd = decode::rd(inst);
        let gpr_nu = *self.gpr_next_use();
        let fpr_nu = *self.fpr_next_use();
        let known_type0 = gqr_idx == 0 && self.cfg.gqr0_is_zero;

        self.before_non_fprf_write(fd);

        let simm_override = if indexed { None } else { Some(decode::simm12(inst)) };
        let (ea_reg, known_ea) = self.emit_ea(inst, indexed, update, simm_override);
        let slow_lbl = self.make_slow_exit(pc, prior_cycles);
        let done_lbl = self.a.label();

        if !known_type0 {
            self.a.ldr64(X16, R_CTX, off!(spr_ptr));
            self.a.ldr32(X2, X16, ((spr::GQR0 + gqr_idx) * 4) as u32);
            let type_int = self.a.label();
            self.a.tst32_const(X2, 0x0007_0000, X16);
            self.a.b_cond(Cond::Ne, type_int);
            self.fpmem_stubs.psq_loads.push(PsqIntLoadStub {
                stub_label: type_int,
                done_label: done_lbl,
                slow_label: slow_lbl,
                ea_reg,
                gqr_idx,
                scalar,
                update,
            });
        }

        // --- Type 0: IEEE-754 float32 ---
        if self.fastmem_active() {
            let skip_high = known_ea.is_some_and(|ea| ea >= 0x8000_0000)
                || (!indexed && ra != 0 && self.gpr.is_high_base(ra));
            if !skip_high {
                self.a.tbz(ea_reg, 31, slow_lbl);
            }
            let fault_stub_lbl = self.a.label();
            let resume_lbl = self.a.label();
            let fault_word = self.a.word_len();
            if scalar {
                self.a.ldr32_uxtw(X2, R_MEM, ea_reg);
            } else {
                self.a.ldr64_uxtw(X2, R_MEM, ea_reg);
            }
            self.a.bind(resume_lbl);
            self.pending_fastmem_sites.push(PendingFastmemSite {
                fault_word,
                stub_label: fault_stub_lbl,
                is_store: false,
            });
            self.fpmem_stubs.fp_loads.push(FpLoadFaultStub {
                stub_label: fault_stub_lbl,
                resume_label: resume_lbl,
                slow_label: slow_lbl,
                ea_reg,
                size: if scalar { 4 } else { 8 },
                check_align: false,
                check_mem1: true,
            });
        } else {
            if ea_reg != X0 {
                self.a.mov32(X0, ea_reg);
            }
            let size = if scalar { 4 } else { 8 };
            let l1_load_lbl = self.a.label();
            let resume_lbl = self.a.label();
            self.emit_soft_mem1_check(size, l1_load_lbl);
            if scalar {
                self.a.ldr32_uxtw(X2, R_MEM, X1);
            } else {
                self.a.ldr64_uxtw(X2, R_MEM, X1);
            }
            self.a.bind(resume_lbl);
            self.fpmem_stubs.fp_loads.push(FpLoadFaultStub {
                stub_label: l1_load_lbl,
                resume_label: resume_lbl,
                slow_label: slow_lbl,
                ea_reg: X0,
                size,
                check_align: false,
                check_mem1: false,
            });
        }

        if scalar {
            self.a.rev32(X2, X2);
            self.a.ubfx(false, X3, X2, 23, 8);
            self.a.subs_imm(false, ZR, X3, 0xFF, false);
            self.a.b_cond(Cond::Eq, slow_lbl);
            self.a.fmov_s_w(V0, X2);
            self.a.fcvt_d_s(V0, V0);
            self.a.mov_imm64(X3, 1.0_f64.to_bits());
            self.a.ins_d_x(V0, 1, X3);
        } else {
            self.a.rev64(X2, X2);
            self.a.extr(true, X2, X2, X2, 32);
            emit_check_f32_pair_finite(&mut self.a, slow_lbl);
            self.a.fmov_d_x(V0, X2);
            self.a.fcvtl_2d_2s(V0, V0);
        }

        self.a.bind(done_lbl);
        let vd = self.fpr.lock_write_both(&mut self.a, fd, &fpr_nu);
        self.a.mov_16b(vd, V0);
        self.fpr.set_is_single(fd, true);
        if update {
            let r_ra = self.gpr.lock_write(&mut self.a, ra, &gpr_nu);
            self.a.mov32(r_ra, ea_reg);
            if self.fastmem_active() {
                self.gpr.mark_high_base(ra);
            }
        } else if !indexed && ra != 0 && self.fastmem_active() {
            self.gpr.mark_high_base(ra);
        }
        LowerOutcome::Continue
    }

    /// Lowers `psq_st`, `psq_stu`, `psq_stx`, and `psq_stux` across all valid GQR types.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lower_psq_store(
        &mut self,
        pc: u32,
        prior_cycles: u32,
        cost: u32,
        inst: u32,
        indexed: bool,
        update: bool,
    ) -> LowerOutcome {
        let enabled = if indexed { self.cfg.ps_enabled } else { self.cfg.psq_enabled };
        if !enabled || self.cfg.fast_mem1_mode == 0 || self.cfg.mem1_len < 4096 {
            return LowerOutcome::Fallback;
        }
        let gqr_idx = if indexed { decode::psq_ix(inst) } else { decode::psq_i(inst) };
        let scalar = if indexed { decode::psq_wx(inst) } else { decode::psq_w(inst) };
        let ra = decode::ra(inst);
        let fs = decode::rs(inst);
        let gpr_nu = *self.gpr_next_use();
        let fpr_nu = *self.fpr_next_use();
        let known_type0 = gqr_idx == 0 && self.cfg.gqr0_is_zero;

        let simm_override = if indexed { None } else { Some(decode::simm12(inst)) };
        let (ea_reg, known_ea) = self.emit_ea(inst, indexed, update, simm_override);
        let v_fs = self.fpr.lock_read(&mut self.a, fs, &fpr_nu);
        let fs_src = self.capture_fpr_src(fs);
        let stub_kind = StoreStubKind::PsqF32 { src: fs_src, scalar };

        let slow_lbl = self.make_slow_exit(pc, prior_cycles);
        let resume_lbl = self.a.label();

        if !known_type0 {
            let smc_int_lbl = self.make_smc_exit(pc, prior_cycles);
            self.a.ldr64(X16, R_CTX, off!(spr_ptr));
            self.a.ldr32(X2, X16, ((spr::GQR0 + gqr_idx) * 4) as u32);
            let type_int = self.a.label();
            self.a.tst32_const(X2, 7, X16);
            self.a.b_cond(Cond::Ne, type_int);
            self.fpmem_stubs.psq_stores.push(PsqIntStoreStub {
                stub_label: type_int,
                resume_label: resume_lbl,
                slow_label: slow_lbl,
                smc_exit_label: smc_int_lbl,
                ea_reg,
                gqr_idx,
                scalar,
                update,
                v_fs,
            });
        }

        // --- Type 0: float32 FTZ ---
        if self.fastmem_active() {
            let smc_exit_lbl = self.make_smc_exit(pc, prior_cycles);
            let snap = self.capture_snapshot();
            let fault_stub_lbl = self.a.label();

            let skip_high = known_ea.is_some_and(|ea| ea >= 0x8000_0000)
                || (!indexed && ra != 0 && self.gpr.is_high_base(ra));
            if !skip_high {
                self.a.tbz(ea_reg, 31, slow_lbl);
            }

            if self.fpr.is_single(fs) {
                if self.fpr.is_no_subnormal_f32(fs) {
                    self.a.fcvtn_2s_2d(V0, v_fs);
                } else {
                    self.a.fabs_2d(V0, v_fs);
                    self.a.ldr_q(V4, R_CTX, FP_MIN_NORM_F32);
                    self.a.fcmge_2d(V0, V0, V4);
                    self.a.ldr_q(V4, R_CTX, FP_SIGN_MASK);
                    self.a.orr_16b(V0, V0, V4);
                    self.a.and_16b(V0, V0, v_fs);
                    self.a.fcvtn_2s_2d(V0, V0);
                }
                if scalar {
                    self.a.fmov_w_s(X2, V0);
                    self.a.rev32(X2, X2);
                } else {
                    self.a.fmov_x_d(X2, V0);
                    self.a.rev64(X2, X2);
                    self.a.extr(true, X2, X2, X2, 32);
                }
            } else {
                // Save `X0` in `X3` if `ea_reg == X0` while `emit_ftz_conv_be` uses `X0..X2`.
                if ea_reg == X0 {
                    self.a.mov32(X3, X0);
                }
                self.a.fmov_x_d(X0, v_fs);
                emit_ftz_conv_be(&mut self.a);
                if scalar {
                    self.a.mov32(X2, X0);
                } else {
                    self.a.mov32(X17, X0); // low 32 bits = big-endian ps0
                    self.a.umov_x_d(X0, v_fs, 1);
                    emit_ftz_conv_be(&mut self.a);
                    self.a.orr_rs(true, X2, X17, X0, Shift::Lsl, 32);
                }
                if ea_reg == X0 {
                    self.a.mov32(X0, X3);
                }
            }

            let fault_word = self.a.word_len();
            if scalar {
                self.a.str32_uxtw(X2, R_MEM, ea_reg);
            } else {
                self.a.str64_uxtw(X2, R_MEM, ea_reg);
            }
            self.pending_fastmem_sites.push(PendingFastmemSite {
                fault_word,
                stub_label: fault_stub_lbl,
                is_store: true,
            });

            let can_be_mmio_or_wgp = !matches!(ra, 1 | 2 | 13) && (indexed || ra != 0);
            self.fastmem_store_stubs.push(FastmemStoreStub {
                stub_label: fault_stub_lbl,
                resume_label: resume_lbl,
                slow_label: slow_lbl,
                smc_exit_label: smc_exit_lbl,
                pc,
                prior_cycles,
                cost,
                update,
                ra,
                can_be_mmio_or_wgp,
                ea_reg,
                kind: stub_kind,
                snap,
            });
        } else {
            if ea_reg != X0 {
                self.a.mov32(X0, ea_reg);
            }
            let size_f32 = if scalar { 4 } else { 8 };
            let snap = self.capture_snapshot();
            let wgp_lbl = self.a.label();
            self.wgp_stubs.push(WgpStoreStub {
                wgp_label: wgp_lbl,
                resume_label: resume_lbl,
                slow_label: slow_lbl,
                pc,
                prior_cycles,
                cost,
                update,
                ra,
                kind: stub_kind,
                snap,
            });
            self.emit_soft_mem1_check(size_f32, wgp_lbl);
            self.a.and32_const(X2, X1, 0xFFF, X16);
            self.a.cmp32_const(X2, 4096 - size_f32, X16);
            self.a.b_cond(Cond::Hi, slow_lbl);
            self.emit_smc_guard(pc, prior_cycles, size_f32);

            self.a.str32(X0, R_CTX, off!(smc_phys));
            self.a.add64_uxtw(X3, R_MEM, X1, 0);
            self.a.fmov_x_d(X0, v_fs);
            emit_ftz_conv_be(&mut self.a);
            self.a.str32(X0, X3, 0);
            if !scalar {
                self.a.umov_x_d(X0, v_fs, 1);
                emit_ftz_conv_be(&mut self.a);
                self.a.str32(X0, X3, 4);
            }
            if update {
                self.a.ldr32(X0, R_CTX, off!(smc_phys));
            }
        }

        self.a.bind(resume_lbl);
        if update {
            let r_ra = self.gpr.lock_write(&mut self.a, ra, &gpr_nu);
            self.a.mov32(r_ra, ea_reg);
            if self.fastmem_active() {
                self.gpr.mark_high_base(ra);
            }
        } else if !indexed && ra != 0 && self.fastmem_active() {
            self.gpr.mark_high_base(ra);
        }
        LowerOutcome::Continue
    }

    /// Emits all deferred out-of-line FP/PS load fault and quantized `psq_l*` / `psq_st*` stubs.
    #[allow(clippy::too_many_lines)]
    pub(crate) fn emit_fpmem_stubs(&mut self) {
        let mem1_len = self.cfg.mem1_len;
        // 0. FP/PS load fault stubs (Locked L1 + polymorphic MEM1 fallback).
        for stub in core::mem::take(&mut self.fpmem_stubs.fp_loads) {
            self.a.bind(stub.stub_label);
            let ea = stub.ea_reg;
            if stub.check_align {
                self.a.tst32_const(ea, 3, X16);
                self.a.b_cond(Cond::Ne, stub.slow_label);
            }
            let check_mem1_lbl = if stub.check_mem1 { self.a.label() } else { stub.slow_label };
            self.a.ldr64(X16, R_CTX, off!(locked_l1_ptr));
            self.a.cbz(true, X16, check_mem1_lbl);
            self.a.and32_const(X1, ea, 0xFFFF_C000, X17);
            self.a.mov_imm32(X3, 0xE000_0000);
            self.a.cmp32(X1, X3);
            self.a.b_cond(Cond::Ne, check_mem1_lbl);
            self.a.and32_const(X1, ea, 0x3FFF, X17);
            if stub.size > 1 {
                self.a.cmp32_const(X1, 0x4000 - stub.size, X17);
                self.a.b_cond(Cond::Hi, stub.slow_label);
            }
            if stub.size == 8 {
                self.a.ldr64_uxtw(X2, X16, X1);
            } else {
                self.a.ldr32_uxtw(X2, X16, X1);
            }
            self.a.b(stub.resume_label);

            if stub.check_mem1 {
                self.a.bind(check_mem1_lbl);
                self.a.tbz(ea, 31, stub.slow_label);
                self.a.and32_const(X1, ea, 0xBFFF_FFFF, X17);
                self.a.eor32_const(X1, X1, 0x8000_0000, X17);
                let max_start = mem1_len.saturating_sub(stub.size - 1);
                self.a.cmp32_const(X1, max_start, X17);
                self.a.b_cond(Cond::Cs, stub.slow_label);
                self.a.ldr64(X16, R_CTX, off!(mem1_ptr));
                if stub.size == 8 {
                    self.a.ldr64_uxtw(X2, X16, X1);
                } else {
                    self.a.ldr32_uxtw(X2, X16, X1);
                }
                self.a.b(stub.resume_label);
            }
        }

        // 1. Quantized integer `psq_l*` (entry: `X2 = GQR[gqr_idx]`, `ea_reg` = raw EA).
        for psq in core::mem::take(&mut self.fpmem_stubs.psq_loads) {
            self.a.bind(psq.stub_label);
            self.a.ubfx(false, X2, X2, 16, 3);
            self.a.subs_imm(false, ZR, X2, 4, false);
            self.a.b_cond(Cond::Cc, psq.slow_label);

            if psq.ea_reg != X0 {
                self.a.mov32(X0, psq.ea_reg);
            }
            if psq.update {
                self.a.str32(X0, R_CTX, off!(smc_phys));
            }
            let psq_l_l1 = self.a.label();
            let psq_l_have_base = self.a.label();
            self.emit_soft_mem1_check(4, psq_l_l1);
            self.a.ldr64(X3, R_CTX, off!(mem1_ptr));
            self.a.add64_uxtw(X3, X3, X1, 0);
            self.a.b(psq_l_have_base);

            self.a.bind(psq_l_l1);
            self.a.ldr64(X16, R_CTX, off!(locked_l1_ptr));
            self.a.cbz(true, X16, psq.slow_label);
            self.a.and32_const(X1, X0, 0xFFFF_C000, X17);
            self.a.mov_imm32(X3, 0xE000_0000);
            self.a.cmp32(X1, X3);
            self.a.b_cond(Cond::Ne, psq.slow_label);
            self.a.and32_const(X1, X0, 0x3FFF, X17);
            self.a.cmp32_const(X1, 0x3FFC, X17);
            self.a.b_cond(Cond::Hi, psq.slow_label);
            self.a.add64_uxtw(X3, X16, X1, 0);

            self.a.bind(psq_l_have_base);

            let lbl_u16 = self.a.label();
            let lbl_i8 = self.a.label();
            let lbl_i16 = self.a.label();
            let scale_conv = self.a.label();

            self.a.subs_imm(false, ZR, X2, 5, false);
            self.a.b_cond(Cond::Eq, lbl_u16);
            self.a.subs_imm(false, ZR, X2, 6, false);
            self.a.b_cond(Cond::Eq, lbl_i8);
            self.a.subs_imm(false, ZR, X2, 7, false);
            self.a.b_cond(Cond::Eq, lbl_i16);

            // Type 4: u8
            self.a.ldrb(X0, X3, 0);
            self.a.ucvtf_s_w(V0, X0);
            if !psq.scalar {
                self.a.ldrb(X0, X3, 1);
                self.a.ucvtf_s_w(V1, X0);
            }
            self.a.b(scale_conv);

            // Type 5: u16 (big-endian)
            self.a.bind(lbl_u16);
            self.a.ldrh(X0, X3, 0);
            self.a.rev16_32(X0, X0);
            self.a.uxth(X0, X0);
            self.a.ucvtf_s_w(V0, X0);
            if !psq.scalar {
                self.a.ldrh(X0, X3, 2);
                self.a.rev16_32(X0, X0);
                self.a.uxth(X0, X0);
                self.a.ucvtf_s_w(V1, X0);
            }
            self.a.b(scale_conv);

            // Type 6: i8
            self.a.bind(lbl_i8);
            self.a.ldrb(X0, X3, 0);
            self.a.sxtb32(X0, X0);
            self.a.scvtf_s_w(V0, X0);
            if !psq.scalar {
                self.a.ldrb(X0, X3, 1);
                self.a.sxtb32(X0, X0);
                self.a.scvtf_s_w(V1, X0);
            }
            self.a.b(scale_conv);

            // Type 7: i16 (big-endian)
            self.a.bind(lbl_i16);
            self.a.ldrh(X0, X3, 0);
            self.a.rev16_32(X0, X0);
            self.a.sxth32(X0, X0);
            self.a.scvtf_s_w(V0, X0);
            if !psq.scalar {
                self.a.ldrh(X0, X3, 2);
                self.a.rev16_32(X0, X0);
                self.a.sxth32(X0, X0);
                self.a.scvtf_s_w(V1, X0);
            }

            self.a.bind(scale_conv);
            self.a.ldr64(X16, R_CTX, off!(spr_ptr));
            self.a.ldr32(X1, X16, ((spr::GQR0 + psq.gqr_idx) * 4) as u32);
            self.a.ubfx(false, X1, X1, 24, 6);
            self.a.ldr64(X16, R_CTX, off!(dequant_table_ptr));
            self.a.ldr_s_rr_lsl2(V2, X16, X1);
            self.a.fmul(false, V0, V0, V2);
            self.a.fcvt_d_s(V0, V0);
            if psq.scalar {
                self.a.mov_imm64(X1, 1.0_f64.to_bits());
                self.a.ins_d_x(V0, 1, X1);
            } else {
                self.a.fmul(false, V1, V1, V2);
                self.a.fcvt_d_s(V1, V1);
                self.a.trn1_2d(V0, V0, V1);
            }
            if psq.update {
                self.a.ldr32(X0, R_CTX, off!(smc_phys));
            }
            self.a.b(psq.done_label);
        }

        // 2. Quantized integer `psq_st*` (entry: `X2 = GQR[gqr_idx]`, `ea_reg` = raw EA).
        for psq in core::mem::take(&mut self.fpmem_stubs.psq_stores) {
            self.a.bind(psq.stub_label);
            self.a.and32_const(X2, X2, 7, X16);
            self.a.subs_imm(false, ZR, X2, 4, false);
            self.a.b_cond(Cond::Cc, psq.slow_label);

            if psq.ea_reg != X0 {
                self.a.mov32(X0, psq.ea_reg);
            }
            let psq_s_l1 = self.a.label();
            let psq_s_scale = self.a.label();
            self.emit_soft_mem1_check(4, psq_s_l1);
            self.a.and32_const(X3, X1, 0xFFF, X16);
            self.a.cmp32_const(X3, 4092, X16);
            self.a.b_cond(Cond::Hi, psq.slow_label);
            self.a.str32(ZR, R_CTX, off!(mmio_val));
            self.a.b(psq_s_scale);

            self.a.bind(psq_s_l1);
            self.a.ldr64(X16, R_CTX, off!(locked_l1_ptr));
            self.a.cbz(true, X16, psq.slow_label);
            self.a.and32_const(X1, X0, 0xFFFF_C000, X17);
            self.a.mov_imm32(X3, 0xE000_0000);
            self.a.cmp32(X1, X3);
            self.a.b_cond(Cond::Ne, psq.slow_label);
            self.a.and32_const(X1, X0, 0x3FFF, X17);
            self.a.cmp32_const(X1, 0x3FFC, X17);
            self.a.b_cond(Cond::Hi, psq.slow_label);
            self.a.mov_imm32(X3, 1);
            self.a.str32(X3, R_CTX, off!(mmio_val));

            self.a.bind(psq_s_scale);
            self.a.ldr64(X16, R_CTX, off!(spr_ptr));
            self.a.ldr32(X3, X16, ((spr::GQR0 + psq.gqr_idx) * 4) as u32);
            self.a.ubfx(false, X3, X3, 8, 6);
            self.a.ldr64(X16, R_CTX, off!(quant_table_ptr));
            self.a.ldr_s_rr_lsl2(V2, X16, X3);

            self.a.fcvt_s_d(V0, psq.v_fs);
            self.a.fmul(false, V0, V0, V2);
            self.a.fcmp(false, V0, V0);
            self.a.b_cond(Cond::Vs, psq.slow_label);
            if !psq.scalar {
                self.a.dup_2d_lane(V1, psq.v_fs, 1);
                self.a.fcvt_s_d(V1, V1);
                self.a.fmul(false, V1, V1, V2);
                self.a.fcmp(false, V1, V1);
                self.a.b_cond(Cond::Vs, psq.slow_label);
            }

            // L1 + out-of-line L2 SMC check for MEM1 only (skip for Locked L1).
            let check_label = self.a.label();
            let smc_resume = self.a.label();
            let psq_s_use_l1 = self.a.label();
            let psq_s_have_base = self.a.label();
            self.a.ldr32(X16, R_CTX, off!(mmio_val));
            self.a.cbnz(false, X16, psq_s_use_l1);
            self.emit_code_page_check(X1, check_label);
            self.a.bind(smc_resume);
            self.smc_l2_checks.push(SmcL2Check {
                check_label,
                resume_label: smc_resume,
                smc_exit_label: psq.smc_exit_label,
                size: 4,
            });
            self.a.ldr64(X3, R_CTX, off!(mem1_ptr));
            self.a.b(psq_s_have_base);

            self.a.bind(psq_s_use_l1);
            self.a.ldr64(X3, R_CTX, off!(locked_l1_ptr));

            self.a.bind(psq_s_have_base);
            if psq.update {
                self.a.str32(X0, R_CTX, off!(smc_phys));
            }
            self.a.ldr64(X16, R_CTX, off!(spr_ptr));
            self.a.ldr32(X2, X16, ((spr::GQR0 + psq.gqr_idx) * 4) as u32);
            self.a.and32_const(X2, X2, 7, X16);
            self.a.add64_uxtw(X3, X3, X1, 0);

            let lbl_u16 = self.a.label();
            let lbl_i8 = self.a.label();
            let lbl_i16 = self.a.label();
            let done_int = self.a.label();

            self.a.subs_imm(false, ZR, X2, 5, false);
            self.a.b_cond(Cond::Eq, lbl_u16);
            self.a.subs_imm(false, ZR, X2, 6, false);
            self.a.b_cond(Cond::Eq, lbl_i8);
            self.a.subs_imm(false, ZR, X2, 7, false);
            self.a.b_cond(Cond::Eq, lbl_i16);

            // Type 4: u8
            emit_clamp_f32_to_i32(&mut self.a, V0, X0, 0.0, 255.0);
            self.a.strb(X0, X3, 0);
            if !psq.scalar {
                emit_clamp_f32_to_i32(&mut self.a, V1, X0, 0.0, 255.0);
                self.a.strb(X0, X3, 1);
            }
            self.a.b(done_int);

            // Type 5: u16
            self.a.bind(lbl_u16);
            emit_clamp_f32_to_i32(&mut self.a, V0, X0, 0.0, 65535.0);
            self.a.rev16_32(X0, X0);
            self.a.strh(X0, X3, 0);
            if !psq.scalar {
                emit_clamp_f32_to_i32(&mut self.a, V1, X0, 0.0, 65535.0);
                self.a.rev16_32(X0, X0);
                self.a.strh(X0, X3, 2);
            }
            self.a.b(done_int);

            // Type 6: i8
            self.a.bind(lbl_i8);
            emit_clamp_f32_to_i32(&mut self.a, V0, X0, -128.0, 127.0);
            self.a.strb(X0, X3, 0);
            if !psq.scalar {
                emit_clamp_f32_to_i32(&mut self.a, V1, X0, -128.0, 127.0);
                self.a.strb(X0, X3, 1);
            }
            self.a.b(done_int);

            // Type 7: i16
            self.a.bind(lbl_i16);
            emit_clamp_f32_to_i32(&mut self.a, V0, X0, -32768.0, 32767.0);
            self.a.rev16_32(X0, X0);
            self.a.strh(X0, X3, 0);
            if !psq.scalar {
                emit_clamp_f32_to_i32(&mut self.a, V1, X0, -32768.0, 32767.0);
                self.a.rev16_32(X0, X0);
                self.a.strh(X0, X3, 2);
            }

            self.a.bind(done_int);
            if psq.update {
                self.a.ldr32(X0, R_CTX, off!(smc_phys));
            }
            self.a.b(psq.resume_label);
        }
    }
}
