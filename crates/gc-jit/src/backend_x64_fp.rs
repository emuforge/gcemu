//! Floating-Point, Paired Singles, and Quantized Load/Store (`psq_*`) lowering
//! for `gc-jit`'s `x86_64` backend with Dolphin-style `FprCache` (`Xmm4..=Xmm15`),
//! Hardware Fastmem (`[r13 + rax]` + `MOVBE`), and Dead-`FPSCR.FPRF` deferral.

use core::mem::offset_of;

use gc_cpu::decode;
use gc_cpu::regs::{Fpr, fpscr_bits, spr};

use crate::backend_x64::{
    BlockCompiler, FastmemStoreStub, FmaTieStub, FpLoadFaultStub, LowerOutcome, PendingFastmemSite,
    PreconvertedPayload, PsqIntLoadStub, PsqIntStoreStub, StoreStubKind, WgpStoreStub,
    emit_ftz_conv_be, emit_update_fprf_normal_or_zero_asm,
};
use crate::context::{FpConsts, JitContext};
use crate::x64::{Cc, Label, Reg, Xmm};

const FP_ABS_MASK: i32 =
    (offset_of!(JitContext, fp_consts) + offset_of!(FpConsts, abs_mask)) as i32;
const FP_SIGN_MASK: i32 =
    (offset_of!(JitContext, fp_consts) + offset_of!(FpConsts, sign_mask)) as i32;
const FP_MIN_NORM_F32: i32 =
    (offset_of!(JitContext, fp_consts) + offset_of!(FpConsts, min_norm_f32)) as i32;
const FP_MAX_NORM_F32: i32 =
    (offset_of!(JitContext, fp_consts) + offset_of!(FpConsts, max_norm_f32)) as i32;
const FP_MIN_NORM_F64: i32 =
    (offset_of!(JitContext, fp_consts) + offset_of!(FpConsts, min_norm_f64)) as i32;
const FP_MASK_29BIT: i32 =
    (offset_of!(JitContext, fp_consts) + offset_of!(FpConsts, mask_29bit)) as i32;
const FP_HALF_29BIT: i32 =
    (offset_of!(JitContext, fp_consts) + offset_of!(FpConsts, half_29bit)) as i32;
const FP_MASK_25BIT_KEEP: i32 =
    (offset_of!(JitContext, fp_consts) + offset_of!(FpConsts, mask_25bit_keep)) as i32;
const FP_MASK_25BIT_ROUND: i32 =
    (offset_of!(JitContext, fp_consts) + offset_of!(FpConsts, mask_25bit_round)) as i32;

impl BlockCompiler {
    /// Emits `FPSCR.FPRF` update from `rax` (guaranteed normal or +/-0.0) or defers it
    /// to cold slow-exit stubs when a later FP op in this block overwrites `FPRF`.
    fn finish_fprf(&mut self, producing_fpr: usize, is_ps1: bool) {
        if self.can_defer_fprf() {
            self.deferred_fprf = Some((producing_fpr as u8, is_ps1));
        } else {
            self.deferred_fprf = None;
            emit_update_fprf_normal_or_zero_asm(&mut self.a);
        }
    }

    /// Lowers fast inline MEM1 floating-point loads (`lfs*` and `lfd*`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lower_fp_load(
        &mut self,
        pc: u32,
        prior_cycles: u32,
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

        self.before_non_fprf_write(fd);

        let simm = if !indexed { decode::simm16(inst) } else { 0 };
        let fast_direct = self.fastmem_active()
            && !indexed
            && !update
            && ra != 0
            && self.gpr.is_high_base(ra)
            && self.gpr.is_aligned4(ra)
            && (simm & 3) == 0
            && self.gpr.get_imm(ra).is_none();

        if fast_direct {
            let r_a = self.gpr.lock_read(&mut self.a, ra, &gpr_nu);
            let slow_lbl = self.make_slow_exit(pc, prior_cycles);
            let fault_stub_lbl = self.a.label();
            let resume_lbl = self.a.label();
            let fault_offset = self.a.len();
            if double {
                if self.cfg.has_movbe {
                    self.a.movbe64_rm_sib_disp(Reg::Rdx, Reg::R13, r_a, simm);
                } else {
                    self.a.mov64_rm_sib_disp(Reg::Rdx, Reg::R13, r_a, simm);
                }
            } else if self.cfg.has_movbe {
                self.a.movbe32_rm_sib_disp(Reg::Rdx, Reg::R13, r_a, simm);
            } else {
                self.a.mov32_rm_sib_disp(Reg::Rdx, Reg::R13, r_a, simm);
            }
            self.a.pad_to_min_bytes(fault_offset, 5);
            self.a.bind(resume_lbl);
            self.pending_fastmem_sites.push(PendingFastmemSite {
                fault_offset,
                stub_label: fault_stub_lbl,
                is_store: false,
            });
            self.fp_load_fault_stubs.push(FpLoadFaultStub {
                stub_label: fault_stub_lbl,
                resume_label: resume_lbl,
                slow_label: slow_lbl,
                size,
                use_movbe: self.cfg.has_movbe,
                check_align: false,
                check_mem1: true,
                base_disp: Some((r_a, simm)),
            });
            if !self.cfg.has_movbe {
                if double {
                    self.a.bswap64(Reg::Rdx);
                } else {
                    self.a.bswap32(Reg::Rdx);
                }
            }
            if double {
                self.a.movq_xr(Xmm::Xmm0, Reg::Rdx);
                let xmm_fd = self.fpr.lock_read_write(&mut self.a, fd, &fpr_nu, Reg::Rcx);
                self.a.movsd_rr(xmm_fd, Xmm::Xmm0);
                self.fpr.set_is_single(fd, false);
            } else {
                self.a.mov32_rr(Reg::Rcx, Reg::Rdx);
                self.a.and32_ri(Reg::Rcx, 0x7F80_0000);
                self.a.cmp32_ri(Reg::Rcx, 0x7F80_0000);
                self.a.jcc(Cc::E, slow_lbl);
                let xmm_fd = self.fpr.lock_write_both(&mut self.a, fd, &fpr_nu, Reg::Rcx);
                self.a.movd_xr(xmm_fd, Reg::Rdx);
                self.a.cvtss2sd(xmm_fd, xmm_fd);
                self.a.unpcklpd(xmm_fd, xmm_fd);
                self.fpr.set_is_single(fd, true);
            }
            return LowerOutcome::Continue;
        }

        let known_ea = self.emit_ea_into_eax(inst, indexed, update, None);
        let slow_lbl = self.make_slow_exit(pc, prior_cycles);

        if self.fastmem_active() {
            let skip_align = known_ea.is_some_and(|ea| (ea & 3) == 0)
                || (!indexed && ra != 0 && self.gpr.is_aligned4(ra) && (simm & 3) == 0);
            if !skip_align {
                // PowerPC FP loads require 4-byte alignment (otherwise Alignment exception).
                self.a.test32_ri(Reg::Rax, 3);
                self.a.jcc(Cc::Ne, slow_lbl);
            }

            let fault_stub_lbl = self.a.label();
            let resume_lbl = self.a.label();
            let skip_high = known_ea.is_some_and(|ea| ea >= 0x8000_0000)
                || (!indexed && ra != 0 && self.gpr.is_high_base(ra));
            if !skip_high {
                self.a.test32_rr(Reg::Rax, Reg::Rax);
                self.a.jcc(Cc::Ns, fault_stub_lbl);
            }
            let fault_offset = self.a.len();
            if double {
                if self.cfg.has_movbe {
                    self.a.movbe64_rm_sib_disp(Reg::Rdx, Reg::R13, Reg::Rax, 0);
                } else {
                    self.a.mov64_rm_sib(Reg::Rdx, Reg::R13, Reg::Rax);
                }
            } else if self.cfg.has_movbe {
                self.a.movbe32_rm_sib_disp(Reg::Rdx, Reg::R13, Reg::Rax, 0);
            } else {
                self.a.mov32_rm_sib(Reg::Rdx, Reg::R13, Reg::Rax);
            }
            self.a.pad_to_min_bytes(fault_offset, 5);
            self.a.bind(resume_lbl);
            self.pending_fastmem_sites.push(PendingFastmemSite {
                fault_offset,
                stub_label: fault_stub_lbl,
                is_store: false,
            });
            self.fp_load_fault_stubs.push(FpLoadFaultStub {
                stub_label: fault_stub_lbl,
                resume_label: resume_lbl,
                slow_label: slow_lbl,
                size,
                use_movbe: self.cfg.has_movbe,
                check_align: false,
                check_mem1: true,
                base_disp: None,
            });

            if !self.cfg.has_movbe {
                if double {
                    self.a.bswap64(Reg::Rdx);
                } else {
                    self.a.bswap32(Reg::Rdx);
                }
            }
        } else {
            let l1_load_lbl = self.a.label();
            let resume_lbl = self.a.label();
            self.emit_soft_mem1_check(size, false, l1_load_lbl);
            self.a.test32_ri(Reg::Rcx, 3);
            self.a.jcc(Cc::Ne, slow_lbl);
            if double {
                if self.cfg.has_movbe {
                    self.a.movbe64_rm_sib_disp(Reg::Rdx, Reg::R13, Reg::Rcx, 0);
                    self.a.bind(resume_lbl);
                } else {
                    self.a.mov64_rm_sib(Reg::Rdx, Reg::R13, Reg::Rcx);
                    self.a.bind(resume_lbl);
                    self.a.bswap64(Reg::Rdx);
                }
            } else if self.cfg.has_movbe {
                self.a.movbe32_rm_sib_disp(Reg::Rdx, Reg::R13, Reg::Rcx, 0);
                self.a.bind(resume_lbl);
            } else {
                self.a.mov32_rm_sib(Reg::Rdx, Reg::R13, Reg::Rcx);
                self.a.bind(resume_lbl);
                self.a.bswap32(Reg::Rdx);
            }
            self.fp_load_fault_stubs.push(FpLoadFaultStub {
                stub_label: l1_load_lbl,
                resume_label: resume_lbl,
                slow_label: slow_lbl,
                size,
                use_movbe: self.cfg.has_movbe,
                check_align: true,
                check_mem1: false,
                base_disp: None,
            });
        }

        if double {
            // `lfd` updates `ps0` only and preserves `ps1`!
            // `Rdx` holds loaded 64-bit bits; move to `Xmm0` first so `FprCache` can use `Rcx` as `fpr_ptr`!
            self.a.movq_xr(Xmm::Xmm0, Reg::Rdx);
            let xmm_fd = self.fpr.lock_read_write(&mut self.a, fd, &fpr_nu, Reg::Rcx);
            self.a.movsd_rr(xmm_fd, Xmm::Xmm0);
            self.fpr.set_is_single(fd, false);
        } else {
            // Fall back on Inf/NaN (`exp == 0xFF`) so sNaN payloads stay bit-exact!
            self.a.mov32_rr(Reg::Rcx, Reg::Rdx);
            self.a.and32_ri(Reg::Rcx, 0x7F80_0000);
            self.a.cmp32_ri(Reg::Rcx, 0x7F80_0000);
            self.a.jcc(Cc::E, slow_lbl);

            let xmm_fd = self.fpr.lock_write_both(&mut self.a, fd, &fpr_nu, Reg::Rcx);
            self.a.movd_xr(xmm_fd, Reg::Rdx);
            self.a.cvtss2sd(xmm_fd, xmm_fd);
            self.a.unpcklpd(xmm_fd, xmm_fd);
            self.fpr.set_is_single(fd, true);
        }

        if update {
            let r_ra = self.gpr.lock_write(&mut self.a, ra, &gpr_nu);
            self.a.mov32_rr(r_ra, Reg::Rax);
            if self.fastmem_active() && known_ea.is_some_and(|ea| ea >= 0x8000_0000) {
                self.gpr.mark_high_base(ra);
            }
            self.gpr.mark_aligned4(ra);
        } else if !indexed && ra != 0 {
            if self.fastmem_active() && known_ea.is_some_and(|ea| ea >= 0x8000_0000) {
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

        if self.fastmem_active() {
            // Fast single-instruction `[r13 + r_a + simm]` FP store when `ra != 0` is already
            // proven high-base + 4-byte aligned and `(simm & 3) == 0` (zero `lea`, zero checks!).
            let use_base_disp = !indexed
                && !update
                && ra != 0
                && self.gpr.is_high_base(ra)
                && self.gpr.is_aligned4(ra)
                && (simm & 3) == 0
                && self.gpr.get_imm(ra).is_none();
            let (base_disp, idx_reg, disp, known_ea) = if use_base_disp {
                let r_a = self.gpr.lock_read(&mut self.a, ra, &gpr_nu);
                (Some((r_a, simm)), r_a, simm, None)
            } else {
                let known_ea = self.emit_ea_into_eax(inst, indexed, update, None);
                (None, Reg::Rax, 0, known_ea)
            };

            let xmm_fs = self.fpr.lock_read(&mut self.a, fs, &fpr_nu, Reg::Rcx);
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
            let smc_exit_lbl = self.make_smc_exit(pc, prior_cycles);
            let snap = self.capture_snapshot();
            let fault_stub_lbl = self.a.label();

            if base_disp.is_none() {
                let skip_align = known_ea.is_some_and(|ea| (ea & 3) == 0)
                    || (!indexed && ra != 0 && self.gpr.is_aligned4(ra) && (simm & 3) == 0);
                if !skip_align {
                    self.a.test32_ri(Reg::Rax, 3);
                    self.a.jcc(Cc::Ne, slow_lbl);
                }
            }

            // Convert/extract payload into `rdx` BEFORE faultable store.
            if !double && !raw_word {
                if self.fpr.is_single(fs) {
                    // Already a valid f32-widened-to-f64 (normal, subnormal, or +/-0.0):
                    // `cvtsd2ss` + `movd` is 2 instructions, 0 branches, 100% bit-exact!
                    self.a.cvtsd2ss(Xmm::Xmm0, xmm_fs);
                    self.a.movd_rx(Reg::Rdx, Xmm::Xmm0);
                } else {
                    self.a.movq_rx(Reg::Rdx, xmm_fs);
                    self.a.mov64_rr(Reg::Rcx, Reg::Rdx);
                    self.a.add64_rr(Reg::Rcx, Reg::Rcx);
                    let conv_ok = self.a.label();
                    self.a.jcc(Cc::E, conv_ok);
                    self.a.shr64_ri(Reg::Rcx, 53);
                    self.a.cmp32_ri(Reg::Rcx, 896);
                    self.a.jcc(Cc::Be, slow_lbl);
                    self.a.bind(conv_ok);

                    self.a.mov64_rr(Reg::Rcx, Reg::Rdx);
                    self.a.shr64_ri(Reg::Rcx, 32);
                    self.a.and32_ri(Reg::Rcx, 0xC000_0000);
                    self.a.shr64_ri(Reg::Rdx, 29);
                    self.a.and32_ri(Reg::Rdx, 0x3FFF_FFFF);
                    self.a.or32_rr(Reg::Rdx, Reg::Rcx);
                }
                if !self.cfg.has_movbe {
                    self.a.bswap32(Reg::Rdx);
                }
            } else if double {
                self.a.movq_rx(Reg::Rdx, xmm_fs);
                if !self.cfg.has_movbe {
                    self.a.bswap64(Reg::Rdx);
                }
            } else {
                self.a.movd_rx(Reg::Rdx, xmm_fs);
                if !self.cfg.has_movbe {
                    self.a.bswap32(Reg::Rdx);
                }
            }

            if base_disp.is_none() {
                let skip_high = known_ea.is_some_and(|ea| ea >= 0x8000_0000)
                    || (!indexed && ra != 0 && self.gpr.is_high_base(ra));
                if !skip_high {
                    self.a.test32_rr(Reg::Rax, Reg::Rax);
                    self.a.jcc(Cc::Ns, fault_stub_lbl);
                }
            }

            let fault_offset = self.a.len();
            if double {
                if self.cfg.has_movbe {
                    self.a.movbe64_mr_sib_disp(Reg::R13, idx_reg, disp, Reg::Rdx);
                } else {
                    self.a.mov64_mr_sib_disp(Reg::R13, idx_reg, disp, Reg::Rdx);
                }
            } else if self.cfg.has_movbe {
                self.a.movbe32_mr_sib_disp(Reg::R13, idx_reg, disp, Reg::Rdx);
            } else {
                self.a.mov32_mr_sib_disp(Reg::R13, idx_reg, disp, Reg::Rdx);
            }
            self.a.pad_to_min_bytes(fault_offset, 5);
            self.pending_fastmem_sites.push(PendingFastmemSite {
                fault_offset,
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
                base_disp,
                preconverted: PreconvertedPayload::Rdx { size, use_movbe: self.cfg.has_movbe },
                kind: stub_kind,
                snap,
            });

            if update {
                let r_ra = self.gpr.lock_write(&mut self.a, ra, &gpr_nu);
                self.a.mov32_rr(r_ra, Reg::Rax);
                if known_ea.is_some_and(|ea| ea >= 0x8000_0000) {
                    self.gpr.mark_high_base(ra);
                }
                self.gpr.mark_aligned4(ra);
            } else if !indexed && ra != 0 {
                if known_ea.is_some_and(|ea| ea >= 0x8000_0000) {
                    self.gpr.mark_high_base(ra);
                }
                if (simm & 3) == 0 {
                    self.gpr.mark_aligned4(ra);
                }
            }
            return LowerOutcome::Continue;
        }

        let _known_ea = self.emit_ea_into_eax(inst, indexed, update, None);
        let xmm_fs = self.fpr.lock_read(&mut self.a, fs, &fpr_nu, Reg::Rcx);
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

        // Software-fastmem path.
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
        self.emit_soft_mem1_check(size, update, addr_fail_lbl);

        self.a.test32_ri(Reg::Rcx, 3);
        self.a.jcc(Cc::Ne, slow_lbl);
        if size == 8 {
            self.a.mov32_rr(Reg::Rdx, Reg::Rcx);
            self.a.and32_ri(Reg::Rdx, 0xFFF);
            self.a.cmp32_ri(Reg::Rdx, 4088);
            self.a.jcc(Cc::A, slow_lbl);
        }

        if !double && !raw_word {
            self.a.movq_rx(Reg::Rax, xmm_fs);
            self.a.mov64_rr(Reg::Rdx, Reg::Rax);
            self.a.add64_rr(Reg::Rdx, Reg::Rdx);
            let conv_ok = self.a.label();
            self.a.jcc(Cc::E, conv_ok);
            self.a.shr64_ri(Reg::Rdx, 53);
            self.a.cmp32_ri(Reg::Rdx, 896);
            self.a.jcc(Cc::Be, slow_lbl);
            self.a.bind(conv_ok);

            self.emit_smc_guard(pc, prior_cycles, 4);
            self.a.movq_rx(Reg::Rax, xmm_fs);
            self.a.mov64_rr(Reg::Rdx, Reg::Rax);
            self.a.shr64_ri(Reg::Rdx, 32);
            self.a.and32_ri(Reg::Rdx, 0xC000_0000);
            self.a.shr64_ri(Reg::Rax, 29);
            self.a.and32_ri(Reg::Rax, 0x3FFF_FFFF);
            self.a.or32_rr(Reg::Rax, Reg::Rdx);
            self.a.bswap32(Reg::Rax);
            self.a.mov32_mr_sib(Reg::R13, Reg::Rcx, Reg::Rax);
        } else {
            self.emit_smc_guard(pc, prior_cycles, size);
            if double {
                self.a.movq_rx(Reg::Rax, xmm_fs);
                self.a.bswap64(Reg::Rax);
                self.a.mov64_mr_sib(Reg::R13, Reg::Rcx, Reg::Rax);
            } else {
                self.a.movd_rx(Reg::Rax, xmm_fs);
                self.a.bswap32(Reg::Rax);
                self.a.mov32_mr_sib(Reg::R13, Reg::Rcx, Reg::Rax);
            }
        }
        if update {
            self.a.mov32_rm(Reg::Rax, Reg::Rbp, offset_of!(JitContext, smc_phys) as i32);
        }
        self.a.bind(resume_lbl);
        if update {
            let r_ra = self.gpr.lock_write(&mut self.a, ra, &gpr_nu);
            self.a.mov32_rr(r_ra, Reg::Rax);
        }
        LowerOutcome::Continue
    }

    /// Lowers `psq_l`, `psq_lu`, `psq_lx`, and `psq_lux` across ALL valid GQR types
    /// (`0` = f32 with single-instruction hardware fastmem, `4..=7` = u8/u16/i8/i16).
    pub(crate) fn lower_psq_load(
        &mut self,
        pc: u32,
        prior_cycles: u32,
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
        let use_base_disp = known_type0
            && self.fastmem_active()
            && !indexed
            && !update
            && ra != 0
            && self.gpr.is_high_base(ra)
            && self.gpr.get_imm(ra).is_none();
        let (idx_reg, disp, known_ea) = if use_base_disp {
            let r_a = self.gpr.lock_read(&mut self.a, ra, &gpr_nu);
            (r_a, simm_override.unwrap_or(0), None)
        } else {
            let known_ea = self.emit_ea_into_eax(inst, indexed, update, simm_override);
            (Reg::Rax, 0, known_ea)
        };
        let slow_lbl = self.make_slow_exit(pc, prior_cycles);
        let done_lbl = self.a.label();

        if !known_type0 {
            // Test GQR[gqr_idx] ld_type = (gqr >> 16) & 7; dispatch quantized types 4..=7 out-of-line!
            self.a.mov64_rm(Reg::Rcx, Reg::Rbp, offset_of!(JitContext, spr_ptr) as i32);
            self.a.mov32_rm(Reg::Rdx, Reg::Rcx, ((spr::GQR0 + gqr_idx) * 4) as i32);
            let type_int = self.a.label();
            self.a.test32_ri(Reg::Rdx, 0x0007_0000);
            self.a.jcc(Cc::Ne, type_int);
            self.psq_int_load_stubs.push(PsqIntLoadStub {
                stub_label: type_int,
                done_label: done_lbl,
                slow_label: slow_lbl,
                gqr_idx,
                scalar,
                update,
            });
        }

        // --- Type 0: IEEE-754 float32 (ignores scale; uses hardware fastmem when active!) ---
        if self.fastmem_active() {
            let fault_stub_lbl = self.a.label();
            let resume_lbl = self.a.label();
            if !use_base_disp {
                let skip_high = known_ea.is_some_and(|ea| ea >= 0x8000_0000)
                    || (!indexed && ra != 0 && self.gpr.is_high_base(ra));
                if !skip_high {
                    self.a.test32_rr(Reg::Rax, Reg::Rax);
                    self.a.jcc(Cc::Ns, fault_stub_lbl);
                }
            }
            let fault_offset = self.a.len();
            if scalar {
                if self.cfg.has_movbe {
                    self.a.movbe32_rm_sib_disp(Reg::Rdx, Reg::R13, idx_reg, disp);
                } else {
                    self.a.mov32_rm_sib_disp(Reg::Rdx, Reg::R13, idx_reg, disp);
                }
            } else if self.cfg.has_movbe {
                self.a.movbe64_rm_sib_disp(Reg::Rdx, Reg::R13, idx_reg, disp);
            } else {
                self.a.mov64_rm_sib_disp(Reg::Rdx, Reg::R13, idx_reg, disp);
            }
            self.a.pad_to_min_bytes(fault_offset, 5);
            self.a.bind(resume_lbl);
            self.pending_fastmem_sites.push(PendingFastmemSite {
                fault_offset,
                stub_label: fault_stub_lbl,
                is_store: false,
            });
            self.fp_load_fault_stubs.push(FpLoadFaultStub {
                stub_label: fault_stub_lbl,
                resume_label: resume_lbl,
                slow_label: slow_lbl,
                size: if scalar { 4 } else { 8 },
                use_movbe: self.cfg.has_movbe,
                check_align: false,
                check_mem1: true,
                base_disp: if use_base_disp { Some((idx_reg, disp)) } else { None },
            });

            if scalar {
                if !self.cfg.has_movbe {
                    self.a.bswap32(Reg::Rdx);
                }
                self.a.mov32_rr(Reg::Rcx, Reg::Rdx);
                self.a.and32_ri(Reg::Rcx, 0x7F80_0000);
                self.a.cmp32_ri(Reg::Rcx, 0x7F80_0000);
                self.a.jcc(Cc::E, slow_lbl);

                self.a.movd_xr(Xmm::Xmm0, Reg::Rdx);
                self.a.cvtss2sd(Xmm::Xmm0, Xmm::Xmm0);
                self.a.mov64_ri(Reg::Rcx, 1.0_f64.to_bits());
                self.a.movq_xr(Xmm::Xmm1, Reg::Rcx);
                self.a.unpcklpd(Xmm::Xmm0, Xmm::Xmm1);
            } else {
                // `rdx` has 8 big-endian bytes: after bswap64, hi32 = ps0 f32, lo32 = ps1 f32!
                if !self.cfg.has_movbe {
                    self.a.bswap64(Reg::Rdx);
                }
                // `ror64 32` places ps0 f32 in lo32 and ps1 f32 in hi32 so a single
                // `movq + cvtps2pd` widens BOTH lanes to `{ps0, ps1}` f64 in 2 instructions!
                self.a.ror64_ri(Reg::Rdx, 32);
                self.a.movq_xr(Xmm::Xmm0, Reg::Rdx);
                // SWAR Inf/NaN check across both f32 lanes in one branch:
                // `((lane & 0x7F80_0000) + 0x0080_0000) & 0x8000_0000 != 0` iff `exp == 0xFF`.
                self.a.mov64_ri(Reg::Rcx, 0x7F80_0000_7F80_0000);
                self.a.and64_rr(Reg::Rdx, Reg::Rcx);
                self.a.mov64_ri(Reg::Rcx, 0x0080_0000_0080_0000);
                self.a.add64_rr(Reg::Rdx, Reg::Rcx);
                self.a.mov64_ri(Reg::Rcx, 0x8000_0000_8000_0000);
                self.a.test64_rr(Reg::Rdx, Reg::Rcx);
                self.a.jcc(Cc::Ne, slow_lbl);
                self.a.cvtps2pd(Xmm::Xmm0, Xmm::Xmm0);
            }
        } else {
            let size = if scalar { 4 } else { 8 };
            let l1_load_lbl = self.a.label();
            let resume_lbl = self.a.label();
            self.emit_soft_mem1_check(size, false, l1_load_lbl);
            if scalar {
                self.a.mov32_rm_sib(Reg::Rdx, Reg::R13, Reg::Rcx);
                self.a.bind(resume_lbl);
                self.a.bswap32(Reg::Rdx);
                self.a.mov32_rr(Reg::Rcx, Reg::Rdx);
                self.a.and32_ri(Reg::Rcx, 0x7F80_0000);
                self.a.cmp32_ri(Reg::Rcx, 0x7F80_0000);
                self.a.jcc(Cc::E, slow_lbl);
                self.a.movd_xr(Xmm::Xmm0, Reg::Rdx);
                self.a.cvtss2sd(Xmm::Xmm0, Xmm::Xmm0);
                self.a.mov64_ri(Reg::Rcx, 1.0_f64.to_bits());
                self.a.movq_xr(Xmm::Xmm1, Reg::Rcx);
                self.a.unpcklpd(Xmm::Xmm0, Xmm::Xmm1);
            } else {
                self.a.mov64_rm_sib(Reg::Rdx, Reg::R13, Reg::Rcx);
                self.a.bind(resume_lbl);
                self.a.bswap64(Reg::Rdx);
                self.a.mov32_rr(Reg::Rcx, Reg::Rdx);
                self.a.and32_ri(Reg::Rcx, 0x7F80_0000);
                self.a.cmp32_ri(Reg::Rcx, 0x7F80_0000);
                self.a.jcc(Cc::E, slow_lbl);
                self.a.movd_xr(Xmm::Xmm1, Reg::Rdx);
                self.a.shr64_ri(Reg::Rdx, 32);
                self.a.mov32_rr(Reg::Rcx, Reg::Rdx);
                self.a.and32_ri(Reg::Rcx, 0x7F80_0000);
                self.a.cmp32_ri(Reg::Rcx, 0x7F80_0000);
                self.a.jcc(Cc::E, slow_lbl);
                self.a.movd_xr(Xmm::Xmm0, Reg::Rdx);
                self.a.cvtss2sd(Xmm::Xmm0, Xmm::Xmm0);
                self.a.cvtss2sd(Xmm::Xmm1, Xmm::Xmm1);
                self.a.unpcklpd(Xmm::Xmm0, Xmm::Xmm1);
            }
            self.fp_load_fault_stubs.push(FpLoadFaultStub {
                stub_label: l1_load_lbl,
                resume_label: resume_lbl,
                slow_label: slow_lbl,
                size,
                use_movbe: false,
                check_align: false,
                check_mem1: false,
                base_disp: None,
            });
        }

        self.a.bind(done_lbl);
        let xmm_fd = self.fpr.lock_write_both(&mut self.a, fd, &fpr_nu, Reg::Rcx);
        self.a.movapd_rr(xmm_fd, Xmm::Xmm0);
        self.fpr.set_is_single(fd, true);
        if update {
            let r_ra = self.gpr.lock_write(&mut self.a, ra, &gpr_nu);
            self.a.mov32_rr(r_ra, Reg::Rax);
            if self.fastmem_active() && known_ea.is_some_and(|ea| ea >= 0x8000_0000) {
                self.gpr.mark_high_base(ra);
            }
        } else if !indexed
            && ra != 0
            && self.fastmem_active()
            && known_ea.is_some_and(|ea| ea >= 0x8000_0000)
        {
            self.gpr.mark_high_base(ra);
        }
        LowerOutcome::Continue
    }

    /// Lowers `psq_st`, `psq_stu`, `psq_stx`, and `psq_stux` across ALL valid GQR types
    /// (`0` = f32 FTZ with hardware fastmem + inline WGP staging, `4..=7` = quantized int).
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
        let use_base_disp = known_type0
            && self.fastmem_active()
            && !indexed
            && !update
            && ra != 0
            && self.gpr.is_high_base(ra)
            && self.gpr.get_imm(ra).is_none();
        let (base_disp, idx_reg, disp, known_ea) = if use_base_disp {
            let simm = simm_override.unwrap_or(0);
            let r_a = self.gpr.lock_read(&mut self.a, ra, &gpr_nu);
            (Some((r_a, simm)), r_a, simm, None)
        } else {
            let known_ea = self.emit_ea_into_eax(inst, indexed, update, simm_override);
            (None, Reg::Rax, 0, known_ea)
        };
        let xmm_fs = self.fpr.lock_read(&mut self.a, fs, &fpr_nu, Reg::Rcx);
        let fs_src = self.capture_fpr_src(fs);
        let stub_kind = StoreStubKind::PsqF32 { src: fs_src, scalar };

        let slow_lbl = self.make_slow_exit(pc, prior_cycles);
        let resume_lbl = self.a.label();

        if !known_type0 {
            // Test `st_type = GQR[gqr_idx] & 7`; dispatch quantized types 4..=7 out-of-line!
            let smc_int_lbl = self.make_smc_exit(pc, prior_cycles);
            let snap_int = self.capture_snapshot();
            self.a.mov64_rm(Reg::Rcx, Reg::Rbp, offset_of!(JitContext, spr_ptr) as i32);
            self.a.mov32_rm(Reg::Rdx, Reg::Rcx, ((spr::GQR0 + gqr_idx) * 4) as i32);
            let type_int = self.a.label();
            self.a.test32_ri(Reg::Rdx, 7);
            self.a.jcc(Cc::Ne, type_int);
            self.psq_int_store_stubs.push(PsqIntStoreStub {
                stub_label: type_int,
                resume_label: resume_lbl,
                slow_label: slow_lbl,
                smc_exit_label: smc_int_lbl,
                pc,
                prior_cycles,
                cost,
                ra,
                gqr_idx,
                scalar,
                update,
                xmm_fs,
                snap: snap_int,
            });
        }

        // --- Type 0: float32 FTZ ---
        if self.fastmem_active() {
            let smc_exit_lbl = self.make_smc_exit(pc, prior_cycles);
            let snap = self.capture_snapshot();
            let fault_stub_lbl = self.a.label();

            if self.fpr.is_single(fs) {
                if self.fpr.is_no_subnormal_f32(fs) {
                    // Already single-precision AND guaranteed subnormal-free (`NI == 1` arith):
                    // single `cvtpd2ps` + extract + store (4 instructions total, 0 FTZ!).
                    if self.cfg.has_fma {
                        self.a.vcvtpd2ps(Xmm::Xmm0, xmm_fs);
                    } else {
                        self.a.cvtpd2ps(Xmm::Xmm0, xmm_fs);
                    }
                } else if self.cfg.has_fma {
                    // Branchless VEX-128 FTZ + `vcvtpd2ps` off embedded `[rbp + fp_consts]`.
                    self.a.vandpd_xm(Xmm::Xmm0, xmm_fs, Reg::Rbp, FP_ABS_MASK);
                    self.a.vcmppd_xm(Xmm::Xmm0, Xmm::Xmm0, Reg::Rbp, FP_MIN_NORM_F32, 5);
                    self.a.vorpd_xm(Xmm::Xmm0, Xmm::Xmm0, Reg::Rbp, FP_SIGN_MASK);
                    self.a.vandpd(Xmm::Xmm0, Xmm::Xmm0, xmm_fs);
                    self.a.vcvtpd2ps(Xmm::Xmm0, Xmm::Xmm0);
                } else {
                    // Branchless SSE2 FTZ + `cvtpd2ps` off embedded `[rbp + fp_consts]`.
                    self.a.movapd_rr(Xmm::Xmm0, xmm_fs);
                    self.a.andpd_xm(Xmm::Xmm0, Reg::Rbp, FP_ABS_MASK);
                    self.a.cmppd_xm(Xmm::Xmm0, Reg::Rbp, FP_MIN_NORM_F32, 5);
                    self.a.orpd_xm(Xmm::Xmm0, Reg::Rbp, FP_SIGN_MASK);
                    self.a.andpd(Xmm::Xmm0, xmm_fs);
                    self.a.cvtpd2ps(Xmm::Xmm0, Xmm::Xmm0);
                }
                if scalar {
                    self.a.movd_rx(Reg::Rcx, Xmm::Xmm0);
                    if !self.cfg.has_movbe {
                        self.a.bswap32(Reg::Rcx);
                    }
                } else {
                    self.a.movq_rx(Reg::Rcx, Xmm::Xmm0);
                    if self.cfg.has_movbe {
                        self.a.ror64_ri(Reg::Rcx, 32);
                    } else {
                        self.a.bswap64(Reg::Rcx);
                        self.a.ror64_ri(Reg::Rcx, 32);
                    }
                }
            } else {
                // Save raw EA in `Xmm3` when `Rax` holds EA (unnecessary for Path A `base_disp`!).
                if base_disp.is_none() {
                    self.a.movd_xr(Xmm::Xmm3, Reg::Rax);
                }

                // Convert ps0 -> big-endian u32 in `rcx` (or `rax` for scalar).
                self.a.movq_rx(Reg::Rax, xmm_fs);
                emit_ftz_conv_be(&mut self.a);
                if scalar {
                    self.a.mov32_rr(Reg::Rcx, Reg::Rax);
                } else {
                    // ps0 big-endian u32 sits in low 32 bits of the little-endian 64-bit store!
                    self.a.mov32_rr(Reg::Rcx, Reg::Rax); // zero-extends into rcx[31:0]
                    self.a.movhlps(Xmm::Xmm0, xmm_fs);
                    self.a.movq_rx(Reg::Rax, Xmm::Xmm0);
                    emit_ftz_conv_be(&mut self.a);
                    self.a.shl64_ri(Reg::Rax, 32);
                    self.a.or64_rr(Reg::Rcx, Reg::Rax);
                }

                if base_disp.is_none() {
                    self.a.movd_rx(Reg::Rax, Xmm::Xmm3);
                }
            }

            if base_disp.is_none() {
                let skip_high = known_ea.is_some_and(|ea| ea >= 0x8000_0000)
                    || (!indexed && ra != 0 && self.gpr.is_high_base(ra));
                if !skip_high {
                    self.a.test32_rr(Reg::Rax, Reg::Rax);
                    self.a.jcc(Cc::Ns, fault_stub_lbl);
                }
            }

            // Single atomic faultable fastmem store (`4` or `8` bytes)!
            let fault_offset = self.a.len();
            if self.fpr.is_single(fs) && self.cfg.has_movbe {
                if scalar {
                    self.a.movbe32_mr_sib_disp(Reg::R13, idx_reg, disp, Reg::Rcx);
                } else {
                    self.a.movbe64_mr_sib_disp(Reg::R13, idx_reg, disp, Reg::Rcx);
                }
            } else if scalar {
                self.a.mov32_mr_sib_disp(Reg::R13, idx_reg, disp, Reg::Rcx);
            } else {
                self.a.mov64_mr_sib_disp(Reg::R13, idx_reg, disp, Reg::Rcx);
            }
            self.a.pad_to_min_bytes(fault_offset, 5);
            self.pending_fastmem_sites.push(PendingFastmemSite {
                fault_offset,
                stub_label: fault_stub_lbl,
                is_store: true,
            });

            let can_be_mmio_or_wgp = !matches!(ra, 1 | 2 | 13) && (indexed || ra != 0);
            let psq_size = if scalar { 4 } else { 8 };
            let psq_use_movbe = self.fpr.is_single(fs) && self.cfg.has_movbe;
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
                base_disp,
                preconverted: PreconvertedPayload::Rcx { size: psq_size, use_movbe: psq_use_movbe },
                kind: stub_kind,
                snap,
            });
        } else {
            let size_f32 = if scalar { 4 } else { 8 };
            let snap = self.capture_snapshot();
            let wgp_f32_lbl = self.a.label();
            self.wgp_stubs.push(WgpStoreStub {
                wgp_label: wgp_f32_lbl,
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
            self.emit_soft_mem1_check(size_f32, update, wgp_f32_lbl);
            self.a.mov32_rr(Reg::Rdx, Reg::Rcx);
            self.a.and32_ri(Reg::Rdx, 0xFFF);
            self.a.cmp32_ri(Reg::Rdx, (4096 - size_f32) as i32);
            self.a.jcc(Cc::A, slow_lbl);
            self.emit_smc_guard(pc, prior_cycles, size_f32);

            self.a.movq_rx(Reg::Rax, xmm_fs);
            emit_ftz_conv_be(&mut self.a);
            self.a.mov32_mr_sib(Reg::R13, Reg::Rcx, Reg::Rax);
            if !scalar {
                self.a.movhlps(Xmm::Xmm0, xmm_fs);
                self.a.movq_rx(Reg::Rax, Xmm::Xmm0);
                emit_ftz_conv_be(&mut self.a);
                self.a.mov32_mr_sib_disp(Reg::R13, Reg::Rcx, 4, Reg::Rax);
            }
            if update {
                self.a.mov32_rm(Reg::Rax, Reg::Rbp, offset_of!(JitContext, smc_phys) as i32);
            }
        }

        self.a.bind(resume_lbl);
        if update {
            let r_ra = self.gpr.lock_write(&mut self.a, ra, &gpr_nu);
            self.a.mov32_rr(r_ra, Reg::Rax);
            if self.fastmem_active() && known_ea.is_some_and(|ea| ea >= 0x8000_0000) {
                self.gpr.mark_high_base(ra);
            }
        } else if !indexed
            && ra != 0
            && self.fastmem_active()
            && known_ea.is_some_and(|ea| ea >= 0x8000_0000)
        {
            self.gpr.mark_high_base(ra);
        }
        LowerOutcome::Continue
    }

    /// Computes exact Gekko hardware `approximate_reciprocal` (`fres` / `ps_res`) on
    /// `rax` -> `rax`. Uses ONLY `Rax`, `Rcx`, `Rdx`, `Xmm2`!
    fn emit_approx_recip_normal(&mut self, slow_lbl: Label) {
        self.a.mov64_rr(Reg::Rcx, Reg::Rax);
        self.a.shr64_ri(Reg::Rcx, 52);
        self.a.and32_ri(Reg::Rcx, 0x7FF);
        self.a.mov32_rr(Reg::Rdx, Reg::Rcx);
        self.a.add32_ri(Reg::Rdx, -895);
        self.a.cmp32_ri(Reg::Rdx, 253);
        self.a.jcc(Cc::A, slow_lbl);

        // sign | ((0x7FD - exp) << 52) -> Xmm2 (64-bit temp!)
        self.a.mov64_ri(Reg::Rdx, 0x8000_0000_0000_0000);
        self.a.and64_rr(Reg::Rdx, Reg::Rax);
        self.a.movq_xr(Xmm::Xmm2, Reg::Rdx);
        self.a.mov32_ri(Reg::Rdx, 0x7FD);
        self.a.sub32_rr(Reg::Rdx, Reg::Rcx);
        self.a.shl64_ri(Reg::Rdx, 52);
        self.a.movq_rx(Reg::Rcx, Xmm::Xmm2);
        self.a.or64_rr(Reg::Rdx, Reg::Rcx);
        self.a.movq_xr(Xmm::Xmm2, Reg::Rdx);

        // idx = (mantissa >> 37) & 0x7FFF; table_idx = idx >> 10; sub = idx & 0x3FF.
        self.a.shr64_ri(Reg::Rax, 37);
        self.a.and32_ri(Reg::Rax, 0x7FFF);
        self.a.mov32_rr(Reg::Rcx, Reg::Rax);
        self.a.shr32_ri(Reg::Rcx, 10);
        self.a.and32_ri(Reg::Rax, 0x3FF);
        self.a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, fres_table_ptr) as i32);
        self.a.mov32_rm_sib_scale8_disp(Reg::Rdx, Reg::Rdx, Reg::Rcx, 4); // dec
        self.a.imul32_rr(Reg::Rax, Reg::Rdx);
        self.a.add32_ri(Reg::Rax, 1);
        self.a.sar32_ri(Reg::Rax, 1);
        self.a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, fres_table_ptr) as i32);
        self.a.mov32_rm_sib_scale8_disp(Reg::Rdx, Reg::Rdx, Reg::Rcx, 0); // base
        self.a.sub32_rr(Reg::Rdx, Reg::Rax);
        self.a.shl64_ri(Reg::Rdx, 29);
        self.a.movq_rx(Reg::Rax, Xmm::Xmm2);
        self.a.or64_rr(Reg::Rax, Reg::Rdx);
    }

    /// Computes exact Gekko hardware `approximate_reciprocal_sqrt` (`frsqrte` / `ps_rsqrte`)
    /// on positive normal `rax` -> `rax`. Uses ONLY `Rax`, `Rcx`, `Rdx`, `Xmm2`!
    fn emit_approx_rsqrt_normal(&mut self, slow_lbl: Label) {
        self.a.mov64_rr(Reg::Rcx, Reg::Rax);
        self.a.shr64_ri(Reg::Rcx, 52);
        self.a.test32_ri(Reg::Rcx, 0x800);
        self.a.jcc(Cc::Ne, slow_lbl);
        self.a.mov32_rr(Reg::Rdx, Reg::Rcx);
        self.a.add32_ri(Reg::Rdx, -1);
        self.a.cmp32_ri(Reg::Rdx, 0x7FD);
        self.a.jcc(Cc::A, slow_lbl);

        // res_exp = (3068 - exp) >> 1; Xmm2 = res_exp << 52.
        self.a.mov32_ri(Reg::Rdx, 3068);
        self.a.sub32_rr(Reg::Rdx, Reg::Rcx);
        self.a.shr32_ri(Reg::Rdx, 1);
        self.a.shl64_ri(Reg::Rdx, 52);
        self.a.movq_xr(Xmm::Xmm2, Reg::Rdx);

        // idx = (rax >> 37) & 0xFFFF; table_idx = idx >> 11; sub = idx & 0x7FF.
        self.a.shr64_ri(Reg::Rax, 37);
        self.a.and32_ri(Reg::Rax, 0xFFFF);
        self.a.mov32_rr(Reg::Rcx, Reg::Rax);
        self.a.shr32_ri(Reg::Rcx, 11);
        self.a.and32_ri(Reg::Rax, 0x7FF);
        self.a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, frsqrte_table_ptr) as i32);
        self.a.mov32_rm_sib_scale8_disp(Reg::Rdx, Reg::Rdx, Reg::Rcx, 4); // dec
        self.a.imul32_rr(Reg::Rax, Reg::Rdx);
        self.a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, frsqrte_table_ptr) as i32);
        self.a.mov32_rm_sib_scale8_disp(Reg::Rdx, Reg::Rdx, Reg::Rcx, 0); // base
        self.a.add32_rr(Reg::Rax, Reg::Rdx);
        self.a.shl64_ri(Reg::Rax, 26);
        self.a.movq_rx(Reg::Rdx, Xmm::Xmm2);
        self.a.or64_rr(Reg::Rax, Reg::Rdx);
    }

    pub(crate) fn lower_table4(
        &mut self,
        pc: u32,
        inst: u32,
        prior_cycles: u32,
        cost: u32,
    ) -> LowerOutcome {
        if !self.cfg.ps_enabled {
            return LowerOutcome::Fallback;
        }
        match decode::subop6(inst) {
            6 => return self.lower_psq_load(pc, prior_cycles, inst, true, false),
            38 => return self.lower_psq_load(pc, prior_cycles, inst, true, true),
            7 => return self.lower_psq_store(pc, prior_cycles, cost, inst, true, false),
            39 => return self.lower_psq_store(pc, prior_cycles, cost, inst, true, true),
            _ => {}
        }
        if decode::rc(inst) {
            return LowerOutcome::Fallback;
        }
        let fpr_stride = core::mem::size_of::<Fpr>();
        let packed_layout =
            fpr_stride == 16 && offset_of!(Fpr, ps0) == 0 && offset_of!(Fpr, ps1) == 8;
        if !packed_layout {
            return LowerOutcome::Fallback;
        }

        let fd = decode::rd(inst);
        let fa = decode::ra(inst);
        let fb = decode::rb(inst);
        let fc = decode::fc(inst);
        let fpr_nu = *self.fpr_next_use();

        match decode::subop5(inst) {
            10 | 11 if self.fp_arith_fast_now() => {
                // ps_sum0 (10): [a.ps0 + b.ps1, c.ps1], FPRF from ps0
                // ps_sum1 (11): [c.ps0, a.ps0 + b.ps1], FPRF from ps1
                let is_sum1 = decode::subop5(inst) == 11;
                let xa = self.fpr.lock_read(&mut self.a, fa, &fpr_nu, Reg::Rdx);
                let xb = self.fpr.lock_read(&mut self.a, fb, &fpr_nu, Reg::Rdx);
                let xc = self.fpr.lock_read(&mut self.a, fc, &fpr_nu, Reg::Rdx);
                let slow_lbl = self.make_slow_exit(pc, prior_cycles);

                self.a.movsd_rr(Xmm::Xmm0, xa);
                self.a.movhlps(Xmm::Xmm1, xb);
                self.a.addsd(Xmm::Xmm0, Xmm::Xmm1); // sum in Xmm0
                if is_sum1 {
                    self.a.movsd_rr(Xmm::Xmm1, xc);
                } else {
                    self.a.movhlps(Xmm::Xmm1, xc);
                }

                for xmm in [Xmm::Xmm0, Xmm::Xmm1] {
                    self.a.movq_rx(Reg::Rcx, xmm);
                    self.a.add64_rr(Reg::Rcx, Reg::Rcx);
                    let ok = self.a.label();
                    self.a.jcc(Cc::E, ok);
                    self.a.shr64_ri(Reg::Rcx, 53);
                    self.a.add32_ri(Reg::Rcx, -897);
                    self.a.cmp32_ri(Reg::Rcx, 252);
                    self.a.jcc(Cc::A, slow_lbl);
                    self.a.bind(ok);
                }

                self.a.cvtsd2ss(Xmm::Xmm0, Xmm::Xmm0);
                self.a.cvtss2sd(Xmm::Xmm0, Xmm::Xmm0);
                self.a.cvtsd2ss(Xmm::Xmm1, Xmm::Xmm1);
                self.a.cvtss2sd(Xmm::Xmm1, Xmm::Xmm1);
                let xd = self.fpr.lock_write_both(&mut self.a, fd, &fpr_nu, Reg::Rdx);
                if is_sum1 {
                    self.a.movapd_rr(xd, Xmm::Xmm1);
                    self.a.unpcklpd(xd, Xmm::Xmm0);
                } else {
                    self.a.movapd_rr(xd, Xmm::Xmm0);
                    self.a.unpcklpd(xd, Xmm::Xmm1);
                }
                self.fpr.set_is_single(fd, true);
                if !self.can_defer_fprf() {
                    self.a.movq_rx(Reg::Rax, Xmm::Xmm0);
                }
                self.finish_fprf(fd, is_sum1);
                return LowerOutcome::Continue;
            }
            18 if self.fp_arith_fast_now() => {
                // ps_div
                let xa = self.fpr.lock_read(&mut self.a, fa, &fpr_nu, Reg::Rdx);
                let xb = self.fpr.lock_read(&mut self.a, fb, &fpr_nu, Reg::Rdx);
                let slow_lbl = self.make_slow_exit(pc, prior_cycles);

                // Reject zero or Inf/NaN in either divisor lane.
                self.a.movq_rx(Reg::Rcx, xb);
                self.a.add64_rr(Reg::Rcx, Reg::Rcx);
                self.a.jcc(Cc::E, slow_lbl);
                self.a.shr64_ri(Reg::Rcx, 53);
                self.a.cmp32_ri(Reg::Rcx, 0x7FF);
                self.a.jcc(Cc::E, slow_lbl);
                self.a.movhlps(Xmm::Xmm2, xb);
                self.a.movq_rx(Reg::Rcx, Xmm::Xmm2);
                self.a.add64_rr(Reg::Rcx, Reg::Rcx);
                self.a.jcc(Cc::E, slow_lbl);
                self.a.shr64_ri(Reg::Rcx, 53);
                self.a.cmp32_ri(Reg::Rcx, 0x7FF);
                self.a.jcc(Cc::E, slow_lbl);

                self.a.movapd_rr(Xmm::Xmm0, xa);
                self.a.divpd(Xmm::Xmm0, xb);

                self.emit_guard_ps_both_lanes(slow_lbl, None, None);
                let xd = self.fpr.lock_write_both(&mut self.a, fd, &fpr_nu, Reg::Rdx);
                self.a.movapd_rr(xd, Xmm::Xmm2);
                self.fpr.set_is_single(fd, true);
                if self.cfg.fp_ni {
                    self.fpr.set_no_subnormal_f32(fd, true);
                }
                if !self.can_defer_fprf() {
                    self.a.movq_rx(Reg::Rax, xd);
                }
                self.finish_fprf(fd, false);
                return LowerOutcome::Continue;
            }
            24 | 26 if self.fp_arith_fast_now() => {
                // ps_res (24) / ps_rsqrte (26)
                let is_rsqrte = decode::subop5(inst) == 26;
                let xb = self.fpr.lock_read(&mut self.a, fb, &fpr_nu, Reg::Rdx);
                let slow_lbl = self.make_slow_exit(pc, prior_cycles);

                // Lane 1 first into `Xmm1`, then lane 0 into `Xmm0` (atomic fallback!).
                self.a.movhlps(Xmm::Xmm0, xb);
                self.a.movq_rx(Reg::Rax, Xmm::Xmm0);
                if is_rsqrte {
                    self.emit_approx_rsqrt_normal(slow_lbl);
                    self.a.mov64_rr(Reg::Rcx, Reg::Rax);
                    self.a.shr64_ri(Reg::Rcx, 52);
                    self.a.add32_ri(Reg::Rcx, -897);
                    self.a.cmp32_ri(Reg::Rcx, 252);
                    self.a.jcc(Cc::A, slow_lbl);
                    self.a.movq_xr(Xmm::Xmm1, Reg::Rax);
                    self.a.cvtsd2ss(Xmm::Xmm1, Xmm::Xmm1);
                    self.a.cvtss2sd(Xmm::Xmm1, Xmm::Xmm1);
                } else {
                    self.emit_approx_recip_normal(slow_lbl);
                    self.a.movq_xr(Xmm::Xmm1, Reg::Rax);
                }

                self.a.movq_rx(Reg::Rax, xb);
                if is_rsqrte {
                    self.emit_approx_rsqrt_normal(slow_lbl);
                    self.a.mov64_rr(Reg::Rcx, Reg::Rax);
                    self.a.shr64_ri(Reg::Rcx, 52);
                    self.a.add32_ri(Reg::Rcx, -897);
                    self.a.cmp32_ri(Reg::Rcx, 252);
                    self.a.jcc(Cc::A, slow_lbl);
                    self.a.movq_xr(Xmm::Xmm0, Reg::Rax);
                    self.a.cvtsd2ss(Xmm::Xmm0, Xmm::Xmm0);
                    self.a.cvtss2sd(Xmm::Xmm0, Xmm::Xmm0);
                    if !self.can_defer_fprf() {
                        self.a.movq_rx(Reg::Rax, Xmm::Xmm0);
                    }
                } else {
                    self.emit_approx_recip_normal(slow_lbl);
                    self.a.movq_xr(Xmm::Xmm0, Reg::Rax);
                }

                let xd = self.fpr.lock_write_both(&mut self.a, fd, &fpr_nu, Reg::Rdx);
                self.a.movapd_rr(xd, Xmm::Xmm0);
                self.a.unpcklpd(xd, Xmm::Xmm1);
                self.fpr.set_is_single(fd, true);
                self.finish_fprf(fd, false);
                return LowerOutcome::Continue;
            }
            20 | 21 | 25 | 12 | 13 if self.fp_arith_fast_now() => {
                let op5 = decode::subop5(inst);
                let xa = self.fpr.lock_read(&mut self.a, fa, &fpr_nu, Reg::Rdx);
                let x_rhs = if matches!(op5, 20 | 21) {
                    self.fpr.lock_read(&mut self.a, fb, &fpr_nu, Reg::Rdx)
                } else {
                    self.fpr.lock_read(&mut self.a, fc, &fpr_nu, Reg::Rdx)
                };
                let slow_lbl = self.make_slow_exit(pc, prior_cycles);

                if self.cfg.has_fma {
                    match op5 {
                        21 => self.a.vaddpd(Xmm::Xmm0, xa, x_rhs),
                        20 => self.a.vsubpd(Xmm::Xmm0, xa, x_rhs),
                        25 => {
                            if self.fpr.is_single(fc) {
                                self.a.vmulpd(Xmm::Xmm0, xa, x_rhs);
                            } else {
                                self.a.movapd_rr(Xmm::Xmm1, x_rhs);
                                self.emit_force_25bit_xmm(Xmm::Xmm1, true, slow_lbl);
                                self.a.vmulpd(Xmm::Xmm0, xa, Xmm::Xmm1);
                            }
                        }
                        12 | 13 => {
                            if op5 == 12 {
                                self.a.vunpcklpd(Xmm::Xmm1, x_rhs, x_rhs);
                            } else {
                                self.a.vunpckhpd(Xmm::Xmm1, x_rhs, x_rhs);
                            }
                            if !self.fpr.is_single(fc) {
                                self.emit_force_25bit_xmm(Xmm::Xmm1, false, slow_lbl);
                            }
                            self.a.vmulpd(Xmm::Xmm0, xa, Xmm::Xmm1);
                        }
                        _ => unreachable!(),
                    }
                } else {
                    self.a.movapd_rr(Xmm::Xmm0, xa);
                    match op5 {
                        21 => self.a.addpd(Xmm::Xmm0, x_rhs),
                        20 => self.a.subpd(Xmm::Xmm0, x_rhs),
                        25 | 12 | 13 => {
                            self.a.movapd_rr(Xmm::Xmm1, x_rhs);
                            if op5 == 12 {
                                self.a.unpcklpd(Xmm::Xmm1, Xmm::Xmm1);
                            } else if op5 == 13 {
                                self.a.unpckhpd(Xmm::Xmm1, Xmm::Xmm1);
                            }
                            if !self.fpr.is_single(fc) {
                                self.emit_force_25bit_xmm(Xmm::Xmm1, op5 == 25, slow_lbl);
                            }
                            self.a.mulpd(Xmm::Xmm0, Xmm::Xmm1);
                        }
                        _ => unreachable!(),
                    }
                }

                let xd = if self.cfg.fp_ni {
                    self.emit_guard_ps_both_lanes_pre(slow_lbl, None);
                    let xd = self.fpr.lock_write_both(&mut self.a, fd, &fpr_nu, Reg::Rdx);
                    self.emit_guard_ps_finish_ni(xd, false);
                    xd
                } else {
                    self.emit_guard_ps_both_lanes(slow_lbl, None, None);
                    let xd = self.fpr.lock_write_both(&mut self.a, fd, &fpr_nu, Reg::Rdx);
                    self.a.movapd_rr(xd, Xmm::Xmm2);
                    xd
                };
                self.fpr.set_is_single(fd, true);
                if self.cfg.fp_ni {
                    self.fpr.set_no_subnormal_f32(fd, true);
                }
                if !self.can_defer_fprf() {
                    self.a.movq_rx(Reg::Rax, xd);
                }
                self.finish_fprf(fd, false);
                return LowerOutcome::Continue;
            }
            14 | 15 | 28..=31 if self.fp_arith_fast_now() && self.cfg.has_fma => {
                let op5 = decode::subop5(inst);
                let xa = self.fpr.lock_read(&mut self.a, fa, &fpr_nu, Reg::Rdx);
                let xb = self.fpr.lock_read(&mut self.a, fb, &fpr_nu, Reg::Rdx);
                let xc = self.fpr.lock_read(&mut self.a, fc, &fpr_nu, Reg::Rdx);
                let slow_lbl = self.make_slow_exit(pc, prior_cycles);

                self.a.movapd_rr(Xmm::Xmm0, xa);
                let x_mul = match op5 {
                    14 => {
                        self.a.vunpcklpd(Xmm::Xmm1, xc, xc);
                        if !self.fpr.is_single(fc) {
                            self.emit_force_25bit_xmm(Xmm::Xmm1, false, slow_lbl);
                        }
                        Xmm::Xmm1
                    }
                    15 => {
                        self.a.vunpckhpd(Xmm::Xmm1, xc, xc);
                        if !self.fpr.is_single(fc) {
                            self.emit_force_25bit_xmm(Xmm::Xmm1, false, slow_lbl);
                        }
                        Xmm::Xmm1
                    }
                    _ => {
                        if self.fpr.is_single(fc) {
                            xc
                        } else {
                            self.a.movapd_rr(Xmm::Xmm1, xc);
                            self.emit_force_25bit_xmm(Xmm::Xmm1, true, slow_lbl);
                            Xmm::Xmm1
                        }
                    }
                };

                let is_sub = matches!(op5, 28 | 30);
                if is_sub {
                    self.a.vfmsub213pd(Xmm::Xmm0, x_mul, xb);
                } else {
                    self.a.vfmadd213pd(Xmm::Xmm0, x_mul, xb);
                }

                let negate = matches!(op5, 30 | 31);
                let xd = if self.cfg.fp_ni {
                    self.emit_guard_ps_both_lanes_pre(slow_lbl, Some((xa, xb, x_mul, is_sub)));
                    let xd = self.fpr.lock_write_both(&mut self.a, fd, &fpr_nu, Reg::Rdx);
                    self.emit_guard_ps_finish_ni(xd, negate);
                    xd
                } else {
                    self.emit_guard_ps_both_lanes(
                        slow_lbl,
                        Some((xa, xb, x_mul, is_sub)),
                        Some(negate),
                    );
                    let xd = self.fpr.lock_write_both(&mut self.a, fd, &fpr_nu, Reg::Rdx);
                    self.a.movapd_rr(xd, Xmm::Xmm2);
                    xd
                };
                self.fpr.set_is_single(fd, true);
                if self.cfg.fp_ni {
                    self.fpr.set_no_subnormal_f32(fd, true);
                }
                if !self.can_defer_fprf() {
                    self.a.movq_rx(Reg::Rax, xd);
                }
                self.finish_fprf(fd, false);
                return LowerOutcome::Continue;
            }
            23 => {
                // ps_sel: branchless lane select `(a[i] >= 0.0) ? c[i] : b[i]` (NaN -> b[i]).
                self.before_non_fprf_write(fd);
                let xa = self.fpr.lock_read(&mut self.a, fa, &fpr_nu, Reg::Rdx);
                let xb = self.fpr.lock_read(&mut self.a, fb, &fpr_nu, Reg::Rdx);
                let xc = self.fpr.lock_read(&mut self.a, fc, &fpr_nu, Reg::Rdx);

                self.a.pxor_self(Xmm::Xmm0);
                self.a.cmppd_rr(Xmm::Xmm0, xa, 2); // LE: 0.0 <= a (true iff a >= -0.0, false on NaN)
                if self.cfg.has_fma {
                    self.a.vandpd(Xmm::Xmm1, xc, Xmm::Xmm0);
                    self.a.vandnpd(Xmm::Xmm0, Xmm::Xmm0, xb);
                    let xd = self.fpr.lock_write_both(&mut self.a, fd, &fpr_nu, Reg::Rdx);
                    self.a.vorpd(xd, Xmm::Xmm0, Xmm::Xmm1);
                } else {
                    self.a.movapd_rr(Xmm::Xmm1, xc);
                    self.a.andpd(Xmm::Xmm1, Xmm::Xmm0);
                    self.a.andnpd(Xmm::Xmm0, xb);
                    self.a.orpd(Xmm::Xmm0, Xmm::Xmm1);
                    let xd = self.fpr.lock_write_both(&mut self.a, fd, &fpr_nu, Reg::Rdx);
                    self.a.movapd_rr(xd, Xmm::Xmm0);
                }
                let both_single = self.fpr.is_single(fb) && self.fpr.is_single(fc);
                let both_no_sub =
                    self.fpr.is_no_subnormal_f32(fb) && self.fpr.is_no_subnormal_f32(fc);
                self.fpr.set_is_single(fd, both_single);
                self.fpr.set_no_subnormal_f32(fd, both_no_sub);
                return LowerOutcome::Continue;
            }
            _ => {}
        }

        // 10-bit X-form Paired Singles
        match decode::subop10(inst) {
            0 | 32 | 64 | 96 => {
                // ps_cmpu0 (0), ps_cmpo0 (32), ps_cmpu1 (64), ps_cmpo1 (96)
                let hi_lane = matches!(decode::subop10(inst), 64 | 96);
                let xa = self.fpr.lock_read(&mut self.a, fa, &fpr_nu, Reg::Rdx);
                let xb = self.fpr.lock_read(&mut self.a, fb, &fpr_nu, Reg::Rdx);
                let slow_lbl = self.make_slow_exit(pc, prior_cycles);

                if hi_lane {
                    self.a.movhlps(Xmm::Xmm0, xa);
                    self.a.movhlps(Xmm::Xmm1, xb);
                    self.a.ucomisd(Xmm::Xmm0, Xmm::Xmm1);
                } else {
                    self.a.ucomisd(xa, xb);
                }
                self.a.jcc(Cc::P, slow_lbl);
                self.emit_fp_compare_result(decode::crfd(inst));
                LowerOutcome::Continue
            }
            72 => {
                // ps_mr
                self.before_non_fprf_write(fd);
                if fd != fb {
                    let xb = self.fpr.lock_read(&mut self.a, fb, &fpr_nu, Reg::Rdx);
                    let xd = self.fpr.lock_write_both(&mut self.a, fd, &fpr_nu, Reg::Rdx);
                    self.a.movapd_rr(xd, xb);
                    let s = self.fpr.is_single(fb);
                    let ns = self.fpr.is_no_subnormal_f32(fb);
                    self.fpr.set_is_single(fd, s);
                    self.fpr.set_no_subnormal_f32(fd, ns);
                }
                LowerOutcome::Continue
            }
            40 | 136 | 264 => {
                // ps_neg, ps_nabs, ps_abs (single-instruction VEX/SSE2 op off `[rbp + fp_consts]`)
                self.before_non_fprf_write(fd);
                let sub = decode::subop10(inst);
                let xb = self.fpr.lock_read(&mut self.a, fb, &fpr_nu, Reg::Rdx);
                let xd = self.fpr.lock_write_both(&mut self.a, fd, &fpr_nu, Reg::Rdx);
                if self.cfg.has_fma {
                    match sub {
                        40 => self.a.vxorpd_xm(xd, xb, Reg::Rbp, FP_SIGN_MASK),
                        136 => self.a.vorpd_xm(xd, xb, Reg::Rbp, FP_SIGN_MASK),
                        _ => self.a.vandpd_xm(xd, xb, Reg::Rbp, FP_ABS_MASK),
                    }
                } else {
                    if xd != xb {
                        self.a.movapd_rr(xd, xb);
                    }
                    match sub {
                        40 => self.a.xorpd_xm(xd, Reg::Rbp, FP_SIGN_MASK),
                        136 => self.a.orpd_xm(xd, Reg::Rbp, FP_SIGN_MASK),
                        _ => self.a.andpd_xm(xd, Reg::Rbp, FP_ABS_MASK),
                    }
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
                let xa = self.fpr.lock_read(&mut self.a, fa, &fpr_nu, Reg::Rdx);
                let xb = self.fpr.lock_read(&mut self.a, fb, &fpr_nu, Reg::Rdx);
                let imm = match sub {
                    528 => 0b00,
                    560 => 0b10,
                    592 => 0b01,
                    _ => 0b11,
                };
                if self.cfg.has_fma {
                    let xd = self.fpr.lock_write_both(&mut self.a, fd, &fpr_nu, Reg::Rdx);
                    self.a.vshufpd(xd, xa, xb, imm);
                } else if fd == fb && fd != fa {
                    self.a.movapd_rr(Xmm::Xmm0, xa);
                    self.a.shufpd(Xmm::Xmm0, xb, imm);
                    let xd = self.fpr.lock_write_both(&mut self.a, fd, &fpr_nu, Reg::Rdx);
                    self.a.movapd_rr(xd, Xmm::Xmm0);
                } else {
                    let xd = self.fpr.lock_write_both(&mut self.a, fd, &fpr_nu, Reg::Rdx);
                    if xd != xa {
                        self.a.movapd_rr(xd, xa);
                    }
                    self.a.shufpd(xd, xb, imm);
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

    /// Applies exact Gekko `force_25bit` mantissa rounding in-place to `reg`
    /// (`Xmm1`) using vectorized SSE2/AVX (`(x & 0xFFFF_FFFF_F800_0000) + (x & 0x0800_0000)`),
    /// falling back to `slow_lbl` only on `f64` subnormals (`0 < |x| < 2^-1022`).
    /// Clobbers `Rax`, `Xmm2`, `Xmm3`; preserves `Xmm0` and all cached FPRs!
    fn emit_force_25bit_xmm(&mut self, reg: Xmm, both_lanes: bool, slow_lbl: Label) {
        if self.cfg.has_fma {
            self.a.vandpd_xm(Xmm::Xmm3, reg, Reg::Rbp, FP_ABS_MASK);
            self.a.vcmppd_xm(Xmm::Xmm3, Xmm::Xmm3, Reg::Rbp, FP_MIN_NORM_F64, 1);
            self.a.pxor_self(Xmm::Xmm2);
            self.a.cmppd_rr(Xmm::Xmm2, reg, 4); // != 0.0
            self.a.vandpd(Xmm::Xmm3, Xmm::Xmm3, Xmm::Xmm2);
            self.a.movmskpd(Reg::Rax, Xmm::Xmm3);
            self.a.test32_ri(Reg::Rax, if both_lanes { 3 } else { 1 });
            self.a.jcc(Cc::Ne, slow_lbl);

            self.a.vandpd_xm(Xmm::Xmm2, reg, Reg::Rbp, FP_MASK_25BIT_ROUND);
            self.a.vandpd_xm(reg, reg, Reg::Rbp, FP_MASK_25BIT_KEEP);
            self.a.paddq(reg, Xmm::Xmm2);
        } else {
            self.a.movapd_rr(Xmm::Xmm3, reg);
            self.a.andpd_xm(Xmm::Xmm3, Reg::Rbp, FP_ABS_MASK);
            self.a.cmppd_xm(Xmm::Xmm3, Reg::Rbp, FP_MIN_NORM_F64, 1);
            self.a.pxor_self(Xmm::Xmm2);
            self.a.cmppd_rr(Xmm::Xmm2, reg, 4); // != 0.0
            self.a.andpd(Xmm::Xmm3, Xmm::Xmm2);
            self.a.movmskpd(Reg::Rax, Xmm::Xmm3);
            self.a.test32_ri(Reg::Rax, if both_lanes { 3 } else { 1 });
            self.a.jcc(Cc::Ne, slow_lbl);

            self.a.movapd_rr(Xmm::Xmm2, reg);
            self.a.andpd_xm(Xmm::Xmm2, Reg::Rbp, FP_MASK_25BIT_ROUND);
            self.a.andpd_xm(reg, Reg::Rbp, FP_MASK_25BIT_KEEP);
            self.a.paddq(reg, Xmm::Xmm2);
        }
    }

    /// Pre-rounding checks for both `f64` lanes in `Xmm0`: computes `|Xmm0|` into `Xmm2`,
    /// verifies `|Xmm0| < max_norm_f32` (non-NaN/Inf/overflow), and dispatches exact
    /// 29-bit FMA halfway ties to an out-of-line 2Sum stub.
    fn emit_guard_ps_both_lanes_pre(
        &mut self,
        slow_lbl: Label,
        fma_tie: Option<(Xmm, Xmm, Xmm, bool)>,
    ) {
        if self.cfg.has_fma {
            self.a.vandpd_xm(Xmm::Xmm2, Xmm::Xmm0, Reg::Rbp, FP_ABS_MASK);
            self.a.vcmppd_xm(Xmm::Xmm3, Xmm::Xmm2, Reg::Rbp, FP_MAX_NORM_F32, 1);
        } else {
            self.a.movapd_rr(Xmm::Xmm2, Xmm::Xmm0);
            self.a.andpd_xm(Xmm::Xmm2, Reg::Rbp, FP_ABS_MASK);
            self.a.movapd_rr(Xmm::Xmm3, Xmm::Xmm2);
            self.a.cmppd_xm(Xmm::Xmm3, Reg::Rbp, FP_MAX_NORM_F32, 1);
        }
        self.a.movmskpd(Reg::Rax, Xmm::Xmm3);
        self.a.cmp32_ri(Reg::Rax, 3);
        self.a.jcc(Cc::Ne, slow_lbl);

        if let Some((xa, xb, x_mul, is_sub)) = fma_tie {
            // Exact 29-bit halfway ties dispatch to an out-of-line 2Sum fixup stub (zero interp!).
            self.a.vandpd_xm(Xmm::Xmm3, Xmm::Xmm0, Reg::Rbp, FP_MASK_29BIT);
            self.a.vpcmpeqd_xm(Xmm::Xmm3, Xmm::Xmm3, Reg::Rbp, FP_HALF_29BIT);
            self.a.movmskps(Reg::Rcx, Xmm::Xmm3);
            self.a.test32_ri(Reg::Rcx, 0b0101);
            let tie_stub = self.a.label();
            let tie_resume = self.a.label();
            self.a.jcc(Cc::Ne, tie_stub);
            self.a.bind(tie_resume);
            self.fma_tie_stubs.push(FmaTieStub {
                stub_label: tie_stub,
                resume_label: tie_resume,
                xa,
                xb,
                x_mul,
                is_sub,
                is_packed: true,
                reload_abs_in_xmm2: self.cfg.fp_ni,
            });
        }
    }

    /// Finishes `FPSCR.NI == 1` rounding + branchless FTZ (plus optional sign-bit negation)
    /// directly into destination `xd` after all fallback branches have passed (0 extra `movapd`!).
    fn emit_guard_ps_finish_ni(&mut self, xd: Xmm, negate: bool) {
        if self.cfg.has_fma {
            self.a.vcvtpd2ps(xd, Xmm::Xmm0);
            self.a.vcvtps2pd(xd, xd);
            self.a.vcmppd_xm(Xmm::Xmm2, Xmm::Xmm2, Reg::Rbp, FP_MIN_NORM_F32, 5);
            self.a.vorpd_xm(Xmm::Xmm2, Xmm::Xmm2, Reg::Rbp, FP_SIGN_MASK);
            self.a.vandpd(xd, xd, Xmm::Xmm2);
            if negate {
                self.a.vxorpd_xm(xd, xd, Reg::Rbp, FP_SIGN_MASK);
            }
        } else {
            self.a.cvtpd2ps(xd, Xmm::Xmm0);
            self.a.cvtps2pd(xd, xd);
            self.a.cmppd_xm(Xmm::Xmm2, Reg::Rbp, FP_MIN_NORM_F32, 5);
            self.a.orpd_xm(Xmm::Xmm2, Reg::Rbp, FP_SIGN_MASK);
            self.a.andpd(xd, Xmm::Xmm2);
            if negate {
                self.a.xorpd_xm(xd, Reg::Rbp, FP_SIGN_MASK);
            }
        }
    }

    fn emit_guard_ps_both_lanes(
        &mut self,
        slow_lbl: Label,
        fma_tie: Option<(Xmm, Xmm, Xmm, bool)>,
        negate: Option<bool>,
    ) {
        self.emit_guard_ps_both_lanes_pre(slow_lbl, fma_tie);
        if self.cfg.fp_ni {
            self.emit_guard_ps_finish_ni(Xmm::Xmm3, negate.unwrap_or(false));
            self.a.movapd_rr(Xmm::Xmm2, Xmm::Xmm3);
        } else {
            if self.cfg.has_fma {
                self.a.vcvtpd2ps(Xmm::Xmm2, Xmm::Xmm0);
                self.a.vcvtps2pd(Xmm::Xmm2, Xmm::Xmm2);
            } else {
                self.a.cvtpd2ps(Xmm::Xmm2, Xmm::Xmm0);
                self.a.cvtps2pd(Xmm::Xmm2, Xmm::Xmm2);
            }
            // FPSCR.NI == 0: `cvtpd2ps` + `cvtps2pd` is already bit-exact on both lanes,
            // including subnormals; fall back only if `ps0` is subnormal so `FPRF` sets PD/ND.
            self.a.movq_rx(Reg::Rcx, Xmm::Xmm2);
            self.a.add64_rr(Reg::Rcx, Reg::Rcx);
            let ps0_ok = self.a.label();
            self.a.jcc(Cc::E, ps0_ok);
            self.a.shr64_ri(Reg::Rcx, 53);
            self.a.cmp32_ri(Reg::Rcx, 897);
            self.a.jcc(Cc::B, slow_lbl);
            self.a.bind(ps0_ok);
            if negate.unwrap_or(false) {
                if self.cfg.has_fma {
                    self.a.vxorpd_xm(Xmm::Xmm2, Xmm::Xmm2, Reg::Rbp, FP_SIGN_MASK);
                } else {
                    self.a.xorpd_xm(Xmm::Xmm2, Reg::Rbp, FP_SIGN_MASK);
                }
            }
        }
    }

    /// Writes `FPSCR.FPRF` and `cr_fields[crfd]` from ordered `ucomisd` flags.
    fn emit_fp_compare_result(&mut self, crfd: u32) {
        self.deferred_fprf = None;
        self.a.mov32_ri(Reg::Rdx, 4); // FG
        self.a.mov32_ri(Reg::Rcx, 8); // FL
        self.a.cmov32(Cc::B, Reg::Rdx, Reg::Rcx);
        self.a.mov32_ri(Reg::Rcx, 2); // FE
        self.a.cmov32(Cc::E, Reg::Rdx, Reg::Rcx);

        if !self.is_cr_dead(crfd) {
            self.a.mov8_mr(
                Reg::Rbp,
                offset_of!(JitContext, cr_fields) as i32 + (crfd as i32),
                Reg::Rdx,
            );
        }
        // Update FPSCR.FPCC (bits 15..12), preserving FPSCR.C (bit 16) per Gekko hardware!
        self.a.shl32_ri(Reg::Rdx, fpscr_bits::FPRF_SHIFT as u8);
        self.a.mov32_rm(Reg::Rax, Reg::Rbp, offset_of!(JitContext, fpscr) as i32);
        self.a.and32_ri(Reg::Rax, !fpscr_bits::FPCC_MASK);
        self.a.or32_rr(Reg::Rax, Reg::Rdx);
        self.a.mov32_mr(Reg::Rbp, offset_of!(JitContext, fpscr) as i32, Reg::Rax);
    }

    pub(crate) fn lower_table59(&mut self, pc: u32, inst: u32, prior_cycles: u32) -> LowerOutcome {
        if !self.fp_arith_fast_now() || decode::rc(inst) {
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
            let xb = self.fpr.lock_read(&mut self.a, fb, &fpr_nu, Reg::Rdx);
            let slow_lbl = self.make_slow_exit(pc, prior_cycles);
            self.a.movq_rx(Reg::Rax, xb);
            self.emit_approx_recip_normal(slow_lbl);
            let xd = self.fpr.lock_write_both(&mut self.a, fd, &fpr_nu, Reg::Rdx);
            self.a.movq_xr(xd, Reg::Rax);
            self.a.unpcklpd(xd, xd);
            self.fpr.set_is_single(fd, true);
            self.finish_fprf(fd, false);
            return LowerOutcome::Continue;
        }
        let is_fma = matches!(op5, 28..=31) && self.cfg.has_fma;
        if !matches!(op5, 18 | 20 | 21 | 25) && !is_fma {
            return LowerOutcome::Fallback;
        }

        let xa = self.fpr.lock_read(&mut self.a, fa, &fpr_nu, Reg::Rdx);
        let x_op2 = match op5 {
            18 | 20 | 21 => self.fpr.lock_read(&mut self.a, fb, &fpr_nu, Reg::Rdx),
            25 => self.fpr.lock_read(&mut self.a, fc, &fpr_nu, Reg::Rdx),
            _ => self.fpr.lock_read(&mut self.a, fc, &fpr_nu, Reg::Rdx),
        };
        let x_add = if is_fma {
            Some(self.fpr.lock_read(&mut self.a, fb, &fpr_nu, Reg::Rdx))
        } else {
            None
        };
        let slow_lbl = self.make_slow_exit(pc, prior_cycles);

        let mut fma_mul_reg = x_op2;
        if self.cfg.has_fma {
            match op5 {
                21 => self.a.vaddsd(Xmm::Xmm0, xa, x_op2),
                20 => self.a.vsubsd(Xmm::Xmm0, xa, x_op2),
                25 => {
                    if self.fpr.is_single(fc) {
                        self.a.vmulsd(Xmm::Xmm0, xa, x_op2);
                    } else {
                        self.a.movsd_rr(Xmm::Xmm1, x_op2);
                        self.emit_force_25bit_xmm(Xmm::Xmm1, false, slow_lbl);
                        self.a.vmulsd(Xmm::Xmm0, xa, Xmm::Xmm1);
                    }
                }
                18 => {
                    self.a.movq_rx(Reg::Rcx, x_op2);
                    self.a.add64_rr(Reg::Rcx, Reg::Rcx);
                    self.a.jcc(Cc::E, slow_lbl);
                    self.a.shr64_ri(Reg::Rcx, 53);
                    self.a.cmp32_ri(Reg::Rcx, 0x7FF);
                    self.a.jcc(Cc::E, slow_lbl);
                    self.a.movsd_rr(Xmm::Xmm0, xa);
                    self.a.divsd(Xmm::Xmm0, x_op2);
                }
                28..=31 => {
                    self.a.movsd_rr(Xmm::Xmm0, xa);
                    if !self.fpr.is_single(fc) {
                        self.a.movsd_rr(Xmm::Xmm1, x_op2);
                        self.emit_force_25bit_xmm(Xmm::Xmm1, false, slow_lbl);
                        fma_mul_reg = Xmm::Xmm1;
                    }
                    let xb = x_add.expect("fma addend");
                    if matches!(op5, 29 | 31) {
                        self.a.vfmadd213sd(Xmm::Xmm0, fma_mul_reg, xb);
                    } else {
                        self.a.vfmsub213sd(Xmm::Xmm0, fma_mul_reg, xb);
                    }
                }
                _ => unreachable!(),
            }
        } else {
            self.a.movsd_rr(Xmm::Xmm0, xa);
            match op5 {
                21 => self.a.addsd(Xmm::Xmm0, x_op2),
                20 => self.a.subsd(Xmm::Xmm0, x_op2),
                25 => {
                    if self.fpr.is_single(fc) {
                        self.a.mulsd(Xmm::Xmm0, x_op2);
                    } else {
                        self.a.movsd_rr(Xmm::Xmm1, x_op2);
                        self.emit_force_25bit_xmm(Xmm::Xmm1, false, slow_lbl);
                        self.a.mulsd(Xmm::Xmm0, Xmm::Xmm1);
                    }
                }
                18 => {
                    self.a.movq_rx(Reg::Rcx, x_op2);
                    self.a.add64_rr(Reg::Rcx, Reg::Rcx);
                    self.a.jcc(Cc::E, slow_lbl);
                    self.a.shr64_ri(Reg::Rcx, 53);
                    self.a.cmp32_ri(Reg::Rcx, 0x7FF);
                    self.a.jcc(Cc::E, slow_lbl);
                    self.a.divsd(Xmm::Xmm0, x_op2);
                }
                _ => unreachable!(),
            }
        }

        // Vectorized SSE2/VEX scalar single guard off embedded `[rbp + fp_consts]`.
        // Compute `|Xmm0|` once in `Xmm2` and check `max_norm_f32` in `Xmm3` so `Xmm1` stays intact
        // for `fma_mul_reg` inside the out-of-line 2Sum tie-breaker!
        if self.cfg.has_fma {
            self.a.vandpd_xm(Xmm::Xmm2, Xmm::Xmm0, Reg::Rbp, FP_ABS_MASK);
            self.a.vcmpsd_xm(Xmm::Xmm3, Xmm::Xmm2, Reg::Rbp, FP_MAX_NORM_F32, 1);
        } else {
            self.a.movsd_rr(Xmm::Xmm2, Xmm::Xmm0);
            self.a.andpd_xm(Xmm::Xmm2, Reg::Rbp, FP_ABS_MASK);
            self.a.movsd_rr(Xmm::Xmm3, Xmm::Xmm2);
            self.a.cmpsd_xm(Xmm::Xmm3, Reg::Rbp, FP_MAX_NORM_F32, 1);
        }
        self.a.movmskpd(Reg::Rax, Xmm::Xmm3);
        self.a.test32_ri(Reg::Rax, 1);
        self.a.jcc(Cc::E, slow_lbl);

        if is_fma {
            self.a.vandpd_xm(Xmm::Xmm3, Xmm::Xmm0, Reg::Rbp, FP_MASK_29BIT);
            self.a.vpcmpeqd_xm(Xmm::Xmm3, Xmm::Xmm3, Reg::Rbp, FP_HALF_29BIT);
            self.a.movmskps(Reg::Rcx, Xmm::Xmm3);
            self.a.test32_ri(Reg::Rcx, 1);
            let tie_stub = self.a.label();
            let tie_resume = self.a.label();
            self.a.jcc(Cc::Ne, tie_stub);
            self.a.bind(tie_resume);
            self.fma_tie_stubs.push(FmaTieStub {
                stub_label: tie_stub,
                resume_label: tie_resume,
                xa,
                xb: x_add.expect("fma addend"),
                x_mul: fma_mul_reg,
                is_sub: matches!(op5, 28 | 30),
                is_packed: false,
                reload_abs_in_xmm2: self.cfg.fp_ni,
            });
        }

        self.a.cvtsd2ss(Xmm::Xmm1, Xmm::Xmm0);
        self.a.cvtss2sd(Xmm::Xmm1, Xmm::Xmm1);

        if op5 == 29 {
            // `fmadds` sets FI/FR/XX/FX; under `NI == 1`, apply pre-rounding FTZ inline
            // (matching `gc_cpu::fpu::op_fmadds`), else fall back on subnormals for UX.
            if self.cfg.fp_ni {
                if self.cfg.has_fma {
                    self.a.vcmpsd_xm(Xmm::Xmm2, Xmm::Xmm2, Reg::Rbp, FP_MIN_NORM_F32, 5);
                    self.a.vorpd_xm(Xmm::Xmm2, Xmm::Xmm2, Reg::Rbp, FP_SIGN_MASK);
                    self.a.vandpd(Xmm::Xmm1, Xmm::Xmm1, Xmm::Xmm2);
                } else {
                    self.a.cmpsd_xm(Xmm::Xmm2, Reg::Rbp, FP_MIN_NORM_F32, 5);
                    self.a.orpd_xm(Xmm::Xmm2, Reg::Rbp, FP_SIGN_MASK);
                    self.a.andpd(Xmm::Xmm1, Xmm::Xmm2);
                }
            } else {
                self.a.movq_rx(Reg::Rcx, Xmm::Xmm1);
                self.a.add64_rr(Reg::Rcx, Reg::Rcx);
                let not_sub = self.a.label();
                self.a.jcc(Cc::E, not_sub);
                self.a.shr64_ri(Reg::Rcx, 53);
                self.a.cmp32_ri(Reg::Rcx, 897);
                self.a.jcc(Cc::B, slow_lbl);
                self.a.bind(not_sub);
            }

            self.a.mov32_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, fpscr) as i32);
            self.a.ucomisd(Xmm::Xmm0, Xmm::Xmm1);
            let exact_lbl = self.a.label();
            let done_fi = self.a.label();
            self.a.jcc(Cc::E, exact_lbl);
            self.a.test32_ri(Reg::Rdx, fpscr_bits::XE);
            self.a.jcc(Cc::Ne, slow_lbl);
            self.a.and32_ri(Reg::Rdx, !fpscr_bits::FR);
            self.a.or32_ri(Reg::Rdx, fpscr_bits::FI | fpscr_bits::XX | fpscr_bits::FX);
            self.a.jmp(done_fi);
            self.a.bind(exact_lbl);
            self.a.and32_ri(Reg::Rdx, !(fpscr_bits::FI | fpscr_bits::FR));
            self.a.bind(done_fi);
            self.a.mov32_mr(Reg::Rbp, offset_of!(JitContext, fpscr) as i32, Reg::Rdx);
        } else if self.cfg.fp_ni {
            // FPSCR.NI == 1: branchless FTZ reusing `Xmm2 = |Xmm0|`!
            if self.cfg.has_fma {
                self.a.vcmpsd_xm(Xmm::Xmm2, Xmm::Xmm2, Reg::Rbp, FP_MIN_NORM_F32, 5);
                self.a.vorpd_xm(Xmm::Xmm2, Xmm::Xmm2, Reg::Rbp, FP_SIGN_MASK);
                self.a.vandpd(Xmm::Xmm1, Xmm::Xmm1, Xmm::Xmm2);
            } else {
                self.a.cmpsd_xm(Xmm::Xmm2, Reg::Rbp, FP_MIN_NORM_F32, 5);
                self.a.orpd_xm(Xmm::Xmm2, Reg::Rbp, FP_SIGN_MASK);
                self.a.andpd(Xmm::Xmm1, Xmm::Xmm2);
            }
        } else {
            self.a.movq_rx(Reg::Rcx, Xmm::Xmm1);
            self.a.add64_rr(Reg::Rcx, Reg::Rcx);
            let ps0_ok = self.a.label();
            self.a.jcc(Cc::E, ps0_ok);
            self.a.shr64_ri(Reg::Rcx, 53);
            self.a.cmp32_ri(Reg::Rcx, 897);
            self.a.jcc(Cc::B, slow_lbl);
            self.a.bind(ps0_ok);
        }
        if matches!(op5, 30 | 31) {
            if self.cfg.has_fma {
                self.a.vxorpd_xm(Xmm::Xmm1, Xmm::Xmm1, Reg::Rbp, FP_SIGN_MASK);
            } else {
                self.a.xorpd_xm(Xmm::Xmm1, Reg::Rbp, FP_SIGN_MASK);
            }
        }
        let xd = self.fpr.lock_write_both(&mut self.a, fd, &fpr_nu, Reg::Rdx);
        if self.cfg.has_fma {
            self.a.vunpcklpd(xd, Xmm::Xmm1, Xmm::Xmm1);
        } else {
            self.a.movapd_rr(xd, Xmm::Xmm1);
            self.a.unpcklpd(xd, xd);
        }
        self.fpr.set_is_single(fd, true);
        if self.cfg.fp_ni {
            self.fpr.set_no_subnormal_f32(fd, true);
        }
        if op5 == 25 {
            self.a.mov32_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, fpscr) as i32);
            self.a.and32_ri(Reg::Rdx, !(fpscr_bits::FI | fpscr_bits::FR));
            self.a.mov32_mr(Reg::Rbp, offset_of!(JitContext, fpscr) as i32, Reg::Rdx);
        }
        if !self.can_defer_fprf() {
            self.a.movq_rx(Reg::Rax, xd);
        }
        self.finish_fprf(fd, false);
        LowerOutcome::Continue
    }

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
            18 | 20 | 21 | 25 if self.fp_arith_fast_now() => {
                let op5 = decode::subop5(inst);
                let xa = self.fpr.lock_read(&mut self.a, fa, &fpr_nu, Reg::Rdx);
                let x_rhs = if op5 == 25 {
                    self.fpr.lock_read(&mut self.a, fc, &fpr_nu, Reg::Rdx)
                } else {
                    self.fpr.lock_read(&mut self.a, fb, &fpr_nu, Reg::Rdx)
                };
                let slow_lbl = self.make_slow_exit(pc, prior_cycles);

                self.a.movsd_rr(Xmm::Xmm0, xa);
                match op5 {
                    21 => self.a.addsd(Xmm::Xmm0, x_rhs),
                    20 => self.a.subsd(Xmm::Xmm0, x_rhs),
                    25 => self.a.mulsd(Xmm::Xmm0, x_rhs),
                    18 => {
                        self.a.movq_rx(Reg::Rcx, x_rhs);
                        self.a.add64_rr(Reg::Rcx, Reg::Rcx);
                        self.a.jcc(Cc::E, slow_lbl);
                        self.a.shr64_ri(Reg::Rcx, 53);
                        self.a.cmp32_ri(Reg::Rcx, 0x7FF);
                        self.a.jcc(Cc::E, slow_lbl);
                        self.a.divsd(Xmm::Xmm0, x_rhs);
                    }
                    _ => unreachable!(),
                }
                self.a.movq_rx(Reg::Rax, Xmm::Xmm0);
                self.a.mov64_rr(Reg::Rcx, Reg::Rax);
                self.a.add64_rr(Reg::Rcx, Reg::Rcx);
                let ok = self.a.label();
                self.a.jcc(Cc::E, ok);
                self.a.shr64_ri(Reg::Rcx, 53);
                self.a.add32_ri(Reg::Rcx, -1);
                self.a.cmp32_ri(Reg::Rcx, 0x7FD);
                self.a.jcc(Cc::A, slow_lbl);
                self.a.bind(ok);

                // Scalar double preserves `ps1`!
                let xd = self.fpr.lock_read_write(&mut self.a, fd, &fpr_nu, Reg::Rdx);
                self.a.movsd_rr(xd, Xmm::Xmm0);
                self.fpr.set_is_single(fd, false);
                if op5 == 25 {
                    self.a.mov32_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, fpscr) as i32);
                    self.a.and32_ri(Reg::Rdx, !(fpscr_bits::FI | fpscr_bits::FR));
                    self.a.mov32_mr(Reg::Rbp, offset_of!(JitContext, fpscr) as i32, Reg::Rdx);
                }
                self.finish_fprf(fd, false);
                return LowerOutcome::Continue;
            }
            28..=31 if self.fp_arith_fast_now() && self.cfg.has_fma => {
                let op5 = decode::subop5(inst);
                let xa = self.fpr.lock_read(&mut self.a, fa, &fpr_nu, Reg::Rdx);
                let xb = self.fpr.lock_read(&mut self.a, fb, &fpr_nu, Reg::Rdx);
                let xc = self.fpr.lock_read(&mut self.a, fc, &fpr_nu, Reg::Rdx);
                let slow_lbl = self.make_slow_exit(pc, prior_cycles);

                self.a.movsd_rr(Xmm::Xmm0, xa);
                if matches!(op5, 28 | 30) {
                    self.a.vfmsub213sd(Xmm::Xmm0, xc, xb);
                } else {
                    self.a.vfmadd213sd(Xmm::Xmm0, xc, xb);
                }
                self.a.movq_rx(Reg::Rax, Xmm::Xmm0);
                self.a.mov64_rr(Reg::Rcx, Reg::Rax);
                self.a.add64_rr(Reg::Rcx, Reg::Rcx);
                let ok = self.a.label();
                self.a.jcc(Cc::E, ok);
                self.a.shr64_ri(Reg::Rcx, 53);
                self.a.add32_ri(Reg::Rcx, -1);
                self.a.cmp32_ri(Reg::Rcx, 0x7FD);
                self.a.jcc(Cc::A, slow_lbl);
                self.a.bind(ok);

                if matches!(op5, 30 | 31) {
                    if self.cfg.has_fma {
                        self.a.vxorpd_xm(Xmm::Xmm0, Xmm::Xmm0, Reg::Rbp, FP_SIGN_MASK);
                    } else {
                        self.a.xorpd_xm(Xmm::Xmm0, Reg::Rbp, FP_SIGN_MASK);
                    }
                    self.a.movq_rx(Reg::Rax, Xmm::Xmm0);
                }
                let xd = self.fpr.lock_read_write(&mut self.a, fd, &fpr_nu, Reg::Rdx);
                self.a.movsd_rr(xd, Xmm::Xmm0);
                self.fpr.set_is_single(fd, false);
                self.finish_fprf(fd, false);
                return LowerOutcome::Continue;
            }
            26 if self.fp_arith_fast_now() => {
                // frsqrte: inline positive normals + `+0.0`/`-0.0` (when `FPSCR.ZE == 0`) + `+Inf`.
                let xb = self.fpr.lock_read(&mut self.a, fb, &fpr_nu, Reg::Rdx);
                let slow_lbl = self.make_slow_exit(pc, prior_cycles);
                let special_lbl = self.a.label();
                let done_lbl = self.a.label();
                self.a.movq_rx(Reg::Rax, xb);
                self.emit_approx_rsqrt_normal(special_lbl);
                self.a.jmp(done_lbl);

                self.a.bind(special_lbl);
                // Reload original bits (`emit_approx_rsqrt_normal` preserves `rax` on branch).
                let check_inf_lbl = self.a.label();
                self.a.mov64_rr(Reg::Rcx, Reg::Rax);
                self.a.add64_rr(Reg::Rcx, Reg::Rcx); // clear sign bit
                self.a.jcc(Cc::Ne, check_inf_lbl);
                // `+0.0` -> `+Inf`, `-0.0` -> `-Inf` (sets `ZX | FX`, clears `FI | FR`).
                self.a.mov32_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, fpscr) as i32);
                self.a.test32_ri(Reg::Rdx, fpscr_bits::ZE);
                self.a.jcc(Cc::Ne, slow_lbl);
                self.a.and32_ri(Reg::Rdx, !(fpscr_bits::FI | fpscr_bits::FR));
                self.a.or32_ri(Reg::Rdx, fpscr_bits::ZX | fpscr_bits::FX);
                self.a.mov32_mr(Reg::Rbp, offset_of!(JitContext, fpscr) as i32, Reg::Rdx);
                self.a.mov64_ri(Reg::Rcx, 0x7FF0_0000_0000_0000);
                self.a.or64_rr(Reg::Rax, Reg::Rcx);
                self.a.jmp(done_lbl);

                self.a.bind(check_inf_lbl);
                self.a.mov64_ri(Reg::Rcx, 0x7FF0_0000_0000_0000);
                self.a.cmp64_rr(Reg::Rax, Reg::Rcx);
                self.a.jcc(Cc::Ne, slow_lbl);
                // `+Inf` -> `+0.0` (clears `FI | FR`).
                self.a.mov32_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, fpscr) as i32);
                self.a.and32_ri(Reg::Rdx, !(fpscr_bits::FI | fpscr_bits::FR));
                self.a.mov32_mr(Reg::Rbp, offset_of!(JitContext, fpscr) as i32, Reg::Rdx);
                self.a.xor32_rr(Reg::Rax, Reg::Rax);

                self.a.bind(done_lbl);
                self.a.movq_xr(Xmm::Xmm0, Reg::Rax);
                let xd = self.fpr.lock_read_write(&mut self.a, fd, &fpr_nu, Reg::Rdx);
                self.a.movsd_rr(xd, Xmm::Xmm0);
                self.fpr.set_is_single(fd, false);
                self.finish_fprf(fd, false);
                return LowerOutcome::Continue;
            }
            23 => {
                // fsel: branchless SSE2 `fd.ps0 = (fa.ps0 >= -0.0) ? fc.ps0 : fb.ps0` (preserves fd.ps1)
                self.before_non_fprf_write(fd);
                let xa = self.fpr.lock_read(&mut self.a, fa, &fpr_nu, Reg::Rdx);
                let xb = self.fpr.lock_read(&mut self.a, fb, &fpr_nu, Reg::Rdx);
                let xc = self.fpr.lock_read(&mut self.a, fc, &fpr_nu, Reg::Rdx);
                self.a.pxor_self(Xmm::Xmm0);
                self.a.cmppd_rr(Xmm::Xmm0, xa, 2); // LE: 0.0 <= a (true iff a >= -0.0, false on NaN)
                self.a.movapd_rr(Xmm::Xmm1, xc);
                self.a.andpd(Xmm::Xmm1, Xmm::Xmm0);
                self.a.andnpd(Xmm::Xmm0, xb);
                self.a.orpd(Xmm::Xmm0, Xmm::Xmm1);
                let xd = self.fpr.lock_read_write(&mut self.a, fd, &fpr_nu, Reg::Rdx);
                self.a.movsd_rr(xd, Xmm::Xmm0);
                self.fpr.set_is_single(fd, false);
                return LowerOutcome::Continue;
            }
            _ => {}
        }

        match decode::subop10(inst) {
            12 if self.fp_arith_fast_now() => {
                // frsp (duplicates rounded result into both ps0 & ps1!)
                let xb = self.fpr.lock_read(&mut self.a, fb, &fpr_nu, Reg::Rdx);
                let slow_lbl = self.make_slow_exit(pc, prior_cycles);
                self.a.movsd_rr(Xmm::Xmm0, xb);
                self.a.movq_rx(Reg::Rcx, Xmm::Xmm0);
                self.a.add64_rr(Reg::Rcx, Reg::Rcx);
                let ok = self.a.label();
                self.a.jcc(Cc::E, ok);
                self.a.shr64_ri(Reg::Rcx, 53);
                self.a.add32_ri(Reg::Rcx, -897);
                self.a.cmp32_ri(Reg::Rcx, 252);
                self.a.jcc(Cc::A, slow_lbl);
                self.a.bind(ok);

                self.a.cvtsd2ss(Xmm::Xmm1, Xmm::Xmm0);
                self.a.cvtss2sd(Xmm::Xmm1, Xmm::Xmm1);

                self.a.mov32_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, fpscr) as i32);
                self.a.ucomisd(Xmm::Xmm0, Xmm::Xmm1);
                let exact_lbl = self.a.label();
                let write_lbl = self.a.label();
                self.a.jcc(Cc::E, exact_lbl);

                self.a.test32_ri(Reg::Rdx, fpscr_bits::XE);
                self.a.jcc(Cc::Ne, slow_lbl);
                self.a.and32_ri(Reg::Rdx, !fpscr_bits::FR);
                self.a.or32_ri(Reg::Rdx, fpscr_bits::FI | fpscr_bits::XX | fpscr_bits::FX);
                self.a.mov64_ri(Reg::Rax, 0x7FFF_FFFF_FFFF_FFFF);
                self.a.movq_xr(Xmm::Xmm3, Reg::Rax);
                self.a.andpd(Xmm::Xmm0, Xmm::Xmm3);
                self.a.movapd_rr(Xmm::Xmm2, Xmm::Xmm1);
                self.a.andpd(Xmm::Xmm2, Xmm::Xmm3);
                self.a.ucomisd(Xmm::Xmm2, Xmm::Xmm0);
                let no_fr = self.a.label();
                self.a.jcc(Cc::Be, no_fr);
                self.a.or32_ri(Reg::Rdx, fpscr_bits::FR);
                self.a.bind(no_fr);
                self.a.jmp(write_lbl);

                self.a.bind(exact_lbl);
                self.a.and32_ri(Reg::Rdx, !(fpscr_bits::FI | fpscr_bits::FR));

                self.a.bind(write_lbl);
                self.a.mov32_mr(Reg::Rbp, offset_of!(JitContext, fpscr) as i32, Reg::Rdx);
                let xd = self.fpr.lock_write_both(&mut self.a, fd, &fpr_nu, Reg::Rdx);
                self.a.movapd_rr(xd, Xmm::Xmm1);
                self.a.unpcklpd(xd, xd);
                self.fpr.set_is_single(fd, true);
                if !self.can_defer_fprf() {
                    self.a.movq_rx(Reg::Rax, xd);
                }
                self.finish_fprf(fd, false);
                LowerOutcome::Continue
            }
            14 | 15
                if self.fp_arith_fast_now()
                    || (self.cfg.fp_enabled
                        && (decode::subop10(inst) == 15 || self.cfg.has_sse41)) =>
            {
                // fctiw (all 4 FPSCR.RN modes via SSE4.1 `roundsd` when needed) / fctiwz (trunc),
                // preserving fd.ps1!
                let is_trunc = decode::subop10(inst) == 15;
                self.before_non_fprf_write(fd);
                let xb = self.fpr.lock_read(&mut self.a, fb, &fpr_nu, Reg::Rdx);
                let slow_lbl = self.make_slow_exit(pc, prior_cycles);
                self.a.movsd_rr(Xmm::Xmm0, xb);
                if is_trunc {
                    self.a.cvttsd2si32(Reg::Rax, Xmm::Xmm0);
                } else if self.fp_arith_fast_now() {
                    self.a.cvtsd2si32(Reg::Rax, Xmm::Xmm0);
                } else {
                    // Dynamic `FPSCR.RN` (`0`=nearest, `1`=trunc, `2`=ceil/+Inf, `3`=floor/-Inf).
                    self.a.mov32_rm(Reg::Rcx, Reg::Rbp, offset_of!(JitContext, fpscr) as i32);
                    self.a.and32_ri(Reg::Rcx, fpscr_bits::RN_MASK);
                    let floor_lbl = self.a.label();
                    let ceil_lbl = self.a.label();
                    let trunc_lbl = self.a.label();
                    let rounded_lbl = self.a.label();
                    self.a.cmp32_ri(Reg::Rcx, 3);
                    self.a.jcc(Cc::E, floor_lbl);
                    self.a.cmp32_ri(Reg::Rcx, 2);
                    self.a.jcc(Cc::E, ceil_lbl);
                    self.a.cmp32_ri(Reg::Rcx, 1);
                    self.a.jcc(Cc::E, trunc_lbl);
                    self.a.roundsd(Xmm::Xmm1, Xmm::Xmm0, 0x08);
                    self.a.jmp(rounded_lbl);
                    self.a.bind(floor_lbl);
                    self.a.roundsd(Xmm::Xmm1, Xmm::Xmm0, 0x09);
                    self.a.jmp(rounded_lbl);
                    self.a.bind(ceil_lbl);
                    self.a.roundsd(Xmm::Xmm1, Xmm::Xmm0, 0x0A);
                    self.a.jmp(rounded_lbl);
                    self.a.bind(trunc_lbl);
                    self.a.roundsd(Xmm::Xmm1, Xmm::Xmm0, 0x0B);
                    self.a.bind(rounded_lbl);
                    self.a.cvttsd2si32(Reg::Rax, Xmm::Xmm1);
                }
                self.a.cmp32_ri(Reg::Rax, i32::MIN);
                self.a.jcc(Cc::E, slow_lbl);

                self.a.cvtsi2sd32(Xmm::Xmm1, Reg::Rax);
                self.a.mov32_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, fpscr) as i32);
                self.a.ucomisd(Xmm::Xmm0, Xmm::Xmm1);
                let exact_lbl = self.a.label();
                let write_lbl = self.a.label();
                self.a.jcc(Cc::E, exact_lbl);

                self.a.test32_ri(Reg::Rdx, fpscr_bits::XE);
                self.a.jcc(Cc::Ne, slow_lbl);
                self.a.and32_ri(Reg::Rdx, !fpscr_bits::FR);
                if !is_trunc {
                    // `fctiw`: set `FR` iff `|rounded| > |b|`.
                    self.a.andpd_xm(Xmm::Xmm1, Reg::Rbp, FP_ABS_MASK);
                    self.a.andpd_xm(Xmm::Xmm0, Reg::Rbp, FP_ABS_MASK);
                    let no_fr = self.a.label();
                    self.a.ucomisd(Xmm::Xmm1, Xmm::Xmm0);
                    self.a.jcc(Cc::Be, no_fr);
                    self.a.or32_ri(Reg::Rdx, fpscr_bits::FR);
                    self.a.bind(no_fr);
                }
                self.a.or32_ri(Reg::Rdx, fpscr_bits::FI | fpscr_bits::XX | fpscr_bits::FX);
                self.a.jmp(write_lbl);

                self.a.bind(exact_lbl);
                self.a.and32_ri(Reg::Rdx, !(fpscr_bits::FI | fpscr_bits::FR));

                self.a.bind(write_lbl);
                self.a.mov32_mr(Reg::Rbp, offset_of!(JitContext, fpscr) as i32, Reg::Rdx);

                // Assemble 64-bit `0xFFF8_0000_0000_0000 | (eax as u32)` (+ bit 32 if `eax == 0 && b < -0.0`).
                self.a.mov32_ri(Reg::Rdx, 0xFFF8_0000);
                self.a.test32_rr(Reg::Rax, Reg::Rax);
                let hi_done = self.a.label();
                self.a.jcc(Cc::Ne, hi_done);
                self.a.movq_rx(Reg::Rcx, xb);
                self.a.shr64_ri(Reg::Rcx, 63);
                self.a.or32_rr(Reg::Rdx, Reg::Rcx);
                self.a.bind(hi_done);
                self.a.shl64_ri(Reg::Rdx, 32);
                self.a.mov32_rr(Reg::Rax, Reg::Rax); // zero-extend low 32 bits
                self.a.or64_rr(Reg::Rax, Reg::Rdx);
                self.a.movq_xr(Xmm::Xmm0, Reg::Rax);
                let xd = self.fpr.lock_read_write(&mut self.a, fd, &fpr_nu, Reg::Rdx);
                self.a.movsd_rr(xd, Xmm::Xmm0);
                self.fpr.set_is_single(fd, false);
                LowerOutcome::Continue
            }
            583 => {
                // mffs (reads full FPSCR into fd.ps0 with 0xFFF8_0000 prefix, preserves fd.ps1)
                self.flush_deferred_fprf();
                self.before_non_fprf_write(fd);
                self.a.mov32_rm(Reg::Rax, Reg::Rbp, offset_of!(JitContext, fpscr) as i32);
                self.a.mov64_ri(Reg::Rdx, 0xFFF8_0000_0000_0000);
                self.a.or64_rr(Reg::Rax, Reg::Rdx);
                self.a.movq_xr(Xmm::Xmm0, Reg::Rax);
                let xd = self.fpr.lock_read_write(&mut self.a, fd, &fpr_nu, Reg::Rdx);
                self.a.movsd_rr(xd, Xmm::Xmm0);
                self.fpr.set_is_single(fd, false);
                LowerOutcome::Continue
            }
            134 => {
                // mtfsfi: inline fast paths for field 7 (RN updates when NI/XE unchanged) and field 4 (FPRF).
                let field = decode::crfd(inst);
                let imm = decode::mtfsfi_imm(inst);
                if field == 7 {
                    let slow_lbl = self.make_slow_exit(pc, prior_cycles);
                    self.a.mov32_rm(Reg::Rax, Reg::Rbp, offset_of!(JitContext, fpscr) as i32);
                    self.a.mov32_rr(Reg::Rdx, Reg::Rax);
                    self.a.xor32_ri(Reg::Rdx, imm);
                    // Fall back if `XE` (bit 3) or `NI` (bit 2) changed.
                    self.a.test32_ri(Reg::Rdx, fpscr_bits::XE | fpscr_bits::NI);
                    self.a.jcc(Cc::Ne, slow_lbl);
                    self.a.and32_ri(Reg::Rax, !0xF);
                    if imm != 0 {
                        self.a.or32_ri(Reg::Rax, imm);
                    }
                    self.a.mov32_mr(Reg::Rbp, offset_of!(JitContext, fpscr) as i32, Reg::Rax);
                    self.rn_mode_dirty = if (imm & fpscr_bits::RN_MASK) == 0 {
                        !self.cfg.fp_arith_fast
                    } else {
                        self.cfg.fp_arith_fast
                    };
                    LowerOutcome::Continue
                } else if field == 4 {
                    self.flush_deferred_fprf();
                    self.a.mov32_rm(Reg::Rax, Reg::Rbp, offset_of!(JitContext, fpscr) as i32);
                    self.a.and32_ri(Reg::Rax, !0x0000_F000);
                    if imm != 0 {
                        self.a.or32_ri(Reg::Rax, imm << 12);
                    }
                    self.a.mov32_mr(Reg::Rbp, offset_of!(JitContext, fpscr) as i32, Reg::Rax);
                    LowerOutcome::Continue
                } else {
                    LowerOutcome::Fallback
                }
            }
            711 => {
                // mtfsf FM, fB: inline FPSCR restore when exception enables and NI stay unchanged.
                let fm = decode::fm(inst);
                let mut mask = 0u32;
                for i in 0..8 {
                    if (fm & (1 << i)) != 0 {
                        mask |= 0xFu32 << (i * 4);
                    }
                }
                self.flush_deferred_fprf();
                let xb = self.fpr.lock_read(&mut self.a, fb, &fpr_nu, Reg::Rdx);
                let slow_lbl = self.make_slow_exit(pc, prior_cycles);
                self.a.movd_rx(Reg::Rax, xb);
                self.a.mov32_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, fpscr) as i32);
                // `ecx = ((edx & !mask) | (eax & mask)) & WRITE_MASK`
                self.a.mov32_rr(Reg::Rcx, Reg::Rdx);
                if mask != 0xFFFF_FFFF {
                    self.a.and32_ri(Reg::Rcx, !mask);
                    self.a.and32_ri(Reg::Rax, mask);
                    self.a.or32_rr(Reg::Rcx, Reg::Rax);
                } else {
                    self.a.mov32_rr(Reg::Rcx, Reg::Rax);
                }
                self.a.and32_ri(Reg::Rcx, fpscr_bits::WRITE_MASK);
                // Fall back if `NI` or any exception enable (`ANY_E`) changed or is enabled.
                self.a.mov32_rr(Reg::Rax, Reg::Rdx);
                self.a.xor32_rr(Reg::Rax, Reg::Rcx);
                self.a.test32_ri(Reg::Rax, fpscr_bits::ANY_E | fpscr_bits::NI);
                self.a.jcc(Cc::Ne, slow_lbl);
                self.a.test32_ri(Reg::Rcx, fpscr_bits::ANY_E);
                self.a.jcc(Cc::Ne, slow_lbl);
                if (fm & 1) != 0 {
                    if self.cfg.fp_arith_fast {
                        // Restore `rn_mode_dirty = false` once we confirm `RN == 0`, allowing
                        // `blr` at the end of `floor()`/`ceil()` to chain via hardware RSB!
                        self.a.test32_ri(Reg::Rcx, fpscr_bits::RN_MASK);
                        self.a.jcc(Cc::Ne, slow_lbl);
                        self.rn_mode_dirty = false;
                    } else {
                        self.rn_mode_dirty = true;
                    }
                }
                // Recompute `VX` summary bit (`FEX` is guaranteed `0` because `ANY_E == 0`).
                self.a.and32_ri(Reg::Rcx, !(fpscr_bits::FEX | fpscr_bits::VX));
                self.a.test32_ri(Reg::Rcx, fpscr_bits::VX_ANY);
                let no_vx = self.a.label();
                self.a.jcc(Cc::E, no_vx);
                self.a.or32_ri(Reg::Rcx, fpscr_bits::VX);
                self.a.bind(no_vx);
                self.a.mov32_mr(Reg::Rbp, offset_of!(JitContext, fpscr) as i32, Reg::Rcx);
                LowerOutcome::Continue
            }
            0 | 32 => {
                // fcmpu / fcmpo
                let xa = self.fpr.lock_read(&mut self.a, fa, &fpr_nu, Reg::Rdx);
                let xb = self.fpr.lock_read(&mut self.a, fb, &fpr_nu, Reg::Rdx);
                let slow_lbl = self.make_slow_exit(pc, prior_cycles);
                self.a.ucomisd(xa, xb);
                self.a.jcc(Cc::P, slow_lbl);
                self.emit_fp_compare_result(decode::crfd(inst));
                LowerOutcome::Continue
            }
            72 => {
                // fmr (updates fd.ps0, preserves fd.ps1)
                self.before_non_fprf_write(fd);
                if fd != fb {
                    let xb = self.fpr.lock_read(&mut self.a, fb, &fpr_nu, Reg::Rdx);
                    let xd = self.fpr.lock_read_write(&mut self.a, fd, &fpr_nu, Reg::Rdx);
                    self.a.movsd_rr(xd, xb);
                    let both_single = self.fpr.is_single(fd) && self.fpr.is_single(fb);
                    self.fpr.set_is_single(fd, both_single);
                }
                LowerOutcome::Continue
            }
            40 | 136 | 264 => {
                // fneg, fnabs, fabs (updates fd.ps0, preserves fd.ps1!)
                self.before_non_fprf_write(fd);
                let sub = decode::subop10(inst);
                let xb = self.fpr.lock_read(&mut self.a, fb, &fpr_nu, Reg::Rdx);
                if self.cfg.has_fma {
                    match sub {
                        40 => self.a.vxorpd_xm(Xmm::Xmm0, xb, Reg::Rbp, FP_SIGN_MASK),
                        136 => self.a.vorpd_xm(Xmm::Xmm0, xb, Reg::Rbp, FP_SIGN_MASK),
                        _ => self.a.vandpd_xm(Xmm::Xmm0, xb, Reg::Rbp, FP_ABS_MASK),
                    }
                } else {
                    self.a.movsd_rr(Xmm::Xmm0, xb);
                    match sub {
                        40 => self.a.xorpd_xm(Xmm::Xmm0, Reg::Rbp, FP_SIGN_MASK),
                        136 => self.a.orpd_xm(Xmm::Xmm0, Reg::Rbp, FP_SIGN_MASK),
                        _ => self.a.andpd_xm(Xmm::Xmm0, Reg::Rbp, FP_ABS_MASK),
                    }
                }
                let xd = self.fpr.lock_read_write(&mut self.a, fd, &fpr_nu, Reg::Rdx);
                self.a.movsd_rr(xd, Xmm::Xmm0);
                let both_single = self.fpr.is_single(fd) && self.fpr.is_single(fb);
                self.fpr.set_is_single(fd, both_single);
                LowerOutcome::Continue
            }
            _ => LowerOutcome::Fallback,
        }
    }
}
