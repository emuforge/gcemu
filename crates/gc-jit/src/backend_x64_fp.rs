//! Floating-Point, Paired Singles, and Quantized Load/Store (`psq_*`) lowering
//! for `gc-jit`'s `x86_64` backend with Dolphin-style `FprCache` (`Xmm4..=Xmm15`),
//! Hardware Fastmem (`[r13 + rax]` + `MOVBE`), and Dead-`FPSCR.FPRF` deferral.

use core::mem::offset_of;

use gc_cpu::decode;
use gc_cpu::regs::{Fpr, fpscr_bits, spr};

use crate::backend_x64::{
    BlockCompiler, FastmemStoreStub, LowerOutcome, PendingFastmemSite, StoreStubKind, WgpStoreStub,
    emit_ftz_conv_be, emit_update_fprf_normal_or_zero_asm,
};
use crate::context::{FpConsts, JitContext};
use crate::x64::{Asm, Cc, Label, Reg, Xmm};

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
            self.pending_fastmem_sites.push(PendingFastmemSite {
                fault_offset,
                stub_label: slow_lbl,
                is_store: false,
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
                self.a.movd_xr(Xmm::Xmm0, Reg::Rdx);
                self.a.cvtss2sd(Xmm::Xmm0, Xmm::Xmm0);
                self.a.unpcklpd(Xmm::Xmm0, Xmm::Xmm0);
                let xmm_fd = self.fpr.lock_write_both(&mut self.a, fd, &fpr_nu, Reg::Rcx);
                self.a.movapd_rr(xmm_fd, Xmm::Xmm0);
                self.fpr.set_is_single(fd, true);
            }
            return LowerOutcome::Continue;
        }

        let known_ea = self.emit_ea_into_eax(inst, indexed, update, None);
        let slow_lbl = self.make_slow_exit(pc, prior_cycles);

        if self.fastmem_active() {
            let skip_high = known_ea.is_some_and(|ea| ea >= 0x8000_0000)
                || (!indexed && ra != 0 && self.gpr.is_high_base(ra));
            if !skip_high {
                self.a.test32_rr(Reg::Rax, Reg::Rax);
                self.a.jcc(Cc::Ns, slow_lbl);
            }
            let skip_align = known_ea.is_some_and(|ea| (ea & 3) == 0)
                || (!indexed && ra != 0 && self.gpr.is_aligned4(ra) && (simm & 3) == 0);
            if !skip_align {
                // PowerPC FP loads require 4-byte alignment (otherwise Alignment exception).
                self.a.test32_ri(Reg::Rax, 3);
                self.a.jcc(Cc::Ne, slow_lbl);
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
            self.pending_fastmem_sites.push(PendingFastmemSite {
                fault_offset,
                stub_label: slow_lbl,
                is_store: false,
            });

            if !self.cfg.has_movbe {
                if double {
                    self.a.bswap64(Reg::Rdx);
                } else {
                    self.a.bswap32(Reg::Rdx);
                }
            }
        } else {
            self.emit_soft_mem1_check(size, false, slow_lbl);
            self.a.test32_ri(Reg::Rcx, 3);
            self.a.jcc(Cc::Ne, slow_lbl);
            if double {
                if self.cfg.has_movbe {
                    self.a.movbe64_rm_sib_disp(Reg::Rdx, Reg::R13, Reg::Rcx, 0);
                } else {
                    self.a.mov64_rm_sib(Reg::Rdx, Reg::R13, Reg::Rcx);
                    self.a.bswap64(Reg::Rdx);
                }
            } else if self.cfg.has_movbe {
                self.a.movbe32_rm_sib_disp(Reg::Rdx, Reg::R13, Reg::Rcx, 0);
            } else {
                self.a.mov32_rm_sib(Reg::Rdx, Reg::R13, Reg::Rcx);
                self.a.bswap32(Reg::Rdx);
            }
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

            self.a.movd_xr(Xmm::Xmm0, Reg::Rdx);
            self.a.cvtss2sd(Xmm::Xmm0, Xmm::Xmm0);
            self.a.unpcklpd(Xmm::Xmm0, Xmm::Xmm0);
            let xmm_fd = self.fpr.lock_write_both(&mut self.a, fd, &fpr_nu, Reg::Rcx);
            self.a.movapd_rr(xmm_fd, Xmm::Xmm0);
            self.fpr.set_is_single(fd, true);
        }

        if update {
            let r_ra = self.gpr.lock_write(&mut self.a, ra, &gpr_nu);
            self.a.mov32_rr(r_ra, Reg::Rax);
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

        let known_ea = self.emit_ea_into_eax(inst, indexed, update, None);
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

        if self.fastmem_active() {
            let smc_exit_lbl = self.make_smc_exit(pc, prior_cycles);
            let snap = self.capture_snapshot();
            let fault_stub_lbl = self.a.label();

            let simm = if !indexed { decode::simm16(inst) } else { 0 };
            let skip_high = known_ea.is_some_and(|ea| ea >= 0x8000_0000)
                || (!indexed && ra != 0 && self.gpr.is_high_base(ra));
            if !skip_high {
                self.a.test32_rr(Reg::Rax, Reg::Rax);
                self.a.jcc(Cc::Ns, slow_lbl);
            }
            let skip_align = known_ea.is_some_and(|ea| (ea & 3) == 0)
                || (!indexed && ra != 0 && self.gpr.is_aligned4(ra) && (simm & 3) == 0);
            if !skip_align {
                self.a.test32_ri(Reg::Rax, 3);
                self.a.jcc(Cc::Ne, slow_lbl);
            }

            // Convert/extract payload into `rdx` BEFORE faultable store.
            if !double && !raw_word {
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

            let fault_offset = self.a.len();
            if double {
                if self.cfg.has_movbe {
                    self.a.movbe64_mr_sib_disp(Reg::R13, Reg::Rax, 0, Reg::Rdx);
                } else {
                    self.a.mov64_mr_sib(Reg::R13, Reg::Rax, Reg::Rdx);
                }
            } else if self.cfg.has_movbe {
                self.a.movbe32_mr_sib_disp(Reg::R13, Reg::Rax, 0, Reg::Rdx);
            } else {
                self.a.mov32_mr_sib(Reg::R13, Reg::Rax, Reg::Rdx);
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
                kind: stub_kind,
                snap,
            });

            if update {
                let r_ra = self.gpr.lock_write(&mut self.a, ra, &gpr_nu);
                self.a.mov32_rr(r_ra, Reg::Rax);
            }
            return LowerOutcome::Continue;
        }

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

        self.before_non_fprf_write(fd);

        let simm_override = if indexed { None } else { Some(decode::simm12(inst)) };
        let known_ea = self.emit_ea_into_eax(inst, indexed, update, simm_override);
        let slow_lbl = self.make_slow_exit(pc, prior_cycles);

        // Load GQR[gqr_idx] ld_type = (gqr >> 16) & 7 into `edx`.
        self.a.mov64_rm(Reg::Rcx, Reg::Rbp, offset_of!(JitContext, spr_ptr) as i32);
        self.a.mov32_rm(Reg::Rdx, Reg::Rcx, ((spr::GQR0 + gqr_idx) * 4) as i32);
        self.a.shr32_ri(Reg::Rdx, 16);
        self.a.and32_ri(Reg::Rdx, 7);

        let type_int = self.a.label();
        let done_lbl = self.a.label();

        self.a.test32_rr(Reg::Rdx, Reg::Rdx);
        self.a.jcc(Cc::Ne, type_int);

        // --- Type 0: IEEE-754 float32 (ignores scale; uses hardware fastmem when active!) ---
        if self.fastmem_active() {
            if known_ea.is_none_or(|ea| ea < 0x8000_0000) {
                self.a.test32_rr(Reg::Rax, Reg::Rax);
                self.a.jcc(Cc::Ns, slow_lbl);
            }
            let fault_offset = self.a.len();
            if scalar {
                if self.cfg.has_movbe {
                    self.a.movbe32_rm_sib_disp(Reg::Rdx, Reg::R13, Reg::Rax, 0);
                } else {
                    self.a.mov32_rm_sib(Reg::Rdx, Reg::R13, Reg::Rax);
                }
            } else if self.cfg.has_movbe {
                self.a.movbe64_rm_sib_disp(Reg::Rdx, Reg::R13, Reg::Rax, 0);
            } else {
                self.a.mov64_rm_sib(Reg::Rdx, Reg::R13, Reg::Rax);
            }
            self.a.pad_to_min_bytes(fault_offset, 5);
            self.pending_fastmem_sites.push(PendingFastmemSite {
                fault_offset,
                stub_label: slow_lbl,
                is_store: false,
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
                // Check ps1 (low 32) for Inf/NaN.
                self.a.mov32_rr(Reg::Rcx, Reg::Rdx);
                self.a.and32_ri(Reg::Rcx, 0x7F80_0000);
                self.a.cmp32_ri(Reg::Rcx, 0x7F80_0000);
                self.a.jcc(Cc::E, slow_lbl);
                self.a.movd_xr(Xmm::Xmm1, Reg::Rdx); // ps1 f32
                // Check ps0 (high 32) for Inf/NaN.
                self.a.shr64_ri(Reg::Rdx, 32);
                self.a.mov32_rr(Reg::Rcx, Reg::Rdx);
                self.a.and32_ri(Reg::Rcx, 0x7F80_0000);
                self.a.cmp32_ri(Reg::Rcx, 0x7F80_0000);
                self.a.jcc(Cc::E, slow_lbl);
                self.a.movd_xr(Xmm::Xmm0, Reg::Rdx); // ps0 f32
                self.a.cvtss2sd(Xmm::Xmm0, Xmm::Xmm0);
                self.a.cvtss2sd(Xmm::Xmm1, Xmm::Xmm1);
                self.a.unpcklpd(Xmm::Xmm0, Xmm::Xmm1);
            }
        } else {
            let size = if scalar { 4 } else { 8 };
            self.emit_soft_mem1_check(size, false, slow_lbl);
            if scalar {
                self.a.mov32_rm_sib(Reg::Rdx, Reg::R13, Reg::Rcx);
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
        }
        self.a.jmp(done_lbl);

        // --- Types 4..=7: quantized u8 (4), u16 (5), i8 (6), i16 (7) ---
        self.a.bind(type_int);
        self.a.cmp32_ri(Reg::Rdx, 4);
        self.a.jcc(Cc::B, slow_lbl);

        // Save `ea` in `[rbp + smc_phys]` and translate to physical MEM1 offset in `ecx`.
        self.emit_soft_mem1_check(4, true, slow_lbl);

        let lbl_u16 = self.a.label();
        let lbl_i8 = self.a.label();
        let lbl_i16 = self.a.label();
        let scale_conv = self.a.label();

        self.a.cmp32_ri(Reg::Rdx, 5);
        self.a.jcc(Cc::E, lbl_u16);
        self.a.cmp32_ri(Reg::Rdx, 6);
        self.a.jcc(Cc::E, lbl_i8);
        self.a.cmp32_ri(Reg::Rdx, 7);
        self.a.jcc(Cc::E, lbl_i16);

        // Load canonical `mem1_ptr` into `rdx` for each quantized type (works with or without fastmem).
        // Type 4: u8
        self.a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, mem1_ptr) as i32);
        self.a.movzx8_rm_sib(Reg::Rax, Reg::Rdx, Reg::Rcx);
        self.a.cvtsi2ss32(Xmm::Xmm0, Reg::Rax);
        if !scalar {
            self.a.movzx8_rm_sib_disp(Reg::Rax, Reg::Rdx, Reg::Rcx, 1);
            self.a.cvtsi2ss32(Xmm::Xmm1, Reg::Rax);
        }
        self.a.jmp(scale_conv);

        // Type 5: u16 (big-endian)
        self.a.bind(lbl_u16);
        self.a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, mem1_ptr) as i32);
        self.a.movzx16_rm_sib(Reg::Rax, Reg::Rdx, Reg::Rcx);
        self.a.rol16_8(Reg::Rax);
        self.a.cvtsi2ss32(Xmm::Xmm0, Reg::Rax);
        if !scalar {
            self.a.movzx16_rm_sib_disp(Reg::Rax, Reg::Rdx, Reg::Rcx, 2);
            self.a.rol16_8(Reg::Rax);
            self.a.cvtsi2ss32(Xmm::Xmm1, Reg::Rax);
        }
        self.a.jmp(scale_conv);

        // Type 6: i8
        self.a.bind(lbl_i8);
        self.a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, mem1_ptr) as i32);
        self.a.movsx8_rm_sib_disp(Reg::Rax, Reg::Rdx, Reg::Rcx, 0);
        self.a.cvtsi2ss32(Xmm::Xmm0, Reg::Rax);
        if !scalar {
            self.a.movsx8_rm_sib_disp(Reg::Rax, Reg::Rdx, Reg::Rcx, 1);
            self.a.cvtsi2ss32(Xmm::Xmm1, Reg::Rax);
        }
        self.a.jmp(scale_conv);

        // Type 7: i16 (big-endian)
        self.a.bind(lbl_i16);
        self.a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, mem1_ptr) as i32);
        self.a.movzx16_rm_sib(Reg::Rax, Reg::Rdx, Reg::Rcx);
        self.a.rol16_8(Reg::Rax);
        self.a.movsx16_rr(Reg::Rax, Reg::Rax);
        self.a.cvtsi2ss32(Xmm::Xmm0, Reg::Rax);
        if !scalar {
            self.a.movzx16_rm_sib_disp(Reg::Rax, Reg::Rdx, Reg::Rcx, 2);
            self.a.rol16_8(Reg::Rax);
            self.a.movsx16_rr(Reg::Rax, Reg::Rax);
            self.a.cvtsi2ss32(Xmm::Xmm1, Reg::Rax);
        }

        // Multiply float lanes in `Xmm0` (and `Xmm1`) by `DEQUANTIZE_TABLE[ld_scale]`.
        self.a.bind(scale_conv);
        self.a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, spr_ptr) as i32);
        self.a.mov32_rm(Reg::Rcx, Reg::Rdx, ((spr::GQR0 + gqr_idx) * 4) as i32);
        self.a.shr32_ri(Reg::Rcx, 24);
        self.a.and32_ri(Reg::Rcx, 63);
        self.a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, dequant_table_ptr) as i32);
        self.a.movss_xm_sib_scale4(Xmm::Xmm2, Reg::Rdx, Reg::Rcx);
        self.a.mulss(Xmm::Xmm0, Xmm::Xmm2);
        self.a.cvtss2sd(Xmm::Xmm0, Xmm::Xmm0);
        if scalar {
            self.a.mov64_ri(Reg::Rcx, 1.0_f64.to_bits());
            self.a.movq_xr(Xmm::Xmm1, Reg::Rcx);
        } else {
            self.a.mulss(Xmm::Xmm1, Xmm::Xmm2);
            self.a.cvtss2sd(Xmm::Xmm1, Xmm::Xmm1);
        }
        self.a.unpcklpd(Xmm::Xmm0, Xmm::Xmm1);
        if update {
            self.a.mov32_rm(Reg::Rax, Reg::Rbp, offset_of!(JitContext, smc_phys) as i32);
        }

        self.a.bind(done_lbl);
        let xmm_fd = self.fpr.lock_write_both(&mut self.a, fd, &fpr_nu, Reg::Rcx);
        self.a.movapd_rr(xmm_fd, Xmm::Xmm0);
        self.fpr.set_is_single(fd, true);
        if update {
            let r_ra = self.gpr.lock_write(&mut self.a, ra, &gpr_nu);
            self.a.mov32_rr(r_ra, Reg::Rax);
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

        let simm_override = if indexed { None } else { Some(decode::simm12(inst)) };
        let known_ea = self.emit_ea_into_eax(inst, indexed, update, simm_override);
        let xmm_fs = self.fpr.lock_read(&mut self.a, fs, &fpr_nu, Reg::Rcx);
        let fs_src = self.capture_fpr_src(fs);
        let stub_kind = StoreStubKind::PsqF32 { src: fs_src, scalar };

        let slow_lbl = self.make_slow_exit(pc, prior_cycles);
        let resume_lbl = self.a.label();
        let type_int = self.a.label();

        // Inspect `st_type = GQR[gqr_idx] & 7`.
        self.a.mov64_rm(Reg::Rcx, Reg::Rbp, offset_of!(JitContext, spr_ptr) as i32);
        self.a.mov32_rm(Reg::Rdx, Reg::Rcx, ((spr::GQR0 + gqr_idx) * 4) as i32);
        self.a.and32_ri(Reg::Rdx, 7);
        self.a.test32_rr(Reg::Rdx, Reg::Rdx);
        self.a.jcc(Cc::Ne, type_int);

        // --- Type 0: float32 FTZ ---
        if self.fastmem_active() {
            let smc_exit_lbl = self.make_smc_exit(pc, prior_cycles);
            let snap = self.capture_snapshot();
            let fault_stub_lbl = self.a.label();

            if known_ea.is_none_or(|ea| ea < 0x8000_0000) {
                self.a.test32_rr(Reg::Rax, Reg::Rax);
                self.a.jcc(Cc::Ns, slow_lbl);
            }
            // Save raw EA in `Xmm3` (`movd_xr`) while converting lanes with `Rax`/`Rdx`/`Rcx`!
            self.a.movd_xr(Xmm::Xmm3, Reg::Rax);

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

            // Restore raw EA into `eax` (zero-extended to `rax`).
            self.a.movd_rx(Reg::Rax, Xmm::Xmm3);

            // Single atomic faultable fastmem store (`4` or `8` bytes)!
            let fault_offset = self.a.len();
            if scalar {
                self.a.mov32_mr_sib(Reg::R13, Reg::Rax, Reg::Rcx);
            } else {
                self.a.mov64_mr_sib(Reg::R13, Reg::Rax, Reg::Rcx);
            }
            self.a.pad_to_min_bytes(fault_offset, 5);
            self.pending_fastmem_sites.push(PendingFastmemSite {
                fault_offset,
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
                kind: stub_kind,
                snap,
            });
            self.a.jmp(resume_lbl);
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
            self.a.jmp(resume_lbl);
        }

        // --- Types 4..=7: quantized u8 (4), u16 (5), i8 (6), i16 (7) ---
        self.a.bind(type_int);
        self.a.cmp32_ri(Reg::Rdx, 4);
        self.a.jcc(Cc::B, slow_lbl);

        self.emit_soft_mem1_check(4, true, slow_lbl);
        self.a.mov32_rr(Reg::Rax, Reg::Rcx);
        self.a.and32_ri(Reg::Rax, 0xFFF);
        self.a.cmp32_ri(Reg::Rax, 4092);
        self.a.jcc(Cc::A, slow_lbl);

        // Scale FPR lane(s) BEFORE SMC guard so NaN fallback is 100% atomic.
        self.a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, spr_ptr) as i32);
        self.a.mov32_rm(Reg::Rax, Reg::Rdx, ((spr::GQR0 + gqr_idx) * 4) as i32);
        self.a.shr32_ri(Reg::Rax, 8);
        self.a.and32_ri(Reg::Rax, 63);
        self.a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, quant_table_ptr) as i32);
        self.a.movss_xm_sib_scale4(Xmm::Xmm2, Reg::Rdx, Reg::Rax);

        self.a.cvtsd2ss(Xmm::Xmm0, xmm_fs);
        self.a.mulss(Xmm::Xmm0, Xmm::Xmm2);
        self.a.ucomiss(Xmm::Xmm0, Xmm::Xmm0);
        self.a.jcc(Cc::P, slow_lbl);
        if !scalar {
            self.a.movhlps(Xmm::Xmm1, xmm_fs);
            self.a.cvtsd2ss(Xmm::Xmm1, Xmm::Xmm1);
            self.a.mulss(Xmm::Xmm1, Xmm::Xmm2);
            self.a.ucomiss(Xmm::Xmm1, Xmm::Xmm1);
            self.a.jcc(Cc::P, slow_lbl);
        }

        // Software SMC check + canonical RW `mem1_ptr` write (safe with or without fastmem!).
        self.emit_smc_guard(pc, prior_cycles, 4);

        let clamp_to_i32 = |a: &mut Asm, src: Xmm, dst: Reg, lo: f32, hi: f32| {
            a.mov32_ri(Reg::Rax, lo.to_bits());
            a.movd_xr(Xmm::Xmm3, Reg::Rax);
            a.maxss(src, Xmm::Xmm3);
            a.mov32_ri(Reg::Rax, hi.to_bits());
            a.movd_xr(Xmm::Xmm3, Reg::Rax);
            a.minss(src, Xmm::Xmm3);
            a.cvttss2si32(dst, src);
        };

        self.a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, spr_ptr) as i32);
        self.a.mov32_rm(Reg::Rax, Reg::Rdx, ((spr::GQR0 + gqr_idx) * 4) as i32);
        self.a.and32_ri(Reg::Rax, 7);
        self.a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, mem1_ptr) as i32);

        let lbl_u16 = self.a.label();
        let lbl_i8 = self.a.label();
        let lbl_i16 = self.a.label();
        let done_int = self.a.label();

        self.a.cmp32_ri(Reg::Rax, 5);
        self.a.jcc(Cc::E, lbl_u16);
        self.a.cmp32_ri(Reg::Rax, 6);
        self.a.jcc(Cc::E, lbl_i8);
        self.a.cmp32_ri(Reg::Rax, 7);
        self.a.jcc(Cc::E, lbl_i16);

        // Type 4: u8
        clamp_to_i32(&mut self.a, Xmm::Xmm0, Reg::Rax, 0.0, 255.0);
        self.a.mov8_mr_sib(Reg::Rdx, Reg::Rcx, Reg::Rax);
        if !scalar {
            clamp_to_i32(&mut self.a, Xmm::Xmm1, Reg::Rax, 0.0, 255.0);
            self.a.mov8_mr_sib_disp(Reg::Rdx, Reg::Rcx, 1, Reg::Rax);
        }
        self.a.jmp(done_int);

        // Type 5: u16
        self.a.bind(lbl_u16);
        clamp_to_i32(&mut self.a, Xmm::Xmm0, Reg::Rax, 0.0, 65535.0);
        self.a.rol16_8(Reg::Rax);
        self.a.mov16_mr_sib(Reg::Rdx, Reg::Rcx, Reg::Rax);
        if !scalar {
            clamp_to_i32(&mut self.a, Xmm::Xmm1, Reg::Rax, 0.0, 65535.0);
            self.a.rol16_8(Reg::Rax);
            self.a.mov16_mr_sib_disp(Reg::Rdx, Reg::Rcx, 2, Reg::Rax);
        }
        self.a.jmp(done_int);

        // Type 6: i8
        self.a.bind(lbl_i8);
        clamp_to_i32(&mut self.a, Xmm::Xmm0, Reg::Rax, -128.0, 127.0);
        self.a.mov8_mr_sib(Reg::Rdx, Reg::Rcx, Reg::Rax);
        if !scalar {
            clamp_to_i32(&mut self.a, Xmm::Xmm1, Reg::Rax, -128.0, 127.0);
            self.a.mov8_mr_sib_disp(Reg::Rdx, Reg::Rcx, 1, Reg::Rax);
        }
        self.a.jmp(done_int);

        // Type 7: i16
        self.a.bind(lbl_i16);
        clamp_to_i32(&mut self.a, Xmm::Xmm0, Reg::Rax, -32768.0, 32767.0);
        self.a.rol16_8(Reg::Rax);
        self.a.mov16_mr_sib(Reg::Rdx, Reg::Rcx, Reg::Rax);
        if !scalar {
            clamp_to_i32(&mut self.a, Xmm::Xmm1, Reg::Rax, -32768.0, 32767.0);
            self.a.rol16_8(Reg::Rax);
            self.a.mov16_mr_sib_disp(Reg::Rdx, Reg::Rcx, 2, Reg::Rax);
        }

        self.a.bind(done_int);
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
            10 | 11 if self.cfg.fp_arith_fast => {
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
            18 if self.cfg.fp_arith_fast => {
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

                self.emit_guard_ps_both_lanes(slow_lbl, false);
                let xd = self.fpr.lock_write_both(&mut self.a, fd, &fpr_nu, Reg::Rdx);
                self.a.movapd_rr(xd, Xmm::Xmm2);
                self.fpr.set_is_single(fd, true);
                if !self.can_defer_fprf() {
                    self.a.movq_rx(Reg::Rax, xd);
                }
                self.finish_fprf(fd, false);
                return LowerOutcome::Continue;
            }
            24 | 26 if self.cfg.fp_arith_fast => {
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
            20 | 21 | 25 | 12 | 13 if self.cfg.fp_arith_fast => {
                let op5 = decode::subop5(inst);
                let xa = self.fpr.lock_read(&mut self.a, fa, &fpr_nu, Reg::Rdx);
                let x_rhs = if matches!(op5, 20 | 21) {
                    self.fpr.lock_read(&mut self.a, fb, &fpr_nu, Reg::Rdx)
                } else {
                    self.fpr.lock_read(&mut self.a, fc, &fpr_nu, Reg::Rdx)
                };
                let slow_lbl = self.make_slow_exit(pc, prior_cycles);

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
                            self.a.movq_rx(Reg::Rax, Xmm::Xmm1);
                            self.a.test32_ri(Reg::Rax, 0x1FFF_FFFF);
                            self.a.jcc(Cc::Ne, slow_lbl);
                            if op5 == 25 {
                                self.a.movhlps(Xmm::Xmm2, Xmm::Xmm1);
                                self.a.movq_rx(Reg::Rax, Xmm::Xmm2);
                                self.a.test32_ri(Reg::Rax, 0x1FFF_FFFF);
                                self.a.jcc(Cc::Ne, slow_lbl);
                            }
                        }
                        self.a.mulpd(Xmm::Xmm0, Xmm::Xmm1);
                    }
                    _ => unreachable!(),
                }

                self.emit_guard_ps_both_lanes(slow_lbl, false);
                let xd = self.fpr.lock_write_both(&mut self.a, fd, &fpr_nu, Reg::Rdx);
                self.a.movapd_rr(xd, Xmm::Xmm2);
                self.fpr.set_is_single(fd, true);
                if !self.can_defer_fprf() {
                    self.a.movq_rx(Reg::Rax, xd);
                }
                self.finish_fprf(fd, false);
                return LowerOutcome::Continue;
            }
            14 | 15 | 28..=31 if self.cfg.fp_arith_fast && self.cfg.has_fma => {
                let op5 = decode::subop5(inst);
                let xa = self.fpr.lock_read(&mut self.a, fa, &fpr_nu, Reg::Rdx);
                let xb = self.fpr.lock_read(&mut self.a, fb, &fpr_nu, Reg::Rdx);
                let xc = self.fpr.lock_read(&mut self.a, fc, &fpr_nu, Reg::Rdx);
                let slow_lbl = self.make_slow_exit(pc, prior_cycles);

                self.a.movapd_rr(Xmm::Xmm0, xa);
                self.a.movapd_rr(Xmm::Xmm1, xc);
                if op5 == 14 {
                    self.a.unpcklpd(Xmm::Xmm1, Xmm::Xmm1);
                } else if op5 == 15 {
                    self.a.unpckhpd(Xmm::Xmm1, Xmm::Xmm1);
                }

                if !self.fpr.is_single(fc) {
                    self.a.movq_rx(Reg::Rax, Xmm::Xmm1);
                    self.a.test32_ri(Reg::Rax, 0x1FFF_FFFF);
                    self.a.jcc(Cc::Ne, slow_lbl);
                    if op5 >= 28 {
                        self.a.movhlps(Xmm::Xmm3, Xmm::Xmm1);
                        self.a.movq_rx(Reg::Rax, Xmm::Xmm3);
                        self.a.test32_ri(Reg::Rax, 0x1FFF_FFFF);
                        self.a.jcc(Cc::Ne, slow_lbl);
                    }
                }

                if matches!(op5, 28 | 30) {
                    self.a.vfmsub213pd(Xmm::Xmm0, Xmm::Xmm1, xb);
                } else {
                    self.a.vfmadd213pd(Xmm::Xmm0, Xmm::Xmm1, xb);
                }

                self.emit_guard_ps_both_lanes(slow_lbl, true);

                if matches!(op5, 30 | 31) {
                    self.a.mov64_rm(
                        Reg::Rdx,
                        Reg::Rbp,
                        offset_of!(JitContext, fp_consts_ptr) as i32,
                    );
                    self.a.xorpd_xm(Xmm::Xmm2, Reg::Rdx, offset_of!(FpConsts, sign_mask) as i32);
                }

                let xd = self.fpr.lock_write_both(&mut self.a, fd, &fpr_nu, Reg::Rdx);
                self.a.movapd_rr(xd, Xmm::Xmm2);
                self.fpr.set_is_single(fd, true);
                if !self.can_defer_fprf() {
                    self.a.movq_rx(Reg::Rax, xd);
                }
                self.finish_fprf(fd, false);
                return LowerOutcome::Continue;
            }
            23 => {
                // ps_sel: lane i = (a[i] >= 0.0) ? c[i] : b[i] (NaN -> b[i]).
                self.before_non_fprf_write(fd);
                let xa = self.fpr.lock_read(&mut self.a, fa, &fpr_nu, Reg::Rdx);
                let xb = self.fpr.lock_read(&mut self.a, fb, &fpr_nu, Reg::Rdx);
                let xc = self.fpr.lock_read(&mut self.a, fc, &fpr_nu, Reg::Rdx);

                self.a.pxor_self(Xmm::Xmm3);
                // Lane 0 -> Xmm0
                self.a.movsd_rr(Xmm::Xmm0, xb);
                let pick_b0 = self.a.label();
                self.a.ucomisd(xa, Xmm::Xmm3);
                self.a.jcc(Cc::P, pick_b0);
                self.a.jcc(Cc::B, pick_b0);
                self.a.movsd_rr(Xmm::Xmm0, xc);
                self.a.bind(pick_b0);

                // Lane 1 -> Xmm1
                self.a.movhlps(Xmm::Xmm2, xa);
                self.a.movhlps(Xmm::Xmm1, xb);
                let pick_b1 = self.a.label();
                self.a.ucomisd(Xmm::Xmm2, Xmm::Xmm3);
                self.a.jcc(Cc::P, pick_b1);
                self.a.jcc(Cc::B, pick_b1);
                self.a.movhlps(Xmm::Xmm1, xc);
                self.a.bind(pick_b1);

                let xd = self.fpr.lock_write_both(&mut self.a, fd, &fpr_nu, Reg::Rdx);
                self.a.movapd_rr(xd, Xmm::Xmm0);
                self.a.unpcklpd(xd, Xmm::Xmm1);
                let both_single = self.fpr.is_single(fb) && self.fpr.is_single(fc);
                self.fpr.set_is_single(fd, both_single);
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
                    self.fpr.set_is_single(fd, self.fpr.is_single(fb));
                }
                LowerOutcome::Continue
            }
            40 | 136 | 264 => {
                // ps_neg, ps_nabs, ps_abs (single-instruction SSE2 sign-bit op via FP_CONSTS!)
                self.before_non_fprf_write(fd);
                let sub = decode::subop10(inst);
                let xb = self.fpr.lock_read(&mut self.a, fb, &fpr_nu, Reg::Rdx);
                let xd = self.fpr.lock_write_both(&mut self.a, fd, &fpr_nu, Reg::Rdx);
                if xd != xb {
                    self.a.movapd_rr(xd, xb);
                }
                self.a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, fp_consts_ptr) as i32);
                match sub {
                    40 => self.a.xorpd_xm(xd, Reg::Rdx, offset_of!(FpConsts, sign_mask) as i32),
                    136 => self.a.orpd_xm(xd, Reg::Rdx, offset_of!(FpConsts, sign_mask) as i32),
                    _ => self.a.andpd_xm(xd, Reg::Rdx, offset_of!(FpConsts, abs_mask) as i32),
                }
                self.fpr.set_is_single(fd, self.fpr.is_single(fb));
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
                if fd == fb && fd != fa {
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
                self.fpr.set_is_single(fd, both_single);
                LowerOutcome::Continue
            }
            _ => LowerOutcome::Fallback,
        }
    }

    /// Vectorized SSE2 guard for both pre-rounding `f64` lanes in `Xmm0`, placing
    /// the bit-exact rounded `f32`-widened-to-`f64` result (including branchless
    /// `FPSCR.NI == 1` FTZ!) into `Xmm2`. Clobbers `Xmm0`, `Xmm1`, `Xmm3`, `Rax`, `Rcx`, `Rdx`.
    fn emit_guard_ps_both_lanes(&mut self, slow_lbl: Label, check_halfway_tie: bool) {
        self.a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, fp_consts_ptr) as i32);
        // Check both lanes are finite and strictly below f32 overflow (`|x| < max_norm_f32`).
        self.a.movapd_rr(Xmm::Xmm1, Xmm::Xmm0);
        self.a.andpd_xm(Xmm::Xmm1, Reg::Rdx, offset_of!(FpConsts, abs_mask) as i32);
        self.a.cmppd_xm(Xmm::Xmm1, Reg::Rdx, offset_of!(FpConsts, max_norm_f32) as i32, 1);
        self.a.movmskpd(Reg::Rax, Xmm::Xmm1);
        self.a.cmp32_ri(Reg::Rax, 3);
        self.a.jcc(Cc::Ne, slow_lbl);

        if check_halfway_tie {
            // Reject exact 29-bit halfway ties where double-rounding differs from single-rounding.
            self.a.movapd_rr(Xmm::Xmm3, Xmm::Xmm0);
            self.a.andpd_xm(Xmm::Xmm3, Reg::Rdx, offset_of!(FpConsts, mask_29bit) as i32);
            self.a.pcmpeqd_xm(Xmm::Xmm3, Reg::Rdx, offset_of!(FpConsts, half_29bit) as i32);
            self.a.movmskps(Reg::Rcx, Xmm::Xmm3);
            self.a.test32_ri(Reg::Rcx, 0b0101);
            self.a.jcc(Cc::Ne, slow_lbl);
        }

        self.a.cvtpd2ps(Xmm::Xmm2, Xmm::Xmm0);
        self.a.cvtps2pd(Xmm::Xmm2, Xmm::Xmm2);

        if self.cfg.fp_ni {
            // FPSCR.NI == 1: branchless SSE2 flush-to-zero using Gekko's tininess-before-rounding
            // rule (`|raw| < 2^-126` in `Xmm0`), preserving +/-0.0 and subnormal sign bits!
            self.a.movapd_rr(Xmm::Xmm3, Xmm::Xmm0);
            self.a.andpd_xm(Xmm::Xmm3, Reg::Rdx, offset_of!(FpConsts, abs_mask) as i32);
            self.a.cmppd_xm(Xmm::Xmm3, Reg::Rdx, offset_of!(FpConsts, min_norm_f32) as i32, 5);
            self.a.orpd_xm(Xmm::Xmm3, Reg::Rdx, offset_of!(FpConsts, sign_mask) as i32);
            self.a.andpd(Xmm::Xmm2, Xmm::Xmm3);
        } else {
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

        self.a.movsd_rr(Xmm::Xmm0, xa);
        match op5 {
            21 => self.a.addsd(Xmm::Xmm0, x_op2),
            20 => self.a.subsd(Xmm::Xmm0, x_op2),
            25 => {
                if !self.fpr.is_single(fc) {
                    self.a.movq_rx(Reg::Rax, x_op2);
                    self.a.test32_ri(Reg::Rax, 0x1FFF_FFFF);
                    self.a.jcc(Cc::Ne, slow_lbl);
                }
                self.a.mulsd(Xmm::Xmm0, x_op2);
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
            28..=31 => {
                if !self.fpr.is_single(fc) {
                    self.a.movq_rx(Reg::Rax, x_op2);
                    self.a.test32_ri(Reg::Rax, 0x1FFF_FFFF);
                    self.a.jcc(Cc::Ne, slow_lbl);
                }
                let xb = x_add.expect("fma addend");
                if matches!(op5, 29 | 31) {
                    self.a.vfmadd213sd(Xmm::Xmm0, x_op2, xb);
                } else {
                    self.a.vfmsub213sd(Xmm::Xmm0, x_op2, xb);
                }
            }
            _ => unreachable!(),
        }

        // Vectorized SSE2 scalar single guard in `Xmm0` -> rounded `f32`-widened-to-`f64` in `Xmm1`.
        self.a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, fp_consts_ptr) as i32);
        self.a.movsd_rr(Xmm::Xmm2, Xmm::Xmm0);
        self.a.andpd_xm(Xmm::Xmm2, Reg::Rdx, offset_of!(FpConsts, abs_mask) as i32);
        self.a.cmpsd_xm(Xmm::Xmm2, Reg::Rdx, offset_of!(FpConsts, max_norm_f32) as i32, 1);
        self.a.movmskpd(Reg::Rax, Xmm::Xmm2);
        self.a.test32_ri(Reg::Rax, 1);
        self.a.jcc(Cc::E, slow_lbl);

        if is_fma {
            self.a.movsd_rr(Xmm::Xmm3, Xmm::Xmm0);
            self.a.andpd_xm(Xmm::Xmm3, Reg::Rdx, offset_of!(FpConsts, mask_29bit) as i32);
            self.a.pcmpeqd_xm(Xmm::Xmm3, Reg::Rdx, offset_of!(FpConsts, half_29bit) as i32);
            self.a.movmskps(Reg::Rcx, Xmm::Xmm3);
            self.a.test32_ri(Reg::Rcx, 1);
            self.a.jcc(Cc::Ne, slow_lbl);
        }

        self.a.cvtsd2ss(Xmm::Xmm1, Xmm::Xmm0);
        self.a.cvtss2sd(Xmm::Xmm1, Xmm::Xmm1);

        if op5 == 29 {
            // `fmadds` sets FI/FR/XX/FX and raises UX on subnormal; keep exact subnormal fallback.
            self.a.movq_rx(Reg::Rcx, Xmm::Xmm1);
            self.a.add64_rr(Reg::Rcx, Reg::Rcx);
            let not_sub = self.a.label();
            self.a.jcc(Cc::E, not_sub);
            self.a.shr64_ri(Reg::Rcx, 53);
            self.a.cmp32_ri(Reg::Rcx, 897);
            self.a.jcc(Cc::B, slow_lbl);
            self.a.bind(not_sub);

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
            // FPSCR.NI == 1: branchless SSE2 flush-to-zero using tininess-before-rounding (`Xmm0`).
            self.a.movsd_rr(Xmm::Xmm3, Xmm::Xmm0);
            self.a.andpd_xm(Xmm::Xmm3, Reg::Rdx, offset_of!(FpConsts, abs_mask) as i32);
            self.a.cmpsd_xm(Xmm::Xmm3, Reg::Rdx, offset_of!(FpConsts, min_norm_f32) as i32, 5);
            self.a.orpd_xm(Xmm::Xmm3, Reg::Rdx, offset_of!(FpConsts, sign_mask) as i32);
            self.a.andpd(Xmm::Xmm1, Xmm::Xmm3);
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
            self.a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, fp_consts_ptr) as i32);
            self.a.xorpd_xm(Xmm::Xmm1, Reg::Rdx, offset_of!(FpConsts, sign_mask) as i32);
        }
        let xd = self.fpr.lock_write_both(&mut self.a, fd, &fpr_nu, Reg::Rdx);
        self.a.movapd_rr(xd, Xmm::Xmm1);
        self.a.unpcklpd(xd, xd);
        self.fpr.set_is_single(fd, true);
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
            18 | 20 | 21 | 25 if self.cfg.fp_arith_fast => {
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
            28..=31 if self.cfg.fp_arith_fast && self.cfg.has_fma => {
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
                    self.a.mov64_rm(
                        Reg::Rdx,
                        Reg::Rbp,
                        offset_of!(JitContext, fp_consts_ptr) as i32,
                    );
                    self.a.xorpd_xm(Xmm::Xmm0, Reg::Rdx, offset_of!(FpConsts, sign_mask) as i32);
                    self.a.movq_rx(Reg::Rax, Xmm::Xmm0);
                }
                let xd = self.fpr.lock_read_write(&mut self.a, fd, &fpr_nu, Reg::Rdx);
                self.a.movsd_rr(xd, Xmm::Xmm0);
                self.fpr.set_is_single(fd, false);
                self.finish_fprf(fd, false);
                return LowerOutcome::Continue;
            }
            26 if self.cfg.fp_arith_fast => {
                // frsqrte
                let xb = self.fpr.lock_read(&mut self.a, fb, &fpr_nu, Reg::Rdx);
                let slow_lbl = self.make_slow_exit(pc, prior_cycles);
                self.a.movq_rx(Reg::Rax, xb);
                self.emit_approx_rsqrt_normal(slow_lbl);
                self.a.movq_xr(Xmm::Xmm0, Reg::Rax);
                let xd = self.fpr.lock_read_write(&mut self.a, fd, &fpr_nu, Reg::Rdx);
                self.a.movsd_rr(xd, Xmm::Xmm0);
                self.fpr.set_is_single(fd, false);
                self.finish_fprf(fd, false);
                return LowerOutcome::Continue;
            }
            23 => {
                // fsel: fd.ps0 = (fa.ps0 >= -0.0) ? fc.ps0 : fb.ps0 (preserves fd.ps1)
                self.before_non_fprf_write(fd);
                let xa = self.fpr.lock_read(&mut self.a, fa, &fpr_nu, Reg::Rdx);
                let xb = self.fpr.lock_read(&mut self.a, fb, &fpr_nu, Reg::Rdx);
                let xc = self.fpr.lock_read(&mut self.a, fc, &fpr_nu, Reg::Rdx);
                self.a.pxor_self(Xmm::Xmm3);
                self.a.movsd_rr(Xmm::Xmm0, xb);
                let pick_b = self.a.label();
                self.a.ucomisd(xa, Xmm::Xmm3);
                self.a.jcc(Cc::P, pick_b);
                self.a.jcc(Cc::B, pick_b);
                self.a.movsd_rr(Xmm::Xmm0, xc);
                self.a.bind(pick_b);
                let xd = self.fpr.lock_read_write(&mut self.a, fd, &fpr_nu, Reg::Rdx);
                self.a.movsd_rr(xd, Xmm::Xmm0);
                self.fpr.set_is_single(fd, false);
                return LowerOutcome::Continue;
            }
            _ => {}
        }

        match decode::subop10(inst) {
            12 if self.cfg.fp_arith_fast => {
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
            15 if self.cfg.fp_arith_fast => {
                // fctiwz (preserves fd.ps1!)
                self.before_non_fprf_write(fd);
                let xb = self.fpr.lock_read(&mut self.a, fb, &fpr_nu, Reg::Rdx);
                let slow_lbl = self.make_slow_exit(pc, prior_cycles);
                self.a.movsd_rr(Xmm::Xmm0, xb);
                self.a.cvttsd2si32(Reg::Rax, Xmm::Xmm0);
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
                self.a.movq_rx(Reg::Rcx, Xmm::Xmm0);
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
                self.a.movsd_rr(Xmm::Xmm0, xb);
                self.a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, fp_consts_ptr) as i32);
                match sub {
                    40 => {
                        self.a.xorpd_xm(Xmm::Xmm0, Reg::Rdx, offset_of!(FpConsts, sign_mask) as i32)
                    }
                    136 => {
                        self.a.orpd_xm(Xmm::Xmm0, Reg::Rdx, offset_of!(FpConsts, sign_mask) as i32)
                    }
                    _ => {
                        self.a.andpd_xm(Xmm::Xmm0, Reg::Rdx, offset_of!(FpConsts, abs_mask) as i32)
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
