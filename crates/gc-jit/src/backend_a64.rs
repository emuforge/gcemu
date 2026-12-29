//! Native AArch64 (+ NEON Paired Singles) Gekko basic-block compiler and
//! AAPCS64 trampoline emitter (Linux/Android/macOS `MAP_JIT`/Windows ARM64).
//!
//! The lowering mirrors `backend_x64` instruction for instruction (so both
//! backends stay bit-exact with `gc-cpu`'s interpreter), but uses native ARM64
//! selection: a 17-GPR / 24-V-register basic-block cache (`regcache_a64`),
//! 3-operand ALU with shifted operands, single-instruction `ubfm`/`bfm`/`extr`
//! rotate-masks, `rev`/`rev16` byte swaps, `adds`/`adcs`/`subs` + `cset`/`csel`
//! flags and carries, `cmp` + `b.cond` compare/branch fusion, `b rel26` direct
//! block chaining, a `bl`/`ret` hardware return-stack for `bl`/`blr`, inline
//! direct-mapped dispatch, and hardware fastmem (`ldr wD, [x21, wEA, uxtw]`)
//! with `SIGSEGV`/`SIGBUS` fault redirection to out-of-line MMIO/WGP/SMC stubs.
//!
//! Register map: `X19` = `&mut JitContext`, `X20` = `Gekko::gpr`, `X21` =
//! fastmem base, `X22` = signed downcount (`limit - cycles`), `X23` =
//! `Gekko::fpr`; `X0..=X3`, `X16`, `X17` scratch; `X18` never touched.

use core::mem::offset_of;

use gc_cpu::decode;
use gc_cpu::regs::{cr_bits, fpscr_bits, hid0_bits, msr_bits, spr};

use crate::a64::{Asm64, Cond, Label64, Reg64, Shift, VReg};
use crate::analyze::{BlockAnalysis, MAX_BLOCK_INSNS, can_fuse_cr_branch};
use crate::context::{DispatchEntry, JitContext, exit_reason};
use crate::regcache_a64::{
    FPR_POOL, FprCache, GPR_POOL_CALLER_SAVED, GprCache, R_CTX, R_DC, R_FPR, R_GPR, R_MEM,
    RegFlushSnapshot,
};

/// Maximum Gekko instructions compiled into a single AArch64 basic block.
pub const MAX_BLOCK_INSNS_A64: usize = MAX_BLOCK_INSNS;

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

/// Compilation options derived from CPU mode registers (`MSR`, `HID2`, `FPSCR`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct A64Config {
    /// Active compilation mode tag (matches `DispatchEntry::mode`).
    pub mode: u32,
    /// MEM1 fast-path translation mode (`0` = off, `1` = physical, `2` = GC BAT).
    pub fast_mem1_mode: u32,
    /// Size of MEM1 backing RAM in bytes.
    pub mem1_len: u32,
    /// `true` when the 4 GiB hardware `FastmemArena` (`X21 = arena_base`) is active.
    pub use_fastmem: bool,
    /// `true` when `MSR.PR == 0`.
    pub supervisor: bool,
    /// `true` when `MSR.LE == 0`.
    pub big_endian: bool,
    /// `true` when `MSR.FP == 1`.
    pub fp_enabled: bool,
    /// `true` when `MSR.FP == 1`, `FPSCR.RN == 0`, and `MSR.FE0/FE1 == 0`.
    pub fp_arith_fast: bool,
    /// `true` when `FPSCR.NI == 1`.
    pub fp_ni: bool,
    /// `true` when `MSR.FP == 1 && HID2.PSE == 1`.
    pub ps_enabled: bool,
    /// `true` when `ps_enabled && HID2.LSQE == 1`.
    pub psq_enabled: bool,
    /// `true` when `GQR0 == 0`.
    pub gqr0_is_zero: bool,
    /// `true` when `XER.SO == 0`.
    pub xer_so_zero: bool,
}

impl A64Config {
    /// Minimal configuration used by emitter-level unit tests.
    #[cfg(test)]
    #[must_use]
    pub const fn basic(supervisor: bool, fp_enabled: bool, ps_enabled: bool) -> Self {
        Self {
            mode: 0,
            fast_mem1_mode: 0,
            mem1_len: 0,
            use_fastmem: false,
            supervisor,
            big_endian: true,
            fp_enabled,
            fp_arith_fast: false,
            fp_ni: false,
            ps_enabled,
            psq_enabled: false,
            gqr0_is_zero: false,
            xer_so_zero: false,
        }
    }
}

/// Resolved hardware-fastmem fault site inside a compiled AArch64 block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FastmemSiteA64 {
    /// Byte offset of the faulting 4-byte load/store instruction.
    pub fault_offset: usize,
    /// Byte offset of the out-of-line recovery stub inside the same block.
    pub stub_offset: usize,
    /// `true` for stores, `false` for loads.
    pub is_store: bool,
}

/// Patchable direct-branch slot: `(patch_off, fallback_off, target_pc, is_call)`.
pub type BranchPatchA64 = (usize, usize, u32, bool);

/// Compiled AArch64 block.
#[derive(Debug)]
#[allow(dead_code)]
pub struct CompiledA64Block {
    /// Emitted 32-bit little-endian AArch64 instruction words.
    pub words: Vec<u32>,
    /// Little-endian machine-code bytes matching `words`.
    pub code: Vec<u8>,
    /// Number of Gekko instructions lowered natively in this block.
    pub insn_count: u32,
    /// Total Gekko cycles accounted by this block.
    pub cycles: u32,
    /// Patchable `b`/`bl rel26` direct-branch exits.
    pub branch_patches: Vec<BranchPatchA64>,
    /// Hardware fastmem fault sites.
    pub fastmem_sites: Vec<FastmemSiteA64>,
    /// `true` if this block is an unconditional `b .` or proven idle poll loop.
    pub is_self_spin: bool,
}

/// Offsets of the permanent AArch64 trampolines inside one code buffer.
#[derive(Clone, Copy, Debug)]
pub struct A64TrampolineOffsets {
    /// Shared exit epilogue.
    pub exit: usize,
    /// Direct-mapped dispatch stub (target PC in `w0`).
    pub dispatch: usize,
    /// Uncompiled-target exit (target PC in `w0`).
    pub uncompiled: usize,
    /// MMIO / Locked-L1 / polymorphic MEM1 load helper.
    pub mmio_read: usize,
    /// MMIO / Locked-L1 store helper.
    pub mmio_write: usize,
    /// Level-2 `word_bitmap` SMC check helper.
    pub l2_smc: usize,
}

/// Emits `exit_reason = reason; pc = <w_pc or imm>; br exit_trampoline`.
fn emit_exit_imm(a: &mut Asm64, pc: u32, reason: u32) {
    a.mov_imm32(X16, pc);
    a.str32(X16, R_CTX, off!(pc));
    emit_exit_reason_tail(a, reason);
}

fn emit_exit_reg(a: &mut Asm64, pc_reg: Reg64, reason: u32) {
    a.str32(pc_reg, R_CTX, off!(pc));
    emit_exit_reason_tail(a, reason);
}

fn emit_exit_reason_tail(a: &mut Asm64, reason: u32) {
    if reason == 0 {
        a.str32(ZR, R_CTX, off!(exit_reason));
    } else {
        a.mov_imm32(X16, reason);
        a.str32(X16, R_CTX, off!(exit_reason));
    }
    a.ldr64(X16, R_CTX, off!(exit_trampoline));
    a.br(X16);
}

/// Subtracts a compile-time cycle count from the downcount (`X22`), setting flags.
fn emit_subs_downcount(a: &mut Asm64, cycles: u32) {
    if let Some((imm, sh)) = Asm64::addsub_imm_enc(u64::from(cycles)) {
        a.subs_imm(true, R_DC, R_DC, imm, sh);
    } else {
        a.mov_imm32(X16, cycles);
        a.subs_rs(true, R_DC, R_DC, X16, Shift::Lsl, 0);
    }
}

/// Saves caller-saved cached host registers (`X4..=X15`, `V8..=V31`) plus
/// `X29`/`X30`, calls `[x19 + fn_off]`, and restores them.
fn emit_c_call_preserving(a: &mut Asm64, fn_off: u32) {
    a.stp64_pre(Reg64::X29, Reg64::X30, Reg64::SP, -16);
    a.sub_imm(true, Reg64::SP, Reg64::SP, 480, false);
    for (i, pair) in GPR_POOL_CALLER_SAVED.chunks(2).enumerate() {
        a.stp64(pair[0], pair[1], Reg64::SP, (i as i32) * 16);
    }
    for (i, pair) in FPR_POOL.chunks(2).enumerate() {
        a.stp_q(pair[0], pair[1], Reg64::SP, 96 + (i as i32) * 32);
    }
    a.ldr64(X16, R_CTX, fn_off);
    a.blr(X16);
    for (i, pair) in FPR_POOL.chunks(2).enumerate() {
        a.ldp_q(pair[0], pair[1], Reg64::SP, 96 + (i as i32) * 32);
    }
    for (i, pair) in GPR_POOL_CALLER_SAVED.chunks(2).enumerate() {
        a.ldp64(pair[0], pair[1], Reg64::SP, (i as i32) * 16);
    }
    a.add_imm(true, Reg64::SP, Reg64::SP, 480, false);
    a.ldp64_post(Reg64::X29, Reg64::X30, Reg64::SP, 16);
}

/// Emits the permanent AAPCS64 trampolines (`enter`, `exit`, `dispatch`,
/// `uncompiled`, `mmio_read`, `mmio_write`, `l2_smc`).
#[must_use]
pub fn emit_a64_trampolines() -> (Vec<u8>, A64TrampolineOffsets) {
    let mut a = Asm64::new();
    let exit_lbl = a.label();

    // --- enter(ctx = x0, block = x1) ---
    a.stp64_pre(Reg64::X29, Reg64::X30, Reg64::SP, -160);
    a.mov_sp(Reg64::X29, Reg64::SP);
    a.stp64(Reg64::X19, Reg64::X20, Reg64::SP, 16);
    a.stp64(Reg64::X21, Reg64::X22, Reg64::SP, 32);
    a.stp64(Reg64::X23, Reg64::X24, Reg64::SP, 48);
    a.stp64(Reg64::X25, Reg64::X26, Reg64::SP, 64);
    a.stp64(Reg64::X27, Reg64::X28, Reg64::SP, 80);
    a.stp_d(VReg::V8, VReg::V9, Reg64::SP, 96);
    a.stp_d(VReg::V10, VReg::V11, Reg64::SP, 112);
    a.stp_d(VReg::V12, VReg::V13, Reg64::SP, 128);
    a.stp_d(VReg::V14, VReg::V15, Reg64::SP, 144);
    a.mov64(R_CTX, X0);
    a.ldr64(R_GPR, R_CTX, off!(gpr_ptr));
    a.ldr64(R_MEM, R_CTX, off!(fastmem_ptr));
    a.ldr64(R_FPR, R_CTX, off!(fpr_ptr));
    a.ldr64(R_DC, R_CTX, off!(limit));
    a.ldr64(X16, R_CTX, off!(cycles));
    a.sub64(R_DC, R_DC, X16);
    // 16-byte sentinel frame for the `bl`/`ret` return-stack optimization:
    // `[sp + 8] = u64::MAX` never matches any `(mode << 32) | pc` tag.
    a.movn(true, X16, 0, 0);
    a.stp64_pre(X16, X16, Reg64::SP, -16);
    a.mov_sp(X16, Reg64::SP);
    a.str64(X16, R_CTX, off!(saved_rsp));
    a.sub_imm(true, X16, X16, 1024, false);
    a.str64(X16, R_CTX, off!(min_rsp));
    a.br(X1);

    // --- exit ---
    let exit_off = a.byte_len();
    a.bind(exit_lbl);
    a.ldr64(X16, R_CTX, off!(saved_rsp));
    a.add_imm(true, Reg64::SP, X16, 16, false);
    a.ldr64(X16, R_CTX, off!(limit));
    a.sub64(X16, X16, R_DC);
    a.str64(X16, R_CTX, off!(cycles));
    a.ldp_d(VReg::V14, VReg::V15, Reg64::SP, 144);
    a.ldp_d(VReg::V12, VReg::V13, Reg64::SP, 128);
    a.ldp_d(VReg::V10, VReg::V11, Reg64::SP, 112);
    a.ldp_d(VReg::V8, VReg::V9, Reg64::SP, 96);
    a.ldp64(Reg64::X27, Reg64::X28, Reg64::SP, 80);
    a.ldp64(Reg64::X25, Reg64::X26, Reg64::SP, 64);
    a.ldp64(Reg64::X23, Reg64::X24, Reg64::SP, 48);
    a.ldp64(Reg64::X21, Reg64::X22, Reg64::SP, 32);
    a.ldp64(Reg64::X19, Reg64::X20, Reg64::SP, 16);
    a.ldp64_post(Reg64::X29, Reg64::X30, Reg64::SP, 160);
    a.ret();

    // --- dispatch (target PC in w0) ---
    let dispatch_off = a.byte_len();
    let limit_lbl = a.label();
    let uncomp_lbl = a.label();
    a.subs_imm(true, ZR, R_DC, 0, false);
    a.b_cond(Cond::Le, limit_lbl);
    emit_dispatch_lookup(&mut a, uncomp_lbl);
    a.bind(limit_lbl);
    a.str32(X0, R_CTX, off!(pc));
    a.str32(ZR, R_CTX, off!(exit_reason));
    a.b(exit_lbl);

    // --- uncompiled (target PC in w0) ---
    let uncompiled_off = a.byte_len();
    a.bind(uncomp_lbl);
    a.str32(X0, R_CTX, off!(pc));
    a.mov_imm32(X1, exit_reason::UNCOMPILED);
    a.str32(X1, R_CTX, off!(exit_reason));
    a.b(exit_lbl);

    // --- mmio_read: w0 = raw ea, w1 = kind (1/2/4/6), w2 = prior_cycles ---
    // Out: w2 = 0 OK (w0 = value), 1 slow, 2 IRQ exit (x0 = val | cost << 32 | 1 << 63).
    // Clobbers x0..x3, x16, x17; preserves every cached register. Saves raw ea in smc_phys.
    let mmio_read_off = a.byte_len();
    {
        let not_mmio = a.label();
        let check_mem1 = a.label();
        let slow = a.label();
        let irq = a.label();
        let range_ok = a.label();
        let chk_real = a.label();
        let align_ok = a.label();
        let chk2 = a.label();

        a.str32(X0, R_CTX, off!(smc_phys));
        a.str32(X2, R_CTX, off!(mmio_val));
        a.ldr32(X16, R_CTX, off!(mmio_fast_ok));
        a.subs_imm(false, ZR, X16, 2, false);
        a.b_cond(Cond::Ne, chk_real);
        a.and32_const(X17, X0, 0xFFFF_8000, X3);
        a.mov_imm32(X3, 0xCC00_0000);
        a.cmp32(X17, X3);
        a.b_cond(Cond::Eq, range_ok);
        a.b(not_mmio);

        a.bind(chk_real);
        a.subs_imm(false, ZR, X16, 1, false);
        a.b_cond(Cond::Ne, not_mmio);
        a.and32_const(X17, X0, 0xFFFF_8000, X3);
        a.mov_imm32(X3, 0x0C00_0000);
        a.cmp32(X17, X3);
        a.b_cond(Cond::Ne, not_mmio);

        a.bind(range_ok);
        a.subs_imm(false, ZR, X1, 1, false);
        a.b_cond(Cond::Eq, align_ok);
        a.subs_imm(false, ZR, X1, 4, false);
        a.b_cond(Cond::Ne, chk2);
        a.tst32_const(X0, 3, X3);
        a.b_cond(Cond::Ne, slow);
        a.b(align_ok);
        a.bind(chk2);
        a.tst32_const(X0, 1, X3);
        a.b_cond(Cond::Ne, slow);

        a.bind(align_ok);
        // now = limit - downcount + prior_cycles
        a.ldr64(X3, R_CTX, off!(limit));
        a.sub64(X3, X3, R_DC);
        a.ldr32(X16, R_CTX, off!(mmio_val));
        a.add64(X3, X3, X16);
        a.mov32(X2, X1);
        a.ldr32(X1, R_CTX, off!(smc_phys));
        a.and32_const(X1, X1, 0x0FFF_FFFF, X16);
        a.mov64(X0, R_CTX);
        emit_c_call_preserving(&mut a, off!(mmio_read_fn));
        a.adds_imm(true, ZR, X0, 1, false); // cmn x0, #1
        a.b_cond(Cond::Eq, slow);
        a.tbnz(X0, 63, irq);
        a.lsr64_imm(X16, X0, 32);
        a.sub64(R_DC, R_DC, X16);
        a.mov32(X0, X0);
        a.mov32(X2, ZR);
        a.ret();

        a.bind(irq);
        a.mov_imm32(X2, 2);
        a.ret();

        // Locked L1 (`0xE000_0000..=0xE000_3FFF`).
        a.bind(not_mmio);
        a.ldr64(X16, R_CTX, off!(locked_l1_ptr));
        a.cbz(true, X16, check_mem1);
        a.and32_const(X17, X0, 0xFFFF_C000, X3);
        a.mov_imm32(X3, 0xE000_0000);
        a.cmp32(X17, X3);
        a.b_cond(Cond::Ne, check_mem1);
        {
            let l1_b = a.label();
            let l1_w = a.label();
            let h_done = a.label();
            a.subs_imm(false, ZR, X1, 4, false);
            a.b_cond(Cond::Eq, l1_w);
            a.subs_imm(false, ZR, X1, 1, false);
            a.b_cond(Cond::Eq, l1_b);
            a.tst32_const(X0, 1, X3);
            a.b_cond(Cond::Ne, slow);
            a.and32_const(X0, X0, 0x3FFF, X3);
            a.ldrh_uxtw(X0, X16, X0);
            a.rev16_32(X0, X0);
            a.subs_imm(false, ZR, X1, 6, false);
            a.b_cond(Cond::Ne, h_done);
            a.sxth32(X0, X0);
            a.bind(h_done);
            a.mov32(X2, ZR);
            a.ret();
            a.bind(l1_b);
            a.and32_const(X0, X0, 0x3FFF, X3);
            a.ldrb_uxtw(X0, X16, X0);
            a.mov32(X2, ZR);
            a.ret();
            a.bind(l1_w);
            a.tst32_const(X0, 3, X3);
            a.b_cond(Cond::Ne, slow);
            a.and32_const(X0, X0, 0x3FFF, X3);
            a.ldr32_uxtw(X0, X16, X0);
            a.rev32(X0, X0);
            a.mov32(X2, ZR);
            a.ret();
        }

        // Polymorphic MEM1 load on an already-backpatched site.
        a.bind(check_mem1);
        a.tbz(X0, 31, slow);
        a.and32_const(X17, X0, 0xBFFF_FFFF, X3);
        a.eor32_const(X17, X17, 0x8000_0000, X3);
        a.ldr32(X3, R_CTX, off!(mem1_len));
        a.ldr64(X16, R_CTX, off!(mem1_ptr));
        {
            let m_b = a.label();
            let m_w = a.label();
            let h_done = a.label();
            a.subs_imm(false, ZR, X1, 4, false);
            a.b_cond(Cond::Eq, m_w);
            a.subs_imm(false, ZR, X1, 1, false);
            a.b_cond(Cond::Eq, m_b);
            a.sub_imm(false, X3, X3, 1, false);
            a.cmp32(X17, X3);
            a.b_cond(Cond::Cs, slow);
            a.ldrh_uxtw(X0, X16, X17);
            a.rev16_32(X0, X0);
            a.subs_imm(false, ZR, X1, 6, false);
            a.b_cond(Cond::Ne, h_done);
            a.sxth32(X0, X0);
            a.bind(h_done);
            a.mov32(X2, ZR);
            a.ret();
            a.bind(m_b);
            a.cmp32(X17, X3);
            a.b_cond(Cond::Cs, slow);
            a.ldrb_uxtw(X0, X16, X17);
            a.mov32(X2, ZR);
            a.ret();
            a.bind(m_w);
            a.sub_imm(false, X3, X3, 3, false);
            a.cmp32(X17, X3);
            a.b_cond(Cond::Cs, slow);
            a.ldr32_uxtw(X0, X16, X17);
            a.rev32(X0, X0);
            a.mov32(X2, ZR);
            a.ret();
        }

        a.bind(slow);
        a.mov_imm32(X2, 1);
        a.ret();
    }

    // --- mmio_write: w0 = raw ea, [ctx.mmio_val] = value, w1 = size (1/2/4), w2 = prior ---
    // Out: w2 = 0 OK, 1 slow, 2 IRQ exit (x0 = cost | 1 << 63). Saves raw ea in smc_phys.
    let mmio_write_off = a.byte_len();
    {
        let not_l1 = a.label();
        let slow = a.label();
        let irq = a.label();
        let chk_real = a.label();
        let range_ok = a.label();
        let align_ok = a.label();
        let chk2 = a.label();

        a.str32(X0, R_CTX, off!(smc_phys));
        a.ldr64(X16, R_CTX, off!(locked_l1_ptr));
        a.cbz(true, X16, not_l1);
        a.and32_const(X17, X0, 0xFFFF_C000, X3);
        a.mov_imm32(X3, 0xE000_0000);
        a.cmp32(X17, X3);
        a.b_cond(Cond::Ne, not_l1);
        {
            let l1_b = a.label();
            let l1_w = a.label();
            a.subs_imm(false, ZR, X1, 4, false);
            a.b_cond(Cond::Eq, l1_w);
            a.subs_imm(false, ZR, X1, 1, false);
            a.b_cond(Cond::Eq, l1_b);
            a.tst32_const(X0, 1, X3);
            a.b_cond(Cond::Ne, slow);
            a.and32_const(X0, X0, 0x3FFF, X3);
            a.ldr32(X17, R_CTX, off!(mmio_val));
            a.rev16_32(X17, X17);
            a.strh_uxtw(X17, X16, X0);
            a.mov32(X2, ZR);
            a.ret();
            a.bind(l1_b);
            a.and32_const(X0, X0, 0x3FFF, X3);
            a.ldr32(X17, R_CTX, off!(mmio_val));
            a.strb_uxtw(X17, X16, X0);
            a.mov32(X2, ZR);
            a.ret();
            a.bind(l1_w);
            a.tst32_const(X0, 3, X3);
            a.b_cond(Cond::Ne, slow);
            a.and32_const(X0, X0, 0x3FFF, X3);
            a.ldr32(X17, R_CTX, off!(mmio_val));
            a.rev32(X17, X17);
            a.str32_uxtw(X17, X16, X0);
            a.mov32(X2, ZR);
            a.ret();
        }

        a.bind(not_l1);
        a.ldr32(X16, R_CTX, off!(mmio_fast_ok));
        a.subs_imm(false, ZR, X16, 2, false);
        a.b_cond(Cond::Ne, chk_real);
        a.and32_const(X17, X0, 0xFFFF_8000, X3);
        a.mov_imm32(X3, 0xCC00_0000);
        a.cmp32(X17, X3);
        a.b_cond(Cond::Eq, range_ok);
        a.b(slow);
        a.bind(chk_real);
        a.subs_imm(false, ZR, X16, 1, false);
        a.b_cond(Cond::Ne, slow);
        a.and32_const(X17, X0, 0xFFFF_8000, X3);
        a.mov_imm32(X3, 0x0C00_0000);
        a.cmp32(X17, X3);
        a.b_cond(Cond::Ne, slow);

        a.bind(range_ok);
        a.subs_imm(false, ZR, X1, 1, false);
        a.b_cond(Cond::Eq, align_ok);
        a.subs_imm(false, ZR, X1, 4, false);
        a.b_cond(Cond::Ne, chk2);
        a.tst32_const(X0, 3, X3);
        a.b_cond(Cond::Ne, slow);
        a.b(align_ok);
        a.bind(chk2);
        a.tst32_const(X0, 1, X3);
        a.b_cond(Cond::Ne, slow);

        a.bind(align_ok);
        a.ldr64(X3, R_CTX, off!(limit));
        a.sub64(X3, X3, R_DC);
        a.add_rs(true, X3, X3, X2, Shift::Lsl, 0);
        a.mov32(X2, X1);
        a.and32_const(X1, X0, 0x0FFF_FFFF, X16);
        a.mov64(X0, R_CTX);
        emit_c_call_preserving(&mut a, off!(mmio_write_fn));
        a.adds_imm(true, ZR, X0, 1, false);
        a.b_cond(Cond::Eq, slow);
        a.tbnz(X0, 63, irq);
        a.sub64(R_DC, R_DC, X0);
        a.mov32(X2, ZR);
        a.ret();
        a.bind(irq);
        a.mov_imm32(X2, 2);
        a.ret();
        a.bind(slow);
        a.mov_imm32(X2, 1);
        a.ret();
    }

    // --- l2_smc: w1 = phys, w2 = size (1/2/4/8) ---
    // Out: w0 = 0 clean (w1 preserved), 1 SMC hit (w1 = hit word phys). Clobbers x0, x3, x16, x17.
    let l2_smc_off = a.byte_len();
    {
        let hit = a.label();
        let miss = a.label();
        let check_end = a.label();
        a.ldr64(X16, R_CTX, off!(word_bitmap_ptr));
        // Tests the code bit of the word containing `phys` and leaves the aligned
        // word address in `w3` (clobbers x0, x17).
        let emit_check = |a: &mut Asm64, phys: Reg64, hit: Label64| {
            a.lsr32_imm(X17, phys, 8);
            a.ldr64_rr_lsl3(X17, X16, X17);
            a.lsr32_imm(X0, phys, 2);
            a.lsrv(true, X17, X17, X0);
            a.and32_const(X3, phys, !3, X0);
            a.tbnz(X17, 0, hit);
        };
        emit_check(&mut a, X1, hit);
        a.subs_imm(false, ZR, X2, 1, false);
        a.b_cond(Cond::Eq, miss);
        a.subs_imm(false, ZR, X2, 8, false);
        a.b_cond(Cond::Cc, check_end);
        a.add_imm(false, X3, X1, 4, false);
        emit_check(&mut a, X3, hit);
        a.bind(check_end);
        a.add32(X3, X1, X2);
        a.sub_imm(false, X3, X3, 1, false);
        emit_check(&mut a, X3, hit);
        a.bind(miss);
        a.mov32(X0, ZR);
        a.ret();
        a.bind(hit);
        a.mov32(X1, X3);
        a.mov_imm32(X0, 1);
        a.ret();
    }

    a.finish();
    (
        a.to_le_bytes(),
        A64TrampolineOffsets {
            exit: exit_off,
            dispatch: dispatch_off,
            uncompiled: uncompiled_off,
            mmio_read: mmio_read_off,
            mmio_write: mmio_write_off,
            l2_smc: l2_smc_off,
        },
    )
}

/// Emits the direct-mapped dispatch lookup for target PC in `w0` (clobbers x1..x3, x16):
/// jumps to the cached block or falls through to `miss`.
fn emit_dispatch_lookup(a: &mut Asm64, miss: Label64) {
    a.ubfx(false, X1, X0, 2, 18);
    a.ldr64(X2, R_CTX, off!(dispatch_ptr));
    a.add_rs(true, X2, X2, X1, Shift::Lsl, 4);
    a.ldr64(X3, X2, offset_of!(DispatchEntry, pc) as u32);
    a.ldr32(X16, R_CTX, off!(mode));
    a.orr_rs(true, X16, X0, X16, Shift::Lsl, 32);
    a.cmp64(X3, X16);
    a.b_cond(Cond::Ne, miss);
    a.ldr64(X16, X2, offset_of!(DispatchEntry, code) as u32);
    a.br(X16);
}

/// Deferred out-of-line slow exit (`INTERP_STEP`, or `SMC` with phys in `w1`).
pub(crate) struct SlowExit {
    pub label: Label64,
    pub pc: u32,
    pub prior_cycles: u32,
    pub is_smc: bool,
    pub snap: RegFlushSnapshot,
}

/// Deferred out-of-line Level-2 `word_bitmap` check (phys in `w1`).
pub(crate) struct SmcL2Check {
    pub check_label: Label64,
    pub resume_label: Label64,
    pub smc_exit_label: Label64,
    pub size: u32,
}

/// Captured location of a GPR value for returning out-of-line stubs.
#[derive(Clone, Copy)]
pub(crate) enum GprSrc {
    Reg(Reg64),
    Imm(u32),
    Mem(usize),
}

/// Captured location of an FPR value for returning out-of-line stubs.
#[derive(Clone, Copy)]
pub(crate) enum FprSrc {
    V(VReg),
    Mem(usize),
}

/// Payload written by a store stub (WGP staging / canonical MEM1 on mixed pages).
#[derive(Clone, Copy)]
pub(crate) enum StoreStubKind {
    Int { size: u32, byte_reversed: bool, src: GprSrc },
    Stfs { src: FprSrc },
    Stfd { src: FprSrc },
    Stfiwx { src: FprSrc },
    PsqF32 { src: FprSrc, scalar: bool },
}

impl StoreStubKind {
    pub(crate) const fn size(self) -> u32 {
        match self {
            Self::Int { size, .. } => size,
            Self::Stfs { .. } | Self::Stfiwx { .. } => 4,
            Self::Stfd { .. } => 8,
            Self::PsqF32 { scalar, .. } => {
                if scalar {
                    4
                } else {
                    8
                }
            }
        }
    }
}

/// Software-fastmem Write Gather Pipe staging stub (raw ea in `w0`).
pub(crate) struct WgpStoreStub {
    pub wgp_label: Label64,
    pub resume_label: Label64,
    pub slow_label: Label64,
    pub pc: u32,
    pub prior_cycles: u32,
    pub cost: u32,
    pub update: bool,
    pub ra: usize,
    pub kind: StoreStubKind,
    pub snap: RegFlushSnapshot,
}

/// `mtmsr` mode/IRQ-change exit (new MSR in `w0`).
pub(crate) struct MtmsrExit {
    pub label: Label64,
    pub pc: u32,
    pub prior_cycles: u32,
    pub cost: u32,
    pub snap: RegFlushSnapshot,
}

/// `sync` / `eieio` WGP flush exit.
pub(crate) struct WgpSyncFlush {
    pub label: Label64,
    pub pc: u32,
    pub prior_cycles: u32,
    pub cost: u32,
    pub snap: RegFlushSnapshot,
}

/// Hardware-fastmem integer load fault stub.
pub(crate) struct FastmemLoadStub {
    pub stub_label: Label64,
    pub resume_label: Label64,
    pub slow_label: Label64,
    pub pc: u32,
    pub prior_cycles: u32,
    pub cost: u32,
    pub size: u32,
    pub signed_half: bool,
    pub rd: usize,
    pub r_rd: Reg64,
    pub update: bool,
    pub ra: usize,
    pub ea_reg: Reg64,
    pub snap: RegFlushSnapshot,
}

/// Hardware-fastmem store fault stub.
pub(crate) struct FastmemStoreStub {
    pub stub_label: Label64,
    pub resume_label: Label64,
    pub slow_label: Label64,
    pub smc_exit_label: Label64,
    pub pc: u32,
    pub prior_cycles: u32,
    pub cost: u32,
    pub update: bool,
    pub ra: usize,
    pub can_be_mmio_or_wgp: bool,
    pub ea_reg: Reg64,
    pub kind: StoreStubKind,
    pub snap: RegFlushSnapshot,
}

/// Unresolved fastmem fault site collected during block emission.
pub(crate) struct PendingFastmemSite {
    pub fault_word: usize,
    pub stub_label: Label64,
    pub is_store: bool,
}

struct UncompiledExit {
    label: Label64,
    target_pc: u32,
}

struct PatchRec {
    word: usize,
    fallback: Label64,
    target_pc: u32,
    is_call: bool,
}

/// Returns `true` if `body` (1..=8 instructions preceding a conditional self-loop
/// `bc` back to the block start) is statically proven side-effect-free and idempotent.
fn is_idempotent_poll_loop(body: &[u32]) -> bool {
    if body.is_empty() || body.len() > 8 {
        return false;
    }
    let mut written_gprs = 0u32;
    let mut read_before_write = 0u32;
    let mark_read = |r: usize, written: u32, rbw: &mut u32| {
        let bit = 1u32 << r;
        if (written & bit) == 0 {
            *rbw |= bit;
        }
    };
    for &inst in body {
        match decode::opcd(inst) {
            32 | 34 | 40 | 42 | 14 | 15 => {
                let ra = decode::ra(inst);
                if ra != 0 {
                    mark_read(ra, written_gprs, &mut read_before_write);
                }
                written_gprs |= 1u32 << decode::rd(inst);
            }
            21 | 24..=29 => {
                mark_read(decode::rs(inst), written_gprs, &mut read_before_write);
                written_gprs |= 1u32 << decode::ra(inst);
            }
            10 | 11 => mark_read(decode::ra(inst), written_gprs, &mut read_before_write),
            19 if decode::subop10(inst) == 150 => {}
            31 => match decode::subop10(inst) {
                0 | 32 => {
                    mark_read(decode::ra(inst), written_gprs, &mut read_before_write);
                    mark_read(decode::rb(inst), written_gprs, &mut read_before_write);
                }
                28 | 60 | 444 | 412 | 316 | 476 | 124 | 284 => {
                    mark_read(decode::rs(inst), written_gprs, &mut read_before_write);
                    mark_read(decode::rb(inst), written_gprs, &mut read_before_write);
                    written_gprs |= 1u32 << decode::ra(inst);
                }
                23 | 87 | 279 | 343 => {
                    let ra = decode::ra(inst);
                    if ra != 0 {
                        mark_read(ra, written_gprs, &mut read_before_write);
                    }
                    mark_read(decode::rb(inst), written_gprs, &mut read_before_write);
                    written_gprs |= 1u32 << decode::rd(inst);
                }
                246 | 278 | 598 | 854 => {}
                _ => return false,
            },
            _ => return false,
        }
    }
    (written_gprs & read_before_write) == 0
}

pub(crate) enum LowerOutcome {
    Continue,
    Terminated,
    Fallback,
}

/// Per-block AArch64 compiler state.
pub(crate) struct BlockCompiler {
    pub(crate) a: Asm64,
    pub(crate) start_pc: u32,
    pub(crate) cfg: A64Config,
    pub(crate) analysis: BlockAnalysis,
    pub(crate) gpr: GprCache,
    pub(crate) fpr: FprCache,
    pub(crate) cur_idx: usize,
    pub(crate) deferred_fprf: Option<(u8, bool)>,
    pub(crate) entry_label: Label64,
    pub(crate) slow_exits: Vec<SlowExit>,
    pub(crate) smc_l2_checks: Vec<SmcL2Check>,
    pub(crate) wgp_stubs: Vec<WgpStoreStub>,
    pub(crate) wgp_sync_flushes: Vec<WgpSyncFlush>,
    pub(crate) mtmsr_exits: Vec<MtmsrExit>,
    pub(crate) fastmem_load_stubs: Vec<FastmemLoadStub>,
    pub(crate) fastmem_store_stubs: Vec<FastmemStoreStub>,
    pub(crate) pending_fastmem_sites: Vec<PendingFastmemSite>,
    pub(crate) fp_stubs: crate::backend_a64_fp::FpStubs,
    pub(crate) fpmem_stubs: crate::backend_a64_fpmem::FpMemStubs,
    uncompiled_exits: Vec<UncompiledExit>,
    limit_exits: Vec<(Label64, u32)>,
    indirect_limit_lbl: Option<Label64>,
    indirect_uncomp_lbl: Option<Label64>,
    patches: Vec<PatchRec>,
    is_self_spin: bool,
}

/// Compiles a Gekko basic block starting at `start_pc` into native AArch64 code.
///
/// Returns `None` if the very first instruction requires interpreter fallback.
#[must_use]
pub fn compile_block_a64(start_pc: u32, insts: &[u32], cfg: A64Config) -> Option<CompiledA64Block> {
    let slice = &insts[..insts.len().min(MAX_BLOCK_INSNS_A64)];
    let analysis = BlockAnalysis::analyze(slice);
    let mut a = Asm64::new();
    let entry_label = a.label();
    a.bind(entry_label);
    let mut c = BlockCompiler {
        a,
        start_pc,
        cfg,
        analysis,
        gpr: GprCache::new(),
        fpr: FprCache::new(),
        cur_idx: 0,
        deferred_fprf: None,
        entry_label,
        slow_exits: Vec::new(),
        smc_l2_checks: Vec::new(),
        wgp_stubs: Vec::new(),
        wgp_sync_flushes: Vec::new(),
        mtmsr_exits: Vec::new(),
        fastmem_load_stubs: Vec::new(),
        fastmem_store_stubs: Vec::new(),
        pending_fastmem_sites: Vec::new(),
        fp_stubs: crate::backend_a64_fp::FpStubs::default(),
        fpmem_stubs: crate::backend_a64_fpmem::FpMemStubs::default(),
        uncompiled_exits: Vec::new(),
        limit_exits: Vec::new(),
        indirect_limit_lbl: None,
        indirect_uncomp_lbl: None,
        patches: Vec::new(),
        is_self_spin: false,
    };

    let mut insn_count = 0u32;
    let mut cycles = 0u32;
    let mut pc = start_pc;
    let mut terminated = false;
    let mut hit_fallback = false;

    let mut idx = 0usize;
    while idx < slice.len() {
        c.cur_idx = idx;
        let inst = slice[idx];
        let cost = decode::instruction_cycles(inst);

        // `b .` idle spin -> O(1) fast-forward straight to `limit`.
        if idx == 0
            && decode::opcd(inst) == 18
            && !decode::lk(inst)
            && !decode::aa(inst)
            && decode::branch_li(inst) == 0
        {
            c.a.ldr32(X16, R_CTX, off!(wait_skips));
            c.a.add_imm(false, X16, X16, 1, false);
            c.a.str32(X16, R_CTX, off!(wait_skips));
            c.a.subs_imm(true, R_DC, R_DC, 1, false);
            // downcount = min(downcount - 1, 0)
            c.a.csel(true, R_DC, R_DC, ZR, Cond::Le);
            emit_exit_imm(&mut c.a, start_pc, exit_reason::LIMIT);
            insn_count = 1;
            cycles = 1;
            terminated = true;
            c.is_self_spin = true;
            break;
        }

        if idx + 1 < slice.len() {
            let next_inst = slice[idx + 1];
            let next_cost = decode::instruction_cycles(next_inst);
            if let Some(fused) = c.try_lower_fused_cmp_branch(
                idx, pc, inst, next_inst, slice, cycles, cost, next_cost,
            ) {
                insn_count += 2;
                cycles += fused;
                terminated = true;
                break;
            }
        }

        let poll_fast_forward = cfg.fast_mem1_mode != 0
            && decode::opcd(inst) == 16
            && !decode::lk(inst)
            && (decode::bo(inst) & 4) != 0
            && {
                let disp = decode::branch_bd(inst);
                let target = if decode::aa(inst) { disp } else { pc.wrapping_add(disp) };
                target == start_pc && is_idempotent_poll_loop(&slice[..idx])
            };

        match c.lower_inst(pc, inst, cycles, cost, poll_fast_forward) {
            LowerOutcome::Continue => {
                c.gpr.unlock_all();
                c.fpr.unlock_all();
                insn_count += 1;
                cycles += cost;
                pc = pc.wrapping_add(4);
                idx += 1;
            }
            LowerOutcome::Terminated => {
                c.gpr.unlock_all();
                c.fpr.unlock_all();
                insn_count += 1;
                cycles += cost;
                terminated = true;
                break;
            }
            LowerOutcome::Fallback => {
                c.gpr.unlock_all();
                c.fpr.unlock_all();
                hit_fallback = true;
                break;
            }
        }
    }

    if insn_count == 0 {
        return None;
    }

    if !terminated {
        c.flush_deferred_fprf();
        c.flush_all_regs();
        if hit_fallback {
            if cycles != 0 {
                emit_subs_downcount(&mut c.a, cycles);
            }
            emit_exit_imm(&mut c.a, pc, exit_reason::INTERP_STEP);
        } else {
            c.emit_direct_exit(pc, cycles);
        }
    }

    c.emit_out_of_line_stubs();
    c.a.finish();

    let mut branch_patches = Vec::with_capacity(c.patches.len());
    for p in &c.patches {
        branch_patches.push((p.word * 4, c.a.label_offset(p.fallback), p.target_pc, p.is_call));
    }
    let mut fastmem_sites = Vec::with_capacity(c.pending_fastmem_sites.len());
    for s in &c.pending_fastmem_sites {
        fastmem_sites.push(FastmemSiteA64 {
            fault_offset: s.fault_word * 4,
            stub_offset: c.a.label_offset(s.stub_label),
            is_store: s.is_store,
        });
    }
    let words = c.a.words().to_vec();
    let code = c.a.to_le_bytes();
    Some(CompiledA64Block {
        words,
        code,
        insn_count,
        cycles,
        branch_patches,
        fastmem_sites,
        is_self_spin: c.is_self_spin,
    })
}

impl BlockCompiler {
    #[inline]
    pub(crate) fn gpr_next_use(&self) -> &[u8; 32] {
        &self.analysis.gpr_next_use[self.cur_idx]
    }

    #[inline]
    pub(crate) fn fpr_next_use(&self) -> &[u8; 32] {
        &self.analysis.fpr_next_use[self.cur_idx]
    }

    #[inline]
    pub(crate) fn is_cr_dead(&self, crf: u32) -> bool {
        (self.analysis.cr_dead_after[self.cur_idx] & (1u8 << crf)) != 0
    }

    #[inline]
    pub(crate) fn can_defer_fprf(&self) -> bool {
        self.analysis.fprf_overwritten_later[self.cur_idx]
    }

    #[inline]
    pub(crate) fn fastmem_active(&self) -> bool {
        self.cfg.use_fastmem && self.cfg.fast_mem1_mode == 2
    }

    /// Captures a cold-exit snapshot of all dirty cached registers and deferred FPRF.
    pub(crate) fn capture_snapshot(&self) -> RegFlushSnapshot {
        let mut snap = RegFlushSnapshot { deferred_fprf: self.deferred_fprf, ..Default::default() };
        self.gpr.capture_dirty(&mut snap);
        self.fpr.capture_dirty(&mut snap);
        snap
    }

    /// Captures the current location of guest GPR `r`.
    pub(crate) fn capture_gpr_src(&self, r: usize) -> GprSrc {
        if let Some(reg) = self.gpr.get_reg(r) {
            GprSrc::Reg(reg)
        } else if let Some(val) = self.gpr.get_imm(r) {
            GprSrc::Imm(val)
        } else {
            GprSrc::Mem(r)
        }
    }

    /// Captures the current location of guest FPR `f`.
    pub(crate) fn capture_fpr_src(&self, f: usize) -> FprSrc {
        if let Some(v) = self.fpr.get_vreg(f) { FprSrc::V(v) } else { FprSrc::Mem(f) }
    }

    /// Flushes all dirty GPRs and FPRs to memory (preserves NZCV).
    pub(crate) fn flush_all_regs(&mut self) {
        self.gpr.flush_all(&mut self.a);
        self.fpr.flush_all(&mut self.a);
    }

    /// Materializes any deferred `FPSCR.FPRF` update (clobbers x0..x3).
    pub(crate) fn flush_deferred_fprf(&mut self) {
        let Some((f, is_ps1)) = self.deferred_fprf.take() else {
            return;
        };
        if let Some(v) = self.fpr.get_vreg(usize::from(f)) {
            self.a.umov_x_d(X0, v, u32::from(is_ps1));
        } else {
            self.a.ldr64(X0, R_FPR, u32::from(f) * 16 + if is_ps1 { 8 } else { 0 });
        }
        emit_update_fprf_normal_or_zero(&mut self.a);
    }

    /// Materializes a deferred FPRF sourced from `fpr_idx` before an instruction that
    /// overwrites `fpr_idx` without writing FPRF.
    pub(crate) fn before_non_fprf_write(&mut self, fpr_idx: usize) {
        if self.deferred_fprf.is_some_and(|(f, _)| usize::from(f) == fpr_idx) {
            self.flush_deferred_fprf();
        }
    }

    /// Emits `FPSCR.FPRF` update from `x0` (normal or +/-0.0) or defers it.
    pub(crate) fn finish_fprf(&mut self, producing_fpr: usize, is_ps1: bool) {
        if self.can_defer_fprf() {
            self.deferred_fprf = Some((producing_fpr as u8, is_ps1));
        } else {
            self.deferred_fprf = None;
            emit_update_fprf_normal_or_zero(&mut self.a);
        }
    }

    /// Writes `cr_fields[crf]` from NZCV set by `cmp`/`tst` (clobbers x16, x17; keeps NZCV).
    pub(crate) fn emit_cr_from_flags(&mut self, crf: u32, signed: bool) {
        let lt = if signed { Cond::Lt } else { Cond::Cc };
        // shift = (ne) + (lt): EQ -> 2, GT -> 4, LT -> 8.
        self.a.cset32(X16, Cond::Ne);
        self.a.csinc(false, X16, X16, X16, lt.invert());
        self.a.mov_imm32(X17, 2);
        self.a.lslv(false, X16, X17, X16);
        if !self.cfg.xer_so_zero {
            self.a.ldrb(X17, R_CTX, off!(xer_so));
            self.a.orr32(X16, X16, X17);
        }
        self.a.strb(X16, R_CTX, off!(cr_fields) + crf);
    }

    /// Writes `cr_fields[crf]` from a compile-time ordering (clobbers x16, x17).
    pub(crate) fn emit_cr_const(&mut self, crf: u32, ord: core::cmp::Ordering) {
        let bits = match ord {
            core::cmp::Ordering::Less => cr_bits::LT,
            core::cmp::Ordering::Greater => cr_bits::GT,
            core::cmp::Ordering::Equal => cr_bits::EQ,
        };
        self.a.mov_imm32(X16, bits);
        if !self.cfg.xer_so_zero {
            self.a.ldrb(X17, R_CTX, off!(xer_so));
            self.a.orr32(X16, X16, X17);
        }
        self.a.strb(X16, R_CTX, off!(cr_fields) + crf);
    }

    /// Updates `CR0` from signed comparison of `val` against 0 (clobbers x16, x17; sets NZCV
    /// with `V = 0` so `Lt`/`Ge`/`Gt`/`Le` are all valid).
    pub(crate) fn emit_update_cr0(&mut self, val: Reg64) {
        if self.is_cr_dead(0) {
            return;
        }
        self.a.subs_imm(false, ZR, val, 0, false);
        self.emit_cr_from_flags(0, true);
    }

    /// Updates `CR0` from a compile-time constant result.
    pub(crate) fn emit_update_cr0_const(&mut self, val: u32) {
        if self.is_cr_dead(0) {
            return;
        }
        self.emit_cr_const(0, (val as i32).cmp(&0));
    }

    /// Writes `XER.CA` from the host carry flag (clobbers x16, x17).
    pub(crate) fn emit_set_xer_ca_from_c(&mut self) {
        self.a.cset32(X16, Cond::Cs);
        self.a.ldr32(X17, R_CTX, off!(xer));
        self.a.bfi(false, X17, X16, 29, 1);
        self.a.str32(X17, R_CTX, off!(xer));
    }

    /// Writes `XER.CA` from bit 0 of `src` (clobbers x17).
    pub(crate) fn emit_set_xer_ca_from_reg(&mut self, src: Reg64) {
        self.a.ldr32(X17, R_CTX, off!(xer));
        self.a.bfi(false, X17, src, 29, 1);
        self.a.str32(X17, R_CTX, off!(xer));
    }

    /// Loads `XER.CA` into the host carry flag (clobbers x16).
    pub(crate) fn emit_load_c_from_xer_ca(&mut self) {
        self.a.ldr32(X16, R_CTX, off!(xer));
        self.a.ubfx(false, X16, X16, 29, 1);
        self.a.subs_imm(false, ZR, X16, 1, false);
    }

    /// Registers a deferred `INTERP_STEP` exit at `pc`.
    pub(crate) fn make_slow_exit(&mut self, pc: u32, prior_cycles: u32) -> Label64 {
        let label = self.a.label();
        let snap = self.capture_snapshot();
        self.slow_exits.push(SlowExit { label, pc, prior_cycles, is_smc: false, snap });
        label
    }

    /// Registers a deferred `SMC` exit at `pc` (expects phys in `w1`).
    pub(crate) fn make_smc_exit(&mut self, pc: u32, prior_cycles: u32) -> Label64 {
        let label = self.a.label();
        let snap = self.capture_snapshot();
        self.slow_exits.push(SlowExit { label, pc, prior_cycles, is_smc: true, snap });
        label
    }

    fn add_patch_b(&mut self, target_pc: u32, fallback: Label64) {
        let word = self.a.word_len();
        self.a.b(fallback);
        self.patches.push(PatchRec { word, fallback, target_pc, is_call: false });
    }

    fn add_patch_bl(&mut self, target_pc: u32, fallback: Label64) {
        let word = self.a.word_len();
        self.a.bl(fallback);
        self.patches.push(PatchRec { word, fallback, target_pc, is_call: true });
    }

    /// Indirect exit for `bclr`/`bcctr` with the 4-byte aligned target PC in `w0`.
    fn emit_indirect_dispatch_exit(&mut self, block_cycles: u32, allow_rsb_ret: bool) {
        let limit_lbl = *self.indirect_limit_lbl.get_or_insert_with(|| self.a.label());
        let uncomp_lbl = *self.indirect_uncomp_lbl.get_or_insert_with(|| self.a.label());
        emit_subs_downcount(&mut self.a, block_cycles);
        self.a.b_cond(Cond::Le, limit_lbl);
        if allow_rsb_ret {
            let miss = self.a.label();
            self.a.mov_imm64(X17, u64::from(self.cfg.mode) << 32);
            self.a.orr_rs(true, X17, X17, X0, Shift::Lsl, 0);
            self.a.ldp64(Reg64::X30, X16, Reg64::SP, 0);
            self.a.cmp64(X16, X17);
            self.a.b_cond(Cond::Ne, miss);
            self.a.add_imm(true, Reg64::SP, Reg64::SP, 16, false);
            self.a.ret();
            self.a.bind(miss);
        }
        // Inline direct-mapped dispatch (tag compare uses the block's static mode).
        self.a.ubfx(false, X1, X0, 2, 18);
        self.a.ldr64(X2, R_CTX, off!(dispatch_ptr));
        self.a.add_rs(true, X2, X2, X1, Shift::Lsl, 4);
        self.a.ldr64(X3, X2, offset_of!(DispatchEntry, pc) as u32);
        self.a.mov_imm64(X16, u64::from(self.cfg.mode) << 32);
        self.a.orr_rs(true, X16, X16, X0, Shift::Lsl, 0);
        self.a.cmp64(X3, X16);
        self.a.b_cond(Cond::Ne, uncomp_lbl);
        self.a.ldr64(X16, X2, offset_of!(DispatchEntry, code) as u32);
        self.a.br(X16);
    }

    /// `bl target`: pushes `(adr ret, (mode << 32) | fallthrough)`, emits a patchable
    /// `bl` to `target`, and a patchable `b fallthrough` for `blr`'s `ret` to land on.
    fn emit_call_exit(&mut self, target_pc: u32, fallthrough: u32, block_cycles: u32) {
        emit_subs_downcount(&mut self.a, block_cycles);
        let limit_lbl = self.a.label();
        self.limit_exits.push((limit_lbl, target_pc));
        self.a.b_cond(Cond::Le, limit_lbl);

        let plain_lbl = self.a.label();
        self.a.mov_sp(X16, Reg64::SP);
        self.a.ldr64(X17, R_CTX, off!(min_rsp));
        self.a.cmp64(X16, X17);
        self.a.b_cond(Cond::Ls, plain_lbl);

        let ret_lbl = self.a.label();
        self.a.mov_imm64(X16, (u64::from(self.cfg.mode) << 32) | u64::from(fallthrough));
        self.a.adr(X17, ret_lbl);
        self.a.stp64_pre(X17, X16, Reg64::SP, -16);
        let uncomp_target = self.a.label();
        self.uncompiled_exits.push(UncompiledExit { label: uncomp_target, target_pc });
        self.add_patch_bl(target_pc, uncomp_target);

        self.a.bind(ret_lbl);
        let uncomp_ret = self.a.label();
        self.uncompiled_exits.push(UncompiledExit { label: uncomp_ret, target_pc: fallthrough });
        self.add_patch_b(fallthrough, uncomp_ret);

        self.a.bind(plain_lbl);
        self.add_patch_b(target_pc, uncomp_target);
    }

    /// Branch-end downcount check + self-loop back-edge or patchable direct `b`.
    pub(crate) fn emit_direct_exit(&mut self, target_pc: u32, block_cycles: u32) {
        emit_subs_downcount(&mut self.a, block_cycles);
        let limit_lbl = self.a.label();
        self.limit_exits.push((limit_lbl, target_pc));
        self.a.b_cond(Cond::Le, limit_lbl);
        if target_pc == self.start_pc {
            self.a.b(self.entry_label);
        } else {
            let uncomp_lbl = self.a.label();
            self.uncompiled_exits.push(UncompiledExit { label: uncomp_lbl, target_pc });
            self.add_patch_b(target_pc, uncomp_lbl);
        }
    }

    /// O(1) cycle-exact fast-forward exit for a proven idempotent polling loop.
    fn emit_poll_fast_forward_exit(&mut self, target_pc: u32, block_cycles: u32) {
        self.is_self_spin = true;
        self.a.ldr32(X16, R_CTX, off!(wait_skips));
        self.a.add_imm(false, X16, X16, 1, false);
        self.a.str32(X16, R_CTX, off!(wait_skips));
        emit_subs_downcount(&mut self.a, block_cycles);
        let limit_lbl = self.a.label();
        self.limit_exits.push((limit_lbl, target_pc));
        self.a.b_cond(Cond::Le, limit_lbl);
        // downcount -= ceil(downcount / block_cycles) * block_cycles
        if block_cycles > 1 {
            self.a.mov_imm32(X1, block_cycles);
            self.a.add64_const(X0, R_DC, i64::from(block_cycles - 1), X2);
            self.a.udiv(true, X0, X0, X1);
            self.a.msub(true, R_DC, X0, X1, R_DC);
        } else {
            self.a.mov64(R_DC, ZR);
        }
        self.a.b(limit_lbl);
    }
}

/// Updates `ctx.fpscr[FPRF]` from a normal-or-zero `f64` bit pattern in `x0`
/// (clobbers x0..x2).
pub(crate) fn emit_update_fprf_normal_or_zero(a: &mut Asm64) {
    // idx = (is_zero << 1) | sign; class = [PN=0x04, NN=0x08, PZ=0x02, NZ=0x12][idx].
    a.lsl64_imm(X1, X0, 1);
    a.subs_imm(true, ZR, X1, 0, false);
    a.cset32(X1, Cond::Eq);
    a.lsr64_imm(X0, X0, 63);
    a.add_rs(false, X0, X0, X1, Shift::Lsl, 1);
    a.lsl32_imm(X0, X0, 3);
    a.mov_imm32(X1, 0x1202_0804);
    a.lsrv(false, X1, X1, X0);
    a.ldr32(X2, R_CTX, off!(fpscr));
    a.bfi(false, X2, X1, fpscr_bits::FPRF_SHIFT, 5);
    a.str32(X2, R_CTX, off!(fpscr));
}

/// Materializes deferred FPRF in a cold stub after FPRs were flushed (clobbers x0..x2).
pub(crate) fn emit_cold_deferred_fprf(a: &mut Asm64, f: u8, is_ps1: bool) {
    a.ldr64(X0, R_FPR, u32::from(f) * 16 + if is_ps1 { 8 } else { 0 });
    emit_update_fprf_normal_or_zero(a);
}

/// Splits a PowerPC rotate mask into `(lo, width)` LSB-numbered bit ranges, or
/// `None` if the mask wraps around bit 0/31.
const fn mask_range(mask: u32) -> Option<(u32, u32)> {
    if mask == 0 {
        return None;
    }
    let lo = mask.trailing_zeros();
    let width = 32 - mask.leading_zeros() - lo;
    let expect = if width == 32 { u32::MAX } else { ((1u32 << width) - 1) << lo };
    if expect == mask { Some((lo, width)) } else { None }
}

impl BlockCompiler {
    /// Emits `rd = rotl(rs, sh) & mask` with the shortest ARM64 sequence.
    fn emit_rlwinm(&mut self, rd: Reg64, rs: Reg64, sh: u32, mask: u32) {
        let r = (32 - sh) & 31;
        if mask == u32::MAX {
            if r == 0 {
                if rd != rs {
                    self.a.mov32(rd, rs);
                }
            } else {
                self.a.ror32_imm(rd, rs, r);
            }
            return;
        }
        if let Some((lo, w)) = mask_range(mask) {
            if lo == 0 && r + w <= 32 {
                // Extract form: ubfx rd, rs, #r, #w.
                self.a.ubfm(false, rd, rs, r, r + w - 1);
                return;
            }
            if sh != 0 && lo == sh {
                // Insert-from-zero form: ubfiz rd, rs, #sh, #w.
                self.a.ubfm(false, rd, rs, r, w - 1);
                return;
            }
            if sh == 0 {
                self.a.and32_const(rd, rs, mask, X16);
                return;
            }
        }
        if r == 0 {
            self.a.and32_const(rd, rs, mask, X16);
        } else {
            self.a.ror32_imm(X16, rs, r);
            self.a.and32_const(rd, X16, mask, X17);
        }
    }

    pub(crate) fn lower_inst(
        &mut self,
        pc: u32,
        inst: u32,
        prior_cycles: u32,
        cost: u32,
        poll_fast_forward: bool,
    ) -> LowerOutcome {
        let next_use = *self.gpr_next_use();
        match decode::opcd(inst) {
            7 => {
                // mulli
                let ra = decode::ra(inst);
                let rd = decode::rd(inst);
                let imm = decode::simm16(inst);
                if let Some(av) = self.gpr.get_imm(ra) {
                    self.gpr.set_imm(rd, (av as i32).wrapping_mul(imm) as u32);
                } else {
                    let r_a = self.gpr.lock_read(&mut self.a, ra, &next_use);
                    self.a.mov_imm32(X16, imm as u32);
                    let r_d = self.gpr.lock_write(&mut self.a, rd, &next_use);
                    self.a.mul32(r_d, r_a, X16);
                }
                LowerOutcome::Continue
            }
            8 => {
                // subfic: rD = SIMM - rA, CA = carry(~rA + SIMM + 1)
                let ra = decode::ra(inst);
                let rd = decode::rd(inst);
                let imm = decode::simm16(inst) as u32;
                let r_a = self.gpr.read_or_scratch(&mut self.a, ra, X1);
                self.a.mov_imm32(X0, imm);
                self.a.subs32(X0, X0, r_a);
                self.emit_set_xer_ca_from_c();
                self.gpr.write_from_scratch(&mut self.a, rd, X0, &next_use);
                LowerOutcome::Continue
            }
            10 | 11 => {
                // cmpli / cmpi
                let crfd = decode::crfd(inst);
                if !self.is_cr_dead(crfd) {
                    let ra = decode::ra(inst);
                    let signed = decode::opcd(inst) == 11;
                    if let Some(av) = self.gpr.get_imm(ra) {
                        let ord = if signed {
                            (av as i32).cmp(&decode::simm16(inst))
                        } else {
                            av.cmp(&decode::uimm16(inst))
                        };
                        self.emit_cr_const(crfd, ord);
                    } else {
                        let r_a = self.gpr.lock_read(&mut self.a, ra, &next_use);
                        let imm =
                            if signed { decode::simm16(inst) as u32 } else { decode::uimm16(inst) };
                        self.a.cmp32_const(r_a, imm, X16);
                        self.emit_cr_from_flags(crfd, signed);
                    }
                }
                LowerOutcome::Continue
            }
            12 | 13 => {
                // addic / addic.
                let ra = decode::ra(inst);
                let rd = decode::rd(inst);
                let imm = decode::simm16(inst);
                let r_a = self.gpr.lock_read(&mut self.a, ra, &next_use);
                let r_d = self.gpr.lock_write(&mut self.a, rd, &next_use);
                if (0..4096).contains(&imm) {
                    self.a.adds_imm(false, r_d, r_a, imm as u32, false);
                } else if (-4095..0).contains(&imm) {
                    self.a.subs_imm(false, r_d, r_a, imm.unsigned_abs(), false);
                } else {
                    self.a.mov_imm32(X16, imm as u32);
                    self.a.adds32(r_d, r_a, X16);
                }
                self.emit_set_xer_ca_from_c();
                if decode::opcd(inst) == 13 {
                    self.emit_update_cr0(r_d);
                }
                LowerOutcome::Continue
            }
            14 | 15 => {
                // addi / addis
                let ra = decode::ra(inst);
                let rd = decode::rd(inst);
                let imm = if decode::opcd(inst) == 15 {
                    (decode::simm16(inst) as u32) << 16
                } else {
                    decode::simm16(inst) as u32
                };
                if ra == 0 {
                    self.gpr.set_imm(rd, imm);
                } else if let Some(av) = self.gpr.get_imm(ra) {
                    self.gpr.set_imm(rd, av.wrapping_add(imm));
                } else {
                    let r_a = self.gpr.lock_read(&mut self.a, ra, &next_use);
                    let r_d = self.gpr.lock_write(&mut self.a, rd, &next_use);
                    self.a.add32_const(r_d, r_a, imm, X16);
                }
                LowerOutcome::Continue
            }
            24..=27 => {
                // ori / oris / xori / xoris
                let op = decode::opcd(inst);
                let imm = if matches!(op, 25 | 27) {
                    decode::uimm16(inst) << 16
                } else {
                    decode::uimm16(inst)
                };
                let rs = decode::rs(inst);
                let ra = decode::ra(inst);
                if op == 24 && rs == ra && imm == 0 {
                    return LowerOutcome::Continue; // canonical nop
                }
                let is_or = matches!(op, 24 | 25);
                if let Some(sv) = self.gpr.get_imm(rs) {
                    self.gpr.set_imm(ra, if is_or { sv | imm } else { sv ^ imm });
                } else {
                    let r_s = self.gpr.lock_read(&mut self.a, rs, &next_use);
                    let r_a = self.gpr.lock_write(&mut self.a, ra, &next_use);
                    if is_or {
                        self.a.orr32_const(r_a, r_s, imm, X16);
                    } else {
                        self.a.eor32_const(r_a, r_s, imm, X16);
                    }
                }
                LowerOutcome::Continue
            }
            28 | 29 => {
                // andi. / andis.
                let imm = if decode::opcd(inst) == 29 {
                    decode::uimm16(inst) << 16
                } else {
                    decode::uimm16(inst)
                };
                let rs = decode::rs(inst);
                let ra = decode::ra(inst);
                if let Some(sv) = self.gpr.get_imm(rs) {
                    let res = sv & imm;
                    self.gpr.set_imm(ra, res);
                    self.emit_update_cr0_const(res);
                } else {
                    let r_s = self.gpr.lock_read(&mut self.a, rs, &next_use);
                    let r_a = self.gpr.lock_write(&mut self.a, ra, &next_use);
                    if imm == 0 {
                        self.a.mov32(r_a, ZR);
                    } else {
                        self.a.and32_const(r_a, r_s, imm, X16);
                    }
                    self.emit_update_cr0(r_a);
                }
                LowerOutcome::Continue
            }
            20 => {
                // rlwimi[.]
                let mask = decode::make_rotation_mask(decode::mb(inst), decode::me(inst));
                let sh = decode::sh(inst);
                let rs = decode::rs(inst);
                let ra = decode::ra(inst);
                if let (Some(sv), Some(av)) = (self.gpr.get_imm(rs), self.gpr.get_imm(ra)) {
                    let res = (sv.rotate_left(sh) & mask) | (av & !mask);
                    self.gpr.set_imm(ra, res);
                    if decode::rc(inst) {
                        self.emit_update_cr0_const(res);
                    }
                } else {
                    let r_s = self.gpr.lock_read(&mut self.a, rs, &next_use);
                    let r_a = self.gpr.lock_read_write(&mut self.a, ra, &next_use);
                    if let Some((lo, w)) = mask_range(mask) {
                        // Rotate the field down to bit 0, then insert it at `lo`.
                        let k = (sh + 32 - lo) & 31;
                        let src = if k == 0 {
                            r_s
                        } else {
                            self.a.ror32_imm(X16, r_s, (32 - k) & 31);
                            X16
                        };
                        if w == 32 {
                            self.a.mov32(r_a, src);
                        } else {
                            self.a.bfi(false, r_a, src, lo, w);
                        }
                    } else {
                        self.a.ror32_imm(X16, r_s, (32 - sh) & 31);
                        self.a.and32_const(X16, X16, mask, X17);
                        self.a.and32_const(r_a, r_a, !mask, X17);
                        self.a.orr32(r_a, r_a, X16);
                    }
                    if decode::rc(inst) {
                        self.emit_update_cr0(r_a);
                    }
                }
                LowerOutcome::Continue
            }
            21 => {
                // rlwinm[.]
                let mask = decode::make_rotation_mask(decode::mb(inst), decode::me(inst));
                let sh = decode::sh(inst);
                let rs = decode::rs(inst);
                let ra = decode::ra(inst);
                if let Some(sv) = self.gpr.get_imm(rs) {
                    let res = sv.rotate_left(sh) & mask;
                    self.gpr.set_imm(ra, res);
                    if decode::rc(inst) {
                        self.emit_update_cr0_const(res);
                    }
                } else {
                    let r_s = self.gpr.lock_read(&mut self.a, rs, &next_use);
                    let r_a = self.gpr.lock_write(&mut self.a, ra, &next_use);
                    self.emit_rlwinm(r_a, r_s, sh, mask);
                    if decode::rc(inst) {
                        self.emit_update_cr0(r_a);
                    }
                }
                LowerOutcome::Continue
            }
            23 => {
                // rlwnm[.]
                let mask = decode::make_rotation_mask(decode::mb(inst), decode::me(inst));
                let rs = decode::rs(inst);
                let rb = decode::rb(inst);
                let ra = decode::ra(inst);
                let r_b = self.gpr.read_or_scratch(&mut self.a, rb, X1);
                self.a.neg32(X16, r_b);
                let r_s = self.gpr.lock_read(&mut self.a, rs, &next_use);
                let r_a = self.gpr.lock_write(&mut self.a, ra, &next_use);
                self.a.rorv(false, r_a, r_s, X16);
                if mask != u32::MAX {
                    self.a.and32_const(r_a, r_a, mask, X16);
                }
                if decode::rc(inst) {
                    self.emit_update_cr0(r_a);
                }
                LowerOutcome::Continue
            }
            17 => {
                // sc -> 0x0C00 / 0xFFF0_0C00 (matches `enter_exception`).
                self.flush_deferred_fprf();
                self.flush_all_regs();
                self.a.ldr64(X1, R_CTX, off!(spr_ptr));
                self.a.mov_imm32(X2, pc.wrapping_add(4));
                self.a.str32(X2, X1, (spr::SRR0 * 4) as u32);
                self.a.ldr32(X0, R_CTX, off!(msr));
                self.a.and32_const(X2, X0, msr_bits::SRR1_MASK, X3);
                self.a.str32(X2, X1, (spr::SRR1 * 4) as u32);
                self.a.mov_imm32(X2, 0x0000_0C00);
                self.a.mov_imm32(X3, 0xFFF0_0C00);
                self.a.tst32_const(X0, msr_bits::IP, X16);
                self.a.csel(false, X2, X3, X2, Cond::Ne);
                // new_msr = (msr & !LE) | (ILE ? LE : 0), then clear EXCEPTION_CLEAR_MASK.
                self.a.ubfx(false, X3, X0, 16, 1);
                self.a.bfi(false, X0, X3, 0, 1);
                self.a.and32_const(X0, X0, !msr_bits::EXCEPTION_CLEAR_MASK, X3);
                self.a.str32(X0, R_CTX, off!(msr));
                emit_subs_downcount(&mut self.a, prior_cycles + cost);
                emit_exit_reg(&mut self.a, X2, exit_reason::LIMIT);
                LowerOutcome::Terminated
            }
            18 => {
                // b / ba / bl / bla
                self.flush_deferred_fprf();
                self.flush_all_regs();
                let disp = decode::branch_li(inst);
                let target = if decode::aa(inst) { disp } else { pc.wrapping_add(disp) };
                let fallthrough = pc.wrapping_add(4);
                if decode::lk(inst) {
                    self.a.mov_imm32(X16, fallthrough);
                    self.a.str32(X16, R_CTX, off!(lr));
                    if target != self.start_pc && target != fallthrough {
                        self.emit_call_exit(target, fallthrough, prior_cycles + cost);
                    } else {
                        self.emit_direct_exit(target, prior_cycles + cost);
                    }
                } else {
                    self.emit_direct_exit(target, prior_cycles + cost);
                }
                LowerOutcome::Terminated
            }
            16 => {
                // bc / bca / bcl / bcla
                self.flush_deferred_fprf();
                self.flush_all_regs();
                let bo = decode::bo(inst);
                let bi = decode::bi(inst);
                let disp = decode::branch_bd(inst);
                let target = if decode::aa(inst) { disp } else { pc.wrapping_add(disp) };
                let fallthrough = pc.wrapping_add(4);
                let not_taken = self.a.label();
                if decode::lk(inst) {
                    self.a.mov_imm32(X16, fallthrough);
                    self.a.str32(X16, R_CTX, off!(lr));
                }
                if (bo & 4) == 0 {
                    self.a.ldr32(X16, R_CTX, off!(ctr));
                    self.a.subs_imm(false, X16, X16, 1, false);
                    self.a.str32(X16, R_CTX, off!(ctr));
                    self.a.b_cond(if (bo & 2) != 0 { Cond::Ne } else { Cond::Eq }, not_taken);
                }
                if (bo & 16) == 0 {
                    self.emit_cr_bit_test(bi, (bo & 8) != 0, not_taken);
                }
                if poll_fast_forward {
                    self.emit_poll_fast_forward_exit(target, prior_cycles + cost);
                } else {
                    self.emit_direct_exit(target, prior_cycles + cost);
                }
                self.a.bind(not_taken);
                self.emit_direct_exit(fallthrough, prior_cycles + cost);
                LowerOutcome::Terminated
            }
            32 => self.lower_mem1_load(pc, prior_cycles, cost, inst, 4, false, false, false, false),
            33 => self.lower_mem1_load(pc, prior_cycles, cost, inst, 4, false, false, false, true),
            34 => self.lower_mem1_load(pc, prior_cycles, cost, inst, 1, false, false, false, false),
            35 => self.lower_mem1_load(pc, prior_cycles, cost, inst, 1, false, false, false, true),
            36 => self.lower_mem1_store(pc, prior_cycles, cost, inst, 4, false, false, false),
            37 => self.lower_mem1_store(pc, prior_cycles, cost, inst, 4, false, false, true),
            38 => self.lower_mem1_store(pc, prior_cycles, cost, inst, 1, false, false, false),
            39 => self.lower_mem1_store(pc, prior_cycles, cost, inst, 1, false, false, true),
            40 => self.lower_mem1_load(pc, prior_cycles, cost, inst, 2, false, false, false, false),
            41 => self.lower_mem1_load(pc, prior_cycles, cost, inst, 2, false, false, false, true),
            42 => self.lower_mem1_load(pc, prior_cycles, cost, inst, 2, true, false, false, false),
            43 => self.lower_mem1_load(pc, prior_cycles, cost, inst, 2, true, false, false, true),
            44 => self.lower_mem1_store(pc, prior_cycles, cost, inst, 2, false, false, false),
            45 => self.lower_mem1_store(pc, prior_cycles, cost, inst, 2, false, false, true),
            46 => self.lower_lmw(pc, prior_cycles, inst),
            47 => self.lower_stmw(pc, prior_cycles, inst),
            48 => self.lower_fp_load(pc, prior_cycles, cost, inst, false, false, false),
            49 => self.lower_fp_load(pc, prior_cycles, cost, inst, false, false, true),
            50 => self.lower_fp_load(pc, prior_cycles, cost, inst, true, false, false),
            51 => self.lower_fp_load(pc, prior_cycles, cost, inst, true, false, true),
            52 => self.lower_fp_store(pc, prior_cycles, cost, inst, false, false, false, false),
            53 => self.lower_fp_store(pc, prior_cycles, cost, inst, false, false, false, true),
            54 => self.lower_fp_store(pc, prior_cycles, cost, inst, true, false, false, false),
            55 => self.lower_fp_store(pc, prior_cycles, cost, inst, true, false, false, true),
            56 => self.lower_psq_load(pc, prior_cycles, cost, inst, false, false),
            57 => self.lower_psq_load(pc, prior_cycles, cost, inst, false, true),
            60 => self.lower_psq_store(pc, prior_cycles, cost, inst, false, false),
            61 => self.lower_psq_store(pc, prior_cycles, cost, inst, false, true),
            4 => match decode::subop6(inst) {
                6 => self.lower_psq_load(pc, prior_cycles, cost, inst, true, false),
                38 => self.lower_psq_load(pc, prior_cycles, cost, inst, true, true),
                7 => self.lower_psq_store(pc, prior_cycles, cost, inst, true, false),
                39 => self.lower_psq_store(pc, prior_cycles, cost, inst, true, true),
                _ => self.lower_table4(pc, inst, prior_cycles, cost),
            },
            59 => self.lower_table59(pc, inst, prior_cycles),
            63 => self.lower_table63(pc, inst, prior_cycles),
            19 => self.lower_table19(pc, inst, prior_cycles, cost),
            31 => self.lower_table31(pc, inst, prior_cycles, cost),
            _ => LowerOutcome::Fallback,
        }
    }

    /// Branches to `not_taken` unless `CR[bi] == want_set` (clobbers x16).
    fn emit_cr_bit_test(&mut self, bi: u32, want_set: bool, not_taken: Label64) {
        self.a.ldrb(X16, R_CTX, off!(cr_fields) + (bi >> 2));
        let bit = 3 - (bi & 3);
        if want_set {
            self.a.tbz(X16, bit, not_taken);
        } else {
            self.a.tbnz(X16, bit, not_taken);
        }
    }

    fn lower_table19(&mut self, pc: u32, inst: u32, prior_cycles: u32, cost: u32) -> LowerOutcome {
        match decode::subop10(inst) {
            50 if self.cfg.supervisor => {
                // rfi: MSR = (MSR & !SRR1_MASK) | (SRR1 & SRR1_MASK) & !POW; PC = SRR0 & !3.
                self.flush_deferred_fprf();
                self.flush_all_regs();
                let slow_lbl = self.make_slow_exit(pc, prior_cycles);
                self.a.ldr64(X1, R_CTX, off!(spr_ptr));
                self.a.ldr32(X0, X1, (spr::SRR1 * 4) as u32);
                self.a.and32_const(X0, X0, msr_bits::SRR1_MASK, X16);
                self.a.ldr32(X2, R_CTX, off!(msr));
                self.a.mov32(X3, X2); // old msr
                self.a.and32_const(X2, X2, !msr_bits::SRR1_MASK, X16);
                self.a.orr32(X0, X0, X2);
                self.a.and32_const(X0, X0, !msr_bits::POW, X16);
                let fp_ok = self.a.label();
                self.a.tst32_const(X0, msr_bits::FE0 | msr_bits::FE1, X16);
                self.a.b_cond(Cond::Eq, fp_ok);
                self.a.ldr32(X16, R_CTX, off!(fpscr));
                self.a.tst32_const(X16, fpscr_bits::FEX, X17);
                self.a.b_cond(Cond::Ne, slow_lbl);
                self.a.bind(fp_ok);
                self.a.str32(X0, R_CTX, off!(msr));
                self.a.ldr32(X2, X1, (spr::SRR0 * 4) as u32);
                self.a.and32_const(X2, X2, !3, X16);
                let mode_or_irq = self.a.label();
                self.a.eor32(X3, X3, X0);
                self.a.tst32_const(
                    X3,
                    msr_bits::DR
                        | msr_bits::IR
                        | msr_bits::PR
                        | msr_bits::LE
                        | msr_bits::FP
                        | msr_bits::FE0
                        | msr_bits::FE1,
                    X16,
                );
                self.a.b_cond(Cond::Ne, mode_or_irq);
                let fast_dispatch = self.a.label();
                self.a.tbz(X0, msr_bits::EE.trailing_zeros(), fast_dispatch);
                self.a.ldr32(X16, R_CTX, off!(irq_pending));
                self.a.cbnz(false, X16, mode_or_irq);
                self.a.bind(fast_dispatch);
                self.a.mov32(X0, X2);
                self.emit_indirect_dispatch_exit(prior_cycles + cost, false);
                self.a.bind(mode_or_irq);
                emit_subs_downcount(&mut self.a, prior_cycles + cost);
                emit_exit_reg(&mut self.a, X2, exit_reason::LIMIT);
                LowerOutcome::Terminated
            }
            150 => LowerOutcome::Continue, // isync
            0 => {
                // mcrf
                let crfd = decode::crfd(inst);
                if !self.is_cr_dead(crfd) {
                    let crfs = decode::crfs(inst);
                    self.a.ldrb(X16, R_CTX, off!(cr_fields) + crfs);
                    self.a.strb(X16, R_CTX, off!(cr_fields) + crfd);
                }
                LowerOutcome::Continue
            }
            33 | 129 | 193 | 225 | 257 | 289 | 417 | 449 => {
                let crba = decode::crba(inst);
                let crbb = decode::crbb(inst);
                let crbd = decode::crbd(inst);
                self.a.ldrb(X16, R_CTX, off!(cr_fields) + (crba >> 2));
                self.a.lsr32_imm(X16, X16, 3 - (crba & 3));
                self.a.ldrb(X17, R_CTX, off!(cr_fields) + (crbb >> 2));
                self.a.lsr32_imm(X17, X17, 3 - (crbb & 3));
                match decode::subop10(inst) {
                    257 => self.a.and32(X16, X16, X17), // crand
                    129 => self.a.bic32(X16, X16, X17), // crandc
                    289 => self.a.eon_rs(false, X16, X16, X17, Shift::Lsl, 0), // creqv
                    225 => {
                        self.a.and32(X16, X16, X17);
                        self.a.mvn32(X16, X16);
                    } // crnand
                    33 => {
                        self.a.orr32(X16, X16, X17);
                        self.a.mvn32(X16, X16);
                    } // crnor
                    449 => self.a.orr32(X16, X16, X17), // cror
                    417 => self.a.orn_rs(false, X16, X16, X17, Shift::Lsl, 0), // crorc
                    _ => self.a.eor32(X16, X16, X17),   // crxor
                }
                self.a.ldrb(X17, R_CTX, off!(cr_fields) + (crbd >> 2));
                self.a.bfi(false, X17, X16, 3 - (crbd & 3), 1);
                self.a.strb(X17, R_CTX, off!(cr_fields) + (crbd >> 2));
                LowerOutcome::Continue
            }
            16 | 528 => {
                // bclr / bcctr
                self.flush_deferred_fprf();
                self.flush_all_regs();
                let is_ctr = decode::subop10(inst) == 528;
                let bo = decode::bo(inst);
                let bi = decode::bi(inst);
                let fallthrough = pc.wrapping_add(4);
                let not_taken = self.a.label();
                self.a.ldr32(X0, R_CTX, if is_ctr { off!(ctr) } else { off!(lr) });
                self.a.and32_const(X0, X0, !3, X16);
                if decode::lk(inst) {
                    self.a.mov_imm32(X16, fallthrough);
                    self.a.str32(X16, R_CTX, off!(lr));
                }
                if !is_ctr && (bo & 4) == 0 {
                    self.a.ldr32(X16, R_CTX, off!(ctr));
                    self.a.subs_imm(false, X16, X16, 1, false);
                    self.a.str32(X16, R_CTX, off!(ctr));
                    self.a.b_cond(if (bo & 2) != 0 { Cond::Ne } else { Cond::Eq }, not_taken);
                }
                if (bo & 16) == 0 {
                    self.emit_cr_bit_test(bi, (bo & 8) != 0, not_taken);
                }
                self.emit_indirect_dispatch_exit(prior_cycles + cost, !is_ctr && !decode::lk(inst));
                self.a.bind(not_taken);
                self.emit_direct_exit(fallthrough, prior_cycles + cost);
                LowerOutcome::Terminated
            }
            _ => LowerOutcome::Fallback,
        }
    }

    #[allow(clippy::too_many_lines)]
    fn lower_table31(&mut self, pc: u32, inst: u32, prior_cycles: u32, cost: u32) -> LowerOutcome {
        let sub = decode::subop10(inst);
        let next_use = *self.gpr_next_use();
        let rc = decode::rc(inst);
        match sub {
            0 | 32 => {
                // cmp / cmpl
                let crfd = decode::crfd(inst);
                if !self.is_cr_dead(crfd) {
                    let ra = decode::ra(inst);
                    let rb = decode::rb(inst);
                    let signed = sub == 0;
                    match (self.gpr.get_imm(ra), self.gpr.get_imm(rb)) {
                        (Some(av), Some(bv)) => {
                            let ord =
                                if signed { (av as i32).cmp(&(bv as i32)) } else { av.cmp(&bv) };
                            self.emit_cr_const(crfd, ord);
                        }
                        (None, Some(bv)) => {
                            let r_a = self.gpr.lock_read(&mut self.a, ra, &next_use);
                            self.a.cmp32_const(r_a, bv, X16);
                            self.emit_cr_from_flags(crfd, signed);
                        }
                        _ => {
                            let r_a = self.gpr.lock_read(&mut self.a, ra, &next_use);
                            let r_b = self.gpr.lock_read(&mut self.a, rb, &next_use);
                            self.a.cmp32(r_a, r_b);
                            self.emit_cr_from_flags(crfd, signed);
                        }
                    }
                }
                LowerOutcome::Continue
            }
            266 | 40 | 235 => {
                // add[.] / subf[.] / mullw[.] (OE=0)
                let ra = decode::ra(inst);
                let rb = decode::rb(inst);
                let rd = decode::rd(inst);
                let fold = |a: u32, b: u32| match sub {
                    266 => a.wrapping_add(b),
                    40 => b.wrapping_sub(a),
                    _ => a.wrapping_mul(b),
                };
                if let (Some(av), Some(bv)) = (self.gpr.get_imm(ra), self.gpr.get_imm(rb)) {
                    let res = fold(av, bv);
                    self.gpr.set_imm(rd, res);
                    if rc {
                        self.emit_update_cr0_const(res);
                    }
                    return LowerOutcome::Continue;
                }
                if sub == 40 && ra == rb {
                    self.gpr.set_imm(rd, 0);
                    if rc {
                        self.emit_update_cr0_const(0);
                    }
                    return LowerOutcome::Continue;
                }
                let r_d = match (sub, self.gpr.get_imm(ra), self.gpr.get_imm(rb)) {
                    (266, None, Some(bv)) => {
                        let r_a = self.gpr.lock_read(&mut self.a, ra, &next_use);
                        let r_d = self.gpr.lock_write(&mut self.a, rd, &next_use);
                        self.a.add32_const(r_d, r_a, bv, X16);
                        r_d
                    }
                    (266, Some(av), None) => {
                        let r_b = self.gpr.lock_read(&mut self.a, rb, &next_use);
                        let r_d = self.gpr.lock_write(&mut self.a, rd, &next_use);
                        self.a.add32_const(r_d, r_b, av, X16);
                        r_d
                    }
                    (40, Some(av), None) => {
                        let r_b = self.gpr.lock_read(&mut self.a, rb, &next_use);
                        let r_d = self.gpr.lock_write(&mut self.a, rd, &next_use);
                        self.a.add32_const(r_d, r_b, av.wrapping_neg(), X16);
                        r_d
                    }
                    _ => {
                        let r_a = self.gpr.lock_read(&mut self.a, ra, &next_use);
                        let r_b = self.gpr.lock_read(&mut self.a, rb, &next_use);
                        let r_d = self.gpr.lock_write(&mut self.a, rd, &next_use);
                        match sub {
                            266 => self.a.add32(r_d, r_a, r_b),
                            40 => self.a.sub32(r_d, r_b, r_a),
                            _ => self.a.mul32(r_d, r_a, r_b),
                        }
                        r_d
                    }
                };
                if rc {
                    self.emit_update_cr0(r_d);
                }
                LowerOutcome::Continue
            }
            10 | 8 => {
                // addc[.] / subfc[.] (OE=0)
                let ra = decode::ra(inst);
                let rb = decode::rb(inst);
                let rd = decode::rd(inst);
                let r_a = self.gpr.read_or_scratch(&mut self.a, ra, X1);
                let r_b = self.gpr.read_or_scratch(&mut self.a, rb, X2);
                if sub == 10 {
                    self.a.adds32(X0, r_a, r_b);
                } else {
                    self.a.subs32(X0, r_b, r_a);
                }
                self.emit_set_xer_ca_from_c();
                self.gpr.write_from_scratch(&mut self.a, rd, X0, &next_use);
                if rc {
                    self.emit_update_cr0(X0);
                }
                LowerOutcome::Continue
            }
            138 | 202 | 234 | 136 | 200 | 232 => {
                // adde / addze / addme / subfe / subfze / subfme (OE=0)
                let ra = decode::ra(inst);
                let rd = decode::rd(inst);
                let r_a = self.gpr.read_or_scratch(&mut self.a, ra, X1);
                let r_b = match sub {
                    138 | 136 => self.gpr.read_or_scratch(&mut self.a, decode::rb(inst), X2),
                    202 | 200 => ZR,
                    _ => {
                        self.a.movn(false, X2, 0, 0);
                        X2
                    }
                };
                self.emit_load_c_from_xer_ca();
                if matches!(sub, 138 | 202 | 234) {
                    self.a.adcs32(X0, r_a, r_b);
                } else {
                    // ~rA + rB + CA == rB + NOT(rA) + C (`sbcs`).
                    self.a.sbcs32(X0, r_b, r_a);
                }
                self.emit_set_xer_ca_from_c();
                self.gpr.write_from_scratch(&mut self.a, rd, X0, &next_use);
                if rc {
                    self.emit_update_cr0(X0);
                }
                LowerOutcome::Continue
            }
            104 => {
                // neg[.] (OE=0)
                let ra = decode::ra(inst);
                let rd = decode::rd(inst);
                if let Some(av) = self.gpr.get_imm(ra) {
                    let res = av.wrapping_neg();
                    self.gpr.set_imm(rd, res);
                    if rc {
                        self.emit_update_cr0_const(res);
                    }
                } else {
                    let r_a = self.gpr.lock_read(&mut self.a, ra, &next_use);
                    let r_d = self.gpr.lock_write(&mut self.a, rd, &next_use);
                    self.a.neg32(r_d, r_a);
                    if rc {
                        self.emit_update_cr0(r_d);
                    }
                }
                LowerOutcome::Continue
            }
            75 | 11 => {
                // mulhw[.] / mulhwu[.]
                let ra = decode::ra(inst);
                let rb = decode::rb(inst);
                let rd = decode::rd(inst);
                let r_a = self.gpr.lock_read(&mut self.a, ra, &next_use);
                let r_b = self.gpr.lock_read(&mut self.a, rb, &next_use);
                if sub == 75 {
                    self.a.smull(X16, r_a, r_b);
                } else {
                    self.a.umull(X16, r_a, r_b);
                }
                let r_d = self.gpr.lock_write(&mut self.a, rd, &next_use);
                self.a.lsr64_imm(r_d, X16, 32);
                if rc {
                    self.emit_update_cr0(r_d);
                }
                LowerOutcome::Continue
            }
            491 | 459 => {
                // divw[.] / divwu[.] (OE=0; fall back on /0 or INT_MIN / -1)
                let ra = decode::ra(inst);
                let rb = decode::rb(inst);
                let rd = decode::rd(inst);
                let r_a = self.gpr.lock_read(&mut self.a, ra, &next_use);
                let r_b = self.gpr.lock_read(&mut self.a, rb, &next_use);
                let slow_lbl = self.make_slow_exit(pc, prior_cycles);
                self.a.cbz(false, r_b, slow_lbl);
                if sub == 491 {
                    let ok = self.a.label();
                    self.a.adds_imm(false, ZR, r_b, 1, false); // cmn rb, #1
                    self.a.b_cond(Cond::Ne, ok);
                    self.a.mov_imm32(X16, 0x8000_0000);
                    self.a.cmp32(r_a, X16);
                    self.a.b_cond(Cond::Eq, slow_lbl);
                    self.a.bind(ok);
                    self.a.sdiv(false, X0, r_a, r_b);
                } else {
                    self.a.udiv(false, X0, r_a, r_b);
                }
                self.gpr.write_from_scratch(&mut self.a, rd, X0, &next_use);
                if rc {
                    self.emit_update_cr0(X0);
                }
                LowerOutcome::Continue
            }
            28 | 60 | 444 | 412 | 316 | 476 | 124 | 284 => {
                // and, andc, or, orc, xor, nand, nor, eqv
                let rs = decode::rs(inst);
                let rb = decode::rb(inst);
                let ra = decode::ra(inst);
                if rs == rb && matches!(sub, 28 | 444) {
                    // mr / and rA, rS, rS
                    if let Some(sv) = self.gpr.get_imm(rs) {
                        self.gpr.set_imm(ra, sv);
                        if rc {
                            self.emit_update_cr0_const(sv);
                        }
                    } else {
                        let r_s = self.gpr.lock_read(&mut self.a, rs, &next_use);
                        let r_a = self.gpr.lock_write(&mut self.a, ra, &next_use);
                        if r_a != r_s {
                            self.a.mov32(r_a, r_s);
                        }
                        if rc {
                            self.emit_update_cr0(r_a);
                        }
                    }
                    return LowerOutcome::Continue;
                }
                if rs == rb && matches!(sub, 316 | 60) {
                    self.gpr.set_imm(ra, 0);
                    if rc {
                        self.emit_update_cr0_const(0);
                    }
                    return LowerOutcome::Continue;
                }
                let fold = |s: u32, b: u32| match sub {
                    28 => s & b,
                    60 => s & !b,
                    444 => s | b,
                    412 => s | !b,
                    316 => s ^ b,
                    476 => !(s & b),
                    124 => !(s | b),
                    _ => !(s ^ b),
                };
                if let (Some(sv), Some(bv)) = (self.gpr.get_imm(rs), self.gpr.get_imm(rb)) {
                    let res = fold(sv, bv);
                    self.gpr.set_imm(ra, res);
                    if rc {
                        self.emit_update_cr0_const(res);
                    }
                    return LowerOutcome::Continue;
                }
                let r_s = self.gpr.lock_read(&mut self.a, rs, &next_use);
                let r_b = self.gpr.lock_read(&mut self.a, rb, &next_use);
                let r_a = self.gpr.lock_write(&mut self.a, ra, &next_use);
                match sub {
                    28 => self.a.and32(r_a, r_s, r_b),
                    60 => self.a.bic32(r_a, r_s, r_b),
                    444 => self.a.orr32(r_a, r_s, r_b),
                    412 => self.a.orn_rs(false, r_a, r_s, r_b, Shift::Lsl, 0),
                    316 => self.a.eor32(r_a, r_s, r_b),
                    476 => {
                        self.a.and32(r_a, r_s, r_b);
                        self.a.mvn32(r_a, r_a);
                    }
                    124 => {
                        self.a.orr32(r_a, r_s, r_b);
                        self.a.mvn32(r_a, r_a);
                    }
                    _ => self.a.eon_rs(false, r_a, r_s, r_b, Shift::Lsl, 0),
                }
                if rc {
                    self.emit_update_cr0(r_a);
                }
                LowerOutcome::Continue
            }
            26 | 954 | 922 => {
                // cntlzw[.] / extsb[.] / extsh[.]
                let rs = decode::rs(inst);
                let ra = decode::ra(inst);
                if let Some(sv) = self.gpr.get_imm(rs) {
                    let res = match sub {
                        26 => sv.leading_zeros(),
                        954 => sv as u8 as i8 as i32 as u32,
                        _ => sv as u16 as i16 as i32 as u32,
                    };
                    self.gpr.set_imm(ra, res);
                    if rc {
                        self.emit_update_cr0_const(res);
                    }
                } else {
                    let r_s = self.gpr.lock_read(&mut self.a, rs, &next_use);
                    let r_a = self.gpr.lock_write(&mut self.a, ra, &next_use);
                    match sub {
                        26 => self.a.clz32(r_a, r_s),
                        954 => self.a.sxtb32(r_a, r_s),
                        _ => self.a.sxth32(r_a, r_s),
                    }
                    if rc {
                        self.emit_update_cr0(r_a);
                    }
                }
                LowerOutcome::Continue
            }
            24 | 536 => {
                // slw[.] / srw[.]: 64-bit shift of the zero-extended value by rB & 63.
                let rs = decode::rs(inst);
                let rb = decode::rb(inst);
                let ra = decode::ra(inst);
                let r_s = self.gpr.lock_read(&mut self.a, rs, &next_use);
                let r_b = self.gpr.lock_read(&mut self.a, rb, &next_use);
                let r_a = self.gpr.lock_write(&mut self.a, ra, &next_use);
                if sub == 24 {
                    self.a.lslv(true, X16, r_s, r_b);
                    self.a.mov32(r_a, X16);
                } else {
                    self.a.lsrv(true, r_a, r_s, r_b);
                }
                if rc {
                    self.emit_update_cr0(r_a);
                }
                LowerOutcome::Continue
            }
            792 => {
                // sraw[.]
                let rs = decode::rs(inst);
                let rb = decode::rb(inst);
                let ra = decode::ra(inst);
                let r_s = self.gpr.lock_read(&mut self.a, rs, &next_use);
                let r_b = self.gpr.lock_read(&mut self.a, rb, &next_use);
                self.a.sxtw(X16, r_s);
                self.a.asrv(true, X17, X16, r_b);
                self.a.lslv(true, X0, X17, r_b);
                self.a.cmp64(X0, X16);
                self.a.cset32(X0, Cond::Ne);
                self.a.and_rs(false, X0, X0, X16, Shift::Lsr, 31);
                let r_a = self.gpr.lock_write(&mut self.a, ra, &next_use);
                self.a.mov32(r_a, X17);
                self.emit_set_xer_ca_from_reg(X0);
                if rc {
                    self.emit_update_cr0(r_a);
                }
                LowerOutcome::Continue
            }
            824 => {
                // srawi[.]
                let rs = decode::rs(inst);
                let ra = decode::ra(inst);
                let sh = decode::sh(inst);
                let r_s = self.gpr.lock_read(&mut self.a, rs, &next_use);
                if sh == 0 {
                    let r_a = self.gpr.lock_write(&mut self.a, ra, &next_use);
                    if r_a != r_s {
                        self.a.mov32(r_a, r_s);
                    }
                    self.emit_set_xer_ca_from_reg(ZR);
                    if rc {
                        self.emit_update_cr0(r_a);
                    }
                } else {
                    self.a.tst32_const(r_s, (1u32 << sh) - 1, X16);
                    self.a.cset32(X0, Cond::Ne);
                    self.a.and_rs(false, X0, X0, r_s, Shift::Lsr, 31);
                    let r_a = self.gpr.lock_write(&mut self.a, ra, &next_use);
                    self.a.asr32_imm(r_a, r_s, sh);
                    self.emit_set_xer_ca_from_reg(X0);
                    if rc {
                        self.emit_update_cr0(r_a);
                    }
                }
                LowerOutcome::Continue
            }
            19 => {
                // mfcr: SWAR-pack cr_fields[0..8] into rD.
                let rd = decode::rd(inst);
                self.a.ldr64(X0, R_CTX, off!(cr_fields));
                self.a.rev64(X0, X0);
                self.a.orr_rs(true, X0, X0, X0, Shift::Lsr, 4);
                let ok = self.a.try_and_imm(true, X0, X0, 0x00FF_00FF_00FF_00FF);
                debug_assert!(ok);
                self.a.orr_rs(true, X0, X0, X0, Shift::Lsr, 8);
                let ok = self.a.try_and_imm(true, X0, X0, 0x0000_FFFF_0000_FFFF);
                debug_assert!(ok);
                self.a.orr_rs(true, X0, X0, X0, Shift::Lsr, 16);
                self.a.mov32(X0, X0);
                self.gpr.write_from_scratch(&mut self.a, rd, X0, &next_use);
                LowerOutcome::Continue
            }
            144 => {
                // mtcrf
                let crm = decode::crm(inst);
                let rs = decode::rs(inst);
                let r_s = self.gpr.read_or_scratch(&mut self.a, rs, X0);
                if crm == 0xFF {
                    // SWAR-spread nibbles into bytes, then byte-reverse.
                    self.a.mov32(X16, r_s);
                    self.a.orr_rs(true, X16, X16, X16, Shift::Lsl, 16);
                    let ok = self.a.try_and_imm(true, X16, X16, 0x0000_FFFF_0000_FFFF);
                    debug_assert!(ok);
                    self.a.orr_rs(true, X16, X16, X16, Shift::Lsl, 8);
                    let ok = self.a.try_and_imm(true, X16, X16, 0x00FF_00FF_00FF_00FF);
                    debug_assert!(ok);
                    self.a.orr_rs(true, X16, X16, X16, Shift::Lsl, 4);
                    let ok = self.a.try_and_imm(true, X16, X16, 0x0F0F_0F0F_0F0F_0F0F);
                    debug_assert!(ok);
                    self.a.rev64(X16, X16);
                    self.a.str64(X16, R_CTX, off!(cr_fields));
                } else {
                    for f in 0..8u32 {
                        if (crm & (1 << (7 - f))) != 0 {
                            self.a.ubfx(false, X16, r_s, 28 - f * 4, 4);
                            self.a.strb(X16, R_CTX, off!(cr_fields) + f);
                        }
                    }
                }
                LowerOutcome::Continue
            }
            83 => {
                // mfmsr
                if !self.cfg.supervisor {
                    return LowerOutcome::Fallback;
                }
                let rd = decode::rd(inst);
                let r_d = self.gpr.lock_write(&mut self.a, rd, &next_use);
                self.a.ldr32(r_d, R_CTX, off!(msr));
                LowerOutcome::Continue
            }
            146 => {
                // mtmsr: inline EE/RI update, clean LIMIT exit on mode/IRQ change.
                if !self.cfg.supervisor {
                    return LowerOutcome::Fallback;
                }
                let rs = decode::rs(inst);
                let slow_lbl = self.make_slow_exit(pc, prior_cycles);
                let snap = self.capture_snapshot();
                let mode_or_irq = self.a.label();
                let store_lbl = self.a.label();
                self.gpr.load_into_scratch(&mut self.a, X0, rs);
                let fp_ok = self.a.label();
                self.a.tst32_const(X0, msr_bits::FE0 | msr_bits::FE1, X16);
                self.a.b_cond(Cond::Eq, fp_ok);
                self.a.ldr32(X16, R_CTX, off!(fpscr));
                self.a.tst32_const(X16, fpscr_bits::FEX, X17);
                self.a.b_cond(Cond::Ne, slow_lbl);
                self.a.bind(fp_ok);
                self.a.ldr32(X1, R_CTX, off!(msr));
                self.a.eor32(X1, X1, X0);
                self.a.tst32_const(X1, !(msr_bits::EE | msr_bits::RI), X16);
                self.a.b_cond(Cond::Ne, mode_or_irq);
                self.a.tbz(X0, msr_bits::EE.trailing_zeros(), store_lbl);
                self.a.ldr32(X16, R_CTX, off!(irq_pending));
                self.a.cbnz(false, X16, mode_or_irq);
                self.a.bind(store_lbl);
                self.a.str32(X0, R_CTX, off!(msr));
                self.mtmsr_exits.push(MtmsrExit {
                    label: mode_or_irq,
                    pc,
                    prior_cycles,
                    cost,
                    snap,
                });
                LowerOutcome::Continue
            }
            339 => {
                // mfspr
                let idx = decode::spr_index(inst);
                let rd = decode::rd(inst);
                let ctx_field = match idx {
                    spr::XER => Some(off!(xer)),
                    spr::LR => Some(off!(lr)),
                    spr::CTR => Some(off!(ctr)),
                    _ => None,
                };
                if let Some(field) = ctx_field {
                    let r_d = self.gpr.lock_write(&mut self.a, rd, &next_use);
                    self.a.ldr32(r_d, R_CTX, field);
                    return LowerOutcome::Continue;
                }
                match idx {
                    spr::DEC => LowerOutcome::Fallback,
                    spr::TL | spr::TU => self.lower_mftb(pc, prior_cycles, inst, idx),
                    spr::UMMCR0
                    | spr::UMMCR1
                    | spr::UPMC1
                    | spr::UPMC2
                    | spr::UPMC3
                    | spr::UPMC4
                    | spr::USIA => {
                        let backing = match idx {
                            spr::UMMCR0 => spr::MMCR0,
                            spr::UMMCR1 => spr::MMCR1,
                            spr::UPMC1 => spr::PMC1,
                            spr::UPMC2 => spr::PMC2,
                            spr::UPMC3 => spr::PMC3,
                            spr::UPMC4 => spr::PMC4,
                            _ => spr::SIA,
                        };
                        let r_d = self.gpr.lock_write(&mut self.a, rd, &next_use);
                        self.a.ldr64(X16, R_CTX, off!(spr_ptr));
                        self.a.ldr32(r_d, X16, (backing * 4) as u32);
                        LowerOutcome::Continue
                    }
                    spr::WPAR | spr::IABR if self.cfg.supervisor => {
                        let r_d = self.gpr.lock_write(&mut self.a, rd, &next_use);
                        self.a.ldr64(X16, R_CTX, off!(spr_ptr));
                        self.a.ldr32(r_d, X16, (idx * 4) as u32);
                        self.a.and32_const(r_d, r_d, !1, X16);
                        LowerOutcome::Continue
                    }
                    _ if self.cfg.supervisor => {
                        let r_d = self.gpr.lock_write(&mut self.a, rd, &next_use);
                        self.a.ldr64(X16, R_CTX, off!(spr_ptr));
                        self.a.ldr32(r_d, X16, (idx * 4) as u32);
                        LowerOutcome::Continue
                    }
                    _ => LowerOutcome::Fallback,
                }
            }
            371 => {
                // mftb (268 = TBL, 269 = TBU)
                let idx = decode::spr_index(inst);
                if matches!(idx, spr::TL | spr::TU) {
                    self.lower_mftb(pc, prior_cycles, inst, idx)
                } else {
                    LowerOutcome::Fallback
                }
            }
            467 => {
                // mtspr
                let idx = decode::spr_index(inst);
                let rs = decode::rs(inst);
                match idx {
                    spr::XER => LowerOutcome::Fallback,
                    spr::LR | spr::CTR => {
                        let field = if idx == spr::LR { off!(lr) } else { off!(ctr) };
                        let r_s = self.gpr.read_or_scratch(&mut self.a, rs, X16);
                        self.a.str32(r_s, R_CTX, field);
                        LowerOutcome::Continue
                    }
                    spr::HID0 if self.cfg.supervisor => {
                        let r_s = self.gpr.read_or_scratch(&mut self.a, rs, X0);
                        self.a.and32_const(X0, r_s, !(hid0_bits::ICFI | hid0_bits::DCFI), X16);
                        self.a.ldr64(X16, R_CTX, off!(spr_ptr));
                        self.a.str32(X0, X16, (spr::HID0 * 4) as u32);
                        LowerOutcome::Continue
                    }
                    spr::DSISR
                    | spr::DAR
                    | spr::SRR0
                    | spr::SRR1
                    | spr::SPRG0..=spr::SPRG3
                    | spr::DMAU
                    | spr::MMCR0
                    | spr::MMCR1
                    | spr::PMC1..=spr::PMC4
                    | spr::SIA
                        if self.cfg.supervisor =>
                    {
                        let r_s = self.gpr.read_or_scratch(&mut self.a, rs, X0);
                        self.a.ldr64(X16, R_CTX, off!(spr_ptr));
                        self.a.str32(r_s, X16, (idx * 4) as u32);
                        LowerOutcome::Continue
                    }
                    spr::GQR0..=spr::GQR7 if self.cfg.supervisor && idx != spr::GQR0 => {
                        let r_s = self.gpr.read_or_scratch(&mut self.a, rs, X0);
                        self.a.ldr64(X16, R_CTX, off!(spr_ptr));
                        self.a.str32(r_s, X16, (idx * 4) as u32);
                        LowerOutcome::Continue
                    }
                    _ => LowerOutcome::Fallback,
                }
            }
            23 => self.lower_mem1_load(pc, prior_cycles, cost, inst, 4, false, false, true, false),
            55 => self.lower_mem1_load(pc, prior_cycles, cost, inst, 4, false, false, true, true),
            87 => self.lower_mem1_load(pc, prior_cycles, cost, inst, 1, false, false, true, false),
            119 => self.lower_mem1_load(pc, prior_cycles, cost, inst, 1, false, false, true, true),
            151 => self.lower_mem1_store(pc, prior_cycles, cost, inst, 4, false, true, false),
            183 => self.lower_mem1_store(pc, prior_cycles, cost, inst, 4, false, true, true),
            215 => self.lower_mem1_store(pc, prior_cycles, cost, inst, 1, false, true, false),
            247 => self.lower_mem1_store(pc, prior_cycles, cost, inst, 1, false, true, true),
            279 => self.lower_mem1_load(pc, prior_cycles, cost, inst, 2, false, false, true, false),
            311 => self.lower_mem1_load(pc, prior_cycles, cost, inst, 2, false, false, true, true),
            343 => self.lower_mem1_load(pc, prior_cycles, cost, inst, 2, true, false, true, false),
            375 => self.lower_mem1_load(pc, prior_cycles, cost, inst, 2, true, false, true, true),
            407 => self.lower_mem1_store(pc, prior_cycles, cost, inst, 2, false, true, false),
            439 => self.lower_mem1_store(pc, prior_cycles, cost, inst, 2, false, true, true),
            534 => self.lower_mem1_load(pc, prior_cycles, cost, inst, 4, false, true, true, false),
            535 => self.lower_fp_load(pc, prior_cycles, cost, inst, false, true, false),
            567 => self.lower_fp_load(pc, prior_cycles, cost, inst, false, true, true),
            599 => self.lower_fp_load(pc, prior_cycles, cost, inst, true, true, false),
            631 => self.lower_fp_load(pc, prior_cycles, cost, inst, true, true, true),
            662 => self.lower_mem1_store(pc, prior_cycles, cost, inst, 4, true, true, false),
            663 => self.lower_fp_store(pc, prior_cycles, cost, inst, false, false, true, false),
            695 => self.lower_fp_store(pc, prior_cycles, cost, inst, false, false, true, true),
            727 => self.lower_fp_store(pc, prior_cycles, cost, inst, true, false, true, false),
            759 => self.lower_fp_store(pc, prior_cycles, cost, inst, true, false, true, true),
            790 => self.lower_mem1_load(pc, prior_cycles, cost, inst, 2, false, true, true, false),
            918 => self.lower_mem1_store(pc, prior_cycles, cost, inst, 2, true, true, false),
            983 => self.lower_fp_store(pc, prior_cycles, cost, inst, false, true, true, false),
            54 | 86 | 246 | 278 => LowerOutcome::Continue,
            598 | 854 => {
                // sync / eieio: flush staged WGP bursts first.
                let snap = self.capture_snapshot();
                let flush_lbl = self.a.label();
                self.a.ldr32(X16, R_CTX, off!(wgp_len));
                self.a.cbnz(false, X16, flush_lbl);
                self.wgp_sync_flushes.push(WgpSyncFlush {
                    label: flush_lbl,
                    pc,
                    prior_cycles,
                    cost,
                    snap,
                });
                LowerOutcome::Continue
            }
            470 if self.cfg.supervisor => LowerOutcome::Continue,
            1014 if self.cfg.fast_mem1_mode != 0 && self.cfg.mem1_len >= 4096 => {
                // dcbz: zero a 32-byte MEM1 line if HID0.DCE == 1 and the page has no code.
                let (ea_reg, _) = self.emit_ea(inst, true, false, None);
                if ea_reg != X0 {
                    self.a.mov32(X0, ea_reg);
                }
                let slow_lbl = self.make_slow_exit(pc, prior_cycles);
                self.a.ldr64(X16, R_CTX, off!(spr_ptr));
                self.a.ldr32(X16, X16, (spr::HID0 * 4) as u32);
                self.a.tbz(X16, hid0_bits::DCE.trailing_zeros(), slow_lbl);
                self.emit_soft_mem1_check(32, slow_lbl);
                self.a.and32_const(X1, X1, !31, X16);
                self.a.ldr64(X2, R_CTX, off!(mem1_ptr));
                self.a.add64_uxtw(X2, X2, X1, 0);
                self.a.stp64(ZR, ZR, X2, 0);
                self.a.stp64(ZR, ZR, X2, 16);
                LowerOutcome::Continue
            }
            _ => LowerOutcome::Fallback,
        }
    }

    /// Branches to `hit` if the 4 KiB MEM1 page of physical `w_phys` holds compiled
    /// code (clobbers x16, x17).
    pub(crate) fn emit_code_page_check(&mut self, phys: Reg64, hit: Label64) {
        self.a.lsr32_imm(X17, phys, 12);
        self.a.ldr64(X16, R_CTX, off!(code_pages_ptr));
        self.a.ldrb_rr(X16, X16, X17);
        self.a.cbnz(false, X16, hit);
    }

    /// Lowers `mftb`: `(cycles_now - tb_anchor_cycle) / 12 + tb_anchor_val`.
    fn lower_mftb(&mut self, pc: u32, prior_cycles: u32, inst: u32, idx: usize) -> LowerOutcome {
        let rd = decode::rd(inst);
        let next_use = *self.gpr_next_use();
        let (rd_slot, r_d) = self.gpr.prepare_faultable_write(&mut self.a, rd, &next_use);
        let slow_lbl = self.make_slow_exit(pc, prior_cycles);
        // cycles_now = limit - downcount + prior_cycles
        self.a.ldr64(X0, R_CTX, off!(limit));
        self.a.sub64(X0, X0, R_DC);
        if prior_cycles != 0 {
            self.a.add64_const(X0, X0, i64::from(prior_cycles), X1);
        }
        self.a.ldr64(X1, R_CTX, off!(tb_anchor_cycle));
        self.a.subs_rs(true, X0, X0, X1, Shift::Lsl, 0);
        self.a.b_cond(Cond::Cc, slow_lbl);
        // Exact for all u64: (x * 0xAAAA_AAAA_AAAA_AAAB) >> 67 == x / 12.
        self.a.mov_imm64(X1, 0xAAAA_AAAA_AAAA_AAAB);
        self.a.umulh(X0, X0, X1);
        self.a.lsr64_imm(X0, X0, 3);
        self.a.ldr64(X1, R_CTX, off!(tb_anchor_val));
        self.a.add64(X0, X0, X1);
        self.a.ldr64(X1, R_CTX, off!(spr_ptr));
        self.a.str32(X0, X1, (spr::TL * 4) as u32);
        self.a.lsr64_imm(X2, X0, 32);
        self.a.str32(X2, X1, (spr::TU * 4) as u32);
        if idx == spr::TL {
            self.a.mov32(r_d, X0);
        } else {
            self.a.mov32(r_d, X2);
        }
        self.gpr.commit_faultable_write(rd, rd_slot);
        LowerOutcome::Continue
    }
}

/// Converts `f64` bit pattern in `x0` to big-endian `f32` bits in `w0` with
/// Gekko FTZ (`exp <= 896` -> signed zero). Clobbers `x1`, `x2`.
pub(crate) fn emit_ftz_conv_be(a: &mut Asm64) {
    a.ubfx(true, X1, X0, 52, 11);
    a.subs_imm(false, ZR, X1, 896, false);
    let normal = a.label();
    let done = a.label();
    a.b_cond(Cond::Hi, normal);
    a.lsr64_imm(X0, X0, 63);
    a.lsl32_imm(X0, X0, 31);
    a.b(done);
    a.bind(normal);
    a.lsr64_imm(X1, X0, 32);
    a.and32_const(X1, X1, 0xC000_0000, X2);
    a.ubfx(true, X0, X0, 29, 30);
    a.orr32(X0, X0, X1);
    a.bind(done);
    a.rev32(X0, X0);
}

impl BlockCompiler {
    /// Fuses `cmp*` or `Rc=1` integer ALU ops with an adjacent conditional branch
    /// (`bc`/`bclr`/`bcctr`), keeping host NZCV intact across CR write + reg flush.
    #[allow(clippy::too_many_arguments)]
    fn try_lower_fused_cmp_branch(
        &mut self,
        idx: usize,
        pc: u32,
        inst: u32,
        next_inst: u32,
        slice: &[u32],
        prior_cycles: u32,
        cost: u32,
        next_cost: u32,
    ) -> Option<u32> {
        let op = decode::opcd(inst);
        let (crf, signed, cmp_kind) = match op {
            10 => (decode::crfd(inst), false, 0u8), // cmpli
            11 => (decode::crfd(inst), true, 1u8),  // cmpi
            31 if decode::subop10(inst) == 0 => (decode::crfd(inst), true, 2u8), // cmp
            31 if decode::subop10(inst) == 32 => (decode::crfd(inst), false, 3u8), // cmpl
            28 => (0, true, 4u8),                   // andi.
            29 => (0, true, 5u8),                   // andis.
            31 if decode::subop10(inst) == 444 && decode::rc(inst) => (0, true, 6u8), // or. / mr.
            31 if decode::subop10(inst) == 28 && decode::rc(inst) => (0, true, 7u8), // and.
            31 if decode::subop10(inst) == 316 && decode::rc(inst) => (0, true, 8u8), // xor.
            21 if decode::rc(inst) => (0, true, 9u8), // rlwinm.
            31 if decode::subop10(inst) == 266 && decode::rc(inst) => (0, true, 10u8), // add.
            31 if decode::subop10(inst) == 40 && decode::rc(inst) => (0, true, 11u8), // subf.
            _ => return None,
        };
        if !can_fuse_cr_branch(next_inst, crf) {
            return None;
        }

        let next_pc = pc.wrapping_add(4);
        let total_cycles = prior_cycles + cost + next_cost;
        let bo = decode::bo(next_inst);
        let bi = decode::bi(next_inst);
        let branch_if_true = (bo & 8) != 0;
        let cond_bit = bi & 3; // 0 = LT, 1 = GT, 2 = EQ

        // Materialize any deferred FPRF BEFORE emitting the `cmp` so NZCV stays live.
        self.flush_deferred_fprf();

        let next_use = *self.gpr_next_use();
        let mut const_ord: Option<core::cmp::Ordering> = None;
        match cmp_kind {
            0 | 1 => {
                let ra = decode::ra(inst);
                if let Some(av) = self.gpr.get_imm(ra) {
                    const_ord = Some(if signed {
                        (av as i32).cmp(&decode::simm16(inst))
                    } else {
                        av.cmp(&decode::uimm16(inst))
                    });
                } else {
                    let r_a = self.gpr.lock_read(&mut self.a, ra, &next_use);
                    let imm =
                        if signed { decode::simm16(inst) as u32 } else { decode::uimm16(inst) };
                    self.a.cmp32_const(r_a, imm, X16);
                    self.gpr.unlock_all();
                }
            }
            2 | 3 => {
                let ra = decode::ra(inst);
                let rb = decode::rb(inst);
                match (self.gpr.get_imm(ra), self.gpr.get_imm(rb)) {
                    (Some(av), Some(bv)) => {
                        const_ord =
                            Some(if signed { (av as i32).cmp(&(bv as i32)) } else { av.cmp(&bv) });
                    }
                    (None, Some(bv)) => {
                        let r_a = self.gpr.lock_read(&mut self.a, ra, &next_use);
                        self.a.cmp32_const(r_a, bv, X16);
                        self.gpr.unlock_all();
                    }
                    _ => {
                        let r_a = self.gpr.lock_read(&mut self.a, ra, &next_use);
                        let r_b = self.gpr.lock_read(&mut self.a, rb, &next_use);
                        self.a.cmp32(r_a, r_b);
                        self.gpr.unlock_all();
                    }
                }
            }
            4 | 5 => {
                let imm =
                    if cmp_kind == 5 { decode::uimm16(inst) << 16 } else { decode::uimm16(inst) };
                let rs = decode::rs(inst);
                let ra = decode::ra(inst);
                if let Some(sv) = self.gpr.get_imm(rs) {
                    let res = sv & imm;
                    self.gpr.set_imm(ra, res);
                    const_ord = Some((res as i32).cmp(&0));
                } else {
                    let r_s = self.gpr.lock_read(&mut self.a, rs, &next_use);
                    let r_a = self.gpr.lock_write(&mut self.a, ra, &next_use);
                    self.a.and32_const(r_a, r_s, imm, X16);
                    self.a.subs_imm(false, ZR, r_a, 0, false);
                    self.gpr.unlock_all();
                }
            }
            6..=8 => {
                let rs = decode::rs(inst);
                let rb = decode::rb(inst);
                let ra = decode::ra(inst);
                if rs == rb {
                    if cmp_kind == 8 {
                        self.gpr.set_imm(ra, 0);
                        const_ord = Some(core::cmp::Ordering::Equal);
                    } else if let Some(sv) = self.gpr.get_imm(rs) {
                        self.gpr.set_imm(ra, sv);
                        const_ord = Some((sv as i32).cmp(&0));
                    } else {
                        let r_s = self.gpr.lock_read(&mut self.a, rs, &next_use);
                        let r_a = self.gpr.lock_write(&mut self.a, ra, &next_use);
                        if r_a != r_s {
                            self.a.mov32(r_a, r_s);
                        }
                        self.a.subs_imm(false, ZR, r_a, 0, false);
                        self.gpr.unlock_all();
                    }
                } else if let (Some(sv), Some(bv)) = (self.gpr.get_imm(rs), self.gpr.get_imm(rb)) {
                    let res = match cmp_kind {
                        6 => sv | bv,
                        7 => sv & bv,
                        _ => sv ^ bv,
                    };
                    self.gpr.set_imm(ra, res);
                    const_ord = Some((res as i32).cmp(&0));
                } else {
                    let r_s = self.gpr.lock_read(&mut self.a, rs, &next_use);
                    let r_b = self.gpr.lock_read(&mut self.a, rb, &next_use);
                    let r_a = self.gpr.lock_write(&mut self.a, ra, &next_use);
                    match cmp_kind {
                        6 => self.a.orr32(r_a, r_s, r_b),
                        7 => self.a.and32(r_a, r_s, r_b),
                        _ => self.a.eor32(r_a, r_s, r_b),
                    }
                    self.a.subs_imm(false, ZR, r_a, 0, false);
                    self.gpr.unlock_all();
                }
            }
            9 => {
                let mask = decode::make_rotation_mask(decode::mb(inst), decode::me(inst));
                let sh = decode::sh(inst);
                let rs = decode::rs(inst);
                let ra = decode::ra(inst);
                if let Some(sv) = self.gpr.get_imm(rs) {
                    let res = sv.rotate_left(sh) & mask;
                    self.gpr.set_imm(ra, res);
                    const_ord = Some((res as i32).cmp(&0));
                } else {
                    let r_s = self.gpr.lock_read(&mut self.a, rs, &next_use);
                    let r_a = self.gpr.lock_write(&mut self.a, ra, &next_use);
                    self.emit_rlwinm(r_a, r_s, sh, mask);
                    self.a.subs_imm(false, ZR, r_a, 0, false);
                    self.gpr.unlock_all();
                }
            }
            10 | 11 => {
                let ra = decode::ra(inst);
                let rb = decode::rb(inst);
                let rd = decode::rd(inst);
                if cmp_kind == 11 && ra == rb {
                    self.gpr.set_imm(rd, 0);
                    const_ord = Some(core::cmp::Ordering::Equal);
                } else if let (Some(av), Some(bv)) = (self.gpr.get_imm(ra), self.gpr.get_imm(rb)) {
                    let res =
                        if cmp_kind == 10 { av.wrapping_add(bv) } else { bv.wrapping_sub(av) };
                    self.gpr.set_imm(rd, res);
                    const_ord = Some((res as i32).cmp(&0));
                } else {
                    let r_a = self.gpr.lock_read(&mut self.a, ra, &next_use);
                    let r_b = self.gpr.lock_read(&mut self.a, rb, &next_use);
                    let r_d = self.gpr.lock_write(&mut self.a, rd, &next_use);
                    if cmp_kind == 10 {
                        self.a.add32(r_d, r_a, r_b);
                    } else {
                        self.a.sub32(r_d, r_b, r_a);
                    }
                    self.a.subs_imm(false, ZR, r_d, 0, false);
                    self.gpr.unlock_all();
                }
            }
            _ => unreachable!(),
        }

        if let Some(ord) = const_ord {
            self.emit_cr_const(crf, ord);
            self.flush_all_regs();
            let bit_set = match cond_bit {
                0 => ord == core::cmp::Ordering::Less,
                1 => ord == core::cmp::Ordering::Greater,
                _ => ord == core::cmp::Ordering::Equal,
            };
            self.emit_branch_outcome_static(
                next_pc,
                next_inst,
                total_cycles,
                bit_set == branch_if_true,
                slice,
                idx + 1,
            );
            return Some(cost + next_cost);
        }

        self.emit_cr_from_flags(crf, signed);
        self.flush_all_regs();

        let not_taken_cond = match (cond_bit, signed, branch_if_true) {
            (0, true, true) => Cond::Ge,
            (0, true, false) => Cond::Lt,
            (0, false, true) => Cond::Cs,
            (0, false, false) => Cond::Cc,
            (1, true, true) => Cond::Le,
            (1, true, false) => Cond::Gt,
            (1, false, true) => Cond::Ls,
            (1, false, false) => Cond::Hi,
            (2, _, true) => Cond::Ne,
            (2, _, false) => Cond::Eq,
            _ => unreachable!(),
        };

        let not_taken = self.a.label();
        let fallthrough = next_pc.wrapping_add(4);
        if decode::opcd(next_inst) == 16 {
            let disp = decode::branch_bd(next_inst);
            let target = if decode::aa(next_inst) { disp } else { next_pc.wrapping_add(disp) };
            let poll_ff = self.cfg.fast_mem1_mode != 0
                && !decode::lk(next_inst)
                && target == self.start_pc
                && is_idempotent_poll_loop(&slice[..=idx]);
            if decode::lk(next_inst) {
                self.a.mov_imm32(X16, fallthrough);
                self.a.str32(X16, R_CTX, off!(lr));
            }
            self.a.b_cond(not_taken_cond, not_taken);
            if poll_ff {
                self.emit_poll_fast_forward_exit(target, total_cycles);
            } else {
                self.emit_direct_exit(target, total_cycles);
            }
            self.a.bind(not_taken);
            self.emit_direct_exit(fallthrough, total_cycles);
        } else {
            let is_ctr = decode::subop10(next_inst) == 528;
            self.a.ldr32(X0, R_CTX, if is_ctr { off!(ctr) } else { off!(lr) });
            if decode::lk(next_inst) {
                self.a.mov_imm32(X16, fallthrough);
                self.a.str32(X16, R_CTX, off!(lr));
            }
            self.a.b_cond(not_taken_cond, not_taken);
            self.a.and32_const(X0, X0, !3, X16);
            self.emit_indirect_dispatch_exit(total_cycles, !is_ctr && !decode::lk(next_inst));
            self.a.bind(not_taken);
            self.emit_direct_exit(fallthrough, total_cycles);
        }

        Some(cost + next_cost)
    }

    fn emit_branch_outcome_static(
        &mut self,
        branch_pc: u32,
        branch_inst: u32,
        total_cycles: u32,
        taken: bool,
        slice: &[u32],
        branch_idx: usize,
    ) {
        let fallthrough = branch_pc.wrapping_add(4);
        if decode::opcd(branch_inst) == 16 {
            if decode::lk(branch_inst) {
                self.a.mov_imm32(X16, fallthrough);
                self.a.str32(X16, R_CTX, off!(lr));
            }
            if taken {
                let disp = decode::branch_bd(branch_inst);
                let target =
                    if decode::aa(branch_inst) { disp } else { branch_pc.wrapping_add(disp) };
                let poll_ff = self.cfg.fast_mem1_mode != 0
                    && !decode::lk(branch_inst)
                    && target == self.start_pc
                    && is_idempotent_poll_loop(&slice[..branch_idx]);
                if poll_ff {
                    self.emit_poll_fast_forward_exit(target, total_cycles);
                } else {
                    self.emit_direct_exit(target, total_cycles);
                }
            } else {
                self.emit_direct_exit(fallthrough, total_cycles);
            }
        } else {
            let is_ctr = decode::subop10(branch_inst) == 528;
            if taken {
                self.a.ldr32(X0, R_CTX, if is_ctr { off!(ctr) } else { off!(lr) });
                if decode::lk(branch_inst) {
                    self.a.mov_imm32(X16, fallthrough);
                    self.a.str32(X16, R_CTX, off!(lr));
                }
                self.a.and32_const(X0, X0, !3, X16);
                self.emit_indirect_dispatch_exit(total_cycles, !is_ctr && !decode::lk(branch_inst));
            } else {
                if decode::lk(branch_inst) {
                    self.a.mov_imm32(X16, fallthrough);
                    self.a.str32(X16, R_CTX, off!(lr));
                }
                self.emit_direct_exit(fallthrough, total_cycles);
            }
        }
    }

    /// Computes raw 32-bit guest effective address, returning `(reg, known_ea)`.
    /// Uses `X0` unless `!indexed && !update && simm == 0 && ra != 0` with `ra`
    /// already live in a locked host register.
    pub(crate) fn emit_ea(
        &mut self,
        inst: u32,
        indexed: bool,
        update: bool,
        simm_override: Option<i32>,
    ) -> (Reg64, Option<u32>) {
        let ra = decode::ra(inst);
        let next_use = *self.gpr_next_use();
        if indexed {
            let rb = decode::rb(inst);
            if !update && ra == 0 {
                if let Some(bv) = self.gpr.get_imm(rb) {
                    self.a.mov_imm32(X0, bv);
                    return (X0, Some(bv));
                }
                let r_b = self.gpr.lock_read(&mut self.a, rb, &next_use);
                self.a.mov32(X0, r_b);
                (X0, None)
            } else {
                match (self.gpr.get_imm(ra), self.gpr.get_imm(rb)) {
                    (Some(av), Some(bv)) => {
                        let ea = av.wrapping_add(bv);
                        self.a.mov_imm32(X0, ea);
                        (X0, Some(ea))
                    }
                    (None, Some(bv)) => {
                        let r_a = self.gpr.lock_read(&mut self.a, ra, &next_use);
                        self.a.add32_const(X0, r_a, bv, X16);
                        (X0, None)
                    }
                    (Some(av), None) => {
                        let r_b = self.gpr.lock_read(&mut self.a, rb, &next_use);
                        self.a.add32_const(X0, r_b, av, X16);
                        (X0, None)
                    }
                    (None, None) => {
                        let r_a = self.gpr.lock_read(&mut self.a, ra, &next_use);
                        let r_b = self.gpr.lock_read(&mut self.a, rb, &next_use);
                        self.a.add32(X0, r_a, r_b);
                        (X0, None)
                    }
                }
            }
        } else {
            let simm = simm_override.unwrap_or_else(|| decode::simm16(inst));
            if !update && ra == 0 {
                self.a.mov_imm32(X0, simm as u32);
                (X0, Some(simm as u32))
            } else if let Some(av) = self.gpr.get_imm(ra) {
                let ea = av.wrapping_add(simm as u32);
                self.a.mov_imm32(X0, ea);
                (X0, Some(ea))
            } else {
                let r_a = self.gpr.lock_read(&mut self.a, ra, &next_use);
                if simm == 0 && !update {
                    (r_a, None)
                } else {
                    self.a.add32_const(X0, r_a, simm as u32, X16);
                    (X0, None)
                }
            }
        }
    }

    /// Software-fastmem address check: translates raw EA in `w0` -> physical MEM1
    /// offset in `w1`, branching to `fail_lbl` if non-MEM1 (preserves `w0`).
    pub(crate) fn emit_soft_mem1_check(&mut self, size: u32, fail_lbl: Label64) {
        if self.cfg.fast_mem1_mode == 2 {
            self.a.and32_const(X1, X0, 0xBFFF_FFFF, X16);
            self.a.eor32_const(X1, X1, 0x8000_0000, X16);
        } else {
            self.a.mov32(X1, X0);
        }
        let max_start = self.cfg.mem1_len.saturating_sub(size - 1);
        self.a.cmp32_const(X1, max_start, X16);
        self.a.b_cond(Cond::Cs, fail_lbl);
    }

    /// Software-fastmem 2-level SMC guard for a store of `size` bytes at phys `w1`
    /// (preserves `w0` and `w1`; clobbers x16, x17).
    pub(crate) fn emit_smc_guard(&mut self, pc: u32, prior_cycles: u32, size: u32) {
        let smc_exit_label = self.make_smc_exit(pc, prior_cycles);
        let check_label = self.a.label();
        let resume_label = self.a.label();
        self.emit_code_page_check(X1, check_label);
        self.a.bind(resume_label);
        self.smc_l2_checks.push(SmcL2Check { check_label, resume_label, smc_exit_label, size });
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_mem1_load(
        &mut self,
        pc: u32,
        prior_cycles: u32,
        cost: u32,
        inst: u32,
        size: u32,
        signed_half: bool,
        byte_reversed: bool,
        indexed: bool,
        update: bool,
    ) -> LowerOutcome {
        if self.cfg.fast_mem1_mode == 0 || self.cfg.mem1_len < 4096 {
            return LowerOutcome::Fallback;
        }
        let rd = decode::rd(inst);
        let ra = decode::ra(inst);
        let next_use = *self.gpr_next_use();
        let (ea_reg, known_ea) = self.emit_ea(inst, indexed, update, None);
        let (rd_slot, r_rd) = self.gpr.prepare_faultable_write(&mut self.a, rd, &next_use);
        let slow_lbl = self.make_slow_exit(pc, prior_cycles);
        let can_be_mmio = !byte_reversed && !matches!(ra, 1 | 2 | 13) && (indexed || ra != 0);
        let (stub_lbl, resume_lbl) = if can_be_mmio {
            let s = self.a.label();
            let r = self.a.label();
            let snap = self.capture_snapshot();
            self.fastmem_load_stubs.push(FastmemLoadStub {
                stub_label: s,
                resume_label: r,
                slow_label: slow_lbl,
                pc,
                prior_cycles,
                cost,
                size,
                signed_half,
                rd,
                r_rd,
                update,
                ra,
                ea_reg,
                snap,
            });
            (s, Some(r))
        } else {
            (slow_lbl, None)
        };

        if self.fastmem_active() {
            let skip_high = known_ea.is_some_and(|ea| ea >= 0x8000_0000)
                || (!indexed && ra != 0 && self.gpr.is_high_base(ra));
            if !skip_high {
                self.a.tbz(ea_reg, 31, slow_lbl);
            }
            let fault_word = self.a.word_len();
            match size {
                1 => self.a.ldrb_uxtw(r_rd, R_MEM, ea_reg),
                2 => self.a.ldrh_uxtw(r_rd, R_MEM, ea_reg),
                4 => self.a.ldr32_uxtw(r_rd, R_MEM, ea_reg),
                _ => unreachable!(),
            }
            self.pending_fastmem_sites.push(PendingFastmemSite {
                fault_word,
                stub_label: stub_lbl,
                is_store: false,
            });
            match size {
                2 => {
                    if !byte_reversed {
                        self.a.rev16_32(r_rd, r_rd);
                    }
                    if signed_half {
                        self.a.sxth32(r_rd, r_rd);
                    }
                }
                4 if !byte_reversed => self.a.rev32(r_rd, r_rd),
                _ => {}
            }
            if let Some(r) = resume_lbl {
                self.a.bind(r);
            }
            self.gpr.commit_faultable_write(rd, rd_slot);
            if update {
                let r_ra = self.gpr.lock_write(&mut self.a, ra, &next_use);
                self.a.mov32(r_ra, ea_reg);
                self.gpr.mark_high_base(ra);
            } else if !indexed && ra != 0 && rd != ra {
                self.gpr.mark_high_base(ra);
            }
            return LowerOutcome::Continue;
        }

        // Software-fastmem path (`ea_reg` -> `X0` for `emit_soft_mem1_check` if needed).
        if ea_reg != X0 {
            self.a.mov32(X0, ea_reg);
        }
        self.emit_soft_mem1_check(size, stub_lbl);
        match size {
            1 => self.a.ldrb_uxtw(r_rd, R_MEM, X1),
            2 => {
                self.a.ldrh_uxtw(r_rd, R_MEM, X1);
                if !byte_reversed {
                    self.a.rev16_32(r_rd, r_rd);
                }
                if signed_half {
                    self.a.sxth32(r_rd, r_rd);
                }
            }
            4 => {
                self.a.ldr32_uxtw(r_rd, R_MEM, X1);
                if !byte_reversed {
                    self.a.rev32(r_rd, r_rd);
                }
            }
            _ => unreachable!(),
        }
        if let Some(r) = resume_lbl {
            self.a.bind(r);
        }
        self.gpr.commit_faultable_write(rd, rd_slot);
        if update {
            let r_ra = self.gpr.lock_write(&mut self.a, ra, &next_use);
            self.a.mov32(r_ra, X0);
        }
        LowerOutcome::Continue
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_mem1_store(
        &mut self,
        pc: u32,
        prior_cycles: u32,
        cost: u32,
        inst: u32,
        size: u32,
        byte_reversed: bool,
        indexed: bool,
        update: bool,
    ) -> LowerOutcome {
        if self.cfg.fast_mem1_mode == 0 || self.cfg.mem1_len < 4096 {
            return LowerOutcome::Fallback;
        }
        let rs = decode::rs(inst);
        let ra = decode::ra(inst);
        let next_use = *self.gpr_next_use();
        let (ea_reg, known_ea) = self.emit_ea(inst, indexed, update, None);
        let src_loc = self.capture_gpr_src(rs);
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
            let val_reg = self.gpr.read_or_scratch(&mut self.a, rs, X2);
            let store_reg = match size {
                1 => val_reg,
                2 if !byte_reversed => {
                    self.a.rev16_32(X2, val_reg);
                    X2
                }
                4 if !byte_reversed => {
                    self.a.rev32(X2, val_reg);
                    X2
                }
                _ => val_reg,
            };
            let fault_word = self.a.word_len();
            match size {
                1 => self.a.strb_uxtw(store_reg, R_MEM, ea_reg),
                2 => self.a.strh_uxtw(store_reg, R_MEM, ea_reg),
                4 => self.a.str32_uxtw(store_reg, R_MEM, ea_reg),
                _ => unreachable!(),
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
                kind: StoreStubKind::Int { size, byte_reversed, src: src_loc },
                snap,
            });

            if update {
                let r_ra = self.gpr.lock_write(&mut self.a, ra, &next_use);
                self.a.mov32(r_ra, ea_reg);
                self.gpr.mark_high_base(ra);
            } else if !indexed && ra != 0 {
                self.gpr.mark_high_base(ra);
            }
            return LowerOutcome::Continue;
        }

        // Software-fastmem path.
        if ea_reg != X0 {
            self.a.mov32(X0, ea_reg);
        }
        let snap = self.capture_snapshot();
        let addr_fail_lbl = if !byte_reversed {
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
                kind: StoreStubKind::Int { size, byte_reversed: false, src: src_loc },
                snap,
            });
            wgp_lbl
        } else {
            slow_lbl
        };
        self.emit_soft_mem1_check(size, addr_fail_lbl);
        if size > 1 {
            self.a.and32_const(X2, X1, 0xFFF, X16);
            self.a.cmp32_const(X2, 4096 - size, X16);
            self.a.b_cond(Cond::Hi, slow_lbl);
        }
        self.emit_smc_guard(pc, prior_cycles, size);
        let val_reg = self.gpr.read_or_scratch(&mut self.a, rs, X2);
        match size {
            1 => self.a.strb_uxtw(val_reg, R_MEM, X1),
            2 => {
                if !byte_reversed {
                    self.a.rev16_32(X2, val_reg);
                    self.a.strh_uxtw(X2, R_MEM, X1);
                } else {
                    self.a.strh_uxtw(val_reg, R_MEM, X1);
                }
            }
            4 => {
                if !byte_reversed {
                    self.a.rev32(X2, val_reg);
                    self.a.str32_uxtw(X2, R_MEM, X1);
                } else {
                    self.a.str32_uxtw(val_reg, R_MEM, X1);
                }
            }
            _ => unreachable!(),
        }
        self.a.bind(resume_lbl);
        if update {
            let r_ra = self.gpr.lock_write(&mut self.a, ra, &next_use);
            self.a.mov32(r_ra, X0);
        }
        LowerOutcome::Continue
    }

    fn lower_lmw(&mut self, pc: u32, prior_cycles: u32, inst: u32) -> LowerOutcome {
        if !self.cfg.big_endian || self.cfg.fast_mem1_mode == 0 || self.cfg.mem1_len < 4096 {
            return LowerOutcome::Fallback;
        }
        self.gpr.flush_all(&mut self.a);
        let start_reg = decode::rd(inst);
        let bytes = ((32 - start_reg) * 4) as u32;
        let slow_lbl = self.make_slow_exit(pc, prior_cycles);
        let (ea_reg, _) = self.emit_ea(inst, false, false, None);
        if ea_reg != X0 {
            self.a.mov32(X0, ea_reg);
        }
        self.emit_soft_mem1_check(bytes, slow_lbl);
        self.a.tst32_const(X1, 3, X16);
        self.a.b_cond(Cond::Ne, slow_lbl);
        self.a.ldr64(X2, R_CTX, off!(mem1_ptr));
        self.a.add64_uxtw(X2, X2, X1, 0);
        for (i, reg) in (start_reg..32).enumerate() {
            self.a.ldr32(X16, X2, (i * 4) as u32);
            self.a.rev32(X16, X16);
            self.a.str32(X16, R_GPR, (reg * 4) as u32);
        }
        LowerOutcome::Continue
    }

    fn lower_stmw(&mut self, pc: u32, prior_cycles: u32, inst: u32) -> LowerOutcome {
        if !self.cfg.big_endian || self.cfg.fast_mem1_mode == 0 || self.cfg.mem1_len < 4096 {
            return LowerOutcome::Fallback;
        }
        self.gpr.flush_all(&mut self.a);
        let start_reg = decode::rs(inst);
        let bytes = ((32 - start_reg) * 4) as u32;
        let slow_lbl = self.make_slow_exit(pc, prior_cycles);
        let (ea_reg, _) = self.emit_ea(inst, false, false, None);
        if ea_reg != X0 {
            self.a.mov32(X0, ea_reg);
        }
        self.emit_soft_mem1_check(bytes, slow_lbl);
        self.a.tst32_const(X1, 3, X16);
        self.a.b_cond(Cond::Ne, slow_lbl);
        self.a.and32_const(X2, X1, 0xFFF, X16);
        self.a.cmp32_const(X2, 4096 - bytes, X16);
        self.a.b_cond(Cond::Hi, slow_lbl);
        self.emit_code_page_check(X1, slow_lbl);
        self.a.ldr64(X2, R_CTX, off!(mem1_ptr));
        self.a.add64_uxtw(X2, X2, X1, 0);
        for (i, reg) in (start_reg..32).enumerate() {
            self.a.ldr32(X16, R_GPR, (reg * 4) as u32);
            self.a.rev32(X16, X16);
            self.a.str32(X16, X2, (i * 4) as u32);
        }
        LowerOutcome::Continue
    }

    #[allow(clippy::too_many_lines)]
    fn emit_out_of_line_stubs(&mut self) {
        let wgp_buf_off = off!(wgp_buf);
        let mem1_len = self.cfg.mem1_len;

        // 0. Hardware-fastmem integer load fault stubs.
        for stub in core::mem::take(&mut self.fastmem_load_stubs) {
            self.a.bind(stub.stub_label);
            if stub.ea_reg != X0 {
                self.a.mov32(X0, stub.ea_reg);
            }
            let kind = if stub.size == 2 && stub.signed_half { 6 } else { stub.size };
            self.a.mov_imm32(X1, kind);
            if stub.prior_cycles == 0 {
                self.a.mov32(X2, ZR);
            } else {
                self.a.mov_imm32(X2, stub.prior_cycles);
            }
            self.a.ldr64(X16, R_CTX, off!(mmio_read_tramp));
            self.a.blr(X16);
            let not_ok = self.a.label();
            self.a.cbnz(false, X2, not_ok);
            self.a.mov32(stub.r_rd, X0);
            if stub.update {
                self.a.ldr32(X0, R_CTX, off!(smc_phys));
            }
            self.a.b(stub.resume_label);

            self.a.bind(not_ok);
            self.a.subs_imm(false, ZR, X2, 1, false);
            self.a.b_cond(Cond::Eq, stub.slow_label);
            stub.snap.emit_flush(&mut self.a);
            self.a.str32(X0, R_GPR, (stub.rd * 4) as u32);
            if stub.update {
                self.a.ldr32(X1, R_CTX, off!(smc_phys));
                self.a.str32(X1, R_GPR, (stub.ra * 4) as u32);
            }
            self.a.ubfx(true, X0, X0, 32, 31);
            self.a.add64_const(X0, X0, i64::from(stub.prior_cycles + stub.cost), X1);
            self.a.sub64(R_DC, R_DC, X0);
            if let Some((f, is_ps1)) = stub.snap.deferred_fprf {
                emit_cold_deferred_fprf(&mut self.a, f, is_ps1);
            }
            emit_exit_imm(&mut self.a, stub.pc.wrapping_add(4), exit_reason::LIMIT);
        }

        // 1. Hardware-fastmem store fault stubs (WGP + mixed-page L2 SMC + MMIO/L1).
        for stub in core::mem::take(&mut self.fastmem_store_stubs) {
            self.a.bind(stub.stub_label);
            if stub.ea_reg != X0 {
                self.a.mov32(X0, stub.ea_reg);
            }
            self.a.str32(X0, R_CTX, off!(smc_phys));
            let size = stub.kind.size();
            let wgp_eligible = match stub.kind {
                StoreStubKind::Int { byte_reversed, .. } => {
                    stub.can_be_mmio_or_wgp && !byte_reversed
                }
                StoreStubKind::Stfiwx { .. } => false,
                _ => stub.can_be_mmio_or_wgp,
            };

            let not_wgp = self.a.label();
            if wgp_eligible {
                self.a.and32_const(X1, X0, 0xFFFF_F000, X16);
                self.a.ldr32(X2, R_CTX, off!(wgp_fast_ea));
                self.a.cmp32(X1, X2);
                self.a.b_cond(Cond::Ne, not_wgp);
                if size > 1 {
                    self.a.and32_const(X1, X0, 0xFFF, X16);
                    self.a.cmp32_const(X1, 4096 - size, X16);
                    self.a.b_cond(Cond::Hi, stub.slow_label);
                }
                // X3 = &ctx.wgp_buf[wgp_len]
                self.a.ldr32(X2, R_CTX, off!(wgp_len));
                self.a.add64_const(X3, R_CTX, i64::from(wgp_buf_off), X16);
                self.a.add64_uxtw(X3, X3, X2, 0);
                emit_store_payload_at(&mut self.a, X3, stub.kind, stub.slow_label);
                self.a.ldr32(X2, R_CTX, off!(wgp_len));
                self.a.add_imm(false, X2, X2, size, false);
                self.a.str32(X2, R_CTX, off!(wgp_len));
                self.a.ldr32(X1, R_CTX, off!(wgp_limit));
                self.a.cmp32(X2, X1);
                let wgp_flush = self.a.label();
                self.a.b_cond(Cond::Cs, wgp_flush);
                if stub.update {
                    self.a.ldr32(X0, R_CTX, off!(smc_phys));
                }
                self.a.b(stub.resume_label);

                self.a.bind(wgp_flush);
                stub.snap.emit_flush(&mut self.a);
                if let Some((f, is_ps1)) = stub.snap.deferred_fprf {
                    emit_cold_deferred_fprf(&mut self.a, f, is_ps1);
                }
                if stub.update {
                    self.a.ldr32(X0, R_CTX, off!(smc_phys));
                    self.a.str32(X0, R_GPR, (stub.ra * 4) as u32);
                }
                emit_subs_downcount(&mut self.a, stub.prior_cycles + stub.cost);
                emit_exit_imm(&mut self.a, stub.pc.wrapping_add(4), exit_reason::WGP_FLUSH);
            }

            // Mixed-page ReadOnly MEM1 store check (`w1 = phys`).
            self.a.bind(not_wgp);
            self.a.ldr32(X1, R_CTX, off!(smc_phys));
            self.a.and32_const(X1, X1, 0xBFFF_FFFF, X16);
            self.a.eor32_const(X1, X1, 0x8000_0000, X16);
            let max_start = mem1_len.saturating_sub(size - 1);
            self.a.cmp32_const(X1, max_start, X16);
            let mmio_eligible = stub.can_be_mmio_or_wgp
                && matches!(stub.kind, StoreStubKind::Int { byte_reversed: false, .. });
            let not_mem1 = self.a.label();
            self.a.b_cond(Cond::Cs, not_mem1);

            self.a.mov_imm32(X2, size);
            self.a.ldr64(X16, R_CTX, off!(l2_smc_tramp));
            self.a.blr(X16);
            self.a.cbnz(false, X0, stub.smc_exit_label);

            // Clean data write on a mixed code+data page: write via canonical RW `mem1_ptr`.
            self.a.ldr64(X3, R_CTX, off!(mem1_ptr));
            self.a.add64_uxtw(X3, X3, X1, 0);
            emit_store_payload_at(&mut self.a, X3, stub.kind, stub.slow_label);
            if stub.update {
                self.a.ldr32(X0, R_CTX, off!(smc_phys));
            }
            self.a.b(stub.resume_label);

            self.a.bind(not_mem1);
            if mmio_eligible
                && let StoreStubKind::Int { size: mmio_size, byte_reversed: false, src } = stub.kind
            {
                emit_load_gpr_src(&mut self.a, X1, src);
                self.a.str32(X1, R_CTX, off!(mmio_val));
                self.a.ldr32(X0, R_CTX, off!(smc_phys));
                self.a.mov_imm32(X1, mmio_size);
                if stub.prior_cycles == 0 {
                    self.a.mov32(X2, ZR);
                } else {
                    self.a.mov_imm32(X2, stub.prior_cycles);
                }
                self.a.ldr64(X16, R_CTX, off!(mmio_write_tramp));
                self.a.blr(X16);
                let not_ok = self.a.label();
                self.a.cbnz(false, X2, not_ok);
                if stub.update {
                    self.a.ldr32(X0, R_CTX, off!(smc_phys));
                }
                self.a.b(stub.resume_label);

                self.a.bind(not_ok);
                self.a.subs_imm(false, ZR, X2, 1, false);
                self.a.b_cond(Cond::Eq, stub.slow_label);
                stub.snap.emit_flush(&mut self.a);
                if stub.update {
                    self.a.ldr32(X1, R_CTX, off!(smc_phys));
                    self.a.str32(X1, R_GPR, (stub.ra * 4) as u32);
                }
                self.a.ubfx(true, X0, X0, 0, 63);
                self.a.add64_const(X0, X0, i64::from(stub.prior_cycles + stub.cost), X1);
                self.a.sub64(R_DC, R_DC, X0);
                if let Some((f, is_ps1)) = stub.snap.deferred_fprf {
                    emit_cold_deferred_fprf(&mut self.a, f, is_ps1);
                }
                emit_exit_imm(&mut self.a, stub.pc.wrapping_add(4), exit_reason::LIMIT);
            } else {
                // Non-MMIO-trampoline store (FP/PS or byte-reversed int): handle 16 KiB Locked L1
                // Data Cache (`0xE000_0000..=0xE000_3FFF`) directly without SMC checks.
                self.a.ldr64(X16, R_CTX, off!(locked_l1_ptr));
                self.a.cbz(true, X16, stub.slow_label);
                self.a.ldr32(X0, R_CTX, off!(smc_phys));
                self.a.and32_const(X1, X0, 0xFFFF_C000, X17);
                self.a.mov_imm32(X2, 0xE000_0000);
                self.a.cmp32(X1, X2);
                self.a.b_cond(Cond::Ne, stub.slow_label);
                self.a.and32_const(X1, X0, 0x3FFF, X17);
                if size > 1 {
                    self.a.cmp32_const(X1, 0x4000 - size, X17);
                    self.a.b_cond(Cond::Hi, stub.slow_label);
                }
                self.a.add64_uxtw(X3, X16, X1, 0);
                emit_store_payload_at(&mut self.a, X3, stub.kind, stub.slow_label);
                if stub.update {
                    self.a.ldr32(X0, R_CTX, off!(smc_phys));
                }
                self.a.b(stub.resume_label);
            }
        }

        // 2. Software-fastmem WGP staging stubs.
        for stub in core::mem::take(&mut self.wgp_stubs) {
            self.a.bind(stub.wgp_label);
            let size = stub.kind.size();
            self.a.and32_const(X1, X0, 0xFFFF_F000, X16);
            self.a.ldr32(X2, R_CTX, off!(wgp_fast_ea));
            self.a.cmp32(X1, X2);
            let check_l1 = self.a.label();
            self.a.b_cond(Cond::Ne, check_l1);
            if matches!(stub.kind, StoreStubKind::Stfs { .. } | StoreStubKind::Stfd { .. }) {
                self.a.tst32_const(X0, 3, X16);
                self.a.b_cond(Cond::Ne, stub.slow_label);
            }
            if size > 1 {
                self.a.and32_const(X1, X0, 0xFFF, X16);
                self.a.cmp32_const(X1, 4096 - size, X16);
                self.a.b_cond(Cond::Hi, stub.slow_label);
            }
            if stub.update {
                self.a.str32(X0, R_CTX, off!(smc_phys));
            }
            self.a.ldr32(X2, R_CTX, off!(wgp_len));
            self.a.add64_const(X3, R_CTX, i64::from(wgp_buf_off), X16);
            self.a.add64_uxtw(X3, X3, X2, 0);
            emit_store_payload_at(&mut self.a, X3, stub.kind, stub.slow_label);
            self.a.ldr32(X2, R_CTX, off!(wgp_len));
            self.a.add_imm(false, X2, X2, size, false);
            self.a.str32(X2, R_CTX, off!(wgp_len));
            self.a.ldr32(X1, R_CTX, off!(wgp_limit));
            self.a.cmp32(X2, X1);
            let flush = self.a.label();
            self.a.b_cond(Cond::Cs, flush);
            if stub.update {
                self.a.ldr32(X0, R_CTX, off!(smc_phys));
            }
            self.a.b(stub.resume_label);

            self.a.bind(check_l1);
            self.a.ldr64(X16, R_CTX, off!(locked_l1_ptr));
            self.a.cbz(true, X16, stub.slow_label);
            self.a.and32_const(X1, X0, 0xFFFF_C000, X17);
            self.a.mov_imm32(X2, 0xE000_0000);
            self.a.cmp32(X1, X2);
            self.a.b_cond(Cond::Ne, stub.slow_label);
            if matches!(stub.kind, StoreStubKind::Stfs { .. } | StoreStubKind::Stfd { .. }) {
                self.a.tst32_const(X0, 3, X17);
                self.a.b_cond(Cond::Ne, stub.slow_label);
            }
            self.a.and32_const(X1, X0, 0x3FFF, X17);
            if size > 1 {
                self.a.cmp32_const(X1, 0x4000 - size, X17);
                self.a.b_cond(Cond::Hi, stub.slow_label);
            }
            if stub.update {
                self.a.str32(X0, R_CTX, off!(smc_phys));
            }
            self.a.add64_uxtw(X3, X16, X1, 0);
            emit_store_payload_at(&mut self.a, X3, stub.kind, stub.slow_label);
            if stub.update {
                self.a.ldr32(X0, R_CTX, off!(smc_phys));
            }
            self.a.b(stub.resume_label);

            self.a.bind(flush);
            stub.snap.emit_flush(&mut self.a);
            if let Some((f, is_ps1)) = stub.snap.deferred_fprf {
                emit_cold_deferred_fprf(&mut self.a, f, is_ps1);
            }
            if stub.update {
                self.a.ldr32(X0, R_CTX, off!(smc_phys));
                self.a.str32(X0, R_GPR, (stub.ra * 4) as u32);
            }
            emit_subs_downcount(&mut self.a, stub.prior_cycles + stub.cost);
            emit_exit_imm(&mut self.a, stub.pc.wrapping_add(4), exit_reason::WGP_FLUSH);
        }

        // 2b. `sync` / `eieio` WGP flush stubs.
        for fl in core::mem::take(&mut self.wgp_sync_flushes) {
            self.a.bind(fl.label);
            fl.snap.emit_flush(&mut self.a);
            if let Some((f, is_ps1)) = fl.snap.deferred_fprf {
                emit_cold_deferred_fprf(&mut self.a, f, is_ps1);
            }
            emit_subs_downcount(&mut self.a, fl.prior_cycles + fl.cost);
            emit_exit_imm(&mut self.a, fl.pc.wrapping_add(4), exit_reason::WGP_FLUSH);
        }

        // 2c. `mtmsr` mode/IRQ change exit stubs (`w0` = new MSR).
        for mx in core::mem::take(&mut self.mtmsr_exits) {
            self.a.bind(mx.label);
            self.a.str32(X0, R_CTX, off!(msr));
            mx.snap.emit_flush(&mut self.a);
            if let Some((f, is_ps1)) = mx.snap.deferred_fprf {
                emit_cold_deferred_fprf(&mut self.a, f, is_ps1);
            }
            emit_subs_downcount(&mut self.a, mx.prior_cycles + mx.cost);
            emit_exit_imm(&mut self.a, mx.pc.wrapping_add(4), exit_reason::LIMIT);
        }

        // 2d/2e. Out-of-line FP (2Sum FMA ties) and quantized PSQ stubs.
        self.emit_fp_stubs();
        self.emit_fpmem_stubs();

        // 3. Software-fastmem Level-2 `word_bitmap` SMC checks (`w1 = phys`, preserves `w0`/`w1`).
        for chk in core::mem::take(&mut self.smc_l2_checks) {
            self.a.bind(chk.check_label);
            self.a.str32(X0, R_CTX, off!(smc_phys));
            self.a.mov_imm32(X2, chk.size);
            self.a.ldr64(X16, R_CTX, off!(l2_smc_tramp));
            self.a.blr(X16);
            self.a.cbnz(false, X0, chk.smc_exit_label);
            self.a.ldr32(X0, R_CTX, off!(smc_phys));
            self.a.b(chk.resume_label);
        }

        // 4. Cycle-limit exit stubs.
        for (lbl, target_pc) in core::mem::take(&mut self.limit_exits) {
            self.a.bind(lbl);
            emit_exit_imm(&mut self.a, target_pc, exit_reason::LIMIT);
        }

        // 5. Uncompiled direct-branch target stubs.
        for ex in core::mem::take(&mut self.uncompiled_exits) {
            self.a.bind(ex.label);
            emit_exit_imm(&mut self.a, ex.target_pc, exit_reason::UNCOMPILED);
        }

        // 5b. Indirect-branch (`bclr`/`bcctr`) cold limit and uncompiled stubs (`w0` = PC).
        if let Some(lbl) = self.indirect_limit_lbl.take() {
            self.a.bind(lbl);
            emit_exit_reg(&mut self.a, X0, exit_reason::LIMIT);
        }
        if let Some(lbl) = self.indirect_uncomp_lbl.take() {
            self.a.bind(lbl);
            emit_exit_reg(&mut self.a, X0, exit_reason::UNCOMPILED);
        }

        // 6. Cold slow exits (`INTERP_STEP` / `SMC`).
        for ex in core::mem::take(&mut self.slow_exits) {
            self.a.bind(ex.label);
            if ex.is_smc {
                self.a.str32(X1, R_CTX, off!(smc_phys));
            }
            ex.snap.emit_flush(&mut self.a);
            if let Some((f, is_ps1)) = ex.snap.deferred_fprf {
                emit_cold_deferred_fprf(&mut self.a, f, is_ps1);
            }
            if ex.prior_cycles != 0 {
                emit_subs_downcount(&mut self.a, ex.prior_cycles);
            }
            emit_exit_imm(
                &mut self.a,
                ex.pc,
                if ex.is_smc { exit_reason::SMC } else { exit_reason::INTERP_STEP },
            );
        }
    }
}

fn emit_load_gpr_src(a: &mut Asm64, dst: Reg64, src: GprSrc) {
    match src {
        GprSrc::Reg(r) => {
            if dst != r {
                a.mov32(dst, r);
            }
        }
        GprSrc::Imm(v) => a.mov_imm32(dst, v),
        GprSrc::Mem(r) => a.ldr32(dst, R_GPR, (r * 4) as u32),
    }
}

fn emit_load_fpr_bits(a: &mut Asm64, dst: Reg64, src: FprSrc, is_ps1: bool) {
    match src {
        FprSrc::V(v) => a.umov_x_d(dst, v, u32::from(is_ps1)),
        FprSrc::Mem(f) => a.ldr64(dst, R_FPR, (f * 16) as u32 + if is_ps1 { 8 } else { 0 }),
    }
}

/// Writes `kind` in guest big-endian order to `[dst_ptr + 0..size]`.
/// Preserves `dst_ptr` (`X3`); clobbers `X0`, `X1`, `X2`.
fn emit_store_payload_at(a: &mut Asm64, dst_ptr: Reg64, kind: StoreStubKind, slow_lbl: Label64) {
    match kind {
        StoreStubKind::Int { size: 1, src, .. } => {
            emit_load_gpr_src(a, X0, src);
            a.strb(X0, dst_ptr, 0);
        }
        StoreStubKind::Int { size: 2, byte_reversed, src } => {
            emit_load_gpr_src(a, X0, src);
            if !byte_reversed {
                a.rev16_32(X0, X0);
            }
            a.strh(X0, dst_ptr, 0);
        }
        StoreStubKind::Int { size: 4, byte_reversed, src } => {
            emit_load_gpr_src(a, X0, src);
            if !byte_reversed {
                a.rev32(X0, X0);
            }
            a.str32(X0, dst_ptr, 0);
        }
        StoreStubKind::Int { .. } => unreachable!(),
        StoreStubKind::Stfs { src } => {
            emit_load_fpr_bits(a, X0, src, false);
            a.lsl64_imm(X1, X0, 1);
            let ok = a.label();
            a.cbz(true, X1, ok);
            a.lsr64_imm(X1, X1, 53);
            a.subs_imm(false, ZR, X1, 896, false);
            a.b_cond(Cond::Ls, slow_lbl);
            a.bind(ok);
            a.lsr64_imm(X1, X0, 32);
            a.and32_const(X1, X1, 0xC000_0000, X2);
            a.ubfx(true, X0, X0, 29, 30);
            a.orr32(X0, X0, X1);
            a.rev32(X0, X0);
            a.str32(X0, dst_ptr, 0);
        }
        StoreStubKind::Stfd { src } => {
            emit_load_fpr_bits(a, X0, src, false);
            a.rev64(X0, X0);
            a.str64(X0, dst_ptr, 0);
        }
        StoreStubKind::Stfiwx { src } => {
            emit_load_fpr_bits(a, X0, src, false);
            a.rev32(X0, X0);
            a.str32(X0, dst_ptr, 0);
        }
        StoreStubKind::PsqF32 { src, scalar } => {
            emit_load_fpr_bits(a, X0, src, false);
            emit_ftz_conv_be(a);
            a.str32(X0, dst_ptr, 0);
            if !scalar {
                emit_load_fpr_bits(a, X0, src, true);
                emit_ftz_conv_be(a);
                a.str32(X0, dst_ptr, 4);
            }
        }
    }
}
