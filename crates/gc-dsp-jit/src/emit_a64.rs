//! Native AArch64 trampolines, shared helpers, and basic-block compiler for the
//! Nintendo GameCube Macronix 16-bit DSP.
//!
//! Mirrors the bit-exact semantics of the `x86_64` backend (`emit.rs`, itself
//! ported from Dolphin's `Core/DSP/Jit/x64/`, GPL-2.0-or-later) on an A64-native
//! design: all hot DSP state lives in callee-saved registers for the whole
//! native run, so Rust IFX callbacks (AAPCS64 C ABI) never disturb it.
//!
//! | Register | Pinned value |
//! |---|---|
//! | `x19` | `&mut JitContext` |
//! | `x20` | `DspLle::dram` base |
//! | `x21` | `DspLle::coef` base |
//! | `x22` | `cycles_left` |
//! | `x23` | `prod` (40-bit, lazily sign-extended) |
//! | `x24` / `x25` | `AC0` / `AC1` (40-bit sign-extended) |
//! | `w26` / `w27` | `AX0` / `AX1` (`AX.H << 16 \| AX.L`) |
//! | `w28` | `SR` |
//!
//! Scratch convention: `x0..x7`, `x16`, `x17` are clobbered by every helper call;
//! `x8..x15` survive helper calls (the IFX trampolines save them). `x18` is never
//! touched (Darwin platform register, Android shadow call stack).

#![cfg(any(test, target_arch = "aarch64"))]
#![allow(dead_code)]

use forge_jit_memory::CodeMemory;
use gc_dsp::lle::ops::{DecodedInst, ExtOp, MainOp};
use gc_dsp::lle::{
    CR_EXTERNAL_INT, CR_HALT, DSP_REG_ACH0, DSP_REG_ACL0, DSP_REG_AR0, DSP_REG_AR3, DSP_REG_AXL0,
    DSP_REG_SR, DspLle, SR_40_MODE_BIT, SR_100, SR_EXT_INT_ENABLE, SR_INT_ENABLE, SR_LOGIC_ZERO,
    SR_MUL_MODIFY, SR_MUL_UNSIGNED, SR_OVER_S32,
};

use crate::a64::{
    Asm, Cond, Label, R, SP, Shift, X0, X1, X2, X3, X4, X5, X6, X7, X8, X9, X10, X11, X12, X13,
    X14, X15, X16, X19, X20, X21, X22, X23, X24, X25, X26, X27, X28, X29, X30, ZR, encode_b,
};
use crate::context::{
    EXIT_COMPILE, EXIT_DONE, EXIT_EVENT, EXIT_FALLBACK, EXIT_SHORT_SLICE, EXIT_VARIANT,
    EXIT_WAIT_CHECK, OFF_AC, OFF_AR, OFF_AX_H, OFF_AX_L, OFF_BLOCKS_PTR, OFF_COEF_PTR,
    OFF_CONTROL_REG, OFF_CR, OFF_CYCLES_LEFT, OFF_DRAM_PTR, OFF_EXCEPTIONS, OFF_EXIT_REASON,
    OFF_IFX_EVENT, OFF_IX, OFF_PC, OFF_PROD, OFF_PROD_CLRP, OFF_PROD_DIRTY, OFF_READ_IFX_FN,
    OFF_REG_STACK_PTRS, OFF_REG_STACKS_PTR, OFF_SR, OFF_ST, OFF_WR, OFF_WRITE_IFX_FN,
};

/// Maximum DSP instructions compiled into a single basic block.
const MAX_BLOCK_INSTS: usize = 64;

const CTX: R = X19;
const DRAM: R = X20;
const COEF: R = X21;
const CYC: R = X22;
const PROD: R = X23;
const SRR: R = X28;

#[inline]
const fn acr(idx: usize) -> R {
    if idx == 0 { X24 } else { X25 }
}
#[inline]
const fn axr(idx: usize) -> R {
    if idx == 0 { X26 } else { X27 }
}
#[inline]
const fn off(o: i32) -> u32 {
    o as u32
}

/// Offsets of permanent trampolines and shared helpers inside `CodeMemory`.
#[derive(Clone, Copy, Debug)]
pub struct Trampolines {
    pub enter_dispatcher: usize,
    pub dispatch_pc: usize,
    pub exit_short_slice: usize,
    pub exit_fallback: usize,
    pub exit_wait_check: usize,
    pub exit_event: usize,
    pub exit_variant: usize,
    pub compile_exit_stub: usize,
    pub h_sr64: usize,
    pub h_sr16: usize,
    pub h_inc_wrap: usize,
    pub h_dec_wrap: usize,
    pub h_increase_wrap: usize,
    pub h_decrease_wrap: usize,
    pub h_push: usize,
    pub h_pop: usize,
    pub h_rd_slow: usize,
    pub h_wr_slow: usize,
}

/// A `b` instruction inside `CodeMemory` that currently targets `dispatch_pc` and
/// should be re-linked directly to `target_slot`'s block once it is compiled.
#[derive(Clone, Copy, Debug)]
pub struct PatchSite {
    /// Byte offset from the `CodeMemory` base to the 4-byte `b` instruction.
    pub site_off: usize,
    /// Target block-table slot (`0..8192`).
    pub target_slot: usize,
}

/// A compiled block variant.
#[derive(Clone, Copy, Debug)]
pub struct Compiled {
    pub ptr: *const u8,
    /// Byte offset of the patchable `b` taken when the variant guard misses
    /// (`None` for the generic variant, which has no guard).
    pub miss_site: Option<usize>,
}

/// Encodes the 4 bytes that re-link the `b` at `site_off` to `target_off`.
#[must_use]
pub fn link_bytes(site_off: usize, target_off: usize) -> [u8; 4] {
    encode_b(site_off, target_off).to_le_bytes()
}

// ============================================================================
// Trampolines and shared helpers
// ============================================================================

/// Emits all permanent trampolines and helpers at the start of `code_mem`.
///
/// # Panics
/// If `code_mem` cannot hold the trampolines.
pub fn emit_trampolines(code_mem: &mut CodeMemory) -> Trampolines {
    let mut a = Asm::with_capacity(512);
    let l_dispatch = a.new_label();
    let l_exit_done = a.new_label();
    let l_exit_short = a.new_label();
    let l_exit_fallback = a.new_label();
    let l_exit_wait = a.new_label();
    let l_exit_event = a.new_label();
    let l_exit_variant = a.new_label();
    let l_exit_store = a.new_label();
    let l_compile = a.new_label();
    let l_ifx_read = a.new_label();
    let l_ifx_write = a.new_label();

    // --- enter_dispatcher(ctx: *mut JitContext) ---
    let enter_dispatcher = a.len();
    a.stp64_pre(X29, X30, SP, -96);
    a.add64_imm(X29, SP, 0);
    a.stp64(X19, X20, SP, 16);
    a.stp64(X21, X22, SP, 32);
    a.stp64(X23, X24, SP, 48);
    a.stp64(X25, X26, SP, 64);
    a.stp64(X27, X28, SP, 80);
    a.mov64(CTX, X0);
    a.ldr64(DRAM, CTX, off(OFF_DRAM_PTR));
    a.ldr64(COEF, CTX, off(OFF_COEF_PTR));
    a.ldr64(CYC, CTX, off(OFF_CYCLES_LEFT));
    a.ldr64(PROD, CTX, off(OFF_PROD));
    a.ldr64(X24, CTX, off(OFF_AC));
    a.ldr64(X25, CTX, off(OFF_AC + 8));
    a.ldr32(X0, CTX, off(OFF_AX_L)); // ax_l0 | ax_l1 << 16
    a.ldr32(X1, CTX, off(OFF_AX_H)); // ax_h0 | ax_h1 << 16
    a.uxth32(X26, X0);
    a.bfi32(X26, X1, 16, 16);
    a.lsr32_imm(X27, X0, 16);
    a.lsr32_imm(X2, X1, 16);
    a.bfi32(X27, X2, 16, 16);
    a.ldrh(SRR, CTX, off(OFF_SR));

    // --- dispatch_pc ---
    let dispatch_pc = a.len();
    a.bind(l_dispatch);
    a.cmp64_imm(CYC, 0);
    a.bcond(Cond::Le, l_exit_done);
    a.ldrh(X0, CTX, off(OFF_CONTROL_REG));
    a.tbnz(X0, CR_HALT.trailing_zeros(), l_exit_done);
    let l_no_ext = a.new_label();
    a.tbz(X0, CR_EXTERNAL_INT.trailing_zeros(), l_no_ext);
    a.tbnz(SRR, SR_EXT_INT_ENABLE.trailing_zeros(), l_exit_fallback);
    a.bind(l_no_ext);
    a.ldrb(X0, CTX, off(OFF_IFX_EVENT));
    a.cbnz32(X0, l_exit_event);
    let l_no_exc = a.new_label();
    a.ldrb(X0, CTX, off(OFF_EXCEPTIONS));
    a.cbz32(X0, l_no_exc);
    a.mov32_imm(X1, 0x80);
    a.mov32_imm(X2, 0xfe);
    a.tst32_imm(SRR, u32::from(SR_INT_ENABLE));
    a.csel32(X1, X2, X1, Cond::Ne);
    a.tst32(X0, X1);
    a.bcond(Cond::Ne, l_exit_fallback);
    a.bind(l_no_exc);
    a.ldrh(X0, CTX, off(OFF_PC));
    a.tst32_imm(X0, 0x7000);
    a.bcond(Cond::Ne, l_exit_fallback);
    a.ubfx32(X1, X0, 15, 1);
    a.and32_imm(X2, X0, 0x0fff);
    a.orr32_shift(X2, X2, X1, Shift::Lsl, 12);
    a.ldr64(X16, CTX, off(OFF_BLOCKS_PTR));
    a.ldr64_lsl3(X16, X16, X2);
    a.br(X16);

    // --- exit paths ---
    let compile_exit_stub = a.len();
    a.bind(l_compile);
    a.mov32_imm(X0, EXIT_COMPILE);
    a.b(l_exit_store);

    let exit_short_slice = a.len();
    a.bind(l_exit_short);
    a.mov32_imm(X0, EXIT_SHORT_SLICE);
    a.b(l_exit_store);

    let exit_fallback = a.len();
    a.bind(l_exit_fallback);
    a.mov32_imm(X0, EXIT_FALLBACK);
    a.b(l_exit_store);

    let exit_wait_check = a.len();
    a.bind(l_exit_wait);
    a.mov32_imm(X0, EXIT_WAIT_CHECK);
    a.b(l_exit_store);

    let exit_event = a.len();
    a.bind(l_exit_event);
    a.mov32_imm(X0, EXIT_EVENT);
    a.b(l_exit_store);

    let exit_variant = a.len();
    a.bind(l_exit_variant);
    a.mov32_imm(X0, EXIT_VARIANT);
    a.b(l_exit_store);

    a.bind(l_exit_done);
    a.mov32_imm(X0, EXIT_DONE);
    a.bind(l_exit_store);
    a.str32(X0, CTX, off(OFF_EXIT_REASON));
    a.str64(CYC, CTX, off(OFF_CYCLES_LEFT));
    a.str64(PROD, CTX, off(OFF_PROD));
    a.str64(X24, CTX, off(OFF_AC));
    a.str64(X25, CTX, off(OFF_AC + 8));
    a.uxth32(X0, X26);
    a.bfi32(X0, X27, 16, 16);
    a.str32(X0, CTX, off(OFF_AX_L));
    a.lsr32_imm(X1, X26, 16);
    a.and32_imm(X2, X27, 0xffff_0000);
    a.orr32(X1, X1, X2);
    a.str32(X1, CTX, off(OFF_AX_H));
    a.strh(SRR, CTX, off(OFF_SR));
    a.ldp64(X27, X28, SP, 80);
    a.ldp64(X25, X26, SP, 64);
    a.ldp64(X23, X24, SP, 48);
    a.ldp64(X21, X22, SP, 32);
    a.ldp64(X19, X20, SP, 16);
    a.ldp64_post(X29, X30, SP, 96);
    a.ret();

    // --- h_sr64: x0 = 40-bit value, w1 = CARRY|OVERFLOW|STICKY bits. Clobbers x0..x3. ---
    let h_sr64 = a.len();
    a.and32_imm(SRR, SRR, 0xffff_ffc0);
    a.orr32(SRR, SRR, X1);
    a.cmp64_imm(X0, 0);
    a.cset32(X2, Cond::Eq);
    a.orr32_shift(SRR, SRR, X2, Shift::Lsl, 2);
    a.cset32(X2, Cond::Lt);
    a.orr32_shift(SRR, SRR, X2, Shift::Lsl, 3);
    a.cmp64_sxtw(X0, X0);
    a.cset32(X2, Cond::Ne);
    a.orr32_shift(SRR, SRR, X2, Shift::Lsl, 4);
    a.eor32_shift(X2, X0, X0, Shift::Lsl, 1);
    a.lsr32_imm(X2, X2, 31);
    a.eor32_imm(X2, X2, 1);
    a.orr32_shift(SRR, SRR, X2, Shift::Lsl, 5);
    a.ret();

    // --- h_sr16: w0 = 16-bit value, w1 = 0 or SR_OVER_S32. Clobbers x0..x3. ---
    let h_sr16 = a.len();
    a.and32_imm(SRR, SRR, 0xffff_ffc0);
    a.orr32(SRR, SRR, X1);
    a.sxth32(X2, X0);
    a.cmp32_imm(X2, 0);
    a.cset32(X3, Cond::Eq);
    a.orr32_shift(SRR, SRR, X3, Shift::Lsl, 2);
    a.cset32(X3, Cond::Lt);
    a.orr32_shift(SRR, SRR, X3, Shift::Lsl, 3);
    a.eor32_shift(X3, X0, X0, Shift::Lsl, 1);
    a.ubfx32(X3, X3, 15, 1);
    a.eor32_imm(X3, X3, 1);
    a.orr32_shift(SRR, SRR, X3, Shift::Lsl, 5);
    a.ret();

    // --- h_inc_wrap: w0 = ar, w1 = wr (!= 0xFFFF). Out w0. Clobbers x0..x3. ---
    let h_inc_wrap = a.len();
    {
        let l = a.new_label();
        a.add32_imm(X2, X0, 1);
        a.eor32(X3, X2, X0);
        a.orr32_imm(X0, X1, 1);
        a.lsl32_imm(X0, X0, 1);
        a.cmp32(X3, X0);
        a.bcond(Cond::Ls, l);
        a.sub32(X2, X2, X1);
        a.sub32_imm(X2, X2, 1);
        a.bind(l);
        a.uxth32(X0, X2);
        a.ret();
    }

    // --- h_dec_wrap: w0 = ar, w1 = wr. Out w0. Clobbers x0..x4. ---
    let h_dec_wrap = a.len();
    {
        let l = a.new_label();
        a.add32(X2, X0, X1);
        a.eor32(X3, X2, X0);
        a.orr32_imm(X4, X1, 1);
        a.lsl32_imm(X4, X4, 1);
        a.and32(X3, X3, X4);
        a.cmp32(X3, X1);
        a.bcond(Cond::Ls, l);
        a.sub32(X2, X2, X1);
        a.sub32_imm(X2, X2, 1);
        a.bind(l);
        a.uxth32(X0, X2);
        a.ret();
    }

    // --- h_increase_wrap: w0 = ar, w1 = ix (sign-extended), w2 = wr. Out w0. Clobbers x0..x6. ---
    let h_increase_wrap = a.len();
    {
        let l_neg = a.new_label();
        let l_done = a.new_label();
        a.orr32_imm(X4, X2, 1);
        a.lsl32_imm(X4, X4, 1); // mx
        a.add32(X3, X0, X1); // nar
        a.eor32(X5, X3, X0);
        a.eor32(X5, X5, X1);
        a.and32(X5, X5, X4); // dar
        a.tbnz(X1, 31, l_neg);
        a.cmp32(X5, X2);
        a.bcond(Cond::Ls, l_done);
        a.sub32(X3, X3, X2);
        a.sub32_imm(X3, X3, 1);
        a.b(l_done);
        a.bind(l_neg);
        a.add32(X6, X3, X2);
        a.add32_imm(X6, X6, 1);
        a.eor32(X4, X6, X3);
        a.and32(X4, X4, X5);
        a.cmp32(X4, X2);
        a.bcond(Cond::Hi, l_done);
        a.mov32(X3, X6);
        a.bind(l_done);
        a.uxth32(X0, X3);
        a.ret();
    }

    // --- h_decrease_wrap: w0 = ar, w1 = ix (sign-extended), w2 = wr. Out w0. Clobbers x0..x6. ---
    let h_decrease_wrap = a.len();
    {
        let l_else = a.new_label();
        let l_done = a.new_label();
        a.orr32_imm(X4, X2, 1);
        a.lsl32_imm(X4, X4, 1); // mx
        a.sub32(X3, X0, X1); // nar
        a.mvn32(X6, X1);
        a.eor32(X5, X3, X0);
        a.eor32(X5, X5, X6);
        a.and32(X5, X5, X4); // dar
        a.mov32_imm(X6, 0xffff_8000);
        a.cmp32(X1, X6);
        a.bcond(Cond::Ls, l_else);
        a.cmp32(X5, X2);
        a.bcond(Cond::Ls, l_done);
        a.sub32(X3, X3, X2);
        a.sub32_imm(X3, X3, 1);
        a.b(l_done);
        a.bind(l_else);
        a.add32(X6, X3, X2);
        a.add32_imm(X6, X6, 1);
        a.eor32(X4, X6, X3);
        a.and32(X4, X4, X5);
        a.cmp32(X4, X2);
        a.bcond(Cond::Hi, l_done);
        a.mov32(X3, X6);
        a.bind(l_done);
        a.uxth32(X0, X3);
        a.ret();
    }

    // --- h_push: w0 = stack idx, w1 = value. Clobbers x0..x5. ---
    let h_push = a.len();
    a.add64_imm(X2, CTX, off(OFF_REG_STACK_PTRS));
    a.ldrb_reg(X3, X2, X0);
    a.add32_imm(X3, X3, 1);
    a.and32_imm(X3, X3, 0x1f);
    a.strb_reg(X3, X2, X0);
    a.add64_imm(X4, CTX, off(OFF_ST));
    a.ldrh_lsl1(X5, X4, X0); // old st[idx]
    a.orr32_shift(X3, X3, X0, Shift::Lsl, 5); // idx * 32 + ptr
    a.ldr64(X2, CTX, off(OFF_REG_STACKS_PTR));
    a.strh_lsl1(X5, X2, X3);
    a.strh_lsl1(X1, X4, X0);
    a.ret();

    // --- h_pop: w0 = stack idx. Out w0 = popped value. Clobbers x0..x6. ---
    let h_pop = a.len();
    a.add64_imm(X4, CTX, off(OFF_ST));
    a.ldrh_lsl1(X5, X4, X0); // val = st[idx]
    a.add64_imm(X2, CTX, off(OFF_REG_STACK_PTRS));
    a.ldrb_reg(X3, X2, X0); // ptr
    a.orr32_shift(X1, X3, X0, Shift::Lsl, 5);
    a.ldr64(X6, CTX, off(OFF_REG_STACKS_PTR));
    a.ldrh_lsl1(X1, X6, X1);
    a.strh_lsl1(X1, X4, X0);
    a.sub32_imm(X3, X3, 1);
    a.and32_imm(X3, X3, 0x1f);
    a.strb_reg(X3, X2, X0);
    a.mov32(X0, X5);
    a.ret();

    // --- h_ifx_read: w0 = addr (>= 0xF000). Out w0. Preserves x8..x15 and pinned state. ---
    a.bind(l_ifx_read);
    a.stp64_pre(X29, X30, SP, -80);
    a.stp64(X8, X9, SP, 16);
    a.stp64(X10, X11, SP, 32);
    a.stp64(X12, X13, SP, 48);
    a.stp64(X14, X15, SP, 64);
    a.uxth32(X1, X0);
    a.mov64(X0, CTX);
    a.ldr64(X16, CTX, off(OFF_READ_IFX_FN));
    a.blr(X16);
    a.ldp64(X14, X15, SP, 64);
    a.ldp64(X12, X13, SP, 48);
    a.ldp64(X10, X11, SP, 32);
    a.ldp64(X8, X9, SP, 16);
    a.ldp64_post(X29, X30, SP, 80);
    a.ret();

    // --- h_ifx_write: w0 = addr (>= 0xF000), w1 = value. Preserves x8..x15. ---
    a.bind(l_ifx_write);
    a.stp64_pre(X29, X30, SP, -80);
    a.stp64(X8, X9, SP, 16);
    a.stp64(X10, X11, SP, 32);
    a.stp64(X12, X13, SP, 48);
    a.stp64(X14, X15, SP, 64);
    a.uxth32(X2, X1);
    a.uxth32(X1, X0);
    a.mov64(X0, CTX);
    a.ldr64(X16, CTX, off(OFF_WRITE_IFX_FN));
    a.blr(X16);
    a.ldp64(X14, X15, SP, 64);
    a.ldp64(X12, X13, SP, 48);
    a.ldp64(X10, X11, SP, 32);
    a.ldp64(X8, X9, SP, 16);
    a.ldp64_post(X29, X30, SP, 80);
    a.ret();

    // --- h_rd_slow: w0 = addr (>= 0x1000). Out w0. Preserves x8..x15. ---
    let h_rd_slow = a.len();
    {
        let l_not_coef = a.new_label();
        a.cmp32_imm(X0, 0x2000);
        a.bcond(Cond::Hs, l_not_coef);
        a.and32_imm(X0, X0, 0x07ff);
        a.ldrh_uxtw1(X0, COEF, X0);
        a.ret();
        a.bind(l_not_coef);
        a.cmp32_imm(X0, 0xf000);
        a.bcond(Cond::Hs, l_ifx_read);
        a.mov32(X0, ZR);
        a.ret();
    }

    // --- h_wr_slow: w0 = addr (>= 0x1000), w1 = value. Preserves x8..x15. ---
    let h_wr_slow = a.len();
    a.cmp32_imm(X0, 0xf000);
    a.bcond(Cond::Hs, l_ifx_write);
    a.ret();

    code_mem.align(16);
    let base_off = code_mem.used();
    let bytes = a.finish(base_off);
    code_mem.push(&bytes).expect("trampoline allocation failed");
    code_mem.align(16);

    Trampolines {
        enter_dispatcher: base_off + enter_dispatcher,
        dispatch_pc: base_off + dispatch_pc,
        exit_short_slice: base_off + exit_short_slice,
        exit_fallback: base_off + exit_fallback,
        exit_wait_check: base_off + exit_wait_check,
        exit_event: base_off + exit_event,
        exit_variant: base_off + exit_variant,
        compile_exit_stub: base_off + compile_exit_stub,
        h_sr64: base_off + h_sr64,
        h_sr16: base_off + h_sr16,
        h_inc_wrap: base_off + h_inc_wrap,
        h_dec_wrap: base_off + h_dec_wrap,
        h_increase_wrap: base_off + h_increase_wrap,
        h_decrease_wrap: base_off + h_decrease_wrap,
        h_push: base_off + h_push,
        h_pop: base_off + h_pop,
        h_rd_slow: base_off + h_rd_slow,
        h_wr_slow: base_off + h_wr_slow,
    }
}

// ============================================================================
// Static instruction analysis
// ============================================================================

#[inline]
const fn is_core_reg(reg: usize) -> bool {
    matches!(reg, 0x00..=0x0d | 0x10..=0x13 | 0x18..=0x1f)
}

#[inline]
const fn writes_sr_reg(inst: DecodedInst) -> bool {
    let opc = inst.opc;
    match inst.main {
        MainOp::Lri | MainOp::Lr | MainOp::Lrr | MainOp::Lrrd | MainOp::Lrri | MainOp::Lrrn => {
            (opc & 0x1f) as usize == DSP_REG_SR
        }
        MainOp::Mrr => ((opc >> 5) & 0x1f) as usize == DSP_REG_SR,
        MainOp::Sbset => matches!(opc & 0x7, 3 | 5),
        _ => false,
    }
}

#[inline]
const fn reads_sr_reg(inst: DecodedInst) -> bool {
    let opc = inst.opc;
    match inst.main {
        MainOp::Sr
        | MainOp::Srr
        | MainOp::Srrd
        | MainOp::Srri
        | MainOp::Srrn
        | MainOp::Mrr
        | MainOp::Loop
        | MainOp::Bloop => (opc & 0x1f) as usize == DSP_REG_SR,
        _ => false,
    }
}

#[inline]
const fn is_branch_op(op: MainOp) -> bool {
    matches!(
        op,
        MainOp::Jcc
            | MainOp::Jmprcc
            | MainOp::Call
            | MainOp::Callr
            | MainOp::Ret
            | MainOp::Rti
            | MainOp::Ifcc
            | MainOp::Loop
            | MainOp::Loopi
            | MainOp::Bloop
            | MainOp::Bloopi
            | MainOp::Halt
    )
}

#[inline]
const fn is_native_supported(inst: DecodedInst) -> bool {
    let opc = inst.opc;
    match inst.main {
        MainOp::Halt
        | MainOp::Rti
        | MainOp::Ilrr
        | MainOp::Ilrrd
        | MainOp::Ilrri
        | MainOp::Ilrrn => false,
        MainOp::Lri | MainOp::Lr | MainOp::Sr => is_core_reg((opc & 0x1f) as usize),
        MainOp::Lrr | MainOp::Lrrd | MainOp::Lrri | MainOp::Lrrn => {
            is_core_reg((opc & 0x1f) as usize)
        }
        MainOp::Srr | MainOp::Srrd | MainOp::Srri | MainOp::Srrn => {
            is_core_reg((opc & 0x1f) as usize)
        }
        MainOp::Mrr => {
            is_core_reg((opc & 0x1f) as usize) && is_core_reg(((opc >> 5) & 0x1f) as usize)
        }
        MainOp::Loop | MainOp::Bloop => is_core_reg((opc & 0x1f) as usize),
        MainOp::Jmprcc | MainOp::Callr => is_core_reg(((opc >> 5) & 0x7) as usize),
        _ => true,
    }
}

#[inline]
const fn may_bail_ifx(inst: DecodedInst) -> bool {
    let ext_mem =
        !matches!(inst.ext, ExtOp::NopExt | ExtOp::Dr | ExtOp::Ir | ExtOp::Nr | ExtOp::Mv);
    let main_mem = matches!(
        inst.main,
        MainOp::Lr
            | MainOp::Sr
            | MainOp::Lrr
            | MainOp::Lrrd
            | MainOp::Lrri
            | MainOp::Lrrn
            | MainOp::Srr
            | MainOp::Srrd
            | MainOp::Srri
            | MainOp::Srrn
            | MainOp::Lrs
            | MainOp::Srs
            | MainOp::Srsh
            | MainOp::Si
    );
    ext_mem || main_mem
}

#[inline]
const fn writes_sr_cmp_no_overflow(op: MainOp) -> bool {
    matches!(
        op,
        MainOp::Movr
            | MainOp::Movax
            | MainOp::Mov
            | MainOp::Movp
            | MainOp::Movnp
            | MainOp::Movpz
            | MainOp::Mulmvz
            | MainOp::Mulac
            | MainOp::Mulmv
            | MainOp::Mulxmvz
            | MainOp::Mulxac
            | MainOp::Mulxmv
            | MainOp::Mulcmvz
            | MainOp::Mulcac
            | MainOp::Mulcmv
            | MainOp::Lsl
            | MainOp::Asl
            | MainOp::Lsr
            | MainOp::Asr
            | MainOp::Lsrn
            | MainOp::Asrn
            | MainOp::Lsrnrx
            | MainOp::Asrnrx
            | MainOp::Lsrnr
            | MainOp::Asrnr
            | MainOp::Lsl16
            | MainOp::Lsr16
            | MainOp::Asr16
            | MainOp::Andr
            | MainOp::Orr
            | MainOp::Xorr
            | MainOp::Andc
            | MainOp::Orc
            | MainOp::Xorc
            | MainOp::Notc
            | MainOp::Andi
            | MainOp::Ori
            | MainOp::Xori
            | MainOp::Clr
            | MainOp::Clrl
            | MainOp::Abs
            | MainOp::Tst
            | MainOp::Tstprod
            | MainOp::Tstaxh
    )
}

#[inline]
const fn overwrites_sr_cmp_unconditionally(op: MainOp) -> bool {
    writes_sr_cmp_no_overflow(op)
        || matches!(
            op,
            MainOp::Addr
                | MainOp::Addax
                | MainOp::Add
                | MainOp::Addp
                | MainOp::Subr
                | MainOp::Subax
                | MainOp::Sub
                | MainOp::Subp
                | MainOp::Addaxl
                | MainOp::Incm
                | MainOp::Inc
                | MainOp::Decm
                | MainOp::Dec
                | MainOp::Neg
                | MainOp::Cmp
                | MainOp::Cmpi
                | MainOp::Cmpis
                | MainOp::Cmpaxh
                | MainOp::Addis
                | MainOp::Addi
        )
}

/// Scans an IMEM bank (IRAM at `0x0000` or IROM at `0x8000`) and marks all static
/// `LOOP`/`LOOPI`/`BLOOP`/`BLOOPI` end addresses.
pub fn analyze_loop_ends(dsp: &DspLle, base: u16, out: &mut [bool; 4096]) {
    out.fill(false);
    for o in 0..4096u16 {
        let pc = base | o;
        let inst = dsp.decoded_inst(pc);
        let end_pc = match inst.main {
            MainOp::Loop | MainOp::Loopi => {
                let target_pc = pc.wrapping_add(u16::from(inst.size));
                let target_inst = dsp.decoded_inst(target_pc);
                target_pc.wrapping_add(u16::from(target_inst.size)).wrapping_sub(1)
            }
            MainOp::Bloop | MainOp::Bloopi => inst.imm,
            _ => continue,
        };
        if (end_pc & 0xf000) == base {
            out[usize::from(end_pc & 0x0fff)] = true;
        }
    }
}

// ============================================================================
// Compile-time state
// ============================================================================

/// Compile-time snapshot of the DSP arithmetic mode bits (`SR & 0xE000`).
#[derive(Clone, Copy, PartialEq, Eq)]
struct SrMode {
    /// `SR_40_MODE_BIT` set.
    mode_40: bool,
    /// `SR_MUL_MODIFY` clear (products are doubled).
    mode_m2: bool,
    /// `SR_MUL_UNSIGNED` set.
    mode_unsigned: bool,
}

impl SrMode {
    const MASK: u16 = SR_40_MODE_BIT | SR_MUL_MODIFY | SR_MUL_UNSIGNED;

    const fn from_sr(sr: u16) -> Self {
        Self {
            mode_40: (sr & SR_40_MODE_BIT) != 0,
            mode_m2: (sr & SR_MUL_MODIFY) == 0,
            mode_unsigned: (sr & SR_MUL_UNSIGNED) != 0,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ProdClrp {
    Unknown,
    Zero,
    One,
}

#[inline]
const fn fast_ar_reg(r: usize) -> R {
    match r {
        0 => X5,
        1 => X6,
        2 => X7,
        _ => X8,
    }
}

#[derive(Clone, Copy)]
struct St {
    fast_loop: bool,
    sr_mode: Option<SrMode>,
    wr_ffff: [bool; 4],
    ar_delta: [i32; 4],
    prod_dirty: bool,
    prod_clrp: ProdClrp,
    prod_sext_needed: bool,
}

/// Static memory-access plan for a straight-line self-looping `BLOOP`/`BLOOPI` body.
struct FastLoopPlan {
    /// For each `AR[r]`: `Some(max_offset)` if `AR[r]` is accessed for DMEM with `0 <= offset <= max_offset`.
    ar_max_access: [Option<u16>; 4],
    /// Net delta applied to each `AR[r]` across one full iteration.
    ar_net_delta: [i32; 4],
    /// True if `AR3` is written (must reside in DRAM `< 0x1000`, never read-only COEF).
    written_ar3: bool,
    /// Bitmask of `sreg` (`0..3`) paired with `AR3` in `ExtOp::Ld` / `ExtOp::Ldax`.
    dual_load_sreg_mask: u8,
}

/// Analyzes whether a straight-line hardware loop body can use the verified zero-check
/// multi-iteration burst kernel (`AR0..3` live byte pointers in `x5..x8`, coalesced
/// immediate offsets, zero per-op bounds/IFX/wrap/same-area checks).
fn analyze_fast_loop(insts: &[(u16, DecodedInst)], count: usize) -> Option<FastLoopPlan> {
    if count == 0 {
        return None;
    }
    let mut cur_delta = [0i32; 4];
    let mut min_access = [i32::MAX; 4];
    let mut max_access = [i32::MIN; 4];
    let mut accessed = [false; 4];
    let mut written = [false; 4];
    let mut dual_load_sreg_mask = 0u8;

    let record_access = |r: usize,
                         is_write: bool,
                         cur: &[i32; 4],
                         min_a: &mut [i32; 4],
                         max_a: &mut [i32; 4],
                         acc: &mut [bool; 4],
                         wr: &mut [bool; 4]| {
        acc[r] = true;
        if is_write {
            wr[r] = true;
        }
        let d = cur[r];
        if d < min_a[r] {
            min_a[r] = d;
        }
        if d > max_a[r] {
            max_a[r] = d;
        }
    };

    for &(_, inst) in &insts[..count] {
        match inst.main {
            MainOp::Sbclr
            | MainOp::Sbset
            | MainOp::Srbith
            | MainOp::Addarn
            | MainOp::Subarn
            | MainOp::Lr
            | MainOp::Sr
            | MainOp::Lrr
            | MainOp::Lrrd
            | MainOp::Lrri
            | MainOp::Lrrn
            | MainOp::Srr
            | MainOp::Srrd
            | MainOp::Srri
            | MainOp::Srrn
            | MainOp::Lrs
            | MainOp::Srsh
            | MainOp::Srs
            | MainOp::Si => return None,
            MainOp::Lri => {
                let dreg = usize::from(inst.opc & 0x1f);
                if dreg < 4 || (8..=13).contains(&dreg) || dreg == DSP_REG_SR {
                    return None;
                }
            }
            MainOp::Mrr => {
                let sreg = usize::from(inst.opc & 0x1f);
                let dreg = usize::from((inst.opc >> 5) & 0x1f);
                if sreg < 4
                    || dreg < 4
                    || (8..=13).contains(&sreg)
                    || (8..=13).contains(&dreg)
                    || sreg == DSP_REG_SR
                    || dreg == DSP_REG_SR
                {
                    return None;
                }
            }
            MainOp::Iar => cur_delta[usize::from(inst.opc & 0x3)] += 1,
            MainOp::Dar => cur_delta[usize::from(inst.opc & 0x3)] -= 1,
            _ => {}
        }

        match inst.ext {
            ExtOp::NopExt | ExtOp::Mv => {}
            ExtOp::Ir => cur_delta[usize::from(inst.opc & 0x3)] += 1,
            ExtOp::Dr => cur_delta[usize::from(inst.opc & 0x3)] -= 1,
            ExtOp::S => {
                let r = usize::from(inst.opc & 0x3);
                record_access(
                    r,
                    true,
                    &cur_delta,
                    &mut min_access,
                    &mut max_access,
                    &mut accessed,
                    &mut written,
                );
                cur_delta[r] += 1;
            }
            ExtOp::L => {
                let r = usize::from(inst.opc & 0x3);
                record_access(
                    r,
                    false,
                    &cur_delta,
                    &mut min_access,
                    &mut max_access,
                    &mut accessed,
                    &mut written,
                );
                cur_delta[r] += 1;
            }
            ExtOp::Ls => {
                record_access(
                    3,
                    true,
                    &cur_delta,
                    &mut min_access,
                    &mut max_access,
                    &mut accessed,
                    &mut written,
                );
                record_access(
                    0,
                    false,
                    &cur_delta,
                    &mut min_access,
                    &mut max_access,
                    &mut accessed,
                    &mut written,
                );
                cur_delta[3] += 1;
                cur_delta[0] += 1;
            }
            ExtOp::Sl => {
                record_access(
                    0,
                    true,
                    &cur_delta,
                    &mut min_access,
                    &mut max_access,
                    &mut accessed,
                    &mut written,
                );
                record_access(
                    3,
                    false,
                    &cur_delta,
                    &mut min_access,
                    &mut max_access,
                    &mut accessed,
                    &mut written,
                );
                cur_delta[3] += 1;
                cur_delta[0] += 1;
            }
            ExtOp::Ld => {
                let sreg = usize::from(inst.opc & 0x3);
                if sreg == 3 {
                    return None;
                }
                dual_load_sreg_mask |= 1u8 << sreg;
                record_access(
                    sreg,
                    false,
                    &cur_delta,
                    &mut min_access,
                    &mut max_access,
                    &mut accessed,
                    &mut written,
                );
                record_access(
                    3,
                    false,
                    &cur_delta,
                    &mut min_access,
                    &mut max_access,
                    &mut accessed,
                    &mut written,
                );
                cur_delta[sreg] += 1;
                cur_delta[3] += 1;
            }
            ExtOp::Ldax => {
                let sreg = usize::from((inst.opc >> 5) & 0x1);
                dual_load_sreg_mask |= 1u8 << sreg;
                record_access(
                    sreg,
                    false,
                    &cur_delta,
                    &mut min_access,
                    &mut max_access,
                    &mut accessed,
                    &mut written,
                );
                record_access(
                    3,
                    false,
                    &cur_delta,
                    &mut min_access,
                    &mut max_access,
                    &mut accessed,
                    &mut written,
                );
                cur_delta[sreg] += 1;
                cur_delta[3] += 1;
            }
            ExtOp::Nr
            | ExtOp::Sn
            | ExtOp::Ln
            | ExtOp::Lsn
            | ExtOp::Lsm
            | ExtOp::Lsnm
            | ExtOp::Sln
            | ExtOp::Slm
            | ExtOp::Slnm
            | ExtOp::Ldn
            | ExtOp::Ldm
            | ExtOp::Ldnm
            | ExtOp::Ldaxn
            | ExtOp::Ldaxm
            | ExtOp::Ldaxnm => return None,
        }
    }

    let mut ar_max_access = [None; 4];
    for r in 0..4usize {
        if accessed[r] {
            let limit = if r == 3 && !written[3] { 0x0800 } else { 0x1000 };
            if min_access[r] < 0 || max_access[r] < 0 || max_access[r] >= limit || cur_delta[r] < 0
            {
                return None;
            }
            ar_max_access[r] = Some(max_access[r] as u16);
        }
    }
    Some(FastLoopPlan {
        ar_max_access,
        ar_net_delta: cur_delta,
        written_ar3: written[3],
        dual_load_sreg_mask,
    })
}

impl St {
    fn mode_40(&self) -> Option<bool> {
        self.sr_mode.map(|m| m.mode_40)
    }
    fn mode_m2(&self) -> Option<bool> {
        self.sr_mode.map(|m| m.mode_m2)
    }
}

enum Cold {
    ReadSlow {
        l: Label,
        ret: Label,
        addr: R,
        dst: R,
    },
    WriteSlow {
        l: Label,
        ret: Label,
        addr: R,
        val: R,
    },
    Event {
        l: Label,
        completed: u32,
        next_pc: u16,
        st: St,
    },
    Store {
        l: Label,
        pc: u16,
        tramp_off: usize,
    },
    /// Variant-guard miss: a patchable `b` followed by the exit to `exit_variant`.
    Miss {
        l: Label,
        pc: u16,
    },
}

struct Ctx<'a> {
    a: Asm,
    tramp: &'a Trampolines,
    cold: Vec<Cold>,
    miss_site: Option<usize>,
}

// ============================================================================
// Small emit helpers
// ============================================================================

impl Ctx<'_> {
    fn bl(&mut self, off: usize) {
        self.a.bl_abs(off);
    }

    fn set_pc(&mut self, pc: u16) {
        self.a.mov32_imm(X0, u32::from(pc));
        self.a.strh(X0, CTX, off(OFF_PC));
    }

    /// Branches to a cold stub that stores `pc` and jumps to `tramp_off`.
    fn bcond_store_exit(&mut self, c: Cond, pc: u16, tramp_off: usize) {
        let l = self.a.new_label();
        self.a.bcond(c, l);
        self.cold.push(Cold::Store { l, pc, tramp_off });
    }

    fn ld_ar(&mut self, rd: R, r: usize) {
        self.a.ldrh(rd, CTX, off(OFF_AR) + (r as u32) * 2);
    }
    fn st_ar(&mut self, rs: R, r: usize) {
        self.a.strh(rs, CTX, off(OFF_AR) + (r as u32) * 2);
    }

    /// `dst = DMEM[addr]` (zero-extended). `addr` must be in `x8..x15`; clobbers `x0..x7`.
    fn read_dmem(&mut self, dst: R, addr: R) {
        let l = self.a.new_label();
        let ret = self.a.new_label();
        self.a.cmp32_imm(addr, 0x1000);
        self.a.bcond(Cond::Hs, l);
        self.a.ldrh_uxtw1(dst, DRAM, addr);
        self.a.bind(ret);
        self.cold.push(Cold::ReadSlow { l, ret, addr, dst });
    }

    /// `DMEM[addr] = val`. `addr` must be in `x8..x15`; clobbers `x0..x7`.
    fn write_dmem(&mut self, addr: R, val: R) {
        let l = self.a.new_label();
        let ret = self.a.new_label();
        self.a.cmp32_imm(addr, 0x1000);
        self.a.bcond(Cond::Hs, l);
        self.a.strh_uxtw1(val, DRAM, addr);
        self.a.bind(ret);
        self.cold.push(Cold::WriteSlow { l, ret, addr, val });
    }

    /// Runtime `WR == 0xFFFF` test on `wr_reg` (u16 zero-extended): branches to `l_fast` if so.
    fn branch_if_wr_ffff(&mut self, wr_reg: R, tmp: R, l_fast: Label) {
        self.a.add32_imm(tmp, wr_reg, 1);
        self.a.tbnz(tmp, 16, l_fast);
    }

    fn inc_ar(&mut self, r: usize, st: &St) {
        self.ld_ar(X0, r);
        if st.wr_ffff[r] {
            self.a.add32_imm(X0, X0, 1);
        } else {
            let l_fast = self.a.new_label();
            let l_done = self.a.new_label();
            self.a.ldrh(X1, CTX, off(OFF_WR) + (r as u32) * 2);
            self.branch_if_wr_ffff(X1, X2, l_fast);
            self.bl(self.tramp.h_inc_wrap);
            self.a.b(l_done);
            self.a.bind(l_fast);
            self.a.add32_imm(X0, X0, 1);
            self.a.bind(l_done);
        }
        self.st_ar(X0, r);
    }

    fn dec_ar(&mut self, r: usize, st: &St) {
        self.ld_ar(X0, r);
        if st.wr_ffff[r] {
            self.a.sub32_imm(X0, X0, 1);
        } else {
            let l_fast = self.a.new_label();
            let l_done = self.a.new_label();
            self.a.ldrh(X1, CTX, off(OFF_WR) + (r as u32) * 2);
            self.branch_if_wr_ffff(X1, X2, l_fast);
            self.bl(self.tramp.h_dec_wrap);
            self.a.b(l_done);
            self.a.bind(l_fast);
            self.a.sub32_imm(X0, X0, 1);
            self.a.bind(l_done);
        }
        self.st_ar(X0, r);
    }

    /// `ar[dreg] = increase_ar(dreg, ix[ix_reg])`.
    fn increase_ar(&mut self, dreg: usize, ix_reg: usize, st: &St) {
        self.ld_ar(X0, dreg);
        self.a.ldrsh64(X1, CTX, off(OFF_IX) + (ix_reg as u32) * 2);
        if st.wr_ffff[dreg] {
            self.a.add32(X0, X0, X1);
        } else {
            let l_fast = self.a.new_label();
            let l_done = self.a.new_label();
            self.a.ldrh(X2, CTX, off(OFF_WR) + (dreg as u32) * 2);
            self.branch_if_wr_ffff(X2, X3, l_fast);
            self.bl(self.tramp.h_increase_wrap);
            self.a.b(l_done);
            self.a.bind(l_fast);
            self.a.add32(X0, X0, X1);
            self.a.bind(l_done);
        }
        self.st_ar(X0, dreg);
    }

    /// `ar[dreg] = decrease_ar(dreg, ix[dreg])`.
    fn decrease_ar(&mut self, dreg: usize, st: &St) {
        self.ld_ar(X0, dreg);
        self.a.ldrsh64(X1, CTX, off(OFF_IX) + (dreg as u32) * 2);
        if st.wr_ffff[dreg] {
            self.a.sub32(X0, X0, X1);
        } else {
            let l_fast = self.a.new_label();
            let l_done = self.a.new_label();
            self.a.ldrh(X2, CTX, off(OFF_WR) + (dreg as u32) * 2);
            self.branch_if_wr_ffff(X2, X3, l_fast);
            self.bl(self.tramp.h_decrease_wrap);
            self.a.b(l_done);
            self.a.bind(l_fast);
            self.a.sub32(X0, X0, X1);
            self.a.bind(l_done);
        }
        self.st_ar(X0, dreg);
    }

    /// `dst = ac_m_sat(idx)` (u16 zero-extended). Clobbers `x16`.
    fn ac_m_sat(&mut self, dst: R, idx: usize, mode_40: Option<bool>) {
        let ac = acr(idx);
        self.a.ubfx64(dst, ac, 16, 16);
        match mode_40 {
            Some(false) => {}
            Some(true) => self.sat_tail(dst, ac),
            None => {
                let l_done = self.a.new_label();
                self.a.tbz(SRR, SR_40_MODE_BIT.trailing_zeros(), l_done);
                self.sat_tail(dst, ac);
                self.a.bind(l_done);
            }
        }
    }

    fn sat_tail(&mut self, dst: R, ac: R) {
        self.a.mov32_imm(X16, 0x7fff);
        self.a.cmp64_imm(ac, 0);
        self.a.csinc32(X16, X16, X16, Cond::Ge); // negative -> 0x8000
        self.a.cmp64_sxtw(ac, ac);
        self.a.csel32(dst, dst, X16, Cond::Eq);
    }

    /// `dst = read_ext_acc(reg_off & 3)`.
    fn read_ext_acc(&mut self, dst: R, reg_off: u16, mode_40: Option<bool>) {
        match reg_off & 3 {
            0 => self.a.uxth32(dst, X24),
            1 => self.a.uxth32(dst, X25),
            2 => self.ac_m_sat(dst, 0, mode_40),
            _ => self.ac_m_sat(dst, 1, mode_40),
        }
    }

    /// AX lane (`0 = AX0.L, 1 = AX1.L, 2 = AX0.H, 3 = AX1.H`) sign-extended to 64 bits.
    fn ax_lane_signed(&mut self, dst: R, lane: usize) {
        self.a.sbfx64(dst, axr(lane & 1), if lane >= 2 { 16 } else { 0 }, 16);
    }
    fn ax_lane_unsigned(&mut self, dst: R, lane: usize) {
        self.a.ubfx64(dst, axr(lane & 1), if lane >= 2 { 16 } else { 0 }, 16);
    }
    fn write_ax_lane(&mut self, lane: usize, src: R) {
        self.a.bfi32(axr(lane & 1), src, if lane >= 2 { 16 } else { 0 }, 16);
    }

    /// Writes a value (u16 in `src`) to the `ACM` part of `ac[idx]` honoring 40-bit mode.
    fn write_acm(&mut self, idx: usize, src: R, mode_40: Option<bool>) {
        let ac = acr(idx);
        match mode_40 {
            Some(true) => self.a.sbfiz64(ac, src, 16, 16),
            Some(false) => self.a.bfi64(ac, src, 16, 16),
            None => {
                let l_40 = self.a.new_label();
                let l_done = self.a.new_label();
                self.a.tbnz(SRR, SR_40_MODE_BIT.trailing_zeros(), l_40);
                self.a.bfi64(ac, src, 16, 16);
                self.a.b(l_done);
                self.a.bind(l_40);
                self.a.sbfiz64(ac, src, 16, 16);
                self.a.bind(l_done);
            }
        }
    }

    /// Reads a statically known core register into `dst` (u16 zero-extended).
    fn read_reg(&mut self, dst: R, reg: usize, st: &St) {
        match reg {
            0x00..=0x0b => self.a.ldrh(dst, CTX, off(OFF_AR) + (reg as u32) * 2),
            0x0c..=0x0d => {
                self.a.mov32_imm(X0, (reg - 0x0c) as u32);
                self.bl(self.tramp.h_pop);
                if dst != X0 {
                    self.a.mov32(dst, X0);
                }
            }
            0x10..=0x11 => self.a.ubfx64(dst, acr(reg - 0x10), 32, 16),
            0x12 => self.a.ldrh(dst, CTX, off(OFF_CR)),
            0x13 => self.a.uxth32(dst, SRR),
            0x18..=0x1b => self.ax_lane_unsigned(dst, reg - 0x18),
            0x1c..=0x1d => self.a.uxth32(dst, acr(reg - 0x1c)),
            0x1e..=0x1f => self.ac_m_sat(dst, reg - 0x1e, st.mode_40()),
            _ => unreachable!("non-core reg filtered by is_native_supported"),
        }
    }

    /// Writes `val` (u16 zero-extended, must not be `x0`/`x1` for stack regs) into a core register.
    fn write_reg(&mut self, reg: usize, val: R, st: &mut St) {
        match reg {
            0x00..=0x0b => {
                self.a.strh(val, CTX, off(OFF_AR) + (reg as u32) * 2);
                if (8..12).contains(&reg) {
                    st.wr_ffff[reg - 8] = false;
                }
            }
            0x0c..=0x0d => {
                if val != X1 {
                    self.a.mov32(X1, val);
                }
                self.a.mov32_imm(X0, (reg - 0x0c) as u32);
                self.bl(self.tramp.h_push);
            }
            0x10..=0x11 => {
                self.a.sxtb64(X0, val);
                self.a.bfi64(acr(reg - 0x10), X0, 32, 32);
            }
            0x12 => {
                self.a.and32_imm(X0, val, 0xff);
                self.a.strh(X0, CTX, off(OFF_CR));
            }
            0x13 => self.a.and32_imm(SRR, val, 0xffff & !u32::from(SR_100)),
            0x18..=0x1b => self.write_ax_lane(reg - 0x18, val),
            0x1c..=0x1d => self.a.bfi64(acr(reg - 0x1c), val, 0, 16),
            0x1e..=0x1f => self.write_acm(reg - 0x1e, val, st.mode_40()),
            _ => unreachable!("non-core reg filtered by is_native_supported"),
        }
    }

    fn write_reg_imm(&mut self, reg: usize, imm: u16, st: &mut St) {
        match reg {
            0x00..=0x0b => {
                self.a.mov32_imm(X0, u32::from(imm));
                self.a.strh(X0, CTX, off(OFF_AR) + (reg as u32) * 2);
                if (8..12).contains(&reg) {
                    st.wr_ffff[reg - 8] = imm == 0xffff;
                }
            }
            0x12 => {
                self.a.mov32_imm(X0, u32::from(imm & 0xff));
                self.a.strh(X0, CTX, off(OFF_CR));
            }
            0x13 => self.a.mov32_imm(SRR, u32::from(imm & !SR_100)),
            _ => {
                self.a.mov32_imm(X9, u32::from(imm));
                self.write_reg(reg, X9, st);
            }
        }
    }

    /// Updates `SR` from `x0` (40-bit value) with `w1` initial bits (via `h_sr64`).
    fn sr64_value(&mut self, v: R) {
        if v != X0 {
            self.a.mov64(X0, v);
        }
        self.a.mov32(X1, ZR);
        self.bl(self.tramp.h_sr64);
    }

    /// `update_sr64_add(v1, v2, res)` / sticky-only when `skip_sr`.
    fn sr64_add(&mut self, v1: R, v2: R, res: R, skip_sr: bool) {
        self.a.eor64(X2, v1, res);
        self.a.eor64(X3, v2, res);
        self.a.ands64(ZR, X2, X3);
        self.a.cset32(X4, Cond::Mi);
        if skip_sr {
            self.a.orr32_shift(SRR, SRR, X4, Shift::Lsl, 7);
            return;
        }
        self.a.cmp64(v1, res);
        self.a.cset32(X1, Cond::Hi);
        self.a.orr32_shift(X1, X1, X4, Shift::Lsl, 1);
        self.a.orr32_shift(X1, X1, X4, Shift::Lsl, 7);
        self.a.mov64(X0, res);
        self.bl(self.tramp.h_sr64);
    }

    /// `update_sr64_sub(v1, v2, res)` / sticky-only when `skip_sr`.
    fn sr64_sub(&mut self, v1: R, v2: R, res: R, skip_sr: bool) {
        self.a.eor64(X2, v1, res);
        self.a.neg64(X3, v2);
        self.a.eor64(X3, X3, res);
        self.a.ands64(ZR, X2, X3);
        self.a.cset32(X4, Cond::Mi);
        if skip_sr {
            self.a.orr32_shift(SRR, SRR, X4, Shift::Lsl, 7);
            return;
        }
        self.a.cmp64(v1, res);
        self.a.cset32(X1, Cond::Hs);
        self.a.orr32_shift(X1, X1, X4, Shift::Lsl, 1);
        self.a.orr32_shift(X1, X1, X4, Shift::Lsl, 7);
        self.a.mov64(X0, res);
        self.bl(self.tramp.h_sr64);
    }

    /// `update_sr16(m = w_val, over_s32(ac[idx]))`.
    fn sr16_ac(&mut self, val: R, idx: usize) {
        let ac = acr(idx);
        self.a.cmp64_sxtw(ac, ac);
        self.a.cset32(X1, Cond::Ne);
        self.a.lsl32_imm(X1, X1, SR_OVER_S32.trailing_zeros());
        if val != X0 {
            self.a.mov32(X0, val);
        }
        self.bl(self.tramp.h_sr16);
    }

    /// `x0 = x0 * x1` (doubled in `M2` mode). Clobbers `x2`.
    fn mul(&mut self, mode_m2: Option<bool>) {
        self.a.mul64(X0, X0, X1);
        match mode_m2 {
            Some(true) => self.a.add64(X0, X0, X0),
            Some(false) => {}
            None => {
                self.a.ubfx32(X2, SRR, SR_MUL_MODIFY.trailing_zeros(), 1);
                self.a.eor32_imm(X2, X2, 1);
                self.a.lslv64(X0, X0, X2);
            }
        }
    }

    /// `x0 = multiply_mulx(sreg, treg)` honoring `SR_MUL_UNSIGNED`. Clobbers `x1`, `x2`.
    fn mulx(&mut self, sreg: u16, treg: u16, sr_mode: Option<SrMode>) {
        let lane1 = if sreg == 0 { 0 } else { 2 };
        let lane2 = if treg == 0 { 1 } else { 3 };
        match sr_mode {
            Some(m) => {
                if sreg == 0 && m.mode_unsigned {
                    self.ax_lane_unsigned(X0, 0);
                } else {
                    self.ax_lane_signed(X0, lane1);
                }
                if treg == 0 && m.mode_unsigned {
                    self.ax_lane_unsigned(X1, 1);
                } else {
                    self.ax_lane_signed(X1, lane2);
                }
                self.mul(Some(m.mode_m2));
            }
            None => {
                let l_signed = self.a.new_label();
                let l_mul = self.a.new_label();
                self.ax_lane_signed(X0, lane1);
                self.ax_lane_signed(X1, lane2);
                if sreg == 0 || treg == 0 {
                    self.a.tbz(SRR, SR_MUL_UNSIGNED.trailing_zeros(), l_signed);
                    if sreg == 0 {
                        self.ax_lane_unsigned(X0, 0);
                    }
                    if treg == 0 {
                        self.ax_lane_unsigned(X1, 1);
                    }
                }
                self.a.b(l_mul);
                self.a.bind(l_signed);
                self.a.bind(l_mul);
                self.mul(None);
            }
        }
    }

    /// `dst = round_long_acc(src)` (40-bit sign-extended). Clobbers `x1`, `x2`.
    fn round_long_acc(&mut self, dst: R, src: R) {
        self.a.ubfx64(X1, src, 16, 1);
        self.a.mov32_imm(X2, 0x7fff);
        self.a.add64(X2, src, X2);
        self.a.add64(X2, X2, X1);
        self.a.and64_imm(X2, X2, !0xffff_u64);
        self.a.sext40(dst, X2);
    }

    /// Dynamic 7-bit shift of `x0` by raw shift value `w1`.
    fn shift7(&mut self, arith: bool, invert_sign: bool) {
        if !arith {
            self.a.ubfx64(X0, X0, 0, 40);
        }
        let l_done = self.a.new_label();
        let l_neg = self.a.new_label();
        self.a.and32_imm(X2, X1, 0x3f);
        self.a.cbz32(X2, l_done);
        self.a.tbnz(X1, 6, l_neg);
        if invert_sign {
            if arith {
                self.a.asrv64(X0, X0, X2);
            } else {
                self.a.lsrv64(X0, X0, X2);
            }
        } else {
            self.a.lslv64(X0, X0, X2);
        }
        self.a.b(l_done);
        self.a.bind(l_neg);
        self.a.mov32_imm(X3, 0x40);
        self.a.sub32(X2, X3, X2);
        if invert_sign {
            self.a.lslv64(X0, X0, X2);
        } else if arith {
            self.a.asrv64(X0, X0, X2);
        } else {
            self.a.lsrv64(X0, X0, X2);
        }
        self.a.bind(l_done);
        self.a.sext40(X0, X0);
    }

    fn ensure_prod_sext(&mut self, st: &mut St) {
        if st.prod_sext_needed {
            self.a.sext40(PROD, PROD);
            st.prod_sext_needed = false;
        }
    }

    fn flush_prod(&mut self, st: &St) {
        if st.prod_sext_needed {
            self.a.sext40(PROD, PROD);
        }
        match st.prod_clrp {
            ProdClrp::One => {
                self.a.strb(ZR, CTX, off(OFF_PROD_DIRTY));
                self.a.mov32_imm(X0, 1);
                self.a.strb(X0, CTX, off(OFF_PROD_CLRP));
            }
            ProdClrp::Zero => {
                if st.prod_dirty {
                    self.a.mov32_imm(X0, 1);
                    self.a.strb(X0, CTX, off(OFF_PROD_DIRTY));
                }
                self.a.strb(ZR, CTX, off(OFF_PROD_CLRP));
            }
            ProdClrp::Unknown => {
                if st.prod_dirty {
                    self.a.mov32_imm(X0, 1);
                    self.a.strb(X0, CTX, off(OFF_PROD_DIRTY));
                }
            }
        }
    }

    /// Jumps to `l_not_taken` when DSP condition `cond` is false (uses `w0`).
    fn test_cond(&mut self, cond: u16, l_nt: Label) {
        let a = &mut self.a;
        match cond & 0x0f {
            0x0 => {
                a.eor32_shift(X0, SRR, SRR, Shift::Lsr, 2);
                a.tbnz(X0, 1, l_nt);
            }
            0x1 => {
                a.eor32_shift(X0, SRR, SRR, Shift::Lsr, 2);
                a.tbz(X0, 1, l_nt);
            }
            0x2 => {
                a.tbnz(SRR, 2, l_nt);
                a.eor32_shift(X0, SRR, SRR, Shift::Lsr, 2);
                a.tbnz(X0, 1, l_nt);
            }
            0x3 => {
                let l_t = a.new_label();
                a.tbnz(SRR, 2, l_t);
                a.eor32_shift(X0, SRR, SRR, Shift::Lsr, 2);
                a.tbz(X0, 1, l_nt);
                a.bind(l_t);
            }
            0x4 => a.tbnz(SRR, 2, l_nt),
            0x5 => a.tbz(SRR, 2, l_nt),
            0x6 => a.tbnz(SRR, 0, l_nt),
            0x7 => a.tbz(SRR, 0, l_nt),
            0x8 => a.tbnz(SRR, 4, l_nt),
            0x9 => a.tbz(SRR, 4, l_nt),
            0xa => {
                a.tbnz(SRR, 2, l_nt);
                a.tst32_imm(SRR, 0x30);
                a.bcond(Cond::Eq, l_nt);
            }
            0xb => {
                let l_t = a.new_label();
                a.tbnz(SRR, 2, l_t);
                a.tst32_imm(SRR, 0x30);
                a.bcond(Cond::Ne, l_nt);
                a.bind(l_t);
            }
            0xc => a.tbnz(SRR, 6, l_nt),
            0xd => a.tbz(SRR, 6, l_nt),
            0xe => a.tbz(SRR, 1, l_nt),
            _ => {}
        }
    }

    fn push_const(&mut self, idx: u32, val_imm: Option<u16>, val_reg: R) {
        match val_imm {
            Some(v) => self.a.mov32_imm(X1, u32::from(v)),
            None => {
                if val_reg != X1 {
                    self.a.mov32(X1, val_reg);
                }
            }
        }
        self.a.mov32_imm(X0, idx);
        self.bl(self.tramp.h_push);
    }

    fn pop_const(&mut self, idx: u32) {
        self.a.mov32_imm(X0, idx);
        self.bl(self.tramp.h_pop);
    }

    fn emit_cold(&mut self) {
        let cold = std::mem::take(&mut self.cold);
        for c in cold {
            match c {
                Cold::ReadSlow { l, ret, addr, dst } => {
                    self.a.bind(l);
                    self.a.mov32(X0, addr);
                    self.bl(self.tramp.h_rd_slow);
                    if dst != X0 {
                        self.a.mov32(dst, X0);
                    }
                    self.a.b(ret);
                }
                Cold::WriteSlow { l, ret, addr, val } => {
                    self.a.bind(l);
                    if val != X1 {
                        self.a.mov32(X1, val);
                    }
                    self.a.mov32(X0, addr);
                    self.bl(self.tramp.h_wr_slow);
                    self.a.b(ret);
                }
                Cold::Event { l, completed, next_pc, st } => {
                    self.a.bind(l);
                    self.flush_prod(&st);
                    self.a.sub64_imm(CYC, CYC, completed);
                    self.set_pc(next_pc);
                    self.a.b_abs(self.tramp.exit_event);
                }
                Cold::Store { l, pc, tramp_off } => {
                    self.a.bind(l);
                    self.set_pc(pc);
                    self.a.b_abs(tramp_off);
                }
                Cold::Miss { l, pc } => {
                    self.a.bind(l);
                    self.miss_site = Some(self.a.len());
                    let l_body = self.a.new_label();
                    self.a.b(l_body); // patched to the next variant once compiled
                    self.a.bind(l_body);
                    self.set_pc(pc);
                    self.a.b_abs(self.tramp.exit_variant);
                }
            }
        }
    }
}

// ============================================================================
// Extended (parallel) opcodes: pre-main reads into x10/x11, post-main writeback
// ============================================================================

fn emit_ext_pre(c: &mut Ctx<'_>, op: ExtOp, opc: u16, st: &mut St) {
    let m40 = st.mode_40();
    if st.fast_loop {
        match op {
            ExtOp::NopExt => {}
            ExtOp::Dr => st.ar_delta[usize::from(opc & 3)] -= 1,
            ExtOp::Ir => st.ar_delta[usize::from(opc & 3)] += 1,
            ExtOp::Mv => c.read_ext_acc(X10, opc, m40),
            ExtOp::S => {
                let dreg = usize::from(opc & 3);
                c.read_ext_acc(X9, opc >> 3, m40);
                c.a.strh(X9, fast_ar_reg(dreg), (st.ar_delta[dreg] as u32) * 2);
                st.ar_delta[dreg] += 1;
            }
            ExtOp::L => {
                let sreg = usize::from(opc & 3);
                c.a.ldrh(X10, fast_ar_reg(sreg), (st.ar_delta[sreg] as u32) * 2);
                st.ar_delta[sreg] += 1;
            }
            ExtOp::Ls => {
                c.ac_m_sat(X12, usize::from(opc & 1), m40);
                c.a.strh(X12, X8, (st.ar_delta[3] as u32) * 2);
                c.a.ldrh(X10, X5, (st.ar_delta[0] as u32) * 2);
                st.ar_delta[3] += 1;
                st.ar_delta[0] += 1;
            }
            ExtOp::Sl => {
                c.ac_m_sat(X12, usize::from(opc & 1), m40);
                c.a.strh(X12, X5, (st.ar_delta[0] as u32) * 2);
                c.a.ldrh(X10, X8, (st.ar_delta[3] as u32) * 2);
                st.ar_delta[3] += 1;
                st.ar_delta[0] += 1;
            }
            ExtOp::Ld => {
                let sreg = usize::from(opc & 3);
                c.a.ldrh(X10, fast_ar_reg(sreg), (st.ar_delta[sreg] as u32) * 2);
                c.a.ldrh(X11, X8, (st.ar_delta[3] as u32) * 2);
                st.ar_delta[sreg] += 1;
                st.ar_delta[3] += 1;
            }
            ExtOp::Ldax => {
                let sreg = usize::from((opc >> 5) & 1);
                c.a.ldrh(X10, fast_ar_reg(sreg), (st.ar_delta[sreg] as u32) * 2);
                c.a.ldrh(X11, X8, (st.ar_delta[3] as u32) * 2);
                st.ar_delta[sreg] += 1;
                st.ar_delta[3] += 1;
            }
            _ => unreachable!("non-fast ExtOp filtered by analyze_fast_loop"),
        }
        return;
    }
    match op {
        ExtOp::NopExt => {}
        ExtOp::Dr => c.dec_ar(usize::from(opc & 3), st),
        ExtOp::Ir => c.inc_ar(usize::from(opc & 3), st),
        ExtOp::Nr => {
            let r = usize::from(opc & 3);
            c.increase_ar(r, r, st);
        }
        ExtOp::Mv => c.read_ext_acc(X10, opc, m40),
        ExtOp::S | ExtOp::Sn => {
            let dreg = usize::from(opc & 3);
            c.ld_ar(X8, dreg);
            c.read_ext_acc(X9, opc >> 3, m40);
            c.write_dmem(X8, X9);
            if op == ExtOp::Sn {
                c.increase_ar(dreg, dreg, st);
            } else {
                c.inc_ar(dreg, st);
            }
        }
        ExtOp::L | ExtOp::Ln => {
            let sreg = usize::from(opc & 3);
            c.ld_ar(X8, sreg);
            c.read_dmem(X10, X8);
            if op == ExtOp::Ln {
                c.increase_ar(sreg, sreg, st);
            } else {
                c.inc_ar(sreg, st);
            }
        }
        ExtOp::Ls | ExtOp::Lsn | ExtOp::Lsm | ExtOp::Lsnm => {
            c.ld_ar(X8, 0);
            c.ld_ar(X9, 3);
            c.ac_m_sat(X12, usize::from(opc & 1), m40);
            c.write_dmem(X9, X12);
            c.read_dmem(X10, X8);
            if matches!(op, ExtOp::Lsm | ExtOp::Lsnm) {
                c.increase_ar(DSP_REG_AR3, DSP_REG_AR3, st);
            } else {
                c.inc_ar(DSP_REG_AR3, st);
            }
            if matches!(op, ExtOp::Lsn | ExtOp::Lsnm) {
                c.increase_ar(DSP_REG_AR0, DSP_REG_AR0, st);
            } else {
                c.inc_ar(DSP_REG_AR0, st);
            }
        }
        ExtOp::Sl | ExtOp::Sln | ExtOp::Slm | ExtOp::Slnm => {
            c.ld_ar(X8, 0);
            c.ld_ar(X9, 3);
            c.ac_m_sat(X12, usize::from(opc & 1), m40);
            c.write_dmem(X8, X12);
            c.read_dmem(X10, X9);
            if matches!(op, ExtOp::Slm | ExtOp::Slnm) {
                c.increase_ar(DSP_REG_AR3, DSP_REG_AR3, st);
            } else {
                c.inc_ar(DSP_REG_AR3, st);
            }
            if matches!(op, ExtOp::Sln | ExtOp::Slnm) {
                c.increase_ar(DSP_REG_AR0, DSP_REG_AR0, st);
            } else {
                c.inc_ar(DSP_REG_AR0, st);
            }
        }
        ExtOp::Ld | ExtOp::Ldn | ExtOp::Ldm | ExtOp::Ldnm => {
            dual_load(
                c,
                usize::from(opc & 3),
                matches!(op, ExtOp::Ldn | ExtOp::Ldnm),
                matches!(op, ExtOp::Ldm | ExtOp::Ldnm),
                st,
            );
        }
        ExtOp::Ldax | ExtOp::Ldaxn | ExtOp::Ldaxm | ExtOp::Ldaxnm => {
            dual_load(
                c,
                usize::from((opc >> 5) & 1),
                matches!(op, ExtOp::Ldaxn | ExtOp::Ldaxnm),
                matches!(op, ExtOp::Ldaxm | ExtOp::Ldaxnm),
                st,
            );
        }
    }
}

fn dual_load(c: &mut Ctx<'_>, sreg: usize, use_ix_s: bool, use_ix_3: bool, st: &St) {
    c.ld_ar(X8, sreg);
    c.ld_ar(X9, 3);
    c.read_dmem(X10, X8);
    let l_diff = c.a.new_label();
    let l_done = c.a.new_label();
    c.a.eor32(X0, X8, X9);
    c.a.tst32_imm(X0, 0xfc00);
    c.a.bcond(Cond::Ne, l_diff);
    c.a.mov32(X11, X10);
    c.a.b(l_done);
    c.a.bind(l_diff);
    c.read_dmem(X11, X9);
    c.a.bind(l_done);
    if use_ix_s {
        c.increase_ar(sreg, sreg, st);
    } else {
        c.inc_ar(sreg, st);
    }
    if use_ix_3 {
        c.increase_ar(DSP_REG_AR3, DSP_REG_AR3, st);
    } else {
        c.inc_ar(DSP_REG_AR3, st);
    }
}

fn emit_ext_post(c: &mut Ctx<'_>, op: ExtOp, opc: u16, st: &St) {
    match op {
        ExtOp::NopExt | ExtOp::Dr | ExtOp::Ir | ExtOp::Nr | ExtOp::S | ExtOp::Sn => {}
        ExtOp::Mv => c.write_ax_lane(usize::from((opc >> 2) & 3), X10),
        ExtOp::L | ExtOp::Ln => {
            let dreg_off = usize::from((opc >> 3) & 7);
            if dreg_off < 4 {
                c.write_ax_lane(dreg_off, X10);
            } else if dreg_off < 6 {
                c.a.bfi64(acr(dreg_off - 4), X10, 0, 16);
            } else {
                c.write_acm(dreg_off - 6, X10, st.mode_40());
            }
        }
        ExtOp::Ls
        | ExtOp::Lsn
        | ExtOp::Lsm
        | ExtOp::Lsnm
        | ExtOp::Sl
        | ExtOp::Sln
        | ExtOp::Slm
        | ExtOp::Slnm => c.write_ax_lane(usize::from((opc >> 4) & 3), X10),
        ExtOp::Ld | ExtOp::Ldn | ExtOp::Ldm | ExtOp::Ldnm => {
            let d0 = (opc >> 5) & 1;
            let d1 = (opc >> 4) & 1;
            c.write_ax_lane(if d0 == 0 { 0 } else { 2 }, X10);
            c.write_ax_lane(if d1 == 0 { 1 } else { 3 }, X11);
        }
        ExtOp::Ldax | ExtOp::Ldaxn | ExtOp::Ldaxm | ExtOp::Ldaxnm => {
            let rreg = usize::from((opc >> 4) & 1);
            c.a.uxth32(axr(rreg), X11);
            c.a.bfi32(axr(rreg), X10, 16, 16);
        }
    }
}

// ============================================================================
// Main opcodes
// ============================================================================

#[allow(clippy::too_many_lines)]
fn emit_main(
    c: &mut Ctx<'_>,
    dsp: &DspLle,
    next_pc: u16,
    inst: DecodedInst,
    skip_sr: bool,
    st: &mut St,
) {
    let opc = inst.opc;
    let imm = inst.imm;
    let m2 = st.mode_m2();

    match inst.main {
        MainOp::Nop | MainOp::Nx => {}
        MainOp::Dar => {
            let r = usize::from(opc & 3);
            if st.fast_loop {
                st.ar_delta[r] -= 1;
            } else {
                c.dec_ar(r, st);
            }
        }
        MainOp::Iar => {
            let r = usize::from(opc & 3);
            if st.fast_loop {
                st.ar_delta[r] += 1;
            } else {
                c.inc_ar(r, st);
            }
        }
        MainOp::Subarn => c.decrease_ar(usize::from(opc & 3), st),
        MainOp::Addarn => c.increase_ar(usize::from(opc & 3), usize::from((opc >> 2) & 3), st),
        MainOp::Sbclr => {
            let bit = u32::from(opc & 7) + 6;
            c.a.and32_imm(SRR, SRR, !(1u32 << bit));
            if (1u16 << bit) == SR_MUL_MODIFY
                && let Some(m) = st.sr_mode.as_mut()
            {
                m.mode_m2 = true;
            }
        }
        MainOp::Sbset => {
            let bit = u32::from(opc & 7) + 6;
            c.a.orr32_imm(SRR, SRR, 1u32 << bit);
            if (1u16 << bit) == SR_MUL_MODIFY
                && let Some(m) = st.sr_mode.as_mut()
            {
                m.mode_m2 = false;
            }
        }
        MainOp::Srbith => {
            let (mask, set) = match (opc >> 8) & 7 {
                2 => (SR_MUL_MODIFY, false),
                3 => (SR_MUL_MODIFY, true),
                4 => (SR_MUL_UNSIGNED, false),
                5 => (SR_MUL_UNSIGNED, true),
                6 => (SR_40_MODE_BIT, false),
                7 => (SR_40_MODE_BIT, true),
                _ => (0, false),
            };
            if mask != 0 {
                if set {
                    c.a.orr32_imm(SRR, SRR, u32::from(mask));
                } else {
                    c.a.and32_imm(SRR, SRR, !u32::from(mask));
                }
                if let Some(m) = st.sr_mode.as_mut() {
                    match mask {
                        SR_MUL_MODIFY => m.mode_m2 = !set,
                        SR_MUL_UNSIGNED => m.mode_unsigned = set,
                        _ => m.mode_40 = set,
                    }
                }
            }
        }

        // --- Branches / calls / returns / hardware loops ---
        MainOp::Jcc => {
            let cond = opc & 0x0f;
            if cond == 0x0f {
                c.set_pc(imm);
            } else {
                let l_nt = c.a.new_label();
                c.set_pc(next_pc);
                c.test_cond(cond, l_nt);
                c.set_pc(imm);
                c.a.bind(l_nt);
            }
        }
        MainOp::Jmprcc => {
            let cond = opc & 0x0f;
            let reg = usize::from((opc >> 5) & 7);
            let l_nt = c.a.new_label();
            c.set_pc(next_pc);
            if cond != 0x0f {
                c.test_cond(cond, l_nt);
            }
            c.read_reg(X9, reg, st);
            c.a.strh(X9, CTX, off(OFF_PC));
            c.a.bind(l_nt);
        }
        MainOp::Call => {
            let cond = opc & 0x0f;
            let l_nt = c.a.new_label();
            c.set_pc(next_pc);
            if cond != 0x0f {
                c.test_cond(cond, l_nt);
            }
            c.push_const(0, Some(next_pc), X1);
            c.set_pc(imm);
            c.a.bind(l_nt);
        }
        MainOp::Callr => {
            let cond = opc & 0x0f;
            let reg = usize::from((opc >> 5) & 7);
            let l_nt = c.a.new_label();
            c.set_pc(next_pc);
            if cond != 0x0f {
                c.test_cond(cond, l_nt);
            }
            c.read_reg(X8, reg, st);
            c.push_const(0, Some(next_pc), X1);
            c.a.strh(X8, CTX, off(OFF_PC));
            c.a.bind(l_nt);
        }
        MainOp::Ret => {
            let cond = opc & 0x0f;
            let l_nt = c.a.new_label();
            c.set_pc(next_pc);
            if cond != 0x0f {
                c.test_cond(cond, l_nt);
            }
            c.pop_const(0);
            c.a.strh(X0, CTX, off(OFF_PC));
            c.a.bind(l_nt);
        }
        MainOp::Ifcc => {
            let cond = opc & 0x0f;
            let skipped = dsp.decoded_inst(next_pc);
            let skip_pc = next_pc.wrapping_add(u16::from(skipped.size));
            c.set_pc(next_pc);
            if cond != 0x0f {
                let l_skip = c.a.new_label();
                let l_done = c.a.new_label();
                c.test_cond(cond, l_skip);
                c.a.b(l_done);
                c.a.bind(l_skip);
                c.set_pc(skip_pc);
                c.a.bind(l_done);
            }
        }
        MainOp::Loop | MainOp::Loopi | MainOp::Bloop | MainOp::Bloopi => {
            let is_b = matches!(inst.main, MainOp::Bloop | MainOp::Bloopi);
            let (end_addr, skip_pc) = if is_b {
                let end_inst = dsp.decoded_inst(imm);
                (imm, imm.wrapping_add(u16::from(end_inst.size)))
            } else {
                let skipped = dsp.decoded_inst(next_pc);
                (next_pc, next_pc.wrapping_add(u16::from(skipped.size)))
            };
            let l_zero = c.a.new_label();
            let l_done = c.a.new_label();
            if matches!(inst.main, MainOp::Loop | MainOp::Bloop) {
                c.read_reg(X8, usize::from(opc & 0x1f), st);
            } else {
                c.a.mov32_imm(X8, u32::from(opc & 0xff));
            }
            c.a.cbz32(X8, l_zero);
            c.push_const(0, Some(next_pc), X1);
            c.push_const(2, Some(end_addr), X1);
            c.push_const(3, None, X8);
            c.set_pc(next_pc);
            c.a.b(l_done);
            c.a.bind(l_zero);
            c.set_pc(skip_pc);
            c.a.bind(l_done);
        }

        // --- Loads, stores, register moves ---
        MainOp::Lri => c.write_reg_imm(usize::from(opc & 0x1f), imm, st),
        MainOp::Lris => {
            let reg = usize::from((opc >> 8) & 7) + DSP_REG_AXL0;
            let val = ((opc as u8) as i8) as u16;
            c.write_reg_imm(reg, val, st);
        }
        MainOp::Lr => {
            c.a.mov32_imm(X8, u32::from(imm));
            c.read_dmem(X9, X8);
            c.write_reg(usize::from(opc & 0x1f), X9, st);
        }
        MainOp::Sr => {
            c.a.mov32_imm(X8, u32::from(imm));
            c.read_reg(X9, usize::from(opc & 0x1f), st);
            c.write_dmem(X8, X9);
        }
        MainOp::Si => {
            c.a.mov32_imm(X8, u32::from(((opc as u8) as i8) as u16));
            c.a.mov32_imm(X9, u32::from(imm));
            c.write_dmem(X8, X9);
        }
        MainOp::Mrr => {
            let sreg = usize::from(opc & 0x1f);
            let dreg = usize::from((opc >> 5) & 0x1f);
            c.read_reg(X9, sreg, st);
            c.write_reg(dreg, X9, st);
        }
        MainOp::Lrr | MainOp::Lrrd | MainOp::Lrri | MainOp::Lrrn => {
            let sreg = usize::from((opc >> 5) & 3);
            let dreg = usize::from(opc & 0x1f);
            c.ld_ar(X8, sreg);
            c.read_dmem(X9, X8);
            c.write_reg(dreg, X9, st);
            match inst.main {
                MainOp::Lrrd => c.dec_ar(sreg, st),
                MainOp::Lrri => c.inc_ar(sreg, st),
                MainOp::Lrrn => c.increase_ar(sreg, sreg, st),
                _ => {}
            }
        }
        MainOp::Srr | MainOp::Srrd | MainOp::Srri | MainOp::Srrn => {
            let dreg = usize::from((opc >> 5) & 3);
            let sreg = usize::from(opc & 0x1f);
            c.ld_ar(X8, dreg);
            c.read_reg(X9, sreg, st);
            c.write_dmem(X8, X9);
            match inst.main {
                MainOp::Srrd => c.dec_ar(dreg, st),
                MainOp::Srri => c.inc_ar(dreg, st),
                MainOp::Srrn => c.increase_ar(dreg, dreg, st),
                _ => {}
            }
        }
        MainOp::Lrs => {
            let reg = usize::from((opc >> 8) & 7) + 0x18;
            c.a.ldrh(X8, CTX, off(OFF_CR));
            c.a.lsl32_imm(X8, X8, 8);
            c.a.orr32_imm(X8, X8, u32::from(opc & 0xff));
            c.read_dmem(X9, X8);
            c.write_reg(reg, X9, st);
        }
        MainOp::Srsh | MainOp::Srs => {
            let reg = if inst.main == MainOp::Srsh {
                usize::from((opc >> 8) & 1) + DSP_REG_ACH0
            } else {
                usize::from((opc >> 8) & 3) + DSP_REG_ACL0
            };
            c.a.ldrh(X8, CTX, off(OFF_CR));
            c.a.lsl32_imm(X8, X8, 8);
            if (opc & 0xff) != 0 {
                c.a.orr32_imm(X8, X8, u32::from(opc & 0xff));
            }
            c.read_reg(X9, reg, st);
            c.write_dmem(X8, X9);
        }

        // --- Shifts ---
        MainOp::Lsl | MainOp::Asl => {
            let ac = acr(usize::from((opc >> 8) & 1));
            let shift = u32::from(opc & 0x3f);
            c.a.lsl64_imm(X0, ac, shift);
            c.a.sext40(ac, X0);
            if !skip_sr {
                c.sr64_value(ac);
            }
        }
        MainOp::Lsr => {
            let ac = acr(usize::from((opc >> 8) & 1));
            let shift = if (opc & 0x3f) == 0 { 0 } else { 0x40 - u32::from(opc & 0x3f) };
            c.a.ubfx64(X0, ac, 0, 40);
            c.a.lsr64_imm(X0, X0, shift);
            c.a.sext40(ac, X0);
            if !skip_sr {
                c.sr64_value(ac);
            }
        }
        MainOp::Asr => {
            let ac = acr(usize::from((opc >> 8) & 1));
            let shift = if (opc & 0x3f) == 0 { 0 } else { 0x40 - u32::from(opc & 0x3f) };
            c.a.asr64_imm(X0, ac, shift);
            c.a.sext40(ac, X0);
            if !skip_sr {
                c.sr64_value(ac);
            }
        }
        MainOp::Lsl16 => {
            let ac = acr(usize::from((opc >> 8) & 1));
            c.a.lsl64_imm(X0, ac, 16);
            c.a.sext40(ac, X0);
            if !skip_sr {
                c.sr64_value(ac);
            }
        }
        MainOp::Lsr16 => {
            let ac = acr(usize::from((opc >> 8) & 1));
            c.a.ubfx64(ac, ac, 16, 24);
            if !skip_sr {
                c.sr64_value(ac);
            }
        }
        MainOp::Asr16 => {
            let ac = acr(usize::from((opc >> 11) & 1));
            c.a.asr64_imm(ac, ac, 16);
            if !skip_sr {
                c.sr64_value(ac);
            }
        }
        MainOp::Lsrn | MainOp::Asrn => {
            c.a.mov64(X0, X24);
            c.a.ubfx64(X1, X25, 16, 16);
            c.shift7(inst.main == MainOp::Asrn, true);
            c.a.mov64(X24, X0);
            if !skip_sr {
                c.sr64_value(X24);
            }
        }
        MainOp::Lsrnrx | MainOp::Asrnrx => {
            let dreg = usize::from((opc >> 8) & 1);
            let sreg = usize::from((opc >> 9) & 1);
            c.a.mov64(X0, acr(dreg));
            c.ax_lane_unsigned(X1, sreg + 2);
            c.shift7(inst.main == MainOp::Asrnrx, false);
            c.a.mov64(acr(dreg), X0);
            if !skip_sr {
                c.sr64_value(acr(dreg));
            }
        }
        MainOp::Lsrnr | MainOp::Asrnr => {
            let dreg = usize::from((opc >> 8) & 1);
            c.a.mov64(X0, acr(dreg));
            c.a.ubfx64(X1, acr(1 - dreg), 16, 16);
            c.shift7(inst.main == MainOp::Asrnr, false);
            c.a.mov64(acr(dreg), X0);
            if !skip_sr {
                c.sr64_value(acr(dreg));
            }
        }

        // --- Bitwise and logic-zero ---
        MainOp::Andr
        | MainOp::Orr
        | MainOp::Xorr
        | MainOp::Andc
        | MainOp::Orc
        | MainOp::Xorc
        | MainOp::Notc
        | MainOp::Andi
        | MainOp::Ori
        | MainOp::Xori => {
            let dreg = usize::from((opc >> 8) & 1);
            let ac = acr(dreg);
            c.a.ubfx64(X12, ac, 16, 16);
            match inst.main {
                MainOp::Andr | MainOp::Orr | MainOp::Xorr => {
                    c.ax_lane_unsigned(X13, usize::from((opc >> 9) & 1) + 2);
                }
                MainOp::Andc | MainOp::Orc | MainOp::Xorc => {
                    c.a.ubfx64(X13, acr(1 - dreg), 16, 16);
                }
                MainOp::Notc => c.a.mov32_imm(X13, 0xffff),
                _ => c.a.mov32_imm(X13, u32::from(imm)),
            }
            match inst.main {
                MainOp::Andr | MainOp::Andc | MainOp::Andi => c.a.and32(X12, X12, X13),
                MainOp::Orr | MainOp::Orc | MainOp::Ori => c.a.orr32(X12, X12, X13),
                _ => c.a.eor32(X12, X12, X13),
            }
            c.a.bfi64(ac, X12, 16, 16);
            if !skip_sr {
                c.sr16_ac(X12, dreg);
            }
        }
        MainOp::Andf | MainOp::Andcf => {
            let ac = acr(usize::from((opc >> 8) & 1));
            c.a.ubfx64(X0, ac, 16, 16);
            c.a.mov32_imm(X1, u32::from(imm));
            c.a.and32(X0, X0, X1);
            if inst.main == MainOp::Andf {
                c.a.cmp32_imm(X0, 0);
            } else {
                c.a.cmp32(X0, X1);
            }
            c.a.cset32(X2, Cond::Eq);
            c.a.bfi32(SRR, X2, SR_LOGIC_ZERO.trailing_zeros(), 1);
        }

        // --- 40-bit accumulator ALU ---
        MainOp::Clr => {
            let ac = acr(usize::from((opc >> 11) & 1));
            c.a.mov64(ac, ZR);
            if !skip_sr {
                c.sr64_value(ac);
            }
        }
        MainOp::Clrl => {
            let ac = acr(usize::from((opc >> 8) & 1));
            c.round_long_acc(ac, ac);
            if !skip_sr {
                c.sr64_value(ac);
            }
        }
        MainOp::Mov => {
            let dreg = usize::from((opc >> 8) & 1);
            c.a.mov64(acr(dreg), acr(1 - dreg));
            if !skip_sr {
                c.sr64_value(acr(dreg));
            }
        }
        MainOp::Movr => {
            let ac = acr(usize::from((opc >> 8) & 1));
            let lane = usize::from((opc >> 9) & 3);
            c.ax_lane_signed(X0, lane);
            c.a.lsl64_imm(ac, X0, 16);
            if !skip_sr {
                c.sr64_value(ac);
            }
        }
        MainOp::Movax => {
            let ac = acr(usize::from((opc >> 8) & 1));
            c.a.sxtw64(ac, axr(usize::from((opc >> 9) & 1)));
            if !skip_sr {
                c.sr64_value(ac);
            }
        }
        MainOp::Movp => {
            c.ensure_prod_sext(st);
            let ac = acr(usize::from((opc >> 8) & 1));
            c.a.mov64(ac, PROD);
            if !skip_sr {
                c.sr64_value(ac);
            }
        }
        MainOp::Movnp => {
            c.ensure_prod_sext(st);
            let ac = acr(usize::from((opc >> 8) & 1));
            c.a.neg64(X0, PROD);
            c.a.sext40(ac, X0);
            if !skip_sr {
                c.sr64_value(ac);
            }
        }
        MainOp::Movpz => {
            c.ensure_prod_sext(st);
            let ac = acr(usize::from((opc >> 8) & 1));
            c.round_long_acc(ac, PROD);
            if !skip_sr {
                c.sr64_value(ac);
            }
        }
        MainOp::Abs => {
            let ac = acr(usize::from((opc >> 11) & 1));
            c.a.cmp64_imm(ac, 0);
            c.a.csneg64(X0, ac, ac, Cond::Ge);
            c.a.sext40(ac, X0);
            if !skip_sr {
                c.sr64_value(ac);
            }
        }
        MainOp::Neg => {
            let ac = acr(usize::from((opc >> 8) & 1));
            c.a.mov64(X13, ac); // v2
            c.a.neg64(X0, ac);
            c.a.sext40(ac, X0);
            c.sr64_sub(ZR, X13, ac, skip_sr);
        }
        MainOp::Add
        | MainOp::Addr
        | MainOp::Addax
        | MainOp::Addaxl
        | MainOp::Addp
        | MainOp::Addi
        | MainOp::Addis
        | MainOp::Inc
        | MainOp::Incm => {
            let dreg = usize::from((opc >> 8) & 1);
            let ac = acr(dreg);
            c.a.mov64(X12, ac); // v1
            match inst.main {
                MainOp::Add => c.a.mov64(X13, acr(1 - dreg)),
                MainOp::Addr => {
                    c.ax_lane_signed(X0, usize::from((opc >> 9) & 3));
                    c.a.lsl64_imm(X13, X0, 16);
                }
                MainOp::Addax => c.a.sxtw64(X13, axr(usize::from((opc >> 9) & 1))),
                MainOp::Addaxl => c.ax_lane_unsigned(X13, usize::from((opc >> 9) & 1)),
                MainOp::Addp => {
                    c.ensure_prod_sext(st);
                    c.a.mov64(X13, PROD);
                }
                MainOp::Addi => c.a.mov64_imm(X13, (i64::from(imm as i16) << 16) as u64),
                MainOp::Addis => {
                    c.a.mov64_imm(X13, (i64::from((opc as u8) as i8) << 16) as u64);
                }
                MainOp::Inc => c.a.mov32_imm(X13, 1),
                _ => c.a.mov32_imm(X13, 0x1_0000),
            }
            c.a.add64(X0, X12, X13);
            c.a.sext40(ac, X0);
            c.sr64_add(X12, X13, ac, skip_sr);
        }
        MainOp::Sub | MainOp::Subr | MainOp::Subax | MainOp::Subp | MainOp::Dec | MainOp::Decm => {
            let dreg = usize::from((opc >> 8) & 1);
            let ac = acr(dreg);
            c.a.mov64(X12, ac);
            match inst.main {
                MainOp::Sub => c.a.mov64(X13, acr(1 - dreg)),
                MainOp::Subr => {
                    c.ax_lane_signed(X0, usize::from((opc >> 9) & 3));
                    c.a.lsl64_imm(X13, X0, 16);
                }
                MainOp::Subax => c.a.sxtw64(X13, axr(usize::from((opc >> 9) & 1))),
                MainOp::Subp => {
                    c.ensure_prod_sext(st);
                    c.a.mov64(X13, PROD);
                }
                MainOp::Dec => c.a.mov32_imm(X13, 1),
                _ => c.a.mov32_imm(X13, 0x1_0000),
            }
            c.a.sub64(X0, X12, X13);
            c.a.sext40(ac, X0);
            c.sr64_sub(X12, X13, ac, skip_sr);
        }
        MainOp::Addpaxz => {
            c.ensure_prod_sext(st);
            let ac = acr(usize::from((opc >> 8) & 1));
            let sreg = usize::from((opc >> 9) & 1);
            c.round_long_acc(X12, PROD);
            c.a.sxtw64(X13, axr(sreg));
            c.a.and64_imm(X13, X13, !0xffff_u64);
            c.a.add64(X0, X12, X13);
            c.a.sext40(ac, X0);
            if !skip_sr {
                c.a.cmp64(PROD, ac);
                c.a.cset32(X1, Cond::Hi);
                c.a.mov64(X0, ac);
                c.bl(c.tramp.h_sr64);
            }
        }
        MainOp::Cmp | MainOp::Cmpi | MainOp::Cmpis | MainOp::Cmpaxh => {
            match inst.main {
                MainOp::Cmp => {
                    c.a.mov64(X12, X24);
                    c.a.mov64(X13, X25);
                }
                MainOp::Cmpi => {
                    c.a.mov64(X12, acr(usize::from((opc >> 8) & 1)));
                    c.a.mov64_imm(X13, (i64::from(imm as i16) << 16) as u64);
                }
                MainOp::Cmpis => {
                    c.a.mov64(X12, acr(usize::from((opc >> 8) & 1)));
                    c.a.mov64_imm(X13, (i64::from((opc as u8) as i8) << 16) as u64);
                }
                _ => {
                    let rreg = usize::from((opc >> 12) & 1);
                    let sreg = usize::from((opc >> 11) & 1);
                    c.a.mov64(X12, acr(sreg));
                    c.ax_lane_signed(X0, rreg + 2);
                    c.a.lsl64_imm(X13, X0, 16);
                }
            }
            c.a.sub64(X0, X12, X13);
            c.a.sext40(X14, X0);
            c.sr64_sub(X12, X13, X14, skip_sr);
        }
        MainOp::Tst => {
            if !skip_sr {
                c.sr64_value(acr(usize::from((opc >> 11) & 1)));
            }
        }
        MainOp::Tstprod => {
            if !skip_sr {
                c.ensure_prod_sext(st);
                c.sr64_value(PROD);
            }
        }
        MainOp::Tstaxh => {
            if !skip_sr {
                c.ax_lane_unsigned(X0, usize::from((opc >> 8) & 1) + 2);
                c.a.mov32(X1, ZR);
                c.bl(c.tramp.h_sr16);
            }
        }

        // --- Multiplier and MAC ---
        MainOp::Clrp => {
            c.a.mov64(PROD, ZR);
            st.prod_dirty = false;
            st.prod_clrp = ProdClrp::One;
            st.prod_sext_needed = false;
        }
        MainOp::Madd
        | MainOp::Msub
        | MainOp::Maddc
        | MainOp::Msubc
        | MainOp::Maddx
        | MainOp::Msubx => {
            match inst.main {
                MainOp::Madd | MainOp::Msub => {
                    let sreg = usize::from((opc >> 8) & 1);
                    c.ax_lane_signed(X0, sreg);
                    c.ax_lane_signed(X1, sreg + 2);
                }
                MainOp::Maddc | MainOp::Msubc => {
                    let treg = usize::from((opc >> 8) & 1);
                    let sreg = usize::from((opc >> 9) & 1);
                    c.a.sbfx64(X0, acr(sreg), 16, 16);
                    c.ax_lane_signed(X1, treg + 2);
                }
                _ => {
                    let treg = (opc >> 8) & 1;
                    let sreg = (opc >> 9) & 1;
                    c.ax_lane_signed(X0, if sreg == 0 { 0 } else { 2 });
                    c.ax_lane_signed(X1, if treg == 0 { 1 } else { 3 });
                }
            }
            let is_add = matches!(inst.main, MainOp::Madd | MainOp::Maddc | MainOp::Maddx);
            match (m2, is_add) {
                (Some(false), true) => c.a.madd64(PROD, X0, X1, PROD),
                (Some(false), false) => c.a.msub64(PROD, X0, X1, PROD),
                (Some(true), true) => {
                    c.a.mul64(X0, X0, X1);
                    c.a.add64_shift(PROD, PROD, X0, Shift::Lsl, 1);
                }
                _ => {
                    c.mul(m2);
                    if is_add {
                        c.a.add64(PROD, PROD, X0);
                    } else {
                        c.a.sub64(PROD, PROD, X0);
                    }
                }
            }
            st.prod_dirty = true;
            st.prod_clrp = ProdClrp::Zero;
            st.prod_sext_needed = true;
        }
        MainOp::Mul | MainOp::Mulaxh | MainOp::Mulc | MainOp::Mulx => {
            match inst.main {
                MainOp::Mul => {
                    let sreg = usize::from((opc >> 11) & 1);
                    c.ax_lane_signed(X0, sreg + 2);
                    c.ax_lane_signed(X1, sreg);
                    c.mul(m2);
                }
                MainOp::Mulaxh => {
                    c.ax_lane_signed(X0, 2);
                    c.a.mov64(X1, X0);
                    c.mul(m2);
                }
                MainOp::Mulc => {
                    let treg = usize::from((opc >> 11) & 1);
                    let sreg = usize::from((opc >> 12) & 1);
                    c.a.sbfx64(X0, acr(sreg), 16, 16);
                    c.ax_lane_signed(X1, treg + 2);
                    c.mul(m2);
                }
                _ => c.mulx((opc >> 12) & 1, (opc >> 11) & 1, st.sr_mode),
            }
            c.a.mov64(PROD, X0);
            st.prod_dirty = true;
            st.prod_clrp = ProdClrp::Zero;
            st.prod_sext_needed = false;
        }
        MainOp::Mulmvz
        | MainOp::Mulac
        | MainOp::Mulmv
        | MainOp::Mulcmvz
        | MainOp::Mulcac
        | MainOp::Mulcmv
        | MainOp::Mulxmvz
        | MainOp::Mulxac
        | MainOp::Mulxmv => {
            c.ensure_prod_sext(st);
            let rreg = usize::from((opc >> 8) & 1);
            let ac = acr(rreg);
            match inst.main {
                MainOp::Mulmvz | MainOp::Mulcmvz | MainOp::Mulxmvz => c.round_long_acc(X12, PROD),
                MainOp::Mulac | MainOp::Mulcac | MainOp::Mulxac => {
                    c.a.add64(X0, ac, PROD);
                    c.a.sext40(X12, X0);
                }
                _ => c.a.mov64(X12, PROD),
            }
            match inst.main {
                MainOp::Mulmvz | MainOp::Mulac | MainOp::Mulmv => {
                    let sreg = usize::from((opc >> 11) & 1);
                    c.ax_lane_signed(X0, sreg);
                    c.ax_lane_signed(X1, sreg + 2);
                    c.mul(m2);
                }
                MainOp::Mulcmvz | MainOp::Mulcac | MainOp::Mulcmv => {
                    let treg = usize::from((opc >> 11) & 1);
                    let sreg = usize::from((opc >> 12) & 1);
                    // Reads the OLD ac_m(sreg) before storing the new ac[rreg].
                    c.a.sbfx64(X0, acr(sreg), 16, 16);
                    c.ax_lane_signed(X1, treg + 2);
                    c.mul(m2);
                }
                _ => c.mulx((opc >> 12) & 1, (opc >> 11) & 1, st.sr_mode),
            }
            c.a.mov64(PROD, X0);
            st.prod_dirty = true;
            st.prod_clrp = ProdClrp::Zero;
            st.prod_sext_needed = false;
            c.a.mov64(ac, X12);
            if !skip_sr {
                c.sr64_value(ac);
            }
        }

        MainOp::Halt
        | MainOp::Rti
        | MainOp::Ilrr
        | MainOp::Ilrrd
        | MainOp::Ilrri
        | MainOp::Ilrrn => unreachable!("filtered by is_native_supported"),
    }
}

// ============================================================================
// Block compiler
// ============================================================================

/// Compiles one native AArch64 variant of the basic block starting at `start_pc`.
///
/// Specialized variants (`generic == false`) snapshot the current `SR` arithmetic
/// mode (`SR & 0xE000`) and whether all `WR == 0xFFFF`, and begin with a guard whose
/// miss branch is a patchable `b` (returned as `miss_site`). The generic variant has
/// no guard and handles every mode at run time.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn compile_block(
    dsp: &DspLle,
    start_pc: u16,
    loop_ends: &[bool; 4096],
    tramp: &Trampolines,
    blocks: &[*const u8; 8192],
    code_base: *const u8,
    compile_stub_ptr: *const u8,
    code_mem: &mut CodeMemory,
    out_patches: &mut Vec<PatchSite>,
    generic: bool,
) -> Option<Compiled> {
    let base = start_pc & 0xf000;
    let first_inst = dsp.decoded_inst(start_pc);
    let mut c = Ctx { a: Asm::with_capacity(256), tramp, cold: Vec::new(), miss_site: None };

    if !is_native_supported(first_inst) {
        c.set_pc(start_pc);
        c.a.b_abs(tramp.exit_fallback);
        let ptr = push_block(code_mem, c.a, &[], out_patches)?;
        return Some(Compiled { ptr, miss_site: None });
    }

    // Collect the basic block.
    let mut insts: [(u16, DecodedInst); MAX_BLOCK_INSTS] = [(0, DecodedInst::NOP); MAX_BLOCK_INSTS];
    let mut count = 0usize;
    let mut cur_pc = start_pc;
    let mut ends_on_branch = false;
    let mut ends_on_loop_end = false;
    let mut ends_on_sr_write = false;
    while count < MAX_BLOCK_INSTS && (cur_pc & 0xf000) == base {
        let inst = dsp.decoded_inst(cur_pc);
        if count > 0 && (!is_native_supported(inst) || inst.main == MainOp::Ifcc) {
            break;
        }
        insts[count] = (cur_pc, inst);
        count += 1;
        let next_pc = cur_pc.wrapping_add(u16::from(inst.size));
        let last_word = next_pc.wrapping_sub(1);
        let hit_loop_end =
            (last_word & 0xf000) == base && loop_ends[usize::from(last_word & 0x0fff)];
        cur_pc = next_pc;
        if is_branch_op(inst.main) {
            ends_on_branch = true;
            ends_on_loop_end = hit_loop_end;
            break;
        }
        if writes_sr_reg(inst) {
            ends_on_sr_write = true;
            ends_on_loop_end = hit_loop_end;
            break;
        }
        if hit_loop_end {
            ends_on_loop_end = true;
            break;
        }
    }
    let end_pc = cur_pc;
    let last_word_pc = end_pc.wrapping_sub(1);
    let any_ifx = insts[..count].iter().any(|&(_, i)| may_bail_ifx(i));

    let backward_wait_dest = {
        let (last_pc, last_inst) = insts[count - 1];
        if last_inst.main == MainOp::Jcc
            && last_inst.imm <= last_pc
            && dsp.decoded_inst(last_inst.imm).is_pure_wait_entry()
        {
            Some(last_inst.imm)
        } else {
            None
        }
    };

    // Backward liveness of `SR_CMP_MASK` (event stubs run after the instruction completes).
    let mut dead_sr = [false; MAX_BLOCK_INSTS];
    let mut sr_dead = false;
    for i in (0..count).rev() {
        let inst = insts[i].1;
        if (i + 1 < count && may_bail_ifx(inst))
            || is_branch_op(inst.main)
            || reads_sr_reg(inst)
            || writes_sr_reg(inst)
        {
            sr_dead = false;
        }
        dead_sr[i] = sr_dead && overwrites_sr_cmp_unconditionally(inst.main);
        if is_branch_op(inst.main) || reads_sr_reg(inst) || writes_sr_reg(inst) {
            sr_dead = false;
        } else if overwrites_sr_cmp_unconditionally(inst.main) {
            sr_dead = true;
        }
    }

    let mut local_patches: Vec<(usize, usize)> = Vec::new();
    let chain = |c: &mut Ctx<'_>, local_patches: &mut Vec<(usize, usize)>, target_pc: u16| {
        let slot = (((target_pc >> 3) & 0x1000) | (target_pc & 0x0fff)) as usize;
        let existing = blocks[slot];
        if existing != compile_stub_ptr {
            c.a.b_abs((existing as usize) - (code_base as usize));
        } else {
            local_patches.push((c.a.len(), slot));
            c.a.b_abs(tramp.dispatch_pc);
        }
    };

    // --- Variant guard ---
    let l_entry = c.a.new_label();
    c.a.bind(l_entry);
    let (sr_mode, wr_ffff) = if generic {
        (None, [false; 4])
    } else {
        let expected = dsp.sr & SrMode::MASK;
        let all_ffff = dsp.wr == [0xffff; 4];
        let l_miss = c.a.new_label();
        c.a.and32_imm(X0, SRR, u32::from(SrMode::MASK));
        c.a.cmp32_imm(X0, u32::from(expected));
        c.a.bcond(Cond::Ne, l_miss);
        if all_ffff {
            c.a.ldr64(X0, CTX, off(OFF_WR));
            c.a.cmn64_imm(X0, 1);
            c.a.bcond(Cond::Ne, l_miss);
        }
        c.cold.push(Cold::Miss { l: l_miss, pc: start_pc });
        (Some(SrMode::from_sr(expected)), [all_ffff; 4])
    };

    // --- Dynamic ST2 mid-block guard ---
    if count > 1 {
        let l_ok = c.a.new_label();
        c.a.ldrh(X0, CTX, off(OFF_ST) + 6);
        c.a.cbz32(X0, l_ok);
        c.a.ldrh(X0, CTX, off(OFF_ST) + 4);
        c.a.mov32_imm(X1, u32::from(start_pc));
        c.a.sub32(X0, X0, X1);
        c.a.uxth32(X0, X0);
        c.a.cmp32_imm(X0, u32::from(last_word_pc.wrapping_sub(start_pc)));
        c.a.bcond(Cond::Hs, l_ok);
        c.set_pc(start_pc);
        c.a.b_abs(tramp.exit_fallback);
        c.a.bind(l_ok);
    }

    // --- Exact cycle guard ---
    c.a.cmp64_imm(CYC, count as u32);
    c.bcond_store_exit(Cond::Lt, start_pc, tramp.exit_short_slice);

    // --- Optional verified zero-check BLOOP/BLOOPI multi-iteration burst kernel ---
    let fast_plan = if !generic
        && wr_ffff == [true; 4]
        && !ends_on_branch
        && !ends_on_sr_write
        && ends_on_loop_end
    {
        analyze_fast_loop(&insts, count)
    } else {
        None
    };

    if let Some(ref plan) = fast_plan {
        let l_slow_body = c.a.new_label();
        let l_burst_top = c.a.new_label();

        // 1. Active hardware self-loop with S = st[3] >= 2, st[0] == start_pc, st[2] == last_word_pc.
        c.a.ldrh(X0, CTX, off(OFF_ST) + 6); // X0 = S
        c.a.cmp32_imm(X0, 2);
        c.a.bcond(Cond::Lo, l_slow_body);
        c.a.ldrh(X1, CTX, off(OFF_ST));
        c.a.mov32_imm(X2, u32::from(start_pc));
        c.a.cmp32(X1, X2);
        c.a.bcond(Cond::Ne, l_slow_body);
        c.a.ldrh(X1, CTX, off(OFF_ST) + 4);
        c.a.mov32_imm(X2, u32::from(last_word_pc));
        c.a.cmp32(X1, X2);
        c.a.bcond(Cond::Ne, l_slow_body);
        c.a.ldrb(X1, CTX, off(OFF_IFX_EVENT));
        c.a.cbnz32(X1, l_slow_body);

        // 2. Total burst cycles S * count <= cycles_left (`X4 = S * count`).
        c.a.mov32_imm(X2, count as u32);
        c.a.mul64(X4, X0, X2);
        c.a.cmp64(CYC, X4);
        c.a.bcond(Cond::Lt, l_slow_body);

        // 3. Up-front DRAM/COEF bounds + disjoint 1K-bank proof (`X1 = S - 1`).
        c.a.sub64_imm(X1, X0, 1);
        for r in 0..3usize {
            if let Some(max_off) = plan.ar_max_access[r] {
                c.ld_ar(X2, r);
                if plan.ar_net_delta[r] > 0 {
                    c.a.mov32_imm(X3, plan.ar_net_delta[r] as u32);
                    c.a.madd64(X2, X1, X3, X2);
                }
                if max_off > 0 {
                    c.a.add64_imm(X2, X2, u32::from(max_off));
                }
                c.a.cmp64_imm(X2, 0x1000);
                c.a.bcond(Cond::Hs, l_slow_body);
            }
        }
        if let Some(max_off) = plan.ar_max_access[3] {
            let l_ar3_coef = c.a.new_label();
            let l_ar3_ok = c.a.new_label();
            c.ld_ar(X2, 3);
            c.a.cmp32_imm(X2, 0x1000);
            c.a.bcond(Cond::Hs, l_ar3_coef);

            // AR3 in DRAM (< 0x1000).
            if plan.ar_net_delta[3] > 0 {
                c.a.mov32_imm(X3, plan.ar_net_delta[3] as u32);
                c.a.madd64(X2, X1, X3, X2);
            }
            if max_off > 0 {
                c.a.add64_imm(X2, X2, u32::from(max_off));
            }
            c.a.cmp64_imm(X2, 0x1000);
            c.a.bcond(Cond::Hs, l_slow_body);

            // Verify AR3 and each paired AR[s] stay in disjoint 1K DRAM banks.
            if plan.dual_load_sreg_mask != 0 {
                c.a.lsr32_imm(X2, X2, 10); // end bank of AR3
                c.ld_ar(X9, 3);
                c.a.lsr32_imm(X9, X9, 10); // start bank of AR3
                c.a.cmp32(X9, X2);
                c.a.bcond(Cond::Ne, l_slow_body);
                for s in 0..3usize {
                    if (plan.dual_load_sreg_mask & (1u8 << s)) != 0 {
                        let max_s = plan.ar_max_access[s].unwrap_or(0);
                        c.ld_ar(X2, s);
                        c.a.lsr32_imm(X10, X2, 10); // start bank of AR[s]
                        c.a.cmp32(X10, X9);
                        c.a.bcond(Cond::Eq, l_slow_body);
                        if plan.ar_net_delta[s] > 0 {
                            c.a.mov32_imm(X3, plan.ar_net_delta[s] as u32);
                            c.a.madd64(X2, X1, X3, X2);
                        }
                        if max_s > 0 {
                            c.a.add64_imm(X2, X2, u32::from(max_s));
                        }
                        c.a.lsr32_imm(X2, X2, 10); // end bank of AR[s]
                        c.a.cmp32(X10, X2);
                        c.a.bcond(Cond::Ne, l_slow_body);
                    }
                }
            }
            c.ld_ar(X2, 3);
            c.a.add64_shift(X8, DRAM, X2, Shift::Lsl, 1);
            c.a.b(l_ar3_ok);

            // AR3 in COEF (0x1000..0x17FF, read-only).
            c.a.bind(l_ar3_coef);
            if plan.written_ar3 {
                c.a.b(l_slow_body);
            } else {
                c.a.sub32_imm(X2, X2, 0x1000);
                c.a.cmp32_imm(X2, 0x0800);
                c.a.bcond(Cond::Hs, l_slow_body);
                c.a.mov64(X9, X2); // save initial COEF offset
                if plan.ar_net_delta[3] > 0 {
                    c.a.mov32_imm(X3, plan.ar_net_delta[3] as u32);
                    c.a.madd64(X2, X1, X3, X2);
                }
                if max_off > 0 {
                    c.a.add64_imm(X2, X2, u32::from(max_off));
                }
                c.a.cmp64_imm(X2, 0x0800);
                c.a.bcond(Cond::Hs, l_slow_body);
                c.a.add64_shift(X8, COEF, X9, Shift::Lsl, 1);
            }
            c.a.bind(l_ar3_ok);
        }

        // 4. All checks passed! Pin live byte pointers X5..X7 for accessed AR0..2,
        //    subtract all S * count cycles once, and set X15 = S - 1.
        for (r, max_acc) in plan.ar_max_access.iter().enumerate().take(3) {
            if max_acc.is_some() {
                c.ld_ar(X2, r);
                c.a.add64_shift(fast_ar_reg(r), DRAM, X2, Shift::Lsl, 1);
            }
        }
        c.a.sub64(CYC, CYC, X4);
        c.a.mov32(X15, X1); // X15 = S - 1 (>= 1)

        // Compute loop-carried dead SR_CMP_MASK flags (zero IFX bailouts possible!).
        let mut fast_dead_sr = [false; MAX_BLOCK_INSTS];
        let mut fsr_dead = false;
        let mut loop_overwrites_sr = false;
        for i in (0..count).rev() {
            let inst = insts[i].1;
            fast_dead_sr[i] = fsr_dead && overwrites_sr_cmp_unconditionally(inst.main);
            if overwrites_sr_cmp_unconditionally(inst.main) {
                fsr_dead = true;
                loop_overwrites_sr = true;
            }
        }

        // --- Hot S - 1 zero-check iterations ---
        c.a.bind(l_burst_top);
        let mut st_burst = St {
            fast_loop: true,
            sr_mode,
            wr_ffff,
            ar_delta: [0; 4],
            prod_dirty: false,
            prod_clrp: ProdClrp::Unknown,
            prod_sext_needed: false,
        };
        for idx in 0..count {
            let (pc, inst) = insts[idx];
            let next_pc = pc.wrapping_add(u16::from(inst.size));
            let skip = fast_dead_sr[idx]
                || (loop_overwrites_sr && overwrites_sr_cmp_unconditionally(inst.main));
            if inst.ext != ExtOp::NopExt {
                emit_ext_pre(&mut c, inst.ext, inst.opc, &mut st_burst);
            }
            emit_main(&mut c, dsp, next_pc, inst, skip, &mut st_burst);
            if inst.ext != ExtOp::NopExt {
                emit_ext_post(&mut c, inst.ext, inst.opc, &st_burst);
            }
        }
        c.ensure_prod_sext(&mut st_burst);
        for r in 0..4usize {
            if plan.ar_max_access[r].is_some() && plan.ar_net_delta[r] > 0 {
                c.a.add64_imm(fast_ar_reg(r), fast_ar_reg(r), (plan.ar_net_delta[r] as u32) * 2);
            }
        }
        c.a.subs32_imm(X15, X15, 1);
        c.a.bcond(Cond::Ne, l_burst_top);

        // --- Final 1 full-SR fast iteration (st[3]: 1 -> 0) ---
        let mut st_final = St {
            fast_loop: true,
            sr_mode,
            wr_ffff,
            ar_delta: [0; 4],
            prod_dirty: st_burst.prod_dirty,
            prod_clrp: st_burst.prod_clrp,
            prod_sext_needed: false,
        };
        for idx in 0..count {
            let (pc, inst) = insts[idx];
            let next_pc = pc.wrapping_add(u16::from(inst.size));
            if inst.ext != ExtOp::NopExt {
                emit_ext_pre(&mut c, inst.ext, inst.opc, &mut st_final);
            }
            emit_main(&mut c, dsp, next_pc, inst, fast_dead_sr[idx], &mut st_final);
            if inst.ext != ExtOp::NopExt {
                emit_ext_post(&mut c, inst.ext, inst.opc, &st_final);
            }
        }
        c.flush_prod(&st_final);

        // Write final AR0..3 once: ar[r] += S * net_delta[r].
        c.a.ldrh(X0, CTX, off(OFF_ST) + 6); // original S
        for (r, &d) in plan.ar_net_delta.iter().enumerate() {
            if d != 0 {
                c.ld_ar(X1, r);
                if d == 1 {
                    c.a.add32(X1, X1, X0);
                } else if d == -1 {
                    c.a.sub32(X1, X1, X0);
                } else if d > 0 {
                    c.a.mov32_imm(X2, d as u32);
                    c.a.madd64(X1, X0, X2, X1);
                } else {
                    c.a.mov32_imm(X2, (-d) as u32);
                    c.a.msub64(X1, X0, X2, X1);
                }
                c.st_ar(X1, r);
            }
        }

        // Pop loop stacks (ST0, ST2, ST3) and chain directly to fallthrough `end_pc`.
        c.pop_const(0);
        c.pop_const(2);
        c.pop_const(3);
        c.set_pc(end_pc);
        if (end_pc & 0xf000) == base {
            chain(&mut c, &mut local_patches, end_pc);
        } else {
            c.a.b_abs(tramp.dispatch_pc);
        }

        c.a.bind(l_slow_body);
    }

    // --- Body ---
    let mut st = St {
        fast_loop: false,
        sr_mode,
        wr_ffff,
        ar_delta: [0; 4],
        prod_dirty: false,
        prod_clrp: ProdClrp::Unknown,
        prod_sext_needed: false,
    };
    for idx in 0..count {
        let (pc, inst) = insts[idx];
        let next_pc = pc.wrapping_add(u16::from(inst.size));
        if inst.ext != ExtOp::NopExt {
            emit_ext_pre(&mut c, inst.ext, inst.opc, &mut st);
        }
        emit_main(&mut c, dsp, next_pc, inst, dead_sr[idx], &mut st);
        if inst.ext != ExtOp::NopExt {
            emit_ext_post(&mut c, inst.ext, inst.opc, &st);
        }
        if idx + 1 < count && may_bail_ifx(inst) {
            let l_ev = c.a.new_label();
            c.a.ldrb(X0, CTX, off(OFF_IFX_EVENT));
            c.a.cbnz32(X0, l_ev);
            c.cold.push(Cold::Event { l: l_ev, completed: (idx + 1) as u32, next_pc, st });
        }
    }

    c.flush_prod(&st);
    c.a.sub64_imm(CYC, CYC, count as u32);
    if !ends_on_branch {
        c.set_pc(end_pc);
    }

    // --- Hardware loop end ---
    if ends_on_loop_end {
        let l_no_loop = c.a.new_label();
        let l_pop = c.a.new_label();
        c.a.ldrh(X0, CTX, off(OFF_ST) + 6);
        c.a.cbz32(X0, l_no_loop);
        c.a.ldrh(X1, CTX, off(OFF_ST) + 4);
        c.a.cbz32(X1, l_no_loop);
        if ends_on_branch {
            c.a.ldrh(X2, CTX, off(OFF_PC));
            c.a.sub32_imm(X2, X2, 1);
            c.a.uxth32(X2, X2);
        } else {
            c.a.mov32_imm(X2, u32::from(last_word_pc));
        }
        c.a.cmp32(X1, X2);
        c.a.bcond(Cond::Ne, l_no_loop);
        c.a.sub32_imm(X0, X0, 1);
        c.a.strh(X0, CTX, off(OFF_ST) + 6);
        c.a.cbz32(X0, l_pop);
        c.a.ldrh(X1, CTX, off(OFF_ST));
        c.a.strh(X1, CTX, off(OFF_PC));
        if !ends_on_branch && !ends_on_sr_write {
            let l_slow = c.a.new_label();
            c.a.mov32_imm(X2, u32::from(start_pc));
            c.a.cmp32(X1, X2);
            c.a.bcond(Cond::Ne, l_slow);
            if any_ifx {
                c.a.ldrb(X3, CTX, off(OFF_IFX_EVENT));
                c.a.cbnz32(X3, l_slow);
            }
            c.a.b(l_entry);
            c.a.bind(l_slow);
        }
        c.a.b_abs(tramp.dispatch_pc);
        c.a.bind(l_pop);
        c.pop_const(0);
        c.pop_const(2);
        c.pop_const(3);
        c.a.bind(l_no_loop);
    }

    if let Some(wait_dest) = backward_wait_dest {
        let l_no_wait = c.a.new_label();
        c.a.ldrh(X0, CTX, off(OFF_PC));
        c.a.mov32_imm(X1, u32::from(wait_dest));
        c.a.cmp32(X0, X1);
        c.a.bcond(Cond::Ne, l_no_wait);
        c.a.cmp64_imm(CYC, 16);
        c.a.bcond(Cond::Lt, l_no_wait);
        c.a.ldrb(X0, CTX, off(OFF_IFX_EVENT));
        c.a.cbnz32(X0, l_no_wait);
        c.a.b_abs(tramp.exit_wait_check);
        c.a.bind(l_no_wait);
    }

    // --- Direct block-to-block chaining ---
    let last_inst = insts[count - 1].1;
    let last_may_ifx = may_bail_ifx(last_inst);
    let can_chain = !ends_on_sr_write && backward_wait_dest.is_none();
    let event_guard = |c: &mut Ctx<'_>| {
        if last_may_ifx {
            c.a.ldrb(X0, CTX, off(OFF_IFX_EVENT));
            c.a.cmp32_imm(X0, 0);
            c.a.bcond_abs(Cond::Ne, tramp.dispatch_pc);
        }
    };
    if can_chain && !ends_on_branch && (end_pc & 0xf000) == base {
        event_guard(&mut c);
        chain(&mut c, &mut local_patches, end_pc);
    } else if can_chain && !ends_on_loop_end && last_inst.main == MainOp::Jcc {
        let cond = last_inst.opc & 0x0f;
        let target_pc = last_inst.imm;
        let t_local = (target_pc & 0xf000) == base;
        let f_local = (end_pc & 0xf000) == base;
        if cond == 0x0f {
            if t_local {
                event_guard(&mut c);
                chain(&mut c, &mut local_patches, target_pc);
            } else {
                c.a.b_abs(tramp.dispatch_pc);
            }
        } else if t_local || f_local {
            event_guard(&mut c);
            let l_nt = c.a.new_label();
            c.a.ldrh(X0, CTX, off(OFF_PC));
            c.a.mov32_imm(X1, u32::from(target_pc));
            c.a.cmp32(X0, X1);
            c.a.bcond(Cond::Ne, l_nt);
            if t_local {
                chain(&mut c, &mut local_patches, target_pc);
            } else {
                c.a.b_abs(tramp.dispatch_pc);
            }
            c.a.bind(l_nt);
            if f_local {
                chain(&mut c, &mut local_patches, end_pc);
            } else {
                c.a.b_abs(tramp.dispatch_pc);
            }
        } else {
            c.a.b_abs(tramp.dispatch_pc);
        }
    } else if can_chain
        && !ends_on_loop_end
        && last_inst.main == MainOp::Call
        && (last_inst.opc & 0x0f) == 0x0f
        && (last_inst.imm & 0xf000) == base
    {
        event_guard(&mut c);
        chain(&mut c, &mut local_patches, last_inst.imm);
    } else {
        c.a.b_abs(tramp.dispatch_pc);
    }

    c.emit_cold();

    let local_miss = c.miss_site;
    code_mem.align(16);
    let base_off = code_mem.used();
    let ptr = push_block(code_mem, c.a, &local_patches, out_patches)?;
    Some(Compiled { ptr, miss_site: local_miss.map(|m| base_off + m) })
}

fn push_block(
    code_mem: &mut CodeMemory,
    a: Asm,
    local_patches: &[(usize, usize)],
    out_patches: &mut Vec<PatchSite>,
) -> Option<*const u8> {
    code_mem.align(16);
    let base_off = code_mem.used();
    let bytes = a.finish(base_off);
    let ptr = code_mem.push(&bytes)?;
    for &(site, target_slot) in local_patches {
        out_patches.push(PatchSite { site_off: base_off + site, target_slot });
    }
    Some(ptr)
}
