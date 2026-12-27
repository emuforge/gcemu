//! Native `x86_64` trampolines, shared helpers, and basic-block compiler for
//! the Nintendo GameCube Macronix 16-bit DSP.
//!
//! Reference: Dolphin `Core/DSP/Jit/x64/DSPEmitter.cpp`, `DSPJitTables.cpp`,
//! `DSPJitArithmetic.cpp`, `DSPJitBranch.cpp`, `DSPJitExtOps.cpp`,
//! `DSPJitLoadStore.cpp`, `DSPJitMultiplier.cpp`, `DSPJitCCUtil.cpp`
//! (GPL-2.0-or-later, additional copyrights by Duddie & Tratax).

#![cfg(target_arch = "x86_64")]

use forge_jit_memory::CodeMemory;
use gc_dsp::lle::ops::{DecodedInst, ExtOp, MainOp};
use gc_dsp::lle::{
    CR_HALT, DSP_REG_ACH0, DSP_REG_ACL0, DSP_REG_AR0, DSP_REG_AR3, DSP_REG_AXL0, DspLle,
    SR_40_MODE_BIT, SR_ARITH_ZERO, SR_CARRY, SR_CMP_MASK, SR_INT_ENABLE, SR_LOGIC_ZERO,
    SR_MUL_MODIFY, SR_MUL_UNSIGNED, SR_OVER_S32, SR_OVERFLOW, SR_OVERFLOW_STICKY, SR_SIGN,
    SR_TOP2BITS,
};

use crate::context::{
    EXIT_COMPILE, EXIT_DONE, EXIT_FALLBACK, EXIT_SHORT_SLICE, EXIT_WAIT_CHECK, OFF_AC, OFF_AR,
    OFF_AX_H, OFF_AX_L, OFF_BLOCKS_PTR, OFF_COEF_PTR, OFF_CONTROL_REG, OFF_CR, OFF_CYCLES_LEFT,
    OFF_DRAM_PTR, OFF_EXCEPTIONS, OFF_EXIT_REASON, OFF_IX, OFF_PC, OFF_PROD, OFF_PROD_CLRP,
    OFF_PROD_DIRTY, OFF_REG_STACK_PTRS, OFF_REG_STACKS, OFF_SR, OFF_ST, OFF_WR,
};
use crate::x64::{Asm, Cc, Label, Reg};

/// Maximum DSP instructions compiled into a single basic block.
const MAX_BLOCK_INSTS: usize = 64;

/// Offsets of permanent trampolines and shared micro-helpers inside `CodeMemory`.
#[derive(Clone, Copy, Debug)]
pub struct Trampolines {
    pub enter_dispatcher: usize,
    pub dispatch_pc: usize,
    pub exit_short_slice: usize,
    pub exit_fallback: usize,
    pub exit_wait_check: usize,
    pub compile_exit_stub: usize,
    // Shared micro-helpers (custom register ABI, zero Rust call overhead).
    pub h_update_sr64: usize,
    pub h_update_sr16: usize,
    pub h_check_cond: usize,
    pub h_inc_ar_wrap: usize,
    pub h_dec_ar_wrap: usize,
    pub h_increase_ar_wrap: usize,
    pub h_decrease_ar_wrap: usize,
    pub h_push_stack: usize,
    pub h_pop_stack: usize,
}

/// Emits all permanent trampolines and shared micro-helpers at the start of `code_mem`.
pub fn emit_trampolines(code_mem: &mut CodeMemory) -> Trampolines {
    let mut a = Asm::with_capacity(2048);

    let l_dispatch = a.new_label();
    let l_exit_done = a.new_label();
    let l_exit_short = a.new_label();
    let l_exit_fallback = a.new_label();
    let l_exit_wait = a.new_label();
    let l_exit_tramp = a.new_label();
    let l_compile_stub = a.new_label();

    // --- 1. enter_dispatcher(ctx: *mut JitContext) ---
    let enter_dispatcher = a.len();
    #[cfg(not(windows))]
    {
        a.push(Reg::Rbp);
        a.push(Reg::Rbx);
        a.push(Reg::R12);
        a.push(Reg::R13);
        a.push(Reg::R14);
        a.push(Reg::R15);
        a.sub_ri64(Reg::Rsp, 8);
        a.mov_rr64(Reg::Rbp, Reg::Rdi);
    }
    #[cfg(windows)]
    {
        a.push(Reg::Rbp);
        a.push(Reg::Rbx);
        a.push(Reg::Rsi);
        a.push(Reg::Rdi);
        a.push(Reg::R12);
        a.push(Reg::R13);
        a.push(Reg::R14);
        a.push(Reg::R15);
        a.sub_ri64(Reg::Rsp, 8);
        a.mov_rr64(Reg::Rbp, Reg::Rcx);
    }
    a.mov_rm64(Reg::R12, Reg::Rbp, OFF_DRAM_PTR);
    a.mov_rm64(Reg::R13, Reg::Rbp, OFF_COEF_PTR);
    a.mov_rm64(Reg::R14, Reg::Rbp, OFF_CYCLES_LEFT);
    a.mov_rm64(Reg::R15, Reg::Rbp, OFF_PROD);
    a.mov_rm64(Reg::Rbx, Reg::Rbp, OFF_BLOCKS_PTR);

    // --- 2. dispatch_pc ---
    let dispatch_pc = a.len();
    a.bind(l_dispatch);
    a.test_rr64(Reg::R14, Reg::R14);
    a.jcc(Cc::Le, l_exit_done);
    a.test_mi16(Reg::Rbp, OFF_CONTROL_REG, CR_HALT);
    a.jcc(Cc::Ne, l_exit_done);

    // Fast exception check: if exceptions != 0, verify enabled mask (0xFE if SR_INT_ENABLE else 0x80).
    let l_no_exc = a.new_label();
    a.movzx_r32_m8(Reg::Rax, Reg::Rbp, OFF_EXCEPTIONS);
    a.test_rr32(Reg::Rax, Reg::Rax);
    a.jcc(Cc::E, l_no_exc);
    a.mov_ri32(Reg::Rcx, 0x80);
    a.mov_ri32(Reg::Rdx, 0xfe);
    a.test_mi16(Reg::Rbp, OFF_SR, SR_INT_ENABLE);
    a.cmov_rr32(Cc::Ne, Reg::Rcx, Reg::Rdx);
    a.test_rr32(Reg::Rax, Reg::Rcx);
    a.jcc(Cc::Ne, l_exit_fallback);
    a.bind(l_no_exc);

    // Map PC in 0x0000..=0x0FFF -> 0..4096, 0x8000..=0x8FFF -> 4096..8192.
    a.movzx_r32_m16(Reg::Rax, Reg::Rbp, OFF_PC);
    a.mov_rr32(Reg::Rcx, Reg::Rax);
    a.and_ri32(Reg::Rcx, 0x7000);
    a.jcc(Cc::Ne, l_exit_fallback);
    a.mov_rr32(Reg::Rdx, Reg::Rax);
    a.shr_ri32(Reg::Rdx, 3);
    a.and_ri32(Reg::Rdx, 0x1000);
    a.and_ri32(Reg::Rax, 0x0fff);
    a.or_rr32(Reg::Rax, Reg::Rdx);
    a.jmp_sib64(Reg::Rbx, Reg::Rax, 3, 0);

    // --- 3. Exit paths ---
    let compile_exit_stub = a.len();
    a.bind(l_compile_stub);
    a.mov_mi32(Reg::Rbp, OFF_EXIT_REASON, EXIT_COMPILE);
    a.jmp(l_exit_tramp);

    let exit_short_slice = a.len();
    a.bind(l_exit_short);
    a.mov_mi32(Reg::Rbp, OFF_EXIT_REASON, EXIT_SHORT_SLICE);
    a.jmp(l_exit_tramp);

    let exit_fallback = a.len();
    a.bind(l_exit_fallback);
    a.mov_mi32(Reg::Rbp, OFF_EXIT_REASON, EXIT_FALLBACK);
    a.jmp(l_exit_tramp);

    let exit_wait_check = a.len();
    a.bind(l_exit_wait);
    a.mov_mi32(Reg::Rbp, OFF_EXIT_REASON, EXIT_WAIT_CHECK);
    a.jmp(l_exit_tramp);

    a.bind(l_exit_done);
    a.mov_mi32(Reg::Rbp, OFF_EXIT_REASON, EXIT_DONE);

    a.bind(l_exit_tramp);
    a.mov_mr64(Reg::Rbp, OFF_CYCLES_LEFT, Reg::R14);
    a.mov_mr64(Reg::Rbp, OFF_PROD, Reg::R15);
    #[cfg(not(windows))]
    {
        a.add_ri64(Reg::Rsp, 8);
        a.pop(Reg::R15);
        a.pop(Reg::R14);
        a.pop(Reg::R13);
        a.pop(Reg::R12);
        a.pop(Reg::Rbx);
        a.pop(Reg::Rbp);
    }
    #[cfg(windows)]
    {
        a.add_ri64(Reg::Rsp, 8);
        a.pop(Reg::R15);
        a.pop(Reg::R14);
        a.pop(Reg::R13);
        a.pop(Reg::R12);
        a.pop(Reg::Rdi);
        a.pop(Reg::Rsi);
        a.pop(Reg::Rbx);
        a.pop(Reg::Rbp);
    }
    a.ret();

    // --- 4. h_update_sr64 ---
    // Input: RAX = value (40-bit sign-extended i64), EDX = initial bits (CARRY | OVERFLOW | OVERFLOW_STICKY).
    // Clobbers: RCX, RDX, RSI. Preserves: RAX, R8..R11.
    let h_update_sr64 = a.len();
    a.movzx_r32_m16(Reg::Rcx, Reg::Rbp, OFF_SR);
    a.and_ri32(Reg::Rcx, !(i32::from(SR_CMP_MASK)));
    a.or_rr32(Reg::Rcx, Reg::Rdx);
    // ARITH_ZERO (0x0004)
    a.mov_rr32(Reg::Rdx, Reg::Rcx);
    a.or_ri32(Reg::Rdx, i32::from(SR_ARITH_ZERO));
    a.test_rr64(Reg::Rax, Reg::Rax);
    a.cmov_rr32(Cc::E, Reg::Rcx, Reg::Rdx);
    // SIGN (0x0008)
    a.mov_rr32(Reg::Rdx, Reg::Rcx);
    a.or_ri32(Reg::Rdx, i32::from(SR_SIGN));
    a.test_rr64(Reg::Rax, Reg::Rax);
    a.cmov_rr32(Cc::S, Reg::Rcx, Reg::Rdx);
    // OVER_S32 (0x0010): value != (value as i32 as i64)
    a.movsx_r64_r32(Reg::Rsi, Reg::Rax);
    a.mov_rr32(Reg::Rdx, Reg::Rcx);
    a.or_ri32(Reg::Rdx, i32::from(SR_OVER_S32));
    a.cmp_rr64(Reg::Rax, Reg::Rsi);
    a.cmov_rr32(Cc::Ne, Reg::Rcx, Reg::Rdx);
    // TOP2BITS (0x0020): (value & 0xC000_0000) == 0 || == 0xC000_0000
    a.mov_rr32(Reg::Rsi, Reg::Rax);
    a.and_ri32(Reg::Rsi, 0xC000_0000u32 as i32);
    a.mov_rr32(Reg::Rdx, Reg::Rcx);
    a.or_ri32(Reg::Rdx, i32::from(SR_TOP2BITS));
    a.test_rr32(Reg::Rsi, Reg::Rsi);
    a.cmov_rr32(Cc::E, Reg::Rcx, Reg::Rdx);
    a.cmp_ri32(Reg::Rsi, 0xC000_0000u32 as i32);
    a.cmov_rr32(Cc::E, Reg::Rcx, Reg::Rdx);
    a.mov_mr16(Reg::Rbp, OFF_SR, Reg::Rcx);
    a.ret();

    // --- 5. h_update_sr16 ---
    // Input: EAX = value (i16 sign-extended to i32), EDX = over_s32 (0 or SR_OVER_S32).
    // Clobbers: RCX, RDX, RSI. Preserves: RAX, R8..R11.
    let h_update_sr16 = a.len();
    a.movzx_r32_m16(Reg::Rcx, Reg::Rbp, OFF_SR);
    a.and_ri32(Reg::Rcx, !(i32::from(SR_CMP_MASK)));
    a.or_rr32(Reg::Rcx, Reg::Rdx);
    a.movsx_r32_r16(Reg::Rsi, Reg::Rax);
    // ARITH_ZERO
    a.mov_rr32(Reg::Rdx, Reg::Rcx);
    a.or_ri32(Reg::Rdx, i32::from(SR_ARITH_ZERO));
    a.test_rr32(Reg::Rsi, Reg::Rsi);
    a.cmov_rr32(Cc::E, Reg::Rcx, Reg::Rdx);
    // SIGN
    a.mov_rr32(Reg::Rdx, Reg::Rcx);
    a.or_ri32(Reg::Rdx, i32::from(SR_SIGN));
    a.test_rr32(Reg::Rsi, Reg::Rsi);
    a.cmov_rr32(Cc::S, Reg::Rcx, Reg::Rdx);
    // TOP2BITS: ((value as u16) >> 14) == 0 || == 3
    a.movzx_r32_r16(Reg::Rsi, Reg::Rax);
    a.shr_ri32(Reg::Rsi, 14);
    a.mov_rr32(Reg::Rdx, Reg::Rcx);
    a.or_ri32(Reg::Rdx, i32::from(SR_TOP2BITS));
    a.test_rr32(Reg::Rsi, Reg::Rsi);
    a.cmov_rr32(Cc::E, Reg::Rcx, Reg::Rdx);
    a.cmp_ri32(Reg::Rsi, 3);
    a.cmov_rr32(Cc::E, Reg::Rcx, Reg::Rdx);
    a.mov_mr16(Reg::Rbp, OFF_SR, Reg::Rcx);
    a.ret();

    // --- 6. h_check_cond ---
    // Input: ECX = cond & 0x0F.
    // Output: EAX = 0 or 1, ZF set by `test eax, eax` before `ret`.
    // Clobbers: RAX, RCX, RDX, RSI, RDI, R8.
    let h_check_cond = a.len();
    a.movzx_r32_m16(Reg::Rdx, Reg::Rbp, OFF_SR);
    // Check each condition 0x0..=0xF directly.
    let c_lbls: [Label; 16] = std::array::from_fn(|_| a.new_label());
    let l_cond_ret = a.new_label();
    for (idx, &lbl) in c_lbls.iter().enumerate() {
        if idx < 15 {
            a.cmp_ri32(Reg::Rcx, idx as i32);
            a.jcc(Cc::E, lbl);
        }
    }
    // 0xF: always true
    a.bind(c_lbls[15]);
    a.mov_ri32(Reg::Rax, 1);
    a.jmp(l_cond_ret);
    // Helper: compute `less = ((sr >> 1) ^ (sr >> 3)) & 1` into R8
    // 0x0: !less (GE), 0x1: less (L)
    a.bind(c_lbls[0]);
    a.mov_rr32(Reg::Rax, Reg::Rdx);
    a.shr_ri32(Reg::Rax, 1);
    a.mov_rr32(Reg::Rsi, Reg::Rdx);
    a.shr_ri32(Reg::Rsi, 3);
    a.xor_rr32(Reg::Rax, Reg::Rsi);
    a.and_ri32(Reg::Rax, 1);
    a.xor_ri32(Reg::Rax, 1);
    a.jmp(l_cond_ret);

    a.bind(c_lbls[1]);
    a.mov_rr32(Reg::Rax, Reg::Rdx);
    a.shr_ri32(Reg::Rax, 1);
    a.mov_rr32(Reg::Rsi, Reg::Rdx);
    a.shr_ri32(Reg::Rsi, 3);
    a.xor_rr32(Reg::Rax, Reg::Rsi);
    a.and_ri32(Reg::Rax, 1);
    a.jmp(l_cond_ret);

    // 0x2: !less && !zero (G)
    a.bind(c_lbls[2]);
    a.mov_rr32(Reg::Rax, Reg::Rdx);
    a.shr_ri32(Reg::Rax, 1);
    a.mov_rr32(Reg::Rsi, Reg::Rdx);
    a.shr_ri32(Reg::Rsi, 3);
    a.xor_rr32(Reg::Rax, Reg::Rsi);
    a.mov_rr32(Reg::Rdi, Reg::Rdx);
    a.shr_ri32(Reg::Rdi, 2);
    a.or_rr32(Reg::Rax, Reg::Rdi);
    a.and_ri32(Reg::Rax, 1);
    a.xor_ri32(Reg::Rax, 1);
    a.jmp(l_cond_ret);

    // 0x3: less || zero (LE)
    a.bind(c_lbls[3]);
    a.mov_rr32(Reg::Rax, Reg::Rdx);
    a.shr_ri32(Reg::Rax, 1);
    a.mov_rr32(Reg::Rsi, Reg::Rdx);
    a.shr_ri32(Reg::Rsi, 3);
    a.xor_rr32(Reg::Rax, Reg::Rsi);
    a.mov_rr32(Reg::Rdi, Reg::Rdx);
    a.shr_ri32(Reg::Rdi, 2);
    a.or_rr32(Reg::Rax, Reg::Rdi);
    a.and_ri32(Reg::Rax, 1);
    a.jmp(l_cond_ret);

    // 0x4: !zero (NZ)
    a.bind(c_lbls[4]);
    a.mov_rr32(Reg::Rax, Reg::Rdx);
    a.shr_ri32(Reg::Rax, 2);
    a.and_ri32(Reg::Rax, 1);
    a.xor_ri32(Reg::Rax, 1);
    a.jmp(l_cond_ret);

    // 0x5: zero (Z)
    a.bind(c_lbls[5]);
    a.mov_rr32(Reg::Rax, Reg::Rdx);
    a.shr_ri32(Reg::Rax, 2);
    a.and_ri32(Reg::Rax, 1);
    a.jmp(l_cond_ret);

    // 0x6: !carry (NC)
    a.bind(c_lbls[6]);
    a.mov_rr32(Reg::Rax, Reg::Rdx);
    a.and_ri32(Reg::Rax, 1);
    a.xor_ri32(Reg::Rax, 1);
    a.jmp(l_cond_ret);

    // 0x7: carry (C)
    a.bind(c_lbls[7]);
    a.mov_rr32(Reg::Rax, Reg::Rdx);
    a.and_ri32(Reg::Rax, 1);
    a.jmp(l_cond_ret);

    // 0x8: !over_s32
    a.bind(c_lbls[8]);
    a.mov_rr32(Reg::Rax, Reg::Rdx);
    a.shr_ri32(Reg::Rax, 4);
    a.and_ri32(Reg::Rax, 1);
    a.xor_ri32(Reg::Rax, 1);
    a.jmp(l_cond_ret);

    // 0x9: over_s32
    a.bind(c_lbls[9]);
    a.mov_rr32(Reg::Rax, Reg::Rdx);
    a.shr_ri32(Reg::Rax, 4);
    a.and_ri32(Reg::Rax, 1);
    a.jmp(l_cond_ret);

    // 0xA: !cond_b = (over_s32 || top2) && !zero
    a.bind(c_lbls[10]);
    a.mov_rr32(Reg::Rax, Reg::Rdx);
    a.shr_ri32(Reg::Rax, 4);
    a.mov_rr32(Reg::Rsi, Reg::Rdx);
    a.shr_ri32(Reg::Rsi, 5);
    a.or_rr32(Reg::Rax, Reg::Rsi);
    a.mov_rr32(Reg::Rdi, Reg::Rdx);
    a.shr_ri32(Reg::Rdi, 2);
    a.not_r32(Reg::Rdi);
    a.and_rr32(Reg::Rax, Reg::Rdi);
    a.and_ri32(Reg::Rax, 1);
    a.jmp(l_cond_ret);

    // 0xB: cond_b = !(over_s32 || top2) || zero
    a.bind(c_lbls[11]);
    a.mov_rr32(Reg::Rax, Reg::Rdx);
    a.shr_ri32(Reg::Rax, 4);
    a.mov_rr32(Reg::Rsi, Reg::Rdx);
    a.shr_ri32(Reg::Rsi, 5);
    a.or_rr32(Reg::Rax, Reg::Rsi);
    a.mov_rr32(Reg::Rdi, Reg::Rdx);
    a.shr_ri32(Reg::Rdi, 2);
    a.not_r32(Reg::Rdi);
    a.and_rr32(Reg::Rax, Reg::Rdi);
    a.and_ri32(Reg::Rax, 1);
    a.xor_ri32(Reg::Rax, 1);
    a.jmp(l_cond_ret);

    // 0xC: !logic_zero
    a.bind(c_lbls[12]);
    a.mov_rr32(Reg::Rax, Reg::Rdx);
    a.shr_ri32(Reg::Rax, 6);
    a.and_ri32(Reg::Rax, 1);
    a.xor_ri32(Reg::Rax, 1);
    a.jmp(l_cond_ret);

    // 0xD: logic_zero
    a.bind(c_lbls[13]);
    a.mov_rr32(Reg::Rax, Reg::Rdx);
    a.shr_ri32(Reg::Rax, 6);
    a.and_ri32(Reg::Rax, 1);
    a.jmp(l_cond_ret);

    // 0xE: overflow
    a.bind(c_lbls[14]);
    a.mov_rr32(Reg::Rax, Reg::Rdx);
    a.shr_ri32(Reg::Rax, 1);
    a.and_ri32(Reg::Rax, 1);

    a.bind(l_cond_ret);
    a.test_rr32(Reg::Rax, Reg::Rax);
    a.ret();

    // --- 7. h_inc_ar_wrap ---
    // Input: EAX = ar (u16), EDX = wr (u16, != 0xFFFF). Output: EAX = wrapped u16.
    // Clobbers: RCX, RSI.
    let h_inc_ar_wrap = a.len();
    a.mov_rr32(Reg::Rcx, Reg::Rax);
    a.add_ri32(Reg::Rcx, 1); // nar = ar + 1
    a.xor_rr32(Reg::Rax, Reg::Rcx); // nar ^ ar
    a.mov_rr32(Reg::Rsi, Reg::Rdx);
    a.or_ri32(Reg::Rsi, 1);
    a.shl_ri32(Reg::Rsi, 1); // (wr | 1) << 1
    let l_inc_done = a.new_label();
    a.cmp_rr32(Reg::Rax, Reg::Rsi);
    a.jcc(Cc::Be, l_inc_done);
    a.sub_rr32(Reg::Rcx, Reg::Rdx);
    a.sub_ri32(Reg::Rcx, 1);
    a.bind(l_inc_done);
    a.movzx_r32_r16(Reg::Rax, Reg::Rcx);
    a.ret();

    // --- 8. h_dec_ar_wrap ---
    // Input: EAX = ar (u16), EDX = wr (u16, != 0xFFFF). Output: EAX = wrapped u16.
    // Clobbers: RCX, RSI.
    let h_dec_ar_wrap = a.len();
    a.mov_rr32(Reg::Rcx, Reg::Rax);
    a.add_rr32(Reg::Rcx, Reg::Rdx); // nar = ar + wr
    a.xor_rr32(Reg::Rax, Reg::Rcx); // nar ^ ar
    a.mov_rr32(Reg::Rsi, Reg::Rdx);
    a.or_ri32(Reg::Rsi, 1);
    a.shl_ri32(Reg::Rsi, 1);
    a.and_rr32(Reg::Rax, Reg::Rsi);
    let l_dec_done = a.new_label();
    a.cmp_rr32(Reg::Rax, Reg::Rdx);
    a.jcc(Cc::Be, l_dec_done);
    a.sub_rr32(Reg::Rcx, Reg::Rdx);
    a.sub_ri32(Reg::Rcx, 1);
    a.bind(l_dec_done);
    a.movzx_r32_r16(Reg::Rax, Reg::Rcx);
    a.ret();

    // --- 9. h_increase_ar_wrap ---
    // Input: EAX = ar (u16), ECX = ix (i16 sign-ext to i32), EDX = wr (u16).
    // Output: EAX = wrapped u16. Clobbers: RCX, RSI, RDI, R8.
    let h_increase_ar_wrap = a.len();
    a.mov_rr32(Reg::R8, Reg::Rax);
    a.add_rr32(Reg::R8, Reg::Rcx); // nar = ar + ix
    a.mov_rr32(Reg::Rsi, Reg::R8);
    a.xor_rr32(Reg::Rsi, Reg::Rax);
    a.xor_rr32(Reg::Rsi, Reg::Rcx); // nar ^ ar ^ ix
    a.mov_rr32(Reg::Rdi, Reg::Rdx);
    a.or_ri32(Reg::Rdi, 1);
    a.shl_ri32(Reg::Rdi, 1); // mx = (wr | 1) << 1
    a.and_rr32(Reg::Rsi, Reg::Rdi); // dar = (nar ^ ar ^ ix) & mx
    let l_inc_neg = a.new_label();
    let l_inc_wr_done = a.new_label();
    a.test_rr32(Reg::Rcx, Reg::Rcx);
    a.jcc(Cc::S, l_inc_neg);
    // ix >= 0: if dar > wr { nar -= wr + 1 }
    a.cmp_rr32(Reg::Rsi, Reg::Rdx);
    a.jcc(Cc::Be, l_inc_wr_done);
    a.sub_rr32(Reg::R8, Reg::Rdx);
    a.sub_ri32(Reg::R8, 1);
    a.jmp(l_inc_wr_done);
    // ix < 0: if (((nar + wr + 1) ^ nar) & dar) <= wr { nar += wr + 1 }
    a.bind(l_inc_neg);
    a.mov_rr32(Reg::Rdi, Reg::R8);
    a.add_rr32(Reg::Rdi, Reg::Rdx);
    a.add_ri32(Reg::Rdi, 1);
    a.mov_rr32(Reg::Rax, Reg::Rdi);
    a.xor_rr32(Reg::Rax, Reg::R8);
    a.and_rr32(Reg::Rax, Reg::Rsi);
    a.cmp_rr32(Reg::Rax, Reg::Rdx);
    a.jcc(Cc::A, l_inc_wr_done);
    a.mov_rr32(Reg::R8, Reg::Rdi);
    a.bind(l_inc_wr_done);
    a.movzx_r32_r16(Reg::Rax, Reg::R8);
    a.ret();

    // --- 10. h_decrease_ar_wrap ---
    // Input: EAX = ar (u16), ECX = ix (i16 sign-ext to i32), EDX = wr (u16).
    // Output: EAX = wrapped u16. Clobbers: RCX, RSI, RDI, R8.
    let h_decrease_ar_wrap = a.len();
    a.mov_rr32(Reg::R8, Reg::Rax);
    a.sub_rr32(Reg::R8, Reg::Rcx); // nar = ar - ix
    a.mov_rr32(Reg::Rsi, Reg::Rcx);
    a.not_r32(Reg::Rsi);
    a.xor_rr32(Reg::Rsi, Reg::R8);
    a.xor_rr32(Reg::Rsi, Reg::Rax); // nar ^ ar ^ !ix
    a.mov_rr32(Reg::Rdi, Reg::Rdx);
    a.or_ri32(Reg::Rdi, 1);
    a.shl_ri32(Reg::Rdi, 1);
    a.and_rr32(Reg::Rsi, Reg::Rdi); // dar
    let l_dec_else = a.new_label();
    let l_dec_wr_done = a.new_label();
    a.cmp_ri32(Reg::Rcx, 0xffff_8000u32 as i32);
    a.jcc(Cc::Be, l_dec_else);
    // (ix as u32) > 0xffff_8000: if dar > wr { nar -= wr + 1 }
    a.cmp_rr32(Reg::Rsi, Reg::Rdx);
    a.jcc(Cc::Be, l_dec_wr_done);
    a.sub_rr32(Reg::R8, Reg::Rdx);
    a.sub_ri32(Reg::R8, 1);
    a.jmp(l_dec_wr_done);
    a.bind(l_dec_else);
    a.mov_rr32(Reg::Rdi, Reg::R8);
    a.add_rr32(Reg::Rdi, Reg::Rdx);
    a.add_ri32(Reg::Rdi, 1);
    a.mov_rr32(Reg::Rax, Reg::Rdi);
    a.xor_rr32(Reg::Rax, Reg::R8);
    a.and_rr32(Reg::Rax, Reg::Rsi);
    a.cmp_rr32(Reg::Rax, Reg::Rdx);
    a.jcc(Cc::A, l_dec_wr_done);
    a.mov_rr32(Reg::R8, Reg::Rdi);
    a.bind(l_dec_wr_done);
    a.movzx_r32_r16(Reg::Rax, Reg::R8);
    a.ret();

    // --- 11. h_push_stack ---
    // Input: ECX = stack idx (0..=3), EDX = val (u16).
    // Clobbers: RAX, RSI, RDI. Preserves: RCX, RDX, R8..R11.
    let h_push_stack = a.len();
    a.movzx_r32_sib8(Reg::Rax, Reg::Rbp, Reg::Rcx, 0, OFF_REG_STACK_PTRS);
    a.add_ri32(Reg::Rax, 1);
    a.and_ri32(Reg::Rax, 0x1f);
    a.mov_sib8_r8(Reg::Rbp, Reg::Rcx, 0, OFF_REG_STACK_PTRS, Reg::Rax);
    a.movzx_r32_sib16(Reg::Rsi, Reg::Rbp, Reg::Rcx, 1, OFF_ST); // old st[idx]
    a.mov_rr32(Reg::Rdi, Reg::Rcx);
    a.shl_ri32(Reg::Rdi, 5); // idx * 32
    a.or_rr32(Reg::Rdi, Reg::Rax); // idx * 32 + ptr
    a.mov_sib16_r16(Reg::Rbp, Reg::Rdi, 1, OFF_REG_STACKS, Reg::Rsi);
    a.mov_sib16_r16(Reg::Rbp, Reg::Rcx, 1, OFF_ST, Reg::Rdx);
    a.ret();

    // --- 12. h_pop_stack ---
    // Input: ECX = stack idx (0..=3). Output: EAX = popped u16.
    // Clobbers: RSI, RDI, RDX. Preserves: RCX, R8..R11.
    let h_pop_stack = a.len();
    a.movzx_r32_sib16(Reg::Rax, Reg::Rbp, Reg::Rcx, 1, OFF_ST); // val = st[idx]
    a.movzx_r32_sib8(Reg::Rsi, Reg::Rbp, Reg::Rcx, 0, OFF_REG_STACK_PTRS); // ptr
    a.mov_rr32(Reg::Rdi, Reg::Rcx);
    a.shl_ri32(Reg::Rdi, 5);
    a.or_rr32(Reg::Rdi, Reg::Rsi);
    a.movzx_r32_sib16(Reg::Rdx, Reg::Rbp, Reg::Rdi, 1, OFF_REG_STACKS);
    a.mov_sib16_r16(Reg::Rbp, Reg::Rcx, 1, OFF_ST, Reg::Rdx);
    a.sub_ri32(Reg::Rsi, 1);
    a.and_ri32(Reg::Rsi, 0x1f);
    a.mov_sib8_r8(Reg::Rbp, Reg::Rcx, 0, OFF_REG_STACK_PTRS, Reg::Rsi);
    a.ret();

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
        compile_exit_stub: base_off + compile_exit_stub,
        h_update_sr64: base_off + h_update_sr64,
        h_update_sr16: base_off + h_update_sr16,
        h_check_cond: base_off + h_check_cond,
        h_inc_ar_wrap: base_off + h_inc_ar_wrap,
        h_dec_ar_wrap: base_off + h_dec_ar_wrap,
        h_increase_ar_wrap: base_off + h_increase_ar_wrap,
        h_decrease_ar_wrap: base_off + h_decrease_ar_wrap,
        h_push_stack: base_off + h_push_stack,
        h_pop_stack: base_off + h_pop_stack,
    }
}

/// Returns true if `reg` (`0..=31`) is supported natively by `h_read_reg_core` / `h_write_reg_core`.
#[inline]
const fn is_core_reg(reg: usize) -> bool {
    matches!(reg, 0x00..=0x0b | 0x10..=0x12 | 0x18..=0x1f)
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

/// Returns true if this instruction can be compiled natively by [`compile_block`].
#[inline]
const fn is_native_supported(inst: DecodedInst) -> bool {
    let opc = inst.opc;
    match inst.main {
        MainOp::Halt
        | MainOp::Rti
        | MainOp::Si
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
/// `LOOP`/`LOOPI`/`BLOOP`/`BLOOPI` end addresses (`loop_end_flags[offset] = true`).
pub fn analyze_loop_ends(dsp: &DspLle, base: u16, out: &mut [bool; 4096]) {
    out.fill(false);
    for off in 0..4096u16 {
        let pc = base | off;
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

#[derive(Clone, Copy, PartialEq, Eq)]
enum ProdClrp {
    Unknown,
    Zero,
    One,
}

/// Compile-time tracking state across a single basic block or fast loop body.
#[derive(Clone, Copy)]
struct EmitState {
    /// True inside a verified fast `BLOOP` iteration (`wr == [0xffff; 4]`,
    /// `(sr & 0xE000) == SR_40_MODE_BIT`, `AR0..2` verified in DRAM, `AR3` verified in COEF).
    fast_loop: bool,
    /// True if `R15` (`prod`) was modified by a non-`CLRP` instruction since the last flush.
    prod_dirty: bool,
    /// Compile-time tracked state of `ctx.prod_clrp`.
    prod_clrp: ProdClrp,
    /// True if `R15` needs 40-bit sign extension (`shl 24; sar 24`) before being read or flushed.
    prod_sext_needed: bool,
    /// Coalesced per-`AR` offset within the current fast-loop iteration (flushed once at iter end).
    ar_delta: [i32; 4],
    /// True inside a verified burst loop when `AC0=RSI`, `AC1=RDI`, and `AX0|AX1=RBX` are register-pinned.
    reg_cached: bool,
}

impl EmitState {
    const fn new(fast_loop: bool) -> Self {
        Self {
            fast_loop,
            prod_dirty: false,
            prod_clrp: ProdClrp::Unknown,
            prod_sext_needed: false,
            ar_delta: [0; 4],
            reg_cached: false,
        }
    }
}

/// Ensures `R15` is 40-bit sign-extended before reading or flushing `prod`.
fn emit_ensure_prod_sext(a: &mut Asm, st: &mut EmitState) {
    if st.prod_sext_needed {
        a.shl_ri64(Reg::R15, 24);
        a.sar_ri64(Reg::R15, 24);
        st.prod_sext_needed = false;
    }
}

/// Flushes deferred `prod_dirty` / `prod_clrp` flags (and 40-bit sign extension) to `JitContext`.
fn emit_flush_prod(a: &mut Asm, st: EmitState) {
    if st.prod_sext_needed {
        a.shl_ri64(Reg::R15, 24);
        a.sar_ri64(Reg::R15, 24);
    }
    match st.prod_clrp {
        ProdClrp::One => {
            a.mov_mi8(Reg::Rbp, OFF_PROD_DIRTY, 0);
            a.mov_mi8(Reg::Rbp, OFF_PROD_CLRP, 1);
        }
        ProdClrp::Zero => {
            if st.prod_dirty {
                a.mov_mi8(Reg::Rbp, OFF_PROD_DIRTY, 1);
            }
            a.mov_mi8(Reg::Rbp, OFF_PROD_CLRP, 0);
        }
        ProdClrp::Unknown => {
            if st.prod_dirty {
                a.mov_mi8(Reg::Rbp, OFF_PROD_DIRTY, 1);
            }
        }
    }
}

/// Static memory-access plan for a straight-line self-looping `BLOOP`/`BLOOPI` body.
struct FastLoopPlan {
    /// For each `AR[r]`: `Some(max_offset)` if `AR[r]` is accessed for DMEM with `0 <= offset <= max_offset`.
    ar_max_access: [Option<u16>; 4],
    /// Net delta applied to each `AR[r]` across one full iteration.
    ar_net_delta: [i32; 4],
    /// True if all accessed `AR`s have `net_delta >= 0` (eligible for multi-iteration burst check).
    burst_ok: bool,
    /// True if every op in the loop supports pinned `AC0=RSI`, `AC1=RDI`, `AX0|AX1=RBX`.
    reg_cache_ok: bool,
}

/// Analyzes whether a straight-line hardware loop body (`!ends_on_branch && ends_on_loop_end`)
/// can use the verified fast self-loop kernel (zero per-op bounds/IFX/WR/SR-mode checks).
fn analyze_fast_loop(insts: &[(u16, DecodedInst)], count: usize) -> Option<FastLoopPlan> {
    if count == 0 {
        return None;
    }
    let mut cur_delta = [0i32; 4];
    let mut min_access = [i32::MAX; 4];
    let mut max_access = [i32::MIN; 4];
    let mut accessed = [false; 4];
    let mut written = [false; 4];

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
        // Reject any MainOp that writes WR/AR/SR-mode or accesses DMEM directly or uses IX.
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
            | MainOp::Srs => return None,
            MainOp::Lri => {
                let dreg = usize::from(inst.opc & 0x1f);
                if dreg < 4 || (8..12).contains(&dreg) {
                    return None;
                }
            }
            MainOp::Mrr => {
                let sreg = usize::from(inst.opc & 0x1f);
                let dreg = usize::from((inst.opc >> 5) & 0x1f);
                if sreg < 4 || dreg < 4 || (8..12).contains(&dreg) {
                    return None;
                }
            }
            MainOp::Iar => cur_delta[usize::from(inst.opc & 0x3)] += 1,
            MainOp::Dar => cur_delta[usize::from(inst.opc & 0x3)] -= 1,
            _ => {}
        }

        // Check ExtOp: only fixed `±1` / register ops (no `±IX`).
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
                    return None; // rare same-area Ld($AR3, $AR3) quirk -> use general path
                }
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

    // AR3 is assumed COEF (read-only); if written, fall back to general loop.
    if written[3] {
        return None;
    }
    let mut ar_max_access = [None; 4];
    let mut burst_ok = true;
    for r in 0..4usize {
        if accessed[r] {
            let limit = if r == 3 { 0x0800 } else { 0x1000 };
            if min_access[r] < 0 || max_access[r] < 0 || max_access[r] >= limit {
                return None;
            }
            ar_max_access[r] = Some(max_access[r] as u16);
            if cur_delta[r] < 0 {
                burst_ok = false;
            }
        }
    }
    let reg_cache_ok = burst_ok
        && insts[..count].iter().all(|&(_, inst)| {
            matches!(
                inst.main,
                MainOp::Nop
                    | MainOp::Nx
                    | MainOp::Iar
                    | MainOp::Dar
                    | MainOp::Add
                    | MainOp::Addr
                    | MainOp::Addax
                    | MainOp::Addaxl
                    | MainOp::Addp
                    | MainOp::Addi
                    | MainOp::Addis
                    | MainOp::Inc
                    | MainOp::Incm
                    | MainOp::Sub
                    | MainOp::Subr
                    | MainOp::Subax
                    | MainOp::Subp
                    | MainOp::Dec
                    | MainOp::Decm
                    | MainOp::Neg
                    | MainOp::Mov
                    | MainOp::Movr
                    | MainOp::Movax
                    | MainOp::Movp
                    | MainOp::Movnp
                    | MainOp::Movpz
                    | MainOp::Clr
                    | MainOp::Clrl
                    | MainOp::Abs
                    | MainOp::Lsl
                    | MainOp::Asl
                    | MainOp::Lsr
                    | MainOp::Asr
                    | MainOp::Lsl16
                    | MainOp::Lsr16
                    | MainOp::Asr16
                    | MainOp::Clrp
                    | MainOp::Madd
                    | MainOp::Msub
                    | MainOp::Maddc
                    | MainOp::Msubc
                    | MainOp::Maddx
                    | MainOp::Msubx
                    | MainOp::Mul
                    | MainOp::Mulaxh
                    | MainOp::Mulc
                    | MainOp::Mulx
                    | MainOp::Mulmvz
                    | MainOp::Mulac
                    | MainOp::Mulmv
                    | MainOp::Mulcmvz
                    | MainOp::Mulcac
                    | MainOp::Mulcmv
                    | MainOp::Mulxmvz
                    | MainOp::Mulxac
                    | MainOp::Mulxmv
            )
        });
    Some(FastLoopPlan { ar_max_access, ar_net_delta: cur_delta, burst_ok, reg_cache_ok })
}

/// Deferred cold IFX bailout stub queued at the end of a compiled basic block.
struct BailStub {
    label: Label,
    prior_insts: u32,
    bail_pc: u16,
    prod_state: EmitState,
}

/// Compiles a single native `x86_64` basic block starting at `start_pc` into `code_mem`.
/// Returns `Some(entry_ptr)` on success, or `None` if `code_mem` is full (caller resets cache).
#[allow(clippy::too_many_lines)]
pub fn compile_block(
    dsp: &DspLle,
    start_pc: u16,
    loop_ends: &[bool; 4096],
    tramp: &Trampolines,
    code_mem: &mut CodeMemory,
) -> Option<*const u8> {
    let base = start_pc & 0xf000;
    let first_inst = dsp.decoded_inst(start_pc);

    // If the entry PC is a statically-tagged pure wait-loop entry, emit a tiny
    // stub that lets Rust verify/fast-forward it via `DspLle::try_verify_idle_at_pc`
    // (or falls back cleanly when already inside a verified loop).
    if first_inst.is_pure_wait_entry() {
        let mut a = Asm::with_capacity(32);
        a.mov_mi16(Reg::Rbp, OFF_PC, start_pc);
        a.jmp_buf_offset(tramp.exit_wait_check);
        return push_block(code_mem, a);
    }

    // If the very first instruction is not natively supported (HALT, RTI, ST/SR/PROD reg op, etc.),
    // emit a tiny stub jumping straight to `exit_fallback`.
    if !is_native_supported(first_inst) {
        let mut a = Asm::with_capacity(32);
        a.mov_mi16(Reg::Rbp, OFF_PC, start_pc);
        a.jmp_buf_offset(tramp.exit_fallback);
        return push_block(code_mem, a);
    }

    // Collect basic block instructions (`1..=MAX_BLOCK_INSTS`).
    let mut insts: [(u16, DecodedInst); MAX_BLOCK_INSTS] = [(0, DecodedInst::NOP); MAX_BLOCK_INSTS];
    let mut count = 0usize;
    let mut cur_pc = start_pc;
    let mut ends_on_branch = false;
    let mut ends_on_loop_end = false;

    while count < MAX_BLOCK_INSTS && (cur_pc & 0xf000) == base {
        let inst = dsp.decoded_inst(cur_pc);
        if count > 0 && (inst.is_pure_wait_entry() || !is_native_supported(inst)) {
            break;
        }
        // `Ifcc` stays its own 1-instruction block for 100% exact skip/loop-end handling.
        if count > 0 && inst.main == MainOp::Ifcc {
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
        if hit_loop_end {
            ends_on_loop_end = true;
            break;
        }
    }

    let end_pc = cur_pc; // fallthrough PC after the block
    let last_word_pc = end_pc.wrapping_sub(1);

    // Sound backward liveness for `SR_CMP_MASK` within the general block:
    // mark `dead_sr[i]` if a later instruction unconditionally overwrites `SR_CMP_MASK`
    // without any intervening instruction that could read `SR_CMP_MASK` or bail on IFX.
    // Ops that can set `SR_OVERFLOW_STICKY` (`Add*`/`Sub*`/`Neg`) still update sticky overflow!
    let mut dead_sr = [false; MAX_BLOCK_INSTS];
    let mut sr_dead = false;
    for i in (0..count).rev() {
        let inst = insts[i].1;
        if is_branch_op(inst.main) {
            sr_dead = false;
        }
        dead_sr[i] = sr_dead && overwrites_sr_cmp_unconditionally(inst.main);
        if may_bail_ifx(inst) {
            sr_dead = false;
        } else if overwrites_sr_cmp_unconditionally(inst.main) {
            sr_dead = true;
        }
    }

    let fast_plan =
        if ends_on_loop_end && !ends_on_branch { analyze_fast_loop(&insts, count) } else { None };

    let mut a = Asm::with_capacity(count * 72 + 256);
    let mut bail_stubs: Vec<BailStub> = Vec::new();
    let l_general_top = a.new_label();

    // --- Dynamic `ST2` mid-block guard (ONLY if `count > 1`) ---
    if count > 1 {
        let l_st2_ok = a.new_label();
        a.cmp_mi16(Reg::Rbp, OFF_ST + 6, 0); // st[3] == 0?
        a.jcc(Cc::E, l_st2_ok);
        a.movzx_r32_m16(Reg::Rax, Reg::Rbp, OFF_ST + 4); // st[2]
        a.sub_ri32(Reg::Rax, i32::from(start_pc));
        a.movzx_r32_r16(Reg::Rax, Reg::Rax);
        let span = last_word_pc.wrapping_sub(start_pc);
        a.cmp_ri32(Reg::Rax, i32::from(span));
        a.jcc(Cc::Ae, l_st2_ok);
        a.mov_mi16(Reg::Rbp, OFF_PC, start_pc);
        a.jmp_buf_offset(tramp.exit_fallback);
        a.bind(l_st2_ok);
    }

    // --- Exact cycle-count guard (`cycles_left >= count`) ---
    a.cmp_ri64(Reg::R14, count as i32);
    a.jcc_buf_offset(Cc::L, tramp.exit_short_slice);

    // ========================================================================
    // Optional Verified Fast Self-Loop Kernel (`BLOOP`/`BLOOPI`)
    // ========================================================================
    if let Some(plan) = fast_plan {
        let l_fast_top = a.new_label();
        let l_fast_pop = a.new_label();
        let l_fast_to_general = a.new_label();

        // Pre-loop invariant checks (run ONCE on block entry, never inside the loop!):
        // 1. Active hardware self-loop: st[3] != 0, st[0] == start_pc, st[2] == last_word_pc.
        a.cmp_mi16(Reg::Rbp, OFF_ST + 6, 0);
        a.jcc(Cc::E, l_general_top);
        a.cmp_mi16(Reg::Rbp, OFF_ST, start_pc);
        a.jcc(Cc::Ne, l_general_top);
        a.cmp_mi16(Reg::Rbp, OFF_ST + 4, last_word_pc);
        a.jcc(Cc::Ne, l_general_top);
        // 2. All WR0..3 == 0xFFFF (one 64-bit compare!).
        a.cmp_mi64(Reg::Rbp, OFF_WR, -1);
        a.jcc(Cc::Ne, l_general_top);
        // 3. Standard DSP mode: SR_40_MODE_BIT == 1, SR_MUL_MODIFY == 0, SR_MUL_UNSIGNED == 0.
        a.movzx_r32_m16(Reg::Rax, Reg::Rbp, OFF_SR);
        a.and_ri32(Reg::Rax, i32::from(SR_40_MODE_BIT | SR_MUL_MODIFY | SR_MUL_UNSIGNED));
        a.cmp_ri32(Reg::Rax, i32::from(SR_40_MODE_BIT));
        a.jcc(Cc::Ne, l_general_top);
        // 4. No pending exceptions.
        a.test_mi8(Reg::Rbp, OFF_EXCEPTIONS, 0xff);
        a.jcc(Cc::Ne, l_general_top);

        // Compute full `fast_dead_sr` across the iteration (NO IFX bailouts possible!).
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

        // --- Multi-iteration Zero-Check Burst (`st[3] >= 2`, verified up-front!) ---
        // Checks ONCE that all `S = st[3]` iterations fit in `cycles_left` and keep all
        // accessed `AR0..3` strictly inside DRAM/COEF. Runs `S - 1` iterations with ZERO
        // per-iteration bounds checks, ZERO `h_update_sr64` calls (when `loop_overwrites_sr`),
        // and coalesced `AR` updates, then falls straight into `l_fast_top` for the 1 final
        // full-SR iteration (`st[3]: 1 -> 0`)!
        if plan.burst_ok {
            let l_burst_top = a.new_label();
            // S = st[3] in RCX; require S >= 2.
            a.movzx_r32_m16(Reg::Rcx, Reg::Rbp, OFF_ST + 6);
            a.cmp_ri32(Reg::Rcx, 2);
            a.jcc(Cc::B, l_fast_top);
            // total_cycles = S * count <= cycles_left (R14)
            a.mov_rr64(Reg::Rax, Reg::Rcx);
            a.mov_ri32(Reg::Rdx, count as u32);
            a.imul_rr64(Reg::Rax, Reg::Rdx);
            a.cmp_rr64(Reg::R14, Reg::Rax);
            a.jcc(Cc::L, l_fast_top);

            // S - 1 in RDX for AR end-bound checks.
            a.mov_rr64(Reg::Rdx, Reg::Rcx);
            a.sub_ri64(Reg::Rdx, 1);
            for r in 0..3usize {
                if let Some(max_off) = plan.ar_max_access[r] {
                    // ar[r] + (S - 1) * net_delta[r] + max_off < 0x1000
                    a.movzx_r32_m16(Reg::Rax, Reg::Rbp, OFF_AR + (r as i32) * 2);
                    if plan.ar_net_delta[r] > 0 {
                        a.mov_ri32(Reg::Rsi, plan.ar_net_delta[r] as u32);
                        a.imul_rr64(Reg::Rsi, Reg::Rdx);
                        a.add_rr64(Reg::Rax, Reg::Rsi);
                    }
                    a.add_ri64(Reg::Rax, i32::from(max_off));
                    a.cmp_ri64(Reg::Rax, 0x1000);
                    a.jcc(Cc::Ae, l_fast_top);
                }
            }
            if let Some(max_off) = plan.ar_max_access[3] {
                // (ar[3] - 0x1000) + (S - 1) * net_delta[3] + max_off < 0x0800
                a.movzx_r32_m16(Reg::Rax, Reg::Rbp, OFF_AR + 6);
                a.sub_ri32(Reg::Rax, 0x1000);
                a.cmp_ri32(Reg::Rax, 0x0800);
                a.jcc(Cc::Ae, l_fast_top);
                if plan.ar_net_delta[3] > 0 {
                    a.mov_ri32(Reg::Rsi, plan.ar_net_delta[3] as u32);
                    a.imul_rr64(Reg::Rsi, Reg::Rdx);
                    a.add_rr64(Reg::Rax, Reg::Rsi);
                }
                a.add_ri64(Reg::Rax, i32::from(max_off));
                a.cmp_ri64(Reg::Rax, 0x0800);
                a.jcc(Cc::Ae, l_fast_top);
            }

            // Deduct `(S - 1) * count` cycles ONCE before the burst!
            a.mov_ri32(Reg::Rsi, count as u32);
            a.imul_rr64(Reg::Rsi, Reg::Rdx);
            a.sub_rr64(Reg::R14, Reg::Rsi);

            let use_reg_cache = plan.reg_cache_ok && loop_overwrites_sr;
            let mut burst_st = EmitState::new(true);
            burst_st.reg_cached = use_reg_cache;

            if use_reg_cache {
                // Load AC0 -> RSI, AC1 -> RDI, and packed AX0|AX1 -> RBX ONCE!
                // RBX layout: [ax_l0:0..16, ax_h0:16..32, ax_l1:32..48, ax_h1:48..64].
                a.mov_rm64(Reg::Rsi, Reg::Rbp, OFF_AC);
                a.mov_rm64(Reg::Rdi, Reg::Rbp, OFF_AC + 8);
                a.movzx_r32_m16(Reg::Rbx, Reg::Rbp, OFF_AX_H + 2);
                a.shl_ri64(Reg::Rbx, 16);
                a.movzx_r32_m16(Reg::Rax, Reg::Rbp, OFF_AX_L + 2);
                a.or_rr64(Reg::Rbx, Reg::Rax);
                a.shl_ri64(Reg::Rbx, 16);
                a.movzx_r32_m16(Reg::Rax, Reg::Rbp, OFF_AX_H);
                a.or_rr64(Reg::Rbx, Reg::Rax);
                a.shl_ri64(Reg::Rbx, 16);
                a.movzx_r32_m16(Reg::Rax, Reg::Rbp, OFF_AX_L);
                a.or_rr64(Reg::Rbx, Reg::Rax);
            }

            a.bind(l_burst_top);
            burst_st.ar_delta = [0; 4];
            for idx in 0..count {
                let (pc, inst) = insts[idx];
                let next_pc = pc.wrapping_add(u16::from(inst.size));
                let skip_sr = if loop_overwrites_sr {
                    overwrites_sr_cmp_unconditionally(inst.main)
                } else {
                    fast_dead_sr[idx]
                };
                if inst.ext != ExtOp::NopExt {
                    emit_ext_pre(&mut a, inst.ext, inst.opc, tramp, None, &mut burst_st);
                }
                emit_main(&mut a, dsp, pc, next_pc, inst, skip_sr, tramp, None, &mut burst_st);
                if inst.ext != ExtOp::NopExt {
                    emit_ext_post(&mut a, inst.ext, inst.opc, &burst_st);
                }
            }
            for (r, &delta) in burst_st.ar_delta.iter().enumerate() {
                if delta != 0 {
                    a.add_mi16(Reg::Rbp, OFF_AR + (r as i32) * 2, delta as i16 as u16);
                }
            }
            emit_ensure_prod_sext(&mut a, &mut burst_st);
            a.sub_mi16(Reg::Rbp, OFF_ST + 6, 1);
            a.cmp_mi16(Reg::Rbp, OFF_ST + 6, 1);
            a.jcc(Cc::A, l_burst_top);

            if use_reg_cache {
                // Spill AC0/AC1/AX0/AX1 back to JitContext and restore RBX = blocks_ptr!
                a.mov_mr64(Reg::Rbp, OFF_AC, Reg::Rsi);
                a.mov_mr64(Reg::Rbp, OFF_AC + 8, Reg::Rdi);
                a.mov_mr16(Reg::Rbp, OFF_AX_L, Reg::Rbx);
                a.shr_ri64(Reg::Rbx, 16);
                a.mov_mr16(Reg::Rbp, OFF_AX_H, Reg::Rbx);
                a.shr_ri64(Reg::Rbx, 16);
                a.mov_mr16(Reg::Rbp, OFF_AX_L + 2, Reg::Rbx);
                a.shr_ri64(Reg::Rbx, 16);
                a.mov_mr16(Reg::Rbp, OFF_AX_H + 2, Reg::Rbx);
                a.mov_rm64(Reg::Rbx, Reg::Rbp, OFF_BLOCKS_PTR);
            }
            // Fall straight into `l_fast_top` for the 1 final full-SR iteration (`st[3] == 1`)!
        }

        // Per-iteration fast entry: verify all accessed ARs stay strictly in DRAM/COEF.
        a.bind(l_fast_top);
        for (r, &max_opt) in plan.ar_max_access.iter().enumerate().take(3) {
            if let Some(max_off) = max_opt {
                let bound = 0x1000u16 - max_off;
                a.cmp_mi16(Reg::Rbp, OFF_AR + (r as i32) * 2, bound);
                a.jcc(Cc::Ae, l_fast_to_general);
            }
        }
        if let Some(max_off) = plan.ar_max_access[3] {
            let bound = 0x0800u32 - u32::from(max_off);
            a.movzx_r32_m16(Reg::Rax, Reg::Rbp, OFF_AR + 6);
            a.sub_ri32(Reg::Rax, 0x1000);
            a.cmp_ri32(Reg::Rax, bound as i32);
            a.jcc(Cc::Ae, l_fast_to_general);
        }

        // Emit zero-check fast loop body (with coalesced AR updates)!
        let mut fast_st = EmitState::new(true);
        for idx in 0..count {
            let (pc, inst) = insts[idx];
            let next_pc = pc.wrapping_add(u16::from(inst.size));
            if inst.ext != ExtOp::NopExt {
                emit_ext_pre(&mut a, inst.ext, inst.opc, tramp, None, &mut fast_st);
            }
            emit_main(&mut a, dsp, pc, next_pc, inst, fast_dead_sr[idx], tramp, None, &mut fast_st);
            if inst.ext != ExtOp::NopExt {
                emit_ext_post(&mut a, inst.ext, inst.opc, &fast_st);
            }
        }
        for (r, &delta) in fast_st.ar_delta.iter().enumerate() {
            if delta != 0 {
                a.add_mi16(Reg::Rbp, OFF_AR + (r as i32) * 2, delta as i16 as u16);
            }
        }

        // Keep R15 sign-extended across loop iterations if the loop ended with MADD/MSUB.
        emit_ensure_prod_sext(&mut a, &mut fast_st);

        // Tight 5-instruction hardware loop back-edge!
        a.sub_ri64(Reg::R14, count as i32);
        a.sub_mi16(Reg::Rbp, OFF_ST + 6, 1);
        a.jcc(Cc::E, l_fast_pop);
        a.cmp_ri64(Reg::R14, count as i32);
        a.jcc(Cc::Ge, l_fast_top);

        // Slice exhausted while ST3 > 0: flush prod, set pc = start_pc, dispatch (exits!).
        emit_flush_prod(&mut a, fast_st);
        a.mov_mi16(Reg::Rbp, OFF_PC, start_pc);
        a.jmp_buf_offset(tramp.dispatch_pc);

        // ST3 hit 0: flush prod, pop Call(0), LoopAddress(2), LoopCounter(3), fall through to end_pc!
        a.bind(l_fast_pop);
        emit_flush_prod(&mut a, fast_st);
        a.mov_mi16(Reg::Rbp, OFF_PC, end_pc);
        a.mov_ri32(Reg::Rcx, 0);
        a.call_buf_offset(tramp.h_pop_stack);
        a.mov_ri32(Reg::Rcx, 2);
        a.call_buf_offset(tramp.h_pop_stack);
        a.mov_ri32(Reg::Rcx, 3);
        a.call_buf_offset(tramp.h_pop_stack);
        a.jmp_buf_offset(tramp.dispatch_pc);

        // Cold transition if an AR crossed out of DRAM/COEF on a subsequent iteration:
        // flush prod flags accumulated in prior fast iterations and fall into general body!
        a.bind(l_fast_to_general);
        emit_flush_prod(&mut a, fast_st);
    }

    // ========================================================================
    // General 100%-Exact Basic Block Body
    // ========================================================================
    a.bind(l_general_top);

    let mut gen_st = EmitState::new(false);
    for idx in 0..count {
        let (pc, inst) = insts[idx];
        let next_pc = pc.wrapping_add(u16::from(inst.size));
        let bail_lbl = if may_bail_ifx(inst) {
            let l = a.new_label();
            bail_stubs.push(BailStub {
                label: l,
                prior_insts: idx as u32,
                bail_pc: pc,
                prod_state: gen_st,
            });
            Some(l)
        } else {
            None
        };

        // 1. Extended parallel opcode (deferred writeback kept in R10/R11).
        if inst.ext != ExtOp::NopExt {
            emit_ext_pre(&mut a, inst.ext, inst.opc, tramp, bail_lbl, &mut gen_st);
        }

        // 2. Main opcode.
        emit_main(&mut a, dsp, pc, next_pc, inst, dead_sr[idx], tramp, bail_lbl, &mut gen_st);

        // 3. Commit deferred extended opcode writeback from R10/R11.
        if inst.ext != ExtOp::NopExt {
            emit_ext_post(&mut a, inst.ext, inst.opc, &gen_st);
        }
    }

    // Flush deferred prod flags & 40-bit sign extension once at block end.
    emit_flush_prod(&mut a, gen_st);

    // Account exact cycles for the completed block.
    a.sub_ri64(Reg::R14, count as i32);

    // Update `ctx.pc` to fallthrough PC if the block didn't end on a branch (branch ops set `ctx.pc`).
    if !ends_on_branch {
        a.mov_mi16(Reg::Rbp, OFF_PC, end_pc);
    }

    // --- Hardware loop-end check (at `last_word_pc`) ---
    if ends_on_loop_end {
        let l_no_loop = a.new_label();
        a.cmp_mi16(Reg::Rbp, OFF_ST + 6, 0); // st[3] == 0?
        a.jcc(Cc::E, l_no_loop);
        a.movzx_r32_m16(Reg::Rax, Reg::Rbp, OFF_ST + 4); // st[2]
        a.test_rr32(Reg::Rax, Reg::Rax);
        a.jcc(Cc::E, l_no_loop);
        if ends_on_branch {
            a.movzx_r32_m16(Reg::Rcx, Reg::Rbp, OFF_PC);
            a.sub_ri32(Reg::Rcx, 1);
            a.movzx_r32_r16(Reg::Rcx, Reg::Rcx);
            a.cmp_rr32(Reg::Rcx, Reg::Rax);
        } else {
            a.cmp_ri32(Reg::Rax, i32::from(last_word_pc));
        }
        a.jcc(Cc::Ne, l_no_loop);

        // Decrement ST3!
        let l_loop_pop = a.new_label();
        a.sub_mi16(Reg::Rbp, OFF_ST + 6, 1);
        a.cmp_mi16(Reg::Rbp, OFF_ST + 6, 0);
        a.jcc(Cc::E, l_loop_pop);

        // ST3 > 0: loop back to `st[0]`!
        a.movzx_r32_m16(Reg::Rax, Reg::Rbp, OFF_ST); // st[0]
        a.mov_mr16(Reg::Rbp, OFF_PC, Reg::Rax);

        // General self-loop back-edge (for loops with circular WR, ±IX, or non-standard SR).
        if !ends_on_branch {
            let l_slow_back = a.new_label();
            a.cmp_ri32(Reg::Rax, i32::from(start_pc));
            a.jcc(Cc::Ne, l_slow_back);
            a.cmp_ri64(Reg::R14, count as i32);
            a.jcc(Cc::L, l_slow_back);
            a.test_mi8(Reg::Rbp, OFF_EXCEPTIONS, 0xff);
            a.jcc(Cc::Ne, l_slow_back);
            a.jmp(l_general_top);
            a.bind(l_slow_back);
        }
        a.jmp_buf_offset(tramp.dispatch_pc);

        // ST3 hit 0: pop Call(0), LoopAddress(2), LoopCounter(3) and fall through!
        a.bind(l_loop_pop);
        a.mov_ri32(Reg::Rcx, 0);
        a.call_buf_offset(tramp.h_pop_stack);
        a.mov_ri32(Reg::Rcx, 2);
        a.call_buf_offset(tramp.h_pop_stack);
        a.mov_ri32(Reg::Rcx, 3);
        a.call_buf_offset(tramp.h_pop_stack);
        a.bind(l_no_loop);
    }

    a.jmp_buf_offset(tramp.dispatch_pc);

    // --- Emit deferred cold IFX bailout stubs ---
    for stub in bail_stubs {
        a.bind(stub.label);
        emit_flush_prod(&mut a, stub.prod_state);
        if stub.prior_insts > 0 {
            a.sub_ri64(Reg::R14, stub.prior_insts as i32);
        }
        a.mov_mi16(Reg::Rbp, OFF_PC, stub.bail_pc);
        a.jmp_buf_offset(tramp.exit_fallback);
    }

    push_block(code_mem, a)
}

fn push_block(code_mem: &mut CodeMemory, a: Asm) -> Option<*const u8> {
    code_mem.align(16);
    let base_off = code_mem.used();
    let bytes = a.finish(base_off);
    code_mem.push(&bytes)
}

// ============================================================================
// Memory, AR wrap, and inline constant-register helpers
// ============================================================================

/// Reads 16-bit DMEM at address in `addr` (zero-extended u16) into `dst`.
/// Bails cleanly to `bail_lbl` if `addr >= 0xF000` (IFX).
/// Preserves `addr` (unless `dst == addr`) and `R10`/`R11`.
fn emit_read_dmem(a: &mut Asm, dst: Reg, addr: Reg, bail_lbl: Label) {
    let l_not_dram = a.new_label();
    let l_not_coef = a.new_label();
    let l_done = a.new_label();

    a.cmp_ri32(addr, 0x1000);
    a.jcc(Cc::Ae, l_not_dram);
    a.movzx_r32_sib16(dst, Reg::R12, addr, 1, 0);
    a.jmp(l_done);

    a.bind(l_not_dram);
    a.cmp_ri32(addr, 0x2000);
    a.jcc(Cc::Ae, l_not_coef);
    a.mov_rr32(dst, addr);
    a.and_ri32(dst, 0x07ff);
    a.movzx_r32_sib16(dst, Reg::R13, dst, 1, 0);
    a.jmp(l_done);

    a.bind(l_not_coef);
    a.cmp_ri32(addr, 0xf000);
    a.jcc(Cc::Ae, bail_lbl);
    a.xor_rr32(dst, dst);

    a.bind(l_done);
}

/// Checks `addr >= 0xF000` and jumps to `bail_lbl`, otherwise writes `val` to DRAM if `addr < 0x1000`.
fn emit_write_dmem(a: &mut Asm, addr: Reg, val: Reg, bail_lbl: Label) {
    let l_not_dram = a.new_label();
    let l_done = a.new_label();

    a.cmp_ri32(addr, 0x1000);
    a.jcc(Cc::Ae, l_not_dram);
    a.mov_sib16_r16(Reg::R12, addr, 1, 0, val);
    a.jmp(l_done);

    a.bind(l_not_dram);
    a.cmp_ri32(addr, 0xf000);
    a.jcc(Cc::Ae, bail_lbl);

    a.bind(l_done);
}

/// Reads a statically-known core DSP register (`0x00..=0x0B, 0x10..=0x12, 0x18..=0x1F`) into `dst`.
/// Clobbers at most `RCX`, `RDX`, `RSI`. Preserves `R8`, `R9`, `R10`, `R11`.
fn emit_read_reg_const(a: &mut Asm, dst: Reg, reg: usize, fast_40: bool) {
    match reg {
        0x00..=0x0b => a.movzx_r32_m16(dst, Reg::Rbp, OFF_AR + (reg as i32) * 2),
        0x10..=0x11 => {
            let idx = (reg - 0x10) as i32;
            a.mov_rm64(dst, Reg::Rbp, OFF_AC + idx * 8);
            a.shr_ri64(dst, 32);
            a.movzx_r32_r16(dst, dst);
        }
        0x12 => a.movzx_r32_m16(dst, Reg::Rbp, OFF_CR),
        0x18..=0x1b => a.movzx_r32_m16(dst, Reg::Rbp, OFF_AX_L + ((reg - 0x18) as i32) * 2),
        0x1c..=0x1d => a.movzx_r32_m16(dst, Reg::Rbp, OFF_AC + ((reg - 0x1c) as i32) * 8),
        0x1e..=0x1f => emit_read_ac_m_sat(a, dst, reg - 0x1e, fast_40, false),
        _ => unreachable!("non-core reg filtered by is_native_supported"),
    }
}

/// Writes `val` (u16 in low 16 bits of `val`) into a statically-known core DSP register.
/// Clobbers at most `RAX`, `RCX`, `RSI`. Preserves `R8`, `R9`, `R10`, `R11`.
fn emit_write_reg_const(a: &mut Asm, reg: usize, val: Reg, fast_40: bool) {
    match reg {
        0x00..=0x0b => a.mov_mr16(Reg::Rbp, OFF_AR + (reg as i32) * 2, val),
        0x10..=0x11 => {
            let idx = (reg - 0x10) as i32;
            a.movsx_r64_r8(Reg::Rsi, val);
            a.shl_ri64(Reg::Rsi, 32);
            a.mov_rm32(Reg::Rax, Reg::Rbp, OFF_AC + idx * 8);
            a.or_rr64(Reg::Rax, Reg::Rsi);
            a.mov_mr64(Reg::Rbp, OFF_AC + idx * 8, Reg::Rax);
        }
        0x12 => {
            a.mov_rr32(Reg::Rax, val);
            a.and_ri32(Reg::Rax, 0x00ff);
            a.mov_mr16(Reg::Rbp, OFF_CR, Reg::Rax);
        }
        0x18..=0x1b => a.mov_mr16(Reg::Rbp, OFF_AX_L + ((reg - 0x18) as i32) * 2, val),
        0x1c..=0x1d => a.mov_mr16(Reg::Rbp, OFF_AC + ((reg - 0x1c) as i32) * 8, val),
        0x1e..=0x1f => {
            let idx = (reg - 0x1e) as i32;
            if fast_40 {
                a.movsx_r64_r16(Reg::Rax, val);
                a.shl_ri64(Reg::Rax, 16);
                a.mov_mr64(Reg::Rbp, OFF_AC + idx * 8, Reg::Rax);
            } else {
                let l_40 = a.new_label();
                let l_done = a.new_label();
                a.test_mi16(Reg::Rbp, OFF_SR, SR_40_MODE_BIT);
                a.jcc(Cc::Ne, l_40);
                a.mov_mr16(Reg::Rbp, OFF_AC + idx * 8 + 2, val);
                a.jmp(l_done);
                a.bind(l_40);
                a.movsx_r64_r16(Reg::Rax, val);
                a.shl_ri64(Reg::Rax, 16);
                a.mov_mr64(Reg::Rbp, OFF_AC + idx * 8, Reg::Rax);
                a.bind(l_done);
            }
        }
        _ => unreachable!("non-core reg filtered by is_native_supported"),
    }
}

/// Writes compile-time constant `imm: u16` into a statically-known core DSP register.
fn emit_write_reg_const_imm(a: &mut Asm, reg: usize, imm: u16, fast_40: bool) {
    match reg {
        0x00..=0x0b => a.mov_mi16(Reg::Rbp, OFF_AR + (reg as i32) * 2, imm),
        0x12 => a.mov_mi16(Reg::Rbp, OFF_CR, imm & 0x00ff),
        0x18..=0x1b => a.mov_mi16(Reg::Rbp, OFF_AX_L + ((reg - 0x18) as i32) * 2, imm),
        0x1c..=0x1d => a.mov_mi16(Reg::Rbp, OFF_AC + ((reg - 0x1c) as i32) * 8, imm),
        _ => {
            a.mov_ri32(Reg::Rdx, u32::from(imm));
            emit_write_reg_const(a, reg, Reg::Rdx, fast_40);
        }
    }
}

/// Increments `ar[reg]` with fast path for `wr[reg] == 0xFFFF` (or direct `add [rbp+ar], 1` in fast loop).
fn emit_inc_ar(a: &mut Asm, reg: usize, tramp: &Trampolines, fast_loop: bool) {
    let ar_off = OFF_AR + (reg as i32) * 2;
    if fast_loop {
        a.add_mi16(Reg::Rbp, ar_off, 1);
        return;
    }
    let wr_off = OFF_WR + (reg as i32) * 2;
    let l_wrap = a.new_label();
    let l_done = a.new_label();

    a.cmp_mi16(Reg::Rbp, wr_off, 0xffff);
    a.jcc(Cc::Ne, l_wrap);
    a.add_mi16(Reg::Rbp, ar_off, 1);
    a.jmp(l_done);

    a.bind(l_wrap);
    a.movzx_r32_m16(Reg::Rax, Reg::Rbp, ar_off);
    a.movzx_r32_m16(Reg::Rdx, Reg::Rbp, wr_off);
    a.call_buf_offset(tramp.h_inc_ar_wrap);
    a.mov_mr16(Reg::Rbp, ar_off, Reg::Rax);

    a.bind(l_done);
}

/// Decrements `ar[reg]` with fast path for `wr[reg] == 0xFFFF` (or direct `sub [rbp+ar], 1` in fast loop).
fn emit_dec_ar(a: &mut Asm, reg: usize, tramp: &Trampolines, fast_loop: bool) {
    let ar_off = OFF_AR + (reg as i32) * 2;
    if fast_loop {
        a.sub_mi16(Reg::Rbp, ar_off, 1);
        return;
    }
    let wr_off = OFF_WR + (reg as i32) * 2;
    let l_wrap = a.new_label();
    let l_done = a.new_label();

    a.cmp_mi16(Reg::Rbp, wr_off, 0xffff);
    a.jcc(Cc::Ne, l_wrap);
    a.sub_mi16(Reg::Rbp, ar_off, 1);
    a.jmp(l_done);

    a.bind(l_wrap);
    a.movzx_r32_m16(Reg::Rax, Reg::Rbp, ar_off);
    a.movzx_r32_m16(Reg::Rdx, Reg::Rbp, wr_off);
    a.call_buf_offset(tramp.h_dec_ar_wrap);
    a.mov_mr16(Reg::Rbp, ar_off, Reg::Rax);

    a.bind(l_done);
}

/// Increases `ar[dreg]` by `ix[ix_reg]` with fast path for `wr[dreg] == 0xFFFF`.
/// Clobbers RAX, RCX, RDX, RSI, RDI, R8.
fn emit_increase_ar(a: &mut Asm, dreg: usize, ix_reg: usize, tramp: &Trampolines) {
    let ar_off = OFF_AR + (dreg as i32) * 2;
    let wr_off = OFF_WR + (dreg as i32) * 2;
    let ix_off = OFF_IX + (ix_reg as i32) * 2;
    let l_wrap = a.new_label();
    let l_done = a.new_label();

    a.movzx_r32_m16(Reg::Rax, Reg::Rbp, ar_off);
    a.movsx_r64_m16(Reg::Rcx, Reg::Rbp, ix_off);
    a.movzx_r32_m16(Reg::Rdx, Reg::Rbp, wr_off);
    a.cmp_ri32(Reg::Rdx, 0xffff);
    a.jcc(Cc::Ne, l_wrap);
    a.add_rr32(Reg::Rax, Reg::Rcx);
    a.jmp(l_done);

    a.bind(l_wrap);
    a.call_buf_offset(tramp.h_increase_ar_wrap);

    a.bind(l_done);
    a.mov_mr16(Reg::Rbp, ar_off, Reg::Rax);
}

/// Decreases `ar[dreg]` by `ix[dreg]` with fast path for `wr[dreg] == 0xFFFF`.
fn emit_decrease_ar(a: &mut Asm, dreg: usize, tramp: &Trampolines) {
    let ar_off = OFF_AR + (dreg as i32) * 2;
    let wr_off = OFF_WR + (dreg as i32) * 2;
    let ix_off = OFF_IX + (dreg as i32) * 2;
    let l_wrap = a.new_label();
    let l_done = a.new_label();

    a.movzx_r32_m16(Reg::Rax, Reg::Rbp, ar_off);
    a.movsx_r64_m16(Reg::Rcx, Reg::Rbp, ix_off);
    a.movzx_r32_m16(Reg::Rdx, Reg::Rbp, wr_off);
    a.cmp_ri32(Reg::Rdx, 0xffff);
    a.jcc(Cc::Ne, l_wrap);
    a.sub_rr32(Reg::Rax, Reg::Rcx);
    a.jmp(l_done);

    a.bind(l_wrap);
    a.call_buf_offset(tramp.h_decrease_ar_wrap);

    a.bind(l_done);
    a.mov_mr16(Reg::Rbp, ar_off, Reg::Rax);
}

/// Loads `ac[idx]` (40-bit sign-extended `i64`) into `dst`.
fn emit_load_ac(a: &mut Asm, dst: Reg, idx: usize, reg_cached: bool) {
    if reg_cached {
        let src = if idx == 0 { Reg::Rsi } else { Reg::Rdi };
        if dst != src {
            a.mov_rr64(dst, src);
        }
    } else {
        a.mov_rm64(dst, Reg::Rbp, OFF_AC + (idx as i32) * 8);
    }
}

/// Stores `src` (40-bit sign-extended `i64`) into `ac[idx]`.
fn emit_store_ac(a: &mut Asm, idx: usize, src: Reg, reg_cached: bool) {
    if reg_cached {
        let dst = if idx == 0 { Reg::Rsi } else { Reg::Rdi };
        if dst != src {
            a.mov_rr64(dst, src);
        }
    } else {
        a.mov_mr64(Reg::Rbp, OFF_AC + (idx as i32) * 8, src);
    }
}

/// Reads signed 16-bit middle word `ac_m(idx)` sign-extended to `i64` into `dst`.
fn emit_read_ac_m_signed(a: &mut Asm, dst: Reg, idx: usize, reg_cached: bool) {
    if reg_cached {
        let src = if idx == 0 { Reg::Rsi } else { Reg::Rdi };
        a.mov_rr64(dst, src);
        a.sar_ri64(dst, 16);
        a.movsx_r64_r16(dst, dst);
    } else {
        a.movsx_r64_m16(dst, Reg::Rbp, OFF_AC + (idx as i32) * 8 + 2);
    }
}

/// Reads signed 16-bit AX lane (`0=ax_l0, 1=ax_l1, 2=ax_h0, 3=ax_h1`) sign-extended to `i64`.
fn emit_read_ax_signed(a: &mut Asm, dst: Reg, lane: usize, reg_cached: bool) {
    if !reg_cached {
        a.movsx_r64_m16(dst, Reg::Rbp, OFF_AX_L + (lane as i32) * 2);
        return;
    }
    // RBX layout: [ax_l0:0..16, ax_h0:16..32, ax_l1:32..48, ax_h1:48..64]
    match lane {
        0 => a.movsx_r64_r16(dst, Reg::Rbx),
        1 => {
            a.mov_rr64(dst, Reg::Rbx);
            a.sar_ri64(dst, 32);
            a.movsx_r64_r16(dst, dst);
        }
        2 => {
            a.mov_rr64(dst, Reg::Rbx);
            a.sar_ri64(dst, 16);
            a.movsx_r64_r16(dst, dst);
        }
        _ => {
            a.mov_rr64(dst, Reg::Rbx);
            a.sar_ri64(dst, 48);
        }
    }
}

/// Reads unsigned 16-bit `ax_l[idx]` zero-extended to `u64` into `dst`.
fn emit_read_ax_l_unsigned(a: &mut Asm, dst: Reg, idx: usize, reg_cached: bool) {
    if !reg_cached {
        a.movzx_r32_m16(dst, Reg::Rbp, OFF_AX_L + (idx as i32) * 2);
        return;
    }
    if idx == 0 {
        a.movzx_r32_r16(dst, Reg::Rbx);
    } else {
        a.mov_rr64(dst, Reg::Rbx);
        a.shr_ri64(dst, 32);
        a.movzx_r32_r16(dst, dst);
    }
}

/// Writes zero-extended u16 in `src` into AX lane (`0=ax_l0, 1=ax_l1, 2=ax_h0, 3=ax_h1`) of `RBX`.
/// Clobbers `RAX`, `RCX`.
fn emit_write_ax_lane_rbx(a: &mut Asm, lane: usize, src: Reg) {
    let shift = match lane {
        0 => 0u8,
        1 => 32u8,
        2 => 16u8,
        _ => 48u8,
    };
    a.mov_ri64(Reg::Rcx, !(0xffffu64 << shift));
    a.and_rr64(Reg::Rbx, Reg::Rcx);
    a.movzx_r32_r16(Reg::Rax, src);
    if shift > 0 {
        a.shl_ri64(Reg::Rax, shift);
    }
    a.or_rr64(Reg::Rbx, Reg::Rax);
}

/// Reads `ac_m_sat(idx)` into `dst` (preserves `R8..R11`; when `reg_cached`, also preserves `RSI`, `RDI`, `RBX`).
fn emit_read_ac_m_sat(a: &mut Asm, dst: Reg, idx: usize, fast_40: bool, reg_cached: bool) {
    if reg_cached {
        let ac_reg = if idx == 0 { Reg::Rsi } else { Reg::Rdi };
        a.mov_ri32(Reg::Rcx, 0x7fff);
        a.mov_ri32(Reg::Rdx, 0x8000);
        a.test_rr64(ac_reg, ac_reg);
        a.cmov_rr32(Cc::S, Reg::Rcx, Reg::Rdx);
        a.mov_rr64(dst, ac_reg);
        a.shr_ri64(dst, 16);
        a.movsx_r64_r32(Reg::Rdx, ac_reg);
        a.cmp_rr64(ac_reg, Reg::Rdx);
        a.cmov_rr32(Cc::Ne, dst, Reg::Rcx);
        a.movzx_r32_r16(dst, dst);
        return;
    }
    let off = OFF_AC + (idx as i32) * 8;
    if fast_40 {
        a.mov_rm64(Reg::Rdi, Reg::Rbp, off);
        a.mov_ri32(Reg::Rcx, 0x7fff);
        a.mov_ri32(Reg::Rsi, 0x8000);
        a.test_rr64(Reg::Rdi, Reg::Rdi);
        a.cmov_rr32(Cc::S, Reg::Rcx, Reg::Rsi); // rcx = saturated value
        a.mov_rr64(dst, Reg::Rdi);
        a.shr_ri64(dst, 16);
        a.movsx_r64_r32(Reg::Rsi, Reg::Rdi);
        a.cmp_rr64(Reg::Rdi, Reg::Rsi);
        a.cmov_rr32(Cc::Ne, dst, Reg::Rcx);
        a.movzx_r32_r16(dst, dst);
        return;
    }

    let l_nosat = a.new_label();
    let l_done = a.new_label();

    a.mov_rm64(dst, Reg::Rbp, off);
    a.test_mi16(Reg::Rbp, OFF_SR, SR_40_MODE_BIT);
    a.jcc(Cc::E, l_nosat);
    a.movsx_r64_r32(Reg::Rcx, dst);
    a.cmp_rr64(dst, Reg::Rcx);
    a.jcc(Cc::E, l_nosat);
    a.mov_ri32(Reg::Rcx, 0x7fff);
    a.mov_ri32(Reg::Rsi, 0x8000);
    a.test_rr64(dst, dst);
    a.cmov_rr32(Cc::S, Reg::Rcx, Reg::Rsi);
    a.mov_rr32(dst, Reg::Rcx);
    a.jmp(l_done);

    a.bind(l_nosat);
    a.shr_ri64(dst, 16);
    a.movzx_r32_r16(dst, dst);

    a.bind(l_done);
}

/// Reads `read_ext_acc(reg_off & 3)` into `dst` (0=ACL0, 1=ACL1, 2=ACM0_sat, 3=ACM1_sat).
fn emit_read_ext_acc(a: &mut Asm, dst: Reg, reg_off: u16, fast_40: bool, reg_cached: bool) {
    match reg_off & 0x3 {
        0 => {
            if reg_cached {
                a.movzx_r32_r16(dst, Reg::Rsi);
            } else {
                a.movzx_r32_m16(dst, Reg::Rbp, OFF_AC);
            }
        }
        1 => {
            if reg_cached {
                a.movzx_r32_r16(dst, Reg::Rdi);
            } else {
                a.movzx_r32_m16(dst, Reg::Rbp, OFF_AC + 8);
            }
        }
        2 => emit_read_ac_m_sat(a, dst, 0, fast_40, reg_cached),
        _ => emit_read_ac_m_sat(a, dst, 1, fast_40, reg_cached),
    }
}

/// Emits 16x16 signed multiply of `a_reg` (sign-ext i64) * `b_reg` (sign-ext i64)
/// shifted by `M2`/`M0` (`SR_MUL_MODIFY` == 0 -> `<< 1`), result in `a_reg`. Clobbers `RCX`.
fn emit_mul_signed_regs(a: &mut Asm, a_reg: Reg, b_reg: Reg, fast_m2: bool) {
    a.imul_rr64(a_reg, b_reg);
    if fast_m2 {
        a.add_rr64(a_reg, a_reg);
    } else {
        a.movzx_r32_m16(Reg::Rcx, Reg::Rbp, OFF_SR);
        a.shr_ri32(Reg::Rcx, 13);
        a.and_ri32(Reg::Rcx, 1);
        a.xor_ri32(Reg::Rcx, 1);
        a.shl_rcl64(a_reg);
    }
}

/// Emits `multiply_mulx(sreg, treg)` for `v1` (from AX0.L/H) and `v2` (from AX1.L/H) into `RAX`.
/// Clobbers `RAX`, `RCX`, `RDX`.
fn emit_mulx(a: &mut Asm, sreg: u8, treg: u8, fast_loop: bool, reg_cached: bool) {
    let lane1 = if sreg == 0 { 0 } else { 2 };
    let lane2 = if treg == 0 { 1 } else { 3 };
    let off1 = if sreg == 0 { OFF_AX_L } else { OFF_AX_H };
    let off2 = if treg == 0 { OFF_AX_L + 2 } else { OFF_AX_H + 2 };

    if fast_loop {
        // `SR_MUL_UNSIGNED == 0` and `SR_MUL_MODIFY == 0` verified at loop entry!
        emit_read_ax_signed(a, Reg::Rax, lane1, reg_cached);
        emit_read_ax_signed(a, Reg::Rdx, lane2, reg_cached);
        a.imul_rr64(Reg::Rax, Reg::Rdx);
        a.add_rr64(Reg::Rax, Reg::Rax);
        return;
    }

    match (sreg, treg) {
        (0, 0) => {
            let l_signed = a.new_label();
            let l_mul = a.new_label();
            a.test_mi16(Reg::Rbp, OFF_SR, SR_MUL_UNSIGNED);
            a.jcc(Cc::E, l_signed);
            a.movzx_r32_m16(Reg::Rax, Reg::Rbp, off1);
            a.movzx_r32_m16(Reg::Rdx, Reg::Rbp, off2);
            a.jmp(l_mul);
            a.bind(l_signed);
            a.movsx_r64_m16(Reg::Rax, Reg::Rbp, off1);
            a.movsx_r64_m16(Reg::Rdx, Reg::Rbp, off2);
            a.bind(l_mul);
        }
        (0, 1) => {
            let l_signed = a.new_label();
            let l_mul = a.new_label();
            a.test_mi16(Reg::Rbp, OFF_SR, SR_MUL_UNSIGNED);
            a.jcc(Cc::E, l_signed);
            a.movzx_r32_m16(Reg::Rax, Reg::Rbp, off1);
            a.jmp(l_mul);
            a.bind(l_signed);
            a.movsx_r64_m16(Reg::Rax, Reg::Rbp, off1);
            a.bind(l_mul);
            a.movsx_r64_m16(Reg::Rdx, Reg::Rbp, off2);
        }
        (1, 0) => {
            let l_signed = a.new_label();
            let l_mul = a.new_label();
            a.movsx_r64_m16(Reg::Rax, Reg::Rbp, off1);
            a.test_mi16(Reg::Rbp, OFF_SR, SR_MUL_UNSIGNED);
            a.jcc(Cc::E, l_signed);
            a.movzx_r32_m16(Reg::Rdx, Reg::Rbp, off2);
            a.jmp(l_mul);
            a.bind(l_signed);
            a.movsx_r64_m16(Reg::Rdx, Reg::Rbp, off2);
            a.bind(l_mul);
        }
        _ => {
            a.movsx_r64_m16(Reg::Rax, Reg::Rbp, off1);
            a.movsx_r64_m16(Reg::Rdx, Reg::Rbp, off2);
        }
    }
    emit_mul_signed_regs(a, Reg::Rax, Reg::Rdx, false);
}

/// Computes `round_long_acc(src)` (40-bit sign-extended) into `dst`. Clobbers `tmp`.
fn emit_round_long_acc(a: &mut Asm, dst: Reg, src: Reg, tmp: Reg) {
    a.mov_rr64(dst, src);
    a.mov_rr64(tmp, src);
    a.shr_ri64(tmp, 16);
    a.and_ri32(tmp, 1);
    a.add_ri64(dst, 0x7fff);
    a.add_rr64(dst, tmp);
    a.and_ri64(dst, !0xffff);
    a.shl_ri64(dst, 24);
    a.sar_ri64(dst, 24);
}

/// Emits `get_long_ax(idx)` sign-extended to `i64` into `dst`. Clobbers `tmp`.
fn emit_get_long_ax(a: &mut Asm, dst: Reg, idx: usize, tmp: Reg, reg_cached: bool) {
    if reg_cached {
        if idx == 0 {
            a.movsx_r64_r32(dst, Reg::Rbx);
        } else {
            a.mov_rr64(dst, Reg::Rbx);
            a.sar_ri64(dst, 32);
        }
        return;
    }
    a.movsx_r64_m16(dst, Reg::Rbp, OFF_AX_H + (idx as i32) * 2);
    a.shl_ri64(dst, 16);
    a.movzx_r32_m16(tmp, Reg::Rbp, OFF_AX_L + (idx as i32) * 2);
    a.or_rr64(dst, tmp);
}

/// Emits `update_sr64_add(val1=r8, val2=r9, res=rax)` using `h_update_sr64`,
/// or a 4-instruction inline sticky-overflow check when `skip_sr` is true!
fn emit_update_sr64_add(a: &mut Asm, tramp: &Trampolines, skip_sr: bool) {
    if skip_sr {
        // Signed 40-bit overflow iff `((val1 ^ res) & (val2 ^ res)) < 0`.
        let l_no_ovf = a.new_label();
        a.xor_rr64(Reg::R8, Reg::Rax);
        a.xor_rr64(Reg::R9, Reg::Rax);
        a.and_rr64(Reg::R8, Reg::R9);
        a.jcc(Cc::Ns, l_no_ovf);
        a.or_mi16(Reg::Rbp, OFF_SR, SR_OVERFLOW_STICKY);
        a.bind(l_no_ovf);
        return;
    }
    // carry = (val1 as u64) > (res as u64)
    a.xor_rr32(Reg::Rdx, Reg::Rdx);
    a.mov_ri32(Reg::Rcx, u32::from(SR_CARRY));
    a.cmp_rr64(Reg::R8, Reg::Rax);
    a.cmov_rr32(Cc::A, Reg::Rdx, Reg::Rcx);
    // overflow = ((val1 ^ res) & (val2 ^ res)) < 0
    a.mov_rr64(Reg::Rsi, Reg::R8);
    a.xor_rr64(Reg::Rsi, Reg::Rax);
    a.mov_rr64(Reg::Rdi, Reg::R9);
    a.xor_rr64(Reg::Rdi, Reg::Rax);
    a.and_rr64(Reg::Rsi, Reg::Rdi);
    a.mov_rr32(Reg::Rcx, Reg::Rdx);
    a.or_ri32(Reg::Rcx, i32::from(SR_OVERFLOW | SR_OVERFLOW_STICKY));
    a.test_rr64(Reg::Rsi, Reg::Rsi);
    a.cmov_rr32(Cc::S, Reg::Rdx, Reg::Rcx);
    a.call_buf_offset(tramp.h_update_sr64);
}

/// Emits `update_sr64_sub(val1=r8, val2=r9, res=rax)` using `h_update_sr64`,
/// or a 5-instruction inline sticky-overflow check when `skip_sr` is true!
fn emit_update_sr64_sub(a: &mut Asm, tramp: &Trampolines, skip_sr: bool) {
    if skip_sr {
        let l_no_ovf = a.new_label();
        a.xor_rr64(Reg::R8, Reg::Rax);
        a.neg_r64(Reg::R9);
        a.xor_rr64(Reg::R9, Reg::Rax);
        a.and_rr64(Reg::R8, Reg::R9);
        a.jcc(Cc::Ns, l_no_ovf);
        a.or_mi16(Reg::Rbp, OFF_SR, SR_OVERFLOW_STICKY);
        a.bind(l_no_ovf);
        return;
    }
    // carry = (val1 as u64) >= (res as u64)
    a.xor_rr32(Reg::Rdx, Reg::Rdx);
    a.mov_ri32(Reg::Rcx, u32::from(SR_CARRY));
    a.cmp_rr64(Reg::R8, Reg::Rax);
    a.cmov_rr32(Cc::Ae, Reg::Rdx, Reg::Rcx);
    // overflow = ((val1 ^ res) & ((-val2) ^ res)) < 0
    a.mov_rr64(Reg::Rsi, Reg::R8);
    a.xor_rr64(Reg::Rsi, Reg::Rax);
    a.mov_rr64(Reg::Rdi, Reg::R9);
    a.neg_r64(Reg::Rdi);
    a.xor_rr64(Reg::Rdi, Reg::Rax);
    a.and_rr64(Reg::Rsi, Reg::Rdi);
    a.mov_rr32(Reg::Rcx, Reg::Rdx);
    a.or_ri32(Reg::Rcx, i32::from(SR_OVERFLOW | SR_OVERFLOW_STICKY));
    a.test_rr64(Reg::Rsi, Reg::Rsi);
    a.cmov_rr32(Cc::S, Reg::Rdx, Reg::Rcx);
    a.call_buf_offset(tramp.h_update_sr64);
}

/// Emits `update_sr16(m = RAX, over_s32 of ac[dreg])`.
fn emit_update_sr16_ac(a: &mut Asm, dreg: usize, tramp: &Trampolines) {
    a.mov_rm64(Reg::R8, Reg::Rbp, OFF_AC + (dreg as i32) * 8);
    a.movsx_r64_r32(Reg::R9, Reg::R8);
    a.xor_rr32(Reg::Rdx, Reg::Rdx);
    a.mov_ri32(Reg::Rcx, u32::from(SR_OVER_S32));
    a.cmp_rr64(Reg::R8, Reg::R9);
    a.cmov_rr32(Cc::Ne, Reg::Rdx, Reg::Rcx);
    a.call_buf_offset(tramp.h_update_sr16);
}

/// Emits dynamic 7-bit shift of 40-bit value in `RAX` using shift raw u16 in `ECX`.
/// If `arith == false`, masks `RAX` to 40 unsigned bits before shifting.
/// If `invert_sign == true` (for `LSRN`/`ASRN`), positive shifts right and negative shifts left.
fn emit_7bit_shift(a: &mut Asm, arith: bool, invert_sign: bool) {
    if !arith {
        a.shl_ri64(Reg::Rax, 24);
        a.shr_ri64(Reg::Rax, 24);
    }
    let l_done = a.new_label();
    let l_neg = a.new_label();
    a.mov_rr32(Reg::Rdx, Reg::Rcx);
    a.and_ri32(Reg::Rcx, 0x3f);
    a.jcc(Cc::E, l_done);
    a.test_ri32(Reg::Rdx, 0x40);
    a.jcc(Cc::Ne, l_neg);
    if invert_sign {
        if arith {
            a.sar_rcl64(Reg::Rax);
        } else {
            a.shr_rcl64(Reg::Rax);
        }
    } else {
        a.shl_rcl64(Reg::Rax);
    }
    a.jmp(l_done);

    a.bind(l_neg);
    a.mov_ri32(Reg::Rdx, 0x40);
    a.sub_rr32(Reg::Rdx, Reg::Rcx);
    a.mov_rr32(Reg::Rcx, Reg::Rdx);
    if invert_sign {
        a.shl_rcl64(Reg::Rax);
    } else if arith {
        a.sar_rcl64(Reg::Rax);
    } else {
        a.shr_rcl64(Reg::Rax);
    }

    a.bind(l_done);
    a.shl_ri64(Reg::Rax, 24);
    a.sar_ri64(Reg::Rax, 24);
}

// ============================================================================
// Extended Parallel Opcodes (Pre-Main -> R10/R11, Post-Main Writeback)
// ============================================================================

fn emit_ext_pre(
    a: &mut Asm,
    op: ExtOp,
    opc: u16,
    tramp: &Trampolines,
    bail_lbl: Option<Label>,
    st: &mut EmitState,
) {
    let fast = st.fast_loop;
    match op {
        ExtOp::NopExt => {}
        ExtOp::Dr => {
            let r = usize::from(opc & 0x3);
            if fast {
                st.ar_delta[r] -= 1;
            } else {
                emit_dec_ar(a, r, tramp, false);
            }
        }
        ExtOp::Ir => {
            let r = usize::from(opc & 0x3);
            if fast {
                st.ar_delta[r] += 1;
            } else {
                emit_inc_ar(a, r, tramp, false);
            }
        }
        ExtOp::Nr => {
            let r = usize::from(opc & 0x3);
            emit_increase_ar(a, r, r, tramp);
        }
        ExtOp::Mv => {
            emit_read_ext_acc(a, Reg::R10, opc, fast, st.reg_cached);
        }
        ExtOp::S | ExtOp::Sn => {
            let dreg = usize::from(opc & 0x3);
            a.movzx_r32_m16(Reg::R8, Reg::Rbp, OFF_AR + (dreg as i32) * 2);
            emit_read_ext_acc(a, Reg::R9, opc >> 3, fast, st.reg_cached);
            if fast {
                let disp = st.ar_delta[dreg] * 2;
                a.mov_sib16_r16(Reg::R12, Reg::R8, 1, disp, Reg::R9);
                st.ar_delta[dreg] += 1;
            } else {
                let bail = bail_lbl.expect("S/Sn bail label");
                emit_write_dmem(a, Reg::R8, Reg::R9, bail);
                if op == ExtOp::Sn {
                    emit_increase_ar(a, dreg, dreg, tramp);
                } else {
                    emit_inc_ar(a, dreg, tramp, false);
                }
            }
        }
        ExtOp::L | ExtOp::Ln => {
            let sreg = usize::from(opc & 0x3);
            a.movzx_r32_m16(Reg::R8, Reg::Rbp, OFF_AR + (sreg as i32) * 2);
            if fast {
                let disp = st.ar_delta[sreg] * 2;
                if sreg == 3 {
                    a.sub_ri32(Reg::R8, 0x1000);
                    a.movzx_r32_sib16(Reg::R10, Reg::R13, Reg::R8, 1, disp);
                } else {
                    a.movzx_r32_sib16(Reg::R10, Reg::R12, Reg::R8, 1, disp);
                }
                st.ar_delta[sreg] += 1;
            } else {
                let bail = bail_lbl.expect("L/Ln bail label");
                emit_read_dmem(a, Reg::R10, Reg::R8, bail);
                if op == ExtOp::Ln {
                    emit_increase_ar(a, sreg, sreg, tramp);
                } else {
                    emit_inc_ar(a, sreg, tramp, false);
                }
            }
        }
        ExtOp::Ls | ExtOp::Lsn | ExtOp::Lsm | ExtOp::Lsnm => {
            let bail = bail_lbl.expect("Ls* bail label");
            a.movzx_r32_m16(Reg::R8, Reg::Rbp, OFF_AR); // ar[0]
            a.movzx_r32_m16(Reg::R9, Reg::Rbp, OFF_AR + 6); // ar[3]
            a.cmp_ri32(Reg::R8, 0xf000);
            a.jcc(Cc::Ae, bail);
            a.cmp_ri32(Reg::R9, 0xf000);
            a.jcc(Cc::Ae, bail);
            emit_read_ac_m_sat(a, Reg::Rax, usize::from(opc & 0x1), false, false);
            emit_write_dmem(a, Reg::R9, Reg::Rax, bail);
            emit_read_dmem(a, Reg::R10, Reg::R8, bail);
            if matches!(op, ExtOp::Lsm | ExtOp::Lsnm) {
                emit_increase_ar(a, DSP_REG_AR3, DSP_REG_AR3, tramp);
            } else {
                emit_inc_ar(a, DSP_REG_AR3, tramp, false);
            }
            if matches!(op, ExtOp::Lsn | ExtOp::Lsnm) {
                emit_increase_ar(a, DSP_REG_AR0, DSP_REG_AR0, tramp);
            } else {
                emit_inc_ar(a, DSP_REG_AR0, tramp, false);
            }
        }
        ExtOp::Sl | ExtOp::Sln | ExtOp::Slm | ExtOp::Slnm => {
            a.movzx_r32_m16(Reg::R8, Reg::Rbp, OFF_AR); // ar[0]
            a.movzx_r32_m16(Reg::R9, Reg::Rbp, OFF_AR + 6); // ar[3]
            if fast {
                emit_read_ac_m_sat(a, Reg::Rax, usize::from(opc & 0x1), true, st.reg_cached);
                a.mov_sib16_r16(Reg::R12, Reg::R8, 1, st.ar_delta[0] * 2, Reg::Rax);
                a.sub_ri32(Reg::R9, 0x1000);
                a.movzx_r32_sib16(Reg::R10, Reg::R13, Reg::R9, 1, st.ar_delta[3] * 2);
                st.ar_delta[3] += 1;
                st.ar_delta[0] += 1;
            } else {
                let bail = bail_lbl.expect("Sl* bail label");
                a.cmp_ri32(Reg::R8, 0xf000);
                a.jcc(Cc::Ae, bail);
                a.cmp_ri32(Reg::R9, 0xf000);
                a.jcc(Cc::Ae, bail);
                emit_read_ac_m_sat(a, Reg::Rax, usize::from(opc & 0x1), false, false);
                emit_write_dmem(a, Reg::R8, Reg::Rax, bail);
                emit_read_dmem(a, Reg::R10, Reg::R9, bail);
                if matches!(op, ExtOp::Slm | ExtOp::Slnm) {
                    emit_increase_ar(a, DSP_REG_AR3, DSP_REG_AR3, tramp);
                } else {
                    emit_inc_ar(a, DSP_REG_AR3, tramp, false);
                }
                if matches!(op, ExtOp::Sln | ExtOp::Slnm) {
                    emit_increase_ar(a, DSP_REG_AR0, DSP_REG_AR0, tramp);
                } else {
                    emit_inc_ar(a, DSP_REG_AR0, tramp, false);
                }
            }
        }
        ExtOp::Ld | ExtOp::Ldn | ExtOp::Ldm | ExtOp::Ldnm => {
            let sreg = usize::from(opc & 0x3);
            emit_dual_load_pre(
                a,
                sreg,
                matches!(op, ExtOp::Ldn | ExtOp::Ldnm),
                matches!(op, ExtOp::Ldm | ExtOp::Ldnm),
                tramp,
                bail_lbl,
                st,
            );
        }
        ExtOp::Ldax | ExtOp::Ldaxn | ExtOp::Ldaxm | ExtOp::Ldaxnm => {
            let sreg = usize::from((opc >> 5) & 0x1);
            emit_dual_load_pre(
                a,
                sreg,
                matches!(op, ExtOp::Ldaxn | ExtOp::Ldaxnm),
                matches!(op, ExtOp::Ldaxm | ExtOp::Ldaxnm),
                tramp,
                bail_lbl,
                st,
            );
        }
    }
}

fn emit_dual_load_pre(
    a: &mut Asm,
    sreg: usize,
    use_ix_s: bool,
    use_ix_3: bool,
    tramp: &Trampolines,
    bail_lbl: Option<Label>,
    st: &mut EmitState,
) {
    if st.fast_loop {
        // Verified DRAM[ar[sreg] + delta] + COEF[ar[3] - 0x1000 + delta] (disjoint areas!).
        a.movzx_r32_m16(Reg::R8, Reg::Rbp, OFF_AR + (sreg as i32) * 2);
        a.movzx_r32_sib16(Reg::R10, Reg::R12, Reg::R8, 1, st.ar_delta[sreg] * 2);
        st.ar_delta[sreg] += 1;

        a.movzx_r32_m16(Reg::R9, Reg::Rbp, OFF_AR + 6);
        a.sub_ri32(Reg::R9, 0x1000);
        a.movzx_r32_sib16(Reg::R11, Reg::R13, Reg::R9, 1, st.ar_delta[3] * 2);
        st.ar_delta[3] += 1;
        return;
    }

    let bail = bail_lbl.expect("dual load bail label");
    a.movzx_r32_m16(Reg::R8, Reg::Rbp, OFF_AR + (sreg as i32) * 2);
    a.movzx_r32_m16(Reg::R9, Reg::Rbp, OFF_AR + 6);
    emit_read_dmem(a, Reg::R10, Reg::R8, bail); // v0 in R10
    // is_same_mem_area(ar_s, ar_3): (ar_s >> 10) == (ar_3 >> 10)
    let l_diff_area = a.new_label();
    let l_v1_done = a.new_label();
    a.mov_rr32(Reg::Rax, Reg::R8);
    a.xor_rr32(Reg::Rax, Reg::R9);
    a.test_ri32(Reg::Rax, 0xfc00);
    a.jcc(Cc::Ne, l_diff_area);
    a.mov_rr32(Reg::R11, Reg::R10); // v1 = v0
    a.jmp(l_v1_done);
    a.bind(l_diff_area);
    emit_read_dmem(a, Reg::R11, Reg::R9, bail);
    a.bind(l_v1_done);

    if use_ix_s {
        emit_increase_ar(a, sreg, sreg, tramp);
    } else {
        emit_inc_ar(a, sreg, tramp, false);
    }
    if use_ix_3 {
        emit_increase_ar(a, DSP_REG_AR3, DSP_REG_AR3, tramp);
    } else {
        emit_inc_ar(a, DSP_REG_AR3, tramp, false);
    }
}

fn emit_ext_post(a: &mut Asm, op: ExtOp, opc: u16, st: &EmitState) {
    let rc = st.reg_cached;
    match op {
        ExtOp::NopExt | ExtOp::Dr | ExtOp::Ir | ExtOp::Nr | ExtOp::S | ExtOp::Sn => {}
        ExtOp::Mv => {
            let idx = ((opc >> 2) & 0x3) as usize;
            if rc {
                emit_write_ax_lane_rbx(a, idx, Reg::R10);
            } else {
                a.mov_mr16(Reg::Rbp, OFF_AX_L + (idx as i32) * 2, Reg::R10);
            }
        }
        ExtOp::L | ExtOp::Ln => {
            let dreg_off = ((opc >> 3) & 0x7) as usize;
            if dreg_off < 4 {
                if rc {
                    emit_write_ax_lane_rbx(a, dreg_off, Reg::R10);
                } else {
                    a.mov_mr16(Reg::Rbp, OFF_AX_L + (dreg_off as i32) * 2, Reg::R10);
                }
            } else if dreg_off < 6 {
                let acc_idx = dreg_off - 4;
                if rc {
                    let ac_reg = if acc_idx == 0 { Reg::Rsi } else { Reg::Rdi };
                    a.and_ri64(ac_reg, !0xffff);
                    a.or_rr64(ac_reg, Reg::R10);
                } else {
                    a.mov_mr16(Reg::Rbp, OFF_AC + (acc_idx as i32) * 8, Reg::R10);
                }
            } else {
                let acc_idx = dreg_off - 6;
                if rc {
                    let ac_reg = if acc_idx == 0 { Reg::Rsi } else { Reg::Rdi };
                    a.movsx_r64_r16(ac_reg, Reg::R10);
                    a.shl_ri64(ac_reg, 16);
                } else if st.fast_loop {
                    a.movsx_r64_r16(Reg::Rax, Reg::R10);
                    a.shl_ri64(Reg::Rax, 16);
                    a.mov_mr64(Reg::Rbp, OFF_AC + (acc_idx as i32) * 8, Reg::Rax);
                } else {
                    let l_40 = a.new_label();
                    let l_done = a.new_label();
                    a.test_mi16(Reg::Rbp, OFF_SR, SR_40_MODE_BIT);
                    a.jcc(Cc::Ne, l_40);
                    a.mov_mr16(Reg::Rbp, OFF_AC + (acc_idx as i32) * 8 + 2, Reg::R10);
                    a.jmp(l_done);
                    a.bind(l_40);
                    a.movsx_r64_r16(Reg::Rax, Reg::R10);
                    a.shl_ri64(Reg::Rax, 16);
                    a.mov_mr64(Reg::Rbp, OFF_AC + (acc_idx as i32) * 8, Reg::Rax);
                    a.bind(l_done);
                }
            }
        }
        ExtOp::Ls
        | ExtOp::Lsn
        | ExtOp::Lsm
        | ExtOp::Lsnm
        | ExtOp::Sl
        | ExtOp::Sln
        | ExtOp::Slm
        | ExtOp::Slnm => {
            let idx = ((opc >> 4) & 0x3) as usize;
            if rc {
                emit_write_ax_lane_rbx(a, idx, Reg::R10);
            } else {
                a.mov_mr16(Reg::Rbp, OFF_AX_L + (idx as i32) * 2, Reg::R10);
            }
        }
        ExtOp::Ld | ExtOp::Ldn | ExtOp::Ldm | ExtOp::Ldnm => {
            let d0 = (opc >> 5) & 0x1;
            let d1 = (opc >> 4) & 0x1;
            if rc {
                let lane0 = if d0 == 0 { 0 } else { 2 };
                let lane1 = if d1 == 0 { 1 } else { 3 };
                emit_write_ax_lane_rbx(a, lane0, Reg::R10);
                emit_write_ax_lane_rbx(a, lane1, Reg::R11);
            } else {
                let off0 = if d0 == 0 { OFF_AX_L } else { OFF_AX_H };
                let off1 = if d1 == 0 { OFF_AX_L + 2 } else { OFF_AX_H + 2 };
                a.mov_mr16(Reg::Rbp, off0, Reg::R10);
                a.mov_mr16(Reg::Rbp, off1, Reg::R11);
            }
        }
        ExtOp::Ldax | ExtOp::Ldaxn | ExtOp::Ldaxm | ExtOp::Ldaxnm => {
            let rreg = ((opc >> 4) & 0x1) as usize;
            if rc {
                // Pack (R10 << 16) | R11 directly into low or high 32 bits of RBX!
                a.shl_ri32(Reg::R10, 16);
                a.or_rr32(Reg::R10, Reg::R11);
                if rreg == 0 {
                    a.shr_ri64(Reg::Rbx, 32);
                    a.shl_ri64(Reg::Rbx, 32);
                    a.or_rr64(Reg::Rbx, Reg::R10);
                } else {
                    a.shl_ri64(Reg::R10, 32);
                    a.mov_rr32(Reg::Rbx, Reg::Rbx); // zero-extend low 32 bits
                    a.or_rr64(Reg::Rbx, Reg::R10);
                }
            } else {
                a.mov_mr16(Reg::Rbp, OFF_AX_H + (rreg as i32) * 2, Reg::R10);
                a.mov_mr16(Reg::Rbp, OFF_AX_L + (rreg as i32) * 2, Reg::R11);
            }
        }
    }
}

// ============================================================================
// Main Opcodes
// ============================================================================

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn emit_main(
    a: &mut Asm,
    dsp: &DspLle,
    _pc: u16,
    next_pc: u16,
    inst: DecodedInst,
    skip_sr: bool,
    tramp: &Trampolines,
    bail_lbl: Option<Label>,
    st: &mut EmitState,
) {
    let opc = inst.opc;
    let imm = inst.imm;
    let fast = st.fast_loop;
    let rc = st.reg_cached;

    match inst.main {
        MainOp::Nop | MainOp::Nx => {}
        MainOp::Dar => {
            let r = usize::from(opc & 0x3);
            if fast {
                st.ar_delta[r] -= 1;
            } else {
                emit_dec_ar(a, r, tramp, false);
            }
        }
        MainOp::Iar => {
            let r = usize::from(opc & 0x3);
            if fast {
                st.ar_delta[r] += 1;
            } else {
                emit_inc_ar(a, r, tramp, false);
            }
        }
        MainOp::Subarn => emit_decrease_ar(a, usize::from(opc & 0x3), tramp),
        MainOp::Addarn => {
            emit_increase_ar(a, usize::from(opc & 0x3), usize::from((opc >> 2) & 0x3), tramp);
        }
        MainOp::Sbclr => {
            let bit = (opc & 0x7) + 6;
            a.and_mi16(Reg::Rbp, OFF_SR, !(1u16 << bit));
        }
        MainOp::Sbset => {
            let bit = (opc & 0x7) + 6;
            a.or_mi16(Reg::Rbp, OFF_SR, 1u16 << bit);
        }
        MainOp::Srbith => match (opc >> 8) & 0x7 {
            2 => a.and_mi16(Reg::Rbp, OFF_SR, !SR_MUL_MODIFY),
            3 => a.or_mi16(Reg::Rbp, OFF_SR, SR_MUL_MODIFY),
            4 => a.and_mi16(Reg::Rbp, OFF_SR, !SR_MUL_UNSIGNED),
            5 => a.or_mi16(Reg::Rbp, OFF_SR, SR_MUL_UNSIGNED),
            6 => a.and_mi16(Reg::Rbp, OFF_SR, !SR_40_MODE_BIT),
            7 => a.or_mi16(Reg::Rbp, OFF_SR, SR_40_MODE_BIT),
            _ => {}
        },

        // --- Branches / Calls / Returns / Hardware Loops ---
        MainOp::Jcc => {
            let cond = opc & 0x0f;
            if cond == 0x0f {
                a.mov_mi16(Reg::Rbp, OFF_PC, imm);
            } else {
                let l_nt = a.new_label();
                a.mov_mi16(Reg::Rbp, OFF_PC, next_pc);
                a.mov_ri32(Reg::Rcx, u32::from(cond));
                a.call_buf_offset(tramp.h_check_cond);
                a.jcc(Cc::E, l_nt);
                a.mov_mi16(Reg::Rbp, OFF_PC, imm);
                a.bind(l_nt);
            }
        }
        MainOp::Jmprcc => {
            let cond = opc & 0x0f;
            let reg = usize::from((opc >> 5) & 0x7);
            let l_nt = a.new_label();
            a.mov_mi16(Reg::Rbp, OFF_PC, next_pc);
            if cond != 0x0f {
                a.mov_ri32(Reg::Rcx, u32::from(cond));
                a.call_buf_offset(tramp.h_check_cond);
                a.jcc(Cc::E, l_nt);
            }
            emit_read_reg_const(a, Reg::Rax, reg, fast);
            a.mov_mr16(Reg::Rbp, OFF_PC, Reg::Rax);
            a.bind(l_nt);
        }
        MainOp::Call => {
            let cond = opc & 0x0f;
            let l_nt = a.new_label();
            a.mov_mi16(Reg::Rbp, OFF_PC, next_pc);
            if cond != 0x0f {
                a.mov_ri32(Reg::Rcx, u32::from(cond));
                a.call_buf_offset(tramp.h_check_cond);
                a.jcc(Cc::E, l_nt);
            }
            a.mov_ri32(Reg::Rcx, 0);
            a.mov_ri32(Reg::Rdx, u32::from(next_pc));
            a.call_buf_offset(tramp.h_push_stack);
            a.mov_mi16(Reg::Rbp, OFF_PC, imm);
            a.bind(l_nt);
        }
        MainOp::Callr => {
            let cond = opc & 0x0f;
            let reg = usize::from((opc >> 5) & 0x7);
            let l_nt = a.new_label();
            a.mov_mi16(Reg::Rbp, OFF_PC, next_pc);
            if cond != 0x0f {
                a.mov_ri32(Reg::Rcx, u32::from(cond));
                a.call_buf_offset(tramp.h_check_cond);
                a.jcc(Cc::E, l_nt);
            }
            emit_read_reg_const(a, Reg::R8, reg, fast);
            a.mov_ri32(Reg::Rcx, 0);
            a.mov_ri32(Reg::Rdx, u32::from(next_pc));
            a.call_buf_offset(tramp.h_push_stack);
            a.mov_mr16(Reg::Rbp, OFF_PC, Reg::R8);
            a.bind(l_nt);
        }
        MainOp::Ret => {
            let cond = opc & 0x0f;
            let l_nt = a.new_label();
            a.mov_mi16(Reg::Rbp, OFF_PC, next_pc);
            if cond != 0x0f {
                a.mov_ri32(Reg::Rcx, u32::from(cond));
                a.call_buf_offset(tramp.h_check_cond);
                a.jcc(Cc::E, l_nt);
            }
            a.mov_ri32(Reg::Rcx, 0);
            a.call_buf_offset(tramp.h_pop_stack);
            a.mov_mr16(Reg::Rbp, OFF_PC, Reg::Rax);
            a.bind(l_nt);
        }
        MainOp::Ifcc => {
            let cond = opc & 0x0f;
            let skipped_inst = dsp.decoded_inst(next_pc);
            let skip_pc = next_pc.wrapping_add(u16::from(skipped_inst.size));
            let l_exec = a.new_label();
            a.mov_mi16(Reg::Rbp, OFF_PC, next_pc);
            if cond != 0x0f {
                a.mov_ri32(Reg::Rcx, u32::from(cond));
                a.call_buf_offset(tramp.h_check_cond);
                a.jcc(Cc::Ne, l_exec);
                a.mov_mi16(Reg::Rbp, OFF_PC, skip_pc);
                a.bind(l_exec);
            }
        }
        MainOp::Loop | MainOp::Loopi => {
            let skipped_inst = dsp.decoded_inst(next_pc);
            let skip_pc = next_pc.wrapping_add(u16::from(skipped_inst.size));
            let l_zero = a.new_label();
            let l_done = a.new_label();
            if inst.main == MainOp::Loop {
                let reg = usize::from(opc & 0x1f);
                emit_read_reg_const(a, Reg::R8, reg, fast);
            } else {
                a.mov_ri32(Reg::R8, u32::from(opc & 0xff));
            }
            a.test_rr32(Reg::R8, Reg::R8);
            a.jcc(Cc::E, l_zero);
            a.mov_ri32(Reg::Rcx, 0);
            a.mov_ri32(Reg::Rdx, u32::from(next_pc));
            a.call_buf_offset(tramp.h_push_stack);
            a.mov_ri32(Reg::Rcx, 2);
            a.mov_ri32(Reg::Rdx, u32::from(next_pc));
            a.call_buf_offset(tramp.h_push_stack);
            a.mov_ri32(Reg::Rcx, 3);
            a.mov_rr32(Reg::Rdx, Reg::R8);
            a.call_buf_offset(tramp.h_push_stack);
            a.mov_mi16(Reg::Rbp, OFF_PC, next_pc);
            a.jmp(l_done);
            a.bind(l_zero);
            a.mov_mi16(Reg::Rbp, OFF_PC, skip_pc);
            a.bind(l_done);
        }
        MainOp::Bloop | MainOp::Bloopi => {
            let end_inst = dsp.decoded_inst(imm);
            let skip_pc = imm.wrapping_add(u16::from(end_inst.size));
            let l_zero = a.new_label();
            let l_done = a.new_label();
            if inst.main == MainOp::Bloop {
                let reg = usize::from(opc & 0x1f);
                emit_read_reg_const(a, Reg::R8, reg, fast);
            } else {
                a.mov_ri32(Reg::R8, u32::from(opc & 0xff));
            }
            a.test_rr32(Reg::R8, Reg::R8);
            a.jcc(Cc::E, l_zero);
            a.mov_ri32(Reg::Rcx, 0);
            a.mov_ri32(Reg::Rdx, u32::from(next_pc));
            a.call_buf_offset(tramp.h_push_stack);
            a.mov_ri32(Reg::Rcx, 2);
            a.mov_ri32(Reg::Rdx, u32::from(imm));
            a.call_buf_offset(tramp.h_push_stack);
            a.mov_ri32(Reg::Rcx, 3);
            a.mov_rr32(Reg::Rdx, Reg::R8);
            a.call_buf_offset(tramp.h_push_stack);
            a.mov_mi16(Reg::Rbp, OFF_PC, next_pc);
            a.jmp(l_done);
            a.bind(l_zero);
            a.mov_mi16(Reg::Rbp, OFF_PC, skip_pc);
            a.bind(l_done);
        }

        // --- Loads, Stores, Register Moves (inline constant-register paths!) ---
        MainOp::Lri => {
            let reg = usize::from(opc & 0x1f);
            emit_write_reg_const_imm(a, reg, imm, fast);
        }
        MainOp::Lris => {
            let reg = usize::from((opc >> 8) & 0x7) + DSP_REG_AXL0;
            let val = ((opc as u8) as i8) as u16;
            emit_write_reg_const_imm(a, reg, val, fast);
        }
        MainOp::Lr => {
            let bail = bail_lbl.expect("Lr bail");
            let reg = usize::from(opc & 0x1f);
            a.mov_ri32(Reg::R8, u32::from(imm));
            emit_read_dmem(a, Reg::Rdx, Reg::R8, bail);
            emit_write_reg_const(a, reg, Reg::Rdx, fast);
        }
        MainOp::Sr => {
            let bail = bail_lbl.expect("Sr bail");
            let reg = usize::from(opc & 0x1f);
            a.mov_ri32(Reg::R8, u32::from(imm));
            a.cmp_ri32(Reg::R8, 0xf000);
            a.jcc(Cc::Ae, bail);
            emit_read_reg_const(a, Reg::Rax, reg, fast);
            emit_write_dmem(a, Reg::R8, Reg::Rax, bail);
        }
        MainOp::Mrr => {
            let sreg = usize::from(opc & 0x1f);
            let dreg = usize::from((opc >> 5) & 0x1f);
            emit_read_reg_const(a, Reg::Rdx, sreg, fast);
            emit_write_reg_const(a, dreg, Reg::Rdx, fast);
        }
        MainOp::Lrr | MainOp::Lrrd | MainOp::Lrri | MainOp::Lrrn => {
            let bail = bail_lbl.expect("Lrr* bail");
            let sreg = usize::from((opc >> 5) & 0x3);
            let dreg = usize::from(opc & 0x1f);
            a.movzx_r32_m16(Reg::R8, Reg::Rbp, OFF_AR + (sreg as i32) * 2);
            emit_read_dmem(a, Reg::Rdx, Reg::R8, bail);
            emit_write_reg_const(a, dreg, Reg::Rdx, fast);
            match inst.main {
                MainOp::Lrrd => emit_dec_ar(a, sreg, tramp, fast),
                MainOp::Lrri => emit_inc_ar(a, sreg, tramp, fast),
                MainOp::Lrrn => emit_increase_ar(a, sreg, sreg, tramp),
                _ => {}
            }
        }
        MainOp::Srr | MainOp::Srrd | MainOp::Srri | MainOp::Srrn => {
            let bail = bail_lbl.expect("Srr* bail");
            let dreg = usize::from((opc >> 5) & 0x3);
            let sreg = usize::from(opc & 0x1f);
            a.movzx_r32_m16(Reg::R8, Reg::Rbp, OFF_AR + (dreg as i32) * 2);
            a.cmp_ri32(Reg::R8, 0xf000);
            a.jcc(Cc::Ae, bail);
            emit_read_reg_const(a, Reg::Rax, sreg, fast);
            emit_write_dmem(a, Reg::R8, Reg::Rax, bail);
            match inst.main {
                MainOp::Srrd => emit_dec_ar(a, dreg, tramp, fast),
                MainOp::Srri => emit_inc_ar(a, dreg, tramp, fast),
                MainOp::Srrn => emit_increase_ar(a, dreg, dreg, tramp),
                _ => {}
            }
        }
        MainOp::Lrs => {
            let bail = bail_lbl.expect("Lrs bail");
            let reg = usize::from((opc >> 8) & 0x7) + 0x18;
            a.movzx_r32_m16(Reg::R8, Reg::Rbp, OFF_CR);
            a.shl_ri32(Reg::R8, 8);
            a.or_ri32(Reg::R8, i32::from(opc & 0xff));
            emit_read_dmem(a, Reg::Rdx, Reg::R8, bail);
            emit_write_reg_const(a, reg, Reg::Rdx, fast);
        }
        MainOp::Srsh => {
            let bail = bail_lbl.expect("Srsh bail");
            let reg = usize::from((opc >> 8) & 0x1) + DSP_REG_ACH0;
            a.movzx_r32_m16(Reg::R8, Reg::Rbp, OFF_CR);
            a.shl_ri32(Reg::R8, 8);
            a.or_ri32(Reg::R8, i32::from(opc & 0xff));
            a.cmp_ri32(Reg::R8, 0xf000);
            a.jcc(Cc::Ae, bail);
            emit_read_reg_const(a, Reg::Rax, reg, fast);
            emit_write_dmem(a, Reg::R8, Reg::Rax, bail);
        }
        MainOp::Srs => {
            let bail = bail_lbl.expect("Srs bail");
            let reg = usize::from((opc >> 8) & 0x3) + DSP_REG_ACL0;
            a.movzx_r32_m16(Reg::R8, Reg::Rbp, OFF_CR);
            a.shl_ri32(Reg::R8, 8);
            a.or_ri32(Reg::R8, i32::from(opc & 0xff));
            a.cmp_ri32(Reg::R8, 0xf000);
            a.jcc(Cc::Ae, bail);
            emit_read_reg_const(a, Reg::Rax, reg, fast);
            emit_write_dmem(a, Reg::R8, Reg::Rax, bail);
        }

        // --- Shifts ---
        MainOp::Lsl | MainOp::Asl => {
            let reg = usize::from((opc >> 8) & 0x1);
            let shift = (opc & 0x3f) as u8;
            emit_load_ac(a, Reg::Rax, reg, rc);
            a.shl_ri64(Reg::Rax, shift);
            a.shl_ri64(Reg::Rax, 24);
            a.sar_ri64(Reg::Rax, 24);
            emit_store_ac(a, reg, Reg::Rax, rc);
            if !skip_sr {
                a.xor_rr32(Reg::Rdx, Reg::Rdx);
                a.call_buf_offset(tramp.h_update_sr64);
            }
        }
        MainOp::Lsr => {
            let reg = usize::from((opc >> 8) & 0x1);
            let shift = if (opc & 0x3f) == 0 { 0 } else { (0x40 - (opc & 0x3f)) as u8 };
            emit_load_ac(a, Reg::Rax, reg, rc);
            a.shl_ri64(Reg::Rax, 24);
            a.shr_ri64(Reg::Rax, 24);
            a.shr_ri64(Reg::Rax, shift);
            a.shl_ri64(Reg::Rax, 24);
            a.sar_ri64(Reg::Rax, 24);
            emit_store_ac(a, reg, Reg::Rax, rc);
            if !skip_sr {
                a.xor_rr32(Reg::Rdx, Reg::Rdx);
                a.call_buf_offset(tramp.h_update_sr64);
            }
        }
        MainOp::Asr => {
            let reg = usize::from((opc >> 8) & 0x1);
            let shift = if (opc & 0x3f) == 0 { 0 } else { (0x40 - (opc & 0x3f)) as u8 };
            emit_load_ac(a, Reg::Rax, reg, rc);
            a.sar_ri64(Reg::Rax, shift);
            a.shl_ri64(Reg::Rax, 24);
            a.sar_ri64(Reg::Rax, 24);
            emit_store_ac(a, reg, Reg::Rax, rc);
            if !skip_sr {
                a.xor_rr32(Reg::Rdx, Reg::Rdx);
                a.call_buf_offset(tramp.h_update_sr64);
            }
        }
        MainOp::Lsl16 => {
            let reg = usize::from((opc >> 8) & 0x1);
            emit_load_ac(a, Reg::Rax, reg, rc);
            a.shl_ri64(Reg::Rax, 16);
            a.shl_ri64(Reg::Rax, 24);
            a.sar_ri64(Reg::Rax, 24);
            emit_store_ac(a, reg, Reg::Rax, rc);
            if !skip_sr {
                a.xor_rr32(Reg::Rdx, Reg::Rdx);
                a.call_buf_offset(tramp.h_update_sr64);
            }
        }
        MainOp::Lsr16 => {
            let reg = usize::from((opc >> 8) & 0x1);
            emit_load_ac(a, Reg::Rax, reg, rc);
            a.shl_ri64(Reg::Rax, 24);
            a.shr_ri64(Reg::Rax, 40);
            emit_store_ac(a, reg, Reg::Rax, rc);
            if !skip_sr {
                a.xor_rr32(Reg::Rdx, Reg::Rdx);
                a.call_buf_offset(tramp.h_update_sr64);
            }
        }
        MainOp::Asr16 => {
            let reg = usize::from((opc >> 11) & 0x1);
            emit_load_ac(a, Reg::Rax, reg, rc);
            a.sar_ri64(Reg::Rax, 16);
            emit_store_ac(a, reg, Reg::Rax, rc);
            if !skip_sr {
                a.xor_rr32(Reg::Rdx, Reg::Rdx);
                a.call_buf_offset(tramp.h_update_sr64);
            }
        }
        MainOp::Lsrn | MainOp::Asrn => {
            a.mov_rm64(Reg::Rax, Reg::Rbp, OFF_AC);
            a.movzx_r32_m16(Reg::Rcx, Reg::Rbp, OFF_AC + 10); // ac_m(1)
            emit_7bit_shift(a, inst.main == MainOp::Asrn, true);
            a.mov_mr64(Reg::Rbp, OFF_AC, Reg::Rax);
            if !skip_sr {
                a.xor_rr32(Reg::Rdx, Reg::Rdx);
                a.call_buf_offset(tramp.h_update_sr64);
            }
        }
        MainOp::Lsrnrx | MainOp::Asrnrx => {
            let dreg = usize::from((opc >> 8) & 0x1);
            let sreg = usize::from((opc >> 9) & 0x1);
            a.mov_rm64(Reg::Rax, Reg::Rbp, OFF_AC + (dreg as i32) * 8);
            a.movzx_r32_m16(Reg::Rcx, Reg::Rbp, OFF_AX_H + (sreg as i32) * 2);
            emit_7bit_shift(a, inst.main == MainOp::Asrnrx, false);
            a.mov_mr64(Reg::Rbp, OFF_AC + (dreg as i32) * 8, Reg::Rax);
            if !skip_sr {
                a.xor_rr32(Reg::Rdx, Reg::Rdx);
                a.call_buf_offset(tramp.h_update_sr64);
            }
        }
        MainOp::Lsrnr | MainOp::Asrnr => {
            let dreg = usize::from((opc >> 8) & 0x1);
            a.mov_rm64(Reg::Rax, Reg::Rbp, OFF_AC + (dreg as i32) * 8);
            a.movzx_r32_m16(Reg::Rcx, Reg::Rbp, OFF_AC + ((1 - dreg) as i32) * 8 + 2);
            emit_7bit_shift(a, inst.main == MainOp::Asrnr, false);
            a.mov_mr64(Reg::Rbp, OFF_AC + (dreg as i32) * 8, Reg::Rax);
            if !skip_sr {
                a.xor_rr32(Reg::Rdx, Reg::Rdx);
                a.call_buf_offset(tramp.h_update_sr64);
            }
        }

        // --- Bitwise & Logic-Zero Ops ---
        MainOp::Andr | MainOp::Orr | MainOp::Xorr => {
            let dreg = usize::from((opc >> 8) & 0x1);
            let sreg = usize::from((opc >> 9) & 0x1);
            a.movzx_r32_m16(Reg::Rax, Reg::Rbp, OFF_AC + (dreg as i32) * 8 + 2);
            a.movzx_r32_m16(Reg::Rcx, Reg::Rbp, OFF_AX_H + (sreg as i32) * 2);
            match inst.main {
                MainOp::Andr => a.and_rr32(Reg::Rax, Reg::Rcx),
                MainOp::Orr => a.or_rr32(Reg::Rax, Reg::Rcx),
                _ => a.xor_rr32(Reg::Rax, Reg::Rcx),
            }
            a.mov_mr16(Reg::Rbp, OFF_AC + (dreg as i32) * 8 + 2, Reg::Rax);
            if !skip_sr {
                emit_update_sr16_ac(a, dreg, tramp);
            }
        }
        MainOp::Andc | MainOp::Orc | MainOp::Xorc | MainOp::Notc => {
            let dreg = usize::from((opc >> 8) & 0x1);
            a.movzx_r32_m16(Reg::Rax, Reg::Rbp, OFF_AC + (dreg as i32) * 8 + 2);
            if inst.main == MainOp::Notc {
                a.xor_ri32(Reg::Rax, 0xffff);
            } else {
                a.movzx_r32_m16(Reg::Rcx, Reg::Rbp, OFF_AC + ((1 - dreg) as i32) * 8 + 2);
                match inst.main {
                    MainOp::Andc => a.and_rr32(Reg::Rax, Reg::Rcx),
                    MainOp::Orc => a.or_rr32(Reg::Rax, Reg::Rcx),
                    _ => a.xor_rr32(Reg::Rax, Reg::Rcx),
                }
            }
            a.mov_mr16(Reg::Rbp, OFF_AC + (dreg as i32) * 8 + 2, Reg::Rax);
            if !skip_sr {
                emit_update_sr16_ac(a, dreg, tramp);
            }
        }
        MainOp::Andi | MainOp::Ori | MainOp::Xori => {
            let dreg = usize::from((opc >> 8) & 0x1);
            a.movzx_r32_m16(Reg::Rax, Reg::Rbp, OFF_AC + (dreg as i32) * 8 + 2);
            match inst.main {
                MainOp::Andi => a.and_ri32(Reg::Rax, i32::from(imm)),
                MainOp::Ori => a.or_ri32(Reg::Rax, i32::from(imm)),
                _ => a.xor_ri32(Reg::Rax, i32::from(imm)),
            }
            a.mov_mr16(Reg::Rbp, OFF_AC + (dreg as i32) * 8 + 2, Reg::Rax);
            if !skip_sr {
                emit_update_sr16_ac(a, dreg, tramp);
            }
        }
        MainOp::Andf | MainOp::Andcf => {
            let reg = usize::from((opc >> 8) & 0x1);
            let l_clear = a.new_label();
            let l_done = a.new_label();
            a.movzx_r32_m16(Reg::Rax, Reg::Rbp, OFF_AC + (reg as i32) * 8 + 2);
            a.and_ri32(Reg::Rax, i32::from(imm));
            if inst.main == MainOp::Andf {
                a.test_rr32(Reg::Rax, Reg::Rax);
            } else {
                a.cmp_ri32(Reg::Rax, i32::from(imm));
            }
            a.jcc(Cc::Ne, l_clear);
            a.or_mi16(Reg::Rbp, OFF_SR, SR_LOGIC_ZERO);
            a.jmp(l_done);
            a.bind(l_clear);
            a.and_mi16(Reg::Rbp, OFF_SR, !SR_LOGIC_ZERO);
            a.bind(l_done);
        }

        // --- 40-bit Accumulator ALU, Compares, Tests, Moves ---
        MainOp::Clr => {
            let reg = usize::from((opc >> 11) & 0x1);
            a.xor_rr32(Reg::Rax, Reg::Rax);
            emit_store_ac(a, reg, Reg::Rax, rc);
            if !skip_sr {
                a.xor_rr32(Reg::Rdx, Reg::Rdx);
                a.call_buf_offset(tramp.h_update_sr64);
            }
        }
        MainOp::Clrl => {
            let reg = usize::from((opc >> 8) & 0x1);
            emit_load_ac(a, Reg::R8, reg, rc);
            emit_round_long_acc(a, Reg::Rax, Reg::R8, Reg::Rcx);
            emit_store_ac(a, reg, Reg::Rax, rc);
            if !skip_sr {
                a.xor_rr32(Reg::Rdx, Reg::Rdx);
                a.call_buf_offset(tramp.h_update_sr64);
            }
        }
        MainOp::Mov => {
            let dreg = usize::from((opc >> 8) & 0x1);
            emit_load_ac(a, Reg::Rax, 1 - dreg, rc);
            emit_store_ac(a, dreg, Reg::Rax, rc);
            if !skip_sr {
                a.xor_rr32(Reg::Rdx, Reg::Rdx);
                a.call_buf_offset(tramp.h_update_sr64);
            }
        }
        MainOp::Movr => {
            let areg = usize::from((opc >> 8) & 0x1);
            let sreg = usize::from((opc >> 9) & 0x3);
            emit_read_ax_signed(a, Reg::Rax, sreg, rc);
            a.shl_ri64(Reg::Rax, 16);
            emit_store_ac(a, areg, Reg::Rax, rc);
            if !skip_sr {
                a.xor_rr32(Reg::Rdx, Reg::Rdx);
                a.call_buf_offset(tramp.h_update_sr64);
            }
        }
        MainOp::Movax => {
            let dreg = usize::from((opc >> 8) & 0x1);
            let sreg = usize::from((opc >> 9) & 0x1);
            emit_get_long_ax(a, Reg::Rax, sreg, Reg::Rcx, rc);
            emit_store_ac(a, dreg, Reg::Rax, rc);
            if !skip_sr {
                a.xor_rr32(Reg::Rdx, Reg::Rdx);
                a.call_buf_offset(tramp.h_update_sr64);
            }
        }
        MainOp::Movp => {
            emit_ensure_prod_sext(a, st);
            let dreg = usize::from((opc >> 8) & 0x1);
            a.mov_rr64(Reg::Rax, Reg::R15);
            emit_store_ac(a, dreg, Reg::Rax, rc);
            if !skip_sr {
                a.xor_rr32(Reg::Rdx, Reg::Rdx);
                a.call_buf_offset(tramp.h_update_sr64);
            }
        }
        MainOp::Movnp => {
            emit_ensure_prod_sext(a, st);
            let dreg = usize::from((opc >> 8) & 0x1);
            a.mov_rr64(Reg::Rax, Reg::R15);
            a.neg_r64(Reg::Rax);
            a.shl_ri64(Reg::Rax, 24);
            a.sar_ri64(Reg::Rax, 24);
            emit_store_ac(a, dreg, Reg::Rax, rc);
            if !skip_sr {
                a.xor_rr32(Reg::Rdx, Reg::Rdx);
                a.call_buf_offset(tramp.h_update_sr64);
            }
        }
        MainOp::Movpz => {
            emit_ensure_prod_sext(a, st);
            let dreg = usize::from((opc >> 8) & 0x1);
            emit_round_long_acc(a, Reg::Rax, Reg::R15, Reg::Rcx);
            emit_store_ac(a, dreg, Reg::Rax, rc);
            if !skip_sr {
                a.xor_rr32(Reg::Rdx, Reg::Rdx);
                a.call_buf_offset(tramp.h_update_sr64);
            }
        }
        MainOp::Abs => {
            let dreg = usize::from((opc >> 11) & 0x1);
            emit_load_ac(a, Reg::Rax, dreg, rc);
            a.mov_rr64(Reg::Rcx, Reg::Rax);
            a.neg_r64(Reg::Rcx);
            a.test_rr64(Reg::Rax, Reg::Rax);
            a.cmov_rr64(Cc::S, Reg::Rax, Reg::Rcx);
            a.shl_ri64(Reg::Rax, 24);
            a.sar_ri64(Reg::Rax, 24);
            emit_store_ac(a, dreg, Reg::Rax, rc);
            if !skip_sr {
                a.xor_rr32(Reg::Rdx, Reg::Rdx);
                a.call_buf_offset(tramp.h_update_sr64);
            }
        }
        MainOp::Neg => {
            let dreg = usize::from((opc >> 8) & 0x1);
            a.xor_rr32(Reg::R8, Reg::R8);
            emit_load_ac(a, Reg::R9, dreg, rc);
            a.mov_rr64(Reg::Rax, Reg::R9);
            a.neg_r64(Reg::Rax);
            a.shl_ri64(Reg::Rax, 24);
            a.sar_ri64(Reg::Rax, 24);
            emit_store_ac(a, dreg, Reg::Rax, rc);
            emit_update_sr64_sub(a, tramp, skip_sr);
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
            let dreg = usize::from((opc >> 8) & 0x1);
            emit_load_ac(a, Reg::R8, dreg, rc);
            match inst.main {
                MainOp::Add => emit_load_ac(a, Reg::R9, 1 - dreg, rc),
                MainOp::Addr => {
                    let sreg = usize::from((opc >> 9) & 0x3);
                    emit_read_ax_signed(a, Reg::R9, sreg, rc);
                    a.shl_ri64(Reg::R9, 16);
                }
                MainOp::Addax => {
                    emit_get_long_ax(a, Reg::R9, usize::from((opc >> 9) & 0x1), Reg::Rcx, rc)
                }
                MainOp::Addaxl => {
                    let sreg = usize::from((opc >> 9) & 0x1);
                    emit_read_ax_l_unsigned(a, Reg::R9, sreg, rc);
                }
                MainOp::Addp => {
                    emit_ensure_prod_sext(a, st);
                    a.mov_rr64(Reg::R9, Reg::R15);
                }
                MainOp::Addi => a.mov_ri64(Reg::R9, (i64::from(imm as i16) << 16) as u64),
                MainOp::Addis => {
                    a.mov_ri64(Reg::R9, (i64::from((opc as u8) as i8) << 16) as u64);
                }
                MainOp::Inc => a.mov_ri32(Reg::R9, 1),
                MainOp::Incm => a.mov_ri32(Reg::R9, 0x1_0000),
                _ => unreachable!(),
            }
            a.mov_rr64(Reg::Rax, Reg::R8);
            a.add_rr64(Reg::Rax, Reg::R9);
            a.shl_ri64(Reg::Rax, 24);
            a.sar_ri64(Reg::Rax, 24);
            emit_store_ac(a, dreg, Reg::Rax, rc);
            emit_update_sr64_add(a, tramp, skip_sr);
        }
        MainOp::Sub | MainOp::Subr | MainOp::Subax | MainOp::Subp | MainOp::Dec | MainOp::Decm => {
            let dreg = usize::from((opc >> 8) & 0x1);
            emit_load_ac(a, Reg::R8, dreg, rc);
            match inst.main {
                MainOp::Sub => emit_load_ac(a, Reg::R9, 1 - dreg, rc),
                MainOp::Subr => {
                    let sreg = usize::from((opc >> 9) & 0x3);
                    emit_read_ax_signed(a, Reg::R9, sreg, rc);
                    a.shl_ri64(Reg::R9, 16);
                }
                MainOp::Subax => {
                    emit_get_long_ax(a, Reg::R9, usize::from((opc >> 9) & 0x1), Reg::Rcx, rc)
                }
                MainOp::Subp => {
                    emit_ensure_prod_sext(a, st);
                    a.mov_rr64(Reg::R9, Reg::R15);
                }
                MainOp::Dec => a.mov_ri32(Reg::R9, 1),
                MainOp::Decm => a.mov_ri32(Reg::R9, 0x1_0000),
                _ => unreachable!(),
            }
            a.mov_rr64(Reg::Rax, Reg::R8);
            a.sub_rr64(Reg::Rax, Reg::R9);
            a.shl_ri64(Reg::Rax, 24);
            a.sar_ri64(Reg::Rax, 24);
            emit_store_ac(a, dreg, Reg::Rax, rc);
            emit_update_sr64_sub(a, tramp, skip_sr);
        }
        MainOp::Addpaxz => {
            emit_ensure_prod_sext(a, st);
            let dreg = usize::from((opc >> 8) & 0x1);
            let sreg = usize::from((opc >> 9) & 0x1);
            emit_round_long_acc(a, Reg::R8, Reg::R15, Reg::Rcx);
            emit_get_long_ax(a, Reg::R9, sreg, Reg::Rcx, rc);
            a.and_ri64(Reg::R9, !0xffff);
            a.mov_rr64(Reg::Rax, Reg::R8);
            a.add_rr64(Reg::Rax, Reg::R9);
            a.shl_ri64(Reg::Rax, 24);
            a.sar_ri64(Reg::Rax, 24);
            emit_store_ac(a, dreg, Reg::Rax, rc);
            if !skip_sr {
                a.xor_rr32(Reg::Rdx, Reg::Rdx);
                a.mov_ri32(Reg::Rcx, u32::from(SR_CARRY));
                a.cmp_rr64(Reg::R15, Reg::Rax);
                a.cmov_rr32(Cc::A, Reg::Rdx, Reg::Rcx);
                a.call_buf_offset(tramp.h_update_sr64);
            }
        }
        MainOp::Cmp | MainOp::Cmpi | MainOp::Cmpis | MainOp::Cmpaxh => {
            match inst.main {
                MainOp::Cmp => {
                    a.mov_rm64(Reg::R8, Reg::Rbp, OFF_AC);
                    a.mov_rm64(Reg::R9, Reg::Rbp, OFF_AC + 8);
                }
                MainOp::Cmpi => {
                    let reg = usize::from((opc >> 8) & 0x1);
                    a.mov_rm64(Reg::R8, Reg::Rbp, OFF_AC + (reg as i32) * 8);
                    a.mov_ri64(Reg::R9, (i64::from(imm as i16) << 16) as u64);
                }
                MainOp::Cmpis => {
                    let reg = usize::from((opc >> 8) & 0x1);
                    a.mov_rm64(Reg::R8, Reg::Rbp, OFF_AC + (reg as i32) * 8);
                    a.mov_ri64(Reg::R9, (i64::from((opc as u8) as i8) << 16) as u64);
                }
                MainOp::Cmpaxh => {
                    let rreg = usize::from((opc >> 12) & 0x1);
                    let sreg = usize::from((opc >> 11) & 0x1);
                    a.mov_rm64(Reg::R8, Reg::Rbp, OFF_AC + (sreg as i32) * 8);
                    a.movsx_r64_m16(Reg::R9, Reg::Rbp, OFF_AX_H + (rreg as i32) * 2);
                    a.shl_ri64(Reg::R9, 16);
                }
                _ => unreachable!(),
            }
            a.mov_rr64(Reg::Rax, Reg::R8);
            a.sub_rr64(Reg::Rax, Reg::R9);
            a.shl_ri64(Reg::Rax, 24);
            a.sar_ri64(Reg::Rax, 24);
            emit_update_sr64_sub(a, tramp, skip_sr);
        }
        MainOp::Tst => {
            let reg = usize::from((opc >> 11) & 0x1);
            if !skip_sr {
                a.mov_rm64(Reg::Rax, Reg::Rbp, OFF_AC + (reg as i32) * 8);
                a.xor_rr32(Reg::Rdx, Reg::Rdx);
                a.call_buf_offset(tramp.h_update_sr64);
            }
        }
        MainOp::Tstprod => {
            if !skip_sr {
                emit_ensure_prod_sext(a, st);
                a.mov_rr64(Reg::Rax, Reg::R15);
                a.xor_rr32(Reg::Rdx, Reg::Rdx);
                a.call_buf_offset(tramp.h_update_sr64);
            }
        }
        MainOp::Tstaxh => {
            if !skip_sr {
                let reg = usize::from((opc >> 8) & 0x1);
                a.movzx_r32_m16(Reg::Rax, Reg::Rbp, OFF_AX_H + (reg as i32) * 2);
                a.xor_rr32(Reg::Rdx, Reg::Rdx);
                a.call_buf_offset(tramp.h_update_sr16);
            }
        }

        // --- Multiplier & MAC Opcodes (hoisted 40-bit `prod` in `R15`, deferred flags!) ---
        MainOp::Clrp => {
            a.xor_rr32(Reg::R15, Reg::R15);
            st.prod_dirty = false;
            st.prod_clrp = ProdClrp::One;
            st.prod_sext_needed = false;
        }
        MainOp::Madd | MainOp::Msub => {
            let sreg = usize::from((opc >> 8) & 0x1);
            emit_read_ax_signed(a, Reg::Rax, sreg, rc);
            emit_read_ax_signed(a, Reg::Rdx, sreg + 2, rc);
            emit_mul_signed_regs(a, Reg::Rax, Reg::Rdx, fast);
            if inst.main == MainOp::Madd {
                a.add_rr64(Reg::R15, Reg::Rax);
            } else {
                a.sub_rr64(Reg::R15, Reg::Rax);
            }
            st.prod_dirty = true;
            st.prod_clrp = ProdClrp::Zero;
            st.prod_sext_needed = true;
        }
        MainOp::Maddc | MainOp::Msubc => {
            let treg = usize::from((opc >> 8) & 0x1);
            let sreg = usize::from((opc >> 9) & 0x1);
            emit_read_ac_m_signed(a, Reg::Rax, sreg, rc);
            emit_read_ax_signed(a, Reg::Rdx, treg + 2, rc);
            emit_mul_signed_regs(a, Reg::Rax, Reg::Rdx, fast);
            if inst.main == MainOp::Maddc {
                a.add_rr64(Reg::R15, Reg::Rax);
            } else {
                a.sub_rr64(Reg::R15, Reg::Rax);
            }
            st.prod_dirty = true;
            st.prod_clrp = ProdClrp::Zero;
            st.prod_sext_needed = true;
        }
        MainOp::Maddx | MainOp::Msubx => {
            let treg = (opc >> 8) & 0x1;
            let sreg = (opc >> 9) & 0x1;
            let lane1 = if sreg == 0 { 0 } else { 2 };
            let lane2 = if treg == 0 { 1 } else { 3 };
            emit_read_ax_signed(a, Reg::Rax, lane1, rc);
            emit_read_ax_signed(a, Reg::Rdx, lane2, rc);
            emit_mul_signed_regs(a, Reg::Rax, Reg::Rdx, fast);
            if inst.main == MainOp::Maddx {
                a.add_rr64(Reg::R15, Reg::Rax);
            } else {
                a.sub_rr64(Reg::R15, Reg::Rax);
            }
            st.prod_dirty = true;
            st.prod_clrp = ProdClrp::Zero;
            st.prod_sext_needed = true;
        }
        MainOp::Mul => {
            let sreg = usize::from((opc >> 11) & 0x1);
            emit_read_ax_signed(a, Reg::Rax, sreg + 2, rc);
            emit_read_ax_signed(a, Reg::Rdx, sreg, rc);
            emit_mul_signed_regs(a, Reg::Rax, Reg::Rdx, fast);
            a.mov_rr64(Reg::R15, Reg::Rax);
            st.prod_dirty = true;
            st.prod_clrp = ProdClrp::Zero;
            st.prod_sext_needed = false;
        }
        MainOp::Mulaxh => {
            emit_read_ax_signed(a, Reg::Rax, 2, rc);
            a.mov_rr64(Reg::Rdx, Reg::Rax);
            emit_mul_signed_regs(a, Reg::Rax, Reg::Rdx, fast);
            a.mov_rr64(Reg::R15, Reg::Rax);
            st.prod_dirty = true;
            st.prod_clrp = ProdClrp::Zero;
            st.prod_sext_needed = false;
        }
        MainOp::Mulc => {
            let treg = usize::from((opc >> 11) & 0x1);
            let sreg = usize::from((opc >> 12) & 0x1);
            emit_read_ac_m_signed(a, Reg::Rax, sreg, rc);
            emit_read_ax_signed(a, Reg::Rdx, treg + 2, rc);
            emit_mul_signed_regs(a, Reg::Rax, Reg::Rdx, fast);
            a.mov_rr64(Reg::R15, Reg::Rax);
            st.prod_dirty = true;
            st.prod_clrp = ProdClrp::Zero;
            st.prod_sext_needed = false;
        }
        MainOp::Mulx => {
            let treg = ((opc >> 11) & 0x1) as u8;
            let sreg = ((opc >> 12) & 0x1) as u8;
            emit_mulx(a, sreg, treg, fast, rc);
            a.mov_rr64(Reg::R15, Reg::Rax);
            st.prod_dirty = true;
            st.prod_clrp = ProdClrp::Zero;
            st.prod_sext_needed = false;
        }
        MainOp::Mulmvz | MainOp::Mulac | MainOp::Mulmv => {
            emit_ensure_prod_sext(a, st);
            let rreg = usize::from((opc >> 8) & 0x1);
            let sreg = usize::from((opc >> 11) & 0x1);
            match inst.main {
                MainOp::Mulmvz => emit_round_long_acc(a, Reg::R8, Reg::R15, Reg::Rcx),
                MainOp::Mulac => {
                    emit_load_ac(a, Reg::R8, rreg, rc);
                    a.add_rr64(Reg::R8, Reg::R15);
                    a.shl_ri64(Reg::R8, 24);
                    a.sar_ri64(Reg::R8, 24);
                }
                _ => a.mov_rr64(Reg::R8, Reg::R15),
            }
            emit_read_ax_signed(a, Reg::Rax, sreg, rc);
            emit_read_ax_signed(a, Reg::Rdx, sreg + 2, rc);
            emit_mul_signed_regs(a, Reg::Rax, Reg::Rdx, fast);
            a.mov_rr64(Reg::R15, Reg::Rax);
            st.prod_dirty = true;
            st.prod_clrp = ProdClrp::Zero;
            st.prod_sext_needed = false;
            emit_store_ac(a, rreg, Reg::R8, rc);
            if !skip_sr {
                a.mov_rr64(Reg::Rax, Reg::R8);
                a.xor_rr32(Reg::Rdx, Reg::Rdx);
                a.call_buf_offset(tramp.h_update_sr64);
            }
        }
        MainOp::Mulcmvz | MainOp::Mulcac | MainOp::Mulcmv => {
            emit_ensure_prod_sext(a, st);
            let rreg = usize::from((opc >> 8) & 0x1);
            let treg = usize::from((opc >> 11) & 0x1);
            let sreg = usize::from((opc >> 12) & 0x1);
            match inst.main {
                MainOp::Mulcmvz => emit_round_long_acc(a, Reg::R8, Reg::R15, Reg::Rcx),
                MainOp::Mulcac => {
                    emit_load_ac(a, Reg::R8, rreg, rc);
                    a.add_rr64(Reg::R8, Reg::R15);
                    a.shl_ri64(Reg::R8, 24);
                    a.sar_ri64(Reg::R8, 24);
                }
                _ => a.mov_rr64(Reg::R8, Reg::R15),
            }
            // Note: reads OLD ac_m(sreg) BEFORE storing new ac[rreg]!
            emit_read_ac_m_signed(a, Reg::Rax, sreg, rc);
            emit_read_ax_signed(a, Reg::Rdx, treg + 2, rc);
            emit_mul_signed_regs(a, Reg::Rax, Reg::Rdx, fast);
            a.mov_rr64(Reg::R15, Reg::Rax);
            st.prod_dirty = true;
            st.prod_clrp = ProdClrp::Zero;
            st.prod_sext_needed = false;
            emit_store_ac(a, rreg, Reg::R8, rc);
            if !skip_sr {
                a.mov_rr64(Reg::Rax, Reg::R8);
                a.xor_rr32(Reg::Rdx, Reg::Rdx);
                a.call_buf_offset(tramp.h_update_sr64);
            }
        }
        MainOp::Mulxmvz | MainOp::Mulxac | MainOp::Mulxmv => {
            emit_ensure_prod_sext(a, st);
            let rreg = usize::from((opc >> 8) & 0x1);
            let treg = ((opc >> 11) & 0x1) as u8;
            let sreg = ((opc >> 12) & 0x1) as u8;
            match inst.main {
                MainOp::Mulxmvz => emit_round_long_acc(a, Reg::R8, Reg::R15, Reg::Rcx),
                MainOp::Mulxac => {
                    emit_load_ac(a, Reg::R8, rreg, rc);
                    a.add_rr64(Reg::R8, Reg::R15);
                    a.shl_ri64(Reg::R8, 24);
                    a.sar_ri64(Reg::R8, 24);
                }
                _ => a.mov_rr64(Reg::R8, Reg::R15),
            }
            emit_mulx(a, sreg, treg, fast, rc);
            a.mov_rr64(Reg::R15, Reg::Rax);
            st.prod_dirty = true;
            st.prod_clrp = ProdClrp::Zero;
            st.prod_sext_needed = false;
            emit_store_ac(a, rreg, Reg::R8, rc);
            if !skip_sr {
                a.mov_rr64(Reg::Rax, Reg::R8);
                a.xor_rr32(Reg::Rdx, Reg::Rdx);
                a.call_buf_offset(tramp.h_update_sr64);
            }
        }

        // Unhandled rare ops are filtered out before reaching `emit_main`.
        MainOp::Halt
        | MainOp::Rti
        | MainOp::Si
        | MainOp::Ilrr
        | MainOp::Ilrrd
        | MainOp::Ilrri
        | MainOp::Ilrrn => unreachable!("filtered by is_native_supported"),
    }
}
