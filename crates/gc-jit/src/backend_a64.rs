//! Native AArch64 (+ NEON Paired Singles) Gekko basic-block compiler and
//! AAPCS64 trampoline emitter (Linux/Android/macOS `MAP_JIT`/Windows ARM64).

use core::mem::offset_of;

use gc_cpu::decode;
use gc_cpu::regs::Fpr;

use crate::a64::{Asm64, Cond, Reg64, VReg};
use crate::context::{JitContext, exit_reason};

/// Maximum Gekko instructions compiled into a single AArch64 basic block.
#[allow(dead_code)]
pub const MAX_BLOCK_INSNS_A64: usize = 64;

/// Compiled AArch64 block summary (used both natively on ARM64 and by cross-arch
/// emitter verification tests on `x86_64`).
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
    /// Patchable `b rel26` direct-branch exits: `(byte_offset, fallback_byte_offset, target_pc)`.
    pub branch_patches: Vec<(usize, usize, u32)>,
    /// `true` if this block is an unconditional `b .` idle spin loop.
    pub is_self_spin: bool,
}

/// Emits the AAPCS64 prologue/epilogue/dispatch/uncompiled trampolines
/// preserving callee-saved registers `X19..X23`, `X29`, `X30`.
///
/// Returns `(bytes, exit_off, dispatch_off, uncompiled_off)`.
pub fn emit_a64_trampolines() -> (Vec<u8>, usize, usize, usize) {
    let mut a = Asm64::new();

    // Entry: X0 = &mut JitContext, X1 = block_code_ptr
    a.push_pair(Reg64::X29, Reg64::X30);
    a.push_pair(Reg64::X19, Reg64::X20);
    a.push_pair(Reg64::X21, Reg64::X22);
    a.push_pair(Reg64::X23, Reg64::SpOrZr);

    // Pin X19 = ctx, X20 = gpr_ptr, X21 = mem1_ptr, X22 = cycles, X23 = limit.
    a.add64_imm(Reg64::X19, Reg64::X0, 0);
    a.ldr64(Reg64::X20, Reg64::X19, offset_of!(JitContext, gpr_ptr) as u32);
    a.ldr64(Reg64::X21, Reg64::X19, offset_of!(JitContext, mem1_ptr) as u32);
    a.ldr64(Reg64::X22, Reg64::X19, offset_of!(JitContext, cycles) as u32);
    a.ldr64(Reg64::X23, Reg64::X19, offset_of!(JitContext, limit) as u32);
    a.br(Reg64::X1);

    // Shared exit trampoline: writes X22 back to ctx.cycles and returns to Rust.
    let exit_off = a.byte_len();
    a.str64(Reg64::X22, Reg64::X19, offset_of!(JitContext, cycles) as u32);
    a.pop_pair(Reg64::X23, Reg64::SpOrZr);
    a.pop_pair(Reg64::X21, Reg64::X22);
    a.pop_pair(Reg64::X19, Reg64::X20);
    a.pop_pair(Reg64::X29, Reg64::X30);
    a.ret();

    // Dispatch stub (expects target PC in W0): return via uncompiled/limit exit.
    let dispatch_off = a.byte_len();
    a.cmp64(Reg64::X22, Reg64::X23);
    let branch_pos = a.words().len();
    a.nop(); // patched to b.cc uncompiled_off
    a.str32(Reg64::X0, Reg64::X19, offset_of!(JitContext, pc) as u32);
    a.mov_imm32(Reg64::X1, exit_reason::LIMIT);
    a.str32(Reg64::X1, Reg64::X19, offset_of!(JitContext, exit_reason) as u32);
    a.ldr64(Reg64::X16, Reg64::X19, offset_of!(JitContext, exit_trampoline) as u32);
    a.br(Reg64::X16);

    let uncompiled_word = a.words().len();
    let uncompiled_off = a.byte_len();
    a.patch_word(
        branch_pos,
        Asm64::encode_b_cond_words(Cond::Cc, (uncompiled_word - branch_pos) as i32),
    );
    a.str32(Reg64::X0, Reg64::X19, offset_of!(JitContext, pc) as u32);
    a.mov_imm32(Reg64::X1, exit_reason::UNCOMPILED);
    a.str32(Reg64::X1, Reg64::X19, offset_of!(JitContext, exit_reason) as u32);
    a.ldr64(Reg64::X16, Reg64::X19, offset_of!(JitContext, exit_trampoline) as u32);
    a.br(Reg64::X16);

    (a.to_le_bytes(), exit_off, dispatch_off, uncompiled_off)
}

/// Compiles a sequence of Gekko instructions starting at `start_pc` into AArch64 + NEON
/// machine code (using NEON `.2d`/`.2s` instructions for Paired Singles).
///
/// Returns `None` if the very first instruction requires interpreter fallback.
#[must_use]
pub fn compile_block_a64(
    start_pc: u32,
    insts: &[u32],
    supervisor: bool,
    fp_enabled: bool,
    ps_enabled: bool,
) -> Option<CompiledA64Block> {
    let mut a = Asm64::new();
    let mut insn_count = 0u32;
    let mut cycles = 0u32;
    let mut pc = start_pc;
    let mut terminated = false;
    let mut hit_fallback = false;
    let mut is_self_spin = false;
    let mut branch_patches = Vec::new();
    let fpr_stride = core::mem::size_of::<Fpr>() as u32;

    for &inst in insts.iter().take(MAX_BLOCK_INSNS_A64) {
        let cost = decode::instruction_cycles(inst);

        // Unconditional `b .` idle spin loop -> O(1) fast-forward to `limit`.
        if insn_count == 0
            && decode::opcd(inst) == 18
            && !decode::lk(inst)
            && !decode::aa(inst)
            && decode::branch_li(inst) == 0
        {
            a.ldr32(Reg64::X0, Reg64::X19, offset_of!(JitContext, wait_skips) as u32);
            a.mov_imm32(Reg64::X1, 1);
            a.add32(Reg64::X0, Reg64::X0, Reg64::X1);
            a.str32(Reg64::X0, Reg64::X19, offset_of!(JitContext, wait_skips) as u32);
            a.add64_imm(Reg64::X22, Reg64::X22, 1);
            a.cmp64(Reg64::X22, Reg64::X23);
            let skip_idx = a.words().len();
            a.nop(); // patched to b.cs +2
            a.add64_imm(Reg64::X22, Reg64::X23, 0);
            let after_idx = a.words().len();
            a.patch_word(
                skip_idx,
                Asm64::encode_b_cond_words(Cond::Cs, (after_idx - skip_idx) as i32),
            );
            a.mov_imm32(Reg64::X0, start_pc);
            a.str32(Reg64::X0, Reg64::X19, offset_of!(JitContext, pc) as u32);
            a.mov_imm32(Reg64::X1, exit_reason::LIMIT);
            a.str32(Reg64::X1, Reg64::X19, offset_of!(JitContext, exit_reason) as u32);
            a.ldr64(Reg64::X16, Reg64::X19, offset_of!(JitContext, exit_trampoline) as u32);
            a.br(Reg64::X16);
            insn_count = 1;
            cycles = 1;
            terminated = true;
            is_self_spin = true;
            break;
        }

        let lowered = match decode::opcd(inst) {
            14 => {
                // addi rD, rA|0, SIMM
                let rd = decode::rd(inst) as u32;
                let ra = decode::ra(inst) as u32;
                let imm = decode::simm16(inst) as u32;
                a.mov_imm32(Reg64::X1, imm);
                if ra == 0 {
                    a.str32(Reg64::X1, Reg64::X20, rd * 4);
                } else {
                    a.ldr32(Reg64::X0, Reg64::X20, ra * 4);
                    a.add32(Reg64::X0, Reg64::X0, Reg64::X1);
                    a.str32(Reg64::X0, Reg64::X20, rd * 4);
                }
                true
            }
            15 => {
                // addis rD, rA|0, SIMM << 16
                let rd = decode::rd(inst) as u32;
                let ra = decode::ra(inst) as u32;
                let imm = (decode::simm16(inst) as u32) << 16;
                a.mov_imm32(Reg64::X1, imm);
                if ra == 0 {
                    a.str32(Reg64::X1, Reg64::X20, rd * 4);
                } else {
                    a.ldr32(Reg64::X0, Reg64::X20, ra * 4);
                    a.add32(Reg64::X0, Reg64::X0, Reg64::X1);
                    a.str32(Reg64::X0, Reg64::X20, rd * 4);
                }
                true
            }
            24..=27 => {
                // ori, oris, xori, xoris
                let rs = decode::rs(inst) as u32;
                let ra = decode::ra(inst) as u32;
                let uimm = match decode::opcd(inst) {
                    25 | 27 => decode::uimm16(inst) << 16,
                    _ => decode::uimm16(inst),
                };
                a.ldr32(Reg64::X0, Reg64::X20, rs * 4);
                a.mov_imm32(Reg64::X1, uimm);
                if matches!(decode::opcd(inst), 24 | 25) {
                    a.orr32(Reg64::X0, Reg64::X0, Reg64::X1);
                } else {
                    a.eor32(Reg64::X0, Reg64::X0, Reg64::X1);
                }
                a.str32(Reg64::X0, Reg64::X20, ra * 4);
                true
            }
            21 if !decode::rc(inst) => {
                // rlwinm rA, rS, SH, MB, ME
                let rs = decode::rs(inst) as u32;
                let ra = decode::ra(inst) as u32;
                let sh = decode::sh(inst);
                let mask = decode::make_rotation_mask(decode::mb(inst), decode::me(inst));
                a.ldr32(Reg64::X0, Reg64::X20, rs * 4);
                if sh != 0 {
                    a.mov_imm32(Reg64::X1, (32 - sh) & 31);
                    a.rorv32(Reg64::X0, Reg64::X0, Reg64::X1);
                }
                a.mov_imm32(Reg64::X1, mask);
                a.and32(Reg64::X0, Reg64::X0, Reg64::X1);
                a.str32(Reg64::X0, Reg64::X20, ra * 4);
                true
            }
            // Note: `subop10` includes bit 21 (`OE` on XO-form ops), so `266`/`40`/`235`
            // inherently match only `OE=0` while X-form `536` (`srw`) matches cleanly.
            31 if !decode::rc(inst) => match decode::subop10(inst) {
                54 | 86 | 246 | 278 | 598 | 854 => true,
                470 if supervisor => true,
                83 if supervisor => {
                    let rd = decode::rd(inst) as u32;
                    a.ldr32(Reg64::X0, Reg64::X19, offset_of!(JitContext, msr) as u32);
                    a.str32(Reg64::X0, Reg64::X20, rd * 4);
                    true
                }
                266 | 40 | 235 | 28 | 444 | 316 | 24 | 536 | 26 => {
                    let op = decode::subop10(inst);
                    if matches!(op, 266 | 40 | 235) {
                        let rd = decode::rd(inst) as u32;
                        let ra = decode::ra(inst) as u32;
                        let rb = decode::rb(inst) as u32;
                        a.ldr32(Reg64::X0, Reg64::X20, ra * 4);
                        a.ldr32(Reg64::X1, Reg64::X20, rb * 4);
                        match op {
                            266 => a.add32(Reg64::X0, Reg64::X0, Reg64::X1),
                            40 => a.sub32(Reg64::X0, Reg64::X1, Reg64::X0),
                            _ => a.mul32(Reg64::X0, Reg64::X0, Reg64::X1),
                        }
                        a.str32(Reg64::X0, Reg64::X20, rd * 4);
                    } else {
                        let rs = decode::rs(inst) as u32;
                        let ra = decode::ra(inst) as u32;
                        let rb = decode::rb(inst) as u32;
                        a.ldr32(Reg64::X0, Reg64::X20, rs * 4);
                        if op == 26 {
                            a.clz32(Reg64::X0, Reg64::X0);
                        } else {
                            a.ldr32(Reg64::X1, Reg64::X20, rb * 4);
                            match op {
                                28 => a.and32(Reg64::X0, Reg64::X0, Reg64::X1),
                                444 => a.orr32(Reg64::X0, Reg64::X0, Reg64::X1),
                                316 => a.eor32(Reg64::X0, Reg64::X0, Reg64::X1),
                                24 => {
                                    // PowerPC `slw`: result is 0 whenever bit 5 of rB (0x20) is set.
                                    a.lslv32(Reg64::X0, Reg64::X0, Reg64::X1);
                                    a.tst32_bit5(Reg64::X1);
                                    a.csel32(Reg64::X0, Reg64::SpOrZr, Reg64::X0, Cond::Ne);
                                }
                                _ => {
                                    // PowerPC `srw`: result is 0 whenever bit 5 of rB (0x20) is set.
                                    a.lsrv32(Reg64::X0, Reg64::X0, Reg64::X1);
                                    a.tst32_bit5(Reg64::X1);
                                    a.csel32(Reg64::X0, Reg64::SpOrZr, Reg64::X0, Cond::Ne);
                                }
                            }
                        }
                        a.str32(Reg64::X0, Reg64::X20, ra * 4);
                    }
                    true
                }
                _ => false,
            },
            4 if fp_enabled
                && ps_enabled
                && !decode::rc(inst)
                && fpr_stride == 16
                && offset_of!(Fpr, ps0) == 0
                && offset_of!(Fpr, ps1) == 8 =>
            {
                // NEON Paired Singles bit-exact move/sign/merge ops (no FPSCR mutation).
                let sub10 = decode::subop10(inst);
                if matches!(sub10, 40 | 72 | 264 | 528 | 592 | 624) {
                    let fd = decode::rd(inst) as u32;
                    let fa = decode::ra(inst) as u32;
                    let fb = decode::rb(inst) as u32;
                    a.ldr64(Reg64::X9, Reg64::X19, offset_of!(JitContext, fpr_ptr) as u32);
                    match sub10 {
                        72 => {
                            a.ldr_q(VReg::V0, Reg64::X9, fb * 16);
                            a.str_q(VReg::V0, Reg64::X9, fd * 16);
                        }
                        40 => {
                            a.ldr_q(VReg::V0, Reg64::X9, fb * 16);
                            a.fneg_2d(VReg::V0, VReg::V0);
                            a.str_q(VReg::V0, Reg64::X9, fd * 16);
                        }
                        264 => {
                            a.ldr_q(VReg::V0, Reg64::X9, fb * 16);
                            a.fabs_2d(VReg::V0, VReg::V0);
                            a.str_q(VReg::V0, Reg64::X9, fd * 16);
                        }
                        528 => {
                            a.ldr_q(VReg::V0, Reg64::X9, fa * 16);
                            a.ldr_q(VReg::V1, Reg64::X9, fb * 16);
                            a.trn1_2d(VReg::V0, VReg::V0, VReg::V1);
                            a.str_q(VReg::V0, Reg64::X9, fd * 16);
                        }
                        592 => {
                            a.ldr_q(VReg::V0, Reg64::X9, fa * 16);
                            a.ldr_q(VReg::V1, Reg64::X9, fb * 16);
                            a.ext_8(VReg::V0, VReg::V0, VReg::V1);
                            a.str_q(VReg::V0, Reg64::X9, fd * 16);
                        }
                        _ => {
                            a.ldr_q(VReg::V0, Reg64::X9, fa * 16);
                            a.ldr_q(VReg::V1, Reg64::X9, fb * 16);
                            a.trn2_2d(VReg::V0, VReg::V0, VReg::V1);
                            a.str_q(VReg::V0, Reg64::X9, fd * 16);
                        }
                    }
                    true
                } else {
                    false
                }
            }
            18 => {
                // Unconditional branch `b` / `ba` / `bl` / `bla`.
                let disp = decode::branch_li(inst);
                let target = if decode::aa(inst) { disp } else { pc.wrapping_add(disp) };
                if decode::lk(inst) {
                    a.ldr64(Reg64::X9, Reg64::X19, offset_of!(JitContext, spr_ptr) as u32);
                    a.mov_imm32(Reg64::X0, pc.wrapping_add(4));
                    a.str32(Reg64::X0, Reg64::X9, 8 * 4);
                }
                insn_count += 1;
                cycles += cost;
                a.add64_imm(Reg64::X22, Reg64::X22, cycles as u16);
                a.cmp64(Reg64::X22, Reg64::X23);

                // Emit placeholder `b.cc` and patch dynamically once `patch_word` is known!
                let b_cond_idx = a.words().len();
                a.nop();

                // Limit-exit path (variable length depending on 16-bit vs 32-bit `target`).
                a.mov_imm32(Reg64::X0, target);
                a.str32(Reg64::X0, Reg64::X19, offset_of!(JitContext, pc) as u32);
                a.mov_imm32(Reg64::X1, exit_reason::LIMIT);
                a.str32(Reg64::X1, Reg64::X19, offset_of!(JitContext, exit_reason) as u32);
                a.ldr64(Reg64::X16, Reg64::X19, offset_of!(JitContext, exit_trampoline) as u32);
                a.br(Reg64::X16);

                // Patch `b.cc` to land directly on `patch_word`!
                let patch_word = a.words().len();
                a.patch_word(
                    b_cond_idx,
                    Asm64::encode_b_cond_words(Cond::Cc, (patch_word - b_cond_idx) as i32),
                );

                // Patchable `b rel26` slot (initially `b +1` into the uncompiled exit right after).
                a.b_words(1);
                let fallback_word = a.words().len();
                branch_patches.push((patch_word * 4, fallback_word * 4, target));

                a.mov_imm32(Reg64::X0, target);
                a.str32(Reg64::X0, Reg64::X19, offset_of!(JitContext, pc) as u32);
                a.mov_imm32(Reg64::X1, exit_reason::UNCOMPILED);
                a.str32(Reg64::X1, Reg64::X19, offset_of!(JitContext, exit_reason) as u32);
                a.ldr64(Reg64::X16, Reg64::X19, offset_of!(JitContext, exit_trampoline) as u32);
                a.br(Reg64::X16);
                terminated = true;
                true
            }
            _ => false,
        };

        if !lowered {
            hit_fallback = true;
            break;
        }
        if terminated {
            break;
        }
        insn_count += 1;
        cycles += cost;
        pc = pc.wrapping_add(4);
    }

    if insn_count == 0 {
        return None;
    }

    if !terminated {
        a.add64_imm(Reg64::X22, Reg64::X22, cycles as u16);
        if hit_fallback {
            a.mov_imm32(Reg64::X0, pc);
            a.str32(Reg64::X0, Reg64::X19, offset_of!(JitContext, pc) as u32);
            a.mov_imm32(Reg64::X1, exit_reason::INTERP_STEP);
            a.str32(Reg64::X1, Reg64::X19, offset_of!(JitContext, exit_reason) as u32);
            a.ldr64(Reg64::X16, Reg64::X19, offset_of!(JitContext, exit_trampoline) as u32);
            a.br(Reg64::X16);
        } else {
            // Stopped at 4 KiB page boundary or MAX_BLOCK_INSNS_A64: chain directly!
            a.cmp64(Reg64::X22, Reg64::X23);
            let b_cond_idx = a.words().len();
            a.nop();
            a.mov_imm32(Reg64::X0, pc);
            a.str32(Reg64::X0, Reg64::X19, offset_of!(JitContext, pc) as u32);
            a.mov_imm32(Reg64::X1, exit_reason::LIMIT);
            a.str32(Reg64::X1, Reg64::X19, offset_of!(JitContext, exit_reason) as u32);
            a.ldr64(Reg64::X16, Reg64::X19, offset_of!(JitContext, exit_trampoline) as u32);
            a.br(Reg64::X16);

            let patch_word = a.words().len();
            a.patch_word(
                b_cond_idx,
                Asm64::encode_b_cond_words(Cond::Cc, (patch_word - b_cond_idx) as i32),
            );
            a.b_words(1);
            let fallback_word = a.words().len();
            branch_patches.push((patch_word * 4, fallback_word * 4, pc));

            a.mov_imm32(Reg64::X0, pc);
            a.str32(Reg64::X0, Reg64::X19, offset_of!(JitContext, pc) as u32);
            a.mov_imm32(Reg64::X1, exit_reason::UNCOMPILED);
            a.str32(Reg64::X1, Reg64::X19, offset_of!(JitContext, exit_reason) as u32);
            a.ldr64(Reg64::X16, Reg64::X19, offset_of!(JitContext, exit_trampoline) as u32);
            a.br(Reg64::X16);
        }
    }

    let words = a.words().to_vec();
    let code = a.to_le_bytes();
    Some(CompiledA64Block { words, code, insn_count, cycles, branch_patches, is_self_spin })
}
