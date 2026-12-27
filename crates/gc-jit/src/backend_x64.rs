//! Native `x86_64` (+ SSE2) Gekko basic-block compiler and System V / Win64 ABI
//! trampolines.
//!
//! Compiles hot Gekko PowerPC basic blocks to native `x86_64` machine code with:
//! - Direct 2-way static block chaining (`jmp rel32`) and self-loop back-edges
//! - Direct-mapped dispatch stub for indirect branches (`bclr` / `bcctr`)
//! - Inline big-endian MEM1 loads and stores (`bswap`/`rol16`) with inline L1 SMC checks
//! - Inline SSE2 scalar FPU & Paired Singles fast paths with exact `FPSCR.FPRF`
//! - Exact out-of-line interpreter fallback for exceptions, MMIO, and rare instructions

use core::mem::offset_of;

use gc_cpu::decode;
use gc_cpu::regs::{Fpr, cr_bits, fpscr_bits, spr, xer_bits};

use crate::context::{DISPATCH_MASK, DispatchEntry, JitContext, exit_reason};
use crate::x64::{Asm, Cc, JmpPatch, Label, Reg, Xmm};

/// Maximum Gekko instructions compiled into a single basic block.
pub const MAX_BLOCK_INSNS: usize = 64;

/// Output of compiling one Gekko basic block to `x86_64` machine code.
pub struct CompiledX64Block {
    /// Emitted machine-code bytes.
    pub code: Vec<u8>,
    /// Number of Gekko instructions lowered natively in this block.
    pub insn_count: u32,
    /// Total Gekko cycles for a full fallthrough/branch execution of the block.
    pub cycles: u32,
    /// Patchable 5-byte `jmp rel32` direct-branch sites (`offset`, `target_pc`).
    pub branch_patches: Vec<JmpPatch>,
    /// `true` if this block is an unconditional `b .` idle spin loop.
    pub is_self_spin: bool,
}

/// Emits permanent `x86_64` ABI trampolines (`enter`, `exit`, `dispatch`, `uncompiled`).
///
/// Supports both System V AMD64 (`rdi = ctx, rsi = block`) and Win64
/// (`rcx = ctx, rdx = block`).
pub fn emit_x64_trampolines() -> (Vec<u8>, usize, usize, usize) {
    let mut a = Asm::new();

    // --- enter(ctx, block_ptr) ---
    // Push callee-saved registers. Keep RSP 16-byte aligned.
    // On SysV: 6 pushes (48 bytes) + return addr (8 bytes) = 56 bytes -> sub rsp, 8.
    // On Win64: 8 pushes (64 bytes) + return addr (8 bytes) = 72 bytes -> sub rsp, 40 (32 shadow + 8 align).
    a.push_r(Reg::Rbx);
    a.push_r(Reg::Rbp);
    a.push_r(Reg::R12);
    a.push_r(Reg::R13);
    a.push_r(Reg::R14);
    a.push_r(Reg::R15);

    #[cfg(windows)]
    {
        a.push_r(Reg::Rdi);
        a.push_r(Reg::Rsi);
        a.sub64_ri(Reg::Rsp, 40);
        a.mov64_rr(Reg::Rbp, Reg::Rcx); // arg0 = ctx
        a.mov64_rr(Reg::Rax, Reg::Rdx); // arg1 = block_ptr
    }

    #[cfg(not(windows))]
    {
        a.sub64_ri(Reg::Rsp, 8);
        a.mov64_rr(Reg::Rbp, Reg::Rdi); // arg0 = ctx
        a.mov64_rr(Reg::Rax, Reg::Rsi); // arg1 = block_ptr
    }

    // Load pinned execution registers from JitContext.
    a.mov64_rm(Reg::R12, Reg::Rbp, offset_of!(JitContext, gpr_ptr) as i32);
    a.mov64_rm(Reg::R13, Reg::Rbp, offset_of!(JitContext, mem1_ptr) as i32);
    a.mov64_rm(Reg::R14, Reg::Rbp, offset_of!(JitContext, cycles) as i32);
    a.mov64_rm(Reg::R15, Reg::Rbp, offset_of!(JitContext, limit) as i32);
    a.jmp_r(Reg::Rax);

    // --- exit trampoline ---
    let exit_off = a.len();
    a.mov64_mr(Reg::Rbp, offset_of!(JitContext, cycles) as i32, Reg::R14);
    #[cfg(windows)]
    {
        a.add64_ri(Reg::Rsp, 40);
        a.pop_r(Reg::Rsi);
        a.pop_r(Reg::Rdi);
    }
    #[cfg(not(windows))]
    {
        a.add64_ri(Reg::Rsp, 8);
    }
    a.pop_r(Reg::R15);
    a.pop_r(Reg::R14);
    a.pop_r(Reg::R13);
    a.pop_r(Reg::R12);
    a.pop_r(Reg::Rbp);
    a.pop_r(Reg::Rbx);
    a.ret();

    // --- dispatch stub (expects target PC in eax) ---
    let dispatch_off = a.len();
    let exit_limit_lbl = a.label();
    let uncompiled_lbl = a.label();

    a.cmp64_rr(Reg::R14, Reg::R15);
    a.jcc(Cc::Ae, exit_limit_lbl);

    // idx = (eax >> 2) & DISPATCH_MASK; entry = dispatch_ptr + idx * 16.
    a.mov32_rr(Reg::Rcx, Reg::Rax);
    a.shr32_ri(Reg::Rcx, 2);
    a.and32_ri(Reg::Rcx, DISPATCH_MASK);
    a.shl64_ri(Reg::Rcx, 4); // sizeof(DispatchEntry) == 16
    a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, dispatch_ptr) as i32);
    a.add64_rr(Reg::Rdx, Reg::Rcx);

    a.cmp32_mr(Reg::Rdx, offset_of!(DispatchEntry, pc) as i32, Reg::Rax);
    a.jcc(Cc::Ne, uncompiled_lbl);
    a.mov32_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, mode) as i32);
    a.cmp32_mr(Reg::Rdx, offset_of!(DispatchEntry, mode) as i32, Reg::R8);
    a.jcc(Cc::Ne, uncompiled_lbl);
    a.jmp_m(Reg::Rdx, offset_of!(DispatchEntry, code) as i32);

    a.bind(exit_limit_lbl);
    a.mov32_mr(Reg::Rbp, offset_of!(JitContext, pc) as i32, Reg::Rax);
    a.mov32_mi(Reg::Rbp, offset_of!(JitContext, exit_reason) as i32, exit_reason::LIMIT);
    a.jmp_m(Reg::Rbp, offset_of!(JitContext, exit_trampoline) as i32);

    // --- uncompiled trampoline (also referenced by empty DispatchEntry slots) ---
    let uncompiled_off = a.len();
    a.bind(uncompiled_lbl);
    a.mov32_mr(Reg::Rbp, offset_of!(JitContext, pc) as i32, Reg::Rax);
    a.mov32_mi(Reg::Rbp, offset_of!(JitContext, exit_reason) as i32, exit_reason::UNCOMPILED);
    a.jmp_m(Reg::Rbp, offset_of!(JitContext, exit_trampoline) as i32);

    let bytes = a.finish().to_vec();
    (bytes, exit_off, dispatch_off, uncompiled_off)
}

/// Compilation context options derived from CPU mode registers (`MSR`, `HID2`, `FPSCR`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompileConfig {
    /// MEM1 fast-path translation mode (`0` = off, `1` = physical, `2` = GC `0x8000`/`0xC000` BAT).
    pub fast_mem1_mode: u32,
    /// Size of MEM1 backing RAM in bytes.
    pub mem1_len: u32,
    /// `true` when `MSR.FP == 1`, `FPSCR.RN == 0`, `FPSCR.NI == 0`, `MSR.FE0/FE1 == 0`.
    pub fp_fast: bool,
    /// `true` when `fp_fast && HID2.PSE == 1`.
    pub ps_fast: bool,
}

/// Deferred out-of-line slow exit site (`EXIT_INTERP_STEP` or `EXIT_SMC`).
struct SlowExit {
    label: Label,
    pc: u32,
    prior_cycles: u32,
    is_smc: bool,
}

/// Deferred out-of-line uncompiled branch target stub.
struct UncompiledExit {
    label: Label,
    target_pc: u32,
}

/// Compiles a Gekko basic block starting at `start_pc` into native `x86_64` code.
///
/// Returns `None` if the first instruction cannot be lowered natively.
#[must_use]
pub fn compile_block_x64(
    start_pc: u32,
    insts: &[u32],
    cfg: CompileConfig,
) -> Option<CompiledX64Block> {
    let mut a = Asm::new();
    let entry_label = a.label();
    a.bind(entry_label);
    let mut c = BlockCompiler {
        a,
        start_pc,
        cfg,
        entry_label,
        slow_exits: Vec::new(),
        uncompiled_exits: Vec::new(),
        branch_patches: Vec::new(),
        limit_exits: Vec::new(),
    };

    let mut insn_count = 0u32;
    let mut cycles = 0u32;
    let mut pc = start_pc;
    let mut terminated = false;
    let mut is_self_spin = false;

    for &inst in insts.iter().take(MAX_BLOCK_INSNS) {
        let cost = decode::instruction_cycles(inst);

        // Special-case unconditional `b .` (`0x4800_0000`, self-branch without LK)
        // as an O(1) idle wait-loop fast-forward straight to `limit`!
        if insn_count == 0
            && decode::opcd(inst) == 18
            && !decode::lk(inst)
            && !decode::aa(inst)
            && decode::branch_li(inst) == 0
        {
            // cycles = max(cycles + 1, limit) -> land exactly on limit!
            c.a.add64_ri(Reg::R14, 1);
            let done_lbl = c.a.label();
            c.a.cmp64_rr(Reg::R14, Reg::R15);
            c.a.jcc(Cc::Ae, done_lbl);
            c.a.mov64_rr(Reg::R14, Reg::R15);
            c.a.bind(done_lbl);
            c.a.mov32_mi(Reg::Rbp, offset_of!(JitContext, pc) as i32, start_pc);
            c.a.mov32_mi(Reg::Rbp, offset_of!(JitContext, exit_reason) as i32, exit_reason::LIMIT);
            c.a.jmp_m(Reg::Rbp, offset_of!(JitContext, exit_trampoline) as i32);
            insn_count = 1;
            cycles = 1;
            terminated = true;
            is_self_spin = true;
            break;
        }

        match c.lower_inst(pc, inst, cycles, cost) {
            LowerOutcome::Continue => {
                insn_count += 1;
                cycles += cost;
                pc = pc.wrapping_add(4);
            }
            LowerOutcome::Terminated => {
                insn_count += 1;
                cycles += cost;
                terminated = true;
                break;
            }
            LowerOutcome::Fallback => {
                break;
            }
        }
    }

    if insn_count == 0 {
        return None;
    }

    if !terminated {
        // Fall through to interpreter at `pc` (either hit MAX_BLOCK_INSNS or unlowered op).
        c.a.add64_ri(Reg::R14, cycles as i32);
        c.a.mov32_mi(Reg::Rbp, offset_of!(JitContext, pc) as i32, pc);
        c.a.mov32_mi(
            Reg::Rbp,
            offset_of!(JitContext, exit_reason) as i32,
            exit_reason::INTERP_STEP,
        );
        c.a.jmp_m(Reg::Rbp, offset_of!(JitContext, exit_trampoline) as i32);
    }

    c.emit_out_of_line_stubs();
    let code = c.a.finish().to_vec();

    Some(CompiledX64Block {
        code,
        insn_count,
        cycles,
        branch_patches: c.branch_patches,
        is_self_spin,
    })
}

enum LowerOutcome {
    Continue,
    Terminated,
    Fallback,
}

struct BlockCompiler {
    a: Asm,
    start_pc: u32,
    cfg: CompileConfig,
    entry_label: Label,
    slow_exits: Vec<SlowExit>,
    uncompiled_exits: Vec<UncompiledExit>,
    limit_exits: Vec<(Label, u32)>,
    branch_patches: Vec<JmpPatch>,
}

impl BlockCompiler {
    /// Loads guest GPR `r` into host register `dst`.
    #[inline]
    fn load_gpr(&mut self, dst: Reg, r: usize) {
        self.a.mov32_rm(dst, Reg::R12, (r * 4) as i32);
    }

    /// Stores host register `src` into guest GPR `r`.
    #[inline]
    fn store_gpr(&mut self, r: usize, src: Reg) {
        self.a.mov32_mr(Reg::R12, (r * 4) as i32, src);
    }

    /// Updates `CR0` from signed comparison of `val_reg` against `0`, copying `XER.SO`.
    /// Clobbers `rcx`, `rdx`, `r8`.
    fn emit_update_cr0(&mut self, val_reg: Reg) {
        // flags in edx: LT=8 if <0, GT=4 if >0, EQ=2 if ==0, plus SO=1 from XER[31].
        self.a.xor32_rr(Reg::Rdx, Reg::Rdx);
        self.a.test32_rr(val_reg, val_reg);

        self.a.mov32_ri(Reg::Rcx, cr_bits::LT);
        self.a.cmov32(Cc::S, Reg::Rdx, Reg::Rcx);

        self.a.mov32_ri(Reg::Rcx, cr_bits::GT);
        self.a.cmov32(Cc::G, Reg::Rdx, Reg::Rcx);

        self.a.mov32_ri(Reg::Rcx, cr_bits::EQ);
        self.a.cmov32(Cc::E, Reg::Rdx, Reg::Rcx);

        // Copy XER.SO (bit 31 -> bit 0).
        self.a.mov32_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, xer) as i32);
        self.a.shr32_ri(Reg::R8, 31);
        self.a.or32_rr(Reg::Rdx, Reg::R8);

        // Write CR0 (top nibble bits 31..28 of ctx.cr).
        self.a.shl32_ri(Reg::Rdx, 28);
        self.a.mov32_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, cr) as i32);
        self.a.and32_ri(Reg::R8, 0x0FFF_FFFF);
        self.a.or32_rr(Reg::R8, Reg::Rdx);
        self.a.mov32_mr(Reg::Rbp, offset_of!(JitContext, cr) as i32, Reg::R8);
    }

    /// Writes `XER.CA` (bit 29) from host Carry Flag (`CF`). Clobbers `rcx`, `rdx`.
    fn emit_set_xer_ca_from_cf(&mut self) {
        // Read CF BEFORE any ALU instruction (`xor` would clear CF!).
        self.a.setcc(Cc::B, Reg::Rcx);
        self.a.and32_ri(Reg::Rcx, 1);
        self.a.shl32_ri(Reg::Rcx, 29);
        self.a.mov32_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, xer) as i32);
        self.a.and32_ri(Reg::Rdx, !xer_bits::CA);
        self.a.or32_rr(Reg::Rdx, Reg::Rcx);
        self.a.mov32_mr(Reg::Rbp, offset_of!(JitContext, xer) as i32, Reg::Rdx);
    }

    /// Writes `CR` field `crfd` from comparison flags already set by `cmp a, b`.
    fn emit_set_cr_field_from_cmp(&mut self, crfd: u32, signed: bool) {
        // Use non-zero `mov` immediates exclusively so EFLAGS from `cmp` stay intact.
        self.a.mov32_ri(Reg::Rdx, cr_bits::EQ);
        self.a.mov32_ri(Reg::Rcx, cr_bits::LT);
        self.a.cmov32(if signed { Cc::L } else { Cc::B }, Reg::Rdx, Reg::Rcx);
        self.a.mov32_ri(Reg::Rcx, cr_bits::GT);
        self.a.cmov32(if signed { Cc::G } else { Cc::A }, Reg::Rdx, Reg::Rcx);

        self.a.mov32_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, xer) as i32);
        self.a.shr32_ri(Reg::R8, 31);
        self.a.or32_rr(Reg::Rdx, Reg::R8);

        let shift = (28 - 4 * crfd) as u8;
        let mask = !(0xFu32 << shift);
        self.a.shl32_ri(Reg::Rdx, shift);
        self.a.mov32_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, cr) as i32);
        self.a.and32_ri(Reg::R8, mask);
        self.a.or32_rr(Reg::R8, Reg::Rdx);
        self.a.mov32_mr(Reg::Rbp, offset_of!(JitContext, cr) as i32, Reg::R8);
    }

    /// Registers a deferred `EXIT_INTERP_STEP` stub returning to Rust at `pc` after
    /// committing `prior_cycles`.
    fn make_slow_exit(&mut self, pc: u32, prior_cycles: u32) -> Label {
        let label = self.a.label();
        self.slow_exits.push(SlowExit { label, pc, prior_cycles, is_smc: false });
        label
    }

    /// Registers a deferred `EXIT_SMC` stub (expects physical address in `ecx`).
    fn make_smc_exit(&mut self, pc: u32, prior_cycles: u32) -> Label {
        let label = self.a.label();
        self.slow_exits.push(SlowExit { label, pc, prior_cycles, is_smc: true });
        label
    }

    /// Emits a branch-end cycle check + either self-loop back-edge or patchable direct `jmp rel32`.
    fn emit_direct_exit(&mut self, target_pc: u32, block_cycles: u32) {
        self.a.add64_ri(Reg::R14, block_cycles as i32);
        let limit_lbl = self.a.label();
        self.limit_exits.push((limit_lbl, target_pc));
        self.a.cmp64_rr(Reg::R14, Reg::R15);
        self.a.jcc(Cc::Ae, limit_lbl);

        if target_pc == self.start_pc {
            // Self-loop back-edge: stay natively inside this block with zero dispatch overhead.
            self.a.jmp(self.entry_label);
        } else {
            let uncomp_lbl = self.a.label();
            self.uncompiled_exits.push(UncompiledExit { label: uncomp_lbl, target_pc });
            let patch_off = self.a.jmp_patchable(uncomp_lbl);
            self.branch_patches.push(JmpPatch { offset: patch_off, target_pc });
        }
    }

    /// Computes effective address into `eax` (preserving raw EA in `esi` for update forms)
    /// and translates to physical MEM1 offset in `ecx`, branching to `slow_lbl` if non-MEM1.
    fn emit_mem1_addr(
        &mut self,
        inst: u32,
        indexed: bool,
        update: bool,
        size: u32,
        slow_lbl: Label,
    ) {
        let ra = decode::ra(inst);
        if indexed {
            self.load_gpr(Reg::Rax, decode::rb(inst));
            if update || ra != 0 {
                self.load_gpr(Reg::Rdx, ra);
                self.a.add32_rr(Reg::Rax, Reg::Rdx);
            }
        } else {
            let simm = decode::simm16(inst);
            if update || ra != 0 {
                self.load_gpr(Reg::Rax, ra);
                if simm != 0 {
                    self.a.add32_ri(Reg::Rax, simm);
                }
            } else {
                self.a.mov32_ri(Reg::Rax, simm as u32);
            }
        }
        if update {
            self.a.mov32_rr(Reg::Rsi, Reg::Rax);
        }

        // Translate EA in eax -> physical MEM1 offset in ecx.
        self.a.mov32_rr(Reg::Rcx, Reg::Rax);
        if self.cfg.fast_mem1_mode == 2 {
            // Standard GameCube BAT: 0x8000_0000 or 0xC000_0000 -> 0x0000_0000.
            self.a.and32_ri(Reg::Rcx, 0xBFFF_FFFF);
            self.a.add32_ri(Reg::Rcx, 0x8000_0000u32 as i32);
        }
        let max_start = self.cfg.mem1_len.saturating_sub(size - 1);
        self.a.cmp32_ri(Reg::Rcx, max_start as i32);
        self.a.jcc(Cc::Ae, slow_lbl);
    }

    /// Lowers a fast inline big-endian MEM1 load (`size` = 1, 2, or 4 bytes).
    #[allow(clippy::too_many_arguments)]
    fn lower_mem1_load(
        &mut self,
        pc: u32,
        prior_cycles: u32,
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
        let slow_lbl = self.make_slow_exit(pc, prior_cycles);
        self.emit_mem1_addr(inst, indexed, update, size, slow_lbl);

        match size {
            1 => self.a.movzx8_rm_sib(Reg::Rax, Reg::R13, Reg::Rcx),
            2 => {
                self.a.movzx16_rm_sib(Reg::Rax, Reg::R13, Reg::Rcx);
                if !byte_reversed {
                    self.a.rol16_8(Reg::Rax);
                }
                if signed_half {
                    self.a.movsx16_rr(Reg::Rax, Reg::Rax);
                }
            }
            4 => {
                self.a.mov32_rm_sib(Reg::Rax, Reg::R13, Reg::Rcx);
                if !byte_reversed {
                    self.a.bswap32(Reg::Rax);
                }
            }
            _ => unreachable!(),
        }
        self.store_gpr(decode::rd(inst), Reg::Rax);
        if update {
            self.store_gpr(decode::ra(inst), Reg::Rsi);
        }
        LowerOutcome::Continue
    }

    /// Lowers a fast inline big-endian MEM1 store with inline L1 SMC code-page check.
    #[allow(clippy::too_many_arguments)]
    fn lower_mem1_store(
        &mut self,
        pc: u32,
        prior_cycles: u32,
        inst: u32,
        size: u32,
        byte_reversed: bool,
        indexed: bool,
        update: bool,
    ) -> LowerOutcome {
        if self.cfg.fast_mem1_mode == 0 || self.cfg.mem1_len < 4096 {
            return LowerOutcome::Fallback;
        }
        let slow_lbl = self.make_slow_exit(pc, prior_cycles);
        let smc_lbl = self.make_smc_exit(pc, prior_cycles);
        self.emit_mem1_addr(inst, indexed, update, size, slow_lbl);

        // Multi-byte stores straddling a 4 KiB boundary fall back cleanly.
        if size > 1 {
            self.a.mov32_rr(Reg::Rdx, Reg::Rcx);
            self.a.and32_ri(Reg::Rdx, 0xFFF);
            self.a.cmp32_ri(Reg::Rdx, (4096 - size) as i32);
            self.a.jcc(Cc::A, slow_lbl);
        }

        // Inline L1 SMC check: if code_pages[phys >> 12] != 0 -> exit with EXIT_SMC.
        self.a.mov32_rr(Reg::Rdx, Reg::Rcx);
        self.a.shr32_ri(Reg::Rdx, 12);
        self.a.mov64_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, code_pages_ptr) as i32);
        self.a.movzx8_rm_sib(Reg::Rdx, Reg::R8, Reg::Rdx);
        self.a.test32_rr(Reg::Rdx, Reg::Rdx);
        self.a.jcc(Cc::Ne, smc_lbl);

        self.load_gpr(Reg::Rax, decode::rs(inst));
        match size {
            1 => self.a.mov8_mr_sib(Reg::R13, Reg::Rcx, Reg::Rax),
            2 => {
                if !byte_reversed {
                    self.a.rol16_8(Reg::Rax);
                }
                self.a.mov16_mr_sib(Reg::R13, Reg::Rcx, Reg::Rax);
            }
            4 => {
                if !byte_reversed {
                    self.a.bswap32(Reg::Rax);
                }
                self.a.mov32_mr_sib(Reg::R13, Reg::Rcx, Reg::Rax);
            }
            _ => unreachable!(),
        }
        if update {
            self.store_gpr(decode::ra(inst), Reg::Rsi);
        }
        LowerOutcome::Continue
    }

    /// Updates `ctx.fpscr[FPRF]` from a guaranteed-normal-or-zero `f64` bit pattern in `rax`.
    /// Clobbers `rcx`, `rdx`, `r8`.
    fn emit_update_fprf_normal_or_zero(&mut self) {
        // rax holds 64-bit IEEE-754 bits of finite normal or +/-0.0.
        // Check magnitude == 0 -> PZ (0x02) or NZ (0x12); else PN (0x04) or NN (0x08).
        self.a.mov64_rr(Reg::Rcx, Reg::Rax);
        self.a.add64_rr(Reg::Rcx, Reg::Rcx); // shift out sign bit; CF = sign bit, ZF = (mag == 0)

        // Use two labels for clarity (zero vs normal).
        let is_zero = self.a.label();
        let done = self.a.label();
        self.a.jcc(Cc::E, is_zero);

        // Normal: PN (0x04) if sign==0 else NN (0x08).
        self.a.mov32_ri(Reg::Rdx, 0x04);
        self.a.mov32_ri(Reg::R8, 0x08);
        self.a.cmov32(Cc::B, Reg::Rdx, Reg::R8);
        self.a.jmp(done);

        self.a.bind(is_zero);
        // Zero: PZ (0x02) if sign==0 else NZ (0x12).
        self.a.mov32_ri(Reg::Rdx, 0x02);
        self.a.mov32_ri(Reg::R8, 0x12);
        self.a.cmov32(Cc::B, Reg::Rdx, Reg::R8);

        self.a.bind(done);
        self.a.shl32_ri(Reg::Rdx, fpscr_bits::FPRF_SHIFT as u8);
        self.a.mov32_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, fpscr) as i32);
        self.a.and32_ri(Reg::R8, !fpscr_bits::FPRF_MASK);
        self.a.or32_rr(Reg::R8, Reg::Rdx);
        self.a.mov32_mr(Reg::Rbp, offset_of!(JitContext, fpscr) as i32, Reg::R8);
    }

    /// Lowers a single Gekko instruction at `pc` into `self.a`.
    fn lower_inst(&mut self, pc: u32, inst: u32, prior_cycles: u32, cost: u32) -> LowerOutcome {
        match decode::opcd(inst) {
            // --- Integer immediates ---
            7 => {
                // mulli
                self.load_gpr(Reg::Rax, decode::ra(inst));
                self.a.imul32_rri(Reg::Rax, Reg::Rax, decode::simm16(inst));
                self.store_gpr(decode::rd(inst), Reg::Rax);
                LowerOutcome::Continue
            }
            8 => {
                // subfic rD, rA, SIMM => (~rA) + SIMM + 1, sets CA
                self.load_gpr(Reg::Rax, decode::ra(inst));
                self.a.not32(Reg::Rax);
                self.a.mov32_ri(Reg::Rdx, decode::simm16(inst) as u32);
                self.a.add32_ri(Reg::Rax, 1); // sets CF if rA == 0
                let ca_set = self.a.label();
                let done = self.a.label();
                self.a.jcc(Cc::B, ca_set);
                self.a.add32_rr(Reg::Rax, Reg::Rdx);
                self.emit_set_xer_ca_from_cf();
                self.a.jmp(done);
                self.a.bind(ca_set);
                self.a.add32_rr(Reg::Rax, Reg::Rdx);
                self.a.mov32_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, xer) as i32);
                self.a.or32_ri(Reg::Rdx, xer_bits::CA);
                self.a.mov32_mr(Reg::Rbp, offset_of!(JitContext, xer) as i32, Reg::Rdx);
                self.a.bind(done);
                self.store_gpr(decode::rd(inst), Reg::Rax);
                LowerOutcome::Continue
            }
            10 => {
                // cmpli
                self.load_gpr(Reg::Rax, decode::ra(inst));
                self.a.cmp32_ri(Reg::Rax, decode::uimm16(inst) as i32);
                self.emit_set_cr_field_from_cmp(decode::crfd(inst), false);
                LowerOutcome::Continue
            }
            11 => {
                // cmpi
                self.load_gpr(Reg::Rax, decode::ra(inst));
                self.a.cmp32_ri(Reg::Rax, decode::simm16(inst));
                self.emit_set_cr_field_from_cmp(decode::crfd(inst), true);
                LowerOutcome::Continue
            }
            12 | 13 => {
                // addic / addic.
                self.load_gpr(Reg::Rax, decode::ra(inst));
                self.a.add32_ri(Reg::Rax, decode::simm16(inst));
                self.emit_set_xer_ca_from_cf();
                self.store_gpr(decode::rd(inst), Reg::Rax);
                if decode::opcd(inst) == 13 {
                    self.emit_update_cr0(Reg::Rax);
                }
                LowerOutcome::Continue
            }
            14 => {
                // addi
                let ra = decode::ra(inst);
                let imm = decode::simm16(inst);
                if ra == 0 {
                    self.a.mov32_ri(Reg::Rax, imm as u32);
                } else {
                    self.load_gpr(Reg::Rax, ra);
                    if imm != 0 {
                        self.a.add32_ri(Reg::Rax, imm);
                    }
                }
                self.store_gpr(decode::rd(inst), Reg::Rax);
                LowerOutcome::Continue
            }
            15 => {
                // addis
                let ra = decode::ra(inst);
                let imm = (decode::simm16(inst) as u32) << 16;
                if ra == 0 {
                    self.a.mov32_ri(Reg::Rax, imm);
                } else {
                    self.load_gpr(Reg::Rax, ra);
                    if imm != 0 {
                        self.a.add32_ri(Reg::Rax, imm as i32);
                    }
                }
                self.store_gpr(decode::rd(inst), Reg::Rax);
                LowerOutcome::Continue
            }
            24 | 25 => {
                // ori / oris
                let imm = if decode::opcd(inst) == 25 {
                    decode::uimm16(inst) << 16
                } else {
                    decode::uimm16(inst)
                };
                let rs = decode::rs(inst);
                let ra = decode::ra(inst);
                if rs == ra && imm == 0 {
                    return LowerOutcome::Continue; // canonical PowerPC `nop`!
                }
                self.load_gpr(Reg::Rax, rs);
                if imm != 0 {
                    self.a.or32_ri(Reg::Rax, imm);
                }
                self.store_gpr(ra, Reg::Rax);
                LowerOutcome::Continue
            }
            26 | 27 => {
                // xori / xoris
                let imm = if decode::opcd(inst) == 27 {
                    decode::uimm16(inst) << 16
                } else {
                    decode::uimm16(inst)
                };
                self.load_gpr(Reg::Rax, decode::rs(inst));
                if imm != 0 {
                    self.a.xor32_ri(Reg::Rax, imm);
                }
                self.store_gpr(decode::ra(inst), Reg::Rax);
                LowerOutcome::Continue
            }
            28 | 29 => {
                // andi. / andis.
                let imm = if decode::opcd(inst) == 29 {
                    decode::uimm16(inst) << 16
                } else {
                    decode::uimm16(inst)
                };
                self.load_gpr(Reg::Rax, decode::rs(inst));
                self.a.and32_ri(Reg::Rax, imm);
                self.store_gpr(decode::ra(inst), Reg::Rax);
                self.emit_update_cr0(Reg::Rax);
                LowerOutcome::Continue
            }

            // --- Rotates & Masks ---
            20 => {
                // rlwimi[.]
                let mask = decode::make_rotation_mask(decode::mb(inst), decode::me(inst));
                let ra = decode::ra(inst);
                self.load_gpr(Reg::Rax, decode::rs(inst));
                self.a.rol32_ri(Reg::Rax, decode::sh(inst) as u8);
                self.a.and32_ri(Reg::Rax, mask);
                self.load_gpr(Reg::Rdx, ra);
                self.a.and32_ri(Reg::Rdx, !mask);
                self.a.or32_rr(Reg::Rax, Reg::Rdx);
                self.store_gpr(ra, Reg::Rax);
                if decode::rc(inst) {
                    self.emit_update_cr0(Reg::Rax);
                }
                LowerOutcome::Continue
            }
            21 => {
                // rlwinm[.]
                let mask = decode::make_rotation_mask(decode::mb(inst), decode::me(inst));
                self.load_gpr(Reg::Rax, decode::rs(inst));
                self.a.rol32_ri(Reg::Rax, decode::sh(inst) as u8);
                self.a.and32_ri(Reg::Rax, mask);
                self.store_gpr(decode::ra(inst), Reg::Rax);
                if decode::rc(inst) {
                    self.emit_update_cr0(Reg::Rax);
                }
                LowerOutcome::Continue
            }
            23 => {
                // rlwnm[.]
                let mask = decode::make_rotation_mask(decode::mb(inst), decode::me(inst));
                self.load_gpr(Reg::Rax, decode::rs(inst));
                self.load_gpr(Reg::Rcx, decode::rb(inst));
                self.a.rol32_cl(Reg::Rax);
                self.a.and32_ri(Reg::Rax, mask);
                self.store_gpr(decode::ra(inst), Reg::Rax);
                if decode::rc(inst) {
                    self.emit_update_cr0(Reg::Rax);
                }
                LowerOutcome::Continue
            }

            // --- Branches ---
            18 => {
                // b / ba / bl / bla
                if decode::lk(inst) {
                    self.a.mov64_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, spr_ptr) as i32);
                    self.a.mov32_mi(Reg::R8, (spr::LR * 4) as i32, pc.wrapping_add(4));
                }
                let disp = decode::branch_li(inst);
                let target = if decode::aa(inst) { disp } else { pc.wrapping_add(disp) };
                self.emit_direct_exit(target, prior_cycles + cost);
                LowerOutcome::Terminated
            }
            16 => {
                // bc / bca / bcl / bcla (2-way static block chaining!)
                let bo = decode::bo(inst);
                let bi = decode::bi(inst);
                let disp = decode::branch_bd(inst);
                let target = if decode::aa(inst) { disp } else { pc.wrapping_add(disp) };
                let fallthrough = pc.wrapping_add(4);
                let not_taken = self.a.label();

                if decode::lk(inst) {
                    self.a.mov64_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, spr_ptr) as i32);
                    self.a.mov32_mi(Reg::R8, (spr::LR * 4) as i32, fallthrough);
                }

                // CTR decrement + test if (BO & 4) == 0.
                if (bo & 4) == 0 {
                    self.a.mov64_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, spr_ptr) as i32);
                    self.a.mov32_rm(Reg::Rax, Reg::R8, (spr::CTR * 4) as i32);
                    self.a.add32_ri(Reg::Rax, -1);
                    self.a.mov32_mr(Reg::R8, (spr::CTR * 4) as i32, Reg::Rax);
                    self.a.test32_rr(Reg::Rax, Reg::Rax);
                    if (bo & 2) != 0 {
                        // Branch if CTR == 0 -> jump not_taken if != 0.
                        self.a.jcc(Cc::Ne, not_taken);
                    } else {
                        // Branch if CTR != 0 -> jump not_taken if == 0.
                        self.a.jcc(Cc::E, not_taken);
                    }
                }

                // CR[BI] test if (BO & 16) == 0.
                if (bo & 16) == 0 {
                    self.a.mov32_rm(Reg::Rax, Reg::Rbp, offset_of!(JitContext, cr) as i32);
                    self.a.test32_ri(Reg::Rax, 1u32 << (31 - bi));
                    if (bo & 8) != 0 {
                        // Branch if true -> jump not_taken if zero.
                        self.a.jcc(Cc::E, not_taken);
                    } else {
                        // Branch if false -> jump not_taken if non-zero.
                        self.a.jcc(Cc::Ne, not_taken);
                    }
                }

                // Taken exit (direct-linked):
                self.emit_direct_exit(target, prior_cycles + cost);

                // Not-taken exit (direct-linked fallthrough):
                self.a.bind(not_taken);
                self.emit_direct_exit(fallthrough, prior_cycles + cost);
                LowerOutcome::Terminated
            }

            // --- Fast MEM1 Integer Loads & Stores ---
            32 => self.lower_mem1_load(pc, prior_cycles, inst, 4, false, false, false, false),
            33 => self.lower_mem1_load(pc, prior_cycles, inst, 4, false, false, false, true),
            34 => self.lower_mem1_load(pc, prior_cycles, inst, 1, false, false, false, false),
            35 => self.lower_mem1_load(pc, prior_cycles, inst, 1, false, false, false, true),
            36 => self.lower_mem1_store(pc, prior_cycles, inst, 4, false, false, false),
            37 => self.lower_mem1_store(pc, prior_cycles, inst, 4, false, false, true),
            38 => self.lower_mem1_store(pc, prior_cycles, inst, 1, false, false, false),
            39 => self.lower_mem1_store(pc, prior_cycles, inst, 1, false, false, true),
            40 => self.lower_mem1_load(pc, prior_cycles, inst, 2, false, false, false, false),
            41 => self.lower_mem1_load(pc, prior_cycles, inst, 2, false, false, false, true),
            42 => self.lower_mem1_load(pc, prior_cycles, inst, 2, true, false, false, false),
            43 => self.lower_mem1_load(pc, prior_cycles, inst, 2, true, false, false, true),
            44 => self.lower_mem1_store(pc, prior_cycles, inst, 2, false, false, false),
            45 => self.lower_mem1_store(pc, prior_cycles, inst, 2, false, false, true),

            // --- Table 19 (bclr, bcctr, CR ops, isync) ---
            19 => self.lower_table19(pc, inst, prior_cycles, cost),

            // --- Table 31 (Integer ALU, shifts, indexed loads/stores, fast SPR/CR) ---
            31 => self.lower_table31(pc, inst, prior_cycles),

            // --- Table 4 (Paired Singles SSE2 fast paths) ---
            4 => self.lower_table4(pc, inst, prior_cycles),

            // --- Table 63 (Scalar Double FPU SSE2 fast paths) ---
            63 => self.lower_table63(pc, inst, prior_cycles),

            _ => LowerOutcome::Fallback,
        }
    }

    fn lower_table19(&mut self, pc: u32, inst: u32, prior_cycles: u32, cost: u32) -> LowerOutcome {
        match decode::subop10(inst) {
            150 => LowerOutcome::Continue, // isync
            0 => {
                // mcrf
                let s_shift = (28 - 4 * decode::crfs(inst)) as u8;
                let d_shift = (28 - 4 * decode::crfd(inst)) as u8;
                self.a.mov32_rm(Reg::Rax, Reg::Rbp, offset_of!(JitContext, cr) as i32);
                self.a.mov32_rr(Reg::Rdx, Reg::Rax);
                self.a.shr32_ri(Reg::Rdx, s_shift);
                self.a.and32_ri(Reg::Rdx, 0xF);
                self.a.shl32_ri(Reg::Rdx, d_shift);
                self.a.and32_ri(Reg::Rax, !(0xFu32 << d_shift));
                self.a.or32_rr(Reg::Rax, Reg::Rdx);
                self.a.mov32_mr(Reg::Rbp, offset_of!(JitContext, cr) as i32, Reg::Rax);
                LowerOutcome::Continue
            }
            33 | 129 | 193 | 225 | 257 | 289 | 417 | 449 => {
                // CR bit logical ops.
                let crba = decode::crba(inst);
                let crbb = decode::crbb(inst);
                let crbd = decode::crbd(inst);
                self.a.mov32_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, cr) as i32);
                self.a.mov32_rr(Reg::Rax, Reg::R8);
                self.a.shr32_ri(Reg::Rax, (31 - crba) as u8);
                self.a.and32_ri(Reg::Rax, 1);
                self.a.mov32_rr(Reg::Rdx, Reg::R8);
                self.a.shr32_ri(Reg::Rdx, (31 - crbb) as u8);
                self.a.and32_ri(Reg::Rdx, 1);
                match decode::subop10(inst) {
                    257 => self.a.and32_rr(Reg::Rax, Reg::Rdx), // crand
                    129 => {
                        self.a.xor32_ri(Reg::Rdx, 1);
                        self.a.and32_rr(Reg::Rax, Reg::Rdx);
                    }
                    289 => {
                        self.a.xor32_rr(Reg::Rax, Reg::Rdx);
                        self.a.xor32_ri(Reg::Rax, 1);
                    }
                    225 => {
                        self.a.and32_rr(Reg::Rax, Reg::Rdx);
                        self.a.xor32_ri(Reg::Rax, 1);
                    }
                    33 => {
                        self.a.or32_rr(Reg::Rax, Reg::Rdx);
                        self.a.xor32_ri(Reg::Rax, 1);
                    }
                    449 => self.a.or32_rr(Reg::Rax, Reg::Rdx), // cror
                    417 => {
                        self.a.xor32_ri(Reg::Rdx, 1);
                        self.a.or32_rr(Reg::Rax, Reg::Rdx);
                    }
                    _ => self.a.xor32_rr(Reg::Rax, Reg::Rdx), // crxor
                }
                self.a.shl32_ri(Reg::Rax, (31 - crbd) as u8);
                self.a.and32_ri(Reg::R8, !(1u32 << (31 - crbd)));
                self.a.or32_rr(Reg::R8, Reg::Rax);
                self.a.mov32_mr(Reg::Rbp, offset_of!(JitContext, cr) as i32, Reg::R8);
                LowerOutcome::Continue
            }
            16 | 528 => {
                // bclr / bcctr -> fast indirect jump via dispatch_stub!
                let is_ctr = decode::subop10(inst) == 528;
                let bo = decode::bo(inst);
                let bi = decode::bi(inst);
                let fallthrough = pc.wrapping_add(4);
                let not_taken = self.a.label();

                self.a.mov64_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, spr_ptr) as i32);
                // Read target before LK overwrites LR!
                let target_spr = if is_ctr { spr::CTR } else { spr::LR };
                self.a.mov32_rm(Reg::Rax, Reg::R8, (target_spr * 4) as i32);
                self.a.and32_ri(Reg::Rax, !3);

                if decode::lk(inst) {
                    self.a.mov32_mi(Reg::R8, (spr::LR * 4) as i32, fallthrough);
                }

                if !is_ctr && (bo & 4) == 0 {
                    self.a.mov32_rm(Reg::Rdx, Reg::R8, (spr::CTR * 4) as i32);
                    self.a.add32_ri(Reg::Rdx, -1);
                    self.a.mov32_mr(Reg::R8, (spr::CTR * 4) as i32, Reg::Rdx);
                    self.a.test32_rr(Reg::Rdx, Reg::Rdx);
                    self.a.jcc(if (bo & 2) != 0 { Cc::Ne } else { Cc::E }, not_taken);
                }

                if (bo & 16) == 0 {
                    self.a.mov32_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, cr) as i32);
                    self.a.test32_ri(Reg::Rdx, 1u32 << (31 - bi));
                    self.a.jcc(if (bo & 8) != 0 { Cc::E } else { Cc::Ne }, not_taken);
                }

                // Taken: add cycles and dispatch via direct-mapped table.
                self.a.add64_ri(Reg::R14, (prior_cycles + cost) as i32);
                self.a.jmp_m(Reg::Rbp, offset_of!(JitContext, dispatch_stub) as i32);

                // Not taken: direct-linked fallthrough.
                self.a.bind(not_taken);
                self.emit_direct_exit(fallthrough, prior_cycles + cost);
                LowerOutcome::Terminated
            }
            _ => LowerOutcome::Fallback,
        }
    }

    fn lower_table31(&mut self, pc: u32, inst: u32, prior_cycles: u32) -> LowerOutcome {
        let sub = decode::subop10(inst);
        match sub {
            0 | 32 => {
                // cmp / cmpl
                self.load_gpr(Reg::Rax, decode::ra(inst));
                self.load_gpr(Reg::Rdx, decode::rb(inst));
                self.a.cmp32_rr(Reg::Rax, Reg::Rdx);
                self.emit_set_cr_field_from_cmp(decode::crfd(inst), sub == 0);
                LowerOutcome::Continue
            }
            266 => {
                // add[.] (OE=0)
                self.load_gpr(Reg::Rax, decode::ra(inst));
                self.load_gpr(Reg::Rdx, decode::rb(inst));
                self.a.add32_rr(Reg::Rax, Reg::Rdx);
                self.store_gpr(decode::rd(inst), Reg::Rax);
                if decode::rc(inst) {
                    self.emit_update_cr0(Reg::Rax);
                }
                LowerOutcome::Continue
            }
            10 => {
                // addc[.] (OE=0)
                self.load_gpr(Reg::Rax, decode::ra(inst));
                self.load_gpr(Reg::Rdx, decode::rb(inst));
                self.a.add32_rr(Reg::Rax, Reg::Rdx);
                self.emit_set_xer_ca_from_cf();
                self.store_gpr(decode::rd(inst), Reg::Rax);
                if decode::rc(inst) {
                    self.emit_update_cr0(Reg::Rax);
                }
                LowerOutcome::Continue
            }
            138 | 202 => {
                // adde[.] / addze[.] (OE=0)
                self.load_gpr(Reg::Rax, decode::ra(inst));
                if sub == 138 {
                    self.load_gpr(Reg::Rdx, decode::rb(inst));
                } else {
                    self.a.xor32_rr(Reg::Rdx, Reg::Rdx);
                }
                // Load XER.CA (bit 29) into host CF via `shl r8, 3` (`bit 29 -> CF`).
                self.a.mov32_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, xer) as i32);
                self.a.shl32_ri(Reg::R8, 3);
                self.a.adc32_rr(Reg::Rax, Reg::Rdx);
                self.emit_set_xer_ca_from_cf();
                self.store_gpr(decode::rd(inst), Reg::Rax);
                if decode::rc(inst) {
                    self.emit_update_cr0(Reg::Rax);
                }
                LowerOutcome::Continue
            }
            40 => {
                // subf[.] rD = rB - rA (OE=0)
                self.load_gpr(Reg::Rax, decode::rb(inst));
                self.load_gpr(Reg::Rdx, decode::ra(inst));
                self.a.sub32_rr(Reg::Rax, Reg::Rdx);
                self.store_gpr(decode::rd(inst), Reg::Rax);
                if decode::rc(inst) {
                    self.emit_update_cr0(Reg::Rax);
                }
                LowerOutcome::Continue
            }
            104 => {
                // neg[.] (OE=0)
                self.load_gpr(Reg::Rax, decode::ra(inst));
                self.a.neg32(Reg::Rax);
                self.store_gpr(decode::rd(inst), Reg::Rax);
                if decode::rc(inst) {
                    self.emit_update_cr0(Reg::Rax);
                }
                LowerOutcome::Continue
            }
            235 => {
                // mullw[.] (OE=0)
                self.load_gpr(Reg::Rax, decode::ra(inst));
                self.load_gpr(Reg::Rdx, decode::rb(inst));
                self.a.imul32_rr(Reg::Rax, Reg::Rdx);
                self.store_gpr(decode::rd(inst), Reg::Rax);
                if decode::rc(inst) {
                    self.emit_update_cr0(Reg::Rax);
                }
                LowerOutcome::Continue
            }
            75 | 11 => {
                // mulhw[.] / mulhwu[.]
                self.load_gpr(Reg::Rax, decode::ra(inst));
                self.load_gpr(Reg::Rcx, decode::rb(inst));
                if sub == 75 {
                    self.a.imul32_edx_eax(Reg::Rcx);
                } else {
                    self.a.mul32_edx_eax(Reg::Rcx);
                }
                self.store_gpr(decode::rd(inst), Reg::Rdx);
                if decode::rc(inst) {
                    self.emit_update_cr0(Reg::Rdx);
                }
                LowerOutcome::Continue
            }
            28 | 60 | 444 | 412 | 316 | 476 | 124 | 284 => {
                // and, andc, or, orc, xor, nand, nor, eqv
                self.load_gpr(Reg::Rax, decode::rs(inst));
                self.load_gpr(Reg::Rdx, decode::rb(inst));
                match sub {
                    28 => self.a.and32_rr(Reg::Rax, Reg::Rdx),
                    60 => {
                        self.a.not32(Reg::Rdx);
                        self.a.and32_rr(Reg::Rax, Reg::Rdx);
                    }
                    444 => self.a.or32_rr(Reg::Rax, Reg::Rdx),
                    412 => {
                        self.a.not32(Reg::Rdx);
                        self.a.or32_rr(Reg::Rax, Reg::Rdx);
                    }
                    316 => self.a.xor32_rr(Reg::Rax, Reg::Rdx),
                    476 => {
                        self.a.and32_rr(Reg::Rax, Reg::Rdx);
                        self.a.not32(Reg::Rax);
                    }
                    124 => {
                        self.a.or32_rr(Reg::Rax, Reg::Rdx);
                        self.a.not32(Reg::Rax);
                    }
                    _ => {
                        self.a.xor32_rr(Reg::Rax, Reg::Rdx);
                        self.a.not32(Reg::Rax);
                    }
                }
                self.store_gpr(decode::ra(inst), Reg::Rax);
                if decode::rc(inst) {
                    self.emit_update_cr0(Reg::Rax);
                }
                LowerOutcome::Continue
            }
            26 => {
                // cntlzw[.]
                self.load_gpr(Reg::Rdx, decode::rs(inst));
                self.a.mov32_ri(Reg::Rax, 32);
                self.a.bsr32(Reg::Rcx, Reg::Rdx);
                let done = self.a.label();
                self.a.jcc(Cc::E, done);
                self.a.mov32_ri(Reg::Rax, 31);
                self.a.sub32_rr(Reg::Rax, Reg::Rcx);
                self.a.bind(done);
                self.store_gpr(decode::ra(inst), Reg::Rax);
                if decode::rc(inst) {
                    self.emit_update_cr0(Reg::Rax);
                }
                LowerOutcome::Continue
            }
            954 => {
                // extsb[.]
                self.load_gpr(Reg::Rax, decode::rs(inst));
                self.a.movsx8_rr(Reg::Rax, Reg::Rax);
                self.store_gpr(decode::ra(inst), Reg::Rax);
                if decode::rc(inst) {
                    self.emit_update_cr0(Reg::Rax);
                }
                LowerOutcome::Continue
            }
            922 => {
                // extsh[.]
                self.load_gpr(Reg::Rax, decode::rs(inst));
                self.a.movsx16_rr(Reg::Rax, Reg::Rax);
                self.store_gpr(decode::ra(inst), Reg::Rax);
                if decode::rc(inst) {
                    self.emit_update_cr0(Reg::Rax);
                }
                LowerOutcome::Continue
            }
            24 | 536 => {
                // slw[.] / srw[.]
                self.load_gpr(Reg::Rax, decode::rs(inst));
                self.load_gpr(Reg::Rcx, decode::rb(inst));
                if sub == 24 {
                    self.a.shl32_cl(Reg::Rax);
                } else {
                    self.a.shr32_cl(Reg::Rax);
                }
                self.a.xor32_rr(Reg::Rdx, Reg::Rdx);
                self.a.test32_ri(Reg::Rcx, 0x20);
                self.a.cmov32(Cc::Ne, Reg::Rax, Reg::Rdx);
                self.store_gpr(decode::ra(inst), Reg::Rax);
                if decode::rc(inst) {
                    self.emit_update_cr0(Reg::Rax);
                }
                LowerOutcome::Continue
            }
            824 => {
                // srawi[.]
                let sh = decode::sh(inst);
                self.load_gpr(Reg::Rax, decode::rs(inst));
                if sh == 0 {
                    // CA = 0
                    self.a.mov32_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, xer) as i32);
                    self.a.and32_ri(Reg::Rdx, !xer_bits::CA);
                    self.a.mov32_mr(Reg::Rbp, offset_of!(JitContext, xer) as i32, Reg::Rdx);
                } else {
                    // Carry = (rs < 0) && ((rs << (32 - sh)) != 0).
                    self.a.mov32_rr(Reg::Rcx, Reg::Rax);
                    self.a.sar32_ri(Reg::Rax, sh as u8);
                    self.a.mov32_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, xer) as i32);
                    self.a.and32_ri(Reg::R8, !xer_bits::CA);
                    let no_ca = self.a.label();
                    self.a.test32_rr(Reg::Rcx, Reg::Rcx);
                    self.a.jcc(Cc::Ns, no_ca);
                    self.a.shl32_ri(Reg::Rcx, (32 - sh) as u8);
                    self.a.test32_rr(Reg::Rcx, Reg::Rcx);
                    self.a.jcc(Cc::E, no_ca);
                    self.a.or32_ri(Reg::R8, xer_bits::CA);
                    self.a.bind(no_ca);
                    self.a.mov32_mr(Reg::Rbp, offset_of!(JitContext, xer) as i32, Reg::R8);
                }
                self.store_gpr(decode::ra(inst), Reg::Rax);
                if decode::rc(inst) {
                    self.emit_update_cr0(Reg::Rax);
                }
                LowerOutcome::Continue
            }
            19 => {
                // mfcr
                self.a.mov32_rm(Reg::Rax, Reg::Rbp, offset_of!(JitContext, cr) as i32);
                self.store_gpr(decode::rd(inst), Reg::Rax);
                LowerOutcome::Continue
            }
            144 => {
                // mtcrf
                let crm = decode::crm(inst);
                self.load_gpr(Reg::Rax, decode::rs(inst));
                if crm == 0xFF {
                    self.a.mov32_mr(Reg::Rbp, offset_of!(JitContext, cr) as i32, Reg::Rax);
                } else {
                    let mut mask = 0u32;
                    for i in 0..8 {
                        if (crm & (1 << i)) != 0 {
                            mask |= 0xFu32 << (i * 4);
                        }
                    }
                    self.a.and32_ri(Reg::Rax, mask);
                    self.a.mov32_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, cr) as i32);
                    self.a.and32_ri(Reg::Rdx, !mask);
                    self.a.or32_rr(Reg::Rdx, Reg::Rax);
                    self.a.mov32_mr(Reg::Rbp, offset_of!(JitContext, cr) as i32, Reg::Rdx);
                }
                LowerOutcome::Continue
            }
            339 => {
                // mfspr (LR, CTR, XER fast path)
                match decode::spr_index(inst) {
                    spr::LR => {
                        self.a.mov64_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, spr_ptr) as i32);
                        self.a.mov32_rm(Reg::Rax, Reg::R8, (spr::LR * 4) as i32);
                        self.store_gpr(decode::rd(inst), Reg::Rax);
                        LowerOutcome::Continue
                    }
                    spr::CTR => {
                        self.a.mov64_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, spr_ptr) as i32);
                        self.a.mov32_rm(Reg::Rax, Reg::R8, (spr::CTR * 4) as i32);
                        self.store_gpr(decode::rd(inst), Reg::Rax);
                        LowerOutcome::Continue
                    }
                    spr::XER => {
                        self.a.mov32_rm(Reg::Rax, Reg::Rbp, offset_of!(JitContext, xer) as i32);
                        self.store_gpr(decode::rd(inst), Reg::Rax);
                        LowerOutcome::Continue
                    }
                    _ => LowerOutcome::Fallback,
                }
            }
            467 => {
                // mtspr (LR, CTR fast path)
                match decode::spr_index(inst) {
                    spr::LR => {
                        self.load_gpr(Reg::Rax, decode::rs(inst));
                        self.a.mov64_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, spr_ptr) as i32);
                        self.a.mov32_mr(Reg::R8, (spr::LR * 4) as i32, Reg::Rax);
                        LowerOutcome::Continue
                    }
                    spr::CTR => {
                        self.load_gpr(Reg::Rax, decode::rs(inst));
                        self.a.mov64_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, spr_ptr) as i32);
                        self.a.mov32_mr(Reg::R8, (spr::CTR * 4) as i32, Reg::Rax);
                        LowerOutcome::Continue
                    }
                    _ => LowerOutcome::Fallback,
                }
            }
            23 => self.lower_mem1_load(pc, prior_cycles, inst, 4, false, false, true, false),
            55 => self.lower_mem1_load(pc, prior_cycles, inst, 4, false, false, true, true),
            87 => self.lower_mem1_load(pc, prior_cycles, inst, 1, false, false, true, false),
            119 => self.lower_mem1_load(pc, prior_cycles, inst, 1, false, false, true, true),
            151 => self.lower_mem1_store(pc, prior_cycles, inst, 4, false, true, false),
            183 => self.lower_mem1_store(pc, prior_cycles, inst, 4, false, true, true),
            215 => self.lower_mem1_store(pc, prior_cycles, inst, 1, false, true, false),
            247 => self.lower_mem1_store(pc, prior_cycles, inst, 1, false, true, true),
            279 => self.lower_mem1_load(pc, prior_cycles, inst, 2, false, false, true, false),
            311 => self.lower_mem1_load(pc, prior_cycles, inst, 2, false, false, true, true),
            343 => self.lower_mem1_load(pc, prior_cycles, inst, 2, true, false, true, false),
            375 => self.lower_mem1_load(pc, prior_cycles, inst, 2, true, false, true, true),
            407 => self.lower_mem1_store(pc, prior_cycles, inst, 2, false, true, false),
            439 => self.lower_mem1_store(pc, prior_cycles, inst, 2, false, true, true),
            534 => self.lower_mem1_load(pc, prior_cycles, inst, 4, false, true, true, false),
            662 => self.lower_mem1_store(pc, prior_cycles, inst, 4, true, true, false),
            790 => self.lower_mem1_load(pc, prior_cycles, inst, 2, false, true, true, false),
            918 => self.lower_mem1_store(pc, prior_cycles, inst, 2, true, true, false),
            246 | 278 | 598 | 854 => LowerOutcome::Continue, // dcbtst, dcbt, sync, eieio
            _ => LowerOutcome::Fallback,
        }
    }

    fn lower_table4(&mut self, pc: u32, inst: u32, prior_cycles: u32) -> LowerOutcome {
        if !self.cfg.ps_fast || decode::rc(inst) {
            return LowerOutcome::Fallback;
        }
        let fpr_stride = core::mem::size_of::<Fpr>() as i32;
        let ps0_off = offset_of!(Fpr, ps0) as i32;
        let ps1_off = offset_of!(Fpr, ps1) as i32;
        let packed_layout = fpr_stride == 16 && ps0_off == 0 && ps1_off == 8;

        let fd = decode::rd(inst) as i32;
        let fa = decode::ra(inst) as i32;
        let fb = decode::rb(inst) as i32;

        // 5-bit A-form arithmetic Paired Singles (`ps_add`, `ps_sub`, `ps_mul`, `ps_muls0`, `ps_muls1`, `ps_sel`).
        match decode::subop5(inst) {
            20 | 21 | 25 | 12 | 13 if packed_layout => {
                let op5 = decode::subop5(inst);
                let slow_lbl = self.make_slow_exit(pc, prior_cycles);
                let fc = decode::fc(inst) as i32;
                self.a.mov64_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, fpr_ptr) as i32);
                self.a.movupd_xm(Xmm::Xmm0, Reg::R8, fa * 16);
                match op5 {
                    21 => {
                        self.a.movupd_xm(Xmm::Xmm1, Reg::R8, fb * 16);
                        self.a.addpd(Xmm::Xmm0, Xmm::Xmm1);
                    }
                    20 => {
                        self.a.movupd_xm(Xmm::Xmm1, Reg::R8, fb * 16);
                        self.a.subpd(Xmm::Xmm0, Xmm::Xmm1);
                    }
                    25 | 12 | 13 => {
                        self.a.movupd_xm(Xmm::Xmm1, Reg::R8, fc * 16);
                        if op5 == 12 {
                            self.a.shufpd(Xmm::Xmm1, Xmm::Xmm1, 0b00); // [c.ps0, c.ps0]
                        } else if op5 == 13 {
                            self.a.shufpd(Xmm::Xmm1, Xmm::Xmm1, 0b11); // [c.ps1, c.ps1]
                        }
                        // Ensure Force25Bit(c) == c (low 29 bits == 0, true for all f32-sourced values).
                        self.a.movq_rx(Reg::Rax, Xmm::Xmm1);
                        self.a.test32_ri(Reg::Rax, 0x1FFF_FFFF);
                        self.a.jcc(Cc::Ne, slow_lbl);
                        self.a.movupd_xm(Xmm::Xmm2, Reg::R8, fc * 16);
                        if op5 == 25 {
                            self.a.shufpd(Xmm::Xmm2, Xmm::Xmm2, 0b01); // lane 1 -> low
                            self.a.movq_rx(Reg::Rax, Xmm::Xmm2);
                            self.a.test32_ri(Reg::Rax, 0x1FFF_FFFF);
                            self.a.jcc(Cc::Ne, slow_lbl);
                        }
                        self.a.mulpd(Xmm::Xmm0, Xmm::Xmm1);
                    }
                    _ => unreachable!(),
                }
                // Round both lanes to IEEE-754 single and widen back to f64 (RN=0, NI=0).
                self.a.cvtpd2ps(Xmm::Xmm2, Xmm::Xmm0);
                self.a.cvtps2pd(Xmm::Xmm2, Xmm::Xmm2);

                // Check lane 1 of raw result is finite (not Inf/NaN -> no FPSCR VX*/FI/FR change).
                self.a.shufpd(Xmm::Xmm0, Xmm::Xmm0, 0b01);
                self.a.movq_rx(Reg::Rcx, Xmm::Xmm0);
                self.a.add64_rr(Reg::Rcx, Reg::Rcx);
                self.a.shr64_ri(Reg::Rcx, 53);
                self.a.cmp32_ri(Reg::Rcx, 0x7FF);
                self.a.jcc(Cc::E, slow_lbl);

                // Check lane 0 of rounded result is exact +/-0.0 or finite normal f32 (exp 897..=1150).
                self.a.movq_rx(Reg::Rax, Xmm::Xmm2);
                self.a.mov64_rr(Reg::Rcx, Reg::Rax);
                self.a.add64_rr(Reg::Rcx, Reg::Rcx);
                let lane0_ok = self.a.label();
                self.a.jcc(Cc::E, lane0_ok);
                self.a.shr64_ri(Reg::Rcx, 53);
                self.a.add32_ri(Reg::Rcx, -897);
                self.a.cmp32_ri(Reg::Rcx, 253);
                self.a.jcc(Cc::A, slow_lbl);
                self.a.bind(lane0_ok);

                // Safe fast path: store paired result and update FPSCR.FPRF from lane 0 (`rax`).
                self.a.movupd_mx(Reg::R8, fd * 16, Xmm::Xmm2);
                self.emit_update_fprf_normal_or_zero();
                return LowerOutcome::Continue;
            }
            23 if packed_layout => {
                // ps_sel: lane i = (a[i] >= 0.0) ? c[i] : b[i] (NaN selects b[i]).
                let fc = decode::fc(inst) as i32;
                self.a.mov64_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, fpr_ptr) as i32);
                self.a.pxor_self(Xmm::Xmm3);
                for lane_off in [0i32, 8i32] {
                    self.a.movsd_xm(Xmm::Xmm0, Reg::R8, fa * 16 + lane_off);
                    self.a.movsd_xm(Xmm::Xmm1, Reg::R8, fb * 16 + lane_off);
                    let pick_b = self.a.label();
                    self.a.ucomisd(Xmm::Xmm0, Xmm::Xmm3);
                    self.a.jcc(Cc::P, pick_b); // NaN -> pick b
                    self.a.jcc(Cc::B, pick_b); // < 0.0 -> pick b
                    self.a.movsd_xm(Xmm::Xmm1, Reg::R8, fc * 16 + lane_off);
                    self.a.bind(pick_b);
                    self.a.movsd_mx(Reg::R8, fd * 16 + lane_off, Xmm::Xmm1);
                }
                return LowerOutcome::Continue;
            }
            _ => {}
        }

        // 10-bit X-form Paired Singles (bit-exact, zero FPSCR changes!).
        match decode::subop10(inst) {
            72 if packed_layout => {
                // ps_mr
                self.a.mov64_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, fpr_ptr) as i32);
                self.a.movupd_xm(Xmm::Xmm0, Reg::R8, fb * 16);
                self.a.movupd_mx(Reg::R8, fd * 16, Xmm::Xmm0);
                LowerOutcome::Continue
            }
            40 | 136 | 264 => {
                // ps_neg, ps_nabs, ps_abs (exact 64-bit sign-bit ops on both lanes)
                let sub = decode::subop10(inst);
                self.a.mov64_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, fpr_ptr) as i32);
                for lane_off in [ps0_off, ps1_off] {
                    self.a.mov32_rm(Reg::Rax, Reg::R8, fb * fpr_stride + lane_off);
                    self.a.mov32_rm(Reg::Rdx, Reg::R8, fb * fpr_stride + lane_off + 4);
                    match sub {
                        40 => self.a.xor32_ri(Reg::Rdx, 0x8000_0000),
                        136 => self.a.or32_ri(Reg::Rdx, 0x8000_0000),
                        _ => self.a.and32_ri(Reg::Rdx, 0x7FFF_FFFF),
                    }
                    self.a.mov32_mr(Reg::R8, fd * fpr_stride + lane_off, Reg::Rax);
                    self.a.mov32_mr(Reg::R8, fd * fpr_stride + lane_off + 4, Reg::Rdx);
                }
                LowerOutcome::Continue
            }
            528 | 560 | 592 | 624 if packed_layout => {
                // ps_merge00, ps_merge01, ps_merge10, ps_merge11 via SSE2 shufpd!
                let imm = match decode::subop10(inst) {
                    528 => 0b00, // [a.ps0, b.ps0]
                    560 => 0b10, // [a.ps0, b.ps1]
                    592 => 0b01, // [a.ps1, b.ps0]
                    _ => 0b11,   // [a.ps1, b.ps1]
                };
                self.a.mov64_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, fpr_ptr) as i32);
                self.a.movupd_xm(Xmm::Xmm0, Reg::R8, fa * 16);
                self.a.movupd_xm(Xmm::Xmm1, Reg::R8, fb * 16);
                self.a.shufpd(Xmm::Xmm0, Xmm::Xmm1, imm);
                self.a.movupd_mx(Reg::R8, fd * 16, Xmm::Xmm0);
                LowerOutcome::Continue
            }
            _ => LowerOutcome::Fallback,
        }
    }

    fn lower_table63(&mut self, pc: u32, inst: u32, prior_cycles: u32) -> LowerOutcome {
        if !self.cfg.fp_fast || decode::rc(inst) {
            return LowerOutcome::Fallback;
        }
        let fpr_stride = core::mem::size_of::<Fpr>() as i32;
        let ps0_off = offset_of!(Fpr, ps0) as i32;
        let fd = decode::rd(inst) as i32;
        let fa = decode::ra(inst) as i32;
        let fb = decode::rb(inst) as i32;
        let fc = decode::fc(inst) as i32;

        // 5-bit A-form scalar double ops (`fadd`, `fsub`, `fmul`, `fsel`).
        match decode::subop5(inst) {
            20 | 21 | 25 => {
                let op5 = decode::subop5(inst);
                let slow_lbl = self.make_slow_exit(pc, prior_cycles);
                self.a.mov64_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, fpr_ptr) as i32);
                self.a.movsd_xm(Xmm::Xmm0, Reg::R8, fa * fpr_stride + ps0_off);
                match op5 {
                    21 => {
                        self.a.movsd_xm(Xmm::Xmm1, Reg::R8, fb * fpr_stride + ps0_off);
                        self.a.addsd(Xmm::Xmm0, Xmm::Xmm1);
                    }
                    20 => {
                        self.a.movsd_xm(Xmm::Xmm1, Reg::R8, fb * fpr_stride + ps0_off);
                        self.a.subsd(Xmm::Xmm0, Xmm::Xmm1);
                    }
                    _ => {
                        self.a.movsd_xm(Xmm::Xmm1, Reg::R8, fc * fpr_stride + ps0_off);
                        self.a.mulsd(Xmm::Xmm0, Xmm::Xmm1);
                    }
                }
                // Check result in rax is exact +/-0.0 or finite normal f64 (exp 1..=0x7FE).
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

                self.a.movsd_mx(Reg::R8, fd * fpr_stride + ps0_off, Xmm::Xmm0);
                if op5 == 25 {
                    // fmul clears FI/FR.
                    self.a.mov32_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, fpscr) as i32);
                    self.a.and32_ri(Reg::Rdx, !(fpscr_bits::FI | fpscr_bits::FR));
                    self.a.mov32_mr(Reg::Rbp, offset_of!(JitContext, fpscr) as i32, Reg::Rdx);
                }
                self.emit_update_fprf_normal_or_zero();
                return LowerOutcome::Continue;
            }
            23 => {
                // fsel: fd.ps0 = (fa.ps0 >= -0.0) ? fc.ps0 : fb.ps0 (NaN -> fb.ps0).
                self.a.mov64_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, fpr_ptr) as i32);
                self.a.pxor_self(Xmm::Xmm3);
                self.a.movsd_xm(Xmm::Xmm0, Reg::R8, fa * fpr_stride + ps0_off);
                self.a.movsd_xm(Xmm::Xmm1, Reg::R8, fb * fpr_stride + ps0_off);
                let pick_b = self.a.label();
                self.a.ucomisd(Xmm::Xmm0, Xmm::Xmm3);
                self.a.jcc(Cc::P, pick_b);
                self.a.jcc(Cc::B, pick_b);
                self.a.movsd_xm(Xmm::Xmm1, Reg::R8, fc * fpr_stride + ps0_off);
                self.a.bind(pick_b);
                self.a.movsd_mx(Reg::R8, fd * fpr_stride + ps0_off, Xmm::Xmm1);
                return LowerOutcome::Continue;
            }
            _ => {}
        }

        // Bit-exact double moves & sign-bit ops (zero FPSCR changes!).
        match decode::subop10(inst) {
            72 => {
                // fmr
                self.a.mov64_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, fpr_ptr) as i32);
                self.a.movsd_xm(Xmm::Xmm0, Reg::R8, fb * fpr_stride + ps0_off);
                self.a.movsd_mx(Reg::R8, fd * fpr_stride + ps0_off, Xmm::Xmm0);
                LowerOutcome::Continue
            }
            40 | 136 | 264 => {
                // fneg, fnabs, fabs
                let sub = decode::subop10(inst);
                self.a.mov64_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, fpr_ptr) as i32);
                self.a.mov32_rm(Reg::Rax, Reg::R8, fb * fpr_stride + ps0_off);
                self.a.mov32_rm(Reg::Rdx, Reg::R8, fb * fpr_stride + ps0_off + 4);
                match sub {
                    40 => self.a.xor32_ri(Reg::Rdx, 0x8000_0000),
                    136 => self.a.or32_ri(Reg::Rdx, 0x8000_0000),
                    _ => self.a.and32_ri(Reg::Rdx, 0x7FFF_FFFF),
                }
                self.a.mov32_mr(Reg::R8, fd * fpr_stride + ps0_off, Reg::Rax);
                self.a.mov32_mr(Reg::R8, fd * fpr_stride + ps0_off + 4, Reg::Rdx);
                LowerOutcome::Continue
            }
            _ => LowerOutcome::Fallback,
        }
    }

    fn emit_out_of_line_stubs(&mut self) {
        for (lbl, target_pc) in core::mem::take(&mut self.limit_exits) {
            self.a.bind(lbl);
            self.a.mov32_mi(Reg::Rbp, offset_of!(JitContext, pc) as i32, target_pc);
            self.a.mov32_mi(
                Reg::Rbp,
                offset_of!(JitContext, exit_reason) as i32,
                exit_reason::LIMIT,
            );
            self.a.jmp_m(Reg::Rbp, offset_of!(JitContext, exit_trampoline) as i32);
        }

        for ex in core::mem::take(&mut self.uncompiled_exits) {
            self.a.bind(ex.label);
            self.a.mov32_mi(Reg::Rbp, offset_of!(JitContext, pc) as i32, ex.target_pc);
            self.a.mov32_mi(
                Reg::Rbp,
                offset_of!(JitContext, exit_reason) as i32,
                exit_reason::UNCOMPILED,
            );
            self.a.jmp_m(Reg::Rbp, offset_of!(JitContext, exit_trampoline) as i32);
        }

        for ex in core::mem::take(&mut self.slow_exits) {
            self.a.bind(ex.label);
            if ex.prior_cycles != 0 {
                self.a.add64_ri(Reg::R14, ex.prior_cycles as i32);
            }
            self.a.mov32_mi(Reg::Rbp, offset_of!(JitContext, pc) as i32, ex.pc);
            if ex.is_smc {
                self.a.mov32_mr(Reg::Rbp, offset_of!(JitContext, smc_phys) as i32, Reg::Rcx);
                self.a.mov32_mi(
                    Reg::Rbp,
                    offset_of!(JitContext, exit_reason) as i32,
                    exit_reason::SMC,
                );
            } else {
                self.a.mov32_mi(
                    Reg::Rbp,
                    offset_of!(JitContext, exit_reason) as i32,
                    exit_reason::INTERP_STEP,
                );
            }
            self.a.jmp_m(Reg::Rbp, offset_of!(JitContext, exit_trampoline) as i32);
        }
    }
}
