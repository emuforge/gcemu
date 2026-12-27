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
use gc_cpu::regs::{Fpr, cr_bits, fpscr_bits, hid0_bits, msr_bits, spr, xer_bits};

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
    /// `true` when `MSR.PR == 0` (supervisor mode).
    pub supervisor: bool,
    /// `true` when `MSR.LE == 0` (big-endian mode).
    pub big_endian: bool,
    /// `true` when `MSR.FP == 1` (allows FP loads/stores and non-arithmetic moves/sign/sel).
    pub fp_enabled: bool,
    /// `true` when `MSR.FP == 1`, `FPSCR.RN == 0`, and `MSR.FE0/FE1 == 0` (allows SSE2 arithmetic
    /// fast paths for normal/zero values regardless of `FPSCR.NI`).
    pub fp_arith_fast: bool,
    /// `true` when `MSR.FP == 1 && HID2.PSE == 1`.
    pub ps_enabled: bool,
    /// `true` when `ps_enabled && HID2.LSQE == 1`.
    pub psq_enabled: bool,
    /// `true` when the host `x86_64` CPU supports VEX-128 FMA3 instructions.
    pub has_fma: bool,
}

/// Deferred out-of-line slow exit site (`EXIT_INTERP_STEP` or `EXIT_SMC`).
struct SlowExit {
    label: Label,
    pc: u32,
    prior_cycles: u32,
    is_smc: bool,
}

/// Deferred out-of-line Level-2 `word_bitmap` check for a store that hit a 4 KiB
/// code page. If no bit in `[phys, phys + size)` is set in `word_bitmap` (i.e. data
/// residing on the same 4 KiB page as compiled code), jumps straight back to
/// `resume_label` to complete the store natively without exiting to Rust.
struct SmcL2Check {
    check_label: Label,
    resume_label: Label,
    smc_exit_label: Label,
    size: u32,
}

/// Deferred out-of-line Write Gather Pipe (`0xCC00_8000`) inline store stub.
struct WgpStoreStub {
    wgp_label: Label,
    resume_label: Label,
    slow_label: Label,
    pc: u32,
    prior_cycles: u32,
    cost: u32,
    update: bool,
    ra: usize,
    kind: WgpStoreKind,
}

/// Payload type written to the inline Write Gather Pipe staging buffer.
#[derive(Clone, Copy)]
enum WgpStoreKind {
    Int { size: u32, rs: usize },
    Stfs { fs: usize },
    Stfd { fs: usize },
    PsqF32 { fs: usize, scalar: bool },
}

/// Emits `convert_to_single_ftz(rax)` -> big-endian `u32` in `eax` (clobbers `rdx`).
fn emit_ftz_conv_be(a: &mut Asm) {
    a.mov64_rr(Reg::Rdx, Reg::Rax);
    a.shr64_ri(Reg::Rdx, 52);
    a.and32_ri(Reg::Rdx, 0x7FF);
    a.cmp32_ri(Reg::Rdx, 896);
    let normal_lbl = a.label();
    let done_lbl = a.label();
    a.jcc(Cc::A, normal_lbl);
    // exp <= 896 -> signed zero (bit-exact FTZ, including +/-0.0).
    a.shr64_ri(Reg::Rax, 32);
    a.and32_ri(Reg::Rax, 0x8000_0000);
    a.jmp(done_lbl);

    a.bind(normal_lbl);
    a.mov64_rr(Reg::Rdx, Reg::Rax);
    a.shr64_ri(Reg::Rdx, 32);
    a.and32_ri(Reg::Rdx, 0xC000_0000);
    a.shr64_ri(Reg::Rax, 29);
    a.and32_ri(Reg::Rax, 0x3FFF_FFFF);
    a.or32_rr(Reg::Rax, Reg::Rdx);
    a.bind(done_lbl);
    a.bswap32(Reg::Rax);
}

/// Deferred out-of-line uncompiled branch target stub.
struct UncompiledExit {
    label: Label,
    target_pc: u32,
}

/// Returns `true` if `body` (1..=8 instructions preceding a conditional self-loop
/// `bc` back to `start_pc`) is statically proven side-effect-free and idempotent:
/// - Contains only non-update MEM1 integer loads, pure integer ALU/compare ops,
///   and cache/sync no-ops (zero stores, zero SPR/MSR writes, zero timer reads).
/// - No GPR written by `body` is read before being written in the same iteration
///   (`(written_gprs & read_before_write_gprs) == 0`), guaranteeing every subsequent
///   iteration until `limit` computes identical registers, CR, and branch outcome.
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
            // Non-update D-form MEM1 integer loads (`lwz`, `lbz`, `lhz`, `lha`).
            32 | 34 | 40 | 42 => {
                let ra = decode::ra(inst);
                if ra != 0 {
                    mark_read(ra, written_gprs, &mut read_before_write);
                }
                written_gprs |= 1u32 << decode::rd(inst);
            }
            // `addi`, `addis`
            14 | 15 => {
                let ra = decode::ra(inst);
                if ra != 0 {
                    mark_read(ra, written_gprs, &mut read_before_write);
                }
                written_gprs |= 1u32 << decode::rd(inst);
            }
            // `ori`, `oris`, `xori`, `xoris`, `andi.`, `andis.`, `rlwinm[.]`
            21 | 24..=29 => {
                mark_read(decode::rs(inst), written_gprs, &mut read_before_write);
                written_gprs |= 1u32 << decode::ra(inst);
            }
            // `cmpli`, `cmpi`
            10 | 11 => {
                mark_read(decode::ra(inst), written_gprs, &mut read_before_write);
            }
            // `isync`
            19 if decode::subop10(inst) == 150 => {}
            // Table 31 pure compares, logicals, indexed non-update loads, sync/eieio.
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
        smc_l2_checks: Vec::new(),
        wgp_stubs: Vec::new(),
        uncompiled_exits: Vec::new(),
        branch_patches: Vec::new(),
        limit_exits: Vec::new(),
        is_self_spin: false,
    };

    let mut insn_count = 0u32;
    let mut cycles = 0u32;
    let mut pc = start_pc;
    let mut terminated = false;
    let mut hit_fallback = false;

    let slice = &insts[..insts.len().min(MAX_BLOCK_INSNS)];
    for (idx, &inst) in slice.iter().enumerate() {
        let cost = decode::instruction_cycles(inst);

        // Special-case unconditional `b .` (`0x4800_0000`, self-branch without LK)
        // as an O(1) idle wait-loop fast-forward straight to `limit`!
        if idx == 0
            && decode::opcd(inst) == 18
            && !decode::lk(inst)
            && !decode::aa(inst)
            && decode::branch_li(inst) == 0
        {
            // cycles = max(cycles + 1, limit) -> land exactly on limit!
            c.a.inc32_m(Reg::Rbp, offset_of!(JitContext, wait_skips) as i32);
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
            c.is_self_spin = true;
            break;
        }

        // Check if this conditional branch closes a general 1..=8 instruction
        // side-effect-free idempotent RAM/register polling loop back to `start_pc`.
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
                hit_fallback = true;
                break;
            }
        }
    }

    if insn_count == 0 {
        return None;
    }

    if !terminated {
        if hit_fallback {
            // Stopped on an unlowered instruction: commit cycles and step once in interpreter.
            c.a.add64_ri(Reg::R14, cycles as i32);
            c.a.mov32_mi(Reg::Rbp, offset_of!(JitContext, pc) as i32, pc);
            c.a.mov32_mi(
                Reg::Rbp,
                offset_of!(JitContext, exit_reason) as i32,
                exit_reason::INTERP_STEP,
            );
            c.a.jmp_m(Reg::Rbp, offset_of!(JitContext, exit_trampoline) as i32);
        } else {
            // Stopped at 4 KiB page boundary or MAX_BLOCK_INSNS: chain directly to next block!
            c.emit_direct_exit(pc, cycles);
        }
    }

    c.emit_out_of_line_stubs();
    let code = c.a.finish().to_vec();

    Some(CompiledX64Block {
        code,
        insn_count,
        cycles,
        branch_patches: c.branch_patches,
        is_self_spin: c.is_self_spin,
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
    smc_l2_checks: Vec<SmcL2Check>,
    wgp_stubs: Vec<WgpStoreStub>,
    uncompiled_exits: Vec<UncompiledExit>,
    limit_exits: Vec<(Label, u32)>,
    branch_patches: Vec<JmpPatch>,
    is_self_spin: bool,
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

    /// Emits an O(1) cycle-exact fast-forward exit for a statically proven
    /// side-effect-free idempotent RAM/register polling loop returning to `start_pc`.
    ///
    /// After iteration 1 completes (`R14 += block_cycles`), if `R14 < limit`,
    /// advances `R14` by `ceil((limit - R14) / block_cycles) * block_cycles` and
    /// exits with `exit_reason::LIMIT` at `start_pc`, matching single-stepping
    /// cycle-for-cycle and register-for-register.
    fn emit_poll_fast_forward_exit(&mut self, target_pc: u32, block_cycles: u32) {
        self.is_self_spin = true;
        self.a.inc32_m(Reg::Rbp, offset_of!(JitContext, wait_skips) as i32);
        self.a.add64_ri(Reg::R14, block_cycles as i32);
        let limit_lbl = self.a.label();
        self.limit_exits.push((limit_lbl, target_pc));
        self.a.cmp64_rr(Reg::R14, Reg::R15);
        self.a.jcc(Cc::Ae, limit_lbl);

        // rounds = (limit - R14 + block_cycles - 1) / block_cycles
        self.a.mov64_rr(Reg::Rax, Reg::R15);
        self.a.sub64_rr(Reg::Rax, Reg::R14);
        if block_cycles > 1 {
            self.a.add64_ri(Reg::Rax, (block_cycles - 1) as i32);
            self.a.xor32_rr(Reg::Rdx, Reg::Rdx);
            self.a.mov32_ri(Reg::Rcx, block_cycles);
            self.a.div64_rdx_rax(Reg::Rcx);
            self.a.imul64_rri(Reg::Rax, Reg::Rax, block_cycles as i32);
        }
        self.a.add64_rr(Reg::R14, Reg::Rax);
        self.a.jmp(limit_lbl);
    }

    /// Emits the two-level SMC guard for a store of `size` bytes at physical MEM1 offset `ecx`.
    ///
    /// Hot path tests `code_pages[ecx >> 12]`; if non-zero, branches out-of-line to test
    /// Level-2 `word_bitmap` bits for `[ecx, ecx + size)`. If none are set (harmless data
    /// write on a mixed code+data 4 KiB page), control jumps right back here cleanly!
    fn emit_smc_guard(&mut self, pc: u32, prior_cycles: u32, size: u32) {
        let smc_exit_label = self.make_smc_exit(pc, prior_cycles);
        let check_label = self.a.label();
        let resume_label = self.a.label();

        self.a.mov32_rr(Reg::Rdx, Reg::Rcx);
        self.a.shr32_ri(Reg::Rdx, 12);
        self.a.mov64_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, code_pages_ptr) as i32);
        self.a.movzx8_rm_sib(Reg::Rdx, Reg::R8, Reg::Rdx);
        self.a.test32_rr(Reg::Rdx, Reg::Rdx);
        self.a.jcc(Cc::Ne, check_label);
        self.a.bind(resume_label);

        self.smc_l2_checks.push(SmcL2Check { check_label, resume_label, smc_exit_label, size });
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

    /// Lowers a fast inline big-endian MEM1 store with two-level L1/L2 SMC check
    /// and out-of-line 32-byte Write Gather Pipe staging (`0xCC00_8000`).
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
        let slow_lbl = self.make_slow_exit(pc, prior_cycles);
        let resume_lbl = self.a.label();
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
                ra: decode::ra(inst),
                kind: WgpStoreKind::Int { size, rs: decode::rs(inst) },
            });
            wgp_lbl
        } else {
            slow_lbl
        };
        self.emit_mem1_addr(inst, indexed, update, size, addr_fail_lbl);

        // Multi-byte stores straddling a 4 KiB boundary fall back cleanly.
        if size > 1 {
            self.a.mov32_rr(Reg::Rdx, Reg::Rcx);
            self.a.and32_ri(Reg::Rdx, 0xFFF);
            self.a.cmp32_ri(Reg::Rdx, (4096 - size) as i32);
            self.a.jcc(Cc::A, slow_lbl);
        }

        self.emit_smc_guard(pc, prior_cycles, size);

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
        self.a.bind(resume_lbl);
        LowerOutcome::Continue
    }

    /// Lowers fast inline MEM1 floating-point loads (`lfs*` and `lfd*`).
    #[allow(clippy::too_many_arguments)]
    fn lower_fp_load(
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
        let size = if double { 8 } else { 4 };
        let slow_lbl = self.make_slow_exit(pc, prior_cycles);
        self.emit_mem1_addr(inst, indexed, update, size, slow_lbl);

        // PowerPC FP loads require 4-byte alignment (otherwise Alignment exception).
        self.a.test32_ri(Reg::Rcx, 3);
        self.a.jcc(Cc::Ne, slow_lbl);

        let fpr_stride = core::mem::size_of::<Fpr>() as i32;
        let ps0_off = offset_of!(Fpr, ps0) as i32;
        let ps1_off = offset_of!(Fpr, ps1) as i32;
        let fd = decode::rd(inst) as i32;

        if double {
            self.a.mov64_rm_sib(Reg::Rax, Reg::R13, Reg::Rcx);
            self.a.bswap64(Reg::Rax);
            self.a.mov64_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, fpr_ptr) as i32);
            self.a.mov64_mr(Reg::R8, fd * fpr_stride + ps0_off, Reg::Rax);
        } else {
            self.a.mov32_rm_sib(Reg::Rax, Reg::R13, Reg::Rcx);
            self.a.bswap32(Reg::Rax);
            // Fall back on Inf/NaN (`exp == 0xFF`) so sNaN payloads stay bit-exact;
            // finite normals, subnormals, and +/-0.0 match `cvtss2sd` bit-for-bit!
            self.a.mov32_rr(Reg::Rdx, Reg::Rax);
            self.a.and32_ri(Reg::Rdx, 0x7F80_0000);
            self.a.cmp32_ri(Reg::Rdx, 0x7F80_0000);
            self.a.jcc(Cc::E, slow_lbl);

            self.a.movd_xr(Xmm::Xmm0, Reg::Rax);
            self.a.cvtss2sd(Xmm::Xmm0, Xmm::Xmm0);
            self.a.mov64_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, fpr_ptr) as i32);
            self.a.movsd_mx(Reg::R8, fd * fpr_stride + ps0_off, Xmm::Xmm0);
            self.a.movsd_mx(Reg::R8, fd * fpr_stride + ps1_off, Xmm::Xmm0);
        }
        if update {
            self.store_gpr(decode::ra(inst), Reg::Rsi);
        }
        LowerOutcome::Continue
    }

    /// Lowers fast inline MEM1 floating-point stores (`stfs*`, `stfd*`, `stfiwx`)
    /// with out-of-line 32-byte Write Gather Pipe staging (`0xCC00_8000`).
    #[allow(clippy::too_many_arguments)]
    fn lower_fp_store(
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
        let size = if double { 8 } else { 4 };
        let slow_lbl = self.make_slow_exit(pc, prior_cycles);
        let resume_lbl = self.a.label();
        let fs_idx = decode::rs(inst);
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
                ra: decode::ra(inst),
                kind: if double {
                    WgpStoreKind::Stfd { fs: fs_idx }
                } else {
                    WgpStoreKind::Stfs { fs: fs_idx }
                },
            });
            wgp_lbl
        } else {
            slow_lbl
        };
        self.emit_mem1_addr(inst, indexed, update, size, addr_fail_lbl);

        // PowerPC FP stores require 4-byte alignment; also check 4 KiB page straddle for size=8.
        self.a.test32_ri(Reg::Rcx, 3);
        self.a.jcc(Cc::Ne, slow_lbl);
        if size == 8 {
            self.a.mov32_rr(Reg::Rdx, Reg::Rcx);
            self.a.and32_ri(Reg::Rdx, 0xFFF);
            self.a.cmp32_ri(Reg::Rdx, 4088);
            self.a.jcc(Cc::A, slow_lbl);
        }

        let fpr_stride = core::mem::size_of::<Fpr>() as i32;
        let ps0_off = offset_of!(Fpr, ps0) as i32;
        let fs = fs_idx as i32;

        if !double && !raw_word {
            // Check `convert_to_single` fast case BEFORE touching SMC/memory:
            // `exp > 896 || (x & !SIGN) == 0` -> pure bit-field extraction!
            self.a.mov64_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, fpr_ptr) as i32);
            self.a.mov64_rm(Reg::Rax, Reg::R8, fs * fpr_stride + ps0_off);
            self.a.mov64_rr(Reg::Rdx, Reg::Rax);
            self.a.add64_rr(Reg::Rdx, Reg::Rdx);
            let conv_ok = self.a.label();
            self.a.jcc(Cc::E, conv_ok); // exact +/-0.0
            self.a.shr64_ri(Reg::Rdx, 53);
            self.a.cmp32_ri(Reg::Rdx, 896);
            self.a.jcc(Cc::Be, slow_lbl); // subnormal single range -> interpreter
            self.a.bind(conv_ok);

            self.emit_smc_guard(pc, prior_cycles, 4);
            // Reload `fpr[fs].ps0` (SMC L2 check preserves `ecx` and `esi`, may clobber `rax`/`rdx`/`r8`).
            self.a.mov64_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, fpr_ptr) as i32);
            self.a.mov64_rm(Reg::Rax, Reg::R8, fs * fpr_stride + ps0_off);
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
            self.a.mov64_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, fpr_ptr) as i32);
            if double {
                self.a.mov64_rm(Reg::Rax, Reg::R8, fs * fpr_stride + ps0_off);
                self.a.bswap64(Reg::Rax);
                self.a.mov64_mr_sib(Reg::R13, Reg::Rcx, Reg::Rax);
            } else {
                // stfiwx: store low 32 bits of fpr[fs].ps0 in big-endian.
                self.a.mov32_rm(Reg::Rax, Reg::R8, fs * fpr_stride + ps0_off);
                self.a.bswap32(Reg::Rax);
                self.a.mov32_mr_sib(Reg::R13, Reg::Rcx, Reg::Rax);
            }
        }

        if update {
            self.store_gpr(decode::ra(inst), Reg::Rsi);
        }
        self.a.bind(resume_lbl);
        LowerOutcome::Continue
    }

    /// Lowers `lmw` (opcode 46) for aligned big-endian MEM1 ranges.
    fn lower_lmw(&mut self, pc: u32, prior_cycles: u32, inst: u32) -> LowerOutcome {
        if !self.cfg.big_endian || self.cfg.fast_mem1_mode == 0 || self.cfg.mem1_len < 4096 {
            return LowerOutcome::Fallback;
        }
        let start_reg = decode::rd(inst);
        let count = (32 - start_reg) as u32;
        let bytes = count * 4;
        let slow_lbl = self.make_slow_exit(pc, prior_cycles);
        self.emit_mem1_addr(inst, false, false, bytes, slow_lbl);
        self.a.test32_ri(Reg::Rcx, 3);
        self.a.jcc(Cc::Ne, slow_lbl);

        for (i, reg) in (start_reg..32).enumerate() {
            let disp = (i as i32) * 4;
            self.a.mov32_rm_sib_disp(Reg::Rax, Reg::R13, Reg::Rcx, disp);
            self.a.bswap32(Reg::Rax);
            self.store_gpr(reg, Reg::Rax);
        }
        LowerOutcome::Continue
    }

    /// Lowers `stmw` (opcode 47) for aligned big-endian MEM1 ranges within one 4 KiB page.
    fn lower_stmw(&mut self, pc: u32, prior_cycles: u32, inst: u32) -> LowerOutcome {
        if !self.cfg.big_endian || self.cfg.fast_mem1_mode == 0 || self.cfg.mem1_len < 4096 {
            return LowerOutcome::Fallback;
        }
        let start_reg = decode::rs(inst);
        let count = (32 - start_reg) as u32;
        let bytes = count * 4;
        let slow_lbl = self.make_slow_exit(pc, prior_cycles);
        self.emit_mem1_addr(inst, false, false, bytes, slow_lbl);
        self.a.test32_ri(Reg::Rcx, 3);
        self.a.jcc(Cc::Ne, slow_lbl);

        // Stay within one 4 KiB page so a single L1 SMC check covers the whole range.
        self.a.mov32_rr(Reg::Rdx, Reg::Rcx);
        self.a.and32_ri(Reg::Rdx, 0xFFF);
        self.a.cmp32_ri(Reg::Rdx, (4096 - bytes) as i32);
        self.a.jcc(Cc::A, slow_lbl);

        // If the 4 KiB page contains any compiled code, fall back cleanly so SMC invalidation
        // checks the full multi-word range.
        self.a.mov32_rr(Reg::Rdx, Reg::Rcx);
        self.a.shr32_ri(Reg::Rdx, 12);
        self.a.mov64_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, code_pages_ptr) as i32);
        self.a.movzx8_rm_sib(Reg::Rdx, Reg::R8, Reg::Rdx);
        self.a.test32_rr(Reg::Rdx, Reg::Rdx);
        self.a.jcc(Cc::Ne, slow_lbl);

        for (i, reg) in (start_reg..32).enumerate() {
            let disp = (i as i32) * 4;
            self.load_gpr(Reg::Rax, reg);
            self.a.bswap32(Reg::Rax);
            self.a.mov32_mr_sib_disp(Reg::R13, Reg::Rcx, disp, Reg::Rax);
        }
        LowerOutcome::Continue
    }

    /// Lowers `psq_l`, `psq_lu`, `psq_lx`, and `psq_lux` for ALL valid GQR load types
    /// (`0` = f32, `4` = u8, `5` = u16, `6` = i8, `7` = i16) and 6-bit signed scales.
    fn lower_psq_load(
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
        let slow_lbl = self.make_slow_exit(pc, prior_cycles);
        let gqr_idx = if indexed { decode::psq_ix(inst) } else { decode::psq_i(inst) };
        let scalar = if indexed { decode::psq_wx(inst) } else { decode::psq_w(inst) };
        let ra = decode::ra(inst);

        // Compute EA = (ra|0) + (rb or simm12).
        if indexed {
            self.load_gpr(Reg::Rax, decode::rb(inst));
            if update || ra != 0 {
                self.load_gpr(Reg::Rdx, ra);
                self.a.add32_rr(Reg::Rax, Reg::Rdx);
            }
        } else {
            let disp = decode::simm12(inst);
            if update || ra != 0 {
                self.load_gpr(Reg::Rax, ra);
                if disp != 0 {
                    self.a.add32_ri(Reg::Rax, disp);
                }
            } else {
                self.a.mov32_ri(Reg::Rax, disp as u32);
            }
        }
        if update {
            self.a.mov32_rr(Reg::Rsi, Reg::Rax);
        }
        self.a.mov32_rr(Reg::Rcx, Reg::Rax);
        if self.cfg.fast_mem1_mode == 2 {
            self.a.and32_ri(Reg::Rcx, 0xBFFF_FFFF);
            self.a.add32_ri(Reg::Rcx, 0x8000_0000u32 as i32);
        }
        // Conservative 8-byte MEM1 bounds check covers all GQR load types safely.
        let max_start = self.cfg.mem1_len.saturating_sub(7);
        self.a.cmp32_ri(Reg::Rcx, max_start as i32);
        self.a.jcc(Cc::Ae, slow_lbl);

        // Load GQR[gqr_idx] into `r9d` and dispatch on `ld_type = (gqr >> 16) & 7`.
        self.a.mov64_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, spr_ptr) as i32);
        self.a.mov32_rm(Reg::R9, Reg::R8, ((spr::GQR0 + gqr_idx) * 4) as i32);
        self.a.mov32_rr(Reg::Rdx, Reg::R9);
        self.a.shr32_ri(Reg::Rdx, 16);
        self.a.and32_ri(Reg::Rdx, 7);

        let fpr_stride = core::mem::size_of::<Fpr>() as i32;
        let ps0_off = offset_of!(Fpr, ps0) as i32;
        let ps1_off = offset_of!(Fpr, ps1) as i32;
        let fd = decode::rd(inst) as i32;

        let type_int = self.a.label();
        let done_lbl = self.a.label();

        self.a.test32_rr(Reg::Rdx, Reg::Rdx);
        self.a.jcc(Cc::Ne, type_int);

        // --- Type 0: IEEE-754 float32 (ignores scale) ---
        self.a.mov32_rm_sib(Reg::Rax, Reg::R13, Reg::Rcx);
        self.a.bswap32(Reg::Rax);
        self.a.mov32_rr(Reg::Rdx, Reg::Rax);
        self.a.and32_ri(Reg::Rdx, 0x7F80_0000);
        self.a.cmp32_ri(Reg::Rdx, 0x7F80_0000);
        self.a.jcc(Cc::E, slow_lbl);

        if scalar {
            self.a.movd_xr(Xmm::Xmm0, Reg::Rax);
            self.a.cvtss2sd(Xmm::Xmm0, Xmm::Xmm0);
            self.a.mov64_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, fpr_ptr) as i32);
            self.a.movsd_mx(Reg::R8, fd * fpr_stride + ps0_off, Xmm::Xmm0);
            self.a.mov64_ri(Reg::Rax, 1.0_f64.to_bits());
            self.a.mov64_mr(Reg::R8, fd * fpr_stride + ps1_off, Reg::Rax);
        } else {
            self.a.mov32_rm_sib_disp(Reg::R8, Reg::R13, Reg::Rcx, 4);
            self.a.bswap32(Reg::R8);
            self.a.mov32_rr(Reg::Rdx, Reg::R8);
            self.a.and32_ri(Reg::Rdx, 0x7F80_0000);
            self.a.cmp32_ri(Reg::Rdx, 0x7F80_0000);
            self.a.jcc(Cc::E, slow_lbl);

            self.a.movd_xr(Xmm::Xmm0, Reg::Rax);
            self.a.cvtss2sd(Xmm::Xmm0, Xmm::Xmm0);
            self.a.movd_xr(Xmm::Xmm1, Reg::R8);
            self.a.cvtss2sd(Xmm::Xmm1, Xmm::Xmm1);
            self.a.mov64_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, fpr_ptr) as i32);
            self.a.movsd_mx(Reg::R8, fd * fpr_stride + ps0_off, Xmm::Xmm0);
            self.a.movsd_mx(Reg::R8, fd * fpr_stride + ps1_off, Xmm::Xmm1);
        }
        self.a.jmp(done_lbl);

        // --- Types 4..=7: u8 (4), u16 (5), i8 (6), i16 (7) with 6-bit scale ---
        self.a.bind(type_int);
        self.a.cmp32_ri(Reg::Rdx, 4);
        self.a.jcc(Cc::B, slow_lbl); // reserved types 1..3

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

        // Type 4: u8
        self.a.movzx8_rm_sib(Reg::Rax, Reg::R13, Reg::Rcx);
        if !scalar {
            self.a.movzx8_rm_sib_disp(Reg::R10, Reg::R13, Reg::Rcx, 1);
        }
        self.a.jmp(scale_conv);

        // Type 5: u16 (big-endian)
        self.a.bind(lbl_u16);
        self.a.movzx16_rm_sib(Reg::Rax, Reg::R13, Reg::Rcx);
        self.a.rol16_8(Reg::Rax);
        if !scalar {
            self.a.movzx16_rm_sib_disp(Reg::R10, Reg::R13, Reg::Rcx, 2);
            self.a.rol16_8(Reg::R10);
        }
        self.a.jmp(scale_conv);

        // Type 6: i8
        self.a.bind(lbl_i8);
        self.a.movsx8_rm_sib_disp(Reg::Rax, Reg::R13, Reg::Rcx, 0);
        if !scalar {
            self.a.movsx8_rm_sib_disp(Reg::R10, Reg::R13, Reg::Rcx, 1);
        }
        self.a.jmp(scale_conv);

        // Type 7: i16 (big-endian)
        self.a.bind(lbl_i16);
        self.a.movzx16_rm_sib(Reg::Rax, Reg::R13, Reg::Rcx);
        self.a.rol16_8(Reg::Rax);
        self.a.movsx16_rr(Reg::Rax, Reg::Rax);
        if !scalar {
            self.a.movzx16_rm_sib_disp(Reg::R10, Reg::R13, Reg::Rcx, 2);
            self.a.rol16_8(Reg::R10);
            self.a.movsx16_rr(Reg::R10, Reg::R10);
        }

        // Convert integer lane(s) in `eax` (and `r10d`), multiply by `DEQUANTIZE_TABLE[ld_scale]`.
        self.a.bind(scale_conv);
        self.a.shr32_ri(Reg::R9, 24);
        self.a.and32_ri(Reg::R9, 63);
        self.a.mov64_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, dequant_table_ptr) as i32);
        self.a.movss_xm_sib_scale4(Xmm::Xmm2, Reg::R8, Reg::R9);
        self.a.cvtsi2ss32(Xmm::Xmm0, Reg::Rax);
        self.a.mulss(Xmm::Xmm0, Xmm::Xmm2);
        self.a.cvtss2sd(Xmm::Xmm0, Xmm::Xmm0);
        self.a.mov64_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, fpr_ptr) as i32);
        self.a.movsd_mx(Reg::R8, fd * fpr_stride + ps0_off, Xmm::Xmm0);
        if scalar {
            self.a.mov64_ri(Reg::Rax, 1.0_f64.to_bits());
            self.a.mov64_mr(Reg::R8, fd * fpr_stride + ps1_off, Reg::Rax);
        } else {
            self.a.cvtsi2ss32(Xmm::Xmm1, Reg::R10);
            self.a.mulss(Xmm::Xmm1, Xmm::Xmm2);
            self.a.cvtss2sd(Xmm::Xmm1, Xmm::Xmm1);
            self.a.movsd_mx(Reg::R8, fd * fpr_stride + ps1_off, Xmm::Xmm1);
        }

        self.a.bind(done_lbl);
        if update {
            self.store_gpr(ra, Reg::Rsi);
        }
        LowerOutcome::Continue
    }

    /// Lowers `psq_st`, `psq_stu`, `psq_stx`, and `psq_stux` for ALL valid GQR store types
    /// (`0` = f32 FTZ with inline WGP staging, `4` = u8, `5` = u16, `6` = i8, `7` = i16).
    #[allow(clippy::too_many_arguments)]
    fn lower_psq_store(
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
        let slow_lbl = self.make_slow_exit(pc, prior_cycles);
        let resume_lbl = self.a.label();
        let gqr_idx = if indexed { decode::psq_ix(inst) } else { decode::psq_i(inst) };
        let scalar = if indexed { decode::psq_wx(inst) } else { decode::psq_w(inst) };
        let ra = decode::ra(inst);
        let fs_idx = decode::rs(inst);

        // Compute EA = (ra|0) + (rb or simm12), keeping raw EA in `eax` (and `esi` if update).
        if indexed {
            self.load_gpr(Reg::Rax, decode::rb(inst));
            if update || ra != 0 {
                self.load_gpr(Reg::Rdx, ra);
                self.a.add32_rr(Reg::Rax, Reg::Rdx);
            }
        } else {
            let disp = decode::simm12(inst);
            if update || ra != 0 {
                self.load_gpr(Reg::Rax, ra);
                if disp != 0 {
                    self.a.add32_ri(Reg::Rax, disp);
                }
            } else {
                self.a.mov32_ri(Reg::Rax, disp as u32);
            }
        }
        if update {
            self.a.mov32_rr(Reg::Rsi, Reg::Rax);
        }
        self.a.mov32_rr(Reg::Rcx, Reg::Rax);
        if self.cfg.fast_mem1_mode == 2 {
            self.a.and32_ri(Reg::Rcx, 0xBFFF_FFFF);
            self.a.add32_ri(Reg::Rcx, 0x8000_0000u32 as i32);
        }

        // Load GQR[gqr_idx] into `r9d` and inspect `st_type = gqr & 7`.
        self.a.mov64_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, spr_ptr) as i32);
        self.a.mov32_rm(Reg::R9, Reg::R8, ((spr::GQR0 + gqr_idx) * 4) as i32);
        self.a.mov32_rr(Reg::Rdx, Reg::R9);
        self.a.and32_ri(Reg::Rdx, 7);

        let fpr_stride = core::mem::size_of::<Fpr>() as i32;
        let ps0_off = offset_of!(Fpr, ps0) as i32;
        let ps1_off = offset_of!(Fpr, ps1) as i32;
        let fs = fs_idx as i32;

        let type_int = self.a.label();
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
            kind: WgpStoreKind::PsqF32 { fs: fs_idx, scalar },
        });

        self.a.test32_rr(Reg::Rdx, Reg::Rdx);
        self.a.jcc(Cc::Ne, type_int);

        // --- Type 0: float32 FTZ (MEM1 fast path + inline WGP staging!) ---
        let size_f32 = if scalar { 4 } else { 8 };
        let max_start_f32 = self.cfg.mem1_len.saturating_sub(size_f32 - 1);
        self.a.cmp32_ri(Reg::Rcx, max_start_f32 as i32);
        self.a.jcc(Cc::Ae, wgp_f32_lbl);

        self.a.mov32_rr(Reg::Rdx, Reg::Rcx);
        self.a.and32_ri(Reg::Rdx, 0xFFF);
        self.a.cmp32_ri(Reg::Rdx, (4096 - size_f32) as i32);
        self.a.jcc(Cc::A, slow_lbl);
        self.emit_smc_guard(pc, prior_cycles, size_f32);

        self.a.mov64_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, fpr_ptr) as i32);
        self.a.mov64_rm(Reg::Rax, Reg::R8, fs * fpr_stride + ps0_off);
        emit_ftz_conv_be(&mut self.a);
        self.a.mov32_mr_sib(Reg::R13, Reg::Rcx, Reg::Rax);

        if !scalar {
            self.a.mov64_rm(Reg::Rax, Reg::R8, fs * fpr_stride + ps1_off);
            emit_ftz_conv_be(&mut self.a);
            self.a.mov32_mr_sib_disp(Reg::R13, Reg::Rcx, 4, Reg::Rax);
        }
        if update {
            self.store_gpr(ra, Reg::Rsi);
        }
        self.a.jmp(resume_lbl);

        // --- Types 4..=7: quantized u8 (4), u16 (5), i8 (6), i16 (7) ---
        self.a.bind(type_int);
        self.a.cmp32_ri(Reg::Rdx, 4);
        self.a.jcc(Cc::B, slow_lbl);

        // MEM1 bounds + 4 KiB page straddle (max 4 bytes for paired u16/i16).
        let max_start_q = self.cfg.mem1_len.saturating_sub(3);
        self.a.cmp32_ri(Reg::Rcx, max_start_q as i32);
        self.a.jcc(Cc::Ae, slow_lbl);
        self.a.mov32_rr(Reg::Rax, Reg::Rcx);
        self.a.and32_ri(Reg::Rax, 0xFFF);
        self.a.cmp32_ri(Reg::Rax, 4092);
        self.a.jcc(Cc::A, slow_lbl);

        // Scale FPR lane(s) BEFORE SMC guard so NaN fallback is 100% atomic.
        self.a.mov32_rr(Reg::R10, Reg::R9);
        self.a.shr32_ri(Reg::R10, 8);
        self.a.and32_ri(Reg::R10, 63);
        self.a.mov64_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, quant_table_ptr) as i32);
        self.a.movss_xm_sib_scale4(Xmm::Xmm2, Reg::R8, Reg::R10);

        self.a.mov64_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, fpr_ptr) as i32);
        self.a.movsd_xm(Xmm::Xmm0, Reg::R8, fs * fpr_stride + ps0_off);
        self.a.cvtsd2ss(Xmm::Xmm0, Xmm::Xmm0);
        self.a.mulss(Xmm::Xmm0, Xmm::Xmm2);
        self.a.ucomiss(Xmm::Xmm0, Xmm::Xmm0);
        self.a.jcc(Cc::P, slow_lbl); // NaN -> interpreter
        if !scalar {
            self.a.movsd_xm(Xmm::Xmm1, Reg::R8, fs * fpr_stride + ps1_off);
            self.a.cvtsd2ss(Xmm::Xmm1, Xmm::Xmm1);
            self.a.mulss(Xmm::Xmm1, Xmm::Xmm2);
            self.a.ucomiss(Xmm::Xmm1, Xmm::Xmm1);
            self.a.jcc(Cc::P, slow_lbl);
        }

        // Preserve `st_type` in `r9d` across SMC guard (`emit_smc_guard` preserves `r9`, `rcx`, `rsi`, `xmm*`).
        self.a.and32_ri(Reg::R9, 7);
        self.emit_smc_guard(pc, prior_cycles, 4);

        let clamp_to_i32 = |a: &mut Asm, src: Xmm, dst: Reg, lo: f32, hi: f32| {
            a.mov32_ri(Reg::Rdx, lo.to_bits());
            a.movd_xr(Xmm::Xmm3, Reg::Rdx);
            a.maxss(src, Xmm::Xmm3);
            a.mov32_ri(Reg::Rdx, hi.to_bits());
            a.movd_xr(Xmm::Xmm3, Reg::Rdx);
            a.minss(src, Xmm::Xmm3);
            a.cvttss2si32(dst, src);
        };

        let lbl_u16 = self.a.label();
        let lbl_i8 = self.a.label();
        let lbl_i16 = self.a.label();
        let done_int = self.a.label();

        self.a.cmp32_ri(Reg::R9, 5);
        self.a.jcc(Cc::E, lbl_u16);
        self.a.cmp32_ri(Reg::R9, 6);
        self.a.jcc(Cc::E, lbl_i8);
        self.a.cmp32_ri(Reg::R9, 7);
        self.a.jcc(Cc::E, lbl_i16);

        // Type 4: u8 (`0.0..255.0`)
        clamp_to_i32(&mut self.a, Xmm::Xmm0, Reg::Rax, 0.0, 255.0);
        self.a.mov8_mr_sib(Reg::R13, Reg::Rcx, Reg::Rax);
        if !scalar {
            clamp_to_i32(&mut self.a, Xmm::Xmm1, Reg::Rax, 0.0, 255.0);
            self.a.mov8_mr_sib_disp(Reg::R13, Reg::Rcx, 1, Reg::Rax);
        }
        self.a.jmp(done_int);

        // Type 5: u16 (`0.0..65535.0`, big-endian)
        self.a.bind(lbl_u16);
        clamp_to_i32(&mut self.a, Xmm::Xmm0, Reg::Rax, 0.0, 65535.0);
        self.a.rol16_8(Reg::Rax);
        self.a.mov16_mr_sib(Reg::R13, Reg::Rcx, Reg::Rax);
        if !scalar {
            clamp_to_i32(&mut self.a, Xmm::Xmm1, Reg::Rax, 0.0, 65535.0);
            self.a.rol16_8(Reg::Rax);
            self.a.mov16_mr_sib_disp(Reg::R13, Reg::Rcx, 2, Reg::Rax);
        }
        self.a.jmp(done_int);

        // Type 6: i8 (`-128.0..127.0`)
        self.a.bind(lbl_i8);
        clamp_to_i32(&mut self.a, Xmm::Xmm0, Reg::Rax, -128.0, 127.0);
        self.a.mov8_mr_sib(Reg::R13, Reg::Rcx, Reg::Rax);
        if !scalar {
            clamp_to_i32(&mut self.a, Xmm::Xmm1, Reg::Rax, -128.0, 127.0);
            self.a.mov8_mr_sib_disp(Reg::R13, Reg::Rcx, 1, Reg::Rax);
        }
        self.a.jmp(done_int);

        // Type 7: i16 (`-32768.0..32767.0`, big-endian)
        self.a.bind(lbl_i16);
        clamp_to_i32(&mut self.a, Xmm::Xmm0, Reg::Rax, -32768.0, 32767.0);
        self.a.rol16_8(Reg::Rax);
        self.a.mov16_mr_sib(Reg::R13, Reg::Rcx, Reg::Rax);
        if !scalar {
            clamp_to_i32(&mut self.a, Xmm::Xmm1, Reg::Rax, -32768.0, 32767.0);
            self.a.rol16_8(Reg::Rax);
            self.a.mov16_mr_sib_disp(Reg::R13, Reg::Rcx, 2, Reg::Rax);
        }

        self.a.bind(done_int);
        if update {
            self.store_gpr(ra, Reg::Rsi);
        }
        self.a.bind(resume_lbl);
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
    fn lower_inst(
        &mut self,
        pc: u32,
        inst: u32,
        prior_cycles: u32,
        cost: u32,
        poll_fast_forward: bool,
    ) -> LowerOutcome {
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

                // Taken exit (O(1) fast-forward for proven idempotent poll loops, else direct link):
                if poll_fast_forward {
                    self.emit_poll_fast_forward_exit(target, prior_cycles + cost);
                } else {
                    self.emit_direct_exit(target, prior_cycles + cost);
                }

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
            36 => self.lower_mem1_store(pc, prior_cycles, cost, inst, 4, false, false, false),
            37 => self.lower_mem1_store(pc, prior_cycles, cost, inst, 4, false, false, true),
            38 => self.lower_mem1_store(pc, prior_cycles, cost, inst, 1, false, false, false),
            39 => self.lower_mem1_store(pc, prior_cycles, cost, inst, 1, false, false, true),
            40 => self.lower_mem1_load(pc, prior_cycles, inst, 2, false, false, false, false),
            41 => self.lower_mem1_load(pc, prior_cycles, inst, 2, false, false, false, true),
            42 => self.lower_mem1_load(pc, prior_cycles, inst, 2, true, false, false, false),
            43 => self.lower_mem1_load(pc, prior_cycles, inst, 2, true, false, false, true),
            44 => self.lower_mem1_store(pc, prior_cycles, cost, inst, 2, false, false, false),
            45 => self.lower_mem1_store(pc, prior_cycles, cost, inst, 2, false, false, true),

            // --- Load/Store Multiple ---
            46 => self.lower_lmw(pc, prior_cycles, inst),
            47 => self.lower_stmw(pc, prior_cycles, inst),

            // --- Fast MEM1 Floating-Point Loads & Stores ---
            48 => self.lower_fp_load(pc, prior_cycles, inst, false, false, false),
            49 => self.lower_fp_load(pc, prior_cycles, inst, false, false, true),
            50 => self.lower_fp_load(pc, prior_cycles, inst, true, false, false),
            51 => self.lower_fp_load(pc, prior_cycles, inst, true, false, true),
            52 => self.lower_fp_store(pc, prior_cycles, cost, inst, false, false, false, false),
            53 => self.lower_fp_store(pc, prior_cycles, cost, inst, false, false, false, true),
            54 => self.lower_fp_store(pc, prior_cycles, cost, inst, true, false, false, false),
            55 => self.lower_fp_store(pc, prior_cycles, cost, inst, true, false, false, true),

            // --- Paired Single Quantized Loads & Stores (all GQR types 0, 4..7) ---
            56 => self.lower_psq_load(pc, prior_cycles, inst, false, false),
            57 => self.lower_psq_load(pc, prior_cycles, inst, false, true),
            60 => self.lower_psq_store(pc, prior_cycles, cost, inst, false, false),
            61 => self.lower_psq_store(pc, prior_cycles, cost, inst, false, true),

            // --- Table 19 (bclr, bcctr, CR ops, isync) ---
            19 => self.lower_table19(pc, inst, prior_cycles, cost),

            // --- Table 31 (Integer ALU, shifts, indexed loads/stores, fast SPR/CR/MSR/cache) ---
            31 => self.lower_table31(pc, inst, prior_cycles, cost),

            // --- Table 4 (Paired Singles SSE2/FMA3 + indexed psq_lx/psq_stx fast paths) ---
            4 => self.lower_table4(pc, inst, prior_cycles, cost),

            // --- Table 59 (Scalar Single FPU SSE2 fast paths) ---
            59 => self.lower_table59(pc, inst, prior_cycles),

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

    fn lower_table31(&mut self, pc: u32, inst: u32, prior_cycles: u32, cost: u32) -> LowerOutcome {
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
            8 => {
                // subfc[.] rD = rB - rA (OE=0), sets CA = (rB >= rA unsigned) = !CF_after_sub!
                self.load_gpr(Reg::Rax, decode::rb(inst));
                self.load_gpr(Reg::Rdx, decode::ra(inst));
                self.a.sub32_rr(Reg::Rax, Reg::Rdx);
                // x86 CF is borrow (rB < rA), PowerPC CA is !borrow (rB >= rA -> Cc::Ae).
                self.a.setcc(Cc::Ae, Reg::Rcx);
                self.a.and32_ri(Reg::Rcx, 1);
                self.a.shl32_ri(Reg::Rcx, 29);
                self.a.mov32_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, xer) as i32);
                self.a.and32_ri(Reg::Rdx, !xer_bits::CA);
                self.a.or32_rr(Reg::Rdx, Reg::Rcx);
                self.a.mov32_mr(Reg::Rbp, offset_of!(JitContext, xer) as i32, Reg::Rdx);
                self.store_gpr(decode::rd(inst), Reg::Rax);
                if decode::rc(inst) {
                    self.emit_update_cr0(Reg::Rax);
                }
                LowerOutcome::Continue
            }
            136 | 200 | 232 | 234 => {
                // subfe[.], subfze[.], subfme[.], addme[.] (OE=0)
                // PowerPC: ~rA + operand + CA (for subf*) or rA + 0xFFFF_FFFF + CA (for addme).
                self.load_gpr(Reg::Rax, decode::ra(inst));
                if sub != 234 {
                    self.a.not32(Reg::Rax);
                }
                match sub {
                    136 => self.load_gpr(Reg::Rdx, decode::rb(inst)),
                    200 => self.a.xor32_rr(Reg::Rdx, Reg::Rdx),
                    _ => self.a.mov32_ri(Reg::Rdx, 0xFFFF_FFFF),
                }
                self.a.mov32_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, xer) as i32);
                self.a.shl32_ri(Reg::R8, 3); // XER.CA -> host CF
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
            491 | 459 => {
                // divw[.] / divwu[.] (OE=0; fall back on div-by-zero or INT_MIN / -1)
                let slow_lbl = self.make_slow_exit(pc, prior_cycles);
                self.load_gpr(Reg::Rax, decode::ra(inst));
                self.load_gpr(Reg::Rcx, decode::rb(inst));
                self.a.test32_rr(Reg::Rcx, Reg::Rcx);
                self.a.jcc(Cc::E, slow_lbl);
                if sub == 491 {
                    let do_div = self.a.label();
                    self.a.cmp32_ri(Reg::Rax, i32::MIN);
                    self.a.jcc(Cc::Ne, do_div);
                    self.a.cmp32_ri(Reg::Rcx, -1);
                    self.a.jcc(Cc::E, slow_lbl);
                    self.a.bind(do_div);
                    self.a.cdq();
                    self.a.idiv32_edx_eax(Reg::Rcx);
                } else {
                    self.a.xor32_rr(Reg::Rdx, Reg::Rdx);
                    self.a.div32_edx_eax(Reg::Rcx);
                }
                self.store_gpr(decode::rd(inst), Reg::Rax);
                if decode::rc(inst) {
                    self.emit_update_cr0(Reg::Rax);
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
            792 => {
                // sraw[.]
                self.load_gpr(Reg::Rax, decode::rs(inst));
                self.load_gpr(Reg::Rcx, decode::rb(inst));
                self.a.mov32_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, xer) as i32);
                self.a.and32_ri(Reg::R8, !xer_bits::CA);

                let small_shift = self.a.label();
                let done = self.a.label();
                self.a.test32_ri(Reg::Rcx, 0x20);
                self.a.jcc(Cc::E, small_shift);

                // Shift >= 32: result is 0 or -1, CA = (rs < 0).
                self.a.sar32_ri(Reg::Rax, 31);
                self.a.test32_rr(Reg::Rax, Reg::Rax);
                self.a.jcc(Cc::Ns, done);
                self.a.or32_ri(Reg::R8, xer_bits::CA);
                self.a.jmp(done);

                self.a.bind(small_shift);
                self.a.mov32_rr(Reg::Rdx, Reg::Rax);
                self.a.sar32_cl(Reg::Rax);
                self.a.test32_rr(Reg::Rdx, Reg::Rdx);
                self.a.jcc(Cc::Ns, done);
                self.a.and32_ri(Reg::Rcx, 31);
                self.a.jcc(Cc::E, done);
                self.a.neg32(Reg::Rcx);
                self.a.add32_ri(Reg::Rcx, 32);
                self.a.shl32_cl(Reg::Rdx);
                self.a.test32_rr(Reg::Rdx, Reg::Rdx);
                self.a.jcc(Cc::E, done);
                self.a.or32_ri(Reg::R8, xer_bits::CA);

                self.a.bind(done);
                self.a.mov32_mr(Reg::Rbp, offset_of!(JitContext, xer) as i32, Reg::R8);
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
            83 => {
                // mfmsr (supervisor only)
                if !self.cfg.supervisor {
                    return LowerOutcome::Fallback;
                }
                self.a.mov32_rm(Reg::Rax, Reg::Rbp, offset_of!(JitContext, msr) as i32);
                self.store_gpr(decode::rd(inst), Reg::Rax);
                LowerOutcome::Continue
            }
            146 => {
                // mtmsr (supervisor fast path when only toggling MSR.EE/MSR.RI and not
                // unmasking a pending external/CPU interrupt: covers OSDisableInterrupts /
                // OSRestoreInterrupts with zero exits!).
                if !self.cfg.supervisor {
                    return LowerOutcome::Fallback;
                }
                let slow_lbl = self.make_slow_exit(pc, prior_cycles);
                let store_lbl = self.a.label();
                self.load_gpr(Reg::Rax, decode::rs(inst));
                self.a.mov32_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, msr) as i32);
                self.a.xor32_rr(Reg::Rdx, Reg::Rax);
                self.a.test32_ri(Reg::Rdx, !(msr_bits::EE | msr_bits::RI));
                self.a.jcc(Cc::Ne, slow_lbl);
                self.a.test32_ri(Reg::Rax, msr_bits::EE);
                self.a.jcc(Cc::E, store_lbl);
                self.a.mov32_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, irq_pending) as i32);
                self.a.test32_rr(Reg::Rdx, Reg::Rdx);
                self.a.jcc(Cc::Ne, slow_lbl);
                self.a.bind(store_lbl);
                self.a.mov32_mr(Reg::Rbp, offset_of!(JitContext, msr) as i32, Reg::Rax);
                LowerOutcome::Continue
            }
            339 => {
                // mfspr (LR, CTR, XER, and supervisor plain SPRs: SRR0/1, SPRG0..3, GQR0..7, DAR, DSISR, HID0..2)
                let idx = decode::spr_index(inst);
                match idx {
                    spr::XER => {
                        self.a.mov32_rm(Reg::Rax, Reg::Rbp, offset_of!(JitContext, xer) as i32);
                        self.store_gpr(decode::rd(inst), Reg::Rax);
                        LowerOutcome::Continue
                    }
                    spr::LR | spr::CTR => {
                        self.a.mov64_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, spr_ptr) as i32);
                        self.a.mov32_rm(Reg::Rax, Reg::R8, (idx * 4) as i32);
                        self.store_gpr(decode::rd(inst), Reg::Rax);
                        LowerOutcome::Continue
                    }
                    spr::DSISR
                    | spr::DAR
                    | spr::SRR0
                    | spr::SRR1
                    | spr::SPRG0..=spr::SPRG3
                    | spr::GQR0..=spr::GQR7
                    | spr::HID0
                    | spr::HID1
                    | spr::HID2
                        if self.cfg.supervisor =>
                    {
                        self.a.mov64_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, spr_ptr) as i32);
                        self.a.mov32_rm(Reg::Rax, Reg::R8, (idx * 4) as i32);
                        self.store_gpr(decode::rd(inst), Reg::Rax);
                        LowerOutcome::Continue
                    }
                    _ => LowerOutcome::Fallback,
                }
            }
            467 => {
                // mtspr (LR, CTR, XER, and supervisor plain SPRs: SRR0/1, SPRG0..3, GQR0..7, DAR, DSISR)
                let idx = decode::spr_index(inst);
                match idx {
                    spr::XER => {
                        self.load_gpr(Reg::Rax, decode::rs(inst));
                        self.a.and32_ri(Reg::Rax, xer_bits::MASK);
                        self.a.mov32_mr(Reg::Rbp, offset_of!(JitContext, xer) as i32, Reg::Rax);
                        self.a.mov64_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, spr_ptr) as i32);
                        self.a.mov32_mr(Reg::R8, (spr::XER * 4) as i32, Reg::Rax);
                        LowerOutcome::Continue
                    }
                    spr::LR | spr::CTR => {
                        self.load_gpr(Reg::Rax, decode::rs(inst));
                        self.a.mov64_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, spr_ptr) as i32);
                        self.a.mov32_mr(Reg::R8, (idx * 4) as i32, Reg::Rax);
                        LowerOutcome::Continue
                    }
                    spr::DSISR
                    | spr::DAR
                    | spr::SRR0
                    | spr::SRR1
                    | spr::SPRG0..=spr::SPRG3
                    | spr::GQR0..=spr::GQR7
                        if self.cfg.supervisor =>
                    {
                        self.load_gpr(Reg::Rax, decode::rs(inst));
                        self.a.mov64_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, spr_ptr) as i32);
                        self.a.mov32_mr(Reg::R8, (idx * 4) as i32, Reg::Rax);
                        LowerOutcome::Continue
                    }
                    _ => LowerOutcome::Fallback,
                }
            }
            23 => self.lower_mem1_load(pc, prior_cycles, inst, 4, false, false, true, false),
            55 => self.lower_mem1_load(pc, prior_cycles, inst, 4, false, false, true, true),
            87 => self.lower_mem1_load(pc, prior_cycles, inst, 1, false, false, true, false),
            119 => self.lower_mem1_load(pc, prior_cycles, inst, 1, false, false, true, true),
            151 => self.lower_mem1_store(pc, prior_cycles, cost, inst, 4, false, true, false),
            183 => self.lower_mem1_store(pc, prior_cycles, cost, inst, 4, false, true, true),
            215 => self.lower_mem1_store(pc, prior_cycles, cost, inst, 1, false, true, false),
            247 => self.lower_mem1_store(pc, prior_cycles, cost, inst, 1, false, true, true),
            279 => self.lower_mem1_load(pc, prior_cycles, inst, 2, false, false, true, false),
            311 => self.lower_mem1_load(pc, prior_cycles, inst, 2, false, false, true, true),
            343 => self.lower_mem1_load(pc, prior_cycles, inst, 2, true, false, true, false),
            375 => self.lower_mem1_load(pc, prior_cycles, inst, 2, true, false, true, true),
            407 => self.lower_mem1_store(pc, prior_cycles, cost, inst, 2, false, true, false),
            439 => self.lower_mem1_store(pc, prior_cycles, cost, inst, 2, false, true, true),
            534 => self.lower_mem1_load(pc, prior_cycles, inst, 4, false, true, true, false),
            535 => self.lower_fp_load(pc, prior_cycles, inst, false, true, false),
            567 => self.lower_fp_load(pc, prior_cycles, inst, false, true, true),
            599 => self.lower_fp_load(pc, prior_cycles, inst, true, true, false),
            631 => self.lower_fp_load(pc, prior_cycles, inst, true, true, true),
            662 => self.lower_mem1_store(pc, prior_cycles, cost, inst, 4, true, true, false),
            663 => self.lower_fp_store(pc, prior_cycles, cost, inst, false, false, true, false),
            695 => self.lower_fp_store(pc, prior_cycles, cost, inst, false, false, true, true),
            727 => self.lower_fp_store(pc, prior_cycles, cost, inst, true, false, true, false),
            759 => self.lower_fp_store(pc, prior_cycles, cost, inst, true, false, true, true),
            790 => self.lower_mem1_load(pc, prior_cycles, inst, 2, false, true, true, false),
            918 => self.lower_mem1_store(pc, prior_cycles, cost, inst, 2, true, true, false),
            983 => self.lower_fp_store(pc, prior_cycles, cost, inst, false, true, true, false),
            // Cache & sync no-ops (`dcbst`, `dcbf`, `dcbtst`, `dcbt`, `sync`, `eieio`; `dcbi` when supervisor).
            54 | 86 | 246 | 278 | 598 | 854 => LowerOutcome::Continue,
            470 if self.cfg.supervisor => LowerOutcome::Continue,
            1014 if self.cfg.fast_mem1_mode != 0 && self.cfg.mem1_len >= 4096 => {
                // dcbz: zero 32-byte aligned MEM1 line if HID0.DCE == 1 and page has no code.
                let slow_lbl = self.make_slow_exit(pc, prior_cycles);
                self.a.mov64_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, spr_ptr) as i32);
                self.a.mov32_rm(Reg::Rax, Reg::R8, (spr::HID0 * 4) as i32);
                self.a.test32_ri(Reg::Rax, hid0_bits::DCE);
                self.a.jcc(Cc::E, slow_lbl);

                self.emit_mem1_addr(inst, true, false, 32, slow_lbl);
                self.a.and32_ri(Reg::Rcx, !31);
                // Check L1 SMC code_pages: fall back cleanly if page contains code.
                self.a.mov32_rr(Reg::Rdx, Reg::Rcx);
                self.a.shr32_ri(Reg::Rdx, 12);
                self.a.mov64_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, code_pages_ptr) as i32);
                self.a.movzx8_rm_sib(Reg::Rdx, Reg::R8, Reg::Rdx);
                self.a.test32_rr(Reg::Rdx, Reg::Rdx);
                self.a.jcc(Cc::Ne, slow_lbl);

                self.a.pxor_self(Xmm::Xmm0);
                self.a.movupd_mx_sib_disp(Reg::R13, Reg::Rcx, 0, Xmm::Xmm0);
                self.a.movupd_mx_sib_disp(Reg::R13, Reg::Rcx, 16, Xmm::Xmm0);
                LowerOutcome::Continue
            }
            _ => LowerOutcome::Fallback,
        }
    }

    /// Computes exact Gekko hardware `approximate_reciprocal` (`fres` / `ps_res`) on the
    /// `f64` bit pattern in `rax`, returning the 64-bit `f64` bits in `rax` (clobbers `rcx`,
    /// `rdx`, `r9`, `r10`). Falls back to `slow_lbl` if `exp < 895 || exp >= 1149`.
    fn emit_approx_recip_normal(&mut self, slow_lbl: Label) {
        // exp = (rax >> 52) & 0x7FF; require 895 <= exp < 1149 (normal single-range).
        self.a.mov64_rr(Reg::Rcx, Reg::Rax);
        self.a.shr64_ri(Reg::Rcx, 52);
        self.a.and32_ri(Reg::Rcx, 0x7FF);
        self.a.mov32_rr(Reg::Rdx, Reg::Rcx);
        self.a.add32_ri(Reg::Rdx, -895);
        self.a.cmp32_ri(Reg::Rdx, 253); // 895..=1148
        self.a.jcc(Cc::A, slow_lbl);

        // sign | ((0x7FD - exp) << 52) -> r9
        self.a.mov64_ri(Reg::R9, 0x8000_0000_0000_0000);
        self.a.and64_rr(Reg::R9, Reg::Rax);
        self.a.mov32_ri(Reg::Rdx, 0x7FD);
        self.a.sub32_rr(Reg::Rdx, Reg::Rcx);
        self.a.shl64_ri(Reg::Rdx, 52);
        self.a.or64_rr(Reg::R9, Reg::Rdx);

        // idx = (mantissa >> 37) & 0x7FFF; table_idx = idx >> 10; sub = idx & 0x3FF.
        self.a.shr64_ri(Reg::Rax, 37);
        self.a.and32_ri(Reg::Rax, 0x7FFF);
        self.a.mov32_rr(Reg::Rcx, Reg::Rax);
        self.a.shr32_ri(Reg::Rcx, 10);
        self.a.and32_ri(Reg::Rax, 0x3FF);
        self.a.mov64_rm(Reg::R10, Reg::Rbp, offset_of!(JitContext, fres_table_ptr) as i32);
        // dec * sub -> eax; (dec * sub + 1) >> 1 -> eax; base - eax -> edx.
        self.a.mov32_rm_sib_scale8_disp(Reg::Rdx, Reg::R10, Reg::Rcx, 4); // dec
        self.a.imul32_rr(Reg::Rax, Reg::Rdx);
        self.a.add32_ri(Reg::Rax, 1);
        self.a.sar32_ri(Reg::Rax, 1);
        self.a.mov32_rm_sib_scale8_disp(Reg::Rdx, Reg::R10, Reg::Rcx, 0); // base
        self.a.sub32_rr(Reg::Rdx, Reg::Rax);
        self.a.shl64_ri(Reg::Rdx, 29);
        self.a.mov64_rr(Reg::Rax, Reg::R9);
        self.a.or64_rr(Reg::Rax, Reg::Rdx);
    }

    /// Computes exact Gekko hardware `approximate_reciprocal_sqrt` (`frsqrte` / `ps_rsqrte`)
    /// on the positive normal `f64` bit pattern in `rax`, returning 64-bit `f64` bits in `rax`
    /// (clobbers `rcx`, `rdx`, `r9`, `r10`). Falls back to `slow_lbl` on negative, zero,
    /// subnormal, Inf, or NaN.
    fn emit_approx_rsqrt_normal(&mut self, slow_lbl: Label) {
        // Require sign == 0 and exp in 1..=0x7FE (positive normal).
        self.a.mov64_rr(Reg::Rcx, Reg::Rax);
        self.a.shr64_ri(Reg::Rcx, 52);
        self.a.test32_ri(Reg::Rcx, 0x800);
        self.a.jcc(Cc::Ne, slow_lbl);
        self.a.mov32_rr(Reg::Rdx, Reg::Rcx);
        self.a.add32_ri(Reg::Rdx, -1);
        self.a.cmp32_ri(Reg::Rdx, 0x7FD);
        self.a.jcc(Cc::A, slow_lbl);

        // res_exp = (3068 - exp) >> 1; r9 = res_exp << 52.
        self.a.mov32_ri(Reg::R9, 3068);
        self.a.sub32_rr(Reg::R9, Reg::Rcx);
        self.a.shr32_ri(Reg::R9, 1);
        self.a.shl64_ri(Reg::R9, 52);

        // idx = (rax >> 37) & 0xFFFF; table_idx = idx >> 11; sub = idx & 0x7FF.
        self.a.shr64_ri(Reg::Rax, 37);
        self.a.and32_ri(Reg::Rax, 0xFFFF);
        self.a.mov32_rr(Reg::Rcx, Reg::Rax);
        self.a.shr32_ri(Reg::Rcx, 11);
        self.a.and32_ri(Reg::Rax, 0x7FF);
        self.a.mov64_rm(Reg::R10, Reg::Rbp, offset_of!(JitContext, frsqrte_table_ptr) as i32);
        // entry = base + dec * sub; result = r9 | (entry << 26).
        self.a.mov32_rm_sib_scale8_disp(Reg::Rdx, Reg::R10, Reg::Rcx, 4); // dec
        self.a.imul32_rr(Reg::Rax, Reg::Rdx);
        self.a.mov32_rm_sib_scale8_disp(Reg::Rdx, Reg::R10, Reg::Rcx, 0); // base
        self.a.add32_rr(Reg::Rax, Reg::Rdx);
        self.a.shl64_ri(Reg::Rax, 26);
        self.a.or64_rr(Reg::Rax, Reg::R9);
    }

    fn lower_table4(&mut self, pc: u32, inst: u32, prior_cycles: u32, cost: u32) -> LowerOutcome {
        if !self.cfg.ps_enabled {
            return LowerOutcome::Fallback;
        }
        // Check 6-bit indexed quantized loads/stores (`psq_lx`, `psq_stx`, `psq_lux`, `psq_stux`)
        // before the `rc` gate because bit 0 is not `Rc` on these opcodes.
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
        let fpr_stride = core::mem::size_of::<Fpr>() as i32;
        let ps0_off = offset_of!(Fpr, ps0) as i32;
        let ps1_off = offset_of!(Fpr, ps1) as i32;
        let packed_layout = fpr_stride == 16 && ps0_off == 0 && ps1_off == 8;

        let fd = decode::rd(inst) as i32;
        let fa = decode::ra(inst) as i32;
        let fb = decode::rb(inst) as i32;

        // 5-bit A-form arithmetic Paired Singles (`ps_sum0/1`, `ps_muls0/1`, `ps_madds0/1`,
        // `ps_div`, `ps_sub`, `ps_add`, `ps_sel`, `ps_res`, `ps_mul`, `ps_rsqrte`, `ps_*madd/sub`).
        match decode::subop5(inst) {
            10 | 11 if self.cfg.fp_arith_fast && packed_layout => {
                // ps_sum0 (10): [a.ps0 + b.ps1, c.ps1], FPRF from ps0
                // ps_sum1 (11): [c.ps0, a.ps0 + b.ps1], FPRF from ps1
                let is_sum1 = decode::subop5(inst) == 11;
                let fc = decode::fc(inst) as i32;
                let slow_lbl = self.make_slow_exit(pc, prior_cycles);
                self.a.mov64_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, fpr_ptr) as i32);
                self.a.movsd_xm(Xmm::Xmm0, Reg::R8, fa * 16 + ps0_off);
                self.a.movsd_xm(Xmm::Xmm1, Reg::R8, fb * 16 + ps1_off);
                self.a.addsd(Xmm::Xmm0, Xmm::Xmm1); // sum in Xmm0
                self.a.movsd_xm(
                    Xmm::Xmm1,
                    Reg::R8,
                    fc * 16 + if is_sum1 { ps0_off } else { ps1_off },
                );

                // Guard both pre-rounding f64 values (exact +/-0.0 or exp in 897..=1149).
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
                if is_sum1 {
                    self.a.movsd_mx(Reg::R8, fd * 16 + ps0_off, Xmm::Xmm1);
                    self.a.movsd_mx(Reg::R8, fd * 16 + ps1_off, Xmm::Xmm0);
                } else {
                    self.a.movsd_mx(Reg::R8, fd * 16 + ps0_off, Xmm::Xmm0);
                    self.a.movsd_mx(Reg::R8, fd * 16 + ps1_off, Xmm::Xmm1);
                }
                self.a.movq_rx(Reg::Rax, Xmm::Xmm0); // sum lane drives FPRF in both sum0 and sum1!
                self.emit_update_fprf_normal_or_zero();
                return LowerOutcome::Continue;
            }
            18 if self.cfg.fp_arith_fast && packed_layout => {
                // ps_div
                let slow_lbl = self.make_slow_exit(pc, prior_cycles);
                self.a.mov64_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, fpr_ptr) as i32);
                self.a.movupd_xm(Xmm::Xmm0, Reg::R8, fa * 16);
                self.a.movupd_xm(Xmm::Xmm1, Reg::R8, fb * 16);
                // Reject zero or Inf/NaN in either divisor lane.
                self.a.movq_rx(Reg::Rcx, Xmm::Xmm1);
                self.a.add64_rr(Reg::Rcx, Reg::Rcx);
                self.a.jcc(Cc::E, slow_lbl);
                self.a.shr64_ri(Reg::Rcx, 53);
                self.a.cmp32_ri(Reg::Rcx, 0x7FF);
                self.a.jcc(Cc::E, slow_lbl);
                self.a.movupd_xm(Xmm::Xmm2, Reg::R8, fb * 16);
                self.a.shufpd(Xmm::Xmm2, Xmm::Xmm2, 0b01);
                self.a.movq_rx(Reg::Rcx, Xmm::Xmm2);
                self.a.add64_rr(Reg::Rcx, Reg::Rcx);
                self.a.jcc(Cc::E, slow_lbl);
                self.a.shr64_ri(Reg::Rcx, 53);
                self.a.cmp32_ri(Reg::Rcx, 0x7FF);
                self.a.jcc(Cc::E, slow_lbl);

                self.a.divpd(Xmm::Xmm0, Xmm::Xmm1);

                self.a.movq_rx(Reg::Rcx, Xmm::Xmm0);
                self.a.add64_rr(Reg::Rcx, Reg::Rcx);
                let raw0_ok = self.a.label();
                self.a.jcc(Cc::E, raw0_ok);
                self.a.shr64_ri(Reg::Rcx, 53);
                self.a.add32_ri(Reg::Rcx, -897);
                self.a.cmp32_ri(Reg::Rcx, 252);
                self.a.jcc(Cc::A, slow_lbl);
                self.a.bind(raw0_ok);

                self.a.cvtpd2ps(Xmm::Xmm2, Xmm::Xmm0);
                self.a.cvtps2pd(Xmm::Xmm2, Xmm::Xmm2);

                self.a.shufpd(Xmm::Xmm0, Xmm::Xmm0, 0b01);
                self.a.movq_rx(Reg::Rcx, Xmm::Xmm0);
                self.a.add64_rr(Reg::Rcx, Reg::Rcx);
                let raw1_ok = self.a.label();
                self.a.jcc(Cc::E, raw1_ok);
                self.a.shr64_ri(Reg::Rcx, 53);
                self.a.add32_ri(Reg::Rcx, -897);
                self.a.cmp32_ri(Reg::Rcx, 252);
                self.a.jcc(Cc::A, slow_lbl);
                self.a.bind(raw1_ok);

                self.a.movq_rx(Reg::Rax, Xmm::Xmm2);
                self.a.movupd_mx(Reg::R8, fd * 16, Xmm::Xmm2);
                self.emit_update_fprf_normal_or_zero();
                return LowerOutcome::Continue;
            }
            24 | 26 if self.cfg.fp_arith_fast => {
                // ps_res (24) / ps_rsqrte (26): exact Gekko hardware lookup tables on both lanes.
                let is_rsqrte = decode::subop5(inst) == 26;
                let slow_lbl = self.make_slow_exit(pc, prior_cycles);
                self.a.mov64_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, fpr_ptr) as i32);
                // Compute lane 1 first into `xmm1`, then lane 0 into `xmm0`, so fallback is atomic!
                self.a.mov64_rm(Reg::Rax, Reg::R8, fb * fpr_stride + ps1_off);
                if is_rsqrte {
                    self.emit_approx_rsqrt_normal(slow_lbl);
                    // ps_rsqrte applies force_single; guard result exp in 897..=1149.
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

                self.a.mov64_rm(Reg::Rax, Reg::R8, fb * fpr_stride + ps0_off);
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
                    self.a.movq_rx(Reg::Rax, Xmm::Xmm0);
                } else {
                    self.emit_approx_recip_normal(slow_lbl);
                    self.a.movq_xr(Xmm::Xmm0, Reg::Rax);
                }

                self.a.movsd_mx(Reg::R8, fd * fpr_stride + ps0_off, Xmm::Xmm0);
                self.a.movsd_mx(Reg::R8, fd * fpr_stride + ps1_off, Xmm::Xmm1);
                self.emit_update_fprf_normal_or_zero();
                return LowerOutcome::Continue;
            }
            20 | 21 | 25 | 12 | 13 if self.cfg.fp_arith_fast && packed_layout => {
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
                        if op5 == 25 {
                            self.a.movupd_xm(Xmm::Xmm2, Reg::R8, fc * 16);
                            self.a.shufpd(Xmm::Xmm2, Xmm::Xmm2, 0b01); // lane 1 -> low
                            self.a.movq_rx(Reg::Rax, Xmm::Xmm2);
                            self.a.test32_ri(Reg::Rax, 0x1FFF_FFFF);
                            self.a.jcc(Cc::Ne, slow_lbl);
                        }
                        self.a.mulpd(Xmm::Xmm0, Xmm::Xmm1);
                    }
                    _ => unreachable!(),
                }

                // Guard BOTH pre-rounding f64 lanes in `Xmm0` against subnormals/overflow/Inf/NaN
                // (`exact +/-0.0` OR `exp in 897..=1149`). This guarantees 100% bit-exact parity
                // with `force_single` regardless of `FPSCR.NI` (no pre-rounding FTZ quirk or Inf).
                self.a.movq_rx(Reg::Rcx, Xmm::Xmm0);
                self.a.add64_rr(Reg::Rcx, Reg::Rcx);
                let raw0_ok = self.a.label();
                self.a.jcc(Cc::E, raw0_ok);
                self.a.shr64_ri(Reg::Rcx, 53);
                self.a.add32_ri(Reg::Rcx, -897);
                self.a.cmp32_ri(Reg::Rcx, 252);
                self.a.jcc(Cc::A, slow_lbl);
                self.a.bind(raw0_ok);

                // Round both lanes to IEEE-754 single and widen back to f64 BEFORE shuffling Xmm0.
                self.a.cvtpd2ps(Xmm::Xmm2, Xmm::Xmm0);
                self.a.cvtps2pd(Xmm::Xmm2, Xmm::Xmm2);

                self.a.shufpd(Xmm::Xmm0, Xmm::Xmm0, 0b01);
                self.a.movq_rx(Reg::Rcx, Xmm::Xmm0);
                self.a.add64_rr(Reg::Rcx, Reg::Rcx);
                let raw1_ok = self.a.label();
                self.a.jcc(Cc::E, raw1_ok);
                self.a.shr64_ri(Reg::Rcx, 53);
                self.a.add32_ri(Reg::Rcx, -897);
                self.a.cmp32_ri(Reg::Rcx, 252);
                self.a.jcc(Cc::A, slow_lbl);
                self.a.bind(raw1_ok);

                // Safe fast path: store paired result and update FPSCR.FPRF from lane 0 (`rax`).
                self.a.movq_rx(Reg::Rax, Xmm::Xmm2);
                self.a.movupd_mx(Reg::R8, fd * 16, Xmm::Xmm2);
                self.emit_update_fprf_normal_or_zero();
                return LowerOutcome::Continue;
            }
            14 | 15 | 28..=31 if self.cfg.fp_arith_fast && self.cfg.has_fma && packed_layout => {
                // FMA3 Paired Singles: `ps_madds0` (14), `ps_madds1` (15), `ps_msub` (28),
                // `ps_madd` (29), `ps_nmsub` (30), `ps_nmadd` (31).
                let op5 = decode::subop5(inst);
                let slow_lbl = self.make_slow_exit(pc, prior_cycles);
                let fc = decode::fc(inst) as i32;
                self.a.mov64_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, fpr_ptr) as i32);
                self.a.movupd_xm(Xmm::Xmm0, Reg::R8, fa * 16);
                self.a.movupd_xm(Xmm::Xmm1, Reg::R8, fc * 16);
                self.a.movupd_xm(Xmm::Xmm2, Reg::R8, fb * 16);

                if op5 == 14 {
                    self.a.shufpd(Xmm::Xmm1, Xmm::Xmm1, 0b00); // [c.ps0, c.ps0]
                } else if op5 == 15 {
                    self.a.shufpd(Xmm::Xmm1, Xmm::Xmm1, 0b11); // [c.ps1, c.ps1]
                }

                // Ensure Force25Bit(c) == c (low 29 bits == 0).
                self.a.movq_rx(Reg::Rax, Xmm::Xmm1);
                self.a.test32_ri(Reg::Rax, 0x1FFF_FFFF);
                self.a.jcc(Cc::Ne, slow_lbl);
                if op5 >= 28 {
                    self.a.movupd_xm(Xmm::Xmm3, Reg::R8, fc * 16);
                    self.a.shufpd(Xmm::Xmm3, Xmm::Xmm3, 0b01);
                    self.a.movq_rx(Reg::Rax, Xmm::Xmm3);
                    self.a.test32_ri(Reg::Rax, 0x1FFF_FFFF);
                    self.a.jcc(Cc::Ne, slow_lbl);
                }

                // Compute fused `a * c + b` or `a * c - b` in `Xmm0`.
                if matches!(op5, 28 | 30) {
                    self.a.vfmsub213pd(Xmm::Xmm0, Xmm::Xmm1, Xmm::Xmm2);
                } else {
                    self.a.vfmadd213pd(Xmm::Xmm0, Xmm::Xmm1, Xmm::Xmm2);
                }

                // Guard BOTH pre-rounding f64 lanes: exact +/-0.0 OR (exp in 897..=1149 AND
                // not an exact f32 halfway tie `(bits & 0x1FFF_FFFF) == 0x1000_0000` so the
                // 2Sum single-rounding adjustment stays 100% bit-exact!).
                self.a.movq_rx(Reg::Rcx, Xmm::Xmm0);
                self.a.mov64_rr(Reg::Rax, Reg::Rcx);
                self.a.add64_rr(Reg::Rcx, Reg::Rcx);
                let raw0_ok = self.a.label();
                self.a.jcc(Cc::E, raw0_ok);
                self.a.shr64_ri(Reg::Rcx, 53);
                self.a.add32_ri(Reg::Rcx, -897);
                self.a.cmp32_ri(Reg::Rcx, 252);
                self.a.jcc(Cc::A, slow_lbl);
                self.a.and32_ri(Reg::Rax, 0x1FFF_FFFF);
                self.a.cmp32_ri(Reg::Rax, 0x1000_0000);
                self.a.jcc(Cc::E, slow_lbl);
                self.a.bind(raw0_ok);

                // Round both lanes to f32 and widen back to f64 before shuffling Xmm0.
                self.a.cvtpd2ps(Xmm::Xmm2, Xmm::Xmm0);
                self.a.cvtps2pd(Xmm::Xmm2, Xmm::Xmm2);

                self.a.shufpd(Xmm::Xmm0, Xmm::Xmm0, 0b01);
                self.a.movq_rx(Reg::Rcx, Xmm::Xmm0);
                self.a.mov64_rr(Reg::Rax, Reg::Rcx);
                self.a.add64_rr(Reg::Rcx, Reg::Rcx);
                let raw1_ok = self.a.label();
                self.a.jcc(Cc::E, raw1_ok);
                self.a.shr64_ri(Reg::Rcx, 53);
                self.a.add32_ri(Reg::Rcx, -897);
                self.a.cmp32_ri(Reg::Rcx, 252);
                self.a.jcc(Cc::A, slow_lbl);
                self.a.and32_ri(Reg::Rax, 0x1FFF_FFFF);
                self.a.cmp32_ri(Reg::Rax, 0x1000_0000);
                self.a.jcc(Cc::E, slow_lbl);
                self.a.bind(raw1_ok);

                if matches!(op5, 30 | 31) {
                    // Negate both finite lanes (`ps_nmsub`, `ps_nmadd`).
                    self.a.mov64_ri(Reg::Rax, 0x8000_0000_0000_0000);
                    self.a.movq_xr(Xmm::Xmm3, Reg::Rax);
                    self.a.movlhps(Xmm::Xmm3, Xmm::Xmm3);
                    self.a.xorpd(Xmm::Xmm2, Xmm::Xmm3);
                }

                self.a.movq_rx(Reg::Rax, Xmm::Xmm2);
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

        // 10-bit X-form Paired Singles (compares + bit-exact moves/sign/merges).
        match decode::subop10(inst) {
            0 | 32 | 64 | 96 => {
                // ps_cmpu0 (0), ps_cmpo0 (32), ps_cmpu1 (64), ps_cmpo1 (96): ordered fast path.
                let lane_off =
                    if matches!(decode::subop10(inst), 64 | 96) { ps1_off } else { ps0_off };
                let slow_lbl = self.make_slow_exit(pc, prior_cycles);
                self.a.mov64_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, fpr_ptr) as i32);
                self.a.movsd_xm(Xmm::Xmm0, Reg::R8, fa * fpr_stride + lane_off);
                self.a.movsd_xm(Xmm::Xmm1, Reg::R8, fb * fpr_stride + lane_off);
                self.a.ucomisd(Xmm::Xmm0, Xmm::Xmm1);
                self.a.jcc(Cc::P, slow_lbl);
                self.a.mov32_ri(Reg::Rdx, 4); // FG
                self.a.mov32_ri(Reg::Rcx, 8); // FL
                self.a.cmov32(Cc::B, Reg::Rdx, Reg::Rcx);
                self.a.mov32_ri(Reg::Rcx, 2); // FE
                self.a.cmov32(Cc::E, Reg::Rdx, Reg::Rcx);

                self.a.mov32_rr(Reg::Rax, Reg::Rdx);
                self.a.shl32_ri(Reg::Rax, fpscr_bits::FPRF_SHIFT as u8);
                self.a.mov32_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, fpscr) as i32);
                self.a.and32_ri(Reg::R8, !fpscr_bits::FPRF_MASK);
                self.a.or32_rr(Reg::R8, Reg::Rax);
                self.a.mov32_mr(Reg::Rbp, offset_of!(JitContext, fpscr) as i32, Reg::R8);

                let shift = (28 - 4 * decode::crfd(inst)) as u8;
                let mask = !(0xFu32 << shift);
                self.a.shl32_ri(Reg::Rdx, shift);
                self.a.mov32_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, cr) as i32);
                self.a.and32_ri(Reg::R8, mask);
                self.a.or32_rr(Reg::R8, Reg::Rdx);
                self.a.mov32_mr(Reg::Rbp, offset_of!(JitContext, cr) as i32, Reg::R8);
                LowerOutcome::Continue
            }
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

    fn lower_table59(&mut self, pc: u32, inst: u32, prior_cycles: u32) -> LowerOutcome {
        if !self.cfg.fp_arith_fast || decode::rc(inst) {
            return LowerOutcome::Fallback;
        }
        let op5 = decode::subop5(inst);
        if op5 == 24 {
            // fres: exact 32-entry Gekko hardware reciprocal estimate (`fill_f64` + FPRF).
            let fpr_stride = core::mem::size_of::<Fpr>() as i32;
            let ps0_off = offset_of!(Fpr, ps0) as i32;
            let ps1_off = offset_of!(Fpr, ps1) as i32;
            let fd = decode::rd(inst) as i32;
            let fb = decode::rb(inst) as i32;
            let slow_lbl = self.make_slow_exit(pc, prior_cycles);
            self.a.mov64_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, fpr_ptr) as i32);
            self.a.mov64_rm(Reg::Rax, Reg::R8, fb * fpr_stride + ps0_off);
            self.emit_approx_recip_normal(slow_lbl);
            self.a.mov64_mr(Reg::R8, fd * fpr_stride + ps0_off, Reg::Rax);
            self.a.mov64_mr(Reg::R8, fd * fpr_stride + ps1_off, Reg::Rax);
            self.emit_update_fprf_normal_or_zero();
            return LowerOutcome::Continue;
        }
        let is_fma = matches!(op5, 28..=31) && self.cfg.has_fma;
        if !matches!(op5, 18 | 20 | 21 | 25) && !is_fma {
            return LowerOutcome::Fallback;
        }
        let fpr_stride = core::mem::size_of::<Fpr>() as i32;
        let ps0_off = offset_of!(Fpr, ps0) as i32;
        let ps1_off = offset_of!(Fpr, ps1) as i32;
        let fd = decode::rd(inst) as i32;
        let fa = decode::ra(inst) as i32;
        let fb = decode::rb(inst) as i32;
        let fc = decode::fc(inst) as i32;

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
            25 => {
                self.a.movsd_xm(Xmm::Xmm1, Reg::R8, fc * fpr_stride + ps0_off);
                // Ensure Force25Bit(c) == c (low 29 bits == 0).
                self.a.movq_rx(Reg::Rax, Xmm::Xmm1);
                self.a.test32_ri(Reg::Rax, 0x1FFF_FFFF);
                self.a.jcc(Cc::Ne, slow_lbl);
                self.a.mulsd(Xmm::Xmm0, Xmm::Xmm1);
            }
            18 => {
                // fdivs: fall back if divisor is +/-0.0 or Inf/NaN.
                self.a.movsd_xm(Xmm::Xmm1, Reg::R8, fb * fpr_stride + ps0_off);
                self.a.movq_rx(Reg::Rcx, Xmm::Xmm1);
                self.a.add64_rr(Reg::Rcx, Reg::Rcx);
                self.a.jcc(Cc::E, slow_lbl);
                self.a.shr64_ri(Reg::Rcx, 53);
                self.a.cmp32_ri(Reg::Rcx, 0x7FF);
                self.a.jcc(Cc::E, slow_lbl);
                self.a.divsd(Xmm::Xmm0, Xmm::Xmm1);
            }
            28..=31 => {
                // fmsubs (28), fmadds (29), fnmsubs (30), fnmadds (31) via FMA3
                self.a.movsd_xm(Xmm::Xmm1, Reg::R8, fc * fpr_stride + ps0_off);
                self.a.movq_rx(Reg::Rax, Xmm::Xmm1);
                self.a.test32_ri(Reg::Rax, 0x1FFF_FFFF);
                self.a.jcc(Cc::Ne, slow_lbl);
                self.a.movsd_xm(Xmm::Xmm2, Reg::R8, fb * fpr_stride + ps0_off);
                if matches!(op5, 29 | 31) {
                    self.a.vfmadd213sd(Xmm::Xmm0, Xmm::Xmm1, Xmm::Xmm2);
                } else {
                    self.a.vfmsub213sd(Xmm::Xmm0, Xmm::Xmm1, Xmm::Xmm2);
                }
            }
            _ => unreachable!(),
        }

        // Guard pre-rounding result in `Xmm0`: exact +/-0.0 OR `exp in 897..=1149`
        // (plus non-halfway tie check for FMA3 2Sum exactness).
        self.a.movq_rx(Reg::Rcx, Xmm::Xmm0);
        self.a.mov64_rr(Reg::Rax, Reg::Rcx);
        self.a.add64_rr(Reg::Rcx, Reg::Rcx);
        let ok = self.a.label();
        self.a.jcc(Cc::E, ok);
        self.a.shr64_ri(Reg::Rcx, 53);
        self.a.add32_ri(Reg::Rcx, -897);
        self.a.cmp32_ri(Reg::Rcx, 252);
        self.a.jcc(Cc::A, slow_lbl);
        if is_fma {
            self.a.and32_ri(Reg::Rax, 0x1FFF_FFFF);
            self.a.cmp32_ri(Reg::Rax, 0x1000_0000);
            self.a.jcc(Cc::E, slow_lbl);
        }
        self.a.bind(ok);

        self.a.cvtsd2ss(Xmm::Xmm1, Xmm::Xmm0);
        self.a.cvtss2sd(Xmm::Xmm1, Xmm::Xmm1);
        if op5 == 29 {
            // fmadds sets FI = (prod != rounded) and FR = 0 (and XX|FX if inexact).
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
        }
        if matches!(op5, 30 | 31) {
            self.a.mov64_ri(Reg::Rax, 0x8000_0000_0000_0000);
            self.a.movq_xr(Xmm::Xmm3, Reg::Rax);
            self.a.xorpd(Xmm::Xmm1, Xmm::Xmm3);
        }
        self.a.movq_rx(Reg::Rax, Xmm::Xmm1);
        // Single-precision ops duplicate the result into both ps0 and ps1 (`fill_f32`).
        self.a.movsd_mx(Reg::R8, fd * fpr_stride + ps0_off, Xmm::Xmm1);
        self.a.movsd_mx(Reg::R8, fd * fpr_stride + ps1_off, Xmm::Xmm1);
        if op5 == 25 {
            self.a.mov32_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, fpscr) as i32);
            self.a.and32_ri(Reg::Rdx, !(fpscr_bits::FI | fpscr_bits::FR));
            self.a.mov32_mr(Reg::Rbp, offset_of!(JitContext, fpscr) as i32, Reg::Rdx);
        }
        self.emit_update_fprf_normal_or_zero();
        LowerOutcome::Continue
    }

    fn lower_table63(&mut self, pc: u32, inst: u32, prior_cycles: u32) -> LowerOutcome {
        if !self.cfg.fp_enabled || decode::rc(inst) {
            return LowerOutcome::Fallback;
        }
        let fpr_stride = core::mem::size_of::<Fpr>() as i32;
        let ps0_off = offset_of!(Fpr, ps0) as i32;
        let fd = decode::rd(inst) as i32;
        let fa = decode::ra(inst) as i32;
        let fb = decode::rb(inst) as i32;
        let fc = decode::fc(inst) as i32;

        // 5-bit A-form scalar double ops (`fdiv`, `fsub`, `fadd`, `fmul`, `fsel`, `fmsub`, `fmadd`, `fnmsub`, `fnmadd`).
        match decode::subop5(inst) {
            18 | 20 | 21 | 25 if self.cfg.fp_arith_fast => {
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
                    25 => {
                        self.a.movsd_xm(Xmm::Xmm1, Reg::R8, fc * fpr_stride + ps0_off);
                        self.a.mulsd(Xmm::Xmm0, Xmm::Xmm1);
                    }
                    18 => {
                        // fdiv: fall back on zero/Inf/NaN divisor.
                        self.a.movsd_xm(Xmm::Xmm1, Reg::R8, fb * fpr_stride + ps0_off);
                        self.a.movq_rx(Reg::Rcx, Xmm::Xmm1);
                        self.a.add64_rr(Reg::Rcx, Reg::Rcx);
                        self.a.jcc(Cc::E, slow_lbl);
                        self.a.shr64_ri(Reg::Rcx, 53);
                        self.a.cmp32_ri(Reg::Rcx, 0x7FF);
                        self.a.jcc(Cc::E, slow_lbl);
                        self.a.divsd(Xmm::Xmm0, Xmm::Xmm1);
                    }
                    _ => unreachable!(),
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
            28..=31 if self.cfg.fp_arith_fast && self.cfg.has_fma => {
                // fmsub (28), fmadd (29), fnmsub (30), fnmadd (31) via FMA3.
                let op5 = decode::subop5(inst);
                let slow_lbl = self.make_slow_exit(pc, prior_cycles);
                self.a.mov64_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, fpr_ptr) as i32);
                self.a.movsd_xm(Xmm::Xmm0, Reg::R8, fa * fpr_stride + ps0_off);
                self.a.movsd_xm(Xmm::Xmm1, Reg::R8, fc * fpr_stride + ps0_off);
                self.a.movsd_xm(Xmm::Xmm2, Reg::R8, fb * fpr_stride + ps0_off);
                if matches!(op5, 28 | 30) {
                    self.a.vfmsub213sd(Xmm::Xmm0, Xmm::Xmm1, Xmm::Xmm2);
                } else {
                    self.a.vfmadd213sd(Xmm::Xmm0, Xmm::Xmm1, Xmm::Xmm2);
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
                    self.a.mov64_ri(Reg::Rdx, 0x8000_0000_0000_0000);
                    self.a.movq_xr(Xmm::Xmm3, Reg::Rdx);
                    self.a.xorpd(Xmm::Xmm0, Xmm::Xmm3);
                    self.a.movq_rx(Reg::Rax, Xmm::Xmm0);
                }
                self.a.movsd_mx(Reg::R8, fd * fpr_stride + ps0_off, Xmm::Xmm0);
                self.emit_update_fprf_normal_or_zero();
                return LowerOutcome::Continue;
            }
            26 if self.cfg.fp_arith_fast => {
                // frsqrte: exact 32-entry Gekko hardware reciprocal square-root estimate.
                let slow_lbl = self.make_slow_exit(pc, prior_cycles);
                self.a.mov64_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, fpr_ptr) as i32);
                self.a.mov64_rm(Reg::Rax, Reg::R8, fb * fpr_stride + ps0_off);
                self.emit_approx_rsqrt_normal(slow_lbl);
                self.a.mov64_mr(Reg::R8, fd * fpr_stride + ps0_off, Reg::Rax);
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

        // 10-bit X-form compares (`fcmpu`, `fcmpo`), `frsp`, `fctiwz`, & bit-exact moves/sign ops.
        match decode::subop10(inst) {
            12 if self.cfg.fp_arith_fast => {
                // frsp: fast path for both exact AND rounding `f64 -> f32` (finite normal or +/-0.0).
                let ps1_off = offset_of!(Fpr, ps1) as i32;
                let slow_lbl = self.make_slow_exit(pc, prior_cycles);
                self.a.mov64_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, fpr_ptr) as i32);
                self.a.movsd_xm(Xmm::Xmm0, Reg::R8, fb * fpr_stride + ps0_off);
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

                // Inexact rounding: fall back if XE trap is enabled; otherwise set FI|XX|FX
                // and set FR iff |rounded| > |b|.
                self.a.test32_ri(Reg::Rdx, fpscr_bits::XE);
                self.a.jcc(Cc::Ne, slow_lbl);
                self.a.and32_ri(Reg::Rdx, !fpscr_bits::FR);
                self.a.or32_ri(Reg::Rdx, fpscr_bits::FI | fpscr_bits::XX | fpscr_bits::FX);
                self.a.mov64_ri(Reg::Rax, 0x7FFF_FFFF_FFFF_FFFF);
                self.a.movq_xr(Xmm::Xmm3, Reg::Rax);
                self.a.andpd(Xmm::Xmm0, Xmm::Xmm3); // |b|
                self.a.movsd_mx(Reg::R8, fd * fpr_stride + ps0_off, Xmm::Xmm1);
                self.a.movsd_mx(Reg::R8, fd * fpr_stride + ps1_off, Xmm::Xmm1);
                self.a.movq_rx(Reg::Rax, Xmm::Xmm1); // preserve signed rounded bits for FPRF
                self.a.andpd(Xmm::Xmm1, Xmm::Xmm3); // |rounded|
                self.a.ucomisd(Xmm::Xmm1, Xmm::Xmm0);
                let no_fr = self.a.label();
                self.a.jcc(Cc::Be, no_fr);
                self.a.or32_ri(Reg::Rdx, fpscr_bits::FR);
                self.a.bind(no_fr);
                self.a.jmp(write_lbl);

                self.a.bind(exact_lbl);
                self.a.and32_ri(Reg::Rdx, !(fpscr_bits::FI | fpscr_bits::FR));
                self.a.movsd_mx(Reg::R8, fd * fpr_stride + ps0_off, Xmm::Xmm1);
                self.a.movsd_mx(Reg::R8, fd * fpr_stride + ps1_off, Xmm::Xmm1);
                self.a.movq_rx(Reg::Rax, Xmm::Xmm1);

                self.a.bind(write_lbl);
                self.a.mov32_mr(Reg::Rbp, offset_of!(JitContext, fpscr) as i32, Reg::Rdx);
                self.emit_update_fprf_normal_or_zero();
                LowerOutcome::Continue
            }
            15 if self.cfg.fp_arith_fast => {
                // fctiwz: truncate f64 -> i32 (handles +0.0, -0.0, and all in-range finite values).
                let slow_lbl = self.make_slow_exit(pc, prior_cycles);
                self.a.mov64_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, fpr_ptr) as i32);
                self.a.movsd_xm(Xmm::Xmm0, Reg::R8, fb * fpr_stride + ps0_off);
                self.a.cvttsd2si32(Reg::Rax, Xmm::Xmm0);
                self.a.cmp32_ri(Reg::Rax, i32::MIN);
                self.a.jcc(Cc::E, slow_lbl); // overflow / NaN / INT_MIN

                self.a.cvtsi2sd32(Xmm::Xmm1, Reg::Rax);
                self.a.mov32_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, fpscr) as i32);
                self.a.ucomisd(Xmm::Xmm0, Xmm::Xmm1);
                let exact_lbl = self.a.label();
                let write_lbl = self.a.label();
                self.a.jcc(Cc::E, exact_lbl);

                // Inexact: fall back if XE (inexact trap) is enabled; else set FI|XX|FX, clear FR.
                self.a.test32_ri(Reg::Rdx, fpscr_bits::XE);
                self.a.jcc(Cc::Ne, slow_lbl);
                self.a.and32_ri(Reg::Rdx, !fpscr_bits::FR);
                self.a.or32_ri(Reg::Rdx, fpscr_bits::FI | fpscr_bits::XX | fpscr_bits::FX);
                self.a.jmp(write_lbl);

                self.a.bind(exact_lbl);
                self.a.and32_ri(Reg::Rdx, !(fpscr_bits::FI | fpscr_bits::FR));

                self.a.bind(write_lbl);
                self.a.mov32_mr(Reg::Rbp, offset_of!(JitContext, fpscr) as i32, Reg::Rdx);
                // Store 0xFFF8_0000_0000_0000 | (eax as u32), plus bit 32 if `eax == 0 && b < -0.0`.
                self.a.mov32_mr(Reg::R8, fd * fpr_stride + ps0_off, Reg::Rax);
                self.a.mov32_ri(Reg::Rdx, 0xFFF8_0000);
                self.a.test32_rr(Reg::Rax, Reg::Rax);
                let hi_done = self.a.label();
                self.a.jcc(Cc::Ne, hi_done);
                self.a.movq_rx(Reg::Rcx, Xmm::Xmm0);
                self.a.shr64_ri(Reg::Rcx, 63);
                self.a.or32_rr(Reg::Rdx, Reg::Rcx);
                self.a.bind(hi_done);
                self.a.mov32_mr(Reg::R8, fd * fpr_stride + ps0_off + 4, Reg::Rdx);
                LowerOutcome::Continue
            }
            0 | 32 => {
                // fcmpu / fcmpo: fall back on unordered (NaN) so VXSNAN/VXVC stay exact.
                let slow_lbl = self.make_slow_exit(pc, prior_cycles);
                self.a.mov64_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, fpr_ptr) as i32);
                self.a.movsd_xm(Xmm::Xmm0, Reg::R8, fa * fpr_stride + ps0_off);
                self.a.movsd_xm(Xmm::Xmm1, Reg::R8, fb * fpr_stride + ps0_off);
                self.a.ucomisd(Xmm::Xmm0, Xmm::Xmm1);
                self.a.jcc(Cc::P, slow_lbl);
                // Ordered: CF=1 -> FL(8), ZF=1 -> FE(2), else FG(4).
                self.a.mov32_ri(Reg::Rdx, 4); // FG
                self.a.mov32_ri(Reg::Rcx, 8); // FL
                self.a.cmov32(Cc::B, Reg::Rdx, Reg::Rcx);
                self.a.mov32_ri(Reg::Rcx, 2); // FE
                self.a.cmov32(Cc::E, Reg::Rdx, Reg::Rcx);

                // Update FPSCR.FPRF (bits 16..12) with 4-bit FPCC (`C` bit cleared).
                self.a.mov32_rr(Reg::Rax, Reg::Rdx);
                self.a.shl32_ri(Reg::Rax, fpscr_bits::FPRF_SHIFT as u8);
                self.a.mov32_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, fpscr) as i32);
                self.a.and32_ri(Reg::R8, !fpscr_bits::FPRF_MASK);
                self.a.or32_rr(Reg::R8, Reg::Rax);
                self.a.mov32_mr(Reg::Rbp, offset_of!(JitContext, fpscr) as i32, Reg::R8);

                // Update CR[crfd].
                let shift = (28 - 4 * decode::crfd(inst)) as u8;
                let mask = !(0xFu32 << shift);
                self.a.shl32_ri(Reg::Rdx, shift);
                self.a.mov32_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, cr) as i32);
                self.a.and32_ri(Reg::R8, mask);
                self.a.or32_rr(Reg::R8, Reg::Rdx);
                self.a.mov32_mr(Reg::Rbp, offset_of!(JitContext, cr) as i32, Reg::R8);
                LowerOutcome::Continue
            }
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
        // Out-of-line Write Gather Pipe (`0xCC00_8000`) inline 32-byte staging stubs.
        // Expects raw effective address in `eax` (and `esi` if update).
        let wgp_buf_off = offset_of!(JitContext, wgp_buf) as i32;
        let fpr_stride = core::mem::size_of::<Fpr>() as i32;
        let ps0_off = offset_of!(Fpr, ps0) as i32;
        let ps1_off = offset_of!(Fpr, ps1) as i32;
        for stub in core::mem::take(&mut self.wgp_stubs) {
            self.a.bind(stub.wgp_label);
            let size = match stub.kind {
                WgpStoreKind::Int { size, .. } => size,
                WgpStoreKind::Stfs { .. } => 4,
                WgpStoreKind::Stfd { .. } => 8,
                WgpStoreKind::PsqF32 { scalar, .. } => {
                    if scalar {
                        4
                    } else {
                        8
                    }
                }
            };

            // Verify `(ea & 0xFFFF_F000) == ctx.wgp_fast_ea` (`1` sentinel disables fast WGP).
            self.a.mov32_rr(Reg::Rdx, Reg::Rax);
            self.a.and32_ri(Reg::Rdx, 0xFFFF_F000);
            self.a.cmp32_mr(Reg::Rbp, offset_of!(JitContext, wgp_fast_ea) as i32, Reg::Rdx);
            self.a.jcc(Cc::Ne, stub.slow_label);

            // PowerPC FP stores require 4-byte alignment; check 4 KiB page straddle for size > 1.
            if matches!(stub.kind, WgpStoreKind::Stfs { .. } | WgpStoreKind::Stfd { .. }) {
                self.a.test32_ri(Reg::Rax, 3);
                self.a.jcc(Cc::Ne, stub.slow_label);
            }
            if size > 1 {
                self.a.and32_ri(Reg::Rax, 0xFFF);
                self.a.cmp32_ri(Reg::Rax, (4096 - size) as i32);
                self.a.jcc(Cc::A, stub.slow_label);
            }

            // Load current `wgp_len` into `ecx` and append big-endian bytes into `ctx.wgp_buf`.
            self.a.mov32_rm(Reg::Rcx, Reg::Rbp, offset_of!(JitContext, wgp_len) as i32);
            match stub.kind {
                WgpStoreKind::Int { size: 1, rs } => {
                    self.load_gpr(Reg::Rax, rs);
                    self.a.mov8_mr_sib_disp(Reg::Rbp, Reg::Rcx, wgp_buf_off, Reg::Rax);
                }
                WgpStoreKind::Int { size: 2, rs } => {
                    self.load_gpr(Reg::Rax, rs);
                    self.a.rol16_8(Reg::Rax);
                    self.a.mov16_mr_sib_disp(Reg::Rbp, Reg::Rcx, wgp_buf_off, Reg::Rax);
                }
                WgpStoreKind::Int { size: 4, rs } => {
                    self.load_gpr(Reg::Rax, rs);
                    self.a.bswap32(Reg::Rax);
                    self.a.mov32_mr_sib_disp(Reg::Rbp, Reg::Rcx, wgp_buf_off, Reg::Rax);
                }
                WgpStoreKind::Int { .. } => unreachable!(),
                WgpStoreKind::Stfs { fs } => {
                    self.a.mov64_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, fpr_ptr) as i32);
                    self.a.mov64_rm(Reg::Rax, Reg::R8, (fs as i32) * fpr_stride + ps0_off);
                    self.a.mov64_rr(Reg::Rdx, Reg::Rax);
                    self.a.add64_rr(Reg::Rdx, Reg::Rdx);
                    let ok = self.a.label();
                    self.a.jcc(Cc::E, ok);
                    self.a.shr64_ri(Reg::Rdx, 53);
                    self.a.cmp32_ri(Reg::Rdx, 896);
                    self.a.jcc(Cc::Be, stub.slow_label);
                    self.a.bind(ok);
                    self.a.mov64_rr(Reg::Rdx, Reg::Rax);
                    self.a.shr64_ri(Reg::Rdx, 32);
                    self.a.and32_ri(Reg::Rdx, 0xC000_0000);
                    self.a.shr64_ri(Reg::Rax, 29);
                    self.a.and32_ri(Reg::Rax, 0x3FFF_FFFF);
                    self.a.or32_rr(Reg::Rax, Reg::Rdx);
                    self.a.bswap32(Reg::Rax);
                    self.a.mov32_mr_sib_disp(Reg::Rbp, Reg::Rcx, wgp_buf_off, Reg::Rax);
                }
                WgpStoreKind::Stfd { fs } => {
                    self.a.mov64_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, fpr_ptr) as i32);
                    self.a.mov64_rm(Reg::Rax, Reg::R8, (fs as i32) * fpr_stride + ps0_off);
                    self.a.bswap64(Reg::Rax);
                    self.a.mov64_mr_sib_disp(Reg::Rbp, Reg::Rcx, wgp_buf_off, Reg::Rax);
                }
                WgpStoreKind::PsqF32 { fs, scalar } => {
                    self.a.mov64_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, fpr_ptr) as i32);
                    self.a.mov64_rm(Reg::Rax, Reg::R8, (fs as i32) * fpr_stride + ps0_off);
                    emit_ftz_conv_be(&mut self.a);
                    self.a.mov32_mr_sib_disp(Reg::Rbp, Reg::Rcx, wgp_buf_off, Reg::Rax);
                    if !scalar {
                        self.a.mov64_rm(Reg::Rax, Reg::R8, (fs as i32) * fpr_stride + ps1_off);
                        emit_ftz_conv_be(&mut self.a);
                        self.a.mov32_mr_sib_disp(Reg::Rbp, Reg::Rcx, wgp_buf_off + 4, Reg::Rax);
                    }
                }
            }

            if stub.update {
                self.store_gpr(stub.ra, Reg::Rsi);
            }
            self.a.add32_ri(Reg::Rcx, size as i32);
            self.a.mov32_mr(Reg::Rbp, offset_of!(JitContext, wgp_len) as i32, Reg::Rcx);
            self.a.cmp32_mr(Reg::Rbp, offset_of!(JitContext, wgp_limit) as i32, Reg::Rcx);
            // If `wgp_limit > wgp_len` (i.e. `wgp_len < wgp_limit`): stay inside native block!
            self.a.jcc(Cc::A, stub.resume_label);

            // Reached 32-byte burst threshold: commit cycles and flush via `Gekko::wgp_write`.
            self.a.add64_ri(Reg::R14, (stub.prior_cycles + stub.cost) as i32);
            self.a.mov32_mi(Reg::Rbp, offset_of!(JitContext, pc) as i32, stub.pc.wrapping_add(4));
            self.a.mov32_mi(
                Reg::Rbp,
                offset_of!(JitContext, exit_reason) as i32,
                exit_reason::WGP_FLUSH,
            );
            self.a.jmp_m(Reg::Rbp, offset_of!(JitContext, exit_trampoline) as i32);
        }

        // Out-of-line Level-2 `word_bitmap` checks for mixed code+data 4 KiB pages.
        // Expects physical MEM1 offset in `ecx`; preserves `ecx` and `esi`.
        for chk in core::mem::take(&mut self.smc_l2_checks) {
            self.a.bind(chk.check_label);
            self.a.mov64_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, word_bitmap_ptr) as i32);

            // Helper: test 1 bit in `word_bitmap` for byte address in `eax` (clobbers `eax`, `rdx`).
            // On a hit (`CF=1`), sets `ecx = eax << 2` (exact matching compiled word address) before
            // jumping to `smc_lbl` so `invalidate_range(smc_phys, 4)` always hits the exact word;
            // on a miss (`CF=0`), leaves `ecx` intact for subsequent checks and `resume_label`.
            let emit_test_word = |a: &mut Asm, smc_lbl: Label| {
                a.mov32_rr(Reg::Rdx, Reg::Rax);
                a.shr32_ri(Reg::Rdx, 8); // (phys >> 2) >> 6 = u64 index
                a.mov64_rm_sib_scale8(Reg::Rdx, Reg::R8, Reg::Rdx);
                a.shr32_ri(Reg::Rax, 2); // word index (bt masks mod 64)
                a.bt64_rr(Reg::Rdx, Reg::Rax);
                let next_lbl = a.label();
                a.jcc(Cc::Ae, next_lbl); // CF=0 -> not a compiled code word
                a.shl32_ri(Reg::Rax, 2);
                a.mov32_rr(Reg::Rcx, Reg::Rax);
                a.jmp(smc_lbl);
                a.bind(next_lbl);
            };

            // Always test first word (`ecx`).
            self.a.mov32_rr(Reg::Rax, Reg::Rcx);
            emit_test_word(&mut self.a, chk.smc_exit_label);

            // For 8-byte stores (`stfd`/`psq_st`), also test second word (`ecx + 4`).
            if chk.size >= 8 {
                self.a.mov32_rr(Reg::Rax, Reg::Rcx);
                self.a.add32_ri(Reg::Rax, 4);
                emit_test_word(&mut self.a, chk.smc_exit_label);
            }
            // For multi-byte stores (`size > 1`), also test last byte's word (`ecx + size - 1`)
            // in case an unaligned store straddles a 4-byte word boundary.
            if chk.size > 1 {
                self.a.mov32_rr(Reg::Rax, Reg::Rcx);
                self.a.add32_ri(Reg::Rax, (chk.size - 1) as i32);
                emit_test_word(&mut self.a, chk.smc_exit_label);
            }

            // None of the touched words contain compiled code -> resume native store!
            self.a.jmp(chk.resume_label);
        }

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
