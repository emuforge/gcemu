//! Native `x86_64` (+ SSE2 / FMA3 / MOVBE) Gekko basic-block compiler and
//! System V / Win64 ABI trampolines, modeled on Dolphin's `Jit64`.
//!
//! Compiles hot Gekko PowerPC basic blocks to native `x86_64` machine code with:
//! - Hardware 4 GiB Fastmem (`FastmemArena`, `R13 = arena_base`) with `SIGSEGV`
//!   fault-table redirection and in-place backpatching for MMIO / WGP / SMC
//! - Software-masked MEM1 fallback for Windows and real mode (`MSR.DR == 0`)
//! - Dolphin-style basic-block GPR (7 host regs + constant propagation) and FPR
//!   (12 host XMMs `Xmm4..=Xmm15`) register caching
//! - Fused `cmp*` / `Rc=1` + conditional branch directly off host EFLAGS with
//!   EFLAGS-preserving register flush and single-byte `cr_fields` updates
//! - Dead-CR elimination and dead-`FPSCR.FPRF` deferral with cold-stub recovery
//! - 2-way static block chaining (`jmp rel32`), self-loop back-edges, and O(1)
//!   idempotent polling loop fast-forwarding

use core::mem::offset_of;

use gc_cpu::decode;
use gc_cpu::regs::{Fpr, cr_bits, fpscr_bits, hid0_bits, msr_bits, spr, xer_bits};

pub use crate::analyze::MAX_BLOCK_INSNS;
use crate::analyze::{BlockAnalysis, can_fuse_cr_branch};
use crate::context::{DISPATCH_MASK, DTLB_MASK, DispatchEntry, FpConsts, JitContext, exit_reason};
use crate::regcache::{FprCache, GprCache, RegFlushSnapshot};
use crate::x64::{Asm, Cc, JmpPatch, Label, Reg, Xmm};

/// Resolved fastmem fault site inside a compiled `x86_64` block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FastmemSite {
    /// Byte offset of the faulting `[r13 + rax]` memory access instruction (`>= 5` bytes).
    pub fault_offset: usize,
    /// Byte offset of the out-of-line recovery stub inside the same block.
    pub stub_offset: usize,
    /// `true` for store instructions, `false` for loads.
    pub is_store: bool,
}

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
    /// Hardware fastmem fault sites (`fault_offset`, `stub_offset`, `is_store`).
    pub fastmem_sites: Vec<FastmemSite>,
    /// `true` if this block is an unconditional `b .` or idempotent poll loop.
    pub is_self_spin: bool,
}

/// Emits permanent `x86_64` ABI trampolines (`enter`, `exit`, `dispatch`, `uncompiled`,
/// `mmio_read`, `mmio_write`, `l2_smc`, `l1_dma`).
///
/// Supports both System V AMD64 (`rdi = ctx, rsi = block`) and Win64
/// (`rcx = ctx, rdx = block`, preserving callee-saved `Xmm6..=Xmm15`).
#[allow(clippy::type_complexity)]
pub fn emit_x64_trampolines() -> (Vec<u8>, usize, usize, usize, usize, usize, usize, usize) {
    let mut a = Asm::new();

    // --- enter(ctx, block_ptr) ---
    // Keep RSP 16-byte aligned.
    // SysV: 6 pushes (48B) + ret (8B) = 56B -> sub rsp, 8.
    // Win64: 8 pushes (64B) + ret (8B) = 72B -> sub rsp, 200 (160B Xmm6..15 + 32B shadow + 8B align).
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
        a.sub64_ri(Reg::Rsp, 200);
        let win_xmms = [
            Xmm::Xmm6,
            Xmm::Xmm7,
            Xmm::Xmm8,
            Xmm::Xmm9,
            Xmm::Xmm10,
            Xmm::Xmm11,
            Xmm::Xmm12,
            Xmm::Xmm13,
            Xmm::Xmm14,
            Xmm::Xmm15,
        ];
        for (i, x) in win_xmms.into_iter().enumerate() {
            a.movups_mx(Reg::Rsp, 32 + (i as i32) * 16, x);
        }
        a.mov64_rr(Reg::Rbp, Reg::Rcx); // arg0 = ctx
        a.mov64_rr(Reg::Rax, Reg::Rdx); // arg1 = block_ptr
    }

    #[cfg(not(windows))]
    {
        a.sub64_ri(Reg::Rsp, 8);
        a.mov64_rr(Reg::Rbp, Reg::Rdi); // arg0 = ctx
        a.mov64_rr(Reg::Rax, Reg::Rsi); // arg1 = block_ptr
    }

    // Load pinned execution registers from JitContext:
    // R12 = gpr_ptr, R13 = fastmem_ptr, R14 = downcount (limit - cycles).
    a.mov64_rm(Reg::R12, Reg::Rbp, offset_of!(JitContext, gpr_ptr) as i32);
    a.mov64_rm(Reg::R13, Reg::Rbp, offset_of!(JitContext, fastmem_ptr) as i32);
    a.mov64_rm(Reg::R14, Reg::Rbp, offset_of!(JitContext, limit) as i32);
    a.mov64_rm(Reg::Rcx, Reg::Rbp, offset_of!(JitContext, cycles) as i32);
    a.sub64_rr(Reg::R14, Reg::Rcx);

    // Push a 16-byte sentinel frame for Dolphin's BLR hardware Return Stack Buffer
    // optimization (`call rel32` + `ret 8`). `[rsp + 8] = u64::MAX` never matches
    // any valid `(mode << 32) | pc` tag, and `exit` restores `rsp` unconditionally.
    a.mov64_ri(Reg::Rcx, u64::MAX);
    a.push_r(Reg::Rcx);
    a.push_r(Reg::Rcx);
    a.mov64_mr(Reg::Rbp, offset_of!(JitContext, saved_rsp) as i32, Reg::Rsp);
    a.mov64_rr(Reg::Rcx, Reg::Rsp);
    a.sub64_ri(Reg::Rcx, 1024);
    a.mov64_mr(Reg::Rbp, offset_of!(JitContext, min_rsp) as i32, Reg::Rcx);
    a.jmp_r(Reg::Rax);

    // --- exit trampoline ---
    let exit_off = a.len();
    a.mov64_rm(Reg::Rsp, Reg::Rbp, offset_of!(JitContext, saved_rsp) as i32);
    a.add64_ri(Reg::Rsp, 16);
    a.mov64_rm(Reg::Rax, Reg::Rbp, offset_of!(JitContext, limit) as i32);
    a.sub64_rr(Reg::Rax, Reg::R14);
    a.mov64_mr(Reg::Rbp, offset_of!(JitContext, cycles) as i32, Reg::Rax);
    #[cfg(windows)]
    {
        let win_xmms = [
            Xmm::Xmm6,
            Xmm::Xmm7,
            Xmm::Xmm8,
            Xmm::Xmm9,
            Xmm::Xmm10,
            Xmm::Xmm11,
            Xmm::Xmm12,
            Xmm::Xmm13,
            Xmm::Xmm14,
            Xmm::Xmm15,
        ];
        for (i, x) in win_xmms.into_iter().enumerate() {
            a.movups_xm(x, Reg::Rsp, 32 + (i as i32) * 16);
        }
        a.add64_ri(Reg::Rsp, 200);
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

    a.test64_rr(Reg::R14, Reg::R14);
    a.jcc(Cc::Le, exit_limit_lbl);

    // idx = (eax >> 2) & DISPATCH_MASK; entry = dispatch_ptr + idx * 16.
    a.mov32_rr(Reg::Rcx, Reg::Rax);
    a.shr32_ri(Reg::Rcx, 2);
    a.and32_ri(Reg::Rcx, DISPATCH_MASK);
    a.shl64_ri(Reg::Rcx, 4); // sizeof(DispatchEntry) == 16
    a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, dispatch_ptr) as i32);
    a.add64_rr(Reg::Rdx, Reg::Rcx);

    a.cmp32_mr(Reg::Rdx, offset_of!(DispatchEntry, pc) as i32, Reg::Rax);
    a.jcc(Cc::Ne, uncompiled_lbl);
    a.mov32_rm(Reg::Rcx, Reg::Rbp, offset_of!(JitContext, mode) as i32);
    a.cmp32_mr(Reg::Rdx, offset_of!(DispatchEntry, mode) as i32, Reg::Rcx);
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

    // --- shared C-ABI save/call/restore helper for MMIO read & write trampolines ---
    // Expects `eax = phys`, `ecx = kind`, `rdx = cycles_now`, `rbp = ctx`.
    // When `stack_extra_8` is true, caller pushed 8 extra bytes before calling this helper.
    let emit_c_abi_call = |a: &mut Asm, fn_off: i32, stack_extra_8: bool| {
        a.push_r(Reg::Rsi);
        a.push_r(Reg::Rdi);
        a.push_r(Reg::R8);
        a.push_r(Reg::R9);
        a.push_r(Reg::R10);
        a.push_r(Reg::R11);

        #[cfg(not(windows))]
        {
            let sub_bytes = if stack_extra_8 { 192 } else { 200 };
            a.sub64_ri(Reg::Rsp, sub_bytes);
            let xmms = [
                Xmm::Xmm4,
                Xmm::Xmm5,
                Xmm::Xmm6,
                Xmm::Xmm7,
                Xmm::Xmm8,
                Xmm::Xmm9,
                Xmm::Xmm10,
                Xmm::Xmm11,
                Xmm::Xmm12,
                Xmm::Xmm13,
                Xmm::Xmm14,
                Xmm::Xmm15,
            ];
            for (i, x) in xmms.into_iter().enumerate() {
                a.movups_mx(Reg::Rsp, (i as i32) * 16, x);
            }
            // SysV args: rdi = ctx, esi = phys, edx = kind, rcx = cycles_now.
            a.mov64_rr(Reg::Rdi, Reg::Rbp);
            a.mov32_rr(Reg::Rsi, Reg::Rax);
            a.mov64_rr(Reg::R8, Reg::Rdx);
            a.mov32_rr(Reg::Rdx, Reg::Rcx);
            a.mov64_rr(Reg::Rcx, Reg::R8);
            a.call_m(Reg::Rbp, fn_off);
            for (i, x) in xmms.into_iter().enumerate() {
                a.movups_xm(x, Reg::Rsp, (i as i32) * 16);
            }
            a.add64_ri(Reg::Rsp, sub_bytes);
        }

        #[cfg(windows)]
        {
            let sub_bytes = if stack_extra_8 { 64 } else { 72 };
            a.sub64_ri(Reg::Rsp, sub_bytes);
            a.movups_mx(Reg::Rsp, 32, Xmm::Xmm4);
            a.movups_mx(Reg::Rsp, 48, Xmm::Xmm5);
            // Win64 args: rcx = ctx, edx = phys, r8d = kind, r9 = cycles_now.
            a.mov64_rr(Reg::R9, Reg::Rdx);
            a.mov32_rr(Reg::R8, Reg::Rcx);
            a.mov32_rr(Reg::Rdx, Reg::Rax);
            a.mov64_rr(Reg::Rcx, Reg::Rbp);
            a.call_m(Reg::Rbp, fn_off);
            a.movups_xm(Xmm::Xmm4, Reg::Rsp, 32);
            a.movups_xm(Xmm::Xmm5, Reg::Rsp, 48);
            a.add64_ri(Reg::Rsp, sub_bytes);
        }

        a.pop_r(Reg::R11);
        a.pop_r(Reg::R10);
        a.pop_r(Reg::R9);
        a.pop_r(Reg::R8);
        a.pop_r(Reg::Rdi);
        a.pop_r(Reg::Rsi);
    };

    // --- permanent Fastmem Load trampoline (MMIO + Locked L1 + Polymorphic MEM1) ---
    // Input: `eax = raw_ea`, `ecx = kind (1=u8, 2=u16, 4=u32, 6=i16)`, `edx = prior_cycles`.
    // Preserves ALL cached GPRs (`Rbx`, `R15`, `Rsi`, `Rdi`, `R8..R11`), FPRs (`Xmm4..Xmm15`),
    // and pinned regs (`Rbp`, `R12..R14`). Saves raw `ea` in `[rbp + smc_phys]`.
    // Output: `edx == 0` -> OK (`eax = host-endian value`, bus_cost subtracted from `R14`);
    //         `edx == 1` -> fallback to `slow_label`;
    //         `edx == 2` -> IRQ exit (`rax = val | (bus_cost << 32) | (1 << 63)`).
    let mmio_read_off = a.len();
    {
        let not_mmio = a.label();
        let check_mem1 = a.label();
        let slow_ret = a.label();
        let irq_ret = a.label();
        let mmio_align_ok = a.label();

        a.mov32_mr(Reg::Rbp, offset_of!(JitContext, smc_phys) as i32, Reg::Rax);
        a.mov32_mr(Reg::Rbp, offset_of!(JitContext, mmio_val) as i32, Reg::Rdx);
        let chk_real_mmio = a.label();
        let mmio_range_ok = a.label();
        a.mov32_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, mmio_fast_ok) as i32);
        a.cmp32_ri(Reg::Rdx, 2);
        a.jcc(Cc::Ne, chk_real_mmio);
        a.mov32_rr(Reg::Rdx, Reg::Rax);
        a.and32_ri(Reg::Rdx, 0xFFFF_8000);
        a.cmp32_ri(Reg::Rdx, 0xCC00_0000u32 as i32);
        a.jcc(Cc::E, mmio_range_ok);
        a.jmp(not_mmio);

        a.bind(chk_real_mmio);
        a.cmp32_ri(Reg::Rdx, 1);
        a.jcc(Cc::Ne, not_mmio);
        a.mov32_rr(Reg::Rdx, Reg::Rax);
        a.and32_ri(Reg::Rdx, 0xFFFF_8000);
        a.cmp32_ri(Reg::Rdx, 0x0C00_0000u32 as i32);
        a.jcc(Cc::Ne, not_mmio);

        a.bind(mmio_range_ok);
        // Alignment check for 2-byte / 4-byte MMIO reads.
        a.cmp32_ri(Reg::Rcx, 1);
        a.jcc(Cc::E, mmio_align_ok);
        let mmio_chk2 = a.label();
        a.cmp32_ri(Reg::Rcx, 4);
        a.jcc(Cc::Ne, mmio_chk2);
        a.test32_ri(Reg::Rax, 3);
        a.jcc(Cc::Ne, slow_ret);
        a.jmp(mmio_align_ok);
        a.bind(mmio_chk2);
        a.test32_ri(Reg::Rax, 1);
        a.jcc(Cc::Ne, slow_ret);

        a.bind(mmio_align_ok);
        a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, limit) as i32);
        a.sub64_rr(Reg::Rdx, Reg::R14);
        a.mov32_rm(Reg::Rax, Reg::Rbp, offset_of!(JitContext, mmio_val) as i32);
        a.add64_rr(Reg::Rdx, Reg::Rax);
        a.mov32_rm(Reg::Rax, Reg::Rbp, offset_of!(JitContext, smc_phys) as i32);
        a.and32_ri(Reg::Rax, 0x0FFF_FFFF);
        emit_c_abi_call(&mut a, offset_of!(JitContext, mmio_read_fn) as i32, false);
        a.cmp64_ri(Reg::Rax, -1);
        a.jcc(Cc::E, slow_ret);
        a.test64_rr(Reg::Rax, Reg::Rax);
        a.jcc(Cc::S, irq_ret);
        a.mov64_rr(Reg::Rdx, Reg::Rax);
        a.shr64_ri(Reg::Rdx, 32);
        a.sub64_rr(Reg::R14, Reg::Rdx);
        a.xor32_rr(Reg::Rdx, Reg::Rdx);
        a.ret();

        a.bind(irq_ret);
        a.mov32_ri(Reg::Rdx, 2);
        a.ret();

        // Not MMIO: check 16 KiB Locked L1 Data Cache (`0xE000_0000..=0xE000_3FFF`).
        a.bind(not_mmio);
        a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, locked_l1_ptr) as i32);
        a.test64_rr(Reg::Rdx, Reg::Rdx);
        a.jcc(Cc::E, check_mem1);
        a.mov32_rr(Reg::Rdx, Reg::Rax);
        a.and32_ri(Reg::Rdx, 0xFFFF_C000);
        a.cmp32_ri(Reg::Rdx, 0xE000_0000u32 as i32);
        a.jcc(Cc::Ne, check_mem1);
        let l1_b = a.label();
        let l1_w = a.label();
        a.cmp32_ri(Reg::Rcx, 4);
        a.jcc(Cc::E, l1_w);
        a.cmp32_ri(Reg::Rcx, 1);
        a.jcc(Cc::E, l1_b);
        // 2-byte Locked L1 load (aligned)
        a.test32_ri(Reg::Rax, 1);
        a.jcc(Cc::Ne, slow_ret);
        a.and32_ri(Reg::Rax, 0x3FFF);
        a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, locked_l1_ptr) as i32);
        a.movzx16_rm_sib(Reg::Rax, Reg::Rdx, Reg::Rax);
        a.rol16_8(Reg::Rax);
        let l1_h_done = a.label();
        a.cmp32_ri(Reg::Rcx, 6);
        a.jcc(Cc::Ne, l1_h_done);
        a.movsx16_rr(Reg::Rax, Reg::Rax);
        a.bind(l1_h_done);
        a.xor32_rr(Reg::Rdx, Reg::Rdx);
        a.ret();
        a.bind(l1_b);
        a.and32_ri(Reg::Rax, 0x3FFF);
        a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, locked_l1_ptr) as i32);
        a.movzx8_rm_sib(Reg::Rax, Reg::Rdx, Reg::Rax);
        a.xor32_rr(Reg::Rdx, Reg::Rdx);
        a.ret();
        a.bind(l1_w);
        a.test32_ri(Reg::Rax, 3);
        a.jcc(Cc::Ne, slow_ret);
        a.and32_ri(Reg::Rax, 0x3FFF);
        a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, locked_l1_ptr) as i32);
        a.mov32_rm_sib(Reg::Rax, Reg::Rdx, Reg::Rax);
        a.bswap32(Reg::Rax);
        a.xor32_rr(Reg::Rdx, Reg::Rdx);
        a.ret();

        // Polymorphic MEM1 load on an already-backpatched site, plus inline software DTLB
        // + C-ABI MMU fallback for paged virtual memory (`0x7xxx_xxxx`).
        a.bind(check_mem1);
        let dtlb_read = a.label();
        let mmu_read_call = a.label();
        let mem1_phys_ready = a.label();
        a.test32_rr(Reg::Rax, Reg::Rax);
        a.jcc(Cc::Ns, dtlb_read);
        a.mov32_rr(Reg::Rdx, Reg::Rax);
        a.and32_ri(Reg::Rdx, 0xBFFF_FFFF);
        a.add32_ri(Reg::Rdx, 0x8000_0000u32 as i32);
        a.bind(mem1_phys_ready);
        a.mov32_rm(Reg::Rax, Reg::Rbp, offset_of!(JitContext, mem1_len) as i32);
        let m1_b = a.label();
        let m1_w = a.label();
        a.cmp32_ri(Reg::Rcx, 4);
        a.jcc(Cc::E, m1_w);
        a.cmp32_ri(Reg::Rcx, 1);
        a.jcc(Cc::E, m1_b);
        a.sub32_ri(Reg::Rax, 1);
        a.cmp32_rr(Reg::Rdx, Reg::Rax);
        a.jcc(Cc::Ae, slow_ret);
        a.mov64_rm(Reg::Rax, Reg::Rbp, offset_of!(JitContext, mem1_ptr) as i32);
        a.movzx16_rm_sib(Reg::Rax, Reg::Rax, Reg::Rdx);
        a.rol16_8(Reg::Rax);
        let m1_h_done = a.label();
        a.cmp32_ri(Reg::Rcx, 6);
        a.jcc(Cc::Ne, m1_h_done);
        a.movsx16_rr(Reg::Rax, Reg::Rax);
        a.bind(m1_h_done);
        a.xor32_rr(Reg::Rdx, Reg::Rdx);
        a.ret();
        a.bind(m1_b);
        a.cmp32_rr(Reg::Rdx, Reg::Rax);
        a.jcc(Cc::Ae, slow_ret);
        a.mov64_rm(Reg::Rax, Reg::Rbp, offset_of!(JitContext, mem1_ptr) as i32);
        a.movzx8_rm_sib(Reg::Rax, Reg::Rax, Reg::Rdx);
        a.xor32_rr(Reg::Rdx, Reg::Rdx);
        a.ret();
        a.bind(m1_w);
        a.sub32_ri(Reg::Rax, 3);
        a.cmp32_rr(Reg::Rdx, Reg::Rax);
        a.jcc(Cc::Ae, slow_ret);
        a.mov64_rm(Reg::Rax, Reg::Rbp, offset_of!(JitContext, mem1_ptr) as i32);
        a.mov32_rm_sib(Reg::Rax, Reg::Rax, Reg::Rdx);
        a.bswap32(Reg::Rax);
        a.xor32_rr(Reg::Rdx, Reg::Rdx);
        a.ret();

        // Direct-mapped 256-entry software DTLB lookup (`dtlb_r[(ea >> 12) & 0xFF]`).
        a.bind(dtlb_read);
        a.mov32_rr(Reg::Rdx, Reg::Rax);
        a.shr32_ri(Reg::Rdx, 12);
        a.and32_ri(Reg::Rdx, DTLB_MASK);
        a.mov32_rm_sib_scale8_disp(
            Reg::Rax,
            Reg::Rbp,
            Reg::Rdx,
            offset_of!(JitContext, dtlb_r) as i32,
        );
        a.cmp32_ri(Reg::Rax, -1);
        a.jcc(Cc::E, mmu_read_call);
        a.xor32_rm(Reg::Rax, Reg::Rbp, offset_of!(JitContext, smc_phys) as i32);
        a.cmp32_ri(Reg::Rax, 0xFFC);
        a.jcc(Cc::A, mmu_read_call);
        a.mov32_rm_sib_scale8_disp(
            Reg::Rdx,
            Reg::Rbp,
            Reg::Rdx,
            (offset_of!(JitContext, dtlb_r) + 4) as i32,
        );
        a.or32_rr(Reg::Rdx, Reg::Rax);
        a.jmp(mem1_phys_ready);

        // Software DTLB miss: call `jit_mmu_read(ctx, raw_ea, kind, now)`.
        a.bind(mmu_read_call);
        a.mov32_rm(Reg::Rax, Reg::Rbp, offset_of!(JitContext, smc_phys) as i32);
        a.xor32_rr(Reg::Rdx, Reg::Rdx);
        emit_c_abi_call(&mut a, offset_of!(JitContext, mmu_read_fn) as i32, false);
        a.cmp64_ri(Reg::Rax, -1);
        a.jcc(Cc::E, slow_ret);
        a.xor32_rr(Reg::Rdx, Reg::Rdx);
        a.ret();

        a.bind(slow_ret);
        a.mov32_ri(Reg::Rdx, 1);
        a.ret();
    }

    // --- permanent Fastmem Store trampoline (Locked L1 + C-ABI MMIO write) ---
    // Input: `eax = raw_ea` (also saved in `[rbp + smc_phys]`), `[rbp + mmio_val] = val`,
    //        `ecx = size (1/2/4)`, `edx = prior_cycles`.
    // Output: `edx == 0` -> OK (bus_cost subtracted from `R14`);
    //         `edx == 1` -> fallback to `slow_label`;
    //         `edx == 2` -> IRQ exit (`rax = bus_cost | (1 << 63)`).
    let mmio_write_off = a.len();
    {
        let not_l1 = a.label();
        let slow_pop = a.label();
        let slow_nopop = a.label();
        let irq_nopop = a.label();
        let mmio_align_ok = a.label();

        a.push_r(Reg::Rdx); // preserve `prior_cycles` and align RSP to 16B!

        // 1. 16 KiB Locked L1 Data Cache (`0xE000_0000..=0xE000_3FFF`).
        a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, locked_l1_ptr) as i32);
        a.test64_rr(Reg::Rdx, Reg::Rdx);
        a.jcc(Cc::E, not_l1);
        a.mov32_rr(Reg::Rdx, Reg::Rax);
        a.and32_ri(Reg::Rdx, 0xFFFF_C000);
        a.cmp32_ri(Reg::Rdx, 0xE000_0000u32 as i32);
        a.jcc(Cc::Ne, not_l1);
        let l1_b = a.label();
        let l1_w = a.label();
        a.cmp32_ri(Reg::Rcx, 4);
        a.jcc(Cc::E, l1_w);
        a.cmp32_ri(Reg::Rcx, 1);
        a.jcc(Cc::E, l1_b);
        a.test32_ri(Reg::Rax, 1);
        a.jcc(Cc::Ne, slow_pop);
        a.and32_ri(Reg::Rax, 0x3FFF);
        a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, locked_l1_ptr) as i32);
        a.mov32_rm(Reg::Rcx, Reg::Rbp, offset_of!(JitContext, mmio_val) as i32);
        a.rol16_8(Reg::Rcx);
        a.mov16_mr_sib(Reg::Rdx, Reg::Rax, Reg::Rcx);
        a.add64_ri(Reg::Rsp, 8);
        a.xor32_rr(Reg::Rdx, Reg::Rdx);
        a.ret();
        a.bind(l1_b);
        a.and32_ri(Reg::Rax, 0x3FFF);
        a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, locked_l1_ptr) as i32);
        a.mov32_rm(Reg::Rcx, Reg::Rbp, offset_of!(JitContext, mmio_val) as i32);
        a.mov8_mr_sib(Reg::Rdx, Reg::Rax, Reg::Rcx);
        a.add64_ri(Reg::Rsp, 8);
        a.xor32_rr(Reg::Rdx, Reg::Rdx);
        a.ret();
        a.bind(l1_w);
        a.test32_ri(Reg::Rax, 3);
        a.jcc(Cc::Ne, slow_pop);
        a.and32_ri(Reg::Rax, 0x3FFF);
        a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, locked_l1_ptr) as i32);
        a.mov32_rm(Reg::Rcx, Reg::Rbp, offset_of!(JitContext, mmio_val) as i32);
        a.bswap32(Reg::Rcx);
        a.mov32_mr_sib(Reg::Rdx, Reg::Rax, Reg::Rcx);
        a.add64_ri(Reg::Rsp, 8);
        a.xor32_rr(Reg::Rdx, Reg::Rdx);
        a.ret();

        // 2. Direct C-ABI MMIO write (`0xCC00_0000..=0xCC00_7FFF` or real-mode `0x0C00_0000..=0x0C00_7FFF`).
        a.bind(not_l1);
        let chk_real_w = a.label();
        let mmio_w_range_ok = a.label();
        let dtlb_write = a.label();
        let mmu_write_call = a.label();
        a.mov32_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, mmio_fast_ok) as i32);
        a.cmp32_ri(Reg::Rdx, 2);
        a.jcc(Cc::Ne, chk_real_w);
        a.mov32_rr(Reg::Rdx, Reg::Rax);
        a.and32_ri(Reg::Rdx, 0xFFFF_8000);
        a.cmp32_ri(Reg::Rdx, 0xCC00_0000u32 as i32);
        a.jcc(Cc::E, mmio_w_range_ok);
        a.jmp(dtlb_write);

        a.bind(chk_real_w);
        a.cmp32_ri(Reg::Rdx, 1);
        a.jcc(Cc::Ne, dtlb_write);
        a.mov32_rr(Reg::Rdx, Reg::Rax);
        a.and32_ri(Reg::Rdx, 0xFFFF_8000);
        a.cmp32_ri(Reg::Rdx, 0x0C00_0000u32 as i32);
        a.jcc(Cc::Ne, dtlb_write);

        a.bind(mmio_w_range_ok);
        a.cmp32_ri(Reg::Rcx, 1);
        a.jcc(Cc::E, mmio_align_ok);
        let mmio_chk2 = a.label();
        a.cmp32_ri(Reg::Rcx, 4);
        a.jcc(Cc::Ne, mmio_chk2);
        a.test32_ri(Reg::Rax, 3);
        a.jcc(Cc::Ne, slow_pop);
        a.jmp(mmio_align_ok);
        a.bind(mmio_chk2);
        a.test32_ri(Reg::Rax, 1);
        a.jcc(Cc::Ne, slow_pop);

        a.bind(mmio_align_ok);
        a.and32_ri(Reg::Rax, 0x0FFF_FFFF);
        a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, limit) as i32);
        a.sub64_rr(Reg::Rdx, Reg::R14);
        a.add64_rm(Reg::Rdx, Reg::Rsp, 0);
        emit_c_abi_call(&mut a, offset_of!(JitContext, mmio_write_fn) as i32, true);
        a.add64_ri(Reg::Rsp, 8);
        a.cmp64_ri(Reg::Rax, -1);
        a.jcc(Cc::E, slow_nopop);
        a.test64_rr(Reg::Rax, Reg::Rax);
        a.jcc(Cc::S, irq_nopop);
        a.sub64_rr(Reg::R14, Reg::Rax);
        a.xor32_rr(Reg::Rdx, Reg::Rdx);
        a.ret();

        // 3. Direct-mapped 256-entry write DTLB (`dtlb_w[(ea >> 12) & 0xFF]`, clean non-code MEM1 pages).
        a.bind(dtlb_write);
        a.mov32_rr(Reg::Rdx, Reg::Rax);
        a.shr32_ri(Reg::Rdx, 12);
        a.and32_ri(Reg::Rdx, DTLB_MASK);
        a.mov32_rm_sib_scale8_disp(
            Reg::Rax,
            Reg::Rbp,
            Reg::Rdx,
            offset_of!(JitContext, dtlb_w) as i32,
        );
        a.cmp32_ri(Reg::Rax, -1);
        a.jcc(Cc::E, mmu_write_call);
        a.xor32_rm(Reg::Rax, Reg::Rbp, offset_of!(JitContext, smc_phys) as i32);
        a.cmp32_ri(Reg::Rax, 0xFFC);
        a.jcc(Cc::A, mmu_write_call);
        a.mov32_rm_sib_scale8_disp(
            Reg::Rdx,
            Reg::Rbp,
            Reg::Rdx,
            (offset_of!(JitContext, dtlb_w) + 4) as i32,
        );
        a.or32_rr(Reg::Rdx, Reg::Rax);
        a.mov64_rm(Reg::Rax, Reg::Rbp, offset_of!(JitContext, mem1_ptr) as i32);
        let dw_b = a.label();
        let dw_w = a.label();
        a.cmp32_ri(Reg::Rcx, 4);
        a.jcc(Cc::E, dw_w);
        a.cmp32_ri(Reg::Rcx, 1);
        a.jcc(Cc::E, dw_b);
        a.mov32_rm(Reg::Rcx, Reg::Rbp, offset_of!(JitContext, mmio_val) as i32);
        a.rol16_8(Reg::Rcx);
        a.mov16_mr_sib(Reg::Rax, Reg::Rdx, Reg::Rcx);
        a.add64_ri(Reg::Rsp, 8);
        a.xor32_rr(Reg::Rdx, Reg::Rdx);
        a.ret();
        a.bind(dw_b);
        a.mov32_rm(Reg::Rcx, Reg::Rbp, offset_of!(JitContext, mmio_val) as i32);
        a.mov8_mr_sib(Reg::Rax, Reg::Rdx, Reg::Rcx);
        a.add64_ri(Reg::Rsp, 8);
        a.xor32_rr(Reg::Rdx, Reg::Rdx);
        a.ret();
        a.bind(dw_w);
        a.mov32_rm(Reg::Rcx, Reg::Rbp, offset_of!(JitContext, mmio_val) as i32);
        a.bswap32(Reg::Rcx);
        a.mov32_mr_sib(Reg::Rax, Reg::Rdx, Reg::Rcx);
        a.add64_ri(Reg::Rsp, 8);
        a.xor32_rr(Reg::Rdx, Reg::Rdx);
        a.ret();

        // Write DTLB miss: call `jit_mmu_write(ctx, raw_ea, size, now)`.
        a.bind(mmu_write_call);
        a.mov32_rm(Reg::Rax, Reg::Rbp, offset_of!(JitContext, smc_phys) as i32);
        a.xor32_rr(Reg::Rdx, Reg::Rdx);
        emit_c_abi_call(&mut a, offset_of!(JitContext, mmu_write_fn) as i32, true);
        a.add64_ri(Reg::Rsp, 8);
        a.cmp64_ri(Reg::Rax, -1);
        a.jcc(Cc::E, slow_nopop);
        a.xor32_rr(Reg::Rdx, Reg::Rdx);
        a.ret();

        a.bind(irq_nopop);
        a.mov32_ri(Reg::Rdx, 2);
        a.ret();
        a.bind(slow_pop);
        a.add64_ri(Reg::Rsp, 8);
        a.bind(slow_nopop);
        a.mov32_ri(Reg::Rdx, 1);
        a.ret();
    }

    // --- permanent Level-2 `word_bitmap` SMC check trampoline ---
    // Input: `ecx = phys`, `edx = size (1/2/4/8)`, `rbp = ctx`.
    // Output: `eax == 0` -> clean (`ecx` preserved); `eax == 1` -> SMC hit (`ecx = hit_word_phys`).
    let l2_smc_off = a.len();
    {
        let hit_lbl = a.label();
        let miss_lbl = a.label();
        let check_end_lbl = a.label();

        // Check word at `ecx + 0`.
        a.mov32_rr(Reg::Rax, Reg::Rcx);
        a.shr32_ri(Reg::Rax, 8);
        a.push_r(Reg::Rdx); // save `size` at `[rsp]`
        a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, word_bitmap_ptr) as i32);
        a.mov64_rm_sib_scale8(Reg::Rdx, Reg::Rdx, Reg::Rax);
        a.mov32_rr(Reg::Rax, Reg::Rcx);
        a.shr32_ri(Reg::Rax, 2);
        a.bt64_rr(Reg::Rdx, Reg::Rax);
        a.jcc(Cc::B, hit_lbl);

        // If `size == 1`, done!
        a.mov32_rm(Reg::Rdx, Reg::Rsp, 0);
        a.cmp32_ri(Reg::Rdx, 1);
        a.jcc(Cc::E, miss_lbl);

        // If `size >= 8`, also check `ecx + 4`.
        a.cmp32_ri(Reg::Rdx, 8);
        a.jcc(Cc::B, check_end_lbl);
        a.lea32_rm(Reg::Rax, Reg::Rcx, 4);
        a.shr32_ri(Reg::Rax, 8);
        a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, word_bitmap_ptr) as i32);
        a.mov64_rm_sib_scale8(Reg::Rdx, Reg::Rdx, Reg::Rax);
        a.lea32_rm(Reg::Rax, Reg::Rcx, 4);
        a.shr32_ri(Reg::Rax, 2);
        a.bt64_rr(Reg::Rdx, Reg::Rax);
        a.jcc(Cc::B, hit_lbl);

        // Check end byte `ecx + size - 1`.
        a.bind(check_end_lbl);
        a.mov32_rm(Reg::Rax, Reg::Rsp, 0);
        a.add32_rr(Reg::Rax, Reg::Rcx);
        a.add32_ri(Reg::Rax, -1);
        a.mov32_rr(Reg::Rdx, Reg::Rax);
        a.shr32_ri(Reg::Rax, 8);
        a.push_r(Reg::Rdx); // save `end_phys`
        a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, word_bitmap_ptr) as i32);
        a.mov64_rm_sib_scale8(Reg::Rdx, Reg::Rdx, Reg::Rax);
        a.pop_r(Reg::Rax); // `end_phys`
        a.shr32_ri(Reg::Rax, 2);
        a.bt64_rr(Reg::Rdx, Reg::Rax);
        a.jcc(Cc::B, hit_lbl);

        a.bind(miss_lbl);
        a.add64_ri(Reg::Rsp, 8);
        a.xor32_rr(Reg::Rax, Reg::Rax);
        a.ret();

        a.bind(hit_lbl);
        a.add64_ri(Reg::Rsp, 8);
        a.shl32_ri(Reg::Rax, 2);
        a.mov32_rr(Reg::Rcx, Reg::Rax);
        a.mov32_ri(Reg::Rax, 1);
        a.ret();
    }

    // --- permanent `mtspr DMA_L` Locked L1 Cache DMA trampoline ---
    // Input: `eax = val`, `rbp = ctx`.
    // Output: `edx == 0` -> OK (`R14` decremented by bus cost); `edx == 1` -> fallback to `slow_lbl`.
    let l1_dma_off = a.len();
    {
        let trigger_lbl = a.label();
        let slow_ret = a.label();
        a.test32_ri(Reg::Rax, 2);
        a.jcc(Cc::Ne, trigger_lbl);
        a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, spr_ptr) as i32);
        a.mov32_mr(Reg::Rdx, (spr::DMAL * 4) as i32, Reg::Rax);
        a.xor32_rr(Reg::Rdx, Reg::Rdx);
        a.ret();

        a.bind(trigger_lbl);
        a.xor32_rr(Reg::Rcx, Reg::Rcx);
        a.xor32_rr(Reg::Rdx, Reg::Rdx);
        emit_c_abi_call(&mut a, offset_of!(JitContext, l1_dma_fn) as i32, false);
        a.cmp64_ri(Reg::Rax, -1);
        a.jcc(Cc::E, slow_ret);
        a.sub64_rr(Reg::R14, Reg::Rax);
        a.xor32_rr(Reg::Rdx, Reg::Rdx);
        a.ret();

        a.bind(slow_ret);
        a.mov32_ri(Reg::Rdx, 1);
        a.ret();
    }

    let bytes = a.finish().to_vec();
    (
        bytes,
        exit_off,
        dispatch_off,
        uncompiled_off,
        mmio_read_off,
        mmio_write_off,
        l2_smc_off,
        l1_dma_off,
    )
}

/// Compilation context options derived from CPU mode registers (`MSR`, `HID2`, `FPSCR`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompileConfig {
    /// Active compilation mode tag (matches `DispatchEntry::mode` for inline indirect dispatch).
    pub mode: u32,
    /// MEM1 fast-path translation mode (`0` = off, `1` = physical, `2` = GC `0x8000`/`0xC000` BAT).
    pub fast_mem1_mode: u32,
    /// Size of MEM1 backing RAM in bytes.
    pub mem1_len: u32,
    /// `true` when 4 GiB hardware `FastmemArena` (`R13 = arena_base`) + 4 KiB `mprotect` SMC is active.
    pub use_fastmem: bool,
    /// `true` when `MSR.PR == 0` (supervisor mode).
    pub supervisor: bool,
    /// `true` when `MSR.LE == 0` (big-endian mode).
    pub big_endian: bool,
    /// `true` when `MSR.FP == 1` (allows FP loads/stores and non-arithmetic moves/sign/sel).
    pub fp_enabled: bool,
    /// `true` when `MSR.FP == 1`, `FPSCR.RN == 0`, and `MSR.FE0/FE1 == 0`.
    pub fp_arith_fast: bool,
    /// `true` when `FPSCR.NI == 1` (Non-IEEE flush-to-zero mode for single results).
    pub fp_ni: bool,
    /// `true` when `MSR.FP == 1 && HID2.PSE == 1`.
    pub ps_enabled: bool,
    /// `true` when `ps_enabled && HID2.LSQE == 1`.
    pub psq_enabled: bool,
    /// `true` when `GQR0 == 0` (standard float32 paired-single load/store, eliding GQR checks).
    pub gqr0_is_zero: bool,
    /// `true` when `XER.SO == 0` (elides `xer_so` loads on every `cmp` / `Rc=1` CR write).
    pub xer_so_zero: bool,
    /// `true` when the host `x86_64` CPU supports VEX-128 FMA3 instructions.
    pub has_fma: bool,
    /// `true` when the host `x86_64` CPU supports `MOVBE` big-endian load/store instructions.
    pub has_movbe: bool,
    /// `true` when the host `x86_64` CPU supports SSE4.1 (`roundsd`) instructions.
    pub has_sse41: bool,
}

/// Deferred out-of-line slow exit site (`EXIT_INTERP_STEP` or `EXIT_SMC`).
pub(crate) struct SlowExit {
    pub label: Label,
    pub pc: u32,
    pub prior_cycles: u32,
    pub is_smc: bool,
    pub snap: RegFlushSnapshot,
}

/// Deferred out-of-line Level-2 `word_bitmap` check for software-fastmem stores.
pub(crate) struct SmcL2Check {
    pub check_label: Label,
    pub resume_label: Label,
    pub smc_exit_label: Label,
    pub size: u32,
}

/// Captured source location of a GPR value for returning out-of-line stubs.
#[derive(Clone, Copy)]
pub(crate) enum GprSrc {
    Reg(Reg),
    Imm(u32),
    Mem(usize),
}

/// Captured source location of an FPR value for returning out-of-line stubs.
#[derive(Clone, Copy)]
pub(crate) enum FprSrc {
    Xmm(Xmm),
    Mem(usize),
}

/// Payload type written to the inline Write Gather Pipe staging buffer or
/// canonical RW MEM1 on a mixed-page SMC miss.
#[derive(Clone, Copy)]
pub(crate) enum StoreStubKind {
    Int { size: u32, byte_reversed: bool, src: GprSrc },
    Stfs { src: FprSrc },
    Stfd { src: FprSrc },
    Stfiwx { src: FprSrc },
    PsqF32 { src: FprSrc, scalar: bool },
}

/// Deferred out-of-line Write Gather Pipe (`0xCC00_8000`) inline store stub
/// (used on the software-fastmem path).
pub(crate) struct WgpStoreStub {
    pub wgp_label: Label,
    pub resume_label: Label,
    pub slow_label: Label,
    pub pc: u32,
    pub prior_cycles: u32,
    pub cost: u32,
    pub update: bool,
    pub ra: usize,
    pub kind: StoreStubKind,
    pub snap: RegFlushSnapshot,
}

/// Deferred out-of-line Ole Moller 2Sum tie-breaker stub for single-precision /
/// Paired-Singles FMA (`fmadds`/`fmsubs`/`fnmadds`/`fnmsubs`/`ps_madd*`/`ps_msub`/
/// `ps_nmadd`/`ps_nmsub`) when `val` hits an exact 29-bit halfway tie (`0x1000_0000`).
pub(crate) struct FmaTieStub {
    pub stub_label: Label,
    pub resume_label: Label,
    pub xa: Xmm,
    pub xb: Xmm,
    pub x_mul: Xmm,
    pub is_sub: bool,
    pub is_packed: bool,
    pub reload_abs_in_xmm2: bool,
}

/// Deferred out-of-line fault handler for a hardware-fastmem (or software-fastmem)
/// FP/PS load (`lfs`, `lfd`, `psq_l*` type 0): handles 16 KiB Locked L1 Data Cache
/// (`0xE000_0000..=0xE000_3FFF`) and polymorphic MEM1 accesses without permanently
/// poisoning a shared load site to the interpreter.
pub(crate) struct FpLoadFaultStub {
    pub stub_label: Label,
    pub resume_label: Label,
    pub slow_label: Label,
    pub size: u32,
    pub use_movbe: bool,
    pub check_align: bool,
    pub check_mem1: bool,
    pub base_disp: Option<(Reg, i32)>,
}

/// Deferred out-of-line quantized integer `psq_l*` stub (GQR types 4..=7), kept out
/// of hot Type 0 float32 basic blocks for L1i cache locality.
pub(crate) struct PsqIntLoadStub {
    pub stub_label: Label,
    pub done_label: Label,
    pub slow_label: Label,
    pub gqr_idx: usize,
    pub scalar: bool,
    pub update: bool,
}

/// Deferred out-of-line quantized integer `psq_st*` stub (GQR types 4..=7), kept out
/// of hot Type 0 float32 basic blocks for L1i cache locality.
pub(crate) struct PsqIntStoreStub {
    pub stub_label: Label,
    pub resume_label: Label,
    pub slow_label: Label,
    pub smc_exit_label: Label,
    pub pc: u32,
    pub prior_cycles: u32,
    pub cost: u32,
    pub ra: usize,
    pub gqr_idx: usize,
    pub scalar: bool,
    pub update: bool,
    pub xmm_fs: Xmm,
    pub snap: RegFlushSnapshot,
}

/// Deferred out-of-line `mtmsr` mode/IRQ-change exit stub (commits `eax` into `ctx.msr`
/// and exits cleanly with `exit_reason::LIMIT` at `pc + 4` with 0 `interp_steps`).
pub(crate) struct MtmsrExit {
    pub label: Label,
    pub pc: u32,
    pub prior_cycles: u32,
    pub cost: u32,
    pub snap: RegFlushSnapshot,
}

/// Deferred out-of-line Write Gather Pipe flush triggered by `sync` / `eieio`
/// when `ctx.wgp_len != 0`.
pub(crate) struct WgpSyncFlush {
    pub label: Label,
    pub pc: u32,
    pub prior_cycles: u32,
    pub cost: u32,
    pub snap: RegFlushSnapshot,
}

/// Deferred out-of-line fault handler for a hardware-fastmem integer load (`[r13 + ...]`):
/// dispatches MMIO reads directly via `ctx.mmio_read_tramp` without exiting `run_slice_native`,
/// handles polymorphic backpatched MEM1 accesses via `ctx.mem1_ptr`, or falls back to `slow_label`.
pub(crate) struct FastmemLoadStub {
    pub stub_label: Label,
    pub resume_label: Label,
    pub slow_label: Label,
    pub pc: u32,
    pub prior_cycles: u32,
    pub cost: u32,
    pub size: u32,
    pub signed_half: bool,
    pub rd: usize,
    pub r_rd: Reg,
    pub update: bool,
    pub ra: usize,
    pub base_disp: Option<(Reg, i32)>,
    pub snap: RegFlushSnapshot,
}

/// Pre-converted payload register already populated before a faulting fastmem store.
#[derive(Clone, Copy)]
pub(crate) enum PreconvertedPayload {
    /// Re-read payload from `StoreStubKind` inside the stub.
    None,
    /// `Stfs`/`Stfd`/`Stfiwx` payload already converted in `Reg::Rdx`.
    Rdx { size: u32, use_movbe: bool },
    /// `PsqF32` payload already converted in `Reg::Rcx`.
    Rcx { size: u32, use_movbe: bool },
}

/// Deferred out-of-line fault handler for a hardware-fastmem store (`[r13 + ...]`)
/// dispatches WGP inline staging, mixed-page L2 SMC canonical RW store, true SMC exit,
/// or MMIO/Locked-L1 trampoline.
pub(crate) struct FastmemStoreStub {
    pub stub_label: Label,
    pub resume_label: Label,
    pub slow_label: Label,
    pub smc_exit_label: Label,
    pub pc: u32,
    pub prior_cycles: u32,
    pub cost: u32,
    pub update: bool,
    pub ra: usize,
    pub can_be_mmio_or_wgp: bool,
    pub base_disp: Option<(Reg, i32)>,
    pub preconverted: PreconvertedPayload,
    pub kind: StoreStubKind,
    pub snap: RegFlushSnapshot,
}

/// Unresolved fastmem fault site collected during block emission.
pub(crate) struct PendingFastmemSite {
    pub fault_offset: usize,
    pub stub_label: Label,
    pub is_store: bool,
}

/// Emits `convert_to_single_ftz(rax)` -> big-endian `u32` in `eax` (clobbers `rdx`).
pub(crate) fn emit_ftz_conv_be(a: &mut Asm) {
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
/// `bc` back to `start_pc`) is statically proven side-effect-free and idempotent.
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
    let slice = &insts[..insts.len().min(MAX_BLOCK_INSNS)];
    let analysis = BlockAnalysis::analyze(slice);
    let mut a = Asm::new();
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
        rn_mode_dirty: false,
        entry_label,
        slow_exits: Vec::new(),
        smc_l2_checks: Vec::new(),
        wgp_stubs: Vec::new(),
        wgp_sync_flushes: Vec::new(),
        mtmsr_exits: Vec::new(),
        fma_tie_stubs: Vec::new(),
        psq_int_load_stubs: Vec::new(),
        psq_int_store_stubs: Vec::new(),
        fp_load_fault_stubs: Vec::new(),
        fastmem_load_stubs: Vec::new(),
        fastmem_store_stubs: Vec::new(),
        pending_fastmem_sites: Vec::new(),
        uncompiled_exits: Vec::new(),
        branch_patches: Vec::new(),
        limit_exits: Vec::new(),
        indirect_limit_lbl: None,
        indirect_uncomp_lbl: None,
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

        // Special-case unconditional `b .` (`0x4800_0000`, self-branch without LK)
        // as an O(1) idle wait-loop fast-forward straight to `limit`!
        if idx == 0
            && decode::opcd(inst) == 18
            && !decode::lk(inst)
            && !decode::aa(inst)
            && decode::branch_li(inst) == 0
        {
            c.a.inc32_m(Reg::Rbp, offset_of!(JitContext, wait_skips) as i32);
            c.a.sub64_ri(Reg::R14, 1);
            let done_lbl = c.a.label();
            c.a.jcc(Cc::Le, done_lbl);
            c.a.xor32_rr(Reg::R14, Reg::R14);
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

        // Check for Dolphin-style compare + adjacent conditional branch fusion!
        if idx + 1 < slice.len() {
            let next_inst = slice[idx + 1];
            let next_cost = decode::instruction_cycles(next_inst);
            if let Some(fused_cycles) = c.try_lower_fused_cmp_branch(
                idx, pc, inst, next_inst, slice, cycles, cost, next_cost,
            ) {
                insn_count += 2;
                cycles += fused_cycles;
                terminated = true;
                break;
            }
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
        c.flush_all_regs(Reg::Rdx);
        if hit_fallback {
            c.a.sub64_ri(Reg::R14, cycles as i32);
            c.a.mov32_mi(Reg::Rbp, offset_of!(JitContext, pc) as i32, pc);
            c.a.mov32_mi(
                Reg::Rbp,
                offset_of!(JitContext, exit_reason) as i32,
                exit_reason::INTERP_STEP,
            );
            c.a.jmp_m(Reg::Rbp, offset_of!(JitContext, exit_trampoline) as i32);
        } else {
            c.emit_direct_exit(pc, cycles);
        }
    }

    c.emit_out_of_line_stubs();
    let code = c.a.finish().to_vec();
    let mut fastmem_sites = Vec::with_capacity(c.pending_fastmem_sites.len());
    for site in &c.pending_fastmem_sites {
        fastmem_sites.push(FastmemSite {
            fault_offset: site.fault_offset,
            stub_offset: c.a.label_offset(site.stub_label),
            is_store: site.is_store,
        });
    }

    Some(CompiledX64Block {
        code,
        insn_count,
        cycles,
        branch_patches: c.branch_patches,
        fastmem_sites,
        is_self_spin: c.is_self_spin,
    })
}

pub(crate) enum LowerOutcome {
    Continue,
    Terminated,
    Fallback,
}

pub(crate) struct BlockCompiler {
    pub(crate) a: Asm,
    pub(crate) start_pc: u32,
    pub(crate) cfg: CompileConfig,
    pub(crate) analysis: BlockAnalysis,
    pub(crate) gpr: GprCache,
    pub(crate) fpr: FprCache,
    pub(crate) cur_idx: usize,
    pub(crate) deferred_fprf: Option<(u8, bool)>,
    /// `true` when an earlier inline `mtfsfi`/`mtfsf` in this block changed `FPSCR.RN`
    /// across the `fp_arith_fast` boundary (`RN == 0` vs `RN != 0`), disabling fast-RN0
    /// FP arithmetic lowering and direct block chaining until restored.
    pub(crate) rn_mode_dirty: bool,
    pub(crate) entry_label: Label,
    pub(crate) slow_exits: Vec<SlowExit>,
    pub(crate) smc_l2_checks: Vec<SmcL2Check>,
    pub(crate) wgp_stubs: Vec<WgpStoreStub>,
    pub(crate) wgp_sync_flushes: Vec<WgpSyncFlush>,
    pub(crate) mtmsr_exits: Vec<MtmsrExit>,
    pub(crate) fma_tie_stubs: Vec<FmaTieStub>,
    pub(crate) psq_int_load_stubs: Vec<PsqIntLoadStub>,
    pub(crate) psq_int_store_stubs: Vec<PsqIntStoreStub>,
    pub(crate) fp_load_fault_stubs: Vec<FpLoadFaultStub>,
    pub(crate) fastmem_load_stubs: Vec<FastmemLoadStub>,
    pub(crate) fastmem_store_stubs: Vec<FastmemStoreStub>,
    pub(crate) pending_fastmem_sites: Vec<PendingFastmemSite>,
    uncompiled_exits: Vec<UncompiledExit>,
    limit_exits: Vec<(Label, u32)>,
    indirect_limit_lbl: Option<Label>,
    indirect_uncomp_lbl: Option<Label>,
    branch_patches: Vec<JmpPatch>,
    is_self_spin: bool,
}

impl BlockCompiler {
    #[inline]
    pub(crate) const fn fp_arith_fast_now(&self) -> bool {
        self.cfg.fp_arith_fast && !self.rn_mode_dirty
    }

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

    /// Captures a cold-exit snapshot of all currently dirty cached GPRs, dirty
    /// constant immediates, dirty cached FPRs, and any deferred FPRF update.
    pub(crate) fn capture_snapshot(&self) -> RegFlushSnapshot {
        let mut snap = RegFlushSnapshot { deferred_fprf: self.deferred_fprf, ..Default::default() };
        self.gpr.capture_dirty(&mut snap);
        self.fpr.capture_dirty(&mut snap);
        snap
    }

    /// Captures the current location of guest GPR `r` for a returning out-of-line stub.
    pub(crate) fn capture_gpr_src(&self, r: usize) -> GprSrc {
        if let Some(reg) = self.gpr.get_reg(r) {
            GprSrc::Reg(reg)
        } else if let Some(val) = self.gpr.get_imm(r) {
            GprSrc::Imm(val)
        } else {
            GprSrc::Mem(r)
        }
    }

    /// Captures the current location of guest FPR `f` for a returning out-of-line stub.
    pub(crate) fn capture_fpr_src(&self, f: usize) -> FprSrc {
        if let Some(xmm) = self.fpr.get_xmm(f) { FprSrc::Xmm(xmm) } else { FprSrc::Mem(f) }
    }

    /// Flushes all dirty GPRs and FPRs to memory (preserves EFLAGS!).
    pub(crate) fn flush_all_regs(&mut self, fpr_ptr_scratch: Reg) {
        self.gpr.flush_all(&mut self.a);
        self.fpr.flush_all(&mut self.a, fpr_ptr_scratch);
    }

    /// Materializes any deferred `FPSCR.FPRF` update immediately (clobbers `Rax`/`Rcx`/`Rdx`).
    pub(crate) fn flush_deferred_fprf(&mut self) {
        let Some((f, is_ps1)) = self.deferred_fprf.take() else {
            return;
        };
        if let Some(xmm) = self.fpr.get_xmm(usize::from(f)) {
            if is_ps1 {
                self.a.movhlps(Xmm::Xmm0, xmm);
                self.a.movq_rx(Reg::Rax, Xmm::Xmm0);
            } else {
                self.a.movq_rx(Reg::Rax, xmm);
            }
        } else {
            let off = i32::from(f) * 16 + if is_ps1 { 8 } else { 0 };
            self.a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, fpr_ptr) as i32);
            self.a.mov64_rm(Reg::Rax, Reg::Rdx, off);
        }
        emit_update_fprf_normal_or_zero_asm(&mut self.a);
    }

    /// Ensures any deferred `FPRF` sourced from `fpr_idx` is materialized before
    /// an instruction that does NOT overwrite `FPRF` overwrites `fpr_idx`.
    pub(crate) fn before_non_fprf_write(&mut self, fpr_idx: usize) {
        if self.deferred_fprf.is_some_and(|(f, _)| usize::from(f) == fpr_idx) {
            self.flush_deferred_fprf();
        }
    }

    /// Updates `CR0` from signed comparison of `val_reg` against `0`, copying `XER.SO`.
    /// Preserves `x86_64` EFLAGS after `test32_rr` (clobbers `rcx`, `rdx`).
    pub(crate) fn emit_update_cr0(&mut self, val_reg: Reg) {
        if self.is_cr_dead(0) {
            return;
        }
        self.a.test32_rr(val_reg, val_reg);
        self.emit_write_cr0_from_test_flags();
    }

    /// Writes `cr_fields[0]` from EFLAGS set by `test val, val` (`OF=0`, `SF`, `ZF`),
    /// copying `ctx.xer_so` (elided when `cfg.xer_so_zero`). Preserves EFLAGS! Clobbers `rcx`, `rdx`.
    fn emit_write_cr0_from_test_flags(&mut self) {
        self.a.mov32_ri(Reg::Rdx, cr_bits::GT);
        self.a.mov32_ri(Reg::Rcx, cr_bits::LT);
        self.a.cmov32(Cc::S, Reg::Rdx, Reg::Rcx);
        self.a.mov32_ri(Reg::Rcx, cr_bits::EQ);
        self.a.cmov32(Cc::E, Reg::Rdx, Reg::Rcx);
        if !self.cfg.xer_so_zero {
            self.a.movzx8_rm(Reg::Rcx, Reg::Rbp, offset_of!(JitContext, xer_so) as i32);
            self.a.lea32_sib(Reg::Rdx, Reg::Rdx, Reg::Rcx, 0);
        }
        self.a.mov8_mr(Reg::Rbp, offset_of!(JitContext, cr_fields) as i32, Reg::Rdx);
    }

    /// Writes `cr_fields[0]` from constant `val` compared against 0 (clobbers `rdx` only if `!xer_so_zero`).
    fn emit_update_cr0_const(&mut self, val: u32) {
        if self.is_cr_dead(0) {
            return;
        }
        let bits = match (val as i32).cmp(&0) {
            core::cmp::Ordering::Less => cr_bits::LT,
            core::cmp::Ordering::Greater => cr_bits::GT,
            core::cmp::Ordering::Equal => cr_bits::EQ,
        };
        if self.cfg.xer_so_zero {
            self.a.mov8_mi(Reg::Rbp, offset_of!(JitContext, cr_fields) as i32, bits as u8);
        } else {
            self.a.movzx8_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, xer_so) as i32);
            self.a.lea32_rm(Reg::Rdx, Reg::Rdx, bits as i32);
            self.a.mov8_mr(Reg::Rbp, offset_of!(JitContext, cr_fields) as i32, Reg::Rdx);
        }
    }

    /// Writes `XER.CA` (bit 29) from host Carry Flag (`CF`). Clobbers `rcx`, `rdx`.
    fn emit_set_xer_ca_from_cf(&mut self) {
        self.a.setcc(Cc::B, Reg::Rcx);
        self.a.and32_ri(Reg::Rcx, 1);
        self.a.shl32_ri(Reg::Rcx, 29);
        self.a.mov32_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, xer) as i32);
        self.a.and32_ri(Reg::Rdx, !xer_bits::CA);
        self.a.or32_rr(Reg::Rdx, Reg::Rcx);
        self.a.mov32_mr(Reg::Rbp, offset_of!(JitContext, xer) as i32, Reg::Rdx);
    }

    /// Writes `cr_fields[crfd]` from EFLAGS set by `cmp a, b`, copying `ctx.xer_so`
    /// (elided when `cfg.xer_so_zero`). Preserves EFLAGS! Clobbers `rcx`, `rdx`.
    fn emit_set_cr_field_from_cmp(&mut self, crfd: u32, signed: bool) {
        self.a.mov32_ri(Reg::Rdx, cr_bits::EQ);
        self.a.mov32_ri(Reg::Rcx, cr_bits::LT);
        self.a.cmov32(if signed { Cc::L } else { Cc::B }, Reg::Rdx, Reg::Rcx);
        self.a.mov32_ri(Reg::Rcx, cr_bits::GT);
        self.a.cmov32(if signed { Cc::G } else { Cc::A }, Reg::Rdx, Reg::Rcx);
        if !self.cfg.xer_so_zero {
            self.a.movzx8_rm(Reg::Rcx, Reg::Rbp, offset_of!(JitContext, xer_so) as i32);
            self.a.lea32_sib(Reg::Rdx, Reg::Rdx, Reg::Rcx, 0);
        }
        self.a.mov8_mr(
            Reg::Rbp,
            offset_of!(JitContext, cr_fields) as i32 + (crfd as i32),
            Reg::Rdx,
        );
    }

    /// Registers a deferred `EXIT_INTERP_STEP` stub returning to Rust at `pc` after
    /// flushing all currently dirty registers and committing `prior_cycles`.
    pub(crate) fn make_slow_exit(&mut self, pc: u32, prior_cycles: u32) -> Label {
        let label = self.a.label();
        let snap = self.capture_snapshot();
        self.slow_exits.push(SlowExit { label, pc, prior_cycles, is_smc: false, snap });
        label
    }

    /// Registers a deferred `EXIT_SMC` stub (expects physical address in `ecx`).
    pub(crate) fn make_smc_exit(&mut self, pc: u32, prior_cycles: u32) -> Label {
        let label = self.a.label();
        let snap = self.capture_snapshot();
        self.slow_exits.push(SlowExit { label, pc, prior_cycles, is_smc: true, snap });
        label
    }

    /// Emits an inline direct-mapped dispatch table lookup for `bclr` / `bcctr`
    /// expecting 4-byte-aligned target PC in `eax`. When `allow_rsb_ret` is `true`
    /// (`bclr` with `LK=0`), checks the Dolphin-style host RSB stack frame first
    /// (`cmp [rsp + 8], (mode << 32) | pc; je -> ret 8`) before falling through to
    /// the single-compare 64-bit direct-mapped dispatch table.
    fn emit_indirect_dispatch_exit(&mut self, block_cycles: u32, allow_rsb_ret: bool) {
        let limit_lbl = *self.indirect_limit_lbl.get_or_insert_with(|| self.a.label());
        let uncomp_lbl = *self.indirect_uncomp_lbl.get_or_insert_with(|| self.a.label());

        self.a.sub64_ri(Reg::R14, block_cycles as i32);
        self.a.jcc(Cc::Le, limit_lbl);

        if self.rn_mode_dirty {
            self.a.jmp(uncomp_lbl);
            return;
        }

        // Pack 64-bit `(mode << 32) | pc` tag once into `rcx`.
        self.a.mov64_ri(Reg::Rcx, u64::from(self.cfg.mode) << 32);
        self.a.or64_rr(Reg::Rcx, Reg::Rax);

        if allow_rsb_ret {
            let miss_lbl = self.a.label();
            self.a.cmp64_mr(Reg::Rsp, 8, Reg::Rcx);
            self.a.jcc(Cc::Ne, miss_lbl);
            self.a.ret_imm16(8);
            self.a.bind(miss_lbl);
        }

        self.a.mov32_rr(Reg::Rdx, Reg::Rax);
        self.a.shr32_ri(Reg::Rdx, 2);
        self.a.and32_ri(Reg::Rdx, DISPATCH_MASK);
        self.a.shl64_ri(Reg::Rdx, 4);
        self.a.mov64_rm(Reg::R8, Reg::Rbp, offset_of!(JitContext, dispatch_ptr) as i32);
        self.a.add64_rr(Reg::Rdx, Reg::R8);

        // Single 64-bit tag compare against `(mode << 32) | pc` (`DispatchEntry` offsets 0..8).
        self.a.cmp64_mr(Reg::Rdx, 0, Reg::Rcx);
        self.a.jcc(Cc::Ne, uncomp_lbl);
        self.a.jmp_m(Reg::Rdx, offset_of!(DispatchEntry, code) as i32);
    }

    /// Emits a Dolphin-style `bl` hardware RSB exit: pushes `(mode << 32) | fallthrough`,
    /// emits a patchable `call rel32` to `target_pc`, and follows it with a patchable
    /// `jmp rel32` to `fallthrough` for `blr`'s `ret 8` to land on.
    fn emit_call_exit(&mut self, target_pc: u32, fallthrough: u32, block_cycles: u32) {
        self.a.sub64_ri(Reg::R14, block_cycles as i32);
        let limit_lbl = self.a.label();
        self.limit_exits.push((limit_lbl, target_pc));
        self.a.jcc(Cc::Le, limit_lbl);

        if self.rn_mode_dirty {
            let uncomp_target = self.a.label();
            self.uncompiled_exits.push(UncompiledExit { label: uncomp_target, target_pc });
            self.a.jmp(uncomp_target);
            return;
        }

        let plain_jmp_lbl = self.a.label();
        self.a.cmp64_rm(Reg::Rsp, Reg::Rbp, offset_of!(JitContext, min_rsp) as i32);
        self.a.jcc(Cc::Be, plain_jmp_lbl);

        let ret_tag = (u64::from(self.cfg.mode) << 32) | u64::from(fallthrough);
        self.a.mov64_ri(Reg::Rcx, ret_tag);
        self.a.push_r(Reg::Rcx);

        let uncomp_target = self.a.label();
        self.uncompiled_exits.push(UncompiledExit { label: uncomp_target, target_pc });
        let call_off = self.a.call_patchable(uncomp_target);
        self.branch_patches.push(JmpPatch { offset: call_off, target_pc, is_call: true });

        let uncomp_ret = self.a.label();
        self.uncompiled_exits.push(UncompiledExit { label: uncomp_ret, target_pc: fallthrough });
        let ret_jmp_off = self.a.jmp_patchable(uncomp_ret);
        self.branch_patches.push(JmpPatch {
            offset: ret_jmp_off,
            target_pc: fallthrough,
            is_call: false,
        });

        self.a.bind(plain_jmp_lbl);
        let plain_off = self.a.jmp_patchable(uncomp_target);
        self.branch_patches.push(JmpPatch { offset: plain_off, target_pc, is_call: false });
    }

    /// Emits a branch-end downcount check + either self-loop back-edge or patchable direct `jmp rel32`.
    fn emit_direct_exit(&mut self, target_pc: u32, block_cycles: u32) {
        self.a.sub64_ri(Reg::R14, block_cycles as i32);
        let limit_lbl = self.a.label();
        self.limit_exits.push((limit_lbl, target_pc));
        self.a.jcc(Cc::Le, limit_lbl);

        if self.rn_mode_dirty {
            let uncomp_lbl = self.a.label();
            self.uncompiled_exits.push(UncompiledExit { label: uncomp_lbl, target_pc });
            self.a.jmp(uncomp_lbl);
            return;
        }

        if target_pc == self.start_pc {
            self.a.jmp(self.entry_label);
        } else {
            let uncomp_lbl = self.a.label();
            self.uncompiled_exits.push(UncompiledExit { label: uncomp_lbl, target_pc });
            let patch_off = self.a.jmp_patchable(uncomp_lbl);
            self.branch_patches.push(JmpPatch { offset: patch_off, target_pc, is_call: false });
        }
    }

    /// Emits an O(1) cycle-exact fast-forward exit for a proven idempotent polling loop.
    fn emit_poll_fast_forward_exit(&mut self, target_pc: u32, block_cycles: u32) {
        self.is_self_spin = true;
        self.a.inc32_m(Reg::Rbp, offset_of!(JitContext, wait_skips) as i32);
        self.a.sub64_ri(Reg::R14, block_cycles as i32);
        let limit_lbl = self.a.label();
        self.limit_exits.push((limit_lbl, target_pc));
        self.a.jcc(Cc::Le, limit_lbl);

        self.a.mov64_rr(Reg::Rax, Reg::R14);
        if block_cycles > 1 {
            self.a.add64_ri(Reg::Rax, (block_cycles - 1) as i32);
            self.a.xor32_rr(Reg::Rdx, Reg::Rdx);
            self.a.mov32_ri(Reg::Rcx, block_cycles);
            self.a.div64_rdx_rax(Reg::Rcx);
            self.a.imul64_rri(Reg::Rax, Reg::Rax, block_cycles as i32);
        }
        self.a.sub64_rr(Reg::R14, Reg::Rax);
        self.a.jmp(limit_lbl);
    }

    /// Attempts Dolphin-style fusion of `cmp`/`cmpl`/`cmpi`/`cmpli` (or `andi.`/`andis.`)
    /// with an immediately following conditional branch (`bc` / `bclr` / `bcctr`).
    ///
    /// Returns `Some(cost + next_cost)` if both instructions were fused and terminated
    /// the block, or `None` to fall back to standard single-instruction lowering.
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
        let cond_bit = bi & 3; // 0 = LT, 1 = GT, 2 = EQ (guaranteed != 3 by can_fuse_cr_branch)

        // Materialize any deferred FPRF BEFORE emitting the `cmp` so EFLAGS stay intact!
        self.flush_deferred_fprf();

        // Check compile-time constant folding for `cmp*` first!
        let next_use = *self.gpr_next_use();
        let mut const_cmp_order: Option<core::cmp::Ordering> = None;
        match cmp_kind {
            0 => {
                // cmpli
                let ra = decode::ra(inst);
                let imm = decode::uimm16(inst);
                if let Some(a_val) = self.gpr.get_imm(ra) {
                    const_cmp_order = Some(a_val.cmp(&imm));
                } else {
                    let r_a = self.gpr.lock_read(&mut self.a, ra, &next_use);
                    self.a.cmp32_ri(r_a, imm as i32);
                    self.gpr.unlock_all();
                }
            }
            1 => {
                // cmpi
                let ra = decode::ra(inst);
                let imm = decode::simm16(inst);
                if let Some(a_val) = self.gpr.get_imm(ra) {
                    const_cmp_order = Some((a_val as i32).cmp(&imm));
                } else {
                    let r_a = self.gpr.lock_read(&mut self.a, ra, &next_use);
                    self.a.cmp32_ri(r_a, imm);
                    self.gpr.unlock_all();
                }
            }
            2 | 3 => {
                // cmp / cmpl
                let ra = decode::ra(inst);
                let rb = decode::rb(inst);
                match (self.gpr.get_imm(ra), self.gpr.get_imm(rb)) {
                    (Some(av), Some(bv)) => {
                        const_cmp_order =
                            Some(if signed { (av as i32).cmp(&(bv as i32)) } else { av.cmp(&bv) });
                    }
                    (None, Some(bv)) => {
                        let r_a = self.gpr.lock_read(&mut self.a, ra, &next_use);
                        self.a.cmp32_ri(r_a, bv as i32);
                        self.gpr.unlock_all();
                    }
                    _ => {
                        let r_a = self.gpr.lock_read(&mut self.a, ra, &next_use);
                        let r_b = self.gpr.lock_read(&mut self.a, rb, &next_use);
                        self.a.cmp32_rr(r_a, r_b);
                        self.gpr.unlock_all();
                    }
                }
            }
            4 | 5 => {
                // andi. / andis.
                let imm =
                    if cmp_kind == 5 { decode::uimm16(inst) << 16 } else { decode::uimm16(inst) };
                let rs = decode::rs(inst);
                let ra = decode::ra(inst);
                if let Some(sv) = self.gpr.get_imm(rs) {
                    let res = sv & imm;
                    self.gpr.set_imm(ra, res);
                    const_cmp_order = Some((res as i32).cmp(&0));
                } else {
                    let r_s = self.gpr.lock_read(&mut self.a, rs, &next_use);
                    let r_a = self.gpr.lock_write(&mut self.a, ra, &next_use);
                    if r_a != r_s {
                        self.a.mov32_rr(r_a, r_s);
                    }
                    self.a.and32_ri(r_a, imm);
                    self.gpr.unlock_all();
                }
            }
            6..=8 => {
                // or. (incl. mr.), and., xor.
                let rs = decode::rs(inst);
                let rb = decode::rb(inst);
                let ra = decode::ra(inst);
                if rs == rb {
                    if cmp_kind == 8 {
                        self.gpr.set_imm(ra, 0);
                        const_cmp_order = Some(core::cmp::Ordering::Equal);
                    } else if let Some(sv) = self.gpr.get_imm(rs) {
                        self.gpr.set_imm(ra, sv);
                        const_cmp_order = Some((sv as i32).cmp(&0));
                    } else {
                        let r_s = self.gpr.lock_read(&mut self.a, rs, &next_use);
                        let r_a = self.gpr.lock_write(&mut self.a, ra, &next_use);
                        if r_a != r_s {
                            self.a.mov32_rr(r_a, r_s);
                        }
                        self.a.test32_rr(r_a, r_a);
                        self.gpr.unlock_all();
                    }
                } else if let (Some(sv), Some(bv)) = (self.gpr.get_imm(rs), self.gpr.get_imm(rb)) {
                    let res = match cmp_kind {
                        6 => sv | bv,
                        7 => sv & bv,
                        _ => sv ^ bv,
                    };
                    self.gpr.set_imm(ra, res);
                    const_cmp_order = Some((res as i32).cmp(&0));
                } else {
                    let r_s = self.gpr.lock_read(&mut self.a, rs, &next_use);
                    let r_b = self.gpr.lock_read(&mut self.a, rb, &next_use);
                    let r_a = self.gpr.lock_write(&mut self.a, ra, &next_use);
                    let other = if r_a == r_s {
                        r_b
                    } else if r_a == r_b {
                        r_s
                    } else {
                        self.a.mov32_rr(r_a, r_s);
                        r_b
                    };
                    match cmp_kind {
                        6 => self.a.or32_rr(r_a, other),
                        7 => self.a.and32_rr(r_a, other),
                        _ => self.a.xor32_rr(r_a, other),
                    }
                    self.gpr.unlock_all();
                }
            }
            9 => {
                // rlwinm.
                let mask = decode::make_rotation_mask(decode::mb(inst), decode::me(inst));
                let sh = decode::sh(inst);
                let rs = decode::rs(inst);
                let ra = decode::ra(inst);
                if let Some(sv) = self.gpr.get_imm(rs) {
                    let res = sv.rotate_left(sh) & mask;
                    self.gpr.set_imm(ra, res);
                    const_cmp_order = Some((res as i32).cmp(&0));
                } else {
                    let r_s = self.gpr.lock_read(&mut self.a, rs, &next_use);
                    let r_a = self.gpr.lock_write(&mut self.a, ra, &next_use);
                    if r_a != r_s {
                        self.a.mov32_rr(r_a, r_s);
                    }
                    self.a.rol32_ri(r_a, sh as u8);
                    if mask != 0xFFFF_FFFF {
                        self.a.and32_ri(r_a, mask);
                    } else {
                        self.a.test32_rr(r_a, r_a);
                    }
                    self.gpr.unlock_all();
                }
            }
            10 => {
                // add.
                let ra = decode::ra(inst);
                let rb = decode::rb(inst);
                let rd = decode::rd(inst);
                if let (Some(av), Some(bv)) = (self.gpr.get_imm(ra), self.gpr.get_imm(rb)) {
                    let res = av.wrapping_add(bv);
                    self.gpr.set_imm(rd, res);
                    const_cmp_order = Some((res as i32).cmp(&0));
                } else {
                    let r_a = self.gpr.lock_read(&mut self.a, ra, &next_use);
                    let r_b = self.gpr.lock_read(&mut self.a, rb, &next_use);
                    let r_d = self.gpr.lock_write(&mut self.a, rd, &next_use);
                    if r_d == r_a {
                        self.a.add32_rr(r_d, r_b);
                    } else if r_d == r_b {
                        self.a.add32_rr(r_d, r_a);
                    } else {
                        self.a.lea32_sib(r_d, r_a, r_b, 0);
                    }
                    // Clear OF=0 and set SF/ZF for signed compare against 0.
                    self.a.test32_rr(r_d, r_d);
                    self.gpr.unlock_all();
                }
            }
            11 => {
                // subf. (rD = rB - rA)
                let ra = decode::ra(inst);
                let rb = decode::rb(inst);
                let rd = decode::rd(inst);
                if ra == rb {
                    self.gpr.set_imm(rd, 0);
                    const_cmp_order = Some(core::cmp::Ordering::Equal);
                } else if let (Some(av), Some(bv)) = (self.gpr.get_imm(ra), self.gpr.get_imm(rb)) {
                    let res = bv.wrapping_sub(av);
                    self.gpr.set_imm(rd, res);
                    const_cmp_order = Some((res as i32).cmp(&0));
                } else {
                    let r_a = self.gpr.lock_read(&mut self.a, ra, &next_use);
                    let r_b = self.gpr.lock_read(&mut self.a, rb, &next_use);
                    let r_d = if rd == ra {
                        self.a.mov32_rr(Reg::Rax, r_b);
                        self.a.sub32_rr(Reg::Rax, r_a);
                        let r_d = self.gpr.lock_write(&mut self.a, rd, &next_use);
                        self.a.mov32_rr(r_d, Reg::Rax);
                        r_d
                    } else {
                        let r_d = self.gpr.lock_write(&mut self.a, rd, &next_use);
                        if r_d != r_b {
                            self.a.mov32_rr(r_d, r_b);
                        }
                        self.a.sub32_rr(r_d, r_a);
                        r_d
                    };
                    // Clear OF=0 and set SF/ZF for signed compare against 0.
                    self.a.test32_rr(r_d, r_d);
                    self.gpr.unlock_all();
                }
            }
            _ => unreachable!(),
        }

        // Write `cr_fields[crf]` AND flush all cached registers WITHOUT clobbering EFLAGS!
        if let Some(ord) = const_cmp_order {
            let bits = match ord {
                core::cmp::Ordering::Less => cr_bits::LT,
                core::cmp::Ordering::Greater => cr_bits::GT,
                core::cmp::Ordering::Equal => cr_bits::EQ,
            };
            self.a.movzx8_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, xer_so) as i32);
            self.a.lea32_rm(Reg::Rdx, Reg::Rdx, bits as i32);
            self.a.mov8_mr(
                Reg::Rbp,
                offset_of!(JitContext, cr_fields) as i32 + (crf as i32),
                Reg::Rdx,
            );
            self.flush_all_regs(Reg::Rdx);

            let bit_set = match cond_bit {
                0 => ord == core::cmp::Ordering::Less,
                1 => ord == core::cmp::Ordering::Greater,
                _ => ord == core::cmp::Ordering::Equal,
            };
            let taken = bit_set == branch_if_true;
            self.emit_branch_outcome_static(
                next_pc,
                next_inst,
                total_cycles,
                taken,
                slice,
                idx + 1,
            );
            return Some(cost + next_cost);
        }

        // Dynamic compare/test: update CR field + flush regs while EFLAGS remain live!
        if cmp_kind >= 4 {
            // `and32_ri` already sets SF/ZF and clears OF!
            self.emit_write_cr0_from_test_flags();
        } else {
            self.emit_set_cr_field_from_cmp(crf, signed);
        }
        self.flush_all_regs(Reg::Rdx);

        let not_taken_cc = match (cond_bit, signed, branch_if_true) {
            (0, true, true) => Cc::Ge,
            (0, true, false) => Cc::L,
            (0, false, true) => Cc::Ae,
            (0, false, false) => Cc::B,
            (1, true, true) => Cc::Le,
            (1, true, false) => Cc::G,
            (1, false, true) => Cc::Be,
            (1, false, false) => Cc::A,
            (2, _, true) => Cc::Ne,
            (2, _, false) => Cc::E,
            _ => unreachable!(),
        };

        let not_taken = self.a.label();
        let fallthrough = next_pc.wrapping_add(4);
        let next_op = decode::opcd(next_inst);

        if next_op == 16 {
            let disp = decode::branch_bd(next_inst);
            let target = if decode::aa(next_inst) { disp } else { next_pc.wrapping_add(disp) };
            let poll_ff = self.cfg.fast_mem1_mode != 0
                && !decode::lk(next_inst)
                && target == self.start_pc
                && is_idempotent_poll_loop(&slice[..=idx]);

            // Write LR unconditionally if LK=1 (does not touch EFLAGS!).
            if decode::lk(next_inst) {
                self.a.mov32_mi(Reg::Rbp, offset_of!(JitContext, lr) as i32, fallthrough);
            }
            self.a.jcc(not_taken_cc, not_taken);
            if poll_ff {
                self.emit_poll_fast_forward_exit(target, total_cycles);
            } else {
                self.emit_direct_exit(target, total_cycles);
            }
            self.a.bind(not_taken);
            self.emit_direct_exit(fallthrough, total_cycles);
        } else {
            // bclr (16) or bcctr (528)
            let is_ctr = decode::subop10(next_inst) == 528;
            let target_off = if is_ctr {
                offset_of!(JitContext, ctr) as i32
            } else {
                offset_of!(JitContext, lr) as i32
            };
            self.a.mov32_rm(Reg::Rax, Reg::Rbp, target_off);
            if decode::lk(next_inst) {
                self.a.mov32_mi(Reg::Rbp, offset_of!(JitContext, lr) as i32, fallthrough);
            }
            self.a.jcc(not_taken_cc, not_taken);
            self.a.and32_ri(Reg::Rax, !3);
            self.emit_indirect_dispatch_exit(total_cycles, !is_ctr && !decode::lk(next_inst));
            self.a.bind(not_taken);
            self.emit_direct_exit(fallthrough, total_cycles);
        }

        Some(cost + next_cost)
    }

    /// Emits a statically resolved taken or not-taken branch exit (after constant-folded cmp).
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
        let op = decode::opcd(branch_inst);
        if op == 16 {
            if decode::lk(branch_inst) {
                self.a.mov32_mi(Reg::Rbp, offset_of!(JitContext, lr) as i32, fallthrough);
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
            let target_off = if is_ctr {
                offset_of!(JitContext, ctr) as i32
            } else {
                offset_of!(JitContext, lr) as i32
            };
            if taken {
                self.a.mov32_rm(Reg::Rax, Reg::Rbp, target_off);
                if decode::lk(branch_inst) {
                    self.a.mov32_mi(Reg::Rbp, offset_of!(JitContext, lr) as i32, fallthrough);
                }
                self.a.and32_ri(Reg::Rax, !3);
                self.emit_indirect_dispatch_exit(total_cycles, !is_ctr && !decode::lk(branch_inst));
            } else {
                if decode::lk(branch_inst) {
                    self.a.mov32_mi(Reg::Rbp, offset_of!(JitContext, lr) as i32, fallthrough);
                }
                self.emit_direct_exit(fallthrough, total_cycles);
            }
        }
    }

    /// Emits the two-level software SMC guard for a store of `size` bytes at physical
    /// MEM1 offset `ecx` (uses only `eax`/`edx`; preserves `ecx` and all cached regs).
    pub(crate) fn emit_smc_guard(&mut self, pc: u32, prior_cycles: u32, size: u32) {
        let smc_exit_label = self.make_smc_exit(pc, prior_cycles);
        let check_label = self.a.label();
        let resume_label = self.a.label();

        self.a.mov32_rr(Reg::Rax, Reg::Rcx);
        self.a.shr32_ri(Reg::Rax, 12);
        self.a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, code_pages_ptr) as i32);
        self.a.movzx8_rm_sib(Reg::Rax, Reg::Rdx, Reg::Rax);
        self.a.test32_rr(Reg::Rax, Reg::Rax);
        self.a.jcc(Cc::Ne, check_label);
        self.a.bind(resume_label);

        self.smc_l2_checks.push(SmcL2Check { check_label, resume_label, smc_exit_label, size });
    }

    /// Computes raw 32-bit guest effective address into `eax` (zero-extended to `rax`)
    /// using `GprCache`, returning `Some(ea)` if statically known at compile time.
    pub(crate) fn emit_ea_into_eax(
        &mut self,
        inst: u32,
        indexed: bool,
        update: bool,
        simm_override: Option<i32>,
    ) -> Option<u32> {
        let ra = decode::ra(inst);
        let next_use = *self.gpr_next_use();
        if indexed {
            let rb = decode::rb(inst);
            if !update && ra == 0 {
                if let Some(bv) = self.gpr.get_imm(rb) {
                    self.a.mov32_ri(Reg::Rax, bv);
                    return Some(bv);
                }
                let r_b = self.gpr.lock_read(&mut self.a, rb, &next_use);
                self.a.mov32_rr(Reg::Rax, r_b);
                None
            } else {
                match (self.gpr.get_imm(ra), self.gpr.get_imm(rb)) {
                    (Some(av), Some(bv)) => {
                        let ea = av.wrapping_add(bv);
                        self.a.mov32_ri(Reg::Rax, ea);
                        Some(ea)
                    }
                    (None, Some(bv)) => {
                        let r_a = self.gpr.lock_read(&mut self.a, ra, &next_use);
                        if bv == 0 {
                            self.a.mov32_rr(Reg::Rax, r_a);
                        } else {
                            self.a.lea32_rm(Reg::Rax, r_a, bv as i32);
                        }
                        None
                    }
                    (Some(av), None) => {
                        let r_b = self.gpr.lock_read(&mut self.a, rb, &next_use);
                        if av == 0 {
                            self.a.mov32_rr(Reg::Rax, r_b);
                        } else {
                            self.a.lea32_rm(Reg::Rax, r_b, av as i32);
                        }
                        None
                    }
                    (None, None) => {
                        let r_a = self.gpr.lock_read(&mut self.a, ra, &next_use);
                        let r_b = self.gpr.lock_read(&mut self.a, rb, &next_use);
                        self.a.lea32_sib(Reg::Rax, r_a, r_b, 0);
                        None
                    }
                }
            }
        } else {
            let simm = simm_override.unwrap_or_else(|| decode::simm16(inst));
            if !update && ra == 0 {
                self.a.mov32_ri(Reg::Rax, simm as u32);
                Some(simm as u32)
            } else if let Some(av) = self.gpr.get_imm(ra) {
                let ea = av.wrapping_add(simm as u32);
                self.a.mov32_ri(Reg::Rax, ea);
                Some(ea)
            } else {
                let r_a = self.gpr.lock_read(&mut self.a, ra, &next_use);
                if simm == 0 {
                    self.a.mov32_rr(Reg::Rax, r_a);
                } else {
                    self.a.lea32_rm(Reg::Rax, r_a, simm);
                }
                None
            }
        }
    }

    /// Software-fastmem address check: translates `eax` -> physical MEM1 offset in `ecx`
    /// (preserving raw `ea` in `[rbp + smc_phys]` if `save_ea_for_update`), branching
    /// to `slow_lbl` if non-MEM1.
    pub(crate) fn emit_soft_mem1_check(&mut self, size: u32, save_ea: bool, slow_lbl: Label) {
        if save_ea {
            self.a.mov32_mr(Reg::Rbp, offset_of!(JitContext, smc_phys) as i32, Reg::Rax);
        }
        self.a.mov32_rr(Reg::Rcx, Reg::Rax);
        if self.cfg.fast_mem1_mode == 2 {
            self.a.and32_ri(Reg::Rcx, 0xBFFF_FFFF);
            self.a.add32_ri(Reg::Rcx, 0x8000_0000u32 as i32);
        }
        let max_start = self.cfg.mem1_len.saturating_sub(size - 1);
        self.a.cmp32_ri(Reg::Rcx, max_start as i32);
        self.a.jcc(Cc::Ae, slow_lbl);
    }

    /// Lowers a fast inline big-endian MEM1 load (`size` = 1, 2, or 4 bytes).
    ///
    /// Uses single-instruction Hardware Fastmem (`[r13 + rax]` + `MOVBE` + `SIGSEGV`
    /// fault table) when active, or masked software-fastmem otherwise.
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
        if self.fastmem_active() {
            // Fast single-instruction `[r13 + r_a + simm]` path when `ra != 0` is already
            // proven to lie in a high BAT MEM1 region (cannot alias 0x0000_0000..0x0180_0000
            // and cannot wrap 32-bit for any signed 16-bit displacement!).
            if !indexed
                && !update
                && ra != 0
                && self.gpr.is_high_base(ra)
                && self.gpr.get_imm(ra).is_none()
            {
                let simm = decode::simm16(inst);
                let r_a = self.gpr.lock_read(&mut self.a, ra, &next_use);
                let (rd_slot, r_rd) = self.gpr.prepare_faultable_write(&mut self.a, rd, &next_use);
                let slow_lbl = self.make_slow_exit(pc, prior_cycles);
                let can_be_mmio = !byte_reversed && !matches!(ra, 1 | 2 | 13);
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
                        update: false,
                        ra,
                        base_disp: Some((r_a, simm)),
                        snap,
                    });
                    (s, Some(r))
                } else {
                    (slow_lbl, None)
                };

                let fault_offset = self.a.len();
                match size {
                    1 => self.a.movzx8_rm_sib_disp(r_rd, Reg::R13, r_a, simm),
                    2 => self.a.movzx16_rm_sib_disp(r_rd, Reg::R13, r_a, simm),
                    4 => {
                        if !byte_reversed && self.cfg.has_movbe {
                            self.a.movbe32_rm_sib_disp(r_rd, Reg::R13, r_a, simm);
                        } else {
                            self.a.mov32_rm_sib_disp(r_rd, Reg::R13, r_a, simm);
                        }
                    }
                    _ => unreachable!(),
                }
                self.a.pad_to_min_bytes(fault_offset, 5);
                self.pending_fastmem_sites.push(PendingFastmemSite {
                    fault_offset,
                    stub_label: stub_lbl,
                    is_store: false,
                });

                match size {
                    2 => {
                        if !byte_reversed {
                            self.a.rol16_8(r_rd);
                        }
                        if signed_half {
                            self.a.movsx16_rr(r_rd, r_rd);
                        }
                    }
                    4 if !byte_reversed && !self.cfg.has_movbe => self.a.bswap32(r_rd),
                    _ => {}
                }
                if let Some(r) = resume_lbl {
                    self.a.bind(r);
                }

                self.gpr.commit_faultable_write(rd, rd_slot);
                return LowerOutcome::Continue;
            }

            let known_ea = self.emit_ea_into_eax(inst, indexed, update, None);
            // Allocate destination host slot BEFORE capturing slow_exit snapshot so
            // any evicted register flushes cleanly, while `rd`'s own pre-instruction
            // dirty state stays intact in the snapshot if the load faults!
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
                    base_disp: None,
                    snap,
                });
                (s, Some(r))
            } else {
                (slow_lbl, None)
            };

            // Prevent `0x0000_xxxx` alias hit when `MSR.DR == 1`; route `< 0x8000_0000`
            // directly to `stub_lbl` (software DTLB / MMU helper) when available.
            let skip_high_check = known_ea.is_some_and(|ea| ea >= 0x8000_0000)
                || (!indexed && ra != 0 && self.gpr.is_high_base(ra));
            if !skip_high_check {
                self.a.test32_rr(Reg::Rax, Reg::Rax);
                self.a.jcc(Cc::Ns, stub_lbl);
            }

            let fault_offset = self.a.len();
            match size {
                1 => self.a.movzx8_rm_sib(r_rd, Reg::R13, Reg::Rax),
                2 => self.a.movzx16_rm_sib(r_rd, Reg::R13, Reg::Rax),
                4 => {
                    if !byte_reversed && self.cfg.has_movbe {
                        self.a.movbe32_rm_sib_disp(r_rd, Reg::R13, Reg::Rax, 0);
                    } else {
                        self.a.mov32_rm_sib(r_rd, Reg::R13, Reg::Rax);
                    }
                }
                _ => unreachable!(),
            }
            self.a.pad_to_min_bytes(fault_offset, 5);
            self.pending_fastmem_sites.push(PendingFastmemSite {
                fault_offset,
                stub_label: stub_lbl,
                is_store: false,
            });

            match size {
                2 => {
                    if !byte_reversed {
                        self.a.rol16_8(r_rd);
                    }
                    if signed_half {
                        self.a.movsx16_rr(r_rd, r_rd);
                    }
                }
                4 if !byte_reversed && !self.cfg.has_movbe => self.a.bswap32(r_rd),
                _ => {}
            }
            if let Some(r) = resume_lbl {
                self.a.bind(r);
            }

            self.gpr.commit_faultable_write(rd, rd_slot);
            if update {
                let r_ra = self.gpr.lock_write(&mut self.a, ra, &next_use);
                self.a.mov32_rr(r_ra, Reg::Rax);
                if !can_be_mmio || known_ea.is_some_and(|ea| ea >= 0x8000_0000) {
                    self.gpr.mark_high_base(ra);
                }
            } else if !indexed
                && ra != 0
                && rd != ra
                && (!can_be_mmio || known_ea.is_some_and(|ea| ea >= 0x8000_0000))
            {
                // Non-faulting `[r_a + simm]` without DTLB stub proves `r_a` is in a high BAT region!
                self.gpr.mark_high_base(ra);
            }
            return LowerOutcome::Continue;
        }

        let _known_ea = self.emit_ea_into_eax(inst, indexed, update, None);

        // Software-fastmem fallback (Windows / real mode / non-arena bus).
        let (rd_slot, r_rd) = self.gpr.prepare_faultable_write(&mut self.a, rd, &next_use);
        let slow_lbl = self.make_slow_exit(pc, prior_cycles);
        let can_be_mmio = !byte_reversed && !matches!(ra, 1 | 2 | 13) && (indexed || ra != 0);
        let (addr_fail_lbl, resume_lbl) = if can_be_mmio {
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
                base_disp: None,
                snap,
            });
            (s, Some(r))
        } else {
            (slow_lbl, None)
        };
        self.emit_soft_mem1_check(size, false, addr_fail_lbl);
        // Note: `eax` still holds raw `ea`, `ecx` holds physical MEM1 offset, `R13` holds `mem1_ptr`.
        match size {
            1 => self.a.movzx8_rm_sib(r_rd, Reg::R13, Reg::Rcx),
            2 => {
                self.a.movzx16_rm_sib(r_rd, Reg::R13, Reg::Rcx);
                if !byte_reversed {
                    self.a.rol16_8(r_rd);
                }
                if signed_half {
                    self.a.movsx16_rr(r_rd, r_rd);
                }
            }
            4 => {
                if !byte_reversed && self.cfg.has_movbe {
                    self.a.movbe32_rm_sib_disp(r_rd, Reg::R13, Reg::Rcx, 0);
                } else {
                    self.a.mov32_rm_sib(r_rd, Reg::R13, Reg::Rcx);
                    if !byte_reversed {
                        self.a.bswap32(r_rd);
                    }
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
            self.a.mov32_rr(r_ra, Reg::Rax);
        }
        LowerOutcome::Continue
    }

    /// Lowers a fast inline big-endian MEM1 store with hardware `mprotect` SMC + WGP
    /// fault redirection (when fastmem is active) or two-level software SMC + WGP staging.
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

        if self.fastmem_active() {
            // Fast single-instruction `[r13 + r_a + simm]` store when `ra != 0` is already
            // proven to lie in a high BAT/MMIO/WGP/Locked-L1 region (zero `lea`, zero check!).
            let use_base_disp = !indexed
                && !update
                && ra != 0
                && self.gpr.is_high_base(ra)
                && self.gpr.get_imm(ra).is_none();
            let (base_disp, idx_reg, disp, known_ea) = if use_base_disp {
                let simm = decode::simm16(inst);
                let r_a = self.gpr.lock_read(&mut self.a, ra, &next_use);
                (Some((r_a, simm)), r_a, simm, None)
            } else {
                let known_ea = self.emit_ea_into_eax(inst, indexed, update, None);
                (None, Reg::Rax, 0, known_ea)
            };

            // Prepare source value (prefer cached host register directly for MOVBE!).
            let val_reg = if let Some(imm) = self.gpr.get_imm(rs) {
                self.a.mov32_ri(Reg::Rdx, imm);
                Reg::Rdx
            } else {
                self.gpr.lock_read(&mut self.a, rs, &next_use)
            };
            let src_loc = self.capture_gpr_src(rs);
            let slow_lbl = self.make_slow_exit(pc, prior_cycles);
            let smc_exit_lbl = self.make_smc_exit(pc, prior_cycles);
            let snap = self.capture_snapshot();
            let fault_stub_lbl = self.a.label();
            let resume_lbl = self.a.label();

            let can_be_mmio_or_wgp = !matches!(ra, 1 | 2 | 13) && (indexed || ra != 0);
            let low_ea_target =
                if can_be_mmio_or_wgp && !byte_reversed { fault_stub_lbl } else { slow_lbl };
            if base_disp.is_none() {
                let skip_high_check = known_ea.is_some_and(|ea| ea >= 0x8000_0000)
                    || (!indexed && ra != 0 && self.gpr.is_high_base(ra));
                if !skip_high_check {
                    self.a.test32_rr(Reg::Rax, Reg::Rax);
                    self.a.jcc(Cc::Ns, low_ea_target);
                }
            }

            // Prepare swapped value in `rdx` before the faultable store when `MOVBE` is absent.
            let store_reg = match size {
                1 => val_reg,
                2 if !byte_reversed && self.cfg.has_movbe => val_reg,
                4 if !byte_reversed && self.cfg.has_movbe => val_reg,
                2 if byte_reversed => val_reg,
                4 if byte_reversed => val_reg,
                2 => {
                    if val_reg != Reg::Rdx {
                        self.a.mov32_rr(Reg::Rdx, val_reg);
                    }
                    self.a.rol16_8(Reg::Rdx);
                    Reg::Rdx
                }
                4 => {
                    if val_reg != Reg::Rdx {
                        self.a.mov32_rr(Reg::Rdx, val_reg);
                    }
                    self.a.bswap32(Reg::Rdx);
                    Reg::Rdx
                }
                _ => unreachable!(),
            };

            let fault_offset = self.a.len();
            match size {
                1 => self.a.mov8_mr_sib_disp(Reg::R13, idx_reg, disp, store_reg),
                2 if !byte_reversed && self.cfg.has_movbe => {
                    self.a.movbe16_mr_sib_disp(Reg::R13, idx_reg, disp, store_reg);
                }
                2 => self.a.mov16_mr_sib_disp(Reg::R13, idx_reg, disp, store_reg),
                4 if !byte_reversed && self.cfg.has_movbe => {
                    self.a.movbe32_mr_sib_disp(Reg::R13, idx_reg, disp, store_reg);
                }
                4 => self.a.mov32_mr_sib_disp(Reg::R13, idx_reg, disp, store_reg),
                _ => unreachable!(),
            }
            self.a.pad_to_min_bytes(fault_offset, 5);
            self.pending_fastmem_sites.push(PendingFastmemSite {
                fault_offset,
                stub_label: fault_stub_lbl,
                is_store: true,
            });
            self.a.bind(resume_lbl);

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
                preconverted: PreconvertedPayload::None,
                kind: StoreStubKind::Int { size, byte_reversed, src: src_loc },
                snap,
            });

            if update {
                let r_ra = self.gpr.lock_write(&mut self.a, ra, &next_use);
                self.a.mov32_rr(r_ra, Reg::Rax);
                if !(can_be_mmio_or_wgp && !byte_reversed)
                    || known_ea.is_some_and(|ea| ea >= 0x8000_0000)
                {
                    self.gpr.mark_high_base(ra);
                }
            } else if !indexed
                && ra != 0
                && (!(can_be_mmio_or_wgp && !byte_reversed)
                    || known_ea.is_some_and(|ea| ea >= 0x8000_0000))
            {
                self.gpr.mark_high_base(ra);
            }
            return LowerOutcome::Continue;
        }

        let _known_ea = self.emit_ea_into_eax(inst, indexed, update, None);

        // Software-fastmem path.
        let src_loc = self.capture_gpr_src(rs);
        let slow_lbl = self.make_slow_exit(pc, prior_cycles);
        let snap = self.capture_snapshot();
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
                ra,
                kind: StoreStubKind::Int { size, byte_reversed: false, src: src_loc },
                snap,
            });
            wgp_lbl
        } else {
            slow_lbl
        };
        self.emit_soft_mem1_check(size, update, addr_fail_lbl);

        if size > 1 {
            self.a.mov32_rr(Reg::Rdx, Reg::Rcx);
            self.a.and32_ri(Reg::Rdx, 0xFFF);
            self.a.cmp32_ri(Reg::Rdx, (4096 - size) as i32);
            self.a.jcc(Cc::A, slow_lbl);
        }

        self.emit_smc_guard(pc, prior_cycles, size);

        self.gpr.load_into_scratch(&mut self.a, Reg::Rax, rs);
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
            self.a.mov32_rm(Reg::Rax, Reg::Rbp, offset_of!(JitContext, smc_phys) as i32);
        }
        self.a.bind(resume_lbl);
        if update {
            let r_ra = self.gpr.lock_write(&mut self.a, ra, &next_use);
            self.a.mov32_rr(r_ra, Reg::Rax);
        }
        LowerOutcome::Continue
    }

    /// Lowers `lmw` (opcode 46) for aligned big-endian MEM1 ranges (BAT and paged `dtlb_r`).
    fn lower_lmw(&mut self, pc: u32, prior_cycles: u32, inst: u32) -> LowerOutcome {
        if !self.cfg.big_endian || self.cfg.fast_mem1_mode == 0 || self.cfg.mem1_len < 4096 {
            return LowerOutcome::Fallback;
        }
        // Flush cached GPRs cleanly before bulk memory-to-register fill so `r12` is canonical.
        self.gpr.flush_all(&mut self.a);
        let start_reg = decode::rd(inst);
        let count = (32 - start_reg) as u32;
        let bytes = count * 4;
        let slow_lbl = self.make_slow_exit(pc, prior_cycles);
        self.emit_ea_into_eax(inst, false, false, None);
        self.a.test32_ri(Reg::Rax, 3);
        self.a.jcc(Cc::Ne, slow_lbl);
        let phys_ready = self.a.label();
        if self.cfg.fast_mem1_mode == 2 {
            let dtlb_lbl = self.a.label();
            self.a.test32_rr(Reg::Rax, Reg::Rax);
            self.a.jcc(Cc::Ns, dtlb_lbl);
            self.emit_soft_mem1_check(bytes, false, slow_lbl);
            self.a.jmp(phys_ready);

            self.a.bind(dtlb_lbl);
            self.a.mov32_rr(Reg::Rdx, Reg::Rax);
            self.a.shr32_ri(Reg::Rdx, 12);
            self.a.and32_ri(Reg::Rdx, DTLB_MASK);
            self.a.mov32_rm_sib_scale8_disp(
                Reg::Rcx,
                Reg::Rbp,
                Reg::Rdx,
                offset_of!(JitContext, dtlb_r) as i32,
            );
            self.a.xor32_rr(Reg::Rcx, Reg::Rax);
            self.a.cmp32_ri(Reg::Rcx, (4096 - bytes) as i32);
            self.a.jcc(Cc::A, slow_lbl);
            self.a.mov32_rm_sib_scale8_disp(
                Reg::Rdx,
                Reg::Rbp,
                Reg::Rdx,
                (offset_of!(JitContext, dtlb_r) + 4) as i32,
            );
            self.a.or32_rr(Reg::Rcx, Reg::Rdx);
            self.a.bind(phys_ready);
        } else {
            self.emit_soft_mem1_check(bytes, false, slow_lbl);
        }

        // Use canonical `mem1_ptr` in `rdx` so `lmw` works identically with or without fastmem.
        self.a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, mem1_ptr) as i32);
        for (i, reg) in (start_reg..32).enumerate() {
            let disp = (i as i32) * 4;
            if self.cfg.has_movbe {
                self.a.movbe32_rm_sib_disp(Reg::Rax, Reg::Rdx, Reg::Rcx, disp);
            } else {
                self.a.mov32_rm_sib_disp(Reg::Rax, Reg::Rdx, Reg::Rcx, disp);
                self.a.bswap32(Reg::Rax);
            }
            self.a.mov32_mr(Reg::R12, (reg * 4) as i32, Reg::Rax);
        }
        LowerOutcome::Continue
    }

    /// Lowers `stmw` (opcode 47) for aligned big-endian MEM1 ranges within one 4 KiB page
    /// (both BAT MEM1 and paged `dtlb_w` clean non-code stacks such as `0x7Fxx_xxxx`).
    fn lower_stmw(&mut self, pc: u32, prior_cycles: u32, inst: u32) -> LowerOutcome {
        if !self.cfg.big_endian || self.cfg.fast_mem1_mode == 0 || self.cfg.mem1_len < 4096 {
            return LowerOutcome::Fallback;
        }
        self.gpr.flush_all(&mut self.a);
        let start_reg = decode::rs(inst);
        let count = (32 - start_reg) as u32;
        let bytes = count * 4;
        let slow_lbl = self.make_slow_exit(pc, prior_cycles);
        self.emit_ea_into_eax(inst, false, false, None);
        self.a.test32_ri(Reg::Rax, 3);
        self.a.jcc(Cc::Ne, slow_lbl);
        let phys_clean = self.a.label();

        if self.cfg.fast_mem1_mode == 2 {
            let bat_lbl = self.a.label();
            self.a.test32_rr(Reg::Rax, Reg::Rax);
            self.a.jcc(Cc::S, bat_lbl);

            // Paged `dtlb_w` lookup: entries guarantee valid clean non-code 4 KiB MEM1 pages.
            self.a.mov32_rr(Reg::Rdx, Reg::Rax);
            self.a.shr32_ri(Reg::Rdx, 12);
            self.a.and32_ri(Reg::Rdx, DTLB_MASK);
            self.a.mov32_rm_sib_scale8_disp(
                Reg::Rcx,
                Reg::Rbp,
                Reg::Rdx,
                offset_of!(JitContext, dtlb_w) as i32,
            );
            self.a.xor32_rr(Reg::Rcx, Reg::Rax);
            self.a.cmp32_ri(Reg::Rcx, (4096 - bytes) as i32);
            self.a.jcc(Cc::A, slow_lbl);
            self.a.mov32_rm_sib_scale8_disp(
                Reg::Rdx,
                Reg::Rbp,
                Reg::Rdx,
                (offset_of!(JitContext, dtlb_w) + 4) as i32,
            );
            self.a.or32_rr(Reg::Rcx, Reg::Rdx);
            self.a.jmp(phys_clean);
            self.a.bind(bat_lbl);
        }

        self.emit_soft_mem1_check(bytes, false, slow_lbl);

        self.a.mov32_rr(Reg::Rdx, Reg::Rcx);
        self.a.and32_ri(Reg::Rdx, 0xFFF);
        self.a.cmp32_ri(Reg::Rdx, (4096 - bytes) as i32);
        self.a.jcc(Cc::A, slow_lbl);

        self.a.mov32_rr(Reg::Rax, Reg::Rcx);
        self.a.shr32_ri(Reg::Rax, 12);
        self.a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, code_pages_ptr) as i32);
        self.a.movzx8_rm_sib(Reg::Rax, Reg::Rdx, Reg::Rax);
        self.a.test32_rr(Reg::Rax, Reg::Rax);
        self.a.jcc(Cc::Ne, slow_lbl);

        self.a.bind(phys_clean);
        self.a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, mem1_ptr) as i32);
        for (i, reg) in (start_reg..32).enumerate() {
            let disp = (i as i32) * 4;
            self.a.mov32_rm(Reg::Rax, Reg::R12, (reg * 4) as i32);
            if self.cfg.has_movbe {
                self.a.movbe32_mr_sib_disp(Reg::Rdx, Reg::Rcx, disp, Reg::Rax);
            } else {
                self.a.bswap32(Reg::Rax);
                self.a.mov32_mr_sib_disp(Reg::Rdx, Reg::Rcx, disp, Reg::Rax);
            }
        }
        LowerOutcome::Continue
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
        let next_use = *self.gpr_next_use();
        match decode::opcd(inst) {
            // --- Integer immediates ---
            7 => {
                // mulli
                let ra = decode::ra(inst);
                let rd = decode::rd(inst);
                let imm = decode::simm16(inst);
                if let Some(av) = self.gpr.get_imm(ra) {
                    self.gpr.set_imm(rd, (av as i32).wrapping_mul(imm) as u32);
                } else {
                    let r_a = self.gpr.lock_read(&mut self.a, ra, &next_use);
                    let r_d = self.gpr.lock_write(&mut self.a, rd, &next_use);
                    self.a.imul32_rri(r_d, r_a, imm);
                }
                LowerOutcome::Continue
            }
            8 => {
                // subfic rD, rA, SIMM => (~rA) + SIMM + 1, sets CA
                let ra = decode::ra(inst);
                let rd = decode::rd(inst);
                let imm = decode::simm16(inst) as u32;
                self.gpr.load_into_scratch(&mut self.a, Reg::Rax, ra);
                self.a.not32(Reg::Rax);
                self.a.mov32_ri(Reg::Rdx, imm);
                self.a.add32_ri(Reg::Rax, 1);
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
                self.gpr.write_from_scratch(&mut self.a, rd, Reg::Rax, &next_use);
                LowerOutcome::Continue
            }
            10 => {
                // cmpli
                let crfd = decode::crfd(inst);
                if !self.is_cr_dead(crfd) {
                    let ra = decode::ra(inst);
                    let imm = decode::uimm16(inst);
                    if let Some(av) = self.gpr.get_imm(ra) {
                        let bits = match av.cmp(&imm) {
                            core::cmp::Ordering::Less => cr_bits::LT,
                            core::cmp::Ordering::Greater => cr_bits::GT,
                            core::cmp::Ordering::Equal => cr_bits::EQ,
                        };
                        self.a.movzx8_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, xer_so) as i32);
                        self.a.lea32_rm(Reg::Rdx, Reg::Rdx, bits as i32);
                        self.a.mov8_mr(
                            Reg::Rbp,
                            offset_of!(JitContext, cr_fields) as i32 + (crfd as i32),
                            Reg::Rdx,
                        );
                    } else {
                        let r_a = self.gpr.lock_read(&mut self.a, ra, &next_use);
                        self.a.cmp32_ri(r_a, imm as i32);
                        self.emit_set_cr_field_from_cmp(crfd, false);
                    }
                }
                LowerOutcome::Continue
            }
            11 => {
                // cmpi
                let crfd = decode::crfd(inst);
                if !self.is_cr_dead(crfd) {
                    let ra = decode::ra(inst);
                    let imm = decode::simm16(inst);
                    if let Some(av) = self.gpr.get_imm(ra) {
                        let bits = match (av as i32).cmp(&imm) {
                            core::cmp::Ordering::Less => cr_bits::LT,
                            core::cmp::Ordering::Greater => cr_bits::GT,
                            core::cmp::Ordering::Equal => cr_bits::EQ,
                        };
                        self.a.movzx8_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, xer_so) as i32);
                        self.a.lea32_rm(Reg::Rdx, Reg::Rdx, bits as i32);
                        self.a.mov8_mr(
                            Reg::Rbp,
                            offset_of!(JitContext, cr_fields) as i32 + (crfd as i32),
                            Reg::Rdx,
                        );
                    } else {
                        let r_a = self.gpr.lock_read(&mut self.a, ra, &next_use);
                        self.a.cmp32_ri(r_a, imm);
                        self.emit_set_cr_field_from_cmp(crfd, true);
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
                if r_d != r_a {
                    self.a.mov32_rr(r_d, r_a);
                }
                self.a.add32_ri(r_d, imm);
                self.emit_set_xer_ca_from_cf();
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
                    ((decode::simm16(inst) as u32) << 16) as i32
                } else {
                    decode::simm16(inst)
                };
                if ra == 0 {
                    self.gpr.set_imm(rd, imm as u32);
                } else if let Some(av) = self.gpr.get_imm(ra) {
                    self.gpr.set_imm(rd, av.wrapping_add(imm as u32));
                } else {
                    let r_a = self.gpr.lock_read(&mut self.a, ra, &next_use);
                    let r_d = self.gpr.lock_write(&mut self.a, rd, &next_use);
                    if imm == 0 {
                        if r_d != r_a {
                            self.a.mov32_rr(r_d, r_a);
                        }
                    } else if r_d != r_a {
                        self.a.lea32_rm(r_d, r_a, imm);
                    } else {
                        self.a.add32_ri(r_d, imm);
                    }
                }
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
                    return LowerOutcome::Continue; // canonical nop
                }
                if let Some(sv) = self.gpr.get_imm(rs) {
                    self.gpr.set_imm(ra, sv | imm);
                } else {
                    let r_s = self.gpr.lock_read(&mut self.a, rs, &next_use);
                    let r_a = self.gpr.lock_write(&mut self.a, ra, &next_use);
                    if r_a != r_s {
                        self.a.mov32_rr(r_a, r_s);
                    }
                    if imm != 0 {
                        self.a.or32_ri(r_a, imm);
                    }
                }
                LowerOutcome::Continue
            }
            26 | 27 => {
                // xori / xoris
                let imm = if decode::opcd(inst) == 27 {
                    decode::uimm16(inst) << 16
                } else {
                    decode::uimm16(inst)
                };
                let rs = decode::rs(inst);
                let ra = decode::ra(inst);
                if let Some(sv) = self.gpr.get_imm(rs) {
                    self.gpr.set_imm(ra, sv ^ imm);
                } else {
                    let r_s = self.gpr.lock_read(&mut self.a, rs, &next_use);
                    let r_a = self.gpr.lock_write(&mut self.a, ra, &next_use);
                    if r_a != r_s {
                        self.a.mov32_rr(r_a, r_s);
                    }
                    if imm != 0 {
                        self.a.xor32_ri(r_a, imm);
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
                    if r_a != r_s {
                        self.a.mov32_rr(r_a, r_s);
                    }
                    self.a.and32_ri(r_a, imm);
                    if !self.is_cr_dead(0) {
                        self.emit_write_cr0_from_test_flags();
                    }
                }
                LowerOutcome::Continue
            }

            // --- Rotates & Masks ---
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
                    self.gpr.load_into_scratch(&mut self.a, Reg::Rax, rs);
                    self.a.rol32_ri(Reg::Rax, sh as u8);
                    self.a.and32_ri(Reg::Rax, mask);
                    let r_a = self.gpr.lock_read_write(&mut self.a, ra, &next_use);
                    self.a.and32_ri(r_a, !mask);
                    self.a.or32_rr(r_a, Reg::Rax);
                    if decode::rc(inst) && !self.is_cr_dead(0) {
                        self.emit_write_cr0_from_test_flags();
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
                    if r_a != r_s {
                        self.a.mov32_rr(r_a, r_s);
                    }
                    self.a.rol32_ri(r_a, sh as u8);
                    if mask != 0xFFFF_FFFF {
                        self.a.and32_ri(r_a, mask);
                        if decode::rc(inst) && !self.is_cr_dead(0) {
                            self.emit_write_cr0_from_test_flags();
                        }
                    } else if decode::rc(inst) {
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
                self.gpr.load_into_scratch(&mut self.a, Reg::Rcx, rb);
                let r_s = self.gpr.lock_read(&mut self.a, rs, &next_use);
                let r_a = self.gpr.lock_write(&mut self.a, ra, &next_use);
                if r_a != r_s {
                    self.a.mov32_rr(r_a, r_s);
                }
                self.a.rol32_cl(r_a);
                self.a.and32_ri(r_a, mask);
                if decode::rc(inst) && !self.is_cr_dead(0) {
                    self.emit_write_cr0_from_test_flags();
                }
                LowerOutcome::Continue
            }

            // --- System Call (`sc` -> 0x0C00 / 0xFFF0_0C00) ---
            17 => {
                self.flush_deferred_fprf();
                self.flush_all_regs(Reg::Rdx);
                self.a.mov64_rm(Reg::Rcx, Reg::Rbp, offset_of!(JitContext, spr_ptr) as i32);
                self.a.mov32_mi(Reg::Rcx, (spr::SRR0 * 4) as i32, pc.wrapping_add(4));
                self.a.mov32_rm(Reg::Rax, Reg::Rbp, offset_of!(JitContext, msr) as i32);
                self.a.mov32_rr(Reg::Rdx, Reg::Rax);
                self.a.and32_ri(Reg::Rdx, msr_bits::SRR1_MASK);
                self.a.mov32_mr(Reg::Rcx, (spr::SRR1 * 4) as i32, Reg::Rdx);

                self.a.mov32_ri(Reg::R8, 0x0000_0C00);
                self.a.mov32_ri(Reg::R9, 0xFFF0_0C00);
                self.a.test32_ri(Reg::Rax, msr_bits::IP);
                self.a.cmov32(Cc::Ne, Reg::R8, Reg::R9);

                // Match `enter_exception`: copy `ILE -> LE`, then clear `EXCEPTION_CLEAR_MASK`.
                self.a.mov32_rr(Reg::Rdx, Reg::Rax);
                self.a.and32_ri(Reg::Rdx, !msr_bits::LE);
                self.a.mov32_rr(Reg::Rcx, Reg::Rdx);
                self.a.or32_ri(Reg::Rcx, msr_bits::LE);
                self.a.test32_ri(Reg::Rax, msr_bits::ILE);
                self.a.cmov32(Cc::Ne, Reg::Rdx, Reg::Rcx);
                self.a.and32_ri(Reg::Rdx, !msr_bits::EXCEPTION_CLEAR_MASK);
                self.a.mov32_mr(Reg::Rbp, offset_of!(JitContext, msr) as i32, Reg::Rdx);

                self.a.sub64_ri(Reg::R14, (prior_cycles + cost) as i32);
                self.a.mov32_mr(Reg::Rbp, offset_of!(JitContext, pc) as i32, Reg::R8);
                self.a.mov32_mi(
                    Reg::Rbp,
                    offset_of!(JitContext, exit_reason) as i32,
                    exit_reason::LIMIT,
                );
                self.a.jmp_m(Reg::Rbp, offset_of!(JitContext, exit_trampoline) as i32);
                LowerOutcome::Terminated
            }

            // --- Branches ---
            18 => {
                // b / ba / bl / bla
                self.flush_deferred_fprf();
                self.flush_all_regs(Reg::Rdx);
                let disp = decode::branch_li(inst);
                let target = if decode::aa(inst) { disp } else { pc.wrapping_add(disp) };
                let fallthrough = pc.wrapping_add(4);
                if decode::lk(inst) {
                    self.a.mov32_mi(Reg::Rbp, offset_of!(JitContext, lr) as i32, fallthrough);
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
                // bc / bca / bcl / bcla (2-way static block chaining!)
                self.flush_deferred_fprf();
                self.flush_all_regs(Reg::Rdx);
                let bo = decode::bo(inst);
                let bi = decode::bi(inst);
                let disp = decode::branch_bd(inst);
                let target = if decode::aa(inst) { disp } else { pc.wrapping_add(disp) };
                let fallthrough = pc.wrapping_add(4);
                let not_taken = self.a.label();

                if decode::lk(inst) {
                    self.a.mov32_mi(Reg::Rbp, offset_of!(JitContext, lr) as i32, fallthrough);
                }

                if (bo & 4) == 0 {
                    self.a.dec32_m(Reg::Rbp, offset_of!(JitContext, ctr) as i32);
                    self.a.jcc(if (bo & 2) != 0 { Cc::Ne } else { Cc::E }, not_taken);
                }

                if (bo & 16) == 0 {
                    self.a.test8_mi(
                        Reg::Rbp,
                        offset_of!(JitContext, cr_fields) as i32 + ((bi >> 2) as i32),
                        8u8 >> (bi & 3),
                    );
                    self.a.jcc(if (bo & 8) != 0 { Cc::E } else { Cc::Ne }, not_taken);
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

            // --- Fast MEM1 Integer Loads & Stores ---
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

            // --- Fast MEM1 Floating-Point Loads & Stores ---
            48 => self.lower_fp_load(pc, prior_cycles, inst, false, false, false),
            49 => self.lower_fp_load(pc, prior_cycles, inst, false, false, true),
            50 => self.lower_fp_load(pc, prior_cycles, inst, true, false, false),
            51 => self.lower_fp_load(pc, prior_cycles, inst, true, false, true),
            52 => self.lower_fp_store(pc, prior_cycles, cost, inst, false, false, false, false),
            53 => self.lower_fp_store(pc, prior_cycles, cost, inst, false, false, false, true),
            54 => self.lower_fp_store(pc, prior_cycles, cost, inst, true, false, false, false),
            55 => self.lower_fp_store(pc, prior_cycles, cost, inst, true, false, false, true),
            56 => self.lower_psq_load(pc, prior_cycles, inst, false, false),
            57 => self.lower_psq_load(pc, prior_cycles, inst, false, true),
            60 => self.lower_psq_store(pc, prior_cycles, cost, inst, false, false),
            61 => self.lower_psq_store(pc, prior_cycles, cost, inst, false, true),

            // --- Paired Singles (Table 4) ---
            4 => self.lower_table4(pc, inst, prior_cycles, cost),

            // --- Single-Precision Floating Point (Table 59) ---
            59 => self.lower_table59(pc, inst, prior_cycles),

            // --- Double-Precision Floating Point (Table 63) ---
            63 => self.lower_table63(pc, inst, prior_cycles),
            // --- Table 19 (bclr, bcctr, CR ops, isync) ---
            19 => self.lower_table19(pc, inst, prior_cycles, cost),

            // --- Table 31 (Integer ALU, shifts, indexed loads/stores, fast SPR/CR/MSR/cache) ---
            31 => self.lower_table31(pc, inst, prior_cycles, cost),

            _ => LowerOutcome::Fallback,
        }
    }

    fn lower_table19(&mut self, pc: u32, inst: u32, prior_cycles: u32, cost: u32) -> LowerOutcome {
        match decode::subop10(inst) {
            50 if self.cfg.supervisor => {
                // rfi (Return From Interrupt): restore MSR from SRR1, jump to SRR0 & !3.
                self.flush_deferred_fprf();
                self.flush_all_regs(Reg::Rdx);
                let slow_lbl = self.make_slow_exit(pc, prior_cycles);

                self.a.mov64_rm(Reg::Rcx, Reg::Rbp, offset_of!(JitContext, spr_ptr) as i32);
                self.a.mov32_rm(Reg::Rax, Reg::Rcx, (spr::SRR1 * 4) as i32);
                self.a.and32_ri(Reg::Rax, msr_bits::SRR1_MASK);
                self.a.mov32_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, msr) as i32);
                self.a.mov32_rr(Reg::R8, Reg::Rdx); // save old_msr in R8 (all cached regs flushed)
                self.a.and32_ri(Reg::Rdx, !msr_bits::SRR1_MASK);
                self.a.or32_rr(Reg::Rax, Reg::Rdx);
                self.a.and32_ri(Reg::Rax, !msr_bits::POW);

                // Rare: if FE0 or FE1 enabled AND FPSCR.FEX is already set, fall back so
                // `check_fp_exceptions()` raises the floating-point Program exception.
                let fp_ok_lbl = self.a.label();
                self.a.test32_ri(Reg::Rax, msr_bits::FE0 | msr_bits::FE1);
                self.a.jcc(Cc::E, fp_ok_lbl);
                self.a.mov32_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, fpscr) as i32);
                self.a.test32_ri(Reg::Rdx, fpscr_bits::FEX);
                self.a.jcc(Cc::Ne, slow_lbl);
                self.a.bind(fp_ok_lbl);

                // Commit updated MSR and load return PC (`SRR0 & !3`) into `R9`.
                self.a.mov32_mr(Reg::Rbp, offset_of!(JitContext, msr) as i32, Reg::Rax);
                self.a.mov32_rm(Reg::R9, Reg::Rcx, (spr::SRR0 * 4) as i32);
                self.a.and32_ri(Reg::R9, !3);

                // If any mode-affecting MSR bit changed, or if EE==1 with a pending IRQ,
                // exit cleanly with `LIMIT` (0 interp_steps!) so the outer loop re-dispatches
                // in the new mode / delivers the IRQ immediately.
                let mode_or_irq_exit = self.a.label();
                self.a.xor32_rr(Reg::R8, Reg::Rax);
                self.a.test32_ri(
                    Reg::R8,
                    msr_bits::DR
                        | msr_bits::IR
                        | msr_bits::PR
                        | msr_bits::LE
                        | msr_bits::FP
                        | msr_bits::FE0
                        | msr_bits::FE1,
                );
                self.a.jcc(Cc::Ne, mode_or_irq_exit);
                self.a.test32_ri(Reg::Rax, msr_bits::EE);
                let fast_dispatch = self.a.label();
                self.a.jcc(Cc::E, fast_dispatch);
                self.a.cmp32_mi(Reg::Rbp, offset_of!(JitContext, irq_pending) as i32, 0);
                self.a.jcc(Cc::Ne, mode_or_irq_exit);

                self.a.bind(fast_dispatch);
                self.a.mov32_rr(Reg::Rax, Reg::R9);
                self.emit_indirect_dispatch_exit(prior_cycles + cost, false);

                self.a.bind(mode_or_irq_exit);
                self.a.sub64_ri(Reg::R14, (prior_cycles + cost) as i32);
                self.a.mov32_mr(Reg::Rbp, offset_of!(JitContext, pc) as i32, Reg::R9);
                self.a.mov32_mi(
                    Reg::Rbp,
                    offset_of!(JitContext, exit_reason) as i32,
                    exit_reason::LIMIT,
                );
                self.a.jmp_m(Reg::Rbp, offset_of!(JitContext, exit_trampoline) as i32);
                LowerOutcome::Terminated
            }
            150 => LowerOutcome::Continue, // isync
            0 => {
                // mcrf: 1-byte copy between `cr_fields[crfs]` and `cr_fields[crfd]`!
                let crfd = decode::crfd(inst);
                if !self.is_cr_dead(crfd) {
                    let crfs = decode::crfs(inst);
                    self.a.movzx8_rm(
                        Reg::Rax,
                        Reg::Rbp,
                        offset_of!(JitContext, cr_fields) as i32 + (crfs as i32),
                    );
                    self.a.mov8_mr(
                        Reg::Rbp,
                        offset_of!(JitContext, cr_fields) as i32 + (crfd as i32),
                        Reg::Rax,
                    );
                }
                LowerOutcome::Continue
            }
            33 | 129 | 193 | 225 | 257 | 289 | 417 | 449 => {
                // CR bit logical ops directly on `cr_fields[bi >> 2]`!
                let crba = decode::crba(inst);
                let crbb = decode::crbb(inst);
                let crbd = decode::crbd(inst);
                let fa = (crba >> 2) as i32;
                let fb = (crbb >> 2) as i32;
                let fd = (crbd >> 2) as i32;
                let ba = (3 - (crba & 3)) as u8;
                let bb = (3 - (crbb & 3)) as u8;
                let bd = (3 - (crbd & 3)) as u8;

                self.a.movzx8_rm(Reg::Rax, Reg::Rbp, offset_of!(JitContext, cr_fields) as i32 + fa);
                self.a.shr32_ri(Reg::Rax, ba);
                self.a.and32_ri(Reg::Rax, 1);

                self.a.movzx8_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, cr_fields) as i32 + fb);
                self.a.shr32_ri(Reg::Rdx, bb);
                self.a.and32_ri(Reg::Rdx, 1);

                match decode::subop10(inst) {
                    257 => self.a.and32_rr(Reg::Rax, Reg::Rdx),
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
                    449 => self.a.or32_rr(Reg::Rax, Reg::Rdx),
                    417 => {
                        self.a.xor32_ri(Reg::Rdx, 1);
                        self.a.or32_rr(Reg::Rax, Reg::Rdx);
                    }
                    _ => self.a.xor32_rr(Reg::Rax, Reg::Rdx),
                }

                self.a.shl32_ri(Reg::Rax, bd);
                self.a.movzx8_rm(Reg::Rcx, Reg::Rbp, offset_of!(JitContext, cr_fields) as i32 + fd);
                self.a.and32_ri(Reg::Rcx, !(1u32 << bd));
                self.a.or32_rr(Reg::Rcx, Reg::Rax);
                self.a.mov8_mr(Reg::Rbp, offset_of!(JitContext, cr_fields) as i32 + fd, Reg::Rcx);
                LowerOutcome::Continue
            }
            16 | 528 => {
                // bclr / bcctr -> fast indirect jump via dispatch_stub!
                self.flush_deferred_fprf();
                self.flush_all_regs(Reg::Rdx);
                let is_ctr = decode::subop10(inst) == 528;
                let bo = decode::bo(inst);
                let bi = decode::bi(inst);
                let fallthrough = pc.wrapping_add(4);
                let not_taken = self.a.label();

                let target_off = if is_ctr {
                    offset_of!(JitContext, ctr) as i32
                } else {
                    offset_of!(JitContext, lr) as i32
                };
                self.a.mov32_rm(Reg::Rax, Reg::Rbp, target_off);
                self.a.and32_ri(Reg::Rax, !3);

                if decode::lk(inst) {
                    self.a.mov32_mi(Reg::Rbp, offset_of!(JitContext, lr) as i32, fallthrough);
                }

                if !is_ctr && (bo & 4) == 0 {
                    self.a.mov32_rm(Reg::Rcx, Reg::Rbp, offset_of!(JitContext, ctr) as i32);
                    self.a.add32_ri(Reg::Rcx, -1);
                    self.a.mov32_mr(Reg::Rbp, offset_of!(JitContext, ctr) as i32, Reg::Rcx);
                    self.a.test32_rr(Reg::Rcx, Reg::Rcx);
                    self.a.jcc(if (bo & 2) != 0 { Cc::Ne } else { Cc::E }, not_taken);
                }

                if (bo & 16) == 0 {
                    self.a.test8_mi(
                        Reg::Rbp,
                        offset_of!(JitContext, cr_fields) as i32 + ((bi >> 2) as i32),
                        8u8 >> (bi & 3),
                    );
                    self.a.jcc(if (bo & 8) != 0 { Cc::E } else { Cc::Ne }, not_taken);
                }

                self.emit_indirect_dispatch_exit(prior_cycles + cost, !is_ctr && !decode::lk(inst));

                self.a.bind(not_taken);
                self.emit_direct_exit(fallthrough, prior_cycles + cost);
                LowerOutcome::Terminated
            }
            _ => LowerOutcome::Fallback,
        }
    }

    fn lower_table31(&mut self, pc: u32, inst: u32, prior_cycles: u32, cost: u32) -> LowerOutcome {
        let sub = decode::subop10(inst);
        let next_use = *self.gpr_next_use();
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
                            let bits = match ord {
                                core::cmp::Ordering::Less => cr_bits::LT,
                                core::cmp::Ordering::Greater => cr_bits::GT,
                                core::cmp::Ordering::Equal => cr_bits::EQ,
                            };
                            self.a.movzx8_rm(
                                Reg::Rdx,
                                Reg::Rbp,
                                offset_of!(JitContext, xer_so) as i32,
                            );
                            self.a.lea32_rm(Reg::Rdx, Reg::Rdx, bits as i32);
                            self.a.mov8_mr(
                                Reg::Rbp,
                                offset_of!(JitContext, cr_fields) as i32 + (crfd as i32),
                                Reg::Rdx,
                            );
                        }
                        (None, Some(bv)) => {
                            let r_a = self.gpr.lock_read(&mut self.a, ra, &next_use);
                            self.a.cmp32_ri(r_a, bv as i32);
                            self.emit_set_cr_field_from_cmp(crfd, signed);
                        }
                        _ => {
                            let r_a = self.gpr.lock_read(&mut self.a, ra, &next_use);
                            let r_b = self.gpr.lock_read(&mut self.a, rb, &next_use);
                            self.a.cmp32_rr(r_a, r_b);
                            self.emit_set_cr_field_from_cmp(crfd, signed);
                        }
                    }
                }
                LowerOutcome::Continue
            }
            266 => {
                // add[.] (OE=0)
                let ra = decode::ra(inst);
                let rb = decode::rb(inst);
                let rd = decode::rd(inst);
                match (self.gpr.get_imm(ra), self.gpr.get_imm(rb)) {
                    (Some(av), Some(bv)) => {
                        let res = av.wrapping_add(bv);
                        self.gpr.set_imm(rd, res);
                        if decode::rc(inst) {
                            self.emit_update_cr0_const(res);
                        }
                    }
                    (None, Some(bv)) => {
                        let r_a = self.gpr.lock_read(&mut self.a, ra, &next_use);
                        let r_d = self.gpr.lock_write(&mut self.a, rd, &next_use);
                        if r_d != r_a {
                            self.a.lea32_rm(r_d, r_a, bv as i32);
                        } else if bv != 0 {
                            self.a.add32_ri(r_d, bv as i32);
                        }
                        if decode::rc(inst) {
                            self.emit_update_cr0(r_d);
                        }
                    }
                    (Some(av), None) => {
                        let r_b = self.gpr.lock_read(&mut self.a, rb, &next_use);
                        let r_d = self.gpr.lock_write(&mut self.a, rd, &next_use);
                        if r_d != r_b {
                            self.a.lea32_rm(r_d, r_b, av as i32);
                        } else if av != 0 {
                            self.a.add32_ri(r_d, av as i32);
                        }
                        if decode::rc(inst) {
                            self.emit_update_cr0(r_d);
                        }
                    }
                    (None, None) => {
                        let r_a = self.gpr.lock_read(&mut self.a, ra, &next_use);
                        let r_b = self.gpr.lock_read(&mut self.a, rb, &next_use);
                        let r_d = self.gpr.lock_write(&mut self.a, rd, &next_use);
                        if r_d == r_a {
                            self.a.add32_rr(r_d, r_b);
                        } else if r_d == r_b {
                            self.a.add32_rr(r_d, r_a);
                        } else {
                            self.a.lea32_sib(r_d, r_a, r_b, 0);
                        }
                        if decode::rc(inst) {
                            self.emit_update_cr0(r_d);
                        }
                    }
                }
                LowerOutcome::Continue
            }
            10 => {
                // addc[.] (OE=0)
                let ra = decode::ra(inst);
                let rb = decode::rb(inst);
                let rd = decode::rd(inst);
                self.gpr.load_into_scratch(&mut self.a, Reg::Rax, ra);
                self.gpr.load_into_scratch(&mut self.a, Reg::Rdx, rb);
                self.a.add32_rr(Reg::Rax, Reg::Rdx);
                self.emit_set_xer_ca_from_cf();
                self.gpr.write_from_scratch(&mut self.a, rd, Reg::Rax, &next_use);
                if decode::rc(inst) {
                    self.emit_update_cr0(Reg::Rax);
                }
                LowerOutcome::Continue
            }
            138 | 202 => {
                // adde[.] / addze[.] (OE=0)
                let ra = decode::ra(inst);
                let rd = decode::rd(inst);
                self.gpr.load_into_scratch(&mut self.a, Reg::Rax, ra);
                if sub == 138 {
                    self.gpr.load_into_scratch(&mut self.a, Reg::Rdx, decode::rb(inst));
                } else {
                    self.a.xor32_rr(Reg::Rdx, Reg::Rdx);
                }
                self.a.mov32_rm(Reg::Rcx, Reg::Rbp, offset_of!(JitContext, xer) as i32);
                self.a.shl32_ri(Reg::Rcx, 3);
                self.a.adc32_rr(Reg::Rax, Reg::Rdx);
                self.emit_set_xer_ca_from_cf();
                self.gpr.write_from_scratch(&mut self.a, rd, Reg::Rax, &next_use);
                if decode::rc(inst) {
                    self.emit_update_cr0(Reg::Rax);
                }
                LowerOutcome::Continue
            }
            8 => {
                // subfc[.] rD = rB - rA (OE=0)
                let ra = decode::ra(inst);
                let rb = decode::rb(inst);
                let rd = decode::rd(inst);
                self.gpr.load_into_scratch(&mut self.a, Reg::Rax, rb);
                self.gpr.load_into_scratch(&mut self.a, Reg::Rdx, ra);
                self.a.sub32_rr(Reg::Rax, Reg::Rdx);
                self.a.setcc(Cc::Ae, Reg::Rcx);
                self.a.and32_ri(Reg::Rcx, 1);
                self.a.shl32_ri(Reg::Rcx, 29);
                self.a.mov32_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, xer) as i32);
                self.a.and32_ri(Reg::Rdx, !xer_bits::CA);
                self.a.or32_rr(Reg::Rdx, Reg::Rcx);
                self.a.mov32_mr(Reg::Rbp, offset_of!(JitContext, xer) as i32, Reg::Rdx);
                self.gpr.write_from_scratch(&mut self.a, rd, Reg::Rax, &next_use);
                if decode::rc(inst) {
                    self.emit_update_cr0(Reg::Rax);
                }
                LowerOutcome::Continue
            }
            136 | 200 | 232 | 234 => {
                // subfe[.], subfze[.], subfme[.], addme[.] (OE=0)
                let ra = decode::ra(inst);
                let rd = decode::rd(inst);
                self.gpr.load_into_scratch(&mut self.a, Reg::Rax, ra);
                if sub != 234 {
                    self.a.not32(Reg::Rax);
                }
                match sub {
                    136 => self.gpr.load_into_scratch(&mut self.a, Reg::Rdx, decode::rb(inst)),
                    200 => self.a.xor32_rr(Reg::Rdx, Reg::Rdx),
                    _ => self.a.mov32_ri(Reg::Rdx, 0xFFFF_FFFF),
                }
                self.a.mov32_rm(Reg::Rcx, Reg::Rbp, offset_of!(JitContext, xer) as i32);
                self.a.shl32_ri(Reg::Rcx, 3);
                self.a.adc32_rr(Reg::Rax, Reg::Rdx);
                self.emit_set_xer_ca_from_cf();
                self.gpr.write_from_scratch(&mut self.a, rd, Reg::Rax, &next_use);
                if decode::rc(inst) {
                    self.emit_update_cr0(Reg::Rax);
                }
                LowerOutcome::Continue
            }
            40 => {
                // subf[.] rD = rB - rA (OE=0)
                let ra = decode::ra(inst);
                let rb = decode::rb(inst);
                let rd = decode::rd(inst);
                match (self.gpr.get_imm(ra), self.gpr.get_imm(rb)) {
                    (Some(av), Some(bv)) => {
                        let res = bv.wrapping_sub(av);
                        self.gpr.set_imm(rd, res);
                        if decode::rc(inst) {
                            self.emit_update_cr0_const(res);
                        }
                    }
                    _ if ra == rb => {
                        self.gpr.set_imm(rd, 0);
                        if decode::rc(inst) {
                            self.emit_update_cr0_const(0);
                        }
                    }
                    (Some(av), None) => {
                        let r_b = self.gpr.lock_read(&mut self.a, rb, &next_use);
                        let r_d = self.gpr.lock_write(&mut self.a, rd, &next_use);
                        if r_d != r_b {
                            self.a.lea32_rm(r_d, r_b, (av.wrapping_neg()) as i32);
                        } else {
                            self.a.sub32_ri(r_d, av as i32);
                        }
                        if decode::rc(inst) {
                            self.emit_update_cr0(r_d);
                        }
                    }
                    _ => {
                        let r_a = self.gpr.lock_read(&mut self.a, ra, &next_use);
                        let r_b = self.gpr.lock_read(&mut self.a, rb, &next_use);
                        if rd == ra {
                            // Avoid overwriting `r_a` before subtracting it from `r_b`.
                            self.a.mov32_rr(Reg::Rax, r_b);
                            self.a.sub32_rr(Reg::Rax, r_a);
                            let r_d = self.gpr.lock_write(&mut self.a, rd, &next_use);
                            self.a.mov32_rr(r_d, Reg::Rax);
                            if decode::rc(inst) {
                                self.emit_update_cr0(r_d);
                            }
                        } else {
                            let r_d = self.gpr.lock_write(&mut self.a, rd, &next_use);
                            if r_d != r_b {
                                self.a.mov32_rr(r_d, r_b);
                            }
                            self.a.sub32_rr(r_d, r_a);
                            if decode::rc(inst) {
                                self.emit_update_cr0(r_d);
                            }
                        }
                    }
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
                    if decode::rc(inst) {
                        self.emit_update_cr0_const(res);
                    }
                } else {
                    let r_a = self.gpr.lock_read(&mut self.a, ra, &next_use);
                    let r_d = self.gpr.lock_write(&mut self.a, rd, &next_use);
                    if r_d != r_a {
                        self.a.mov32_rr(r_d, r_a);
                    }
                    self.a.neg32(r_d);
                    if decode::rc(inst) {
                        self.emit_update_cr0(r_d);
                    }
                }
                LowerOutcome::Continue
            }
            235 => {
                // mullw[.] (OE=0)
                let ra = decode::ra(inst);
                let rb = decode::rb(inst);
                let rd = decode::rd(inst);
                match (self.gpr.get_imm(ra), self.gpr.get_imm(rb)) {
                    (Some(av), Some(bv)) => {
                        let res = av.wrapping_mul(bv);
                        self.gpr.set_imm(rd, res);
                        if decode::rc(inst) {
                            self.emit_update_cr0_const(res);
                        }
                    }
                    (None, Some(bv)) => {
                        let r_a = self.gpr.lock_read(&mut self.a, ra, &next_use);
                        let r_d = self.gpr.lock_write(&mut self.a, rd, &next_use);
                        self.a.imul32_rri(r_d, r_a, bv as i32);
                        if decode::rc(inst) {
                            self.emit_update_cr0(r_d);
                        }
                    }
                    (Some(av), None) => {
                        let r_b = self.gpr.lock_read(&mut self.a, rb, &next_use);
                        let r_d = self.gpr.lock_write(&mut self.a, rd, &next_use);
                        self.a.imul32_rri(r_d, r_b, av as i32);
                        if decode::rc(inst) {
                            self.emit_update_cr0(r_d);
                        }
                    }
                    (None, None) => {
                        let r_a = self.gpr.lock_read(&mut self.a, ra, &next_use);
                        let r_b = self.gpr.lock_read(&mut self.a, rb, &next_use);
                        let r_d = self.gpr.lock_write(&mut self.a, rd, &next_use);
                        if r_d == r_a {
                            self.a.imul32_rr(r_d, r_b);
                        } else if r_d == r_b {
                            self.a.imul32_rr(r_d, r_a);
                        } else {
                            self.a.mov32_rr(r_d, r_a);
                            self.a.imul32_rr(r_d, r_b);
                        }
                        if decode::rc(inst) {
                            self.emit_update_cr0(r_d);
                        }
                    }
                }
                LowerOutcome::Continue
            }
            75 | 11 => {
                // mulhw[.] / mulhwu[.]
                let ra = decode::ra(inst);
                let rb = decode::rb(inst);
                let rd = decode::rd(inst);
                self.gpr.load_into_scratch(&mut self.a, Reg::Rax, ra);
                self.gpr.load_into_scratch(&mut self.a, Reg::Rcx, rb);
                if sub == 75 {
                    self.a.imul32_edx_eax(Reg::Rcx);
                } else {
                    self.a.mul32_edx_eax(Reg::Rcx);
                }
                self.gpr.write_from_scratch(&mut self.a, rd, Reg::Rdx, &next_use);
                if decode::rc(inst) {
                    self.emit_update_cr0(Reg::Rdx);
                }
                LowerOutcome::Continue
            }
            491 | 459 => {
                // divw[.] / divwu[.] (OE=0; fall back on div-by-zero or INT_MIN / -1)
                let ra = decode::ra(inst);
                let rb = decode::rb(inst);
                let rd = decode::rd(inst);
                let slow_lbl = self.make_slow_exit(pc, prior_cycles);
                self.gpr.load_into_scratch(&mut self.a, Reg::Rax, ra);
                self.gpr.load_into_scratch(&mut self.a, Reg::Rcx, rb);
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
                self.gpr.write_from_scratch(&mut self.a, rd, Reg::Rax, &next_use);
                if decode::rc(inst) {
                    self.emit_update_cr0(Reg::Rax);
                }
                LowerOutcome::Continue
            }
            28 | 60 | 444 | 412 | 316 | 476 | 124 | 284 => {
                // and, andc, or, orc, xor, nand, nor, eqv
                let rs = decode::rs(inst);
                let rb = decode::rb(inst);
                let ra = decode::ra(inst);
                // Fast-path `mr` (`or rA, rS, rS`) and `xor rA, rS, rS` (`li 0`).
                if rs == rb {
                    match sub {
                        28 | 444 => {
                            if let Some(sv) = self.gpr.get_imm(rs) {
                                self.gpr.set_imm(ra, sv);
                                if decode::rc(inst) {
                                    self.emit_update_cr0_const(sv);
                                }
                            } else {
                                let r_s = self.gpr.lock_read(&mut self.a, rs, &next_use);
                                let r_a = self.gpr.lock_write(&mut self.a, ra, &next_use);
                                if r_a != r_s {
                                    self.a.mov32_rr(r_a, r_s);
                                }
                                if decode::rc(inst) {
                                    self.emit_update_cr0(r_a);
                                }
                            }
                            return LowerOutcome::Continue;
                        }
                        316 | 60 => {
                            self.gpr.set_imm(ra, 0);
                            if decode::rc(inst) {
                                self.emit_update_cr0_const(0);
                            }
                            return LowerOutcome::Continue;
                        }
                        412 | 284 => {
                            self.gpr.set_imm(ra, 0xFFFF_FFFF);
                            if decode::rc(inst) {
                                self.emit_update_cr0_const(0xFFFF_FFFF);
                            }
                            return LowerOutcome::Continue;
                        }
                        476 | 124 => {
                            if let Some(sv) = self.gpr.get_imm(rs) {
                                let res = !sv;
                                self.gpr.set_imm(ra, res);
                                if decode::rc(inst) {
                                    self.emit_update_cr0_const(res);
                                }
                            } else {
                                let r_s = self.gpr.lock_read(&mut self.a, rs, &next_use);
                                let r_a = self.gpr.lock_write(&mut self.a, ra, &next_use);
                                if r_a != r_s {
                                    self.a.mov32_rr(r_a, r_s);
                                }
                                self.a.not32(r_a);
                                if decode::rc(inst) {
                                    self.emit_update_cr0(r_a);
                                }
                            }
                            return LowerOutcome::Continue;
                        }
                        _ => unreachable!(),
                    }
                }

                if let (Some(sv), Some(bv)) = (self.gpr.get_imm(rs), self.gpr.get_imm(rb)) {
                    let res = match sub {
                        28 => sv & bv,
                        60 => sv & !bv,
                        444 => sv | bv,
                        412 => sv | !bv,
                        316 => sv ^ bv,
                        476 => !(sv & bv),
                        124 => !(sv | bv),
                        _ => !(sv ^ bv),
                    };
                    self.gpr.set_imm(ra, res);
                    if decode::rc(inst) {
                        self.emit_update_cr0_const(res);
                    }
                    return LowerOutcome::Continue;
                }

                // General register-cached bitwise op.
                let r_s = self.gpr.lock_read(&mut self.a, rs, &next_use);
                let r_b = self.gpr.lock_read(&mut self.a, rb, &next_use);
                if matches!(sub, 60 | 412) {
                    // andc / orc need ~rB without clobbering rB!
                    self.a.mov32_rr(Reg::Rax, r_b);
                    self.a.not32(Reg::Rax);
                    if sub == 60 {
                        self.a.and32_rr(Reg::Rax, r_s);
                    } else {
                        self.a.or32_rr(Reg::Rax, r_s);
                    }
                    let r_a = self.gpr.lock_write(&mut self.a, ra, &next_use);
                    self.a.mov32_rr(r_a, Reg::Rax);
                    if decode::rc(inst) {
                        self.emit_update_cr0(r_a);
                    }
                } else {
                    let r_a = self.gpr.lock_write(&mut self.a, ra, &next_use);
                    let other = if r_a == r_s {
                        r_b
                    } else if r_a == r_b {
                        r_s
                    } else {
                        self.a.mov32_rr(r_a, r_s);
                        r_b
                    };
                    match sub {
                        28 | 476 => self.a.and32_rr(r_a, other),
                        444 | 124 => self.a.or32_rr(r_a, other),
                        _ => self.a.xor32_rr(r_a, other),
                    }
                    if matches!(sub, 476 | 124 | 284) {
                        self.a.not32(r_a);
                    }
                    if decode::rc(inst) {
                        self.emit_update_cr0(r_a);
                    }
                }
                LowerOutcome::Continue
            }
            26 => {
                // cntlzw[.]
                let rs = decode::rs(inst);
                let ra = decode::ra(inst);
                if let Some(sv) = self.gpr.get_imm(rs) {
                    let res = sv.leading_zeros();
                    self.gpr.set_imm(ra, res);
                    if decode::rc(inst) {
                        self.emit_update_cr0_const(res);
                    }
                } else {
                    let r_s = self.gpr.lock_read(&mut self.a, rs, &next_use);
                    self.a.mov32_ri(Reg::Rax, 32);
                    self.a.bsr32(Reg::Rcx, r_s);
                    let done = self.a.label();
                    self.a.jcc(Cc::E, done);
                    self.a.mov32_ri(Reg::Rax, 31);
                    self.a.sub32_rr(Reg::Rax, Reg::Rcx);
                    self.a.bind(done);
                    let r_a = self.gpr.lock_write(&mut self.a, ra, &next_use);
                    self.a.mov32_rr(r_a, Reg::Rax);
                    if decode::rc(inst) {
                        self.emit_update_cr0(r_a);
                    }
                }
                LowerOutcome::Continue
            }
            954 => {
                // extsb[.]
                let rs = decode::rs(inst);
                let ra = decode::ra(inst);
                if let Some(sv) = self.gpr.get_imm(rs) {
                    let res = (sv as i8) as i32 as u32;
                    self.gpr.set_imm(ra, res);
                    if decode::rc(inst) {
                        self.emit_update_cr0_const(res);
                    }
                } else {
                    let r_s = self.gpr.lock_read(&mut self.a, rs, &next_use);
                    let r_a = self.gpr.lock_write(&mut self.a, ra, &next_use);
                    self.a.movsx8_rr(r_a, r_s);
                    if decode::rc(inst) {
                        self.emit_update_cr0(r_a);
                    }
                }
                LowerOutcome::Continue
            }
            922 => {
                // extsh[.]
                let rs = decode::rs(inst);
                let ra = decode::ra(inst);
                if let Some(sv) = self.gpr.get_imm(rs) {
                    let res = (sv as i16) as i32 as u32;
                    self.gpr.set_imm(ra, res);
                    if decode::rc(inst) {
                        self.emit_update_cr0_const(res);
                    }
                } else {
                    let r_s = self.gpr.lock_read(&mut self.a, rs, &next_use);
                    let r_a = self.gpr.lock_write(&mut self.a, ra, &next_use);
                    self.a.movsx16_rr(r_a, r_s);
                    if decode::rc(inst) {
                        self.emit_update_cr0(r_a);
                    }
                }
                LowerOutcome::Continue
            }
            24 | 536 => {
                // slw[.] / srw[.]
                let rs = decode::rs(inst);
                let rb = decode::rb(inst);
                let ra = decode::ra(inst);
                if let Some(bv) = self.gpr.get_imm(rb) {
                    let sh = bv & 0x3F;
                    if sh >= 32 {
                        self.gpr.set_imm(ra, 0);
                        if decode::rc(inst) {
                            self.emit_update_cr0_const(0);
                        }
                    } else if let Some(sv) = self.gpr.get_imm(rs) {
                        let res = if sub == 24 { sv << sh } else { sv >> sh };
                        self.gpr.set_imm(ra, res);
                        if decode::rc(inst) {
                            self.emit_update_cr0_const(res);
                        }
                    } else {
                        let r_s = self.gpr.lock_read(&mut self.a, rs, &next_use);
                        let r_a = self.gpr.lock_write(&mut self.a, ra, &next_use);
                        if r_a != r_s {
                            self.a.mov32_rr(r_a, r_s);
                        }
                        if sub == 24 {
                            self.a.shl32_ri(r_a, sh as u8);
                        } else {
                            self.a.shr32_ri(r_a, sh as u8);
                        }
                        if decode::rc(inst) {
                            self.emit_update_cr0(r_a);
                        }
                    }
                } else {
                    self.gpr.load_into_scratch(&mut self.a, Reg::Rcx, rb);
                    let r_s = self.gpr.lock_read(&mut self.a, rs, &next_use);
                    let r_a = self.gpr.lock_write(&mut self.a, ra, &next_use);
                    if r_a != r_s {
                        self.a.mov32_rr(r_a, r_s);
                    }
                    if sub == 24 {
                        self.a.shl32_cl(r_a);
                    } else {
                        self.a.shr32_cl(r_a);
                    }
                    self.a.xor32_rr(Reg::Rdx, Reg::Rdx);
                    self.a.test32_ri(Reg::Rcx, 0x20);
                    self.a.cmov32(Cc::Ne, r_a, Reg::Rdx);
                    if decode::rc(inst) {
                        self.emit_update_cr0(r_a);
                    }
                }
                LowerOutcome::Continue
            }
            792 => {
                // sraw[.]
                let rs = decode::rs(inst);
                let rb = decode::rb(inst);
                let ra = decode::ra(inst);
                self.gpr.load_into_scratch(&mut self.a, Reg::Rax, rs);
                self.gpr.load_into_scratch(&mut self.a, Reg::Rcx, rb);
                // Clear XER.CA upfront in ctx.xer.
                self.a.mov32_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, xer) as i32);
                self.a.and32_ri(Reg::Rdx, !xer_bits::CA);
                self.a.mov32_mr(Reg::Rbp, offset_of!(JitContext, xer) as i32, Reg::Rdx);

                let small_shift = self.a.label();
                let set_ca = self.a.label();
                let done = self.a.label();
                self.a.test32_ri(Reg::Rcx, 0x20);
                self.a.jcc(Cc::E, small_shift);

                self.a.sar32_ri(Reg::Rax, 31);
                self.a.test32_rr(Reg::Rax, Reg::Rax);
                self.a.jcc(Cc::S, set_ca);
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

                self.a.bind(set_ca);
                self.a.mov32_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, xer) as i32);
                self.a.or32_ri(Reg::Rdx, xer_bits::CA);
                self.a.mov32_mr(Reg::Rbp, offset_of!(JitContext, xer) as i32, Reg::Rdx);

                self.a.bind(done);
                self.gpr.write_from_scratch(&mut self.a, ra, Reg::Rax, &next_use);
                if decode::rc(inst) {
                    self.emit_update_cr0(Reg::Rax);
                }
                LowerOutcome::Continue
            }
            824 => {
                // srawi[.]
                let sh = decode::sh(inst);
                let rs = decode::rs(inst);
                let ra = decode::ra(inst);
                let r_s = self.gpr.lock_read(&mut self.a, rs, &next_use);
                if sh == 0 {
                    let r_a = self.gpr.lock_write(&mut self.a, ra, &next_use);
                    if r_a != r_s {
                        self.a.mov32_rr(r_a, r_s);
                    }
                    self.a.mov32_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, xer) as i32);
                    self.a.and32_ri(Reg::Rdx, !xer_bits::CA);
                    self.a.mov32_mr(Reg::Rbp, offset_of!(JitContext, xer) as i32, Reg::Rdx);
                    if decode::rc(inst) {
                        self.emit_update_cr0(r_a);
                    }
                } else {
                    self.a.mov32_rr(Reg::Rcx, r_s);
                    let r_a = self.gpr.lock_write(&mut self.a, ra, &next_use);
                    if r_a != r_s {
                        self.a.mov32_rr(r_a, r_s);
                    }
                    self.a.sar32_ri(r_a, sh as u8);
                    self.a.mov32_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, xer) as i32);
                    self.a.and32_ri(Reg::Rdx, !xer_bits::CA);
                    let no_ca = self.a.label();
                    self.a.test32_rr(Reg::Rcx, Reg::Rcx);
                    self.a.jcc(Cc::Ns, no_ca);
                    self.a.shl32_ri(Reg::Rcx, (32 - sh) as u8);
                    self.a.test32_rr(Reg::Rcx, Reg::Rcx);
                    self.a.jcc(Cc::E, no_ca);
                    self.a.or32_ri(Reg::Rdx, xer_bits::CA);
                    self.a.bind(no_ca);
                    self.a.mov32_mr(Reg::Rbp, offset_of!(JitContext, xer) as i32, Reg::Rdx);
                    if decode::rc(inst) {
                        self.emit_update_cr0(r_a);
                    }
                }
                LowerOutcome::Continue
            }
            19 => {
                // mfcr: pack `cr_fields[0..8]` into `rd`.
                let rd = decode::rd(inst);
                self.a.xor32_rr(Reg::Rax, Reg::Rax);
                for f in 0..8i32 {
                    self.a.movzx8_rm(
                        Reg::Rdx,
                        Reg::Rbp,
                        offset_of!(JitContext, cr_fields) as i32 + f,
                    );
                    let shift = (28 - f * 4) as u8;
                    if shift != 0 {
                        self.a.shl32_ri(Reg::Rdx, shift);
                    }
                    self.a.or32_rr(Reg::Rax, Reg::Rdx);
                }
                self.gpr.write_from_scratch(&mut self.a, rd, Reg::Rax, &next_use);
                LowerOutcome::Continue
            }
            144 => {
                // mtcrf: unpack masked nibbles into `cr_fields[0..8]`.
                let crm = decode::crm(inst);
                let rs = decode::rs(inst);
                self.gpr.load_into_scratch(&mut self.a, Reg::Rax, rs);
                for f in 0..8i32 {
                    if (crm & (1 << (7 - f))) != 0 {
                        self.a.mov32_rr(Reg::Rdx, Reg::Rax);
                        let shift = (28 - f * 4) as u8;
                        if shift != 0 {
                            self.a.shr32_ri(Reg::Rdx, shift);
                        }
                        self.a.and32_ri(Reg::Rdx, 0xF);
                        self.a.mov8_mr(
                            Reg::Rbp,
                            offset_of!(JitContext, cr_fields) as i32 + f,
                            Reg::Rdx,
                        );
                    }
                }
                LowerOutcome::Continue
            }
            83 => {
                // mfmsr (supervisor only)
                if !self.cfg.supervisor {
                    return LowerOutcome::Fallback;
                }
                let rd = decode::rd(inst);
                let r_d = self.gpr.lock_write(&mut self.a, rd, &next_use);
                self.a.mov32_rm(r_d, Reg::Rbp, offset_of!(JitContext, msr) as i32);
                LowerOutcome::Continue
            }
            146 => {
                // mtmsr: fast inline update for EE/RI when no IRQ is pending, and clean
                // native `LIMIT` exit (0 interp_steps!) for mode changes / EE=1 + IRQ
                // whenever `FE0|FE1 == 0`.
                if !self.cfg.supervisor {
                    return LowerOutcome::Fallback;
                }
                let rs = decode::rs(inst);
                let slow_lbl = self.make_slow_exit(pc, prior_cycles);
                let snap = self.capture_snapshot();
                let mode_or_irq_lbl = self.a.label();
                let store_lbl = self.a.label();

                self.gpr.load_into_scratch(&mut self.a, Reg::Rax, rs);
                // Only fall back when enabling FE0/FE1 while FPSCR.FEX is already set.
                let fp_ok_lbl = self.a.label();
                self.a.test32_ri(Reg::Rax, msr_bits::FE0 | msr_bits::FE1);
                self.a.jcc(Cc::E, fp_ok_lbl);
                self.a.mov32_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, fpscr) as i32);
                self.a.test32_ri(Reg::Rdx, fpscr_bits::FEX);
                self.a.jcc(Cc::Ne, slow_lbl);
                self.a.bind(fp_ok_lbl);

                self.a.mov32_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, msr) as i32);
                self.a.xor32_rr(Reg::Rdx, Reg::Rax);
                self.a.test32_ri(Reg::Rdx, !(msr_bits::EE | msr_bits::RI));
                self.a.jcc(Cc::Ne, mode_or_irq_lbl);
                self.a.test32_ri(Reg::Rax, msr_bits::EE);
                self.a.jcc(Cc::E, store_lbl);
                self.a.cmp32_mi(Reg::Rbp, offset_of!(JitContext, irq_pending) as i32, 0);
                self.a.jcc(Cc::Ne, mode_or_irq_lbl);
                self.a.bind(store_lbl);
                self.a.mov32_mr(Reg::Rbp, offset_of!(JitContext, msr) as i32, Reg::Rax);

                self.mtmsr_exits.push(MtmsrExit {
                    label: mode_or_irq_lbl,
                    pc,
                    prior_cycles,
                    cost,
                    snap,
                });
                LowerOutcome::Continue
            }
            339 => {
                // mfspr: fast inline read for XER, LR, CTR, user perf aliases, and all
                // static supervisor SPRs (BATs, HIDs, GQRs, SRRs, WPAR, etc.), leaving only
                // dynamic timers (`DEC`, `TL`, `TU`) to the interpreter.
                let idx = decode::spr_index(inst);
                let rd = decode::rd(inst);
                match idx {
                    spr::XER => {
                        let r_d = self.gpr.lock_write(&mut self.a, rd, &next_use);
                        self.a.mov32_rm(r_d, Reg::Rbp, offset_of!(JitContext, xer) as i32);
                        LowerOutcome::Continue
                    }
                    spr::LR => {
                        let r_d = self.gpr.lock_write(&mut self.a, rd, &next_use);
                        self.a.mov32_rm(r_d, Reg::Rbp, offset_of!(JitContext, lr) as i32);
                        LowerOutcome::Continue
                    }
                    spr::CTR => {
                        let r_d = self.gpr.lock_write(&mut self.a, rd, &next_use);
                        self.a.mov32_rm(r_d, Reg::Rbp, offset_of!(JitContext, ctr) as i32);
                        LowerOutcome::Continue
                    }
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
                        self.a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, spr_ptr) as i32);
                        self.a.mov32_rm(r_d, Reg::Rdx, (backing * 4) as i32);
                        LowerOutcome::Continue
                    }
                    spr::WPAR | spr::IABR if self.cfg.supervisor => {
                        let r_d = self.gpr.lock_write(&mut self.a, rd, &next_use);
                        self.a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, spr_ptr) as i32);
                        self.a.mov32_rm(r_d, Reg::Rdx, (idx * 4) as i32);
                        self.a.and32_ri(r_d, !1);
                        LowerOutcome::Continue
                    }
                    _ if self.cfg.supervisor => {
                        let r_d = self.gpr.lock_write(&mut self.a, rd, &next_use);
                        self.a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, spr_ptr) as i32);
                        self.a.mov32_rm(r_d, Reg::Rdx, (idx * 4) as i32);
                        LowerOutcome::Continue
                    }
                    _ => LowerOutcome::Fallback,
                }
            }
            371 => {
                // mftb (268 = TBL, 269 = TBU): inline 64-bit `(cycles - anchor) / 12 + val`.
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
                    spr::XER => {
                        let slow_lbl = self.make_slow_exit(pc, prior_cycles);
                        self.gpr.load_into_scratch(&mut self.a, Reg::Rax, rs);
                        self.a.and32_ri(Reg::Rax, xer_bits::MASK);
                        self.a.test32_ri(Reg::Rax, xer_bits::SO);
                        if self.cfg.xer_so_zero {
                            self.a.jcc(Cc::Ne, slow_lbl);
                        } else {
                            self.a.jcc(Cc::E, slow_lbl);
                        }
                        self.a.mov32_mr(Reg::Rbp, offset_of!(JitContext, xer) as i32, Reg::Rax);
                        LowerOutcome::Continue
                    }
                    spr::LR => {
                        if let Some(v) = self.gpr.get_imm(rs) {
                            self.a.mov32_mi(Reg::Rbp, offset_of!(JitContext, lr) as i32, v);
                        } else if let Some(r_s) = self.gpr.get_reg(rs) {
                            self.a.mov32_mr(Reg::Rbp, offset_of!(JitContext, lr) as i32, r_s);
                        } else {
                            self.a.mov32_rm(Reg::Rax, Reg::R12, (rs * 4) as i32);
                            self.a.mov32_mr(Reg::Rbp, offset_of!(JitContext, lr) as i32, Reg::Rax);
                        }
                        LowerOutcome::Continue
                    }
                    spr::CTR => {
                        if let Some(v) = self.gpr.get_imm(rs) {
                            self.a.mov32_mi(Reg::Rbp, offset_of!(JitContext, ctr) as i32, v);
                        } else if let Some(r_s) = self.gpr.get_reg(rs) {
                            self.a.mov32_mr(Reg::Rbp, offset_of!(JitContext, ctr) as i32, r_s);
                        } else {
                            self.a.mov32_rm(Reg::Rax, Reg::R12, (rs * 4) as i32);
                            self.a.mov32_mr(Reg::Rbp, offset_of!(JitContext, ctr) as i32, Reg::Rax);
                        }
                        LowerOutcome::Continue
                    }
                    spr::HID0 if self.cfg.supervisor => {
                        let slow_lbl = self.make_slow_exit(pc, prior_cycles);
                        self.gpr.load_into_scratch(&mut self.a, Reg::Rax, rs);
                        // If HID0.ICFI is set, exit to interpreter so I-Cache + JIT cache are flushed.
                        self.a.test32_ri(Reg::Rax, hid0_bits::ICFI);
                        self.a.jcc(Cc::Ne, slow_lbl);
                        self.a.and32_ri(Reg::Rax, !hid0_bits::DCFI);
                        self.a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, spr_ptr) as i32);
                        self.a.mov32_mr(Reg::Rdx, (spr::HID0 * 4) as i32, Reg::Rax);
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
                        self.gpr.load_into_scratch(&mut self.a, Reg::Rax, rs);
                        self.a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, spr_ptr) as i32);
                        self.a.mov32_mr(Reg::Rdx, (idx * 4) as i32, Reg::Rax);
                        LowerOutcome::Continue
                    }
                    spr::DMAL if self.cfg.supervisor => {
                        let slow_lbl = self.make_slow_exit(pc, prior_cycles);
                        self.gpr.load_into_scratch(&mut self.a, Reg::Rax, rs);
                        self.a.call_m(Reg::Rbp, offset_of!(JitContext, l1_dma_tramp) as i32);
                        self.a.test32_rr(Reg::Rdx, Reg::Rdx);
                        self.a.jcc(Cc::Ne, slow_lbl);
                        LowerOutcome::Continue
                    }
                    spr::GQR0..=spr::GQR7 if self.cfg.supervisor && idx != spr::GQR0 => {
                        self.gpr.load_into_scratch(&mut self.a, Reg::Rax, rs);
                        self.a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, spr_ptr) as i32);
                        self.a.mov32_mr(Reg::Rdx, (idx * 4) as i32, Reg::Rax);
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
            535 => self.lower_fp_load(pc, prior_cycles, inst, false, true, false),
            567 => self.lower_fp_load(pc, prior_cycles, inst, false, true, true),
            599 => self.lower_fp_load(pc, prior_cycles, inst, true, true, false),
            631 => self.lower_fp_load(pc, prior_cycles, inst, true, true, true),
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
                // `sync` / `eieio`: flush any staged WGP bursts before subsequent MEM1
                // accesses (e.g. EFB-to-Texture copies read back immediately after `sync`).
                let snap = self.capture_snapshot();
                let flush_lbl = self.a.label();
                self.a.cmp32_mi(Reg::Rbp, offset_of!(JitContext, wgp_len) as i32, 0);
                self.a.jcc(Cc::Ne, flush_lbl);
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
                // dcbz: zero 32-byte aligned MEM1 line if HID0.DCE == 1.
                // Per PowerPC 750CXe Harvard L1 I-Cache semantics (and Dolphin `Jit64::dcbz`),
                // `dcbz` only clears data memory and NEVER invalidates I-Cache (required by
                // Nintendo SDK `OSReboot` / `reboot.bin` self-zeroing loops).
                self.emit_ea_into_eax(inst, true, false, None);
                let slow_lbl = self.make_slow_exit(pc, prior_cycles);
                self.a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, spr_ptr) as i32);
                self.a.mov32_rm(Reg::Rcx, Reg::Rdx, (spr::HID0 * 4) as i32);
                self.a.test32_ri(Reg::Rcx, hid0_bits::DCE);
                self.a.jcc(Cc::E, slow_lbl);

                self.emit_soft_mem1_check(32, false, slow_lbl);
                self.a.and32_ri(Reg::Rcx, !31);

                self.a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, mem1_ptr) as i32);
                self.a.pxor_self(Xmm::Xmm0);
                self.a.movupd_mx_sib_disp(Reg::Rdx, Reg::Rcx, 0, Xmm::Xmm0);
                self.a.movupd_mx_sib_disp(Reg::Rdx, Reg::Rcx, 16, Xmm::Xmm0);
                LowerOutcome::Continue
            }
            _ => LowerOutcome::Fallback,
        }
    }

    /// Lowers `mftb` (`spr::TL` / `spr::TU`) and `mfspr` (`TL`/`TU`) inline via
    /// exact 64-bit unsigned division by 12 (`mulhi(x, 0xAAAA_AAAA_AAAA_AAAB) >> 3`).
    fn lower_mftb(&mut self, pc: u32, prior_cycles: u32, inst: u32, idx: usize) -> LowerOutcome {
        let rd = decode::rd(inst);
        let next_use = *self.gpr_next_use();
        let (rd_slot, r_d) = self.gpr.prepare_faultable_write(&mut self.a, rd, &next_use);
        let slow_lbl = self.make_slow_exit(pc, prior_cycles);

        // cycles_now = ctx.limit - R14 + prior_cycles
        self.a.mov64_rm(Reg::Rax, Reg::Rbp, offset_of!(JitContext, limit) as i32);
        self.a.sub64_rr(Reg::Rax, Reg::R14);
        if prior_cycles != 0 {
            self.a.add64_ri(Reg::Rax, prior_cycles as i32);
        }
        self.a.sub64_rm(Reg::Rax, Reg::Rbp, offset_of!(JitContext, tb_anchor_cycle) as i32);
        self.a.jcc(Cc::B, slow_lbl);

        // Exact for ALL u64: `((u128::from(x) * 0xAAAA_AAAA_AAAA_AAAB) >> 67) == x / 12`.
        self.a.mov64_ri(Reg::Rdx, 0xAAAA_AAAA_AAAA_AAABu64);
        self.a.mul64_rdx_rax(Reg::Rdx);
        self.a.shr64_ri(Reg::Rdx, 3);
        self.a.add64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, tb_anchor_val) as i32);

        // Keep `spr[TL]` and `spr[TU]` bit-exact with `Gekko::op_mftb`.
        self.a.mov64_rm(Reg::Rcx, Reg::Rbp, offset_of!(JitContext, spr_ptr) as i32);
        self.a.mov32_mr(Reg::Rcx, (spr::TL * 4) as i32, Reg::Rdx);
        self.a.mov64_rr(Reg::Rax, Reg::Rdx);
        self.a.shr64_ri(Reg::Rax, 32);
        self.a.mov32_mr(Reg::Rcx, (spr::TU * 4) as i32, Reg::Rax);

        if idx == spr::TL {
            self.a.mov32_rr(r_d, Reg::Rdx);
        } else {
            self.a.mov32_rr(r_d, Reg::Rax);
        }
        self.gpr.commit_faultable_write(rd, rd_slot);
        LowerOutcome::Continue
    }

    fn emit_out_of_line_stubs(&mut self) {
        let wgp_buf_off = offset_of!(JitContext, wgp_buf) as i32;
        let mem1_len = self.cfg.mem1_len;
        let has_movbe = self.cfg.has_movbe;

        // 0. Hardware-fastmem integer load fault stubs (inline 10-insn `dtlb_r` hit for
        //    paged `0x7Fxx_xxxx` loads, else compact call to `mmio_read_tramp`).
        for stub in core::mem::take(&mut self.fastmem_load_stubs) {
            self.a.bind(stub.stub_label);
            if let Some((r_a, simm)) = stub.base_disp {
                if simm == 0 {
                    self.a.mov32_rr(Reg::Rax, r_a);
                } else {
                    self.a.lea32_rm(Reg::Rax, r_a, simm);
                }
            }
            let not_paged_r = self.a.label();
            self.a.test32_rr(Reg::Rax, Reg::Rax);
            self.a.jcc(Cc::S, not_paged_r);
            self.a.mov32_rr(Reg::Rdx, Reg::Rax);
            self.a.shr32_ri(Reg::Rdx, 12);
            self.a.and32_ri(Reg::Rdx, DTLB_MASK);
            self.a.mov32_rm_sib_scale8_disp(
                Reg::Rcx,
                Reg::Rbp,
                Reg::Rdx,
                offset_of!(JitContext, dtlb_r) as i32,
            );
            self.a.xor32_rr(Reg::Rcx, Reg::Rax);
            self.a.cmp32_ri(Reg::Rcx, (4096 - stub.size) as i32);
            self.a.jcc(Cc::A, not_paged_r);
            self.a.mov32_rm_sib_scale8_disp(
                Reg::Rdx,
                Reg::Rbp,
                Reg::Rdx,
                (offset_of!(JitContext, dtlb_r) + 4) as i32,
            );
            self.a.or32_rr(Reg::Rcx, Reg::Rdx);
            self.a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, mem1_ptr) as i32);
            match stub.size {
                1 => self.a.movzx8_rm_sib(stub.r_rd, Reg::Rdx, Reg::Rcx),
                2 => {
                    self.a.movzx16_rm_sib(stub.r_rd, Reg::Rdx, Reg::Rcx);
                    self.a.rol16_8(stub.r_rd);
                    if stub.signed_half {
                        self.a.movsx16_rr(stub.r_rd, stub.r_rd);
                    }
                }
                _ => {
                    if has_movbe {
                        self.a.movbe32_rm_sib_disp(stub.r_rd, Reg::Rdx, Reg::Rcx, 0);
                    } else {
                        self.a.mov32_rm_sib(stub.r_rd, Reg::Rdx, Reg::Rcx);
                        self.a.bswap32(stub.r_rd);
                    }
                }
            }
            self.a.jmp(stub.resume_label);

            self.a.bind(not_paged_r);
            let kind = if stub.size == 2 && stub.signed_half { 6 } else { stub.size };
            self.a.mov32_ri(Reg::Rcx, kind);
            if stub.prior_cycles == 0 {
                self.a.xor32_rr(Reg::Rdx, Reg::Rdx);
            } else {
                self.a.mov32_ri(Reg::Rdx, stub.prior_cycles);
            }
            self.a.call_m(Reg::Rbp, offset_of!(JitContext, mmio_read_tramp) as i32);

            let not_ok_lbl = self.a.label();
            self.a.test32_rr(Reg::Rdx, Reg::Rdx);
            self.a.jcc(Cc::Ne, not_ok_lbl);
            self.a.mov32_rr(stub.r_rd, Reg::Rax);
            if stub.update {
                self.a.mov32_rm(Reg::Rax, Reg::Rbp, offset_of!(JitContext, smc_phys) as i32);
            }
            self.a.jmp(stub.resume_label);

            self.a.bind(not_ok_lbl);
            self.a.cmp32_ri(Reg::Rdx, 1);
            self.a.jcc(Cc::E, stub.slow_label);
            stub.snap.emit_flush(&mut self.a, Reg::Rdx);
            self.a.mov32_mr(Reg::R12, (stub.rd * 4) as i32, Reg::Rax);
            if stub.update {
                self.a.mov32_rm(Reg::Rcx, Reg::Rbp, offset_of!(JitContext, smc_phys) as i32);
                self.a.mov32_mr(Reg::R12, (stub.ra * 4) as i32, Reg::Rcx);
            }
            self.a.shl64_ri(Reg::Rax, 1);
            self.a.shr64_ri(Reg::Rax, 33);
            self.a.add64_ri(Reg::Rax, (stub.prior_cycles + stub.cost) as i32);
            self.a.sub64_rr(Reg::R14, Reg::Rax);
            if let Some((f, is_ps1)) = stub.snap.deferred_fprf {
                emit_cold_deferred_fprf(&mut self.a, f, is_ps1);
            }
            self.a.mov32_mi(Reg::Rbp, offset_of!(JitContext, pc) as i32, stub.pc.wrapping_add(4));
            self.a.mov32_mi(
                Reg::Rbp,
                offset_of!(JitContext, exit_reason) as i32,
                exit_reason::LIMIT,
            );
            self.a.jmp_m(Reg::Rbp, offset_of!(JitContext, exit_trampoline) as i32);
        }

        // 1. Hardware-fastmem store fault stubs (WGP inline staging + mixed-page L2 SMC
        //    canonical RW store + true SMC exit + compact MMIO/Locked-L1 trampoline).
        //    Entry: raw 32-bit `ea` in `eax`, ALL cached GPRs & FPRs live!
        //    Uses ONLY `Rax`, `Rcx`, `Rdx`, `Xmm0..Xmm3`, and `[rbp + smc_phys]` as temp!
        for stub in core::mem::take(&mut self.fastmem_store_stubs) {
            self.a.bind(stub.stub_label);
            if let Some((r_a, simm)) = stub.base_disp {
                if simm == 0 {
                    self.a.mov32_rr(Reg::Rax, r_a);
                } else {
                    self.a.lea32_rm(Reg::Rax, r_a, simm);
                }
            }
            self.a.mov32_mr(Reg::Rbp, offset_of!(JitContext, smc_phys) as i32, Reg::Rax);

            let (size, wgp_eligible) = match stub.kind {
                StoreStubKind::Int { size, byte_reversed, .. } => {
                    (size, stub.can_be_mmio_or_wgp && !byte_reversed)
                }
                StoreStubKind::Stfs { .. } => (4, stub.can_be_mmio_or_wgp),
                StoreStubKind::Stfd { .. } => (8, stub.can_be_mmio_or_wgp),
                StoreStubKind::Stfiwx { .. } => (4, false),
                StoreStubKind::PsqF32 { scalar, .. } => {
                    (if scalar { 4 } else { 8 }, stub.can_be_mmio_or_wgp)
                }
            };

            let not_wgp_lbl = self.a.label();
            if wgp_eligible {
                // Keep any pre-converted FP/PS payload register intact across the WGP check!
                let tmp_reg = match stub.preconverted {
                    PreconvertedPayload::Rdx { .. } => Reg::Rcx,
                    PreconvertedPayload::None | PreconvertedPayload::Rcx { .. } => Reg::Rdx,
                };
                self.a.mov32_rr(tmp_reg, Reg::Rax);
                self.a.and32_ri(tmp_reg, 0xFFFF_F000);
                self.a.cmp32_mr(Reg::Rbp, offset_of!(JitContext, wgp_fast_ea) as i32, tmp_reg);
                self.a.jcc(Cc::Ne, not_wgp_lbl);

                if size > 1 {
                    self.a.and32_ri(Reg::Rax, 0xFFF);
                    self.a.cmp32_ri(Reg::Rax, (4096 - size) as i32);
                    self.a.jcc(Cc::A, stub.slow_label);
                }

                let idx_reg = match stub.preconverted {
                    PreconvertedPayload::Rdx { size: psize, use_movbe } => {
                        self.a.mov32_rm(Reg::Rcx, Reg::Rbp, offset_of!(JitContext, wgp_len) as i32);
                        match (psize, use_movbe) {
                            (4, true) => self.a.movbe32_mr_sib_disp(
                                Reg::Rbp,
                                Reg::Rcx,
                                wgp_buf_off,
                                Reg::Rdx,
                            ),
                            (4, false) => {
                                self.a.mov32_mr_sib_disp(Reg::Rbp, Reg::Rcx, wgp_buf_off, Reg::Rdx)
                            }
                            (8, true) => self.a.movbe64_mr_sib_disp(
                                Reg::Rbp,
                                Reg::Rcx,
                                wgp_buf_off,
                                Reg::Rdx,
                            ),
                            (8, false) => {
                                self.a.mov64_mr_sib_disp(Reg::Rbp, Reg::Rcx, wgp_buf_off, Reg::Rdx)
                            }
                            _ => unreachable!(),
                        }
                        Reg::Rcx
                    }
                    PreconvertedPayload::Rcx { size: psize, use_movbe } => {
                        self.a.mov32_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, wgp_len) as i32);
                        match (psize, use_movbe) {
                            (4, true) => self.a.movbe32_mr_sib_disp(
                                Reg::Rbp,
                                Reg::Rdx,
                                wgp_buf_off,
                                Reg::Rcx,
                            ),
                            (4, false) => {
                                self.a.mov32_mr_sib_disp(Reg::Rbp, Reg::Rdx, wgp_buf_off, Reg::Rcx)
                            }
                            (8, true) => self.a.movbe64_mr_sib_disp(
                                Reg::Rbp,
                                Reg::Rdx,
                                wgp_buf_off,
                                Reg::Rcx,
                            ),
                            (8, false) => {
                                self.a.mov64_mr_sib_disp(Reg::Rbp, Reg::Rdx, wgp_buf_off, Reg::Rcx)
                            }
                            _ => unreachable!(),
                        }
                        Reg::Rdx
                    }
                    PreconvertedPayload::None => {
                        self.a.mov32_rm(Reg::Rcx, Reg::Rbp, offset_of!(JitContext, wgp_len) as i32);
                        emit_store_payload_to_buf(
                            &mut self.a,
                            Reg::Rbp,
                            Reg::Rcx,
                            wgp_buf_off,
                            stub.kind,
                            stub.slow_label,
                            has_movbe,
                        );
                        Reg::Rcx
                    }
                };

                self.a.add32_ri(idx_reg, size as i32);
                self.a.mov32_mr(Reg::Rbp, offset_of!(JitContext, wgp_len) as i32, idx_reg);
                self.a.cmp32_mr(Reg::Rbp, offset_of!(JitContext, wgp_limit) as i32, idx_reg);
                let wgp_flush_lbl = self.a.label();
                self.a.jcc(Cc::Be, wgp_flush_lbl);

                // Still < wgp_limit: restore `eax` for `update` and resume natively!
                if stub.update {
                    self.a.mov32_rm(Reg::Rax, Reg::Rbp, offset_of!(JitContext, smc_phys) as i32);
                }
                self.a.jmp(stub.resume_label);

                self.a.bind(wgp_flush_lbl);
                // Reached flush threshold: flush snapshot, commit `update` if any, exit WGP_FLUSH.
                stub.snap.emit_flush(&mut self.a, Reg::Rdx);
                if let Some((f, is_ps1)) = stub.snap.deferred_fprf {
                    emit_cold_deferred_fprf(&mut self.a, f, is_ps1);
                }
                if stub.update {
                    self.a.mov32_rm(Reg::Rax, Reg::Rbp, offset_of!(JitContext, smc_phys) as i32);
                    self.a.mov32_mr(Reg::R12, (stub.ra * 4) as i32, Reg::Rax);
                }
                self.a.sub64_ri(Reg::R14, (stub.prior_cycles + stub.cost) as i32);
                self.a.mov32_mi(
                    Reg::Rbp,
                    offset_of!(JitContext, pc) as i32,
                    stub.pc.wrapping_add(4),
                );
                self.a.mov32_mi(
                    Reg::Rbp,
                    offset_of!(JitContext, exit_reason) as i32,
                    exit_reason::WGP_FLUSH,
                );
                self.a.jmp_m(Reg::Rbp, offset_of!(JitContext, exit_trampoline) as i32);
            }

            // Not WGP: check inline `dtlb_w` fast path first for paged MEM1 stores
            // (`0x7Fxx_xxxx`, covering integer, FP, and PS stores in 10 instructions).
            self.a.bind(not_wgp_lbl);
            self.a.mov32_rm(Reg::Rax, Reg::Rbp, offset_of!(JitContext, smc_phys) as i32);
            let not_paged_w = self.a.label();
            self.a.test32_rr(Reg::Rax, Reg::Rax);
            self.a.jcc(Cc::S, not_paged_w);
            self.a.mov32_rr(Reg::Rdx, Reg::Rax);
            self.a.shr32_ri(Reg::Rdx, 12);
            self.a.and32_ri(Reg::Rdx, DTLB_MASK);
            self.a.mov32_rm_sib_scale8_disp(
                Reg::Rcx,
                Reg::Rbp,
                Reg::Rdx,
                offset_of!(JitContext, dtlb_w) as i32,
            );
            self.a.xor32_rr(Reg::Rcx, Reg::Rax);
            self.a.cmp32_ri(Reg::Rcx, (4096 - size) as i32);
            self.a.jcc(Cc::A, not_paged_w);
            self.a.mov32_rm_sib_scale8_disp(
                Reg::Rdx,
                Reg::Rbp,
                Reg::Rdx,
                (offset_of!(JitContext, dtlb_w) + 4) as i32,
            );
            self.a.or32_rr(Reg::Rcx, Reg::Rdx);
            self.a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, mem1_ptr) as i32);
            emit_store_payload_to_mem1(
                &mut self.a,
                Reg::Rdx,
                Reg::Rcx,
                offset_of!(JitContext, mem1_ptr) as i32,
                stub.kind,
                stub.slow_label,
                has_movbe,
            );
            if stub.update {
                self.a.mov32_rm(Reg::Rax, Reg::Rbp, offset_of!(JitContext, smc_phys) as i32);
            }
            self.a.jmp(stub.resume_label);

            // Not paged `dtlb_w`: check whether this fault was a write to a ReadOnly MEM1 code page.
            self.a.bind(not_paged_w);
            self.a.mov32_rr(Reg::Rcx, Reg::Rax);
            // Translate BAT (`fast_mem1_mode == 2`): 0x8000_0000 / 0xC000_0000 -> phys.
            self.a.and32_ri(Reg::Rcx, 0xBFFF_FFFF);
            self.a.add32_ri(Reg::Rcx, 0x8000_0000u32 as i32);
            let max_start = mem1_len.saturating_sub(size - 1);
            self.a.cmp32_ri(Reg::Rcx, max_start as i32);
            let mmio_eligible = stub.can_be_mmio_or_wgp
                && matches!(stub.kind, StoreStubKind::Int { byte_reversed: false, .. });
            let not_mem1_lbl = self.a.label();
            self.a.jcc(Cc::Ae, not_mem1_lbl);

            // Compact call to shared Level-2 `word_bitmap` SMC check trampoline.
            self.a.mov32_ri(Reg::Rdx, size);
            self.a.call_m(Reg::Rbp, offset_of!(JitContext, l2_smc_tramp) as i32);
            self.a.test32_rr(Reg::Rax, Reg::Rax);
            self.a.jcc(Cc::Ne, stub.smc_exit_label);

            // Harmless data write on a mixed code+data 4 KiB page: write directly via
            // canonical RW `ctx.mem1_ptr` (which is always ReadWrite!) and resume natively!
            self.a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, mem1_ptr) as i32);
            emit_store_payload_to_mem1(
                &mut self.a,
                Reg::Rdx,
                Reg::Rcx,
                offset_of!(JitContext, mem1_ptr) as i32,
                stub.kind,
                stub.slow_label,
                has_movbe,
            );
            if stub.update {
                self.a.mov32_rm(Reg::Rax, Reg::Rbp, offset_of!(JitContext, smc_phys) as i32);
            }
            self.a.jmp(stub.resume_label);

            self.a.bind(not_mem1_lbl);
            if mmio_eligible
                && let StoreStubKind::Int { size: mmio_size, byte_reversed: false, src } = stub.kind
            {
                emit_load_gpr_src(&mut self.a, Reg::Rdx, src);
                self.a.mov32_mr(Reg::Rbp, offset_of!(JitContext, mmio_val) as i32, Reg::Rdx);
                self.a.mov32_rm(Reg::Rax, Reg::Rbp, offset_of!(JitContext, smc_phys) as i32);
                self.a.mov32_ri(Reg::Rcx, mmio_size);
                if stub.prior_cycles == 0 {
                    self.a.xor32_rr(Reg::Rdx, Reg::Rdx);
                } else {
                    self.a.mov32_ri(Reg::Rdx, stub.prior_cycles);
                }
                self.a.call_m(Reg::Rbp, offset_of!(JitContext, mmio_write_tramp) as i32);

                let not_ok_lbl = self.a.label();
                self.a.test32_rr(Reg::Rdx, Reg::Rdx);
                self.a.jcc(Cc::Ne, not_ok_lbl);
                if stub.update {
                    self.a.mov32_rm(Reg::Rax, Reg::Rbp, offset_of!(JitContext, smc_phys) as i32);
                }
                self.a.jmp(stub.resume_label);

                self.a.bind(not_ok_lbl);
                self.a.cmp32_ri(Reg::Rdx, 1);
                self.a.jcc(Cc::E, stub.slow_label);
                stub.snap.emit_flush(&mut self.a, Reg::Rdx);
                if stub.update {
                    self.a.mov32_rm(Reg::Rcx, Reg::Rbp, offset_of!(JitContext, smc_phys) as i32);
                    self.a.mov32_mr(Reg::R12, (stub.ra * 4) as i32, Reg::Rcx);
                }
                self.a.shl64_ri(Reg::Rax, 1);
                self.a.shr64_ri(Reg::Rax, 1);
                self.a.add64_ri(Reg::Rax, (stub.prior_cycles + stub.cost) as i32);
                self.a.sub64_rr(Reg::R14, Reg::Rax);
                if let Some((f, is_ps1)) = stub.snap.deferred_fprf {
                    emit_cold_deferred_fprf(&mut self.a, f, is_ps1);
                }
                self.a.mov32_mi(
                    Reg::Rbp,
                    offset_of!(JitContext, pc) as i32,
                    stub.pc.wrapping_add(4),
                );
                self.a.mov32_mi(
                    Reg::Rbp,
                    offset_of!(JitContext, exit_reason) as i32,
                    exit_reason::LIMIT,
                );
                self.a.jmp_m(Reg::Rbp, offset_of!(JitContext, exit_trampoline) as i32);
            } else {
                // Non-MMIO-trampoline store (FP/PS or byte-reversed int): handle 16 KiB Locked L1
                // Data Cache (`0xE000_0000..=0xE000_3FFF`) and inline `dtlb_w` for paged MEM1.
                let check_dtlb_w = self.a.label();
                self.a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, locked_l1_ptr) as i32);
                self.a.test64_rr(Reg::Rdx, Reg::Rdx);
                self.a.jcc(Cc::E, check_dtlb_w);
                self.a.mov32_rm(Reg::Rax, Reg::Rbp, offset_of!(JitContext, smc_phys) as i32);
                self.a.mov32_rr(Reg::Rcx, Reg::Rax);
                self.a.and32_ri(Reg::Rcx, 0xFFFF_C000);
                self.a.cmp32_ri(Reg::Rcx, 0xE000_0000u32 as i32);
                self.a.jcc(Cc::Ne, check_dtlb_w);
                self.a.mov32_rr(Reg::Rcx, Reg::Rax);
                self.a.and32_ri(Reg::Rcx, 0x3FFF);
                if size > 1 {
                    self.a.cmp32_ri(Reg::Rcx, (0x4000 - size) as i32);
                    self.a.jcc(Cc::A, stub.slow_label);
                }
                emit_store_payload_to_mem1(
                    &mut self.a,
                    Reg::Rdx,
                    Reg::Rcx,
                    offset_of!(JitContext, locked_l1_ptr) as i32,
                    stub.kind,
                    stub.slow_label,
                    has_movbe,
                );
                if stub.update {
                    self.a.mov32_rm(Reg::Rax, Reg::Rbp, offset_of!(JitContext, smc_phys) as i32);
                }
                self.a.jmp(stub.resume_label);

                // Inline `dtlb_w` hit for paged FP/PS stores (e.g. `stfs`/`stfd` on `0x7Fxx_xxxx`).
                self.a.bind(check_dtlb_w);
                self.a.mov32_rm(Reg::Rax, Reg::Rbp, offset_of!(JitContext, smc_phys) as i32);
                self.a.mov32_rr(Reg::Rdx, Reg::Rax);
                self.a.shr32_ri(Reg::Rdx, 12);
                self.a.and32_ri(Reg::Rdx, DTLB_MASK);
                self.a.mov32_rm_sib_scale8_disp(
                    Reg::Rcx,
                    Reg::Rbp,
                    Reg::Rdx,
                    offset_of!(JitContext, dtlb_w) as i32,
                );
                self.a.cmp32_ri(Reg::Rcx, -1);
                self.a.jcc(Cc::E, stub.slow_label);
                self.a.xor32_rr(Reg::Rcx, Reg::Rax);
                self.a.cmp32_ri(Reg::Rcx, (4096 - size) as i32);
                self.a.jcc(Cc::A, stub.slow_label);
                self.a.mov32_rm_sib_scale8_disp(
                    Reg::Rdx,
                    Reg::Rbp,
                    Reg::Rdx,
                    (offset_of!(JitContext, dtlb_w) + 4) as i32,
                );
                self.a.or32_rr(Reg::Rcx, Reg::Rdx);
                self.a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, mem1_ptr) as i32);
                emit_store_payload_to_mem1(
                    &mut self.a,
                    Reg::Rdx,
                    Reg::Rcx,
                    offset_of!(JitContext, mem1_ptr) as i32,
                    stub.kind,
                    stub.slow_label,
                    has_movbe,
                );
                if stub.update {
                    self.a.mov32_rm(Reg::Rax, Reg::Rbp, offset_of!(JitContext, smc_phys) as i32);
                }
                self.a.jmp(stub.resume_label);
            }
        }

        // 1b. Out-of-line FP/PS load fault stubs (Locked L1 + polymorphic MEM1 fallback).
        for stub in core::mem::take(&mut self.fp_load_fault_stubs) {
            self.a.bind(stub.stub_label);
            if let Some((r_a, simm)) = stub.base_disp {
                if simm == 0 {
                    self.a.mov32_rr(Reg::Rax, r_a);
                } else {
                    self.a.lea32_rm(Reg::Rax, r_a, simm);
                }
            }
            if stub.check_align {
                self.a.test32_ri(Reg::Rax, 3);
                self.a.jcc(Cc::Ne, stub.slow_label);
            }
            let check_mem1_lbl = if stub.check_mem1 { self.a.label() } else { stub.slow_label };
            self.a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, locked_l1_ptr) as i32);
            self.a.test64_rr(Reg::Rdx, Reg::Rdx);
            self.a.jcc(Cc::E, check_mem1_lbl);
            self.a.mov32_rr(Reg::Rcx, Reg::Rax);
            self.a.and32_ri(Reg::Rcx, 0xFFFF_C000);
            self.a.cmp32_ri(Reg::Rcx, 0xE000_0000u32 as i32);
            self.a.jcc(Cc::Ne, check_mem1_lbl);
            self.a.mov32_rr(Reg::Rcx, Reg::Rax);
            self.a.and32_ri(Reg::Rcx, 0x3FFF);
            if stub.size > 1 {
                self.a.cmp32_ri(Reg::Rcx, (0x4000 - stub.size) as i32);
                self.a.jcc(Cc::A, stub.slow_label);
            }
            if stub.size == 8 {
                if stub.use_movbe {
                    self.a.movbe64_rm_sib_disp(Reg::Rdx, Reg::Rdx, Reg::Rcx, 0);
                } else {
                    self.a.mov64_rm_sib(Reg::Rdx, Reg::Rdx, Reg::Rcx);
                }
            } else if stub.use_movbe {
                self.a.movbe32_rm_sib_disp(Reg::Rdx, Reg::Rdx, Reg::Rcx, 0);
            } else {
                self.a.mov32_rm_sib(Reg::Rdx, Reg::Rdx, Reg::Rcx);
            }
            self.a.jmp(stub.resume_label);

            if stub.check_mem1 {
                self.a.bind(check_mem1_lbl);
                let fp_dtlb_r = self.a.label();
                let fp_mem1_ready = self.a.label();
                self.a.test32_rr(Reg::Rax, Reg::Rax);
                self.a.jcc(Cc::Ns, fp_dtlb_r);
                self.a.mov32_rr(Reg::Rcx, Reg::Rax);
                self.a.and32_ri(Reg::Rcx, 0xBFFF_FFFF);
                self.a.add32_ri(Reg::Rcx, 0x8000_0000u32 as i32);
                let max_start = mem1_len.saturating_sub(stub.size - 1);
                self.a.cmp32_ri(Reg::Rcx, max_start as i32);
                self.a.jcc(Cc::Ae, stub.slow_label);
                self.a.bind(fp_mem1_ready);
                self.a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, mem1_ptr) as i32);
                if stub.size == 8 {
                    if stub.use_movbe {
                        self.a.movbe64_rm_sib_disp(Reg::Rdx, Reg::Rdx, Reg::Rcx, 0);
                    } else {
                        self.a.mov64_rm_sib(Reg::Rdx, Reg::Rdx, Reg::Rcx);
                    }
                } else if stub.use_movbe {
                    self.a.movbe32_rm_sib_disp(Reg::Rdx, Reg::Rdx, Reg::Rcx, 0);
                } else {
                    self.a.mov32_rm_sib(Reg::Rdx, Reg::Rdx, Reg::Rcx);
                }
                self.a.jmp(stub.resume_label);

                // Inline `dtlb_r` lookup for paged FP/PS loads (`lfs`/`lfd`/`psq_l` on `0x7Fxx_xxxx`).
                self.a.bind(fp_dtlb_r);
                self.a.mov32_rr(Reg::Rdx, Reg::Rax);
                self.a.shr32_ri(Reg::Rdx, 12);
                self.a.and32_ri(Reg::Rdx, DTLB_MASK);
                self.a.mov32_rm_sib_scale8_disp(
                    Reg::Rcx,
                    Reg::Rbp,
                    Reg::Rdx,
                    offset_of!(JitContext, dtlb_r) as i32,
                );
                self.a.cmp32_ri(Reg::Rcx, -1);
                self.a.jcc(Cc::E, stub.slow_label);
                self.a.xor32_rr(Reg::Rcx, Reg::Rax);
                self.a.cmp32_ri(Reg::Rcx, (4096 - stub.size) as i32);
                self.a.jcc(Cc::A, stub.slow_label);
                self.a.mov32_rm_sib_scale8_disp(
                    Reg::Rdx,
                    Reg::Rbp,
                    Reg::Rdx,
                    (offset_of!(JitContext, dtlb_r) + 4) as i32,
                );
                self.a.or32_rr(Reg::Rcx, Reg::Rdx);
                self.a.jmp(fp_mem1_ready);
            }
        }

        // 2. Software-fastmem Write Gather Pipe staging stubs.
        for stub in core::mem::take(&mut self.wgp_stubs) {
            self.a.bind(stub.wgp_label);
            let size = match stub.kind {
                StoreStubKind::Int { size, .. } => size,
                StoreStubKind::Stfs { .. } => 4,
                StoreStubKind::Stfd { .. } => 8,
                StoreStubKind::Stfiwx { .. } => 4,
                StoreStubKind::PsqF32 { scalar, .. } => {
                    if scalar {
                        4
                    } else {
                        8
                    }
                }
            };

            self.a.mov32_rr(Reg::Rdx, Reg::Rax);
            self.a.and32_ri(Reg::Rdx, 0xFFFF_F000);
            self.a.cmp32_mr(Reg::Rbp, offset_of!(JitContext, wgp_fast_ea) as i32, Reg::Rdx);
            let check_l1_lbl = self.a.label();
            self.a.jcc(Cc::Ne, check_l1_lbl);

            if matches!(stub.kind, StoreStubKind::Stfs { .. } | StoreStubKind::Stfd { .. }) {
                self.a.test32_ri(Reg::Rax, 3);
                self.a.jcc(Cc::Ne, stub.slow_label);
            }
            if size > 1 {
                self.a.mov32_rr(Reg::Rdx, Reg::Rax);
                self.a.and32_ri(Reg::Rdx, 0xFFF);
                self.a.cmp32_ri(Reg::Rdx, (4096 - size) as i32);
                self.a.jcc(Cc::A, stub.slow_label);
            }
            if stub.update {
                self.a.mov32_mr(Reg::Rbp, offset_of!(JitContext, smc_phys) as i32, Reg::Rax);
            }

            self.a.mov32_rm(Reg::Rcx, Reg::Rbp, offset_of!(JitContext, wgp_len) as i32);
            emit_store_payload_to_buf(
                &mut self.a,
                Reg::Rbp,
                Reg::Rcx,
                wgp_buf_off,
                stub.kind,
                stub.slow_label,
                has_movbe,
            );

            self.a.add32_ri(Reg::Rcx, size as i32);
            self.a.mov32_mr(Reg::Rbp, offset_of!(JitContext, wgp_len) as i32, Reg::Rcx);
            self.a.cmp32_mr(Reg::Rbp, offset_of!(JitContext, wgp_limit) as i32, Reg::Rcx);
            let flush_lbl = self.a.label();
            self.a.jcc(Cc::Be, flush_lbl);
            if stub.update {
                self.a.mov32_rm(Reg::Rax, Reg::Rbp, offset_of!(JitContext, smc_phys) as i32);
            }
            self.a.jmp(stub.resume_label);

            self.a.bind(check_l1_lbl);
            self.a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, locked_l1_ptr) as i32);
            self.a.test64_rr(Reg::Rdx, Reg::Rdx);
            self.a.jcc(Cc::E, stub.slow_label);
            self.a.mov32_rr(Reg::Rcx, Reg::Rax);
            self.a.and32_ri(Reg::Rcx, 0xFFFF_C000);
            self.a.cmp32_ri(Reg::Rcx, 0xE000_0000u32 as i32);
            self.a.jcc(Cc::Ne, stub.slow_label);
            if matches!(stub.kind, StoreStubKind::Stfs { .. } | StoreStubKind::Stfd { .. }) {
                self.a.test32_ri(Reg::Rax, 3);
                self.a.jcc(Cc::Ne, stub.slow_label);
            }
            self.a.mov32_rr(Reg::Rcx, Reg::Rax);
            self.a.and32_ri(Reg::Rcx, 0x3FFF);
            if size > 1 {
                self.a.cmp32_ri(Reg::Rcx, (0x4000 - size) as i32);
                self.a.jcc(Cc::A, stub.slow_label);
            }
            if stub.update {
                self.a.mov32_mr(Reg::Rbp, offset_of!(JitContext, smc_phys) as i32, Reg::Rax);
            }
            emit_store_payload_to_mem1(
                &mut self.a,
                Reg::Rdx,
                Reg::Rcx,
                offset_of!(JitContext, locked_l1_ptr) as i32,
                stub.kind,
                stub.slow_label,
                has_movbe,
            );
            if stub.update {
                self.a.mov32_rm(Reg::Rax, Reg::Rbp, offset_of!(JitContext, smc_phys) as i32);
            }
            self.a.jmp(stub.resume_label);

            self.a.bind(flush_lbl);
            stub.snap.emit_flush(&mut self.a, Reg::Rdx);
            if let Some((f, is_ps1)) = stub.snap.deferred_fprf {
                emit_cold_deferred_fprf(&mut self.a, f, is_ps1);
            }
            if stub.update {
                self.a.mov32_rm(Reg::Rax, Reg::Rbp, offset_of!(JitContext, smc_phys) as i32);
                self.a.mov32_mr(Reg::R12, (stub.ra * 4) as i32, Reg::Rax);
            }
            self.a.sub64_ri(Reg::R14, (stub.prior_cycles + stub.cost) as i32);
            self.a.mov32_mi(Reg::Rbp, offset_of!(JitContext, pc) as i32, stub.pc.wrapping_add(4));
            self.a.mov32_mi(
                Reg::Rbp,
                offset_of!(JitContext, exit_reason) as i32,
                exit_reason::WGP_FLUSH,
            );
            self.a.jmp_m(Reg::Rbp, offset_of!(JitContext, exit_trampoline) as i32);
        }

        // 2b. `sync` / `eieio` WGP flush stubs (when `wgp_len != 0`).
        for fl in core::mem::take(&mut self.wgp_sync_flushes) {
            self.a.bind(fl.label);
            fl.snap.emit_flush(&mut self.a, Reg::Rdx);
            if let Some((f, is_ps1)) = fl.snap.deferred_fprf {
                emit_cold_deferred_fprf(&mut self.a, f, is_ps1);
            }
            self.a.sub64_ri(Reg::R14, (fl.prior_cycles + fl.cost) as i32);
            self.a.mov32_mi(Reg::Rbp, offset_of!(JitContext, pc) as i32, fl.pc.wrapping_add(4));
            self.a.mov32_mi(
                Reg::Rbp,
                offset_of!(JitContext, exit_reason) as i32,
                exit_reason::WGP_FLUSH,
            );
            self.a.jmp_m(Reg::Rbp, offset_of!(JitContext, exit_trampoline) as i32);
        }

        // 2c. `mtmsr` mode/IRQ change exit stubs (`eax` = new MSR, exits cleanly with `LIMIT`).
        for mx in core::mem::take(&mut self.mtmsr_exits) {
            self.a.bind(mx.label);
            self.a.mov32_mr(Reg::Rbp, offset_of!(JitContext, msr) as i32, Reg::Rax);
            mx.snap.emit_flush(&mut self.a, Reg::Rdx);
            if let Some((f, is_ps1)) = mx.snap.deferred_fprf {
                emit_cold_deferred_fprf(&mut self.a, f, is_ps1);
            }
            self.a.sub64_ri(Reg::R14, (mx.prior_cycles + mx.cost) as i32);
            self.a.mov32_mi(Reg::Rbp, offset_of!(JitContext, pc) as i32, mx.pc.wrapping_add(4));
            self.a.mov32_mi(
                Reg::Rbp,
                offset_of!(JitContext, exit_reason) as i32,
                exit_reason::LIMIT,
            );
            self.a.jmp_m(Reg::Rbp, offset_of!(JitContext, exit_trampoline) as i32);
        }

        // 2d. Out-of-line Ole Moller 2Sum FMA 29-bit halfway-tie fixup stubs.
        // Entry: `Xmm0 = val`, `Rcx = movmskps` (`bit 0` = lane 0 tie, `bit 2` = lane 1 tie),
        // `xa`/`xb`/`x_mul` live. Uses embedded `[rbp + fp_consts]` directly!
        // Exit: `Xmm0 = adjusted val`, `Xmm2 = |Xmm0|` if requested.
        let fp_sign_off =
            (offset_of!(JitContext, fp_consts) + offset_of!(FpConsts, sign_mask)) as i32;
        let fp_abs_off =
            (offset_of!(JitContext, fp_consts) + offset_of!(FpConsts, abs_mask)) as i32;
        for tie in core::mem::take(&mut self.fma_tie_stubs) {
            self.a.bind(tie.stub_label);
            if !tie.is_packed {
                // Scalar 2Sum (`fmadds`/`fmsubs`/`fnmadds`/`fnmsubs`): zero stack usage!
                self.a.movq_rx(Reg::Rax, Xmm::Xmm0); // save `val.to_bits()`
                if tie.is_sub {
                    self.a.vxorpd_xm(Xmm::Xmm2, tie.xb, Reg::Rbp, fp_sign_off);
                } else {
                    self.a.movsd_rr(Xmm::Xmm2, tie.xb);
                }
                self.a.vsubsd(Xmm::Xmm3, Xmm::Xmm2, Xmm::Xmm0); // a_prime = b_sign - val
                self.a.vaddsd(Xmm::Xmm0, Xmm::Xmm0, Xmm::Xmm3); // b_prime = val + a_prime
                self.a.vsubsd(Xmm::Xmm2, Xmm::Xmm2, Xmm::Xmm0); // delta_b = b_sign - b_prime
                self.a.movsd_rr(Xmm::Xmm0, tie.xa);
                self.a.vfmadd213sd(Xmm::Xmm0, tie.x_mul, Xmm::Xmm3); // delta_a = a*c + a_prime
                self.a.vaddsd(Xmm::Xmm0, Xmm::Xmm0, Xmm::Xmm2); // error = delta_a + delta_b

                self.a.movq_rx(Reg::Rcx, Xmm::Xmm0);
                self.a.mov64_rr(Reg::Rdx, Reg::Rcx);
                self.a.add64_rr(Reg::Rdx, Reg::Rdx);
                let done_adj = self.a.label();
                let dec_lbl = self.a.label();
                self.a.jcc(Cc::E, done_adj);
                self.a.xor64_rr(Reg::Rcx, Reg::Rax);
                self.a.jcc(Cc::S, dec_lbl);
                self.a.add64_ri(Reg::Rax, 1);
                self.a.jmp(done_adj);
                self.a.bind(dec_lbl);
                self.a.add64_ri(Reg::Rax, -1);
                self.a.bind(done_adj);
                self.a.movq_xr(Xmm::Xmm0, Reg::Rax);
                if tie.reload_abs_in_xmm2 {
                    self.a.vandpd_xm(Xmm::Xmm2, Xmm::Xmm0, Reg::Rbp, fp_abs_off);
                }
                self.a.jmp(tie.resume_label);
            } else {
                // Vectorized 2-lane 2Sum (`ps_madd*`/`ps_msub`/`ps_nmadd`/`ps_nmsub`).
                self.a.add64_ri(Reg::Rsp, -16);
                self.a.movupd_mx(Reg::Rsp, 0, Xmm::Xmm0); // save `{val0, val1}`
                if tie.is_sub {
                    self.a.vxorpd_xm(Xmm::Xmm2, tie.xb, Reg::Rbp, fp_sign_off);
                } else {
                    self.a.movapd_rr(Xmm::Xmm2, tie.xb);
                }
                self.a.vsubpd(Xmm::Xmm3, Xmm::Xmm2, Xmm::Xmm0); // a_prime = b_sign - val
                self.a.vaddpd(Xmm::Xmm0, Xmm::Xmm0, Xmm::Xmm3); // b_prime = val + a_prime
                self.a.vsubpd(Xmm::Xmm2, Xmm::Xmm2, Xmm::Xmm0); // delta_b = b_sign - b_prime
                self.a.movapd_rr(Xmm::Xmm0, tie.xa);
                self.a.vfmadd213pd(Xmm::Xmm0, tie.x_mul, Xmm::Xmm3); // delta_a = a*c + a_prime
                self.a.vaddpd(Xmm::Xmm0, Xmm::Xmm0, Xmm::Xmm2); // error = delta_a + delta_b

                // Lane 0 tie adjustment if `(ecx & 1) != 0`.
                let l0_done = self.a.label();
                self.a.test32_ri(Reg::Rcx, 1);
                self.a.jcc(Cc::E, l0_done);
                self.a.movq_rx(Reg::Rax, Xmm::Xmm0);
                self.a.mov64_rr(Reg::Rdx, Reg::Rax);
                self.a.add64_rr(Reg::Rdx, Reg::Rdx);
                self.a.jcc(Cc::E, l0_done);
                self.a.mov64_rm(Reg::Rdx, Reg::Rsp, 0);
                self.a.xor64_rr(Reg::Rax, Reg::Rdx);
                let l0_dec = self.a.label();
                let l0_st = self.a.label();
                self.a.jcc(Cc::S, l0_dec);
                self.a.add64_ri(Reg::Rdx, 1);
                self.a.jmp(l0_st);
                self.a.bind(l0_dec);
                self.a.add64_ri(Reg::Rdx, -1);
                self.a.bind(l0_st);
                self.a.mov64_mr(Reg::Rsp, 0, Reg::Rdx);
                self.a.bind(l0_done);

                // Lane 1 tie adjustment if `(ecx & 4) != 0`.
                let l1_done = self.a.label();
                self.a.test32_ri(Reg::Rcx, 4);
                self.a.jcc(Cc::E, l1_done);
                self.a.movhlps(Xmm::Xmm0, Xmm::Xmm0);
                self.a.movq_rx(Reg::Rax, Xmm::Xmm0);
                self.a.mov64_rr(Reg::Rdx, Reg::Rax);
                self.a.add64_rr(Reg::Rdx, Reg::Rdx);
                self.a.jcc(Cc::E, l1_done);
                self.a.mov64_rm(Reg::Rdx, Reg::Rsp, 8);
                self.a.xor64_rr(Reg::Rax, Reg::Rdx);
                let l1_dec = self.a.label();
                let l1_st = self.a.label();
                self.a.jcc(Cc::S, l1_dec);
                self.a.add64_ri(Reg::Rdx, 1);
                self.a.jmp(l1_st);
                self.a.bind(l1_dec);
                self.a.add64_ri(Reg::Rdx, -1);
                self.a.bind(l1_st);
                self.a.mov64_mr(Reg::Rsp, 8, Reg::Rdx);
                self.a.bind(l1_done);

                self.a.movupd_xm(Xmm::Xmm0, Reg::Rsp, 0);
                self.a.add64_ri(Reg::Rsp, 16);
                if tie.reload_abs_in_xmm2 {
                    self.a.vandpd_xm(Xmm::Xmm2, Xmm::Xmm0, Reg::Rbp, fp_abs_off);
                }
                self.a.jmp(tie.resume_label);
            }
        }

        // 2e. Out-of-line quantized integer `psq_l*` (GQR types 4..=7) stubs (MEM1 + DTLB + Locked L1).
        for psq in core::mem::take(&mut self.psq_int_load_stubs) {
            self.a.bind(psq.stub_label);
            self.a.shr32_ri(Reg::Rdx, 16);
            self.a.and32_ri(Reg::Rdx, 7);
            self.a.cmp32_ri(Reg::Rdx, 4);
            self.a.jcc(Cc::B, psq.slow_label);

            // Stash `ld_type` in `Xmm2` while resolving MEM1 / DTLB / Locked L1 base pointer.
            self.a.movd_xr(Xmm::Xmm2, Reg::Rdx);
            self.a.mov32_mr(Reg::Rbp, offset_of!(JitContext, smc_phys) as i32, Reg::Rax);
            let psq_l_l1 = self.a.label();
            let psq_l_dtlb = self.a.label();
            let psq_l_mem1_base = self.a.label();
            let psq_l_have_base = self.a.label();
            self.a.mov32_rr(Reg::Rcx, Reg::Rax);
            if self.cfg.fast_mem1_mode == 2 {
                self.a.test32_rr(Reg::Rax, Reg::Rax);
                self.a.jcc(Cc::Ns, psq_l_dtlb);
                self.a.and32_ri(Reg::Rcx, 0xBFFF_FFFF);
                self.a.add32_ri(Reg::Rcx, 0x8000_0000u32 as i32);
            }
            let max_start = mem1_len.saturating_sub(3);
            self.a.cmp32_ri(Reg::Rcx, max_start as i32);
            self.a.jcc(Cc::Ae, psq_l_l1);
            self.a.bind(psq_l_mem1_base);
            self.a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, mem1_ptr) as i32);
            self.a.movq_xr(Xmm::Xmm3, Reg::Rdx);
            self.a.jmp(psq_l_have_base);

            // Inline `dtlb_r` lookup for paged quantized `psq_l*` (`0x7Fxx_xxxx`).
            self.a.bind(psq_l_dtlb);
            self.a.mov32_rr(Reg::Rdx, Reg::Rax);
            self.a.shr32_ri(Reg::Rdx, 12);
            self.a.and32_ri(Reg::Rdx, DTLB_MASK);
            self.a.mov32_rm_sib_scale8_disp(
                Reg::Rcx,
                Reg::Rbp,
                Reg::Rdx,
                offset_of!(JitContext, dtlb_r) as i32,
            );
            self.a.cmp32_ri(Reg::Rcx, -1);
            self.a.jcc(Cc::E, psq.slow_label);
            self.a.xor32_rr(Reg::Rcx, Reg::Rax);
            self.a.cmp32_ri(Reg::Rcx, 4092);
            self.a.jcc(Cc::A, psq.slow_label);
            self.a.mov32_rm_sib_scale8_disp(
                Reg::Rdx,
                Reg::Rbp,
                Reg::Rdx,
                (offset_of!(JitContext, dtlb_r) + 4) as i32,
            );
            self.a.or32_rr(Reg::Rcx, Reg::Rdx);
            self.a.jmp(psq_l_mem1_base);

            self.a.bind(psq_l_l1);
            self.a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, locked_l1_ptr) as i32);
            self.a.test64_rr(Reg::Rdx, Reg::Rdx);
            self.a.jcc(Cc::E, psq.slow_label);
            self.a.mov32_rr(Reg::Rcx, Reg::Rax);
            self.a.and32_ri(Reg::Rcx, 0xFFFF_C000);
            self.a.cmp32_ri(Reg::Rcx, 0xE000_0000u32 as i32);
            self.a.jcc(Cc::Ne, psq.slow_label);
            self.a.mov32_rr(Reg::Rcx, Reg::Rax);
            self.a.and32_ri(Reg::Rcx, 0x3FFF);
            self.a.cmp32_ri(Reg::Rcx, 0x3FFC);
            self.a.jcc(Cc::A, psq.slow_label);
            self.a.movq_xr(Xmm::Xmm3, Reg::Rdx);

            self.a.bind(psq_l_have_base);
            self.a.movd_rx(Reg::Rdx, Xmm::Xmm2);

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
            self.a.movq_rx(Reg::Rdx, Xmm::Xmm3);
            self.a.movzx8_rm_sib(Reg::Rax, Reg::Rdx, Reg::Rcx);
            self.a.cvtsi2ss32(Xmm::Xmm0, Reg::Rax);
            if !psq.scalar {
                self.a.movzx8_rm_sib_disp(Reg::Rax, Reg::Rdx, Reg::Rcx, 1);
                self.a.cvtsi2ss32(Xmm::Xmm1, Reg::Rax);
            }
            self.a.jmp(scale_conv);

            // Type 5: u16 (big-endian)
            self.a.bind(lbl_u16);
            self.a.movq_rx(Reg::Rdx, Xmm::Xmm3);
            self.a.movzx16_rm_sib(Reg::Rax, Reg::Rdx, Reg::Rcx);
            self.a.rol16_8(Reg::Rax);
            self.a.cvtsi2ss32(Xmm::Xmm0, Reg::Rax);
            if !psq.scalar {
                self.a.movzx16_rm_sib_disp(Reg::Rax, Reg::Rdx, Reg::Rcx, 2);
                self.a.rol16_8(Reg::Rax);
                self.a.cvtsi2ss32(Xmm::Xmm1, Reg::Rax);
            }
            self.a.jmp(scale_conv);

            // Type 6: i8
            self.a.bind(lbl_i8);
            self.a.movq_rx(Reg::Rdx, Xmm::Xmm3);
            self.a.movsx8_rm_sib_disp(Reg::Rax, Reg::Rdx, Reg::Rcx, 0);
            self.a.cvtsi2ss32(Xmm::Xmm0, Reg::Rax);
            if !psq.scalar {
                self.a.movsx8_rm_sib_disp(Reg::Rax, Reg::Rdx, Reg::Rcx, 1);
                self.a.cvtsi2ss32(Xmm::Xmm1, Reg::Rax);
            }
            self.a.jmp(scale_conv);

            // Type 7: i16 (big-endian)
            self.a.bind(lbl_i16);
            self.a.movq_rx(Reg::Rdx, Xmm::Xmm3);
            self.a.movzx16_rm_sib(Reg::Rax, Reg::Rdx, Reg::Rcx);
            self.a.rol16_8(Reg::Rax);
            self.a.movsx16_rr(Reg::Rax, Reg::Rax);
            self.a.cvtsi2ss32(Xmm::Xmm0, Reg::Rax);
            if !psq.scalar {
                self.a.movzx16_rm_sib_disp(Reg::Rax, Reg::Rdx, Reg::Rcx, 2);
                self.a.rol16_8(Reg::Rax);
                self.a.movsx16_rr(Reg::Rax, Reg::Rax);
                self.a.cvtsi2ss32(Xmm::Xmm1, Reg::Rax);
            }

            self.a.bind(scale_conv);
            self.a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, spr_ptr) as i32);
            self.a.mov32_rm(Reg::Rcx, Reg::Rdx, ((spr::GQR0 + psq.gqr_idx) * 4) as i32);
            self.a.shr32_ri(Reg::Rcx, 24);
            self.a.and32_ri(Reg::Rcx, 63);
            self.a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, dequant_table_ptr) as i32);
            self.a.movss_xm_sib_scale4(Xmm::Xmm2, Reg::Rdx, Reg::Rcx);
            self.a.mulss(Xmm::Xmm0, Xmm::Xmm2);
            self.a.cvtss2sd(Xmm::Xmm0, Xmm::Xmm0);
            if psq.scalar {
                self.a.mov64_ri(Reg::Rcx, 1.0_f64.to_bits());
                self.a.movq_xr(Xmm::Xmm1, Reg::Rcx);
            } else {
                self.a.mulss(Xmm::Xmm1, Xmm::Xmm2);
                self.a.cvtss2sd(Xmm::Xmm1, Xmm::Xmm1);
            }
            self.a.unpcklpd(Xmm::Xmm0, Xmm::Xmm1);
            if psq.update {
                self.a.mov32_rm(Reg::Rax, Reg::Rbp, offset_of!(JitContext, smc_phys) as i32);
            }
            self.a.jmp(psq.done_label);
        }

        // 2f. Out-of-line quantized integer `psq_st*` (GQR types 4..=7) stubs (MEM1 + DTLB + Locked L1).
        for psq in core::mem::take(&mut self.psq_int_store_stubs) {
            self.a.bind(psq.stub_label);
            self.a.and32_ri(Reg::Rdx, 7);
            self.a.cmp32_ri(Reg::Rdx, 4);
            self.a.jcc(Cc::B, psq.slow_label);

            self.a.mov32_mr(Reg::Rbp, offset_of!(JitContext, smc_phys) as i32, Reg::Rax);
            let psq_s_l1 = self.a.label();
            let psq_s_dtlb = self.a.label();
            let psq_s_mem1_ready = self.a.label();
            let psq_s_scale = self.a.label();
            self.a.mov32_rr(Reg::Rcx, Reg::Rax);
            if self.cfg.fast_mem1_mode == 2 {
                self.a.test32_rr(Reg::Rax, Reg::Rax);
                self.a.jcc(Cc::Ns, psq_s_dtlb);
                self.a.and32_ri(Reg::Rcx, 0xBFFF_FFFF);
                self.a.add32_ri(Reg::Rcx, 0x8000_0000u32 as i32);
            }
            let max_start = mem1_len.saturating_sub(3);
            self.a.cmp32_ri(Reg::Rcx, max_start as i32);
            self.a.jcc(Cc::Ae, psq_s_l1);
            self.a.bind(psq_s_mem1_ready);
            self.a.mov32_rr(Reg::Rax, Reg::Rcx);
            self.a.and32_ri(Reg::Rax, 0xFFF);
            self.a.cmp32_ri(Reg::Rax, 4092);
            self.a.jcc(Cc::A, psq.slow_label);
            self.a.mov32_mi(Reg::Rbp, offset_of!(JitContext, mmio_val) as i32, 0);
            self.a.jmp(psq_s_scale);

            // Inline `dtlb_w` lookup for paged quantized `psq_st*` (`0x7Fxx_xxxx`).
            self.a.bind(psq_s_dtlb);
            self.a.mov32_rr(Reg::Rdx, Reg::Rax);
            self.a.shr32_ri(Reg::Rdx, 12);
            self.a.and32_ri(Reg::Rdx, DTLB_MASK);
            self.a.mov32_rm_sib_scale8_disp(
                Reg::Rcx,
                Reg::Rbp,
                Reg::Rdx,
                offset_of!(JitContext, dtlb_w) as i32,
            );
            self.a.cmp32_ri(Reg::Rcx, -1);
            self.a.jcc(Cc::E, psq.slow_label);
            self.a.xor32_rr(Reg::Rcx, Reg::Rax);
            self.a.cmp32_ri(Reg::Rcx, 4092);
            self.a.jcc(Cc::A, psq.slow_label);
            self.a.mov32_rm_sib_scale8_disp(
                Reg::Rdx,
                Reg::Rbp,
                Reg::Rdx,
                (offset_of!(JitContext, dtlb_w) + 4) as i32,
            );
            self.a.or32_rr(Reg::Rcx, Reg::Rdx);
            self.a.jmp(psq_s_mem1_ready);

            self.a.bind(psq_s_l1);
            // Inline Write Gather Pipe (`0xCC00_8000`) staging for quantized `psq_st*`
            // (used heavily by games streaming quantized S16/U16/S8/U8 vertices to GX).
            let psq_s_not_wgp = self.a.label();
            self.a.mov32_rr(Reg::Rdx, Reg::Rax);
            self.a.and32_ri(Reg::Rdx, 0xFFFF_F000);
            self.a.cmp32_mr(Reg::Rbp, offset_of!(JitContext, wgp_fast_ea) as i32, Reg::Rdx);
            self.a.jcc(Cc::Ne, psq_s_not_wgp);
            self.a.mov32_rr(Reg::Rdx, Reg::Rax);
            self.a.and32_ri(Reg::Rdx, 0xFFF);
            self.a.cmp32_ri(Reg::Rdx, 4092);
            self.a.jcc(Cc::A, psq.slow_label);
            self.a.mov32_rm(Reg::Rcx, Reg::Rbp, offset_of!(JitContext, wgp_len) as i32);
            self.a.mov32_mi(Reg::Rbp, offset_of!(JitContext, mmio_val) as i32, 2);
            self.a.jmp(psq_s_scale);

            self.a.bind(psq_s_not_wgp);
            self.a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, locked_l1_ptr) as i32);
            self.a.test64_rr(Reg::Rdx, Reg::Rdx);
            self.a.jcc(Cc::E, psq.slow_label);
            self.a.mov32_rr(Reg::Rcx, Reg::Rax);
            self.a.and32_ri(Reg::Rcx, 0xFFFF_C000);
            self.a.cmp32_ri(Reg::Rcx, 0xE000_0000u32 as i32);
            self.a.jcc(Cc::Ne, psq.slow_label);
            self.a.mov32_rr(Reg::Rcx, Reg::Rax);
            self.a.and32_ri(Reg::Rcx, 0x3FFF);
            self.a.cmp32_ri(Reg::Rcx, 0x3FFC);
            self.a.jcc(Cc::A, psq.slow_label);
            self.a.mov32_mi(Reg::Rbp, offset_of!(JitContext, mmio_val) as i32, 1);

            self.a.bind(psq_s_scale);
            self.a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, spr_ptr) as i32);
            self.a.mov32_rm(Reg::Rax, Reg::Rdx, ((spr::GQR0 + psq.gqr_idx) * 4) as i32);
            self.a.shr32_ri(Reg::Rax, 8);
            self.a.and32_ri(Reg::Rax, 63);
            self.a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, quant_table_ptr) as i32);
            self.a.movss_xm_sib_scale4(Xmm::Xmm2, Reg::Rdx, Reg::Rax);

            self.a.cvtsd2ss(Xmm::Xmm0, psq.xmm_fs);
            self.a.mulss(Xmm::Xmm0, Xmm::Xmm2);
            self.a.ucomiss(Xmm::Xmm0, Xmm::Xmm0);
            self.a.jcc(Cc::P, psq.slow_label);
            if !psq.scalar {
                self.a.movhlps(Xmm::Xmm1, psq.xmm_fs);
                self.a.cvtsd2ss(Xmm::Xmm1, Xmm::Xmm1);
                self.a.mulss(Xmm::Xmm1, Xmm::Xmm2);
                self.a.ucomiss(Xmm::Xmm1, Xmm::Xmm1);
                self.a.jcc(Cc::P, psq.slow_label);
            }

            // Inline L1 + out-of-line L2 SMC check for MEM1 only (skip for Locked L1).
            let check_label = self.a.label();
            let smc_resume = self.a.label();
            let psq_s_use_l1 = self.a.label();
            let psq_s_have_base = self.a.label();
            self.a.mov32_rm(Reg::Rax, Reg::Rbp, offset_of!(JitContext, mmio_val) as i32);
            self.a.test32_rr(Reg::Rax, Reg::Rax);
            self.a.jcc(Cc::Ne, psq_s_use_l1);
            self.a.mov32_rr(Reg::Rax, Reg::Rcx);
            self.a.shr32_ri(Reg::Rax, 12);
            self.a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, code_pages_ptr) as i32);
            self.a.movzx8_rm_sib(Reg::Rax, Reg::Rdx, Reg::Rax);
            self.a.test32_rr(Reg::Rax, Reg::Rax);
            self.a.jcc(Cc::Ne, check_label);
            self.a.bind(smc_resume);
            self.smc_l2_checks.push(SmcL2Check {
                check_label,
                resume_label: smc_resume,
                smc_exit_label: psq.smc_exit_label,
                size: 4,
            });
            self.a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, mem1_ptr) as i32);
            self.a.jmp(psq_s_have_base);

            self.a.bind(psq_s_use_l1);
            let psq_s_use_wgp = self.a.label();
            self.a.cmp32_ri(Reg::Rax, 2);
            self.a.jcc(Cc::E, psq_s_use_wgp);
            self.a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, locked_l1_ptr) as i32);
            self.a.jmp(psq_s_have_base);
            self.a.bind(psq_s_use_wgp);
            self.a.mov64_rr(Reg::Rdx, Reg::Rbp);
            self.a.add64_ri(Reg::Rdx, wgp_buf_off);

            self.a.bind(psq_s_have_base);
            let clamp_to_i32 = |a: &mut Asm, src: Xmm, dst: Reg, lo: f32, hi: f32| {
                a.mov32_ri(Reg::Rax, lo.to_bits());
                a.movd_xr(Xmm::Xmm3, Reg::Rax);
                a.maxss(src, Xmm::Xmm3);
                a.mov32_ri(Reg::Rax, hi.to_bits());
                a.movd_xr(Xmm::Xmm3, Reg::Rax);
                a.minss(src, Xmm::Xmm3);
                a.cvttss2si32(dst, src);
            };

            self.a.movq_xr(Xmm::Xmm2, Reg::Rdx);
            self.a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, spr_ptr) as i32);
            self.a.mov32_rm(Reg::Rax, Reg::Rdx, ((spr::GQR0 + psq.gqr_idx) * 4) as i32);
            self.a.and32_ri(Reg::Rax, 7);
            self.a.movq_rx(Reg::Rdx, Xmm::Xmm2);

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
            if !psq.scalar {
                clamp_to_i32(&mut self.a, Xmm::Xmm1, Reg::Rax, 0.0, 255.0);
                self.a.mov8_mr_sib_disp(Reg::Rdx, Reg::Rcx, 1, Reg::Rax);
            }
            self.a.add32_ri(Reg::Rcx, if psq.scalar { 1 } else { 2 });
            self.a.jmp(done_int);

            // Type 5: u16
            self.a.bind(lbl_u16);
            clamp_to_i32(&mut self.a, Xmm::Xmm0, Reg::Rax, 0.0, 65535.0);
            self.a.rol16_8(Reg::Rax);
            self.a.mov16_mr_sib(Reg::Rdx, Reg::Rcx, Reg::Rax);
            if !psq.scalar {
                clamp_to_i32(&mut self.a, Xmm::Xmm1, Reg::Rax, 0.0, 65535.0);
                self.a.rol16_8(Reg::Rax);
                self.a.mov16_mr_sib_disp(Reg::Rdx, Reg::Rcx, 2, Reg::Rax);
            }
            self.a.add32_ri(Reg::Rcx, if psq.scalar { 2 } else { 4 });
            self.a.jmp(done_int);

            // Type 6: i8
            self.a.bind(lbl_i8);
            clamp_to_i32(&mut self.a, Xmm::Xmm0, Reg::Rax, -128.0, 127.0);
            self.a.mov8_mr_sib(Reg::Rdx, Reg::Rcx, Reg::Rax);
            if !psq.scalar {
                clamp_to_i32(&mut self.a, Xmm::Xmm1, Reg::Rax, -128.0, 127.0);
                self.a.mov8_mr_sib_disp(Reg::Rdx, Reg::Rcx, 1, Reg::Rax);
            }
            self.a.add32_ri(Reg::Rcx, if psq.scalar { 1 } else { 2 });
            self.a.jmp(done_int);

            // Type 7: i16
            self.a.bind(lbl_i16);
            clamp_to_i32(&mut self.a, Xmm::Xmm0, Reg::Rax, -32768.0, 32767.0);
            self.a.rol16_8(Reg::Rax);
            self.a.mov16_mr_sib(Reg::Rdx, Reg::Rcx, Reg::Rax);
            if !psq.scalar {
                clamp_to_i32(&mut self.a, Xmm::Xmm1, Reg::Rax, -32768.0, 32767.0);
                self.a.rol16_8(Reg::Rax);
                self.a.mov16_mr_sib_disp(Reg::Rdx, Reg::Rcx, 2, Reg::Rax);
            }
            self.a.add32_ri(Reg::Rcx, if psq.scalar { 2 } else { 4 });

            self.a.bind(done_int);
            let not_wgp_done = self.a.label();
            let wgp_flush_lbl = self.a.label();
            self.a.cmp32_mi(Reg::Rbp, offset_of!(JitContext, mmio_val) as i32, 2);
            self.a.jcc(Cc::Ne, not_wgp_done);
            self.a.mov32_mr(Reg::Rbp, offset_of!(JitContext, wgp_len) as i32, Reg::Rcx);
            self.a.cmp32_mr(Reg::Rbp, offset_of!(JitContext, wgp_limit) as i32, Reg::Rcx);
            self.a.jcc(Cc::Be, wgp_flush_lbl);
            self.a.bind(not_wgp_done);
            if psq.update {
                self.a.mov32_rm(Reg::Rax, Reg::Rbp, offset_of!(JitContext, smc_phys) as i32);
            }
            self.a.jmp(psq.resume_label);

            self.a.bind(wgp_flush_lbl);
            psq.snap.emit_flush(&mut self.a, Reg::Rdx);
            if let Some((f, is_ps1)) = psq.snap.deferred_fprf {
                emit_cold_deferred_fprf(&mut self.a, f, is_ps1);
            }
            if psq.update {
                self.a.mov32_rm(Reg::Rax, Reg::Rbp, offset_of!(JitContext, smc_phys) as i32);
                self.a.mov32_mr(Reg::R12, (psq.ra * 4) as i32, Reg::Rax);
            }
            self.a.sub64_ri(Reg::R14, (psq.prior_cycles + psq.cost) as i32);
            self.a.mov32_mi(Reg::Rbp, offset_of!(JitContext, pc) as i32, psq.pc.wrapping_add(4));
            self.a.mov32_mi(
                Reg::Rbp,
                offset_of!(JitContext, exit_reason) as i32,
                exit_reason::WGP_FLUSH,
            );
            self.a.jmp_m(Reg::Rbp, offset_of!(JitContext, exit_trampoline) as i32);
        }

        // 3. Software-fastmem Level-2 `word_bitmap` checks (compact call to `l2_smc_tramp`).
        for chk in core::mem::take(&mut self.smc_l2_checks) {
            self.a.bind(chk.check_label);
            self.a.mov32_ri(Reg::Rdx, chk.size);
            self.a.call_m(Reg::Rbp, offset_of!(JitContext, l2_smc_tramp) as i32);
            self.a.test32_rr(Reg::Rax, Reg::Rax);
            self.a.jcc(Cc::Ne, chk.smc_exit_label);
            self.a.jmp(chk.resume_label);
        }

        // 4. Cycle-limit exit stubs.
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

        // 5. Uncompiled direct-branch target stubs.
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

        // 5b. Indirect-branch (`bclr`/`bcctr`) cold limit and uncompiled stubs (PC in `eax`).
        if let Some(lbl) = self.indirect_limit_lbl.take() {
            self.a.bind(lbl);
            self.a.mov32_mr(Reg::Rbp, offset_of!(JitContext, pc) as i32, Reg::Rax);
            self.a.mov32_mi(
                Reg::Rbp,
                offset_of!(JitContext, exit_reason) as i32,
                exit_reason::LIMIT,
            );
            self.a.jmp_m(Reg::Rbp, offset_of!(JitContext, exit_trampoline) as i32);
        }
        if let Some(lbl) = self.indirect_uncomp_lbl.take() {
            self.a.bind(lbl);
            self.a.mov32_mr(Reg::Rbp, offset_of!(JitContext, pc) as i32, Reg::Rax);
            self.a.mov32_mi(
                Reg::Rbp,
                offset_of!(JitContext, exit_reason) as i32,
                exit_reason::UNCOMPILED,
            );
            self.a.jmp_m(Reg::Rbp, offset_of!(JitContext, exit_trampoline) as i32);
        }

        // 6. Cold slow exits (`INTERP_STEP` / `SMC`): flush snapshot + deferred FPRF!
        for ex in core::mem::take(&mut self.slow_exits) {
            self.a.bind(ex.label);
            if ex.is_smc {
                // Save `ecx` (`smc_phys`) BEFORE flush/FPRF can reuse scratch registers.
                self.a.mov32_mr(Reg::Rbp, offset_of!(JitContext, smc_phys) as i32, Reg::Rcx);
            }
            ex.snap.emit_flush(&mut self.a, Reg::Rdx);
            if let Some((f, is_ps1)) = ex.snap.deferred_fprf {
                emit_cold_deferred_fprf(&mut self.a, f, is_ps1);
            }
            if ex.prior_cycles != 0 {
                self.a.sub64_ri(Reg::R14, ex.prior_cycles as i32);
            }
            self.a.mov32_mi(Reg::Rbp, offset_of!(JitContext, pc) as i32, ex.pc);
            self.a.mov32_mi(
                Reg::Rbp,
                offset_of!(JitContext, exit_reason) as i32,
                if ex.is_smc { exit_reason::SMC } else { exit_reason::INTERP_STEP },
            );
            self.a.jmp_m(Reg::Rbp, offset_of!(JitContext, exit_trampoline) as i32);
        }
    }
}

/// Loads `GprSrc` into `dst` (using only `dst`).
fn emit_load_gpr_src(a: &mut Asm, dst: Reg, src: GprSrc) {
    match src {
        GprSrc::Reg(r) => {
            if dst != r {
                a.mov32_rr(dst, r);
            }
        }
        GprSrc::Imm(v) => a.mov32_ri(dst, v),
        GprSrc::Mem(r) => a.mov32_rm(dst, Reg::R12, (r * 4) as i32),
    }
}

/// Loads `ps0` or `ps1` 64-bit bits of `FprSrc` into `dst` (clobbers `Xmm0` if `is_ps1` from XMM).
fn emit_load_fpr_bits(a: &mut Asm, dst: Reg, src: FprSrc, is_ps1: bool) {
    match src {
        FprSrc::Xmm(x) => {
            if is_ps1 {
                a.movhlps(Xmm::Xmm0, x);
                a.movq_rx(dst, Xmm::Xmm0);
            } else {
                a.movq_rx(dst, x);
            }
        }
        FprSrc::Mem(f) => {
            let off = (f as i32) * (core::mem::size_of::<Fpr>() as i32)
                + if is_ps1 { offset_of!(Fpr, ps1) as i32 } else { offset_of!(Fpr, ps0) as i32 };
            a.mov64_rm(dst, Reg::Rbp, offset_of!(JitContext, fpr_ptr) as i32);
            a.mov64_rm(dst, dst, off);
        }
    }
}

/// Writes store payload (`StoreStubKind`) big-endian to `[base + idx + disp]` (for WGP buf).
/// Preserves `base` (`Rbp`) and `idx` (`Rcx`); uses only `Rax`, `Rdx`, `Xmm0`.
fn emit_store_payload_to_buf(
    a: &mut Asm,
    base: Reg,
    idx: Reg,
    disp: i32,
    kind: StoreStubKind,
    slow_label: Label,
    has_movbe: bool,
) {
    match kind {
        StoreStubKind::Int { size: 1, src, .. } => {
            emit_load_gpr_src(a, Reg::Rax, src);
            a.mov8_mr_sib_disp(base, idx, disp, Reg::Rax);
        }
        StoreStubKind::Int { size: 2, byte_reversed, src } => {
            emit_load_gpr_src(a, Reg::Rax, src);
            if !byte_reversed && has_movbe {
                a.movbe16_mr_sib_disp(base, idx, disp, Reg::Rax);
            } else {
                if !byte_reversed {
                    a.rol16_8(Reg::Rax);
                }
                a.mov16_mr_sib_disp(base, idx, disp, Reg::Rax);
            }
        }
        StoreStubKind::Int { size: 4, byte_reversed, src } => {
            emit_load_gpr_src(a, Reg::Rax, src);
            if !byte_reversed && has_movbe {
                a.movbe32_mr_sib_disp(base, idx, disp, Reg::Rax);
            } else {
                if !byte_reversed {
                    a.bswap32(Reg::Rax);
                }
                a.mov32_mr_sib_disp(base, idx, disp, Reg::Rax);
            }
        }
        StoreStubKind::Int { .. } => unreachable!(),
        StoreStubKind::Stfs { src } => {
            emit_load_fpr_bits(a, Reg::Rax, src, false);
            a.mov64_rr(Reg::Rdx, Reg::Rax);
            a.add64_rr(Reg::Rdx, Reg::Rdx);
            let ok = a.label();
            a.jcc(Cc::E, ok);
            a.shr64_ri(Reg::Rdx, 53);
            a.cmp32_ri(Reg::Rdx, 896);
            a.jcc(Cc::Be, slow_label);
            a.bind(ok);
            a.mov64_rr(Reg::Rdx, Reg::Rax);
            a.shr64_ri(Reg::Rdx, 32);
            a.and32_ri(Reg::Rdx, 0xC000_0000);
            a.shr64_ri(Reg::Rax, 29);
            a.and32_ri(Reg::Rax, 0x3FFF_FFFF);
            a.or32_rr(Reg::Rax, Reg::Rdx);
            if has_movbe {
                a.movbe32_mr_sib_disp(base, idx, disp, Reg::Rax);
            } else {
                a.bswap32(Reg::Rax);
                a.mov32_mr_sib_disp(base, idx, disp, Reg::Rax);
            }
        }
        StoreStubKind::Stfd { src } => {
            emit_load_fpr_bits(a, Reg::Rax, src, false);
            if has_movbe {
                a.movbe64_mr_sib_disp(base, idx, disp, Reg::Rax);
            } else {
                a.bswap64(Reg::Rax);
                a.mov64_mr_sib_disp(base, idx, disp, Reg::Rax);
            }
        }
        StoreStubKind::Stfiwx { src } => {
            emit_load_fpr_bits(a, Reg::Rax, src, false);
            if has_movbe {
                a.movbe32_mr_sib_disp(base, idx, disp, Reg::Rax);
            } else {
                a.bswap32(Reg::Rax);
                a.mov32_mr_sib_disp(base, idx, disp, Reg::Rax);
            }
        }
        StoreStubKind::PsqF32 { src, scalar } => {
            emit_load_fpr_bits(a, Reg::Rax, src, false);
            emit_ftz_conv_be(a);
            a.mov32_mr_sib_disp(base, idx, disp, Reg::Rax);
            if !scalar {
                emit_load_fpr_bits(a, Reg::Rax, src, true);
                emit_ftz_conv_be(a);
                a.mov32_mr_sib_disp(base, idx, disp + 4, Reg::Rax);
            }
        }
    }
}

/// Writes store payload directly to canonical RW `[base + phys_idx]`
/// (`base = Rdx`, `phys_idx = Rcx`). Uses `Rax`/`Rdx`/`Rcx`/`Xmm0` cleanly
/// (reloading `[rbp + ptr_field_off]` into `Rdx` after helpers that clobber `Rdx`!).
fn emit_store_payload_to_mem1(
    a: &mut Asm,
    mem1_base: Reg,
    phys_idx: Reg,
    ptr_field_off: i32,
    kind: StoreStubKind,
    slow_label: Label,
    has_movbe: bool,
) {
    match kind {
        StoreStubKind::Int { .. } | StoreStubKind::Stfd { .. } | StoreStubKind::Stfiwx { .. } => {
            emit_store_payload_to_buf(a, mem1_base, phys_idx, 0, kind, slow_label, has_movbe);
        }
        StoreStubKind::Stfs { src } => {
            // `Stfs` uses `Rdx` as temp during conversion, so reload base pointer right before store!
            emit_load_fpr_bits(a, Reg::Rax, src, false);
            a.mov64_rr(Reg::Rdx, Reg::Rax);
            a.add64_rr(Reg::Rdx, Reg::Rdx);
            let ok = a.label();
            a.jcc(Cc::E, ok);
            a.shr64_ri(Reg::Rdx, 53);
            a.cmp32_ri(Reg::Rdx, 896);
            a.jcc(Cc::Be, slow_label);
            a.bind(ok);
            a.mov64_rr(Reg::Rdx, Reg::Rax);
            a.shr64_ri(Reg::Rdx, 32);
            a.and32_ri(Reg::Rdx, 0xC000_0000);
            a.shr64_ri(Reg::Rax, 29);
            a.and32_ri(Reg::Rax, 0x3FFF_FFFF);
            a.or32_rr(Reg::Rax, Reg::Rdx);
            a.mov64_rm(mem1_base, Reg::Rbp, ptr_field_off);
            if has_movbe {
                a.movbe32_mr_sib_disp(mem1_base, phys_idx, 0, Reg::Rax);
            } else {
                a.bswap32(Reg::Rax);
                a.mov32_mr_sib_disp(mem1_base, phys_idx, 0, Reg::Rax);
            }
        }
        StoreStubKind::PsqF32 { src, scalar } => {
            emit_load_fpr_bits(a, Reg::Rax, src, false);
            emit_ftz_conv_be(a);
            a.mov64_rm(mem1_base, Reg::Rbp, ptr_field_off);
            a.mov32_mr_sib_disp(mem1_base, phys_idx, 0, Reg::Rax);
            if !scalar {
                emit_load_fpr_bits(a, Reg::Rax, src, true);
                emit_ftz_conv_be(a);
                a.mov64_rm(mem1_base, Reg::Rbp, ptr_field_off);
                a.mov32_mr_sib_disp(mem1_base, phys_idx, 4, Reg::Rax);
            }
        }
    }
}

/// Materializes deferred `FPSCR.FPRF` in a cold slow-exit stub after registers have
/// already been flushed to `Gekko::fpr` (clobbers `Rax`, `Rcx`, `Rdx`).
fn emit_cold_deferred_fprf(a: &mut Asm, f: u8, is_ps1: bool) {
    let off = i32::from(f) * 16 + if is_ps1 { 8 } else { 0 };
    a.mov64_rm(Reg::Rdx, Reg::Rbp, offset_of!(JitContext, fpr_ptr) as i32);
    a.mov64_rm(Reg::Rax, Reg::Rdx, off);
    emit_update_fprf_normal_or_zero_asm(a);
}

/// Updates `ctx.fpscr[FPRF]` from a guaranteed-normal-or-zero `f64` bit pattern in `rax`.
/// Uses ONLY `Rax`, `Rcx`, `Rdx`.
pub(crate) fn emit_update_fprf_normal_or_zero_asm(a: &mut Asm) {
    a.mov64_rr(Reg::Rcx, Reg::Rax);
    a.add64_rr(Reg::Rcx, Reg::Rcx); // CF = sign bit, ZF = (mag == 0)

    let is_zero = a.label();
    let done = a.label();
    a.jcc(Cc::E, is_zero);

    // Normal: PN (0x04) if sign==0 else NN (0x08).
    a.mov32_ri(Reg::Rdx, 0x04);
    a.mov32_ri(Reg::Rax, 0x08);
    a.cmov32(Cc::B, Reg::Rdx, Reg::Rax);
    a.jmp(done);

    a.bind(is_zero);
    // Zero: PZ (0x02) if sign==0 else NZ (0x12).
    a.mov32_ri(Reg::Rdx, 0x02);
    a.mov32_ri(Reg::Rax, 0x12);
    a.cmov32(Cc::B, Reg::Rdx, Reg::Rax);

    a.bind(done);
    a.shl32_ri(Reg::Rdx, fpscr_bits::FPRF_SHIFT as u8);
    a.mov32_rm(Reg::Rax, Reg::Rbp, offset_of!(JitContext, fpscr) as i32);
    a.and32_ri(Reg::Rax, !fpscr_bits::FPRF_MASK);
    a.or32_rr(Reg::Rax, Reg::Rdx);
    a.mov32_mr(Reg::Rbp, offset_of!(JitContext, fpscr) as i32, Reg::Rax);
}
