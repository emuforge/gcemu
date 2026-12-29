//! Self-contained `x86_64` + SSE2 machine-code emitter for the Gekko JIT.
//!
//! Handles REX prefixes, ModR/M, SIB (`rsp`/`r12`), zero-displacement `rbp`/`r13`
//! encoding, System V & Win64 ABI prologues, forward/backward branch fixups,
//! and in-place `jmp rel32` patching for 2-way static block chaining.

/// 64-bit / 32-bit `x86_64` general-purpose register (`0..=15`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
#[allow(dead_code)]
pub enum Reg {
    /// Accumulator / return value (`0`).
    Rax = 0,
    /// Counter / Win64 arg0 / shift count `cl` (`1`).
    Rcx = 1,
    /// Data / SysV arg2 / Win64 arg1 (`2`).
    Rdx = 2,
    /// Callee-saved scratch (`3`).
    Rbx = 3,
    /// Stack pointer (`4`).
    Rsp = 4,
    /// Callee-saved: pinned `&mut JitContext` (`5`).
    Rbp = 5,
    /// SysV arg1 / Win64 callee-saved (`6`).
    Rsi = 6,
    /// SysV arg0 / Win64 callee-saved (`7`).
    Rdi = 7,
    /// Scratch (`8`).
    R8 = 8,
    /// Scratch (`9`).
    R9 = 9,
    /// Scratch (`10`).
    R10 = 10,
    /// Scratch (`11`).
    R11 = 11,
    /// Callee-saved: pinned `Gekko::gpr` base (`12`).
    R12 = 12,
    /// Callee-saved: pinned `Bus::mem1` base (`13`).
    R13 = 13,
    /// Callee-saved: live `cycles` (`14`).
    R14 = 14,
    /// Callee-saved: live `limit` (`15`).
    R15 = 15,
}

impl Reg {
    #[inline(always)]
    const fn lo(self) -> u8 {
        (self as u8) & 7
    }

    #[inline(always)]
    const fn hi(self) -> u8 {
        ((self as u8) >> 3) & 1
    }
}

/// 128-bit SSE2 XMM register (`0..=15`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
#[allow(dead_code)]
pub enum Xmm {
    /// XMM0 (scratch).
    Xmm0 = 0,
    /// XMM1 (scratch).
    Xmm1 = 1,
    /// XMM2 (scratch).
    Xmm2 = 2,
    /// XMM3 (scratch).
    Xmm3 = 3,
    /// XMM4 (FPR cache).
    Xmm4 = 4,
    /// XMM5 (FPR cache).
    Xmm5 = 5,
    /// XMM6 (FPR cache; callee-saved on Win64).
    Xmm6 = 6,
    /// XMM7 (FPR cache; callee-saved on Win64).
    Xmm7 = 7,
    /// XMM8 (FPR cache; callee-saved on Win64).
    Xmm8 = 8,
    /// XMM9 (FPR cache; callee-saved on Win64).
    Xmm9 = 9,
    /// XMM10 (FPR cache; callee-saved on Win64).
    Xmm10 = 10,
    /// XMM11 (FPR cache; callee-saved on Win64).
    Xmm11 = 11,
    /// XMM12 (FPR cache; callee-saved on Win64).
    Xmm12 = 12,
    /// XMM13 (FPR cache; callee-saved on Win64).
    Xmm13 = 13,
    /// XMM14 (FPR cache; callee-saved on Win64).
    Xmm14 = 14,
    /// XMM15 (FPR cache; callee-saved on Win64).
    Xmm15 = 15,
}

impl Xmm {
    #[inline(always)]
    const fn lo(self) -> u8 {
        (self as u8) & 7
    }

    #[inline(always)]
    const fn hi(self) -> u8 {
        ((self as u8) >> 3) & 1
    }
}

/// `x86_64` condition codes for `jcc`, `setcc`, and `cmovcc`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
#[allow(dead_code)]
pub enum Cc {
    /// Below / unsigned `<` (`CF == 1`).
    B = 0x2,
    /// Above or equal / unsigned `>=` (`CF == 0`).
    Ae = 0x3,
    /// Equal (`ZF == 1`).
    E = 0x4,
    /// Not equal (`ZF == 0`).
    Ne = 0x5,
    /// Below or equal / unsigned `<=`.
    Be = 0x6,
    /// Above / unsigned `>`.
    A = 0x7,
    /// Sign negative (`SF == 1`).
    S = 0x8,
    /// Sign non-negative (`SF == 0`).
    Ns = 0x9,
    /// Parity / unordered FP (`PF == 1`).
    P = 0xA,
    /// Signed `<`.
    L = 0xC,
    /// Signed `>=`.
    Ge = 0xD,
    /// Signed `<=`.
    Le = 0xE,
    /// Signed `>`.
    G = 0xF,
}

/// Forward/backward branch label in [`Asm`].
#[derive(Clone, Copy, Debug)]
pub struct Label(usize);

/// Byte offset of a 5-byte `jmp rel32` or `call rel32` instruction eligible for block-link patching.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JmpPatch {
    /// Offset of the `0xE9` (`jmp`) or `0xE8` (`call`) opcode byte relative to the start of the block.
    pub offset: usize,
    /// Target guest PC for this branch exit.
    pub target_pc: u32,
    /// `true` for a 5-byte `call rel32` (`0xE8`), `false` for a 5-byte `jmp rel32` (`0xE9`).
    pub is_call: bool,
}

/// `x86_64` machine-code byte emitter with label fixups.
#[derive(Default)]
pub struct Asm {
    code: Vec<u8>,
    labels: Vec<Option<usize>>,
    fixups: Vec<(usize, usize)>,
}

#[allow(dead_code)]
impl Asm {
    /// Creates a new empty `x86_64` assembler buffer.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Clears emitted bytes and labels while preserving heap allocations.
    pub fn clear(&mut self) {
        self.code.clear();
        self.labels.clear();
        self.fixups.clear();
    }

    /// Current emitted length in bytes.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.code.len()
    }

    /// Returns `true` if no bytes have been emitted yet.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.code.is_empty()
    }

    /// Finalizes all pending label fixups and returns the emitted byte slice.
    pub fn finish(&mut self) -> &[u8] {
        for &(disp_pos, label_idx) in &self.fixups {
            let target = self.labels[label_idx].expect("unbound x64 label");
            let next_rip = disp_pos + 4;
            let rel = (target as isize - next_rip as isize) as i32;
            self.code[disp_pos..disp_pos + 4].copy_from_slice(&rel.to_le_bytes());
        }
        self.fixups.clear();
        &self.code
    }

    /// Allocates an unbound label.
    pub fn label(&mut self) -> Label {
        let id = self.labels.len();
        self.labels.push(None);
        Label(id)
    }

    /// Binds `label` to the current byte offset.
    pub fn bind(&mut self, label: Label) {
        self.labels[label.0] = Some(self.code.len());
    }

    /// Returns the bound byte offset of `label`.
    #[inline]
    #[must_use]
    pub fn label_offset(&self, label: Label) -> usize {
        self.labels[label.0].expect("unbound x64 label")
    }

    /// Encodes a 5-byte `jmp rel32` instruction jumping from `from` to `to`.
    ///
    /// Returns `None` if `to - (from + 5)` does not fit in an `i32`.
    #[must_use]
    pub fn encode_jmp_rel32(from: usize, to: usize) -> Option<[u8; 5]> {
        Self::encode_rel32_op(0xE9, from, to)
    }

    /// Encodes a 5-byte `call rel32` instruction calling `to` from `from`.
    ///
    /// Returns `None` if `to - (from + 5)` does not fit in an `i32`.
    #[must_use]
    pub fn encode_call_rel32(from: usize, to: usize) -> Option<[u8; 5]> {
        Self::encode_rel32_op(0xE8, from, to)
    }

    fn encode_rel32_op(op: u8, from: usize, to: usize) -> Option<[u8; 5]> {
        let next_rip = from.checked_add(5)?;
        let diff = (to as isize).checked_sub(next_rip as isize)?;
        let rel = i32::try_from(diff).ok()?;
        let b = rel.to_le_bytes();
        Some([op, b[0], b[1], b[2], b[3]])
    }

    #[inline(always)]
    fn push(&mut self, byte: u8) {
        self.code.push(byte);
    }

    #[inline(always)]
    fn push_u32(&mut self, v: u32) {
        self.code.extend_from_slice(&v.to_le_bytes());
    }

    #[inline(always)]
    fn push_u64(&mut self, v: u64) {
        self.code.extend_from_slice(&v.to_le_bytes());
    }

    #[inline(always)]
    fn rex(&mut self, w: u8, r: u8, x: u8, b: u8) {
        let byte = 0x40 | (w << 3) | (r << 2) | (x << 1) | b;
        if byte != 0x40 {
            self.push(byte);
        }
    }

    #[inline(always)]
    fn rex_force(&mut self, w: u8, r: u8, x: u8, b: u8) {
        self.push(0x40 | (w << 3) | (r << 2) | (x << 1) | b);
    }

    #[inline(always)]
    fn modrm_rr(&mut self, reg: u8, rm: u8) {
        self.push(0xC0 | ((reg & 7) << 3) | (rm & 7));
    }

    /// Emits ModR/M (+ optional SIB for rsp/r12 + displacement) for `[base + disp]`.
    fn modrm_mem(&mut self, reg: u8, base: Reg, disp: i32) {
        let b_lo = base.lo();
        let (mod_bits, disp_size) = if disp == 0 && b_lo != 5 {
            (0x00, 0)
        } else if (-128..=127).contains(&disp) {
            (0x40, 1)
        } else {
            (0x80, 4)
        };
        self.push(mod_bits | ((reg & 7) << 3) | b_lo);
        if b_lo == 4 {
            // SIB: scale=0, index=4 (none), base=4 (rsp/r12).
            self.push(0x24);
        }
        match disp_size {
            1 => self.push(disp as i8 as u8),
            4 => self.push_u32(disp as u32),
            _ => {}
        }
    }

    /// Emits ModR/M + SIB for `[base + idx * (1 << scale_shift) + disp]`.
    fn modrm_sib(&mut self, reg: u8, base: Reg, idx: Reg, scale_shift: u8, disp: i32) {
        debug_assert_ne!(idx, Reg::Rsp);
        let b_lo = base.lo();
        let (mod_bits, disp_size) = if disp == 0 && b_lo != 5 {
            (0x00, 0)
        } else if (-128..=127).contains(&disp) {
            (0x40, 1)
        } else {
            (0x80, 4)
        };
        self.push(mod_bits | ((reg & 7) << 3) | 4);
        self.push(((scale_shift & 3) << 6) | (idx.lo() << 3) | b_lo);
        match disp_size {
            1 => self.push(disp as i8 as u8),
            4 => self.push_u32(disp as u32),
            _ => {}
        }
    }

    // --- Stack & control flow ---

    pub fn push_r(&mut self, r: Reg) {
        if r.hi() != 0 {
            self.push(0x41);
        }
        self.push(0x50 + r.lo());
    }

    pub fn pop_r(&mut self, r: Reg) {
        if r.hi() != 0 {
            self.push(0x41);
        }
        self.push(0x58 + r.lo());
    }

    pub fn ret(&mut self) {
        self.push(0xC3);
    }

    /// `ret imm16` (pops return RIP via hardware RSB and adds `imm` bytes to RSP).
    pub fn ret_imm16(&mut self, imm: u16) {
        self.push(0xC2);
        self.push((imm & 0xFF) as u8);
        self.push((imm >> 8) as u8);
    }

    pub fn nop(&mut self) {
        self.push(0x90);
    }

    /// Pads with 1-byte `nop`s until `self.len() - start >= min_bytes`.
    pub fn pad_to_min_bytes(&mut self, start: usize, min_bytes: usize) {
        while self.code.len() - start < min_bytes {
            self.push(0x90);
        }
    }

    pub fn jmp(&mut self, label: Label) {
        self.push(0xE9);
        let pos = self.code.len();
        self.push_u32(0);
        self.fixups.push((pos, label.0));
    }

    /// Emits a 5-byte `jmp rel32` placeholder targeting `label` and returns the
    /// byte offset of the `0xE9` opcode for later patching via [`Self::encode_jmp_rel32`].
    pub fn jmp_patchable(&mut self, fallback: Label) -> usize {
        let start = self.code.len();
        self.jmp(fallback);
        start
    }

    /// Emits a 5-byte `call rel32` placeholder targeting `label` and returns the
    /// byte offset of the `0xE8` opcode for later patching via [`Self::encode_call_rel32`].
    pub fn call_patchable(&mut self, fallback: Label) -> usize {
        let start = self.code.len();
        self.push(0xE8);
        let pos = self.code.len();
        self.push_u32(0);
        self.fixups.push((pos, fallback.0));
        start
    }

    pub fn jcc(&mut self, cc: Cc, label: Label) {
        self.push(0x0F);
        self.push(0x80 | (cc as u8));
        let pos = self.code.len();
        self.push_u32(0);
        self.fixups.push((pos, label.0));
    }

    pub fn jmp_r(&mut self, r: Reg) {
        self.rex(0, 0, 0, r.hi());
        self.push(0xFF);
        self.modrm_rr(4, r.lo());
    }

    pub fn jmp_m(&mut self, base: Reg, disp: i32) {
        self.rex(0, 0, 0, base.hi());
        self.push(0xFF);
        self.modrm_mem(4, base, disp);
    }

    /// `call qword ptr [base + disp]`
    pub fn call_m(&mut self, base: Reg, disp: i32) {
        self.rex(0, 0, 0, base.hi());
        self.push(0xFF);
        self.modrm_mem(2, base, disp);
    }

    // --- Data movement ---

    pub fn mov32_rr(&mut self, dst: Reg, src: Reg) {
        self.rex(0, src.hi(), 0, dst.hi());
        self.push(0x89);
        self.modrm_rr(src.lo(), dst.lo());
    }

    pub fn mov64_rr(&mut self, dst: Reg, src: Reg) {
        self.rex(1, src.hi(), 0, dst.hi());
        self.push(0x89);
        self.modrm_rr(src.lo(), dst.lo());
    }

    pub fn mov32_ri(&mut self, dst: Reg, imm: u32) {
        if imm == 0 {
            self.xor32_rr(dst, dst);
            return;
        }
        self.rex(0, 0, 0, dst.hi());
        self.push(0xB8 + dst.lo());
        self.push_u32(imm);
    }

    #[allow(dead_code)]
    pub fn mov64_ri(&mut self, dst: Reg, imm: u64) {
        self.rex(1, 0, 0, dst.hi());
        self.push(0xB8 + dst.lo());
        self.push_u64(imm);
    }

    pub fn mov32_rm(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.rex(0, dst.hi(), 0, base.hi());
        self.push(0x8B);
        self.modrm_mem(dst.lo(), base, disp);
    }

    pub fn mov32_mr(&mut self, base: Reg, disp: i32, src: Reg) {
        self.rex(0, src.hi(), 0, base.hi());
        self.push(0x89);
        self.modrm_mem(src.lo(), base, disp);
    }

    pub fn mov32_mi(&mut self, base: Reg, disp: i32, imm: u32) {
        self.rex(0, 0, 0, base.hi());
        self.push(0xC7);
        self.modrm_mem(0, base, disp);
        self.push_u32(imm);
    }

    pub fn mov64_rm(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.rex(1, dst.hi(), 0, base.hi());
        self.push(0x8B);
        self.modrm_mem(dst.lo(), base, disp);
    }

    pub fn mov64_mr(&mut self, base: Reg, disp: i32, src: Reg) {
        self.rex(1, src.hi(), 0, base.hi());
        self.push(0x89);
        self.modrm_mem(src.lo(), base, disp);
    }

    /// `mov byte ptr [base + disp], r8`
    pub fn mov8_mr(&mut self, base: Reg, disp: i32, src: Reg) {
        if (src as u8) >= 4 || base.hi() != 0 {
            self.rex_force(0, src.hi(), 0, base.hi());
        }
        self.push(0x88);
        self.modrm_mem(src.lo(), base, disp);
    }

    /// `mov byte ptr [base + disp], imm8`
    pub fn mov8_mi(&mut self, base: Reg, disp: i32, imm: u8) {
        self.rex(0, 0, 0, base.hi());
        self.push(0xC6);
        self.modrm_mem(0, base, disp);
        self.push(imm);
    }

    /// `movzx r32, byte ptr [base + disp]`
    pub fn movzx8_rm(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.rex(0, dst.hi(), 0, base.hi());
        self.push(0x0F);
        self.push(0xB6);
        self.modrm_mem(dst.lo(), base, disp);
    }

    /// `test byte ptr [base + disp], imm8`
    pub fn test8_mi(&mut self, base: Reg, disp: i32, imm: u8) {
        self.rex(0, 0, 0, base.hi());
        self.push(0xF6);
        self.modrm_mem(0, base, disp);
        self.push(imm);
    }

    /// `lea r32, [base + disp]` (zero-extends result to 64-bit; does not modify flags).
    pub fn lea32_rm(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.rex(0, dst.hi(), 0, base.hi());
        self.push(0x8D);
        self.modrm_mem(dst.lo(), base, disp);
    }

    /// `lea r32, [base + idx + disp]` (zero-extends result to 64-bit; does not modify flags).
    pub fn lea32_sib(&mut self, dst: Reg, base: Reg, idx: Reg, disp: i32) {
        self.rex(0, dst.hi(), idx.hi(), base.hi());
        self.push(0x8D);
        self.modrm_sib(dst.lo(), base, idx, 0, disp);
    }

    /// `movbe r32, dword ptr [base + idx + disp]` (big-endian 32-bit load, zero-extends to 64-bit).
    pub fn movbe32_rm_sib_disp(&mut self, dst: Reg, base: Reg, idx: Reg, disp: i32) {
        self.rex(0, dst.hi(), idx.hi(), base.hi());
        self.push(0x0F);
        self.push(0x38);
        self.push(0xF0);
        self.modrm_sib(dst.lo(), base, idx, 0, disp);
    }

    /// `movbe r64, qword ptr [base + idx + disp]` (big-endian 64-bit load).
    pub fn movbe64_rm_sib_disp(&mut self, dst: Reg, base: Reg, idx: Reg, disp: i32) {
        self.rex(1, dst.hi(), idx.hi(), base.hi());
        self.push(0x0F);
        self.push(0x38);
        self.push(0xF0);
        self.modrm_sib(dst.lo(), base, idx, 0, disp);
    }

    /// `movbe word ptr [base + idx + disp], r16` (big-endian 16-bit store; does not clobber `src`).
    pub fn movbe16_mr_sib_disp(&mut self, base: Reg, idx: Reg, disp: i32, src: Reg) {
        self.push(0x66);
        self.rex(0, src.hi(), idx.hi(), base.hi());
        self.push(0x0F);
        self.push(0x38);
        self.push(0xF1);
        self.modrm_sib(src.lo(), base, idx, 0, disp);
    }

    /// `movbe dword ptr [base + idx + disp], r32` (big-endian 32-bit store; does not clobber `src`).
    pub fn movbe32_mr_sib_disp(&mut self, base: Reg, idx: Reg, disp: i32, src: Reg) {
        self.rex(0, src.hi(), idx.hi(), base.hi());
        self.push(0x0F);
        self.push(0x38);
        self.push(0xF1);
        self.modrm_sib(src.lo(), base, idx, 0, disp);
    }

    /// `movbe qword ptr [base + idx + disp], r64` (big-endian 64-bit store; does not clobber `src`).
    pub fn movbe64_mr_sib_disp(&mut self, base: Reg, idx: Reg, disp: i32, src: Reg) {
        self.rex(1, src.hi(), idx.hi(), base.hi());
        self.push(0x0F);
        self.push(0x38);
        self.push(0xF1);
        self.modrm_sib(src.lo(), base, idx, 0, disp);
    }

    /// `movzx r32, byte ptr [base + idx]`
    pub fn movzx8_rm_sib(&mut self, dst: Reg, base: Reg, idx: Reg) {
        self.rex(0, dst.hi(), idx.hi(), base.hi());
        self.push(0x0F);
        self.push(0xB6);
        self.modrm_sib(dst.lo(), base, idx, 0, 0);
    }

    /// `movzx r32, byte ptr [base + idx + disp]`
    pub fn movzx8_rm_sib_disp(&mut self, dst: Reg, base: Reg, idx: Reg, disp: i32) {
        self.rex(0, dst.hi(), idx.hi(), base.hi());
        self.push(0x0F);
        self.push(0xB6);
        self.modrm_sib(dst.lo(), base, idx, 0, disp);
    }

    /// `movsx r32, byte ptr [base + idx + disp]`
    pub fn movsx8_rm_sib_disp(&mut self, dst: Reg, base: Reg, idx: Reg, disp: i32) {
        self.rex(0, dst.hi(), idx.hi(), base.hi());
        self.push(0x0F);
        self.push(0xBE);
        self.modrm_sib(dst.lo(), base, idx, 0, disp);
    }

    /// `movzx r32, word ptr [base + idx]`
    pub fn movzx16_rm_sib(&mut self, dst: Reg, base: Reg, idx: Reg) {
        self.rex(0, dst.hi(), idx.hi(), base.hi());
        self.push(0x0F);
        self.push(0xB7);
        self.modrm_sib(dst.lo(), base, idx, 0, 0);
    }

    /// `movzx r32, word ptr [base + idx + disp]`
    pub fn movzx16_rm_sib_disp(&mut self, dst: Reg, base: Reg, idx: Reg, disp: i32) {
        self.rex(0, dst.hi(), idx.hi(), base.hi());
        self.push(0x0F);
        self.push(0xB7);
        self.modrm_sib(dst.lo(), base, idx, 0, disp);
    }

    /// `mov r32, dword ptr [base + idx * 4 + disp]`
    pub fn mov32_rm_sib_scale4_disp(&mut self, dst: Reg, base: Reg, idx: Reg, disp: i32) {
        self.rex(0, dst.hi(), idx.hi(), base.hi());
        self.push(0x8B);
        self.modrm_sib(dst.lo(), base, idx, 2, disp);
    }

    /// `mov r32, dword ptr [base + idx * 8 + disp]`
    pub fn mov32_rm_sib_scale8_disp(&mut self, dst: Reg, base: Reg, idx: Reg, disp: i32) {
        self.rex(0, dst.hi(), idx.hi(), base.hi());
        self.push(0x8B);
        self.modrm_sib(dst.lo(), base, idx, 3, disp);
    }

    /// `mov r64, qword ptr [base + idx * 8 + disp]`
    pub fn mov64_rm_sib_scale8_disp(&mut self, dst: Reg, base: Reg, idx: Reg, disp: i32) {
        self.rex(1, dst.hi(), idx.hi(), base.hi());
        self.push(0x8B);
        self.modrm_sib(dst.lo(), base, idx, 3, disp);
    }

    /// `mov r32, dword ptr [base + idx]`
    pub fn mov32_rm_sib(&mut self, dst: Reg, base: Reg, idx: Reg) {
        self.rex(0, dst.hi(), idx.hi(), base.hi());
        self.push(0x8B);
        self.modrm_sib(dst.lo(), base, idx, 0, 0);
    }

    /// `mov r64, qword ptr [base + idx]`
    pub fn mov64_rm_sib(&mut self, dst: Reg, base: Reg, idx: Reg) {
        self.rex(1, dst.hi(), idx.hi(), base.hi());
        self.push(0x8B);
        self.modrm_sib(dst.lo(), base, idx, 0, 0);
    }

    /// `mov r64, qword ptr [base + idx + disp]`
    pub fn mov64_rm_sib_disp(&mut self, dst: Reg, base: Reg, idx: Reg, disp: i32) {
        self.rex(1, dst.hi(), idx.hi(), base.hi());
        self.push(0x8B);
        self.modrm_sib(dst.lo(), base, idx, 0, disp);
    }

    /// `mov r64, qword ptr [base + idx * 8]`
    pub fn mov64_rm_sib_scale8(&mut self, dst: Reg, base: Reg, idx: Reg) {
        self.rex(1, dst.hi(), idx.hi(), base.hi());
        self.push(0x8B);
        self.modrm_sib(dst.lo(), base, idx, 3, 0);
    }

    /// `mov r32, dword ptr [base + idx + disp]`
    pub fn mov32_rm_sib_disp(&mut self, dst: Reg, base: Reg, idx: Reg, disp: i32) {
        self.rex(0, dst.hi(), idx.hi(), base.hi());
        self.push(0x8B);
        self.modrm_sib(dst.lo(), base, idx, 0, disp);
    }

    /// `mov dword ptr [base + idx + disp], r32`
    pub fn mov32_mr_sib_disp(&mut self, base: Reg, idx: Reg, disp: i32, src: Reg) {
        self.rex(0, src.hi(), idx.hi(), base.hi());
        self.push(0x89);
        self.modrm_sib(src.lo(), base, idx, 0, disp);
    }

    /// `mov byte ptr [base + idx + disp], r8`
    pub fn mov8_mr_sib_disp(&mut self, base: Reg, idx: Reg, disp: i32, src: Reg) {
        if (src as u8) >= 4 || base.hi() != 0 || idx.hi() != 0 {
            self.rex_force(0, src.hi(), idx.hi(), base.hi());
        }
        self.push(0x88);
        self.modrm_sib(src.lo(), base, idx, 0, disp);
    }

    /// `mov word ptr [base + idx + disp], r16`
    pub fn mov16_mr_sib_disp(&mut self, base: Reg, idx: Reg, disp: i32, src: Reg) {
        self.push(0x66);
        self.rex(0, src.hi(), idx.hi(), base.hi());
        self.push(0x89);
        self.modrm_sib(src.lo(), base, idx, 0, disp);
    }

    /// `mov qword ptr [base + idx], r64`
    pub fn mov64_mr_sib(&mut self, base: Reg, idx: Reg, src: Reg) {
        self.rex(1, src.hi(), idx.hi(), base.hi());
        self.push(0x89);
        self.modrm_sib(src.lo(), base, idx, 0, 0);
    }

    /// `mov qword ptr [base + idx + disp], r64`
    pub fn mov64_mr_sib_disp(&mut self, base: Reg, idx: Reg, disp: i32, src: Reg) {
        self.rex(1, src.hi(), idx.hi(), base.hi());
        self.push(0x89);
        self.modrm_sib(src.lo(), base, idx, 0, disp);
    }

    /// `mov byte ptr [base + idx], r8`
    pub fn mov8_mr_sib(&mut self, base: Reg, idx: Reg, src: Reg) {
        if (src as u8) >= 4 || base.hi() != 0 || idx.hi() != 0 {
            self.rex_force(0, src.hi(), idx.hi(), base.hi());
        }
        self.push(0x88);
        self.modrm_sib(src.lo(), base, idx, 0, 0);
    }

    /// `mov word ptr [base + idx], r16`
    pub fn mov16_mr_sib(&mut self, base: Reg, idx: Reg, src: Reg) {
        self.push(0x66);
        self.rex(0, src.hi(), idx.hi(), base.hi());
        self.push(0x89);
        self.modrm_sib(src.lo(), base, idx, 0, 0);
    }

    /// `mov dword ptr [base + idx], r32`
    pub fn mov32_mr_sib(&mut self, base: Reg, idx: Reg, src: Reg) {
        self.rex(0, src.hi(), idx.hi(), base.hi());
        self.push(0x89);
        self.modrm_sib(src.lo(), base, idx, 0, 0);
    }

    pub fn movsx8_rr(&mut self, dst: Reg, src: Reg) {
        if (src as u8) >= 4 || dst.hi() != 0 {
            self.rex_force(0, dst.hi(), 0, src.hi());
        }
        self.push(0x0F);
        self.push(0xBE);
        self.modrm_rr(dst.lo(), src.lo());
    }

    pub fn movsx16_rr(&mut self, dst: Reg, src: Reg) {
        self.rex(0, dst.hi(), 0, src.hi());
        self.push(0x0F);
        self.push(0xBF);
        self.modrm_rr(dst.lo(), src.lo());
    }

    pub fn bswap32(&mut self, r: Reg) {
        self.rex(0, 0, 0, r.hi());
        self.push(0x0F);
        self.push(0xC8 + r.lo());
    }

    pub fn bswap64(&mut self, r: Reg) {
        self.rex(1, 0, 0, r.hi());
        self.push(0x0F);
        self.push(0xC8 + r.lo());
    }

    /// `rol r16, 8` (16-bit big-endian byte swap).
    pub fn rol16_8(&mut self, r: Reg) {
        self.push(0x66);
        self.rex(0, 0, 0, r.hi());
        self.push(0xC1);
        self.modrm_rr(0, r.lo());
        self.push(8);
    }

    // --- Integer ALU ---

    pub fn add32_rr(&mut self, dst: Reg, src: Reg) {
        self.rex(0, src.hi(), 0, dst.hi());
        self.push(0x01);
        self.modrm_rr(src.lo(), dst.lo());
    }

    pub fn add32_ri(&mut self, dst: Reg, imm: i32) {
        self.rex(0, 0, 0, dst.hi());
        if (-128..=127).contains(&imm) {
            self.push(0x83);
            self.modrm_rr(0, dst.lo());
            self.push(imm as i8 as u8);
        } else {
            self.push(0x81);
            self.modrm_rr(0, dst.lo());
            self.push_u32(imm as u32);
        }
    }

    pub fn add64_ri(&mut self, dst: Reg, imm: i32) {
        self.rex(1, 0, 0, dst.hi());
        if (-128..=127).contains(&imm) {
            self.push(0x83);
            self.modrm_rr(0, dst.lo());
            self.push(imm as i8 as u8);
        } else {
            self.push(0x81);
            self.modrm_rr(0, dst.lo());
            self.push_u32(imm as u32);
        }
    }

    pub fn add64_rr(&mut self, dst: Reg, src: Reg) {
        self.rex(1, src.hi(), 0, dst.hi());
        self.push(0x01);
        self.modrm_rr(src.lo(), dst.lo());
    }

    pub fn or64_rr(&mut self, dst: Reg, src: Reg) {
        self.rex(1, src.hi(), 0, dst.hi());
        self.push(0x09);
        self.modrm_rr(src.lo(), dst.lo());
    }

    pub fn xor64_rr(&mut self, dst: Reg, src: Reg) {
        self.rex(1, src.hi(), 0, dst.hi());
        self.push(0x31);
        self.modrm_rr(src.lo(), dst.lo());
    }

    pub fn and64_rr(&mut self, dst: Reg, src: Reg) {
        self.rex(1, src.hi(), 0, dst.hi());
        self.push(0x21);
        self.modrm_rr(src.lo(), dst.lo());
    }

    pub fn sub32_rr(&mut self, dst: Reg, src: Reg) {
        self.rex(0, src.hi(), 0, dst.hi());
        self.push(0x29);
        self.modrm_rr(src.lo(), dst.lo());
    }

    pub fn sub32_ri(&mut self, dst: Reg, imm: i32) {
        self.rex(0, 0, 0, dst.hi());
        if (-128..=127).contains(&imm) {
            self.push(0x83);
            self.modrm_rr(5, dst.lo());
            self.push(imm as i8 as u8);
        } else {
            self.push(0x81);
            self.modrm_rr(5, dst.lo());
            self.push_u32(imm as u32);
        }
    }

    pub fn sub64_rr(&mut self, dst: Reg, src: Reg) {
        self.rex(1, src.hi(), 0, dst.hi());
        self.push(0x29);
        self.modrm_rr(src.lo(), dst.lo());
    }

    /// `add r64, qword ptr [base + disp]`
    pub fn add64_rm(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.rex(1, dst.hi(), 0, base.hi());
        self.push(0x03);
        self.modrm_mem(dst.lo(), base, disp);
    }

    /// `sub r64, qword ptr [base + disp]`
    pub fn sub64_rm(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.rex(1, dst.hi(), 0, base.hi());
        self.push(0x2B);
        self.modrm_mem(dst.lo(), base, disp);
    }

    /// Unsigned 128-by-64 division `rdx:rax / src` -> quotient in `rax`, remainder in `rdx`.
    /// Unsigned 64-bit multiply: `rdx:rax = rax * src`.
    pub fn mul64_rdx_rax(&mut self, src: Reg) {
        self.rex(1, 0, 0, src.hi());
        self.push(0xF7);
        self.modrm_rr(4, src.lo());
    }

    pub fn div64_rdx_rax(&mut self, src: Reg) {
        self.rex(1, 0, 0, src.hi());
        self.push(0xF7);
        self.modrm_rr(6, src.lo());
    }

    /// `imul r64, r64, imm32` (64-bit signed immediate multiply).
    pub fn imul64_rri(&mut self, dst: Reg, src: Reg, imm: i32) {
        self.rex(1, dst.hi(), 0, src.hi());
        if (-128..=127).contains(&imm) {
            self.push(0x6B);
            self.modrm_rr(dst.lo(), src.lo());
            self.push(imm as i8 as u8);
        } else {
            self.push(0x69);
            self.modrm_rr(dst.lo(), src.lo());
            self.push_u32(imm as u32);
        }
    }

    /// `bt r64, r64` (copies bit `bit_idx & 63` of `val` into `CF`).
    pub fn bt64_rr(&mut self, val: Reg, bit_idx: Reg) {
        self.rex(1, bit_idx.hi(), 0, val.hi());
        self.push(0x0F);
        self.push(0xA3);
        self.modrm_rr(bit_idx.lo(), val.lo());
    }

    pub fn sub64_ri(&mut self, dst: Reg, imm: i32) {
        self.rex(1, 0, 0, dst.hi());
        if (-128..=127).contains(&imm) {
            self.push(0x83);
            self.modrm_rr(5, dst.lo());
            self.push(imm as i8 as u8);
        } else {
            self.push(0x81);
            self.modrm_rr(5, dst.lo());
            self.push_u32(imm as u32);
        }
    }

    pub fn adc32_rr(&mut self, dst: Reg, src: Reg) {
        self.rex(0, src.hi(), 0, dst.hi());
        self.push(0x11);
        self.modrm_rr(src.lo(), dst.lo());
    }

    pub fn imul32_rr(&mut self, dst: Reg, src: Reg) {
        self.rex(0, dst.hi(), 0, src.hi());
        self.push(0x0F);
        self.push(0xAF);
        self.modrm_rr(dst.lo(), src.lo());
    }

    pub fn imul32_rri(&mut self, dst: Reg, src: Reg, imm: i32) {
        self.rex(0, dst.hi(), 0, src.hi());
        if (-128..=127).contains(&imm) {
            self.push(0x6B);
            self.modrm_rr(dst.lo(), src.lo());
            self.push(imm as i8 as u8);
        } else {
            self.push(0x69);
            self.modrm_rr(dst.lo(), src.lo());
            self.push_u32(imm as u32);
        }
    }

    /// `imul r32` -> signed 32x32 -> `edx:eax`.
    pub fn imul32_edx_eax(&mut self, src: Reg) {
        self.rex(0, 0, 0, src.hi());
        self.push(0xF7);
        self.modrm_rr(5, src.lo());
    }

    /// `mul r32` -> unsigned 32x32 -> `edx:eax`.
    pub fn mul32_edx_eax(&mut self, src: Reg) {
        self.rex(0, 0, 0, src.hi());
        self.push(0xF7);
        self.modrm_rr(4, src.lo());
    }

    /// `cdq` -> sign-extend `eax` into `edx:eax`.
    pub fn cdq(&mut self) {
        self.push(0x99);
    }

    /// `idiv r32` -> signed `edx:eax / src`, quotient in `eax`, remainder in `edx`.
    pub fn idiv32_edx_eax(&mut self, src: Reg) {
        self.rex(0, 0, 0, src.hi());
        self.push(0xF7);
        self.modrm_rr(7, src.lo());
    }

    /// `div r32` -> unsigned `edx:eax / src`, quotient in `eax`, remainder in `edx`.
    pub fn div32_edx_eax(&mut self, src: Reg) {
        self.rex(0, 0, 0, src.hi());
        self.push(0xF7);
        self.modrm_rr(6, src.lo());
    }

    /// `inc dword ptr [base + disp]`
    pub fn inc32_m(&mut self, base: Reg, disp: i32) {
        self.rex(0, 0, 0, base.hi());
        self.push(0xFF);
        self.modrm_mem(0, base, disp);
    }

    /// `dec dword ptr [base + disp]` (sets ZF=1 iff result is 0; preserves CF)
    pub fn dec32_m(&mut self, base: Reg, disp: i32) {
        self.rex(0, 0, 0, base.hi());
        self.push(0xFF);
        self.modrm_mem(1, base, disp);
    }

    pub fn neg32(&mut self, r: Reg) {
        self.rex(0, 0, 0, r.hi());
        self.push(0xF7);
        self.modrm_rr(3, r.lo());
    }

    pub fn not32(&mut self, r: Reg) {
        self.rex(0, 0, 0, r.hi());
        self.push(0xF7);
        self.modrm_rr(2, r.lo());
    }

    pub fn and32_rr(&mut self, dst: Reg, src: Reg) {
        self.rex(0, src.hi(), 0, dst.hi());
        self.push(0x21);
        self.modrm_rr(src.lo(), dst.lo());
    }

    pub fn and32_ri(&mut self, dst: Reg, imm: u32) {
        self.rex(0, 0, 0, dst.hi());
        if (imm as i32) >= -128 && (imm as i32) <= 127 {
            self.push(0x83);
            self.modrm_rr(4, dst.lo());
            self.push(imm as u8);
        } else {
            self.push(0x81);
            self.modrm_rr(4, dst.lo());
            self.push_u32(imm);
        }
    }

    pub fn or32_rr(&mut self, dst: Reg, src: Reg) {
        self.rex(0, src.hi(), 0, dst.hi());
        self.push(0x09);
        self.modrm_rr(src.lo(), dst.lo());
    }

    pub fn or32_ri(&mut self, dst: Reg, imm: u32) {
        self.rex(0, 0, 0, dst.hi());
        if (imm as i32) >= -128 && (imm as i32) <= 127 {
            self.push(0x83);
            self.modrm_rr(1, dst.lo());
            self.push(imm as u8);
        } else {
            self.push(0x81);
            self.modrm_rr(1, dst.lo());
            self.push_u32(imm);
        }
    }

    pub fn xor32_rr(&mut self, dst: Reg, src: Reg) {
        self.rex(0, src.hi(), 0, dst.hi());
        self.push(0x31);
        self.modrm_rr(src.lo(), dst.lo());
    }

    pub fn xor32_rm(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.rex(0, dst.hi(), 0, base.hi());
        self.push(0x33);
        self.modrm_mem(dst.lo(), base, disp);
    }

    pub fn xor32_ri(&mut self, dst: Reg, imm: u32) {
        self.rex(0, 0, 0, dst.hi());
        if (imm as i32) >= -128 && (imm as i32) <= 127 {
            self.push(0x83);
            self.modrm_rr(6, dst.lo());
            self.push(imm as u8);
        } else {
            self.push(0x81);
            self.modrm_rr(6, dst.lo());
            self.push_u32(imm);
        }
    }

    pub fn shl32_ri(&mut self, dst: Reg, imm: u8) {
        if imm == 0 {
            return;
        }
        self.rex(0, 0, 0, dst.hi());
        self.push(0xC1);
        self.modrm_rr(4, dst.lo());
        self.push(imm);
    }

    pub fn shr32_ri(&mut self, dst: Reg, imm: u8) {
        if imm == 0 {
            return;
        }
        self.rex(0, 0, 0, dst.hi());
        self.push(0xC1);
        self.modrm_rr(5, dst.lo());
        self.push(imm);
    }

    pub fn sar32_ri(&mut self, dst: Reg, imm: u8) {
        if imm == 0 {
            return;
        }
        self.rex(0, 0, 0, dst.hi());
        self.push(0xC1);
        self.modrm_rr(7, dst.lo());
        self.push(imm);
    }

    pub fn rol32_ri(&mut self, dst: Reg, imm: u8) {
        if imm == 0 {
            return;
        }
        self.rex(0, 0, 0, dst.hi());
        self.push(0xC1);
        self.modrm_rr(0, dst.lo());
        self.push(imm);
    }

    pub fn shl32_cl(&mut self, dst: Reg) {
        self.rex(0, 0, 0, dst.hi());
        self.push(0xD3);
        self.modrm_rr(4, dst.lo());
    }

    pub fn shr32_cl(&mut self, dst: Reg) {
        self.rex(0, 0, 0, dst.hi());
        self.push(0xD3);
        self.modrm_rr(5, dst.lo());
    }

    pub fn sar32_cl(&mut self, dst: Reg) {
        self.rex(0, 0, 0, dst.hi());
        self.push(0xD3);
        self.modrm_rr(7, dst.lo());
    }

    pub fn rol32_cl(&mut self, dst: Reg) {
        self.rex(0, 0, 0, dst.hi());
        self.push(0xD3);
        self.modrm_rr(0, dst.lo());
    }

    pub fn shl64_ri(&mut self, dst: Reg, imm: u8) {
        if imm == 0 {
            return;
        }
        self.rex(1, 0, 0, dst.hi());
        self.push(0xC1);
        self.modrm_rr(4, dst.lo());
        self.push(imm);
    }

    pub fn ror64_ri(&mut self, dst: Reg, imm: u8) {
        if imm == 0 {
            return;
        }
        self.rex(1, 0, 0, dst.hi());
        self.push(0xC1);
        self.modrm_rr(1, dst.lo());
        self.push(imm);
    }

    pub fn shr64_ri(&mut self, dst: Reg, imm: u8) {
        if imm == 0 {
            return;
        }
        self.rex(1, 0, 0, dst.hi());
        self.push(0xC1);
        self.modrm_rr(5, dst.lo());
        self.push(imm);
    }

    /// `bsr r32, r32` (bit scan reverse; sets ZF if src == 0).
    pub fn bsr32(&mut self, dst: Reg, src: Reg) {
        self.rex(0, dst.hi(), 0, src.hi());
        self.push(0x0F);
        self.push(0xBD);
        self.modrm_rr(dst.lo(), src.lo());
    }

    // --- Compare / test / conditional ops ---

    pub fn cmp32_rr(&mut self, a: Reg, b: Reg) {
        self.rex(0, b.hi(), 0, a.hi());
        self.push(0x39);
        self.modrm_rr(b.lo(), a.lo());
    }

    pub fn cmp32_ri(&mut self, a: Reg, imm: i32) {
        self.rex(0, 0, 0, a.hi());
        if (-128..=127).contains(&imm) {
            self.push(0x83);
            self.modrm_rr(7, a.lo());
            self.push(imm as i8 as u8);
        } else {
            self.push(0x81);
            self.modrm_rr(7, a.lo());
            self.push_u32(imm as u32);
        }
    }

    pub fn cmp32_mr(&mut self, base: Reg, disp: i32, r: Reg) {
        self.rex(0, r.hi(), 0, base.hi());
        self.push(0x39);
        self.modrm_mem(r.lo(), base, disp);
    }

    /// `cmp qword ptr [base + disp], r64`
    pub fn cmp64_mr(&mut self, base: Reg, disp: i32, r: Reg) {
        self.rex(1, r.hi(), 0, base.hi());
        self.push(0x39);
        self.modrm_mem(r.lo(), base, disp);
    }

    /// `cmp r64, qword ptr [base + disp]`
    pub fn cmp64_rm(&mut self, r: Reg, base: Reg, disp: i32) {
        self.rex(1, r.hi(), 0, base.hi());
        self.push(0x3B);
        self.modrm_mem(r.lo(), base, disp);
    }

    pub fn cmp64_rr(&mut self, a: Reg, b: Reg) {
        self.rex(1, b.hi(), 0, a.hi());
        self.push(0x39);
        self.modrm_rr(b.lo(), a.lo());
    }

    /// `cmp r64, sign_ext(imm32)`
    pub fn cmp64_ri(&mut self, r: Reg, imm: i32) {
        self.rex(1, 0, 0, r.hi());
        if (-128..=127).contains(&imm) {
            self.push(0x83);
            self.modrm_rr(7, r.lo());
            self.push(imm as i8 as u8);
        } else {
            self.push(0x81);
            self.modrm_rr(7, r.lo());
            self.push_u32(imm as u32);
        }
    }

    /// `cmp dword ptr [base + disp], imm32`
    pub fn cmp32_mi(&mut self, base: Reg, disp: i32, imm: i32) {
        self.rex(0, 0, 0, base.hi());
        if (-128..=127).contains(&imm) {
            self.push(0x83);
            self.modrm_mem(7, base, disp);
            self.push(imm as i8 as u8);
        } else {
            self.push(0x81);
            self.modrm_mem(7, base, disp);
            self.push_u32(imm as u32);
        }
    }

    pub fn test32_rr(&mut self, a: Reg, b: Reg) {
        self.rex(0, b.hi(), 0, a.hi());
        self.push(0x85);
        self.modrm_rr(b.lo(), a.lo());
    }

    pub fn test32_ri(&mut self, a: Reg, imm: u32) {
        self.rex(0, 0, 0, a.hi());
        self.push(0xF7);
        self.modrm_rr(0, a.lo());
        self.push_u32(imm);
    }

    pub fn setcc(&mut self, cc: Cc, dst: Reg) {
        if (dst as u8) >= 4 {
            self.rex_force(0, 0, 0, dst.hi());
        }
        self.push(0x0F);
        self.push(0x90 | (cc as u8));
        self.modrm_rr(0, dst.lo());
    }

    pub fn cmov32(&mut self, cc: Cc, dst: Reg, src: Reg) {
        self.rex(0, dst.hi(), 0, src.hi());
        self.push(0x0F);
        self.push(0x40 | (cc as u8));
        self.modrm_rr(dst.lo(), src.lo());
    }

    // --- SSE2 scalar & 2x64-bit Paired Singles instructions ---

    pub fn movapd_rr(&mut self, dst: Xmm, src: Xmm) {
        self.push(0x66);
        self.rex(0, dst.hi(), 0, src.hi());
        self.push(0x0F);
        self.push(0x28);
        self.modrm_rr(dst.lo(), src.lo());
    }

    pub fn movsd_rr(&mut self, dst: Xmm, src: Xmm) {
        self.push(0xF2);
        self.rex(0, dst.hi(), 0, src.hi());
        self.push(0x0F);
        self.push(0x10);
        self.modrm_rr(dst.lo(), src.lo());
    }

    pub fn movsd_xm(&mut self, dst: Xmm, base: Reg, disp: i32) {
        self.push(0xF2);
        self.rex(0, dst.hi(), 0, base.hi());
        self.push(0x0F);
        self.push(0x10);
        self.modrm_mem(dst.lo(), base, disp);
    }

    pub fn movsd_mx(&mut self, base: Reg, disp: i32, src: Xmm) {
        self.push(0xF2);
        self.rex(0, src.hi(), 0, base.hi());
        self.push(0x0F);
        self.push(0x11);
        self.modrm_mem(src.lo(), base, disp);
    }

    pub fn movupd_xm(&mut self, dst: Xmm, base: Reg, disp: i32) {
        self.push(0x66);
        self.rex(0, dst.hi(), 0, base.hi());
        self.push(0x0F);
        self.push(0x10);
        self.modrm_mem(dst.lo(), base, disp);
    }

    pub fn movupd_mx(&mut self, base: Reg, disp: i32, src: Xmm) {
        self.push(0x66);
        self.rex(0, src.hi(), 0, base.hi());
        self.push(0x0F);
        self.push(0x11);
        self.modrm_mem(src.lo(), base, disp);
    }

    pub fn movups_xm(&mut self, dst: Xmm, base: Reg, disp: i32) {
        self.rex(0, dst.hi(), 0, base.hi());
        self.push(0x0F);
        self.push(0x10);
        self.modrm_mem(dst.lo(), base, disp);
    }

    pub fn movups_mx(&mut self, base: Reg, disp: i32, src: Xmm) {
        self.rex(0, src.hi(), 0, base.hi());
        self.push(0x0F);
        self.push(0x11);
        self.modrm_mem(src.lo(), base, disp);
    }

    /// `movupd [base + idx + disp], xmm`
    pub fn movupd_mx_sib_disp(&mut self, base: Reg, idx: Reg, disp: i32, src: Xmm) {
        self.push(0x66);
        self.rex(0, src.hi(), idx.hi(), base.hi());
        self.push(0x0F);
        self.push(0x11);
        self.modrm_sib(src.lo(), base, idx, 0, disp);
    }

    /// `cvtsd2si r32, xmm` (round f64 -> i32 using MXCSR RN; returns `0x8000_0000` on overflow/NaN).
    pub fn cvtsd2si32(&mut self, dst: Reg, src: Xmm) {
        self.push(0xF2);
        self.rex(0, dst.hi(), 0, src.hi());
        self.push(0x0F);
        self.push(0x2D);
        self.modrm_rr(dst.lo(), src.lo());
    }

    /// `cvttsd2si r32, xmm` (truncate f64 -> i32; returns `0x8000_0000` on overflow/NaN).
    pub fn cvttsd2si32(&mut self, dst: Reg, src: Xmm) {
        self.push(0xF2);
        self.rex(0, dst.hi(), 0, src.hi());
        self.push(0x0F);
        self.push(0x2C);
        self.modrm_rr(dst.lo(), src.lo());
    }

    /// `cvtsi2sd xmm, r32` (convert i32 -> f64).
    pub fn cvtsi2sd32(&mut self, dst: Xmm, src: Reg) {
        self.push(0xF2);
        self.rex(0, dst.hi(), 0, src.hi());
        self.push(0x0F);
        self.push(0x2A);
        self.modrm_rr(dst.lo(), src.lo());
    }

    /// `roundsd xmm, xmm, imm8` (SSE4.1 scalar f64 round with explicit mode:
    /// `0x08` nearest-even, `0x09` floor, `0x0A` ceil, `0x0B` trunc; suppresses MXCSR PE).
    pub fn roundsd(&mut self, dst: Xmm, src: Xmm, imm: u8) {
        self.push(0x66);
        self.rex(0, dst.hi(), 0, src.hi());
        self.push(0x0F);
        self.push(0x3A);
        self.push(0x0B);
        self.modrm_rr(dst.lo(), src.lo());
        self.push(imm);
    }

    /// Helper: emits 3-byte VEX-128 (`0F`, `L=0, W=0`) reg-reg instruction.
    fn vex128_rr(&mut self, pp: u8, op: u8, dst: Xmm, src1: Option<Xmm>, src2: Xmm) {
        let vvvv = src1.map_or(0xF, |s| (!(s as u8)) & 0xF);
        self.push(0xC4);
        self.push(((!dst.hi() & 1) << 7) | (1 << 6) | ((!src2.hi() & 1) << 5) | 1);
        self.push((vvvv << 3) | (pp & 3));
        self.push(op);
        self.modrm_rr(dst.lo(), src2.lo());
    }

    /// Helper: emits 3-byte VEX-128 (`0F`, `L=0, W=0`) reg-mem instruction `[base + disp]`.
    fn vex128_rm(&mut self, pp: u8, op: u8, dst: Xmm, src1: Option<Xmm>, base: Reg, disp: i32) {
        let vvvv = src1.map_or(0xF, |s| (!(s as u8)) & 0xF);
        self.push(0xC4);
        self.push(((!dst.hi() & 1) << 7) | (1 << 6) | ((!base.hi() & 1) << 5) | 1);
        self.push((vvvv << 3) | (pp & 3));
        self.push(op);
        self.modrm_mem(dst.lo(), base, disp);
    }

    /// VEX-128: `vandpd dst, src1, [base + disp]`
    pub fn vandpd_xm(&mut self, dst: Xmm, src1: Xmm, base: Reg, disp: i32) {
        self.vex128_rm(1, 0x54, dst, Some(src1), base, disp);
    }
    /// VEX-128: `vandpd dst, src1, src2`
    pub fn vandpd(&mut self, dst: Xmm, src1: Xmm, src2: Xmm) {
        self.vex128_rr(1, 0x54, dst, Some(src1), src2);
    }
    /// VEX-128: `vandnpd dst, src1, src2` (`dst = (~src1) & src2`)
    pub fn vandnpd(&mut self, dst: Xmm, src1: Xmm, src2: Xmm) {
        self.vex128_rr(1, 0x55, dst, Some(src1), src2);
    }
    /// VEX-128: `vorpd dst, src1, [base + disp]`
    pub fn vorpd_xm(&mut self, dst: Xmm, src1: Xmm, base: Reg, disp: i32) {
        self.vex128_rm(1, 0x56, dst, Some(src1), base, disp);
    }
    /// VEX-128: `vorpd dst, src1, src2`
    pub fn vorpd(&mut self, dst: Xmm, src1: Xmm, src2: Xmm) {
        self.vex128_rr(1, 0x56, dst, Some(src1), src2);
    }
    /// VEX-128: `vxorpd dst, src1, [base + disp]`
    pub fn vxorpd_xm(&mut self, dst: Xmm, src1: Xmm, base: Reg, disp: i32) {
        self.vex128_rm(1, 0x57, dst, Some(src1), base, disp);
    }
    /// VEX-128: `vcmppd dst, src1, [base + disp], imm8`
    pub fn vcmppd_xm(&mut self, dst: Xmm, src1: Xmm, base: Reg, disp: i32, imm: u8) {
        self.vex128_rm(1, 0xC2, dst, Some(src1), base, disp);
        self.push(imm);
    }
    /// VEX-128: `vcmpsd dst, src1, [base + disp], imm8`
    pub fn vcmpsd_xm(&mut self, dst: Xmm, src1: Xmm, base: Reg, disp: i32, imm: u8) {
        self.vex128_rm(3, 0xC2, dst, Some(src1), base, disp);
        self.push(imm);
    }
    /// VEX-128: `vpcmpeqd dst, src1, [base + disp]`
    pub fn vpcmpeqd_xm(&mut self, dst: Xmm, src1: Xmm, base: Reg, disp: i32) {
        self.vex128_rm(1, 0x76, dst, Some(src1), base, disp);
    }
    /// VEX-128: `vaddpd dst, src1, src2`
    pub fn vaddpd(&mut self, dst: Xmm, src1: Xmm, src2: Xmm) {
        self.vex128_rr(1, 0x58, dst, Some(src1), src2);
    }
    /// VEX-128: `vsubpd dst, src1, src2`
    pub fn vsubpd(&mut self, dst: Xmm, src1: Xmm, src2: Xmm) {
        self.vex128_rr(1, 0x5C, dst, Some(src1), src2);
    }
    /// VEX-128: `vmulpd dst, src1, src2`
    pub fn vmulpd(&mut self, dst: Xmm, src1: Xmm, src2: Xmm) {
        self.vex128_rr(1, 0x59, dst, Some(src1), src2);
    }
    /// VEX-128: `vaddsd dst, src1, src2`
    pub fn vaddsd(&mut self, dst: Xmm, src1: Xmm, src2: Xmm) {
        self.vex128_rr(3, 0x58, dst, Some(src1), src2);
    }
    /// VEX-128: `vsubsd dst, src1, src2`
    pub fn vsubsd(&mut self, dst: Xmm, src1: Xmm, src2: Xmm) {
        self.vex128_rr(3, 0x5C, dst, Some(src1), src2);
    }
    /// VEX-128: `vmulsd dst, src1, src2`
    pub fn vmulsd(&mut self, dst: Xmm, src1: Xmm, src2: Xmm) {
        self.vex128_rr(3, 0x59, dst, Some(src1), src2);
    }
    /// VEX-128: `vunpcklpd dst, src1, src2`
    pub fn vunpcklpd(&mut self, dst: Xmm, src1: Xmm, src2: Xmm) {
        self.vex128_rr(1, 0x14, dst, Some(src1), src2);
    }
    /// VEX-128: `vunpckhpd dst, src1, src2`
    pub fn vunpckhpd(&mut self, dst: Xmm, src1: Xmm, src2: Xmm) {
        self.vex128_rr(1, 0x15, dst, Some(src1), src2);
    }
    /// VEX-128: `vshufpd dst, src1, src2, imm8`
    pub fn vshufpd(&mut self, dst: Xmm, src1: Xmm, src2: Xmm, imm: u8) {
        self.vex128_rr(1, 0xC6, dst, Some(src1), src2);
        self.push(imm);
    }
    /// VEX-128: `vcvtpd2ps dst, src`
    pub fn vcvtpd2ps(&mut self, dst: Xmm, src: Xmm) {
        self.vex128_rr(1, 0x5A, dst, None, src);
    }
    /// VEX-128: `vcvtps2pd dst, src`
    pub fn vcvtps2pd(&mut self, dst: Xmm, src: Xmm) {
        self.vex128_rr(0, 0x5A, dst, None, src);
    }

    /// VEX-128 FMA3: `vfmadd213pd dst, src1, src2` (`dst = dst * src1 + src2`).
    pub fn vfmadd213pd(&mut self, dst: Xmm, src1: Xmm, src2: Xmm) {
        self.push(0xC4);
        self.push(((!dst.hi() & 1) << 7) | (1 << 6) | ((!src2.hi() & 1) << 5) | 0x02);
        self.push(0x81 | (((!(src1 as u8)) & 0xF) << 3));
        self.push(0xA8);
        self.modrm_rr(dst.lo(), src2.lo());
    }

    /// VEX-128 FMA3: `vfmsub213pd dst, src1, src2` (`dst = dst * src1 - src2`).
    pub fn vfmsub213pd(&mut self, dst: Xmm, src1: Xmm, src2: Xmm) {
        self.push(0xC4);
        self.push(((!dst.hi() & 1) << 7) | (1 << 6) | ((!src2.hi() & 1) << 5) | 0x02);
        self.push(0x81 | (((!(src1 as u8)) & 0xF) << 3));
        self.push(0xAA);
        self.modrm_rr(dst.lo(), src2.lo());
    }

    /// VEX-128 FMA3: `vfmadd213sd dst, src1, src2` (`dst.ps0 = dst.ps0 * src1.ps0 + src2.ps0`).
    pub fn vfmadd213sd(&mut self, dst: Xmm, src1: Xmm, src2: Xmm) {
        self.push(0xC4);
        self.push(((!dst.hi() & 1) << 7) | (1 << 6) | ((!src2.hi() & 1) << 5) | 0x02);
        self.push(0x81 | (((!(src1 as u8)) & 0xF) << 3));
        self.push(0xA9);
        self.modrm_rr(dst.lo(), src2.lo());
    }

    /// VEX-128 FMA3: `vfmsub213sd dst, src1, src2` (`dst.ps0 = dst.ps0 * src1.ps0 - src2.ps0`).
    pub fn vfmsub213sd(&mut self, dst: Xmm, src1: Xmm, src2: Xmm) {
        self.push(0xC4);
        self.push(((!dst.hi() & 1) << 7) | (1 << 6) | ((!src2.hi() & 1) << 5) | 0x02);
        self.push(0x81 | (((!(src1 as u8)) & 0xF) << 3));
        self.push(0xAB);
        self.modrm_rr(dst.lo(), src2.lo());
    }

    /// `xorpd dst, src` (bitwise XOR of 2x64-bit lanes).
    pub fn xorpd(&mut self, dst: Xmm, src: Xmm) {
        self.push(0x66);
        self.rex(0, dst.hi(), 0, src.hi());
        self.push(0x0F);
        self.push(0x57);
        self.modrm_rr(dst.lo(), src.lo());
    }

    /// `andnpd dst, src` (`dst = (~dst) & src`, bitwise 128-bit).
    pub fn andnpd(&mut self, dst: Xmm, src: Xmm) {
        self.push(0x66);
        self.rex(0, dst.hi(), 0, src.hi());
        self.push(0x0F);
        self.push(0x55);
        self.modrm_rr(dst.lo(), src.lo());
    }

    /// `orpd dst, src` (bitwise OR of 2x64-bit lanes).
    pub fn orpd(&mut self, dst: Xmm, src: Xmm) {
        self.push(0x66);
        self.rex(0, dst.hi(), 0, src.hi());
        self.push(0x0F);
        self.push(0x56);
        self.modrm_rr(dst.lo(), src.lo());
    }

    /// `movlhps dst, src` (`dst.hi = src.lo`, `dst.lo` unchanged).
    pub fn movlhps(&mut self, dst: Xmm, src: Xmm) {
        self.rex(0, dst.hi(), 0, src.hi());
        self.push(0x0F);
        self.push(0x16);
        self.modrm_rr(dst.lo(), src.lo());
    }

    /// `movhlps dst, src` (`dst.lo = src.hi`, `dst.hi` unchanged).
    pub fn movhlps(&mut self, dst: Xmm, src: Xmm) {
        self.rex(0, dst.hi(), 0, src.hi());
        self.push(0x0F);
        self.push(0x12);
        self.modrm_rr(dst.lo(), src.lo());
    }

    /// `unpcklpd dst, src` (`dst = [dst.lo, src.lo]`).
    pub fn unpcklpd(&mut self, dst: Xmm, src: Xmm) {
        self.push(0x66);
        self.rex(0, dst.hi(), 0, src.hi());
        self.push(0x0F);
        self.push(0x14);
        self.modrm_rr(dst.lo(), src.lo());
    }

    /// `unpckhpd dst, src` (`dst = [dst.hi, src.hi]`).
    pub fn unpckhpd(&mut self, dst: Xmm, src: Xmm) {
        self.push(0x66);
        self.rex(0, dst.hi(), 0, src.hi());
        self.push(0x0F);
        self.push(0x15);
        self.modrm_rr(dst.lo(), src.lo());
    }

    pub fn addpd(&mut self, dst: Xmm, src: Xmm) {
        self.push(0x66);
        self.rex(0, dst.hi(), 0, src.hi());
        self.push(0x0F);
        self.push(0x58);
        self.modrm_rr(dst.lo(), src.lo());
    }

    pub fn subpd(&mut self, dst: Xmm, src: Xmm) {
        self.push(0x66);
        self.rex(0, dst.hi(), 0, src.hi());
        self.push(0x0F);
        self.push(0x5C);
        self.modrm_rr(dst.lo(), src.lo());
    }

    pub fn mulpd(&mut self, dst: Xmm, src: Xmm) {
        self.push(0x66);
        self.rex(0, dst.hi(), 0, src.hi());
        self.push(0x0F);
        self.push(0x59);
        self.modrm_rr(dst.lo(), src.lo());
    }

    pub fn divpd(&mut self, dst: Xmm, src: Xmm) {
        self.push(0x66);
        self.rex(0, dst.hi(), 0, src.hi());
        self.push(0x0F);
        self.push(0x5E);
        self.modrm_rr(dst.lo(), src.lo());
    }

    /// `movss xmm, dword ptr [base + idx * 4]`
    pub fn movss_xm_sib_scale4(&mut self, dst: Xmm, base: Reg, idx: Reg) {
        self.push(0xF3);
        self.rex(0, dst.hi(), idx.hi(), base.hi());
        self.push(0x0F);
        self.push(0x10);
        self.modrm_sib(dst.lo(), base, idx, 2, 0);
    }

    pub fn mulss(&mut self, dst: Xmm, src: Xmm) {
        self.push(0xF3);
        self.rex(0, dst.hi(), 0, src.hi());
        self.push(0x0F);
        self.push(0x59);
        self.modrm_rr(dst.lo(), src.lo());
    }

    pub fn minss(&mut self, dst: Xmm, src: Xmm) {
        self.push(0xF3);
        self.rex(0, dst.hi(), 0, src.hi());
        self.push(0x0F);
        self.push(0x5D);
        self.modrm_rr(dst.lo(), src.lo());
    }

    pub fn maxss(&mut self, dst: Xmm, src: Xmm) {
        self.push(0xF3);
        self.rex(0, dst.hi(), 0, src.hi());
        self.push(0x0F);
        self.push(0x5F);
        self.modrm_rr(dst.lo(), src.lo());
    }

    /// `cvtsi2ss xmm, r32` (convert signed i32 -> f32).
    pub fn cvtsi2ss32(&mut self, dst: Xmm, src: Reg) {
        self.push(0xF3);
        self.rex(0, dst.hi(), 0, src.hi());
        self.push(0x0F);
        self.push(0x2A);
        self.modrm_rr(dst.lo(), src.lo());
    }

    /// `cvttss2si r32, xmm` (truncate f32 -> i32).
    pub fn cvttss2si32(&mut self, dst: Reg, src: Xmm) {
        self.push(0xF3);
        self.rex(0, dst.hi(), 0, src.hi());
        self.push(0x0F);
        self.push(0x2C);
        self.modrm_rr(dst.lo(), src.lo());
    }

    /// `ucomiss a, b` (sets PF=1 on NaN).
    pub fn ucomiss(&mut self, a: Xmm, b: Xmm) {
        self.rex(0, a.hi(), 0, b.hi());
        self.push(0x0F);
        self.push(0x2E);
        self.modrm_rr(a.lo(), b.lo());
    }

    /// `andpd dst, src` (bitwise AND of 2x64-bit lanes).
    pub fn andpd(&mut self, dst: Xmm, src: Xmm) {
        self.push(0x66);
        self.rex(0, dst.hi(), 0, src.hi());
        self.push(0x0F);
        self.push(0x54);
        self.modrm_rr(dst.lo(), src.lo());
    }

    /// `paddq xmm_dst, xmm_src` (packed 2 x 64-bit integer addition).
    pub fn paddq(&mut self, dst: Xmm, src: Xmm) {
        self.push(0x66);
        self.rex(0, dst.hi(), 0, src.hi());
        self.push(0x0F);
        self.push(0xD4);
        self.modrm_rr(dst.lo(), src.lo());
    }

    /// `cmppd xmm_dst, xmm_src, imm8`
    pub fn cmppd_rr(&mut self, dst: Xmm, src: Xmm, imm: u8) {
        self.push(0x66);
        self.rex(0, dst.hi(), 0, src.hi());
        self.push(0x0F);
        self.push(0xC2);
        self.modrm_rr(dst.lo(), src.lo());
        self.push(imm);
    }

    /// `cvtpd2ps dst, src` (round 2x f64 -> 2x f32).
    pub fn cvtpd2ps(&mut self, dst: Xmm, src: Xmm) {
        self.push(0x66);
        self.rex(0, dst.hi(), 0, src.hi());
        self.push(0x0F);
        self.push(0x5A);
        self.modrm_rr(dst.lo(), src.lo());
    }

    /// `cvtps2pd dst, src` (widen 2x f32 -> 2x f64).
    pub fn cvtps2pd(&mut self, dst: Xmm, src: Xmm) {
        self.rex(0, dst.hi(), 0, src.hi());
        self.push(0x0F);
        self.push(0x5A);
        self.modrm_rr(dst.lo(), src.lo());
    }

    /// `shufpd dst, src, imm8` (lane selection for `ps_merge*` / `ps_muls0/1`).
    pub fn shufpd(&mut self, dst: Xmm, src: Xmm, imm: u8) {
        self.push(0x66);
        self.rex(0, dst.hi(), 0, src.hi());
        self.push(0x0F);
        self.push(0xC6);
        self.modrm_rr(dst.lo(), src.lo());
        self.push(imm);
    }

    pub fn addsd(&mut self, dst: Xmm, src: Xmm) {
        self.push(0xF2);
        self.rex(0, dst.hi(), 0, src.hi());
        self.push(0x0F);
        self.push(0x58);
        self.modrm_rr(dst.lo(), src.lo());
    }

    pub fn subsd(&mut self, dst: Xmm, src: Xmm) {
        self.push(0xF2);
        self.rex(0, dst.hi(), 0, src.hi());
        self.push(0x0F);
        self.push(0x5C);
        self.modrm_rr(dst.lo(), src.lo());
    }

    pub fn mulsd(&mut self, dst: Xmm, src: Xmm) {
        self.push(0xF2);
        self.rex(0, dst.hi(), 0, src.hi());
        self.push(0x0F);
        self.push(0x59);
        self.modrm_rr(dst.lo(), src.lo());
    }

    pub fn divsd(&mut self, dst: Xmm, src: Xmm) {
        self.push(0xF2);
        self.rex(0, dst.hi(), 0, src.hi());
        self.push(0x0F);
        self.push(0x5E);
        self.modrm_rr(dst.lo(), src.lo());
    }

    /// `cvtss2sd dst, src` (widen scalar f32 -> f64).
    pub fn cvtss2sd(&mut self, dst: Xmm, src: Xmm) {
        self.push(0xF3);
        self.rex(0, dst.hi(), 0, src.hi());
        self.push(0x0F);
        self.push(0x5A);
        self.modrm_rr(dst.lo(), src.lo());
    }

    /// `cvtsd2ss dst, src` (round scalar f64 -> f32).
    pub fn cvtsd2ss(&mut self, dst: Xmm, src: Xmm) {
        self.push(0xF2);
        self.rex(0, dst.hi(), 0, src.hi());
        self.push(0x0F);
        self.push(0x5A);
        self.modrm_rr(dst.lo(), src.lo());
    }

    /// `movd xmm, r32` (copy 32-bit GPR into low lane of XMM).
    pub fn movd_xr(&mut self, dst: Xmm, src: Reg) {
        self.push(0x66);
        self.rex(0, dst.hi(), 0, src.hi());
        self.push(0x0F);
        self.push(0x6E);
        self.modrm_rr(dst.lo(), src.lo());
    }

    /// `movd r32, xmm` (copy low 32-bit lane of XMM into GPR).
    pub fn movd_rx(&mut self, dst: Reg, src: Xmm) {
        self.push(0x66);
        self.rex(0, src.hi(), 0, dst.hi());
        self.push(0x0F);
        self.push(0x7E);
        self.modrm_rr(src.lo(), dst.lo());
    }

    /// `movq r64, xmm` (copy raw 64-bit IEEE-754 bits to GPR).
    pub fn movq_rx(&mut self, dst: Reg, src: Xmm) {
        self.push(0x66);
        self.rex(1, src.hi(), 0, dst.hi());
        self.push(0x0F);
        self.push(0x7E);
        self.modrm_rr(src.lo(), dst.lo());
    }

    /// `movq xmm, r64` (copy raw 64-bit bits from GPR to XMM).
    pub fn movq_xr(&mut self, dst: Xmm, src: Reg) {
        self.push(0x66);
        self.rex(1, dst.hi(), 0, src.hi());
        self.push(0x0F);
        self.push(0x6E);
        self.modrm_rr(dst.lo(), src.lo());
    }

    /// `ucomisd a, b` (sets PF=1 on NaN, ZF/CF on comparison).
    pub fn ucomisd(&mut self, a: Xmm, b: Xmm) {
        self.push(0x66);
        self.rex(0, a.hi(), 0, b.hi());
        self.push(0x0F);
        self.push(0x2E);
        self.modrm_rr(a.lo(), b.lo());
    }

    /// `pxor dst, dst` (zero XMM register).
    pub fn pxor_self(&mut self, r: Xmm) {
        self.push(0x66);
        self.rex(0, r.hi(), 0, r.hi());
        self.push(0x0F);
        self.push(0xEF);
        self.modrm_rr(r.lo(), r.lo());
    }

    /// `andpd dst, xmmword ptr [base + disp]` (16-byte aligned memory operand).
    pub fn andpd_xm(&mut self, dst: Xmm, base: Reg, disp: i32) {
        self.push(0x66);
        self.rex(0, dst.hi(), 0, base.hi());
        self.push(0x0F);
        self.push(0x54);
        self.modrm_mem(dst.lo(), base, disp);
    }

    /// `orpd dst, xmmword ptr [base + disp]` (16-byte aligned memory operand).
    pub fn orpd_xm(&mut self, dst: Xmm, base: Reg, disp: i32) {
        self.push(0x66);
        self.rex(0, dst.hi(), 0, base.hi());
        self.push(0x0F);
        self.push(0x56);
        self.modrm_mem(dst.lo(), base, disp);
    }

    /// `xorpd dst, xmmword ptr [base + disp]` (16-byte aligned memory operand).
    pub fn xorpd_xm(&mut self, dst: Xmm, base: Reg, disp: i32) {
        self.push(0x66);
        self.rex(0, dst.hi(), 0, base.hi());
        self.push(0x0F);
        self.push(0x57);
        self.modrm_mem(dst.lo(), base, disp);
    }

    /// `cmppd dst, xmmword ptr [base + disp], imm8` (1=LT ordered, 5=NLT ordered >=).
    pub fn cmppd_xm(&mut self, dst: Xmm, base: Reg, disp: i32, imm: u8) {
        self.push(0x66);
        self.rex(0, dst.hi(), 0, base.hi());
        self.push(0x0F);
        self.push(0xC2);
        self.modrm_mem(dst.lo(), base, disp);
        self.push(imm);
    }

    /// `cmpsd dst, qword ptr [base + disp], imm8` (1=LT ordered, 5=NLT ordered >=).
    pub fn cmpsd_xm(&mut self, dst: Xmm, base: Reg, disp: i32, imm: u8) {
        self.push(0xF2);
        self.rex(0, dst.hi(), 0, base.hi());
        self.push(0x0F);
        self.push(0xC2);
        self.modrm_mem(dst.lo(), base, disp);
        self.push(imm);
    }

    /// `movmskpd r32, xmm` (extract sign bits of 2x64-bit lanes into bits 0..1 of `dst`).
    pub fn movmskpd(&mut self, dst: Reg, src: Xmm) {
        self.push(0x66);
        self.rex(0, dst.hi(), 0, src.hi());
        self.push(0x0F);
        self.push(0x50);
        self.modrm_rr(dst.lo(), src.lo());
    }

    /// `pcmpeqd dst, xmmword ptr [base + disp]` (4x32-bit equality mask).
    pub fn pcmpeqd_xm(&mut self, dst: Xmm, base: Reg, disp: i32) {
        self.push(0x66);
        self.rex(0, dst.hi(), 0, base.hi());
        self.push(0x0F);
        self.push(0x76);
        self.modrm_mem(dst.lo(), base, disp);
    }

    /// `movmskps r32, xmm` (extract sign bits of 4x32-bit lanes into bits 0..3 of `dst`).
    pub fn movmskps(&mut self, dst: Reg, src: Xmm) {
        self.rex(0, dst.hi(), 0, src.hi());
        self.push(0x0F);
        self.push(0x50);
        self.modrm_rr(dst.lo(), src.lo());
    }

    /// `test r64, r64` (sets SF/ZF/PF, clears OF/CF).
    pub fn test64_rr(&mut self, a: Reg, b: Reg) {
        self.rex(1, b.hi(), 0, a.hi());
        self.push(0x85);
        self.modrm_rr(b.lo(), a.lo());
    }
}
