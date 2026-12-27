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

/// 128-bit SSE2 XMM register (`0..=7`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
#[allow(dead_code)]
pub enum Xmm {
    /// XMM0.
    Xmm0 = 0,
    /// XMM1.
    Xmm1 = 1,
    /// XMM2.
    Xmm2 = 2,
    /// XMM3.
    Xmm3 = 3,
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

/// Byte offset of a 5-byte `jmp rel32` instruction eligible for block-link patching.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JmpPatch {
    /// Offset of the `0xE9` opcode byte relative to the start of the block.
    pub offset: usize,
    /// Target guest PC for this branch exit.
    pub target_pc: u32,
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

    /// Encodes a 5-byte `jmp rel32` instruction jumping from `from` to `to`.
    ///
    /// Returns `None` if `to - (from + 5)` does not fit in an `i32`.
    #[must_use]
    pub fn encode_jmp_rel32(from: usize, to: usize) -> Option<[u8; 5]> {
        let next_rip = from.checked_add(5)?;
        let diff = (to as isize).checked_sub(next_rip as isize)?;
        let rel = i32::try_from(diff).ok()?;
        let b = rel.to_le_bytes();
        Some([0xE9, b[0], b[1], b[2], b[3]])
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

    /// `mov r32, dword ptr [base + idx * 8 + disp]`
    pub fn mov32_rm_sib_scale8_disp(&mut self, dst: Reg, base: Reg, idx: Reg, disp: i32) {
        self.rex(0, dst.hi(), idx.hi(), base.hi());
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

    pub fn sub64_rr(&mut self, dst: Reg, src: Reg) {
        self.rex(1, src.hi(), 0, dst.hi());
        self.push(0x29);
        self.modrm_rr(src.lo(), dst.lo());
    }

    /// Unsigned 128-by-64 division `rdx:rax / src` -> quotient in `rax`, remainder in `rdx`.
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

    pub fn cmp64_rr(&mut self, a: Reg, b: Reg) {
        self.rex(1, b.hi(), 0, a.hi());
        self.push(0x39);
        self.modrm_rr(b.lo(), a.lo());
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

    pub fn movsd_xm(&mut self, dst: Xmm, base: Reg, disp: i32) {
        self.push(0xF2);
        self.rex(0, 0, 0, base.hi());
        self.push(0x0F);
        self.push(0x10);
        self.modrm_mem(dst as u8, base, disp);
    }

    pub fn movsd_mx(&mut self, base: Reg, disp: i32, src: Xmm) {
        self.push(0xF2);
        self.rex(0, 0, 0, base.hi());
        self.push(0x0F);
        self.push(0x11);
        self.modrm_mem(src as u8, base, disp);
    }

    pub fn movupd_xm(&mut self, dst: Xmm, base: Reg, disp: i32) {
        self.push(0x66);
        self.rex(0, 0, 0, base.hi());
        self.push(0x0F);
        self.push(0x10);
        self.modrm_mem(dst as u8, base, disp);
    }

    pub fn movupd_mx(&mut self, base: Reg, disp: i32, src: Xmm) {
        self.push(0x66);
        self.rex(0, 0, 0, base.hi());
        self.push(0x0F);
        self.push(0x11);
        self.modrm_mem(src as u8, base, disp);
    }

    /// `movupd [base + idx + disp], xmm`
    pub fn movupd_mx_sib_disp(&mut self, base: Reg, idx: Reg, disp: i32, src: Xmm) {
        self.push(0x66);
        self.rex(0, 0, idx.hi(), base.hi());
        self.push(0x0F);
        self.push(0x11);
        self.modrm_sib(src as u8, base, idx, 0, disp);
    }

    /// `cvttsd2si r32, xmm` (truncate f64 -> i32; returns `0x8000_0000` on overflow/NaN).
    pub fn cvttsd2si32(&mut self, dst: Reg, src: Xmm) {
        self.push(0xF2);
        self.rex(0, dst.hi(), 0, 0);
        self.push(0x0F);
        self.push(0x2C);
        self.modrm_rr(dst.lo(), src as u8);
    }

    /// `cvtsi2sd xmm, r32` (convert i32 -> f64).
    pub fn cvtsi2sd32(&mut self, dst: Xmm, src: Reg) {
        self.push(0xF2);
        self.rex(0, 0, 0, src.hi());
        self.push(0x0F);
        self.push(0x2A);
        self.modrm_rr(dst as u8, src.lo());
    }

    /// VEX-128 FMA3: `vfmadd213pd dst, src1, src2` (`dst = dst * src1 + src2`).
    pub fn vfmadd213pd(&mut self, dst: Xmm, src1: Xmm, src2: Xmm) {
        self.push(0xC4);
        self.push(0xE2);
        self.push(0x81 | (((!(src1 as u8)) & 0xF) << 3));
        self.push(0xA8);
        self.modrm_rr(dst as u8, src2 as u8);
    }

    /// VEX-128 FMA3: `vfmsub213pd dst, src1, src2` (`dst = dst * src1 - src2`).
    pub fn vfmsub213pd(&mut self, dst: Xmm, src1: Xmm, src2: Xmm) {
        self.push(0xC4);
        self.push(0xE2);
        self.push(0x81 | (((!(src1 as u8)) & 0xF) << 3));
        self.push(0xAA);
        self.modrm_rr(dst as u8, src2 as u8);
    }

    /// VEX-128 FMA3: `vfmadd213sd dst, src1, src2` (`dst.ps0 = dst.ps0 * src1.ps0 + src2.ps0`).
    pub fn vfmadd213sd(&mut self, dst: Xmm, src1: Xmm, src2: Xmm) {
        self.push(0xC4);
        self.push(0xE2);
        self.push(0x81 | (((!(src1 as u8)) & 0xF) << 3));
        self.push(0xA9);
        self.modrm_rr(dst as u8, src2 as u8);
    }

    /// VEX-128 FMA3: `vfmsub213sd dst, src1, src2` (`dst.ps0 = dst.ps0 * src1.ps0 - src2.ps0`).
    pub fn vfmsub213sd(&mut self, dst: Xmm, src1: Xmm, src2: Xmm) {
        self.push(0xC4);
        self.push(0xE2);
        self.push(0x81 | (((!(src1 as u8)) & 0xF) << 3));
        self.push(0xAB);
        self.modrm_rr(dst as u8, src2 as u8);
    }

    /// `xorpd dst, src` (bitwise XOR of 2x64-bit lanes).
    pub fn xorpd(&mut self, dst: Xmm, src: Xmm) {
        self.push(0x66);
        self.push(0x0F);
        self.push(0x57);
        self.modrm_rr(dst as u8, src as u8);
    }

    /// `pcmpeqq` / `movlhps dst, src` (`dst.hi = src.lo`, `dst.lo` unchanged).
    pub fn movlhps(&mut self, dst: Xmm, src: Xmm) {
        self.push(0x0F);
        self.push(0x16);
        self.modrm_rr(dst as u8, src as u8);
    }

    pub fn addpd(&mut self, dst: Xmm, src: Xmm) {
        self.push(0x66);
        self.push(0x0F);
        self.push(0x58);
        self.modrm_rr(dst as u8, src as u8);
    }

    pub fn subpd(&mut self, dst: Xmm, src: Xmm) {
        self.push(0x66);
        self.push(0x0F);
        self.push(0x5C);
        self.modrm_rr(dst as u8, src as u8);
    }

    pub fn mulpd(&mut self, dst: Xmm, src: Xmm) {
        self.push(0x66);
        self.push(0x0F);
        self.push(0x59);
        self.modrm_rr(dst as u8, src as u8);
    }

    pub fn divpd(&mut self, dst: Xmm, src: Xmm) {
        self.push(0x66);
        self.push(0x0F);
        self.push(0x5E);
        self.modrm_rr(dst as u8, src as u8);
    }

    /// `movss xmm, dword ptr [base + idx * 4]`
    pub fn movss_xm_sib_scale4(&mut self, dst: Xmm, base: Reg, idx: Reg) {
        self.push(0xF3);
        self.rex(0, 0, idx.hi(), base.hi());
        self.push(0x0F);
        self.push(0x10);
        self.modrm_sib(dst as u8, base, idx, 2, 0);
    }

    pub fn mulss(&mut self, dst: Xmm, src: Xmm) {
        self.push(0xF3);
        self.push(0x0F);
        self.push(0x59);
        self.modrm_rr(dst as u8, src as u8);
    }

    pub fn minss(&mut self, dst: Xmm, src: Xmm) {
        self.push(0xF3);
        self.push(0x0F);
        self.push(0x5D);
        self.modrm_rr(dst as u8, src as u8);
    }

    pub fn maxss(&mut self, dst: Xmm, src: Xmm) {
        self.push(0xF3);
        self.push(0x0F);
        self.push(0x5F);
        self.modrm_rr(dst as u8, src as u8);
    }

    /// `cvtsi2ss xmm, r32` (convert signed i32 -> f32).
    pub fn cvtsi2ss32(&mut self, dst: Xmm, src: Reg) {
        self.push(0xF3);
        self.rex(0, 0, 0, src.hi());
        self.push(0x0F);
        self.push(0x2A);
        self.modrm_rr(dst as u8, src.lo());
    }

    /// `cvttss2si r32, xmm` (truncate f32 -> i32).
    pub fn cvttss2si32(&mut self, dst: Reg, src: Xmm) {
        self.push(0xF3);
        self.rex(0, dst.hi(), 0, 0);
        self.push(0x0F);
        self.push(0x2C);
        self.modrm_rr(dst.lo(), src as u8);
    }

    /// `ucomiss a, b` (sets PF=1 on NaN).
    pub fn ucomiss(&mut self, a: Xmm, b: Xmm) {
        self.push(0x0F);
        self.push(0x2E);
        self.modrm_rr(a as u8, b as u8);
    }

    /// `andpd dst, src` (bitwise AND of 2x64-bit lanes).
    pub fn andpd(&mut self, dst: Xmm, src: Xmm) {
        self.push(0x66);
        self.push(0x0F);
        self.push(0x54);
        self.modrm_rr(dst as u8, src as u8);
    }

    /// `cvtpd2ps dst, src` (round 2x f64 -> 2x f32).
    pub fn cvtpd2ps(&mut self, dst: Xmm, src: Xmm) {
        self.push(0x66);
        self.push(0x0F);
        self.push(0x5A);
        self.modrm_rr(dst as u8, src as u8);
    }

    /// `cvtps2pd dst, src` (widen 2x f32 -> 2x f64).
    pub fn cvtps2pd(&mut self, dst: Xmm, src: Xmm) {
        self.push(0x0F);
        self.push(0x5A);
        self.modrm_rr(dst as u8, src as u8);
    }

    /// `shufpd dst, src, imm8` (lane selection for `ps_merge*` / `ps_muls0/1`).
    pub fn shufpd(&mut self, dst: Xmm, src: Xmm, imm: u8) {
        self.push(0x66);
        self.push(0x0F);
        self.push(0xC6);
        self.modrm_rr(dst as u8, src as u8);
        self.push(imm);
    }

    pub fn addsd(&mut self, dst: Xmm, src: Xmm) {
        self.push(0xF2);
        self.push(0x0F);
        self.push(0x58);
        self.modrm_rr(dst as u8, src as u8);
    }

    pub fn subsd(&mut self, dst: Xmm, src: Xmm) {
        self.push(0xF2);
        self.push(0x0F);
        self.push(0x5C);
        self.modrm_rr(dst as u8, src as u8);
    }

    pub fn mulsd(&mut self, dst: Xmm, src: Xmm) {
        self.push(0xF2);
        self.push(0x0F);
        self.push(0x59);
        self.modrm_rr(dst as u8, src as u8);
    }

    pub fn divsd(&mut self, dst: Xmm, src: Xmm) {
        self.push(0xF2);
        self.push(0x0F);
        self.push(0x5E);
        self.modrm_rr(dst as u8, src as u8);
    }

    /// `cvtss2sd dst, src` (widen scalar f32 -> f64).
    pub fn cvtss2sd(&mut self, dst: Xmm, src: Xmm) {
        self.push(0xF3);
        self.push(0x0F);
        self.push(0x5A);
        self.modrm_rr(dst as u8, src as u8);
    }

    /// `cvtsd2ss dst, src` (round scalar f64 -> f32).
    pub fn cvtsd2ss(&mut self, dst: Xmm, src: Xmm) {
        self.push(0xF2);
        self.push(0x0F);
        self.push(0x5A);
        self.modrm_rr(dst as u8, src as u8);
    }

    /// `movd xmm, r32` (copy 32-bit GPR into low lane of XMM).
    pub fn movd_xr(&mut self, dst: Xmm, src: Reg) {
        self.push(0x66);
        self.rex(0, 0, 0, src.hi());
        self.push(0x0F);
        self.push(0x6E);
        self.modrm_rr(dst as u8, src.lo());
    }

    /// `movd r32, xmm` (copy low 32-bit lane of XMM into GPR).
    pub fn movd_rx(&mut self, dst: Reg, src: Xmm) {
        self.push(0x66);
        self.rex(0, 0, 0, dst.hi());
        self.push(0x0F);
        self.push(0x7E);
        self.modrm_rr(src as u8, dst.lo());
    }

    /// `movq r64, xmm` (copy raw 64-bit IEEE-754 bits to GPR).
    pub fn movq_rx(&mut self, dst: Reg, src: Xmm) {
        self.push(0x66);
        self.rex(1, 0, 0, dst.hi());
        self.push(0x0F);
        self.push(0x7E);
        self.modrm_rr(src as u8, dst.lo());
    }

    /// `movq xmm, r64` (copy raw 64-bit bits from GPR to XMM).
    pub fn movq_xr(&mut self, dst: Xmm, src: Reg) {
        self.push(0x66);
        self.rex(1, 0, 0, src.hi());
        self.push(0x0F);
        self.push(0x6E);
        self.modrm_rr(dst as u8, src.lo());
    }

    /// `ucomisd a, b` (sets PF=1 on NaN, ZF/CF on comparison).
    pub fn ucomisd(&mut self, a: Xmm, b: Xmm) {
        self.push(0x66);
        self.push(0x0F);
        self.push(0x2E);
        self.modrm_rr(a as u8, b as u8);
    }

    /// `pxor dst, dst` (zero XMM register).
    pub fn pxor_self(&mut self, r: Xmm) {
        self.push(0x66);
        self.push(0x0F);
        self.push(0xEF);
        self.modrm_rr(r as u8, r as u8);
    }
}
