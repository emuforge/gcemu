//! Compact self-contained `x86_64` machine-code emitter for the Macronix DSP JIT.
//!
//! Handles REX prefixes, ModR/M, SIB (`rsp`/`r12` and scaled indexing), zero-displacement
//! `rbp`/`r13` encoding, System V & Win64 ABI trampolines, forward/backward branch fixups,
//! and relative `jmp`/`call` offsets within the same executable `CodeMemory`.

#![cfg(target_arch = "x86_64")]
#![allow(dead_code)]

/// 64-bit / 32-bit / 16-bit `x86_64` general-purpose register (`0..=15`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Reg {
    /// Accumulator / scratch (`0`).
    Rax = 0,
    /// Shift count `cl` / scratch (`1`).
    Rcx = 1,
    /// Data / scratch (`2`).
    Rdx = 2,
    /// Callee-saved: pinned `blocks` dispatch table pointer (`3`).
    Rbx = 3,
    /// Stack pointer (`4`).
    Rsp = 4,
    /// Callee-saved: pinned `&mut JitContext` (`5`).
    Rbp = 5,
    /// Scratch / SysV arg1 (`6`).
    Rsi = 6,
    /// Scratch / SysV arg0 (`7`).
    Rdi = 7,
    /// Scratch (`8`).
    R8 = 8,
    /// Scratch (`9`).
    R9 = 9,
    /// Scratch (`10`).
    R10 = 10,
    /// Scratch (`11`).
    R11 = 11,
    /// Callee-saved: pinned `dram` (`*mut u16`) base (`12`).
    R12 = 12,
    /// Callee-saved: pinned `coef` (`*const u16`) base (`13`).
    R13 = 13,
    /// Callee-saved: live signed `cycles_left` downcount (`14`).
    R14 = 14,
    /// Callee-saved: live 40-bit sign-extended `prod` (`15`).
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

/// `x86_64` condition codes for `jcc`, `setcc`, and `cmovcc`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Cc {
    /// Overflow (`OF == 1`).
    O = 0x0,
    /// Not overflow (`OF == 0`).
    No = 0x1,
    /// Unsigned `<` (`CF == 1`).
    B = 0x2,
    /// Unsigned `>=` (`CF == 0`).
    Ae = 0x3,
    /// Equal (`ZF == 1`).
    E = 0x4,
    /// Not equal (`ZF == 0`).
    Ne = 0x5,
    /// Unsigned `<=`.
    Be = 0x6,
    /// Unsigned `>`.
    A = 0x7,
    /// Sign negative (`SF == 1`).
    S = 0x8,
    /// Sign non-negative (`SF == 0`).
    Ns = 0x9,
    /// Signed `<`.
    L = 0xC,
    /// Signed `>=`.
    Ge = 0xD,
    /// Signed `<=`.
    Le = 0xE,
    /// Signed `>`.
    G = 0xF,
}

/// Forward or backward branch label inside [`Asm`].
#[derive(Clone, Copy, Debug)]
pub struct Label(usize);

/// `x86_64` byte emitter with local label resolution and cross-buffer `rel32` jumps.
#[derive(Default)]
pub struct Asm {
    code: Vec<u8>,
    labels: Vec<Option<usize>>,
    fixups: Vec<(usize, usize)>,
    abs_fixups: Vec<(usize, usize)>,
}

impl Asm {
    /// Creates an empty emitter with initial byte capacity.
    #[must_use]
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            code: Vec::with_capacity(cap),
            labels: Vec::with_capacity(32),
            fixups: Vec::with_capacity(32),
            abs_fixups: Vec::with_capacity(16),
        }
    }

    /// Current emitted byte length.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.code.len()
    }

    /// Allocates an unbound label.
    pub fn new_label(&mut self) -> Label {
        let id = self.labels.len();
        self.labels.push(None);
        Label(id)
    }

    /// Binds `label` to the current byte offset.
    pub fn bind(&mut self, label: Label) {
        self.labels[label.0] = Some(self.code.len());
    }

    /// Resolves all local labels and cross-buffer relative targets (given `self_base_offset`,
    /// the byte offset in `CodeMemory` where this buffer will be written), returning the final bytes.
    pub fn finish(mut self, self_base_offset: usize) -> Vec<u8> {
        for (pos, lbl) in self.fixups {
            let target = self.labels[lbl].expect("unbound x64 label");
            let rel = (target as isize) - ((pos + 4) as isize);
            let rel32 = i32::try_from(rel).expect("x64 local rel32 overflow");
            self.code[pos..pos + 4].copy_from_slice(&rel32.to_le_bytes());
        }
        for (pos, target_buf_offset) in self.abs_fixups {
            let from = self_base_offset + pos + 4;
            let rel = (target_buf_offset as isize) - (from as isize);
            let rel32 = i32::try_from(rel).expect("x64 code-cache rel32 overflow");
            self.code[pos..pos + 4].copy_from_slice(&rel32.to_le_bytes());
        }
        self.code
    }

    #[inline(always)]
    fn emit(&mut self, b: u8) {
        self.code.push(b);
    }

    #[inline(always)]
    fn emit_u16(&mut self, v: u16) {
        self.code.extend_from_slice(&v.to_le_bytes());
    }

    #[inline(always)]
    fn emit_i32(&mut self, v: i32) {
        self.code.extend_from_slice(&v.to_le_bytes());
    }

    #[inline(always)]
    fn emit_u64(&mut self, v: u64) {
        self.code.extend_from_slice(&v.to_le_bytes());
    }

    #[inline(always)]
    fn rex(&mut self, w: bool, r: u8, x: u8, b: u8) {
        if w || r != 0 || x != 0 || b != 0 {
            self.emit(0x40 | (u8::from(w) << 3) | (r << 2) | (x << 1) | b);
        }
    }

    #[inline(always)]
    fn rex_force(&mut self, w: bool, r: u8, x: u8, b: u8) {
        self.emit(0x40 | (u8::from(w) << 3) | (r << 2) | (x << 1) | b);
    }

    #[inline(always)]
    fn modrm_reg(&mut self, reg: u8, rm: Reg) {
        self.emit(0xC0 | ((reg & 7) << 3) | rm.lo());
    }

    #[inline(always)]
    fn modrm_mem(&mut self, reg: u8, base: Reg, disp: i32) {
        let reg_lo = reg & 7;
        let base_lo = base.lo();
        let need_sib = base_lo == 4; // rsp / r12
        if disp == 0 && base_lo != 5 {
            self.emit((reg_lo << 3) | base_lo);
            if need_sib {
                self.emit(0x24);
            }
        } else if (-128..=127).contains(&disp) {
            self.emit(0x40 | (reg_lo << 3) | base_lo);
            if need_sib {
                self.emit(0x24);
            }
            self.emit(disp as i8 as u8);
        } else {
            self.emit(0x80 | (reg_lo << 3) | base_lo);
            if need_sib {
                self.emit(0x24);
            }
            self.emit_i32(disp);
        }
    }

    #[inline(always)]
    fn modrm_sib(&mut self, reg: u8, base: Reg, idx: Reg, scale_bits: u8, disp: i32) {
        debug_assert!(idx != Reg::Rsp, "RSP cannot be SIB index");
        let reg_lo = reg & 7;
        let base_lo = base.lo();
        let sib = ((scale_bits & 3) << 6) | (idx.lo() << 3) | base_lo;
        if disp == 0 && base_lo != 5 {
            self.emit((reg_lo << 3) | 4);
            self.emit(sib);
        } else if (-128..=127).contains(&disp) {
            self.emit(0x40 | (reg_lo << 3) | 4);
            self.emit(sib);
            self.emit(disp as i8 as u8);
        } else {
            self.emit(0x80 | (reg_lo << 3) | 4);
            self.emit(sib);
            self.emit_i32(disp);
        }
    }

    // --- Stack & misc ---

    pub fn push(&mut self, reg: Reg) {
        self.rex(false, 0, 0, reg.hi());
        self.emit(0x50 | reg.lo());
    }

    pub fn pop(&mut self, reg: Reg) {
        self.rex(false, 0, 0, reg.hi());
        self.emit(0x58 | reg.lo());
    }

    pub fn ret(&mut self) {
        self.emit(0xC3);
    }

    pub fn nop(&mut self) {
        self.emit(0x90);
    }

    // --- Moves (register, immediate, memory) ---

    pub fn mov_rr64(&mut self, dst: Reg, src: Reg) {
        if dst == src {
            return;
        }
        self.rex(true, src.hi(), 0, dst.hi());
        self.emit(0x89);
        self.modrm_reg(src.lo(), dst);
    }

    pub fn mov_rr32(&mut self, dst: Reg, src: Reg) {
        self.rex(false, src.hi(), 0, dst.hi());
        self.emit(0x89);
        self.modrm_reg(src.lo(), dst);
    }

    pub fn mov_ri32(&mut self, dst: Reg, imm: u32) {
        if imm == 0 {
            self.xor_rr32(dst, dst);
            return;
        }
        self.rex(false, 0, 0, dst.hi());
        self.emit(0xB8 | dst.lo());
        self.emit_i32(imm as i32);
    }

    pub fn mov_ri64(&mut self, dst: Reg, imm: u64) {
        if imm <= u64::from(u32::MAX) {
            self.mov_ri32(dst, imm as u32);
            return;
        }
        let s = imm as i64;
        if s >= i64::from(i32::MIN) && s <= i64::from(i32::MAX) {
            self.rex(true, 0, 0, dst.hi());
            self.emit(0xC7);
            self.modrm_reg(0, dst);
            self.emit_i32(s as i32);
            return;
        }
        self.rex(true, 0, 0, dst.hi());
        self.emit(0xB8 | dst.lo());
        self.emit_u64(imm);
    }

    pub fn mov_rm64(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.rex(true, dst.hi(), 0, base.hi());
        self.emit(0x8B);
        self.modrm_mem(dst.lo(), base, disp);
    }

    pub fn mov_mr64(&mut self, base: Reg, disp: i32, src: Reg) {
        self.rex(true, src.hi(), 0, base.hi());
        self.emit(0x89);
        self.modrm_mem(src.lo(), base, disp);
    }

    pub fn mov_rm32(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.rex(false, dst.hi(), 0, base.hi());
        self.emit(0x8B);
        self.modrm_mem(dst.lo(), base, disp);
    }

    pub fn mov_mr32(&mut self, base: Reg, disp: i32, src: Reg) {
        self.rex(false, src.hi(), 0, base.hi());
        self.emit(0x89);
        self.modrm_mem(src.lo(), base, disp);
    }

    pub fn mov_mr16(&mut self, base: Reg, disp: i32, src: Reg) {
        self.emit(0x66);
        self.rex(false, src.hi(), 0, base.hi());
        self.emit(0x89);
        self.modrm_mem(src.lo(), base, disp);
    }

    pub fn mov_mr8(&mut self, base: Reg, disp: i32, src: Reg) {
        if src.hi() != 0 || base.hi() != 0 || (src as u8) >= 4 {
            self.rex_force(false, src.hi(), 0, base.hi());
        }
        self.emit(0x88);
        self.modrm_mem(src.lo(), base, disp);
    }

    pub fn mov_mi32(&mut self, base: Reg, disp: i32, imm: u32) {
        self.rex(false, 0, 0, base.hi());
        self.emit(0xC7);
        self.modrm_mem(0, base, disp);
        self.emit_i32(imm as i32);
    }

    pub fn mov_mi16(&mut self, base: Reg, disp: i32, imm: u16) {
        self.emit(0x66);
        self.rex(false, 0, 0, base.hi());
        self.emit(0xC7);
        self.modrm_mem(0, base, disp);
        self.emit_u16(imm);
    }

    pub fn mov_mi8(&mut self, base: Reg, disp: i32, imm: u8) {
        self.rex(false, 0, 0, base.hi());
        self.emit(0xC6);
        self.modrm_mem(0, base, disp);
        self.emit(imm);
    }

    pub fn movzx_r32_m16(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.rex(false, dst.hi(), 0, base.hi());
        self.emit(0x0F);
        self.emit(0xB7);
        self.modrm_mem(dst.lo(), base, disp);
    }

    pub fn movzx_r32_m8(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.rex(false, dst.hi(), 0, base.hi());
        self.emit(0x0F);
        self.emit(0xB6);
        self.modrm_mem(dst.lo(), base, disp);
    }

    pub fn movzx_r32_r16(&mut self, dst: Reg, src: Reg) {
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0xB7);
        self.modrm_reg(dst.lo(), src);
    }

    pub fn movzx_r32_r8(&mut self, dst: Reg, src: Reg) {
        if dst.hi() != 0 || src.hi() != 0 || (src as u8) >= 4 {
            self.rex_force(false, dst.hi(), 0, src.hi());
        }
        self.emit(0x0F);
        self.emit(0xB6);
        self.modrm_reg(dst.lo(), src);
    }

    pub fn movsx_r64_m16(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.rex(true, dst.hi(), 0, base.hi());
        self.emit(0x0F);
        self.emit(0xBF);
        self.modrm_mem(dst.lo(), base, disp);
    }

    pub fn movsx_r64_r16(&mut self, dst: Reg, src: Reg) {
        self.rex(true, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0xBF);
        self.modrm_reg(dst.lo(), src);
    }

    pub fn movsx_r64_r8(&mut self, dst: Reg, src: Reg) {
        self.rex_force(true, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0xBE);
        self.modrm_reg(dst.lo(), src);
    }

    pub fn movsx_r64_r32(&mut self, dst: Reg, src: Reg) {
        self.rex(true, dst.hi(), 0, src.hi());
        self.emit(0x63);
        self.modrm_reg(dst.lo(), src);
    }

    pub fn movsx_r32_r16(&mut self, dst: Reg, src: Reg) {
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0xBF);
        self.modrm_reg(dst.lo(), src);
    }

    // --- Indexed SIB memory loads / stores / indirect jumps ---

    /// `movzx dst32, word ptr [base + idx * (1 << scale_bits) + disp]`
    pub fn movzx_r32_sib16(&mut self, dst: Reg, base: Reg, idx: Reg, scale_bits: u8, disp: i32) {
        self.rex(false, dst.hi(), idx.hi(), base.hi());
        self.emit(0x0F);
        self.emit(0xB7);
        self.modrm_sib(dst.lo(), base, idx, scale_bits, disp);
    }

    /// `movzx dst32, byte ptr [base + idx * (1 << scale_bits) + disp]`
    pub fn movzx_r32_sib8(&mut self, dst: Reg, base: Reg, idx: Reg, scale_bits: u8, disp: i32) {
        self.rex(false, dst.hi(), idx.hi(), base.hi());
        self.emit(0x0F);
        self.emit(0xB6);
        self.modrm_sib(dst.lo(), base, idx, scale_bits, disp);
    }

    /// `mov word ptr [base + idx * (1 << scale_bits) + disp], src16`
    pub fn mov_sib16_r16(&mut self, base: Reg, idx: Reg, scale_bits: u8, disp: i32, src: Reg) {
        self.emit(0x66);
        self.rex(false, src.hi(), idx.hi(), base.hi());
        self.emit(0x89);
        self.modrm_sib(src.lo(), base, idx, scale_bits, disp);
    }

    /// `mov byte ptr [base + idx * (1 << scale_bits) + disp], src8`
    pub fn mov_sib8_r8(&mut self, base: Reg, idx: Reg, scale_bits: u8, disp: i32, src: Reg) {
        if src.hi() != 0 || idx.hi() != 0 || base.hi() != 0 || (src as u8) >= 4 {
            self.rex_force(false, src.hi(), idx.hi(), base.hi());
        }
        self.emit(0x88);
        self.modrm_sib(src.lo(), base, idx, scale_bits, disp);
    }

    /// `jmp qword ptr [base + idx * (1 << scale_bits) + disp]`
    pub fn jmp_sib64(&mut self, base: Reg, idx: Reg, scale_bits: u8, disp: i32) {
        self.rex(false, 0, idx.hi(), base.hi());
        self.emit(0xFF);
        self.modrm_sib(4, base, idx, scale_bits, disp);
    }

    // --- 64-bit ALU ---

    fn alu_rr64(&mut self, op: u8, dst: Reg, src: Reg) {
        self.rex(true, src.hi(), 0, dst.hi());
        self.emit(op);
        self.modrm_reg(src.lo(), dst);
    }

    fn alu_ri64(&mut self, subop: u8, dst: Reg, imm: i32) {
        self.rex(true, 0, 0, dst.hi());
        if (-128..=127).contains(&imm) {
            self.emit(0x83);
            self.modrm_reg(subop, dst);
            self.emit(imm as i8 as u8);
        } else {
            self.emit(0x81);
            self.modrm_reg(subop, dst);
            self.emit_i32(imm);
        }
    }

    pub fn add_rr64(&mut self, dst: Reg, src: Reg) {
        self.alu_rr64(0x01, dst, src);
    }
    pub fn sub_rr64(&mut self, dst: Reg, src: Reg) {
        self.alu_rr64(0x29, dst, src);
    }
    pub fn and_rr64(&mut self, dst: Reg, src: Reg) {
        self.alu_rr64(0x21, dst, src);
    }
    pub fn or_rr64(&mut self, dst: Reg, src: Reg) {
        self.alu_rr64(0x09, dst, src);
    }
    pub fn xor_rr64(&mut self, dst: Reg, src: Reg) {
        self.alu_rr64(0x31, dst, src);
    }
    pub fn cmp_rr64(&mut self, lhs: Reg, rhs: Reg) {
        self.alu_rr64(0x39, lhs, rhs);
    }
    pub fn test_rr64(&mut self, lhs: Reg, rhs: Reg) {
        self.alu_rr64(0x85, lhs, rhs);
    }

    pub fn add_ri64(&mut self, dst: Reg, imm: i32) {
        self.alu_ri64(0, dst, imm);
    }
    pub fn or_ri64(&mut self, dst: Reg, imm: i32) {
        self.alu_ri64(1, dst, imm);
    }
    pub fn and_ri64(&mut self, dst: Reg, imm: i32) {
        self.alu_ri64(4, dst, imm);
    }
    pub fn sub_ri64(&mut self, dst: Reg, imm: i32) {
        self.alu_ri64(5, dst, imm);
    }
    pub fn xor_ri64(&mut self, dst: Reg, imm: i32) {
        self.alu_ri64(6, dst, imm);
    }
    pub fn cmp_ri64(&mut self, dst: Reg, imm: i32) {
        self.alu_ri64(7, dst, imm);
    }

    pub fn test_ri64(&mut self, dst: Reg, imm: i32) {
        self.rex(true, 0, 0, dst.hi());
        self.emit(0xF7);
        self.modrm_reg(0, dst);
        self.emit_i32(imm);
    }

    pub fn neg_r64(&mut self, dst: Reg) {
        self.rex(true, 0, 0, dst.hi());
        self.emit(0xF7);
        self.modrm_reg(3, dst);
    }

    pub fn imul_rr64(&mut self, dst: Reg, src: Reg) {
        self.rex(true, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0xAF);
        self.modrm_reg(dst.lo(), src);
    }

    // --- 32-bit ALU ---

    fn alu_rr32(&mut self, op: u8, dst: Reg, src: Reg) {
        self.rex(false, src.hi(), 0, dst.hi());
        self.emit(op);
        self.modrm_reg(src.lo(), dst);
    }

    fn alu_ri32(&mut self, subop: u8, dst: Reg, imm: i32) {
        self.rex(false, 0, 0, dst.hi());
        if (-128..=127).contains(&imm) {
            self.emit(0x83);
            self.modrm_reg(subop, dst);
            self.emit(imm as i8 as u8);
        } else {
            self.emit(0x81);
            self.modrm_reg(subop, dst);
            self.emit_i32(imm);
        }
    }

    pub fn add_rr32(&mut self, dst: Reg, src: Reg) {
        self.alu_rr32(0x01, dst, src);
    }
    pub fn sub_rr32(&mut self, dst: Reg, src: Reg) {
        self.alu_rr32(0x29, dst, src);
    }
    pub fn and_rr32(&mut self, dst: Reg, src: Reg) {
        self.alu_rr32(0x21, dst, src);
    }
    pub fn or_rr32(&mut self, dst: Reg, src: Reg) {
        self.alu_rr32(0x09, dst, src);
    }
    pub fn xor_rr32(&mut self, dst: Reg, src: Reg) {
        self.alu_rr32(0x31, dst, src);
    }
    pub fn cmp_rr32(&mut self, lhs: Reg, rhs: Reg) {
        self.alu_rr32(0x39, lhs, rhs);
    }
    pub fn test_rr32(&mut self, lhs: Reg, rhs: Reg) {
        self.alu_rr32(0x85, lhs, rhs);
    }

    pub fn add_ri32(&mut self, dst: Reg, imm: i32) {
        self.alu_ri32(0, dst, imm);
    }
    pub fn or_ri32(&mut self, dst: Reg, imm: i32) {
        self.alu_ri32(1, dst, imm);
    }
    pub fn and_ri32(&mut self, dst: Reg, imm: i32) {
        self.alu_ri32(4, dst, imm);
    }
    pub fn sub_ri32(&mut self, dst: Reg, imm: i32) {
        self.alu_ri32(5, dst, imm);
    }
    pub fn xor_ri32(&mut self, dst: Reg, imm: i32) {
        self.alu_ri32(6, dst, imm);
    }
    pub fn cmp_ri32(&mut self, dst: Reg, imm: i32) {
        self.alu_ri32(7, dst, imm);
    }

    pub fn test_ri32(&mut self, dst: Reg, imm: u32) {
        self.rex(false, 0, 0, dst.hi());
        self.emit(0xF7);
        self.modrm_reg(0, dst);
        self.emit_i32(imm as i32);
    }

    pub fn not_r32(&mut self, dst: Reg) {
        self.rex(false, 0, 0, dst.hi());
        self.emit(0xF7);
        self.modrm_reg(2, dst);
    }

    pub fn neg_r32(&mut self, dst: Reg) {
        self.rex(false, 0, 0, dst.hi());
        self.emit(0xF7);
        self.modrm_reg(3, dst);
    }

    // --- Memory-immediate ALU ---

    pub fn add_mi64(&mut self, base: Reg, disp: i32, imm: i32) {
        self.rex(true, 0, 0, base.hi());
        if (-128..=127).contains(&imm) {
            self.emit(0x83);
            self.modrm_mem(0, base, disp);
            self.emit(imm as i8 as u8);
        } else {
            self.emit(0x81);
            self.modrm_mem(0, base, disp);
            self.emit_i32(imm);
        }
    }

    pub fn cmp_mi64(&mut self, base: Reg, disp: i32, imm: i32) {
        self.rex(true, 0, 0, base.hi());
        if (-128..=127).contains(&imm) {
            self.emit(0x83);
            self.modrm_mem(7, base, disp);
            self.emit(imm as i8 as u8);
        } else {
            self.emit(0x81);
            self.modrm_mem(7, base, disp);
            self.emit_i32(imm);
        }
    }

    pub fn add_mi16(&mut self, base: Reg, disp: i32, imm: u16) {
        self.emit(0x66);
        self.rex(false, 0, 0, base.hi());
        if (imm as i16) >= -128 && (imm as i16) <= 127 {
            self.emit(0x83);
            self.modrm_mem(0, base, disp);
            self.emit(imm as u8);
        } else {
            self.emit(0x81);
            self.modrm_mem(0, base, disp);
            self.emit_u16(imm);
        }
    }

    pub fn or_mi16(&mut self, base: Reg, disp: i32, imm: u16) {
        self.emit(0x66);
        self.rex(false, 0, 0, base.hi());
        self.emit(0x81);
        self.modrm_mem(1, base, disp);
        self.emit_u16(imm);
    }

    pub fn and_mi16(&mut self, base: Reg, disp: i32, imm: u16) {
        self.emit(0x66);
        self.rex(false, 0, 0, base.hi());
        self.emit(0x81);
        self.modrm_mem(4, base, disp);
        self.emit_u16(imm);
    }

    pub fn sub_mi16(&mut self, base: Reg, disp: i32, imm: u16) {
        self.emit(0x66);
        self.rex(false, 0, 0, base.hi());
        self.emit(0x81);
        self.modrm_mem(5, base, disp);
        self.emit_u16(imm);
    }

    pub fn cmp_mi16(&mut self, base: Reg, disp: i32, imm: u16) {
        self.emit(0x66);
        self.rex(false, 0, 0, base.hi());
        self.emit(0x81);
        self.modrm_mem(7, base, disp);
        self.emit_u16(imm);
    }

    pub fn test_mi16(&mut self, base: Reg, disp: i32, imm: u16) {
        self.emit(0x66);
        self.rex(false, 0, 0, base.hi());
        self.emit(0xF7);
        self.modrm_mem(0, base, disp);
        self.emit_u16(imm);
    }

    pub fn test_mi8(&mut self, base: Reg, disp: i32, imm: u8) {
        self.rex(false, 0, 0, base.hi());
        self.emit(0xF6);
        self.modrm_mem(0, base, disp);
        self.emit(imm);
    }

    // --- Shifts (64-bit & 32-bit, imm8 & cl) ---

    fn shift_ri64(&mut self, subop: u8, dst: Reg, count: u8) {
        if count == 0 {
            return;
        }
        self.rex(true, 0, 0, dst.hi());
        if count == 1 {
            self.emit(0xD1);
            self.modrm_reg(subop, dst);
        } else {
            self.emit(0xC1);
            self.modrm_reg(subop, dst);
            self.emit(count & 63);
        }
    }

    fn shift_rcl64(&mut self, subop: u8, dst: Reg) {
        self.rex(true, 0, 0, dst.hi());
        self.emit(0xD3);
        self.modrm_reg(subop, dst);
    }

    fn shift_ri32(&mut self, subop: u8, dst: Reg, count: u8) {
        if count == 0 {
            return;
        }
        self.rex(false, 0, 0, dst.hi());
        if count == 1 {
            self.emit(0xD1);
            self.modrm_reg(subop, dst);
        } else {
            self.emit(0xC1);
            self.modrm_reg(subop, dst);
            self.emit(count & 31);
        }
    }

    pub fn shl_ri64(&mut self, dst: Reg, count: u8) {
        self.shift_ri64(4, dst, count);
    }
    pub fn shr_ri64(&mut self, dst: Reg, count: u8) {
        self.shift_ri64(5, dst, count);
    }
    pub fn sar_ri64(&mut self, dst: Reg, count: u8) {
        self.shift_ri64(7, dst, count);
    }
    pub fn shl_rcl64(&mut self, dst: Reg) {
        self.shift_rcl64(4, dst);
    }
    pub fn shr_rcl64(&mut self, dst: Reg) {
        self.shift_rcl64(5, dst);
    }
    pub fn sar_rcl64(&mut self, dst: Reg) {
        self.shift_rcl64(7, dst);
    }

    pub fn shl_ri32(&mut self, dst: Reg, count: u8) {
        self.shift_ri32(4, dst, count);
    }
    pub fn shr_ri32(&mut self, dst: Reg, count: u8) {
        self.shift_ri32(5, dst, count);
    }
    pub fn sar_ri32(&mut self, dst: Reg, count: u8) {
        self.shift_ri32(7, dst, count);
    }

    // --- Conditional moves / sets ---

    pub fn cmov_rr64(&mut self, cc: Cc, dst: Reg, src: Reg) {
        self.rex(true, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0x40 | (cc as u8));
        self.modrm_reg(dst.lo(), src);
    }

    pub fn cmov_rr32(&mut self, cc: Cc, dst: Reg, src: Reg) {
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0x40 | (cc as u8));
        self.modrm_reg(dst.lo(), src);
    }

    pub fn setcc_r8(&mut self, cc: Cc, dst: Reg) {
        if dst.hi() != 0 || (dst as u8) >= 4 {
            self.rex_force(false, 0, 0, dst.hi());
        }
        self.emit(0x0F);
        self.emit(0x90 | (cc as u8));
        self.modrm_reg(0, dst);
    }

    // --- Branches & calls ---

    pub fn jmp(&mut self, label: Label) {
        self.emit(0xE9);
        let pos = self.code.len();
        self.emit_i32(0);
        self.fixups.push((pos, label.0));
    }

    pub fn jcc(&mut self, cc: Cc, label: Label) {
        self.emit(0x0F);
        self.emit(0x80 | (cc as u8));
        let pos = self.code.len();
        self.emit_i32(0);
        self.fixups.push((pos, label.0));
    }

    /// Emits `jmp rel32` to a fixed byte offset within the shared `CodeMemory`.
    pub fn jmp_buf_offset(&mut self, target_buf_offset: usize) {
        self.emit(0xE9);
        let pos = self.code.len();
        self.emit_i32(0);
        self.abs_fixups.push((pos, target_buf_offset));
    }

    /// Emits `jcc rel32` to a fixed byte offset within the shared `CodeMemory`.
    pub fn jcc_buf_offset(&mut self, cc: Cc, target_buf_offset: usize) {
        self.emit(0x0F);
        self.emit(0x80 | (cc as u8));
        let pos = self.code.len();
        self.emit_i32(0);
        self.abs_fixups.push((pos, target_buf_offset));
    }

    /// Emits `call rel32` to a fixed helper offset within the shared `CodeMemory`.
    pub fn call_buf_offset(&mut self, target_buf_offset: usize) {
        self.emit(0xE8);
        let pos = self.code.len();
        self.emit_i32(0);
        self.abs_fixups.push((pos, target_buf_offset));
    }

    /// Emits `call qword ptr [base + disp]` (indirect C-ABI helper call).
    pub fn call_m64(&mut self, base: Reg, disp: i32) {
        self.rex(false, 0, 0, base.hi());
        self.emit(0xFF);
        self.modrm_mem(2, base, disp);
    }
}
