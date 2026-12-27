//! Portable AArch64 + NEON machine-code emitter for the Gekko JIT.
//!
//! Emits little-endian 32-bit AArch64 instructions covering AAPCS64 integer
//! ALU, shifts/rotates, byte-swaps (`rev`/`rev16`), memory loads/stores,
//! branches (`b rel26` for direct block chaining), and 128-bit NEON Paired
//! Singles (`fadd.2d`, `fsub.2d`, `fmul.2d`, `fcvt.2s.2d`, `fcvt.2d.2s`,
//! `fneg.2d`, `fabs.2d`, `trn1.2d`, `trn2.2d`).

/// 64-bit / 32-bit AArch64 general-purpose register (`0..=30`, `31` = ZR/SP).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
#[allow(dead_code)]
pub enum Reg64 {
    /// Caller-saved / arg 0 / return value.
    X0 = 0,
    /// Caller-saved / arg 1.
    X1 = 1,
    /// Caller-saved / arg 2.
    X2 = 2,
    /// Caller-saved / arg 3.
    X3 = 3,
    /// Caller-saved scratch.
    X4 = 4,
    /// Caller-saved scratch.
    X5 = 5,
    /// Caller-saved scratch.
    X6 = 6,
    /// Caller-saved scratch.
    X7 = 7,
    /// Scratch register.
    X9 = 9,
    /// Scratch register.
    X10 = 10,
    /// Scratch register.
    X11 = 11,
    /// Scratch register.
    X12 = 12,
    /// Scratch register.
    X16 = 16,
    /// Callee-saved: pinned `&mut JitContext`.
    X19 = 19,
    /// Callee-saved: pinned `Gekko::gpr` pointer.
    X20 = 20,
    /// Callee-saved: pinned `Bus::mem1` pointer.
    X21 = 21,
    /// Callee-saved: live Gekko `cycles`.
    X22 = 22,
    /// Callee-saved: live `limit`.
    X23 = 23,
    /// Frame pointer.
    X29 = 29,
    /// Link register.
    X30 = 30,
    /// Stack pointer / zero register encoding (`31`).
    SpOrZr = 31,
}

/// 128-bit AArch64 NEON / FP vector register (`v0`..`v31`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
#[allow(dead_code)]
pub enum VReg {
    /// Vector scratch 0.
    V0 = 0,
    /// Vector scratch 1.
    V1 = 1,
    /// Vector scratch 2.
    V2 = 2,
    /// Vector scratch 3.
    V3 = 3,
}

/// AArch64 condition codes (`b.cond` / `csel` / `cset`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
#[allow(dead_code)]
pub enum Cond {
    /// Equal (`Z == 1`).
    Eq = 0b0000,
    /// Not equal (`Z == 0`).
    Ne = 0b0001,
    /// Carry set / unsigned >= (`C == 1`).
    Cs = 0b0010,
    /// Carry clear / unsigned < (`C == 0`).
    Cc = 0b0011,
    /// Unsigned higher (`C == 1 && Z == 0`).
    Hi = 0b1000,
    /// Unsigned lower or same (`C == 0 || Z == 1`).
    Ls = 0b1001,
    /// Signed >= (`N == V`).
    Ge = 0b1010,
    /// Signed < (`N != V`).
    Lt = 0b1011,
    /// Signed > (`Z == 0 && N == V`).
    Gt = 0b1100,
    /// Signed <= (`Z == 1 || N != V`).
    Le = 0b1101,
}

/// Forward/backward branch label in an [`Asm64`] buffer.
#[derive(Clone, Copy, Debug, Default)]
#[allow(dead_code)]
pub struct Label64 {
    target_word: Option<usize>,
}

/// AArch64 instruction word buffer with label fixups.
#[derive(Default)]
pub struct Asm64 {
    words: Vec<u32>,
    fixups: Vec<(usize, usize, bool, u32)>,
}

#[allow(dead_code)]
impl Asm64 {
    /// Creates an empty AArch64 emitter buffer.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Clears the buffer for reuse without releasing capacity.
    pub fn clear(&mut self) {
        self.words.clear();
        self.fixups.clear();
    }

    /// Current byte offset in the instruction stream.
    #[inline]
    #[must_use]
    pub fn byte_len(&self) -> usize {
        self.words.len() * 4
    }

    /// Returns the assembled 32-bit instruction words.
    #[inline]
    #[must_use]
    pub fn words(&self) -> &[u32] {
        &self.words
    }

    /// Converts the emitted 32-bit words into a little-endian byte vector.
    #[must_use]
    pub fn to_le_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.words.len() * 4);
        for &w in &self.words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }

    /// Appends one raw 32-bit AArch64 instruction word.
    #[inline]
    pub fn emit(&mut self, word: u32) {
        self.words.push(word);
    }

    /// Binds `label` to the current word offset.
    pub fn bind(&mut self, label: &mut Label64) {
        label.target_word = Some(self.words.len());
    }

    /// Encodes an unconditional PC-relative branch `b rel26` from `from` to `to`.
    ///
    /// Returns `None` if the displacement exceeds +/-128 MiB.
    #[must_use]
    pub fn encode_b_rel26(from: usize, to: usize) -> Option<u32> {
        let diff = (to as isize).checked_sub(from as isize)?;
        if (diff & 3) != 0 {
            return None;
        }
        let imm26 = diff >> 2;
        if !(-(1 << 25)..(1 << 25)).contains(&imm26) {
            return None;
        }
        Some(0x1400_0000 | ((imm26 as u32) & 0x03FF_FFFF))
    }

    /// Emits `nop`.
    pub fn nop(&mut self) {
        self.emit(0xD503_201F);
    }

    /// Emits `ret` (returns to `X30`).
    pub fn ret(&mut self) {
        self.emit(0xD65F_03C0);
    }

    /// Emits `br rn`.
    pub fn br(&mut self, rn: Reg64) {
        self.emit(0xD61F_0000 | ((rn as u32) << 5));
    }

    /// Emits `b imm26` (signed word offset).
    pub fn b_words(&mut self, rel_words: i32) {
        self.emit(0x1400_0000 | ((rel_words as u32) & 0x03FF_FFFF));
    }

    /// Overwrites an already-emitted 32-bit word at `word_idx` (e.g. patching a forward branch).
    #[inline]
    pub fn patch_word(&mut self, word_idx: usize, word: u32) {
        self.words[word_idx] = word;
    }

    /// Encodes a PC-relative conditional branch `b.cond rel_words` (signed 19-bit word offset).
    #[inline]
    #[must_use]
    pub const fn encode_b_cond_words(cond: Cond, rel_words: i32) -> u32 {
        0x5400_0000 | (((rel_words as u32) & 0x0007_FFFF) << 5) | (cond as u32)
    }

    /// Emits `b.cond imm19` (signed word offset).
    pub fn b_cond_words(&mut self, cond: Cond, rel_words: i32) {
        self.emit(Self::encode_b_cond_words(cond, rel_words));
    }

    /// Emits `tst wn, #0x20` (`ands wzr, wn, #0x20`) to test PowerPC shift bit 5 (`>= 32`).
    pub fn tst32_bit5(&mut self, rn: Reg64) {
        // 32-bit bitmask immediate for 0x20: N=0, immr=27 (0x1B), imms=0.
        self.emit(0x721B_001F | ((rn as u32) << 5));
    }

    /// Emits `csel wd, wn, wm, cond` (32-bit conditional select; `SpOrZr` = `wzr`).
    pub fn csel32(&mut self, rd: Reg64, rn: Reg64, rm: Reg64, cond: Cond) {
        self.emit(
            0x1A80_0000
                | ((rm as u32) << 16)
                | ((cond as u32) << 12)
                | ((rn as u32) << 5)
                | (rd as u32),
        );
    }

    /// Emits `movz rd, imm16, lsl #(shift16 * 16)` (64-bit).
    pub fn movz64(&mut self, rd: Reg64, imm16: u16, shift16: u32) {
        self.emit(0xD280_0000 | ((shift16 & 3) << 21) | (u32::from(imm16) << 5) | (rd as u32));
    }

    /// Emits `movk rd, imm16, lsl #(shift16 * 16)` (64-bit).
    pub fn movk64(&mut self, rd: Reg64, imm16: u16, shift16: u32) {
        self.emit(0xF280_0000 | ((shift16 & 3) << 21) | (u32::from(imm16) << 5) | (rd as u32));
    }

    /// Loads an arbitrary 32-bit immediate into `wd` using `movz`/`movk`.
    pub fn mov_imm32(&mut self, rd: Reg64, val: u32) {
        let lo = val as u16;
        let hi = (val >> 16) as u16;
        self.emit(0x5280_0000 | (u32::from(lo) << 5) | (rd as u32));
        if hi != 0 {
            self.emit(0x72A0_0000 | (u32::from(hi) << 5) | (rd as u32));
        }
    }

    /// Loads an arbitrary 64-bit immediate into `xd` using `movz` + `movk`.
    pub fn mov_imm64(&mut self, rd: Reg64, val: u64) {
        self.movz64(rd, val as u16, 0);
        for shift in 1..4u32 {
            let chunk = (val >> (shift * 16)) as u16;
            if chunk != 0 {
                self.movk64(rd, chunk, shift);
            }
        }
    }

    /// Emits `add wd, wn, wm` (32-bit).
    pub fn add32(&mut self, rd: Reg64, rn: Reg64, rm: Reg64) {
        self.emit(0x0B00_0000 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
    }

    /// Emits `add xd, xn, #imm12` (64-bit).
    pub fn add64_imm(&mut self, rd: Reg64, rn: Reg64, imm12: u16) {
        self.emit(
            0x9100_0000 | (u32::from(imm12 & 0xFFF) << 10) | ((rn as u32) << 5) | (rd as u32),
        );
    }

    /// Emits `sub wd, wn, wm` (32-bit).
    pub fn sub32(&mut self, rd: Reg64, rn: Reg64, rm: Reg64) {
        self.emit(0x4B00_0000 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
    }

    /// Emits `mul wd, wn, wm` (32-bit: `madd wd, wn, wm, wzr`).
    pub fn mul32(&mut self, rd: Reg64, rn: Reg64, rm: Reg64) {
        self.emit(0x1B00_7C00 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
    }

    /// Emits `and wd, wn, wm` (32-bit).
    pub fn and32(&mut self, rd: Reg64, rn: Reg64, rm: Reg64) {
        self.emit(0x0A00_0000 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
    }

    /// Emits `orr wd, wn, wm` (32-bit).
    pub fn orr32(&mut self, rd: Reg64, rn: Reg64, rm: Reg64) {
        self.emit(0x2A00_0000 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
    }

    /// Emits `eor wd, wn, wm` (32-bit).
    pub fn eor32(&mut self, rd: Reg64, rn: Reg64, rm: Reg64) {
        self.emit(0x4A00_0000 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
    }

    /// Emits `rorv wd, wn, wm` (32-bit rotate right by register).
    pub fn rorv32(&mut self, rd: Reg64, rn: Reg64, rm: Reg64) {
        self.emit(0x1AC0_2C00 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
    }

    /// Emits `lslv wd, wn, wm` (32-bit logical shift left by register).
    pub fn lslv32(&mut self, rd: Reg64, rn: Reg64, rm: Reg64) {
        self.emit(0x1AC0_2000 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
    }

    /// Emits `lsrv wd, wn, wm` (32-bit logical shift right by register).
    pub fn lsrv32(&mut self, rd: Reg64, rn: Reg64, rm: Reg64) {
        self.emit(0x1AC0_2400 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
    }

    /// Emits `asrv wd, wn, wm` (32-bit arithmetic shift right by register).
    pub fn asrv32(&mut self, rd: Reg64, rn: Reg64, rm: Reg64) {
        self.emit(0x1AC0_2800 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
    }

    /// Emits `clz wd, wn` (32-bit count leading zeros).
    pub fn clz32(&mut self, rd: Reg64, rn: Reg64) {
        self.emit(0x5AC0_1000 | ((rn as u32) << 5) | (rd as u32));
    }

    /// Emits `rev wd, wn` (32-bit big-endian byte swap).
    pub fn rev32(&mut self, rd: Reg64, rn: Reg64) {
        self.emit(0x5AC0_0800 | ((rn as u32) << 5) | (rd as u32));
    }

    /// Emits `rev16 wd, wn` (16-bit big-endian byte swap).
    pub fn rev16_32(&mut self, rd: Reg64, rn: Reg64) {
        self.emit(0x5AC0_0400 | ((rn as u32) << 5) | (rd as u32));
    }

    /// Emits `cmp xn, xm` (`subs xzr, xn, xm`).
    pub fn cmp64(&mut self, rn: Reg64, rm: Reg64) {
        self.emit(0xEB00_001F | ((rm as u32) << 16) | ((rn as u32) << 5));
    }

    /// Emits `cmp wn, wm` (`subs wzr, wn, wm`).
    pub fn cmp32(&mut self, rn: Reg64, rm: Reg64) {
        self.emit(0x6B00_001F | ((rm as u32) << 16) | ((rn as u32) << 5));
    }

    /// Emits `ldr wt, [xn, #offset]` (scaled unsigned 4-byte offset).
    pub fn ldr32(&mut self, rt: Reg64, rn: Reg64, offset: u32) {
        debug_assert_eq!(offset & 3, 0);
        self.emit(0xB940_0000 | (((offset >> 2) & 0xFFF) << 10) | ((rn as u32) << 5) | (rt as u32));
    }

    /// Emits `str wt, [xn, #offset]` (scaled unsigned 4-byte offset).
    pub fn str32(&mut self, rt: Reg64, rn: Reg64, offset: u32) {
        debug_assert_eq!(offset & 3, 0);
        self.emit(0xB900_0000 | (((offset >> 2) & 0xFFF) << 10) | ((rn as u32) << 5) | (rt as u32));
    }

    /// Emits `ldr xt, [xn, #offset]` (scaled unsigned 8-byte offset).
    pub fn ldr64(&mut self, rt: Reg64, rn: Reg64, offset: u32) {
        debug_assert_eq!(offset & 7, 0);
        self.emit(0xF940_0000 | (((offset >> 3) & 0xFFF) << 10) | ((rn as u32) << 5) | (rt as u32));
    }

    /// Emits `str xt, [xn, #offset]` (scaled unsigned 8-byte offset).
    pub fn str64(&mut self, rt: Reg64, rn: Reg64, offset: u32) {
        debug_assert_eq!(offset & 7, 0);
        self.emit(0xF900_0000 | (((offset >> 3) & 0xFFF) << 10) | ((rn as u32) << 5) | (rt as u32));
    }

    /// Emits `ldr qt, [xn, #offset]` (128-bit NEON load for Paired Singles, 16-byte aligned).
    pub fn ldr_q(&mut self, vt: VReg, rn: Reg64, offset: u32) {
        debug_assert_eq!(offset & 15, 0);
        self.emit(0x3DC0_0000 | (((offset >> 4) & 0xFFF) << 10) | ((rn as u32) << 5) | (vt as u32));
    }

    /// Emits `str qt, [xn, #offset]` (128-bit NEON store for Paired Singles, 16-byte aligned).
    pub fn str_q(&mut self, vt: VReg, rn: Reg64, offset: u32) {
        debug_assert_eq!(offset & 15, 0);
        self.emit(0x3D80_0000 | (((offset >> 4) & 0xFFF) << 10) | ((rn as u32) << 5) | (vt as u32));
    }

    /// Emits `stp xt1, xt2, [sp, #-16]!` (pre-indexed stack push).
    pub fn push_pair(&mut self, rt1: Reg64, rt2: Reg64) {
        self.emit(0xA9BF_03E0 | ((rt2 as u32) << 10) | (rt1 as u32));
    }

    /// Emits `ldp xt1, xt2, [sp], #16` (post-indexed stack pop).
    pub fn pop_pair(&mut self, rt1: Reg64, rt2: Reg64) {
        self.emit(0xA8C1_03E0 | ((rt2 as u32) << 10) | (rt1 as u32));
    }

    // --- NEON 2x64-bit / 2x32-bit Paired Singles instructions ---

    /// Emits NEON `fadd vd.2d, vn.2d, vm.2d` (Paired Singles `ps_add` double lane sum).
    pub fn fadd_2d(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit(0x4E60_D400 | ((vm as u32) << 16) | ((vn as u32) << 5) | (vd as u32));
    }

    /// Emits NEON `fsub vd.2d, vn.2d, vm.2d` (Paired Singles `ps_sub`).
    pub fn fsub_2d(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit(0x4EE0_D400 | ((vm as u32) << 16) | ((vn as u32) << 5) | (vd as u32));
    }

    /// Emits NEON `fmul vd.2d, vn.2d, vm.2d` (Paired Singles `ps_mul`).
    pub fn fmul_2d(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit(0x6E60_DC00 | ((vm as u32) << 16) | ((vn as u32) << 5) | (vd as u32));
    }

    /// Emits NEON `fneg vd.2d, vn.2d` (Paired Singles `ps_neg`).
    pub fn fneg_2d(&mut self, vd: VReg, vn: VReg) {
        self.emit(0x6EE0_F800 | ((vn as u32) << 5) | (vd as u32));
    }

    /// Emits NEON `fabs vd.2d, vn.2d` (Paired Singles `ps_abs`).
    pub fn fabs_2d(&mut self, vd: VReg, vn: VReg) {
        self.emit(0x4EE0_F800 | ((vn as u32) << 5) | (vd as u32));
    }

    /// Emits NEON `fcvtn vd.2s, vn.2d` (round both Paired Single lanes to IEEE-754 single).
    pub fn fcvtn_2s_2d(&mut self, vd: VReg, vn: VReg) {
        self.emit(0x0E61_6800 | ((vn as u32) << 5) | (vd as u32));
    }

    /// Emits NEON `fcvtl vd.2d, vn.2s` (widen both Paired Single lanes back to `f64`).
    pub fn fcvtl_2d_2s(&mut self, vd: VReg, vn: VReg) {
        self.emit(0x0E61_7800 | ((vn as u32) << 5) | (vd as u32));
    }

    /// Emits NEON `trn1 vd.2d, vn.2d, vm.2d` (`ps_merge00`: `[vn.ps0, vm.ps0]`).
    pub fn trn1_2d(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit(0x4EC0_2800 | ((vm as u32) << 16) | ((vn as u32) << 5) | (vd as u32));
    }

    /// Emits NEON `trn2 vd.2d, vn.2d, vm.2d` (`ps_merge11`: `[vn.ps1, vm.ps1]`).
    pub fn trn2_2d(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit(0x4EC0_6800 | ((vm as u32) << 16) | ((vn as u32) << 5) | (vd as u32));
    }

    /// Emits NEON `ext vd.16b, vn.16b, vm.16b, #8` (`ps_merge10`: `[vn.ps1, vm.ps0]`).
    pub fn ext_8(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit(0x6E00_4000 | ((vm as u32) << 16) | ((vn as u32) << 5) | (vd as u32));
    }

    /// Records a placeholder `b` or `b.cond` fixup (unused helper kept for full patching API).
    #[allow(dead_code)]
    pub fn emit_branch_placeholder(&mut self, is_cond: bool, cond: u32) -> usize {
        let idx = self.words.len();
        self.fixups.push((idx, 0, is_cond, cond));
        self.emit(0xD503_201F);
        idx
    }
}
