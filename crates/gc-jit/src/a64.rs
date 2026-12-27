//! Portable AArch64 + NEON machine-code emitter for the Gekko JIT.
//!
//! Emits little-endian 32-bit AArch64 instruction words with forward/backward
//! label fixups (`b`, `bl`, `b.cond`, `cbz`/`cbnz`, `tbz`/`tbnz`, `adr`), the
//! full A64 integer ALU (shifted/extended register and immediate forms, the
//! logical bitmask-immediate encoder, `ubfm`/`sbfm`/`bfm`/`extr`, `madd`/`msub`/
//! `smull`/`umulh`, `csel`/`csinc`/`cset`, `adc`/`sbc`, `rev`/`rev16`/`clz`),
//! scaled/unscaled/register-offset loads and stores, `ldp`/`stp`, and the
//! scalar + 128-bit NEON floating-point subset used for Paired Singles.
//!
//! The emitter is architecture-independent Rust, so encodings are unit-tested
//! on every host (including `x86_64`).

#![allow(dead_code)]

/// 64-bit / 32-bit AArch64 general-purpose register (`0..=30`, `31` = ZR or SP
/// depending on the instruction).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Reg64 {
    X0 = 0,
    X1 = 1,
    X2 = 2,
    X3 = 3,
    X4 = 4,
    X5 = 5,
    X6 = 6,
    X7 = 7,
    X8 = 8,
    X9 = 9,
    X10 = 10,
    X11 = 11,
    X12 = 12,
    X13 = 13,
    X14 = 14,
    X15 = 15,
    X16 = 16,
    X17 = 17,
    /// Platform register (never touched: Darwin / Android shadow call stack).
    X18 = 18,
    X19 = 19,
    X20 = 20,
    X21 = 21,
    X22 = 22,
    X23 = 23,
    X24 = 24,
    X25 = 25,
    X26 = 26,
    X27 = 27,
    X28 = 28,
    /// Frame pointer.
    X29 = 29,
    /// Link register.
    X30 = 30,
    /// Zero register (`wzr`/`xzr`) or stack pointer (`sp`), by instruction class.
    SpOrZr = 31,
}

impl Reg64 {
    /// Zero register alias (`xzr` / `wzr`).
    pub const ZR: Self = Self::SpOrZr;
    /// Stack pointer alias (`sp`), valid only in add/sub-immediate and load/store bases.
    pub const SP: Self = Self::SpOrZr;

    /// Hardware register number.
    #[inline]
    #[must_use]
    pub const fn num(self) -> u32 {
        self as u32
    }
}

/// 128-bit AArch64 NEON / FP vector register (`v0`..`v31`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum VReg {
    V0 = 0,
    V1 = 1,
    V2 = 2,
    V3 = 3,
    V4 = 4,
    V5 = 5,
    V6 = 6,
    V7 = 7,
    V8 = 8,
    V9 = 9,
    V10 = 10,
    V11 = 11,
    V12 = 12,
    V13 = 13,
    V14 = 14,
    V15 = 15,
    V16 = 16,
    V17 = 17,
    V18 = 18,
    V19 = 19,
    V20 = 20,
    V21 = 21,
    V22 = 22,
    V23 = 23,
    V24 = 24,
    V25 = 25,
    V26 = 26,
    V27 = 27,
    V28 = 28,
    V29 = 29,
    V30 = 30,
    V31 = 31,
}

impl VReg {
    /// Hardware register number.
    #[inline]
    #[must_use]
    pub const fn num(self) -> u32 {
        self as u32
    }
}

/// AArch64 condition codes (`b.cond` / `csel` / `cset` / `fcsel` / `ccmp`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Cond {
    /// Equal (`Z == 1`).
    Eq = 0b0000,
    /// Not equal (`Z == 0`).
    Ne = 0b0001,
    /// Carry set / unsigned >= (`C == 1`).
    Cs = 0b0010,
    /// Carry clear / unsigned < (`C == 0`).
    Cc = 0b0011,
    /// Negative (`N == 1`).
    Mi = 0b0100,
    /// Positive or zero (`N == 0`).
    Pl = 0b0101,
    /// Overflow (`V == 1`).
    Vs = 0b0110,
    /// No overflow (`V == 0`).
    Vc = 0b0111,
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
    /// Always.
    Al = 0b1110,
}

impl Cond {
    /// Logical inverse condition.
    #[must_use]
    pub const fn invert(self) -> Self {
        match self {
            Self::Eq => Self::Ne,
            Self::Ne => Self::Eq,
            Self::Cs => Self::Cc,
            Self::Cc => Self::Cs,
            Self::Mi => Self::Pl,
            Self::Pl => Self::Mi,
            Self::Vs => Self::Vc,
            Self::Vc => Self::Vs,
            Self::Hi => Self::Ls,
            Self::Ls => Self::Hi,
            Self::Ge => Self::Lt,
            Self::Lt => Self::Ge,
            Self::Gt => Self::Le,
            Self::Le => Self::Gt,
            Self::Al => Self::Al,
        }
    }
}

/// Shift applied to the second operand of a shifted-register data-processing op.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Shift {
    /// Logical shift left.
    Lsl = 0,
    /// Logical shift right.
    Lsr = 1,
    /// Arithmetic shift right.
    Asr = 2,
    /// Rotate right (logical ops only).
    Ror = 3,
}

/// Forward/backward branch label in an [`Asm64`] buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Label64(u32);

#[derive(Clone, Copy, Debug)]
enum FixKind {
    /// `b` / `bl` imm26.
    Imm26,
    /// `b.cond` / `cbz` / `cbnz` / `ldr literal` imm19 at bits `[23:5]`.
    Imm19,
    /// `tbz` / `tbnz` imm14 at bits `[18:5]`.
    Imm14,
    /// `adr` imm21 split `immlo [30:29]` / `immhi [23:5]`.
    Adr21,
}

/// AArch64 instruction word buffer with label fixups.
#[derive(Default)]
pub struct Asm64 {
    words: Vec<u32>,
    labels: Vec<Option<u32>>,
    fixups: Vec<(u32, Label64, FixKind)>,
}

/// Encodes a 32-bit or 64-bit logical (bitmask) immediate as `(N, immr, imms)`.
///
/// Returns `None` if `imm` is not representable (all-zeros, all-ones, or not a
/// replicated rotated run of ones).
#[must_use]
pub fn encode_bitmask_imm(imm: u64, is64: bool) -> Option<(u32, u32, u32)> {
    let imm = if is64 {
        imm
    } else {
        let v = imm & 0xFFFF_FFFF;
        v | (v << 32)
    };
    if imm == 0 || imm == u64::MAX {
        return None;
    }
    let mut size = 64u32;
    while size > 2 {
        let half = size / 2;
        let mask = (1u64 << half) - 1;
        if (imm & mask) != ((imm >> half) & mask) {
            break;
        }
        size = half;
    }
    let emask = if size == 64 { u64::MAX } else { (1u64 << size) - 1 };
    let elem = imm & emask;
    let ones = elem.count_ones();
    if ones == 0 || ones >= size {
        return None;
    }
    let run = if ones == 64 { u64::MAX } else { (1u64 << ones) - 1 };
    let ror =
        |v: u64, r: u32| -> u64 { if r == 0 { v } else { ((v >> r) | (v << (size - r))) & emask } };
    let mut immr = None;
    for r in 0..size {
        if ror(run, r) == elem {
            immr = Some(r);
            break;
        }
    }
    let immr = immr?;
    let n = u32::from(size == 64);
    let imms = ((!(size - 1) << 1) & 0x3F) | (ones - 1);
    Some((n, immr, imms))
}

#[inline]
const fn rd(r: Reg64) -> u32 {
    r as u32
}
#[inline]
const fn rn(r: Reg64) -> u32 {
    (r as u32) << 5
}
#[inline]
const fn rm(r: Reg64) -> u32 {
    (r as u32) << 16
}
#[inline]
const fn ra(r: Reg64) -> u32 {
    (r as u32) << 10
}
#[inline]
const fn vd(r: VReg) -> u32 {
    r as u32
}
#[inline]
const fn vn(r: VReg) -> u32 {
    (r as u32) << 5
}
#[inline]
const fn vm(r: VReg) -> u32 {
    (r as u32) << 16
}
#[inline]
const fn va(r: VReg) -> u32 {
    (r as u32) << 10
}
#[inline]
const fn sf(is64: bool) -> u32 {
    if is64 { 0x8000_0000 } else { 0 }
}

impl Asm64 {
    /// Creates an empty AArch64 emitter buffer.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Clears the buffer for reuse without releasing capacity.
    pub fn clear(&mut self) {
        self.words.clear();
        self.labels.clear();
        self.fixups.clear();
    }

    /// Current byte offset in the instruction stream.
    #[inline]
    #[must_use]
    pub fn byte_len(&self) -> usize {
        self.words.len() * 4
    }

    /// Current word index in the instruction stream.
    #[inline]
    #[must_use]
    pub fn word_len(&self) -> usize {
        self.words.len()
    }

    /// Returns the assembled 32-bit instruction words (fixups resolved only after [`Self::finish`]).
    #[inline]
    #[must_use]
    pub fn words(&self) -> &[u32] {
        &self.words
    }

    /// Resolves all label fixups (panicking on an unbound label or out-of-range branch).
    pub fn finish(&mut self) {
        for &(at, label, kind) in &self.fixups {
            let target = self.labels[label.0 as usize].expect("unbound AArch64 label");
            let rel = i64::from(target) - i64::from(at);
            let w = &mut self.words[at as usize];
            match kind {
                FixKind::Imm26 => {
                    assert!((-(1i64 << 25)..(1i64 << 25)).contains(&rel), "b out of range");
                    *w = (*w & 0xFC00_0000) | ((rel as u32) & 0x03FF_FFFF);
                }
                FixKind::Imm19 => {
                    assert!((-(1i64 << 18)..(1i64 << 18)).contains(&rel), "b.cond out of range");
                    *w = (*w & 0xFF00_001F) | (((rel as u32) & 0x7_FFFF) << 5);
                }
                FixKind::Imm14 => {
                    assert!((-(1i64 << 13)..(1i64 << 13)).contains(&rel), "tbz out of range");
                    *w = (*w & 0xFFF8_001F) | (((rel as u32) & 0x3FFF) << 5);
                }
                FixKind::Adr21 => {
                    let bytes = rel * 4;
                    assert!((-(1i64 << 20)..(1i64 << 20)).contains(&bytes), "adr out of range");
                    let b = bytes as u32;
                    *w = (*w & 0x9F00_001F) | ((b & 3) << 29) | (((b >> 2) & 0x7_FFFF) << 5);
                }
            }
        }
        self.fixups.clear();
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

    /// Overwrites an already-emitted 32-bit word at `word_idx`.
    #[inline]
    pub fn patch_word(&mut self, word_idx: usize, word: u32) {
        self.words[word_idx] = word;
    }

    /// Allocates a new unbound label.
    pub fn label(&mut self) -> Label64 {
        let id = self.labels.len() as u32;
        self.labels.push(None);
        Label64(id)
    }

    /// Binds `label` to the current word offset.
    pub fn bind(&mut self, label: Label64) {
        debug_assert!(self.labels[label.0 as usize].is_none(), "label bound twice");
        self.labels[label.0 as usize] = Some(self.words.len() as u32);
    }

    /// Returns `true` if `label` is already bound.
    #[must_use]
    pub fn is_bound(&self, label: Label64) -> bool {
        self.labels[label.0 as usize].is_some()
    }

    /// Byte offset of a bound label.
    #[must_use]
    pub fn label_offset(&self, label: Label64) -> usize {
        self.labels[label.0 as usize].expect("unbound AArch64 label") as usize * 4
    }

    fn emit_fix(&mut self, word: u32, label: Label64, kind: FixKind) {
        let at = self.words.len() as u32;
        self.fixups.push((at, label, kind));
        self.words.push(word);
    }

    // ------------------------------------------------------------------
    // Branches
    // ------------------------------------------------------------------

    /// Encodes an unconditional PC-relative branch `b rel26` from byte `from` to byte `to`.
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

    /// Encodes `bl rel26` from byte `from` to byte `to`.
    #[must_use]
    pub fn encode_bl_rel26(from: usize, to: usize) -> Option<u32> {
        Self::encode_b_rel26(from, to).map(|w| w | 0x8000_0000)
    }

    /// Encodes a PC-relative conditional branch `b.cond rel_words` (signed 19-bit word offset).
    #[inline]
    #[must_use]
    pub const fn encode_b_cond_words(cond: Cond, rel_words: i32) -> u32 {
        0x5400_0000 | (((rel_words as u32) & 0x0007_FFFF) << 5) | (cond as u32)
    }

    /// Emits `b label`.
    pub fn b(&mut self, label: Label64) {
        self.emit_fix(0x1400_0000, label, FixKind::Imm26);
    }

    /// Emits `bl label`.
    pub fn bl(&mut self, label: Label64) {
        self.emit_fix(0x9400_0000, label, FixKind::Imm26);
    }

    /// Emits `b imm26` with a raw signed word offset (patch slot placeholder).
    pub fn b_words(&mut self, rel_words: i32) {
        self.emit(0x1400_0000 | ((rel_words as u32) & 0x03FF_FFFF));
    }

    /// Emits `b.cond label`.
    pub fn b_cond(&mut self, cond: Cond, label: Label64) {
        self.emit_fix(0x5400_0000 | (cond as u32), label, FixKind::Imm19);
    }

    /// Emits `cbz wt/xt, label`.
    pub fn cbz(&mut self, is64: bool, rt: Reg64, label: Label64) {
        self.emit_fix(sf(is64) | 0x3400_0000 | rd(rt), label, FixKind::Imm19);
    }

    /// Emits `cbnz wt/xt, label`.
    pub fn cbnz(&mut self, is64: bool, rt: Reg64, label: Label64) {
        self.emit_fix(sf(is64) | 0x3500_0000 | rd(rt), label, FixKind::Imm19);
    }

    /// Emits `tbz xt, #bit, label`.
    pub fn tbz(&mut self, rt: Reg64, bit: u32, label: Label64) {
        let w = 0x3600_0000 | ((bit >> 5) << 31) | ((bit & 31) << 19) | rd(rt);
        self.emit_fix(w, label, FixKind::Imm14);
    }

    /// Emits `tbnz xt, #bit, label`.
    pub fn tbnz(&mut self, rt: Reg64, bit: u32, label: Label64) {
        let w = 0x3700_0000 | ((bit >> 5) << 31) | ((bit & 31) << 19) | rd(rt);
        self.emit_fix(w, label, FixKind::Imm14);
    }

    /// Emits `adr xd, label`.
    pub fn adr(&mut self, xd: Reg64, label: Label64) {
        self.emit_fix(0x1000_0000 | rd(xd), label, FixKind::Adr21);
    }

    /// Emits `br xn`.
    pub fn br(&mut self, xn: Reg64) {
        self.emit(0xD61F_0000 | rn(xn));
    }

    /// Emits `blr xn`.
    pub fn blr(&mut self, xn: Reg64) {
        self.emit(0xD63F_0000 | rn(xn));
    }

    /// Emits `ret` (returns to `X30`).
    pub fn ret(&mut self) {
        self.emit(0xD65F_03C0);
    }

    /// Emits `nop`.
    pub fn nop(&mut self) {
        self.emit(0xD503_201F);
    }

    /// Emits `brk #imm16`.
    pub fn brk(&mut self, imm16: u16) {
        self.emit(0xD420_0000 | (u32::from(imm16) << 5));
    }

    // ------------------------------------------------------------------
    // Moves & immediates
    // ------------------------------------------------------------------

    /// Emits `movz rd, #imm16, lsl #(hw * 16)`.
    pub fn movz(&mut self, is64: bool, d: Reg64, imm16: u16, hw: u32) {
        self.emit(sf(is64) | 0x5280_0000 | ((hw & 3) << 21) | (u32::from(imm16) << 5) | rd(d));
    }

    /// Emits `movn rd, #imm16, lsl #(hw * 16)`.
    pub fn movn(&mut self, is64: bool, d: Reg64, imm16: u16, hw: u32) {
        self.emit(sf(is64) | 0x1280_0000 | ((hw & 3) << 21) | (u32::from(imm16) << 5) | rd(d));
    }

    /// Emits `movk rd, #imm16, lsl #(hw * 16)`.
    pub fn movk(&mut self, is64: bool, d: Reg64, imm16: u16, hw: u32) {
        self.emit(sf(is64) | 0x7280_0000 | ((hw & 3) << 21) | (u32::from(imm16) << 5) | rd(d));
    }

    /// Emits `movz xd, imm16, lsl #(shift16 * 16)` (legacy 64-bit helper).
    pub fn movz64(&mut self, d: Reg64, imm16: u16, shift16: u32) {
        self.movz(true, d, imm16, shift16);
    }

    /// Emits `movk xd, imm16, lsl #(shift16 * 16)` (legacy 64-bit helper).
    pub fn movk64(&mut self, d: Reg64, imm16: u16, shift16: u32) {
        self.movk(true, d, imm16, shift16);
    }

    /// Loads an arbitrary 32-bit immediate into `wd` (1 or 2 instructions).
    pub fn mov_imm32(&mut self, d: Reg64, val: u32) {
        let lo = val as u16;
        let hi = (val >> 16) as u16;
        if hi == 0 {
            self.movz(false, d, lo, 0);
        } else if lo == 0 {
            self.movz(false, d, hi, 1);
        } else if hi == 0xFFFF {
            self.movn(false, d, !lo, 0);
        } else if lo == 0xFFFF {
            self.movn(false, d, !hi, 1);
        } else if let Some((n, immr, imms)) = encode_bitmask_imm(u64::from(val), false) {
            // orr wd, wzr, #imm
            self.emit(
                0x3200_0000 | (n << 22) | (immr << 16) | (imms << 10) | rn(Reg64::ZR) | rd(d),
            );
        } else {
            self.movz(false, d, lo, 0);
            self.movk(false, d, hi, 1);
        }
    }

    /// Loads an arbitrary 64-bit immediate into `xd` (1 to 4 instructions).
    pub fn mov_imm64(&mut self, d: Reg64, val: u64) {
        if val >> 32 == 0 {
            self.mov_imm32(d, val as u32);
            return;
        }
        if let Some((n, immr, imms)) = encode_bitmask_imm(val, true) {
            self.emit(
                0xB200_0000 | (n << 22) | (immr << 16) | (imms << 10) | rn(Reg64::ZR) | rd(d),
            );
            return;
        }
        let chunks = [val as u16, (val >> 16) as u16, (val >> 32) as u16, (val >> 48) as u16];
        let ones = chunks.iter().filter(|&&c| c == 0xFFFF).count();
        let zeros = chunks.iter().filter(|&&c| c == 0).count();
        if ones > zeros {
            let mut first = true;
            for (i, &c) in chunks.iter().enumerate() {
                if c != 0xFFFF {
                    if first {
                        self.movn(true, d, !c, i as u32);
                        first = false;
                    } else {
                        self.movk(true, d, c, i as u32);
                    }
                }
            }
        } else {
            let mut first = true;
            for (i, &c) in chunks.iter().enumerate() {
                if c != 0 {
                    if first {
                        self.movz(true, d, c, i as u32);
                        first = false;
                    } else {
                        self.movk(true, d, c, i as u32);
                    }
                }
            }
            if first {
                self.movz(true, d, 0, 0);
            }
        }
    }

    /// Emits `mov wd, wn` (`orr wd, wzr, wn`).
    pub fn mov32(&mut self, d: Reg64, n: Reg64) {
        self.emit(0x2A00_0000 | rm(n) | rn(Reg64::ZR) | rd(d));
    }

    /// Emits `mov xd, xn` (`orr xd, xzr, xn`).
    pub fn mov64(&mut self, d: Reg64, n: Reg64) {
        self.emit(0xAA00_0000 | rm(n) | rn(Reg64::ZR) | rd(d));
    }

    /// Emits `mov xd, sp` / `mov sp, xn` (`add xd, xn, #0`).
    pub fn mov_sp(&mut self, d: Reg64, n: Reg64) {
        self.emit(0x9100_0000 | rn(n) | rd(d));
    }

    // ------------------------------------------------------------------
    // Add / subtract
    // ------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn addsub_shifted(
        &mut self,
        base: u32,
        is64: bool,
        d: Reg64,
        n: Reg64,
        m: Reg64,
        sh: Shift,
        amt: u32,
    ) {
        self.emit(
            sf(is64) | base | ((sh as u32) << 22) | rm(m) | ((amt & 63) << 10) | rn(n) | rd(d),
        );
    }

    /// Emits `add rd, rn, rm{, shift #amt}`.
    pub fn add_rs(&mut self, is64: bool, d: Reg64, n: Reg64, m: Reg64, sh: Shift, amt: u32) {
        self.addsub_shifted(0x0B00_0000, is64, d, n, m, sh, amt);
    }

    /// Emits `adds rd, rn, rm{, shift #amt}`.
    pub fn adds_rs(&mut self, is64: bool, d: Reg64, n: Reg64, m: Reg64, sh: Shift, amt: u32) {
        self.addsub_shifted(0x2B00_0000, is64, d, n, m, sh, amt);
    }

    /// Emits `sub rd, rn, rm{, shift #amt}`.
    pub fn sub_rs(&mut self, is64: bool, d: Reg64, n: Reg64, m: Reg64, sh: Shift, amt: u32) {
        self.addsub_shifted(0x4B00_0000, is64, d, n, m, sh, amt);
    }

    /// Emits `subs rd, rn, rm{, shift #amt}`.
    pub fn subs_rs(&mut self, is64: bool, d: Reg64, n: Reg64, m: Reg64, sh: Shift, amt: u32) {
        self.addsub_shifted(0x6B00_0000, is64, d, n, m, sh, amt);
    }

    /// Emits `add wd, wn, wm`.
    pub fn add32(&mut self, d: Reg64, n: Reg64, m: Reg64) {
        self.add_rs(false, d, n, m, Shift::Lsl, 0);
    }

    /// Emits `add xd, xn, xm`.
    pub fn add64(&mut self, d: Reg64, n: Reg64, m: Reg64) {
        self.add_rs(true, d, n, m, Shift::Lsl, 0);
    }

    /// Emits `adds wd, wn, wm`.
    pub fn adds32(&mut self, d: Reg64, n: Reg64, m: Reg64) {
        self.adds_rs(false, d, n, m, Shift::Lsl, 0);
    }

    /// Emits `sub wd, wn, wm`.
    pub fn sub32(&mut self, d: Reg64, n: Reg64, m: Reg64) {
        self.sub_rs(false, d, n, m, Shift::Lsl, 0);
    }

    /// Emits `sub xd, xn, xm`.
    pub fn sub64(&mut self, d: Reg64, n: Reg64, m: Reg64) {
        self.sub_rs(true, d, n, m, Shift::Lsl, 0);
    }

    /// Emits `subs wd, wn, wm`.
    pub fn subs32(&mut self, d: Reg64, n: Reg64, m: Reg64) {
        self.subs_rs(false, d, n, m, Shift::Lsl, 0);
    }

    /// Emits `cmp wn, wm`.
    pub fn cmp32(&mut self, n: Reg64, m: Reg64) {
        self.subs_rs(false, Reg64::ZR, n, m, Shift::Lsl, 0);
    }

    /// Emits `cmp xn, xm`.
    pub fn cmp64(&mut self, n: Reg64, m: Reg64) {
        self.subs_rs(true, Reg64::ZR, n, m, Shift::Lsl, 0);
    }

    /// Emits `cmn wn, wm` (`adds wzr, wn, wm`).
    pub fn cmn32(&mut self, n: Reg64, m: Reg64) {
        self.adds_rs(false, Reg64::ZR, n, m, Shift::Lsl, 0);
    }

    /// Emits `neg wd, wm` (`sub wd, wzr, wm`).
    pub fn neg32(&mut self, d: Reg64, m: Reg64) {
        self.sub_rs(false, d, Reg64::ZR, m, Shift::Lsl, 0);
    }

    /// Emits `negs wd, wm` (`subs wd, wzr, wm`).
    pub fn negs32(&mut self, d: Reg64, m: Reg64) {
        self.subs_rs(false, d, Reg64::ZR, m, Shift::Lsl, 0);
    }

    /// Emits `add xd, xn, wm, uxtw #amt` (64-bit base + zero-extended 32-bit index).
    pub fn add64_uxtw(&mut self, d: Reg64, n: Reg64, m: Reg64, amt: u32) {
        self.emit(0x8B20_4000 | rm(m) | ((amt & 7) << 10) | rn(n) | rd(d));
    }

    fn addsub_imm(&mut self, base: u32, is64: bool, d: Reg64, n: Reg64, imm12: u32, lsl12: bool) {
        debug_assert!(imm12 < 4096);
        self.emit(
            sf(is64) | base | (u32::from(lsl12) << 22) | ((imm12 & 0xFFF) << 10) | rn(n) | rd(d),
        );
    }

    /// Returns `Some((imm12, lsl12))` if `v` is an add/sub immediate.
    #[must_use]
    pub const fn addsub_imm_enc(v: u64) -> Option<(u32, bool)> {
        if v < 4096 {
            Some((v as u32, false))
        } else if (v & 0xFFF) == 0 && v < (1 << 24) {
            Some(((v >> 12) as u32, true))
        } else {
            None
        }
    }

    /// Emits `add rd, rn, #imm12{, lsl #12}` (`31` = SP for `rd`/`rn`).
    pub fn add_imm(&mut self, is64: bool, d: Reg64, n: Reg64, imm12: u32, lsl12: bool) {
        self.addsub_imm(0x1100_0000, is64, d, n, imm12, lsl12);
    }

    /// Emits `adds rd, rn, #imm12{, lsl #12}`.
    pub fn adds_imm(&mut self, is64: bool, d: Reg64, n: Reg64, imm12: u32, lsl12: bool) {
        self.addsub_imm(0x3100_0000, is64, d, n, imm12, lsl12);
    }

    /// Emits `sub rd, rn, #imm12{, lsl #12}` (`31` = SP for `rd`/`rn`).
    pub fn sub_imm(&mut self, is64: bool, d: Reg64, n: Reg64, imm12: u32, lsl12: bool) {
        self.addsub_imm(0x5100_0000, is64, d, n, imm12, lsl12);
    }

    /// Emits `subs rd, rn, #imm12{, lsl #12}`.
    pub fn subs_imm(&mut self, is64: bool, d: Reg64, n: Reg64, imm12: u32, lsl12: bool) {
        self.addsub_imm(0x7100_0000, is64, d, n, imm12, lsl12);
    }

    /// Emits `add xd, xn, #imm12` (legacy 64-bit helper).
    pub fn add64_imm(&mut self, d: Reg64, n: Reg64, imm12: u16) {
        self.add_imm(true, d, n, u32::from(imm12 & 0xFFF), false);
    }

    /// Adds an arbitrary 32-bit constant: `wd = wn + val` (uses `scratch` if not encodable).
    pub fn add32_const(&mut self, d: Reg64, n: Reg64, val: u32, scratch: Reg64) {
        if val == 0 {
            if d != n {
                self.mov32(d, n);
            }
        } else if let Some((imm, sh)) = Self::addsub_imm_enc(u64::from(val)) {
            self.add_imm(false, d, n, imm, sh);
        } else if let Some((imm, sh)) = Self::addsub_imm_enc(u64::from(val.wrapping_neg())) {
            self.sub_imm(false, d, n, imm, sh);
        } else {
            self.mov_imm32(scratch, val);
            self.add32(d, n, scratch);
        }
    }

    /// Adds an arbitrary signed 64-bit constant: `xd = xn + val` (uses `scratch` if needed).
    pub fn add64_const(&mut self, d: Reg64, n: Reg64, val: i64, scratch: Reg64) {
        if val == 0 {
            if d != n {
                self.mov64(d, n);
            }
        } else if val > 0
            && let Some((imm, sh)) = Self::addsub_imm_enc(val as u64)
        {
            self.add_imm(true, d, n, imm, sh);
        } else if val < 0
            && let Some((imm, sh)) = Self::addsub_imm_enc(val.unsigned_abs())
        {
            self.sub_imm(true, d, n, imm, sh);
        } else {
            self.mov_imm64(scratch, val as u64);
            self.add64(d, n, scratch);
        }
    }

    /// Compares `wn` against an arbitrary 32-bit constant (uses `scratch` if needed).
    pub fn cmp32_const(&mut self, n: Reg64, val: u32, scratch: Reg64) {
        if let Some((imm, sh)) = Self::addsub_imm_enc(u64::from(val)) {
            self.subs_imm(false, Reg64::ZR, n, imm, sh);
        } else if let Some((imm, sh)) = Self::addsub_imm_enc(u64::from(val.wrapping_neg())) {
            self.adds_imm(false, Reg64::ZR, n, imm, sh);
        } else {
            self.mov_imm32(scratch, val);
            self.cmp32(n, scratch);
        }
    }

    /// Emits `adc wd, wn, wm`.
    pub fn adc32(&mut self, d: Reg64, n: Reg64, m: Reg64) {
        self.emit(0x1A00_0000 | rm(m) | rn(n) | rd(d));
    }

    /// Emits `adcs wd, wn, wm`.
    pub fn adcs32(&mut self, d: Reg64, n: Reg64, m: Reg64) {
        self.emit(0x3A00_0000 | rm(m) | rn(n) | rd(d));
    }

    /// Emits `sbc wd, wn, wm`.
    pub fn sbc32(&mut self, d: Reg64, n: Reg64, m: Reg64) {
        self.emit(0x5A00_0000 | rm(m) | rn(n) | rd(d));
    }

    /// Emits `sbcs wd, wn, wm`.
    pub fn sbcs32(&mut self, d: Reg64, n: Reg64, m: Reg64) {
        self.emit(0x7A00_0000 | rm(m) | rn(n) | rd(d));
    }

    /// Emits `ccmp wn, wm, #nzcv, cond`.
    pub fn ccmp32(&mut self, n: Reg64, m: Reg64, nzcv: u32, cond: Cond) {
        self.emit(0x7A40_0000 | rm(m) | ((cond as u32) << 12) | rn(n) | (nzcv & 0xF));
    }

    /// Emits `ccmp wn, #imm5, #nzcv, cond`.
    pub fn ccmp32_imm(&mut self, n: Reg64, imm5: u32, nzcv: u32, cond: Cond) {
        self.emit(0x7A40_0800 | ((imm5 & 31) << 16) | ((cond as u32) << 12) | rn(n) | (nzcv & 0xF));
    }

    // ------------------------------------------------------------------
    // Logical
    // ------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn logical_shifted(
        &mut self,
        base: u32,
        is64: bool,
        d: Reg64,
        n: Reg64,
        m: Reg64,
        sh: Shift,
        amt: u32,
    ) {
        self.emit(
            sf(is64) | base | ((sh as u32) << 22) | rm(m) | ((amt & 63) << 10) | rn(n) | rd(d),
        );
    }

    /// Emits `and rd, rn, rm{, shift #amt}`.
    pub fn and_rs(&mut self, is64: bool, d: Reg64, n: Reg64, m: Reg64, sh: Shift, amt: u32) {
        self.logical_shifted(0x0A00_0000, is64, d, n, m, sh, amt);
    }

    /// Emits `bic rd, rn, rm{, shift #amt}`.
    pub fn bic_rs(&mut self, is64: bool, d: Reg64, n: Reg64, m: Reg64, sh: Shift, amt: u32) {
        self.logical_shifted(0x0A20_0000, is64, d, n, m, sh, amt);
    }

    /// Emits `orr rd, rn, rm{, shift #amt}`.
    pub fn orr_rs(&mut self, is64: bool, d: Reg64, n: Reg64, m: Reg64, sh: Shift, amt: u32) {
        self.logical_shifted(0x2A00_0000, is64, d, n, m, sh, amt);
    }

    /// Emits `orn rd, rn, rm{, shift #amt}`.
    pub fn orn_rs(&mut self, is64: bool, d: Reg64, n: Reg64, m: Reg64, sh: Shift, amt: u32) {
        self.logical_shifted(0x2A20_0000, is64, d, n, m, sh, amt);
    }

    /// Emits `eor rd, rn, rm{, shift #amt}`.
    pub fn eor_rs(&mut self, is64: bool, d: Reg64, n: Reg64, m: Reg64, sh: Shift, amt: u32) {
        self.logical_shifted(0x4A00_0000, is64, d, n, m, sh, amt);
    }

    /// Emits `eon rd, rn, rm{, shift #amt}`.
    pub fn eon_rs(&mut self, is64: bool, d: Reg64, n: Reg64, m: Reg64, sh: Shift, amt: u32) {
        self.logical_shifted(0x4A20_0000, is64, d, n, m, sh, amt);
    }

    /// Emits `ands rd, rn, rm{, shift #amt}`.
    pub fn ands_rs(&mut self, is64: bool, d: Reg64, n: Reg64, m: Reg64, sh: Shift, amt: u32) {
        self.logical_shifted(0x6A00_0000, is64, d, n, m, sh, amt);
    }

    /// Emits `and wd, wn, wm`.
    pub fn and32(&mut self, d: Reg64, n: Reg64, m: Reg64) {
        self.and_rs(false, d, n, m, Shift::Lsl, 0);
    }

    /// Emits `orr wd, wn, wm`.
    pub fn orr32(&mut self, d: Reg64, n: Reg64, m: Reg64) {
        self.orr_rs(false, d, n, m, Shift::Lsl, 0);
    }

    /// Emits `eor wd, wn, wm`.
    pub fn eor32(&mut self, d: Reg64, n: Reg64, m: Reg64) {
        self.eor_rs(false, d, n, m, Shift::Lsl, 0);
    }

    /// Emits `bic wd, wn, wm`.
    pub fn bic32(&mut self, d: Reg64, n: Reg64, m: Reg64) {
        self.bic_rs(false, d, n, m, Shift::Lsl, 0);
    }

    /// Emits `mvn wd, wm` (`orn wd, wzr, wm`).
    pub fn mvn32(&mut self, d: Reg64, m: Reg64) {
        self.orn_rs(false, d, Reg64::ZR, m, Shift::Lsl, 0);
    }

    /// Emits `tst wn, wm` (`ands wzr, wn, wm`).
    pub fn tst32(&mut self, n: Reg64, m: Reg64) {
        self.ands_rs(false, Reg64::ZR, n, m, Shift::Lsl, 0);
    }

    fn logical_imm(&mut self, opc: u32, is64: bool, d: Reg64, n: Reg64, imm: u64) -> bool {
        if let Some((nn, immr, imms)) = encode_bitmask_imm(imm, is64) {
            self.emit(
                sf(is64)
                    | opc
                    | 0x1200_0000
                    | (nn << 22)
                    | (immr << 16)
                    | (imms << 10)
                    | rn(n)
                    | rd(d),
            );
            true
        } else {
            false
        }
    }

    /// Emits `and rd, rn, #bitmask` if encodable, returning `false` otherwise.
    #[must_use]
    pub fn try_and_imm(&mut self, is64: bool, d: Reg64, n: Reg64, imm: u64) -> bool {
        self.logical_imm(0x0000_0000, is64, d, n, imm)
    }

    /// Emits `orr rd, rn, #bitmask` if encodable, returning `false` otherwise.
    #[must_use]
    pub fn try_orr_imm(&mut self, is64: bool, d: Reg64, n: Reg64, imm: u64) -> bool {
        self.logical_imm(0x2000_0000, is64, d, n, imm)
    }

    /// Emits `eor rd, rn, #bitmask` if encodable, returning `false` otherwise.
    #[must_use]
    pub fn try_eor_imm(&mut self, is64: bool, d: Reg64, n: Reg64, imm: u64) -> bool {
        self.logical_imm(0x4000_0000, is64, d, n, imm)
    }

    /// Emits `ands rd, rn, #bitmask` if encodable, returning `false` otherwise.
    #[must_use]
    pub fn try_ands_imm(&mut self, is64: bool, d: Reg64, n: Reg64, imm: u64) -> bool {
        self.logical_imm(0x6000_0000, is64, d, n, imm)
    }

    /// `wd = wn & imm` for any 32-bit `imm` (uses `scratch` when not a bitmask immediate).
    pub fn and32_const(&mut self, d: Reg64, n: Reg64, imm: u32, scratch: Reg64) {
        if imm == 0 {
            self.mov32(d, Reg64::ZR);
        } else if imm == u32::MAX {
            if d != n {
                self.mov32(d, n);
            }
        } else if !self.try_and_imm(false, d, n, u64::from(imm)) {
            self.mov_imm32(scratch, imm);
            self.and32(d, n, scratch);
        }
    }

    /// `wd = wn | imm` for any 32-bit `imm` (uses `scratch` when not a bitmask immediate).
    pub fn orr32_const(&mut self, d: Reg64, n: Reg64, imm: u32, scratch: Reg64) {
        if imm == 0 {
            if d != n {
                self.mov32(d, n);
            }
        } else if imm == u32::MAX {
            self.movn(false, d, 0, 0);
        } else if !self.try_orr_imm(false, d, n, u64::from(imm)) {
            self.mov_imm32(scratch, imm);
            self.orr32(d, n, scratch);
        }
    }

    /// `wd = wn ^ imm` for any 32-bit `imm` (uses `scratch` when not a bitmask immediate).
    pub fn eor32_const(&mut self, d: Reg64, n: Reg64, imm: u32, scratch: Reg64) {
        if imm == 0 {
            if d != n {
                self.mov32(d, n);
            }
        } else if imm == u32::MAX {
            self.mvn32(d, n);
        } else if !self.try_eor_imm(false, d, n, u64::from(imm)) {
            self.mov_imm32(scratch, imm);
            self.eor32(d, n, scratch);
        }
    }

    /// `wzr = wn & imm` setting NZ flags for any 32-bit `imm` (uses `scratch` if needed).
    pub fn tst32_const(&mut self, n: Reg64, imm: u32, scratch: Reg64) {
        if !self.try_ands_imm(false, Reg64::ZR, n, u64::from(imm)) {
            self.mov_imm32(scratch, imm);
            self.tst32(n, scratch);
        }
    }

    /// `wd = wn & imm` setting NZ flags for any 32-bit `imm` (uses `scratch` if needed).
    pub fn ands32_const(&mut self, d: Reg64, n: Reg64, imm: u32, scratch: Reg64) {
        if !self.try_ands_imm(false, d, n, u64::from(imm)) {
            self.mov_imm32(scratch, imm);
            self.ands_rs(false, d, n, scratch, Shift::Lsl, 0);
        }
    }

    /// Emits `tst wn, #0x20` (legacy helper testing PowerPC shift bit 5).
    pub fn tst32_bit5(&mut self, n: Reg64) {
        let ok = self.try_ands_imm(false, Reg64::ZR, n, 0x20);
        debug_assert!(ok);
    }

    // ------------------------------------------------------------------
    // Bitfield, shifts, rotates
    // ------------------------------------------------------------------

    /// Emits `ubfm rd, rn, #immr, #imms`.
    pub fn ubfm(&mut self, is64: bool, d: Reg64, n: Reg64, immr: u32, imms: u32) {
        let base = if is64 { 0xD340_0000 } else { 0x5300_0000 };
        self.emit(base | ((immr & 63) << 16) | ((imms & 63) << 10) | rn(n) | rd(d));
    }

    /// Emits `sbfm rd, rn, #immr, #imms`.
    pub fn sbfm(&mut self, is64: bool, d: Reg64, n: Reg64, immr: u32, imms: u32) {
        let base = if is64 { 0x9340_0000 } else { 0x1300_0000 };
        self.emit(base | ((immr & 63) << 16) | ((imms & 63) << 10) | rn(n) | rd(d));
    }

    /// Emits `bfm rd, rn, #immr, #imms`.
    pub fn bfm(&mut self, is64: bool, d: Reg64, n: Reg64, immr: u32, imms: u32) {
        let base = if is64 { 0xB340_0000 } else { 0x3300_0000 };
        self.emit(base | ((immr & 63) << 16) | ((imms & 63) << 10) | rn(n) | rd(d));
    }

    /// Emits `lsl wd, wn, #s`.
    pub fn lsl32_imm(&mut self, d: Reg64, n: Reg64, s: u32) {
        let s = s & 31;
        self.ubfm(false, d, n, (32 - s) & 31, 31 - s);
    }

    /// Emits `lsr wd, wn, #s`.
    pub fn lsr32_imm(&mut self, d: Reg64, n: Reg64, s: u32) {
        self.ubfm(false, d, n, s & 31, 31);
    }

    /// Emits `asr wd, wn, #s`.
    pub fn asr32_imm(&mut self, d: Reg64, n: Reg64, s: u32) {
        self.sbfm(false, d, n, s & 31, 31);
    }

    /// Emits `lsl xd, xn, #s`.
    pub fn lsl64_imm(&mut self, d: Reg64, n: Reg64, s: u32) {
        let s = s & 63;
        self.ubfm(true, d, n, (64 - s) & 63, 63 - s);
    }

    /// Emits `lsr xd, xn, #s`.
    pub fn lsr64_imm(&mut self, d: Reg64, n: Reg64, s: u32) {
        self.ubfm(true, d, n, s & 63, 63);
    }

    /// Emits `asr xd, xn, #s`.
    pub fn asr64_imm(&mut self, d: Reg64, n: Reg64, s: u32) {
        self.sbfm(true, d, n, s & 63, 63);
    }

    /// Emits `ubfx rd, rn, #lsb, #width`.
    pub fn ubfx(&mut self, is64: bool, d: Reg64, n: Reg64, lsb: u32, width: u32) {
        self.ubfm(is64, d, n, lsb, lsb + width - 1);
    }

    /// Emits `sbfx rd, rn, #lsb, #width`.
    pub fn sbfx(&mut self, is64: bool, d: Reg64, n: Reg64, lsb: u32, width: u32) {
        self.sbfm(is64, d, n, lsb, lsb + width - 1);
    }

    /// Emits `bfi rd, rn, #lsb, #width`.
    pub fn bfi(&mut self, is64: bool, d: Reg64, n: Reg64, lsb: u32, width: u32) {
        let bits = if is64 { 64 } else { 32 };
        self.bfm(is64, d, n, (bits - lsb) % bits, width - 1);
    }

    /// Emits `bfxil rd, rn, #lsb, #width`.
    pub fn bfxil(&mut self, is64: bool, d: Reg64, n: Reg64, lsb: u32, width: u32) {
        self.bfm(is64, d, n, lsb, lsb + width - 1);
    }

    /// Emits `ubfiz rd, rn, #lsb, #width`.
    pub fn ubfiz(&mut self, is64: bool, d: Reg64, n: Reg64, lsb: u32, width: u32) {
        let bits = if is64 { 64 } else { 32 };
        self.ubfm(is64, d, n, (bits - lsb) % bits, width - 1);
    }

    /// Emits `uxtb wd, wn`.
    pub fn uxtb(&mut self, d: Reg64, n: Reg64) {
        self.ubfm(false, d, n, 0, 7);
    }

    /// Emits `uxth wd, wn`.
    pub fn uxth(&mut self, d: Reg64, n: Reg64) {
        self.ubfm(false, d, n, 0, 15);
    }

    /// Emits `sxtb wd, wn`.
    pub fn sxtb32(&mut self, d: Reg64, n: Reg64) {
        self.sbfm(false, d, n, 0, 7);
    }

    /// Emits `sxth wd, wn`.
    pub fn sxth32(&mut self, d: Reg64, n: Reg64) {
        self.sbfm(false, d, n, 0, 15);
    }

    /// Emits `sxtw xd, wn`.
    pub fn sxtw(&mut self, d: Reg64, n: Reg64) {
        self.sbfm(true, d, n, 0, 31);
    }

    /// Emits `extr rd, rn, rm, #lsb`.
    pub fn extr(&mut self, is64: bool, d: Reg64, n: Reg64, m: Reg64, lsb: u32) {
        let base = if is64 { 0x93C0_0000 } else { 0x1380_0000 };
        self.emit(base | rm(m) | ((lsb & 63) << 10) | rn(n) | rd(d));
    }

    /// Emits `ror wd, wn, #s` (`extr wd, wn, wn, #s`).
    pub fn ror32_imm(&mut self, d: Reg64, n: Reg64, s: u32) {
        self.extr(false, d, n, n, s & 31);
    }

    fn dp2(&mut self, opc: u32, is64: bool, d: Reg64, n: Reg64, m: Reg64) {
        self.emit(sf(is64) | 0x1AC0_0000 | (opc << 10) | rm(m) | rn(n) | rd(d));
    }

    /// Emits `udiv rd, rn, rm`.
    pub fn udiv(&mut self, is64: bool, d: Reg64, n: Reg64, m: Reg64) {
        self.dp2(0b00_0010, is64, d, n, m);
    }

    /// Emits `sdiv rd, rn, rm`.
    pub fn sdiv(&mut self, is64: bool, d: Reg64, n: Reg64, m: Reg64) {
        self.dp2(0b00_0011, is64, d, n, m);
    }

    /// Emits `lslv rd, rn, rm`.
    pub fn lslv(&mut self, is64: bool, d: Reg64, n: Reg64, m: Reg64) {
        self.dp2(0b00_1000, is64, d, n, m);
    }

    /// Emits `lsrv rd, rn, rm`.
    pub fn lsrv(&mut self, is64: bool, d: Reg64, n: Reg64, m: Reg64) {
        self.dp2(0b00_1001, is64, d, n, m);
    }

    /// Emits `asrv rd, rn, rm`.
    pub fn asrv(&mut self, is64: bool, d: Reg64, n: Reg64, m: Reg64) {
        self.dp2(0b00_1010, is64, d, n, m);
    }

    /// Emits `rorv rd, rn, rm`.
    pub fn rorv(&mut self, is64: bool, d: Reg64, n: Reg64, m: Reg64) {
        self.dp2(0b00_1011, is64, d, n, m);
    }

    /// Emits `rorv wd, wn, wm` (legacy helper).
    pub fn rorv32(&mut self, d: Reg64, n: Reg64, m: Reg64) {
        self.rorv(false, d, n, m);
    }

    /// Emits `lslv wd, wn, wm` (legacy helper).
    pub fn lslv32(&mut self, d: Reg64, n: Reg64, m: Reg64) {
        self.lslv(false, d, n, m);
    }

    /// Emits `lsrv wd, wn, wm` (legacy helper).
    pub fn lsrv32(&mut self, d: Reg64, n: Reg64, m: Reg64) {
        self.lsrv(false, d, n, m);
    }

    /// Emits `asrv wd, wn, wm` (legacy helper).
    pub fn asrv32(&mut self, d: Reg64, n: Reg64, m: Reg64) {
        self.asrv(false, d, n, m);
    }

    /// Emits `clz wd, wn`.
    pub fn clz32(&mut self, d: Reg64, n: Reg64) {
        self.emit(0x5AC0_1000 | rn(n) | rd(d));
    }

    /// Emits `rev wd, wn` (32-bit byte swap).
    pub fn rev32(&mut self, d: Reg64, n: Reg64) {
        self.emit(0x5AC0_0800 | rn(n) | rd(d));
    }

    /// Emits `rev xd, xn` (64-bit byte swap).
    pub fn rev64(&mut self, d: Reg64, n: Reg64) {
        self.emit(0xDAC0_0C00 | rn(n) | rd(d));
    }

    /// Emits `rev16 wd, wn` (byte swap within each halfword).
    pub fn rev16_32(&mut self, d: Reg64, n: Reg64) {
        self.emit(0x5AC0_0400 | rn(n) | rd(d));
    }

    // ------------------------------------------------------------------
    // Multiply
    // ------------------------------------------------------------------

    /// Emits `madd rd, rn, rm, ra`.
    pub fn madd(&mut self, is64: bool, d: Reg64, n: Reg64, m: Reg64, a: Reg64) {
        self.emit(sf(is64) | 0x1B00_0000 | rm(m) | ra(a) | rn(n) | rd(d));
    }

    /// Emits `msub rd, rn, rm, ra` (`ra - rn * rm`).
    pub fn msub(&mut self, is64: bool, d: Reg64, n: Reg64, m: Reg64, a: Reg64) {
        self.emit(sf(is64) | 0x1B00_8000 | rm(m) | ra(a) | rn(n) | rd(d));
    }

    /// Emits `mul wd, wn, wm`.
    pub fn mul32(&mut self, d: Reg64, n: Reg64, m: Reg64) {
        self.madd(false, d, n, m, Reg64::ZR);
    }

    /// Emits `mul xd, xn, xm`.
    pub fn mul64(&mut self, d: Reg64, n: Reg64, m: Reg64) {
        self.madd(true, d, n, m, Reg64::ZR);
    }

    /// Emits `smull xd, wn, wm`.
    pub fn smull(&mut self, d: Reg64, n: Reg64, m: Reg64) {
        self.emit(0x9B20_7C00 | rm(m) | rn(n) | rd(d));
    }

    /// Emits `umull xd, wn, wm`.
    pub fn umull(&mut self, d: Reg64, n: Reg64, m: Reg64) {
        self.emit(0x9BA0_7C00 | rm(m) | rn(n) | rd(d));
    }

    /// Emits `smulh xd, xn, xm`.
    pub fn smulh(&mut self, d: Reg64, n: Reg64, m: Reg64) {
        self.emit(0x9B40_7C00 | rm(m) | rn(n) | rd(d));
    }

    /// Emits `umulh xd, xn, xm`.
    pub fn umulh(&mut self, d: Reg64, n: Reg64, m: Reg64) {
        self.emit(0x9BC0_7C00 | rm(m) | rn(n) | rd(d));
    }

    // ------------------------------------------------------------------
    // Conditional select
    // ------------------------------------------------------------------

    /// Emits `csel rd, rn, rm, cond`.
    pub fn csel(&mut self, is64: bool, d: Reg64, n: Reg64, m: Reg64, cond: Cond) {
        self.emit(sf(is64) | 0x1A80_0000 | rm(m) | ((cond as u32) << 12) | rn(n) | rd(d));
    }

    /// Emits `csinc rd, rn, rm, cond`.
    pub fn csinc(&mut self, is64: bool, d: Reg64, n: Reg64, m: Reg64, cond: Cond) {
        self.emit(sf(is64) | 0x1A80_0400 | rm(m) | ((cond as u32) << 12) | rn(n) | rd(d));
    }

    /// Emits `csinv rd, rn, rm, cond`.
    pub fn csinv(&mut self, is64: bool, d: Reg64, n: Reg64, m: Reg64, cond: Cond) {
        self.emit(sf(is64) | 0x5A80_0000 | rm(m) | ((cond as u32) << 12) | rn(n) | rd(d));
    }

    /// Emits `csel wd, wn, wm, cond` (legacy helper).
    pub fn csel32(&mut self, d: Reg64, n: Reg64, m: Reg64, cond: Cond) {
        self.csel(false, d, n, m, cond);
    }

    /// Emits `cset wd, cond` (`wd = cond ? 1 : 0`).
    pub fn cset32(&mut self, d: Reg64, cond: Cond) {
        self.csinc(false, d, Reg64::ZR, Reg64::ZR, cond.invert());
    }

    /// Emits `csetm wd, cond` (`wd = cond ? -1 : 0`).
    pub fn csetm32(&mut self, d: Reg64, cond: Cond) {
        self.csinv(false, d, Reg64::ZR, Reg64::ZR, cond.invert());
    }

    // ------------------------------------------------------------------
    // Loads / stores
    // ------------------------------------------------------------------

    fn ldst_uimm(&mut self, base: u32, scale: u32, t: u32, n: Reg64, offset: u32) {
        debug_assert_eq!(offset & ((1 << scale) - 1), 0, "unaligned scaled offset");
        debug_assert!((offset >> scale) < 4096, "scaled offset out of range");
        self.emit(base | (((offset >> scale) & 0xFFF) << 10) | rn(n) | t);
    }

    /// Emits `ldrb wt, [xn, #offset]`.
    pub fn ldrb(&mut self, t: Reg64, n: Reg64, offset: u32) {
        self.ldst_uimm(0x3940_0000, 0, rd(t), n, offset);
    }

    /// Emits `strb wt, [xn, #offset]`.
    pub fn strb(&mut self, t: Reg64, n: Reg64, offset: u32) {
        self.ldst_uimm(0x3900_0000, 0, rd(t), n, offset);
    }

    /// Emits `ldrh wt, [xn, #offset]`.
    pub fn ldrh(&mut self, t: Reg64, n: Reg64, offset: u32) {
        self.ldst_uimm(0x7940_0000, 1, rd(t), n, offset);
    }

    /// Emits `strh wt, [xn, #offset]`.
    pub fn strh(&mut self, t: Reg64, n: Reg64, offset: u32) {
        self.ldst_uimm(0x7900_0000, 1, rd(t), n, offset);
    }

    /// Emits `ldr wt, [xn, #offset]`.
    pub fn ldr32(&mut self, t: Reg64, n: Reg64, offset: u32) {
        self.ldst_uimm(0xB940_0000, 2, rd(t), n, offset);
    }

    /// Emits `str wt, [xn, #offset]`.
    pub fn str32(&mut self, t: Reg64, n: Reg64, offset: u32) {
        self.ldst_uimm(0xB900_0000, 2, rd(t), n, offset);
    }

    /// Emits `ldr xt, [xn, #offset]`.
    pub fn ldr64(&mut self, t: Reg64, n: Reg64, offset: u32) {
        self.ldst_uimm(0xF940_0000, 3, rd(t), n, offset);
    }

    /// Emits `str xt, [xn, #offset]`.
    pub fn str64(&mut self, t: Reg64, n: Reg64, offset: u32) {
        self.ldst_uimm(0xF900_0000, 3, rd(t), n, offset);
    }

    /// Emits `ldr st, [xn, #offset]`.
    pub fn ldr_s(&mut self, t: VReg, n: Reg64, offset: u32) {
        self.ldst_uimm(0xBD40_0000, 2, vd(t), n, offset);
    }

    /// Emits `str st, [xn, #offset]`.
    pub fn str_s(&mut self, t: VReg, n: Reg64, offset: u32) {
        self.ldst_uimm(0xBD00_0000, 2, vd(t), n, offset);
    }

    /// Emits `ldr dt, [xn, #offset]`.
    pub fn ldr_d(&mut self, t: VReg, n: Reg64, offset: u32) {
        self.ldst_uimm(0xFD40_0000, 3, vd(t), n, offset);
    }

    /// Emits `str dt, [xn, #offset]`.
    pub fn str_d(&mut self, t: VReg, n: Reg64, offset: u32) {
        self.ldst_uimm(0xFD00_0000, 3, vd(t), n, offset);
    }

    /// Emits `ldr qt, [xn, #offset]`.
    pub fn ldr_q(&mut self, t: VReg, n: Reg64, offset: u32) {
        self.ldst_uimm(0x3DC0_0000, 4, vd(t), n, offset);
    }

    /// Emits `str qt, [xn, #offset]`.
    pub fn str_q(&mut self, t: VReg, n: Reg64, offset: u32) {
        self.ldst_uimm(0x3D80_0000, 4, vd(t), n, offset);
    }

    fn ldst_reg(&mut self, base: u32, t: u32, n: Reg64, m: Reg64, option: u32, scaled: bool) {
        self.emit(base | rm(m) | (option << 13) | (u32::from(scaled) << 12) | rn(n) | t);
    }

    /// Emits `ldrb wt, [xn, wm, uxtw]`.
    pub fn ldrb_uxtw(&mut self, t: Reg64, n: Reg64, m: Reg64) {
        self.ldst_reg(0x3860_0800, rd(t), n, m, 0b010, false);
    }

    /// Emits `strb wt, [xn, wm, uxtw]`.
    pub fn strb_uxtw(&mut self, t: Reg64, n: Reg64, m: Reg64) {
        self.ldst_reg(0x3820_0800, rd(t), n, m, 0b010, false);
    }

    /// Emits `ldrh wt, [xn, wm, uxtw]`.
    pub fn ldrh_uxtw(&mut self, t: Reg64, n: Reg64, m: Reg64) {
        self.ldst_reg(0x7860_0800, rd(t), n, m, 0b010, false);
    }

    /// Emits `strh wt, [xn, wm, uxtw]`.
    pub fn strh_uxtw(&mut self, t: Reg64, n: Reg64, m: Reg64) {
        self.ldst_reg(0x7820_0800, rd(t), n, m, 0b010, false);
    }

    /// Emits `ldr wt, [xn, wm, uxtw]`.
    pub fn ldr32_uxtw(&mut self, t: Reg64, n: Reg64, m: Reg64) {
        self.ldst_reg(0xB860_0800, rd(t), n, m, 0b010, false);
    }

    /// Emits `str wt, [xn, wm, uxtw]`.
    pub fn str32_uxtw(&mut self, t: Reg64, n: Reg64, m: Reg64) {
        self.ldst_reg(0xB820_0800, rd(t), n, m, 0b010, false);
    }

    /// Emits `ldr xt, [xn, wm, uxtw]`.
    pub fn ldr64_uxtw(&mut self, t: Reg64, n: Reg64, m: Reg64) {
        self.ldst_reg(0xF860_0800, rd(t), n, m, 0b010, false);
    }

    /// Emits `str xt, [xn, wm, uxtw]`.
    pub fn str64_uxtw(&mut self, t: Reg64, n: Reg64, m: Reg64) {
        self.ldst_reg(0xF820_0800, rd(t), n, m, 0b010, false);
    }

    /// Emits `ldr wt, [xn, xm]`.
    pub fn ldr32_rr(&mut self, t: Reg64, n: Reg64, m: Reg64) {
        self.ldst_reg(0xB860_0800, rd(t), n, m, 0b011, false);
    }

    /// Emits `str wt, [xn, xm]`.
    pub fn str32_rr(&mut self, t: Reg64, n: Reg64, m: Reg64) {
        self.ldst_reg(0xB820_0800, rd(t), n, m, 0b011, false);
    }

    /// Emits `ldrb wt, [xn, xm]`.
    pub fn ldrb_rr(&mut self, t: Reg64, n: Reg64, m: Reg64) {
        self.ldst_reg(0x3860_0800, rd(t), n, m, 0b011, false);
    }

    /// Emits `ldr xt, [xn, xm, lsl #3]`.
    pub fn ldr64_rr_lsl3(&mut self, t: Reg64, n: Reg64, m: Reg64) {
        self.ldst_reg(0xF860_0800, rd(t), n, m, 0b011, true);
    }

    /// Emits `ldr wt, [xn, xm, lsl #2]`.
    pub fn ldr32_rr_lsl2(&mut self, t: Reg64, n: Reg64, m: Reg64) {
        self.ldst_reg(0xB860_0800, rd(t), n, m, 0b011, true);
    }

    /// Emits `ldr st, [xn, xm, lsl #2]`.
    pub fn ldr_s_rr_lsl2(&mut self, t: VReg, n: Reg64, m: Reg64) {
        self.ldst_reg(0xBC60_0800, vd(t), n, m, 0b011, true);
    }

    fn ldst_unscaled(&mut self, base: u32, t: u32, n: Reg64, offset: i32) {
        debug_assert!((-256..256).contains(&offset));
        self.emit(base | (((offset as u32) & 0x1FF) << 12) | rn(n) | t);
    }

    /// Emits `ldur wt, [xn, #simm9]`.
    pub fn ldur32(&mut self, t: Reg64, n: Reg64, offset: i32) {
        self.ldst_unscaled(0xB840_0000, rd(t), n, offset);
    }

    /// Emits `stur wt, [xn, #simm9]`.
    pub fn stur32(&mut self, t: Reg64, n: Reg64, offset: i32) {
        self.ldst_unscaled(0xB800_0000, rd(t), n, offset);
    }

    /// Emits `ldur xt, [xn, #simm9]`.
    pub fn ldur64(&mut self, t: Reg64, n: Reg64, offset: i32) {
        self.ldst_unscaled(0xF840_0000, rd(t), n, offset);
    }

    /// Emits `stur xt, [xn, #simm9]`.
    pub fn stur64(&mut self, t: Reg64, n: Reg64, offset: i32) {
        self.ldst_unscaled(0xF800_0000, rd(t), n, offset);
    }

    /// Emits `ldp xt1, xt2, [xn, #imm]` (signed offset, multiple of 8).
    pub fn ldp64(&mut self, t1: Reg64, t2: Reg64, n: Reg64, imm: i32) {
        self.emit(0xA940_0000 | ((((imm >> 3) as u32) & 0x7F) << 15) | ra(t2) | rn(n) | rd(t1));
    }

    /// Emits `stp xt1, xt2, [xn, #imm]` (signed offset, multiple of 8).
    pub fn stp64(&mut self, t1: Reg64, t2: Reg64, n: Reg64, imm: i32) {
        self.emit(0xA900_0000 | ((((imm >> 3) as u32) & 0x7F) << 15) | ra(t2) | rn(n) | rd(t1));
    }

    /// Emits `stp xt1, xt2, [xn, #imm]!` (pre-index).
    pub fn stp64_pre(&mut self, t1: Reg64, t2: Reg64, n: Reg64, imm: i32) {
        self.emit(0xA980_0000 | ((((imm >> 3) as u32) & 0x7F) << 15) | ra(t2) | rn(n) | rd(t1));
    }

    /// Emits `ldp xt1, xt2, [xn], #imm` (post-index).
    pub fn ldp64_post(&mut self, t1: Reg64, t2: Reg64, n: Reg64, imm: i32) {
        self.emit(0xA8C0_0000 | ((((imm >> 3) as u32) & 0x7F) << 15) | ra(t2) | rn(n) | rd(t1));
    }

    /// Emits `stp dt1, dt2, [xn, #imm]` (signed offset, multiple of 8).
    pub fn stp_d(&mut self, t1: VReg, t2: VReg, n: Reg64, imm: i32) {
        self.emit(0x6D00_0000 | ((((imm >> 3) as u32) & 0x7F) << 15) | va(t2) | rn(n) | vd(t1));
    }

    /// Emits `ldp dt1, dt2, [xn, #imm]` (signed offset, multiple of 8).
    pub fn ldp_d(&mut self, t1: VReg, t2: VReg, n: Reg64, imm: i32) {
        self.emit(0x6D40_0000 | ((((imm >> 3) as u32) & 0x7F) << 15) | va(t2) | rn(n) | vd(t1));
    }

    /// Emits `stp qt1, qt2, [xn, #imm]` (signed offset, multiple of 16).
    pub fn stp_q(&mut self, t1: VReg, t2: VReg, n: Reg64, imm: i32) {
        self.emit(0xAD00_0000 | ((((imm >> 4) as u32) & 0x7F) << 15) | va(t2) | rn(n) | vd(t1));
    }

    /// Emits `ldp qt1, qt2, [xn, #imm]` (signed offset, multiple of 16).
    pub fn ldp_q(&mut self, t1: VReg, t2: VReg, n: Reg64, imm: i32) {
        self.emit(0xAD40_0000 | ((((imm >> 4) as u32) & 0x7F) << 15) | va(t2) | rn(n) | vd(t1));
    }

    /// Emits `stp xt1, xt2, [sp, #-16]!` (legacy stack push).
    pub fn push_pair(&mut self, t1: Reg64, t2: Reg64) {
        self.stp64_pre(t1, t2, Reg64::SP, -16);
    }

    /// Emits `ldp xt1, xt2, [sp], #16` (legacy stack pop).
    pub fn pop_pair(&mut self, t1: Reg64, t2: Reg64) {
        self.ldp64_post(t1, t2, Reg64::SP, 16);
    }

    // ------------------------------------------------------------------
    // System registers
    // ------------------------------------------------------------------

    /// Emits `mrs xt, fpcr`.
    pub fn mrs_fpcr(&mut self, t: Reg64) {
        self.emit(0xD53B_4400 | rd(t));
    }

    /// Emits `msr fpcr, xt`.
    pub fn msr_fpcr(&mut self, t: Reg64) {
        self.emit(0xD51B_4400 | rd(t));
    }

    /// Emits `mrs xt, fpsr`.
    pub fn mrs_fpsr(&mut self, t: Reg64) {
        self.emit(0xD53B_4420 | rd(t));
    }

    /// Emits `msr fpsr, xt`.
    pub fn msr_fpsr(&mut self, t: Reg64) {
        self.emit(0xD51B_4420 | rd(t));
    }

    // ------------------------------------------------------------------
    // Scalar floating point (D = f64, S = f32)
    // ------------------------------------------------------------------

    /// Emits `fmov dd, xn`.
    pub fn fmov_d_x(&mut self, d: VReg, n: Reg64) {
        self.emit(0x9E67_0000 | rn(n) | vd(d));
    }

    /// Emits `fmov xd, dn`.
    pub fn fmov_x_d(&mut self, d: Reg64, n: VReg) {
        self.emit(0x9E66_0000 | vn(n) | rd(d));
    }

    /// Emits `fmov sd, wn`.
    pub fn fmov_s_w(&mut self, d: VReg, n: Reg64) {
        self.emit(0x1E27_0000 | rn(n) | vd(d));
    }

    /// Emits `fmov wd, sn`.
    pub fn fmov_w_s(&mut self, d: Reg64, n: VReg) {
        self.emit(0x1E26_0000 | vn(n) | rd(d));
    }

    /// Emits `fmov dd, dn` (zeroes the upper 64 bits of `vd`).
    pub fn fmov_d(&mut self, d: VReg, n: VReg) {
        self.emit(0x1E60_4000 | vn(n) | vd(d));
    }

    fn fp2(&mut self, base: u32, double: bool, d: VReg, n: VReg, m: VReg) {
        let ty = if double { 0x0040_0000 } else { 0 };
        self.emit(0x1E20_0000 | ty | base | vm(m) | vn(n) | vd(d));
    }

    /// Emits scalar `fadd`.
    pub fn fadd(&mut self, double: bool, d: VReg, n: VReg, m: VReg) {
        self.fp2(0x2800, double, d, n, m);
    }

    /// Emits scalar `fsub`.
    pub fn fsub(&mut self, double: bool, d: VReg, n: VReg, m: VReg) {
        self.fp2(0x3800, double, d, n, m);
    }

    /// Emits scalar `fmul`.
    pub fn fmul(&mut self, double: bool, d: VReg, n: VReg, m: VReg) {
        self.fp2(0x0800, double, d, n, m);
    }

    /// Emits scalar `fdiv`.
    pub fn fdiv(&mut self, double: bool, d: VReg, n: VReg, m: VReg) {
        self.fp2(0x1800, double, d, n, m);
    }

    /// Emits scalar `fnmul` (`-(n * m)`).
    pub fn fnmul(&mut self, double: bool, d: VReg, n: VReg, m: VReg) {
        self.fp2(0x8800, double, d, n, m);
    }

    fn fp1(&mut self, base: u32, double: bool, d: VReg, n: VReg) {
        let ty = if double { 0x0040_0000 } else { 0 };
        self.emit(0x1E20_0000 | ty | base | vn(n) | vd(d));
    }

    /// Emits scalar `fabs`.
    pub fn fabs(&mut self, double: bool, d: VReg, n: VReg) {
        self.fp1(0xC000, double, d, n);
    }

    /// Emits scalar `fneg`.
    pub fn fneg(&mut self, double: bool, d: VReg, n: VReg) {
        self.fp1(0x1_4000, double, d, n);
    }

    /// Emits scalar `fsqrt`.
    pub fn fsqrt(&mut self, double: bool, d: VReg, n: VReg) {
        self.fp1(0x1_C000, double, d, n);
    }

    /// Emits `fcvt sd, dn` (f64 -> f32, round to nearest even under default FPCR).
    pub fn fcvt_s_d(&mut self, d: VReg, n: VReg) {
        self.emit(0x1E62_4000 | vn(n) | vd(d));
    }

    /// Emits `fcvt dd, sn` (f32 -> f64, exact).
    pub fn fcvt_d_s(&mut self, d: VReg, n: VReg) {
        self.emit(0x1E22_C000 | vn(n) | vd(d));
    }

    fn fp3(&mut self, base: u32, double: bool, d: VReg, n: VReg, m: VReg, a: VReg) {
        let ty = if double { 0x0040_0000 } else { 0 };
        self.emit(base | ty | vm(m) | va(a) | vn(n) | vd(d));
    }

    /// Emits fused `fmadd d, n, m, a` (`a + n * m`).
    pub fn fmadd(&mut self, double: bool, d: VReg, n: VReg, m: VReg, a: VReg) {
        self.fp3(0x1F00_0000, double, d, n, m, a);
    }

    /// Emits fused `fmsub d, n, m, a` (`a - n * m`).
    pub fn fmsub(&mut self, double: bool, d: VReg, n: VReg, m: VReg, a: VReg) {
        self.fp3(0x1F00_8000, double, d, n, m, a);
    }

    /// Emits fused `fnmadd d, n, m, a` (`-a - n * m`).
    pub fn fnmadd(&mut self, double: bool, d: VReg, n: VReg, m: VReg, a: VReg) {
        self.fp3(0x1F20_0000, double, d, n, m, a);
    }

    /// Emits fused `fnmsub d, n, m, a` (`n * m - a`).
    pub fn fnmsub(&mut self, double: bool, d: VReg, n: VReg, m: VReg, a: VReg) {
        self.fp3(0x1F20_8000, double, d, n, m, a);
    }

    /// Emits scalar `fcmp n, m`.
    pub fn fcmp(&mut self, double: bool, n: VReg, m: VReg) {
        let ty = if double { 0x0040_0000 } else { 0 };
        self.emit(0x1E20_2000 | ty | vm(m) | vn(n));
    }

    /// Emits scalar `fcmp n, #0.0`.
    pub fn fcmp_zero(&mut self, double: bool, n: VReg) {
        let ty = if double { 0x0040_0000 } else { 0 };
        self.emit(0x1E20_2008 | ty | vn(n));
    }

    /// Emits scalar `fcsel d, n, m, cond`.
    pub fn fcsel(&mut self, double: bool, d: VReg, n: VReg, m: VReg, cond: Cond) {
        let ty = if double { 0x0040_0000 } else { 0 };
        self.emit(0x1E20_0C00 | ty | vm(m) | ((cond as u32) << 12) | vn(n) | vd(d));
    }

    /// Emits `fcvtzs wd, dn` (truncate toward zero, saturating).
    pub fn fcvtzs_w_d(&mut self, d: Reg64, n: VReg) {
        self.emit(0x1E78_0000 | vn(n) | rd(d));
    }

    /// Emits `fcvtzs xd, dn` (truncate toward zero, saturating).
    pub fn fcvtzs_x_d(&mut self, d: Reg64, n: VReg) {
        self.emit(0x9E78_0000 | vn(n) | rd(d));
    }

    /// Emits `fcvtns wd, dn` (round to nearest even, saturating).
    pub fn fcvtns_w_d(&mut self, d: Reg64, n: VReg) {
        self.emit(0x1E60_0000 | vn(n) | rd(d));
    }

    /// Emits `scvtf dd, wn`.
    pub fn scvtf_d_w(&mut self, d: VReg, n: Reg64) {
        self.emit(0x1E62_0000 | rn(n) | vd(d));
    }

    /// Emits `scvtf dd, xn`.
    pub fn scvtf_d_x(&mut self, d: VReg, n: Reg64) {
        self.emit(0x9E62_0000 | rn(n) | vd(d));
    }

    /// Emits `scvtf sd, wn`.
    pub fn scvtf_s_w(&mut self, d: VReg, n: Reg64) {
        self.emit(0x1E22_0000 | rn(n) | vd(d));
    }

    /// Emits `ucvtf sd, wn`.
    pub fn ucvtf_s_w(&mut self, d: VReg, n: Reg64) {
        self.emit(0x1E23_0000 | rn(n) | vd(d));
    }

    /// Emits `fcvtzs wd, sn` (saturating).
    pub fn fcvtzs_w_s(&mut self, d: Reg64, n: VReg) {
        self.emit(0x1E38_0000 | vn(n) | rd(d));
    }

    /// Emits `fcvtzu wd, sn` (saturating).
    pub fn fcvtzu_w_s(&mut self, d: Reg64, n: VReg) {
        self.emit(0x1E39_0000 | vn(n) | rd(d));
    }

    /// Emits `frintn dd, dn` (round to nearest even, to integral).
    pub fn frintn_d(&mut self, d: VReg, n: VReg) {
        self.emit(0x1E64_4000 | vn(n) | vd(d));
    }

    /// Emits `frintz dd, dn` (round toward zero, to integral).
    pub fn frintz_d(&mut self, d: VReg, n: VReg) {
        self.emit(0x1E65_C000 | vn(n) | vd(d));
    }

    // ------------------------------------------------------------------
    // NEON vector (128-bit, 2D for paired singles held as f64 pairs)
    // ------------------------------------------------------------------

    fn v3(&mut self, base: u32, d: VReg, n: VReg, m: VReg) {
        self.emit(base | vm(m) | vn(n) | vd(d));
    }

    fn v2(&mut self, base: u32, d: VReg, n: VReg) {
        self.emit(base | vn(n) | vd(d));
    }

    /// Emits `fadd vd.2d, vn.2d, vm.2d`.
    pub fn fadd_2d(&mut self, d: VReg, n: VReg, m: VReg) {
        self.v3(0x4E60_D400, d, n, m);
    }

    /// Emits `fsub vd.2d, vn.2d, vm.2d`.
    pub fn fsub_2d(&mut self, d: VReg, n: VReg, m: VReg) {
        self.v3(0x4EE0_D400, d, n, m);
    }

    /// Emits `fmul vd.2d, vn.2d, vm.2d`.
    pub fn fmul_2d(&mut self, d: VReg, n: VReg, m: VReg) {
        self.v3(0x6E60_DC00, d, n, m);
    }

    /// Emits `fdiv vd.2d, vn.2d, vm.2d`.
    pub fn fdiv_2d(&mut self, d: VReg, n: VReg, m: VReg) {
        self.v3(0x6E60_FC00, d, n, m);
    }

    /// Emits fused `fmla vd.2d, vn.2d, vm.2d` (`vd += vn * vm`).
    pub fn fmla_2d(&mut self, d: VReg, n: VReg, m: VReg) {
        self.v3(0x4E60_CC00, d, n, m);
    }

    /// Emits fused `fmls vd.2d, vn.2d, vm.2d` (`vd -= vn * vm`).
    pub fn fmls_2d(&mut self, d: VReg, n: VReg, m: VReg) {
        self.v3(0x4EE0_CC00, d, n, m);
    }

    /// Emits `fneg vd.2d, vn.2d`.
    pub fn fneg_2d(&mut self, d: VReg, n: VReg) {
        self.v2(0x6EE0_F800, d, n);
    }

    /// Emits `fabs vd.2d, vn.2d`.
    pub fn fabs_2d(&mut self, d: VReg, n: VReg) {
        self.v2(0x4EE0_F800, d, n);
    }

    /// Emits `fcmeq vd.2d, vn.2d, vm.2d`.
    pub fn fcmeq_2d(&mut self, d: VReg, n: VReg, m: VReg) {
        self.v3(0x4E60_E400, d, n, m);
    }

    /// Emits `fcmge vd.2d, vn.2d, vm.2d` (ordered `n >= m`).
    pub fn fcmge_2d(&mut self, d: VReg, n: VReg, m: VReg) {
        self.v3(0x6E60_E400, d, n, m);
    }

    /// Emits `fcmgt vd.2d, vn.2d, vm.2d` (ordered `n > m`).
    pub fn fcmgt_2d(&mut self, d: VReg, n: VReg, m: VReg) {
        self.v3(0x6EE0_E400, d, n, m);
    }

    /// Emits `facgt vd.2d, vn.2d, vm.2d` (ordered `|n| > |m|`).
    pub fn facgt_2d(&mut self, d: VReg, n: VReg, m: VReg) {
        self.v3(0x6EE0_EC00, d, n, m);
    }

    /// Emits `facge vd.2d, vn.2d, vm.2d` (ordered `|n| >= |m|`).
    pub fn facge_2d(&mut self, d: VReg, n: VReg, m: VReg) {
        self.v3(0x6E60_EC00, d, n, m);
    }

    /// Emits `fcmge vd.2d, vn.2d, #0.0`.
    pub fn fcmge_zero_2d(&mut self, d: VReg, n: VReg) {
        self.v2(0x6EE0_C800, d, n);
    }

    /// Emits `fcmeq vd.2d, vn.2d, #0.0`.
    pub fn fcmeq_zero_2d(&mut self, d: VReg, n: VReg) {
        self.v2(0x4EE0_D800, d, n);
    }

    /// Emits `fcvtn vd.2s, vn.2d` (round both lanes to f32 in the low 64 bits).
    pub fn fcvtn_2s_2d(&mut self, d: VReg, n: VReg) {
        self.v2(0x0E61_6800, d, n);
    }

    /// Emits `fcvtl vd.2d, vn.2s` (widen both low f32 lanes back to f64).
    pub fn fcvtl_2d_2s(&mut self, d: VReg, n: VReg) {
        self.v2(0x0E61_7800, d, n);
    }

    /// Emits `and vd.16b, vn.16b, vm.16b`.
    pub fn and_16b(&mut self, d: VReg, n: VReg, m: VReg) {
        self.v3(0x4E20_1C00, d, n, m);
    }

    /// Emits `bic vd.16b, vn.16b, vm.16b`.
    pub fn bic_16b(&mut self, d: VReg, n: VReg, m: VReg) {
        self.v3(0x4E60_1C00, d, n, m);
    }

    /// Emits `orr vd.16b, vn.16b, vm.16b`.
    pub fn orr_16b(&mut self, d: VReg, n: VReg, m: VReg) {
        self.v3(0x4EA0_1C00, d, n, m);
    }

    /// Emits `orn vd.16b, vn.16b, vm.16b`.
    pub fn orn_16b(&mut self, d: VReg, n: VReg, m: VReg) {
        self.v3(0x4EE0_1C00, d, n, m);
    }

    /// Emits `eor vd.16b, vn.16b, vm.16b`.
    pub fn eor_16b(&mut self, d: VReg, n: VReg, m: VReg) {
        self.v3(0x6E20_1C00, d, n, m);
    }

    /// Emits `bsl vd.16b, vn.16b, vm.16b` (`vd = vd ? vn : vm` bitwise).
    pub fn bsl_16b(&mut self, d: VReg, n: VReg, m: VReg) {
        self.v3(0x6E60_1C00, d, n, m);
    }

    /// Emits `bit vd.16b, vn.16b, vm.16b` (insert `vn` bits where `vm` is set).
    pub fn bit_16b(&mut self, d: VReg, n: VReg, m: VReg) {
        self.v3(0x6EA0_1C00, d, n, m);
    }

    /// Emits `bif vd.16b, vn.16b, vm.16b` (insert `vn` bits where `vm` is clear).
    pub fn bif_16b(&mut self, d: VReg, n: VReg, m: VReg) {
        self.v3(0x6EE0_1C00, d, n, m);
    }

    /// Emits `mov vd.16b, vn.16b`.
    pub fn mov_16b(&mut self, d: VReg, n: VReg) {
        self.v3(0x4EA0_1C00, d, n, n);
    }

    /// Emits `add vd.2d, vn.2d, vm.2d`.
    pub fn add_2d(&mut self, d: VReg, n: VReg, m: VReg) {
        self.v3(0x4EE0_8400, d, n, m);
    }

    /// Emits `sub vd.2d, vn.2d, vm.2d`.
    pub fn sub_2d(&mut self, d: VReg, n: VReg, m: VReg) {
        self.v3(0x6EE0_8400, d, n, m);
    }

    /// Emits `cmeq vd.2d, vn.2d, vm.2d`.
    pub fn cmeq_2d(&mut self, d: VReg, n: VReg, m: VReg) {
        self.v3(0x6EE0_8C00, d, n, m);
    }

    /// Emits `cmhi vd.2d, vn.2d, vm.2d` (unsigned `n > m`).
    pub fn cmhi_2d(&mut self, d: VReg, n: VReg, m: VReg) {
        self.v3(0x6EE0_3400, d, n, m);
    }

    /// Emits `cmhs vd.2d, vn.2d, vm.2d` (unsigned `n >= m`).
    pub fn cmhs_2d(&mut self, d: VReg, n: VReg, m: VReg) {
        self.v3(0x6EE0_3C00, d, n, m);
    }

    /// Emits `cmeq vd.2d, vn.2d, #0`.
    pub fn cmeq_zero_2d(&mut self, d: VReg, n: VReg) {
        self.v2(0x4EE0_9800, d, n);
    }

    /// Emits `ushr vd.2d, vn.2d, #s` (`1..=64`).
    pub fn ushr_2d(&mut self, d: VReg, n: VReg, s: u32) {
        self.emit(0x6F00_0400 | ((128 - s) << 16) | vn(n) | vd(d));
    }

    /// Emits `sshr vd.2d, vn.2d, #s` (`1..=64`).
    pub fn sshr_2d(&mut self, d: VReg, n: VReg, s: u32) {
        self.emit(0x4F00_0400 | ((128 - s) << 16) | vn(n) | vd(d));
    }

    /// Emits `shl vd.2d, vn.2d, #s` (`0..=63`).
    pub fn shl_2d(&mut self, d: VReg, n: VReg, s: u32) {
        self.emit(0x4F00_5400 | ((64 + s) << 16) | vn(n) | vd(d));
    }

    /// Emits `trn1 vd.2d, vn.2d, vm.2d` (`[vn.d0, vm.d0]`).
    pub fn trn1_2d(&mut self, d: VReg, n: VReg, m: VReg) {
        self.v3(0x4EC0_2800, d, n, m);
    }

    /// Emits `trn2 vd.2d, vn.2d, vm.2d` (`[vn.d1, vm.d1]`).
    pub fn trn2_2d(&mut self, d: VReg, n: VReg, m: VReg) {
        self.v3(0x4EC0_6800, d, n, m);
    }

    /// Emits `ext vd.16b, vn.16b, vm.16b, #8` (`[vn.d1, vm.d0]`).
    pub fn ext_8(&mut self, d: VReg, n: VReg, m: VReg) {
        self.v3(0x6E00_4000, d, n, m);
    }

    /// Emits `dup vd.2d, vn.d[lane]`.
    pub fn dup_2d_lane(&mut self, d: VReg, n: VReg, lane: u32) {
        let imm5 = ((lane & 1) << 4) | 0b1000;
        self.emit(0x4E00_0400 | (imm5 << 16) | vn(n) | vd(d));
    }

    /// Emits `mov vd.d[dst_lane], vn.d[src_lane]` (`ins`).
    pub fn ins_d_lane(&mut self, d: VReg, dst_lane: u32, n: VReg, src_lane: u32) {
        let imm5 = ((dst_lane & 1) << 4) | 0b1000;
        let imm4 = (src_lane & 1) << 3;
        self.emit(0x6E00_0400 | (imm5 << 16) | (imm4 << 11) | vn(n) | vd(d));
    }

    /// Emits `mov vd.d[lane], xn` (`ins`).
    pub fn ins_d_x(&mut self, d: VReg, lane: u32, n: Reg64) {
        let imm5 = ((lane & 1) << 4) | 0b1000;
        self.emit(0x4E00_1C00 | (imm5 << 16) | rn(n) | vd(d));
    }

    /// Emits `mov xd, vn.d[lane]` (`umov`).
    pub fn umov_x_d(&mut self, d: Reg64, n: VReg, lane: u32) {
        let imm5 = ((lane & 1) << 4) | 0b1000;
        self.emit(0x4E00_3C00 | (imm5 << 16) | vn(n) | rd(d));
    }

    /// Emits `mov wd, vn.s[lane]` (`umov`).
    pub fn umov_w_s(&mut self, d: Reg64, n: VReg, lane: u32) {
        let imm5 = ((lane & 3) << 3) | 0b100;
        self.emit(0x0E00_3C00 | (imm5 << 16) | vn(n) | rd(d));
    }

    /// Emits `mov vd.s[lane], wn` (`ins`).
    pub fn ins_s_w(&mut self, d: VReg, lane: u32, n: Reg64) {
        let imm5 = ((lane & 3) << 3) | 0b100;
        self.emit(0x4E00_1C00 | (imm5 << 16) | rn(n) | vd(d));
    }

    /// Emits `movi vd.2d, #0`.
    pub fn movi_zero(&mut self, d: VReg) {
        self.emit(0x6F00_E400 | vd(d));
    }

    /// Emits `xtn vd.2s, vn.2d`.
    pub fn xtn_2s_2d(&mut self, d: VReg, n: VReg) {
        self.v2(0x0EA1_2800, d, n);
    }

    /// Emits `addp dd, vn.2d` (integer sum of both 64-bit lanes into a scalar).
    pub fn addp_d(&mut self, d: VReg, n: VReg) {
        self.v2(0x5EF1_B800, d, n);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bitmask_immediates_round_trip() {
        // Known encodings (from the ARM ARM / LLVM).
        assert_eq!(encode_bitmask_imm(0x20, false), Some((0, 27, 0)));
        assert_eq!(encode_bitmask_imm(0xFFFF_FFFE, false), Some((0, 31, 30)));
        assert_eq!(encode_bitmask_imm(0x0000_FFFF, false), Some((0, 0, 15)));
        assert_eq!(encode_bitmask_imm(0x5555_5555, false), Some((0, 0, 0x3C)));
        assert_eq!(encode_bitmask_imm(0, false), None);
        assert_eq!(encode_bitmask_imm(0xFFFF_FFFF, false), None);
        assert_eq!(encode_bitmask_imm(0x1234_5678, false), None);
        assert_eq!(encode_bitmask_imm(0xFFFF_FFFF_0000_0000, true), Some((1, 32, 31)));
        // Exhaustive decode check of every encodable 32-bit pattern.
        for n_imms in 0..64u32 {
            for immr in 0..32u32 {
                let len = 31 - (!n_imms & 0x3F).leading_zeros().min(31);
                let _ = len;
                let size = if (n_imms & 0x20) == 0 {
                    32
                } else if (n_imms & 0x10) == 0 {
                    16
                } else if (n_imms & 0x08) == 0 {
                    8
                } else if (n_imms & 0x04) == 0 {
                    4
                } else if (n_imms & 0x02) == 0 {
                    2
                } else {
                    continue;
                };
                let s = n_imms & (size - 1);
                if s == size - 1 || immr >= size {
                    continue;
                }
                let run = (1u64 << (s + 1)) - 1;
                let emask = (1u64 << size) - 1;
                let elem =
                    if immr == 0 { run } else { ((run >> immr) | (run << (size - immr))) & emask };
                let mut v = 0u64;
                let mut i = 0;
                while i < 32 {
                    v |= elem << i;
                    i += size;
                }
                let v = v as u32;
                let (nn, er, es) = encode_bitmask_imm(u64::from(v), false).expect("encodable");
                assert_eq!(nn, 0);
                // Re-decode and compare.
                let size2 = if (es & 0x20) == 0 {
                    32
                } else if (es & 0x10) == 0 {
                    16
                } else if (es & 0x08) == 0 {
                    8
                } else if (es & 0x04) == 0 {
                    4
                } else {
                    2
                };
                let s2 = es & (size2 - 1);
                let run2 = (1u64 << (s2 + 1)) - 1;
                let em2 = (1u64 << size2) - 1;
                let el2 =
                    if er == 0 { run2 } else { ((run2 >> er) | (run2 << (size2 - er))) & em2 };
                let mut v2 = 0u64;
                let mut j = 0;
                while j < 32 {
                    v2 |= el2 << j;
                    j += size2;
                }
                assert_eq!(v2 as u32, v, "bitmask {v:#x}");
            }
        }
    }

    #[test]
    fn label_fixups_resolve_all_branch_kinds() {
        let mut a = Asm64::new();
        let fwd = a.label();
        let back = a.label();
        a.bind(back);
        a.b_cond(Cond::Ne, fwd);
        a.cbz(false, Reg64::X3, fwd);
        a.tbnz(Reg64::X4, 33, fwd);
        a.b(back);
        a.adr(Reg64::X5, fwd);
        a.bind(fwd);
        a.ret();
        a.finish();
        let w = a.words();
        assert_eq!(w[0], 0x5400_00A1); // b.ne +5
        assert_eq!(w[1], 0x3400_0083); // cbz w3, +4
        assert_eq!(w[2], 0xB708_0064); // tbnz x4, #33, +3
        assert_eq!(w[3], 0x17FF_FFFD); // b -3
        assert_eq!(w[4], 0x1000_0025); // adr x5, +4 bytes
    }
}
