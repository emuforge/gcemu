//! Self-contained AArch64 (A64) machine-code encoder for the Macronix DSP JIT.
//!
//! Emits little-endian 32-bit A64 instructions: integer ALU (shifted register,
//! extended register, 12-bit immediates, logical bitmask immediates), move-wide
//! immediates, bitfield ops (`sbfm`/`ubfm`/`bfm` and their `sbfx`/`ubfx`/`bfi`/
//! `sbfiz`/`lsl`/`lsr`/`asr` aliases), multiply-accumulate, conditional select,
//! loads/stores (unsigned scaled immediate, register offset, pair pre/post index),
//! and branches (`b`, `bl`, `b.cond`, `cbz`/`cbnz`, `tbz`/`tbnz`, `br`, `blr`,
//! `ret`) with local labels and branches to absolute offsets inside the shared
//! `CodeMemory` buffer (helpers and trampolines).
//!
//! `x18` (the platform register on Darwin and the shadow call stack on Android)
//! is never used by the DSP JIT.

#![allow(dead_code)]

/// AArch64 general-purpose register number (`0..=30`, `31` = `ZR` or `SP` by context).
pub type R = u8;

pub const X0: R = 0;
pub const X1: R = 1;
pub const X2: R = 2;
pub const X3: R = 3;
pub const X4: R = 4;
pub const X5: R = 5;
pub const X6: R = 6;
pub const X7: R = 7;
pub const X8: R = 8;
pub const X9: R = 9;
pub const X10: R = 10;
pub const X11: R = 11;
pub const X12: R = 12;
pub const X13: R = 13;
pub const X14: R = 14;
pub const X15: R = 15;
pub const X16: R = 16;
pub const X17: R = 17;
pub const X19: R = 19;
pub const X20: R = 20;
pub const X21: R = 21;
pub const X22: R = 22;
pub const X23: R = 23;
pub const X24: R = 24;
pub const X25: R = 25;
pub const X26: R = 26;
pub const X27: R = 27;
pub const X28: R = 28;
pub const X29: R = 29;
pub const X30: R = 30;
/// Zero register (`xzr`/`wzr`) in data-processing operand positions.
pub const ZR: R = 31;
/// Stack pointer in address-base / add-immediate positions.
pub const SP: R = 31;

/// A64 condition codes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Cond {
    Eq = 0,
    Ne = 1,
    Hs = 2,
    Lo = 3,
    Mi = 4,
    Pl = 5,
    Vs = 6,
    Vc = 7,
    Hi = 8,
    Ls = 9,
    Ge = 10,
    Lt = 11,
    Gt = 12,
    Le = 13,
}

impl Cond {
    /// Returns the logically inverted condition.
    #[must_use]
    pub const fn invert(self) -> Self {
        match self {
            Self::Eq => Self::Ne,
            Self::Ne => Self::Eq,
            Self::Hs => Self::Lo,
            Self::Lo => Self::Hs,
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
        }
    }
}

/// Shift type for shifted-register operands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Shift {
    Lsl = 0,
    Lsr = 1,
    Asr = 2,
}

/// Opaque local label.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Label(usize);

#[derive(Clone, Copy)]
enum FixKind {
    /// `b`/`bl` imm26 at bits `0..26`.
    Imm26,
    /// `b.cond`/`cbz`/`cbnz` imm19 at bits `5..24`.
    Imm19,
    /// `tbz`/`tbnz` imm14 at bits `5..19`.
    Imm14,
}

#[derive(Clone, Copy)]
enum Target {
    Label(Label),
    /// Absolute byte offset from the start of the `CodeMemory` buffer.
    Abs(usize),
}

struct Fixup {
    at: usize,
    kind: FixKind,
    target: Target,
}

/// Encodes `imm` as an A64 logical (bitmask) immediate for a `size`-bit register,
/// returning the 13-bit `N:immr:imms` field.
#[must_use]
pub fn encode_logical_imm(imm: u64, size: u32) -> Option<u32> {
    let full = if size == 64 { u64::MAX } else { (1u64 << size) - 1 };
    let mut imm = imm & full;
    if imm == 0 || imm == full {
        return None;
    }
    let is_mask = |v: u64| v != 0 && (v.wrapping_add(1) & v) == 0;
    let is_shifted_mask = |v: u64| v != 0 && is_mask((v - 1) | v);

    let mut elem = size;
    loop {
        elem /= 2;
        let mask = (1u64 << elem) - 1;
        if (imm & mask) != ((imm >> elem) & mask) {
            elem *= 2;
            break;
        }
        if elem <= 2 {
            break;
        }
    }
    let mask = u64::MAX >> (64 - elem);
    imm &= mask;
    let (i, cto);
    if is_shifted_mask(imm) {
        i = imm.trailing_zeros();
        cto = (imm >> i).trailing_ones();
    } else {
        imm |= !mask;
        if !is_shifted_mask(!imm) {
            return None;
        }
        let clo = imm.leading_ones();
        i = 64 - clo;
        cto = clo + imm.trailing_ones() - (64 - elem);
    }
    let immr = (elem - i) & (elem - 1);
    let mut nimms: u64 = (!(u64::from(elem) - 1)) << 1;
    nimms |= u64::from(cto - 1);
    let n = (((nimms >> 6) & 1) ^ 1) as u32;
    Some((n << 12) | (immr << 6) | ((nimms & 0x3f) as u32))
}

/// A64 instruction buffer with local labels and deferred branch fixups.
pub struct Asm {
    words: Vec<u32>,
    labels: Vec<Option<usize>>,
    fixups: Vec<Fixup>,
}

impl Asm {
    #[must_use]
    pub fn with_capacity(insts: usize) -> Self {
        Self { words: Vec::with_capacity(insts), labels: Vec::new(), fixups: Vec::new() }
    }

    /// Current length in bytes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.words.len() * 4
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.words.is_empty()
    }

    #[inline]
    pub fn emit(&mut self, w: u32) {
        self.words.push(w);
    }

    pub fn new_label(&mut self) -> Label {
        self.labels.push(None);
        Label(self.labels.len() - 1)
    }

    pub fn bind(&mut self, l: Label) {
        self.labels[l.0] = Some(self.len());
    }

    /// Resolves all fixups relative to `base_off` (the buffer offset this code will be
    /// placed at) and returns the little-endian bytes.
    ///
    /// # Panics
    /// If a label is unbound or a branch target is out of range.
    #[must_use]
    pub fn finish(mut self, base_off: usize) -> Vec<u8> {
        for f in std::mem::take(&mut self.fixups) {
            let target_abs = match f.target {
                Target::Label(l) => base_off + self.labels[l.0].expect("unbound A64 label"),
                Target::Abs(off) => off,
            };
            let from_abs = base_off + f.at;
            let delta = (target_abs as i64 - from_abs as i64) / 4;
            let idx = f.at / 4;
            let w = &mut self.words[idx];
            match f.kind {
                FixKind::Imm26 => {
                    assert!((-(1 << 25)..(1 << 25)).contains(&delta), "A64 imm26 out of range");
                    *w |= (delta as u32) & 0x03ff_ffff;
                }
                FixKind::Imm19 => {
                    assert!((-(1 << 18)..(1 << 18)).contains(&delta), "A64 imm19 out of range");
                    *w |= ((delta as u32) & 0x7_ffff) << 5;
                }
                FixKind::Imm14 => {
                    assert!((-(1 << 13)..(1 << 13)).contains(&delta), "A64 imm14 out of range");
                    *w |= ((delta as u32) & 0x3fff) << 5;
                }
            }
        }
        let mut out = Vec::with_capacity(self.words.len() * 4);
        for w in &self.words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }

    fn fix(&mut self, kind: FixKind, target: Target) {
        let at = self.len();
        self.fixups.push(Fixup { at, kind, target });
    }

    // ------------------------------------------------------------------
    // Branches
    // ------------------------------------------------------------------

    pub fn b(&mut self, l: Label) {
        self.fix(FixKind::Imm26, Target::Label(l));
        self.emit(0x1400_0000);
    }
    pub fn b_abs(&mut self, off: usize) {
        self.fix(FixKind::Imm26, Target::Abs(off));
        self.emit(0x1400_0000);
    }
    pub fn bl_abs(&mut self, off: usize) {
        self.fix(FixKind::Imm26, Target::Abs(off));
        self.emit(0x9400_0000);
    }
    pub fn bcond(&mut self, c: Cond, l: Label) {
        self.fix(FixKind::Imm19, Target::Label(l));
        self.emit(0x5400_0000 | c as u32);
    }
    /// `b.cond` to an absolute buffer offset of any distance (`b.!cond +8; b off`).
    pub fn bcond_abs(&mut self, c: Cond, off: usize) {
        self.emit(0x5400_0000 | c.invert() as u32 | (2 << 5));
        self.b_abs(off);
    }
    pub fn cbz32(&mut self, rt: R, l: Label) {
        self.fix(FixKind::Imm19, Target::Label(l));
        self.emit(0x3400_0000 | u32::from(rt));
    }
    pub fn cbnz32(&mut self, rt: R, l: Label) {
        self.fix(FixKind::Imm19, Target::Label(l));
        self.emit(0x3500_0000 | u32::from(rt));
    }
    pub fn cbz64(&mut self, rt: R, l: Label) {
        self.fix(FixKind::Imm19, Target::Label(l));
        self.emit(0xb400_0000 | u32::from(rt));
    }
    pub fn cbnz64(&mut self, rt: R, l: Label) {
        self.fix(FixKind::Imm19, Target::Label(l));
        self.emit(0xb500_0000 | u32::from(rt));
    }
    pub fn tbz(&mut self, rt: R, bit: u32, l: Label) {
        self.fix(FixKind::Imm14, Target::Label(l));
        self.emit(0x3600_0000 | ((bit >> 5) << 31) | ((bit & 31) << 19) | u32::from(rt));
    }
    pub fn tbnz(&mut self, rt: R, bit: u32, l: Label) {
        self.fix(FixKind::Imm14, Target::Label(l));
        self.emit(0x3700_0000 | ((bit >> 5) << 31) | ((bit & 31) << 19) | u32::from(rt));
    }
    pub fn br(&mut self, rn: R) {
        self.emit(0xd61f_0000 | (u32::from(rn) << 5));
    }
    pub fn blr(&mut self, rn: R) {
        self.emit(0xd63f_0000 | (u32::from(rn) << 5));
    }
    pub fn ret(&mut self) {
        self.emit(0xd65f_03c0);
    }
    pub fn nop(&mut self) {
        self.emit(0xd503_201f);
    }

    // ------------------------------------------------------------------
    // Add/sub immediate (imm 0..4095, optionally shifted by 12)
    // ------------------------------------------------------------------

    fn addsub_imm(&mut self, base: u32, rd: R, rn: R, imm: u32) {
        let (sh, imm12) = if imm < 0x1000 {
            (0, imm)
        } else {
            assert!(imm & 0xfff == 0 && imm < 0x100_0000, "A64 add/sub imm out of range");
            (1, imm >> 12)
        };
        self.emit(base | (sh << 22) | (imm12 << 10) | (u32::from(rn) << 5) | u32::from(rd));
    }
    pub fn add64_imm(&mut self, rd: R, rn: R, imm: u32) {
        self.addsub_imm(0x9100_0000, rd, rn, imm);
    }
    pub fn add32_imm(&mut self, rd: R, rn: R, imm: u32) {
        self.addsub_imm(0x1100_0000, rd, rn, imm);
    }
    pub fn sub64_imm(&mut self, rd: R, rn: R, imm: u32) {
        self.addsub_imm(0xd100_0000, rd, rn, imm);
    }
    pub fn sub32_imm(&mut self, rd: R, rn: R, imm: u32) {
        self.addsub_imm(0x5100_0000, rd, rn, imm);
    }
    pub fn subs64_imm(&mut self, rd: R, rn: R, imm: u32) {
        self.addsub_imm(0xf100_0000, rd, rn, imm);
    }
    pub fn subs32_imm(&mut self, rd: R, rn: R, imm: u32) {
        self.addsub_imm(0x7100_0000, rd, rn, imm);
    }
    pub fn cmp64_imm(&mut self, rn: R, imm: u32) {
        self.subs64_imm(ZR, rn, imm);
    }
    pub fn cmp32_imm(&mut self, rn: R, imm: u32) {
        self.subs32_imm(ZR, rn, imm);
    }
    pub fn cmn64_imm(&mut self, rn: R, imm: u32) {
        self.addsub_imm(0xb100_0000, ZR, rn, imm);
    }
    pub fn cmn32_imm(&mut self, rn: R, imm: u32) {
        self.addsub_imm(0x3100_0000, ZR, rn, imm);
    }

    // ------------------------------------------------------------------
    // Logical immediate (falls back to a scratch register when unencodable)
    // ------------------------------------------------------------------

    fn logic_imm(&mut self, base64: u32, is64: bool, rd: R, rn: R, imm: u64) -> bool {
        let size = if is64 { 64 } else { 32 };
        if let Some(enc) = encode_logical_imm(imm, size) {
            let base = if is64 { base64 } else { base64 & 0x7fff_ffff };
            self.emit(base | (enc << 10) | (u32::from(rn) << 5) | u32::from(rd));
            true
        } else {
            false
        }
    }

    /// `and rd, rn, #imm` (64-bit). Uses `x17` as scratch if `imm` is unencodable.
    pub fn and64_imm(&mut self, rd: R, rn: R, imm: u64) {
        if !self.logic_imm(0x9200_0000, true, rd, rn, imm) {
            self.mov64_imm(X17, imm);
            self.and64(rd, rn, X17);
        }
    }
    pub fn and32_imm(&mut self, rd: R, rn: R, imm: u32) {
        if !self.logic_imm(0x9200_0000, false, rd, rn, u64::from(imm)) {
            self.mov32_imm(X17, imm);
            self.and32(rd, rn, X17);
        }
    }
    pub fn orr64_imm(&mut self, rd: R, rn: R, imm: u64) {
        if !self.logic_imm(0xb200_0000, true, rd, rn, imm) {
            self.mov64_imm(X17, imm);
            self.orr64(rd, rn, X17);
        }
    }
    pub fn orr32_imm(&mut self, rd: R, rn: R, imm: u32) {
        if !self.logic_imm(0xb200_0000, false, rd, rn, u64::from(imm)) {
            self.mov32_imm(X17, imm);
            self.orr32(rd, rn, X17);
        }
    }
    pub fn eor32_imm(&mut self, rd: R, rn: R, imm: u32) {
        if !self.logic_imm(0xd200_0000, false, rd, rn, u64::from(imm)) {
            self.mov32_imm(X17, imm);
            self.eor32(rd, rn, X17);
        }
    }
    pub fn tst32_imm(&mut self, rn: R, imm: u32) {
        if !self.logic_imm(0xf200_0000, false, ZR, rn, u64::from(imm)) {
            self.mov32_imm(X17, imm);
            self.tst32(rn, X17);
        }
    }

    // ------------------------------------------------------------------
    // Move wide / immediates
    // ------------------------------------------------------------------

    pub fn movz32(&mut self, rd: R, imm16: u16, hw: u32) {
        self.emit(0x5280_0000 | (hw << 21) | (u32::from(imm16) << 5) | u32::from(rd));
    }
    pub fn movz64(&mut self, rd: R, imm16: u16, hw: u32) {
        self.emit(0xd280_0000 | (hw << 21) | (u32::from(imm16) << 5) | u32::from(rd));
    }
    pub fn movk32(&mut self, rd: R, imm16: u16, hw: u32) {
        self.emit(0x7280_0000 | (hw << 21) | (u32::from(imm16) << 5) | u32::from(rd));
    }
    pub fn movk64(&mut self, rd: R, imm16: u16, hw: u32) {
        self.emit(0xf280_0000 | (hw << 21) | (u32::from(imm16) << 5) | u32::from(rd));
    }
    pub fn movn32(&mut self, rd: R, imm16: u16, hw: u32) {
        self.emit(0x1280_0000 | (hw << 21) | (u32::from(imm16) << 5) | u32::from(rd));
    }
    pub fn movn64(&mut self, rd: R, imm16: u16, hw: u32) {
        self.emit(0x9280_0000 | (hw << 21) | (u32::from(imm16) << 5) | u32::from(rd));
    }

    /// Loads a 32-bit immediate (upper 32 bits of `xd` cleared).
    pub fn mov32_imm(&mut self, rd: R, imm: u32) {
        let lo = (imm & 0xffff) as u16;
        let hi = (imm >> 16) as u16;
        if hi == 0 {
            self.movz32(rd, lo, 0);
        } else if lo == 0 {
            self.movz32(rd, hi, 1);
        } else if hi == 0xffff {
            self.movn32(rd, !lo, 0);
        } else if lo == 0xffff {
            self.movn32(rd, !hi, 1);
        } else if let Some(enc) = encode_logical_imm(u64::from(imm), 32) {
            self.emit(0x3200_0000 | (enc << 10) | (u32::from(ZR) << 5) | u32::from(rd));
        } else {
            self.movz32(rd, lo, 0);
            self.movk32(rd, hi, 1);
        }
    }

    /// Loads a 64-bit immediate.
    pub fn mov64_imm(&mut self, rd: R, imm: u64) {
        if imm <= u64::from(u32::MAX) {
            self.mov32_imm(rd, imm as u32);
            return;
        }
        let halves = [
            (imm & 0xffff) as u16,
            ((imm >> 16) & 0xffff) as u16,
            ((imm >> 32) & 0xffff) as u16,
            ((imm >> 48) & 0xffff) as u16,
        ];
        let ones = halves.iter().filter(|&&h| h == 0xffff).count();
        if ones >= 2 {
            let mut first = true;
            for (hw, &h) in halves.iter().enumerate() {
                if h != 0xffff {
                    if first {
                        self.movn64(rd, !h, hw as u32);
                        first = false;
                    } else {
                        self.movk64(rd, h, hw as u32);
                    }
                }
            }
            if first {
                self.movn64(rd, 0, 0);
            }
            return;
        }
        if let Some(enc) = encode_logical_imm(imm, 64) {
            self.emit(0xb200_0000 | (enc << 10) | (u32::from(ZR) << 5) | u32::from(rd));
            return;
        }
        let mut first = true;
        for (hw, &h) in halves.iter().enumerate() {
            if h != 0 {
                if first {
                    self.movz64(rd, h, hw as u32);
                    first = false;
                } else {
                    self.movk64(rd, h, hw as u32);
                }
            }
        }
    }

    // ------------------------------------------------------------------
    // Logical / arithmetic shifted register
    // ------------------------------------------------------------------

    fn dp_reg(&mut self, base: u32, rd: R, rn: R, rm: R, shift: Shift, amount: u32) {
        self.emit(
            base | ((shift as u32) << 22)
                | (u32::from(rm) << 16)
                | (amount << 10)
                | (u32::from(rn) << 5)
                | u32::from(rd),
        );
    }

    pub fn mov64(&mut self, rd: R, rm: R) {
        self.dp_reg(0xaa00_0000, rd, ZR, rm, Shift::Lsl, 0);
    }
    pub fn mov32(&mut self, rd: R, rm: R) {
        self.dp_reg(0x2a00_0000, rd, ZR, rm, Shift::Lsl, 0);
    }
    pub fn mvn32(&mut self, rd: R, rm: R) {
        self.dp_reg(0x2a20_0000, rd, ZR, rm, Shift::Lsl, 0);
    }
    pub fn and64(&mut self, rd: R, rn: R, rm: R) {
        self.dp_reg(0x8a00_0000, rd, rn, rm, Shift::Lsl, 0);
    }
    pub fn and32(&mut self, rd: R, rn: R, rm: R) {
        self.dp_reg(0x0a00_0000, rd, rn, rm, Shift::Lsl, 0);
    }
    pub fn bic64(&mut self, rd: R, rn: R, rm: R) {
        self.dp_reg(0x8a20_0000, rd, rn, rm, Shift::Lsl, 0);
    }
    pub fn orr64(&mut self, rd: R, rn: R, rm: R) {
        self.dp_reg(0xaa00_0000, rd, rn, rm, Shift::Lsl, 0);
    }
    pub fn orr32(&mut self, rd: R, rn: R, rm: R) {
        self.dp_reg(0x2a00_0000, rd, rn, rm, Shift::Lsl, 0);
    }
    pub fn orr32_shift(&mut self, rd: R, rn: R, rm: R, shift: Shift, amount: u32) {
        self.dp_reg(0x2a00_0000, rd, rn, rm, shift, amount);
    }
    pub fn orr64_shift(&mut self, rd: R, rn: R, rm: R, shift: Shift, amount: u32) {
        self.dp_reg(0xaa00_0000, rd, rn, rm, shift, amount);
    }
    pub fn eor64(&mut self, rd: R, rn: R, rm: R) {
        self.dp_reg(0xca00_0000, rd, rn, rm, Shift::Lsl, 0);
    }
    pub fn eor32(&mut self, rd: R, rn: R, rm: R) {
        self.dp_reg(0x4a00_0000, rd, rn, rm, Shift::Lsl, 0);
    }
    pub fn eor32_shift(&mut self, rd: R, rn: R, rm: R, shift: Shift, amount: u32) {
        self.dp_reg(0x4a00_0000, rd, rn, rm, shift, amount);
    }
    pub fn tst64(&mut self, rn: R, rm: R) {
        self.dp_reg(0xea00_0000, ZR, rn, rm, Shift::Lsl, 0);
    }
    pub fn tst32(&mut self, rn: R, rm: R) {
        self.dp_reg(0x6a00_0000, ZR, rn, rm, Shift::Lsl, 0);
    }
    pub fn ands64(&mut self, rd: R, rn: R, rm: R) {
        self.dp_reg(0xea00_0000, rd, rn, rm, Shift::Lsl, 0);
    }

    pub fn add64(&mut self, rd: R, rn: R, rm: R) {
        self.dp_reg(0x8b00_0000, rd, rn, rm, Shift::Lsl, 0);
    }
    pub fn add64_shift(&mut self, rd: R, rn: R, rm: R, shift: Shift, amount: u32) {
        self.dp_reg(0x8b00_0000, rd, rn, rm, shift, amount);
    }
    pub fn add32(&mut self, rd: R, rn: R, rm: R) {
        self.dp_reg(0x0b00_0000, rd, rn, rm, Shift::Lsl, 0);
    }
    pub fn sub64(&mut self, rd: R, rn: R, rm: R) {
        self.dp_reg(0xcb00_0000, rd, rn, rm, Shift::Lsl, 0);
    }
    pub fn sub32(&mut self, rd: R, rn: R, rm: R) {
        self.dp_reg(0x4b00_0000, rd, rn, rm, Shift::Lsl, 0);
    }
    pub fn subs64(&mut self, rd: R, rn: R, rm: R) {
        self.dp_reg(0xeb00_0000, rd, rn, rm, Shift::Lsl, 0);
    }
    pub fn cmp64(&mut self, rn: R, rm: R) {
        self.subs64(ZR, rn, rm);
    }
    pub fn cmp32(&mut self, rn: R, rm: R) {
        self.dp_reg(0x6b00_0000, ZR, rn, rm, Shift::Lsl, 0);
    }
    pub fn neg64(&mut self, rd: R, rm: R) {
        self.sub64(rd, ZR, rm);
    }
    /// `cmp xn, wm, sxtw` (extended register).
    pub fn cmp64_sxtw(&mut self, rn: R, rm: R) {
        self.emit(0xeb20_c000 | (u32::from(rm) << 16) | (u32::from(rn) << 5) | u32::from(ZR));
    }

    // ------------------------------------------------------------------
    // Variable shifts
    // ------------------------------------------------------------------

    pub fn lslv64(&mut self, rd: R, rn: R, rm: R) {
        self.emit(0x9ac0_2000 | (u32::from(rm) << 16) | (u32::from(rn) << 5) | u32::from(rd));
    }
    pub fn lsrv64(&mut self, rd: R, rn: R, rm: R) {
        self.emit(0x9ac0_2400 | (u32::from(rm) << 16) | (u32::from(rn) << 5) | u32::from(rd));
    }
    pub fn asrv64(&mut self, rd: R, rn: R, rm: R) {
        self.emit(0x9ac0_2800 | (u32::from(rm) << 16) | (u32::from(rn) << 5) | u32::from(rd));
    }

    // ------------------------------------------------------------------
    // Bitfield
    // ------------------------------------------------------------------

    fn bfm(&mut self, base: u32, rd: R, rn: R, immr: u32, imms: u32) {
        self.emit(base | (immr << 16) | (imms << 10) | (u32::from(rn) << 5) | u32::from(rd));
    }
    pub fn sbfm64(&mut self, rd: R, rn: R, immr: u32, imms: u32) {
        self.bfm(0x9340_0000, rd, rn, immr, imms);
    }
    pub fn ubfm64(&mut self, rd: R, rn: R, immr: u32, imms: u32) {
        self.bfm(0xd340_0000, rd, rn, immr, imms);
    }
    pub fn bfm64(&mut self, rd: R, rn: R, immr: u32, imms: u32) {
        self.bfm(0xb340_0000, rd, rn, immr, imms);
    }
    pub fn sbfm32(&mut self, rd: R, rn: R, immr: u32, imms: u32) {
        self.bfm(0x1300_0000, rd, rn, immr, imms);
    }
    pub fn ubfm32(&mut self, rd: R, rn: R, immr: u32, imms: u32) {
        self.bfm(0x5300_0000, rd, rn, immr, imms);
    }
    pub fn bfm32(&mut self, rd: R, rn: R, immr: u32, imms: u32) {
        self.bfm(0x3300_0000, rd, rn, immr, imms);
    }

    pub fn lsl64_imm(&mut self, rd: R, rn: R, sh: u32) {
        if sh == 0 {
            if rd != rn {
                self.mov64(rd, rn);
            }
            return;
        }
        self.ubfm64(rd, rn, (64 - sh) & 63, 63 - sh);
    }
    pub fn lsr64_imm(&mut self, rd: R, rn: R, sh: u32) {
        if sh == 0 {
            if rd != rn {
                self.mov64(rd, rn);
            }
            return;
        }
        self.ubfm64(rd, rn, sh, 63);
    }
    pub fn asr64_imm(&mut self, rd: R, rn: R, sh: u32) {
        if sh == 0 {
            if rd != rn {
                self.mov64(rd, rn);
            }
            return;
        }
        self.sbfm64(rd, rn, sh, 63);
    }
    pub fn lsl32_imm(&mut self, rd: R, rn: R, sh: u32) {
        self.ubfm32(rd, rn, (32 - sh) & 31, 31 - sh);
    }
    pub fn lsr32_imm(&mut self, rd: R, rn: R, sh: u32) {
        self.ubfm32(rd, rn, sh, 31);
    }
    pub fn asr32_imm(&mut self, rd: R, rn: R, sh: u32) {
        self.sbfm32(rd, rn, sh, 31);
    }
    /// Signed bitfield extract into a 64-bit register.
    pub fn sbfx64(&mut self, rd: R, rn: R, lsb: u32, width: u32) {
        self.sbfm64(rd, rn, lsb, lsb + width - 1);
    }
    /// Unsigned bitfield extract into a 64-bit register.
    pub fn ubfx64(&mut self, rd: R, rn: R, lsb: u32, width: u32) {
        self.ubfm64(rd, rn, lsb, lsb + width - 1);
    }
    pub fn sbfx32(&mut self, rd: R, rn: R, lsb: u32, width: u32) {
        self.sbfm32(rd, rn, lsb, lsb + width - 1);
    }
    pub fn ubfx32(&mut self, rd: R, rn: R, lsb: u32, width: u32) {
        self.ubfm32(rd, rn, lsb, lsb + width - 1);
    }
    /// Bitfield insert (64-bit).
    pub fn bfi64(&mut self, rd: R, rn: R, lsb: u32, width: u32) {
        self.bfm64(rd, rn, (64 - lsb) & 63, width - 1);
    }
    /// Bitfield insert (32-bit).
    pub fn bfi32(&mut self, rd: R, rn: R, lsb: u32, width: u32) {
        self.bfm32(rd, rn, (32 - lsb) & 31, width - 1);
    }
    /// Signed bitfield insert in zeros (64-bit).
    pub fn sbfiz64(&mut self, rd: R, rn: R, lsb: u32, width: u32) {
        self.sbfm64(rd, rn, (64 - lsb) & 63, width - 1);
    }
    pub fn sxth64(&mut self, rd: R, rn: R) {
        self.sbfm64(rd, rn, 0, 15);
    }
    pub fn sxtw64(&mut self, rd: R, rn: R) {
        self.sbfm64(rd, rn, 0, 31);
    }
    pub fn sxtb64(&mut self, rd: R, rn: R) {
        self.sbfm64(rd, rn, 0, 7);
    }
    pub fn sxth32(&mut self, rd: R, rn: R) {
        self.sbfm32(rd, rn, 0, 15);
    }
    pub fn uxth32(&mut self, rd: R, rn: R) {
        self.ubfm32(rd, rn, 0, 15);
    }
    /// Sign-extends the low 40 bits of `rn` into `rd`.
    pub fn sext40(&mut self, rd: R, rn: R) {
        self.sbfm64(rd, rn, 0, 39);
    }

    // ------------------------------------------------------------------
    // Multiply
    // ------------------------------------------------------------------

    pub fn mul64(&mut self, rd: R, rn: R, rm: R) {
        self.madd64(rd, rn, rm, ZR);
    }
    pub fn madd64(&mut self, rd: R, rn: R, rm: R, ra: R) {
        self.emit(
            0x9b00_0000
                | (u32::from(rm) << 16)
                | (u32::from(ra) << 10)
                | (u32::from(rn) << 5)
                | u32::from(rd),
        );
    }
    pub fn msub64(&mut self, rd: R, rn: R, rm: R, ra: R) {
        self.emit(
            0x9b00_8000
                | (u32::from(rm) << 16)
                | (u32::from(ra) << 10)
                | (u32::from(rn) << 5)
                | u32::from(rd),
        );
    }
    /// `smaddl xd, wn, wm, xa`.
    pub fn smaddl(&mut self, rd: R, rn: R, rm: R, ra: R) {
        self.emit(
            0x9b20_0000
                | (u32::from(rm) << 16)
                | (u32::from(ra) << 10)
                | (u32::from(rn) << 5)
                | u32::from(rd),
        );
    }
    /// `smsubl xd, wn, wm, xa`.
    pub fn smsubl(&mut self, rd: R, rn: R, rm: R, ra: R) {
        self.emit(
            0x9b20_8000
                | (u32::from(rm) << 16)
                | (u32::from(ra) << 10)
                | (u32::from(rn) << 5)
                | u32::from(rd),
        );
    }

    // ------------------------------------------------------------------
    // Conditional select
    // ------------------------------------------------------------------

    pub fn csel64(&mut self, rd: R, rn: R, rm: R, c: Cond) {
        self.emit(
            0x9a80_0000
                | (u32::from(rm) << 16)
                | ((c as u32) << 12)
                | (u32::from(rn) << 5)
                | u32::from(rd),
        );
    }
    pub fn csel32(&mut self, rd: R, rn: R, rm: R, c: Cond) {
        self.emit(
            0x1a80_0000
                | (u32::from(rm) << 16)
                | ((c as u32) << 12)
                | (u32::from(rn) << 5)
                | u32::from(rd),
        );
    }
    pub fn csinc32(&mut self, rd: R, rn: R, rm: R, c: Cond) {
        self.emit(
            0x1a80_0400
                | (u32::from(rm) << 16)
                | ((c as u32) << 12)
                | (u32::from(rn) << 5)
                | u32::from(rd),
        );
    }
    pub fn csneg64(&mut self, rd: R, rn: R, rm: R, c: Cond) {
        self.emit(
            0xda80_0400
                | (u32::from(rm) << 16)
                | ((c as u32) << 12)
                | (u32::from(rn) << 5)
                | u32::from(rd),
        );
    }
    /// `cset wd, c`.
    pub fn cset32(&mut self, rd: R, c: Cond) {
        self.csinc32(rd, ZR, ZR, c.invert());
    }

    // ------------------------------------------------------------------
    // Loads / stores (unsigned scaled immediate offset)
    // ------------------------------------------------------------------

    fn ldst_uimm(&mut self, base: u32, scale: u32, rt: R, rn: R, off: u32) {
        assert!(off.is_multiple_of(1 << scale), "A64 unaligned ld/st offset");
        let imm12 = off >> scale;
        assert!(imm12 < 0x1000, "A64 ld/st offset out of range");
        self.emit(base | (imm12 << 10) | (u32::from(rn) << 5) | u32::from(rt));
    }
    pub fn ldr64(&mut self, rt: R, rn: R, off: u32) {
        self.ldst_uimm(0xf940_0000, 3, rt, rn, off);
    }
    pub fn str64(&mut self, rt: R, rn: R, off: u32) {
        self.ldst_uimm(0xf900_0000, 3, rt, rn, off);
    }
    pub fn ldr32(&mut self, rt: R, rn: R, off: u32) {
        self.ldst_uimm(0xb940_0000, 2, rt, rn, off);
    }
    pub fn str32(&mut self, rt: R, rn: R, off: u32) {
        self.ldst_uimm(0xb900_0000, 2, rt, rn, off);
    }
    pub fn ldrh(&mut self, rt: R, rn: R, off: u32) {
        self.ldst_uimm(0x7940_0000, 1, rt, rn, off);
    }
    pub fn strh(&mut self, rt: R, rn: R, off: u32) {
        self.ldst_uimm(0x7900_0000, 1, rt, rn, off);
    }
    pub fn ldrsh64(&mut self, rt: R, rn: R, off: u32) {
        self.ldst_uimm(0x7980_0000, 1, rt, rn, off);
    }
    pub fn ldrb(&mut self, rt: R, rn: R, off: u32) {
        self.ldst_uimm(0x3940_0000, 0, rt, rn, off);
    }
    pub fn strb(&mut self, rt: R, rn: R, off: u32) {
        self.ldst_uimm(0x3900_0000, 0, rt, rn, off);
    }

    // ------------------------------------------------------------------
    // Loads / stores (register offset)
    // ------------------------------------------------------------------

    /// `ldrh wt, [xn, wm, uxtw #1]`.
    pub fn ldrh_uxtw1(&mut self, rt: R, rn: R, rm: R) {
        self.emit(0x7860_5800 | (u32::from(rm) << 16) | (u32::from(rn) << 5) | u32::from(rt));
    }
    /// `strh wt, [xn, wm, uxtw #1]`.
    pub fn strh_uxtw1(&mut self, rt: R, rn: R, rm: R) {
        self.emit(0x7820_5800 | (u32::from(rm) << 16) | (u32::from(rn) << 5) | u32::from(rt));
    }
    /// `ldrh wt, [xn, xm, lsl #1]`.
    pub fn ldrh_lsl1(&mut self, rt: R, rn: R, rm: R) {
        self.emit(0x7860_7800 | (u32::from(rm) << 16) | (u32::from(rn) << 5) | u32::from(rt));
    }
    /// `strh wt, [xn, xm, lsl #1]`.
    pub fn strh_lsl1(&mut self, rt: R, rn: R, rm: R) {
        self.emit(0x7820_7800 | (u32::from(rm) << 16) | (u32::from(rn) << 5) | u32::from(rt));
    }
    /// `ldr xt, [xn, xm, lsl #3]`.
    pub fn ldr64_lsl3(&mut self, rt: R, rn: R, rm: R) {
        self.emit(0xf860_7800 | (u32::from(rm) << 16) | (u32::from(rn) << 5) | u32::from(rt));
    }
    /// `ldrb wt, [xn, xm]`.
    pub fn ldrb_reg(&mut self, rt: R, rn: R, rm: R) {
        self.emit(0x3860_6800 | (u32::from(rm) << 16) | (u32::from(rn) << 5) | u32::from(rt));
    }
    /// `strb wt, [xn, xm]`.
    pub fn strb_reg(&mut self, rt: R, rn: R, rm: R) {
        self.emit(0x3820_6800 | (u32::from(rm) << 16) | (u32::from(rn) << 5) | u32::from(rt));
    }

    // ------------------------------------------------------------------
    // Load / store pair (64-bit)
    // ------------------------------------------------------------------

    fn ldst_pair(&mut self, base: u32, rt: R, rt2: R, rn: R, off: i32) {
        assert!(off % 8 == 0 && (-512..512).contains(&off), "A64 ldp/stp offset out of range");
        let imm7 = ((off / 8) as u32) & 0x7f;
        self.emit(
            base | (imm7 << 15) | (u32::from(rt2) << 10) | (u32::from(rn) << 5) | u32::from(rt),
        );
    }
    pub fn stp64_pre(&mut self, rt: R, rt2: R, rn: R, off: i32) {
        self.ldst_pair(0xa980_0000, rt, rt2, rn, off);
    }
    pub fn ldp64_post(&mut self, rt: R, rt2: R, rn: R, off: i32) {
        self.ldst_pair(0xa8c0_0000, rt, rt2, rn, off);
    }
    pub fn stp64(&mut self, rt: R, rt2: R, rn: R, off: i32) {
        self.ldst_pair(0xa900_0000, rt, rt2, rn, off);
    }
    pub fn ldp64(&mut self, rt: R, rt2: R, rn: R, off: i32) {
        self.ldst_pair(0xa940_0000, rt, rt2, rn, off);
    }
}

/// Encodes an unconditional `b` from buffer offset `from` to buffer offset `to`.
///
/// # Panics
/// If the displacement is out of the `±128 MiB` range.
#[must_use]
pub fn encode_b(from: usize, to: usize) -> u32 {
    let delta = (to as i64 - from as i64) / 4;
    assert!((-(1 << 25)..(1 << 25)).contains(&delta), "A64 imm26 out of range");
    0x1400_0000 | ((delta as u32) & 0x03ff_ffff)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(a: Asm) -> Vec<u32> {
        a.finish(0).as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect()
    }

    /// Every expected word was produced by the Android NDK `clang` assembler
    /// (`--target=aarch64-linux-android30`) and checked with NDK `llvm-objdump`.
    #[test]
    fn encodings_match_ndk_clang_assembler() {
        let mut a = Asm::with_capacity(128);
        a.add64_imm(X0, X1, 4);
        a.add32_imm(X3, X4, 0xfff);
        a.sub64_imm(X22, X22, 64);
        a.subs32_imm(X0, X1, 0xe000);
        a.cmp64_imm(X22, 8);
        a.cmn64_imm(X0, 1);
        a.and32_imm(X28, X28, 0xffff_ffc0);
        a.and32_imm(X0, X28, 0xe000);
        a.orr64_imm(X0, X1, 0xffff);
        a.eor32_imm(X0, X1, 1);
        a.tst32_imm(X28, 0x30);
        a.tst32_imm(X28, 0x4000);
        a.and64_imm(X0, X0, 0xffff_ffff_ffff_0000);
        a.mov32_imm(X0, 0x1234);
        a.movz64(X0, 0xbeef, 1);
        a.movk64(X0, 0xdead, 2);
        a.movn32(X0, 0, 0);
        a.mov64(X0, X1);
        a.mov32(X5, X6);
        a.mvn32(X0, X1);
        a.and64(X0, X1, X2);
        a.orr32_shift(X0, X1, X2, Shift::Lsl, 16);
        a.eor32_shift(X2, X0, X0, Shift::Lsl, 1);
        a.bic64(X0, X1, X2);
        a.add64(X0, X1, X2);
        a.add64_shift(X0, X1, X2, Shift::Lsl, 3);
        a.sub32(X0, X1, X2);
        a.subs64(X0, X1, X2);
        a.cmp64_sxtw(X0, X0);
        a.neg64(X0, X1);
        a.lslv64(X0, X1, X2);
        a.emit(0x1ac2_2420); // lsrv w0, w1, w2 (placeholder slot kept for ordering)
        a.asrv64(X0, X1, X2);
        a.lsl64_imm(X0, X1, 16);
        a.lsr64_imm(X0, X1, 32);
        a.asr64_imm(X0, X1, 24);
        a.lsl32_imm(X0, X1, 8);
        a.lsr32_imm(X0, X1, 31);
        a.asr32_imm(X0, X1, 4);
        a.sxth64(X0, X1);
        a.sxtw64(X0, X1);
        a.sxth32(X0, X1);
        a.uxth32(X0, X1);
        a.sext40(X0, X1);
        a.sbfx64(X0, X1, 16, 16);
        a.ubfx64(X0, X1, 16, 16);
        a.ubfx32(X0, X1, 15, 1);
        a.bfi32(X26, X0, 16, 16);
        a.bfi64(X24, X0, 0, 16);
        a.bfi64(X24, X0, 32, 32);
        a.sbfiz64(X24, X0, 16, 16);
        a.mul64(X0, X1, X2);
        a.madd64(X0, X1, X2, X3);
        a.msub64(X0, X1, X2, X3);
        a.smaddl(X0, X1, X2, ZR);
        a.csel64(X0, X1, X2, Cond::Eq);
        a.csel32(X0, X1, X2, Cond::Lt);
        a.cset32(X0, Cond::Eq);
        a.cset32(X0, Cond::Lt);
        a.csinc32(X0, X0, X0, Cond::Ge);
        a.csinc32(X0, X0, X0, Cond::Ge);
        a.ldr64(X0, X19, 96);
        a.str64(X22, X19, 64);
        a.ldr32(X0, X19, 32);
        a.str32(X1, X19, 36);
        a.ldrh(X0, X19, 74);
        a.strh(X0, X19, 76);
        a.ldrb(X0, X19, 83);
        a.strb(X0, X19, 81);
        a.ldrsh64(X0, X19, 8);
        a.ldrh_uxtw1(X0, X20, X8);
        a.strh_uxtw1(X9, X20, X8);
        a.ldr64_lsl3(X16, X16, X0);
        a.ldrb_reg(X0, X19, X1);
        a.strb_reg(X2, X19, X1);
        a.ldrh_lsl1(X2, X0, X3);
        a.strh_lsl1(X2, X0, X3);
        a.stp64_pre(X29, X30, SP, -96);
        a.stp64(X19, X20, SP, 16);
        a.ldp64(X19, X20, SP, 16);
        a.ldp64_post(X29, X30, SP, 96);
        a.br(X16);
        a.blr(X16);
        a.ret();
        a.nop();
        let expected: [u32; 85] = [
            0x9100_1020,
            0x113f_fc83,
            0xd101_02d6,
            0x7140_3820,
            0xf100_22df,
            0xb100_041f,
            0x121a_679c,
            0x1213_0b80,
            0xb240_3c20,
            0x5200_0020,
            0x721c_079f,
            0x7212_039f,
            0x9270_bc00,
            0x5282_4680,
            0xd2b7_dde0,
            0xf2db_d5a0,
            0x1280_0000,
            0xaa01_03e0,
            0x2a06_03e5,
            0x2a21_03e0,
            0x8a02_0020,
            0x2a02_4020,
            0x4a00_0402,
            0x8a22_0020,
            0x8b02_0020,
            0x8b02_0c20,
            0x4b02_0020,
            0xeb02_0020,
            0xeb20_c01f,
            0xcb01_03e0,
            0x9ac2_2020,
            0x1ac2_2420,
            0x9ac2_2820,
            0xd370_bc20,
            0xd360_fc20,
            0x9358_fc20,
            0x5318_5c20,
            0x531f_7c20,
            0x1304_7c20,
            0x9340_3c20,
            0x9340_7c20,
            0x1300_3c20,
            0x5300_3c20,
            0x9340_9c20,
            0x9350_7c20,
            0xd350_7c20,
            0x530f_3c20,
            0x3310_3c1a,
            0xb340_3c18,
            0xb360_7c18,
            0x9370_3c18,
            0x9b02_7c20,
            0x9b02_0c20,
            0x9b02_8c20,
            0x9b22_7c20,
            0x9a82_0020,
            0x1a82_b020,
            0x1a9f_17e0,
            0x1a9f_a7e0,
            0x1a80_a400,
            0x1a80_a400,
            0xf940_3260,
            0xf900_2276,
            0xb940_2260,
            0xb900_2661,
            0x7940_9660,
            0x7900_9a60,
            0x3941_4e60,
            0x3901_4660,
            0x7980_1260,
            0x7868_5a80,
            0x7828_5a89,
            0xf860_7a10,
            0x3861_6a60,
            0x3821_6a62,
            0x7863_7802,
            0x7823_7802,
            0xa9ba_7bfd,
            0xa901_53f3,
            0xa941_53f3,
            0xa8c6_7bfd,
            0xd61f_0200,
            0xd63f_0200,
            0xd65f_03c0,
            0xd503_201f,
        ];
        let got = words(a);
        assert_eq!(got.len(), expected.len());
        for (i, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
            assert_eq!(g, e, "encoding #{i}: got {g:#010x}, expected {e:#010x}");
        }
    }

    #[test]
    fn branch_fixups_match_ndk_clang_assembler() {
        // Same relative displacements as the clang reference listing.
        let base = 0x4000usize;
        let mut a = Asm::with_capacity(16);
        let back = a.new_label();
        a.bind(back);
        a.nop(); // +0x00
        let l_tbz = a.new_label();
        a.tbz(X28, 14, l_tbz); // +0x04: tbz w28, #14, .+8
        a.nop();
        a.bind(l_tbz);
        let l_tbnz = a.new_label();
        a.tbnz(X0, 1, l_tbnz); // +0x0c: tbnz w0, #1, .+12
        a.nop();
        a.nop();
        a.bind(l_tbnz);
        let l_cbz = a.new_label();
        a.cbz32(X0, l_cbz); // +0x18: cbz w0, .+16
        a.nop();
        a.nop();
        a.nop();
        a.bind(l_cbz);
        a.cbnz64(X1, back); // +0x28: cbnz x1, back
        let fwd = a.new_label();
        a.bcond(Cond::Ne, fwd); // +0x2c: b.ne .+20
        for _ in 0..4 {
            a.nop();
        }
        a.bind(fwd);
        a.bcond(Cond::Lt, back); // +0x40
        a.b_abs(base + 0x44 + 0x1000); // +0x44: b .+4096
        a.bl_abs(base + 0x48 - 0x1000); // +0x48: bl .-4096
        let w: Vec<u32> =
            a.finish(base).as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
        assert_eq!(w[1], 0x3670_005c);
        assert_eq!(w[3], 0x3708_0060);
        assert_eq!(w[6], 0x3400_0080);
        assert_eq!(w[10], 0xb5ff_fec1); // -0x28
        assert_eq!(w[11], 0x5400_00a1);
        assert_eq!(w[16], 0x5400_0000 | ((((-16i32) as u32) & 0x7ffff) << 5) | 11);
        assert_eq!(w[17], 0x1400_0400);
        assert_eq!(w[18], 0x97ff_fc00);
        assert_eq!(encode_b(0x1c, 0x101c), 0x1400_0400);
        assert_eq!(encode_b(0x101c, 0x1c), 0x17ff_fc00);
    }

    #[test]
    fn logical_imm_roundtrip_and_rejects() {
        assert!(encode_logical_imm(0, 32).is_none());
        assert!(encode_logical_imm(0xffff_ffff, 32).is_none());
        assert!(encode_logical_imm(0x1234, 32).is_none());
        assert!(encode_logical_imm(0x5555_5555_5555_5555, 64).is_some());
        assert!(encode_logical_imm(0x00ff_0000, 32).is_some());
        assert!(encode_logical_imm(!0xffffu64, 64).is_some());
    }
}
