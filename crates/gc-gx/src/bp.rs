//! Flipper Blitting Processor (BP) registers, 1 MiB Texture Memory (`TMEM`),
//! TEV/indirect/texture/fog/alpha/Z/blend configuration, and `BPMEM_BP_MASK`.

use forge_state::{StateIo, Stateful, state_struct};

/// Flipper Texture Memory (`TMEM`) size in bytes: 1 MiB.
pub const TMEM_SIZE: usize = 1024 * 1024;

/// Size of one TMEM cache line in bytes (`32`).
pub const TMEM_LINE_SIZE: usize = 32;

/// GameCube BP physical address mask (`0x01FF_FFFF` for 24 MiB MEM1 + mirrors).
pub const BP_GC_ADDR_MASK: u32 = 0x01FF_FFFF;

/// BP register address constants (`0x00..=0xFE`).
pub mod reg {
    /// Generation mode (texgens, color chans, TEV stages, cull mode, ind stages, zfreeze).
    pub const GENMODE: u8 = 0x00;
    /// Indirect texture matrix 0 column A (`0x06..=0x0E` for 3 matrices).
    pub const IND_MTXA: u8 = 0x06;
    /// Indirect texture mask (`0x0F`).
    pub const IND_IMASK: u8 = 0x0F;
    /// Indirect texture stage commands (`0x10..=0x1F`).
    pub const IND_CMD: u8 = 0x10;
    /// Scissor rectangle top-left (`0x20`).
    pub const SCISSOR_TL: u8 = 0x20;
    /// Scissor rectangle bottom-right (`0x21`).
    pub const SCISSOR_BR: u8 = 0x21;
    /// Line and point width/offset (`0x22`).
    pub const LINE_PT_WIDTH: u8 = 0x22;
    /// Indirect texture coordinate scale 0 (`0x25`).
    pub const RAS1_SS0: u8 = 0x25;
    /// Indirect texture coordinate scale 1 (`0x26`).
    pub const RAS1_SS1: u8 = 0x26;
    /// Indirect texture reference order (`0x27`).
    pub const IREF: u8 = 0x27;
    /// TEV stage texture/color orders (`0x28..=0x2F`).
    pub const TREF: u8 = 0x28;
    /// Setup unit texcoord S/T scale (`0x30..=0x3F`).
    pub const SU_SSIZE: u8 = 0x30;
    /// Depth test & write configuration (`0x40`).
    pub const ZMODE: u8 = 0x40;
    /// Blend, logic op, dither, and color/alpha write mask (`0x41`).
    pub const BLENDMODE: u8 = 0x41;
    /// Constant destination alpha (`0x42`).
    pub const CONSTANT_ALPHA: u8 = 0x42;
    /// PE pixel format, depth format, and early-Z enable (`0x43`).
    pub const ZCONTROL: u8 = 0x43;
    /// Interlaced field write mask (`0x44`).
    pub const FIELDMASK: u8 = 0x44;
    /// Draw done trigger (`0x45`, fires `PE_FINISH` when low byte is `0x02`).
    pub const SET_DRAW_DONE: u8 = 0x45;
    /// PE token register write (no IRQ, `0x47`).
    pub const PE_TOKEN_ID: u8 = 0x47;
    /// PE token register write with IRQ (`0x48`).
    pub const PE_TOKEN_INT_ID: u8 = 0x48;
    /// EFB copy source top-left `(x, y)` (`0x49`).
    pub const EFB_TL: u8 = 0x49;
    /// EFB copy source `(width - 1, height - 1)` (`0x4A`).
    pub const EFB_WH: u8 = 0x4A;
    /// EFB copy destination address `>> 5` (`0x4B`).
    pub const EFB_ADDR: u8 = 0x4B;
    /// EFB copy destination stride `>> 5` (`0x4D`).
    pub const EFB_STRIDE: u8 = 0x4D;
    /// Display copy Y-scale factor (`0x4E`).
    pub const COPY_Y_SCALE: u8 = 0x4E;
    /// Clear color alpha/red (`0x4F`).
    pub const CLEAR_AR: u8 = 0x4F;
    /// Clear color green/blue (`0x50`).
    pub const CLEAR_GB: u8 = 0x50;
    /// Clear 24-bit Z value (`0x51`).
    pub const CLEAR_Z: u8 = 0x51;
    /// Trigger EFB copy to XFB or Texture (+ optional clear) (`0x52`).
    pub const TRIGGER_EFB_COPY: u8 = 0x52;
    /// Vertical copy filter coefficients 0..3 (`0x53`).
    pub const COPY_FILTER_0: u8 = 0x53;
    /// Vertical copy filter coefficients 4..6 (`0x54`).
    pub const COPY_FILTER_1: u8 = 0x54;
    /// Clear bounding box left/right (`0x55`).
    pub const CLEAR_BBOX_1: u8 = 0x55;
    /// Clear bounding box top/bottom (`0x56`).
    pub const CLEAR_BBOX_2: u8 = 0x56;
    /// Clear pixel engine perf counters (`0x57`).
    pub const CLEAR_PIXEL_PERF: u8 = 0x57;
    /// Scissor offset (`0x59`).
    pub const SCISSOR_OFFSET: u8 = 0x59;
    /// TMEM preload MEM1 address `>> 5` (`0x60`).
    pub const PRELOAD_ADDR: u8 = 0x60;
    /// TMEM preload even bank line index (`0x61`).
    pub const PRELOAD_TMEM_EVEN: u8 = 0x61;
    /// TMEM preload odd bank line index (`0x62`).
    pub const PRELOAD_TMEM_ODD: u8 = 0x62;
    /// TMEM preload trigger and line count/type (`0x63`).
    pub const PRELOAD_MODE: u8 = 0x63;
    /// TLUT source MEM1 address `>> 5` (`0x64`).
    pub const LOAD_TLUT_0: u8 = 0x64;
    /// TLUT destination TMEM offset and count trigger (`0x65`).
    pub const LOAD_TLUT_1: u8 = 0x65;
    /// Texture cache invalidate (`0x66`).
    pub const TEX_INVALIDATE: u8 = 0x66;
    /// Field mode (`0x68`).
    pub const FIELDMODE: u8 = 0x68;
    /// TEV color combiner environment registers (`0xC0 + 2*i`).
    pub const TEV_COLOR_ENV: u8 = 0xC0;
    /// TEV alpha combiner environment registers (`0xC1 + 2*i`).
    pub const TEV_ALPHA_ENV: u8 = 0xC1;
    /// TEV color/konst register RA (`0xE0 + 2*i`).
    pub const TEV_COLOR_RA: u8 = 0xE0;
    /// TEV color/konst register BG (`0xE1 + 2*i`).
    pub const TEV_COLOR_BG: u8 = 0xE1;
    /// Fog range table base (`0xE8..=0xED`).
    pub const FOG_RANGE: u8 = 0xE8;
    /// Fog A float parameter (`0xEE`).
    pub const FOG_PARAM_0: u8 = 0xEE;
    /// Fog B magnitude (`0xEF`).
    pub const FOG_B_MAG: u8 = 0xEF;
    /// Fog B shift/exponent (`0xF0`).
    pub const FOG_B_EXP: u8 = 0xF0;
    /// Fog C float + projection + type (`0xF1`).
    pub const FOG_PARAM_3: u8 = 0xF1;
    /// Fog RGB color (`0xF2`).
    pub const FOG_COLOR: u8 = 0xF2;
    /// Alpha test reference values, comparisons, and logic (`0xF3`).
    pub const ALPHA_COMPARE: u8 = 0xF3;
    /// Z-texture bias (`0xF4`).
    pub const ZTEX_1: u8 = 0xF4;
    /// Z-texture format and op (`0xF5`).
    pub const ZTEX_2: u8 = 0xF5;
    /// TEV konst selectors and RGBA swap tables (`0xF6..=0xFD`).
    pub const TEV_KSEL: u8 = 0xF6;
    /// Write mask applied to the next BP register write (`0xFE`).
    pub const BP_MASK: u8 = 0xFE;
}

/// Face culling mode (`GENMODE[15:14]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum CullMode {
    /// Draw both front and back faces.
    None = 0,
    /// Cull back-facing primitives (note: Flipper bit `1` culls front in Dolphin's naming;
    /// Flipper `GX_CULL_FRONT` = 1, `GX_CULL_BACK` = 2; we follow Dolphin's exact bit mapping).
    Front = 1,
    /// Cull front-facing / back-facing according to winding.
    Back = 2,
    /// Cull all primitives.
    All = 3,
}

impl CullMode {
    /// Decodes a 2-bit `GENMODE.cull_mode` field.
    #[must_use]
    pub const fn from_bits(bits: u32) -> Self {
        match bits & 3 {
            0 => Self::None,
            1 => Self::Front,
            2 => Self::Back,
            _ => Self::All,
        }
    }
}

/// Depth / alpha comparison function (`0..=7`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum CompareMode {
    /// Always fail (`0`).
    Never = 0,
    /// Pass if `a < b` (`1`).
    Less = 1,
    /// Pass if `a == b` (`2`).
    Equal = 2,
    /// Pass if `a <= b` (`3`).
    LEqual = 3,
    /// Pass if `a > b` (`4`).
    Greater = 4,
    /// Pass if `a != b` (`5`).
    NEqual = 5,
    /// Pass if `a >= b` (`6`).
    GEqual = 6,
    /// Always pass (`7`).
    Always = 7,
}

impl CompareMode {
    /// Decodes a 3-bit compare mode field.
    #[must_use]
    pub const fn from_bits(bits: u32) -> Self {
        match bits & 7 {
            0 => Self::Never,
            1 => Self::Less,
            2 => Self::Equal,
            3 => Self::LEqual,
            4 => Self::Greater,
            5 => Self::NEqual,
            6 => Self::GEqual,
            _ => Self::Always,
        }
    }

    /// Evaluates `a <op> b`.
    #[inline]
    #[must_use]
    pub const fn eval_u32(self, a: u32, b: u32) -> bool {
        match self {
            Self::Never => false,
            Self::Less => a < b,
            Self::Equal => a == b,
            Self::LEqual => a <= b,
            Self::Greater => a > b,
            Self::NEqual => a != b,
            Self::GEqual => a >= b,
            Self::Always => true,
        }
    }
}

/// EFB pixel format (`ZCONTROL[2:0]`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum PixelFormat {
    /// 24-bit RGB8 color + 24-bit depth (`0`).
    #[default]
    Rgb8Z24 = 0,
    /// 24-bit RGBA6 color + 24-bit depth (`1`).
    Rgba6Z24 = 1,
    /// 16-bit RGB565 color + 16-bit compressed depth (`2`).
    Rgb565Z16 = 2,
    /// Depth-only / Z24 copy selection (`3`).
    Z24 = 3,
    /// Y8 (`4`).
    Y8 = 4,
    /// U8 (`5`).
    U8 = 5,
    /// V8 (`6`).
    V8 = 6,
    /// YUV420 (`7`).
    Yuv420 = 7,
}

impl PixelFormat {
    /// Decodes a 3-bit `ZCONTROL.pixel_format` field.
    #[must_use]
    pub const fn from_bits(bits: u32) -> Self {
        match bits & 7 {
            0 => Self::Rgb8Z24,
            1 => Self::Rgba6Z24,
            2 => Self::Rgb565Z16,
            3 => Self::Z24,
            4 => Self::Y8,
            5 => Self::U8,
            6 => Self::V8,
            _ => Self::Yuv420,
        }
    }
}

/// Setup unit texture coordinate scaling pair (`SU_SSIZE` / `SU_TSIZE`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TexCoordInfo {
    /// S-coordinate scale/offset register.
    pub s: u32,
    /// T-coordinate scale/offset register.
    pub t: u32,
}

state_struct!(TexCoordInfo { s, t });

/// Configuration registers for one of Flipper's 8 hardware texture units.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TexUnit {
    /// `TX_SETMODE0`: wrap S/T, mag/min/mip filter, diag LOD, LOD bias, aniso, LOD clamp.
    pub mode0: u32,
    /// `TX_SETMODE1`: min LOD (4.4), max LOD (4.4).
    pub mode1: u32,
    /// `TX_SETIMAGE0`: `(width - 1)`, `(height - 1)`, texture format.
    pub image0: u32,
    /// `TX_SETIMAGE1`: even TMEM line, cache width/height, manually managed flag.
    pub image1: u32,
    /// `TX_SETIMAGE2`: odd TMEM line, cache width/height.
    pub image2: u32,
    /// `TX_SETIMAGE3`: MEM1 source address `>> 5`.
    pub image3: u32,
    /// `TX_SETTLUT`: TMEM TLUT offset `>> 9` and TLUT format.
    pub tlut: u32,
}

state_struct!(TexUnit { mode0, mode1, image0, image1, image2, image3, tlut });

impl TexUnit {
    /// Texture width in texels (`1..=1024`).
    #[must_use]
    pub const fn width(&self) -> u32 {
        (self.image0 & 0x3FF) + 1
    }

    /// Texture height in texels (`1..=1024`).
    #[must_use]
    pub const fn height(&self) -> u32 {
        ((self.image0 >> 10) & 0x3FF) + 1
    }

    /// Raw 4-bit texture format code.
    #[must_use]
    pub const fn format_raw(&self) -> u8 {
        ((self.image0 >> 20) & 0x0F) as u8
    }

    /// True if texture data is preloaded in TMEM (`image1` bit 21).
    #[must_use]
    pub const fn cache_manually_managed(&self) -> bool {
        ((self.image1 >> 21) & 1) != 0
    }

    /// Byte offset in TMEM for even LODs / AR bank.
    #[must_use]
    pub const fn tmem_even_addr(&self) -> usize {
        ((self.image1 & 0x7FFF) as usize) * TMEM_LINE_SIZE
    }

    /// Byte offset in TMEM for odd LODs / GB bank.
    #[must_use]
    pub const fn tmem_odd_addr(&self) -> usize {
        ((self.image2 & 0x7FFF) as usize) * TMEM_LINE_SIZE
    }

    /// Physical MEM1 byte address of the texture image.
    #[must_use]
    pub const fn image_base_addr(&self) -> u32 {
        (self.image3 << 5) & BP_GC_ADDR_MASK
    }

    /// Byte offset in TMEM for this unit's TLUT (`tmem_offset << 9`).
    #[must_use]
    pub const fn tlut_tmem_addr(&self) -> usize {
        ((self.tlut & 0x3FF) as usize) << 9
    }

    /// Raw 2-bit TLUT format (`0 = IA8`, `1 = RGB565`, `2 = RGB5A3`).
    #[must_use]
    pub const fn tlut_format_raw(&self) -> u8 {
        ((self.tlut >> 10) & 3) as u8
    }
}

/// One 2x3 indirect texture matrix (`IND_MTXA/B/C`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IndMtx {
    /// Column 0 (`ma`, `mb`, `s0`).
    pub col0: u32,
    /// Column 1 (`mc`, `md`, `s1`).
    pub col1: u32,
    /// Column 2 (`me`, `mf`, `s2`).
    pub col2: u32,
}

state_struct!(IndMtx { col0, col1, col2 });

impl IndMtx {
    /// Signed 11-bit matrix element `ma`.
    #[must_use]
    pub const fn ma(&self) -> i32 {
        sign_extend_11(self.col0)
    }

    /// Signed 11-bit matrix element `mb`.
    #[must_use]
    pub const fn mb(&self) -> i32 {
        sign_extend_11(self.col0 >> 11)
    }

    /// Signed 11-bit matrix element `mc`.
    #[must_use]
    pub const fn mc(&self) -> i32 {
        sign_extend_11(self.col1)
    }

    /// Signed 11-bit matrix element `md`.
    #[must_use]
    pub const fn md(&self) -> i32 {
        sign_extend_11(self.col1 >> 11)
    }

    /// Signed 11-bit matrix element `me`.
    #[must_use]
    pub const fn me(&self) -> i32 {
        sign_extend_11(self.col2)
    }

    /// Signed 11-bit matrix element `mf`.
    #[must_use]
    pub const fn mf(&self) -> i32 {
        sign_extend_11(self.col2 >> 11)
    }

    /// Combined 5-bit indirect matrix scale exponent `s` (`0..=31`).
    #[must_use]
    pub const fn scale(&self) -> i32 {
        let s0 = (self.col0 >> 22) & 3;
        let s1 = (self.col1 >> 22) & 3;
        let s2 = (self.col2 >> 22) & 1;
        (s0 | (s1 << 2) | (s2 << 4)) as i32
    }
}

/// Complete Blitting Processor (BP) register bank and 1 MiB Texture Memory (`TMEM`).
#[derive(Clone, Debug)]
pub struct BpState {
    /// Raw 256 BP register backing store (`24-bit` hardware values).
    pub regs: [u32; 256],
    /// Active 24-bit mask applied to the next BP register write (`0xFE`, resets to `0xFFFFFF`).
    pub bp_mask: u32,
    /// Decoded texture coordinate scale registers `0..8`.
    pub tex_coords: [TexCoordInfo; 8],
    /// Decoded texture unit configurations `0..8`.
    pub tex_units: [TexUnit; 8],
    /// Four signed 11-bit TEV color registers `[R, G, B, A]` (`Prev/C0/C1/C2` initial values).
    pub tev_colors: [[i16; 4]; 4],
    /// Four 8-bit TEV konst color registers `[R, G, B, A]` (`K0..K3`).
    pub tev_konst: [[i16; 4]; 4],
    /// 1 MiB Texture Memory (`TMEM`) storing preloaded textures and TLUTs.
    pub tmem: Box<[u8; TMEM_SIZE]>,
    /// Monotonic generation counter incremented on every BP register mutation (not serialized).
    pub generation: u64,
    /// Monotonic generation counter for `SU_SSIZE`/`SU_TSIZE` and `LINE_PT_WIDTH` (not serialized).
    pub tex_coord_gen: u64,
    /// Monotonic generation counter bumped only when non-texture-unit BP registers change
    /// (excluding `0x80..=0xBF` texture units and `0x60..=0x66` TMEM/TLUT commands, not serialized).
    pub non_tex_gen: u64,
}

impl PartialEq for BpState {
    fn eq(&self, other: &Self) -> bool {
        self.regs == other.regs
            && self.bp_mask == other.bp_mask
            && self.tex_coords == other.tex_coords
            && self.tex_units == other.tex_units
            && self.tev_colors == other.tev_colors
            && self.tev_konst == other.tev_konst
            && self.tmem == other.tmem
    }
}

impl Eq for BpState {}

impl Default for BpState {
    fn default() -> Self {
        let mut regs = [0u32; 256];
        // Default 640x528 scissor (with +342 hardware bias) and copy filter identity (0,0,21,22,21,0,0)
        regs[reg::SCISSOR_TL as usize] = (342 << 12) | 342;
        regs[reg::SCISSOR_BR as usize] = ((342 + 639) << 12) | (342 + 527);
        regs[reg::SCISSOR_OFFSET as usize] = ((342 / 2) << 10) | (342 / 2);
        regs[reg::BLENDMODE as usize] = (1 << 3) | (1 << 4); // color_update | alpha_update
        regs[reg::COPY_Y_SCALE as usize] = 256;
        regs[reg::COPY_FILTER_0 as usize] = (21 << 12) | (22 << 18);
        regs[reg::COPY_FILTER_1 as usize] = 21;
        regs[reg::ALPHA_COMPARE as usize] = (7 << 16) | (7 << 19); // Always && Always
        regs[reg::BP_MASK as usize] = 0x00FF_FFFF;

        // Default identity swap tables in TEV_KSEL (R=0, G=1, B=2, A=3)
        for t in 0..4 {
            regs[(reg::TEV_KSEL as usize) + t * 2] = 1 << 2;
            regs[(reg::TEV_KSEL as usize) + t * 2 + 1] = 2 | (3 << 2);
        }

        Self {
            regs,
            bp_mask: 0x00FF_FFFF,
            tex_coords: [TexCoordInfo::default(); 8],
            tex_units: [TexUnit::default(); 8],
            tev_colors: [[0; 4]; 4],
            tev_konst: [[0; 4]; 4],
            tmem: Box::new([0u8; TMEM_SIZE]),
            generation: 1,
            tex_coord_gen: 1,
            non_tex_gen: 1,
        }
    }
}

impl Stateful for BpState {
    fn state(&mut self, io: &mut StateIo) {
        self.regs.state(io);
        self.bp_mask.state(io);
        self.tex_coords.state(io);
        self.tex_units.state(io);
        self.tev_colors.state(io);
        self.tev_konst.state(io);
        io.bytes(&mut self.tmem[..]);
        if io.loading() {
            self.generation = self.generation.wrapping_add(1);
            self.tex_coord_gen = self.tex_coord_gen.wrapping_add(1);
            self.non_tex_gen = self.non_tex_gen.wrapping_add(1);
        }
    }
}

/// Side effect triggered by writing a BP command register.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BpSideEffect {
    /// Register write updated state with no immediate action.
    None,
    /// `BPMEM_SETDRAWDONE` (`0x45`, low byte `0x02`) requested `PE_FINISH`.
    DrawDone,
    /// `BPMEM_PE_TOKEN_ID` (`0x47`) or `BPMEM_PE_TOKEN_INT_ID` (`0x48`) set a token.
    Token {
        /// 16-bit token value.
        token: u16,
        /// Whether `PE_TOKEN` IRQ should be raised.
        raise_irq: bool,
    },
    /// `BPMEM_TRIGGER_EFB_COPY` (`0x52`) triggered an EFB copy/clear.
    TriggerEfbCopy,
    /// `BPMEM_CLEARBBOX1/2` (`0x55`/`0x56`) updated bounding box registers.
    ClearBBox {
        /// `false` for left/right (`0x55`), `true` for top/bottom (`0x56`).
        vertical: bool,
        /// First 10-bit coordinate (`left` or `top`).
        first: u16,
        /// Second 10-bit coordinate (`right` or `bottom`).
        second: u16,
    },
    /// `BPMEM_CLEAR_PIXEL_PERF` (`0x57`) requested resetting PE perf counters.
    ClearPixelPerf,
    /// `BPMEM_PRELOAD_MODE` (`0x63`) requested preloading texture lines into TMEM.
    PreloadTmem,
    /// `BPMEM_LOADTLUT1` (`0x65`) requested loading a TLUT from MEM1 into TMEM.
    LoadTlut,
    /// `BPMEM_TEXINVALIDATE` (`0x66`) invalidated TMEM entries.
    InvalidateTex,
}

impl BpState {
    /// Resets all BP registers and clears TMEM.
    pub fn reset(&mut self) {
        let mut fresh = Self::default();
        std::mem::swap(&mut self.tmem, &mut fresh.tmem);
        self.tmem.fill(0);
        self.regs = fresh.regs;
        self.bp_mask = fresh.bp_mask;
        self.tex_coords = fresh.tex_coords;
        self.tex_units = fresh.tex_units;
        self.tev_colors = fresh.tev_colors;
        self.tev_konst = fresh.tev_konst;
        self.generation = self.generation.wrapping_add(1);
        self.tex_coord_gen = self.tex_coord_gen.wrapping_add(1);
        self.non_tex_gen = self.non_tex_gen.wrapping_add(1);
    }

    /// Applies a `GX_LOAD_BP_REG` (`0x61 <reg> <val24>`) write, honoring `BPMEM_BP_MASK`.
    pub fn write_reg(&mut self, addr: u8, raw_value: u32) -> BpSideEffect {
        let idx = usize::from(addr);
        let value = raw_value & 0x00FF_FFFF;
        let old = self.regs[idx];
        let new_val = if addr == reg::BP_MASK {
            self.bp_mask = value;
            self.regs[idx] = value;
            return BpSideEffect::None;
        } else {
            let masked = (old & !self.bp_mask) | (value & self.bp_mask);
            self.bp_mask = 0x00FF_FFFF;
            self.regs[idx] = masked;
            masked
        };

        // Mirror decoded structures and bump generation only when the register value changed.
        if new_val != old {
            self.generation = self.generation.wrapping_add(1);
            if !(0x80..=0xBF).contains(&addr) && !(0x60..=0x66).contains(&addr) {
                self.non_tex_gen = self.non_tex_gen.wrapping_add(1);
            }
            if (0x30..=0x3F).contains(&addr) {
                self.tex_coord_gen = self.tex_coord_gen.wrapping_add(1);
                let tc = ((addr - 0x30) >> 1) as usize;
                if (addr & 1) == 0 {
                    self.tex_coords[tc].s = new_val;
                } else {
                    self.tex_coords[tc].t = new_val;
                }
            } else if addr == reg::LINE_PT_WIDTH {
                self.tex_coord_gen = self.tex_coord_gen.wrapping_add(1);
            } else if (0x80..=0xBF).contains(&addr) {
                let full = addr & 0x3F;
                let unit = ((full & 3) | ((full >> 3) & 4)) as usize;
                let reg_kind = (full >> 2) & 7;
                let u = &mut self.tex_units[unit];
                match reg_kind {
                    0 => u.mode0 = new_val,
                    1 => u.mode1 = new_val,
                    2 => u.image0 = new_val,
                    3 => u.image1 = new_val,
                    4 => u.image2 = new_val,
                    5 => u.image3 = new_val,
                    6 => u.tlut = new_val,
                    _ => {}
                }
            } else if (0xE0..=0xE7).contains(&addr) {
                let num = ((addr - 0xE0) >> 1) as usize;
                let is_konst = ((new_val >> 23) & 1) != 0;
                if (addr & 1) == 0 {
                    // RA: red[10:0], alpha[22:12]
                    let r = sign_extend_11(new_val) as i16;
                    let a = sign_extend_11(new_val >> 12) as i16;
                    if is_konst {
                        self.tev_konst[num][0] = r & 0xFF;
                        self.tev_konst[num][3] = a & 0xFF;
                    } else {
                        self.tev_colors[num][0] = r;
                        self.tev_colors[num][3] = a;
                    }
                } else {
                    // BG: blue[10:0], green[22:12]
                    let b = sign_extend_11(new_val) as i16;
                    let g = sign_extend_11(new_val >> 12) as i16;
                    if is_konst {
                        self.tev_konst[num][2] = b & 0xFF;
                        self.tev_konst[num][1] = g & 0xFF;
                    } else {
                        self.tev_colors[num][2] = b;
                        self.tev_colors[num][1] = g;
                    }
                }
            }
        }

        match addr {
            reg::SET_DRAW_DONE => {
                if (new_val & 0xFF) == 0x02 {
                    BpSideEffect::DrawDone
                } else {
                    BpSideEffect::None
                }
            }
            reg::PE_TOKEN_ID => {
                BpSideEffect::Token { token: (new_val & 0xFFFF) as u16, raise_irq: false }
            }
            reg::PE_TOKEN_INT_ID => {
                BpSideEffect::Token { token: (new_val & 0xFFFF) as u16, raise_irq: true }
            }
            reg::TRIGGER_EFB_COPY => BpSideEffect::TriggerEfbCopy,
            reg::CLEAR_BBOX_1 => BpSideEffect::ClearBBox {
                vertical: false,
                first: (new_val & 0x3FF) as u16,
                second: ((new_val >> 10) & 0x3FF) as u16,
            },
            reg::CLEAR_BBOX_2 => BpSideEffect::ClearBBox {
                vertical: true,
                first: (new_val & 0x3FF) as u16,
                second: ((new_val >> 10) & 0x3FF) as u16,
            },
            reg::CLEAR_PIXEL_PERF => BpSideEffect::ClearPixelPerf,
            reg::PRELOAD_MODE => BpSideEffect::PreloadTmem,
            reg::LOAD_TLUT_1 => BpSideEffect::LoadTlut,
            reg::TEX_INVALIDATE => BpSideEffect::InvalidateTex,
            _ => BpSideEffect::None,
        }
    }

    /// Executes `BPMEM_LOADTLUT1`, copying TLUT entries from `mem1` into `self.tmem`.
    pub fn load_tlut_from_mem1(&mut self, mem1: &[u8]) {
        let src_addr = ((self.regs[reg::LOAD_TLUT_0 as usize] << 5) & BP_GC_ADDR_MASK) as usize;
        let dest = self.regs[reg::LOAD_TLUT_1 as usize];
        let tmem_addr = ((dest & 0x3FF) as usize) << 9;
        let byte_count = (((dest >> 10) & 0x7FF) as usize) * TMEM_LINE_SIZE;
        if byte_count == 0 || tmem_addr >= TMEM_SIZE {
            return;
        }
        let max_len = byte_count.min(TMEM_SIZE - tmem_addr);
        copy_from_mem1(&mut self.tmem[tmem_addr..tmem_addr + max_len], mem1, src_addr);
    }

    /// Executes `BPMEM_PRELOAD_MODE`, preloading texture tiles from `mem1` into `self.tmem`.
    pub fn preload_tmem_from_mem1(&mut self, mem1: &[u8]) {
        let mode = self.regs[reg::PRELOAD_MODE as usize];
        let count = (mode & 0x7FFF) as usize;
        let preload_type = (mode >> 15) & 3;
        if count == 0 {
            return;
        }
        let src_addr = ((self.regs[reg::PRELOAD_ADDR as usize] << 5) & BP_GC_ADDR_MASK) as usize;
        let mut even =
            ((self.regs[reg::PRELOAD_TMEM_EVEN as usize] & 0x7FFF) as usize) * TMEM_LINE_SIZE;
        if preload_type != 3 {
            let bytes = (count * TMEM_LINE_SIZE).min(TMEM_SIZE.saturating_sub(even));
            copy_from_mem1(&mut self.tmem[even..even + bytes], mem1, src_addr);
        } else {
            let mut odd =
                ((self.regs[reg::PRELOAD_TMEM_ODD as usize] & 0x7FFF) as usize) * TMEM_LINE_SIZE;
            let mut src_off = src_addr;
            for _ in 0..count {
                if even + TMEM_LINE_SIZE > TMEM_SIZE || odd + TMEM_LINE_SIZE > TMEM_SIZE {
                    break;
                }
                copy_from_mem1(&mut self.tmem[even..even + TMEM_LINE_SIZE], mem1, src_off);
                copy_from_mem1(
                    &mut self.tmem[odd..odd + TMEM_LINE_SIZE],
                    mem1,
                    src_off + TMEM_LINE_SIZE,
                );
                even += TMEM_LINE_SIZE;
                odd += TMEM_LINE_SIZE;
                src_off += TMEM_LINE_SIZE * 2;
            }
        }
    }

    /// Number of active texgens (`GENMODE[3:0]`).
    #[must_use]
    pub const fn num_tex_gens(&self) -> usize {
        (self.regs[reg::GENMODE as usize] & 0x0F) as usize
    }

    /// Number of active rasterized color channels (`GENMODE[6:4]`).
    #[must_use]
    pub const fn num_col_chans(&self) -> usize {
        ((self.regs[reg::GENMODE as usize] >> 4) & 7) as usize
    }

    /// Number of active TEV stages (`1..=16`, stored as `n - 1` in `GENMODE[13:10]`).
    #[must_use]
    pub const fn num_tev_stages(&self) -> usize {
        (((self.regs[reg::GENMODE as usize] >> 10) & 0x0F) + 1) as usize
    }

    /// Active face culling mode (`GENMODE[15:14]`).
    #[must_use]
    pub const fn cull_mode(&self) -> CullMode {
        CullMode::from_bits(self.regs[reg::GENMODE as usize] >> 14)
    }

    /// Number of active indirect texture stages (`GENMODE[18:16]`, `0..=4`).
    #[must_use]
    pub const fn num_ind_stages(&self) -> usize {
        let n = ((self.regs[reg::GENMODE as usize] >> 16) & 7) as usize;
        if n > 4 { 4 } else { n }
    }

    /// True when Z-freeze is enabled (`GENMODE[19]`).
    #[must_use]
    pub const fn zfreeze(&self) -> bool {
        ((self.regs[reg::GENMODE as usize] >> 19) & 1) != 0
    }

    /// Active EFB pixel format (`ZCONTROL[2:0]`).
    #[must_use]
    pub const fn pixel_format(&self) -> PixelFormat {
        PixelFormat::from_bits(self.regs[reg::ZCONTROL as usize])
    }

    /// Active EFB 16-bit Z compression format (`ZCONTROL[5:3]`).
    #[must_use]
    pub const fn z_format(&self) -> u8 {
        ((self.regs[reg::ZCONTROL as usize] >> 3) & 7) as u8
    }

    /// True if early Z-compare is enabled (`ZCONTROL[6]`).
    #[must_use]
    pub const fn early_z(&self) -> bool {
        ((self.regs[reg::ZCONTROL as usize] >> 6) & 1) != 0
    }

    /// True if Z-test is enabled (`ZMODE[0]`).
    #[must_use]
    pub const fn z_test_enable(&self) -> bool {
        (self.regs[reg::ZMODE as usize] & 1) != 0
    }

    /// Z-compare function (`ZMODE[3:1]`).
    #[must_use]
    pub const fn z_compare_mode(&self) -> CompareMode {
        CompareMode::from_bits(self.regs[reg::ZMODE as usize] >> 1)
    }

    /// True if Z-buffer writes are enabled (`ZMODE[4]`).
    #[must_use]
    pub const fn z_update_enable(&self) -> bool {
        ((self.regs[reg::ZMODE as usize] >> 4) & 1) != 0
    }

    /// Returns indirect matrix `idx` (`0..3`).
    #[must_use]
    pub const fn ind_mtx(&self, idx: usize) -> IndMtx {
        let base = reg::IND_MTXA as usize + idx * 3;
        IndMtx { col0: self.regs[base], col1: self.regs[base + 1], col2: self.regs[base + 2] }
    }

    /// Returns the 4-channel RGBA swap table `table_id` (`0..4`).
    #[must_use]
    pub const fn swap_table(&self, table_id: usize) -> [usize; 4] {
        let rg = self.regs[reg::TEV_KSEL as usize + ((table_id & 3) << 1)];
        let ba = self.regs[reg::TEV_KSEL as usize + ((table_id & 3) << 1) + 1];
        [(rg & 3) as usize, ((rg >> 2) & 3) as usize, (ba & 3) as usize, ((ba >> 2) & 3) as usize]
    }

    /// Returns the 5-bit Konst color selector for TEV stage `stage` (`0..16`).
    #[must_use]
    pub const fn konst_color_sel(&self, stage: usize) -> u8 {
        let ksel = self.regs[reg::TEV_KSEL as usize + (stage >> 1)];
        let shift = if (stage & 1) == 0 { 4 } else { 14 };
        ((ksel >> shift) & 0x1F) as u8
    }

    /// Returns the 5-bit Konst alpha selector for TEV stage `stage` (`0..16`).
    #[must_use]
    pub const fn konst_alpha_sel(&self, stage: usize) -> u8 {
        let ksel = self.regs[reg::TEV_KSEL as usize + (stage >> 1)];
        let shift = if (stage & 1) == 0 { 9 } else { 19 };
        ((ksel >> shift) & 0x1F) as u8
    }

    /// Returns the 7 vertical copy filter weights (`COPY_FILTER_0` + `COPY_FILTER_1`).
    #[must_use]
    pub const fn copy_filter_coefficients(&self) -> [u8; 7] {
        let lo = self.regs[reg::COPY_FILTER_0 as usize];
        let hi = self.regs[reg::COPY_FILTER_1 as usize];
        [
            (lo & 0x3F) as u8,
            ((lo >> 6) & 0x3F) as u8,
            ((lo >> 12) & 0x3F) as u8,
            ((lo >> 18) & 0x3F) as u8,
            (hi & 0x3F) as u8,
            ((hi >> 6) & 0x3F) as u8,
            ((hi >> 12) & 0x3F) as u8,
        ]
    }

    /// Returns the scissor offset `(x_off, y_off)` in screen coordinates.
    #[must_use]
    pub const fn scissor_offset(&self) -> (i32, i32) {
        let raw = self.regs[reg::SCISSOR_OFFSET as usize];
        let x = ((raw & 0x1FF) << 1) as i32;
        let y = (((raw >> 10) & 0x1FF) << 1) as i32;
        (x, y)
    }

    /// Returns the clipped EFB scissor rectangle `(left, top, right_excl, bottom_excl)`.
    #[must_use]
    pub fn scissor_rect(&self) -> (i32, i32, i32, i32) {
        let tl = self.regs[reg::SCISSOR_TL as usize];
        let br = self.regs[reg::SCISSOR_BR as usize];
        let (x_off, y_off) = self.scissor_offset();
        let left = (((tl >> 12) & 0x7FF) as i32 - x_off).clamp(0, 640);
        let top = ((tl & 0x7FF) as i32 - y_off).clamp(0, 528);
        let right = (((br >> 12) & 0x7FF) as i32 - x_off + 1).clamp(0, 640);
        let bottom = ((br & 0x7FF) as i32 - y_off + 1).clamp(0, 528);
        (left, top, right, bottom)
    }
}

/// Sign-extends an 11-bit two's-complement value to `i32`.
#[inline]
#[must_use]
pub const fn sign_extend_11(raw: u32) -> i32 {
    let v = (raw & 0x7FF) as i32;
    if (v & 0x400) != 0 { v | !0x7FF } else { v }
}

fn copy_from_mem1(dst: &mut [u8], mem1: &[u8], src_addr: usize) {
    if mem1.is_empty() {
        dst.fill(0);
        return;
    }
    let start = src_addr % mem1.len();
    let first = dst.len().min(mem1.len() - start);
    dst[..first].copy_from_slice(&mem1[start..start + first]);
    if first < dst.len() {
        dst[first..].fill(0);
    }
}
