//! Flipper Command Processor (CP) MMIO registers, GP FIFO pointers, internal
//! CP state (`VCD`, `VAT`, vertex array bases/strides, matrix indices), and
//! vertex attribute decoding.

use forge_state::state_struct;
use gc_types::PiIrq;

/// GameCube CP physical address mask (`0x03FF_FFFF`).
pub const CP_ADDR_MASK: u32 = 0x03FF_FFFF;

/// Low-halfword write mask for 32-byte aligned FIFO address registers.
const WMASK_LO_ALIGN32: u16 = 0xFFE0;
/// High-halfword write mask for GameCube 26-bit physical addresses.
const WMASK_HI_GC: u16 = (CP_ADDR_MASK >> 16) as u16;

/// CP MMIO register offsets from `0x0C00_0000` / `0xCC00_0000`.
pub mod reg {
    /// CP FIFO status register (read-only).
    pub const STATUS: u16 = 0x00;
    /// CP FIFO control register.
    pub const CTRL: u16 = 0x02;
    /// CP FIFO status clear register (write-only).
    pub const CLEAR: u16 = 0x04;
    /// Performance counter select register.
    pub const PERF_SELECT: u16 = 0x06;
    /// Unknown register `0x0A`.
    pub const UNK_0A: u16 = 0x0A;
    /// FIFO base address low 16 bits.
    pub const FIFO_BASE_LO: u16 = 0x20;
    /// FIFO base address high 16 bits.
    pub const FIFO_BASE_HI: u16 = 0x22;
    /// FIFO end address low 16 bits.
    pub const FIFO_END_LO: u16 = 0x24;
    /// FIFO end address high 16 bits.
    pub const FIFO_END_HI: u16 = 0x26;
    /// FIFO high watermark low 16 bits.
    pub const FIFO_HI_WATERMARK_LO: u16 = 0x28;
    /// FIFO high watermark high 16 bits.
    pub const FIFO_HI_WATERMARK_HI: u16 = 0x2A;
    /// FIFO low watermark low 16 bits.
    pub const FIFO_LO_WATERMARK_LO: u16 = 0x2C;
    /// FIFO low watermark high 16 bits.
    pub const FIFO_LO_WATERMARK_HI: u16 = 0x2E;
    /// FIFO read/write distance low 16 bits.
    pub const FIFO_RW_DIST_LO: u16 = 0x30;
    /// FIFO read/write distance high 16 bits.
    pub const FIFO_RW_DIST_HI: u16 = 0x32;
    /// FIFO write pointer low 16 bits.
    pub const FIFO_WRITE_PTR_LO: u16 = 0x34;
    /// FIFO write pointer high 16 bits.
    pub const FIFO_WRITE_PTR_HI: u16 = 0x36;
    /// FIFO read pointer low 16 bits.
    pub const FIFO_READ_PTR_LO: u16 = 0x38;
    /// FIFO read pointer high 16 bits.
    pub const FIFO_READ_PTR_HI: u16 = 0x3A;
    /// FIFO breakpoint low 16 bits.
    pub const FIFO_BP_LO: u16 = 0x3C;
    /// FIFO breakpoint high 16 bits.
    pub const FIFO_BP_HI: u16 = 0x3E;
    /// Clocks per vertex output metric (returns `4` on hardware).
    pub const CLKS_PER_VTX_OUT: u16 = 0x64;
}

/// CP `STATUS` register bitmasks.
pub mod status_bits {
    /// FIFO distance exceeded high watermark.
    pub const OVERFLOW_HI: u16 = 1 << 0;
    /// FIFO distance dropped below low watermark.
    pub const UNDERFLOW_LO: u16 = 1 << 1;
    /// GP FIFO reader is idle.
    pub const READ_IDLE: u16 = 1 << 2;
    /// Command processor is idle.
    pub const CMD_IDLE: u16 = 1 << 3;
    /// FIFO read pointer hit breakpoint.
    pub const BREAKPOINT: u16 = 1 << 4;
}

/// CP `CTRL` register bitmasks.
pub mod ctrl_bits {
    /// Enable GP FIFO reading.
    pub const GP_READ_ENABLE: u16 = 1 << 0;
    /// Enable FIFO breakpoint check.
    pub const BP_ENABLE: u16 = 1 << 1;
    /// Enable PI CP IRQ on FIFO overflow.
    pub const OVERFLOW_INT_ENABLE: u16 = 1 << 2;
    /// Enable PI CP IRQ on FIFO underflow.
    pub const UNDERFLOW_INT_ENABLE: u16 = 1 << 3;
    /// Link CPU PI FIFO and GP CP FIFO.
    pub const GP_LINK_ENABLE: u16 = 1 << 4;
    /// Enable PI CP IRQ on FIFO breakpoint.
    pub const BP_INT_ENABLE: u16 = 1 << 5;
}

/// CP `CLEAR` register bitmasks.
pub mod clear_bits {
    /// Clear overflow watermark latch.
    pub const CLEAR_OVERFLOW: u16 = 1 << 0;
    /// Clear underflow watermark latch.
    pub const CLEAR_UNDERFLOW: u16 = 1 << 1;
    /// Clear GP metrics.
    pub const CLEAR_METRICS: u16 = 1 << 2;
}

/// Internal CP vertex array slot identifiers (`0..=15`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum CpArray {
    /// Vertex position array (`0`).
    Position = 0,
    /// Vertex normal / NBT array (`1`).
    Normal = 1,
    /// Vertex color channel 0 array (`2`).
    Color0 = 2,
    /// Vertex color channel 1 array (`3`).
    Color1 = 3,
    /// Texture coordinate 0 array (`4`).
    TexCoord0 = 4,
    /// Texture coordinate 1 array (`5`).
    TexCoord1 = 5,
    /// Texture coordinate 2 array (`6`).
    TexCoord2 = 6,
    /// Texture coordinate 3 array (`7`).
    TexCoord3 = 7,
    /// Texture coordinate 4 array (`8`).
    TexCoord4 = 8,
    /// Texture coordinate 5 array (`9`).
    TexCoord5 = 9,
    /// Texture coordinate 6 array (`10`).
    TexCoord6 = 10,
    /// Texture coordinate 7 array (`11`).
    TexCoord7 = 11,
    /// Indexed XF load array A (position matrices, `12`).
    XfA = 12,
    /// Indexed XF load array B (normal matrices, `13`).
    XfB = 13,
    /// Indexed XF load array C (post-transform tex matrices, `14`).
    XfC = 14,
    /// Indexed XF load array D (light objects, `15`).
    XfD = 15,
}

impl CpArray {
    /// Converts a 4-bit register index to a [`CpArray`].
    #[must_use]
    pub const fn from_index(idx: u8) -> Self {
        match idx & 0x0F {
            0 => Self::Position,
            1 => Self::Normal,
            2 => Self::Color0,
            3 => Self::Color1,
            4 => Self::TexCoord0,
            5 => Self::TexCoord1,
            6 => Self::TexCoord2,
            7 => Self::TexCoord3,
            8 => Self::TexCoord4,
            9 => Self::TexCoord5,
            10 => Self::TexCoord6,
            11 => Self::TexCoord7,
            12 => Self::XfA,
            13 => Self::XfB,
            14 => Self::XfC,
            _ => Self::XfD,
        }
    }
}

/// Vertex component presence/indexing mode encoded in `VCD`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum VertexCompFormat {
    /// Attribute is absent from the vertex stream.
    NotPresent = 0,
    /// Attribute values appear inline in the FIFO stream.
    Direct = 1,
    /// 8-bit index into the corresponding CP vertex array in MEM1.
    Index8 = 2,
    /// 16-bit big-endian index into the corresponding CP vertex array in MEM1.
    Index16 = 3,
}

impl VertexCompFormat {
    /// Decodes a 2-bit VCD field.
    #[must_use]
    pub const fn from_bits(bits: u32) -> Self {
        match bits & 3 {
            0 => Self::NotPresent,
            1 => Self::Direct,
            2 => Self::Index8,
            _ => Self::Index16,
        }
    }
}

/// Numeric component type for positions, normals, and texture coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ComponentFormat {
    /// Unsigned 8-bit integer.
    UByte = 0,
    /// Signed 8-bit integer.
    Byte = 1,
    /// Unsigned 16-bit big-endian integer.
    UShort = 2,
    /// Signed 16-bit big-endian integer.
    Short = 3,
    /// IEEE-754 32-bit big-endian float (values `5..=7` also behave as float on GC).
    Float = 4,
}

impl ComponentFormat {
    /// Decodes a 3-bit VAT format field.
    #[must_use]
    pub const fn from_bits(bits: u32) -> Self {
        match bits & 7 {
            0 => Self::UByte,
            1 => Self::Byte,
            2 => Self::UShort,
            3 => Self::Short,
            _ => Self::Float,
        }
    }

    /// Size of a single scalar element in bytes.
    #[must_use]
    pub const fn byte_size(self) -> u32 {
        match self {
            Self::UByte | Self::Byte => 1,
            Self::UShort | Self::Short => 2,
            Self::Float => 4,
        }
    }

    /// Returns true if this format is 8-bit (`UByte` or `Byte`).
    #[must_use]
    pub const fn is_byte(self) -> bool {
        matches!(self, Self::UByte | Self::Byte)
    }
}

/// Vertex color format encoded in `VAT.g0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ColorFormat {
    /// 16-bit RGB565.
    Rgb565 = 0,
    /// 24-bit RGB888.
    Rgb888 = 1,
    /// 32-bit RGB888x (alpha forced to `0xFF`).
    Rgb888x = 2,
    /// 16-bit RGBA4444.
    Rgba4444 = 3,
    /// 24-bit RGBA6666.
    Rgba6666 = 4,
    /// 32-bit RGBA8888.
    Rgba8888 = 5,
}

impl ColorFormat {
    /// Decodes a 3-bit VAT color format field.
    #[must_use]
    pub const fn from_bits(bits: u32) -> Self {
        match bits & 7 {
            0 => Self::Rgb565,
            1 => Self::Rgb888,
            2 => Self::Rgb888x,
            3 => Self::Rgba4444,
            4 => Self::Rgba6666,
            _ => Self::Rgba8888,
        }
    }

    /// Direct byte size of one encoded vertex color.
    #[must_use]
    pub const fn byte_size(self) -> u32 {
        match self {
            Self::Rgb565 | Self::Rgba4444 => 2,
            Self::Rgb888 | Self::Rgba6666 => 3,
            Self::Rgb888x | Self::Rgba8888 => 4,
        }
    }
}

/// One of the 8 Vertex Attribute Table (`VAT`) entries.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Vat {
    /// Group 0 (`0x70..=0x77`): position, normal, color0/1, tex0, byte_dequant, normal_index3.
    pub g0: u32,
    /// Group 1 (`0x80..=0x87`): tex1..tex4 + vcache enhance.
    pub g1: u32,
    /// Group 2 (`0x90..=0x97`): tex4 frac + tex5..tex7.
    pub g2: u32,
}

state_struct!(Vat { g0, g1, g2 });

impl Vat {
    /// True if positions are XYZ (3 components), false if XY (2 components).
    #[must_use]
    pub const fn pos_is_xyz(&self) -> bool {
        (self.g0 & 1) != 0
    }

    /// Position numeric component format.
    #[must_use]
    pub const fn pos_format(&self) -> ComponentFormat {
        ComponentFormat::from_bits(self.g0 >> 1)
    }

    /// Position fixed-point fractional shift bits (`0..=31`).
    #[must_use]
    pub const fn pos_frac(&self) -> u8 {
        ((self.g0 >> 4) & 0x1F) as u8
    }

    /// True if normals carry full NTB (9 components), false for single N (3 components).
    #[must_use]
    pub const fn normal_is_ntb(&self) -> bool {
        ((self.g0 >> 9) & 1) != 0
    }

    /// Normal numeric component format.
    #[must_use]
    pub const fn normal_format(&self) -> ComponentFormat {
        ComponentFormat::from_bits(self.g0 >> 10)
    }

    /// Color format for channel `idx` (`0` or `1`).
    #[must_use]
    pub const fn color_format(&self, idx: usize) -> ColorFormat {
        let shift = if idx == 0 { 14 } else { 18 };
        ColorFormat::from_bits(self.g0 >> shift)
    }

    /// True if color channel `idx` has RGBA components (else RGB).
    #[must_use]
    pub const fn color_has_alpha(&self, idx: usize) -> bool {
        let shift = if idx == 0 { 13 } else { 17 };
        ((self.g0 >> shift) & 1) != 0
    }

    /// True if byte-sized components use fractional shift dequantization.
    #[must_use]
    pub const fn byte_dequant(&self) -> bool {
        ((self.g0 >> 30) & 1) != 0
    }

    /// True if indexed NTB normals read 3 separate indices instead of 1 shared index.
    #[must_use]
    pub const fn normal_index3(&self) -> bool {
        ((self.g0 >> 31) & 1) != 0
    }

    /// True if texcoord `idx` (`0..8`) has 2 components `(S, T)`, false for 1 (`S`).
    #[must_use]
    pub const fn tex_is_st(&self, idx: usize) -> bool {
        match idx {
            0 => ((self.g0 >> 21) & 1) != 0,
            1 => (self.g1 & 1) != 0,
            2 => ((self.g1 >> 9) & 1) != 0,
            3 => ((self.g1 >> 18) & 1) != 0,
            4 => ((self.g1 >> 27) & 1) != 0,
            5 => ((self.g2 >> 5) & 1) != 0,
            6 => ((self.g2 >> 14) & 1) != 0,
            7 => ((self.g2 >> 23) & 1) != 0,
            _ => false,
        }
    }

    /// Numeric component format for texcoord `idx` (`0..8`).
    #[must_use]
    pub const fn tex_format(&self, idx: usize) -> ComponentFormat {
        match idx {
            0 => ComponentFormat::from_bits(self.g0 >> 22),
            1 => ComponentFormat::from_bits(self.g1 >> 1),
            2 => ComponentFormat::from_bits(self.g1 >> 10),
            3 => ComponentFormat::from_bits(self.g1 >> 19),
            4 => ComponentFormat::from_bits(self.g1 >> 28),
            5 => ComponentFormat::from_bits(self.g2 >> 6),
            6 => ComponentFormat::from_bits(self.g2 >> 15),
            7 => ComponentFormat::from_bits(self.g2 >> 24),
            _ => ComponentFormat::Float,
        }
    }

    /// Fractional shift bits for texcoord `idx` (`0..8`).
    #[must_use]
    pub const fn tex_frac(&self, idx: usize) -> u8 {
        let bits = match idx {
            0 => self.g0 >> 25,
            1 => self.g1 >> 4,
            2 => self.g1 >> 13,
            3 => self.g1 >> 22,
            4 => self.g2,
            5 => self.g2 >> 9,
            6 => self.g2 >> 18,
            7 => self.g2 >> 27,
            _ => 0,
        };
        (bits & 0x1F) as u8
    }
}

/// Decoded vertex ready for the XF Transform Unit or `gc-gx-vk` backend.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct InputVertex {
    /// Position matrix index (`0..63`, scaled by 4 floats in XF matrix RAM).
    pub pos_mtx: u8,
    /// Texture matrix indices for texcoords `0..8`.
    pub tex_mtx: [u8; 8],
    /// Object-space vertex position `(x, y, z)`.
    pub position: [f32; 3],
    /// Normal (`[0]`), Tangent/Binormal-T (`[1]`), and Binormal-B (`[2]`).
    pub normal: [[f32; 3]; 3],
    /// Vertex colors 0 and 1 in `[R, G, B, A]` byte order.
    pub color: [[u8; 4]; 2],
    /// Up to 8 texture coordinates `[S, T]`.
    pub tex_coords: [[f32; 2]; 8],
}

/// Command Processor (CP) hardware state: MMIO FIFO registers and internal
/// `VCD`/`VAT`/array registers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CpState {
    // MMIO FIFO registers
    /// `CP_STATUS` latched status flags (`Overflow`, `Underflow`, `Breakpoint`, idle bits).
    pub status: u16,
    /// `CP_CTRL` control register (`0x3F` mask).
    pub ctrl: u16,
    /// `PERF_SELECT` register (`0x0007` mask).
    pub perf_select: u16,
    /// `UNK_0A` register (`0x00FF` mask).
    pub unk_0a: u16,
    /// GP FIFO base physical address in MEM1.
    pub fifo_base: u32,
    /// GP FIFO inclusive end physical address in MEM1.
    pub fifo_end: u32,
    /// GP FIFO high watermark distance in bytes.
    pub fifo_hi_watermark: u32,
    /// GP FIFO low watermark distance in bytes.
    pub fifo_lo_watermark: u32,
    /// Current GP FIFO unread distance in bytes.
    pub fifo_rw_distance: u32,
    /// GP FIFO write pointer in MEM1.
    pub fifo_write_ptr: u32,
    /// GP FIFO read pointer in MEM1.
    pub fifo_read_ptr: u32,
    /// GP FIFO breakpoint physical address in MEM1.
    pub fifo_breakpoint: u32,

    // Internal CP graphics registers (LOAD_CP_REG)
    /// `MATINDEX_A` (`0x30`): default Pos/Normal and Tex0..3 matrix indices.
    pub matrix_index_a: u32,
    /// `MATINDEX_B` (`0x40`): default Tex4..7 matrix indices.
    pub matrix_index_b: u32,
    /// `VCD_LO` (`0x50`): matrix index flags + pos/normal/color0/color1 modes.
    pub vcd_lo: u32,
    /// `VCD_HI` (`0x60`): texcoord 0..7 modes.
    pub vcd_hi: u32,
    /// Eight Vertex Attribute Tables (`VAT 0..7`).
    pub vats: [Vat; 8],
    /// Sixteen vertex/XF array base physical addresses in MEM1.
    pub array_bases: [u32; 16],
    /// Sixteen vertex/XF array byte strides.
    pub array_strides: [u32; 16],
}

impl Default for CpState {
    fn default() -> Self {
        Self {
            status: status_bits::READ_IDLE | status_bits::CMD_IDLE,
            ctrl: 0,
            perf_select: 0,
            unk_0a: 0,
            fifo_base: 0,
            fifo_end: 0,
            fifo_hi_watermark: 0,
            fifo_lo_watermark: 0,
            fifo_rw_distance: 0,
            fifo_write_ptr: 0,
            fifo_read_ptr: 0,
            fifo_breakpoint: 0,
            matrix_index_a: 0,
            matrix_index_b: 0,
            vcd_lo: 0,
            vcd_hi: 0,
            vats: [Vat::default(); 8],
            array_bases: [0; 16],
            array_strides: [0; 16],
        }
    }
}

state_struct!(CpState {
    status,
    ctrl,
    perf_select,
    unk_0a,
    fifo_base,
    fifo_end,
    fifo_hi_watermark,
    fifo_lo_watermark,
    fifo_rw_distance,
    fifo_write_ptr,
    fifo_read_ptr,
    fifo_breakpoint,
    matrix_index_a,
    matrix_index_b,
    vcd_lo,
    vcd_hi,
    vats,
    array_bases,
    array_strides,
});

impl CpState {
    /// Resets all CP MMIO and internal graphics registers to power-on state.
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Resets CP FIFO control, metrics, and watermark registers on `PI_FIFO_RESET`
    /// (`GXAbortFrame`) while preserving `VCD`, `VAT 0..7`, array bases/strides,
    /// matrix indices, and FIFO pointer registers.
    pub fn reset_fifo(&mut self) {
        self.ctrl = ctrl_bits::GP_LINK_ENABLE;
        self.perf_select = 0;
        self.unk_0a = 0;
        self.fifo_lo_watermark = 0;
        self.fifo_hi_watermark = CP_ADDR_MASK & !31;
        self.refresh_watermarks();
    }

    /// Reads a 16-bit CP MMIO register at `offset` from `0x0C00_0000`.
    #[must_use]
    pub fn read_mmio16(&self, offset: u16) -> u16 {
        match offset & 0x7E {
            reg::STATUS => self.status,
            reg::CTRL => self.ctrl,
            reg::CLEAR => 0,
            reg::PERF_SELECT => self.perf_select,
            reg::UNK_0A => self.unk_0a,
            reg::FIFO_BASE_LO => self.fifo_base as u16,
            reg::FIFO_BASE_HI => (self.fifo_base >> 16) as u16,
            reg::FIFO_END_LO => self.fifo_end as u16,
            reg::FIFO_END_HI => (self.fifo_end >> 16) as u16,
            reg::FIFO_HI_WATERMARK_LO => self.fifo_hi_watermark as u16,
            reg::FIFO_HI_WATERMARK_HI => (self.fifo_hi_watermark >> 16) as u16,
            reg::FIFO_LO_WATERMARK_LO => self.fifo_lo_watermark as u16,
            reg::FIFO_LO_WATERMARK_HI => (self.fifo_lo_watermark >> 16) as u16,
            reg::FIFO_RW_DIST_LO => self.fifo_rw_distance as u16,
            reg::FIFO_RW_DIST_HI => (self.fifo_rw_distance >> 16) as u16,
            reg::FIFO_WRITE_PTR_LO => self.fifo_write_ptr as u16,
            reg::FIFO_WRITE_PTR_HI => (self.fifo_write_ptr >> 16) as u16,
            reg::FIFO_READ_PTR_LO => self.fifo_read_ptr as u16,
            reg::FIFO_READ_PTR_HI => (self.fifo_read_ptr >> 16) as u16,
            reg::FIFO_BP_LO => self.fifo_breakpoint as u16,
            reg::FIFO_BP_HI => (self.fifo_breakpoint >> 16) as u16,
            reg::CLKS_PER_VTX_OUT => 4,
            _ => 0,
        }
    }

    /// Writes a 16-bit CP MMIO register at `offset` from `0x0C00_0000`.
    pub fn write_mmio16(&mut self, offset: u16, value: u16) {
        match offset & 0x7E {
            reg::CTRL => {
                self.ctrl = value & 0x003F;
                if (self.ctrl & ctrl_bits::BP_ENABLE) == 0 {
                    self.status &= !status_bits::BREAKPOINT;
                }
                self.refresh_watermarks();
            }
            reg::CLEAR => {
                if (value & clear_bits::CLEAR_OVERFLOW) != 0 {
                    self.status &= !status_bits::OVERFLOW_HI;
                }
                if (value & clear_bits::CLEAR_UNDERFLOW) != 0 {
                    self.status &= !status_bits::UNDERFLOW_LO;
                }
            }
            reg::PERF_SELECT => self.perf_select = value & 0x0007,
            reg::UNK_0A => self.unk_0a = value & 0x00FF,
            reg::FIFO_BASE_LO => write_lo(&mut self.fifo_base, value & WMASK_LO_ALIGN32),
            reg::FIFO_BASE_HI => write_hi(&mut self.fifo_base, value & WMASK_HI_GC),
            reg::FIFO_END_LO => write_lo(&mut self.fifo_end, value & WMASK_LO_ALIGN32),
            reg::FIFO_END_HI => write_hi(&mut self.fifo_end, value & WMASK_HI_GC),
            reg::FIFO_HI_WATERMARK_LO => {
                write_lo(&mut self.fifo_hi_watermark, value & WMASK_LO_ALIGN32);
                self.refresh_watermarks();
            }
            reg::FIFO_HI_WATERMARK_HI => {
                write_hi(&mut self.fifo_hi_watermark, value & WMASK_HI_GC);
                self.refresh_watermarks();
            }
            reg::FIFO_LO_WATERMARK_LO => {
                write_lo(&mut self.fifo_lo_watermark, value & WMASK_LO_ALIGN32);
                self.refresh_watermarks();
            }
            reg::FIFO_LO_WATERMARK_HI => {
                write_hi(&mut self.fifo_lo_watermark, value & WMASK_HI_GC);
                self.refresh_watermarks();
            }
            reg::FIFO_RW_DIST_LO => {
                write_lo(&mut self.fifo_rw_distance, value & WMASK_LO_ALIGN32);
                self.refresh_watermarks();
            }
            reg::FIFO_RW_DIST_HI => {
                write_hi(&mut self.fifo_rw_distance, value & WMASK_HI_GC);
                self.refresh_watermarks();
            }
            reg::FIFO_WRITE_PTR_LO => {
                write_lo(&mut self.fifo_write_ptr, value & WMASK_LO_ALIGN32);
                self.refresh_watermarks();
            }
            reg::FIFO_WRITE_PTR_HI => {
                write_hi(&mut self.fifo_write_ptr, value & WMASK_HI_GC);
                self.refresh_watermarks();
            }
            reg::FIFO_READ_PTR_LO => {
                write_lo(&mut self.fifo_read_ptr, value & WMASK_LO_ALIGN32);
                self.refresh_watermarks();
            }
            reg::FIFO_READ_PTR_HI => {
                write_hi(&mut self.fifo_read_ptr, value & WMASK_HI_GC);
                self.refresh_watermarks();
            }
            reg::FIFO_BP_LO => {
                write_lo(&mut self.fifo_breakpoint, value & WMASK_LO_ALIGN32);
                self.refresh_watermarks();
            }
            reg::FIFO_BP_HI => {
                write_hi(&mut self.fifo_breakpoint, value & WMASK_HI_GC);
                self.refresh_watermarks();
            }
            _ => {}
        }
    }

    /// Recomputes watermark, breakpoint, and separate read/command idle status
    /// bits from current FIFO pointers and control flags.
    pub fn refresh_watermarks(&mut self) {
        let overflow = self.fifo_rw_distance > self.fifo_hi_watermark;
        let underflow = self.fifo_rw_distance < self.fifo_lo_watermark;
        let breakpoint =
            (self.ctrl & ctrl_bits::BP_ENABLE) != 0 && self.fifo_read_ptr == self.fifo_breakpoint;

        if overflow {
            self.status |= status_bits::OVERFLOW_HI;
        } else {
            self.status &= !status_bits::OVERFLOW_HI;
        }
        if underflow {
            self.status |= status_bits::UNDERFLOW_LO;
        } else {
            self.status &= !status_bits::UNDERFLOW_LO;
        }
        if breakpoint {
            self.status |= status_bits::BREAKPOINT;
        } else {
            self.status &= !status_bits::BREAKPOINT;
        }

        let read_idle = self.fifo_rw_distance == 0 || self.fifo_read_ptr == self.fifo_write_ptr;
        let cmd_idle = self.fifo_rw_distance == 0
            || breakpoint
            || (self.ctrl & ctrl_bits::GP_READ_ENABLE) == 0;

        if read_idle {
            self.status |= status_bits::READ_IDLE;
        } else {
            self.status &= !status_bits::READ_IDLE;
        }
        if cmd_idle {
            self.status |= status_bits::CMD_IDLE;
        } else {
            self.status &= !status_bits::CMD_IDLE;
        }
    }

    /// Advances the linked CP FIFO write pointer by one 32-byte WGP burst.
    pub fn notify_wgp_burst(&mut self) {
        if (self.ctrl & ctrl_bits::GP_LINK_ENABLE) == 0 {
            return;
        }
        if self.fifo_write_ptr == self.fifo_end {
            self.fifo_write_ptr = self.fifo_base;
        } else {
            self.fifo_write_ptr = self.fifo_write_ptr.wrapping_add(32) & CP_ADDR_MASK;
        }
        self.fifo_rw_distance = self.fifo_rw_distance.wrapping_add(32);
        self.refresh_watermarks();
    }

    /// Returns `PiIrq::CP` if `GP_READ_ENABLE` is set and any enabled CP
    /// interrupt condition is asserted.
    #[must_use]
    pub const fn irq_mask(&self) -> u32 {
        if (self.ctrl & ctrl_bits::GP_READ_ENABLE) == 0 {
            return 0;
        }
        let hi_irq = (self.status & status_bits::OVERFLOW_HI) != 0
            && (self.ctrl & ctrl_bits::OVERFLOW_INT_ENABLE) != 0;
        let lo_irq = (self.status & status_bits::UNDERFLOW_LO) != 0
            && (self.ctrl & ctrl_bits::UNDERFLOW_INT_ENABLE) != 0;
        let bp_irq = (self.status & status_bits::BREAKPOINT) != 0
            && (self.ctrl & ctrl_bits::BP_INT_ENABLE) != 0;
        if hi_irq || lo_irq || bp_irq { PiIrq::CP } else { 0 }
    }

    /// Applies a `GX_LOAD_CP_REG` FIFO command (`0x08 <sub_cmd> <value_be32>`).
    pub fn load_cp_reg(&mut self, sub_cmd: u8, value: u32) {
        match sub_cmd & 0xF0 {
            0x30 => self.matrix_index_a = value,
            0x40 => self.matrix_index_b = value,
            0x50 => self.vcd_lo = value & 0x0001_FFFF,
            0x60 => self.vcd_hi = value & 0x0000_FFFF,
            0x70 => self.vats[(sub_cmd & 7) as usize].g0 = value,
            0x80 => self.vats[(sub_cmd & 7) as usize].g1 = value,
            0x90 => self.vats[(sub_cmd & 7) as usize].g2 = value,
            0xA0 => self.array_bases[(sub_cmd & 0x0F) as usize] = value & CP_ADDR_MASK,
            0xB0 => self.array_strides[(sub_cmd & 0x0F) as usize] = value & 0xFF,
            _ => {}
        }
    }

    /// Default position/normal matrix index from `MATINDEX_A`.
    #[must_use]
    pub const fn default_pos_mtx(&self) -> u8 {
        (self.matrix_index_a & 0x3F) as u8
    }

    /// Default texture matrix index for `idx` (`0..8`) from `MATINDEX_A/B`.
    #[must_use]
    pub const fn default_tex_mtx(&self, idx: usize) -> u8 {
        match idx {
            0 => ((self.matrix_index_a >> 6) & 0x3F) as u8,
            1 => ((self.matrix_index_a >> 12) & 0x3F) as u8,
            2 => ((self.matrix_index_a >> 18) & 0x3F) as u8,
            3 => ((self.matrix_index_a >> 24) & 0x3F) as u8,
            4 => (self.matrix_index_b & 0x3F) as u8,
            5 => ((self.matrix_index_b >> 6) & 0x3F) as u8,
            6 => ((self.matrix_index_b >> 12) & 0x3F) as u8,
            7 => ((self.matrix_index_b >> 18) & 0x3F) as u8,
            _ => 0,
        }
    }

    /// Computes the exact byte size of one vertex in the FIFO stream for `vat_idx` (`0..7`).
    #[must_use]
    pub fn vertex_size(&self, vat_idx: u8) -> u32 {
        let vat = &self.vats[(vat_idx & 7) as usize];
        let mut size = (self.vcd_lo & 0x1FF).count_ones();

        // Position
        let pos_fmt = VertexCompFormat::from_bits(self.vcd_lo >> 9);
        size += match pos_fmt {
            VertexCompFormat::NotPresent => 0,
            VertexCompFormat::Direct => {
                let comps = if vat.pos_is_xyz() { 3 } else { 2 };
                comps * vat.pos_format().byte_size()
            }
            VertexCompFormat::Index8 => 1,
            VertexCompFormat::Index16 => 2,
        };

        // Normal / NTB
        let norm_fmt = VertexCompFormat::from_bits(self.vcd_lo >> 11);
        size += match norm_fmt {
            VertexCompFormat::NotPresent => 0,
            VertexCompFormat::Direct => {
                let comps = if vat.normal_is_ntb() { 9 } else { 3 };
                comps * vat.normal_format().byte_size()
            }
            VertexCompFormat::Index8 => {
                if vat.normal_is_ntb() && vat.normal_index3() {
                    3
                } else {
                    1
                }
            }
            VertexCompFormat::Index16 => {
                if vat.normal_is_ntb() && vat.normal_index3() {
                    6
                } else {
                    2
                }
            }
        };

        // Color 0 & 1
        for c in 0..2 {
            let cf = VertexCompFormat::from_bits(self.vcd_lo >> (13 + c * 2));
            size += match cf {
                VertexCompFormat::NotPresent => 0,
                VertexCompFormat::Direct => vat.color_format(c).byte_size(),
                VertexCompFormat::Index8 => 1,
                VertexCompFormat::Index16 => 2,
            };
        }

        // TexCoords 0..7
        for t in 0..8 {
            let tf = VertexCompFormat::from_bits(self.vcd_hi >> (t * 2));
            size += match tf {
                VertexCompFormat::NotPresent => 0,
                VertexCompFormat::Direct => {
                    let comps = if vat.tex_is_st(t) { 2 } else { 1 };
                    comps * vat.tex_format(t).byte_size()
                }
                VertexCompFormat::Index8 => 1,
                VertexCompFormat::Index16 => 2,
            };
        }

        size
    }

    /// Decodes a single vertex from `stream` (starting at `0`) using `vat_idx`
    /// and MEM1 `mem1` for any indexed attributes.
    #[must_use]
    pub fn decode_vertex(&self, stream: &[u8], vat_idx: u8, mem1: &[u8]) -> InputVertex {
        let vat = &self.vats[(vat_idx & 7) as usize];
        let mut cursor = 0usize;
        let mut v = InputVertex {
            pos_mtx: self.default_pos_mtx(),
            tex_mtx: [
                self.default_tex_mtx(0),
                self.default_tex_mtx(1),
                self.default_tex_mtx(2),
                self.default_tex_mtx(3),
                self.default_tex_mtx(4),
                self.default_tex_mtx(5),
                self.default_tex_mtx(6),
                self.default_tex_mtx(7),
            ],
            position: [0.0; 3],
            normal: [[0.0; 3]; 3],
            color: [[0, 0, 0, 255]; 2],
            tex_coords: [[0.0; 2]; 8],
        };

        // Matrix indices
        if (self.vcd_lo & 1) != 0 {
            v.pos_mtx = read_u8(stream, &mut cursor) & 0x3F;
        }
        for (i, slot) in v.tex_mtx.iter_mut().enumerate() {
            if ((self.vcd_lo >> (1 + i)) & 1) != 0 {
                *slot = read_u8(stream, &mut cursor) & 0x3F;
            }
        }

        // Position
        let pos_mode = VertexCompFormat::from_bits(self.vcd_lo >> 9);
        let pos_fmt = vat.pos_format();
        let pos_comps = if vat.pos_is_xyz() { 3 } else { 2 };
        let pos_frac = if pos_fmt.is_byte() && !vat.byte_dequant() { 0 } else { vat.pos_frac() };
        let pos_scale = 1.0 / (1u64 << pos_frac) as f32;
        match pos_mode {
            VertexCompFormat::NotPresent => {}
            VertexCompFormat::Direct => {
                for comp in v.position.iter_mut().take(pos_comps) {
                    *comp = read_component(stream, &mut cursor, pos_fmt) * pos_scale;
                }
            }
            VertexCompFormat::Index8 | VertexCompFormat::Index16 => {
                let idx = read_index(stream, &mut cursor, pos_mode);
                let mut off = self.array_addr(CpArray::Position, idx);
                for comp in v.position.iter_mut().take(pos_comps) {
                    *comp = read_component(mem1, &mut off, pos_fmt) * pos_scale;
                }
            }
        }

        // Normal / NTB
        let norm_mode = VertexCompFormat::from_bits(self.vcd_lo >> 11);
        let norm_fmt = vat.normal_format();
        let norm_scale = normal_scale(norm_fmt);
        let norm_is_ntb = vat.normal_is_ntb();
        match norm_mode {
            VertexCompFormat::NotPresent => {}
            VertexCompFormat::Direct => {
                let vec_count = if norm_is_ntb { 3 } else { 1 };
                for vec in v.normal.iter_mut().take(vec_count) {
                    for comp in vec.iter_mut() {
                        *comp = read_component(stream, &mut cursor, norm_fmt) * norm_scale;
                    }
                }
            }
            VertexCompFormat::Index8 | VertexCompFormat::Index16 => {
                if norm_is_ntb && vat.normal_index3() {
                    let elem = norm_fmt.byte_size() as usize;
                    for (n, vec) in v.normal.iter_mut().enumerate() {
                        let idx = read_index(stream, &mut cursor, norm_mode);
                        let mut off = self.array_addr(CpArray::Normal, idx) + n * 3 * elem;
                        for comp in vec.iter_mut() {
                            *comp = read_component(mem1, &mut off, norm_fmt) * norm_scale;
                        }
                    }
                } else {
                    let idx = read_index(stream, &mut cursor, norm_mode);
                    let mut off = self.array_addr(CpArray::Normal, idx);
                    let vec_count = if norm_is_ntb { 3 } else { 1 };
                    for vec in v.normal.iter_mut().take(vec_count) {
                        for comp in vec.iter_mut() {
                            *comp = read_component(mem1, &mut off, norm_fmt) * norm_scale;
                        }
                    }
                }
            }
        }

        // Colors 0 & 1
        for (c_idx, col_slot) in v.color.iter_mut().enumerate() {
            let col_mode = VertexCompFormat::from_bits(self.vcd_lo >> (13 + c_idx * 2));
            let col_fmt = vat.color_format(c_idx);
            match col_mode {
                VertexCompFormat::NotPresent => {}
                VertexCompFormat::Direct => {
                    *col_slot = read_color(stream, &mut cursor, col_fmt);
                }
                VertexCompFormat::Index8 | VertexCompFormat::Index16 => {
                    let idx = read_index(stream, &mut cursor, col_mode);
                    let arr = if c_idx == 0 { CpArray::Color0 } else { CpArray::Color1 };
                    let mut off = self.array_addr(arr, idx);
                    *col_slot = read_color(mem1, &mut off, col_fmt);
                }
            }
        }

        // TexCoords 0..7
        for (t, tc_slot) in v.tex_coords.iter_mut().enumerate() {
            let tex_mode = VertexCompFormat::from_bits(self.vcd_hi >> (t * 2));
            let tex_fmt = vat.tex_format(t);
            let comps = if vat.tex_is_st(t) { 2 } else { 1 };
            let frac = if tex_fmt.is_byte() && !vat.byte_dequant() { 0 } else { vat.tex_frac(t) };
            let scale = 1.0 / (1u64 << frac) as f32;
            match tex_mode {
                VertexCompFormat::NotPresent => {}
                VertexCompFormat::Direct => {
                    for comp in tc_slot.iter_mut().take(comps) {
                        *comp = read_component(stream, &mut cursor, tex_fmt) * scale;
                    }
                }
                VertexCompFormat::Index8 | VertexCompFormat::Index16 => {
                    let idx = read_index(stream, &mut cursor, tex_mode);
                    let arr = CpArray::from_index(4 + t as u8);
                    let mut off = self.array_addr(arr, idx);
                    for comp in tc_slot.iter_mut().take(comps) {
                        *comp = read_component(mem1, &mut off, tex_fmt) * scale;
                    }
                }
            }
        }

        v
    }

    /// Computes physical byte address in MEM1 for `array[index]`.
    #[must_use]
    pub const fn array_addr(&self, array: CpArray, index: u32) -> usize {
        let i = array as usize;
        self.array_bases[i].wrapping_add(index.wrapping_mul(self.array_strides[i])) as usize
    }
}

#[inline]
const fn write_lo(reg: &mut u32, lo: u16) {
    *reg = (*reg & 0xFFFF_0000) | (lo as u32);
}

#[inline]
const fn write_hi(reg: &mut u32, hi: u16) {
    *reg = (*reg & 0x0000_FFFF) | ((hi as u32) << 16);
}

#[inline]
fn normal_scale(fmt: ComponentFormat) -> f32 {
    match fmt {
        ComponentFormat::Byte => 1.0 / 64.0,
        ComponentFormat::UByte => 1.0 / 128.0,
        ComponentFormat::Short => 1.0 / 16384.0,
        ComponentFormat::UShort => 1.0 / 32768.0,
        ComponentFormat::Float => 1.0,
    }
}

#[inline]
fn read_u8(buf: &[u8], pos: &mut usize) -> u8 {
    let val = buf.get(*pos).copied().unwrap_or(0);
    *pos += 1;
    val
}

#[inline]
fn read_u16_be(buf: &[u8], pos: &mut usize) -> u16 {
    let b0 = read_u8(buf, pos);
    let b1 = read_u8(buf, pos);
    u16::from_be_bytes([b0, b1])
}

#[inline]
fn read_u32_be(buf: &[u8], pos: &mut usize) -> u32 {
    let b0 = read_u8(buf, pos);
    let b1 = read_u8(buf, pos);
    let b2 = read_u8(buf, pos);
    let b3 = read_u8(buf, pos);
    u32::from_be_bytes([b0, b1, b2, b3])
}

#[inline]
fn read_index(buf: &[u8], pos: &mut usize, mode: VertexCompFormat) -> u32 {
    match mode {
        VertexCompFormat::Index8 => u32::from(read_u8(buf, pos)),
        VertexCompFormat::Index16 => u32::from(read_u16_be(buf, pos)),
        _ => 0,
    }
}

#[inline]
fn read_component(buf: &[u8], pos: &mut usize, fmt: ComponentFormat) -> f32 {
    match fmt {
        ComponentFormat::UByte => f32::from(read_u8(buf, pos)),
        ComponentFormat::Byte => f32::from(read_u8(buf, pos) as i8),
        ComponentFormat::UShort => f32::from(read_u16_be(buf, pos)),
        ComponentFormat::Short => f32::from(read_u16_be(buf, pos) as i16),
        ComponentFormat::Float => f32::from_bits(read_u32_be(buf, pos)),
    }
}

/// Expands a 4-bit component to 8 bits (`0xF -> 0xFF`).
#[inline]
#[must_use]
pub const fn convert_4_to_8(v: u8) -> u8 {
    let v = v & 0x0F;
    (v << 4) | v
}

/// Expands a 5-bit component to 8 bits.
#[inline]
#[must_use]
pub const fn convert_5_to_8(v: u8) -> u8 {
    let v = v & 0x1F;
    (v << 3) | (v >> 2)
}

/// Expands a 6-bit component to 8 bits.
#[inline]
#[must_use]
pub const fn convert_6_to_8(v: u8) -> u8 {
    let v = v & 0x3F;
    (v << 2) | (v >> 4)
}

#[inline]
fn read_color(buf: &[u8], pos: &mut usize, fmt: ColorFormat) -> [u8; 4] {
    match fmt {
        ColorFormat::Rgb565 => {
            let val = read_u16_be(buf, pos);
            let r = convert_5_to_8(((val >> 11) & 0x1F) as u8);
            let g = convert_6_to_8(((val >> 5) & 0x3F) as u8);
            let b = convert_5_to_8((val & 0x1F) as u8);
            [r, g, b, 255]
        }
        ColorFormat::Rgb888 => {
            let r = read_u8(buf, pos);
            let g = read_u8(buf, pos);
            let b = read_u8(buf, pos);
            [r, g, b, 255]
        }
        ColorFormat::Rgb888x => {
            let r = read_u8(buf, pos);
            let g = read_u8(buf, pos);
            let b = read_u8(buf, pos);
            let _ = read_u8(buf, pos);
            [r, g, b, 255]
        }
        ColorFormat::Rgba4444 => {
            let b0 = read_u8(buf, pos);
            let b1 = read_u8(buf, pos);
            let r = convert_4_to_8(b0 >> 4);
            let g = convert_4_to_8(b0 & 0x0F);
            let b = convert_4_to_8(b1 >> 4);
            let a = convert_4_to_8(b1 & 0x0F);
            [r, g, b, a]
        }
        ColorFormat::Rgba6666 => {
            let b0 = u32::from(read_u8(buf, pos));
            let b1 = u32::from(read_u8(buf, pos));
            let b2 = u32::from(read_u8(buf, pos));
            let val = (b0 << 16) | (b1 << 8) | b2;
            let r = convert_6_to_8(((val >> 18) & 0x3F) as u8);
            let g = convert_6_to_8(((val >> 12) & 0x3F) as u8);
            let b = convert_6_to_8(((val >> 6) & 0x3F) as u8);
            let a = convert_6_to_8((val & 0x3F) as u8);
            [r, g, b, a]
        }
        ColorFormat::Rgba8888 => {
            let r = read_u8(buf, pos);
            let g = read_u8(buf, pos);
            let b = read_u8(buf, pos);
            let a = read_u8(buf, pos);
            [r, g, b, a]
        }
    }
}
