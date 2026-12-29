//! Flipper Command Processor (CP) MMIO registers, GP FIFO pointers, internal
//! CP state (`VCD`, `VAT`, vertex array bases/strides, matrix indices), and
//! vertex attribute decoding.

use forge_state::{StateIo, Stateful, state_struct};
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

/// Compact 64-byte (1 cache line) raw object-space Flipper vertex (`std430` /
/// `#[repr(C)]`) decoded directly from the GP FIFO for GPU-side XF vertex shaders
/// (`gc-gx-vk`).
///
/// Layout (4 x 16-byte rows = 64 bytes, zero NaN-risk `f32`/`u32` aliasing):
/// - Row 0 (`0..16`): `pos` (`vec3`) + `mtx_a` (`u32`: `pos_mtx | tex_mtx[0..4]`)
/// - Row 1 (`16..32`): `nrm0` (`vec3`) + `mtx_b` (`u32`: `tex_mtx[4..8] | corner << 24`)
/// - Row 2 (`32..48`): `color0`, `color1`, `xf_hdr_off`, `ext_off`
///   (`ext_off == 0` on 99%+ of draws; when non-zero, `ext_off - 1` is the base
///   `uvec4` word offset in `XfPool` storing 5 aux words: `nrm1`, `nrm2`, `uv23`,
///   `uv45`, `uv67`).
/// - Row 3 (`48..64`): `uv01` (`vec4`: `[s0, t0, s1, t1]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RawGpuVertex {
    /// Object-space vertex position `(x, y, z)`.
    pub pos: [f32; 3],
    /// Packed `pos_mtx` (bits 0..6) and `tex_mtx[0..4]` (bits 6..30).
    pub mtx_a: u32,
    /// Object-space primary normal `(nx, ny, nz)`.
    pub nrm0: [f32; 3],
    /// Packed `tex_mtx[4..8]` (bits 0..24) and optional line/point corner code (bits 24..27).
    pub mtx_b: u32,
    /// Unlit vertex color channel 0 packed as `r | (g << 8) | (b << 16) | (a << 24)`.
    pub color0: u32,
    /// Unlit vertex color channel 1 packed as `r | (g << 8) | (b << 16) | (a << 24)`.
    pub color1: u32,
    /// Per-vertex `uvec4` word offset into `XfPool` so draws with different XF
    /// matrices/lights still coalesce into one `vkCmdDrawIndexed`.
    pub xf_hdr_off: u32,
    /// `0` when vertex uses only `nrm0` and `uv0..1`, or `1 + base_word` into
    /// `XfPool` storing 5 `uvec4` words (`nrm1`, `nrm2`, `uv23`, `uv45`, `uv67`).
    pub ext_off: u32,
    /// Primary texture coordinates `[s0, t0, s1, t1]`.
    pub uv01: [f32; 4],
}

/// Bit 31 of [`RawGpuVertex::ext_off`]: when set, the `XfPool` extended block
/// holds 5 `uvec4` words (`nrm1`, `nrm2`, `uv23`, `uv45`, `uv67`); when clear
/// (with `ext_off != 0`), it holds only 2 `uvec4` words (`nrm1`, `nrm2`).
pub const EXT_OFF_HAS_UV_HI: u32 = 0x8000_0000;

const _: () = assert!(std::mem::size_of::<RawGpuVertex>() == 64);

/// Precompiled texture coordinate attribute descriptor for one active `VCD`
/// texcoord slot (`0..8`), avoiding per-vertex bitfield extraction and float
/// division in [`CpState::decode_vertex`] / [`CpState::decode_vertices_into`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CompiledTexAttr {
    /// Texcoord slot index (`0..8`).
    pub tex_idx: u8,
    /// Addressing mode (`NotPresent`, `Direct`, `Index8`, `Index16`).
    pub mode: VertexCompFormat,
    /// Component numeric format.
    pub fmt: ComponentFormat,
    /// Number of components (`1` = S, `2` = ST).
    pub comps: u8,
    /// Precomputed dequantization multiplier (`1.0 / (1 << frac)`).
    pub scale: f32,
    /// CP array table index (`4 + tex_idx`).
    pub array_idx: u8,
    /// Byte offset inside the packed FIFO vertex.
    pub byte_off: u8,
}

impl Default for CompiledTexAttr {
    fn default() -> Self {
        Self {
            tex_idx: 0,
            mode: VertexCompFormat::NotPresent,
            fmt: ComponentFormat::UByte,
            comps: 1,
            scale: 1.0,
            array_idx: 4,
            byte_off: 0,
        }
    }
}

/// Precompiled per-VAT vertex format layout derived from `VCD_LO`, `VCD_HI`,
/// and `vats[vat_idx]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CompiledVat {
    /// Packed FIFO vertex size in bytes.
    pub vertex_size: u32,
    /// 9-bit per-vertex matrix index presence mask (`bit 0 = pos, bits 1..=8 = tex0..7`).
    pub mtx_mask: u16,
    /// Byte offset of position inside the FIFO vertex.
    pub pos_off: u8,
    /// Position addressing mode.
    pub pos_mode: VertexCompFormat,
    /// Position component format.
    pub pos_fmt: ComponentFormat,
    /// Position component count (`2` or `3`).
    pub pos_comps: u8,
    /// Position dequantization scale.
    pub pos_scale: f32,
    /// Byte offset of normal inside the FIFO vertex.
    pub norm_off: u8,
    /// Normal addressing mode.
    pub norm_mode: VertexCompFormat,
    /// Normal component format.
    pub norm_fmt: ComponentFormat,
    /// Normal dequantization scale.
    pub norm_scale: f32,
    /// True when normal supplies full N/B/T tangent basis (3 vectors).
    pub norm_is_ntb: bool,
    /// True when indexed NTB uses three separate indices (`index3`).
    pub norm_index3: bool,
    /// Byte offsets of color 0 and color 1 inside the FIFO vertex.
    pub col_off: [u8; 2],
    /// Addressing modes of color 0 and color 1.
    pub col_mode: [VertexCompFormat; 2],
    /// Formats of color 0 and color 1.
    pub col_fmt: [ColorFormat; 2],
    /// True when vertices spill extended data (`nrm1`/`nrm2` or `tex2..7`) to `XfPool`.
    pub needs_ext: bool,
    /// Number of `uvec4` words spilled per vertex into `XfPool` (`0`, `2`, or `5`).
    pub ext_words: u8,
    /// Number of active entries in `active_tex`.
    pub active_tex_count: u8,
    /// Compact list of active texture coordinate descriptors.
    pub active_tex: [CompiledTexAttr; 8],
}

impl Default for CompiledVat {
    fn default() -> Self {
        Self::compile(0, 0, &Vat::default())
    }
}

impl CompiledVat {
    fn compile(vcd_lo: u32, vcd_hi: u32, vat: &Vat) -> Self {
        let mtx_mask = (vcd_lo & 0x1FF) as u16;
        let mut vertex_size = u32::from(mtx_mask).count_ones();

        // Position
        let pos_off = vertex_size as u8;
        let pos_mode = VertexCompFormat::from_bits(vcd_lo >> 9);
        let pos_fmt = vat.pos_format();
        let pos_comps: u8 = if vat.pos_is_xyz() { 3 } else { 2 };
        let pos_frac = if pos_fmt.is_byte() && !vat.byte_dequant() { 0 } else { vat.pos_frac() };
        let pos_scale =
            if pos_fmt == ComponentFormat::Float { 1.0 } else { 1.0 / (1u64 << pos_frac) as f32 };
        vertex_size += match pos_mode {
            VertexCompFormat::NotPresent => 0,
            VertexCompFormat::Direct => u32::from(pos_comps) * pos_fmt.byte_size(),
            VertexCompFormat::Index8 => 1,
            VertexCompFormat::Index16 => 2,
        };

        // Normal / NTB
        let norm_off = vertex_size as u8;
        let norm_mode = VertexCompFormat::from_bits(vcd_lo >> 11);
        let norm_fmt = vat.normal_format();
        let norm_scale = normal_scale(norm_fmt);
        let norm_is_ntb = vat.normal_is_ntb();
        let norm_index3 = vat.normal_index3();
        vertex_size += match norm_mode {
            VertexCompFormat::NotPresent => 0,
            VertexCompFormat::Direct => {
                let comps = if norm_is_ntb { 9 } else { 3 };
                comps * norm_fmt.byte_size()
            }
            VertexCompFormat::Index8 => {
                if norm_is_ntb && norm_index3 {
                    3
                } else {
                    1
                }
            }
            VertexCompFormat::Index16 => {
                if norm_is_ntb && norm_index3 {
                    6
                } else {
                    2
                }
            }
        };

        // Color 0 & 1
        let mut col_off = [0u8; 2];
        let mut col_mode = [VertexCompFormat::NotPresent; 2];
        let mut col_fmt = [ColorFormat::Rgb565; 2];
        for c in 0..2 {
            col_off[c] = vertex_size as u8;
            let mode = VertexCompFormat::from_bits(vcd_lo >> (13 + c * 2));
            let fmt = vat.color_format(c);
            col_mode[c] = mode;
            col_fmt[c] = fmt;
            vertex_size += match mode {
                VertexCompFormat::NotPresent => 0,
                VertexCompFormat::Direct => fmt.byte_size(),
                VertexCompFormat::Index8 => 1,
                VertexCompFormat::Index16 => 2,
            };
        }

        // TexCoords 0..7 (store only active slots in a compact list)
        let mut active_tex = [CompiledTexAttr::default(); 8];
        let mut active_tex_count = 0usize;
        let mut has_hi_tex = false;
        for t in 0..8 {
            let mode = VertexCompFormat::from_bits(vcd_hi >> (t * 2));
            if mode == VertexCompFormat::NotPresent {
                continue;
            }
            if t >= 2 {
                has_hi_tex = true;
            }
            let byte_off = vertex_size as u8;
            let fmt = vat.tex_format(t);
            let comps: u8 = if vat.tex_is_st(t) { 2 } else { 1 };
            let frac = if fmt.is_byte() && !vat.byte_dequant() { 0 } else { vat.tex_frac(t) };
            let scale =
                if fmt == ComponentFormat::Float { 1.0 } else { 1.0 / (1u64 << frac) as f32 };
            vertex_size += match mode {
                VertexCompFormat::NotPresent => 0,
                VertexCompFormat::Direct => u32::from(comps) * fmt.byte_size(),
                VertexCompFormat::Index8 => 1,
                VertexCompFormat::Index16 => 2,
            };
            active_tex[active_tex_count] = CompiledTexAttr {
                tex_idx: t as u8,
                mode,
                fmt,
                comps,
                scale,
                array_idx: 4 + t as u8,
                byte_off,
            };
            active_tex_count += 1;
        }
        let ext_words: u8 = if has_hi_tex {
            5
        } else if norm_is_ntb && norm_mode != VertexCompFormat::NotPresent {
            2
        } else {
            0
        };
        let needs_ext = ext_words != 0;

        Self {
            vertex_size,
            mtx_mask,
            pos_off,
            pos_mode,
            pos_fmt,
            pos_comps,
            pos_scale,
            norm_off,
            norm_mode,
            norm_fmt,
            norm_scale,
            norm_is_ntb,
            norm_index3,
            col_off,
            col_mode,
            col_fmt,
            needs_ext,
            ext_words,
            active_tex_count: active_tex_count as u8,
            active_tex,
        }
    }
}

/// Command Processor (CP) hardware state: MMIO FIFO registers and internal
/// `VCD`/`VAT`/array registers.
#[derive(Clone, Debug)]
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

    /// Derived precompiled `VCD`/`VAT` descriptors (not serialized; rebuilt on load/update).
    compiled_vats: [CompiledVat; 8],
}

impl PartialEq for CpState {
    fn eq(&self, other: &Self) -> bool {
        self.status == other.status
            && self.ctrl == other.ctrl
            && self.perf_select == other.perf_select
            && self.unk_0a == other.unk_0a
            && self.fifo_base == other.fifo_base
            && self.fifo_end == other.fifo_end
            && self.fifo_hi_watermark == other.fifo_hi_watermark
            && self.fifo_lo_watermark == other.fifo_lo_watermark
            && self.fifo_rw_distance == other.fifo_rw_distance
            && self.fifo_write_ptr == other.fifo_write_ptr
            && self.fifo_read_ptr == other.fifo_read_ptr
            && self.fifo_breakpoint == other.fifo_breakpoint
            && self.matrix_index_a == other.matrix_index_a
            && self.matrix_index_b == other.matrix_index_b
            && self.vcd_lo == other.vcd_lo
            && self.vcd_hi == other.vcd_hi
            && self.vats == other.vats
            && self.array_bases == other.array_bases
            && self.array_strides == other.array_strides
    }
}

impl Eq for CpState {}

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
            compiled_vats: [CompiledVat::default(); 8],
        }
    }
}

impl Stateful for CpState {
    fn state(&mut self, io: &mut StateIo) {
        self.status.state(io);
        self.ctrl.state(io);
        self.perf_select.state(io);
        self.unk_0a.state(io);
        self.fifo_base.state(io);
        self.fifo_end.state(io);
        self.fifo_hi_watermark.state(io);
        self.fifo_lo_watermark.state(io);
        self.fifo_rw_distance.state(io);
        self.fifo_write_ptr.state(io);
        self.fifo_read_ptr.state(io);
        self.fifo_breakpoint.state(io);
        self.matrix_index_a.state(io);
        self.matrix_index_b.state(io);
        self.vcd_lo.state(io);
        self.vcd_hi.state(io);
        self.vats.state(io);
        self.array_bases.state(io);
        self.array_strides.state(io);
        if io.loading() {
            self.recompile_all_vats();
        }
    }
}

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

    /// Advances the linked CP FIFO write pointer by `n_bursts` 32-byte WGP bursts
    /// in O(1), refreshing watermarks once at the end.
    pub fn notify_wgp_bursts(&mut self, n_bursts: usize) {
        if n_bursts == 0 || (self.ctrl & ctrl_bits::GP_LINK_ENABLE) == 0 {
            return;
        }
        let bytes = (n_bursts as u32).wrapping_mul(32);
        if self.fifo_write_ptr <= self.fifo_end {
            let avail_to_end = self.fifo_end.wrapping_sub(self.fifo_write_ptr);
            if bytes <= avail_to_end {
                self.fifo_write_ptr = self.fifo_write_ptr.wrapping_add(bytes) & CP_ADDR_MASK;
            } else if bytes == avail_to_end.wrapping_add(32) {
                self.fifo_write_ptr = self.fifo_base;
            } else {
                for _ in 0..n_bursts {
                    if self.fifo_write_ptr == self.fifo_end {
                        self.fifo_write_ptr = self.fifo_base;
                    } else {
                        self.fifo_write_ptr = self.fifo_write_ptr.wrapping_add(32) & CP_ADDR_MASK;
                    }
                }
            }
        } else {
            self.fifo_write_ptr = self.fifo_write_ptr.wrapping_add(bytes) & CP_ADDR_MASK;
        }
        self.fifo_rw_distance = self.fifo_rw_distance.wrapping_add(bytes);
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

    /// Rebuilds the precompiled descriptor for one `VAT` slot (`0..8`).
    #[inline]
    fn recompile_vat(&mut self, vat_idx: usize) {
        self.compiled_vats[vat_idx] =
            CompiledVat::compile(self.vcd_lo, self.vcd_hi, &self.vats[vat_idx]);
    }

    /// Rebuilds all eight precompiled `VAT` descriptors from current `VCD`/`VAT` registers.
    pub fn recompile_all_vats(&mut self) {
        for i in 0..8 {
            self.compiled_vats[i] = CompiledVat::compile(self.vcd_lo, self.vcd_hi, &self.vats[i]);
        }
    }

    /// Applies a `GX_LOAD_CP_REG` FIFO command (`0x08 <sub_cmd> <value_be32>`).
    pub fn load_cp_reg(&mut self, sub_cmd: u8, value: u32) {
        match sub_cmd & 0xF0 {
            0x30 => self.matrix_index_a = value,
            0x40 => self.matrix_index_b = value,
            0x50 => {
                let masked = value & 0x0001_FFFF;
                if self.vcd_lo != masked {
                    self.vcd_lo = masked;
                    self.recompile_all_vats();
                }
            }
            0x60 => {
                let masked = value & 0x0000_FFFF;
                if self.vcd_hi != masked {
                    self.vcd_hi = masked;
                    self.recompile_all_vats();
                }
            }
            0x70 => {
                let idx = (sub_cmd & 7) as usize;
                if self.vats[idx].g0 != value {
                    self.vats[idx].g0 = value;
                    self.recompile_vat(idx);
                }
            }
            0x80 => {
                let idx = (sub_cmd & 7) as usize;
                if self.vats[idx].g1 != value {
                    self.vats[idx].g1 = value;
                    self.recompile_vat(idx);
                }
            }
            0x90 => {
                let idx = (sub_cmd & 7) as usize;
                if self.vats[idx].g2 != value {
                    self.vats[idx].g2 = value;
                    self.recompile_vat(idx);
                }
            }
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

    /// Returns the exact byte size of one vertex in the FIFO stream for `vat_idx` (`0..7`).
    #[inline]
    #[must_use]
    pub const fn vertex_size(&self, vat_idx: u8) -> u32 {
        self.compiled_vats[(vat_idx & 7) as usize].vertex_size
    }

    /// Decodes a single vertex from `stream` (starting at `0`) using `vat_idx`
    /// and MEM1 `mem1` for any indexed attributes.
    #[must_use]
    pub fn decode_vertex(&self, stream: &[u8], vat_idx: u8, mem1: &[u8]) -> InputVertex {
        let compiled = &self.compiled_vats[(vat_idx & 7) as usize];
        let mut v = self.default_input_vertex();
        let mut cursor = 0usize;
        let _ = self.decode_vertex_into_compiled(stream, &mut cursor, compiled, mem1, &mut v);
        v
    }

    #[inline]
    fn default_input_vertex(&self) -> InputVertex {
        InputVertex {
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
        }
    }

    /// Decodes `count` tightly packed vertices from `stream` into `out` using
    /// the precompiled `VCD`/`VAT` descriptor for `vat_idx`, reusing `out`'s
    /// capacity with zero heap allocations.
    pub fn decode_vertices_into(
        &self,
        stream: &[u8],
        count: usize,
        vat_idx: u8,
        mem1: &[u8],
        out: &mut Vec<InputVertex>,
    ) {
        out.clear();
        if count == 0 {
            return;
        }
        let template = self.default_input_vertex();
        out.resize(count, template);

        let compiled = &self.compiled_vats[(vat_idx & 7) as usize];
        let mut cursor = 0usize;
        let mut written = 0usize;
        for _ in 0..count {
            let v = &mut out[written];
            *v = template;
            if self.decode_vertex_into_compiled(stream, &mut cursor, compiled, mem1, v) {
                written += 1;
            }
        }
        out.truncate(written);
    }

    /// Returns true if `vat_idx` uses extended per-vertex attributes (`NBT`
    /// tangent/binormal or texture coordinates `2..7`) that spill into the GPU `XfPool`.
    #[inline(always)]
    #[must_use]
    pub const fn vat_needs_ext(&self, vat_idx: u8) -> bool {
        self.compiled_vats[(vat_idx & 7) as usize].needs_ext
    }

    /// Returns the number of `uvec4` aux words spilled per vertex into `XfPool`
    /// (`0` = none, `2` = NTB normals only, `5` = `tex2..7` present).
    #[inline(always)]
    #[must_use]
    pub const fn vat_ext_words(&self, vat_idx: u8) -> usize {
        self.compiled_vats[(vat_idx & 7) as usize].ext_words as usize
    }

    /// Returns the 9-bit matrix-index override bitmask for `vat_idx` (`0` = no per-vertex
    /// matrix indices, so only `MATINDEX_A`/`MATINDEX_B` matrices are referenced).
    #[inline(always)]
    #[must_use]
    pub const fn vat_mtx_mask(&self, vat_idx: u8) -> u16 {
        self.compiled_vats[(vat_idx & 7) as usize].mtx_mask
    }

    /// Returns the precompiled `VCD`/`VAT` layout descriptor for `vat_idx` (`0..7`).
    #[inline(always)]
    #[must_use]
    pub const fn compiled_vat(&self, vat_idx: u8) -> &CompiledVat {
        &self.compiled_vats[(vat_idx & 7) as usize]
    }

    /// Returns a default [`RawGpuVertex`] populated with the current CP default
    /// matrix indices (`MATINDEX_A`/`MATINDEX_B`), default opaque black colors,
    /// and the GPU `XfPool` header offset `xf_hdr_offset`.
    #[inline]
    #[must_use]
    pub const fn default_raw_gpu_vertex(&self, xf_hdr_offset: u32) -> RawGpuVertex {
        RawGpuVertex {
            pos: [0.0; 3],
            mtx_a: self.matrix_index_a & 0x3FFF_FFFF,
            nrm0: [0.0; 3],
            mtx_b: self.matrix_index_b & 0x00FF_FFFF,
            color0: 0xFF00_0000,
            color1: 0xFF00_0000,
            xf_hdr_off: xf_hdr_offset,
            ext_off: 0,
            uv01: [0.0; 4],
        }
    }

    /// Decodes `count` tightly packed vertices from `stream` directly into
    /// [`RawGpuVertex`] entries appended to `out` (and optional extended aux
    /// words into `ext_pool`) in a single pass.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_vertices_raw(
        &self,
        stream: &[u8],
        count: usize,
        vat_idx: u8,
        xf_hdr_offset: u32,
        mem1: &[u8],
        out: &mut Vec<RawGpuVertex>,
        ext_pool: &mut Vec<[u32; 4]>,
    ) {
        if count == 0 {
            return;
        }
        let start_v = out.len();
        out.resize(start_v + count, RawGpuVertex::default());
        let ext_words = self.vat_ext_words(vat_idx);
        let start_e = ext_pool.len();
        if ext_words > 0 {
            ext_pool.resize(start_e + count * ext_words, [0; 4]);
        }
        let mut ext_written = 0usize;
        let written = self.decode_vertices_raw_slice(
            stream,
            count,
            vat_idx,
            xf_hdr_offset,
            mem1,
            &mut out[start_v..],
            &mut ext_pool[start_e..],
            start_e as u32,
            &mut ext_written,
        );
        out.truncate(start_v + written);
        ext_pool.truncate(start_e + ext_written);
    }

    /// Decodes up to `count.min(out.len())` tightly packed vertices from `stream`
    /// directly into the pre-allocated slice `out` (e.g. a persistently mapped
    /// Vulkan staging buffer), returning the number of vertices written.
    ///
    /// When `vat_needs_ext(vat_idx)` is true (`NBT` normals or `tex2..7`), 5
    /// `uvec4` aux words per vertex are written into `ext_pool[*ext_written..]`
    /// with `v.ext_off = ext_base_word + local_off + 1`, and `*ext_written` is
    /// incremented accordingly.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_vertices_raw_slice(
        &self,
        stream: &[u8],
        count: usize,
        vat_idx: u8,
        xf_hdr_offset: u32,
        mem1: &[u8],
        out: &mut [RawGpuVertex],
        ext_pool: &mut [[u32; 4]],
        ext_base_word: u32,
        ext_written: &mut usize,
    ) -> usize {
        let count = count.min(out.len());
        if count == 0 {
            return 0;
        }
        let out = &mut out[..count];

        let compiled = &self.compiled_vats[(vat_idx & 7) as usize];
        let mtx_mask = compiled.mtx_mask;
        let pos_mode = compiled.pos_mode;
        let pos_fmt = compiled.pos_fmt;
        let pos_comps = compiled.pos_comps;
        let pos_scale = compiled.pos_scale;
        let pos_base = self.array_bases[CpArray::Position as usize];
        let pos_stride = self.array_strides[CpArray::Position as usize];

        let norm_mode = compiled.norm_mode;
        let norm_fmt = compiled.norm_fmt;
        let norm_scale = compiled.norm_scale;
        let norm_is_ntb = compiled.norm_is_ntb;
        let norm_base = self.array_bases[CpArray::Normal as usize];
        let norm_stride = self.array_strides[CpArray::Normal as usize];

        let col0_mode = compiled.col_mode[0];
        let col0_fmt = compiled.col_fmt[0];
        let col0_base = self.array_bases[CpArray::Color0 as usize];
        let col0_stride = self.array_strides[CpArray::Color0 as usize];

        let col1_mode = compiled.col_mode[1];
        let col1_fmt = compiled.col_fmt[1];
        let col1_base = self.array_bases[CpArray::Color1 as usize];
        let col1_stride = self.array_strides[CpArray::Color1 as usize];

        let active_tex = &compiled.active_tex[..compiled.active_tex_count as usize];
        let needs_ext = compiled.needs_ext;

        // Fast zero-cursor, fixed-offset path for the dominant GameCube 3D mesh layouts:
        // optional PosMatIdx only, Index16 or Index8 XYZ position (S16 or F32), optional
        // non-NTB normal, optional Color0 (no Color1), and 0..=2 active 2D texcoords (`0..2`).
        let vtx_size = compiled.vertex_size as usize;
        if vtx_size > 0
            && !needs_ext
            && stream.len() >= count.saturating_mul(vtx_size)
            && mtx_mask <= 1
            && matches!(pos_mode, VertexCompFormat::Index16 | VertexCompFormat::Index8)
            && pos_comps == 3
            && matches!(pos_fmt, ComponentFormat::Short | ComponentFormat::Float)
            && col1_mode == VertexCompFormat::NotPresent
            && active_tex.len() <= 2
            && active_tex.iter().all(|t| t.comps == 2)
        {
            let pos_idx16 = pos_mode == VertexCompFormat::Index16;
            let pos_is_f32 = pos_fmt == ComponentFormat::Float;
            let has_pos_mtx = mtx_mask == 1;
            let written = match (pos_idx16, pos_is_f32, has_pos_mtx) {
                (true, true, false) => self.decode_raw_fast_idx::<true, true, false>(
                    stream,
                    compiled,
                    xf_hdr_offset,
                    mem1,
                    out,
                ),
                (true, true, true) => self.decode_raw_fast_idx::<true, true, true>(
                    stream,
                    compiled,
                    xf_hdr_offset,
                    mem1,
                    out,
                ),
                (true, false, false) => self.decode_raw_fast_idx::<true, false, false>(
                    stream,
                    compiled,
                    xf_hdr_offset,
                    mem1,
                    out,
                ),
                (true, false, true) => self.decode_raw_fast_idx::<true, false, true>(
                    stream,
                    compiled,
                    xf_hdr_offset,
                    mem1,
                    out,
                ),
                (false, true, false) => self.decode_raw_fast_idx::<false, true, false>(
                    stream,
                    compiled,
                    xf_hdr_offset,
                    mem1,
                    out,
                ),
                (false, true, true) => self.decode_raw_fast_idx::<false, true, true>(
                    stream,
                    compiled,
                    xf_hdr_offset,
                    mem1,
                    out,
                ),
                (false, false, false) => self.decode_raw_fast_idx::<false, false, false>(
                    stream,
                    compiled,
                    xf_hdr_offset,
                    mem1,
                    out,
                ),
                (false, false, true) => self.decode_raw_fast_idx::<false, false, true>(
                    stream,
                    compiled,
                    xf_hdr_offset,
                    mem1,
                    out,
                ),
            };
            return written;
        }

        // Fast zero-cursor fixed-offset path for Direct 3D vertex streams (e.g. WGP
        // `psq_st` immediate-mode geometry): optional PosMatIdx, Direct XYZ (Float/Short),
        // optional non-NTB normal, optional Color0 (no Color1), and 0..=2 2D texcoords.
        if vtx_size > 0
            && !needs_ext
            && stream.len() >= count.saturating_mul(vtx_size)
            && mtx_mask <= 1
            && pos_mode == VertexCompFormat::Direct
            && pos_comps == 3
            && matches!(pos_fmt, ComponentFormat::Float | ComponentFormat::Short)
            && col1_mode == VertexCompFormat::NotPresent
            && active_tex.len() <= 2
            && active_tex.iter().all(|t| t.comps == 2)
        {
            return match (pos_fmt == ComponentFormat::Float, mtx_mask == 1) {
                (true, false) => self.decode_raw_fast_direct::<true, false>(
                    stream,
                    compiled,
                    xf_hdr_offset,
                    mem1,
                    out,
                ),
                (true, true) => self.decode_raw_fast_direct::<true, true>(
                    stream,
                    compiled,
                    xf_hdr_offset,
                    mem1,
                    out,
                ),
                (false, false) => self.decode_raw_fast_direct::<false, false>(
                    stream,
                    compiled,
                    xf_hdr_offset,
                    mem1,
                    out,
                ),
                (false, true) => self.decode_raw_fast_direct::<false, true>(
                    stream,
                    compiled,
                    xf_hdr_offset,
                    mem1,
                    out,
                ),
            };
        }

        // Fast zero-cursor fixed-offset path for bump-mapped NTB indexed 3D meshes
        // (e.g. Rogue Leader terrain/ships): optional PosMatIdx, Index8/16 XYZ (Short/Float),
        // NTB normal (3 vectors), optional Color0, and 0..=2 2D texcoords (`0..2`).
        if vtx_size > 0
            && norm_is_ntb
            && stream.len() >= count.saturating_mul(vtx_size)
            && mtx_mask <= 1
            && matches!(pos_mode, VertexCompFormat::Index16 | VertexCompFormat::Index8)
            && pos_comps == 3
            && matches!(pos_fmt, ComponentFormat::Short | ComponentFormat::Float)
            && col1_mode == VertexCompFormat::NotPresent
            && active_tex.len() <= 2
            && active_tex.iter().all(|t| t.tex_idx < 2 && t.comps == 2)
        {
            let pos_idx16 = pos_mode == VertexCompFormat::Index16;
            let pos_is_f32 = pos_fmt == ComponentFormat::Float;
            return match (pos_idx16, pos_is_f32) {
                (true, true) => self.decode_raw_fast_ntb::<true, true>(
                    stream,
                    compiled,
                    xf_hdr_offset,
                    mem1,
                    out,
                    ext_pool,
                    ext_base_word,
                    ext_written,
                ),
                (true, false) => self.decode_raw_fast_ntb::<true, false>(
                    stream,
                    compiled,
                    xf_hdr_offset,
                    mem1,
                    out,
                    ext_pool,
                    ext_base_word,
                    ext_written,
                ),
                (false, true) => self.decode_raw_fast_ntb::<false, true>(
                    stream,
                    compiled,
                    xf_hdr_offset,
                    mem1,
                    out,
                    ext_pool,
                    ext_base_word,
                    ext_written,
                ),
                (false, false) => self.decode_raw_fast_ntb::<false, false>(
                    stream,
                    compiled,
                    xf_hdr_offset,
                    mem1,
                    out,
                    ext_pool,
                    ext_base_word,
                    ext_written,
                ),
            };
        }

        // Fast 64-byte path for other non-ext layouts (Direct/Index8/Index16 pos, 2D/3D,
        // any pos format, optional tex matrix indices, optional Color0/Color1, tex0..1).
        if !needs_ext {
            let base_mtx_a = self.matrix_index_a & 0x3FFF_FFFF;
            let base_mtx_b = self.matrix_index_b & 0x00FF_FFFF;
            let t0 = active_tex.first().copied();
            let t1 = active_tex.get(1).copied();
            let (t0_base, t0_stride) = t0.map_or((0, 0), |t| {
                (self.array_bases[t.array_idx as usize], self.array_strides[t.array_idx as usize])
            });
            let (t1_base, t1_stride) = t1.map_or((0, 0), |t| {
                (self.array_bases[t.array_idx as usize], self.array_strides[t.array_idx as usize])
            });
            let mut cursor = 0usize;
            let mut written = 0usize;
            for _ in 0..count {
                let vtx_start = cursor;
                let mut mtx_a = base_mtx_a;
                let mut mtx_b = base_mtx_b;
                if mtx_mask != 0 {
                    if (mtx_mask & 1) != 0 {
                        let m = u32::from(read_u8(stream, &mut cursor) & 0x3F);
                        mtx_a = (mtx_a & !0x3F) | m;
                    }
                    let mut tex_bits = mtx_mask >> 1;
                    while tex_bits != 0 {
                        let i = tex_bits.trailing_zeros() as usize;
                        let m = u32::from(read_u8(stream, &mut cursor) & 0x3F);
                        if i < 4 {
                            let sh = 6 + i * 6;
                            mtx_a = (mtx_a & !(0x3F << sh)) | (m << sh);
                        } else {
                            let sh = (i - 4) * 6;
                            mtx_b = (mtx_b & !(0x3F << sh)) | (m << sh);
                        }
                        tex_bits &= tex_bits - 1;
                    }
                }

                let pos = match pos_mode {
                    VertexCompFormat::NotPresent => [0.0; 3],
                    VertexCompFormat::Direct => {
                        if pos_comps == 3 {
                            read_vec3_scaled(stream, &mut cursor, pos_fmt, pos_scale)
                        } else {
                            let xy = read_vec2_scaled(stream, &mut cursor, pos_fmt, pos_scale);
                            [xy[0], xy[1], 0.0]
                        }
                    }
                    VertexCompFormat::Index8 | VertexCompFormat::Index16 => {
                        let idx = read_index(stream, &mut cursor, pos_mode);
                        let sentinel =
                            if pos_mode == VertexCompFormat::Index8 { 0xFF } else { 0xFFFF };
                        if idx == sentinel {
                            cursor = vtx_start + vtx_size;
                            continue;
                        }
                        let mut off = pos_base.wrapping_add(idx.wrapping_mul(pos_stride)) as usize;
                        if pos_comps == 3 {
                            read_vec3_scaled(mem1, &mut off, pos_fmt, pos_scale)
                        } else {
                            let xy = read_vec2_scaled(mem1, &mut off, pos_fmt, pos_scale);
                            [xy[0], xy[1], 0.0]
                        }
                    }
                };

                let nrm0 = match norm_mode {
                    VertexCompFormat::NotPresent => [0.0; 3],
                    VertexCompFormat::Direct => {
                        read_vec3_scaled(stream, &mut cursor, norm_fmt, norm_scale)
                    }
                    VertexCompFormat::Index8 | VertexCompFormat::Index16 => {
                        let idx = read_index(stream, &mut cursor, norm_mode);
                        let mut off =
                            norm_base.wrapping_add(idx.wrapping_mul(norm_stride)) as usize;
                        read_vec3_scaled(mem1, &mut off, norm_fmt, norm_scale)
                    }
                };

                let color0 = match col0_mode {
                    VertexCompFormat::NotPresent => 0xFF00_0000,
                    VertexCompFormat::Direct => {
                        u32::from_le_bytes(read_color(stream, &mut cursor, col0_fmt))
                    }
                    VertexCompFormat::Index8 | VertexCompFormat::Index16 => {
                        let idx = read_index(stream, &mut cursor, col0_mode);
                        let mut off =
                            col0_base.wrapping_add(idx.wrapping_mul(col0_stride)) as usize;
                        u32::from_le_bytes(read_color(mem1, &mut off, col0_fmt))
                    }
                };
                let color1 = match col1_mode {
                    VertexCompFormat::NotPresent => 0xFF00_0000,
                    VertexCompFormat::Direct => {
                        u32::from_le_bytes(read_color(stream, &mut cursor, col1_fmt))
                    }
                    VertexCompFormat::Index8 | VertexCompFormat::Index16 => {
                        let idx = read_index(stream, &mut cursor, col1_mode);
                        let mut off =
                            col1_base.wrapping_add(idx.wrapping_mul(col1_stride)) as usize;
                        u32::from_le_bytes(read_color(mem1, &mut off, col1_fmt))
                    }
                };

                let mut uv01 = [0.0f32; 4];
                if let Some(tc) = t0 {
                    let lane = (tc.tex_idx as usize) * 2;
                    match tc.mode {
                        VertexCompFormat::NotPresent => {}
                        VertexCompFormat::Direct => {
                            if tc.comps == 2 {
                                let st = read_vec2_scaled(stream, &mut cursor, tc.fmt, tc.scale);
                                uv01[lane] = st[0];
                                uv01[lane + 1] = st[1];
                            } else {
                                uv01[lane] = read_component(stream, &mut cursor, tc.fmt) * tc.scale;
                            }
                        }
                        VertexCompFormat::Index8 | VertexCompFormat::Index16 => {
                            let idx = read_index(stream, &mut cursor, tc.mode);
                            let mut off =
                                t0_base.wrapping_add(idx.wrapping_mul(t0_stride)) as usize;
                            if tc.comps == 2 {
                                let st = read_vec2_scaled(mem1, &mut off, tc.fmt, tc.scale);
                                uv01[lane] = st[0];
                                uv01[lane + 1] = st[1];
                            } else {
                                uv01[lane] = read_component(mem1, &mut off, tc.fmt) * tc.scale;
                            }
                        }
                    }
                }
                if let Some(tc) = t1 {
                    let lane = (tc.tex_idx as usize) * 2;
                    match tc.mode {
                        VertexCompFormat::NotPresent => {}
                        VertexCompFormat::Direct => {
                            if tc.comps == 2 {
                                let st = read_vec2_scaled(stream, &mut cursor, tc.fmt, tc.scale);
                                uv01[lane] = st[0];
                                uv01[lane + 1] = st[1];
                            } else {
                                uv01[lane] = read_component(stream, &mut cursor, tc.fmt) * tc.scale;
                            }
                        }
                        VertexCompFormat::Index8 | VertexCompFormat::Index16 => {
                            let idx = read_index(stream, &mut cursor, tc.mode);
                            let mut off =
                                t1_base.wrapping_add(idx.wrapping_mul(t1_stride)) as usize;
                            if tc.comps == 2 {
                                let st = read_vec2_scaled(mem1, &mut off, tc.fmt, tc.scale);
                                uv01[lane] = st[0];
                                uv01[lane + 1] = st[1];
                            } else {
                                uv01[lane] = read_component(mem1, &mut off, tc.fmt) * tc.scale;
                            }
                        }
                    }
                }

                out[written] = RawGpuVertex {
                    pos,
                    mtx_a,
                    nrm0,
                    mtx_b,
                    color0,
                    color1,
                    xf_hdr_off: xf_hdr_offset,
                    ext_off: 0,
                    uv01,
                };
                written += 1;
            }
            return written;
        }

        // Extended path (`NBT` tangent/binormal or `tex2..7`): writes 64-byte base
        // vertex plus 5 `uvec4` aux words into `ext_pool`.
        let template = self.default_raw_gpu_vertex(xf_hdr_offset);
        let mut cursor = 0usize;
        let mut written = 0usize;
        for _ in 0..count {
            let vtx_start = cursor;
            let mut v = template;
            let mut nrm1 = [0.0f32; 3];
            let mut nrm2 = [0.0f32; 3];
            let mut uv_hi = [[0.0f32; 4]; 3];

            if mtx_mask != 0 {
                if (mtx_mask & 1) != 0 {
                    let m = u32::from(read_u8(stream, &mut cursor) & 0x3F);
                    v.mtx_a = (v.mtx_a & !0x3F) | m;
                }
                let mut tex_bits = mtx_mask >> 1;
                while tex_bits != 0 {
                    let i = tex_bits.trailing_zeros() as usize;
                    let m = u32::from(read_u8(stream, &mut cursor) & 0x3F);
                    if i < 4 {
                        let sh = 6 + i * 6;
                        v.mtx_a = (v.mtx_a & !(0x3F << sh)) | (m << sh);
                    } else {
                        let sh = (i - 4) * 6;
                        v.mtx_b = (v.mtx_b & !(0x3F << sh)) | (m << sh);
                    }
                    tex_bits &= tex_bits - 1;
                }
            }

            // Position
            match pos_mode {
                VertexCompFormat::NotPresent => {}
                VertexCompFormat::Direct => {
                    if pos_comps == 3 {
                        v.pos = read_vec3_scaled(stream, &mut cursor, pos_fmt, pos_scale);
                    } else {
                        let xy = read_vec2_scaled(stream, &mut cursor, pos_fmt, pos_scale);
                        v.pos[0] = xy[0];
                        v.pos[1] = xy[1];
                    }
                }
                VertexCompFormat::Index8 | VertexCompFormat::Index16 => {
                    let idx = read_index(stream, &mut cursor, pos_mode);
                    let sentinel = if pos_mode == VertexCompFormat::Index8 { 0xFF } else { 0xFFFF };
                    if idx == sentinel {
                        cursor = vtx_start + vtx_size;
                        continue;
                    }
                    let mut off = pos_base.wrapping_add(idx.wrapping_mul(pos_stride)) as usize;
                    if pos_comps == 3 {
                        v.pos = read_vec3_scaled(mem1, &mut off, pos_fmt, pos_scale);
                    } else {
                        let xy = read_vec2_scaled(mem1, &mut off, pos_fmt, pos_scale);
                        v.pos[0] = xy[0];
                        v.pos[1] = xy[1];
                    }
                }
            }

            // Normal / NTB
            if norm_mode != VertexCompFormat::NotPresent {
                if norm_is_ntb {
                    self.decode_ntb_normal_raw(
                        stream,
                        &mut cursor,
                        compiled,
                        mem1,
                        &mut v.nrm0,
                        &mut nrm1,
                        &mut nrm2,
                    );
                } else {
                    match norm_mode {
                        VertexCompFormat::Direct => {
                            v.nrm0 = read_vec3_scaled(stream, &mut cursor, norm_fmt, norm_scale);
                        }
                        VertexCompFormat::Index8 | VertexCompFormat::Index16 => {
                            let idx = read_index(stream, &mut cursor, norm_mode);
                            let mut off =
                                norm_base.wrapping_add(idx.wrapping_mul(norm_stride)) as usize;
                            v.nrm0 = read_vec3_scaled(mem1, &mut off, norm_fmt, norm_scale);
                        }
                        VertexCompFormat::NotPresent => {}
                    }
                }
            }

            // Colors 0 & 1
            match col0_mode {
                VertexCompFormat::NotPresent => {}
                VertexCompFormat::Direct => {
                    v.color0 = u32::from_le_bytes(read_color(stream, &mut cursor, col0_fmt));
                }
                VertexCompFormat::Index8 | VertexCompFormat::Index16 => {
                    let idx = read_index(stream, &mut cursor, col0_mode);
                    let mut off = col0_base.wrapping_add(idx.wrapping_mul(col0_stride)) as usize;
                    v.color0 = u32::from_le_bytes(read_color(mem1, &mut off, col0_fmt));
                }
            }
            match col1_mode {
                VertexCompFormat::NotPresent => {}
                VertexCompFormat::Direct => {
                    v.color1 = u32::from_le_bytes(read_color(stream, &mut cursor, col1_fmt));
                }
                VertexCompFormat::Index8 | VertexCompFormat::Index16 => {
                    let idx = read_index(stream, &mut cursor, col1_mode);
                    let mut off = col1_base.wrapping_add(idx.wrapping_mul(col1_stride)) as usize;
                    v.color1 = u32::from_le_bytes(read_color(mem1, &mut off, col1_fmt));
                }
            }

            // Active TexCoords (`0..2` into `v.uv01`, `2..8` into `uv_hi`)
            for tc in active_tex {
                let st = match tc.mode {
                    VertexCompFormat::NotPresent => [0.0, 0.0],
                    VertexCompFormat::Direct => {
                        if tc.comps == 2 {
                            read_vec2_scaled(stream, &mut cursor, tc.fmt, tc.scale)
                        } else {
                            [read_component(stream, &mut cursor, tc.fmt) * tc.scale, 0.0]
                        }
                    }
                    VertexCompFormat::Index8 | VertexCompFormat::Index16 => {
                        let idx = read_index(stream, &mut cursor, tc.mode);
                        let mut off = self.array_addr_raw(tc.array_idx as usize, idx);
                        if tc.comps == 2 {
                            read_vec2_scaled(mem1, &mut off, tc.fmt, tc.scale)
                        } else {
                            [read_component(mem1, &mut off, tc.fmt) * tc.scale, 0.0]
                        }
                    }
                };
                if tc.tex_idx < 2 {
                    let lane = (tc.tex_idx as usize) * 2;
                    v.uv01[lane] = st[0];
                    v.uv01[lane + 1] = st[1];
                } else {
                    let pair = &mut uv_hi[((tc.tex_idx - 2) >> 1) as usize];
                    let lane = ((tc.tex_idx & 1) as usize) * 2;
                    pair[lane] = st[0];
                    pair[lane + 1] = st[1];
                }
            }

            let local_word = *ext_written;
            if compiled.ext_words == 2 {
                if local_word + 2 <= ext_pool.len() {
                    ext_pool[local_word] =
                        [nrm1[0].to_bits(), nrm1[1].to_bits(), nrm1[2].to_bits(), 0];
                    ext_pool[local_word + 1] =
                        [nrm2[0].to_bits(), nrm2[1].to_bits(), nrm2[2].to_bits(), 0];
                    *ext_written = local_word + 2;
                    v.ext_off = ext_base_word + (local_word as u32) + 1;
                }
            } else if local_word + 5 <= ext_pool.len() {
                ext_pool[local_word] = [nrm1[0].to_bits(), nrm1[1].to_bits(), nrm1[2].to_bits(), 0];
                ext_pool[local_word + 1] =
                    [nrm2[0].to_bits(), nrm2[1].to_bits(), nrm2[2].to_bits(), 0];
                ext_pool[local_word + 2] = [
                    uv_hi[0][0].to_bits(),
                    uv_hi[0][1].to_bits(),
                    uv_hi[0][2].to_bits(),
                    uv_hi[0][3].to_bits(),
                ];
                ext_pool[local_word + 3] = [
                    uv_hi[1][0].to_bits(),
                    uv_hi[1][1].to_bits(),
                    uv_hi[1][2].to_bits(),
                    uv_hi[1][3].to_bits(),
                ];
                ext_pool[local_word + 4] = [
                    uv_hi[2][0].to_bits(),
                    uv_hi[2][1].to_bits(),
                    uv_hi[2][2].to_bits(),
                    uv_hi[2][3].to_bits(),
                ];
                *ext_written = local_word + 5;
                v.ext_off = (ext_base_word + (local_word as u32) + 1) | EXT_OFF_HAS_UV_HI;
            }
            out[written] = v;
            written += 1;
        }
        written
    }

    #[inline(always)]
    fn decode_raw_fast_idx<
        const POS_IDX16: bool,
        const POS_IS_F32: bool,
        const HAS_POS_MTX: bool,
    >(
        &self,
        stream: &[u8],
        compiled: &CompiledVat,
        xf_hdr_offset: u32,
        mem1: &[u8],
        out: &mut [RawGpuVertex],
    ) -> usize {
        let vtx_size = compiled.vertex_size as usize;
        let base_mtx_a = self.matrix_index_a & 0x3FFF_FFFF;
        let base_mtx_b = self.matrix_index_b & 0x00FF_FFFF;

        let pos_off = usize::from(compiled.pos_off);
        let pos_scale = compiled.pos_scale;
        let pos_base = self.array_bases[CpArray::Position as usize];
        let pos_stride = self.array_strides[CpArray::Position as usize];

        let norm_off = usize::from(compiled.norm_off);
        let norm_mode = compiled.norm_mode;
        let norm_fmt = compiled.norm_fmt;
        let norm_scale = compiled.norm_scale;
        let norm_base = self.array_bases[CpArray::Normal as usize];
        let norm_stride = self.array_strides[CpArray::Normal as usize];

        let col0_off = usize::from(compiled.col_off[0]);
        let col0_mode = compiled.col_mode[0];
        let col0_fmt = compiled.col_fmt[0];
        let col0_base = self.array_bases[CpArray::Color0 as usize];
        let col0_stride = self.array_strides[CpArray::Color0 as usize];

        let active_tex = &compiled.active_tex[..compiled.active_tex_count as usize];
        let t0 = active_tex.first().copied();
        let t1 = active_tex.get(1).copied();
        let (t0_base, t0_stride) = t0.map_or((0, 0), |t| {
            (self.array_bases[t.array_idx as usize], self.array_strides[t.array_idx as usize])
        });
        let (t1_base, t1_stride) = t1.map_or((0, 0), |t| {
            (self.array_bases[t.array_idx as usize], self.array_strides[t.array_idx as usize])
        });

        let mut written = 0usize;
        for chunk in stream.chunks_exact(vtx_size).take(out.len()) {
            let mtx_a = if HAS_POS_MTX {
                (base_mtx_a & !0x3F) | u32::from(chunk[0] & 0x3F)
            } else {
                base_mtx_a
            };

            let pos_idx = if POS_IDX16 {
                u32::from(u16::from_be_bytes([chunk[pos_off], chunk[pos_off + 1]]))
            } else {
                u32::from(chunk[pos_off])
            };
            if (POS_IDX16 && pos_idx == 0xFFFF) || (!POS_IDX16 && pos_idx == 0xFF) {
                continue;
            }
            let pos_addr = pos_base.wrapping_add(pos_idx.wrapping_mul(pos_stride)) as usize;
            let pos = if POS_IS_F32 {
                if let Some(s) = mem1.get(pos_addr..pos_addr + 12) {
                    [
                        f32::from_bits(u32::from_be_bytes([s[0], s[1], s[2], s[3]])),
                        f32::from_bits(u32::from_be_bytes([s[4], s[5], s[6], s[7]])),
                        f32::from_bits(u32::from_be_bytes([s[8], s[9], s[10], s[11]])),
                    ]
                } else {
                    let mut off = pos_addr;
                    read_vec3_scaled(mem1, &mut off, ComponentFormat::Float, 1.0)
                }
            } else if let Some(s) = mem1.get(pos_addr..pos_addr + 6) {
                [
                    f32::from(i16::from_be_bytes([s[0], s[1]])) * pos_scale,
                    f32::from(i16::from_be_bytes([s[2], s[3]])) * pos_scale,
                    f32::from(i16::from_be_bytes([s[4], s[5]])) * pos_scale,
                ]
            } else {
                let mut off = pos_addr;
                read_vec3_scaled(mem1, &mut off, ComponentFormat::Short, pos_scale)
            };

            let nrm0 = match norm_mode {
                VertexCompFormat::NotPresent => [0.0; 3],
                VertexCompFormat::Index16 => {
                    let idx = u32::from(u16::from_be_bytes([chunk[norm_off], chunk[norm_off + 1]]));
                    let mut off = norm_base.wrapping_add(idx.wrapping_mul(norm_stride)) as usize;
                    read_vec3_scaled(mem1, &mut off, norm_fmt, norm_scale)
                }
                VertexCompFormat::Index8 => {
                    let idx = u32::from(chunk[norm_off]);
                    let mut off = norm_base.wrapping_add(idx.wrapping_mul(norm_stride)) as usize;
                    read_vec3_scaled(mem1, &mut off, norm_fmt, norm_scale)
                }
                VertexCompFormat::Direct => {
                    let mut off = norm_off;
                    read_vec3_scaled(chunk, &mut off, norm_fmt, norm_scale)
                }
            };

            let color0 = match col0_mode {
                VertexCompFormat::NotPresent => 0xFF00_0000,
                VertexCompFormat::Index16 => {
                    let idx = u32::from(u16::from_be_bytes([chunk[col0_off], chunk[col0_off + 1]]));
                    let mut off = col0_base.wrapping_add(idx.wrapping_mul(col0_stride)) as usize;
                    u32::from_le_bytes(read_color(mem1, &mut off, col0_fmt))
                }
                VertexCompFormat::Index8 => {
                    let idx = u32::from(chunk[col0_off]);
                    let mut off = col0_base.wrapping_add(idx.wrapping_mul(col0_stride)) as usize;
                    u32::from_le_bytes(read_color(mem1, &mut off, col0_fmt))
                }
                VertexCompFormat::Direct => {
                    let mut off = col0_off;
                    u32::from_le_bytes(read_color(chunk, &mut off, col0_fmt))
                }
            };

            let mut uv01 = [0.0f32; 4];
            if let Some(tc) = t0 {
                let toff = usize::from(tc.byte_off);
                let st = match tc.mode {
                    VertexCompFormat::Index16 => {
                        let idx = u32::from(u16::from_be_bytes([chunk[toff], chunk[toff + 1]]));
                        let mut off = t0_base.wrapping_add(idx.wrapping_mul(t0_stride)) as usize;
                        read_vec2_scaled(mem1, &mut off, tc.fmt, tc.scale)
                    }
                    VertexCompFormat::Index8 => {
                        let idx = u32::from(chunk[toff]);
                        let mut off = t0_base.wrapping_add(idx.wrapping_mul(t0_stride)) as usize;
                        read_vec2_scaled(mem1, &mut off, tc.fmt, tc.scale)
                    }
                    VertexCompFormat::Direct => {
                        let mut off = toff;
                        read_vec2_scaled(chunk, &mut off, tc.fmt, tc.scale)
                    }
                    VertexCompFormat::NotPresent => [0.0, 0.0],
                };
                let lane = (tc.tex_idx as usize) * 2;
                uv01[lane] = st[0];
                uv01[lane + 1] = st[1];
            }
            if let Some(tc) = t1 {
                let toff = usize::from(tc.byte_off);
                let st = match tc.mode {
                    VertexCompFormat::Index16 => {
                        let idx = u32::from(u16::from_be_bytes([chunk[toff], chunk[toff + 1]]));
                        let mut off = t1_base.wrapping_add(idx.wrapping_mul(t1_stride)) as usize;
                        read_vec2_scaled(mem1, &mut off, tc.fmt, tc.scale)
                    }
                    VertexCompFormat::Index8 => {
                        let idx = u32::from(chunk[toff]);
                        let mut off = t1_base.wrapping_add(idx.wrapping_mul(t1_stride)) as usize;
                        read_vec2_scaled(mem1, &mut off, tc.fmt, tc.scale)
                    }
                    VertexCompFormat::Direct => {
                        let mut off = toff;
                        read_vec2_scaled(chunk, &mut off, tc.fmt, tc.scale)
                    }
                    VertexCompFormat::NotPresent => [0.0, 0.0],
                };
                let lane = (tc.tex_idx as usize) * 2;
                uv01[lane] = st[0];
                uv01[lane + 1] = st[1];
            }

            out[written] = RawGpuVertex {
                pos,
                mtx_a,
                nrm0,
                mtx_b: base_mtx_b,
                color0,
                color1: 0xFF00_0000,
                xf_hdr_off: xf_hdr_offset,
                ext_off: 0,
                uv01,
            };
            written += 1;
        }
        written
    }

    #[inline(always)]
    fn decode_raw_fast_direct<const POS_IS_F32: bool, const HAS_POS_MTX: bool>(
        &self,
        stream: &[u8],
        compiled: &CompiledVat,
        xf_hdr_offset: u32,
        mem1: &[u8],
        out: &mut [RawGpuVertex],
    ) -> usize {
        let vtx_size = compiled.vertex_size as usize;
        let base_mtx_a = self.matrix_index_a & 0x3FFF_FFFF;
        let base_mtx_b = self.matrix_index_b & 0x00FF_FFFF;

        let pos_off = usize::from(compiled.pos_off);
        let pos_scale = compiled.pos_scale;

        let norm_off = usize::from(compiled.norm_off);
        let norm_mode = compiled.norm_mode;
        let norm_fmt = compiled.norm_fmt;
        let norm_scale = compiled.norm_scale;
        let norm_base = self.array_bases[CpArray::Normal as usize];
        let norm_stride = self.array_strides[CpArray::Normal as usize];

        let col0_off = usize::from(compiled.col_off[0]);
        let col0_mode = compiled.col_mode[0];
        let col0_fmt = compiled.col_fmt[0];
        let col0_base = self.array_bases[CpArray::Color0 as usize];
        let col0_stride = self.array_strides[CpArray::Color0 as usize];

        let active_tex = &compiled.active_tex[..compiled.active_tex_count as usize];
        let t0 = active_tex.first().copied();
        let t1 = active_tex.get(1).copied();
        let (t0_base, t0_stride) = t0.map_or((0, 0), |t| {
            (self.array_bases[t.array_idx as usize], self.array_strides[t.array_idx as usize])
        });
        let (t1_base, t1_stride) = t1.map_or((0, 0), |t| {
            (self.array_bases[t.array_idx as usize], self.array_strides[t.array_idx as usize])
        });

        let mut written = 0usize;
        for chunk in stream.chunks_exact(vtx_size).take(out.len()) {
            let mtx_a = if HAS_POS_MTX {
                (base_mtx_a & !0x3F) | u32::from(chunk[0] & 0x3F)
            } else {
                base_mtx_a
            };

            let pos = if POS_IS_F32 {
                let s = &chunk[pos_off..pos_off + 12];
                [
                    f32::from_bits(u32::from_be_bytes([s[0], s[1], s[2], s[3]])),
                    f32::from_bits(u32::from_be_bytes([s[4], s[5], s[6], s[7]])),
                    f32::from_bits(u32::from_be_bytes([s[8], s[9], s[10], s[11]])),
                ]
            } else {
                let s = &chunk[pos_off..pos_off + 6];
                [
                    f32::from(i16::from_be_bytes([s[0], s[1]])) * pos_scale,
                    f32::from(i16::from_be_bytes([s[2], s[3]])) * pos_scale,
                    f32::from(i16::from_be_bytes([s[4], s[5]])) * pos_scale,
                ]
            };

            let nrm0 = match norm_mode {
                VertexCompFormat::NotPresent => [0.0; 3],
                VertexCompFormat::Direct => {
                    let mut off = norm_off;
                    read_vec3_scaled(chunk, &mut off, norm_fmt, norm_scale)
                }
                VertexCompFormat::Index16 => {
                    let idx = u32::from(u16::from_be_bytes([chunk[norm_off], chunk[norm_off + 1]]));
                    let mut off = norm_base.wrapping_add(idx.wrapping_mul(norm_stride)) as usize;
                    read_vec3_scaled(mem1, &mut off, norm_fmt, norm_scale)
                }
                VertexCompFormat::Index8 => {
                    let idx = u32::from(chunk[norm_off]);
                    let mut off = norm_base.wrapping_add(idx.wrapping_mul(norm_stride)) as usize;
                    read_vec3_scaled(mem1, &mut off, norm_fmt, norm_scale)
                }
            };

            let color0 = match col0_mode {
                VertexCompFormat::NotPresent => 0xFF00_0000,
                VertexCompFormat::Direct => {
                    if col0_fmt == ColorFormat::Rgba8888 {
                        u32::from_le_bytes([
                            chunk[col0_off],
                            chunk[col0_off + 1],
                            chunk[col0_off + 2],
                            chunk[col0_off + 3],
                        ])
                    } else {
                        let mut off = col0_off;
                        u32::from_le_bytes(read_color(chunk, &mut off, col0_fmt))
                    }
                }
                VertexCompFormat::Index16 => {
                    let idx = u32::from(u16::from_be_bytes([chunk[col0_off], chunk[col0_off + 1]]));
                    let mut off = col0_base.wrapping_add(idx.wrapping_mul(col0_stride)) as usize;
                    u32::from_le_bytes(read_color(mem1, &mut off, col0_fmt))
                }
                VertexCompFormat::Index8 => {
                    let idx = u32::from(chunk[col0_off]);
                    let mut off = col0_base.wrapping_add(idx.wrapping_mul(col0_stride)) as usize;
                    u32::from_le_bytes(read_color(mem1, &mut off, col0_fmt))
                }
            };

            let mut uv01 = [0.0f32; 4];
            if let Some(tc) = t0 {
                let toff = usize::from(tc.byte_off);
                let st = match tc.mode {
                    VertexCompFormat::Direct => match tc.fmt {
                        ComponentFormat::Float => {
                            let s = &chunk[toff..toff + 8];
                            [
                                f32::from_bits(u32::from_be_bytes([s[0], s[1], s[2], s[3]])),
                                f32::from_bits(u32::from_be_bytes([s[4], s[5], s[6], s[7]])),
                            ]
                        }
                        ComponentFormat::Short => {
                            let s = &chunk[toff..toff + 4];
                            [
                                f32::from(i16::from_be_bytes([s[0], s[1]])) * tc.scale,
                                f32::from(i16::from_be_bytes([s[2], s[3]])) * tc.scale,
                            ]
                        }
                        _ => {
                            let mut off = toff;
                            read_vec2_scaled(chunk, &mut off, tc.fmt, tc.scale)
                        }
                    },
                    VertexCompFormat::Index16 => {
                        let idx = u32::from(u16::from_be_bytes([chunk[toff], chunk[toff + 1]]));
                        let mut off = t0_base.wrapping_add(idx.wrapping_mul(t0_stride)) as usize;
                        read_vec2_scaled(mem1, &mut off, tc.fmt, tc.scale)
                    }
                    VertexCompFormat::Index8 => {
                        let idx = u32::from(chunk[toff]);
                        let mut off = t0_base.wrapping_add(idx.wrapping_mul(t0_stride)) as usize;
                        read_vec2_scaled(mem1, &mut off, tc.fmt, tc.scale)
                    }
                    VertexCompFormat::NotPresent => [0.0, 0.0],
                };
                let lane = (tc.tex_idx as usize) * 2;
                uv01[lane] = st[0];
                uv01[lane + 1] = st[1];
            }
            if let Some(tc) = t1 {
                let toff = usize::from(tc.byte_off);
                let st = match tc.mode {
                    VertexCompFormat::Direct => match tc.fmt {
                        ComponentFormat::Float => {
                            let s = &chunk[toff..toff + 8];
                            [
                                f32::from_bits(u32::from_be_bytes([s[0], s[1], s[2], s[3]])),
                                f32::from_bits(u32::from_be_bytes([s[4], s[5], s[6], s[7]])),
                            ]
                        }
                        ComponentFormat::Short => {
                            let s = &chunk[toff..toff + 4];
                            [
                                f32::from(i16::from_be_bytes([s[0], s[1]])) * tc.scale,
                                f32::from(i16::from_be_bytes([s[2], s[3]])) * tc.scale,
                            ]
                        }
                        _ => {
                            let mut off = toff;
                            read_vec2_scaled(chunk, &mut off, tc.fmt, tc.scale)
                        }
                    },
                    VertexCompFormat::Index16 => {
                        let idx = u32::from(u16::from_be_bytes([chunk[toff], chunk[toff + 1]]));
                        let mut off = t1_base.wrapping_add(idx.wrapping_mul(t1_stride)) as usize;
                        read_vec2_scaled(mem1, &mut off, tc.fmt, tc.scale)
                    }
                    VertexCompFormat::Index8 => {
                        let idx = u32::from(chunk[toff]);
                        let mut off = t1_base.wrapping_add(idx.wrapping_mul(t1_stride)) as usize;
                        read_vec2_scaled(mem1, &mut off, tc.fmt, tc.scale)
                    }
                    VertexCompFormat::NotPresent => [0.0, 0.0],
                };
                let lane = (tc.tex_idx as usize) * 2;
                uv01[lane] = st[0];
                uv01[lane + 1] = st[1];
            }

            out[written] = RawGpuVertex {
                pos,
                mtx_a,
                nrm0,
                mtx_b: base_mtx_b,
                color0,
                color1: 0xFF00_0000,
                xf_hdr_off: xf_hdr_offset,
                ext_off: 0,
                uv01,
            };
            written += 1;
        }
        written
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_raw_fast_ntb<const POS_IDX16: bool, const POS_IS_F32: bool>(
        &self,
        stream: &[u8],
        compiled: &CompiledVat,
        xf_hdr_offset: u32,
        mem1: &[u8],
        out: &mut [RawGpuVertex],
        ext_pool: &mut [[u32; 4]],
        ext_base_word: u32,
        ext_written: &mut usize,
    ) -> usize {
        let vtx_size = compiled.vertex_size as usize;
        let has_pos_mtx = compiled.mtx_mask == 1;
        let base_mtx_a = self.matrix_index_a & 0x3FFF_FFFF;
        let base_mtx_b = self.matrix_index_b & 0x00FF_FFFF;

        let pos_off = usize::from(compiled.pos_off);
        let pos_scale = compiled.pos_scale;
        let pos_base = self.array_bases[CpArray::Position as usize];
        let pos_stride = self.array_strides[CpArray::Position as usize];

        let norm_off = usize::from(compiled.norm_off);
        let norm_mode = compiled.norm_mode;
        let norm_fmt = compiled.norm_fmt;
        let norm_scale = compiled.norm_scale;
        let norm_index3 = compiled.norm_index3;
        let norm_base = self.array_bases[CpArray::Normal as usize];
        let norm_stride = self.array_strides[CpArray::Normal as usize];
        let norm_elem = norm_fmt.byte_size() as usize;
        let col0_off = usize::from(compiled.col_off[0]);
        let col0_mode = compiled.col_mode[0];
        let col0_fmt = compiled.col_fmt[0];
        let col0_base = self.array_bases[CpArray::Color0 as usize];
        let col0_stride = self.array_strides[CpArray::Color0 as usize];

        let active_tex = &compiled.active_tex[..compiled.active_tex_count as usize];
        let t0 = active_tex.first().copied();
        let t1 = active_tex.get(1).copied();
        let (t0_base, t0_stride) = t0.map_or((0, 0), |t| {
            (self.array_bases[t.array_idx as usize], self.array_strides[t.array_idx as usize])
        });
        let (t1_base, t1_stride) = t1.map_or((0, 0), |t| {
            (self.array_bases[t.array_idx as usize], self.array_strides[t.array_idx as usize])
        });

        let mut written = 0usize;
        for chunk in stream.chunks_exact(vtx_size).take(out.len()) {
            let mtx_a = if has_pos_mtx {
                (base_mtx_a & !0x3F) | u32::from(chunk[0] & 0x3F)
            } else {
                base_mtx_a
            };

            let pos_idx = if POS_IDX16 {
                u32::from(u16::from_be_bytes([chunk[pos_off], chunk[pos_off + 1]]))
            } else {
                u32::from(chunk[pos_off])
            };
            if (POS_IDX16 && pos_idx == 0xFFFF) || (!POS_IDX16 && pos_idx == 0xFF) {
                continue;
            }
            let pos_addr = pos_base.wrapping_add(pos_idx.wrapping_mul(pos_stride)) as usize;
            let pos = if POS_IS_F32 {
                if let Some(s) = mem1.get(pos_addr..pos_addr + 12) {
                    [
                        f32::from_bits(u32::from_be_bytes([s[0], s[1], s[2], s[3]])),
                        f32::from_bits(u32::from_be_bytes([s[4], s[5], s[6], s[7]])),
                        f32::from_bits(u32::from_be_bytes([s[8], s[9], s[10], s[11]])),
                    ]
                } else {
                    let mut off = pos_addr;
                    read_vec3_scaled(mem1, &mut off, ComponentFormat::Float, 1.0)
                }
            } else if let Some(s) = mem1.get(pos_addr..pos_addr + 6) {
                [
                    f32::from(i16::from_be_bytes([s[0], s[1]])) * pos_scale,
                    f32::from(i16::from_be_bytes([s[2], s[3]])) * pos_scale,
                    f32::from(i16::from_be_bytes([s[4], s[5]])) * pos_scale,
                ]
            } else {
                let mut off = pos_addr;
                read_vec3_scaled(mem1, &mut off, ComponentFormat::Short, pos_scale)
            };

            let mut nrm0 = [0.0f32; 3];
            let mut nrm1 = [0.0f32; 3];
            let mut nrm2 = [0.0f32; 3];
            if norm_index3
                && matches!(norm_mode, VertexCompFormat::Index8 | VertexCompFormat::Index16)
            {
                let (idx0, idx1, idx2) = if norm_mode == VertexCompFormat::Index16 {
                    let s = &chunk[norm_off..norm_off + 6];
                    (
                        u32::from(u16::from_be_bytes([s[0], s[1]])),
                        u32::from(u16::from_be_bytes([s[2], s[3]])),
                        u32::from(u16::from_be_bytes([s[4], s[5]])),
                    )
                } else {
                    let s = &chunk[norm_off..norm_off + 3];
                    (u32::from(s[0]), u32::from(s[1]), u32::from(s[2]))
                };
                let mut off0 = norm_base.wrapping_add(idx0.wrapping_mul(norm_stride)) as usize;
                let mut off1 = (norm_base.wrapping_add(idx1.wrapping_mul(norm_stride)) as usize)
                    + 3 * norm_elem;
                let mut off2 = (norm_base.wrapping_add(idx2.wrapping_mul(norm_stride)) as usize)
                    + 6 * norm_elem;
                match norm_fmt {
                    ComponentFormat::Byte => {
                        if let Some(s) = mem1.get(off0..off0 + 3) {
                            nrm0 = [
                                f32::from(s[0] as i8) * norm_scale,
                                f32::from(s[1] as i8) * norm_scale,
                                f32::from(s[2] as i8) * norm_scale,
                            ];
                        } else {
                            nrm0 = read_vec3_scaled(mem1, &mut off0, norm_fmt, norm_scale);
                        }
                        if let Some(s) = mem1.get(off1..off1 + 3) {
                            nrm1 = [
                                f32::from(s[0] as i8) * norm_scale,
                                f32::from(s[1] as i8) * norm_scale,
                                f32::from(s[2] as i8) * norm_scale,
                            ];
                        } else {
                            nrm1 = read_vec3_scaled(mem1, &mut off1, norm_fmt, norm_scale);
                        }
                        if let Some(s) = mem1.get(off2..off2 + 3) {
                            nrm2 = [
                                f32::from(s[0] as i8) * norm_scale,
                                f32::from(s[1] as i8) * norm_scale,
                                f32::from(s[2] as i8) * norm_scale,
                            ];
                        } else {
                            nrm2 = read_vec3_scaled(mem1, &mut off2, norm_fmt, norm_scale);
                        }
                    }
                    ComponentFormat::Short => {
                        if let Some(s) = mem1.get(off0..off0 + 6) {
                            nrm0 = [
                                f32::from(i16::from_be_bytes([s[0], s[1]])) * norm_scale,
                                f32::from(i16::from_be_bytes([s[2], s[3]])) * norm_scale,
                                f32::from(i16::from_be_bytes([s[4], s[5]])) * norm_scale,
                            ];
                        } else {
                            nrm0 = read_vec3_scaled(mem1, &mut off0, norm_fmt, norm_scale);
                        }
                        if let Some(s) = mem1.get(off1..off1 + 6) {
                            nrm1 = [
                                f32::from(i16::from_be_bytes([s[0], s[1]])) * norm_scale,
                                f32::from(i16::from_be_bytes([s[2], s[3]])) * norm_scale,
                                f32::from(i16::from_be_bytes([s[4], s[5]])) * norm_scale,
                            ];
                        } else {
                            nrm1 = read_vec3_scaled(mem1, &mut off1, norm_fmt, norm_scale);
                        }
                        if let Some(s) = mem1.get(off2..off2 + 6) {
                            nrm2 = [
                                f32::from(i16::from_be_bytes([s[0], s[1]])) * norm_scale,
                                f32::from(i16::from_be_bytes([s[2], s[3]])) * norm_scale,
                                f32::from(i16::from_be_bytes([s[4], s[5]])) * norm_scale,
                            ];
                        } else {
                            nrm2 = read_vec3_scaled(mem1, &mut off2, norm_fmt, norm_scale);
                        }
                    }
                    _ => {
                        nrm0 = read_vec3_scaled(mem1, &mut off0, norm_fmt, norm_scale);
                        nrm1 = read_vec3_scaled(mem1, &mut off1, norm_fmt, norm_scale);
                        nrm2 = read_vec3_scaled(mem1, &mut off2, norm_fmt, norm_scale);
                    }
                }
            } else {
                let mut n_cur = norm_off;
                self.decode_ntb_normal_raw(
                    chunk, &mut n_cur, compiled, mem1, &mut nrm0, &mut nrm1, &mut nrm2,
                );
            }

            let color0 = match col0_mode {
                VertexCompFormat::NotPresent => 0xFF00_0000,
                VertexCompFormat::Index16 => {
                    let idx = u32::from(u16::from_be_bytes([chunk[col0_off], chunk[col0_off + 1]]));
                    let mut off = col0_base.wrapping_add(idx.wrapping_mul(col0_stride)) as usize;
                    u32::from_le_bytes(read_color(mem1, &mut off, col0_fmt))
                }
                VertexCompFormat::Index8 => {
                    let idx = u32::from(chunk[col0_off]);
                    let mut off = col0_base.wrapping_add(idx.wrapping_mul(col0_stride)) as usize;
                    u32::from_le_bytes(read_color(mem1, &mut off, col0_fmt))
                }
                VertexCompFormat::Direct => {
                    let mut off = col0_off;
                    u32::from_le_bytes(read_color(chunk, &mut off, col0_fmt))
                }
            };

            let mut uv01 = [0.0f32; 4];
            if let Some(tc) = t0 {
                let toff = usize::from(tc.byte_off);
                let st = match tc.mode {
                    VertexCompFormat::Index16 => {
                        let idx = u32::from(u16::from_be_bytes([chunk[toff], chunk[toff + 1]]));
                        let mut off = t0_base.wrapping_add(idx.wrapping_mul(t0_stride)) as usize;
                        read_vec2_scaled(mem1, &mut off, tc.fmt, tc.scale)
                    }
                    VertexCompFormat::Index8 => {
                        let idx = u32::from(chunk[toff]);
                        let mut off = t0_base.wrapping_add(idx.wrapping_mul(t0_stride)) as usize;
                        read_vec2_scaled(mem1, &mut off, tc.fmt, tc.scale)
                    }
                    VertexCompFormat::Direct => {
                        let mut off = toff;
                        read_vec2_scaled(chunk, &mut off, tc.fmt, tc.scale)
                    }
                    VertexCompFormat::NotPresent => [0.0, 0.0],
                };
                let lane = (tc.tex_idx as usize) * 2;
                uv01[lane] = st[0];
                uv01[lane + 1] = st[1];
            }
            if let Some(tc) = t1 {
                let toff = usize::from(tc.byte_off);
                let st = match tc.mode {
                    VertexCompFormat::Index16 => {
                        let idx = u32::from(u16::from_be_bytes([chunk[toff], chunk[toff + 1]]));
                        let mut off = t1_base.wrapping_add(idx.wrapping_mul(t1_stride)) as usize;
                        read_vec2_scaled(mem1, &mut off, tc.fmt, tc.scale)
                    }
                    VertexCompFormat::Index8 => {
                        let idx = u32::from(chunk[toff]);
                        let mut off = t1_base.wrapping_add(idx.wrapping_mul(t1_stride)) as usize;
                        read_vec2_scaled(mem1, &mut off, tc.fmt, tc.scale)
                    }
                    VertexCompFormat::Direct => {
                        let mut off = toff;
                        read_vec2_scaled(chunk, &mut off, tc.fmt, tc.scale)
                    }
                    VertexCompFormat::NotPresent => [0.0, 0.0],
                };
                let lane = (tc.tex_idx as usize) * 2;
                uv01[lane] = st[0];
                uv01[lane + 1] = st[1];
            }

            let local_word = *ext_written;
            let ext_off = if local_word + 2 <= ext_pool.len() {
                ext_pool[local_word] = [nrm1[0].to_bits(), nrm1[1].to_bits(), nrm1[2].to_bits(), 0];
                ext_pool[local_word + 1] =
                    [nrm2[0].to_bits(), nrm2[1].to_bits(), nrm2[2].to_bits(), 0];
                *ext_written = local_word + 2;
                ext_base_word + (local_word as u32) + 1
            } else {
                0
            };

            out[written] = RawGpuVertex {
                pos,
                mtx_a,
                nrm0,
                mtx_b: base_mtx_b,
                color0,
                color1: 0xFF00_0000,
                xf_hdr_off: xf_hdr_offset,
                ext_off,
                uv01,
            };
            written += 1;
        }
        written
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn decode_ntb_normal_raw(
        &self,
        stream: &[u8],
        cursor: &mut usize,
        compiled: &CompiledVat,
        mem1: &[u8],
        nrm0: &mut [f32; 3],
        nrm1: &mut [f32; 3],
        nrm2: &mut [f32; 3],
    ) {
        let fmt = compiled.norm_fmt;
        let scale = compiled.norm_scale;
        let decode_9 = |src: &[u8],
                        off: &mut usize,
                        n0: &mut [f32; 3],
                        n1: &mut [f32; 3],
                        n2: &mut [f32; 3]| {
            let p = *off;
            match fmt {
                ComponentFormat::Byte => {
                    if let Some(s) = src.get(p..p + 9) {
                        *off = p + 9;
                        *n0 = [
                            f32::from(s[0] as i8) * scale,
                            f32::from(s[1] as i8) * scale,
                            f32::from(s[2] as i8) * scale,
                        ];
                        *n1 = [
                            f32::from(s[3] as i8) * scale,
                            f32::from(s[4] as i8) * scale,
                            f32::from(s[5] as i8) * scale,
                        ];
                        *n2 = [
                            f32::from(s[6] as i8) * scale,
                            f32::from(s[7] as i8) * scale,
                            f32::from(s[8] as i8) * scale,
                        ];
                        return;
                    }
                }
                ComponentFormat::Short => {
                    if let Some(s) = src.get(p..p + 18) {
                        *off = p + 18;
                        *n0 = [
                            f32::from(i16::from_be_bytes([s[0], s[1]])) * scale,
                            f32::from(i16::from_be_bytes([s[2], s[3]])) * scale,
                            f32::from(i16::from_be_bytes([s[4], s[5]])) * scale,
                        ];
                        *n1 = [
                            f32::from(i16::from_be_bytes([s[6], s[7]])) * scale,
                            f32::from(i16::from_be_bytes([s[8], s[9]])) * scale,
                            f32::from(i16::from_be_bytes([s[10], s[11]])) * scale,
                        ];
                        *n2 = [
                            f32::from(i16::from_be_bytes([s[12], s[13]])) * scale,
                            f32::from(i16::from_be_bytes([s[14], s[15]])) * scale,
                            f32::from(i16::from_be_bytes([s[16], s[17]])) * scale,
                        ];
                        return;
                    }
                }
                ComponentFormat::Float => {
                    if let Some(s) = src.get(p..p + 36) {
                        *off = p + 36;
                        *n0 = [
                            f32::from_bits(u32::from_be_bytes([s[0], s[1], s[2], s[3]])),
                            f32::from_bits(u32::from_be_bytes([s[4], s[5], s[6], s[7]])),
                            f32::from_bits(u32::from_be_bytes([s[8], s[9], s[10], s[11]])),
                        ];
                        *n1 = [
                            f32::from_bits(u32::from_be_bytes([s[12], s[13], s[14], s[15]])),
                            f32::from_bits(u32::from_be_bytes([s[16], s[17], s[18], s[19]])),
                            f32::from_bits(u32::from_be_bytes([s[20], s[21], s[22], s[23]])),
                        ];
                        *n2 = [
                            f32::from_bits(u32::from_be_bytes([s[24], s[25], s[26], s[27]])),
                            f32::from_bits(u32::from_be_bytes([s[28], s[29], s[30], s[31]])),
                            f32::from_bits(u32::from_be_bytes([s[32], s[33], s[34], s[35]])),
                        ];
                        return;
                    }
                }
                _ => {}
            }
            *n0 = read_vec3_scaled(src, off, fmt, scale);
            *n1 = read_vec3_scaled(src, off, fmt, scale);
            *n2 = read_vec3_scaled(src, off, fmt, scale);
        };
        match compiled.norm_mode {
            VertexCompFormat::Direct => {
                decode_9(stream, cursor, nrm0, nrm1, nrm2);
            }
            VertexCompFormat::Index8 | VertexCompFormat::Index16 => {
                let norm_base = self.array_bases[CpArray::Normal as usize];
                let norm_stride = self.array_strides[CpArray::Normal as usize];
                if compiled.norm_index3 {
                    let elem = fmt.byte_size() as usize;
                    let idx0 = read_index(stream, cursor, compiled.norm_mode);
                    let mut off0 = norm_base.wrapping_add(idx0.wrapping_mul(norm_stride)) as usize;
                    *nrm0 = read_vec3_scaled(mem1, &mut off0, fmt, scale);
                    let idx1 = read_index(stream, cursor, compiled.norm_mode);
                    let mut off1 = (norm_base.wrapping_add(idx1.wrapping_mul(norm_stride))
                        as usize)
                        + 3 * elem;
                    *nrm1 = read_vec3_scaled(mem1, &mut off1, fmt, scale);
                    let idx2 = read_index(stream, cursor, compiled.norm_mode);
                    let mut off2 = (norm_base.wrapping_add(idx2.wrapping_mul(norm_stride))
                        as usize)
                        + 6 * elem;
                    *nrm2 = read_vec3_scaled(mem1, &mut off2, fmt, scale);
                } else {
                    let idx = read_index(stream, cursor, compiled.norm_mode);
                    let mut off = norm_base.wrapping_add(idx.wrapping_mul(norm_stride)) as usize;
                    decode_9(mem1, &mut off, nrm0, nrm1, nrm2);
                }
            }
            VertexCompFormat::NotPresent => {}
        }
    }

    #[inline(always)]
    fn decode_vertex_into_compiled(
        &self,
        stream: &[u8],
        cursor: &mut usize,
        compiled: &CompiledVat,
        mem1: &[u8],
        v: &mut InputVertex,
    ) -> bool {
        let start_cursor = *cursor;
        // Matrix indices (fast-path skip when no per-vertex matrix indices exist)
        let mtx_mask = compiled.mtx_mask;
        if mtx_mask != 0 {
            if (mtx_mask & 1) != 0 {
                v.pos_mtx = read_u8(stream, cursor) & 0x3F;
            }
            let mut tex_bits = mtx_mask >> 1;
            while tex_bits != 0 {
                let i = tex_bits.trailing_zeros() as usize;
                v.tex_mtx[i] = read_u8(stream, cursor) & 0x3F;
                tex_bits &= tex_bits - 1;
            }
        }

        // Position
        match compiled.pos_mode {
            VertexCompFormat::NotPresent => {}
            VertexCompFormat::Direct => {
                if compiled.pos_comps == 3 {
                    v.position =
                        read_vec3_scaled(stream, cursor, compiled.pos_fmt, compiled.pos_scale);
                } else {
                    let xy = read_vec2_scaled(stream, cursor, compiled.pos_fmt, compiled.pos_scale);
                    v.position[0] = xy[0];
                    v.position[1] = xy[1];
                }
            }
            VertexCompFormat::Index8 | VertexCompFormat::Index16 => {
                let idx = read_index(stream, cursor, compiled.pos_mode);
                let sentinel =
                    if compiled.pos_mode == VertexCompFormat::Index8 { 0xFF } else { 0xFFFF };
                if idx == sentinel {
                    *cursor = start_cursor + compiled.vertex_size as usize;
                    return false;
                }
                let mut off = self.array_addr(CpArray::Position, idx);
                if compiled.pos_comps == 3 {
                    v.position =
                        read_vec3_scaled(mem1, &mut off, compiled.pos_fmt, compiled.pos_scale);
                } else {
                    let xy = read_vec2_scaled(mem1, &mut off, compiled.pos_fmt, compiled.pos_scale);
                    v.position[0] = xy[0];
                    v.position[1] = xy[1];
                }
            }
        }

        // Normal / NTB (outline rare NTB path so single-normal stays compact and inlined)
        if compiled.norm_mode != VertexCompFormat::NotPresent {
            if compiled.norm_is_ntb {
                self.decode_ntb_normal(stream, cursor, compiled, mem1, v);
            } else {
                match compiled.norm_mode {
                    VertexCompFormat::Direct => {
                        v.normal[0] = read_vec3_scaled(
                            stream,
                            cursor,
                            compiled.norm_fmt,
                            compiled.norm_scale,
                        );
                    }
                    VertexCompFormat::Index8 | VertexCompFormat::Index16 => {
                        let idx = read_index(stream, cursor, compiled.norm_mode);
                        let mut off = self.array_addr(CpArray::Normal, idx);
                        v.normal[0] = read_vec3_scaled(
                            mem1,
                            &mut off,
                            compiled.norm_fmt,
                            compiled.norm_scale,
                        );
                    }
                    VertexCompFormat::NotPresent => {}
                }
            }
        }

        // Colors 0 & 1
        match compiled.col_mode[0] {
            VertexCompFormat::NotPresent => {}
            VertexCompFormat::Direct => {
                v.color[0] = read_color(stream, cursor, compiled.col_fmt[0]);
            }
            VertexCompFormat::Index8 | VertexCompFormat::Index16 => {
                let idx = read_index(stream, cursor, compiled.col_mode[0]);
                let mut off = self.array_addr(CpArray::Color0, idx);
                v.color[0] = read_color(mem1, &mut off, compiled.col_fmt[0]);
            }
        }
        match compiled.col_mode[1] {
            VertexCompFormat::NotPresent => {}
            VertexCompFormat::Direct => {
                v.color[1] = read_color(stream, cursor, compiled.col_fmt[1]);
            }
            VertexCompFormat::Index8 | VertexCompFormat::Index16 => {
                let idx = read_index(stream, cursor, compiled.col_mode[1]);
                let mut off = self.array_addr(CpArray::Color1, idx);
                v.color[1] = read_color(mem1, &mut off, compiled.col_fmt[1]);
            }
        }

        // Active TexCoords only
        let active_tex = &compiled.active_tex[..compiled.active_tex_count as usize];
        for tc in active_tex {
            let slot = &mut v.tex_coords[tc.tex_idx as usize];
            match tc.mode {
                VertexCompFormat::NotPresent => {}
                VertexCompFormat::Direct => {
                    if tc.comps == 2 {
                        *slot = read_vec2_scaled(stream, cursor, tc.fmt, tc.scale);
                    } else {
                        slot[0] = read_component(stream, cursor, tc.fmt) * tc.scale;
                    }
                }
                VertexCompFormat::Index8 | VertexCompFormat::Index16 => {
                    let idx = read_index(stream, cursor, tc.mode);
                    let mut off = self.array_addr_raw(tc.array_idx as usize, idx);
                    if tc.comps == 2 {
                        *slot = read_vec2_scaled(mem1, &mut off, tc.fmt, tc.scale);
                    } else {
                        slot[0] = read_component(mem1, &mut off, tc.fmt) * tc.scale;
                    }
                }
            }
        }
        true
    }

    #[cold]
    #[inline(never)]
    fn decode_ntb_normal(
        &self,
        stream: &[u8],
        cursor: &mut usize,
        compiled: &CompiledVat,
        mem1: &[u8],
        v: &mut InputVertex,
    ) {
        match compiled.norm_mode {
            VertexCompFormat::Direct => {
                for vec in &mut v.normal {
                    *vec = read_vec3_scaled(stream, cursor, compiled.norm_fmt, compiled.norm_scale);
                }
            }
            VertexCompFormat::Index8 | VertexCompFormat::Index16 => {
                if compiled.norm_index3 {
                    let elem = compiled.norm_fmt.byte_size() as usize;
                    for (n, vec) in v.normal.iter_mut().enumerate() {
                        let idx = read_index(stream, cursor, compiled.norm_mode);
                        let mut off = self.array_addr(CpArray::Normal, idx) + n * 3 * elem;
                        *vec = read_vec3_scaled(
                            mem1,
                            &mut off,
                            compiled.norm_fmt,
                            compiled.norm_scale,
                        );
                    }
                } else {
                    let idx = read_index(stream, cursor, compiled.norm_mode);
                    let mut off = self.array_addr(CpArray::Normal, idx);
                    for vec in &mut v.normal {
                        *vec = read_vec3_scaled(
                            mem1,
                            &mut off,
                            compiled.norm_fmt,
                            compiled.norm_scale,
                        );
                    }
                }
            }
            VertexCompFormat::NotPresent => {}
        }
    }

    /// Computes physical byte address in MEM1 for `array[index]`.
    #[inline]
    #[must_use]
    pub const fn array_addr(&self, array: CpArray, index: u32) -> usize {
        self.array_addr_raw(array as usize, index)
    }

    #[inline]
    const fn array_addr_raw(&self, array_idx: usize, index: u32) -> usize {
        self.array_bases[array_idx].wrapping_add(index.wrapping_mul(self.array_strides[array_idx]))
            as usize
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

#[inline(always)]
fn read_u8(buf: &[u8], pos: &mut usize) -> u8 {
    let val = buf.get(*pos).copied().unwrap_or(0);
    *pos += 1;
    val
}

#[inline(always)]
fn read_u16_be(buf: &[u8], pos: &mut usize) -> u16 {
    let p = *pos;
    if let Some(s) = buf.get(p..p + 2) {
        *pos = p + 2;
        u16::from_be_bytes([s[0], s[1]])
    } else {
        let b0 = read_u8(buf, pos);
        let b1 = read_u8(buf, pos);
        u16::from_be_bytes([b0, b1])
    }
}

#[inline(always)]
fn read_u32_be(buf: &[u8], pos: &mut usize) -> u32 {
    let p = *pos;
    if let Some(s) = buf.get(p..p + 4) {
        *pos = p + 4;
        u32::from_be_bytes([s[0], s[1], s[2], s[3]])
    } else {
        let b0 = read_u8(buf, pos);
        let b1 = read_u8(buf, pos);
        let b2 = read_u8(buf, pos);
        let b3 = read_u8(buf, pos);
        u32::from_be_bytes([b0, b1, b2, b3])
    }
}

#[inline(always)]
fn read_index(buf: &[u8], pos: &mut usize, mode: VertexCompFormat) -> u32 {
    match mode {
        VertexCompFormat::Index8 => u32::from(read_u8(buf, pos)),
        VertexCompFormat::Index16 => u32::from(read_u16_be(buf, pos)),
        _ => 0,
    }
}

#[inline(always)]
fn read_component(buf: &[u8], pos: &mut usize, fmt: ComponentFormat) -> f32 {
    match fmt {
        ComponentFormat::UByte => f32::from(read_u8(buf, pos)),
        ComponentFormat::Byte => f32::from(read_u8(buf, pos) as i8),
        ComponentFormat::UShort => f32::from(read_u16_be(buf, pos)),
        ComponentFormat::Short => f32::from(read_u16_be(buf, pos) as i16),
        ComponentFormat::Float => f32::from_bits(read_u32_be(buf, pos)),
    }
}

#[inline(always)]
fn read_vec2_scaled(buf: &[u8], pos: &mut usize, fmt: ComponentFormat, scale: f32) -> [f32; 2] {
    let p = *pos;
    match fmt {
        ComponentFormat::Short => {
            if let Some(s) = buf.get(p..p + 4) {
                *pos = p + 4;
                return [
                    f32::from(i16::from_be_bytes([s[0], s[1]])) * scale,
                    f32::from(i16::from_be_bytes([s[2], s[3]])) * scale,
                ];
            }
        }
        ComponentFormat::Float => {
            if let Some(s) = buf.get(p..p + 8) {
                *pos = p + 8;
                return [
                    f32::from_bits(u32::from_be_bytes([s[0], s[1], s[2], s[3]])) * scale,
                    f32::from_bits(u32::from_be_bytes([s[4], s[5], s[6], s[7]])) * scale,
                ];
            }
        }
        ComponentFormat::UShort => {
            if let Some(s) = buf.get(p..p + 4) {
                *pos = p + 4;
                return [
                    f32::from(u16::from_be_bytes([s[0], s[1]])) * scale,
                    f32::from(u16::from_be_bytes([s[2], s[3]])) * scale,
                ];
            }
        }
        ComponentFormat::Byte => {
            if let Some(s) = buf.get(p..p + 2) {
                *pos = p + 2;
                return [f32::from(s[0] as i8) * scale, f32::from(s[1] as i8) * scale];
            }
        }
        ComponentFormat::UByte => {
            if let Some(s) = buf.get(p..p + 2) {
                *pos = p + 2;
                return [f32::from(s[0]) * scale, f32::from(s[1]) * scale];
            }
        }
    }
    [read_component(buf, pos, fmt) * scale, read_component(buf, pos, fmt) * scale]
}

#[inline(always)]
fn read_vec3_scaled(buf: &[u8], pos: &mut usize, fmt: ComponentFormat, scale: f32) -> [f32; 3] {
    let p = *pos;
    match fmt {
        ComponentFormat::Short => {
            if let Some(s) = buf.get(p..p + 6) {
                *pos = p + 6;
                return [
                    f32::from(i16::from_be_bytes([s[0], s[1]])) * scale,
                    f32::from(i16::from_be_bytes([s[2], s[3]])) * scale,
                    f32::from(i16::from_be_bytes([s[4], s[5]])) * scale,
                ];
            }
        }
        ComponentFormat::Float => {
            if let Some(s) = buf.get(p..p + 12) {
                *pos = p + 12;
                return [
                    f32::from_bits(u32::from_be_bytes([s[0], s[1], s[2], s[3]])) * scale,
                    f32::from_bits(u32::from_be_bytes([s[4], s[5], s[6], s[7]])) * scale,
                    f32::from_bits(u32::from_be_bytes([s[8], s[9], s[10], s[11]])) * scale,
                ];
            }
        }
        ComponentFormat::UShort => {
            if let Some(s) = buf.get(p..p + 6) {
                *pos = p + 6;
                return [
                    f32::from(u16::from_be_bytes([s[0], s[1]])) * scale,
                    f32::from(u16::from_be_bytes([s[2], s[3]])) * scale,
                    f32::from(u16::from_be_bytes([s[4], s[5]])) * scale,
                ];
            }
        }
        ComponentFormat::Byte => {
            if let Some(s) = buf.get(p..p + 3) {
                *pos = p + 3;
                return [
                    f32::from(s[0] as i8) * scale,
                    f32::from(s[1] as i8) * scale,
                    f32::from(s[2] as i8) * scale,
                ];
            }
        }
        ComponentFormat::UByte => {
            if let Some(s) = buf.get(p..p + 3) {
                *pos = p + 3;
                return [f32::from(s[0]) * scale, f32::from(s[1]) * scale, f32::from(s[2]) * scale];
            }
        }
    }
    [
        read_component(buf, pos, fmt) * scale,
        read_component(buf, pos, fmt) * scale,
        read_component(buf, pos, fmt) * scale,
    ]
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

#[inline(always)]
fn read_color(buf: &[u8], pos: &mut usize, fmt: ColorFormat) -> [u8; 4] {
    let p = *pos;
    match fmt {
        ColorFormat::Rgba8888 => {
            if let Some(s) = buf.get(p..p + 4) {
                *pos = p + 4;
                return [s[0], s[1], s[2], s[3]];
            }
            [read_u8(buf, pos), read_u8(buf, pos), read_u8(buf, pos), read_u8(buf, pos)]
        }
        ColorFormat::Rgb888x => {
            if let Some(s) = buf.get(p..p + 4) {
                *pos = p + 4;
                return [s[0], s[1], s[2], 255];
            }
            let r = read_u8(buf, pos);
            let g = read_u8(buf, pos);
            let b = read_u8(buf, pos);
            let _ = read_u8(buf, pos);
            [r, g, b, 255]
        }
        ColorFormat::Rgb888 => {
            if let Some(s) = buf.get(p..p + 3) {
                *pos = p + 3;
                return [s[0], s[1], s[2], 255];
            }
            [read_u8(buf, pos), read_u8(buf, pos), read_u8(buf, pos), 255]
        }
        ColorFormat::Rgb565 => {
            let val = read_u16_be(buf, pos);
            let r = convert_5_to_8(((val >> 11) & 0x1F) as u8);
            let g = convert_6_to_8(((val >> 5) & 0x3F) as u8);
            let b = convert_5_to_8((val & 0x1F) as u8);
            [r, g, b, 255]
        }
        ColorFormat::Rgba4444 => {
            if let Some(s) = buf.get(p..p + 2) {
                *pos = p + 2;
                return [
                    convert_4_to_8(s[0] >> 4),
                    convert_4_to_8(s[0] & 0x0F),
                    convert_4_to_8(s[1] >> 4),
                    convert_4_to_8(s[1] & 0x0F),
                ];
            }
            let b0 = read_u8(buf, pos);
            let b1 = read_u8(buf, pos);
            [
                convert_4_to_8(b0 >> 4),
                convert_4_to_8(b0 & 0x0F),
                convert_4_to_8(b1 >> 4),
                convert_4_to_8(b1 & 0x0F),
            ]
        }
        ColorFormat::Rgba6666 => {
            let val = if let Some(s) = buf.get(p..p + 3) {
                *pos = p + 3;
                (u32::from(s[0]) << 16) | (u32::from(s[1]) << 8) | u32::from(s[2])
            } else {
                let b0 = u32::from(read_u8(buf, pos));
                let b1 = u32::from(read_u8(buf, pos));
                let b2 = u32::from(read_u8(buf, pos));
                (b0 << 16) | (b1 << 8) | b2
            };
            let r = convert_6_to_8(((val >> 18) & 0x3F) as u8);
            let g = convert_6_to_8(((val >> 12) & 0x3F) as u8);
            let b = convert_6_to_8(((val >> 6) & 0x3F) as u8);
            let a = convert_6_to_8((val & 0x3F) as u8);
            [r, g, b, a]
        }
    }
}
