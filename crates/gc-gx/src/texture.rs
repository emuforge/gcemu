//! Flipper block-tiled texture decoding, hardware texture sampling (wrap,
//! bilinear, mipmaps, TMEM/TLUT), EFB-to-Texture tile encoding, and EFB-to-XFB
//! YUV422 (`YUYV`) encoding and RGBA readout decoding.

use gc_types::map::{EFB_HEIGHT, EFB_WIDTH};

use crate::bp::BpState;
use crate::cp::{convert_4_to_8, convert_5_to_8, convert_6_to_8};
use crate::pe::PeState;

/// Flipper hardware texture formats (`TX_SETIMAGE0[23:20]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum TextureFormat {
    /// 4-bit intensity (8x8 tile, 32 bytes).
    I4 = 0x0,
    /// 8-bit intensity (8x4 tile, 32 bytes).
    I8 = 0x1,
    /// 4-bit intensity + 4-bit alpha (8x4 tile, 32 bytes).
    Ia4 = 0x2,
    /// 8-bit intensity + 8-bit alpha (4x4 tile, 32 bytes).
    Ia8 = 0x3,
    /// 16-bit RGB565 (4x4 tile, 32 bytes).
    Rgb565 = 0x4,
    /// 16-bit RGB5A3 (4x4 tile, 32 bytes).
    Rgb5A3 = 0x5,
    /// 32-bit RGBA8 split into AR (32B) + GB (32B) (4x4 tile, 64 bytes).
    Rgba8 = 0x6,
    /// 4-bit paletted index (8x8 tile, 32 bytes).
    C4 = 0x8,
    /// 8-bit paletted index (8x4 tile, 32 bytes).
    C8 = 0x9,
    /// 14-bit paletted index (4x4 tile, 32 bytes).
    C14X2 = 0xA,
    /// GameCube DXT1-variant compressed (8x8 tile = four 4x4 sub-blocks, 32 bytes).
    Cmpr = 0xE,
}

impl TextureFormat {
    /// Decodes a 4-bit `TX_SETIMAGE0.format` field.
    #[must_use]
    pub const fn from_raw(raw: u8) -> Option<Self> {
        match raw & 0x0F {
            0x0 => Some(Self::I4),
            0x1 => Some(Self::I8),
            0x2 => Some(Self::Ia4),
            0x3 => Some(Self::Ia8),
            0x4 => Some(Self::Rgb565),
            0x5 => Some(Self::Rgb5A3),
            0x6 => Some(Self::Rgba8),
            0x8 => Some(Self::C4),
            0x9 => Some(Self::C8),
            0xA => Some(Self::C14X2),
            0xE => Some(Self::Cmpr),
            _ => None,
        }
    }

    /// Tile block width in texels.
    #[must_use]
    pub const fn block_width(self) -> usize {
        match self {
            Self::I4 | Self::I8 | Self::Ia4 | Self::C4 | Self::C8 | Self::Cmpr => 8,
            Self::Ia8 | Self::Rgb565 | Self::Rgb5A3 | Self::Rgba8 | Self::C14X2 => 4,
        }
    }

    /// Tile block height in texels.
    #[must_use]
    pub const fn block_height(self) -> usize {
        match self {
            Self::I4 | Self::C4 | Self::Cmpr => 8,
            Self::I8
            | Self::Ia4
            | Self::Ia8
            | Self::Rgb565
            | Self::Rgb5A3
            | Self::Rgba8
            | Self::C8
            | Self::C14X2 => 4,
        }
    }

    /// Texel storage size in 4-bit nibbles.
    #[must_use]
    pub const fn texel_nibbles(self) -> usize {
        match self {
            Self::I4 | Self::C4 | Self::Cmpr => 1,
            Self::I8 | Self::Ia4 | Self::C8 => 2,
            Self::Ia8 | Self::Rgb565 | Self::Rgb5A3 | Self::C14X2 => 4,
            Self::Rgba8 => 8,
        }
    }

    /// Returns the total encoded byte size of a `width x height` mip level.
    #[must_use]
    pub const fn mip_byte_size(self, width: usize, height: usize) -> usize {
        let bw = self.block_width();
        let bh = self.block_height();
        let aligned_w = width.div_ceil(bw) * bw;
        let aligned_h = height.div_ceil(bh) * bh;
        (aligned_w * aligned_h * self.texel_nibbles()) >> 1
    }
}

/// Palette (`TLUT`) entry format stored in TMEM (`TX_SETTLUT[11:10]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum TlutFormat {
    /// 16-bit IA8 (`[A, I]`).
    Ia8 = 0,
    /// 16-bit big-endian RGB565.
    Rgb565 = 1,
    /// 16-bit big-endian RGB5A3.
    Rgb5A3 = 2,
}

impl TlutFormat {
    /// Decodes a 2-bit `TX_SETTLUT.tlut_format` field.
    #[must_use]
    pub const fn from_raw(raw: u8) -> Self {
        match raw & 3 {
            0 => Self::Ia8,
            1 => Self::Rgb565,
            _ => Self::Rgb5A3,
        }
    }
}

/// EFB-to-Texture tile copy format (`TRIGGER_EFB_COPY` rotated 4-bit format).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum EfbCopyFormat {
    /// 4-bit R4 / I4 / Z4 (`0x0`).
    R4 = 0x0,
    /// 8-bit R8 / I8 / Z8H (`0x1`).
    R8Alt = 0x1,
    /// 8-bit RA4 / IA4 (`0x2`).
    Ra4 = 0x2,
    /// 16-bit RA8 / IA8 / Z16 (`0x3`).
    Ra8 = 0x3,
    /// 16-bit RGB565 (`0x4`).
    Rgb565 = 0x4,
    /// 16-bit RGB5A3 (`0x5`).
    Rgb5A3 = 0x5,
    /// 32-bit RGBA8 / Z24 (`0x6`).
    Rgba8 = 0x6,
    /// 8-bit A8 (`0x7`).
    A8 = 0x7,
    /// 8-bit R8 / I8 / Z8H (`0x8`).
    R8 = 0x8,
    /// 8-bit G8 / Z8M (`0x9`).
    G8 = 0x9,
    /// 8-bit B8 / Z8L (`0xA`).
    B8 = 0xA,
    /// 16-bit RG8 / Z16R (`0xB`).
    Rg8 = 0xB,
    /// 16-bit GB8 / Z16L (`0xC`).
    Gb8 = 0xC,
}

impl EfbCopyFormat {
    /// Decodes Flipper's cyclic-shifted 4-bit `TRIGGER_EFB_COPY[6:3]` field.
    #[must_use]
    pub const fn from_copy_reg(trigger_reg: u32) -> Self {
        let raw = ((trigger_reg >> 3) & 0x0F) as u8;
        let real = (raw >> 1) | ((raw & 1) << 3);
        match real {
            0x0 => Self::R4,
            0x1 => Self::R8Alt,
            0x2 => Self::Ra4,
            0x3 => Self::Ra8,
            0x4 => Self::Rgb565,
            0x5 => Self::Rgb5A3,
            0x6 => Self::Rgba8,
            0x7 => Self::A8,
            0x8 => Self::R8,
            0x9 => Self::G8,
            0xA => Self::B8,
            0xB => Self::Rg8,
            _ => Self::Gb8,
        }
    }
}

/// Expands a 3-bit value (`0..=7`) to 8 bits (`0..=255`).
#[inline]
#[must_use]
pub const fn convert_3_to_8(v: u8) -> u8 {
    let v = v & 7;
    (v << 5) | (v << 2) | (v >> 1)
}

#[inline]
const fn dxt_blend(v1: u8, v2: u8) -> u8 {
    (((v1 as u32) * 3 + (v2 as u32) * 5) >> 3) as u8
}

/// Decodes a single 16-bit big-endian `RGB565` pixel to `[R, G, B, 255]`.
#[inline]
#[must_use]
pub const fn decode_rgb565(val: u16) -> [u8; 4] {
    [
        convert_5_to_8(((val >> 11) & 0x1F) as u8),
        convert_6_to_8(((val >> 5) & 0x3F) as u8),
        convert_5_to_8((val & 0x1F) as u8),
        255,
    ]
}

/// Decodes a single 16-bit big-endian `RGB5A3` pixel to `[R, G, B, A]`.
#[inline]
#[must_use]
pub const fn decode_rgb5a3(val: u16) -> [u8; 4] {
    if (val & 0x8000) != 0 {
        [
            convert_5_to_8(((val >> 10) & 0x1F) as u8),
            convert_5_to_8(((val >> 5) & 0x1F) as u8),
            convert_5_to_8((val & 0x1F) as u8),
            255,
        ]
    } else {
        [
            convert_4_to_8(((val >> 8) & 0x0F) as u8),
            convert_4_to_8(((val >> 4) & 0x0F) as u8),
            convert_4_to_8((val & 0x0F) as u8),
            convert_3_to_8(((val >> 12) & 0x07) as u8),
        ]
    }
}

/// Decodes one paletted TLUT entry at `index` in `tlut`.
#[inline]
#[must_use]
pub fn decode_tlut_entry(tlut: &[u8], index: usize, fmt: TlutFormat) -> [u8; 4] {
    let off = index * 2;
    let b0 = tlut.get(off).copied().unwrap_or(0);
    let b1 = tlut.get(off + 1).copied().unwrap_or(0);
    match fmt {
        TlutFormat::Ia8 => [b1, b1, b1, b0],
        TlutFormat::Rgb565 => decode_rgb565(u16::from_be_bytes([b0, b1])),
        TlutFormat::Rgb5A3 => decode_rgb5a3(u16::from_be_bytes([b0, b1])),
    }
}

/// Decodes a single texel `(s, t)` from Flipper block-tiled texture data `src` into `[R, G, B, A]`.
#[must_use]
pub fn decode_texel(
    src: &[u8],
    s: usize,
    t: usize,
    width: usize,
    format: TextureFormat,
    tlut: &[u8],
    tlut_fmt: TlutFormat,
) -> [u8; 4] {
    let bw = format.block_width();
    let bh = format.block_height();
    let blocks_x = width.div_ceil(bw);
    let bx = s / bw;
    let by = t / bh;
    let lx = s % bw;
    let ly = t % bh;
    let block_idx = by * blocks_x + bx;

    match format {
        TextureFormat::I4 => {
            let off = block_idx * 32 + ly * 4 + (lx >> 1);
            let byte = src.get(off).copied().unwrap_or(0);
            let nib = if (lx & 1) == 0 { byte >> 4 } else { byte & 0x0F };
            let i = convert_4_to_8(nib);
            [i, i, i, i]
        }
        TextureFormat::I8 => {
            let off = block_idx * 32 + ly * 8 + lx;
            let i = src.get(off).copied().unwrap_or(0);
            [i, i, i, i]
        }
        TextureFormat::Ia4 => {
            let off = block_idx * 32 + ly * 8 + lx;
            let byte = src.get(off).copied().unwrap_or(0);
            let a = convert_4_to_8(byte >> 4);
            let i = convert_4_to_8(byte & 0x0F);
            [i, i, i, a]
        }
        TextureFormat::Ia8 => {
            let off = block_idx * 32 + (ly * 4 + lx) * 2;
            let a = src.get(off).copied().unwrap_or(0);
            let i = src.get(off + 1).copied().unwrap_or(0);
            [i, i, i, a]
        }
        TextureFormat::Rgb565 => {
            let off = block_idx * 32 + (ly * 4 + lx) * 2;
            let b0 = src.get(off).copied().unwrap_or(0);
            let b1 = src.get(off + 1).copied().unwrap_or(0);
            decode_rgb565(u16::from_be_bytes([b0, b1]))
        }
        TextureFormat::Rgb5A3 => {
            let off = block_idx * 32 + (ly * 4 + lx) * 2;
            let b0 = src.get(off).copied().unwrap_or(0);
            let b1 = src.get(off + 1).copied().unwrap_or(0);
            decode_rgb5a3(u16::from_be_bytes([b0, b1]))
        }
        TextureFormat::Rgba8 => {
            let base = block_idx * 64 + (ly * 4 + lx) * 2;
            let a = src.get(base).copied().unwrap_or(0);
            let r = src.get(base + 1).copied().unwrap_or(0);
            let g = src.get(base + 32).copied().unwrap_or(0);
            let b = src.get(base + 33).copied().unwrap_or(0);
            [r, g, b, a]
        }
        TextureFormat::C4 => {
            let off = block_idx * 32 + ly * 4 + (lx >> 1);
            let byte = src.get(off).copied().unwrap_or(0);
            let idx = if (lx & 1) == 0 { byte >> 4 } else { byte & 0x0F };
            decode_tlut_entry(tlut, usize::from(idx), tlut_fmt)
        }
        TextureFormat::C8 => {
            let off = block_idx * 32 + ly * 8 + lx;
            let idx = src.get(off).copied().unwrap_or(0);
            decode_tlut_entry(tlut, usize::from(idx), tlut_fmt)
        }
        TextureFormat::C14X2 => {
            let off = block_idx * 32 + (ly * 4 + lx) * 2;
            let b0 = src.get(off).copied().unwrap_or(0);
            let b1 = src.get(off + 1).copied().unwrap_or(0);
            let idx = (u16::from_be_bytes([b0, b1]) & 0x3FFF) as usize;
            decode_tlut_entry(tlut, idx, tlut_fmt)
        }
        TextureFormat::Cmpr => {
            let sub_x = lx >> 2;
            let sub_y = ly >> 2;
            let sub_idx = sub_y * 2 + sub_x;
            let off = block_idx * 32 + sub_idx * 8;
            decode_cmpr_texel(src, off, lx & 3, ly & 3)
        }
    }
}

/// Decodes a single `RGBA8` texel stored across split even (AR) and odd (GB) TMEM banks.
#[must_use]
pub fn decode_texel_rgba8_tmem(
    src_ar: &[u8],
    src_gb: &[u8],
    s: usize,
    t: usize,
    width: usize,
) -> [u8; 4] {
    let blocks_x = width.div_ceil(4);
    let block_idx = (t / 4) * blocks_x + (s / 4);
    let off = block_idx * 32 + ((t % 4) * 4 + (s % 4)) * 2;
    let a = src_ar.get(off).copied().unwrap_or(0);
    let r = src_ar.get(off + 1).copied().unwrap_or(0);
    let g = src_gb.get(off).copied().unwrap_or(0);
    let b = src_gb.get(off + 1).copied().unwrap_or(0);
    [r, g, b, a]
}

#[inline]
fn decode_cmpr_texel(src: &[u8], off: usize, px: usize, py: usize) -> [u8; 4] {
    let b0 = src.get(off).copied().unwrap_or(0);
    let b1 = src.get(off + 1).copied().unwrap_or(0);
    let b2 = src.get(off + 2).copied().unwrap_or(0);
    let b3 = src.get(off + 3).copied().unwrap_or(0);
    let c0 = u16::from_be_bytes([b0, b1]);
    let c1 = u16::from_be_bytes([b2, b3]);
    let line = src.get(off + 4 + py).copied().unwrap_or(0);
    let sel = (line >> (6 - (px * 2))) & 3;

    let rgb0 = decode_rgb565(c0);
    let rgb1 = decode_rgb565(c1);
    match sel {
        0 => rgb0,
        1 => rgb1,
        2 => {
            if c0 > c1 {
                [
                    dxt_blend(rgb1[0], rgb0[0]),
                    dxt_blend(rgb1[1], rgb0[1]),
                    dxt_blend(rgb1[2], rgb0[2]),
                    255,
                ]
            } else {
                [
                    ((u16::from(rgb0[0]) + u16::from(rgb1[0])) >> 1) as u8,
                    ((u16::from(rgb0[1]) + u16::from(rgb1[1])) >> 1) as u8,
                    ((u16::from(rgb0[2]) + u16::from(rgb1[2])) >> 1) as u8,
                    255,
                ]
            }
        }
        _ => {
            if c0 > c1 {
                [
                    dxt_blend(rgb0[0], rgb1[0]),
                    dxt_blend(rgb0[1], rgb1[1]),
                    dxt_blend(rgb0[2], rgb1[2]),
                    255,
                ]
            } else {
                [
                    ((u16::from(rgb0[0]) + u16::from(rgb1[0])) >> 1) as u8,
                    ((u16::from(rgb0[1]) + u16::from(rgb1[1])) >> 1) as u8,
                    ((u16::from(rgb0[2]) + u16::from(rgb1[2])) >> 1) as u8,
                    0,
                ]
            }
        }
    }
}

#[inline]
fn write_rgba_pixel(dst_rgba: &mut [u8], x: usize, y: usize, width: usize, rgba: [u8; 4]) {
    let off = (y * width + x) * 4;
    if off + 4 <= dst_rgba.len() {
        dst_rgba[off..off + 4].copy_from_slice(&rgba);
    }
}

/// Decodes an entire Flipper block-tiled texture into linear `RGBA8888` bytes (`width * height * 4`).
pub fn decode_texture(
    dst_rgba: &mut [u8],
    src: &[u8],
    width: usize,
    height: usize,
    format: TextureFormat,
    tlut: &[u8],
    tlut_fmt: TlutFormat,
) {
    if width == 0 || height == 0 || dst_rgba.is_empty() {
        return;
    }
    let bw = format.block_width();
    let bh = format.block_height();
    let blocks_x = width.div_ceil(bw);
    let blocks_y = height.div_ceil(bh);

    match format {
        TextureFormat::Cmpr => {
            for by in 0..blocks_y {
                let y_base = by * 8;
                for bx in 0..blocks_x {
                    let x_base = bx * 8;
                    let blk_off = (by * blocks_x + bx) * 32;
                    for sub_y in 0..2 {
                        let sy_base = y_base + sub_y * 4;
                        if sy_base >= height {
                            continue;
                        }
                        for sub_x in 0..2 {
                            let sx_base = x_base + sub_x * 4;
                            if sx_base >= width {
                                continue;
                            }
                            let off = blk_off + (sub_y * 2 + sub_x) * 8;
                            let c0 = u16::from_be_bytes([
                                src.get(off).copied().unwrap_or(0),
                                src.get(off + 1).copied().unwrap_or(0),
                            ]);
                            let c1 = u16::from_be_bytes([
                                src.get(off + 2).copied().unwrap_or(0),
                                src.get(off + 3).copied().unwrap_or(0),
                            ]);
                            let rgb0 = decode_rgb565(c0);
                            let rgb1 = decode_rgb565(c1);
                            let pal = if c0 > c1 {
                                [
                                    rgb0,
                                    rgb1,
                                    [
                                        dxt_blend(rgb1[0], rgb0[0]),
                                        dxt_blend(rgb1[1], rgb0[1]),
                                        dxt_blend(rgb1[2], rgb0[2]),
                                        255,
                                    ],
                                    [
                                        dxt_blend(rgb0[0], rgb1[0]),
                                        dxt_blend(rgb0[1], rgb1[1]),
                                        dxt_blend(rgb0[2], rgb1[2]),
                                        255,
                                    ],
                                ]
                            } else {
                                let mid_r = ((u16::from(rgb0[0]) + u16::from(rgb1[0])) >> 1) as u8;
                                let mid_g = ((u16::from(rgb0[1]) + u16::from(rgb1[1])) >> 1) as u8;
                                let mid_b = ((u16::from(rgb0[2]) + u16::from(rgb1[2])) >> 1) as u8;
                                [rgb0, rgb1, [mid_r, mid_g, mid_b, 255], [mid_r, mid_g, mid_b, 0]]
                            };
                            let y_max = (height - sy_base).min(4);
                            let x_max = (width - sx_base).min(4);
                            for py in 0..y_max {
                                let line = src.get(off + 4 + py).copied().unwrap_or(0);
                                let row_off = ((sy_base + py) * width + sx_base) * 4;
                                if row_off + x_max * 4 <= dst_rgba.len() {
                                    for px in 0..x_max {
                                        let sel = ((line >> (6 - (px * 2))) & 3) as usize;
                                        let dst_off = row_off + px * 4;
                                        dst_rgba[dst_off..dst_off + 4].copy_from_slice(&pal[sel]);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        TextureFormat::Rgb5A3 => {
            for by in 0..blocks_y {
                let y_base = by * 4;
                let y_max = (height - y_base).min(4);
                for bx in 0..blocks_x {
                    let x_base = bx * 4;
                    let x_max = (width - x_base).min(4);
                    let blk_off = (by * blocks_x + bx) * 32;
                    for ly in 0..y_max {
                        let src_row = blk_off + ly * 8;
                        let dst_row = ((y_base + ly) * width + x_base) * 4;
                        if dst_row + x_max * 4 <= dst_rgba.len() {
                            for lx in 0..x_max {
                                let off = src_row + lx * 2;
                                let val = u16::from_be_bytes([
                                    src.get(off).copied().unwrap_or(0),
                                    src.get(off + 1).copied().unwrap_or(0),
                                ]);
                                let rgba = decode_rgb5a3(val);
                                let d = dst_row + lx * 4;
                                dst_rgba[d..d + 4].copy_from_slice(&rgba);
                            }
                        }
                    }
                }
            }
        }
        TextureFormat::Rgb565 => {
            for by in 0..blocks_y {
                let y_base = by * 4;
                let y_max = (height - y_base).min(4);
                for bx in 0..blocks_x {
                    let x_base = bx * 4;
                    let x_max = (width - x_base).min(4);
                    let blk_off = (by * blocks_x + bx) * 32;
                    for ly in 0..y_max {
                        let src_row = blk_off + ly * 8;
                        let dst_row = ((y_base + ly) * width + x_base) * 4;
                        if dst_row + x_max * 4 <= dst_rgba.len() {
                            for lx in 0..x_max {
                                let off = src_row + lx * 2;
                                let val = u16::from_be_bytes([
                                    src.get(off).copied().unwrap_or(0),
                                    src.get(off + 1).copied().unwrap_or(0),
                                ]);
                                let rgba = decode_rgb565(val);
                                let d = dst_row + lx * 4;
                                dst_rgba[d..d + 4].copy_from_slice(&rgba);
                            }
                        }
                    }
                }
            }
        }
        TextureFormat::Rgba8 => {
            for by in 0..blocks_y {
                let y_base = by * 4;
                let y_max = (height - y_base).min(4);
                for bx in 0..blocks_x {
                    let x_base = bx * 4;
                    let x_max = (width - x_base).min(4);
                    let blk_off = (by * blocks_x + bx) * 64;
                    for ly in 0..y_max {
                        let src_row = blk_off + ly * 8;
                        let dst_row = ((y_base + ly) * width + x_base) * 4;
                        if dst_row + x_max * 4 <= dst_rgba.len() {
                            for lx in 0..x_max {
                                let base = src_row + lx * 2;
                                let a = src.get(base).copied().unwrap_or(0);
                                let r = src.get(base + 1).copied().unwrap_or(0);
                                let g = src.get(base + 32).copied().unwrap_or(0);
                                let b = src.get(base + 33).copied().unwrap_or(0);
                                let d = dst_row + lx * 4;
                                dst_rgba[d..d + 4].copy_from_slice(&[r, g, b, a]);
                            }
                        }
                    }
                }
            }
        }
        TextureFormat::C8 => {
            let mut pal = [[0u8; 4]; 256];
            for (i, slot) in pal.iter_mut().enumerate() {
                *slot = decode_tlut_entry(tlut, i, tlut_fmt);
            }
            for by in 0..blocks_y {
                let y_base = by * 4;
                let y_max = (height - y_base).min(4);
                for bx in 0..blocks_x {
                    let x_base = bx * 8;
                    let x_max = (width - x_base).min(8);
                    let blk_off = (by * blocks_x + bx) * 32;
                    for ly in 0..y_max {
                        let src_row = blk_off + ly * 8;
                        let dst_row = ((y_base + ly) * width + x_base) * 4;
                        if dst_row + x_max * 4 <= dst_rgba.len() {
                            for lx in 0..x_max {
                                let idx = src.get(src_row + lx).copied().unwrap_or(0) as usize;
                                let d = dst_row + lx * 4;
                                dst_rgba[d..d + 4].copy_from_slice(&pal[idx]);
                            }
                        }
                    }
                }
            }
        }
        TextureFormat::C4 => {
            let mut pal = [[0u8; 4]; 16];
            for (i, slot) in pal.iter_mut().enumerate() {
                *slot = decode_tlut_entry(tlut, i, tlut_fmt);
            }
            for by in 0..blocks_y {
                let y_base = by * 8;
                let y_max = (height - y_base).min(8);
                for bx in 0..blocks_x {
                    let x_base = bx * 8;
                    let x_max = (width - x_base).min(8);
                    let blk_off = (by * blocks_x + bx) * 32;
                    for ly in 0..y_max {
                        let src_row = blk_off + ly * 4;
                        let dst_row = ((y_base + ly) * width + x_base) * 4;
                        if dst_row + x_max * 4 <= dst_rgba.len() {
                            for lx in 0..x_max {
                                let byte = src.get(src_row + (lx >> 1)).copied().unwrap_or(0);
                                let idx =
                                    if (lx & 1) == 0 { byte >> 4 } else { byte & 0x0F } as usize;
                                let d = dst_row + lx * 4;
                                dst_rgba[d..d + 4].copy_from_slice(&pal[idx]);
                            }
                        }
                    }
                }
            }
        }
        TextureFormat::I4 => {
            for by in 0..blocks_y {
                let y_base = by * 8;
                let y_max = (height - y_base).min(8);
                for bx in 0..blocks_x {
                    let x_base = bx * 8;
                    let x_max = (width - x_base).min(8);
                    let blk_off = (by * blocks_x + bx) * 32;
                    for ly in 0..y_max {
                        let src_row = blk_off + ly * 4;
                        let dst_row = ((y_base + ly) * width + x_base) * 4;
                        if dst_row + x_max * 4 <= dst_rgba.len() {
                            for lx in 0..x_max {
                                let byte = src.get(src_row + (lx >> 1)).copied().unwrap_or(0);
                                let nib = if (lx & 1) == 0 { byte >> 4 } else { byte & 0x0F };
                                let i = convert_4_to_8(nib);
                                let d = dst_row + lx * 4;
                                dst_rgba[d..d + 4].copy_from_slice(&[i, i, i, i]);
                            }
                        }
                    }
                }
            }
        }
        TextureFormat::I8 => {
            for by in 0..blocks_y {
                let y_base = by * 4;
                let y_max = (height - y_base).min(4);
                for bx in 0..blocks_x {
                    let x_base = bx * 8;
                    let x_max = (width - x_base).min(8);
                    let blk_off = (by * blocks_x + bx) * 32;
                    for ly in 0..y_max {
                        let src_row = blk_off + ly * 8;
                        let dst_row = ((y_base + ly) * width + x_base) * 4;
                        if dst_row + x_max * 4 <= dst_rgba.len() {
                            for lx in 0..x_max {
                                let i = src.get(src_row + lx).copied().unwrap_or(0);
                                let d = dst_row + lx * 4;
                                dst_rgba[d..d + 4].copy_from_slice(&[i, i, i, i]);
                            }
                        }
                    }
                }
            }
        }
        TextureFormat::Ia4 => {
            for by in 0..blocks_y {
                let y_base = by * 4;
                let y_max = (height - y_base).min(4);
                for bx in 0..blocks_x {
                    let x_base = bx * 8;
                    let x_max = (width - x_base).min(8);
                    let blk_off = (by * blocks_x + bx) * 32;
                    for ly in 0..y_max {
                        let src_row = blk_off + ly * 8;
                        let dst_row = ((y_base + ly) * width + x_base) * 4;
                        if dst_row + x_max * 4 <= dst_rgba.len() {
                            for lx in 0..x_max {
                                let byte = src.get(src_row + lx).copied().unwrap_or(0);
                                let a = convert_4_to_8(byte >> 4);
                                let i = convert_4_to_8(byte & 0x0F);
                                let d = dst_row + lx * 4;
                                dst_rgba[d..d + 4].copy_from_slice(&[i, i, i, a]);
                            }
                        }
                    }
                }
            }
        }
        TextureFormat::Ia8 => {
            for by in 0..blocks_y {
                let y_base = by * 4;
                let y_max = (height - y_base).min(4);
                for bx in 0..blocks_x {
                    let x_base = bx * 4;
                    let x_max = (width - x_base).min(4);
                    let blk_off = (by * blocks_x + bx) * 32;
                    for ly in 0..y_max {
                        let src_row = blk_off + ly * 8;
                        let dst_row = ((y_base + ly) * width + x_base) * 4;
                        if dst_row + x_max * 4 <= dst_rgba.len() {
                            for lx in 0..x_max {
                                let off = src_row + lx * 2;
                                let a = src.get(off).copied().unwrap_or(0);
                                let i = src.get(off + 1).copied().unwrap_or(0);
                                let d = dst_row + lx * 4;
                                dst_rgba[d..d + 4].copy_from_slice(&[i, i, i, a]);
                            }
                        }
                    }
                }
            }
        }
        TextureFormat::C14X2 => {
            for y in 0..height {
                for x in 0..width {
                    let rgba = decode_texel(src, x, y, width, format, tlut, tlut_fmt);
                    write_rgba_pixel(dst_rgba, x, y, width, rgba);
                }
            }
        }
    }
}

/// Samples Flipper texture unit `texmap` at fixed-point S17.7 coordinates `(s, t)`.
#[must_use]
pub fn sample_texture(
    bp: &BpState,
    mem1: &[u8],
    s: i32,
    t: i32,
    lod: i32,
    linear: bool,
    texmap: usize,
) -> [u8; 4] {
    let unit = &bp.tex_units[texmap & 7];
    let mip_mode = (unit.mode0 >> 5) & 3;
    let lod_fract = lod & 0x0F;

    let mut base_mip = 0usize;
    let mut mip_linear = false;
    if lod > 0 && mip_mode != 0 {
        base_mip = (lod >> 4) as usize;
        mip_linear = lod_fract != 0 && mip_mode == 2;
        if mip_mode == 1 && lod_fract >= 8 {
            base_mip += 1;
        }
    }

    if mip_linear {
        let t0 = sample_mip(bp, mem1, s, t, base_mip, linear, texmap);
        let t1 = sample_mip(bp, mem1, s, t, base_mip + 1, linear, texmap);
        let w0 = (16 - lod_fract) as u32;
        let w1 = lod_fract as u32;
        [
            ((u32::from(t0[0]) * w0 + u32::from(t1[0]) * w1) >> 4) as u8,
            ((u32::from(t0[1]) * w0 + u32::from(t1[1]) * w1) >> 4) as u8,
            ((u32::from(t0[2]) * w0 + u32::from(t1[2]) * w1) >> 4) as u8,
            ((u32::from(t0[3]) * w0 + u32::from(t1[3]) * w1) >> 4) as u8,
        ]
    } else {
        sample_mip(bp, mem1, s, t, base_mip, linear, texmap)
    }
}

fn sample_mip(
    bp: &BpState,
    mem1: &[u8],
    mut s: i32,
    mut t: i32,
    mip: usize,
    linear: bool,
    texmap: usize,
) -> [u8; 4] {
    let unit = &bp.tex_units[texmap & 7];
    let Some(format) = TextureFormat::from_raw(unit.format_raw()) else {
        return [0, 0, 0, 255];
    };
    let tlut_fmt = TlutFormat::from_raw(unit.tlut_format_raw());
    let tlut_off = unit.tlut_tmem_addr().min(bp.tmem.len());
    let tlut = &bp.tmem[tlut_off..];

    let wrap_s = unit.mode0 & 3;
    let wrap_t = (unit.mode0 >> 2) & 3;
    let mut w_minus_1 = (unit.image0 & 0x3FF) as usize;
    let mut h_minus_1 = ((unit.image0 >> 10) & 0x3FF) as usize;

    let manual = unit.cache_manually_managed();
    let mut mip_byte_off = 0usize;
    if mip > 0 {
        let mut mw = w_minus_1 + 1;
        let mut mh = h_minus_1 + 1;
        w_minus_1 >>= mip.min(10);
        h_minus_1 >>= mip.min(10);
        s >>= mip.min(20);
        t >>= mip.min(20);
        for _ in 0..mip {
            mip_byte_off += format.mip_byte_size(mw, mh);
            mw = (mw >> 1).max(1);
            mh = (mh >> 1).max(1);
        }
    }

    let img_w = w_minus_1 + 1;
    let img_h = h_minus_1 + 1;

    let (src_even, src_odd): (&[u8], &[u8]) = if manual {
        let even_off = unit.tmem_even_addr().saturating_add(mip_byte_off).min(bp.tmem.len());
        let odd_off = unit.tmem_odd_addr().saturating_add(mip_byte_off).min(bp.tmem.len());
        (&bp.tmem[even_off..], &bp.tmem[odd_off..])
    } else if mem1.is_empty() {
        (&[], &[])
    } else {
        let base = (unit.image_base_addr() as usize) % mem1.len();
        let off = base.saturating_add(mip_byte_off).min(mem1.len());
        (&mem1[off..], &[])
    };

    let fetch = |ux: usize, uy: usize| -> [u8; 4] {
        if manual && format == TextureFormat::Rgba8 {
            decode_texel_rgba8_tmem(src_even, src_odd, ux, uy, img_w)
        } else {
            decode_texel(src_even, ux, uy, img_w, format, tlut, tlut_fmt)
        }
    };

    if linear {
        s -= 64;
        t -= 64;
        let is0 = wrap_coord(s >> 7, wrap_s, img_w);
        let it0 = wrap_coord(t >> 7, wrap_t, img_h);
        let is1 = wrap_coord((s >> 7) + 1, wrap_s, img_w);
        let it1 = wrap_coord((t >> 7) + 1, wrap_t, img_h);
        let fs = (s & 0x7F) as u32;
        let ft = (t & 0x7F) as u32;

        let c00 = fetch(is0, it0);
        let c10 = fetch(is1, it0);
        let c01 = fetch(is0, it1);
        let c11 = fetch(is1, it1);

        let w00 = (128 - fs) * (128 - ft);
        let w10 = fs * (128 - ft);
        let w01 = (128 - fs) * ft;
        let w11 = fs * ft;

        let mut out = [0u8; 4];
        for ch in 0..4 {
            let sum = u32::from(c00[ch]) * w00
                + u32::from(c10[ch]) * w10
                + u32::from(c01[ch]) * w01
                + u32::from(c11[ch]) * w11;
            out[ch] = (sum >> 14) as u8;
        }
        out
    } else {
        let is0 = wrap_coord(s >> 7, wrap_s, img_w);
        let it0 = wrap_coord(t >> 7, wrap_t, img_h);
        fetch(is0, it0)
    }
}

#[inline]
fn wrap_coord(mut coord: i32, wrap_mode: u32, size: usize) -> usize {
    let sz = size as i32;
    if sz <= 1 {
        return 0;
    }
    match wrap_mode {
        1 => {
            // Repeat (hardware uses bitmask for power-of-two; rem_euclid for safety on NPOT)
            if (size & (size - 1)) == 0 {
                coord &= sz - 1;
            } else {
                coord = coord.rem_euclid(sz);
            }
        }
        2 => {
            // Mirror
            if (size & (size - 1)) == 0 {
                if (coord & sz) != 0 {
                    coord = !coord;
                }
                coord &= sz - 1;
            } else {
                let period = sz * 2;
                let m = coord.rem_euclid(period);
                coord = if m < sz { m } else { period - 1 - m };
            }
        }
        _ => {
            coord = coord.clamp(0, sz - 1);
        }
    }
    coord as usize
}

/// Encodes an EFB region into MEM1 as a Flipper block-tiled texture (`copy_to_xfb == 0`).
#[allow(clippy::too_many_arguments)]
pub fn encode_efb_to_texture(
    pe: &PeState,
    bp: &BpState,
    mem1: &mut [u8],
    dest_addr: u32,
    dest_stride: u32,
    src_left: u16,
    src_top: u16,
    src_width: u16,
    src_height: u16,
    format: EfbCopyFormat,
    half_scale: bool,
    intensity_yuv: bool,
    is_depth: bool,
) {
    encode_efb_to_texture_with_fmt(
        pe,
        bp.pixel_format(),
        mem1,
        dest_addr,
        dest_stride,
        src_left,
        src_top,
        src_width,
        src_height,
        format,
        half_scale,
        intensity_yuv,
        is_depth,
    );
}

/// Encodes an EFB region into MEM1 using an explicit snapshot of [`crate::bp::PixelFormat`]
/// (used by asynchronous pipelined EFB-to-RAM readbacks that complete after `bp` may have changed).
#[allow(clippy::too_many_arguments)]
pub fn encode_efb_to_texture_with_fmt(
    pe: &PeState,
    efb_fmt: crate::bp::PixelFormat,
    mem1: &mut [u8],
    dest_addr: u32,
    dest_stride: u32,
    src_left: u16,
    src_top: u16,
    src_width: u16,
    src_height: u16,
    format: EfbCopyFormat,
    half_scale: bool,
    intensity_yuv: bool,
    is_depth: bool,
) {
    if mem1.is_empty() || src_width == 0 || src_height == 0 || dest_stride == 0 {
        return;
    }
    let dst_w = if half_scale { (src_width as usize).div_ceil(2) } else { src_width as usize };
    let dst_h = if half_scale { (src_height as usize).div_ceil(2) } else { src_height as usize };

    let (bw, bh, block_bytes) = match format {
        EfbCopyFormat::R4 => (8usize, 8usize, 32usize),
        EfbCopyFormat::R8
        | EfbCopyFormat::R8Alt
        | EfbCopyFormat::Ra4
        | EfbCopyFormat::A8
        | EfbCopyFormat::G8
        | EfbCopyFormat::B8 => (8, 4, 32),
        EfbCopyFormat::Ra8
        | EfbCopyFormat::Rgb565
        | EfbCopyFormat::Rgb5A3
        | EfbCopyFormat::Rg8
        | EfbCopyFormat::Gb8 => (4, 4, 32),
        EfbCopyFormat::Rgba8 => (4, 4, 64),
    };

    let sample_src = |dx: usize, dy: usize| -> [u8; 4] {
        let sx = (src_left as usize + if half_scale { dx * 2 } else { dx })
            .min(EFB_WIDTH as usize - 1) as u16;
        let sy = (src_top as usize + if half_scale { dy * 2 } else { dy })
            .min(EFB_HEIGHT as usize - 1) as u16;
        if is_depth {
            let z = if half_scale {
                let x1 = (sx + 1).min(EFB_WIDTH - 1);
                let y1 = (sy + 1).min(EFB_HEIGHT - 1);
                (pe.get_depth(sx, sy)
                    + pe.get_depth(x1, sy)
                    + pe.get_depth(sx, y1)
                    + pe.get_depth(x1, y1))
                    >> 2
            } else {
                pe.get_depth(sx, sy)
            };
            [((z >> 16) & 0xFF) as u8, ((z >> 8) & 0xFF) as u8, (z & 0xFF) as u8, 255]
        } else if half_scale {
            let x1 = (sx + 1).min(EFB_WIDTH - 1);
            let y1 = (sy + 1).min(EFB_HEIGHT - 1);
            let c00 = pe.get_color_rgba(sx, sy, efb_fmt);
            let c10 = pe.get_color_rgba(x1, sy, efb_fmt);
            let c01 = pe.get_color_rgba(sx, y1, efb_fmt);
            let c11 = pe.get_color_rgba(x1, y1, efb_fmt);
            [
                ((u16::from(c00[0]) + u16::from(c10[0]) + u16::from(c01[0]) + u16::from(c11[0]))
                    >> 2) as u8,
                ((u16::from(c00[1]) + u16::from(c10[1]) + u16::from(c01[1]) + u16::from(c11[1]))
                    >> 2) as u8,
                ((u16::from(c00[2]) + u16::from(c10[2]) + u16::from(c01[2]) + u16::from(c11[2]))
                    >> 2) as u8,
                ((u16::from(c00[3]) + u16::from(c10[3]) + u16::from(c01[3]) + u16::from(c11[3]))
                    >> 2) as u8,
            ]
        } else {
            pe.get_color_rgba(sx, sy, efb_fmt)
        }
    };

    let blk_x_count = dst_w.div_ceil(bw);
    let blk_y_count = dst_h.div_ceil(bh);
    let base_addr = (dest_addr as usize) % mem1.len();
    let stride = dest_stride as usize;

    for by in 0..blk_y_count {
        let row_base = base_addr + by * stride;
        for bx in 0..blk_x_count {
            let blk_off = row_base + bx * block_bytes;
            match format {
                EfbCopyFormat::R4 => {
                    for ly in 0..8 {
                        for lx in (0..8).step_by(2) {
                            let c0 = sample_src(bx * 8 + lx, by * 8 + ly);
                            let c1 = sample_src(bx * 8 + lx + 1, by * 8 + ly);
                            let i0 = if intensity_yuv { rgb_to_y(c0) } else { c0[0] };
                            let i1 = if intensity_yuv { rgb_to_y(c1) } else { c1[0] };
                            write_mem_byte(
                                mem1,
                                blk_off + ly * 4 + (lx >> 1),
                                (i0 & 0xF0) | (i1 >> 4),
                            );
                        }
                    }
                }
                EfbCopyFormat::R8 | EfbCopyFormat::R8Alt => {
                    for ly in 0..4 {
                        for lx in 0..8 {
                            let c = sample_src(bx * 8 + lx, by * 4 + ly);
                            let v = if intensity_yuv { rgb_to_y(c) } else { c[0] };
                            write_mem_byte(mem1, blk_off + ly * 8 + lx, v);
                        }
                    }
                }
                EfbCopyFormat::A8 => {
                    for ly in 0..4 {
                        for lx in 0..8 {
                            let c = sample_src(bx * 8 + lx, by * 4 + ly);
                            write_mem_byte(mem1, blk_off + ly * 8 + lx, c[3]);
                        }
                    }
                }
                EfbCopyFormat::G8 => {
                    for ly in 0..4 {
                        for lx in 0..8 {
                            let c = sample_src(bx * 8 + lx, by * 4 + ly);
                            write_mem_byte(mem1, blk_off + ly * 8 + lx, c[1]);
                        }
                    }
                }
                EfbCopyFormat::B8 => {
                    for ly in 0..4 {
                        for lx in 0..8 {
                            let c = sample_src(bx * 8 + lx, by * 4 + ly);
                            write_mem_byte(mem1, blk_off + ly * 8 + lx, c[2]);
                        }
                    }
                }
                EfbCopyFormat::Ra4 => {
                    for ly in 0..4 {
                        for lx in 0..8 {
                            let c = sample_src(bx * 8 + lx, by * 4 + ly);
                            let i = if intensity_yuv { rgb_to_y(c) } else { c[0] };
                            write_mem_byte(mem1, blk_off + ly * 8 + lx, (c[3] & 0xF0) | (i >> 4));
                        }
                    }
                }
                EfbCopyFormat::Ra8 => {
                    for ly in 0..4 {
                        for lx in 0..4 {
                            let c = sample_src(bx * 4 + lx, by * 4 + ly);
                            let i = if intensity_yuv { rgb_to_y(c) } else { c[0] };
                            let off = blk_off + (ly * 4 + lx) * 2;
                            write_mem_byte(mem1, off, c[3]);
                            write_mem_byte(mem1, off + 1, i);
                        }
                    }
                }
                EfbCopyFormat::Rg8 => {
                    for ly in 0..4 {
                        for lx in 0..4 {
                            let c = sample_src(bx * 4 + lx, by * 4 + ly);
                            let off = blk_off + (ly * 4 + lx) * 2;
                            write_mem_byte(mem1, off, c[1]);
                            write_mem_byte(mem1, off + 1, c[0]);
                        }
                    }
                }
                EfbCopyFormat::Gb8 => {
                    for ly in 0..4 {
                        for lx in 0..4 {
                            let c = sample_src(bx * 4 + lx, by * 4 + ly);
                            let off = blk_off + (ly * 4 + lx) * 2;
                            write_mem_byte(mem1, off, c[2]);
                            write_mem_byte(mem1, off + 1, c[1]);
                        }
                    }
                }
                EfbCopyFormat::Rgb565 => {
                    for ly in 0..4 {
                        for lx in 0..4 {
                            let c = sample_src(bx * 4 + lx, by * 4 + ly);
                            let val = (u16::from(c[0] >> 3) << 11)
                                | (u16::from(c[1] >> 2) << 5)
                                | u16::from(c[2] >> 3);
                            let [hi, lo] = val.to_be_bytes();
                            let off = blk_off + (ly * 4 + lx) * 2;
                            write_mem_byte(mem1, off, hi);
                            write_mem_byte(mem1, off + 1, lo);
                        }
                    }
                }
                EfbCopyFormat::Rgb5A3 => {
                    for ly in 0..4 {
                        for lx in 0..4 {
                            let c = sample_src(bx * 4 + lx, by * 4 + ly);
                            let val = if c[3] >= 0xE0 {
                                0x8000
                                    | (u16::from(c[0] >> 3) << 10)
                                    | (u16::from(c[1] >> 3) << 5)
                                    | u16::from(c[2] >> 3)
                            } else {
                                (u16::from(c[3] >> 5) << 12)
                                    | (u16::from(c[0] >> 4) << 8)
                                    | (u16::from(c[1] >> 4) << 4)
                                    | u16::from(c[2] >> 4)
                            };
                            let [hi, lo] = val.to_be_bytes();
                            let off = blk_off + (ly * 4 + lx) * 2;
                            write_mem_byte(mem1, off, hi);
                            write_mem_byte(mem1, off + 1, lo);
                        }
                    }
                }
                EfbCopyFormat::Rgba8 => {
                    for ly in 0..4 {
                        for lx in 0..4 {
                            let c = sample_src(bx * 4 + lx, by * 4 + ly);
                            let off = blk_off + (ly * 4 + lx) * 2;
                            write_mem_byte(mem1, off, c[3]);
                            write_mem_byte(mem1, off + 1, c[0]);
                            write_mem_byte(mem1, off + 32, c[1]);
                            write_mem_byte(mem1, off + 33, c[2]);
                        }
                    }
                }
            }
        }
    }
}

/// Pre-allocated scratch buffers for EFB-to-XFB YUV422 encoding (zero hot-loop allocations).
#[derive(Clone, Debug)]
pub struct XfbScratch {
    scanline_y: [u8; EFB_WIDTH as usize + 2],
    scanline_u: [i8; EFB_WIDTH as usize + 2],
    scanline_v: [i8; EFB_WIDTH as usize + 2],
    /// Intermediate packed YUYV source rows before vertical Y-scaling (`640 * 528 * 2` bytes).
    yuyv_buf: Vec<u8>,
}

impl Default for XfbScratch {
    fn default() -> Self {
        Self {
            scanline_y: [0; EFB_WIDTH as usize + 2],
            scanline_u: [0; EFB_WIDTH as usize + 2],
            scanline_v: [0; EFB_WIDTH as usize + 2],
            yuyv_buf: vec![0u8; (EFB_WIDTH as usize) * (EFB_HEIGHT as usize) * 2],
        }
    }
}

/// Encodes an EFB rectangle to YUV422 (`YUYV`) XFB bytes in `mem1` (if non-empty) and
/// writes the decoded `RGBA8888` presentation frame into `out_rgba`.
///
/// Returns `(out_width, out_height)`.
#[allow(clippy::too_many_arguments)]
pub fn encode_efb_to_xfb(
    pe: &PeState,
    bp: &BpState,
    scratch: &mut XfbScratch,
    mem1: &mut [u8],
    out_rgba: &mut Vec<u8>,
    dest_addr: u32,
    dest_stride: u32,
    src_left: u16,
    src_top: u16,
    src_width: u16,
    src_height: u16,
    y_scale: f32,
    gamma: f32,
    clamp_top: bool,
    clamp_bottom: bool,
) -> (u32, u32) {
    let w = (src_width as usize).min(EFB_WIDTH as usize - src_left as usize);
    let h = (src_height as usize).min(EFB_HEIGHT as usize - src_top as usize);
    if w == 0 || h == 0 {
        return (0, 0);
    }

    let efb_fmt = bp.pixel_format();
    let coeffs = bp.copy_filter_coefficients();
    let c_top = u32::from(coeffs[0]) + u32::from(coeffs[1]);
    let c_mid = u32::from(coeffs[2]) + u32::from(coeffs[3]) + u32::from(coeffs[4]);
    let c_bot = u32::from(coeffs[5]) + u32::from(coeffs[6]);
    let use_gamma = (gamma - 1.0).abs() > 0.01;
    let gamma_rcp = if use_gamma { 1.0 / gamma } else { 1.0 };

    let left = src_left as usize;
    let top = src_top as usize;
    let bottom = top + h;
    let row_bytes = w * 2;

    for row in 0..h {
        let y = top + row;
        let y_prev = if clamp_top && y == top { y } else { y.saturating_sub(1) } as u16;
        let y_next =
            if clamp_bottom && y + 1 >= bottom { y } else { (y + 1).min(EFB_HEIGHT as usize - 1) }
                as u16;

        for i in 0..w {
            let x = (left + i) as u16;
            let p0 = pe.get_color_rgba(x, y_prev, efb_fmt);
            let p1 = pe.get_color_rgba(x, y as u16, efb_fmt);
            let p2 = pe.get_color_rgba(x, y_next, efb_fmt);

            let mut r =
                ((u32::from(p0[0]) * c_top + u32::from(p1[0]) * c_mid + u32::from(p2[0]) * c_bot)
                    >> 6)
                    .min(255) as u8;
            let mut g =
                ((u32::from(p0[1]) * c_top + u32::from(p1[1]) * c_mid + u32::from(p2[1]) * c_bot)
                    >> 6)
                    .min(255) as u8;
            let mut b =
                ((u32::from(p0[2]) * c_top + u32::from(p1[2]) * c_mid + u32::from(p2[2]) * c_bot)
                    >> 6)
                    .min(255) as u8;

            if use_gamma {
                r = ((f32::from(r) / 255.0).powf(gamma_rcp) * 255.0).clamp(0.0, 255.0) as u8;
                g = ((f32::from(g) / 255.0).powf(gamma_rcp) * 255.0).clamp(0.0, 255.0) as u8;
                b = ((f32::from(b) / 255.0).powf(gamma_rcp) * 255.0).clamp(0.0, 255.0) as u8;
            }

            let (yy, uu, vv) = rgb_to_yuv_bt601(r, g, b);
            scratch.scanline_y[i + 1] = yy;
            scratch.scanline_u[i + 1] = uu;
            scratch.scanline_v[i + 1] = vv;
        }
        scratch.scanline_y[0] = scratch.scanline_y[1];
        scratch.scanline_u[0] = scratch.scanline_u[1];
        scratch.scanline_v[0] = scratch.scanline_v[1];
        scratch.scanline_y[w + 1] = scratch.scanline_y[w];
        scratch.scanline_u[w + 1] = scratch.scanline_u[w];
        scratch.scanline_v[w + 1] = scratch.scanline_v[w];

        let dst_row = &mut scratch.yuyv_buf[row * row_bytes..(row + 1) * row_bytes];
        let mut x = 0usize;
        while x + 1 < w {
            let i = x + 1;
            let y0 = scratch.scanline_y[i].wrapping_add(16);
            let y1 = scratch.scanline_y[i + 1].wrapping_add(16);
            let u_mix = (i32::from(scratch.scanline_u[i - 1])
                + (i32::from(scratch.scanline_u[i]) << 1)
                + i32::from(scratch.scanline_u[i + 1]))
                >> 2;
            let v_mix = (i32::from(scratch.scanline_v[i - 1])
                + (i32::from(scratch.scanline_v[i]) << 1)
                + i32::from(scratch.scanline_v[i + 1]))
                >> 2;
            let u = (128 + u_mix).clamp(0, 255) as u8;
            let v = (128 + v_mix).clamp(0, 255) as u8;
            dst_row[x * 2] = y0;
            dst_row[x * 2 + 1] = u;
            dst_row[x * 2 + 2] = y1;
            dst_row[x * 2 + 3] = v;
            x += 2;
        }
        if (w & 1) != 0 {
            let last = w - 1;
            dst_row[last * 2] = scratch.scanline_y[w].wrapping_add(16);
            dst_row[last * 2 + 1] = (128 + i32::from(scratch.scanline_u[w])).clamp(0, 255) as u8;
        }
    }

    let dst_h = ((h as f32) * y_scale).round().clamp(1.0, EFB_HEIGHT as f32) as usize;
    let stride = if dest_stride > 0 { dest_stride as usize } else { row_bytes };

    if !mem1.is_empty() {
        let base = (dest_addr as usize) % mem1.len();
        for dy in 0..dst_h {
            let sy = (dy * h / dst_h).min(h - 1);
            let src_row = &scratch.yuyv_buf[sy * row_bytes..sy * row_bytes + row_bytes];
            let dst_off = base + dy * stride;
            if dst_off + row_bytes <= mem1.len() {
                mem1[dst_off..dst_off + row_bytes].copy_from_slice(src_row);
            }
        }
    }

    out_rgba.resize(w * dst_h * 4, 255);
    for dy in 0..dst_h {
        let sy = (dy * h / dst_h).min(h - 1);
        let src_row = &scratch.yuyv_buf[sy * row_bytes..sy * row_bytes + row_bytes];
        let rgba_row = &mut out_rgba[dy * w * 4..(dy + 1) * w * 4];
        decode_yuyv_row_to_rgba(rgba_row, src_row, w);
    }

    (w as u32, dst_h as u32)
}

/// Decodes a packed YUV422 (`YUYV`) XFB buffer into `RGBA8888`.
pub fn decode_xfb_to_rgba(
    dst_rgba: &mut [u8],
    src_yuyv: &[u8],
    width: usize,
    height: usize,
    stride: usize,
) {
    for y in 0..height {
        let src_off = y * stride;
        let dst_off = y * width * 4;
        if src_off + width * 2 > src_yuyv.len() || dst_off + width * 4 > dst_rgba.len() {
            break;
        }
        decode_yuyv_row_to_rgba(
            &mut dst_rgba[dst_off..dst_off + width * 4],
            &src_yuyv[src_off..src_off + width * 2],
            width,
        );
    }
}

fn decode_yuyv_row_to_rgba(dst_rgba: &mut [u8], src_yuyv: &[u8], width: usize) {
    let mut x = 0usize;
    while x + 1 < width {
        let y1 = f32::from(src_yuyv[x * 2]) - 16.0;
        let u = f32::from(src_yuyv[x * 2 + 1]) - 128.0;
        let y2 = f32::from(src_yuyv[x * 2 + 2]) - 16.0;
        let v = f32::from(src_yuyv[x * 2 + 3]) - 128.0;

        let r1 = (1.164 * y1 + 1.596 * v).clamp(0.0, 255.0) as u8;
        let g1 = (1.164 * y1 - 0.392 * u - 0.813 * v).clamp(0.0, 255.0) as u8;
        let b1 = (1.164 * y1 + 2.017 * u).clamp(0.0, 255.0) as u8;

        let r2 = (1.164 * y2 + 1.596 * v).clamp(0.0, 255.0) as u8;
        let g2 = (1.164 * y2 - 0.392 * u - 0.813 * v).clamp(0.0, 255.0) as u8;
        let b2 = (1.164 * y2 + 2.017 * u).clamp(0.0, 255.0) as u8;

        let off = x * 4;
        dst_rgba[off] = r1;
        dst_rgba[off + 1] = g1;
        dst_rgba[off + 2] = b1;
        dst_rgba[off + 3] = 255;
        dst_rgba[off + 4] = r2;
        dst_rgba[off + 5] = g2;
        dst_rgba[off + 6] = b2;
        dst_rgba[off + 7] = 255;
        x += 2;
    }
}

#[inline]
const fn rgb_to_y(rgba: [u8; 4]) -> u8 {
    let val = 4096u16 + 66 * (rgba[0] as u16) + 129 * (rgba[1] as u16) + 25 * (rgba[2] as u16);
    (val >> 8) as u8
}

#[inline]
const fn rgb_to_yuv_bt601(r: u8, g: u8, b: u8) -> (u8, i8, i8) {
    let y = 66u16 * (r as u16) + 129 * (g as u16) + 25 * (b as u16);
    let u = -38i16 * (r as i16) - 74 * (g as i16) + 112 * (b as i16);
    let v = 112i16 * (r as i16) - 94 * (g as i16) - 18 * (b as i16);
    let y_round = ((y >> 8) + ((y >> 7) & 1)) as u8;
    let u_round = ((u >> 8) + ((u >> 7) & 1)) as i8;
    let v_round = ((v >> 8) + ((v >> 7) & 1)) as i8;
    (y_round, u_round, v_round)
}

#[inline]
fn write_mem_byte(mem1: &mut [u8], off: usize, val: u8) {
    if off < mem1.len() {
        mem1[off] = val;
    }
}
