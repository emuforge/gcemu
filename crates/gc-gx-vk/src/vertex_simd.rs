//! SSSE3-accelerated Flipper GX vertex decoder modeled on Dolphin's
//! `VideoCommon/VertexLoaderX64.cpp` (`pshufb` + `psrad` + `cvtdq2ps` + `mulps`).
//!
//! Decodes dominant GameCube 3D vertex streams (bump-mapped NTB meshes, indexed
//! 3D meshes, and direct WGP immediate streams) directly into persistently mapped
//! [`RawGpuVertex`] / `XfPool` staging buffers with zero inner-loop function calls
//! and direct 128-bit streaming SIMD stores.

#![allow(clippy::too_many_arguments)]

use gc_gx::cp::{
    ColorFormat, CompiledVat, ComponentFormat, CpArray, CpState, RawGpuVertex, VertexCompFormat,
    convert_4_to_8, convert_5_to_8, convert_6_to_8,
};

#[cfg(target_arch = "x86_64")]
use std::sync::atomic::{AtomicU8, Ordering};

const _: () = {
    assert!(std::mem::size_of::<RawGpuVertex>() == 64);
    assert!(std::mem::offset_of!(RawGpuVertex, pos) == 0);
    assert!(std::mem::offset_of!(RawGpuVertex, mtx_a) == 12);
    assert!(std::mem::offset_of!(RawGpuVertex, nrm0) == 16);
    assert!(std::mem::offset_of!(RawGpuVertex, mtx_b) == 28);
};

/// Attempts to decode up to `count.min(out.len())` vertices using the x86_64 SSSE3
/// fast path, returning `Some(written)` on handled layouts or `None` to fall back to
/// [`CpState::decode_vertices_raw_slice`].
#[inline]
pub(crate) fn decode_vertices_raw_simd(
    cp: &CpState,
    stream: &[u8],
    count: usize,
    vat_idx: u8,
    xf_hdr_offset: u32,
    mem1: &[u8],
    out: &mut [RawGpuVertex],
    ext_pool: &mut [[u32; 4]],
    ext_base_word: u32,
    ext_written: &mut usize,
) -> Option<usize> {
    #[cfg(target_arch = "x86_64")]
    {
        if !has_ssse3() {
            return None;
        }
        let count = count.min(out.len());
        if count == 0 {
            return Some(0);
        }
        let compiled = cp.compiled_vat(vat_idx);
        let vtx_size = compiled.vertex_size as usize;
        if vtx_size == 0 || stream.len() < count.saturating_mul(vtx_size) {
            return None;
        }
        let out = &mut out[..count];
        let active_tex = &compiled.active_tex[..compiled.active_tex_count as usize];

        if compiled.mtx_mask <= 1
            && compiled.pos_comps == 3
            && matches!(compiled.pos_fmt, ComponentFormat::Short | ComponentFormat::Float)
            && compiled.col_mode[1] == VertexCompFormat::NotPresent
            && active_tex.len() <= 2
            && active_tex.iter().all(|t| t.tex_idx < 2 && t.comps == 2)
        {
            if compiled.norm_is_ntb
                && compiled.ext_words == 2
                && matches!(compiled.pos_mode, VertexCompFormat::Index16 | VertexCompFormat::Index8)
            {
                let pos_idx16 = compiled.pos_mode == VertexCompFormat::Index16;
                let pos_is_f32 = compiled.pos_fmt == ComponentFormat::Float;
                // SAFETY: `has_ssse3()` verified SSSE3 CPU support above.
                let written = unsafe {
                    match (pos_idx16, pos_is_f32) {
                        (true, true) => x64::decode_ntb_ssse3::<true, true>(
                            cp,
                            stream,
                            compiled,
                            xf_hdr_offset,
                            mem1,
                            out,
                            ext_pool,
                            ext_base_word,
                            ext_written,
                        ),
                        (true, false) => x64::decode_ntb_ssse3::<true, false>(
                            cp,
                            stream,
                            compiled,
                            xf_hdr_offset,
                            mem1,
                            out,
                            ext_pool,
                            ext_base_word,
                            ext_written,
                        ),
                        (false, true) => x64::decode_ntb_ssse3::<false, true>(
                            cp,
                            stream,
                            compiled,
                            xf_hdr_offset,
                            mem1,
                            out,
                            ext_pool,
                            ext_base_word,
                            ext_written,
                        ),
                        (false, false) => x64::decode_ntb_ssse3::<false, false>(
                            cp,
                            stream,
                            compiled,
                            xf_hdr_offset,
                            mem1,
                            out,
                            ext_pool,
                            ext_base_word,
                            ext_written,
                        ),
                    }
                };
                return Some(written);
            }

            if !compiled.needs_ext
                && matches!(compiled.pos_mode, VertexCompFormat::Index16 | VertexCompFormat::Index8)
            {
                let pos_idx16 = compiled.pos_mode == VertexCompFormat::Index16;
                let pos_is_f32 = compiled.pos_fmt == ComponentFormat::Float;
                let has_pos_mtx = compiled.mtx_mask == 1;
                // SAFETY: `has_ssse3()` verified SSSE3 CPU support above.
                let written = unsafe {
                    match (pos_idx16, pos_is_f32, has_pos_mtx) {
                        (true, true, false) => x64::decode_idx_ssse3::<true, true, false>(
                            cp,
                            stream,
                            compiled,
                            xf_hdr_offset,
                            mem1,
                            out,
                        ),
                        (true, true, true) => x64::decode_idx_ssse3::<true, true, true>(
                            cp,
                            stream,
                            compiled,
                            xf_hdr_offset,
                            mem1,
                            out,
                        ),
                        (true, false, false) => x64::decode_idx_ssse3::<true, false, false>(
                            cp,
                            stream,
                            compiled,
                            xf_hdr_offset,
                            mem1,
                            out,
                        ),
                        (true, false, true) => x64::decode_idx_ssse3::<true, false, true>(
                            cp,
                            stream,
                            compiled,
                            xf_hdr_offset,
                            mem1,
                            out,
                        ),
                        (false, true, false) => x64::decode_idx_ssse3::<false, true, false>(
                            cp,
                            stream,
                            compiled,
                            xf_hdr_offset,
                            mem1,
                            out,
                        ),
                        (false, true, true) => x64::decode_idx_ssse3::<false, true, true>(
                            cp,
                            stream,
                            compiled,
                            xf_hdr_offset,
                            mem1,
                            out,
                        ),
                        (false, false, false) => x64::decode_idx_ssse3::<false, false, false>(
                            cp,
                            stream,
                            compiled,
                            xf_hdr_offset,
                            mem1,
                            out,
                        ),
                        (false, false, true) => x64::decode_idx_ssse3::<false, false, true>(
                            cp,
                            stream,
                            compiled,
                            xf_hdr_offset,
                            mem1,
                            out,
                        ),
                    }
                };
                return Some(written);
            }

            if !compiled.needs_ext && compiled.pos_mode == VertexCompFormat::Direct {
                let pos_is_f32 = compiled.pos_fmt == ComponentFormat::Float;
                let has_pos_mtx = compiled.mtx_mask == 1;
                // SAFETY: `has_ssse3()` verified SSSE3 CPU support above.
                let written = unsafe {
                    match (pos_is_f32, has_pos_mtx) {
                        (true, false) => x64::decode_direct_ssse3::<true, false>(
                            cp,
                            stream,
                            compiled,
                            xf_hdr_offset,
                            mem1,
                            out,
                        ),
                        (true, true) => x64::decode_direct_ssse3::<true, true>(
                            cp,
                            stream,
                            compiled,
                            xf_hdr_offset,
                            mem1,
                            out,
                        ),
                        (false, false) => x64::decode_direct_ssse3::<false, false>(
                            cp,
                            stream,
                            compiled,
                            xf_hdr_offset,
                            mem1,
                            out,
                        ),
                        (false, true) => x64::decode_direct_ssse3::<false, true>(
                            cp,
                            stream,
                            compiled,
                            xf_hdr_offset,
                            mem1,
                            out,
                        ),
                    }
                };
                return Some(written);
            }
        }
        None
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (
            cp,
            stream,
            count,
            vat_idx,
            xf_hdr_offset,
            mem1,
            out,
            ext_pool,
            ext_base_word,
            ext_written,
        );
        None
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn has_ssse3() -> bool {
    static CACHED: AtomicU8 = AtomicU8::new(0);
    match CACHED.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => {
            let ok = std::arch::is_x86_feature_detected!("ssse3");
            CACHED.store(if ok { 2 } else { 1 }, Ordering::Relaxed);
            ok
        }
    }
}

#[inline(always)]
fn scalar_u8(buf: &[u8], off: usize) -> u8 {
    buf.get(off).copied().unwrap_or(0)
}

#[inline(always)]
fn scalar_u16_be(buf: &[u8], off: usize) -> u16 {
    if let Some(s) = buf.get(off..off + 2) {
        u16::from_be_bytes([s[0], s[1]])
    } else {
        u16::from_be_bytes([scalar_u8(buf, off), scalar_u8(buf, off + 1)])
    }
}

#[inline(always)]
fn scalar_f32_be(buf: &[u8], off: usize) -> f32 {
    if let Some(s) = buf.get(off..off + 4) {
        f32::from_bits(u32::from_be_bytes([s[0], s[1], s[2], s[3]]))
    } else {
        f32::from_bits(u32::from_be_bytes([
            scalar_u8(buf, off),
            scalar_u8(buf, off + 1),
            scalar_u8(buf, off + 2),
            scalar_u8(buf, off + 3),
        ]))
    }
}

#[inline(always)]
fn read_color_u32(buf: &[u8], off: usize, fmt: ColorFormat) -> u32 {
    let bytes = match fmt {
        ColorFormat::Rgba8888 => {
            if let Some(s) = buf.get(off..off + 4) {
                [s[0], s[1], s[2], s[3]]
            } else {
                [
                    scalar_u8(buf, off),
                    scalar_u8(buf, off + 1),
                    scalar_u8(buf, off + 2),
                    scalar_u8(buf, off + 3),
                ]
            }
        }
        ColorFormat::Rgb888x => {
            if let Some(s) = buf.get(off..off + 4) {
                [s[0], s[1], s[2], 255]
            } else {
                [scalar_u8(buf, off), scalar_u8(buf, off + 1), scalar_u8(buf, off + 2), 255]
            }
        }
        ColorFormat::Rgb888 => {
            if let Some(s) = buf.get(off..off + 3) {
                [s[0], s[1], s[2], 255]
            } else {
                [scalar_u8(buf, off), scalar_u8(buf, off + 1), scalar_u8(buf, off + 2), 255]
            }
        }
        ColorFormat::Rgb565 => {
            let val = scalar_u16_be(buf, off);
            [
                convert_5_to_8(((val >> 11) & 0x1F) as u8),
                convert_6_to_8(((val >> 5) & 0x3F) as u8),
                convert_5_to_8((val & 0x1F) as u8),
                255,
            ]
        }
        ColorFormat::Rgba4444 => {
            let b0 = scalar_u8(buf, off);
            let b1 = scalar_u8(buf, off + 1);
            [
                convert_4_to_8(b0 >> 4),
                convert_4_to_8(b0 & 0x0F),
                convert_4_to_8(b1 >> 4),
                convert_4_to_8(b1 & 0x0F),
            ]
        }
        ColorFormat::Rgba6666 => {
            let val = (u32::from(scalar_u8(buf, off)) << 16)
                | (u32::from(scalar_u8(buf, off + 1)) << 8)
                | u32::from(scalar_u8(buf, off + 2));
            [
                convert_6_to_8(((val >> 18) & 0x3F) as u8),
                convert_6_to_8(((val >> 12) & 0x3F) as u8),
                convert_6_to_8(((val >> 6) & 0x3F) as u8),
                convert_6_to_8((val & 0x3F) as u8),
            ]
        }
    };
    u32::from_le_bytes(bytes)
}

#[cold]
fn read_vec3_scalar(buf: &[u8], off: usize, fmt: ComponentFormat, scale: f32) -> [f32; 3] {
    match fmt {
        ComponentFormat::Float => [
            scalar_f32_be(buf, off) * scale,
            scalar_f32_be(buf, off + 4) * scale,
            scalar_f32_be(buf, off + 8) * scale,
        ],
        ComponentFormat::Short => [
            f32::from(scalar_u16_be(buf, off) as i16) * scale,
            f32::from(scalar_u16_be(buf, off + 2) as i16) * scale,
            f32::from(scalar_u16_be(buf, off + 4) as i16) * scale,
        ],
        ComponentFormat::UShort => [
            f32::from(scalar_u16_be(buf, off)) * scale,
            f32::from(scalar_u16_be(buf, off + 2)) * scale,
            f32::from(scalar_u16_be(buf, off + 4)) * scale,
        ],
        ComponentFormat::Byte => [
            f32::from(scalar_u8(buf, off) as i8) * scale,
            f32::from(scalar_u8(buf, off + 1) as i8) * scale,
            f32::from(scalar_u8(buf, off + 2) as i8) * scale,
        ],
        ComponentFormat::UByte => [
            f32::from(scalar_u8(buf, off)) * scale,
            f32::from(scalar_u8(buf, off + 1)) * scale,
            f32::from(scalar_u8(buf, off + 2)) * scale,
        ],
    }
}

#[inline(always)]
fn read_vec2_scalar(buf: &[u8], off: usize, fmt: ComponentFormat, scale: f32) -> [f32; 2] {
    match fmt {
        ComponentFormat::Float => {
            [scalar_f32_be(buf, off) * scale, scalar_f32_be(buf, off + 4) * scale]
        }
        ComponentFormat::Short => [
            f32::from(scalar_u16_be(buf, off) as i16) * scale,
            f32::from(scalar_u16_be(buf, off + 2) as i16) * scale,
        ],
        ComponentFormat::UShort => [
            f32::from(scalar_u16_be(buf, off)) * scale,
            f32::from(scalar_u16_be(buf, off + 2)) * scale,
        ],
        ComponentFormat::Byte => [
            f32::from(scalar_u8(buf, off) as i8) * scale,
            f32::from(scalar_u8(buf, off + 1) as i8) * scale,
        ],
        ComponentFormat::UByte => {
            [f32::from(scalar_u8(buf, off)) * scale, f32::from(scalar_u8(buf, off + 1)) * scale]
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x64 {
    use super::*;
    use std::arch::x86_64::{
        __m128, __m128i, _mm_castps_si128, _mm_castsi128_ps, _mm_cvtepi32_ps, _mm_cvtsi32_si128,
        _mm_loadl_epi64, _mm_loadu_si128, _mm_mul_ps, _mm_set1_ps, _mm_setr_epi8, _mm_setr_ps,
        _mm_setzero_ps, _mm_shuffle_epi8, _mm_srai_epi32, _mm_storel_epi64, _mm_storeu_ps,
    };

    #[inline(always)]
    fn decode_col0_slot(
        chunk: &[u8],
        mem1: &[u8],
        off: usize,
        mode: VertexCompFormat,
        fmt: ColorFormat,
        base: u32,
        stride: u32,
    ) -> u32 {
        match mode {
            VertexCompFormat::NotPresent => 0xFF00_0000,
            VertexCompFormat::Index16 => {
                let idx = u32::from(u16::from_be_bytes([chunk[off], chunk[off + 1]]));
                let addr = base.wrapping_add(idx.wrapping_mul(stride)) as usize;
                read_color_u32(mem1, addr, fmt)
            }
            VertexCompFormat::Index8 => {
                let idx = u32::from(chunk[off]);
                let addr = base.wrapping_add(idx.wrapping_mul(stride)) as usize;
                read_color_u32(mem1, addr, fmt)
            }
            VertexCompFormat::Direct => read_color_u32(chunk, off, fmt),
        }
    }

    macro_rules! load_f32x3_v {
        ($buf:expr, $off:expr, $shuf:expr) => {{
            let buf: &[u8] = $buf;
            let off: usize = $off;
            if off + 16 <= buf.len() {
                // SAFETY: Bounds check above guarantees `off..off + 16` is inside `buf`.
                let raw = unsafe { _mm_loadu_si128(buf.as_ptr().add(off).cast::<__m128i>()) };
                _mm_castsi128_ps(_mm_shuffle_epi8(raw, $shuf))
            } else {
                let a = read_vec3_scalar(buf, off, ComponentFormat::Float, 1.0);
                _mm_setr_ps(a[0], a[1], a[2], 0.0)
            }
        }};
    }

    macro_rules! load_i16x3_v {
        ($buf:expr, $off:expr, $shuf:expr, $scale_v:expr, $scale:expr) => {{
            let buf: &[u8] = $buf;
            let off: usize = $off;
            if off + 8 <= buf.len() {
                // SAFETY: Bounds check above guarantees `off..off + 8` is inside `buf`.
                let raw = unsafe { _mm_loadl_epi64(buf.as_ptr().add(off).cast::<__m128i>()) };
                let sh = _mm_shuffle_epi8(raw, $shuf);
                _mm_mul_ps(_mm_cvtepi32_ps(_mm_srai_epi32(sh, 16)), $scale_v)
            } else {
                let a = read_vec3_scalar(buf, off, ComponentFormat::Short, $scale);
                _mm_setr_ps(a[0], a[1], a[2], 0.0)
            }
        }};
    }

    macro_rules! load_i8x3_v {
        ($buf:expr, $off:expr, $shuf:expr, $scale_v:expr, $scale:expr) => {{
            let buf: &[u8] = $buf;
            let off: usize = $off;
            if off + 4 <= buf.len() {
                // SAFETY: Bounds check above guarantees `off..off + 4` is inside `buf`.
                let w = unsafe { buf.as_ptr().add(off).cast::<i32>().read_unaligned() };
                let sh = _mm_shuffle_epi8(_mm_cvtsi32_si128(w), $shuf);
                _mm_mul_ps(_mm_cvtepi32_ps(_mm_srai_epi32(sh, 24)), $scale_v)
            } else {
                let a = read_vec3_scalar(buf, off, ComponentFormat::Byte, $scale);
                _mm_setr_ps(a[0], a[1], a[2], 0.0)
            }
        }};
    }

    macro_rules! load_vec3_v {
        ($buf:expr, $off:expr, $fmt:expr, $scale_v:expr, $scale:expr, $shuf_f32:expr, $shuf_i16:expr, $shuf_u16:expr, $shuf_i8:expr, $shuf_u8:expr) => {{
            let buf: &[u8] = $buf;
            let off: usize = $off;
            match $fmt {
                ComponentFormat::Byte => load_i8x3_v!(buf, off, $shuf_i8, $scale_v, $scale),
                ComponentFormat::Short => load_i16x3_v!(buf, off, $shuf_i16, $scale_v, $scale),
                ComponentFormat::Float => load_f32x3_v!(buf, off, $shuf_f32),
                ComponentFormat::UShort => {
                    if off + 8 <= buf.len() {
                        let raw = {
                            // SAFETY: Bounds check above guarantees `off..off + 8` is inside `buf`.
                            unsafe { _mm_loadl_epi64(buf.as_ptr().add(off).cast::<__m128i>()) }
                        };
                        _mm_mul_ps(_mm_cvtepi32_ps(_mm_shuffle_epi8(raw, $shuf_u16)), $scale_v)
                    } else {
                        let a = read_vec3_scalar(buf, off, $fmt, $scale);
                        _mm_setr_ps(a[0], a[1], a[2], 0.0)
                    }
                }
                ComponentFormat::UByte => {
                    if off + 4 <= buf.len() {
                        // SAFETY: Bounds check above guarantees `off..off + 4` is inside `buf`.
                        let w = unsafe { buf.as_ptr().add(off).cast::<i32>().read_unaligned() };
                        _mm_mul_ps(
                            _mm_cvtepi32_ps(_mm_shuffle_epi8(_mm_cvtsi32_si128(w), $shuf_u8)),
                            $scale_v,
                        )
                    } else {
                        let a = read_vec3_scalar(buf, off, $fmt, $scale);
                        _mm_setr_ps(a[0], a[1], a[2], 0.0)
                    }
                }
            }
        }};
    }

    macro_rules! store_tex_slot {
        ($dst_uv:expr, $chunk:expr, $mem1:expr, $tc:expr, $base:expr, $stride:expr, $scale_v:expr, $shuf_f32_2:expr, $shuf_i16_2:expr, $shuf_u16_2:expr) => {{
            let tc = $tc;
            let toff = usize::from(tc.byte_off);
            let (src, off): (&[u8], usize) = match tc.mode {
                VertexCompFormat::Index16 => {
                    let idx = u32::from(u16::from_be_bytes([$chunk[toff], $chunk[toff + 1]]));
                    ($mem1, $base.wrapping_add(idx.wrapping_mul($stride)) as usize)
                }
                VertexCompFormat::Index8 => {
                    let idx = u32::from($chunk[toff]);
                    ($mem1, $base.wrapping_add(idx.wrapping_mul($stride)) as usize)
                }
                VertexCompFormat::Direct => ($chunk, toff),
                VertexCompFormat::NotPresent => ($chunk, 0),
            };
            if tc.mode != VertexCompFormat::NotPresent {
                let lane = (tc.tex_idx as usize) * 2;
                match tc.fmt {
                    ComponentFormat::Short if off + 4 <= src.len() => {
                        // SAFETY: Bounds check guarantees `off..off + 4` in `src` and `lane + 2 <= 4`.
                        unsafe {
                            let w = src.as_ptr().add(off).cast::<i32>().read_unaligned();
                            let sh = _mm_shuffle_epi8(_mm_cvtsi32_si128(w), $shuf_i16_2);
                            let f = _mm_mul_ps(_mm_cvtepi32_ps(_mm_srai_epi32(sh, 16)), $scale_v);
                            _mm_storel_epi64($dst_uv.as_mut_ptr().add(lane).cast::<__m128i>(), _mm_castps_si128(f));
                        }
                    }
                    ComponentFormat::Float if off + 8 <= src.len() => {
                        // SAFETY: Bounds check guarantees `off..off + 8` in `src` and `lane + 2 <= 4`.
                        unsafe {
                            let raw = _mm_loadl_epi64(src.as_ptr().add(off).cast::<__m128i>());
                            let f = _mm_castsi128_ps(_mm_shuffle_epi8(raw, $shuf_f32_2));
                            _mm_storel_epi64($dst_uv.as_mut_ptr().add(lane).cast::<__m128i>(), _mm_castps_si128(f));
                        }
                    }
                    ComponentFormat::UShort if off + 4 <= src.len() => {
                        // SAFETY: Bounds check guarantees `off..off + 4` in `src` and `lane + 2 <= 4`.
                        unsafe {
                            let w = src.as_ptr().add(off).cast::<i32>().read_unaligned();
                            let sh = _mm_shuffle_epi8(_mm_cvtsi32_si128(w), $shuf_u16_2);
                            let f = _mm_mul_ps(_mm_cvtepi32_ps(sh), $scale_v);
                            _mm_storel_epi64($dst_uv.as_mut_ptr().add(lane).cast::<__m128i>(), _mm_castps_si128(f));
                        }
                    }
                    _ => {
                        let st = read_vec2_scalar(src, off, tc.fmt, tc.scale);
                        $dst_uv[lane] = st[0];
                        $dst_uv[lane + 1] = st[1];
                    }
                }
            }
        }};
    }

    /// SSSE3 decoder for bump-mapped NTB indexed 3D meshes (`ext_words == 2`).
    #[target_feature(enable = "ssse3")]
    pub(super) fn decode_ntb_ssse3<const POS_IDX16: bool, const POS_IS_F32: bool>(
        cp: &CpState,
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
        let base_mtx_a = cp.matrix_index_a & 0x3FFF_FFFF;
        let base_mtx_b = cp.matrix_index_b & 0x00FF_FFFF;

        let pos_off = usize::from(compiled.pos_off);
        let pos_scale = compiled.pos_scale;
        let pos_scale_v = _mm_set1_ps(pos_scale);
        let pos_base = cp.array_bases[CpArray::Position as usize];
        let pos_stride = cp.array_strides[CpArray::Position as usize];

        let shuf_f32 = _mm_setr_epi8(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, -1, -1, -1, -1);
        let shuf_i16 = _mm_setr_epi8(-1, -1, 1, 0, -1, -1, 3, 2, -1, -1, 5, 4, -1, -1, -1, -1);
        let shuf_u16 = _mm_setr_epi8(1, 0, -1, -1, 3, 2, -1, -1, 5, 4, -1, -1, -1, -1, -1, -1);
        let shuf_i8_0 = _mm_setr_epi8(-1, -1, -1, 0, -1, -1, -1, 1, -1, -1, -1, 2, -1, -1, -1, -1);
        let shuf_i8_1 = _mm_setr_epi8(-1, -1, -1, 3, -1, -1, -1, 4, -1, -1, -1, 5, -1, -1, -1, -1);
        let shuf_i8_2 = _mm_setr_epi8(-1, -1, -1, 6, -1, -1, -1, 7, -1, -1, -1, 8, -1, -1, -1, -1);
        let shuf_u8 = _mm_setr_epi8(0, -1, -1, -1, 1, -1, -1, -1, 2, -1, -1, -1, -1, -1, -1, -1);
        let shuf_f32_2 = _mm_setr_epi8(3, 2, 1, 0, 7, 6, 5, 4, -1, -1, -1, -1, -1, -1, -1, -1);
        let shuf_i16_2 = _mm_setr_epi8(-1, -1, 1, 0, -1, -1, 3, 2, -1, -1, -1, -1, -1, -1, -1, -1);
        let shuf_u16_2 = _mm_setr_epi8(1, 0, -1, -1, 3, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        let pos_shuf = if POS_IS_F32 { shuf_f32 } else { shuf_i16 };

        let norm_off = usize::from(compiled.norm_off);
        let norm_mode = compiled.norm_mode;
        let norm_fmt = compiled.norm_fmt;
        let norm_scale = compiled.norm_scale;
        let norm_scale_v = _mm_set1_ps(norm_scale);
        let norm_index3 = compiled.norm_index3;
        let norm_base = cp.array_bases[CpArray::Normal as usize];
        let norm_stride = cp.array_strides[CpArray::Normal as usize];
        let norm_elem = norm_fmt.byte_size() as usize;

        let col0_off = usize::from(compiled.col_off[0]);
        let col0_mode = compiled.col_mode[0];
        let col0_fmt = compiled.col_fmt[0];
        let col0_base = cp.array_bases[CpArray::Color0 as usize];
        let col0_stride = cp.array_strides[CpArray::Color0 as usize];

        let active_tex = &compiled.active_tex[..compiled.active_tex_count as usize];
        let t0 = active_tex.first().copied();
        let t1 = active_tex.get(1).copied();
        let (t0_base, t0_stride, t0_scale_v) = t0.map_or((0, 0, _mm_set1_ps(1.0)), |t| {
            (
                cp.array_bases[t.array_idx as usize],
                cp.array_strides[t.array_idx as usize],
                _mm_set1_ps(t.scale),
            )
        });
        let (t1_base, t1_stride, t1_scale_v) = t1.map_or((0, 0, _mm_set1_ps(1.0)), |t| {
            (
                cp.array_bases[t.array_idx as usize],
                cp.array_strides[t.array_idx as usize],
                _mm_set1_ps(t.scale),
            )
        });

        let mut written = 0usize;
        let mut local_word = *ext_written;
        let ext_len = ext_pool.len();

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
            let pos_v: __m128 = if POS_IS_F32 {
                load_f32x3_v!(mem1, pos_addr, pos_shuf)
            } else {
                load_i16x3_v!(mem1, pos_addr, pos_shuf, pos_scale_v, pos_scale)
            };

            let (n0_v, n1_v, n2_v): (__m128, __m128, __m128) = if !norm_index3
                && norm_fmt == ComponentFormat::Byte
                && matches!(norm_mode, VertexCompFormat::Index8 | VertexCompFormat::Index16)
            {
                let idx = if norm_mode == VertexCompFormat::Index16 {
                    u32::from(u16::from_be_bytes([chunk[norm_off], chunk[norm_off + 1]]))
                } else {
                    u32::from(chunk[norm_off])
                };
                let off = norm_base.wrapping_add(idx.wrapping_mul(norm_stride)) as usize;
                if off + 16 <= mem1.len() {
                    // Single 16-byte load decodes all 9 bytes of N/B/T in parallel!
                    // SAFETY: Bounds check above guarantees `off..off + 16` is inside `mem1`.
                    let raw = unsafe { _mm_loadu_si128(mem1.as_ptr().add(off).cast::<__m128i>()) };
                    (
                        _mm_mul_ps(
                            _mm_cvtepi32_ps(_mm_srai_epi32(_mm_shuffle_epi8(raw, shuf_i8_0), 24)),
                            norm_scale_v,
                        ),
                        _mm_mul_ps(
                            _mm_cvtepi32_ps(_mm_srai_epi32(_mm_shuffle_epi8(raw, shuf_i8_1), 24)),
                            norm_scale_v,
                        ),
                        _mm_mul_ps(
                            _mm_cvtepi32_ps(_mm_srai_epi32(_mm_shuffle_epi8(raw, shuf_i8_2), 24)),
                            norm_scale_v,
                        ),
                    )
                } else {
                    let a0 = read_vec3_scalar(mem1, off, norm_fmt, norm_scale);
                    let a1 = read_vec3_scalar(mem1, off + 3, norm_fmt, norm_scale);
                    let a2 = read_vec3_scalar(mem1, off + 6, norm_fmt, norm_scale);
                    (
                        _mm_setr_ps(a0[0], a0[1], a0[2], 0.0),
                        _mm_setr_ps(a1[0], a1[1], a1[2], 0.0),
                        _mm_setr_ps(a2[0], a2[1], a2[2], 0.0),
                    )
                }
            } else if norm_index3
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
                let off0 = norm_base.wrapping_add(idx0.wrapping_mul(norm_stride)) as usize;
                let off1 = (norm_base.wrapping_add(idx1.wrapping_mul(norm_stride)) as usize)
                    + 3 * norm_elem;
                let off2 = (norm_base.wrapping_add(idx2.wrapping_mul(norm_stride)) as usize)
                    + 6 * norm_elem;
                match norm_fmt {
                    ComponentFormat::Byte => (
                        load_i8x3_v!(mem1, off0, shuf_i8_0, norm_scale_v, norm_scale),
                        load_i8x3_v!(mem1, off1, shuf_i8_0, norm_scale_v, norm_scale),
                        load_i8x3_v!(mem1, off2, shuf_i8_0, norm_scale_v, norm_scale),
                    ),
                    ComponentFormat::Short => (
                        load_i16x3_v!(mem1, off0, shuf_i16, norm_scale_v, norm_scale),
                        load_i16x3_v!(mem1, off1, shuf_i16, norm_scale_v, norm_scale),
                        load_i16x3_v!(mem1, off2, shuf_i16, norm_scale_v, norm_scale),
                    ),
                    _ => (
                        load_vec3_v!(
                            mem1,
                            off0,
                            norm_fmt,
                            norm_scale_v,
                            norm_scale,
                            shuf_f32,
                            shuf_i16,
                            shuf_u16,
                            shuf_i8_0,
                            shuf_u8
                        ),
                        load_vec3_v!(
                            mem1,
                            off1,
                            norm_fmt,
                            norm_scale_v,
                            norm_scale,
                            shuf_f32,
                            shuf_i16,
                            shuf_u16,
                            shuf_i8_0,
                            shuf_u8
                        ),
                        load_vec3_v!(
                            mem1,
                            off2,
                            norm_fmt,
                            norm_scale_v,
                            norm_scale,
                            shuf_f32,
                            shuf_i16,
                            shuf_u16,
                            shuf_i8_0,
                            shuf_u8
                        ),
                    ),
                }
            } else if norm_mode == VertexCompFormat::NotPresent {
                (_mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps())
            } else {
                let (src, base_off) = match norm_mode {
                    VertexCompFormat::Direct => (chunk, norm_off),
                    VertexCompFormat::Index16 => {
                        let idx =
                            u32::from(u16::from_be_bytes([chunk[norm_off], chunk[norm_off + 1]]));
                        (mem1, norm_base.wrapping_add(idx.wrapping_mul(norm_stride)) as usize)
                    }
                    VertexCompFormat::Index8 => {
                        let idx = u32::from(chunk[norm_off]);
                        (mem1, norm_base.wrapping_add(idx.wrapping_mul(norm_stride)) as usize)
                    }
                    VertexCompFormat::NotPresent => unreachable!(),
                };
                (
                    load_vec3_v!(
                        src,
                        base_off,
                        norm_fmt,
                        norm_scale_v,
                        norm_scale,
                        shuf_f32,
                        shuf_i16,
                        shuf_u16,
                        shuf_i8_0,
                        shuf_u8
                    ),
                    load_vec3_v!(
                        src,
                        base_off + 3 * norm_elem,
                        norm_fmt,
                        norm_scale_v,
                        norm_scale,
                        shuf_f32,
                        shuf_i16,
                        shuf_u16,
                        shuf_i8_0,
                        shuf_u8
                    ),
                    load_vec3_v!(
                        src,
                        base_off + 6 * norm_elem,
                        norm_fmt,
                        norm_scale_v,
                        norm_scale,
                        shuf_f32,
                        shuf_i16,
                        shuf_u16,
                        shuf_i8_0,
                        shuf_u8
                    ),
                )
            };

            let color0 = decode_col0_slot(
                chunk,
                mem1,
                col0_off,
                col0_mode,
                col0_fmt,
                col0_base,
                col0_stride,
            );

            let ext_off = if local_word + 2 <= ext_len {
                // SAFETY: Bounds check guarantees `local_word..local_word + 2` in `ext_pool`,
                // and each `[u32; 4]` is 16 writable bytes matching `_mm_storeu_ps`.
                unsafe {
                    let p = ext_pool.as_mut_ptr().add(local_word).cast::<f32>();
                    _mm_storeu_ps(p, n1_v);
                    _mm_storeu_ps(p.add(4), n2_v);
                }
                let off = ext_base_word + (local_word as u32) + 1;
                local_word += 2;
                off
            } else {
                0
            };

            let dst = &mut out[written];
            // SAFETY: Compile-time layout assertions guarantee `pos` (0..12) + `mtx_a` (12..16)
            // and `nrm0` (16..28) + `mtx_b` (28..32) are contiguous 16-byte spans of `RawGpuVertex`.
            unsafe {
                let p = (dst as *mut RawGpuVertex).cast::<f32>();
                _mm_storeu_ps(p, pos_v);
                _mm_storeu_ps(p.add(4), n0_v);
            }
            dst.mtx_a = mtx_a;
            dst.mtx_b = base_mtx_b;
            dst.color0 = color0;
            dst.color1 = 0xFF00_0000;
            dst.xf_hdr_off = xf_hdr_offset;
            dst.ext_off = ext_off;
            dst.uv01 = [0.0; 4];
            if let Some(tc) = t0 {
                store_tex_slot!(
                    dst.uv01, chunk, mem1, tc, t0_base, t0_stride, t0_scale_v, shuf_f32_2,
                    shuf_i16_2, shuf_u16_2
                );
            }
            if let Some(tc) = t1 {
                store_tex_slot!(
                    dst.uv01, chunk, mem1, tc, t1_base, t1_stride, t1_scale_v, shuf_f32_2,
                    shuf_i16_2, shuf_u16_2
                );
            }
            written += 1;
        }
        *ext_written = local_word;
        written
    }

    /// SSSE3 decoder for indexed non-NTB 3D meshes.
    #[target_feature(enable = "ssse3")]
    pub(super) fn decode_idx_ssse3<
        const POS_IDX16: bool,
        const POS_IS_F32: bool,
        const HAS_POS_MTX: bool,
    >(
        cp: &CpState,
        stream: &[u8],
        compiled: &CompiledVat,
        xf_hdr_offset: u32,
        mem1: &[u8],
        out: &mut [RawGpuVertex],
    ) -> usize {
        let vtx_size = compiled.vertex_size as usize;
        let base_mtx_a = cp.matrix_index_a & 0x3FFF_FFFF;
        let base_mtx_b = cp.matrix_index_b & 0x00FF_FFFF;

        let pos_off = usize::from(compiled.pos_off);
        let pos_scale = compiled.pos_scale;
        let pos_scale_v = _mm_set1_ps(pos_scale);
        let pos_base = cp.array_bases[CpArray::Position as usize];
        let pos_stride = cp.array_strides[CpArray::Position as usize];

        let shuf_f32 = _mm_setr_epi8(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, -1, -1, -1, -1);
        let shuf_i16 = _mm_setr_epi8(-1, -1, 1, 0, -1, -1, 3, 2, -1, -1, 5, 4, -1, -1, -1, -1);
        let shuf_u16 = _mm_setr_epi8(1, 0, -1, -1, 3, 2, -1, -1, 5, 4, -1, -1, -1, -1, -1, -1);
        let shuf_i8 = _mm_setr_epi8(-1, -1, -1, 0, -1, -1, -1, 1, -1, -1, -1, 2, -1, -1, -1, -1);
        let shuf_u8 = _mm_setr_epi8(0, -1, -1, -1, 1, -1, -1, -1, 2, -1, -1, -1, -1, -1, -1, -1);
        let shuf_f32_2 = _mm_setr_epi8(3, 2, 1, 0, 7, 6, 5, 4, -1, -1, -1, -1, -1, -1, -1, -1);
        let shuf_i16_2 = _mm_setr_epi8(-1, -1, 1, 0, -1, -1, 3, 2, -1, -1, -1, -1, -1, -1, -1, -1);
        let shuf_u16_2 = _mm_setr_epi8(1, 0, -1, -1, 3, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        let pos_shuf = if POS_IS_F32 { shuf_f32 } else { shuf_i16 };

        let norm_off = usize::from(compiled.norm_off);
        let norm_mode = compiled.norm_mode;
        let norm_fmt = compiled.norm_fmt;
        let norm_scale = compiled.norm_scale;
        let norm_scale_v = _mm_set1_ps(norm_scale);
        let norm_base = cp.array_bases[CpArray::Normal as usize];
        let norm_stride = cp.array_strides[CpArray::Normal as usize];

        let col0_off = usize::from(compiled.col_off[0]);
        let col0_mode = compiled.col_mode[0];
        let col0_fmt = compiled.col_fmt[0];
        let col0_base = cp.array_bases[CpArray::Color0 as usize];
        let col0_stride = cp.array_strides[CpArray::Color0 as usize];

        let active_tex = &compiled.active_tex[..compiled.active_tex_count as usize];
        let t0 = active_tex.first().copied();
        let t1 = active_tex.get(1).copied();
        let (t0_base, t0_stride, t0_scale_v) = t0.map_or((0, 0, _mm_set1_ps(1.0)), |t| {
            (
                cp.array_bases[t.array_idx as usize],
                cp.array_strides[t.array_idx as usize],
                _mm_set1_ps(t.scale),
            )
        });
        let (t1_base, t1_stride, t1_scale_v) = t1.map_or((0, 0, _mm_set1_ps(1.0)), |t| {
            (
                cp.array_bases[t.array_idx as usize],
                cp.array_strides[t.array_idx as usize],
                _mm_set1_ps(t.scale),
            )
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
            let pos_v = if POS_IS_F32 {
                load_f32x3_v!(mem1, pos_addr, pos_shuf)
            } else {
                load_i16x3_v!(mem1, pos_addr, pos_shuf, pos_scale_v, pos_scale)
            };

            let n0_v = match norm_mode {
                VertexCompFormat::NotPresent => _mm_setzero_ps(),
                VertexCompFormat::Index16 => {
                    let idx = u32::from(u16::from_be_bytes([chunk[norm_off], chunk[norm_off + 1]]));
                    let off = norm_base.wrapping_add(idx.wrapping_mul(norm_stride)) as usize;
                    load_vec3_v!(
                        mem1,
                        off,
                        norm_fmt,
                        norm_scale_v,
                        norm_scale,
                        shuf_f32,
                        shuf_i16,
                        shuf_u16,
                        shuf_i8,
                        shuf_u8
                    )
                }
                VertexCompFormat::Index8 => {
                    let idx = u32::from(chunk[norm_off]);
                    let off = norm_base.wrapping_add(idx.wrapping_mul(norm_stride)) as usize;
                    load_vec3_v!(
                        mem1,
                        off,
                        norm_fmt,
                        norm_scale_v,
                        norm_scale,
                        shuf_f32,
                        shuf_i16,
                        shuf_u16,
                        shuf_i8,
                        shuf_u8
                    )
                }
                VertexCompFormat::Direct => {
                    load_vec3_v!(
                        chunk,
                        norm_off,
                        norm_fmt,
                        norm_scale_v,
                        norm_scale,
                        shuf_f32,
                        shuf_i16,
                        shuf_u16,
                        shuf_i8,
                        shuf_u8
                    )
                }
            };

            let color0 = decode_col0_slot(
                chunk,
                mem1,
                col0_off,
                col0_mode,
                col0_fmt,
                col0_base,
                col0_stride,
            );

            let dst = &mut out[written];
            // SAFETY: Compile-time layout assertions guarantee 16-byte spans for `pos+mtx_a` and `nrm0+mtx_b`.
            unsafe {
                let p = (dst as *mut RawGpuVertex).cast::<f32>();
                _mm_storeu_ps(p, pos_v);
                _mm_storeu_ps(p.add(4), n0_v);
            }
            dst.mtx_a = mtx_a;
            dst.mtx_b = base_mtx_b;
            dst.color0 = color0;
            dst.color1 = 0xFF00_0000;
            dst.xf_hdr_off = xf_hdr_offset;
            dst.ext_off = 0;
            dst.uv01 = [0.0; 4];
            if let Some(tc) = t0 {
                store_tex_slot!(
                    dst.uv01, chunk, mem1, tc, t0_base, t0_stride, t0_scale_v, shuf_f32_2,
                    shuf_i16_2, shuf_u16_2
                );
            }
            if let Some(tc) = t1 {
                store_tex_slot!(
                    dst.uv01, chunk, mem1, tc, t1_base, t1_stride, t1_scale_v, shuf_f32_2,
                    shuf_i16_2, shuf_u16_2
                );
            }
            written += 1;
        }
        written
    }

    /// SSSE3 decoder for direct immediate-mode 3D vertex streams.
    #[target_feature(enable = "ssse3")]
    pub(super) fn decode_direct_ssse3<const POS_IS_F32: bool, const HAS_POS_MTX: bool>(
        cp: &CpState,
        stream: &[u8],
        compiled: &CompiledVat,
        xf_hdr_offset: u32,
        mem1: &[u8],
        out: &mut [RawGpuVertex],
    ) -> usize {
        let vtx_size = compiled.vertex_size as usize;
        let base_mtx_a = cp.matrix_index_a & 0x3FFF_FFFF;
        let base_mtx_b = cp.matrix_index_b & 0x00FF_FFFF;

        let pos_off = usize::from(compiled.pos_off);
        let pos_scale = compiled.pos_scale;
        let pos_scale_v = _mm_set1_ps(pos_scale);

        let shuf_f32 = _mm_setr_epi8(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, -1, -1, -1, -1);
        let shuf_i16 = _mm_setr_epi8(-1, -1, 1, 0, -1, -1, 3, 2, -1, -1, 5, 4, -1, -1, -1, -1);
        let shuf_u16 = _mm_setr_epi8(1, 0, -1, -1, 3, 2, -1, -1, 5, 4, -1, -1, -1, -1, -1, -1);
        let shuf_i8 = _mm_setr_epi8(-1, -1, -1, 0, -1, -1, -1, 1, -1, -1, -1, 2, -1, -1, -1, -1);
        let shuf_u8 = _mm_setr_epi8(0, -1, -1, -1, 1, -1, -1, -1, 2, -1, -1, -1, -1, -1, -1, -1);
        let shuf_f32_2 = _mm_setr_epi8(3, 2, 1, 0, 7, 6, 5, 4, -1, -1, -1, -1, -1, -1, -1, -1);
        let shuf_i16_2 = _mm_setr_epi8(-1, -1, 1, 0, -1, -1, 3, 2, -1, -1, -1, -1, -1, -1, -1, -1);
        let shuf_u16_2 = _mm_setr_epi8(1, 0, -1, -1, 3, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        let pos_shuf = if POS_IS_F32 { shuf_f32 } else { shuf_i16 };

        let norm_off = usize::from(compiled.norm_off);
        let norm_mode = compiled.norm_mode;
        let norm_fmt = compiled.norm_fmt;
        let norm_scale = compiled.norm_scale;
        let norm_scale_v = _mm_set1_ps(norm_scale);
        let norm_base = cp.array_bases[CpArray::Normal as usize];
        let norm_stride = cp.array_strides[CpArray::Normal as usize];

        let col0_off = usize::from(compiled.col_off[0]);
        let col0_mode = compiled.col_mode[0];
        let col0_fmt = compiled.col_fmt[0];
        let col0_base = cp.array_bases[CpArray::Color0 as usize];
        let col0_stride = cp.array_strides[CpArray::Color0 as usize];

        let active_tex = &compiled.active_tex[..compiled.active_tex_count as usize];
        let t0 = active_tex.first().copied();
        let t1 = active_tex.get(1).copied();
        let (t0_base, t0_stride, t0_scale_v) = t0.map_or((0, 0, _mm_set1_ps(1.0)), |t| {
            (
                cp.array_bases[t.array_idx as usize],
                cp.array_strides[t.array_idx as usize],
                _mm_set1_ps(t.scale),
            )
        });
        let (t1_base, t1_stride, t1_scale_v) = t1.map_or((0, 0, _mm_set1_ps(1.0)), |t| {
            (
                cp.array_bases[t.array_idx as usize],
                cp.array_strides[t.array_idx as usize],
                _mm_set1_ps(t.scale),
            )
        });

        let mut written = 0usize;
        for chunk in stream.chunks_exact(vtx_size).take(out.len()) {
            let mtx_a = if HAS_POS_MTX {
                (base_mtx_a & !0x3F) | u32::from(chunk[0] & 0x3F)
            } else {
                base_mtx_a
            };

            let pos_v = if POS_IS_F32 {
                load_f32x3_v!(chunk, pos_off, pos_shuf)
            } else {
                load_i16x3_v!(chunk, pos_off, pos_shuf, pos_scale_v, pos_scale)
            };

            let n0_v = match norm_mode {
                VertexCompFormat::NotPresent => _mm_setzero_ps(),
                VertexCompFormat::Direct => {
                    load_vec3_v!(
                        chunk,
                        norm_off,
                        norm_fmt,
                        norm_scale_v,
                        norm_scale,
                        shuf_f32,
                        shuf_i16,
                        shuf_u16,
                        shuf_i8,
                        shuf_u8
                    )
                }
                VertexCompFormat::Index16 => {
                    let idx = u32::from(u16::from_be_bytes([chunk[norm_off], chunk[norm_off + 1]]));
                    let off = norm_base.wrapping_add(idx.wrapping_mul(norm_stride)) as usize;
                    load_vec3_v!(
                        mem1,
                        off,
                        norm_fmt,
                        norm_scale_v,
                        norm_scale,
                        shuf_f32,
                        shuf_i16,
                        shuf_u16,
                        shuf_i8,
                        shuf_u8
                    )
                }
                VertexCompFormat::Index8 => {
                    let idx = u32::from(chunk[norm_off]);
                    let off = norm_base.wrapping_add(idx.wrapping_mul(norm_stride)) as usize;
                    load_vec3_v!(
                        mem1,
                        off,
                        norm_fmt,
                        norm_scale_v,
                        norm_scale,
                        shuf_f32,
                        shuf_i16,
                        shuf_u16,
                        shuf_i8,
                        shuf_u8
                    )
                }
            };

            let color0 = decode_col0_slot(
                chunk,
                mem1,
                col0_off,
                col0_mode,
                col0_fmt,
                col0_base,
                col0_stride,
            );

            let dst = &mut out[written];
            // SAFETY: Compile-time layout assertions guarantee 16-byte spans for `pos+mtx_a` and `nrm0+mtx_b`.
            unsafe {
                let p = (dst as *mut RawGpuVertex).cast::<f32>();
                _mm_storeu_ps(p, pos_v);
                _mm_storeu_ps(p.add(4), n0_v);
            }
            dst.mtx_a = mtx_a;
            dst.mtx_b = base_mtx_b;
            dst.color0 = color0;
            dst.color1 = 0xFF00_0000;
            dst.xf_hdr_off = xf_hdr_offset;
            dst.ext_off = 0;
            dst.uv01 = [0.0; 4];
            if let Some(tc) = t0 {
                store_tex_slot!(
                    dst.uv01, chunk, mem1, tc, t0_base, t0_stride, t0_scale_v, shuf_f32_2,
                    shuf_i16_2, shuf_u16_2
                );
            }
            if let Some(tc) = t1 {
                store_tex_slot!(
                    dst.uv01, chunk, mem1, tc, t1_base, t1_stride, t1_scale_v, shuf_f32_2,
                    shuf_i16_2, shuf_u16_2
                );
            }
            written += 1;
        }
        written
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_parity(cp: &CpState, stream: &[u8], count: usize, mem1: &[u8]) {
        let mut ref_out = vec![RawGpuVertex::default(); count];
        let mut ref_ext = vec![[0u32; 4]; count * 5];
        let mut ref_ext_w = 0usize;
        let ref_n = cp.decode_vertices_raw_slice(
            stream,
            count,
            0,
            77,
            mem1,
            &mut ref_out,
            &mut ref_ext,
            10,
            &mut ref_ext_w,
        );

        let mut simd_out = vec![RawGpuVertex::default(); count];
        let mut simd_ext = vec![[0u32; 4]; count * 5];
        let mut simd_ext_w = 0usize;
        let simd_n = decode_vertices_raw_simd(
            cp,
            stream,
            count,
            0,
            77,
            mem1,
            &mut simd_out,
            &mut simd_ext,
            10,
            &mut simd_ext_w,
        )
        .expect("SSSE3 SIMD path should handle test VAT layout");

        assert_eq!(simd_n, ref_n);
        assert_eq!(simd_ext_w, ref_ext_w);
        assert_eq!(&simd_ext[..simd_ext_w], &ref_ext[..ref_ext_w]);
        for i in 0..ref_n {
            let a = simd_out[i];
            let b = ref_out[i];
            assert_eq!(a.pos.map(f32::to_bits), b.pos.map(f32::to_bits), "vtx {i} pos");
            assert_eq!(a.mtx_a, b.mtx_a, "vtx {i} mtx_a");
            assert_eq!(a.nrm0.map(f32::to_bits), b.nrm0.map(f32::to_bits), "vtx {i} nrm0");
            assert_eq!(a.mtx_b, b.mtx_b, "vtx {i} mtx_b");
            assert_eq!(a.color0, b.color0, "vtx {i} color0");
            assert_eq!(a.color1, b.color1, "vtx {i} color1");
            assert_eq!(a.xf_hdr_off, b.xf_hdr_off, "vtx {i} xf_hdr_off");
            assert_eq!(a.ext_off, b.ext_off, "vtx {i} ext_off");
            assert_eq!(a.uv01.map(f32::to_bits), b.uv01.map(f32::to_bits), "vtx {i} uv01");
        }
    }

    #[test]
    fn ssse3_vertex_decode_matches_scalar_ntb_idx_and_direct() {
        let mut mem1 = vec![0u8; 4096];
        for (i, b) in mem1.iter_mut().enumerate() {
            *b = ((i * 37 + 13) & 0xFF) as u8;
        }
        for i in 0..16 {
            let off = i * 12;
            let vals = [i as f32 * 1.25 - 4.0, -3.5 + i as f32, 0.125 * i as f32];
            for (c, v) in vals.iter().enumerate() {
                mem1[off + c * 4..off + c * 4 + 4].copy_from_slice(&v.to_bits().to_be_bytes());
            }
        }

        // Case 1: NTB Index8 + Float3 pos + Byte9 NTB + Index16 Short2 UV0 + Index8 UShort2 UV1
        let mut cp = CpState::default();
        cp.load_cp_reg(0x30, 0x0102_0304);
        cp.load_cp_reg(0x40, 0x0005_0607);
        cp.load_cp_reg(0x50, 1 | (2 << 9) | (2 << 11) | (1 << 13));
        cp.load_cp_reg(0x60, 3 | (2 << 2));
        cp.load_cp_reg(
            0x70,
            1 | (4 << 1)
                | (1 << 9)
                | (1 << 10)
                | (1 << 13)
                | (5 << 14)
                | (1 << 21)
                | (3 << 22)
                | (7 << 25)
                | (1 << 30),
        );
        cp.load_cp_reg(0x80, 1 | (2 << 1) | (4 << 4));
        cp.load_cp_reg(0xA0, 0);
        cp.load_cp_reg(0xB0, 12);
        cp.load_cp_reg(0xA1, 256);
        cp.load_cp_reg(0xB1, 9);
        cp.load_cp_reg(0xA4, 512);
        cp.load_cp_reg(0xB4, 4);
        cp.load_cp_reg(0xA5, 768);
        cp.load_cp_reg(0xB5, 4);

        let mut stream = Vec::new();
        for i in 0u8..8 {
            stream.push(i * 3);
            stream.push(if i == 5 { 0xFF } else { i });
            stream.push(i);
            stream.extend_from_slice(&[0x10 + i, 0x20 + i, 0x30 + i, 0xFF]);
            stream.extend_from_slice(&(u16::from(i)).to_be_bytes());
            stream.push(i);
        }
        assert_parity(&cp, &stream, 8, &mem1);

        // Case 2: Indexed Short3 pos + Index16 Short3 norm (non-NTB) + Direct Short2 UV0
        let mut cp2 = CpState::default();
        cp2.load_cp_reg(0x50, (3 << 9) | (3 << 11));
        cp2.load_cp_reg(0x60, 1);
        cp2.load_cp_reg(
            0x70,
            1 | (3 << 1) | (4 << 4) | (3 << 10) | (1 << 21) | (3 << 22) | (6 << 25) | (1 << 30),
        );
        cp2.load_cp_reg(0xA0, 1024);
        cp2.load_cp_reg(0xB0, 6);
        cp2.load_cp_reg(0xA1, 1536);
        cp2.load_cp_reg(0xB1, 6);
        let mut stream2 = Vec::new();
        for i in 0u16..6 {
            stream2.extend_from_slice(&(if i == 3 { 0xFFFF } else { i }).to_be_bytes());
            stream2.extend_from_slice(&i.to_be_bytes());
            stream2.extend_from_slice(&((i as i16 * -17).to_be_bytes()));
            stream2.extend_from_slice(&((i as i16 * 23).to_be_bytes()));
        }
        assert_parity(&cp2, &stream2, 6, &mem1);

        // Case 3: Direct Float3 pos + Direct Byte3 norm + Direct RGBA8 col0 + Direct Float2 UV0
        let mut cp3 = CpState::default();
        cp3.load_cp_reg(0x50, (1 << 9) | (1 << 11) | (1 << 13));
        cp3.load_cp_reg(0x60, 1);
        cp3.load_cp_reg(
            0x70,
            1 | (4 << 1) | (1 << 10) | (1 << 13) | (5 << 14) | (1 << 21) | (4 << 22) | (1 << 30),
        );
        let mut stream3 = Vec::new();
        for i in 0..4 {
            for f in [i as f32, -2.5, 4.25f32] {
                stream3.extend_from_slice(&f.to_bits().to_be_bytes());
            }
            stream3.extend_from_slice(&[64u8, 192u8, 0u8]);
            stream3.extend_from_slice(&[11, 22, 33, 44]);
            for f in [0.25f32, 0.75f32] {
                stream3.extend_from_slice(&f.to_bits().to_be_bytes());
            }
        }
        assert_parity(&cp3, &stream3, 4, &mem1);
    }
}
