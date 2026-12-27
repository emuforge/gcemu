//! Flipper 16-stage Texture Environment (TEV) pixel combiner, indirect
//! texturing, fog, alpha test, and Z-texture evaluation.

use crate::bp::{BpState, CompareMode, reg};
use crate::texture::sample_texture;
use crate::xf::XfState;

/// Per-pixel input passed from the rasterizer into the TEV pipeline.
#[derive(Clone, Copy, Debug, Default)]
pub struct TevPixelInput {
    /// Pixel screen X coordinate (`0..640`).
    pub x: i32,
    /// Pixel screen Y coordinate (`0..528`).
    pub y: i32,
    /// Interpolated 24-bit depth (`0..=0xFFFFFF`).
    pub z: u32,
    /// Rasterized vertex color channels 0 and 1 in `[R, G, B, A]`.
    pub color: [[u8; 4]; 2],
    /// Fixed-point S17.7 texture coordinates `[s, t]` for texgens `0..8`.
    pub uv: [[i32; 2]; 8],
    /// Indirect stage LOD values (S28.4) for stages `0..4`.
    pub ind_lod: [i32; 4],
    /// Indirect stage linear filter flags for stages `0..4`.
    pub ind_linear: [bool; 4],
    /// TEV stage LOD values (S28.4) for stages `0..16`.
    pub tex_lod: [i32; 16],
    /// TEV stage linear filter flags for stages `0..16`.
    pub tex_linear: [bool; 16],
}

/// Output of the TEV + alpha test + Z-texture + fog pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TevPixelOutput {
    /// Final `[R, G, B, A]` color to pass to PE blending.
    pub rgba: [u8; 4],
    /// Final 24-bit depth (potentially modified by Z-texture).
    pub z: u32,
}

/// Evaluates all enabled indirect stages, TEV combiner stages (`1..=16`),
/// alpha test, Z-texture, and fog for a single pixel.
///
/// Returns `None` if the pixel is discarded by the alpha test.
#[must_use]
pub fn shade_pixel(
    bp: &BpState,
    xf: &XfState,
    mem1: &[u8],
    pixel: &TevPixelInput,
) -> Option<TevPixelOutput> {
    let mut regs = bp.tev_colors;
    let num_tex_gens = bp.num_tex_gens();
    let num_ind = bp.num_ind_stages();
    let num_tev = bp.num_tev_stages();

    // Step 1: sample up to 4 indirect textures
    let mut ind_tex = [[0u8; 4]; 4];
    let iref = bp.regs[reg::IREF as usize];
    for stage in 0..num_ind {
        let texmap = ((iref >> (stage * 6)) & 7) as usize;
        let mut texcoord = ((iref >> (stage * 6 + 3)) & 7) as usize;
        if texcoord >= num_tex_gens {
            texcoord = 0;
        }
        let scale_reg = bp.regs[reg::RAS1_SS0 as usize + (stage >> 1)];
        let shift = (stage & 1) * 8;
        let ss = (scale_reg >> shift) & 0x0F;
        let ts = (scale_reg >> (shift + 4)) & 0x0F;
        let raw_s = pixel.uv[texcoord][0] >> ss;
        let raw_t = pixel.uv[texcoord][1] >> ts;
        ind_tex[stage] = sample_texture(
            bp,
            mem1,
            raw_s,
            raw_t,
            pixel.ind_lod[stage],
            pixel.ind_linear[stage],
            texmap,
        );
    }

    let mut cur_s = 0i32;
    let mut cur_t = 0i32;
    let mut raw_tex = [0u8; 4];
    let mut tex_color = [0i16; 4];

    // Step 2: run 1..=16 TEV combiner stages
    for stage in 0..num_tev {
        let tref = bp.regs[reg::TREF as usize + (stage >> 1)];
        let odd_shift = (stage & 1) * 12;
        let texmap = ((tref >> odd_shift) & 7) as usize;
        let mut texcoord = ((tref >> (odd_shift + 3)) & 7) as usize;
        let tex_enable = ((tref >> (odd_shift + 6)) & 1) != 0;
        let color_chan = ((tref >> (odd_shift + 7)) & 7) as u8;

        if texcoord >= num_tex_gens {
            texcoord = 0;
        }

        let alpha_bump = apply_indirect(
            bp,
            stage,
            pixel.uv[texcoord][0],
            pixel.uv[texcoord][1],
            &ind_tex,
            &mut cur_s,
            &mut cur_t,
        );

        let cc = bp.regs[reg::TEV_COLOR_ENV as usize + stage * 2];
        let ac = bp.regs[reg::TEV_ALPHA_ENV as usize + stage * 2];

        if tex_enable {
            raw_tex = if num_tex_gens > 0 {
                sample_texture(
                    bp,
                    mem1,
                    cur_s,
                    cur_t,
                    pixel.tex_lod[stage],
                    pixel.tex_linear[stage],
                    texmap,
                )
            } else {
                [0, 0, 0, 0]
            };
            let tswap = bp.swap_table(((ac >> 2) & 3) as usize);
            tex_color = [
                i16::from(raw_tex[tswap[0]]),
                i16::from(raw_tex[tswap[1]]),
                i16::from(raw_tex[tswap[2]]),
                i16::from(raw_tex[tswap[3]]),
            ];
        }

        let rswap = bp.swap_table((ac & 3) as usize);
        let ras_color = resolve_ras_color(color_chan, &pixel.color, rswap, alpha_bump);
        let konst = resolve_stage_konst(bp, stage);

        // Gather color combiner inputs (a, b, c masked to 8-bit unsigned; d signed 11-bit)
        let ca = select_color_arg((cc >> 12) & 0x0F, &regs, tex_color, ras_color, konst);
        let cb = select_color_arg((cc >> 8) & 0x0F, &regs, tex_color, ras_color, konst);
        let cc_in = select_color_arg((cc >> 4) & 0x0F, &regs, tex_color, ras_color, konst);
        let cd = select_color_arg(cc & 0x0F, &regs, tex_color, ras_color, konst);

        let aa = select_alpha_arg((ac >> 13) & 7, &regs, tex_color, ras_color, konst);
        let ab = select_alpha_arg((ac >> 10) & 7, &regs, tex_color, ras_color, konst);
        let ac_in = select_alpha_arg((ac >> 7) & 7, &regs, tex_color, ras_color, konst);
        let ad = select_alpha_arg((ac >> 4) & 7, &regs, tex_color, ras_color, konst);

        // Color combiner
        let c_bias = (cc >> 16) & 3;
        let c_op = (cc >> 18) & 1;
        let c_clamp = ((cc >> 19) & 1) != 0;
        let c_scale = (cc >> 20) & 3;
        let c_dest = ((cc >> 22) & 3) as usize;

        let new_rgb = if c_bias != 3 {
            eval_color_regular(ca, cb, cc_in, cd, c_bias, c_op, c_scale)
        } else {
            eval_color_compare(ca, cb, cc_in, cd, c_op, c_scale)
        };

        // Alpha combiner (evaluated before committing color dest in case they share a register,
        // although Flipper reads inputs simultaneously before updating dest registers)
        let a_bias = (ac >> 16) & 3;
        let a_op = (ac >> 18) & 1;
        let a_clamp = ((ac >> 19) & 1) != 0;
        let a_scale = (ac >> 20) & 3;
        let a_dest = ((ac >> 22) & 3) as usize;

        let new_a = if a_bias != 3 {
            eval_alpha_regular(aa, ab, ac_in, ad, a_bias, a_op, a_scale)
        } else {
            eval_alpha_compare(ca, cb, aa, ab, ac_in, ad, a_op, a_scale)
        };

        for ch in 0..3 {
            regs[c_dest][ch] =
                if c_clamp { new_rgb[ch].clamp(0, 255) } else { new_rgb[ch].clamp(-1024, 1023) };
        }
        regs[a_dest][3] = if a_clamp { new_a.clamp(0, 255) } else { new_a.clamp(-1024, 1023) };
    }

    let last_cc = bp.regs[reg::TEV_COLOR_ENV as usize + (num_tev - 1) * 2];
    let last_ac = bp.regs[reg::TEV_ALPHA_ENV as usize + (num_tev - 1) * 2];
    let out_c_dest = ((last_cc >> 22) & 3) as usize;
    let out_a_dest = ((last_ac >> 22) & 3) as usize;

    let mut rgba = [
        (regs[out_c_dest][0] & 0xFF) as u8,
        (regs[out_c_dest][1] & 0xFF) as u8,
        (regs[out_c_dest][2] & 0xFF) as u8,
        (regs[out_a_dest][3] & 0xFF) as u8,
    ];

    // Step 3: Alpha test
    if !eval_alpha_test(bp.regs[reg::ALPHA_COMPARE as usize], rgba[3]) {
        return None;
    }

    // Step 4: Z-texture
    let mut z = pixel.z & 0x00FF_FFFF;
    let ztex2 = bp.regs[reg::ZTEX_2 as usize];
    let ztex_op = (ztex2 >> 2) & 3;
    if ztex_op != 0 {
        let ztex_fmt = ztex2 & 3;
        let mut ztex = bp.regs[reg::ZTEX_1 as usize] & 0x00FF_FFFF;
        ztex = ztex.wrapping_add(match ztex_fmt {
            0 => u32::from(raw_tex[3]),
            1 => (u32::from(raw_tex[3]) << 8) | u32::from(raw_tex[0]),
            _ => {
                (u32::from(raw_tex[0]) << 16) | (u32::from(raw_tex[1]) << 8) | u32::from(raw_tex[2])
            }
        });
        if ztex_op == 1 {
            ztex = ztex.wrapping_add(z);
        }
        z = ztex & 0x00FF_FFFF;
    }

    // Step 5: Fog
    apply_fog(bp, xf, pixel.x, z, &mut rgba);

    Some(TevPixelOutput { rgba, z })
}

fn apply_indirect(
    bp: &BpState,
    stage: usize,
    raw_s: i32,
    raw_t: i32,
    ind_tex: &[[u8; 4]; 4],
    cur_s: &mut i32,
    cur_t: &mut i32,
) -> u8 {
    let ind = bp.regs[reg::IND_CMD as usize + stage];
    let bt = (ind & 3) as usize;
    let fmt = (ind >> 2) & 3;
    let bias_s = ((ind >> 4) & 1) != 0;
    let bias_t = ((ind >> 5) & 1) != 0;
    let bias_u = ((ind >> 6) & 1) != 0;
    let bs = (ind >> 7) & 3;
    let mtx_idx = (ind >> 9) & 3;
    let mtx_id = (ind >> 11) & 3;
    let sw = (ind >> 13) & 7;
    let tw = (ind >> 16) & 7;
    let add_prev = ((ind >> 20) & 1) != 0;

    // Flipper indirect channels come from (A -> S, B -> T, G -> U)
    let texel = ind_tex[bt];
    let mut alpha_bump = match bs {
        1 => texel[3],
        2 => texel[2],
        3 => texel[1],
        _ => 0,
    };

    let bias_val = if fmt == 0 { -128i32 } else { 1i32 };
    let shift_in = match fmt {
        0 => 0,
        1 => 3,
        2 => 4,
        _ => 5,
    };
    let mut coords = [
        i32::from(texel[3] >> shift_in),
        i32::from(texel[2] >> shift_in),
        i32::from(texel[1] >> shift_in),
    ];
    if bias_s {
        coords[0] += bias_val;
    }
    if bias_t {
        coords[1] += bias_val;
    }
    if bias_u {
        coords[2] += bias_val;
    }

    alpha_bump = match fmt {
        0 => alpha_bump & 0xF8,
        1 => alpha_bump.wrapping_shl(5),
        2 => alpha_bump.wrapping_shl(4),
        _ => alpha_bump.wrapping_shl(3),
    };

    let mut offset = [0i32; 2];
    if mtx_idx != 0 {
        let mtx = bp.ind_mtx((mtx_idx - 1) as usize);
        let shift = 17 - mtx.scale();
        match mtx_id {
            0 => {
                offset[0] =
                    (mtx.ma() * coords[0] + mtx.mc() * coords[1] + mtx.me() * coords[2]) >> 3;
                offset[1] =
                    (mtx.mb() * coords[0] + mtx.md() * coords[1] + mtx.mf() * coords[2]) >> 3;
            }
            1 => {
                offset[0] = (raw_s.wrapping_mul(coords[0])) / 256;
                offset[1] = (raw_t.wrapping_mul(coords[0])) / 256;
            }
            2 => {
                offset[0] = (raw_s.wrapping_mul(coords[1])) / 256;
                offset[1] = (raw_t.wrapping_mul(coords[1])) / 256;
            }
            _ => {}
        }
        if shift >= 0 {
            let s = shift.min(31);
            offset[0] >>= s;
            offset[1] >>= s;
        } else {
            let s = (-shift).min(31);
            offset[0] = offset[0].wrapping_shl(s as u32);
            offset[1] = offset[1].wrapping_shl(s as u32);
        }
    }

    let ws = wrap_indirect(raw_s, sw).wrapping_add(offset[0]);
    let wt = wrap_indirect(raw_t, tw).wrapping_add(offset[1]);
    if add_prev {
        *cur_s = cur_s.wrapping_add(ws);
        *cur_t = cur_t.wrapping_add(wt);
    } else {
        *cur_s = ws;
        *cur_t = wt;
    }
    alpha_bump
}

#[inline]
const fn wrap_indirect(coord: i32, mode: u32) -> i32 {
    match mode {
        0 => coord,
        1 => coord & ((256 << 7) - 1),
        2 => coord & ((128 << 7) - 1),
        3 => coord & ((64 << 7) - 1),
        4 => coord & ((32 << 7) - 1),
        5 => coord & ((16 << 7) - 1),
        _ => 0,
    }
}

#[inline]
const fn resolve_ras_color(
    chan: u8,
    colors: &[[u8; 4]; 2],
    swap: [usize; 4],
    alpha_bump: u8,
) -> [i16; 4] {
    match chan {
        0 => [
            colors[0][swap[0]] as i16,
            colors[0][swap[1]] as i16,
            colors[0][swap[2]] as i16,
            colors[0][swap[3]] as i16,
        ],
        1 => [
            colors[1][swap[0]] as i16,
            colors[1][swap[1]] as i16,
            colors[1][swap[2]] as i16,
            colors[1][swap[3]] as i16,
        ],
        5 => [alpha_bump as i16; 4],
        6 => {
            let norm = (alpha_bump | (alpha_bump >> 5)) as i16;
            [norm; 4]
        }
        _ => [0; 4],
    }
}

#[inline]
const fn resolve_konst_rgb(sel: u8, k: &[[i16; 4]; 4]) -> [i16; 3] {
    match sel {
        0 => [255; 3],
        1 => [223; 3],
        2 => [191; 3],
        3 => [159; 3],
        4 => [128; 3],
        5 => [96; 3],
        6 => [64; 3],
        7 => [32; 3],
        12..=15 => {
            let c = k[(sel - 12) as usize];
            [c[0], c[1], c[2]]
        }
        16..=19 => [k[(sel - 16) as usize][0]; 3],
        20..=23 => [k[(sel - 20) as usize][1]; 3],
        24..=27 => [k[(sel - 24) as usize][2]; 3],
        28..=31 => [k[(sel - 28) as usize][3]; 3],
        _ => [0; 3],
    }
}

#[inline]
const fn resolve_konst_alpha(sel: u8, k: &[[i16; 4]; 4]) -> i16 {
    match sel {
        0 => 255,
        1 => 223,
        2 => 191,
        3 => 159,
        4 => 128,
        5 => 96,
        6 => 64,
        7 => 32,
        16..=19 => k[(sel - 16) as usize][0],
        20..=23 => k[(sel - 20) as usize][1],
        24..=27 => k[(sel - 24) as usize][2],
        28..=31 => k[(sel - 28) as usize][3],
        _ => 0,
    }
}

#[inline]
const fn resolve_stage_konst(bp: &BpState, stage: usize) -> [i16; 4] {
    let rgb = resolve_konst_rgb(bp.konst_color_sel(stage), &bp.tev_konst);
    let a = resolve_konst_alpha(bp.konst_alpha_sel(stage), &bp.tev_konst);
    [rgb[0], rgb[1], rgb[2], a]
}

#[inline]
const fn select_color_arg(
    arg: u32,
    regs: &[[i16; 4]; 4],
    tex: [i16; 4],
    ras: [i16; 4],
    konst: [i16; 4],
) -> [i16; 3] {
    match arg & 0x0F {
        0 => [regs[0][0], regs[0][1], regs[0][2]],
        1 => [regs[0][3]; 3],
        2 => [regs[1][0], regs[1][1], regs[1][2]],
        3 => [regs[1][3]; 3],
        4 => [regs[2][0], regs[2][1], regs[2][2]],
        5 => [regs[2][3]; 3],
        6 => [regs[3][0], regs[3][1], regs[3][2]],
        7 => [regs[3][3]; 3],
        8 => [tex[0], tex[1], tex[2]],
        9 => [tex[3]; 3],
        10 => [ras[0], ras[1], ras[2]],
        11 => [ras[3]; 3],
        12 => [255; 3],
        13 => [128; 3],
        14 => [konst[0], konst[1], konst[2]],
        _ => [0; 3],
    }
}

#[inline]
const fn select_alpha_arg(
    arg: u32,
    regs: &[[i16; 4]; 4],
    tex: [i16; 4],
    ras: [i16; 4],
    konst: [i16; 4],
) -> i16 {
    match arg & 7 {
        0 => regs[0][3],
        1 => regs[1][3],
        2 => regs[2][3],
        3 => regs[3][3],
        4 => tex[3],
        5 => ras[3],
        6 => konst[3],
        _ => 0,
    }
}

const BIAS_LUT: [i32; 4] = [0, 128, -128, 0];
const SCALE_LSHIFT: [u32; 4] = [0, 1, 2, 0];
const SCALE_RSHIFT: [u32; 4] = [0, 0, 0, 1];

#[inline]
fn eval_color_regular(
    a: [i16; 3],
    b: [i16; 3],
    c: [i16; 3],
    d: [i16; 3],
    bias: u32,
    op: u32,
    scale: u32,
) -> [i16; 3] {
    let mut out = [0i16; 3];
    let lshift = SCALE_LSHIFT[(scale & 3) as usize];
    let rshift = SCALE_RSHIFT[(scale & 3) as usize];
    let bias_v = BIAS_LUT[(bias & 3) as usize];
    let round = if scale == 3 {
        0
    } else if op == 1 {
        127
    } else {
        128
    };

    for ch in 0..3 {
        let a8 = i32::from(a[ch] & 0xFF);
        let b8 = i32::from(b[ch] & 0xFF);
        let c8 = i32::from(c[ch] & 0xFF);
        let cc = c8 + (c8 >> 7);
        let mut temp = a8 * (256 - cc) + b8 * cc;
        temp <<= lshift;
        temp += round;
        temp >>= 8;
        if op == 1 {
            temp = -temp;
        }
        let result = (((i32::from(d[ch]) + bias_v) << lshift) + temp) >> rshift;
        out[ch] = result as i16;
    }
    out
}

#[inline]
fn eval_color_compare(
    a: [i16; 3],
    b: [i16; 3],
    c: [i16; 3],
    d: [i16; 3],
    comparison: u32,
    mode: u32,
) -> [i16; 3] {
    let mut out = [0i16; 3];
    for ch in 0..3 {
        let (lhs, rhs) = match mode & 3 {
            0 => (u32::from((a[0] & 0xFF) as u16), u32::from((b[0] & 0xFF) as u16)),
            1 => (
                (u32::from((a[1] & 0xFF) as u16) << 8) | u32::from((a[0] & 0xFF) as u16),
                (u32::from((b[1] & 0xFF) as u16) << 8) | u32::from((b[0] & 0xFF) as u16),
            ),
            2 => (
                (u32::from((a[2] & 0xFF) as u16) << 16)
                    | (u32::from((a[1] & 0xFF) as u16) << 8)
                    | u32::from((a[0] & 0xFF) as u16),
                (u32::from((b[2] & 0xFF) as u16) << 16)
                    | (u32::from((b[1] & 0xFF) as u16) << 8)
                    | u32::from((b[0] & 0xFF) as u16),
            ),
            _ => (u32::from((a[ch] & 0xFF) as u16), u32::from((b[ch] & 0xFF) as u16)),
        };
        let cond = if comparison == 0 { lhs > rhs } else { lhs == rhs };
        out[ch] = d[ch] + if cond { c[ch] & 0xFF } else { 0 };
    }
    out
}

#[inline]
fn eval_alpha_regular(a: i16, b: i16, c: i16, d: i16, bias: u32, op: u32, scale: u32) -> i16 {
    let lshift = SCALE_LSHIFT[(scale & 3) as usize];
    let rshift = SCALE_RSHIFT[(scale & 3) as usize];
    let bias_v = BIAS_LUT[(bias & 3) as usize];
    let round = if scale == 3 {
        0
    } else if op == 1 {
        127
    } else {
        128
    };
    let a8 = i32::from(a & 0xFF);
    let b8 = i32::from(b & 0xFF);
    let c8 = i32::from(c & 0xFF);
    let cc = c8 + (c8 >> 7);
    let mut temp = a8 * (256 - cc) + b8 * cc;
    temp <<= lshift;
    temp += round;
    temp = if op == 1 { (-temp) >> 8 } else { temp >> 8 };
    let result = (((i32::from(d) + bias_v) << lshift) + temp) >> rshift;
    result as i16
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_alpha_compare(
    ca: [i16; 3],
    cb: [i16; 3],
    aa: i16,
    ab: i16,
    ac: i16,
    ad: i16,
    comparison: u32,
    mode: u32,
) -> i16 {
    let (lhs, rhs) = match mode & 3 {
        0 => (u32::from((ca[0] & 0xFF) as u16), u32::from((cb[0] & 0xFF) as u16)),
        1 => (
            (u32::from((ca[1] & 0xFF) as u16) << 8) | u32::from((ca[0] & 0xFF) as u16),
            (u32::from((cb[1] & 0xFF) as u16) << 8) | u32::from((cb[0] & 0xFF) as u16),
        ),
        2 => (
            (u32::from((ca[2] & 0xFF) as u16) << 16)
                | (u32::from((ca[1] & 0xFF) as u16) << 8)
                | u32::from((ca[0] & 0xFF) as u16),
            (u32::from((cb[2] & 0xFF) as u16) << 16)
                | (u32::from((cb[1] & 0xFF) as u16) << 8)
                | u32::from((cb[0] & 0xFF) as u16),
        ),
        _ => (u32::from((aa & 0xFF) as u16), u32::from((ab & 0xFF) as u16)),
    };
    let cond = if comparison == 0 { lhs > rhs } else { lhs == rhs };
    ad + if cond { ac & 0xFF } else { 0 }
}

/// Evaluates Flipper's two-clause alpha test (`BPMEM_ALPHACOMPARE`).
#[inline]
#[must_use]
pub const fn eval_alpha_test(alpha_compare_reg: u32, alpha: u8) -> bool {
    let ref0 = alpha_compare_reg & 0xFF;
    let ref1 = (alpha_compare_reg >> 8) & 0xFF;
    let comp0 = CompareMode::from_bits(alpha_compare_reg >> 16);
    let comp1 = CompareMode::from_bits(alpha_compare_reg >> 19);
    let logic = (alpha_compare_reg >> 22) & 3;
    let p0 = comp0.eval_u32(alpha as u32, ref0);
    let p1 = comp1.eval_u32(alpha as u32, ref1);
    match logic {
        0 => p0 && p1,
        1 => p0 || p1,
        2 => p0 ^ p1,
        _ => !(p0 ^ p1),
    }
}

fn decode_fog_f20(raw: u32) -> f32 {
    let sign = (raw >> 19) & 1;
    let exp = (raw >> 11) & 0xFF;
    let mant = raw & 0x7FF;
    let bits = (sign << 31) | (exp << 23) | (mant << 12);
    f32::from_bits(bits)
}

fn apply_fog(bp: &BpState, xf: &XfState, x: i32, z: u32, rgba: &mut [u8; 4]) {
    let p3 = bp.regs[reg::FOG_PARAM_3 as usize];
    let fsel = (p3 >> 21) & 7;
    if fsel == 0 {
        return;
    }
    let proj_ortho = ((p3 >> 20) & 1) != 0;
    let a = decode_fog_f20(bp.regs[reg::FOG_PARAM_0 as usize]);
    let c = decode_fog_f20(p3);
    let b_mag = (bp.regs[reg::FOG_B_MAG as usize] & 0x00FF_FFFF) as i32;
    let b_shift = bp.regs[reg::FOG_B_EXP as usize] & 0x1F;

    let mut ze = if !proj_ortho {
        let denom = b_mag - ((z >> b_shift) as i32);
        if denom == 0 {
            if a >= 0.0 { 1.0 } else { 0.0 }
        } else {
            (a * 16_777_215.0) / (denom as f32)
        }
    } else {
        a * ((z as f32) / 16_777_215.0)
    };

    let range_base = bp.regs[reg::FOG_RANGE as usize];
    if ((range_base >> 10) & 1) != 0 && xf.viewport.wd != 0.0 {
        let center = (range_base & 0x3FF) as i32 - 342;
        let offset = ((x - center) as f32) / xf.viewport.wd;
        let fi = (9.0 - offset.abs() * 9.0).clamp(0.0, 9.0);
        let lo_idx = (fi as usize).min(8);
        let hi_idx = lo_idx + 1;
        let read_k = |idx: usize| -> f32 {
            let word = bp.regs[reg::FOG_RANGE as usize + 1 + (idx / 2)];
            let raw = if (idx & 1) == 0 { (word >> 12) & 0xFFF } else { word & 0xFFF };
            (raw as f32 / 256.0) * 4.0
        };
        let k_lo = read_k(lo_idx);
        let k_hi = read_k(hi_idx);
        let frac = (hi_idx as f32) - fi;
        let k = k_lo * frac + k_hi * (1.0 - frac);
        if k != 0.0 {
            ze *= (offset * offset + k * k).sqrt() / k;
        }
    }

    ze -= c;
    let mut fog = ze.clamp(0.0, 1.0);
    match fsel {
        2 => {}
        4 => fog = 1.0 - (-8.0 * fog).exp2(),
        5 => fog = 1.0 - (-8.0 * fog * fog).exp2(),
        6 => fog = (-8.0 * (1.0 - fog)).exp2(),
        7 => {
            let inv = 1.0 - fog;
            fog = (-8.0 * inv * inv).exp2();
        }
        _ => {}
    }

    let fog_int = (fog * 256.0) as u32;
    let inv_fog = 256 - fog_int;
    let fog_col = bp.regs[reg::FOG_COLOR as usize];
    let fr = (fog_col >> 16) & 0xFF;
    let fg = (fog_col >> 8) & 0xFF;
    let fb = fog_col & 0xFF;

    rgba[0] = ((u32::from(rgba[0]) * inv_fog + fog_int * fr) >> 8) as u8;
    rgba[1] = ((u32::from(rgba[1]) * inv_fog + fog_int * fg) >> 8) as u8;
    rgba[2] = ((u32::from(rgba[2]) * inv_fog + fog_int * fb) >> 8) as u8;
}
