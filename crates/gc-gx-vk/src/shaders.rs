//! Pure-Rust SPIR-V 1.3 shader generators for Flipper GX:
//! - Uber-Vertex shader (clip-space / Flipper NDC -> Vulkan NDC, 2 color channels, 8 texcoords)
//! - Uber-Fragment shader (full 16-stage Flipper TEV combiner, swap tables, konst colors,
//!   compare mode, indirect texturing, alpha test, Z-texture, perspective/ortho/range fog,
//!   and constant destination alpha)
//! - Specialized TEV Fragment shader (streamlined unrolled stages keyed by [`PipelineKey`])
//! - EFB-to-Texture GPU compute shader (preserving exact alpha, channel swizzles, intensity,
//!   half-scale 2x2 box filter, and depth formats with zero CPU readback)
//! - FXAA post-process compute shader
//! - Bob / Blend / Weave deinterlace + EFB-to-XFB blit compute shader

use crate::cache::PipelineKey;
use crate::spv::{SpvBuilder, enums, op};

/// Raw object-space GPU vertex format uploaded into `set = 0, binding = 0` (`64` bytes).
pub type GpuVertex = gc_gx::cp::RawGpuVertex;

/// Number of 16-byte `uvec4` words in one `XfPool` draw header (`18 x 16 = 288` bytes).
pub const XF_HDR_WORDS: usize = 19;

/// Uniform buffer consumed by the Uber-Vertex and Uber-Fragment TEV shaders (`set = 0, binding = 1`).
///
/// Uses `std140` 16-byte aligned `vec4` / `uvec4` packing (`1056` bytes total) so
/// SPIR-V offsets are identical on all GPUs.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TevUniforms {
    /// `[num_tev_stages, num_ind_stages, alpha_compare_reg, fog_type | (proj_ortho << 3) | (num_tex_gens << 4)]`
    pub meta: [u32; 4],
    /// `[y_flip (1.0 or -1.0), fog_a, fog_c, 1.0]`
    pub viewport_fog: [f32; 4],
    /// `[fog_r, fog_g, fog_b, dst_alpha_f]`
    pub fog_color: [f32; 4],
    /// Initial TEV color registers `Prev, C0, C1, C2` (`RGBA`, normalized `0..1`, signed allowed).
    pub tev_reg: [[f32; 4]; 4],
    /// TEV Konst color registers `K0..K3` (`RGBA`, normalized `0..1`).
    pub konst: [[f32; 4]; 4],
    /// Four RGBA swap tables (`[r_src, g_src, b_src, a_src]` per table).
    pub swap_table: [[u32; 4]; 4],
    /// Per-stage packed parameters (`[color_env, alpha_env, order_word, ksel_word]`).
    pub stages: [[u32; 4]; 16],
    /// Per-stage indirect parameters (`[ind_cmd, iref_texmap, iref_texcoord, ss | (ts << 8)]`).
    pub ind_stages: [[u32; 4]; 16],
    /// Three indirect 2x3 matrices packed as `[ma, mb, mc, md]` and `[me, mf, scale_pow2, 0]`.
    pub ind_mtx: [[f32; 4]; 6],
    /// Per-texture-unit inverse dimensions `[1/w, 1/h, 0, 0]` for normalized sampling.
    pub tex_inv_size: [[f32; 4]; 8],
    /// Z-texture parameters `[ztex_bias, ztex_fmt, ztex_op, early_z]` (offset 976).
    pub ztex: [u32; 4],
    /// Fog B & DstAlpha `[b_mag, b_shift, range_en | ((center + 512) << 1), dst_alpha_en]` (offset 992).
    pub fog_params_b: [u32; 4],
    /// Fog range table `k[0..10]` plus `[2][2] = inv_vp_wd`, `[2][3] = inv_render_scale` (offset 1008).
    pub fog_range_k: [[f32; 4]; 3],
    /// Z-freeze reference plane `[dz_dx, dz_dy, z_origin, inv_render_scale]` (offset 1056; `w == 0` when inactive).
    pub zfreeze_plane: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<TevUniforms>() == 1072);

impl Default for TevUniforms {
    fn default() -> Self {
        Self {
            meta: [1, 0, (7 << 16) | (7 << 19), 0],
            viewport_fog: [-1.0, 0.0, 0.0, 1.0],
            fog_color: [0.0; 4],
            tev_reg: [[0.0; 4]; 4],
            konst: [[0.0; 4]; 4],
            swap_table: [[0, 1, 2, 3]; 4],
            stages: [[0; 4]; 16],
            ind_stages: [[0; 4]; 16],
            ind_mtx: [[0.0; 4]; 6],
            tex_inv_size: [[1.0, 1.0, 0.0, 0.0]; 8],
            ztex: [0; 4],
            fog_params_b: [0; 4],
            fog_range_k: [[0.0; 4]; 3],
            zfreeze_plane: [0.0, 0.0, 1.0, 0.0],
        }
    }
}

/// Compute shader uniform parameters for deinterlace/EFB-copy and FXAA (`set = 0, binding = 0`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PostParams {
    /// `[src_width, src_height, dst_width, dst_height]`
    pub dims: [u32; 4],
    /// `[mode (0=Copy/Bob, 1=Blend, 2=Weave), odd_field, fxaa_enable, reserved]`
    pub mode: [u32; 4],
    /// `[c_top/64, c_mid/64, c_bot/64, gamma_rcp]`
    pub filter: [f32; 4],
}

/// Compute shader uniform parameters for direct GPU image-to-image EFB-to-Texture
/// conversion (`set = 0, binding = 0`, Dolphin `TextureConversionShader` style).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EfbCopyParams {
    /// `[src_x, src_y, src_width, src_height]` in scaled EFB texels.
    pub src_rect: [u32; 4],
    /// `[copy_width, copy_height, dst_y_px, 0]` in scaled destination texels.
    pub dst_rect: [u32; 4],
    /// `[copy_format_u32, half_scale, intensity_yuv, is_depth | (efb_has_alpha << 1)]`
    pub flags: [u32; 4],
}

fn select_vec(b: &mut SpvBuilder, elem_count: u32, cond: u32, t_val: u32, f_val: u32) -> u32 {
    let f32_ty = b.ty_f32();
    let vec_ty = b.ty_vec(f32_ty, elem_count);
    let bool_ty = b.ty_bool();
    let bvec_ty = b.ty_vec(bool_ty, elem_count);
    let conds = if elem_count == 3 {
        b.construct(bvec_ty, &[cond, cond, cond])
    } else {
        b.construct(bvec_ty, &[cond, cond, cond, cond])
    };
    b.emit_res(op::SELECT, vec_ty, &[conds, t_val, f_val])
}

fn select_uvec4(b: &mut SpvBuilder, cond: u32, t_val: u32, f_val: u32) -> u32 {
    let uvec4_ty = b.ty_uvec4();
    let bool_ty = b.ty_bool();
    let bvec4_ty = b.ty_vec(bool_ty, 4);
    let conds = b.construct(bvec4_ty, &[cond, cond, cond, cond]);
    b.emit_res(op::SELECT, uvec4_ty, &[conds, t_val, f_val])
}

fn bitfield_u32(b: &mut SpvBuilder, word: u32, shift: u32, mask: u32) -> u32 {
    let u32_ty = b.ty_u32();
    let shifted = if shift == 0 {
        word
    } else {
        let s = b.const_u32(shift);
        b.emit_res(op::SHIFT_RIGHT_LOGICAL, u32_ty, &[word, s])
    };
    let m = b.const_u32(mask);
    b.emit_res(op::BITWISE_AND, u32_ty, &[shifted, m])
}

/// Emits a 3-level binary decision tree sampling ONLY the single active texture
/// unit `texmap` (`0..=7`) via `OpImageSampleImplicitLod`, avoiding 7 wasted
/// texture fetches per TEV/indirect stage while keeping valid uniform control flow.
fn emit_sample_tex_unit(
    b: &mut SpvBuilder,
    tex_var: u32,
    texmap: u32,
    uv2: u32,
    out_var: u32,
) -> u32 {
    let u32_ty = b.ty_u32();
    let bool_ty = b.ty_bool();
    let vec4_ty = b.ty_vec4();
    let si_ty = b.ty_sampled_image_2d();
    let ptr_si = b.ty_ptr(enums::SC_UNIFORM_CONSTANT, si_ty);

    let c0_u = b.const_u32(0);
    let c1_u = b.const_u32(1);
    let c2_u = b.const_u32(2);
    let c4_u = b.const_u32(4);

    let sample_one = |b: &mut SpvBuilder, idx: i32| {
        let ci = b.const_i32(idx);
        let p = b.access_chain(ptr_si, tex_var, &[ci]);
        let s = b.load(si_ty, p);
        let v = b.emit_res(op::IMAGE_SAMPLE_IMPLICIT_LOD, vec4_ty, &[s, uv2]);
        b.store(out_var, v);
    };

    let b2_and = b.emit_res(op::BITWISE_AND, u32_ty, &[texmap, c4_u]);
    let b2 = b.emit_res(op::I_NOT_EQUAL, bool_ty, &[b2_and, c0_u]);
    let b1_and = b.emit_res(op::BITWISE_AND, u32_ty, &[texmap, c2_u]);
    let b1 = b.emit_res(op::I_NOT_EQUAL, bool_ty, &[b1_and, c0_u]);
    let b0_and = b.emit_res(op::BITWISE_AND, u32_ty, &[texmap, c1_u]);
    let b0 = b.emit_res(op::I_NOT_EQUAL, bool_ty, &[b0_and, c0_u]);

    let emit_pair = |b: &mut SpvBuilder, lo: i32, hi: i32, parent_merge: u32| {
        let l_hi = b.id();
        let l_lo = b.id();
        let l_m = b.id();
        b.branch_if(b0, l_hi, l_lo, l_m);
        b.label(l_hi);
        sample_one(b, hi);
        b.emit(op::BRANCH, &[l_m]);
        b.label(l_lo);
        sample_one(b, lo);
        b.emit(op::BRANCH, &[l_m]);
        b.label(l_m);
        b.emit(op::BRANCH, &[parent_merge]);
    };

    let emit_quad = |b: &mut SpvBuilder, base: i32, parent_merge: u32| {
        let l_hi = b.id();
        let l_lo = b.id();
        let l_m = b.id();
        b.branch_if(b1, l_hi, l_lo, l_m);
        b.label(l_hi);
        emit_pair(b, base + 2, base + 3, l_m);
        b.label(l_lo);
        emit_pair(b, base, base + 1, l_m);
        b.label(l_m);
        b.emit(op::BRANCH, &[parent_merge]);
    };

    let l_hi = b.id();
    let l_lo = b.id();
    let l_merge = b.id();
    b.branch_if(b2, l_hi, l_lo, l_merge);
    b.label(l_hi);
    emit_quad(b, 4, l_merge);
    b.label(l_lo);
    emit_quad(b, 0, l_merge);
    b.label(l_merge);
    b.load(vec4_ty, out_var)
}

/// Wraps a scalar float in Flipper signed-11-bit scale `[~-4, +4]` to an exact
/// unsigned 8-bit integer (`0..=255`) and its normalized float `u / 255.0`.
fn mask_u8_scalar(b: &mut SpvBuilder, val_f: u32, f255: u32, f0_5: u32, inv255: u32) -> (u32, u32) {
    let f32_ty = b.ty_f32();
    let i32_ty = b.ty_i32();
    let u32_ty = b.ty_u32();
    let mask_ff = b.const_u32(0xFF);
    let scaled = b.emit_res(op::F_MUL, f32_ty, &[val_f, f255]);
    let biased = b.emit_res(op::F_ADD, f32_ty, &[scaled, f0_5]);
    let floored = b.glsl(f32_ty, enums::GLSL_FLOOR, &[biased]);
    let s = b.emit_res(op::CONVERT_F_TO_S, i32_ty, &[floored]);
    let u_raw = b.emit_res(op::BITCAST, u32_ty, &[s]);
    let u8_val = b.emit_res(op::BITWISE_AND, u32_ty, &[u_raw, mask_ff]);
    let f_raw = b.emit_res(op::CONVERT_U_TO_F, f32_ty, &[u8_val]);
    let f_norm = b.emit_res(op::F_MUL, f32_ty, &[f_raw, inv255]);
    (u8_val, f_norm)
}

/// Wraps a `vec3` TEV input (`a`, `b`, or `c`) to exact 8-bit unsigned integers
/// `[r, g, b]` in `0..=255` and normalized `vec3` in `[0.0, 1.0]`.
fn mask_u8_vec3(b: &mut SpvBuilder, v3: u32, f255: u32, f0_5: u32, inv255: u32) -> ([u32; 3], u32) {
    let f32_ty = b.ty_f32();
    let vec3_ty = b.ty_vec3();
    let mut u_arr = [0u32; 3];
    let mut f_arr = [0u32; 3];
    for ch in 0..3 {
        let comp = b.extract(f32_ty, v3, ch as u32);
        let (u8_v, f_v) = mask_u8_scalar(b, comp, f255, f0_5, inv255);
        u_arr[ch] = u8_v;
        f_arr[ch] = f_v;
    }
    (u_arr, b.construct(vec3_ty, &f_arr))
}

/// Emits Flipper indirect texture coordinate wrapping (`0 = none`, `1 = 256`,
/// `2 = 128`, `3 = 64`, `4 = 32`, `5 = 16`, `6/7 = 0`) in texel units.
fn emit_wrap_indirect(b: &mut SpvBuilder, coord: u32, mode: u32) -> u32 {
    let f32_ty = b.ty_f32();
    let bool_ty = b.ty_bool();
    let f0 = b.const_f32(0.0);
    let wraps: [(u32, f32, f32); 5] = [
        (1, 256.0, 1.0 / 256.0),
        (2, 128.0, 1.0 / 128.0),
        (3, 64.0, 1.0 / 64.0),
        (4, 32.0, 1.0 / 32.0),
        (5, 16.0, 1.0 / 16.0),
    ];
    let c0 = b.const_u32(0);
    let is_0 = b.emit_res(op::I_EQUAL, bool_ty, &[mode, c0]);
    let mut out = b.emit_res(op::SELECT, f32_ty, &[is_0, coord, f0]);
    for (m, w_sz, inv_w) in wraps {
        let cm = b.const_u32(m);
        let eq = b.emit_res(op::I_EQUAL, bool_ty, &[mode, cm]);
        let fw = b.const_f32(w_sz);
        let finv = b.const_f32(inv_w);
        let div = b.emit_res(op::F_MUL, f32_ty, &[coord, finv]);
        let fl = b.glsl(f32_ty, enums::GLSL_FLOOR, &[div]);
        let prod = b.emit_res(op::F_MUL, f32_ty, &[fl, fw]);
        let wrapped = b.emit_res(op::F_SUB, f32_ty, &[coord, prod]);
        out = b.emit_res(op::SELECT, f32_ty, &[eq, wrapped, out]);
    }
    out
}

/// Emits branchless safe `normalize3(v)` returning `vec3(0.0)` when `dot(v, v) <= 0.0`.
fn emit_normalize3(b: &mut SpvBuilder, v: u32, v3_zero: u32) -> u32 {
    let f32_ty = b.ty_f32();
    let vec3_ty = b.ty_vec3();
    let bool_ty = b.ty_bool();
    let f0 = b.const_f32(0.0);
    let f_eps = b.const_f32(1e-38);
    let len2 = b.emit_res(op::DOT, f32_ty, &[v, v]);
    let gt0 = b.emit_res(op::F_ORD_GREATER_THAN, bool_ty, &[len2, f0]);
    let safe_l2 = b.glsl(f32_ty, enums::GLSL_FMAX, &[len2, f_eps]);
    let inv = b.glsl(f32_ty, enums::GLSL_INVERSE_SQRT, &[safe_l2]);
    let norm = b.emit_res(op::VECTOR_TIMES_SCALAR, vec3_ty, &[v, inv]);
    select_vec(b, 3, gt0, norm, v3_zero)
}

/// Emits branchless `safe_div(n, d)` matching `gc_gx::xf::safe_div`.
fn emit_safe_div(b: &mut SpvBuilder, n: u32, d: u32) -> u32 {
    let f32_ty = b.ty_f32();
    let bool_ty = b.ty_bool();
    let f0 = b.const_f32(0.0);
    let f1 = b.const_f32(1.0);
    let d_eq0 = b.emit_res(op::F_ORD_EQUAL, bool_ty, &[d, f0]);
    let n_gt0 = b.emit_res(op::F_ORD_GREATER_THAN, bool_ty, &[n, f0]);
    let fb = b.emit_res(op::SELECT, f32_ty, &[n_gt0, f1, f0]);
    let safe_d = b.emit_res(op::SELECT, f32_ty, &[d_eq0, f1, d]);
    let q = b.emit_res(op::F_DIV, f32_ty, &[n, safe_d]);
    b.emit_res(op::SELECT, f32_ty, &[d_eq0, fb, q])
}

/// Loads a 16-byte `uvec4` from the unified `XfPool` storage buffer (`set = 0, binding = 3`).
///
/// Clamps `word_idx` to `MAX_SLOT_XF_POOL_WORDS - 1` so speculative/padded vertex
/// shader invocations (such as ARM Mali Valhall IDVS 4-wide/16-wide packets) can
/// never trigger an out-of-bounds GPU MMU page fault.
fn load_pool_uvec4(b: &mut SpvBuilder, xf_pool: u32, word_idx: u32) -> u32 {
    let u32_ty = b.ty_u32();
    let uvec4_ty = b.ty_uvec4();
    let ptr_ty = b.ty_ptr(enums::SC_STORAGE_BUFFER, uvec4_ty);
    let c0_i = b.const_i32(0);
    let max_w = b.const_u32((crate::worker::MAX_SLOT_XF_POOL_WORDS as u32) - 1);
    let safe_idx = b.glsl(u32_ty, enums::GLSL_UMIN, &[word_idx, max_w]);
    let p = b.access_chain(ptr_ty, xf_pool, &[c0_i, safe_idx]);
    b.load(uvec4_ty, p)
}

/// Loads a 16-byte `vec4` (bitcast from `uvec4`, NaN-safe) from `XfPool`.
fn load_pool_vec4(b: &mut SpvBuilder, xf_pool: u32, word_idx: u32) -> u32 {
    let vec4_ty = b.ty_vec4();
    let u = load_pool_uvec4(b, xf_pool, word_idx);
    b.emit_res(op::BITCAST, vec4_ty, &[u])
}

/// Evaluates Flipper light `light_idx` attenuation and diffuse scale matching
/// `gc_gx::xf::XfState::compute_light_attenuation`, returning `(light_color_vec4, scale_f32)`.
#[allow(clippy::too_many_arguments)]
fn emit_xf_light_eval(
    b: &mut SpvBuilder,
    xf_pool: u32,
    lights_off: u32,
    mv_pos: u32,
    norm0: u32,
    light_idx: u32,
    diffuse_fn: u32,
    attn_fn: u32,
    v3_zero: u32,
) -> (u32, u32) {
    let f32_ty = b.ty_f32();
    let u32_ty = b.ty_u32();
    let vec3_ty = b.ty_vec3();
    let bool_ty = b.ty_bool();

    let c0_u = b.const_u32(0);
    let c1_u = b.const_u32(1);
    let c2_u = b.const_u32(2);
    let c3_u = b.const_u32(3);
    let c4_u = b.const_u32(4);
    let c5_u = b.const_u32(5);
    let f0 = b.const_f32(0.0);
    let f1 = b.const_f32(1.0);

    let l_rel = b.emit_res(op::I_MUL, u32_ty, &[light_idx, c5_u]);
    let l_base = b.emit_res(op::I_ADD, u32_ty, &[lights_off, l_rel]);
    let l_col = load_pool_vec4(b, xf_pool, l_base);
    let l1 = b.emit_res(op::I_ADD, u32_ty, &[l_base, c1_u]);
    let l_cos4 = load_pool_vec4(b, xf_pool, l1);
    let l2 = b.emit_res(op::I_ADD, u32_ty, &[l_base, c2_u]);
    let l_dist4 = load_pool_vec4(b, xf_pool, l2);
    let l3 = b.emit_res(op::I_ADD, u32_ty, &[l_base, c3_u]);
    let l_pos4 = load_pool_vec4(b, xf_pool, l3);
    let l4 = b.emit_res(op::I_ADD, u32_ty, &[l_base, c4_u]);
    let l_dir4 = load_pool_vec4(b, xf_pool, l4);

    let l_cos = b.shuffle(vec3_ty, l_cos4, l_cos4, &[0, 1, 2]);
    let l_dist = b.shuffle(vec3_ty, l_dist4, l_dist4, &[0, 1, 2]);
    let l_pos = b.shuffle(vec3_ty, l_pos4, l_pos4, &[0, 1, 2]);
    let l_dir = b.shuffle(vec3_ty, l_dir4, l_dir4, &[0, 1, 2]);

    let ldir_raw = b.emit_res(op::F_SUB, vec3_ty, &[l_pos, mv_pos]);
    let ldir_norm = emit_normalize3(b, ldir_raw, v3_zero);

    // Case 0 | 2: directional / none attenuation
    let ln2 = b.emit_res(op::DOT, f32_ty, &[ldir_norm, ldir_norm]);
    let is_zero_dir = b.emit_res(op::F_ORD_EQUAL, bool_ty, &[ln2, f0]);
    let ldir_02 = select_vec(b, 3, is_zero_dir, norm0, ldir_norm);

    // Helper evaluating `c.x + (c.y == 0 ? 0 : c.y * x) + (c.z == 0 ? 0 : (c.z * x) * x)`
    // left-to-right to match Dolphin's `LightingShaderGen.cpp` (`// attn*attn may overflow`)
    // and guarantee uninitialized `light.dir` (e.g. `NaN`/`Inf` when `cos_att = [1, 0, 0]`)
    // never poisons attenuation via `0.0 * Inf` or `0.0 * NaN`.
    let eval_quad = |b: &mut SpvBuilder, coeffs: u32, x: u32| -> u32 {
        let c0 = b.extract(f32_ty, coeffs, 0);
        let c1 = b.extract(f32_ty, coeffs, 1);
        let c2 = b.extract(f32_ty, coeffs, 2);
        let c1_nz = b.emit_res(op::F_ORD_NOT_EQUAL, bool_ty, &[c1, f0]);
        let c2_nz = b.emit_res(op::F_ORD_NOT_EQUAL, bool_ty, &[c2, f0]);
        let c1x = b.emit_res(op::F_MUL, f32_ty, &[c1, x]);
        let t1 = b.emit_res(op::SELECT, f32_ty, &[c1_nz, c1x, f0]);
        let c2x = b.emit_res(op::F_MUL, f32_ty, &[c2, x]);
        let c2x2 = b.emit_res(op::F_MUL, f32_ty, &[c2x, x]);
        let t2 = b.emit_res(op::SELECT, f32_ty, &[c2_nz, c2x2, f0]);
        let s01 = b.emit_res(op::F_ADD, f32_ty, &[c0, t1]);
        b.emit_res(op::F_ADD, f32_ty, &[s01, t2])
    };

    // Case 1: specular attenuation
    let dot_ln = b.emit_res(op::DOT, f32_ty, &[ldir_norm, norm0]);
    let ln_ge0 = b.emit_res(op::F_ORD_GREATER_THAN_EQUAL, bool_ty, &[dot_ln, f0]);
    let dot_dir_n = b.emit_res(op::DOT, f32_ty, &[l_dir, norm0]);
    let pos_dir_n = b.glsl(f32_ty, enums::GLSL_FMAX, &[dot_dir_n, f0]);
    let spec_a = b.emit_res(op::SELECT, f32_ty, &[ln_ge0, pos_dir_n, f0]);
    let diff_nz = b.emit_res(op::I_NOT_EQUAL, bool_ty, &[diffuse_fn, c0_u]);
    let l_dist_norm = emit_normalize3(b, l_dist, v3_zero);
    let d_att_spec = select_vec(b, 3, diff_nz, l_dist_norm, l_dist);
    let num_spec_raw = eval_quad(b, l_cos, spec_a);
    let num_spec = b.glsl(f32_ty, enums::GLSL_FMAX, &[num_spec_raw, f0]);
    let den_spec = eval_quad(b, d_att_spec, spec_a);
    let attn_spec = emit_safe_div(b, num_spec, den_spec);

    // Case 3: spot attenuation
    let dist2 = b.emit_res(op::DOT, f32_ty, &[ldir_raw, ldir_raw]);
    let dist = b.glsl(f32_ty, enums::GLSL_SQRT, &[dist2]);
    let dist_gt0 = b.emit_res(op::F_ORD_GREATER_THAN, bool_ty, &[dist, f0]);
    let safe_dist = b.emit_res(op::SELECT, f32_ty, &[dist_gt0, dist, f1]);
    let inv_dist = b.emit_res(op::F_DIV, f32_ty, &[f1, safe_dist]);
    let ldir_div = b.emit_res(op::VECTOR_TIMES_SCALAR, vec3_ty, &[ldir_raw, inv_dist]);
    let ldir_spot = select_vec(b, 3, dist_gt0, ldir_div, ldir_raw);
    let spot_dot = b.emit_res(op::DOT, f32_ty, &[ldir_spot, l_dir]);
    let spot_a = b.glsl(f32_ty, enums::GLSL_FMAX, &[spot_dot, f0]);
    let num_spot_raw = eval_quad(b, l_cos, spot_a);
    let num_spot = b.glsl(f32_ty, enums::GLSL_FMAX, &[num_spot_raw, f0]);
    let den_spot = eval_quad(b, l_dist, dist);
    let attn_spot = emit_safe_div(b, num_spot, den_spot);

    let is_spec = b.emit_res(op::I_EQUAL, bool_ty, &[attn_fn, c1_u]);
    let is_spot = b.emit_res(op::I_EQUAL, bool_ty, &[attn_fn, c3_u]);
    let ldir_1 = select_vec(b, 3, is_spec, ldir_norm, ldir_02);
    let ldir_final = select_vec(b, 3, is_spot, ldir_spot, ldir_1);
    let attn_1 = b.emit_res(op::SELECT, f32_ty, &[is_spec, attn_spec, f1]);
    let attn_final = b.emit_res(op::SELECT, f32_ty, &[is_spot, attn_spot, attn_1]);

    // Diffuse factor: 0 => 1.0, 1 => dot(ldir, n), 2/3 => max(dot(ldir, n), 0.0)
    let ndotl = b.emit_res(op::DOT, f32_ty, &[ldir_final, norm0]);
    let ndotl_pos = b.glsl(f32_ty, enums::GLSL_FMAX, &[ndotl, f0]);
    let is_d0 = b.emit_res(op::I_EQUAL, bool_ty, &[diffuse_fn, c0_u]);
    let is_d1 = b.emit_res(op::I_EQUAL, bool_ty, &[diffuse_fn, c1_u]);
    let d_12 = b.emit_res(op::SELECT, f32_ty, &[is_d1, ndotl, ndotl_pos]);
    let diff = b.emit_res(op::SELECT, f32_ty, &[is_d0, f1, d_12]);

    let scale = b.emit_res(op::F_MUL, f32_ty, &[attn_final, diff]);
    (l_col, scale)
}

/// Modulates an 8-bit material channel float `mat_f` (`0..=255`) by an accumulated
/// light float `accum_f` using Flipper's exact integer formula
/// `((mat * (l + (l >> 7))) >> 8)` where `l = clamp(int(accum), 0, 255)`.
fn emit_flipper_light_modulate(b: &mut SpvBuilder, mat_f: u32, accum_f: u32) -> u32 {
    let f32_ty = b.ty_f32();
    let i32_ty = b.ty_i32();
    let f0 = b.const_f32(0.0);
    let f255 = b.const_f32(255.0);
    let c7_i = b.const_i32(7);
    let c8_i = b.const_i32(8);

    let clamped = b.glsl(f32_ty, enums::GLSL_FCLAMP, &[accum_f, f0, f255]);
    let l = b.emit_res(op::CONVERT_F_TO_S, i32_ty, &[clamped]);
    let l_shr7 = b.emit_res(op::SHIFT_RIGHT_ARITHMETIC, i32_ty, &[l, c7_i]);
    let l_adj = b.emit_res(op::I_ADD, i32_ty, &[l, l_shr7]);
    let m = b.emit_res(op::CONVERT_F_TO_S, i32_ty, &[mat_f]);
    let prod = b.emit_res(op::I_MUL, i32_ty, &[m, l_adj]);
    let shifted = b.emit_res(op::SHIFT_RIGHT_ARITHMETIC, i32_ty, &[prod, c8_i]);
    b.emit_res(op::CONVERT_S_TO_F, f32_ty, &[shifted])
}

/// Emits the full Flipper GPU-XF Uber-Vertex SPIR-V 1.3 shader reading raw
/// object-space [`GpuVertex`] from `set=0, binding=0` (with per-vertex `xf_idx`
/// in `xf_meta.x`) and unified `XfPool` (`uvec4[]`) from `set=0, binding=3`.
///
/// Because `xf_idx` is stored per-vertex, consecutive draws whose BP/TEV state
/// matches coalesce into a single `vkCmdDrawIndexed` even when XF matrices,
/// lights, material colors, or texgens change between every object.
#[must_use]
pub fn build_uber_vertex_spirv() -> Vec<u32> {
    build_vertex_spirv_inner(None, false)
}

/// Emits the Uber-Vertex SPIR-V shader, optionally declaring `gl_ClipDistance[2]`
/// when both `depthClamp` and `shaderClipDistance` are enabled on the Vulkan device.
#[must_use]
pub fn build_uber_vertex_spirv_with_caps(emit_clip_distance: bool) -> Vec<u32> {
    build_vertex_spirv_inner(None, emit_clip_distance)
}

/// Emits a specialized Dolphin-style Flipper GPU-XF Vertex SPIR-V 1.3 shader
/// outputting only the active color channels (`0..=2` `vec4`) and active
/// texcoords (`0..=8` `vec3`), and skipping unused line/point corner, normal,
/// lighting, and texgen code.
#[must_use]
pub fn build_specialized_vertex_spirv(key: &PipelineKey) -> Vec<u32> {
    build_vertex_spirv_inner(Some(key), false)
}

/// Emits a specialized Flipper GPU-XF Vertex SPIR-V shader with optional
/// `gl_ClipDistance[2]` for Flipper `[-w, 0]` near/far frustum clipping under `depthClamp`.
#[must_use]
pub fn build_specialized_vertex_spirv_with_caps(
    key: &PipelineKey,
    emit_clip_distance: bool,
) -> Vec<u32> {
    build_vertex_spirv_inner(Some(key), emit_clip_distance)
}

#[allow(clippy::too_many_lines)]
fn build_vertex_spirv_inner(spec: Option<&PipelineKey>, emit_clip_distance: bool) -> Vec<u32> {
    let emit_colors: usize = spec.map_or(2, |pk| usize::from(pk.num_color_chans).min(2));
    let emit_uvs: usize = spec.map_or(8, |pk| usize::from(pk.num_tex_gens).min(8));
    let uv_is_vec3 = spec.is_some();
    let emit_corner = spec.is_none_or(|pk| pk.prim_has_corner);

    let mut b = SpvBuilder::new();
    if emit_clip_distance {
        b.capability(enums::CAP_CLIP_DISTANCE);
    }
    let f32_ty = b.ty_f32();
    let u32_ty = b.ty_u32();
    let i32_ty = b.ty_i32();
    let bool_ty = b.ty_bool();
    let vec3_ty = b.ty_vec3();
    let vec4_ty = b.ty_vec4();
    let uvec4_ty = b.ty_uvec4();

    // 1. GpuVertex (RawGpuVertex) SSBO at set=0, binding=0 (64 bytes, 1 cache line)
    let vtx_struct = b.ty_struct(&[
        vec3_ty, // 0: pos (0)
        u32_ty,  // 1: mtx_a (12)
        vec3_ty, // 2: nrm0 (16)
        u32_ty,  // 3: mtx_b (28)
        u32_ty,  // 4: color0 (32)
        u32_ty,  // 5: color1 (36)
        u32_ty,  // 6: xf_hdr_off (40)
        u32_ty,  // 7: ext_off (44)
        vec4_ty, // 8: uv01 (48)
    ]);
    for (m, off) in [0u32, 12, 16, 28, 32, 36, 40, 44, 48].iter().enumerate() {
        b.member_decorate(vtx_struct, m as u32, enums::DEC_OFFSET, &[*off]);
    }
    let vtx_rt_arr = b.ty_runtime_array(vtx_struct);
    b.decorate(vtx_rt_arr, enums::DEC_ARRAY_STRIDE, &[64]);
    let vtx_ssbo_ty = b.ty_struct(&[vtx_rt_arr]);
    b.decorate(vtx_ssbo_ty, enums::DEC_BLOCK, &[]);
    b.member_decorate(vtx_ssbo_ty, 0, enums::DEC_OFFSET, &[0]);
    b.member_decorate(vtx_ssbo_ty, 0, enums::DEC_NON_WRITABLE, &[]);
    let vtx_ssbo = b.global_var(enums::SC_STORAGE_BUFFER, vtx_ssbo_ty);
    b.decorate(vtx_ssbo, enums::DEC_DESCRIPTOR_SET, &[0]);
    b.decorate(vtx_ssbo, enums::DEC_BINDING, &[0]);

    // 2. Unified XfPool SSBO at set=0, binding=3 (readonly uvec4[])
    let xf_rt_arr = b.ty_runtime_array(uvec4_ty);
    b.decorate(xf_rt_arr, enums::DEC_ARRAY_STRIDE, &[16]);
    let xf_pool_ty = b.ty_struct(&[xf_rt_arr]);
    b.decorate(xf_pool_ty, enums::DEC_BLOCK, &[]);
    b.member_decorate(xf_pool_ty, 0, enums::DEC_OFFSET, &[0]);
    b.member_decorate(xf_pool_ty, 0, enums::DEC_NON_WRITABLE, &[]);
    let xf_pool = b.global_var(enums::SC_STORAGE_BUFFER, xf_pool_ty);
    b.decorate(xf_pool, enums::DEC_DESCRIPTOR_SET, &[0]);
    b.decorate(xf_pool, enums::DEC_BINDING, &[3]);

    // 3. Built-ins and stage outputs
    let vtx_idx_var = b.global_var(enums::SC_INPUT, i32_ty);
    b.decorate(vtx_idx_var, enums::DEC_BUILT_IN, &[enums::BUILTIN_VERTEX_INDEX]);

    let per_vtx_ty = if emit_clip_distance {
        let arr2_f32 = b.ty_array(f32_ty, 2);
        let ty = b.ty_struct(&[vec4_ty, arr2_f32]);
        b.decorate(ty, enums::DEC_BLOCK, &[]);
        b.member_decorate(ty, 0, enums::DEC_BUILT_IN, &[enums::BUILTIN_POSITION]);
        b.member_decorate(ty, 1, enums::DEC_BUILT_IN, &[enums::BUILTIN_CLIP_DISTANCE]);
        ty
    } else {
        let ty = b.ty_struct(&[vec4_ty]);
        b.decorate(ty, enums::DEC_BLOCK, &[]);
        b.member_decorate(ty, 0, enums::DEC_BUILT_IN, &[enums::BUILTIN_POSITION]);
        ty
    };
    let per_vtx_var = b.global_var(enums::SC_OUTPUT, per_vtx_ty);

    let out_c0 = if emit_colors >= 1 {
        let v = b.global_var(enums::SC_OUTPUT, vec4_ty);
        b.decorate(v, enums::DEC_LOCATION, &[0]);
        Some(v)
    } else {
        None
    };
    let out_c1 = if emit_colors >= 2 {
        let v = b.global_var(enums::SC_OUTPUT, vec4_ty);
        b.decorate(v, enums::DEC_LOCATION, &[1]);
        Some(v)
    } else {
        None
    };
    let uv_out_ty = if uv_is_vec3 { vec3_ty } else { vec4_ty };
    let mut out_uvs = Vec::with_capacity(emit_uvs);
    for i in 0..emit_uvs {
        let v = b.global_var(enums::SC_OUTPUT, uv_out_ty);
        b.decorate(v, enums::DEC_LOCATION, &[(2 + i) as u32]);
        out_uvs.push(v);
    }

    // Constants
    let c0_i = b.const_i32(0);
    let c1_i = b.const_i32(1);
    let c2_i = b.const_i32(2);
    let c3_i = b.const_i32(3);
    let c4_i = b.const_i32(4);
    let c5_i = b.const_i32(5);
    let c6_i = b.const_i32(6);
    let c7_i = b.const_i32(7);
    let c8_i = b.const_i32(8);

    let c0_u = b.const_u32(0);
    let c1_u = b.const_u32(1);
    let c2_u = b.const_u32(2);
    let c3_u = b.const_u32(3);
    let c4_u = b.const_u32(4);
    let c5_u = b.const_u32(5);
    let c8_u = b.const_u32(8);
    let c9_u = b.const_u32(9);
    let c10_u = b.const_u32(10);
    let c11_u = b.const_u32(11);
    let c12_u = b.const_u32(12);
    let c17_u = b.const_u32(17);
    let c18_u = b.const_u32(18);
    let c29_u = b.const_u32(29);
    let c61_u = b.const_u32(61);

    let f0 = b.const_f32(0.0);
    let f1 = b.const_f32(1.0);
    let f0_5 = b.const_f32(0.5);
    let f_neg1 = b.const_f32(-1.0);
    let f_inv255 = b.const_f32(1.0 / 255.0);
    let f_zbias = b.const_f32(1.0 - 1e-7);
    let v3_zero = b.const_composite(vec3_ty, &[f0, f0, f0]);
    let v3_def_tc = b.const_composite(vec3_ty, &[f0, f0, f1]);
    let v4_zero = b.const_composite(vec4_ty, &[f0, f0, f0, f0]);

    let ptr_ssbo_vec3 = b.ty_ptr(enums::SC_STORAGE_BUFFER, vec3_ty);
    let ptr_ssbo_vec4 = b.ty_ptr(enums::SC_STORAGE_BUFFER, vec4_ty);
    let ptr_ssbo_u32 = b.ty_ptr(enums::SC_STORAGE_BUFFER, u32_ty);
    let ptr_out_f32 = b.ty_ptr(enums::SC_OUTPUT, f32_ty);
    let ptr_out_vec4 = b.ty_ptr(enums::SC_OUTPUT, vec4_ty);
    let ptr_fn_vec3 = b.ty_ptr(enums::SC_FUNCTION, vec3_ty);
    let arr8_vec3_fn = b.ty_array(vec3_ty, 8);

    let main_id = b.begin_main();

    // Local variables (emitted in function entry block)
    let raw_n1_var = b.local_var(vec3_ty);
    let raw_n2_var = b.local_var(vec3_ty);
    let uv1_var = b.local_var(vec4_ty);
    let uv2_var = b.local_var(vec4_ty);
    let uv3_var = b.local_var(vec4_ty);
    let norm0_var = b.local_var(vec3_ty);
    let norm1_var = b.local_var(vec3_ty);
    let norm2_var = b.local_var(vec3_ty);
    let out_c_vars = [b.local_var(vec4_ty), b.local_var(vec4_ty)];
    let rgb_acc_var = b.local_var(vec3_ty);
    let alp_acc_var = b.local_var(f32_ty);
    let li_var = b.local_var(u32_ty);
    let tc_arr_var = b.local_var(arr8_vec3_fn);
    let tc_tmp_var = b.local_var(vec3_ty);

    b.store(raw_n1_var, v3_zero);
    b.store(raw_n2_var, v3_zero);
    b.store(uv1_var, v4_zero);
    b.store(uv2_var, v4_zero);
    b.store(uv3_var, v4_zero);
    b.store(norm0_var, v3_zero);
    b.store(norm1_var, v3_zero);
    b.store(norm2_var, v3_zero);
    b.store(out_c_vars[0], v4_zero);
    b.store(out_c_vars[1], v4_zero);

    let idx_raw = b.load(i32_ty, vtx_idx_var);
    let idx_u = b.emit_res(op::BITCAST, u32_ty, &[idx_raw]);
    let max_vtx = b.const_u32((crate::worker::MAX_SLOT_VERTICES as u32) - 1);
    let idx = b.glsl(u32_ty, enums::GLSL_UMIN, &[idx_u, max_vtx]);

    // Load compact 64-byte raw vertex attributes from binding 0
    let p_pos = b.access_chain(ptr_ssbo_vec3, vtx_ssbo, &[c0_i, idx, c0_i]);
    let raw_pos = b.load(vec3_ty, p_pos);
    let p_ma = b.access_chain(ptr_ssbo_u32, vtx_ssbo, &[c0_i, idx, c1_i]);
    let mtx_a = b.load(u32_ty, p_ma);
    let p_n0 = b.access_chain(ptr_ssbo_vec3, vtx_ssbo, &[c0_i, idx, c2_i]);
    let raw_n0 = b.load(vec3_ty, p_n0);
    let p_mb = b.access_chain(ptr_ssbo_u32, vtx_ssbo, &[c0_i, idx, c3_i]);
    let mtx_b = b.load(u32_ty, p_mb);
    let p_c0 = b.access_chain(ptr_ssbo_u32, vtx_ssbo, &[c0_i, idx, c4_i]);
    let raw_c0_u = b.load(u32_ty, p_c0);
    let p_c1 = b.access_chain(ptr_ssbo_u32, vtx_ssbo, &[c0_i, idx, c5_i]);
    let raw_c1_u = b.load(u32_ty, p_c1);
    let p_xfh = b.access_chain(ptr_ssbo_u32, vtx_ssbo, &[c0_i, idx, c6_i]);
    let xf_hdr = b.load(u32_ty, p_xfh);
    let p_ext = b.access_chain(ptr_ssbo_u32, vtx_ssbo, &[c0_i, idx, c7_i]);
    let ext_off = b.load(u32_ty, p_ext);
    let p_uv01 = b.access_chain(ptr_ssbo_vec4, vtx_ssbo, &[c0_i, idx, c8_i]);
    let uv01 = b.load(vec4_ty, p_uv01);

    // Conditionally fetch extended vertex attributes (`nrm1`, `nrm2`, and optionally `uv2..7`) from XfPool.
    // Bit 31 (`0x8000_0000`) marks presence of `uv2..7` (5 words); when clear, only 2 words (`nrm1`, `nrm2`) exist.
    let has_ext = b.emit_res(op::I_NOT_EQUAL, bool_ty, &[ext_off, c0_u]);
    let l_ext = b.id();
    let l_ext_end = b.id();
    b.branch_if(has_ext, l_ext, l_ext_end, l_ext_end);
    b.label(l_ext);
    {
        let ext_mask = b.const_u32(0x7FFF_FFFF);
        let ext_hi_bit = b.const_u32(0x8000_0000);
        let ext_word = b.emit_res(op::BITWISE_AND, u32_ty, &[ext_off, ext_mask]);
        let ext_base = b.emit_res(op::I_SUB, u32_ty, &[ext_word, c1_u]);
        let e0 = load_pool_vec4(&mut b, xf_pool, ext_base);
        let e0x = b.extract(f32_ty, e0, 0);
        let e0y = b.extract(f32_ty, e0, 1);
        let e0z = b.extract(f32_ty, e0, 2);
        let e0_v3 = b.construct(vec3_ty, &[e0x, e0y, e0z]);
        b.store(raw_n1_var, e0_v3);

        let ext_1 = b.emit_res(op::I_ADD, u32_ty, &[ext_base, c1_u]);
        let e1 = load_pool_vec4(&mut b, xf_pool, ext_1);
        let e1x = b.extract(f32_ty, e1, 0);
        let e1y = b.extract(f32_ty, e1, 1);
        let e1z = b.extract(f32_ty, e1, 2);
        let e1_v3 = b.construct(vec3_ty, &[e1x, e1y, e1z]);
        b.store(raw_n2_var, e1_v3);

        let has_uv_hi_u = b.emit_res(op::BITWISE_AND, u32_ty, &[ext_off, ext_hi_bit]);
        let has_uv_hi = b.emit_res(op::I_NOT_EQUAL, bool_ty, &[has_uv_hi_u, c0_u]);
        let l_ext_uv = b.id();
        let l_ext_uv_end = b.id();
        b.branch_if(has_uv_hi, l_ext_uv, l_ext_uv_end, l_ext_uv_end);
        b.label(l_ext_uv);
        {
            let ext_2 = b.emit_res(op::I_ADD, u32_ty, &[ext_base, c2_u]);
            let e2 = load_pool_vec4(&mut b, xf_pool, ext_2);
            b.store(uv1_var, e2);

            let ext_3 = b.emit_res(op::I_ADD, u32_ty, &[ext_base, c3_u]);
            let e3 = load_pool_vec4(&mut b, xf_pool, ext_3);
            b.store(uv2_var, e3);

            let ext_4 = b.emit_res(op::I_ADD, u32_ty, &[ext_base, c4_u]);
            let e4 = load_pool_vec4(&mut b, xf_pool, ext_4);
            b.store(uv3_var, e4);
            b.emit(op::BRANCH, &[l_ext_uv_end]);
        }
        b.label(l_ext_uv_end);
        b.emit(op::BRANCH, &[l_ext_end]);
    }
    b.label(l_ext_end);
    let raw_n1 = b.load(vec3_ty, raw_n1_var);
    let raw_n2 = b.load(vec3_ty, raw_n2_var);
    let uv_pairs =
        [uv01, b.load(vec4_ty, uv1_var), b.load(vec4_ty, uv2_var), b.load(vec4_ty, uv3_var)];

    // Load XfPool sub-block offsets (hdr + 0) & XF metadata (hdr + 3)
    let ptrs = load_pool_uvec4(&mut b, xf_pool, xf_hdr);
    let pos_off = b.extract(u32_ty, ptrs, 0);
    let norm_off = b.extract(u32_ty, ptrs, 1);
    let post_off = b.extract(u32_ty, ptrs, 2);
    let lights_off = b.extract(u32_ty, ptrs, 3);

    let hdr_meta = b.emit_res(op::I_ADD, u32_ty, &[xf_hdr, c3_u]);
    let xf_meta = load_pool_uvec4(&mut b, xf_pool, hdr_meta);
    let num_chans = b.extract(u32_ty, xf_meta, 0);
    let num_tex_gens = b.extract(u32_ty, xf_meta, 1);
    let xf_flags = b.extract(u32_ty, xf_meta, 2);
    let x_flip_u = b.extract(u32_ty, xf_meta, 3);
    let x_flip = b.emit_res(op::BITCAST, f32_ty, &[x_flip_u]);
    let need_norm0_u = bitfield_u32(&mut b, xf_flags, 1, 1);
    let need_ntb_u = bitfield_u32(&mut b, xf_flags, 2, 1);

    // -------------------------------------------------------------------------
    // Stage 1: Modelview & Projection Position Transform
    // -------------------------------------------------------------------------
    let pos_mtx_raw = bitfield_u32(&mut b, mtx_a, 0, 0x3F);
    let pos_row_rel = b.glsl(u32_ty, enums::GLSL_UMIN, &[pos_mtx_raw, c61_u]);
    let pos_row0 = b.emit_res(op::I_ADD, u32_ty, &[pos_off, pos_row_rel]);
    let pos_row1 = b.emit_res(op::I_ADD, u32_ty, &[pos_row0, c1_u]);
    let pos_row2 = b.emit_res(op::I_ADD, u32_ty, &[pos_row0, c2_u]);
    let pm0 = load_pool_vec4(&mut b, xf_pool, pos_row0);
    let pm1 = load_pool_vec4(&mut b, xf_pool, pos_row1);
    let pm2 = load_pool_vec4(&mut b, xf_pool, pos_row2);

    let px = b.extract(f32_ty, raw_pos, 0);
    let py = b.extract(f32_ty, raw_pos, 1);
    let pz = b.extract(f32_ty, raw_pos, 2);
    let pos4 = b.construct(vec4_ty, &[px, py, pz, f1]);
    let mv0 = b.emit_res(op::DOT, f32_ty, &[pm0, pos4]);
    let mv1 = b.emit_res(op::DOT, f32_ty, &[pm1, pos4]);
    let mv2 = b.emit_res(op::DOT, f32_ty, &[pm2, pos4]);
    let mv_pos = b.construct(vec3_ty, &[mv0, mv1, mv2]);

    let hdr_p0 = b.emit_res(op::I_ADD, u32_ty, &[xf_hdr, c1_u]);
    let hdr_p1 = b.emit_res(op::I_ADD, u32_ty, &[xf_hdr, c2_u]);
    let proj0 = load_pool_vec4(&mut b, xf_pool, hdr_p0);
    let proj1 = load_pool_vec4(&mut b, xf_pool, hdr_p1);
    let pr0 = b.extract(f32_ty, proj0, 0);
    let pr1 = b.extract(f32_ty, proj0, 1);
    let pr2 = b.extract(f32_ty, proj0, 2);
    let pr3 = b.extract(f32_ty, proj0, 3);
    let pr4 = b.extract(f32_ty, proj1, 0);
    let pr5 = b.extract(f32_ty, proj1, 1);
    let ortho_f = b.extract(f32_ty, proj1, 2);
    let y_flip = b.extract(f32_ty, proj1, 3);

    let is_ortho = b.emit_res(op::F_ORD_NOT_EQUAL, bool_ty, &[ortho_f, f0]);

    // Ortho clip_pos
    let ox_m = b.emit_res(op::F_MUL, f32_ty, &[pr0, mv0]);
    let ox = b.emit_res(op::F_ADD, f32_ty, &[ox_m, pr1]);
    let oy_m = b.emit_res(op::F_MUL, f32_ty, &[pr2, mv1]);
    let oy = b.emit_res(op::F_ADD, f32_ty, &[oy_m, pr3]);
    let oz_m = b.emit_res(op::F_MUL, f32_ty, &[pr4, mv2]);
    let oz = b.emit_res(op::F_ADD, f32_ty, &[oz_m, pr5]);
    let clip_ortho = b.construct(vec4_ty, &[ox, oy, oz, f1]);

    // Perspective clip_pos
    let p_x1 = b.emit_res(op::F_MUL, f32_ty, &[pr1, mv2]);
    let per_x = b.emit_res(op::F_ADD, f32_ty, &[ox_m, p_x1]);
    let p_y1 = b.emit_res(op::F_MUL, f32_ty, &[pr3, mv2]);
    let per_y = b.emit_res(op::F_ADD, f32_ty, &[oy_m, p_y1]);
    let per_z = b.emit_res(op::F_MUL, f32_ty, &[oz, f_zbias]);
    let per_w = b.emit_res(op::F_NEGATE, f32_ty, &[mv2]);
    let clip_persp = b.construct(vec4_ty, &[per_x, per_y, per_z, per_w]);

    let clip_base = select_vec(&mut b, 4, is_ortho, clip_ortho, clip_persp);
    let mut cx = b.extract(f32_ty, clip_base, 0);
    let mut cy = b.extract(f32_ty, clip_base, 1);
    let cz = b.extract(f32_ty, clip_base, 2);
    let cw = b.extract(f32_ty, clip_base, 3);

    // Optional Line/Point screen-aligned quad offset encoded in mtx_b[26:24]
    if emit_corner {
        let corner_code = bitfield_u32(&mut b, mtx_b, 24, 7);
        let has_corner = b.emit_res(op::I_NOT_EQUAL, bool_ty, &[corner_code, c0_u]);
        let cx_var = b.local_var(f32_ty);
        let cy_var = b.local_var(f32_ty);
        b.store(cx_var, cx);
        b.store(cy_var, cy);

        let l_crn = b.id();
        let l_crn_end = b.id();
        b.branch_if(has_corner, l_crn, l_crn_end, l_crn_end);
        b.label(l_crn);
        {
            let hdr_lp = b.emit_res(op::I_ADD, u32_ty, &[xf_hdr, c17_u]);
            let lp = load_pool_vec4(&mut b, xf_pool, hdr_lp);
            let line_dy = b.extract(f32_ty, lp, 0);
            let pt_rx = b.extract(f32_ty, lp, 1);
            let pt_ry = b.extract(f32_ty, lp, 2);
            let neg_rx = b.emit_res(op::F_NEGATE, f32_ty, &[pt_rx]);
            let neg_ry = b.emit_res(op::F_NEGATE, f32_ty, &[pt_ry]);

            let is_c1 = b.emit_res(op::I_EQUAL, bool_ty, &[corner_code, c1_u]);
            let is_c2 = b.emit_res(op::I_EQUAL, bool_ty, &[corner_code, c2_u]);
            let is_c3 = b.emit_res(op::I_EQUAL, bool_ty, &[corner_code, c3_u]);
            let is_c4 = b.emit_res(op::I_EQUAL, bool_ty, &[corner_code, c4_u]);
            let is_c5 = b.emit_res(op::I_EQUAL, bool_ty, &[corner_code, c5_u]);

            let dx_2 = b.emit_res(op::SELECT, f32_ty, &[is_c2, neg_rx, f0]);
            let dx_3 = b.emit_res(op::SELECT, f32_ty, &[is_c3, pt_rx, dx_2]);
            let dx_4 = b.emit_res(op::SELECT, f32_ty, &[is_c4, pt_rx, dx_3]);
            let dx_f = b.emit_res(op::SELECT, f32_ty, &[is_c5, neg_rx, dx_4]);

            let dy_1 = b.emit_res(op::SELECT, f32_ty, &[is_c1, line_dy, f0]);
            let dy_2 = b.emit_res(op::SELECT, f32_ty, &[is_c2, neg_ry, dy_1]);
            let dy_3 = b.emit_res(op::SELECT, f32_ty, &[is_c3, neg_ry, dy_2]);
            let dy_4 = b.emit_res(op::SELECT, f32_ty, &[is_c4, pt_ry, dy_3]);
            let dy_f = b.emit_res(op::SELECT, f32_ty, &[is_c5, pt_ry, dy_4]);

            let dcx = b.emit_res(op::F_MUL, f32_ty, &[dx_f, cw]);
            let dcy = b.emit_res(op::F_MUL, f32_ty, &[dy_f, cw]);
            let ncx = b.emit_res(op::F_ADD, f32_ty, &[cx, dcx]);
            let ncy = b.emit_res(op::F_ADD, f32_ty, &[cy, dcy]);
            b.store(cx_var, ncx);
            b.store(cy_var, ncy);
            b.emit(op::BRANCH, &[l_crn_end]);
        }
        b.label(l_crn_end);
        cx = b.load(f32_ty, cx_var);
        cy = b.load(f32_ty, cy_var);
    }

    // Flipper clip space -> Vulkan NDC: x_vk = cx * x_flip, y_vk = cy * y_flip.
    // When `depthClamp` + `shaderClipDistance` are active, clip explicitly against Flipper's
    // `-w <= cz <= 0` planes (`clipDist0 = cz*(1-1e-7) + cw`, `clipDist1 = -cz*(1-1e-7)`),
    // and apply vertex-stage depth range `(z_scale, z_bias)` from `hdr[18]` so oversized or
    // reversed Flipper viewport depth ranges (`|farZ| > 2^24-1`, `|zRange| > 2^24-1`, or
    // `zRange < 0`) map and clamp identically to Flipper hardware and Dolphin's
    // `VertexShaderManager::UseVertexDepthRange()`.
    let vk_x = b.emit_res(op::F_MUL, f32_ty, &[cx, x_flip]);
    let vk_y = b.emit_res(op::F_MUL, f32_ty, &[cy, y_flip]);
    let vk_z = if emit_clip_distance {
        let hdr_z = b.emit_res(op::I_ADD, u32_ty, &[xf_hdr, c18_u]);
        let z_cfg = load_pool_vec4(&mut b, xf_pool, hdr_z);
        let z_scale = b.extract(f32_ty, z_cfg, 0);
        let z_bias = b.extract(f32_ty, z_cfg, 1);
        let cz_s = b.emit_res(op::F_MUL, f32_ty, &[cz, z_scale]);
        let cw_b = b.emit_res(op::F_MUL, f32_ty, &[cw, z_bias]);
        b.emit_res(op::F_ADD, f32_ty, &[cz_s, cw_b])
    } else {
        b.emit_res(op::F_ADD, f32_ty, &[cz, cw])
    };
    let vk_pos = b.construct(vec4_ty, &[vk_x, vk_y, vk_z, cw]);
    let gl_pos_ptr = b.access_chain(ptr_out_vec4, per_vtx_var, &[c0_i]);
    b.store(gl_pos_ptr, vk_pos);
    if emit_clip_distance {
        let clip_depth = b.emit_res(op::F_MUL, f32_ty, &[cz, f_zbias]);
        let clip_near = b.emit_res(op::F_ADD, f32_ty, &[clip_depth, cw]);
        let clip_far = b.emit_res(op::F_NEGATE, f32_ty, &[clip_depth]);
        let cd0_ptr = b.access_chain(ptr_out_f32, per_vtx_var, &[c1_i, c0_i]);
        let cd1_ptr = b.access_chain(ptr_out_f32, per_vtx_var, &[c1_i, c1_i]);
        b.store(cd0_ptr, clip_near);
        b.store(cd1_ptr, clip_far);
    }

    // -------------------------------------------------------------------------
    // Stage 2: Normal / NTB Transform (uniformly skipped when unused)
    // -------------------------------------------------------------------------
    if emit_colors > 0 || emit_uvs > 0 {
        let need_any_nrm_u = b.emit_res(op::BITWISE_OR, u32_ty, &[need_norm0_u, need_ntb_u]);
        let need_any_nrm = b.emit_res(op::I_NOT_EQUAL, bool_ty, &[need_any_nrm_u, c0_u]);
        let l_nrm = b.id();
        let l_nrm_end = b.id();
        b.branch_if(need_any_nrm, l_nrm, l_nrm_end, l_nrm_end);
        b.label(l_nrm);
        {
            let n_idx_raw = bitfield_u32(&mut b, mtx_a, 0, 31);
            let n_row_rel = b.glsl(u32_ty, enums::GLSL_UMIN, &[n_idx_raw, c29_u]);
            let n_row0 = b.emit_res(op::I_ADD, u32_ty, &[norm_off, n_row_rel]);
            let n_row1 = b.emit_res(op::I_ADD, u32_ty, &[n_row0, c1_u]);
            let n_row2 = b.emit_res(op::I_ADD, u32_ty, &[n_row0, c2_u]);
            let nm0_4 = load_pool_vec4(&mut b, xf_pool, n_row0);
            let nm1_4 = load_pool_vec4(&mut b, xf_pool, n_row1);
            let nm2_4 = load_pool_vec4(&mut b, xf_pool, n_row2);
            let nm0 = b.shuffle(vec3_ty, nm0_4, nm0_4, &[0, 1, 2]);
            let nm1 = b.shuffle(vec3_ty, nm1_4, nm1_4, &[0, 1, 2]);
            let nm2 = b.shuffle(vec3_ty, nm2_4, nm2_4, &[0, 1, 2]);

            let mul_n = |b: &mut SpvBuilder, v: u32| -> u32 {
                let x = b.emit_res(op::DOT, f32_ty, &[nm0, v]);
                let y = b.emit_res(op::DOT, f32_ty, &[nm1, v]);
                let z = b.emit_res(op::DOT, f32_ty, &[nm2, v]);
                b.construct(vec3_ty, &[x, y, z])
            };

            let do_n0 = b.emit_res(op::I_NOT_EQUAL, bool_ty, &[need_norm0_u, c0_u]);
            let l_n0 = b.id();
            let l_n0_end = b.id();
            b.branch_if(do_n0, l_n0, l_n0_end, l_n0_end);
            b.label(l_n0);
            {
                let tn0 = mul_n(&mut b, raw_n0);
                let nn0 = emit_normalize3(&mut b, tn0, v3_zero);
                b.store(norm0_var, nn0);
                b.emit(op::BRANCH, &[l_n0_end]);
            }
            b.label(l_n0_end);

            let do_ntb = b.emit_res(op::I_NOT_EQUAL, bool_ty, &[need_ntb_u, c0_u]);
            let l_ntb = b.id();
            let l_ntb_end = b.id();
            b.branch_if(do_ntb, l_ntb, l_ntb_end, l_ntb_end);
            b.label(l_ntb);
            {
                let tn1 = mul_n(&mut b, raw_n1);
                let tn2 = mul_n(&mut b, raw_n2);
                b.store(norm1_var, tn1);
                b.store(norm2_var, tn2);
                b.emit(op::BRANCH, &[l_ntb_end]);
            }
            b.label(l_ntb_end);
            b.emit(op::BRANCH, &[l_nrm_end]);
        }
        b.label(l_nrm_end);
    }

    let norm0 = b.load(vec3_ty, norm0_var);
    let norm1 = b.load(vec3_ty, norm1_var);
    let norm2 = b.load(vec3_ty, norm2_var);

    // -------------------------------------------------------------------------
    // Stage 3: 2-Channel Color & Alpha Lighting
    // -------------------------------------------------------------------------
    if emit_colors > 0 {
        let unpack_rgba = |b: &mut SpvBuilder, packed: u32| -> u32 {
            let r_u = bitfield_u32(b, packed, 0, 0xFF);
            let g_u = bitfield_u32(b, packed, 8, 0xFF);
            let b_u = bitfield_u32(b, packed, 16, 0xFF);
            let a_u = bitfield_u32(b, packed, 24, 0xFF);
            let rf = b.emit_res(op::CONVERT_U_TO_F, f32_ty, &[r_u]);
            let gf = b.emit_res(op::CONVERT_U_TO_F, f32_ty, &[g_u]);
            let bf = b.emit_res(op::CONVERT_U_TO_F, f32_ty, &[b_u]);
            let af = b.emit_res(op::CONVERT_U_TO_F, f32_ty, &[a_u]);
            b.construct(vec4_ty, &[rf, gf, bf, af])
        };
        let vtx_colors = [unpack_rgba(&mut b, raw_c0_u), unpack_rgba(&mut b, raw_c1_u)];

        let hdr_chans = b.emit_res(op::I_ADD, u32_ty, &[xf_hdr, c8_u]);
        let chan_ctrl = load_pool_uvec4(&mut b, xf_pool, hdr_chans);

        for ch in 0..emit_colors {
            let ch_u = b.const_u32(ch as u32);
            let amb_off_c = b.const_u32((4 + ch) as u32);
            let mat_off_c = b.const_u32((6 + ch) as u32);
            let ch_active = b.emit_res(op::U_LESS_THAN, bool_ty, &[ch_u, num_chans]);
            let l_ch = b.id();
            let l_ch_end = b.id();
            b.branch_if(ch_active, l_ch, l_ch_end, l_ch_end);
            b.label(l_ch);
            {
                let col_reg = b.extract(u32_ty, chan_ctrl, ch as u32);
                let alp_reg = b.extract(u32_ty, chan_ctrl, (ch + 2) as u32);

                let amb_word = b.emit_res(op::I_ADD, u32_ty, &[xf_hdr, amb_off_c]);
                let mat_word = b.emit_res(op::I_ADD, u32_ty, &[xf_hdr, mat_off_c]);
                let amb_reg = load_pool_vec4(&mut b, xf_pool, amb_word);
                let mat_reg = load_pool_vec4(&mut b, xf_pool, mat_word);
                let vtx_c = vtx_colors[ch];

                // Color RGB
                let c_mat_u = bitfield_u32(&mut b, col_reg, 0, 1);
                let c_mat_vtx = b.emit_res(op::I_NOT_EQUAL, bool_ty, &[c_mat_u, c0_u]);
                let mat_rgba = select_vec(&mut b, 4, c_mat_vtx, vtx_c, mat_reg);
                let mat_rgb = b.shuffle(vec3_ty, mat_rgba, mat_rgba, &[0, 1, 2]);
                b.store(rgb_acc_var, mat_rgb);

                let c_lit_u = bitfield_u32(&mut b, col_reg, 1, 1);
                let c_lit = b.emit_res(op::I_NOT_EQUAL, bool_ty, &[c_lit_u, c0_u]);
                let l_clit = b.id();
                let l_clit_end = b.id();
                b.branch_if(c_lit, l_clit, l_clit_end, l_clit_end);
                b.label(l_clit);
                {
                    let c_amb_u = bitfield_u32(&mut b, col_reg, 6, 1);
                    let c_amb_vtx = b.emit_res(op::I_NOT_EQUAL, bool_ty, &[c_amb_u, c0_u]);
                    let amb_rgba = select_vec(&mut b, 4, c_amb_vtx, vtx_c, amb_reg);
                    let amb_rgb = b.shuffle(vec3_ty, amb_rgba, amb_rgba, &[0, 1, 2]);
                    b.store(rgb_acc_var, amb_rgb);

                    let lm_lo = bitfield_u32(&mut b, col_reg, 2, 0x0F);
                    let lm_hi_raw = bitfield_u32(&mut b, col_reg, 11, 0x0F);
                    let lm_hi = b.emit_res(op::SHIFT_LEFT_LOGICAL, u32_ty, &[lm_hi_raw, c4_u]);
                    let light_mask = b.emit_res(op::BITWISE_OR, u32_ty, &[lm_lo, lm_hi]);
                    let diff_fn = bitfield_u32(&mut b, col_reg, 7, 3);
                    let attn_fn = bitfield_u32(&mut b, col_reg, 9, 3);

                    let has_lights = b.emit_res(op::I_NOT_EQUAL, bool_ty, &[light_mask, c0_u]);
                    let l_hl = b.id();
                    let l_hl_end = b.id();
                    b.branch_if(has_lights, l_hl, l_hl_end, l_hl_end);
                    b.label(l_hl);
                    {
                        b.store(li_var, c0_u);
                        let l_hdr = b.id();
                        let l_cond = b.id();
                        let l_body = b.id();
                        let l_cont = b.id();
                        let l_merge = b.id();
                        b.emit(op::BRANCH, &[l_hdr]);
                        b.label(l_hdr);
                        b.emit(op::LOOP_MERGE, &[l_merge, l_cont, 0]);
                        b.emit(op::BRANCH, &[l_cond]);
                        b.label(l_cond);
                        let li = b.load(u32_ty, li_var);
                        let lt = b.emit_res(op::U_LESS_THAN, bool_ty, &[li, c8_u]);
                        b.emit(op::BRANCH_CONDITIONAL, &[lt, l_body, l_merge]);
                        b.label(l_body);
                        {
                            let bit = b.emit_res(op::SHIFT_LEFT_LOGICAL, u32_ty, &[c1_u, li]);
                            let masked = b.emit_res(op::BITWISE_AND, u32_ty, &[light_mask, bit]);
                            let on = b.emit_res(op::I_NOT_EQUAL, bool_ty, &[masked, c0_u]);
                            let l_on = b.id();
                            let l_on_end = b.id();
                            b.branch_if(on, l_on, l_on_end, l_on_end);
                            b.label(l_on);
                            {
                                let (l_col, scale) = emit_xf_light_eval(
                                    &mut b, xf_pool, lights_off, mv_pos, norm0, li, diff_fn,
                                    attn_fn, v3_zero,
                                );
                                let l_rgb = b.shuffle(vec3_ty, l_col, l_col, &[0, 1, 2]);
                                let contrib =
                                    b.emit_res(op::VECTOR_TIMES_SCALAR, vec3_ty, &[l_rgb, scale]);
                                let cur = b.load(vec3_ty, rgb_acc_var);
                                let sum = b.emit_res(op::F_ADD, vec3_ty, &[cur, contrib]);
                                b.store(rgb_acc_var, sum);
                                b.emit(op::BRANCH, &[l_on_end]);
                            }
                            b.label(l_on_end);
                            b.emit(op::BRANCH, &[l_cont]);
                        }
                        b.label(l_cont);
                        let li_next = b.emit_res(op::I_ADD, u32_ty, &[li, c1_u]);
                        b.store(li_var, li_next);
                        b.emit(op::BRANCH, &[l_hdr]);
                        b.label(l_merge);
                        b.emit(op::BRANCH, &[l_hl_end]);
                    }
                    b.label(l_hl_end);

                    let acc = b.load(vec3_ty, rgb_acc_var);
                    let mr = b.extract(f32_ty, mat_rgb, 0);
                    let mg = b.extract(f32_ty, mat_rgb, 1);
                    let mb = b.extract(f32_ty, mat_rgb, 2);
                    let ar = b.extract(f32_ty, acc, 0);
                    let ag = b.extract(f32_ty, acc, 1);
                    let ab = b.extract(f32_ty, acc, 2);
                    let or = emit_flipper_light_modulate(&mut b, mr, ar);
                    let og = emit_flipper_light_modulate(&mut b, mg, ag);
                    let ob = emit_flipper_light_modulate(&mut b, mb, ab);
                    let mod_rgb = b.construct(vec3_ty, &[or, og, ob]);
                    b.store(rgb_acc_var, mod_rgb);
                    b.emit(op::BRANCH, &[l_clit_end]);
                }
                b.label(l_clit_end);

                // Alpha channel
                let a_mat_u = bitfield_u32(&mut b, alp_reg, 0, 1);
                let a_mat_vtx = b.emit_res(op::I_NOT_EQUAL, bool_ty, &[a_mat_u, c0_u]);
                let vtx_a = b.extract(f32_ty, vtx_c, 3);
                let reg_mat_a = b.extract(f32_ty, mat_reg, 3);
                let reg_amb_a = b.extract(f32_ty, amb_reg, 3);
                let mat_a = b.emit_res(op::SELECT, f32_ty, &[a_mat_vtx, vtx_a, reg_mat_a]);
                b.store(alp_acc_var, mat_a);

                let a_lit_u = bitfield_u32(&mut b, alp_reg, 1, 1);
                let a_lit = b.emit_res(op::I_NOT_EQUAL, bool_ty, &[a_lit_u, c0_u]);
                let l_alit = b.id();
                let l_alit_end = b.id();
                b.branch_if(a_lit, l_alit, l_alit_end, l_alit_end);
                b.label(l_alit);
                {
                    let a_amb_u = bitfield_u32(&mut b, alp_reg, 6, 1);
                    let a_amb_vtx = b.emit_res(op::I_NOT_EQUAL, bool_ty, &[a_amb_u, c0_u]);
                    let amb_a = b.emit_res(op::SELECT, f32_ty, &[a_amb_vtx, vtx_a, reg_amb_a]);
                    b.store(alp_acc_var, amb_a);

                    let lm_lo = bitfield_u32(&mut b, alp_reg, 2, 0x0F);
                    let lm_hi_raw = bitfield_u32(&mut b, alp_reg, 11, 0x0F);
                    let lm_hi = b.emit_res(op::SHIFT_LEFT_LOGICAL, u32_ty, &[lm_hi_raw, c4_u]);
                    let light_mask = b.emit_res(op::BITWISE_OR, u32_ty, &[lm_lo, lm_hi]);
                    let diff_fn = bitfield_u32(&mut b, alp_reg, 7, 3);
                    let attn_fn = bitfield_u32(&mut b, alp_reg, 9, 3);

                    let has_lights = b.emit_res(op::I_NOT_EQUAL, bool_ty, &[light_mask, c0_u]);
                    let l_hl = b.id();
                    let l_hl_end = b.id();
                    b.branch_if(has_lights, l_hl, l_hl_end, l_hl_end);
                    b.label(l_hl);
                    {
                        b.store(li_var, c0_u);
                        let l_hdr = b.id();
                        let l_cond = b.id();
                        let l_body = b.id();
                        let l_cont = b.id();
                        let l_merge = b.id();
                        b.emit(op::BRANCH, &[l_hdr]);
                        b.label(l_hdr);
                        b.emit(op::LOOP_MERGE, &[l_merge, l_cont, 0]);
                        b.emit(op::BRANCH, &[l_cond]);
                        b.label(l_cond);
                        let li = b.load(u32_ty, li_var);
                        let lt = b.emit_res(op::U_LESS_THAN, bool_ty, &[li, c8_u]);
                        b.emit(op::BRANCH_CONDITIONAL, &[lt, l_body, l_merge]);
                        b.label(l_body);
                        {
                            let bit = b.emit_res(op::SHIFT_LEFT_LOGICAL, u32_ty, &[c1_u, li]);
                            let masked = b.emit_res(op::BITWISE_AND, u32_ty, &[light_mask, bit]);
                            let on = b.emit_res(op::I_NOT_EQUAL, bool_ty, &[masked, c0_u]);
                            let l_on = b.id();
                            let l_on_end = b.id();
                            b.branch_if(on, l_on, l_on_end, l_on_end);
                            b.label(l_on);
                            {
                                let (l_col, scale) = emit_xf_light_eval(
                                    &mut b, xf_pool, lights_off, mv_pos, norm0, li, diff_fn,
                                    attn_fn, v3_zero,
                                );
                                let la = b.extract(f32_ty, l_col, 3);
                                let contrib = b.emit_res(op::F_MUL, f32_ty, &[la, scale]);
                                let cur = b.load(f32_ty, alp_acc_var);
                                let sum = b.emit_res(op::F_ADD, f32_ty, &[cur, contrib]);
                                b.store(alp_acc_var, sum);
                                b.emit(op::BRANCH, &[l_on_end]);
                            }
                            b.label(l_on_end);
                            b.emit(op::BRANCH, &[l_cont]);
                        }
                        b.label(l_cont);
                        let li_next = b.emit_res(op::I_ADD, u32_ty, &[li, c1_u]);
                        b.store(li_var, li_next);
                        b.emit(op::BRANCH, &[l_hdr]);
                        b.label(l_merge);
                        b.emit(op::BRANCH, &[l_hl_end]);
                    }
                    b.label(l_hl_end);

                    let acc_a = b.load(f32_ty, alp_acc_var);
                    let mod_a = emit_flipper_light_modulate(&mut b, mat_a, acc_a);
                    b.store(alp_acc_var, mod_a);
                    b.emit(op::BRANCH, &[l_alit_end]);
                }
                b.label(l_alit_end);

                let final_rgb = b.load(vec3_ty, rgb_acc_var);
                let final_a = b.load(f32_ty, alp_acc_var);
                let fr = b.extract(f32_ty, final_rgb, 0);
                let fg = b.extract(f32_ty, final_rgb, 1);
                let fb = b.extract(f32_ty, final_rgb, 2);
                let col255 = b.construct(vec4_ty, &[fr, fg, fb, final_a]);
                let col01 = b.emit_res(op::VECTOR_TIMES_SCALAR, vec4_ty, &[col255, f_inv255]);
                b.store(out_c_vars[ch], col01);
                b.emit(op::BRANCH, &[l_ch_end]);
            }
            b.label(l_ch_end);
        }
    }

    let final_c0 = b.load(vec4_ty, out_c_vars[0]);
    let final_c1 = b.load(vec4_ty, out_c_vars[1]);
    if let Some(oc0) = out_c0 {
        b.store(oc0, final_c0);
    }
    if let Some(oc1) = out_c1 {
        b.store(oc1, final_c1);
    }

    // -------------------------------------------------------------------------
    // Stage 4: Active Texture Coordinate Generation (0..=8)
    // -------------------------------------------------------------------------
    if emit_uvs > 0 {
        let uv_zero_val = if uv_is_vec3 { v3_zero } else { v4_zero };
        for &out_uv in &out_uvs {
            b.store(out_uv, uv_zero_val);
        }

        let w_ti0 = b.emit_res(op::I_ADD, u32_ty, &[xf_hdr, c9_u]);
        let w_ti1 = b.emit_res(op::I_ADD, u32_ty, &[xf_hdr, c10_u]);
        let tinfo =
            [load_pool_uvec4(&mut b, xf_pool, w_ti0), load_pool_uvec4(&mut b, xf_pool, w_ti1)];

        let w_pi0 = b.emit_res(op::I_ADD, u32_ty, &[xf_hdr, c11_u]);
        let w_pi1 = b.emit_res(op::I_ADD, u32_ty, &[xf_hdr, c12_u]);
        let pinfo =
            [load_pool_uvec4(&mut b, xf_pool, w_pi0), load_pool_uvec4(&mut b, xf_pool, w_pi1)];

        let mut tscales = [0u32; 4];
        for (si, slot) in tscales.iter_mut().enumerate() {
            let cs = b.const_u32((13 + si) as u32);
            let w_sc = b.emit_res(op::I_ADD, u32_ty, &[xf_hdr, cs]);
            *slot = load_pool_vec4(&mut b, xf_pool, w_sc);
        }

        // Extract 8 raw UV inputs (vec3(s, t, 1.0)) once
        let mut raw_tcs = [0u32; 8];
        for i in 0..8usize {
            let pair = uv_pairs[i >> 1];
            let base_c = ((i & 1) * 2) as u32;
            let su = b.extract(f32_ty, pair, base_c);
            let tv = b.extract(f32_ty, pair, base_c + 1);
            raw_tcs[i] = b.construct(vec3_ty, &[su, tv, f1]);
        }

        for i in 0..emit_uvs {
            let iu = b.const_u32(i as u32);
            let ii = b.const_i32(i as i32);
            let tg_active = b.emit_res(op::U_LESS_THAN, bool_ty, &[iu, num_tex_gens]);
            let l_tg = b.id();
            let l_tg_end = b.id();
            b.branch_if(tg_active, l_tg, l_tg_end, l_tg_end);
            b.label(l_tg);
            {
                let info = b.extract(u32_ty, tinfo[i >> 2], (i & 3) as u32);
                let post = b.extract(u32_ty, pinfo[i >> 2], (i & 3) as u32);
                let proj_u = bitfield_u32(&mut b, info, 1, 1);
                let proj_stq = b.emit_res(op::I_NOT_EQUAL, bool_ty, &[proj_u, c0_u]);
                let abc1_u = bitfield_u32(&mut b, info, 2, 1);
                let input_abc1 = b.emit_res(op::I_NOT_EQUAL, bool_ty, &[abc1_u, c0_u]);
                let tg_type = bitfield_u32(&mut b, info, 4, 7);
                let src_row = bitfield_u32(&mut b, info, 7, 0x1F);
                let emboss_src = bitfield_u32(&mut b, info, 12, 7);
                let emboss_light = bitfield_u32(&mut b, info, 15, 7);

                b.store(tc_tmp_var, v3_def_tc);

                let is_reg = b.emit_res(op::I_EQUAL, bool_ty, &[tg_type, c0_u]);
                let l_reg = b.id();
                let l_nonreg = b.id();
                let l_tg_done = b.id();
                b.branch_if(is_reg, l_reg, l_nonreg, l_tg_done);

                // Regular matrix transform (texgen_type == 0)
                b.label(l_reg);
                {
                    let mut in_v = v3_def_tc;
                    let eq0 = b.emit_res(op::I_EQUAL, bool_ty, &[src_row, c0_u]);
                    in_v = select_vec(&mut b, 3, eq0, raw_pos, in_v);
                    let eq1 = b.emit_res(op::I_EQUAL, bool_ty, &[src_row, c1_u]);
                    in_v = select_vec(&mut b, 3, eq1, raw_n0, in_v);
                    let eq3 = b.emit_res(op::I_EQUAL, bool_ty, &[src_row, c3_u]);
                    in_v = select_vec(&mut b, 3, eq3, raw_n1, in_v);
                    let eq4 = b.emit_res(op::I_EQUAL, bool_ty, &[src_row, c4_u]);
                    in_v = select_vec(&mut b, 3, eq4, raw_n2, in_v);
                    for (t_idx, &rtc) in raw_tcs.iter().enumerate() {
                        let row_c = b.const_u32((5 + t_idx) as u32);
                        let eq_t = b.emit_res(op::I_EQUAL, bool_ty, &[src_row, row_c]);
                        in_v = select_vec(&mut b, 3, eq_t, rtc, in_v);
                    }

                    // NaN -> 1.0 replacement matching xf.rs
                    let ix0 = b.extract(f32_ty, in_v, 0);
                    let iy0 = b.extract(f32_ty, in_v, 1);
                    let iz0 = b.extract(f32_ty, in_v, 2);
                    let nx_nan = b.emit_res(op::IS_NAN, bool_ty, &[ix0]);
                    let ny_nan = b.emit_res(op::IS_NAN, bool_ty, &[iy0]);
                    let nz_nan = b.emit_res(op::IS_NAN, bool_ty, &[iz0]);
                    let ix = b.emit_res(op::SELECT, f32_ty, &[nx_nan, f1, ix0]);
                    let iy = b.emit_res(op::SELECT, f32_ty, &[ny_nan, f1, iy0]);
                    let iz_abc = b.emit_res(op::SELECT, f32_ty, &[nz_nan, f1, iz0]);
                    let iz = b.emit_res(op::SELECT, f32_ty, &[input_abc1, iz_abc, f1]);
                    let in4 = b.construct(vec4_ty, &[ix, iy, iz, f1]);

                    let tm_idx = if i < 4 {
                        bitfield_u32(&mut b, mtx_a, (6 + i * 6) as u32, 0x3F)
                    } else {
                        bitfield_u32(&mut b, mtx_b, ((i - 4) * 6) as u32, 0x3F)
                    };
                    let tm_row_rel = b.glsl(u32_ty, enums::GLSL_UMIN, &[tm_idx, c61_u]);
                    let tm_row0 = b.emit_res(op::I_ADD, u32_ty, &[pos_off, tm_row_rel]);
                    let tm_row1 = b.emit_res(op::I_ADD, u32_ty, &[tm_row0, c1_u]);
                    let tm_row2 = b.emit_res(op::I_ADD, u32_ty, &[tm_row0, c2_u]);
                    let tm0 = load_pool_vec4(&mut b, xf_pool, tm_row0);
                    let tm1 = load_pool_vec4(&mut b, xf_pool, tm_row1);
                    let tm2 = load_pool_vec4(&mut b, xf_pool, tm_row2);

                    let ox0 = b.emit_res(op::DOT, f32_ty, &[tm0, in4]);
                    let oy0 = b.emit_res(op::DOT, f32_ty, &[tm1, in4]);
                    let oz_dot = b.emit_res(op::DOT, f32_ty, &[tm2, in4]);
                    let oz0 = b.emit_res(op::SELECT, f32_ty, &[proj_stq, oz_dot, f1]);
                    let base_out = b.construct(vec3_ty, &[ox0, oy0, oz0]);
                    b.store(tc_tmp_var, base_out);

                    // Dual-texgen post-matrix (skipped uniformly when bit (8+i) of xf_flags is set)
                    let skip_post_u = bitfield_u32(&mut b, xf_flags, (8 + i) as u32, 1);
                    let do_post = b.emit_res(op::I_EQUAL, bool_ty, &[skip_post_u, c0_u]);
                    let l_post = b.id();
                    let l_post_end = b.id();
                    b.branch_if(do_post, l_post, l_post_end, l_post_end);
                    b.label(l_post);
                    {
                        let p_idx_raw = bitfield_u32(&mut b, post, 0, 0x3F);
                        let p_row_rel = b.glsl(u32_ty, enums::GLSL_UMIN, &[p_idx_raw, c61_u]);
                        let p_row0 = b.emit_res(op::I_ADD, u32_ty, &[post_off, p_row_rel]);
                        let p_row1 = b.emit_res(op::I_ADD, u32_ty, &[p_row0, c1_u]);
                        let p_row2 = b.emit_res(op::I_ADD, u32_ty, &[p_row0, c2_u]);
                        let dm0 = load_pool_vec4(&mut b, xf_pool, p_row0);
                        let dm1 = load_pool_vec4(&mut b, xf_pool, p_row1);
                        let dm2 = load_pool_vec4(&mut b, xf_pool, p_row2);

                        let p_norm_u = bitfield_u32(&mut b, post, 8, 1);
                        let p_norm = b.emit_res(op::I_NOT_EQUAL, bool_ty, &[p_norm_u, c0_u]);
                        let cur = b.load(vec3_ty, tc_tmp_var);
                        let cur_n = emit_normalize3(&mut b, cur, v3_zero);
                        let tv = select_vec(&mut b, 3, p_norm, cur_n, cur);
                        let tvx = b.extract(f32_ty, tv, 0);
                        let tvy = b.extract(f32_ty, tv, 1);
                        let tvz = b.extract(f32_ty, tv, 2);
                        let tv4 = b.construct(vec4_ty, &[tvx, tvy, tvz, f1]);
                        let px_o = b.emit_res(op::DOT, f32_ty, &[dm0, tv4]);
                        let py_o = b.emit_res(op::DOT, f32_ty, &[dm1, tv4]);
                        let pz_o = b.emit_res(op::DOT, f32_ty, &[dm2, tv4]);
                        let pout = b.construct(vec3_ty, &[px_o, py_o, pz_o]);
                        b.store(tc_tmp_var, pout);
                        b.emit(op::BRANCH, &[l_post_end]);
                    }
                    b.label(l_post_end);

                    let t_cur = b.load(vec3_ty, tc_tmp_var);
                    let tx = b.extract(f32_ty, t_cur, 0);
                    let ty = b.extract(f32_ty, t_cur, 1);
                    let tz = b.extract(f32_ty, t_cur, 2);
                    let z_eq0 = b.emit_res(op::F_ORD_EQUAL, bool_ty, &[tz, f0]);
                    let tx_h = b.emit_res(op::F_MUL, f32_ty, &[tx, f0_5]);
                    let ty_h = b.emit_res(op::F_MUL, f32_ty, &[ty, f0_5]);
                    let tx_cl = b.glsl(f32_ty, enums::GLSL_FCLAMP, &[tx_h, f_neg1, f1]);
                    let ty_cl = b.glsl(f32_ty, enums::GLSL_FCLAMP, &[ty_h, f_neg1, f1]);
                    let fx = b.emit_res(op::SELECT, f32_ty, &[z_eq0, tx_cl, tx]);
                    let fy = b.emit_res(op::SELECT, f32_ty, &[z_eq0, ty_cl, ty]);
                    let f_out = b.construct(vec3_ty, &[fx, fy, tz]);
                    b.store(tc_tmp_var, f_out);
                    b.emit(op::BRANCH, &[l_tg_done]);
                }

                // Emboss / Color0 / Color1 texgen (texgen_type != 0)
                b.label(l_nonreg);
                {
                    let is_emb = b.emit_res(op::I_EQUAL, bool_ty, &[tg_type, c1_u]);
                    let is_col0 = b.emit_res(op::I_EQUAL, bool_ty, &[tg_type, c2_u]);
                    let is_col1 = b.emit_res(op::I_EQUAL, bool_ty, &[tg_type, c3_u]);

                    let c0_r = b.extract(f32_ty, final_c0, 0);
                    let c0_g = b.extract(f32_ty, final_c0, 1);
                    let c0_tc = b.construct(vec3_ty, &[c0_r, c0_g, f1]);
                    let c1_r = b.extract(f32_ty, final_c1, 0);
                    let c1_g = b.extract(f32_ty, final_c1, 1);
                    let c1_tc = b.construct(vec3_ty, &[c1_r, c1_g, f1]);
                    let col_sel0 = select_vec(&mut b, 3, is_col0, c0_tc, v3_def_tc);
                    let col_sel = select_vec(&mut b, 3, is_col1, c1_tc, col_sel0);
                    b.store(tc_tmp_var, col_sel);

                    let l_emb = b.id();
                    let l_emb_end = b.id();
                    b.branch_if(is_emb, l_emb, l_emb_end, l_emb_end);
                    b.label(l_emb);
                    {
                        let l_mul = b.emit_res(op::I_MUL, u32_ty, &[emboss_light, c5_u]);
                        let l_base = b.emit_res(op::I_ADD, u32_ty, &[lights_off, l_mul]);
                        let l_pos_w = b.emit_res(op::I_ADD, u32_ty, &[l_base, c3_u]);
                        let lpos4 = load_pool_vec4(&mut b, xf_pool, l_pos_w);
                        let lpos = b.shuffle(vec3_ty, lpos4, lpos4, &[0, 1, 2]);
                        let ldiff = b.emit_res(op::F_SUB, vec3_ty, &[lpos, mv_pos]);
                        let ldir = emit_normalize3(&mut b, ldiff, v3_zero);
                        let d1 = b.emit_res(op::DOT, f32_ty, &[ldir, norm1]);
                        let d2 = b.emit_res(op::DOT, f32_ty, &[ldir, norm2]);
                        let p_base_tc = b.access_chain(ptr_fn_vec3, tc_arr_var, &[emboss_src]);
                        let base_tc = b.load(vec3_ty, p_base_tc);
                        let bs = b.extract(f32_ty, base_tc, 0);
                        let bt = b.extract(f32_ty, base_tc, 1);
                        let bq = b.extract(f32_ty, base_tc, 2);
                        let ns = b.emit_res(op::F_ADD, f32_ty, &[bs, d1]);
                        let nt = b.emit_res(op::F_ADD, f32_ty, &[bt, d2]);
                        let emb_out = b.construct(vec3_ty, &[ns, nt, bq]);
                        b.store(tc_tmp_var, emb_out);
                        b.emit(op::BRANCH, &[l_emb_end]);
                    }
                    b.label(l_emb_end);
                    b.emit(op::BRANCH, &[l_tg_done]);
                }

                b.label(l_tg_done);
                let res_tc = b.load(vec3_ty, tc_tmp_var);
                let p_slot = b.access_chain(ptr_fn_vec3, tc_arr_var, &[ii]);
                b.store(p_slot, res_tc);

                // Apply BP SU_SSIZE / SU_TSIZE scaling and write output varying
                let sc_pair = tscales[i >> 1];
                let lane = ((i & 1) * 2) as u32;
                let s_scale = b.extract(f32_ty, sc_pair, lane);
                let t_scale = b.extract(f32_ty, sc_pair, lane + 1);
                let rs = b.extract(f32_ty, res_tc, 0);
                let rt = b.extract(f32_ty, res_tc, 1);
                let rq = b.extract(f32_ty, res_tc, 2);
                let ss = b.emit_res(op::F_MUL, f32_ty, &[rs, s_scale]);
                let tt = b.emit_res(op::F_MUL, f32_ty, &[rt, t_scale]);
                let out_v = if uv_is_vec3 {
                    b.construct(vec3_ty, &[ss, tt, rq])
                } else {
                    b.construct(vec4_ty, &[ss, tt, rq, f0])
                };
                b.store(out_uvs[i], out_v);
                b.emit(op::BRANCH, &[l_tg_end]);
            }
            b.label(l_tg_end);
        }
    }

    let mut iface = vec![vtx_idx_var, per_vtx_var];
    if let Some(oc0) = out_c0 {
        iface.push(oc0);
    }
    if let Some(oc1) = out_c1 {
        iface.push(oc1);
    }
    iface.extend_from_slice(&out_uvs);
    b.entry_point(enums::EXEC_VERTEX, main_id, "main", &iface);
    b.finish()
}

/// Emits the full 16-stage Flipper TEV Uber-Fragment SPIR-V 1.3 shader.
#[must_use]
pub fn build_uber_fragment_spirv() -> Vec<u32> {
    build_fragment_spirv_inner(None, false)
}

/// Emits a specialized Dolphin-style constant-folded TEV Fragment SPIR-V 1.3
/// shader tailored to `key`, with zero dynamic stage/input/sampler decoding,
/// compact active varyings, and `EarlyFragmentTests` whenever applicable.
#[must_use]
pub fn build_specialized_fragment_spirv(key: &PipelineKey) -> Vec<u32> {
    build_specialized_fragment_spirv_inner(key, false)
}

/// Emits a specialized Dolphin-style constant-folded TEV Fragment SPIR-V 1.3
/// shader with optional dual-source output (`Index 1`) when
/// `key.uses_dual_src() && allow_dual_src`.
#[must_use]
pub fn build_specialized_fragment_spirv_with_caps(
    key: &PipelineKey,
    allow_dual_src: bool,
) -> Vec<u32> {
    build_specialized_fragment_spirv_inner(key, allow_dual_src && key.uses_dual_src())
}

#[inline]
fn spec_apply_swap(b: &mut SpvBuilder, val: u32, swap_mask: u8) -> u32 {
    if swap_mask == crate::cache::TevStageUid::IDENTITY_SWAP {
        return val;
    }
    let vec4_ty = b.ty_vec4();
    let s0 = u32::from(swap_mask & 3);
    let s1 = u32::from((swap_mask >> 2) & 3);
    let s2 = u32::from((swap_mask >> 4) & 3);
    let s3 = u32::from((swap_mask >> 6) & 3);
    b.shuffle(vec4_ty, val, val, &[s0, s1, s2, s3])
}

const FLIPPER_KONST_FRACS: [f32; 8] = [
    1.0,
    223.0 / 255.0,
    191.0 / 255.0,
    159.0 / 255.0,
    128.0 / 255.0,
    96.0 / 255.0,
    64.0 / 255.0,
    32.0 / 255.0,
];

#[inline]
fn spec_konst_rgb(b: &mut SpvBuilder, kc: u8, ubo_var: u32, c4_i: u32) -> u32 {
    let vec3_ty = b.ty_vec3();
    let vec4_ty = b.ty_vec4();
    let ptr_ubo_vec4 = b.ty_ptr(enums::SC_UNIFORM, vec4_ty);
    match kc {
        0..=7 => {
            let v = b.const_f32(FLIPPER_KONST_FRACS[usize::from(kc)]);
            b.const_composite(vec3_ty, &[v, v, v])
        }
        12..=15 => {
            let ci = b.const_i32(i32::from(kc - 12));
            let p = b.access_chain(ptr_ubo_vec4, ubo_var, &[c4_i, ci]);
            let k = b.load(vec4_ty, p);
            b.shuffle(vec3_ty, k, k, &[0, 1, 2])
        }
        16..=31 => {
            let reg_i = i32::from((kc - 16) & 3);
            let ch = u32::from((kc - 16) >> 2);
            let ci = b.const_i32(reg_i);
            let p = b.access_chain(ptr_ubo_vec4, ubo_var, &[c4_i, ci]);
            let k = b.load(vec4_ty, p);
            b.shuffle(vec3_ty, k, k, &[ch, ch, ch])
        }
        _ => {
            let f0 = b.const_f32(0.0);
            b.const_composite(vec3_ty, &[f0, f0, f0])
        }
    }
}

#[inline]
fn spec_konst_alpha(b: &mut SpvBuilder, ka: u8, ubo_var: u32, c4_i: u32) -> u32 {
    let f32_ty = b.ty_f32();
    let vec4_ty = b.ty_vec4();
    let ptr_ubo_vec4 = b.ty_ptr(enums::SC_UNIFORM, vec4_ty);
    match ka {
        0..=7 => b.const_f32(FLIPPER_KONST_FRACS[usize::from(ka)]),
        16..=31 => {
            let reg_i = i32::from((ka - 16) & 3);
            let ch = u32::from((ka - 16) >> 2);
            let ci = b.const_i32(reg_i);
            let p = b.access_chain(ptr_ubo_vec4, ubo_var, &[c4_i, ci]);
            let k = b.load(vec4_ty, p);
            b.extract(f32_ty, k, ch)
        }
        _ => b.const_f32(0.0),
    }
}

#[inline]
fn spec_wrap_indirect(b: &mut SpvBuilder, coord: u32, wrap: u32) -> u32 {
    let f32_ty = b.ty_f32();
    let wrap_f = match wrap {
        0 => return coord,
        1 => 256.0f32,
        2 => 128.0f32,
        3 => 64.0f32,
        4 => 32.0f32,
        5 => 16.0f32,
        _ => return b.const_f32(0.0),
    };
    let wf = b.const_f32(wrap_f);
    let inv_wf = b.const_f32(1.0 / wrap_f);
    let div = b.emit_res(op::F_MUL, f32_ty, &[coord, inv_wf]);
    let fl = b.glsl(f32_ty, enums::GLSL_FLOOR, &[div]);
    let mul = b.emit_res(op::F_MUL, f32_ty, &[fl, wf]);
    b.emit_res(op::F_SUB, f32_ty, &[coord, mul])
}

#[inline]
fn spec_u32_compare(b: &mut SpvBuilder, lhs: u32, rhs: u32, comp: u32) -> u32 {
    let bool_ty = b.ty_bool();
    match comp {
        0 => b.const_bool(false),
        1 => b.emit_res(op::U_LESS_THAN, bool_ty, &[lhs, rhs]),
        2 => b.emit_res(op::I_EQUAL, bool_ty, &[lhs, rhs]),
        3 => b.emit_res(op::U_LESS_THAN_EQUAL, bool_ty, &[lhs, rhs]),
        4 => b.emit_res(op::U_GREATER_THAN, bool_ty, &[lhs, rhs]),
        5 => b.emit_res(op::I_NOT_EQUAL, bool_ty, &[lhs, rhs]),
        6 => b.emit_res(op::U_GREATER_THAN_EQUAL, bool_ty, &[lhs, rhs]),
        _ => b.const_bool(true),
    }
}

#[allow(clippy::too_many_arguments)]
fn spec_color_compare(
    b: &mut SpvBuilder,
    ca_u: [u32; 3],
    cb_u: [u32; 3],
    vc: u32,
    vd: u32,
    c_op: u32,
    c_scale: u32,
) -> u32 {
    let u32_ty = b.ty_u32();
    let f32_ty = b.ty_f32();
    let bool_ty = b.ty_bool();
    let vec3_ty = b.ty_vec3();
    let f0 = b.const_f32(0.0);
    let c8_u = b.const_u32(8);
    let c16_u = b.const_u32(16);
    let cmp_op = if c_op == 1 { op::I_EQUAL } else { op::U_GREATER_THAN };

    if c_scale == 3 {
        // Per-channel RGB8 compare
        let mut out = [0u32; 3];
        for ch in 0..3 {
            let cond = b.emit_res(cmp_op, bool_ty, &[ca_u[ch], cb_u[ch]]);
            let c_ch = b.extract(f32_ty, vc, ch as u32);
            let d_ch = b.extract(f32_ty, vd, ch as u32);
            let add_v = b.emit_res(op::SELECT, f32_ty, &[cond, c_ch, f0]);
            out[ch] = b.emit_res(op::F_ADD, f32_ty, &[d_ch, add_v]);
        }
        return b.construct(vec3_ty, &out);
    }

    let (lhs, rhs) = match c_scale {
        0 => (ca_u[0], cb_u[0]),
        1 => {
            let ag = b.emit_res(op::SHIFT_LEFT_LOGICAL, u32_ty, &[ca_u[1], c8_u]);
            let bg = b.emit_res(op::SHIFT_LEFT_LOGICAL, u32_ty, &[cb_u[1], c8_u]);
            (
                b.emit_res(op::BITWISE_OR, u32_ty, &[ag, ca_u[0]]),
                b.emit_res(op::BITWISE_OR, u32_ty, &[bg, cb_u[0]]),
            )
        }
        _ => {
            let ag = b.emit_res(op::SHIFT_LEFT_LOGICAL, u32_ty, &[ca_u[1], c8_u]);
            let bg = b.emit_res(op::SHIFT_LEFT_LOGICAL, u32_ty, &[cb_u[1], c8_u]);
            let a_gr = b.emit_res(op::BITWISE_OR, u32_ty, &[ag, ca_u[0]]);
            let b_gr = b.emit_res(op::BITWISE_OR, u32_ty, &[bg, cb_u[0]]);
            let ab = b.emit_res(op::SHIFT_LEFT_LOGICAL, u32_ty, &[ca_u[2], c16_u]);
            let bb = b.emit_res(op::SHIFT_LEFT_LOGICAL, u32_ty, &[cb_u[2], c16_u]);
            (
                b.emit_res(op::BITWISE_OR, u32_ty, &[ab, a_gr]),
                b.emit_res(op::BITWISE_OR, u32_ty, &[bb, b_gr]),
            )
        }
    };
    let cond = b.emit_res(cmp_op, bool_ty, &[lhs, rhs]);
    let v3_zero = b.const_composite(vec3_ty, &[f0, f0, f0]);
    let add_v = select_vec(b, 3, cond, vc, v3_zero);
    b.emit_res(op::F_ADD, vec3_ty, &[vd, add_v])
}

#[allow(clippy::too_many_arguments)]
fn spec_alpha_compare(
    b: &mut SpvBuilder,
    ca_u: [u32; 3],
    cb_u: [u32; 3],
    aa_u: u32,
    ab_u: u32,
    ac_v: u32,
    ad: u32,
    a_op: u32,
    a_scale: u32,
) -> u32 {
    let u32_ty = b.ty_u32();
    let f32_ty = b.ty_f32();
    let bool_ty = b.ty_bool();
    let f0 = b.const_f32(0.0);
    let c8_u = b.const_u32(8);
    let c16_u = b.const_u32(16);
    let cmp_op = if a_op == 1 { op::I_EQUAL } else { op::U_GREATER_THAN };

    let (lhs, rhs) = match a_scale {
        0 => (ca_u[0], cb_u[0]),
        1 => {
            let ag = b.emit_res(op::SHIFT_LEFT_LOGICAL, u32_ty, &[ca_u[1], c8_u]);
            let bg = b.emit_res(op::SHIFT_LEFT_LOGICAL, u32_ty, &[cb_u[1], c8_u]);
            (
                b.emit_res(op::BITWISE_OR, u32_ty, &[ag, ca_u[0]]),
                b.emit_res(op::BITWISE_OR, u32_ty, &[bg, cb_u[0]]),
            )
        }
        2 => {
            let ag = b.emit_res(op::SHIFT_LEFT_LOGICAL, u32_ty, &[ca_u[1], c8_u]);
            let bg = b.emit_res(op::SHIFT_LEFT_LOGICAL, u32_ty, &[cb_u[1], c8_u]);
            let a_gr = b.emit_res(op::BITWISE_OR, u32_ty, &[ag, ca_u[0]]);
            let b_gr = b.emit_res(op::BITWISE_OR, u32_ty, &[bg, cb_u[0]]);
            let ab = b.emit_res(op::SHIFT_LEFT_LOGICAL, u32_ty, &[ca_u[2], c16_u]);
            let bb = b.emit_res(op::SHIFT_LEFT_LOGICAL, u32_ty, &[cb_u[2], c16_u]);
            (
                b.emit_res(op::BITWISE_OR, u32_ty, &[ab, a_gr]),
                b.emit_res(op::BITWISE_OR, u32_ty, &[bb, b_gr]),
            )
        }
        _ => (aa_u, ab_u),
    };
    let cond = b.emit_res(cmp_op, bool_ty, &[lhs, rhs]);
    let add_v = b.emit_res(op::SELECT, f32_ty, &[cond, ac_v, f0]);
    b.emit_res(op::F_ADD, f32_ty, &[ad, add_v])
}

/// Pure-SSA Dolphin-style specialized fragment SPIR-V 1.3 emitter keyed by
/// [`PipelineKey`]. Emits straight-line constant-folded TEV arithmetic, direct
/// texture sampling (`tex_units[CONST]`), compile-time swap shuffles, compact
/// active varyings (`0..=2` colors + `0..=8` `vec3` UVs), and `EarlyFragmentTests`.
#[allow(clippy::too_many_lines)]
fn build_specialized_fragment_spirv_inner(pk: &PipelineKey, emit_dual_src: bool) -> Vec<u32> {
    let mut b = SpvBuilder::new();
    let f32_ty = b.ty_f32();
    let u32_ty = b.ty_u32();
    let i32_ty = b.ty_i32();
    let bool_ty = b.ty_bool();
    let vec2_ty = b.ty_vec2();
    let vec3_ty = b.ty_vec3();
    let vec4_ty = b.ty_vec4();
    let uvec4_ty = b.ty_uvec4();

    // Shared TevUniforms UBO layout (1056 bytes) so specialized pipelines and
    // hybrid ubershaders share the exact same descriptor set & dynamic UBO buffer.
    let arr4_vec4 = b.ty_array(vec4_ty, 4);
    b.decorate(arr4_vec4, enums::DEC_ARRAY_STRIDE, &[16]);
    let arr4_uvec4 = b.ty_array(uvec4_ty, 4);
    b.decorate(arr4_uvec4, enums::DEC_ARRAY_STRIDE, &[16]);
    let arr16_uvec4 = b.ty_array(uvec4_ty, 16);
    b.decorate(arr16_uvec4, enums::DEC_ARRAY_STRIDE, &[16]);
    let arr6_vec4 = b.ty_array(vec4_ty, 6);
    b.decorate(arr6_vec4, enums::DEC_ARRAY_STRIDE, &[16]);
    let arr8_vec4 = b.ty_array(vec4_ty, 8);
    b.decorate(arr8_vec4, enums::DEC_ARRAY_STRIDE, &[16]);
    let arr3_vec4 = b.ty_array(vec4_ty, 3);
    b.decorate(arr3_vec4, enums::DEC_ARRAY_STRIDE, &[16]);

    let ubo_ty = b.ty_struct(&[
        uvec4_ty,    // 0: meta (0)
        vec4_ty,     // 1: viewport_fog (16)
        vec4_ty,     // 2: fog_color (32)
        arr4_vec4,   // 3: tev_reg[4] (48)
        arr4_vec4,   // 4: konst[4] (112)
        arr4_uvec4,  // 5: swap_table[4] (176)
        arr16_uvec4, // 6: stages[16] (240)
        arr16_uvec4, // 7: ind_stages[16] (496)
        arr6_vec4,   // 8: ind_mtx[6] (752)
        arr8_vec4,   // 9: tex_inv_size[8] (848)
        uvec4_ty,    // 10: ztex (976)
        uvec4_ty,    // 11: fog_params_b (992)
        arr3_vec4,   // 12: fog_range_k[3] (1008)
        vec4_ty,     // 13: zfreeze_plane (1056)
    ]);
    b.decorate(ubo_ty, enums::DEC_BLOCK, &[]);
    for (idx, &off) in
        [0u32, 16, 32, 48, 112, 176, 240, 496, 752, 848, 976, 992, 1008, 1056].iter().enumerate()
    {
        b.member_decorate(ubo_ty, idx as u32, enums::DEC_OFFSET, &[off]);
    }
    let ubo_var = b.global_var(enums::SC_UNIFORM, ubo_ty);
    b.decorate(ubo_var, enums::DEC_DESCRIPTOR_SET, &[0]);
    b.decorate(ubo_var, enums::DEC_BINDING, &[1]);

    // 8 combined image samplers: uniform sampler2D tex_units[8] at binding 2
    let si_ty = b.ty_sampled_image_2d();
    let si_arr_ty = b.ty_array(si_ty, 8);
    let tex_var = b.global_var(enums::SC_UNIFORM_CONSTANT, si_arr_ty);
    b.decorate(tex_var, enums::DEC_DESCRIPTOR_SET, &[0]);
    b.decorate(tex_var, enums::DEC_BINDING, &[2]);

    // Compact active varyings matching `build_specialized_vertex_spirv(pk)`
    let num_colors = usize::from(pk.num_color_chans).min(2);
    let num_uvs = usize::from(pk.num_tex_gens).min(8);
    let in_c0 = if num_colors >= 1 {
        let v = b.global_var(enums::SC_INPUT, vec4_ty);
        b.decorate(v, enums::DEC_LOCATION, &[0]);
        Some(v)
    } else {
        None
    };
    let in_c1 = if num_colors >= 2 {
        let v = b.global_var(enums::SC_INPUT, vec4_ty);
        b.decorate(v, enums::DEC_LOCATION, &[1]);
        Some(v)
    } else {
        None
    };
    let mut in_uvs = Vec::with_capacity(num_uvs);
    for i in 0..num_uvs {
        let v = b.global_var(enums::SC_INPUT, vec3_ty);
        b.decorate(v, enums::DEC_LOCATION, &[(2 + i) as u32]);
        in_uvs.push(v);
    }

    let need_ztex_eval = pk.ztex_op != 0 && (pk.ztex_depth_write || pk.fog_type != 0);
    let need_frag_coord = pk.fog_type != 0 || need_ztex_eval || pk.zfreeze;
    let frag_coord_var = if need_frag_coord {
        let fc = b.global_var(enums::SC_INPUT, vec4_ty);
        b.decorate(fc, enums::DEC_BUILT_IN, &[enums::BUILTIN_FRAG_COORD]);
        Some(fc)
    } else {
        None
    };

    let out_col = b.global_var(enums::SC_OUTPUT, vec4_ty);
    b.decorate(out_col, enums::DEC_LOCATION, &[0]);
    let out_col1 = if emit_dual_src {
        b.decorate(out_col, enums::DEC_INDEX, &[0]);
        let v = b.global_var(enums::SC_OUTPUT, vec4_ty);
        b.decorate(v, enums::DEC_LOCATION, &[0]);
        b.decorate(v, enums::DEC_INDEX, &[1]);
        Some(v)
    } else {
        None
    };
    let frag_depth_var = if pk.ztex_depth_write || pk.zfreeze {
        let fd = b.global_var(enums::SC_OUTPUT, f32_ty);
        b.decorate(fd, enums::DEC_BUILT_IN, &[enums::BUILTIN_FRAG_DEPTH]);
        Some(fd)
    } else {
        None
    };

    let c0_i = b.const_i32(0);
    let c1_i = b.const_i32(1);
    let c2_i = b.const_i32(2);
    let c3_i = b.const_i32(3);
    let c4_i = b.const_i32(4);
    let c7_i = b.const_i32(7);
    let c8_i = b.const_i32(8);
    let c9_i = b.const_i32(9);
    let c10_i = b.const_i32(10);
    let c11_i = b.const_i32(11);
    let c12_i = b.const_i32(12);
    let c13_i = b.const_i32(13);

    let c0_u = b.const_u32(0);
    let c1_u = b.const_u32(1);
    let c8_u = b.const_u32(8);
    let c16_u = b.const_u32(16);

    let f0 = b.const_f32(0.0);
    let f0_5 = b.const_f32(0.5);
    let f1 = b.const_f32(1.0);
    let f2 = b.const_f32(2.0);
    let f4 = b.const_f32(4.0);
    let fneg4 = b.const_f32(-4.0);
    let f255 = b.const_f32(255.0);
    let finv255 = b.const_f32(1.0 / 255.0);
    let finv256 = b.const_f32(1.0 / 256.0);
    let fneg8 = b.const_f32(-8.0);
    let v3_zero = b.const_composite(vec3_ty, &[f0, f0, f0]);
    let v3_one = b.const_composite(vec3_ty, &[f1, f1, f1]);
    let v3_half = b.const_composite(vec3_ty, &[f0_5, f0_5, f0_5]);
    let v3_neg4 = b.const_composite(vec3_ty, &[fneg4, fneg4, fneg4]);
    let v3_pos4 = b.const_composite(vec3_ty, &[f4, f4, f4]);
    let v4_zero = b.const_composite(vec4_ty, &[f0, f0, f0, f0]);
    let uv4_zero = b.const_composite(uvec4_ty, &[c0_u, c0_u, c0_u, c0_u]);

    let ptr_ubo_uvec4 = b.ty_ptr(enums::SC_UNIFORM, uvec4_ty);
    let ptr_ubo_vec4 = b.ty_ptr(enums::SC_UNIFORM, vec4_ty);
    let ptr_si = b.ty_ptr(enums::SC_UNIFORM_CONSTANT, si_ty);

    let main_id = b.begin_main();

    let ras0 = in_c0.map_or(v4_zero, |v| b.load(vec4_ty, v));
    let ras1 = in_c1.map_or(v4_zero, |v| b.load(vec4_ty, v));
    let mut loaded_uvs = [0u32; 8];
    for (i, &uv_var) in in_uvs.iter().enumerate() {
        loaded_uvs[i] = b.load(vec3_ty, uv_var);
    }

    // Helper: compute projective (ps, pt) in texels for a constant texcoord index.
    let compute_st = |b: &mut SpvBuilder, tc_idx: usize| -> (u32, u32) {
        if tc_idx >= num_uvs {
            return (f0, f0);
        }
        let uv = loaded_uvs[tc_idx];
        let u_s = b.extract(f32_ty, uv, 0);
        let u_t = b.extract(f32_ty, uv, 1);
        let u_q = b.extract(f32_ty, uv, 2);
        let q_nz = b.emit_res(op::F_ORD_NOT_EQUAL, bool_ty, &[u_q, f0]);
        let safe_q = b.emit_res(op::SELECT, f32_ty, &[q_nz, u_q, f1]);
        let ps = b.emit_res(op::F_DIV, f32_ty, &[u_s, safe_q]);
        let pt = b.emit_res(op::F_DIV, f32_ty, &[u_t, safe_q]);
        (ps, pt)
    };

    // Helper: direct single texture sample on compile-time constant unit `tm` (0..=7).
    let sample_direct = |b: &mut SpvBuilder, tm: usize, ps: u32, pt: u32| -> u32 {
        let tm_i = b.const_i32(tm as i32);
        let inv_ptr = b.access_chain(ptr_ubo_vec4, ubo_var, &[c9_i, tm_i]);
        let inv_sz = b.load(vec4_ty, inv_ptr);
        let inv_w = b.extract(f32_ty, inv_sz, 0);
        let inv_h = b.extract(f32_ty, inv_sz, 1);
        let ns = b.emit_res(op::F_MUL, f32_ty, &[ps, inv_w]);
        let nt = b.emit_res(op::F_MUL, f32_ty, &[pt, inv_h]);
        let uv2 = b.construct(vec2_ty, &[ns, nt]);
        let p_si = b.access_chain(ptr_si, tex_var, &[tm_i]);
        let si = b.load(si_ty, p_si);
        b.emit_res(op::IMAGE_SAMPLE_IMPLICIT_LOD, vec4_ty, &[si, uv2])
    };

    // Step 1: Sample only the active indirect stages (`0..num_ind_stages`).
    let num_ind = usize::from(pk.num_ind_stages).min(4);
    let mut ind_texels = [uv4_zero; 4];
    for (ind_i, slot) in ind_texels.iter_mut().enumerate().take(num_ind) {
        let ir = pk.ind_ref[ind_i];
        let i_texmap = usize::from(ir & 7);
        let i_tc = usize::from((ir >> 3) & 7);
        let (ps_raw, pt_raw) = compute_st(&mut b, i_tc);

        let ind_i32 = b.const_i32(ind_i as i32);
        let ist_ptr = b.access_chain(ptr_ubo_uvec4, ubo_var, &[c7_i, ind_i32]);
        let ist = b.load(uvec4_ty, ist_ptr);
        let i_scales = b.extract(u32_ty, ist, 3);
        let ss = bitfield_u32(&mut b, i_scales, 0, 15);
        let ts = bitfield_u32(&mut b, i_scales, 8, 15);
        let s_div_u = b.emit_res(op::SHIFT_LEFT_LOGICAL, u32_ty, &[c1_u, ss]);
        let t_div_u = b.emit_res(op::SHIFT_LEFT_LOGICAL, u32_ty, &[c1_u, ts]);
        let s_div_f = b.emit_res(op::CONVERT_U_TO_F, f32_ty, &[s_div_u]);
        let t_div_f = b.emit_res(op::CONVERT_U_TO_F, f32_ty, &[t_div_u]);
        let ps = b.emit_res(op::F_DIV, f32_ty, &[ps_raw, s_div_f]);
        let pt = b.emit_res(op::F_DIV, f32_ty, &[pt_raw, t_div_f]);

        let smp = sample_direct(&mut b, i_texmap, ps, pt);
        let mut ch_u = [0u32; 4];
        for (ch, cslot) in ch_u.iter_mut().enumerate() {
            let v = b.extract(f32_ty, smp, ch as u32);
            let cl = b.glsl(f32_ty, enums::GLSL_FCLAMP, &[v, f0, f1]);
            let sc = b.emit_res(op::F_MUL, f32_ty, &[cl, f255]);
            let rd = b.emit_res(op::F_ADD, f32_ty, &[sc, f0_5]);
            *cslot = b.emit_res(op::CONVERT_F_TO_U, u32_ty, &[rd]);
        }
        *slot = b.construct(uvec4_ty, &ch_u);
    }

    // Step 2: Pure-SSA unrolled, constant-folded TEV stages (`0..num_tev_stages`).
    let mut regs: [Option<u32>; 4] = [None; 4];
    let mut reg_rgb_unorm = [false; 4];
    let mut reg_a_unorm = [false; 4];
    let mut raw_tex_val = v4_zero;
    let mut cur_s = f0;
    let mut cur_t = f0;
    let mut alpha_bump_u = c0_u;
    let mut final_col = v4_zero;

    let load_reg = |b: &mut SpvBuilder, regs: &mut [Option<u32>; 4], idx: usize| -> u32 {
        if let Some(id) = regs[idx] {
            return id;
        }
        let ci = b.const_i32(idx as i32);
        let p = b.access_chain(ptr_ubo_vec4, ubo_var, &[c3_i, ci]);
        let val = b.load(vec4_ty, p);
        regs[idx] = Some(val);
        val
    };

    let num_tev = usize::from(pk.num_tev_stages).clamp(1, 16);
    for (s, &st) in pk.stages.iter().enumerate().take(num_tev) {
        let cc = st.cc;
        let ac = st.ac;

        // Indirect perturbation (only emitted for stages with non-zero `ind_cmd`)
        let mut stage_st: Option<(u32, u32)> = None;
        if num_ind > 0 {
            if st.ind_cmd != 0 {
                let (raw_s, raw_t) = compute_st(&mut b, usize::from(st.texcoord()));
                let bt = (st.ind_cmd & 3) as usize;
                let fmt = (st.ind_cmd >> 2) & 3;
                let bias_s = (st.ind_cmd >> 4) & 1;
                let bias_t = (st.ind_cmd >> 5) & 1;
                let bias_u = (st.ind_cmd >> 6) & 1;
                let bs = (st.ind_cmd >> 7) & 3;
                let mtx_idx = (st.ind_cmd >> 9) & 3;
                let mtx_id = (st.ind_cmd >> 11) & 3;
                let sw = (st.ind_cmd >> 13) & 7;
                let tw = (st.ind_cmd >> 16) & 7;
                let add_prev = (st.ind_cmd >> 20) & 1;

                let texel = ind_texels[bt];
                let ta = b.extract(u32_ty, texel, 3);
                let tb = b.extract(u32_ty, texel, 2);
                let tg = b.extract(u32_ty, texel, 1);

                // Alpha bump (constant `bs` and `fmt`)
                alpha_bump_u = match bs {
                    1..=3 => {
                        let ab = match bs {
                            1 => ta,
                            2 => tb,
                            _ => tg,
                        };
                        match fmt {
                            0 => {
                                let m = b.const_u32(0xF8);
                                b.emit_res(op::BITWISE_AND, u32_ty, &[ab, m])
                            }
                            1..=3 => {
                                let sh = b.const_u32(6 - fmt);
                                let m = b.const_u32(0xFF);
                                let sft = b.emit_res(op::SHIFT_LEFT_LOGICAL, u32_ty, &[ab, sh]);
                                b.emit_res(op::BITWISE_AND, u32_ty, &[sft, m])
                            }
                            _ => c0_u,
                        }
                    }
                    _ => c0_u,
                };

                let (off_s, off_t) = if mtx_idx != 0 && mtx_id <= 2 {
                    let sh_in = match fmt {
                        1 => 3u32,
                        2 => 4,
                        3 => 5,
                        _ => 0,
                    };
                    let bias_f = if fmt == 0 { -128.0f32 } else { 1.0f32 };
                    let make_ic = |b: &mut SpvBuilder, raw_ch: u32, bias_flag: u32| -> u32 {
                        let shifted = if sh_in == 0 {
                            raw_ch
                        } else {
                            let s_c = b.const_u32(sh_in);
                            b.emit_res(op::SHIFT_RIGHT_LOGICAL, u32_ty, &[raw_ch, s_c])
                        };
                        let cf = b.emit_res(op::CONVERT_U_TO_F, f32_ty, &[shifted]);
                        if bias_flag != 0 {
                            let bv = b.const_f32(bias_f);
                            b.emit_res(op::F_ADD, f32_ty, &[cf, bv])
                        } else {
                            cf
                        }
                    };
                    let ic0 = make_ic(&mut b, ta, bias_s);
                    let ic1 = make_ic(&mut b, tb, bias_t);
                    let ic2 = make_ic(&mut b, tg, bias_u);

                    let m_base = ((mtx_idx - 1) * 2) as i32;
                    let c_ma = b.const_i32(m_base);
                    let c_mb = b.const_i32(m_base + 1);
                    let p_mb = b.access_chain(ptr_ubo_vec4, ubo_var, &[c8_i, c_mb]);
                    let mb_v = b.load(vec4_ty, p_mb);
                    let mscale = b.extract(f32_ty, mb_v, 2);

                    let (us, ut) = match mtx_id {
                        0 => {
                            let p_ma = b.access_chain(ptr_ubo_vec4, ubo_var, &[c8_i, c_ma]);
                            let ma_v = b.load(vec4_ty, p_ma);
                            let ma = b.extract(f32_ty, ma_v, 0);
                            let mb = b.extract(f32_ty, ma_v, 1);
                            let mc = b.extract(f32_ty, ma_v, 2);
                            let md = b.extract(f32_ty, ma_v, 3);
                            let me = b.extract(f32_ty, mb_v, 0);
                            let mf = b.extract(f32_ty, mb_v, 1);
                            let t0s = b.emit_res(op::F_MUL, f32_ty, &[ma, ic0]);
                            let t1s = b.emit_res(op::F_MUL, f32_ty, &[mc, ic1]);
                            let t2s = b.emit_res(op::F_MUL, f32_ty, &[me, ic2]);
                            let s01 = b.emit_res(op::F_ADD, f32_ty, &[t0s, t1s]);
                            let ss = b.emit_res(op::F_ADD, f32_ty, &[s01, t2s]);
                            let t0t = b.emit_res(op::F_MUL, f32_ty, &[mb, ic0]);
                            let t1t = b.emit_res(op::F_MUL, f32_ty, &[md, ic1]);
                            let t2t = b.emit_res(op::F_MUL, f32_ty, &[mf, ic2]);
                            let tt01 = b.emit_res(op::F_ADD, f32_ty, &[t0t, t1t]);
                            let st_v = b.emit_res(op::F_ADD, f32_ty, &[tt01, t2t]);
                            (ss, st_v)
                        }
                        1 => {
                            let ds = b.emit_res(op::F_MUL, f32_ty, &[raw_s, ic0]);
                            let dt = b.emit_res(op::F_MUL, f32_ty, &[raw_t, ic0]);
                            (
                                b.emit_res(op::F_MUL, f32_ty, &[ds, finv256]),
                                b.emit_res(op::F_MUL, f32_ty, &[dt, finv256]),
                            )
                        }
                        _ => {
                            let ds = b.emit_res(op::F_MUL, f32_ty, &[raw_s, ic1]);
                            let dt = b.emit_res(op::F_MUL, f32_ty, &[raw_t, ic1]);
                            (
                                b.emit_res(op::F_MUL, f32_ty, &[ds, finv256]),
                                b.emit_res(op::F_MUL, f32_ty, &[dt, finv256]),
                            )
                        }
                    };
                    (
                        b.emit_res(op::F_MUL, f32_ty, &[us, mscale]),
                        b.emit_res(op::F_MUL, f32_ty, &[ut, mscale]),
                    )
                } else {
                    (f0, f0)
                };

                let ws_base = spec_wrap_indirect(&mut b, raw_s, sw);
                let wt_base = spec_wrap_indirect(&mut b, raw_t, tw);
                let ws = if mtx_idx != 0 && mtx_id <= 2 {
                    b.emit_res(op::F_ADD, f32_ty, &[ws_base, off_s])
                } else {
                    ws_base
                };
                let wt = if mtx_idx != 0 && mtx_id <= 2 {
                    b.emit_res(op::F_ADD, f32_ty, &[wt_base, off_t])
                } else {
                    wt_base
                };
                cur_s =
                    if add_prev != 0 { b.emit_res(op::F_ADD, f32_ty, &[cur_s, ws]) } else { ws };
                cur_t =
                    if add_prev != 0 { b.emit_res(op::F_ADD, f32_ty, &[cur_t, wt]) } else { wt };
                stage_st = Some((cur_s, cur_t));
            } else {
                alpha_bump_u = c0_u;
                if st.tex_en() {
                    let (raw_s, raw_t) = compute_st(&mut b, usize::from(st.texcoord()));
                    cur_s = raw_s;
                    cur_t = raw_t;
                    stage_st = Some((cur_s, cur_t));
                }
            }
        } else if st.ind_cmd != 0 {
            // Even with `num_ind_stages == 0`, Flipper still applies indirect coord wrap & add_prev.
            let (raw_s, raw_t) = compute_st(&mut b, usize::from(st.texcoord()));
            let sw = (st.ind_cmd >> 13) & 7;
            let tw = (st.ind_cmd >> 16) & 7;
            let add_prev = (st.ind_cmd >> 20) & 1;
            let ws = spec_wrap_indirect(&mut b, raw_s, sw);
            let wt = spec_wrap_indirect(&mut b, raw_t, tw);
            cur_s = if add_prev != 0 { b.emit_res(op::F_ADD, f32_ty, &[cur_s, ws]) } else { ws };
            cur_t = if add_prev != 0 { b.emit_res(op::F_ADD, f32_ty, &[cur_t, wt]) } else { wt };
            stage_st = Some((cur_s, cur_t));
        }

        // Direct single texture sample (when `tex_en` is false, Flipper supplies white when
        // texgens > 0 or black when texgens == 0, never stale tex_val from an earlier stage).
        let tex_val = if st.tex_en() && pk.num_tex_gens > 0 {
            let (ps, pt) =
                stage_st.unwrap_or_else(|| compute_st(&mut b, usize::from(st.texcoord())));
            let sampled = sample_direct(&mut b, usize::from(st.texmap()), ps, pt);
            raw_tex_val = sampled;
            spec_apply_swap(&mut b, sampled, st.tex_swap())
        } else if pk.num_tex_gens == 0 {
            v4_zero
        } else {
            b.const_composite(vec4_ty, &[f1, f1, f1, f1])
        };

        // Compile-time rasterized color selection & swap
        let ras_val = match st.chan() {
            0 => spec_apply_swap(&mut b, ras0, st.ras_swap()),
            1 => spec_apply_swap(&mut b, ras1, st.ras_swap()),
            5 if num_ind > 0 => {
                let f = b.emit_res(op::CONVERT_U_TO_F, f32_ty, &[alpha_bump_u]);
                let v = b.emit_res(op::F_MUL, f32_ty, &[f, finv255]);
                b.construct(vec4_ty, &[v, v, v, v])
            }
            6 if num_ind > 0 => {
                let c5_u = b.const_u32(5);
                let sh = b.emit_res(op::SHIFT_RIGHT_LOGICAL, u32_ty, &[alpha_bump_u, c5_u]);
                let norm_u = b.emit_res(op::BITWISE_OR, u32_ty, &[alpha_bump_u, sh]);
                let f = b.emit_res(op::CONVERT_U_TO_F, f32_ty, &[norm_u]);
                let v = b.emit_res(op::F_MUL, f32_ty, &[f, finv255]);
                b.construct(vec4_ty, &[v, v, v, v])
            }
            _ => v4_zero,
        };

        // Compile-time TEV Color inputs & algebraic constant folding
        let cc_d = cc & 15;
        let cc_c = (cc >> 4) & 15;
        let cc_b = (cc >> 8) & 15;
        let cc_a = (cc >> 12) & 15;
        let c_bias = (cc >> 16) & 3;
        let c_op = (cc >> 18) & 1;
        let c_clamp = (cc >> 19) & 1;
        let c_scale = (cc >> 20) & 3;
        let c_dest = ((cc >> 22) & 3) as usize;

        let ac_d = (ac >> 4) & 7;
        let ac_c = (ac >> 7) & 7;
        let ac_b = (ac >> 10) & 7;
        let ac_a = (ac >> 13) & 7;
        let a_bias = (ac >> 16) & 3;
        let a_op = (ac >> 18) & 1;
        let a_clamp = (ac >> 19) & 1;
        let a_scale = (ac >> 20) & 3;
        let a_dest = ((ac >> 22) & 3) as usize;

        let need_k_rgb = cc_a == 14 || cc_b == 14 || cc_c == 14 || cc_d == 14;
        let k_rgb =
            if need_k_rgb { spec_konst_rgb(&mut b, st.kc(), ubo_var, c4_i) } else { v3_zero };
        let need_k_a = ac_a == 6 || ac_b == 6 || ac_c == 6 || ac_d == 6;
        let k_a = if need_k_a { spec_konst_alpha(&mut b, st.ka(), ubo_var, c4_i) } else { f0 };

        let mut resolve_color_in = |b: &mut SpvBuilder, sel: u32| -> (u32, bool) {
            match sel {
                0 | 2 | 4 | 6 => {
                    let ri = (sel >> 1) as usize;
                    let rv = load_reg(b, &mut regs, ri);
                    (b.shuffle(vec3_ty, rv, rv, &[0, 1, 2]), reg_rgb_unorm[ri])
                }
                1 | 3 | 5 | 7 => {
                    let ri = (sel >> 1) as usize;
                    let rv = load_reg(b, &mut regs, ri);
                    (b.shuffle(vec3_ty, rv, rv, &[3, 3, 3]), reg_a_unorm[ri])
                }
                8 => (b.shuffle(vec3_ty, tex_val, tex_val, &[0, 1, 2]), true),
                9 => (b.shuffle(vec3_ty, tex_val, tex_val, &[3, 3, 3]), true),
                10 => (b.shuffle(vec3_ty, ras_val, ras_val, &[0, 1, 2]), true),
                11 => (b.shuffle(vec3_ty, ras_val, ras_val, &[3, 3, 3]), true),
                12 => (v3_one, true),
                13 => (v3_half, true),
                14 => (k_rgb, true),
                _ => (v3_zero, true),
            }
        };

        let need_ca_cb_u = c_bias == 3 || (a_bias == 3 && a_scale < 3);
        let (ca_u, cb_u, res_rgb) = if c_bias == 3 {
            let (va_raw, _) = resolve_color_in(&mut b, cc_a);
            let (vb_raw, _) = resolve_color_in(&mut b, cc_b);
            let (vc_raw, vc_u) = resolve_color_in(&mut b, cc_c);
            let (vd, _) = resolve_color_in(&mut b, cc_d);
            let (ca_u, _) = mask_u8_vec3(&mut b, va_raw, f255, f0_5, finv255);
            let (cb_u, _) = mask_u8_vec3(&mut b, vb_raw, f255, f0_5, finv255);
            let vc =
                if vc_u { vc_raw } else { mask_u8_vec3(&mut b, vc_raw, f255, f0_5, finv255).1 };
            let cmp = spec_color_compare(&mut b, ca_u, cb_u, vc, vd, c_op, c_scale);
            let clamped = if c_clamp != 0 {
                b.glsl(vec3_ty, enums::GLSL_FCLAMP, &[cmp, v3_zero, v3_one])
            } else {
                b.glsl(vec3_ty, enums::GLSL_FCLAMP, &[cmp, v3_neg4, v3_pos4])
            };
            (ca_u, cb_u, clamped)
        } else {
            let (ca_u, cb_u) = if need_ca_cb_u {
                let (va_raw, _) = resolve_color_in(&mut b, cc_a);
                let (vb_raw, _) = resolve_color_in(&mut b, cc_b);
                (
                    mask_u8_vec3(&mut b, va_raw, f255, f0_5, finv255).0,
                    mask_u8_vec3(&mut b, vb_raw, f255, f0_5, finv255).0,
                )
            } else {
                ([c0_u; 3], [c0_u; 3])
            };

            let mut get_masked_c = |b: &mut SpvBuilder, sel: u32| -> u32 {
                let (raw, is_unorm) = resolve_color_in(b, sel);
                if is_unorm { raw } else { mask_u8_vec3(b, raw, f255, f0_5, finv255).1 }
            };

            let mix_is_zero = (cc_a == 15 && cc_b == 15) || (cc_c == 15 && cc_a == 15);
            let mix_ab = if mix_is_zero {
                v3_zero
            } else if cc_c == 15 {
                get_masked_c(&mut b, cc_a)
            } else if cc_c == 12 {
                get_masked_c(&mut b, cc_b)
            } else if cc_a == 15 {
                let vb = get_masked_c(&mut b, cc_b);
                let vc = get_masked_c(&mut b, cc_c);
                b.emit_res(op::F_MUL, vec3_ty, &[vb, vc])
            } else if cc_b == 15 {
                let va = get_masked_c(&mut b, cc_a);
                let vc = get_masked_c(&mut b, cc_c);
                let inv_c = b.emit_res(op::F_SUB, vec3_ty, &[v3_one, vc]);
                b.emit_res(op::F_MUL, vec3_ty, &[va, inv_c])
            } else {
                let va = get_masked_c(&mut b, cc_a);
                let vb = get_masked_c(&mut b, cc_b);
                let vc = get_masked_c(&mut b, cc_c);
                b.glsl(vec3_ty, enums::GLSL_FMIX, &[va, vb, vc])
            };

            let mut reg_rgb = if cc_d == 15 {
                if c_op == 0 || mix_is_zero {
                    mix_ab
                } else {
                    b.emit_res(op::F_NEGATE, vec3_ty, &[mix_ab])
                }
            } else {
                let (vd, _) = resolve_color_in(&mut b, cc_d);
                if mix_is_zero {
                    vd
                } else if c_op == 0 {
                    b.emit_res(op::F_ADD, vec3_ty, &[vd, mix_ab])
                } else {
                    b.emit_res(op::F_SUB, vec3_ty, &[vd, mix_ab])
                }
            };

            if c_bias == 1 {
                reg_rgb = b.emit_res(op::F_ADD, vec3_ty, &[reg_rgb, v3_half]);
            } else if c_bias == 2 {
                reg_rgb = b.emit_res(op::F_SUB, vec3_ty, &[reg_rgb, v3_half]);
            }
            reg_rgb = match c_scale {
                1 => b.emit_res(op::VECTOR_TIMES_SCALAR, vec3_ty, &[reg_rgb, f2]),
                2 => b.emit_res(op::VECTOR_TIMES_SCALAR, vec3_ty, &[reg_rgb, f4]),
                3 => b.emit_res(op::VECTOR_TIMES_SCALAR, vec3_ty, &[reg_rgb, f0_5]),
                _ => reg_rgb,
            };
            let clamped = if c_clamp != 0 {
                b.glsl(vec3_ty, enums::GLSL_FCLAMP, &[reg_rgb, v3_zero, v3_one])
            } else {
                b.glsl(vec3_ty, enums::GLSL_FCLAMP, &[reg_rgb, v3_neg4, v3_pos4])
            };
            (ca_u, cb_u, clamped)
        };

        // Compile-time TEV Alpha inputs & algebraic constant folding
        let mut resolve_alpha_in = |b: &mut SpvBuilder, sel: u32| -> (u32, bool) {
            match sel {
                0..=3 => {
                    let ri = sel as usize;
                    let rv = load_reg(b, &mut regs, ri);
                    (b.extract(f32_ty, rv, 3), reg_a_unorm[ri])
                }
                4 => (b.extract(f32_ty, tex_val, 3), true),
                5 => (b.extract(f32_ty, ras_val, 3), true),
                6 => (k_a, true),
                _ => (f0, true),
            }
        };

        let res_a = if a_bias == 3 {
            let (aa_u, ab_u) = if a_scale == 3 {
                let (aa_raw, _) = resolve_alpha_in(&mut b, ac_a);
                let (ab_raw, _) = resolve_alpha_in(&mut b, ac_b);
                (
                    mask_u8_scalar(&mut b, aa_raw, f255, f0_5, finv255).0,
                    mask_u8_scalar(&mut b, ab_raw, f255, f0_5, finv255).0,
                )
            } else {
                (c0_u, c0_u)
            };
            let (ac_raw, ac_u) = resolve_alpha_in(&mut b, ac_c);
            let (ad, _) = resolve_alpha_in(&mut b, ac_d);
            let ac_v =
                if ac_u { ac_raw } else { mask_u8_scalar(&mut b, ac_raw, f255, f0_5, finv255).1 };
            let cmp = spec_alpha_compare(&mut b, ca_u, cb_u, aa_u, ab_u, ac_v, ad, a_op, a_scale);
            if a_clamp != 0 {
                b.glsl(f32_ty, enums::GLSL_FCLAMP, &[cmp, f0, f1])
            } else {
                b.glsl(f32_ty, enums::GLSL_FCLAMP, &[cmp, fneg4, f4])
            }
        } else {
            let mut get_masked_a = |b: &mut SpvBuilder, sel: u32| -> u32 {
                let (raw, is_unorm) = resolve_alpha_in(b, sel);
                if is_unorm { raw } else { mask_u8_scalar(b, raw, f255, f0_5, finv255).1 }
            };

            let mix_is_zero = (ac_a == 7 && ac_b == 7) || (ac_c == 7 && ac_a == 7);
            let mix_a = if mix_is_zero {
                f0
            } else if ac_c == 7 {
                get_masked_a(&mut b, ac_a)
            } else if ac_a == 7 {
                let ab = get_masked_a(&mut b, ac_b);
                let ac_v = get_masked_a(&mut b, ac_c);
                b.emit_res(op::F_MUL, f32_ty, &[ab, ac_v])
            } else if ac_b == 7 {
                let aa = get_masked_a(&mut b, ac_a);
                let ac_v = get_masked_a(&mut b, ac_c);
                let inv_c = b.emit_res(op::F_SUB, f32_ty, &[f1, ac_v]);
                b.emit_res(op::F_MUL, f32_ty, &[aa, inv_c])
            } else {
                let aa = get_masked_a(&mut b, ac_a);
                let ab = get_masked_a(&mut b, ac_b);
                let ac_v = get_masked_a(&mut b, ac_c);
                b.glsl(f32_ty, enums::GLSL_FMIX, &[aa, ab, ac_v])
            };

            let mut reg_a = if ac_d == 7 {
                if a_op == 0 || mix_is_zero {
                    mix_a
                } else {
                    b.emit_res(op::F_NEGATE, f32_ty, &[mix_a])
                }
            } else {
                let (ad, _) = resolve_alpha_in(&mut b, ac_d);
                if mix_is_zero {
                    ad
                } else if a_op == 0 {
                    b.emit_res(op::F_ADD, f32_ty, &[ad, mix_a])
                } else {
                    b.emit_res(op::F_SUB, f32_ty, &[ad, mix_a])
                }
            };

            if a_bias == 1 {
                reg_a = b.emit_res(op::F_ADD, f32_ty, &[reg_a, f0_5]);
            } else if a_bias == 2 {
                reg_a = b.emit_res(op::F_SUB, f32_ty, &[reg_a, f0_5]);
            }
            reg_a = match a_scale {
                1 => b.emit_res(op::F_MUL, f32_ty, &[reg_a, f2]),
                2 => b.emit_res(op::F_MUL, f32_ty, &[reg_a, f4]),
                3 => b.emit_res(op::F_MUL, f32_ty, &[reg_a, f0_5]),
                _ => reg_a,
            };
            if a_clamp != 0 {
                b.glsl(f32_ty, enums::GLSL_FCLAMP, &[reg_a, f0, f1])
            } else {
                b.glsl(f32_ty, enums::GLSL_FCLAMP, &[reg_a, fneg4, f4])
            }
        };

        let rx = b.extract(f32_ty, res_rgb, 0);
        let ry = b.extract(f32_ty, res_rgb, 1);
        let rz = b.extract(f32_ty, res_rgb, 2);
        let stage_out = b.construct(vec4_ty, &[rx, ry, rz, res_a]);
        final_col = stage_out;

        // Direct SSA register update (only needed if another stage follows)
        if s + 1 < num_tev {
            if c_dest == a_dest {
                regs[c_dest] = Some(stage_out);
                reg_rgb_unorm[c_dest] = c_clamp != 0;
                reg_a_unorm[a_dest] = a_clamp != 0;
            } else {
                let old_c = load_reg(&mut b, &mut regs, c_dest);
                let old_ca = b.extract(f32_ty, old_c, 3);
                regs[c_dest] = Some(b.construct(vec4_ty, &[rx, ry, rz, old_ca]));
                reg_rgb_unorm[c_dest] = c_clamp != 0;

                let old_a = load_reg(&mut b, &mut regs, a_dest);
                let oar = b.extract(f32_ty, old_a, 0);
                let oag = b.extract(f32_ty, old_a, 1);
                let oab = b.extract(f32_ty, old_a, 2);
                regs[a_dest] = Some(b.construct(vec4_ty, &[oar, oag, oab, res_a]));
                reg_a_unorm[a_dest] = a_clamp != 0;
            }
        }
    }

    // Step 3: Constant-folded Alpha Test (`0 = Pass`, `1 = Always Fail`, `2 = Exact comp0/comp1/logic`)
    match pk.alpha_test_mode {
        0 => {}
        1 => {
            let cond_t = b.const_bool(true);
            let kill_lbl = b.id();
            let keep_lbl = b.id();
            b.branch_if(cond_t, kill_lbl, keep_lbl, keep_lbl);
            b.label(kill_lbl);
            b.emit(op::KILL, &[]);
            b.label(keep_lbl);
        }
        _ => {
            let comp0 = u32::from(pk.alpha_test_ops & 7);
            let comp1 = u32::from((pk.alpha_test_ops >> 3) & 7);
            let logic = u32::from((pk.alpha_test_ops >> 6) & 3);
            let a_f = b.extract(f32_ty, final_col, 3);
            let (a_u, _) = mask_u8_scalar(&mut b, a_f, f255, f0_5, finv255);
            let meta_ptr = b.access_chain(ptr_ubo_uvec4, ubo_var, &[c0_i]);
            let meta = b.load(uvec4_ty, meta_ptr);
            let alpha_cmp = b.extract(u32_ty, meta, 2);

            let p0 = if comp0 == 0 || comp0 == 7 {
                b.const_bool(comp0 == 7)
            } else {
                let ref0 = bitfield_u32(&mut b, alpha_cmp, 0, 255);
                spec_u32_compare(&mut b, a_u, ref0, comp0)
            };
            let p1 = if comp1 == 0 || comp1 == 7 {
                b.const_bool(comp1 == 7)
            } else {
                let ref1 = bitfield_u32(&mut b, alpha_cmp, 8, 255);
                spec_u32_compare(&mut b, a_u, ref1, comp1)
            };
            let pass = match logic {
                0 => {
                    if comp0 == 7 {
                        p1
                    } else if comp1 == 7 {
                        p0
                    } else {
                        b.emit_res(op::LOGICAL_AND, bool_ty, &[p0, p1])
                    }
                }
                1 => {
                    if comp0 == 0 {
                        p1
                    } else if comp1 == 0 {
                        p0
                    } else {
                        b.emit_res(op::LOGICAL_OR, bool_ty, &[p0, p1])
                    }
                }
                2 => {
                    let np0 = b.emit_res(op::LOGICAL_NOT, bool_ty, &[p0]);
                    let np1 = b.emit_res(op::LOGICAL_NOT, bool_ty, &[p1]);
                    let a = b.emit_res(op::LOGICAL_AND, bool_ty, &[p0, np1]);
                    let b_v = b.emit_res(op::LOGICAL_AND, bool_ty, &[np0, p1]);
                    b.emit_res(op::LOGICAL_OR, bool_ty, &[a, b_v])
                }
                _ => {
                    let np0 = b.emit_res(op::LOGICAL_NOT, bool_ty, &[p0]);
                    let np1 = b.emit_res(op::LOGICAL_NOT, bool_ty, &[p1]);
                    let a = b.emit_res(op::LOGICAL_AND, bool_ty, &[p0, np1]);
                    let b_v = b.emit_res(op::LOGICAL_AND, bool_ty, &[np0, p1]);
                    let ne = b.emit_res(op::LOGICAL_OR, bool_ty, &[a, b_v]);
                    b.emit_res(op::LOGICAL_NOT, bool_ty, &[ne])
                }
            };
            let kill_lbl = b.id();
            let keep_lbl = b.id();
            b.branch_if(pass, keep_lbl, kill_lbl, keep_lbl);
            b.label(kill_lbl);
            b.emit(op::KILL, &[]);
            b.label(keep_lbl);
        }
    }

    // Step 4: Compile-time Z-Freeze & Z-Texture
    let f_zmax = b.const_f32(16_777_215.0);
    let f_inv_zmax = b.const_f32(1.0 / 16_777_215.0);
    let (fc_x, fc_y, mut final_z_f) = if let Some(fc_var) = frag_coord_var {
        let fc_val = b.load(vec4_ty, fc_var);
        (b.extract(f32_ty, fc_val, 0), b.extract(f32_ty, fc_val, 1), b.extract(f32_ty, fc_val, 2))
    } else {
        (f0, f0, f0)
    };
    if pk.zfreeze {
        let zf_ptr = b.access_chain(ptr_ubo_vec4, ubo_var, &[c13_i]);
        let zf = b.load(vec4_ty, zf_ptr);
        let dz_dx = b.extract(f32_ty, zf, 0);
        let dz_dy = b.extract(f32_ty, zf, 1);
        let z_orig = b.extract(f32_ty, zf, 2);
        let inv_sc = b.extract(f32_ty, zf, 3);
        let x_efb = b.emit_res(op::F_MUL, f32_ty, &[fc_x, inv_sc]);
        let y_efb = b.emit_res(op::F_MUL, f32_ty, &[fc_y, inv_sc]);
        let tx = b.emit_res(op::F_MUL, f32_ty, &[x_efb, dz_dx]);
        let ty = b.emit_res(op::F_MUL, f32_ty, &[y_efb, dz_dy]);
        let sum0 = b.emit_res(op::F_ADD, f32_ty, &[z_orig, tx]);
        let sum1 = b.emit_res(op::F_ADD, f32_ty, &[sum0, ty]);
        final_z_f = b.glsl(f32_ty, enums::GLSL_FCLAMP, &[sum1, f0, f1]);
        if !need_ztex_eval && let Some(fd_var) = frag_depth_var {
            b.store(fd_var, final_z_f);
        }
    }
    if need_ztex_eval {
        let ztex_ptr = b.access_chain(ptr_ubo_uvec4, ubo_var, &[c10_i]);
        let ztex_v = b.load(uvec4_ty, ztex_ptr);
        let ztex_bias = b.extract(u32_ty, ztex_v, 0);
        let u_mask24 = b.const_u32(0x00FF_FFFF);

        let to_u8 = |b: &mut SpvBuilder, comp: u32| -> u32 {
            let v = b.extract(f32_ty, raw_tex_val, comp);
            let cl = b.glsl(f32_ty, enums::GLSL_FCLAMP, &[v, f0, f1]);
            let sc = b.emit_res(op::F_MUL, f32_ty, &[cl, f255]);
            let rd = b.emit_res(op::F_ADD, f32_ty, &[sc, f0_5]);
            b.emit_res(op::CONVERT_F_TO_U, u32_ty, &[rd])
        };
        let z_tex_val = match pk.ztex_fmt {
            0 => to_u8(&mut b, 3),
            1 => {
                let ta = to_u8(&mut b, 3);
                let tr = to_u8(&mut b, 0);
                let a_sh8 = b.emit_res(op::SHIFT_LEFT_LOGICAL, u32_ty, &[ta, c8_u]);
                b.emit_res(op::BITWISE_OR, u32_ty, &[a_sh8, tr])
            }
            _ => {
                let tr = to_u8(&mut b, 0);
                let tg = to_u8(&mut b, 1);
                let tb = to_u8(&mut b, 2);
                let r_sh16 = b.emit_res(op::SHIFT_LEFT_LOGICAL, u32_ty, &[tr, c16_u]);
                let g_sh8 = b.emit_res(op::SHIFT_LEFT_LOGICAL, u32_ty, &[tg, c8_u]);
                let rg24 = b.emit_res(op::BITWISE_OR, u32_ty, &[r_sh16, g_sh8]);
                b.emit_res(op::BITWISE_OR, u32_ty, &[rg24, tb])
            }
        };
        let z_rep = b.emit_res(op::I_ADD, u32_ty, &[ztex_bias, z_tex_val]);
        let z_comb = if pk.ztex_op == 1 {
            let fc_z_cl = b.glsl(f32_ty, enums::GLSL_FCLAMP, &[final_z_f, f0, f1]);
            let fc_z_sc = b.emit_res(op::F_MUL, f32_ty, &[fc_z_cl, f_zmax]);
            let fc_z_rd = b.emit_res(op::F_ADD, f32_ty, &[fc_z_sc, f0_5]);
            let base_z24 = b.emit_res(op::CONVERT_F_TO_U, u32_ty, &[fc_z_rd]);
            b.emit_res(op::I_ADD, u32_ty, &[z_rep, base_z24])
        } else {
            z_rep
        };
        let z_masked = b.emit_res(op::BITWISE_AND, u32_ty, &[z_comb, u_mask24]);
        let z_mod_raw = b.emit_res(op::CONVERT_U_TO_F, f32_ty, &[z_masked]);
        final_z_f = b.emit_res(op::F_MUL, f32_ty, &[z_mod_raw, f_inv_zmax]);
        if let Some(fd_var) = frag_depth_var {
            b.store(fd_var, final_z_f);
        }
    }

    // Step 5: Compile-time Fog (emits ONLY perspective OR ortho, range iff enabled, and 1 curve)
    if pk.fog_type != 0 {
        let z_cl = b.glsl(f32_ty, enums::GLSL_FCLAMP, &[final_z_f, f0, f1]);
        let vf_ptr = b.access_chain(ptr_ubo_vec4, ubo_var, &[c1_i]);
        let vf = b.load(vec4_ty, vf_ptr);
        let fog_a = b.extract(f32_ty, vf, 1);
        let fog_c = b.extract(f32_ty, vf, 2);

        let fpb_ptr = b.access_chain(ptr_ubo_uvec4, ubo_var, &[c11_i]);
        let fpb = b.load(uvec4_ty, fpb_ptr);

        let mut ze = if pk.fog_ortho {
            b.emit_res(op::F_MUL, f32_ty, &[fog_a, z_cl])
        } else {
            let z_scaled = b.emit_res(op::F_MUL, f32_ty, &[z_cl, f_zmax]);
            let z_round = b.emit_res(op::F_ADD, f32_ty, &[z_scaled, f0_5]);
            let z24_u = b.emit_res(op::CONVERT_F_TO_U, u32_ty, &[z_round]);
            let b_mag = b.extract(u32_ty, fpb, 0);
            let b_shift = b.extract(u32_ty, fpb, 1);
            let z_sh = b.emit_res(op::SHIFT_RIGHT_LOGICAL, u32_ty, &[z24_u, b_shift]);
            let b_mag_i = b.emit_res(op::BITCAST, i32_ty, &[b_mag]);
            let z_sh_i = b.emit_res(op::BITCAST, i32_ty, &[z_sh]);
            let denom_i = b.emit_res(op::I_SUB, i32_ty, &[b_mag_i, z_sh_i]);
            let denom_z = b.emit_res(op::I_EQUAL, bool_ty, &[denom_i, c0_i]);
            let denom_f_raw = b.emit_res(op::CONVERT_S_TO_F, f32_ty, &[denom_i]);
            let safe_denom = b.emit_res(op::SELECT, f32_ty, &[denom_z, f1, denom_f_raw]);
            let a_zmax = b.emit_res(op::F_MUL, f32_ty, &[fog_a, f_zmax]);
            let persp_div = b.emit_res(op::F_DIV, f32_ty, &[a_zmax, safe_denom]);
            let a_ge0 = b.emit_res(op::F_ORD_GREATER_THAN_EQUAL, bool_ty, &[fog_a, f0]);
            let persp_zero = b.emit_res(op::SELECT, f32_ty, &[a_ge0, f1, f0]);
            b.emit_res(op::SELECT, f32_ty, &[denom_z, persp_zero, persp_div])
        };

        if pk.fog_range_enabled {
            let range_word = b.extract(u32_ty, fpb, 2);
            let p_rk0 = b.access_chain(ptr_ubo_vec4, ubo_var, &[c12_i, c0_i]);
            let rk0 = b.load(vec4_ty, p_rk0);
            let p_rk1 = b.access_chain(ptr_ubo_vec4, ubo_var, &[c12_i, c1_i]);
            let rk1 = b.load(vec4_ty, p_rk1);
            let p_rk2 = b.access_chain(ptr_ubo_vec4, ubo_var, &[c12_i, c2_i]);
            let rk2 = b.load(vec4_ty, p_rk2);
            let inv_vp_wd = b.extract(f32_ty, rk2, 2);
            let inv_scale = b.extract(f32_ty, rk2, 3);

            let center_biased = bitfield_u32(&mut b, range_word, 1, 0xFFFF);
            let center_u_f = b.emit_res(op::CONVERT_U_TO_F, f32_ty, &[center_biased]);
            let f512 = b.const_f32(512.0);
            let center_f = b.emit_res(op::F_SUB, f32_ty, &[center_u_f, f512]);
            let x_1x = b.emit_res(op::F_MUL, f32_ty, &[fc_x, inv_scale]);
            let dx = b.emit_res(op::F_SUB, f32_ty, &[x_1x, center_f]);
            let offset = b.emit_res(op::F_MUL, f32_ty, &[dx, inv_vp_wd]);
            let abs_off = b.glsl(f32_ty, enums::GLSL_FABS, &[offset]);
            let f9 = b.const_f32(9.0);
            let abs_off_9 = b.emit_res(op::F_MUL, f32_ty, &[abs_off, f9]);
            let fi_raw = b.emit_res(op::F_SUB, f32_ty, &[f9, abs_off_9]);
            let fi = b.glsl(f32_ty, enums::GLSL_FCLAMP, &[fi_raw, f0, f9]);
            let lo_u_raw = b.emit_res(op::CONVERT_F_TO_U, u32_ty, &[fi]);
            let lo_u = b.glsl(u32_ty, enums::GLSL_UCLAMP, &[lo_u_raw, c0_u, c8_u]);
            let hi_u = b.emit_res(op::I_ADD, u32_ty, &[lo_u, c1_u]);

            let ks = [
                b.extract(f32_ty, rk0, 0),
                b.extract(f32_ty, rk0, 1),
                b.extract(f32_ty, rk0, 2),
                b.extract(f32_ty, rk0, 3),
                b.extract(f32_ty, rk1, 0),
                b.extract(f32_ty, rk1, 1),
                b.extract(f32_ty, rk1, 2),
                b.extract(f32_ty, rk1, 3),
                b.extract(f32_ty, rk2, 0),
                b.extract(f32_ty, rk2, 1),
            ];
            let pick_k = |b: &mut SpvBuilder, idx_u: u32| -> u32 {
                let mut cur = ks[9];
                for (i, &kv) in ks.iter().enumerate().take(9) {
                    let ci = b.const_u32(i as u32);
                    let eq = b.emit_res(op::I_EQUAL, bool_ty, &[idx_u, ci]);
                    cur = b.emit_res(op::SELECT, f32_ty, &[eq, kv, cur]);
                }
                cur
            };
            let k_lo = pick_k(&mut b, lo_u);
            let k_hi = pick_k(&mut b, hi_u);
            let hi_f = b.emit_res(op::CONVERT_U_TO_F, f32_ty, &[hi_u]);
            let frac = b.emit_res(op::F_SUB, f32_ty, &[hi_f, fi]);
            let one_m_frac = b.emit_res(op::F_SUB, f32_ty, &[f1, frac]);
            let k_lo_f = b.emit_res(op::F_MUL, f32_ty, &[k_lo, frac]);
            let k_hi_f = b.emit_res(op::F_MUL, f32_ty, &[k_hi, one_m_frac]);
            let k = b.emit_res(op::F_ADD, f32_ty, &[k_lo_f, k_hi_f]);
            let k_nz = b.emit_res(op::F_ORD_NOT_EQUAL, bool_ty, &[k, f0]);
            let safe_k = b.emit_res(op::SELECT, f32_ty, &[k_nz, k, f1]);
            let o2 = b.emit_res(op::F_MUL, f32_ty, &[offset, offset]);
            let k2 = b.emit_res(op::F_MUL, f32_ty, &[safe_k, safe_k]);
            let o2_k2 = b.emit_res(op::F_ADD, f32_ty, &[o2, k2]);
            let rad = b.glsl(f32_ty, enums::GLSL_SQRT, &[o2_k2]);
            let ratio = b.emit_res(op::F_DIV, f32_ty, &[rad, safe_k]);
            let adj = b.emit_res(op::F_MUL, f32_ty, &[ze, ratio]);
            ze = b.emit_res(op::SELECT, f32_ty, &[k_nz, adj, ze]);
        }

        let ze_sub = b.emit_res(op::F_SUB, f32_ty, &[ze, fog_c]);
        let fog_lin = b.glsl(f32_ty, enums::GLSL_FCLAMP, &[ze_sub, f0, f1]);
        let fog_f = match pk.fog_type {
            4 => {
                let arg = b.emit_res(op::F_MUL, f32_ty, &[fneg8, fog_lin]);
                let p = b.glsl(f32_ty, enums::GLSL_EXP2, &[arg]);
                b.emit_res(op::F_SUB, f32_ty, &[f1, p])
            }
            5 => {
                let l2 = b.emit_res(op::F_MUL, f32_ty, &[fog_lin, fog_lin]);
                let arg = b.emit_res(op::F_MUL, f32_ty, &[fneg8, l2]);
                let p = b.glsl(f32_ty, enums::GLSL_EXP2, &[arg]);
                b.emit_res(op::F_SUB, f32_ty, &[f1, p])
            }
            6 => {
                let inv = b.emit_res(op::F_SUB, f32_ty, &[f1, fog_lin]);
                let arg = b.emit_res(op::F_MUL, f32_ty, &[fneg8, inv]);
                b.glsl(f32_ty, enums::GLSL_EXP2, &[arg])
            }
            7 => {
                let inv = b.emit_res(op::F_SUB, f32_ty, &[f1, fog_lin]);
                let i2 = b.emit_res(op::F_MUL, f32_ty, &[inv, inv]);
                let arg = b.emit_res(op::F_MUL, f32_ty, &[fneg8, i2]);
                b.glsl(f32_ty, enums::GLSL_EXP2, &[arg])
            }
            _ => fog_lin,
        };

        let fcol_ptr = b.access_chain(ptr_ubo_vec4, ubo_var, &[c2_i]);
        let fcol = b.load(vec4_ty, fcol_ptr);
        let cur_rgb = b.shuffle(vec3_ty, final_col, final_col, &[0, 1, 2]);
        let fcol_rgb = b.shuffle(vec3_ty, fcol, fcol, &[0, 1, 2]);
        let fog_v3 = b.construct(vec3_ty, &[fog_f, fog_f, fog_f]);
        let mixed = b.glsl(vec3_ty, enums::GLSL_FMIX, &[cur_rgb, fcol_rgb, fog_v3]);
        let mr = b.extract(f32_ty, mixed, 0);
        let mg = b.extract(f32_ty, mixed, 1);
        let mb = b.extract(f32_ty, mixed, 2);
        let ca = b.extract(f32_ty, final_col, 3);
        final_col = b.construct(vec4_ty, &[mr, mg, mb, ca]);
    }

    // Step 6: Constant Destination Alpha (`BPMEM_DSTALPHA`)
    if let Some(oc1) = out_col1 {
        let p_fc = b.access_chain(ptr_ubo_vec4, ubo_var, &[c2_i]);
        let fcol = b.load(vec4_ty, p_fc);
        let dst_a = b.extract(f32_ty, fcol, 3);
        let fr = b.extract(f32_ty, final_col, 0);
        let fg = b.extract(f32_ty, final_col, 1);
        let fb = b.extract(f32_ty, final_col, 2);
        let col0_dst = b.construct(vec4_ty, &[fr, fg, fb, dst_a]);
        b.store(out_col, col0_dst);
        b.store(oc1, final_col);
    } else if pk.dst_alpha_enable {
        let p_fc = b.access_chain(ptr_ubo_vec4, ubo_var, &[c2_i]);
        let fcol = b.load(vec4_ty, p_fc);
        let dst_a = b.extract(f32_ty, fcol, 3);
        let fr = b.extract(f32_ty, final_col, 0);
        let fg = b.extract(f32_ty, final_col, 1);
        let fb = b.extract(f32_ty, final_col, 2);
        let col_out = b.construct(vec4_ty, &[fr, fg, fb, dst_a]);
        b.store(out_col, col_out);
    } else {
        b.store(out_col, final_col);
    }

    let mut iface = Vec::with_capacity(4 + num_colors + num_uvs);
    if let Some(ic0) = in_c0 {
        iface.push(ic0);
    }
    if let Some(ic1) = in_c1 {
        iface.push(ic1);
    }
    if let Some(fc_var) = frag_coord_var {
        iface.push(fc_var);
    }
    iface.push(out_col);
    if let Some(oc1) = out_col1 {
        iface.push(oc1);
    }
    if let Some(fd_var) = frag_depth_var {
        iface.push(fd_var);
    }
    iface.extend_from_slice(&in_uvs);

    b.entry_point(enums::EXEC_FRAGMENT, main_id, "main", &iface);
    b.exec_mode(main_id, enums::MODE_ORIGIN_UPPER_LEFT, &[]);
    if pk.uses_early_fragment_tests() {
        b.exec_mode(main_id, enums::MODE_EARLY_FRAGMENT_TESTS, &[]);
    }
    if frag_depth_var.is_some() {
        b.exec_mode(main_id, enums::MODE_DEPTH_REPLACING, &[]);
    }
    b.finish()
}

#[allow(clippy::too_many_lines)]
fn build_fragment_spirv_inner(spec: Option<&PipelineKey>, emit_dual_src: bool) -> Vec<u32> {
    let mut b = SpvBuilder::new();
    let f32_ty = b.ty_f32();
    let u32_ty = b.ty_u32();
    let i32_ty = b.ty_i32();
    let bool_ty = b.ty_bool();
    let vec2_ty = b.ty_vec2();
    let vec3_ty = b.ty_vec3();
    let vec4_ty = b.ty_vec4();
    let uvec4_ty = b.ty_uvec4();

    // TevUniforms UBO layout (exact std140 match with #[repr(C)] TevUniforms, 1056 bytes)
    let arr4_vec4 = b.ty_array(vec4_ty, 4);
    b.decorate(arr4_vec4, enums::DEC_ARRAY_STRIDE, &[16]);
    let arr4_uvec4 = b.ty_array(uvec4_ty, 4);
    b.decorate(arr4_uvec4, enums::DEC_ARRAY_STRIDE, &[16]);
    let arr16_uvec4 = b.ty_array(uvec4_ty, 16);
    b.decorate(arr16_uvec4, enums::DEC_ARRAY_STRIDE, &[16]);
    let arr6_vec4 = b.ty_array(vec4_ty, 6);
    b.decorate(arr6_vec4, enums::DEC_ARRAY_STRIDE, &[16]);
    let arr8_vec4 = b.ty_array(vec4_ty, 8);
    b.decorate(arr8_vec4, enums::DEC_ARRAY_STRIDE, &[16]);
    let arr3_vec4 = b.ty_array(vec4_ty, 3);
    b.decorate(arr3_vec4, enums::DEC_ARRAY_STRIDE, &[16]);

    let ubo_ty = b.ty_struct(&[
        uvec4_ty,    // 0: meta (offset 0)
        vec4_ty,     // 1: viewport_fog (16)
        vec4_ty,     // 2: fog_color (32)
        arr4_vec4,   // 3: tev_reg[4] (48)
        arr4_vec4,   // 4: konst[4] (112)
        arr4_uvec4,  // 5: swap_table[4] (176)
        arr16_uvec4, // 6: stages[16] (240)
        arr16_uvec4, // 7: ind_stages[16] (496)
        arr6_vec4,   // 8: ind_mtx[6] (752)
        arr8_vec4,   // 9: tex_inv_size[8] (848)
        uvec4_ty,    // 10: ztex (976)
        uvec4_ty,    // 11: fog_params_b (992)
        arr3_vec4,   // 12: fog_range_k[3] (1008)
        vec4_ty,     // 13: zfreeze_plane (1056)
    ]);
    b.decorate(ubo_ty, enums::DEC_BLOCK, &[]);
    let offsets = [0u32, 16, 32, 48, 112, 176, 240, 496, 752, 848, 976, 992, 1008, 1056];
    for (idx, &off) in offsets.iter().enumerate() {
        b.member_decorate(ubo_ty, idx as u32, enums::DEC_OFFSET, &[off]);
    }
    let ubo_var = b.global_var(enums::SC_UNIFORM, ubo_ty);
    b.decorate(ubo_var, enums::DEC_DESCRIPTOR_SET, &[0]);
    b.decorate(ubo_var, enums::DEC_BINDING, &[1]);

    // 8 combined image samplers: uniform sampler2D tex_units[8] at binding 2
    let si_ty = b.ty_sampled_image_2d();
    let si_arr_ty = b.ty_array(si_ty, 8);
    let tex_var = b.global_var(enums::SC_UNIFORM_CONSTANT, si_arr_ty);
    b.decorate(tex_var, enums::DEC_DESCRIPTOR_SET, &[0]);
    b.decorate(tex_var, enums::DEC_BINDING, &[2]);

    // Fragment inputs matching Uber-Vertex outputs
    let in_c0 = b.global_var(enums::SC_INPUT, vec4_ty);
    b.decorate(in_c0, enums::DEC_LOCATION, &[0]);
    let in_c1 = b.global_var(enums::SC_INPUT, vec4_ty);
    b.decorate(in_c1, enums::DEC_LOCATION, &[1]);
    let mut in_uvs = [0u32; 8];
    for (i, slot) in in_uvs.iter_mut().enumerate() {
        let v = b.global_var(enums::SC_INPUT, vec4_ty);
        b.decorate(v, enums::DEC_LOCATION, &[(2 + i) as u32]);
        *slot = v;
    }
    let frag_coord_var = b.global_var(enums::SC_INPUT, vec4_ty);
    b.decorate(frag_coord_var, enums::DEC_BUILT_IN, &[enums::BUILTIN_FRAG_COORD]);

    let out_col = b.global_var(enums::SC_OUTPUT, vec4_ty);
    b.decorate(out_col, enums::DEC_LOCATION, &[0]);
    let out_col1 = if emit_dual_src {
        b.decorate(out_col, enums::DEC_INDEX, &[0]);
        let v = b.global_var(enums::SC_OUTPUT, vec4_ty);
        b.decorate(v, enums::DEC_LOCATION, &[0]);
        b.decorate(v, enums::DEC_INDEX, &[1]);
        Some(v)
    } else {
        None
    };

    let need_indirect = spec.is_none_or(|pk| pk.has_indirect);
    let need_compare = spec.is_none_or(|pk| pk.has_tev_compare);
    let need_ztex_depth = spec.is_none_or(|pk| pk.ztex_depth_write);
    let frag_depth_var = if need_ztex_depth {
        let fd = b.global_var(enums::SC_OUTPUT, f32_ty);
        b.decorate(fd, enums::DEC_BUILT_IN, &[enums::BUILTIN_FRAG_DEPTH]);
        Some(fd)
    } else {
        None
    };

    let c0_u = b.const_u32(0);
    let c1_u = b.const_u32(1);
    let c2_u = b.const_u32(2);
    let c3_u = b.const_u32(3);
    let c4_u = b.const_u32(4);
    let c5_u = b.const_u32(5);
    let c6_u = b.const_u32(6);
    let c7_u = b.const_u32(7);
    let c8_u = b.const_u32(8);
    let c16_u = b.const_u32(16);

    let c0_i = b.const_i32(0);
    let c1_i = b.const_i32(1);
    let c2_i = b.const_i32(2);
    let c3_i = b.const_i32(3);
    let c4_i = b.const_i32(4);
    let c5_i = b.const_i32(5);
    let c6_i = b.const_i32(6);
    let c7_i = b.const_i32(7);
    let c8_i = b.const_i32(8);
    let c9_i = b.const_i32(9);
    let c10_i = b.const_i32(10);
    let c11_i = b.const_i32(11);
    let c12_i = b.const_i32(12);

    let f0 = b.const_f32(0.0);
    let f0_5 = b.const_f32(0.5);
    let f1 = b.const_f32(1.0);
    let f2 = b.const_f32(2.0);
    let f4 = b.const_f32(4.0);
    let fneg4 = b.const_f32(-4.0);
    let f255 = b.const_f32(255.0);
    let finv255 = b.const_f32(1.0 / 255.0);
    let finv256 = b.const_f32(1.0 / 256.0);
    let fneg8 = b.const_f32(-8.0);
    let v3_zero = b.const_composite(vec3_ty, &[f0, f0, f0]);
    let v3_one = b.const_composite(vec3_ty, &[f1, f1, f1]);
    let v3_half = b.const_composite(vec3_ty, &[f0_5, f0_5, f0_5]);
    let v3_neg4 = b.const_composite(vec3_ty, &[fneg4, fneg4, fneg4]);
    let v3_pos4 = b.const_composite(vec3_ty, &[f4, f4, f4]);
    let v4_zero = b.const_composite(vec4_ty, &[f0, f0, f0, f0]);
    let uv4_zero = b.const_composite(uvec4_ty, &[c0_u, c0_u, c0_u, c0_u]);

    let ptr_ubo_uvec4 = b.ty_ptr(enums::SC_UNIFORM, uvec4_ty);
    let ptr_ubo_vec4 = b.ty_ptr(enums::SC_UNIFORM, vec4_ty);

    let main_id = b.begin_main();

    let reg_vars =
        [b.local_var(vec4_ty), b.local_var(vec4_ty), b.local_var(vec4_ty), b.local_var(vec4_ty)];
    let tex_var_loc = b.local_var(vec4_ty);
    let raw_tex_var_loc = b.local_var(vec4_ty);
    let out_dest_var = b.local_var(vec4_ty);
    let tmp_smp_var = b.local_var(vec4_ty);
    b.store(tex_var_loc, v4_zero);
    b.store(raw_tex_var_loc, v4_zero);
    b.store(out_dest_var, v4_zero);
    b.store(tmp_smp_var, v4_zero);

    let ind_tex_vars = if need_indirect {
        let arr = [
            b.local_var(uvec4_ty),
            b.local_var(uvec4_ty),
            b.local_var(uvec4_ty),
            b.local_var(uvec4_ty),
        ];
        for &v in &arr {
            b.store(v, uv4_zero);
        }
        Some(arr)
    } else {
        None
    };
    let cur_s_var = if need_indirect {
        let v = b.local_var(f32_ty);
        b.store(v, f0);
        Some(v)
    } else {
        None
    };
    let cur_t_var = if need_indirect {
        let v = b.local_var(f32_ty);
        b.store(v, f0);
        Some(v)
    } else {
        None
    };
    let alpha_bump_var = if need_indirect {
        let v = b.local_var(u32_ty);
        b.store(v, c0_u);
        Some(v)
    } else {
        None
    };

    for (i, &rv) in reg_vars.iter().enumerate() {
        let ci = b.const_i32(i as i32);
        let p = b.access_chain(ptr_ubo_vec4, ubo_var, &[c3_i, ci]);
        let val = b.load(vec4_ty, p);
        b.store(rv, val);
    }

    let ras0 = b.load(vec4_ty, in_c0);
    let ras1 = b.load(vec4_ty, in_c1);
    let mut loaded_uvs = [0u32; 8];
    for (i, &uv_var) in in_uvs.iter().enumerate() {
        loaded_uvs[i] = b.load(vec4_ty, uv_var);
    }

    let meta_ptr = b.access_chain(ptr_ubo_uvec4, ubo_var, &[c0_i]);
    let meta = b.load(uvec4_ty, meta_ptr);
    let num_stages_dyn = b.extract(u32_ty, meta, 0);
    let num_ind_dyn = b.extract(u32_ty, meta, 1);
    let alpha_cmp = b.extract(u32_ty, meta, 2);
    let fog_meta = b.extract(u32_ty, meta, 3);
    let num_tex_gens = bitfield_u32(&mut b, fog_meta, 4, 15);

    // Step 1: Sample up to 4 indirect textures when indirect texturing is active.
    if let Some(ind_vars) = ind_tex_vars {
        for (ind_i, &dst_ind_var) in ind_vars.iter().enumerate() {
            let ind_u = b.const_u32(ind_i as u32);
            let ind_i32 = b.const_i32(ind_i as i32);
            let run_ind = b.id();
            let skip_ind = b.id();
            let active = b.emit_res(op::U_LESS_THAN, bool_ty, &[ind_u, num_ind_dyn]);
            b.branch_if(active, run_ind, skip_ind, skip_ind);
            b.label(run_ind);
            {
                let ist_ptr = b.access_chain(ptr_ubo_uvec4, ubo_var, &[c7_i, ind_i32]);
                let ist = b.load(uvec4_ty, ist_ptr);
                let i_texmap = b.extract(u32_ty, ist, 1);
                let i_tc_raw = b.extract(u32_ty, ist, 2);
                let i_scales = b.extract(u32_ty, ist, 3);
                let tc_valid = b.emit_res(op::U_LESS_THAN, bool_ty, &[i_tc_raw, num_tex_gens]);
                let i_tc = b.emit_res(op::SELECT, u32_ty, &[tc_valid, i_tc_raw, c0_u]);

                let mut uv_sel = loaded_uvs[0];
                for (u_i, &uv_val) in loaded_uvs.iter().enumerate().skip(1) {
                    let cu = b.const_u32(u_i as u32);
                    let eq = b.emit_res(op::I_EQUAL, bool_ty, &[i_tc, cu]);
                    uv_sel = select_vec(&mut b, 4, eq, uv_val, uv_sel);
                }
                let u_s = b.extract(f32_ty, uv_sel, 0);
                let u_t = b.extract(f32_ty, uv_sel, 1);
                let u_q = b.extract(f32_ty, uv_sel, 2);
                let q_nz = b.emit_res(op::F_ORD_NOT_EQUAL, bool_ty, &[u_q, f0]);
                let safe_q = b.emit_res(op::SELECT, f32_ty, &[q_nz, u_q, f1]);
                let ps_raw = b.emit_res(op::F_DIV, f32_ty, &[u_s, safe_q]);
                let pt_raw = b.emit_res(op::F_DIV, f32_ty, &[u_t, safe_q]);

                let ss = bitfield_u32(&mut b, i_scales, 0, 15);
                let ts = bitfield_u32(&mut b, i_scales, 8, 15);
                let s_div_u = b.emit_res(op::SHIFT_LEFT_LOGICAL, u32_ty, &[c1_u, ss]);
                let t_div_u = b.emit_res(op::SHIFT_LEFT_LOGICAL, u32_ty, &[c1_u, ts]);
                let s_div_f = b.emit_res(op::CONVERT_U_TO_F, f32_ty, &[s_div_u]);
                let t_div_f = b.emit_res(op::CONVERT_U_TO_F, f32_ty, &[t_div_u]);
                let ps = b.emit_res(op::F_DIV, f32_ty, &[ps_raw, s_div_f]);
                let pt = b.emit_res(op::F_DIV, f32_ty, &[pt_raw, t_div_f]);

                let inv_ptr = b.access_chain(ptr_ubo_vec4, ubo_var, &[c9_i, i_texmap]);
                let inv_sz = b.load(vec4_ty, inv_ptr);
                let inv_w = b.extract(f32_ty, inv_sz, 0);
                let inv_h = b.extract(f32_ty, inv_sz, 1);
                let ns = b.emit_res(op::F_MUL, f32_ty, &[ps, inv_w]);
                let nt = b.emit_res(op::F_MUL, f32_ty, &[pt, inv_h]);
                let uv2 = b.construct(vec2_ty, &[ns, nt]);

                let smp = emit_sample_tex_unit(&mut b, tex_var, i_texmap, uv2, tmp_smp_var);
                let mut ch_u = [0u32; 4];
                for (ch, slot) in ch_u.iter_mut().enumerate() {
                    let v = b.extract(f32_ty, smp, ch as u32);
                    let cl = b.glsl(f32_ty, enums::GLSL_FCLAMP, &[v, f0, f1]);
                    let sc = b.emit_res(op::F_MUL, f32_ty, &[cl, f255]);
                    let rd = b.emit_res(op::F_ADD, f32_ty, &[sc, f0_5]);
                    *slot = b.emit_res(op::CONVERT_F_TO_U, u32_ty, &[rd]);
                }
                let u_texel = b.construct(uvec4_ty, &ch_u);
                b.store(dst_ind_var, u_texel);
                b.emit(op::BRANCH, &[skip_ind]);
            }
            b.label(skip_ind);
        }
    }

    let k_ptr0 = b.access_chain(ptr_ubo_vec4, ubo_var, &[c4_i, c0_i]);
    let k0 = b.load(vec4_ty, k_ptr0);
    let k_ptr1 = b.access_chain(ptr_ubo_vec4, ubo_var, &[c4_i, c1_i]);
    let k1 = b.load(vec4_ty, k_ptr1);
    let k_ptr2 = b.access_chain(ptr_ubo_vec4, ubo_var, &[c4_i, c2_i]);
    let k2 = b.load(vec4_ty, k_ptr2);
    let k_ptr3 = b.access_chain(ptr_ubo_vec4, ubo_var, &[c4_i, c3_i]);
    let k3 = b.load(vec4_ty, k_ptr3);
    let konst_regs = [k0, k1, k2, k3];

    let sw_ptr0 = b.access_chain(ptr_ubo_uvec4, ubo_var, &[c5_i, c0_i]);
    let sw0 = b.load(uvec4_ty, sw_ptr0);
    let sw_ptr1 = b.access_chain(ptr_ubo_uvec4, ubo_var, &[c5_i, c1_i]);
    let sw1 = b.load(uvec4_ty, sw_ptr1);
    let sw_ptr2 = b.access_chain(ptr_ubo_uvec4, ubo_var, &[c5_i, c2_i]);
    let sw2 = b.load(uvec4_ty, sw_ptr2);
    let sw_ptr3 = b.access_chain(ptr_ubo_uvec4, ubo_var, &[c5_i, c3_i]);
    let sw3 = b.load(uvec4_ty, sw_ptr3);
    let swap_tables = [sw0, sw1, sw2, sw3];

    // Specialized shaders unroll the exact active TEV stage count (`1..=16`).
    // The ubershader (`spec.is_none()`) uses a single SPIR-V `OpLoopMerge` over
    // `0..min(num_stages_dyn, 16)`, cutting ubershader SPIR-V size by ~14x so
    // cold pipeline compilation is 10x-20x faster with zero gameplay hiccups.
    let (emit_iters, uber_loop) = if let Some(pk) = spec {
        (usize::from(pk.num_tev_stages).clamp(1, 16), None)
    } else {
        let stage_var = b.local_var(u32_ty);
        b.store(stage_var, c0_u);
        let n_st = b.glsl(u32_ty, enums::GLSL_UMIN, &[num_stages_dyn, c16_u]);
        let l_hdr = b.id();
        let l_cond = b.id();
        let l_body = b.id();
        let l_cont = b.id();
        let l_merge = b.id();
        b.emit(op::BRANCH, &[l_hdr]);
        b.label(l_hdr);
        b.emit(op::LOOP_MERGE, &[l_merge, l_cont, 0]);
        b.emit(op::BRANCH, &[l_cond]);
        b.label(l_cond);
        let cur_s = b.load(u32_ty, stage_var);
        let active = b.emit_res(op::U_LESS_THAN, bool_ty, &[cur_s, n_st]);
        b.emit(op::BRANCH_CONDITIONAL, &[active, l_body, l_merge]);
        b.label(l_body);
        (1usize, Some((stage_var, cur_s, l_hdr, l_cont, l_merge)))
    };

    for stage in 0..emit_iters {
        let stage_i = match uber_loop {
            Some((_, cur_s, _, _, _)) => cur_s,
            None => b.const_i32(stage as i32),
        };

        let st_ptr = b.access_chain(ptr_ubo_uvec4, ubo_var, &[c6_i, stage_i]);
        let st = b.load(uvec4_ty, st_ptr);
        let cc = b.extract(u32_ty, st, 0);
        let ac = b.extract(u32_ty, st, 1);
        let order = b.extract(u32_ty, st, 2);
        let ksel = b.extract(u32_ty, st, 3);

        let texmap = bitfield_u32(&mut b, order, 0, 7);
        let texcoord_raw = bitfield_u32(&mut b, order, 3, 7);
        let tc_in_range = b.emit_res(op::U_LESS_THAN, bool_ty, &[texcoord_raw, num_tex_gens]);
        let texcoord = b.emit_res(op::SELECT, u32_ty, &[tc_in_range, texcoord_raw, c0_u]);
        let tex_en_u = bitfield_u32(&mut b, order, 6, 1);
        let tex_en = b.emit_res(op::I_NOT_EQUAL, bool_ty, &[tex_en_u, c0_u]);

        // Helper closure to compute base (ps, pt) in texels for this stage's texcoord.
        let compute_base_st = |b: &mut SpvBuilder| -> (u32, u32) {
            let mut uv_sel = loaded_uvs[0];
            for (u_i, &uv_val) in loaded_uvs.iter().enumerate().skip(1) {
                let cu = b.const_u32(u_i as u32);
                let eq = b.emit_res(op::I_EQUAL, bool_ty, &[texcoord, cu]);
                uv_sel = select_vec(b, 4, eq, uv_val, uv_sel);
            }
            let u_s = b.extract(f32_ty, uv_sel, 0);
            let u_t = b.extract(f32_ty, uv_sel, 1);
            let u_q = b.extract(f32_ty, uv_sel, 2);
            let q_nz = b.emit_res(op::F_ORD_NOT_EQUAL, bool_ty, &[u_q, f0]);
            let safe_q = b.emit_res(op::SELECT, f32_ty, &[q_nz, u_q, f1]);
            let ps = b.emit_res(op::F_DIV, f32_ty, &[u_s, safe_q]);
            let pt = b.emit_res(op::F_DIV, f32_ty, &[u_t, safe_q]);
            (ps, pt)
        };

        // Indirect coordinate perturbation & bump alpha (matches gc-gx/src/tev.rs apply_indirect)
        if let (Some(ind_vars), Some(cs_var), Some(ct_var), Some(ab_var)) =
            (ind_tex_vars, cur_s_var, cur_t_var, alpha_bump_var)
        {
            let (raw_s, raw_t) = compute_base_st(&mut b);
            let ind_ptr = b.access_chain(ptr_ubo_uvec4, ubo_var, &[c7_i, stage_i]);
            let ind_w = b.load(uvec4_ty, ind_ptr);
            let ind_cmd = b.extract(u32_ty, ind_w, 0);
            let has_ind_cmd = b.emit_res(op::I_NOT_EQUAL, bool_ty, &[ind_cmd, c0_u]);

            let ind_lbl = b.id();
            let no_ind_lbl = b.id();
            let ind_merge = b.id();
            b.branch_if(has_ind_cmd, ind_lbl, no_ind_lbl, ind_merge);

            b.label(ind_lbl);
            {
                let bt = bitfield_u32(&mut b, ind_cmd, 0, 3);
                let fmt = bitfield_u32(&mut b, ind_cmd, 2, 3);
                let bias_s = bitfield_u32(&mut b, ind_cmd, 4, 1);
                let bias_t = bitfield_u32(&mut b, ind_cmd, 5, 1);
                let bias_u = bitfield_u32(&mut b, ind_cmd, 6, 1);
                let bs = bitfield_u32(&mut b, ind_cmd, 7, 3);
                let mtx_idx = bitfield_u32(&mut b, ind_cmd, 9, 3);
                let mtx_id = bitfield_u32(&mut b, ind_cmd, 11, 3);
                let sw = bitfield_u32(&mut b, ind_cmd, 13, 7);
                let tw = bitfield_u32(&mut b, ind_cmd, 16, 7);
                let add_prev = bitfield_u32(&mut b, ind_cmd, 20, 1);

                let it0 = b.load(uvec4_ty, ind_vars[0]);
                let it1 = b.load(uvec4_ty, ind_vars[1]);
                let it2 = b.load(uvec4_ty, ind_vars[2]);
                let it3 = b.load(uvec4_ty, ind_vars[3]);
                let eq1 = b.emit_res(op::I_EQUAL, bool_ty, &[bt, c1_u]);
                let eq2 = b.emit_res(op::I_EQUAL, bool_ty, &[bt, c2_u]);
                let eq3 = b.emit_res(op::I_EQUAL, bool_ty, &[bt, c3_u]);
                let mut texel = select_uvec4(&mut b, eq1, it1, it0);
                texel = select_uvec4(&mut b, eq2, it2, texel);
                texel = select_uvec4(&mut b, eq3, it3, texel);

                let ta = b.extract(u32_ty, texel, 3);
                let tb = b.extract(u32_ty, texel, 2);
                let tg = b.extract(u32_ty, texel, 1);

                // Alpha bump channel & fmt shift
                let bs1 = b.emit_res(op::I_EQUAL, bool_ty, &[bs, c1_u]);
                let bs2 = b.emit_res(op::I_EQUAL, bool_ty, &[bs, c2_u]);
                let bs3 = b.emit_res(op::I_EQUAL, bool_ty, &[bs, c3_u]);
                let mut ab = b.emit_res(op::SELECT, u32_ty, &[bs1, ta, c0_u]);
                ab = b.emit_res(op::SELECT, u32_ty, &[bs2, tb, ab]);
                ab = b.emit_res(op::SELECT, u32_ty, &[bs3, tg, ab]);

                let f8 = b.const_u32(0xF8);
                let fff = b.const_u32(0xFF);
                let ab0 = b.emit_res(op::BITWISE_AND, u32_ty, &[ab, f8]);
                let ab1_s = b.emit_res(op::SHIFT_LEFT_LOGICAL, u32_ty, &[ab, c5_u]);
                let ab1 = b.emit_res(op::BITWISE_AND, u32_ty, &[ab1_s, fff]);
                let ab2_s = b.emit_res(op::SHIFT_LEFT_LOGICAL, u32_ty, &[ab, c4_u]);
                let ab2 = b.emit_res(op::BITWISE_AND, u32_ty, &[ab2_s, fff]);
                let ab3_s = b.emit_res(op::SHIFT_LEFT_LOGICAL, u32_ty, &[ab, c3_u]);
                let ab3 = b.emit_res(op::BITWISE_AND, u32_ty, &[ab3_s, fff]);
                let fm1 = b.emit_res(op::I_EQUAL, bool_ty, &[fmt, c1_u]);
                let fm2 = b.emit_res(op::I_EQUAL, bool_ty, &[fmt, c2_u]);
                let fm3 = b.emit_res(op::I_EQUAL, bool_ty, &[fmt, c3_u]);
                let mut ab_final = b.emit_res(op::SELECT, u32_ty, &[fm1, ab1, ab0]);
                ab_final = b.emit_res(op::SELECT, u32_ty, &[fm2, ab2, ab_final]);
                ab_final = b.emit_res(op::SELECT, u32_ty, &[fm3, ab3, ab_final]);
                b.store(ab_var, ab_final);

                // Shift_in: fmt 0 -> 0, 1 -> 3, 2 -> 4, 3 -> 5
                let mut sh_in = b.emit_res(op::SELECT, u32_ty, &[fm1, c3_u, c0_u]);
                sh_in = b.emit_res(op::SELECT, u32_ty, &[fm2, c4_u, sh_in]);
                sh_in = b.emit_res(op::SELECT, u32_ty, &[fm3, c5_u, sh_in]);
                let fm0 = b.emit_res(op::I_EQUAL, bool_ty, &[fmt, c0_u]);
                let fneg128 = b.const_f32(-128.0);
                let bias_v = b.emit_res(op::SELECT, f32_ty, &[fm0, fneg128, f1]);

                let make_ind_c = |b: &mut SpvBuilder, raw_ch: u32, bias_flag: u32| -> u32 {
                    let sh = b.emit_res(op::SHIFT_RIGHT_LOGICAL, u32_ty, &[raw_ch, sh_in]);
                    let cf = b.emit_res(op::CONVERT_U_TO_F, f32_ty, &[sh]);
                    let do_b = b.emit_res(op::I_NOT_EQUAL, bool_ty, &[bias_flag, c0_u]);
                    let biased = b.emit_res(op::F_ADD, f32_ty, &[cf, bias_v]);
                    b.emit_res(op::SELECT, f32_ty, &[do_b, biased, cf])
                };
                let ic0 = make_ind_c(&mut b, ta, bias_s);
                let ic1 = make_ind_c(&mut b, tb, bias_t);
                let ic2 = make_ind_c(&mut b, tg, bias_u);

                // Select indirect matrix (0..2) from ind_mtx[0..6]
                let p_m0a = b.access_chain(ptr_ubo_vec4, ubo_var, &[c8_i, c0_i]);
                let m0a = b.load(vec4_ty, p_m0a);
                let p_m0b = b.access_chain(ptr_ubo_vec4, ubo_var, &[c8_i, c1_i]);
                let m0b = b.load(vec4_ty, p_m0b);
                let p_m1a = b.access_chain(ptr_ubo_vec4, ubo_var, &[c8_i, c2_i]);
                let m1a = b.load(vec4_ty, p_m1a);
                let p_m1b = b.access_chain(ptr_ubo_vec4, ubo_var, &[c8_i, c3_i]);
                let m1b = b.load(vec4_ty, p_m1b);
                let p_m2a = b.access_chain(ptr_ubo_vec4, ubo_var, &[c8_i, c4_i]);
                let m2a = b.load(vec4_ty, p_m2a);
                let p_m2b = b.access_chain(ptr_ubo_vec4, ubo_var, &[c8_i, c5_i]);
                let m2b = b.load(vec4_ty, p_m2b);

                let is_m2 = b.emit_res(op::I_EQUAL, bool_ty, &[mtx_idx, c2_u]);
                let is_m3 = b.emit_res(op::I_EQUAL, bool_ty, &[mtx_idx, c3_u]);
                let mut ma_v = select_vec(&mut b, 4, is_m2, m1a, m0a);
                ma_v = select_vec(&mut b, 4, is_m3, m2a, ma_v);
                let mut mb_v = select_vec(&mut b, 4, is_m2, m1b, m0b);
                mb_v = select_vec(&mut b, 4, is_m3, m2b, mb_v);

                let ma = b.extract(f32_ty, ma_v, 0);
                let mb = b.extract(f32_ty, ma_v, 1);
                let mc = b.extract(f32_ty, ma_v, 2);
                let md = b.extract(f32_ty, ma_v, 3);
                let me = b.extract(f32_ty, mb_v, 0);
                let mf = b.extract(f32_ty, mb_v, 1);
                let mscale = b.extract(f32_ty, mb_v, 2);

                // mtx_id == 0: 2x3 static matrix
                let t0_s = b.emit_res(op::F_MUL, f32_ty, &[ma, ic0]);
                let t1_s = b.emit_res(op::F_MUL, f32_ty, &[mc, ic1]);
                let t2_s = b.emit_res(op::F_MUL, f32_ty, &[me, ic2]);
                let s01 = b.emit_res(op::F_ADD, f32_ty, &[t0_s, t1_s]);
                let stat_s = b.emit_res(op::F_ADD, f32_ty, &[s01, t2_s]);

                let t0_t = b.emit_res(op::F_MUL, f32_ty, &[mb, ic0]);
                let t1_t = b.emit_res(op::F_MUL, f32_ty, &[md, ic1]);
                let t2_t = b.emit_res(op::F_MUL, f32_ty, &[mf, ic2]);
                let tt01 = b.emit_res(op::F_ADD, f32_ty, &[t0_t, t1_t]);
                let stat_t = b.emit_res(op::F_ADD, f32_ty, &[tt01, t2_t]);

                // mtx_id == 1 (dynamic S) / 2 (dynamic T)
                let d1s_raw = b.emit_res(op::F_MUL, f32_ty, &[raw_s, ic0]);
                let dyn1_s = b.emit_res(op::F_MUL, f32_ty, &[d1s_raw, finv256]);
                let d1t_raw = b.emit_res(op::F_MUL, f32_ty, &[raw_t, ic0]);
                let dyn1_t = b.emit_res(op::F_MUL, f32_ty, &[d1t_raw, finv256]);
                let d2s_raw = b.emit_res(op::F_MUL, f32_ty, &[raw_s, ic1]);
                let dyn2_s = b.emit_res(op::F_MUL, f32_ty, &[d2s_raw, finv256]);
                let d2t_raw = b.emit_res(op::F_MUL, f32_ty, &[raw_t, ic1]);
                let dyn2_t = b.emit_res(op::F_MUL, f32_ty, &[d2t_raw, finv256]);

                let id0 = b.emit_res(op::I_EQUAL, bool_ty, &[mtx_id, c0_u]);
                let id1 = b.emit_res(op::I_EQUAL, bool_ty, &[mtx_id, c1_u]);
                let id2 = b.emit_res(op::I_EQUAL, bool_ty, &[mtx_id, c2_u]);
                let mut unscaled_s = b.emit_res(op::SELECT, f32_ty, &[id0, stat_s, f0]);
                unscaled_s = b.emit_res(op::SELECT, f32_ty, &[id1, dyn1_s, unscaled_s]);
                unscaled_s = b.emit_res(op::SELECT, f32_ty, &[id2, dyn2_s, unscaled_s]);
                let mut unscaled_t = b.emit_res(op::SELECT, f32_ty, &[id0, stat_t, f0]);
                unscaled_t = b.emit_res(op::SELECT, f32_ty, &[id1, dyn1_t, unscaled_t]);
                unscaled_t = b.emit_res(op::SELECT, f32_ty, &[id2, dyn2_t, unscaled_t]);

                let mtx_on = b.emit_res(op::I_NOT_EQUAL, bool_ty, &[mtx_idx, c0_u]);
                let scaled_s = b.emit_res(op::F_MUL, f32_ty, &[unscaled_s, mscale]);
                let off_s = b.emit_res(op::SELECT, f32_ty, &[mtx_on, scaled_s, f0]);
                let scaled_t = b.emit_res(op::F_MUL, f32_ty, &[unscaled_t, mscale]);
                let off_t = b.emit_res(op::SELECT, f32_ty, &[mtx_on, scaled_t, f0]);

                let ws_base = emit_wrap_indirect(&mut b, raw_s, sw);
                let wt_base = emit_wrap_indirect(&mut b, raw_t, tw);
                let ws = b.emit_res(op::F_ADD, f32_ty, &[ws_base, off_s]);
                let wt = b.emit_res(op::F_ADD, f32_ty, &[wt_base, off_t]);

                let prev_s = b.load(f32_ty, cs_var);
                let prev_t = b.load(f32_ty, ct_var);
                let do_add_prev = b.emit_res(op::I_NOT_EQUAL, bool_ty, &[add_prev, c0_u]);
                let add_s = b.emit_res(op::F_ADD, f32_ty, &[prev_s, ws]);
                let next_s = b.emit_res(op::SELECT, f32_ty, &[do_add_prev, add_s, ws]);
                let add_t = b.emit_res(op::F_ADD, f32_ty, &[prev_t, wt]);
                let next_t = b.emit_res(op::SELECT, f32_ty, &[do_add_prev, add_t, wt]);
                b.store(cs_var, next_s);
                b.store(ct_var, next_t);
                b.emit(op::BRANCH, &[ind_merge]);
            }
            b.label(no_ind_lbl);
            {
                b.store(cs_var, raw_s);
                b.store(ct_var, raw_t);
                b.store(ab_var, c0_u);
                b.emit(op::BRANCH, &[ind_merge]);
            }
            b.label(ind_merge);
        }

        let sample_lbl = b.id();
        let no_sample_lbl = b.id();
        let after_sample_lbl = b.id();
        let num_tg = bitfield_u32(&mut b, fog_meta, 4, 15);
        let has_tg = b.emit_res(op::I_NOT_EQUAL, bool_ty, &[num_tg, c0_u]);
        let do_sample = b.emit_res(op::LOGICAL_AND, bool_ty, &[tex_en, has_tg]);
        b.branch_if(do_sample, sample_lbl, no_sample_lbl, after_sample_lbl);
        b.label(sample_lbl);
        {
            let (ps, pt) = if let (Some(cs_var), Some(ct_var)) = (cur_s_var, cur_t_var) {
                (b.load(f32_ty, cs_var), b.load(f32_ty, ct_var))
            } else {
                compute_base_st(&mut b)
            };

            let inv_ptr = b.access_chain(ptr_ubo_vec4, ubo_var, &[c9_i, texmap]);
            let inv_sz = b.load(vec4_ty, inv_ptr);
            let inv_w = b.extract(f32_ty, inv_sz, 0);
            let inv_h = b.extract(f32_ty, inv_sz, 1);
            let ns = b.emit_res(op::F_MUL, f32_ty, &[ps, inv_w]);
            let nt = b.emit_res(op::F_MUL, f32_ty, &[pt, inv_h]);
            let uv2 = b.construct(vec2_ty, &[ns, nt]);

            let sampled = emit_sample_tex_unit(&mut b, tex_var, texmap, uv2, tmp_smp_var);
            b.store(raw_tex_var_loc, sampled);
            let tswap_id = bitfield_u32(&mut b, ac, 2, 3);
            let swapped_tex = emit_apply_swap(&mut b, sampled, tswap_id, &swap_tables);
            b.store(tex_var_loc, swapped_tex);
            b.emit(op::BRANCH, &[after_sample_lbl]);
        }
        b.label(no_sample_lbl);
        {
            let v4_one = b.const_composite(vec4_ty, &[f1, f1, f1, f1]);
            let fallback_tex = select_vec(&mut b, 4, has_tg, v4_one, v4_zero);
            b.store(tex_var_loc, fallback_tex);
            b.emit(op::BRANCH, &[after_sample_lbl]);
        }
        b.label(after_sample_lbl);

        let tex_val = b.load(vec4_ty, tex_var_loc);
        let chan = bitfield_u32(&mut b, order, 7, 7);
        let is_c0 = b.emit_res(op::I_EQUAL, bool_ty, &[chan, c0_u]);
        let is_c1 = b.emit_res(op::I_EQUAL, bool_ty, &[chan, c1_u]);
        let mut ras_unswapped = select_vec(&mut b, 4, is_c1, ras1, v4_zero);
        ras_unswapped = select_vec(&mut b, 4, is_c0, ras0, ras_unswapped);
        let rswap_id = bitfield_u32(&mut b, ac, 0, 3);
        let mut ras_val = emit_apply_swap(&mut b, ras_unswapped, rswap_id, &swap_tables);
        if let Some(ab_var) = alpha_bump_var {
            let ab_u = b.load(u32_ty, ab_var);
            let ab_sh = b.emit_res(op::SHIFT_RIGHT_LOGICAL, u32_ty, &[ab_u, c5_u]);
            let ab_norm_u = b.emit_res(op::BITWISE_OR, u32_ty, &[ab_u, ab_sh]);
            let ab_f_raw = b.emit_res(op::CONVERT_U_TO_F, f32_ty, &[ab_u]);
            let ab_f = b.emit_res(op::F_MUL, f32_ty, &[ab_f_raw, finv255]);
            let ab_nf_raw = b.emit_res(op::CONVERT_U_TO_F, f32_ty, &[ab_norm_u]);
            let ab_norm_f = b.emit_res(op::F_MUL, f32_ty, &[ab_nf_raw, finv255]);
            let ab_v4 = b.construct(vec4_ty, &[ab_f, ab_f, ab_f, ab_f]);
            let abn_v4 = b.construct(vec4_ty, &[ab_norm_f, ab_norm_f, ab_norm_f, ab_norm_f]);
            let is_c5 = b.emit_res(op::I_EQUAL, bool_ty, &[chan, c5_u]);
            let is_c6 = b.emit_res(op::I_EQUAL, bool_ty, &[chan, c6_u]);
            ras_val = select_vec(&mut b, 4, is_c5, ab_v4, ras_val);
            ras_val = select_vec(&mut b, 4, is_c6, abn_v4, ras_val);
        }

        let kc_sel = bitfield_u32(&mut b, ksel, 0, 31);
        let ka_sel = bitfield_u32(&mut b, ksel, 8, 31);
        let k_rgb = emit_konst_rgb(&mut b, kc_sel, &konst_regs);
        let k_a = emit_konst_alpha(&mut b, ka_sel, &konst_regs);

        let r0 = b.load(vec4_ty, reg_vars[0]);
        let r1 = b.load(vec4_ty, reg_vars[1]);
        let r2 = b.load(vec4_ty, reg_vars[2]);
        let r3 = b.load(vec4_ty, reg_vars[3]);
        let cur_regs = [r0, r1, r2, r3];

        let cc_d = bitfield_u32(&mut b, cc, 0, 15);
        let cc_c = bitfield_u32(&mut b, cc, 4, 15);
        let cc_b = bitfield_u32(&mut b, cc, 8, 15);
        let cc_a = bitfield_u32(&mut b, cc, 12, 15);

        let va_raw = emit_color_arg(
            &mut b, cc_a, &cur_regs, tex_val, ras_val, k_rgb, v3_one, v3_half, v3_zero,
        );
        let vb_raw = emit_color_arg(
            &mut b, cc_b, &cur_regs, tex_val, ras_val, k_rgb, v3_one, v3_half, v3_zero,
        );
        let vc_raw = emit_color_arg(
            &mut b, cc_c, &cur_regs, tex_val, ras_val, k_rgb, v3_one, v3_half, v3_zero,
        );
        let vd = emit_color_arg(
            &mut b, cc_d, &cur_regs, tex_val, ras_val, k_rgb, v3_one, v3_half, v3_zero,
        );

        // Mask TEV a, b, c inputs to exact unsigned 8-bit [0..=255] (handles unclamped prior regs)
        let (ca_u, va) = mask_u8_vec3(&mut b, va_raw, f255, f0_5, finv255);
        let (cb_u, vb) = mask_u8_vec3(&mut b, vb_raw, f255, f0_5, finv255);
        let (_, vc) = mask_u8_vec3(&mut b, vc_raw, f255, f0_5, finv255);

        let mix_ab = b.glsl(vec3_ty, enums::GLSL_FMIX, &[va, vb, vc]);
        let c_op = bitfield_u32(&mut b, cc, 18, 1);
        let c_is_sub = b.emit_res(op::I_NOT_EQUAL, bool_ty, &[c_op, c0_u]);
        let sum_add = b.emit_res(op::F_ADD, vec3_ty, &[vd, mix_ab]);
        let sum_sub = b.emit_res(op::F_SUB, vec3_ty, &[vd, mix_ab]);
        let mut reg_rgb = select_vec(&mut b, 3, c_is_sub, sum_sub, sum_add);

        let c_bias = bitfield_u32(&mut b, cc, 16, 3);
        let b_add = b.emit_res(op::I_EQUAL, bool_ty, &[c_bias, c1_u]);
        let b_sub = b.emit_res(op::I_EQUAL, bool_ty, &[c_bias, c2_u]);
        let res_p_half = b.emit_res(op::F_ADD, vec3_ty, &[reg_rgb, v3_half]);
        let res_m_half = b.emit_res(op::F_SUB, vec3_ty, &[reg_rgb, v3_half]);
        reg_rgb = select_vec(&mut b, 3, b_add, res_p_half, reg_rgb);
        reg_rgb = select_vec(&mut b, 3, b_sub, res_m_half, reg_rgb);

        let c_scale = bitfield_u32(&mut b, cc, 20, 3);
        let s_f = emit_scale_factor(&mut b, c_scale, f1, f2, f4, f0_5);
        reg_rgb = b.emit_res(op::VECTOR_TIMES_SCALAR, vec3_ty, &[reg_rgb, s_f]);

        let mut res_rgb = if need_compare {
            let c_is_cmp = b.emit_res(op::I_EQUAL, bool_ty, &[c_bias, c3_u]);
            let cmp_rgb = emit_color_compare(
                &mut b, ca_u, cb_u, vc, vd, c_op, c_scale, c1_u, c2_u, c3_u, c8_u, c16_u, f0,
            );
            select_vec(&mut b, 3, c_is_cmp, cmp_rgb, reg_rgb)
        } else {
            reg_rgb
        };

        // Compute dynamic [lo, hi] clamp bounds before a single `FClamp` so mobile
        // compilers (ARM Mali Valhall) cannot fold a literal `FClamp(x, 0.0, 1.0)` into
        // a `.sat` modifier on `res_rgb` across loop iterations when `clamp == 0`.
        let c_clamp = bitfield_u32(&mut b, cc, 19, 1);
        let do_c_clamp = b.emit_res(op::I_NOT_EQUAL, bool_ty, &[c_clamp, c0_u]);
        let c_lo = select_vec(&mut b, 3, do_c_clamp, v3_zero, v3_neg4);
        let c_hi = select_vec(&mut b, 3, do_c_clamp, v3_one, v3_pos4);
        res_rgb = b.glsl(vec3_ty, enums::GLSL_FCLAMP, &[res_rgb, c_lo, c_hi]);

        let ac_d = bitfield_u32(&mut b, ac, 4, 7);
        let ac_c = bitfield_u32(&mut b, ac, 7, 7);
        let ac_b = bitfield_u32(&mut b, ac, 10, 7);
        let ac_a = bitfield_u32(&mut b, ac, 13, 7);

        let aa_raw = emit_alpha_arg(&mut b, ac_a, &cur_regs, tex_val, ras_val, k_a, f0);
        let ab_raw = emit_alpha_arg(&mut b, ac_b, &cur_regs, tex_val, ras_val, k_a, f0);
        let ac_raw = emit_alpha_arg(&mut b, ac_c, &cur_regs, tex_val, ras_val, k_a, f0);
        let ad = emit_alpha_arg(&mut b, ac_d, &cur_regs, tex_val, ras_val, k_a, f0);

        let (aa_u, aa) = mask_u8_scalar(&mut b, aa_raw, f255, f0_5, finv255);
        let (ab_u, ab) = mask_u8_scalar(&mut b, ab_raw, f255, f0_5, finv255);
        let (_, ac_v) = mask_u8_scalar(&mut b, ac_raw, f255, f0_5, finv255);

        let mix_a = b.glsl(f32_ty, enums::GLSL_FMIX, &[aa, ab, ac_v]);
        let a_op = bitfield_u32(&mut b, ac, 18, 1);
        let a_is_sub = b.emit_res(op::I_NOT_EQUAL, bool_ty, &[a_op, c0_u]);
        let a_add = b.emit_res(op::F_ADD, f32_ty, &[ad, mix_a]);
        let a_sub = b.emit_res(op::F_SUB, f32_ty, &[ad, mix_a]);
        let mut reg_a = b.emit_res(op::SELECT, f32_ty, &[a_is_sub, a_sub, a_add]);

        let a_bias = bitfield_u32(&mut b, ac, 16, 3);
        let ab_add = b.emit_res(op::I_EQUAL, bool_ty, &[a_bias, c1_u]);
        let ab_sub = b.emit_res(op::I_EQUAL, bool_ty, &[a_bias, c2_u]);
        let a_p_half = b.emit_res(op::F_ADD, f32_ty, &[reg_a, f0_5]);
        let a_m_half = b.emit_res(op::F_SUB, f32_ty, &[reg_a, f0_5]);
        reg_a = b.emit_res(op::SELECT, f32_ty, &[ab_add, a_p_half, reg_a]);
        reg_a = b.emit_res(op::SELECT, f32_ty, &[ab_sub, a_m_half, reg_a]);

        let a_scale = bitfield_u32(&mut b, ac, 20, 3);
        let sa_f = emit_scale_factor(&mut b, a_scale, f1, f2, f4, f0_5);
        reg_a = b.emit_res(op::F_MUL, f32_ty, &[reg_a, sa_f]);

        let mut res_a = if need_compare {
            let a_is_cmp = b.emit_res(op::I_EQUAL, bool_ty, &[a_bias, c3_u]);
            let cmp_a = emit_alpha_compare(
                &mut b, ca_u, cb_u, aa_u, ab_u, ac_v, ad, a_op, a_scale, c1_u, c2_u, c3_u, c8_u,
                c16_u, f0,
            );
            b.emit_res(op::SELECT, f32_ty, &[a_is_cmp, cmp_a, reg_a])
        } else {
            reg_a
        };

        let a_clamp = bitfield_u32(&mut b, ac, 19, 1);
        let do_a_clamp = b.emit_res(op::I_NOT_EQUAL, bool_ty, &[a_clamp, c0_u]);
        let a_lo = b.emit_res(op::SELECT, f32_ty, &[do_a_clamp, f0, fneg4]);
        let a_hi = b.emit_res(op::SELECT, f32_ty, &[do_a_clamp, f1, f4]);
        res_a = b.glsl(f32_ty, enums::GLSL_FCLAMP, &[res_a, a_lo, a_hi]);

        let c_dest = bitfield_u32(&mut b, cc, 22, 3);
        let a_dest = bitfield_u32(&mut b, ac, 22, 3);

        let rx = b.extract(f32_ty, res_rgb, 0);
        let ry = b.extract(f32_ty, res_rgb, 1);
        let rz = b.extract(f32_ty, res_rgb, 2);
        let stage_out = b.construct(vec4_ty, &[rx, ry, rz, res_a]);
        b.store(out_dest_var, stage_out);

        for (d_idx, &rv) in reg_vars.iter().enumerate() {
            let cd = b.const_u32(d_idx as u32);
            let old = b.load(vec4_ty, rv);
            let ox = b.extract(f32_ty, old, 0);
            let oy = b.extract(f32_ty, old, 1);
            let oz = b.extract(f32_ty, old, 2);
            let oa = b.extract(f32_ty, old, 3);
            let eq_c = b.emit_res(op::I_EQUAL, bool_ty, &[c_dest, cd]);
            let eq_a = b.emit_res(op::I_EQUAL, bool_ty, &[a_dest, cd]);
            let nx = b.emit_res(op::SELECT, f32_ty, &[eq_c, rx, ox]);
            let ny = b.emit_res(op::SELECT, f32_ty, &[eq_c, ry, oy]);
            let nz = b.emit_res(op::SELECT, f32_ty, &[eq_c, rz, oz]);
            let na = b.emit_res(op::SELECT, f32_ty, &[eq_a, res_a, oa]);
            let merged = b.construct(vec4_ty, &[nx, ny, nz, na]);
            b.store(rv, merged);
        }

        if let Some((stage_var, _cur_s, l_hdr, l_cont, l_merge)) = uber_loop {
            b.emit(op::BRANCH, &[l_cont]);
            b.label(l_cont);
            let cur_s_cont = b.load(u32_ty, stage_var);
            let next_s = b.emit_res(op::I_ADD, u32_ty, &[cur_s_cont, c1_u]);
            b.store(stage_var, next_s);
            b.emit(op::BRANCH, &[l_hdr]);
            b.label(l_merge);
        }
    }

    let mut final_col = b.load(vec4_ty, out_dest_var);

    // Alpha test
    let need_alpha_test = spec.is_none_or(|pk| pk.alpha_test_enabled);
    if need_alpha_test {
        let a_f = b.extract(f32_ty, final_col, 3);
        let (a_u, _) = mask_u8_scalar(&mut b, a_f, f255, f0_5, finv255);

        let ref0 = bitfield_u32(&mut b, alpha_cmp, 0, 255);
        let ref1 = bitfield_u32(&mut b, alpha_cmp, 8, 255);
        let comp0 = bitfield_u32(&mut b, alpha_cmp, 16, 7);
        let comp1 = bitfield_u32(&mut b, alpha_cmp, 19, 7);
        let logic = bitfield_u32(&mut b, alpha_cmp, 22, 3);

        let p0 = emit_u32_compare(&mut b, a_u, ref0, comp0);
        let p1 = emit_u32_compare(&mut b, a_u, ref1, comp1);
        let not_p0 = b.emit_res(op::LOGICAL_NOT, bool_ty, &[p0]);
        let not_p1 = b.emit_res(op::LOGICAL_NOT, bool_ty, &[p1]);
        let p_and = b.emit_res(op::LOGICAL_AND, bool_ty, &[p0, p1]);
        let p_or = b.emit_res(op::LOGICAL_OR, bool_ty, &[p0, p1]);
        let p0_not1 = b.emit_res(op::LOGICAL_AND, bool_ty, &[p0, not_p1]);
        let not0_p1 = b.emit_res(op::LOGICAL_AND, bool_ty, &[not_p0, p1]);
        let p_ne = b.emit_res(op::LOGICAL_OR, bool_ty, &[p0_not1, not0_p1]);
        let p_eq = b.emit_res(op::LOGICAL_NOT, bool_ty, &[p_ne]);

        let is_l1 = b.emit_res(op::I_EQUAL, bool_ty, &[logic, c1_u]);
        let is_l2 = b.emit_res(op::I_EQUAL, bool_ty, &[logic, c2_u]);
        let is_l3 = b.emit_res(op::I_EQUAL, bool_ty, &[logic, c3_u]);
        let mut pass = b.emit_res(op::SELECT, bool_ty, &[is_l1, p_or, p_and]);
        pass = b.emit_res(op::SELECT, bool_ty, &[is_l2, p_ne, pass]);
        pass = b.emit_res(op::SELECT, bool_ty, &[is_l3, p_eq, pass]);

        let kill_lbl = b.id();
        let keep_lbl = b.id();
        b.branch_if(pass, keep_lbl, kill_lbl, keep_lbl);
        b.label(kill_lbl);
        b.emit(op::KILL, &[]);
        b.label(keep_lbl);
    }

    // Z-freeze & Z-texture: compute 24-bit depth and optionally write FragDepth
    let fc_val = b.load(vec4_ty, frag_coord_var);
    let fc_x = b.extract(f32_ty, fc_val, 0);
    let fc_y = b.extract(f32_ty, fc_val, 1);
    let fc_z_raw = b.extract(f32_ty, fc_val, 2);
    let c13_i = b.const_i32(13);
    let zf_ptr = b.access_chain(ptr_ubo_vec4, ubo_var, &[c13_i]);
    let zf = b.load(vec4_ty, zf_ptr);
    let zf_inv_sc = b.extract(f32_ty, zf, 3);
    let zf_active = b.emit_res(op::F_ORD_GREATER_THAN, bool_ty, &[zf_inv_sc, f0]);
    let zf_dzdx = b.extract(f32_ty, zf, 0);
    let zf_dzdy = b.extract(f32_ty, zf, 1);
    let zf_orig = b.extract(f32_ty, zf, 2);
    let zf_x = b.emit_res(op::F_MUL, f32_ty, &[fc_x, zf_inv_sc]);
    let zf_y = b.emit_res(op::F_MUL, f32_ty, &[fc_y, zf_inv_sc]);
    let zf_tx = b.emit_res(op::F_MUL, f32_ty, &[zf_x, zf_dzdx]);
    let zf_ty = b.emit_res(op::F_MUL, f32_ty, &[zf_y, zf_dzdy]);
    let zf_s0 = b.emit_res(op::F_ADD, f32_ty, &[zf_orig, zf_tx]);
    let zf_s1 = b.emit_res(op::F_ADD, f32_ty, &[zf_s0, zf_ty]);
    let zf_cl = b.glsl(f32_ty, enums::GLSL_FCLAMP, &[zf_s1, f0, f1]);
    let fc_z = b.emit_res(op::SELECT, f32_ty, &[zf_active, zf_cl, fc_z_raw]);
    let f_zmax = b.const_f32(16_777_215.0);
    let f_inv_zmax = b.const_f32(1.0 / 16_777_215.0);
    let mut final_z_f = fc_z;
    if need_ztex_depth || spec.is_none_or(|pk| pk.fog_enabled) {
        let ztex_ptr = b.access_chain(ptr_ubo_uvec4, ubo_var, &[c10_i]);
        let ztex_v = b.load(uvec4_ty, ztex_ptr);
        let ztex_bias = b.extract(u32_ty, ztex_v, 0);
        let ztex_fmt = b.extract(u32_ty, ztex_v, 1);
        let ztex_op = b.extract(u32_ty, ztex_v, 2);
        let early_z_u = b.extract(u32_ty, ztex_v, 3);

        let u_mask24 = b.const_u32(0x00FF_FFFF);

        let fc_z_clamped = b.glsl(f32_ty, enums::GLSL_FCLAMP, &[fc_z, f0, f1]);
        let fc_z_scaled = b.emit_res(op::F_MUL, f32_ty, &[fc_z_clamped, f_zmax]);
        let fc_z_round = b.emit_res(op::F_ADD, f32_ty, &[fc_z_scaled, f0_5]);
        let base_z24 = b.emit_res(op::CONVERT_F_TO_U, u32_ty, &[fc_z_round]);

        let raw_tex = b.load(vec4_ty, raw_tex_var_loc);
        let to_u8 = |b: &mut SpvBuilder, comp: u32| -> u32 {
            let v = b.extract(f32_ty, raw_tex, comp);
            let cl = b.glsl(f32_ty, enums::GLSL_FCLAMP, &[v, f0, f1]);
            let sc = b.emit_res(op::F_MUL, f32_ty, &[cl, f255]);
            let rd = b.emit_res(op::F_ADD, f32_ty, &[sc, f0_5]);
            b.emit_res(op::CONVERT_F_TO_U, u32_ty, &[rd])
        };
        let tr = to_u8(&mut b, 0);
        let tg = to_u8(&mut b, 1);
        let tb = to_u8(&mut b, 2);
        let ta = to_u8(&mut b, 3);

        let a_sh8 = b.emit_res(op::SHIFT_LEFT_LOGICAL, u32_ty, &[ta, c8_u]);
        let z_u16 = b.emit_res(op::BITWISE_OR, u32_ty, &[a_sh8, tr]);
        let r_sh16 = b.emit_res(op::SHIFT_LEFT_LOGICAL, u32_ty, &[tr, c16_u]);
        let g_sh8 = b.emit_res(op::SHIFT_LEFT_LOGICAL, u32_ty, &[tg, c8_u]);
        let rg24 = b.emit_res(op::BITWISE_OR, u32_ty, &[r_sh16, g_sh8]);
        let z_u24 = b.emit_res(op::BITWISE_OR, u32_ty, &[rg24, tb]);

        let is_u8 = b.emit_res(op::I_EQUAL, bool_ty, &[ztex_fmt, c0_u]);
        let is_u16 = b.emit_res(op::I_EQUAL, bool_ty, &[ztex_fmt, c1_u]);
        let z_sel1 = b.emit_res(op::SELECT, u32_ty, &[is_u16, z_u16, z_u24]);
        let z_tex_val = b.emit_res(op::SELECT, u32_ty, &[is_u8, ta, z_sel1]);

        let z_rep_sum = b.emit_res(op::I_ADD, u32_ty, &[ztex_bias, z_tex_val]);
        let z_add_sum = b.emit_res(op::I_ADD, u32_ty, &[z_rep_sum, base_z24]);
        let is_add = b.emit_res(op::I_EQUAL, bool_ty, &[ztex_op, c1_u]);
        let z_comb = b.emit_res(op::SELECT, u32_ty, &[is_add, z_add_sum, z_rep_sum]);
        let z_masked = b.emit_res(op::BITWISE_AND, u32_ty, &[z_comb, u_mask24]);
        let z_mod_f_raw = b.emit_res(op::CONVERT_U_TO_F, f32_ty, &[z_masked]);
        let z_mod_f = b.emit_res(op::F_MUL, f32_ty, &[z_mod_f_raw, f_inv_zmax]);

        let is_ztex = b.emit_res(op::I_NOT_EQUAL, bool_ty, &[ztex_op, c0_u]);
        final_z_f = b.emit_res(op::SELECT, f32_ty, &[is_ztex, z_mod_f, fc_z]);

        if let Some(fd_var) = frag_depth_var {
            let not_early = b.emit_res(op::I_EQUAL, bool_ty, &[early_z_u, c0_u]);
            let write_mod = b.emit_res(op::LOGICAL_AND, bool_ty, &[is_ztex, not_early]);
            let out_depth = b.emit_res(op::SELECT, f32_ty, &[write_mod, z_mod_f, fc_z]);
            b.store(fd_var, out_depth);
        }
    }

    // Fog: full Perspective (B_mag / B_shift) + Ortho + Range Adjustment + all 5 curves
    let need_fog = spec.is_none_or(|pk| pk.fog_enabled);
    if need_fog {
        let fog_type = bitfield_u32(&mut b, fog_meta, 0, 7);
        let proj_ortho = bitfield_u32(&mut b, fog_meta, 3, 1);
        let fog_on = b.emit_res(op::I_NOT_EQUAL, bool_ty, &[fog_type, c0_u]);
        let fog_lbl = b.id();
        let after_fog_lbl = b.id();
        let fog_col_loc = b.local_var(vec4_ty);
        b.store(fog_col_loc, final_col);
        b.branch_if(fog_on, fog_lbl, after_fog_lbl, after_fog_lbl);
        b.label(fog_lbl);
        {
            let z_cl = b.glsl(f32_ty, enums::GLSL_FCLAMP, &[final_z_f, f0, f1]);
            let z_scaled = b.emit_res(op::F_MUL, f32_ty, &[z_cl, f_zmax]);
            let z_round = b.emit_res(op::F_ADD, f32_ty, &[z_scaled, f0_5]);
            let z24_u = b.emit_res(op::CONVERT_F_TO_U, u32_ty, &[z_round]);

            let vf_ptr = b.access_chain(ptr_ubo_vec4, ubo_var, &[c1_i]);
            let vf = b.load(vec4_ty, vf_ptr);
            let fog_a = b.extract(f32_ty, vf, 1);
            let fog_c = b.extract(f32_ty, vf, 2);

            let fpb_ptr = b.access_chain(ptr_ubo_uvec4, ubo_var, &[c11_i]);
            let fpb = b.load(uvec4_ty, fpb_ptr);
            let b_mag = b.extract(u32_ty, fpb, 0);
            let b_shift = b.extract(u32_ty, fpb, 1);
            let range_word = b.extract(u32_ty, fpb, 2);

            // Perspective: ze = (a * 16777215.0) / float(i32(b_mag) - i32(z24 >> b_shift))
            let z_sh = b.emit_res(op::SHIFT_RIGHT_LOGICAL, u32_ty, &[z24_u, b_shift]);
            let b_mag_i = b.emit_res(op::BITCAST, i32_ty, &[b_mag]);
            let z_sh_i = b.emit_res(op::BITCAST, i32_ty, &[z_sh]);
            let denom_i = b.emit_res(op::I_SUB, i32_ty, &[b_mag_i, z_sh_i]);
            let denom_z = b.emit_res(op::I_EQUAL, bool_ty, &[denom_i, c0_i]);
            let denom_f_raw = b.emit_res(op::CONVERT_S_TO_F, f32_ty, &[denom_i]);
            let safe_denom = b.emit_res(op::SELECT, f32_ty, &[denom_z, f1, denom_f_raw]);
            let a_zmax = b.emit_res(op::F_MUL, f32_ty, &[fog_a, f_zmax]);
            let persp_div = b.emit_res(op::F_DIV, f32_ty, &[a_zmax, safe_denom]);
            let a_ge0 = b.emit_res(op::F_ORD_GREATER_THAN_EQUAL, bool_ty, &[fog_a, f0]);
            let persp_zero = b.emit_res(op::SELECT, f32_ty, &[a_ge0, f1, f0]);
            let ze_persp = b.emit_res(op::SELECT, f32_ty, &[denom_z, persp_zero, persp_div]);

            let ze_ortho = b.emit_res(op::F_MUL, f32_ty, &[fog_a, z_cl]);
            let is_ortho = b.emit_res(op::I_NOT_EQUAL, bool_ty, &[proj_ortho, c0_u]);
            let mut ze = b.emit_res(op::SELECT, f32_ty, &[is_ortho, ze_ortho, ze_persp]);

            // Optional Fog Range Adjustment (FOG_RANGE 0xE8..0xED)
            let range_en = bitfield_u32(&mut b, range_word, 0, 1);
            let do_range = b.emit_res(op::I_NOT_EQUAL, bool_ty, &[range_en, c0_u]);
            let range_lbl = b.id();
            let after_range_lbl = b.id();
            let ze_var = b.local_var(f32_ty);
            b.store(ze_var, ze);
            b.branch_if(do_range, range_lbl, after_range_lbl, after_range_lbl);
            b.label(range_lbl);
            {
                let p_rk0 = b.access_chain(ptr_ubo_vec4, ubo_var, &[c12_i, c0_i]);
                let rk0 = b.load(vec4_ty, p_rk0);
                let p_rk1 = b.access_chain(ptr_ubo_vec4, ubo_var, &[c12_i, c1_i]);
                let rk1 = b.load(vec4_ty, p_rk1);
                let p_rk2 = b.access_chain(ptr_ubo_vec4, ubo_var, &[c12_i, c2_i]);
                let rk2 = b.load(vec4_ty, p_rk2);
                let inv_vp_wd = b.extract(f32_ty, rk2, 2);
                let inv_scale = b.extract(f32_ty, rk2, 3);

                let center_biased = bitfield_u32(&mut b, range_word, 1, 0xFFFF);
                let center_u_f = b.emit_res(op::CONVERT_U_TO_F, f32_ty, &[center_biased]);
                let f512 = b.const_f32(512.0);
                let center_f = b.emit_res(op::F_SUB, f32_ty, &[center_u_f, f512]);
                let x_1x = b.emit_res(op::F_MUL, f32_ty, &[fc_x, inv_scale]);
                let dx = b.emit_res(op::F_SUB, f32_ty, &[x_1x, center_f]);
                let offset = b.emit_res(op::F_MUL, f32_ty, &[dx, inv_vp_wd]);
                let abs_off = b.glsl(f32_ty, enums::GLSL_FABS, &[offset]);
                let f9 = b.const_f32(9.0);
                let abs_off_9 = b.emit_res(op::F_MUL, f32_ty, &[abs_off, f9]);
                let fi_raw = b.emit_res(op::F_SUB, f32_ty, &[f9, abs_off_9]);
                let fi = b.glsl(f32_ty, enums::GLSL_FCLAMP, &[fi_raw, f0, f9]);
                let lo_u_raw = b.emit_res(op::CONVERT_F_TO_U, u32_ty, &[fi]);
                let lo_u = b.glsl(u32_ty, enums::GLSL_UCLAMP, &[lo_u_raw, c0_u, c8_u]);
                let hi_u = b.emit_res(op::I_ADD, u32_ty, &[lo_u, c1_u]);

                let ks = [
                    b.extract(f32_ty, rk0, 0),
                    b.extract(f32_ty, rk0, 1),
                    b.extract(f32_ty, rk0, 2),
                    b.extract(f32_ty, rk0, 3),
                    b.extract(f32_ty, rk1, 0),
                    b.extract(f32_ty, rk1, 1),
                    b.extract(f32_ty, rk1, 2),
                    b.extract(f32_ty, rk1, 3),
                    b.extract(f32_ty, rk2, 0),
                    b.extract(f32_ty, rk2, 1),
                ];
                let pick_k = |b: &mut SpvBuilder, idx_u: u32| -> u32 {
                    let mut cur = ks[9];
                    for (i, &kv) in ks.iter().enumerate().take(9) {
                        let ci = b.const_u32(i as u32);
                        let eq = b.emit_res(op::I_EQUAL, bool_ty, &[idx_u, ci]);
                        cur = b.emit_res(op::SELECT, f32_ty, &[eq, kv, cur]);
                    }
                    cur
                };
                let k_lo = pick_k(&mut b, lo_u);
                let k_hi = pick_k(&mut b, hi_u);
                let hi_f = b.emit_res(op::CONVERT_U_TO_F, f32_ty, &[hi_u]);
                let frac = b.emit_res(op::F_SUB, f32_ty, &[hi_f, fi]);
                let one_m_frac = b.emit_res(op::F_SUB, f32_ty, &[f1, frac]);
                let k_lo_f = b.emit_res(op::F_MUL, f32_ty, &[k_lo, frac]);
                let k_hi_f = b.emit_res(op::F_MUL, f32_ty, &[k_hi, one_m_frac]);
                let k = b.emit_res(op::F_ADD, f32_ty, &[k_lo_f, k_hi_f]);
                let k_nz = b.emit_res(op::F_ORD_NOT_EQUAL, bool_ty, &[k, f0]);
                let safe_k = b.emit_res(op::SELECT, f32_ty, &[k_nz, k, f1]);
                let o2 = b.emit_res(op::F_MUL, f32_ty, &[offset, offset]);
                let k2 = b.emit_res(op::F_MUL, f32_ty, &[safe_k, safe_k]);
                let o2_k2 = b.emit_res(op::F_ADD, f32_ty, &[o2, k2]);
                let rad = b.glsl(f32_ty, enums::GLSL_SQRT, &[o2_k2]);
                let ratio = b.emit_res(op::F_DIV, f32_ty, &[rad, safe_k]);
                let cur_ze = b.load(f32_ty, ze_var);
                let adj = b.emit_res(op::F_MUL, f32_ty, &[cur_ze, ratio]);
                let out_ze = b.emit_res(op::SELECT, f32_ty, &[k_nz, adj, cur_ze]);
                b.store(ze_var, out_ze);
                b.emit(op::BRANCH, &[after_range_lbl]);
            }
            b.label(after_range_lbl);
            ze = b.load(f32_ty, ze_var);

            let ze_sub = b.emit_res(op::F_SUB, f32_ty, &[ze, fog_c]);
            let fog_lin = b.glsl(f32_ty, enums::GLSL_FCLAMP, &[ze_sub, f0, f1]);

            // Curves: 2 = Lin, 4 = Exp, 5 = Exp2, 6 = BackExp, 7 = BackExp2
            let exp_arg = b.emit_res(op::F_MUL, f32_ty, &[fneg8, fog_lin]);
            let exp_pow = b.glsl(f32_ty, enums::GLSL_EXP2, &[exp_arg]);
            let fog_exp = b.emit_res(op::F_SUB, f32_ty, &[f1, exp_pow]);
            let lin2 = b.emit_res(op::F_MUL, f32_ty, &[fog_lin, fog_lin]);
            let exp2_arg = b.emit_res(op::F_MUL, f32_ty, &[fneg8, lin2]);
            let exp2_pow = b.glsl(f32_ty, enums::GLSL_EXP2, &[exp2_arg]);
            let fog_exp2 = b.emit_res(op::F_SUB, f32_ty, &[f1, exp2_pow]);
            let inv_lin = b.emit_res(op::F_SUB, f32_ty, &[f1, fog_lin]);
            let bexp_arg = b.emit_res(op::F_MUL, f32_ty, &[fneg8, inv_lin]);
            let fog_bexp = b.glsl(f32_ty, enums::GLSL_EXP2, &[bexp_arg]);
            let inv2 = b.emit_res(op::F_MUL, f32_ty, &[inv_lin, inv_lin]);
            let bexp2_arg = b.emit_res(op::F_MUL, f32_ty, &[fneg8, inv2]);
            let fog_bexp2 = b.glsl(f32_ty, enums::GLSL_EXP2, &[bexp2_arg]);

            let is_f4 = b.emit_res(op::I_EQUAL, bool_ty, &[fog_type, c4_u]);
            let is_f5 = b.emit_res(op::I_EQUAL, bool_ty, &[fog_type, c5_u]);
            let is_f6 = b.emit_res(op::I_EQUAL, bool_ty, &[fog_type, c6_u]);
            let is_f7 = b.emit_res(op::I_EQUAL, bool_ty, &[fog_type, c7_u]);
            let mut fog_f = b.emit_res(op::SELECT, f32_ty, &[is_f4, fog_exp, fog_lin]);
            fog_f = b.emit_res(op::SELECT, f32_ty, &[is_f5, fog_exp2, fog_f]);
            fog_f = b.emit_res(op::SELECT, f32_ty, &[is_f6, fog_bexp, fog_f]);
            fog_f = b.emit_res(op::SELECT, f32_ty, &[is_f7, fog_bexp2, fog_f]);

            let fcol_ptr = b.access_chain(ptr_ubo_vec4, ubo_var, &[c2_i]);
            let fcol = b.load(vec4_ty, fcol_ptr);
            let cur = b.load(vec4_ty, fog_col_loc);
            let cur_rgb = b.emit_res(op::VECTOR_SHUFFLE, vec3_ty, &[cur, cur, 0, 1, 2]);
            let fcol_rgb = b.emit_res(op::VECTOR_SHUFFLE, vec3_ty, &[fcol, fcol, 0, 1, 2]);
            let fog_v3 = b.construct(vec3_ty, &[fog_f, fog_f, fog_f]);
            let mixed = b.glsl(vec3_ty, enums::GLSL_FMIX, &[cur_rgb, fcol_rgb, fog_v3]);
            let mr = b.extract(f32_ty, mixed, 0);
            let mg = b.extract(f32_ty, mixed, 1);
            let mb = b.extract(f32_ty, mixed, 2);
            let ca = b.extract(f32_ty, cur, 3);
            let out_f = b.construct(vec4_ty, &[mr, mg, mb, ca]);
            b.store(fog_col_loc, out_f);
            b.emit(op::BRANCH, &[after_fog_lbl]);
        }
        b.label(after_fog_lbl);
        final_col = b.load(vec4_ty, fog_col_loc);
    }

    // BPMEM_DSTALPHA (0x42): constant destination alpha override (after alpha test & fog)
    if let Some(oc1) = out_col1 {
        let p_fc = b.access_chain(ptr_ubo_vec4, ubo_var, &[c2_i]);
        let fcol = b.load(vec4_ty, p_fc);
        let dst_a = b.extract(f32_ty, fcol, 3);
        let fr = b.extract(f32_ty, final_col, 0);
        let fg = b.extract(f32_ty, final_col, 1);
        let fb = b.extract(f32_ty, final_col, 2);
        let col0_dst = b.construct(vec4_ty, &[fr, fg, fb, dst_a]);
        b.store(out_col, col0_dst);
        b.store(oc1, final_col);
    } else if spec.is_none_or(|pk| pk.dst_alpha_enable) {
        let p_fpb = b.access_chain(ptr_ubo_uvec4, ubo_var, &[c11_i]);
        let fpb = b.load(uvec4_ty, p_fpb);
        let da_en = b.extract(u32_ty, fpb, 3);
        let do_da = b.emit_res(op::I_NOT_EQUAL, bool_ty, &[da_en, c0_u]);
        let p_fc = b.access_chain(ptr_ubo_vec4, ubo_var, &[c2_i]);
        let fcol = b.load(vec4_ty, p_fc);
        let dst_a = b.extract(f32_ty, fcol, 3);
        let fr = b.extract(f32_ty, final_col, 0);
        let fg = b.extract(f32_ty, final_col, 1);
        let fb = b.extract(f32_ty, final_col, 2);
        let fa = b.extract(f32_ty, final_col, 3);
        let out_a = b.emit_res(op::SELECT, f32_ty, &[do_da, dst_a, fa]);
        let col_out = b.construct(vec4_ty, &[fr, fg, fb, out_a]);
        b.store(out_col, col_out);
    } else {
        b.store(out_col, final_col);
    }

    let mut iface = vec![in_c0, in_c1, frag_coord_var, out_col];
    if let Some(oc1) = out_col1 {
        iface.push(oc1);
    }
    if let Some(fd_var) = frag_depth_var {
        iface.push(fd_var);
    }
    iface.extend_from_slice(&in_uvs);
    b.entry_point(enums::EXEC_FRAGMENT, main_id, "main", &iface);
    b.exec_mode(main_id, enums::MODE_ORIGIN_UPPER_LEFT, &[]);
    if frag_depth_var.is_some() {
        b.exec_mode(main_id, enums::MODE_DEPTH_REPLACING, &[]);
    }
    b.finish()
}

/// Emits Flipper TEV Color Compare Mode (`c_bias == 3`: `R8`, `GR16`, `BGR24`, `RGB8`).
#[allow(clippy::too_many_arguments)]
fn emit_color_compare(
    b: &mut SpvBuilder,
    ca_u: [u32; 3],
    cb_u: [u32; 3],
    vc: u32,
    vd: u32,
    c_op: u32,
    c_scale: u32,
    c1_u: u32,
    c2_u: u32,
    c3_u: u32,
    c8_u: u32,
    c16_u: u32,
    f0: u32,
) -> u32 {
    let u32_ty = b.ty_u32();
    let f32_ty = b.ty_f32();
    let bool_ty = b.ty_bool();
    let vec3_ty = b.ty_vec3();

    let is_eq = b.emit_res(op::I_EQUAL, bool_ty, &[c_op, c1_u]);
    let m1 = b.emit_res(op::I_EQUAL, bool_ty, &[c_scale, c1_u]);
    let m2 = b.emit_res(op::I_EQUAL, bool_ty, &[c_scale, c2_u]);
    let m3 = b.emit_res(op::I_EQUAL, bool_ty, &[c_scale, c3_u]);

    let ag_sh = b.emit_res(op::SHIFT_LEFT_LOGICAL, u32_ty, &[ca_u[1], c8_u]);
    let a_gr = b.emit_res(op::BITWISE_OR, u32_ty, &[ag_sh, ca_u[0]]);
    let bg_sh = b.emit_res(op::SHIFT_LEFT_LOGICAL, u32_ty, &[cb_u[1], c8_u]);
    let b_gr = b.emit_res(op::BITWISE_OR, u32_ty, &[bg_sh, cb_u[0]]);
    let ab_sh = b.emit_res(op::SHIFT_LEFT_LOGICAL, u32_ty, &[ca_u[2], c16_u]);
    let a_bgr = b.emit_res(op::BITWISE_OR, u32_ty, &[ab_sh, a_gr]);
    let bb_sh = b.emit_res(op::SHIFT_LEFT_LOGICAL, u32_ty, &[cb_u[2], c16_u]);
    let b_bgr = b.emit_res(op::BITWISE_OR, u32_ty, &[bb_sh, b_gr]);

    let mut out = [0u32; 3];
    for ch in 0..3 {
        let mut lhs = b.emit_res(op::SELECT, u32_ty, &[m1, a_gr, ca_u[0]]);
        lhs = b.emit_res(op::SELECT, u32_ty, &[m2, a_bgr, lhs]);
        lhs = b.emit_res(op::SELECT, u32_ty, &[m3, ca_u[ch], lhs]);

        let mut rhs = b.emit_res(op::SELECT, u32_ty, &[m1, b_gr, cb_u[0]]);
        rhs = b.emit_res(op::SELECT, u32_ty, &[m2, b_bgr, rhs]);
        rhs = b.emit_res(op::SELECT, u32_ty, &[m3, cb_u[ch], rhs]);

        let gt = b.emit_res(op::U_GREATER_THAN, bool_ty, &[lhs, rhs]);
        let eq = b.emit_res(op::I_EQUAL, bool_ty, &[lhs, rhs]);
        let cond = b.emit_res(op::SELECT, bool_ty, &[is_eq, eq, gt]);

        let c_ch = b.extract(f32_ty, vc, ch as u32);
        let d_ch = b.extract(f32_ty, vd, ch as u32);
        let add_v = b.emit_res(op::SELECT, f32_ty, &[cond, c_ch, f0]);
        out[ch] = b.emit_res(op::F_ADD, f32_ty, &[d_ch, add_v]);
    }
    b.construct(vec3_ty, &out)
}

/// Emits Flipper TEV Alpha Compare Mode (`a_bias == 3`: `R8`, `GR16`, `BGR24`, `A8`).
#[allow(clippy::too_many_arguments)]
fn emit_alpha_compare(
    b: &mut SpvBuilder,
    ca_u: [u32; 3],
    cb_u: [u32; 3],
    aa_u: u32,
    ab_u: u32,
    ac_v: u32,
    ad: u32,
    a_op: u32,
    a_scale: u32,
    c1_u: u32,
    c2_u: u32,
    c3_u: u32,
    c8_u: u32,
    c16_u: u32,
    f0: u32,
) -> u32 {
    let u32_ty = b.ty_u32();
    let f32_ty = b.ty_f32();
    let bool_ty = b.ty_bool();

    let is_eq = b.emit_res(op::I_EQUAL, bool_ty, &[a_op, c1_u]);
    let m1 = b.emit_res(op::I_EQUAL, bool_ty, &[a_scale, c1_u]);
    let m2 = b.emit_res(op::I_EQUAL, bool_ty, &[a_scale, c2_u]);
    let m3 = b.emit_res(op::I_EQUAL, bool_ty, &[a_scale, c3_u]);

    let ag_sh = b.emit_res(op::SHIFT_LEFT_LOGICAL, u32_ty, &[ca_u[1], c8_u]);
    let a_gr = b.emit_res(op::BITWISE_OR, u32_ty, &[ag_sh, ca_u[0]]);
    let bg_sh = b.emit_res(op::SHIFT_LEFT_LOGICAL, u32_ty, &[cb_u[1], c8_u]);
    let b_gr = b.emit_res(op::BITWISE_OR, u32_ty, &[bg_sh, cb_u[0]]);
    let ab_sh = b.emit_res(op::SHIFT_LEFT_LOGICAL, u32_ty, &[ca_u[2], c16_u]);
    let a_bgr = b.emit_res(op::BITWISE_OR, u32_ty, &[ab_sh, a_gr]);
    let bb_sh = b.emit_res(op::SHIFT_LEFT_LOGICAL, u32_ty, &[cb_u[2], c16_u]);
    let b_bgr = b.emit_res(op::BITWISE_OR, u32_ty, &[bb_sh, b_gr]);

    let mut lhs = b.emit_res(op::SELECT, u32_ty, &[m1, a_gr, ca_u[0]]);
    lhs = b.emit_res(op::SELECT, u32_ty, &[m2, a_bgr, lhs]);
    lhs = b.emit_res(op::SELECT, u32_ty, &[m3, aa_u, lhs]);

    let mut rhs = b.emit_res(op::SELECT, u32_ty, &[m1, b_gr, cb_u[0]]);
    rhs = b.emit_res(op::SELECT, u32_ty, &[m2, b_bgr, rhs]);
    rhs = b.emit_res(op::SELECT, u32_ty, &[m3, ab_u, rhs]);

    let gt = b.emit_res(op::U_GREATER_THAN, bool_ty, &[lhs, rhs]);
    let eq = b.emit_res(op::I_EQUAL, bool_ty, &[lhs, rhs]);
    let cond = b.emit_res(op::SELECT, bool_ty, &[is_eq, eq, gt]);
    let add_v = b.emit_res(op::SELECT, f32_ty, &[cond, ac_v, f0]);
    b.emit_res(op::F_ADD, f32_ty, &[ad, add_v])
}

/// Emits the direct GPU image-to-image EFB-to-Texture conversion compute SPIR-V 1.3
/// shader (`local_size = (8, 8, 1)`, Dolphin `TextureConversionShader` style).
///
/// Fetches directly from hardware-tiled `efb_color` (`binding = 1`) or `efb_depth`
/// (`binding = 2`) via `OpImageFetch` and writes directly into the destination
/// `rgba8` GPU texture (`binding = 3`) via `OpImageWrite`, eliminating intermediate
/// linear staging buffers while preserving exact alpha, channel swizzles, intensity
/// YUV, half-scale 2x2 box averaging, and Z24 depth formats.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn build_efb_copy_tex_spirv() -> Vec<u32> {
    let mut b = SpvBuilder::new();
    let u32_ty = b.ty_u32();
    let i32_ty = b.ty_i32();
    let f32_ty = b.ty_f32();
    let bool_ty = b.ty_bool();
    let ivec2_ty = b.ty_ivec2();
    let vec4_ty = b.ty_vec4();
    let uvec3_ty = b.ty_uvec3();
    let uvec4_ty = b.ty_uvec4();

    // EfbCopyParams UBO (binding 0): src_rect + dst_rect + flags
    let ubo_ty = b.ty_struct(&[uvec4_ty, uvec4_ty, uvec4_ty]);
    b.decorate(ubo_ty, enums::DEC_BLOCK, &[]);
    b.member_decorate(ubo_ty, 0, enums::DEC_OFFSET, &[0]);
    b.member_decorate(ubo_ty, 1, enums::DEC_OFFSET, &[16]);
    b.member_decorate(ubo_ty, 2, enums::DEC_OFFSET, &[32]);
    let ubo_var = b.global_var(enums::SC_UNIFORM, ubo_ty);
    b.decorate(ubo_var, enums::DEC_DESCRIPTOR_SET, &[0]);
    b.decorate(ubo_var, enums::DEC_BINDING, &[0]);

    let img_sampled_ty = b.ty_image_2d_sampled();
    let img_storage_ty = b.ty_image_2d_storage_rgba8();

    let efb_color_var = b.global_var(enums::SC_UNIFORM_CONSTANT, img_sampled_ty);
    b.decorate(efb_color_var, enums::DEC_DESCRIPTOR_SET, &[0]);
    b.decorate(efb_color_var, enums::DEC_BINDING, &[1]);

    let efb_depth_var = b.global_var(enums::SC_UNIFORM_CONSTANT, img_sampled_ty);
    b.decorate(efb_depth_var, enums::DEC_DESCRIPTOR_SET, &[0]);
    b.decorate(efb_depth_var, enums::DEC_BINDING, &[2]);

    let dst_img_var = b.global_var(enums::SC_UNIFORM_CONSTANT, img_storage_ty);
    b.decorate(dst_img_var, enums::DEC_DESCRIPTOR_SET, &[0]);
    b.decorate(dst_img_var, enums::DEC_BINDING, &[3]);
    b.decorate(dst_img_var, enums::DEC_NON_READABLE, &[]);

    let gid_var = b.global_var(enums::SC_INPUT, uvec3_ty);
    b.decorate(gid_var, enums::DEC_BUILT_IN, &[enums::BUILTIN_GLOBAL_INVOCATION_ID]);

    let c0_i = b.const_i32(0);
    let c1_i = b.const_i32(1);
    let c2_i = b.const_i32(2);
    let c0_u = b.const_u32(0);
    let c1_u = b.const_u32(1);
    let c2_u = b.const_u32(2);
    let c3_u = b.const_u32(3);
    let c4_u = b.const_u32(4);
    let c5_u = b.const_u32(5);
    let c6_u = b.const_u32(6);
    let c7_u = b.const_u32(7);
    let c8_u = b.const_u32(8);
    let c9_u = b.const_u32(9);
    let c10_u = b.const_u32(10);
    let c11_u = b.const_u32(11);
    let c12_u = b.const_u32(12);
    let c255_u = b.const_u32(255);
    let f0 = b.const_f32(0.0);
    let f0_5 = b.const_f32(0.5);
    let f1 = b.const_f32(1.0);
    let f255 = b.const_f32(255.0);
    let f_inv255 = b.const_f32(1.0 / 255.0);
    let f_zmax = b.const_f32(16_777_215.0);

    let ptr_ubo_uvec4 = b.ty_ptr(enums::SC_UNIFORM, uvec4_ty);

    let main_id = b.begin_main();
    let var_r = b.local_var(u32_ty);
    let var_g = b.local_var(u32_ty);
    let var_b = b.local_var(u32_ty);
    let var_a = b.local_var(u32_ty);

    let gid = b.load(uvec3_ty, gid_var);
    let gx = b.extract(u32_ty, gid, 0);
    let gy = b.extract(u32_ty, gid, 1);

    let p_src = b.access_chain(ptr_ubo_uvec4, ubo_var, &[c0_i]);
    let src_rect = b.load(uvec4_ty, p_src);
    let src_x = b.extract(u32_ty, src_rect, 0);
    let src_y = b.extract(u32_ty, src_rect, 1);
    let src_w = b.extract(u32_ty, src_rect, 2);
    let src_h = b.extract(u32_ty, src_rect, 3);

    let p_dst = b.access_chain(ptr_ubo_uvec4, ubo_var, &[c1_i]);
    let dst_rect = b.load(uvec4_ty, p_dst);
    let dst_w = b.extract(u32_ty, dst_rect, 0);
    let dst_h = b.extract(u32_ty, dst_rect, 1);
    let dst_y_px = b.extract(u32_ty, dst_rect, 2);

    let in_x = b.emit_res(op::U_LESS_THAN, bool_ty, &[gx, dst_w]);
    let in_y = b.emit_res(op::U_LESS_THAN, bool_ty, &[gy, dst_h]);
    let in_bounds = b.emit_res(op::LOGICAL_AND, bool_ty, &[in_x, in_y]);

    let body_lbl = b.id();
    let done_lbl = b.id();
    b.branch_if(in_bounds, body_lbl, done_lbl, done_lbl);
    b.label(body_lbl);

    let p_flags = b.access_chain(ptr_ubo_uvec4, ubo_var, &[c2_i]);
    let flags = b.load(uvec4_ty, p_flags);
    let fmt = b.extract(u32_ty, flags, 0);
    let half_scale = b.extract(u32_ty, flags, 1);
    let int_yuv = b.extract(u32_ty, flags, 2);
    let mode_bits = b.extract(u32_ty, flags, 3);
    let is_depth = bitfield_u32(&mut b, mode_bits, 0, 1);
    let efb_has_alpha = bitfield_u32(&mut b, mode_bits, 1, 1);

    let max_x = b.emit_res(op::I_SUB, u32_ty, &[src_w, c1_u]);
    let max_y = b.emit_res(op::I_SUB, u32_ty, &[src_h, c1_u]);
    let do_half = b.emit_res(op::I_NOT_EQUAL, bool_ty, &[half_scale, c0_u]);
    let gx2 = b.emit_res(op::SHIFT_LEFT_LOGICAL, u32_ty, &[gx, c1_u]);
    let gy2 = b.emit_res(op::SHIFT_LEFT_LOGICAL, u32_ty, &[gy, c1_u]);
    let sx0_raw = b.emit_res(op::SELECT, u32_ty, &[do_half, gx2, gx]);
    let sy0_raw = b.emit_res(op::SELECT, u32_ty, &[do_half, gy2, gy]);
    let sx0 = b.glsl(u32_ty, enums::GLSL_UCLAMP, &[sx0_raw, c0_u, max_x]);
    let sy0 = b.glsl(u32_ty, enums::GLSL_UCLAMP, &[sy0_raw, c0_u, max_y]);
    let sx0_p1 = b.emit_res(op::I_ADD, u32_ty, &[sx0, c1_u]);
    let sx1 = b.glsl(u32_ty, enums::GLSL_UCLAMP, &[sx0_p1, c0_u, max_x]);
    let sy0_p1 = b.emit_res(op::I_ADD, u32_ty, &[sy0, c1_u]);
    let sy1 = b.glsl(u32_ty, enums::GLSL_UCLAMP, &[sy0_p1, c0_u, max_y]);

    let make_coord = |b: &mut SpvBuilder, ox: u32, oy: u32| -> u32 {
        let ax = b.emit_res(op::I_ADD, u32_ty, &[src_x, ox]);
        let ay = b.emit_res(op::I_ADD, u32_ty, &[src_y, oy]);
        let ix = b.emit_res(op::BITCAST, i32_ty, &[ax]);
        let iy = b.emit_res(op::BITCAST, i32_ty, &[ay]);
        b.emit_res(op::COMPOSITE_CONSTRUCT, ivec2_ty, &[ix, iy])
    };
    let c00 = make_coord(&mut b, sx0, sy0);
    let c10 = make_coord(&mut b, sx1, sy0);
    let c01 = make_coord(&mut b, sx0, sy1);
    let c11 = make_coord(&mut b, sx1, sy1);

    let depth_flag = b.emit_res(op::I_NOT_EQUAL, bool_ty, &[is_depth, c0_u]);
    let has_a_flag = b.emit_res(op::I_NOT_EQUAL, bool_ty, &[efb_has_alpha, c0_u]);

    // Uniform branch so color copies never touch `efb_depth` and depth copies never touch `efb_color`.
    let depth_lbl = b.id();
    let color_lbl = b.id();
    let sampled_merge = b.id();
    b.branch_if(depth_flag, depth_lbl, color_lbl, sampled_merge);

    // Depth path: OpImageFetch from `efb_depth` (D32_SFLOAT) -> Z24 [hi, mid, lo, 255].
    b.label(depth_lbl);
    let img_d = b.load(img_sampled_ty, efb_depth_var);
    let fetch_depth = |b: &mut SpvBuilder, coord: u32| -> [u32; 4] {
        let dv = b.emit_res(op::IMAGE_FETCH, vec4_ty, &[img_d, coord, enums::IMG_OP_LOD, c0_i]);
        let df = b.extract(f32_ty, dv, 0);
        let cl = b.glsl(f32_ty, enums::GLSL_FCLAMP, &[df, f0, f1]);
        let sc = b.emit_res(op::F_MUL, f32_ty, &[cl, f_zmax]);
        let rd = b.emit_res(op::F_ADD, f32_ty, &[sc, f0_5]);
        let z24 = b.emit_res(op::CONVERT_F_TO_U, u32_ty, &[rd]);
        let r = bitfield_u32(b, z24, 16, 0xFF);
        let g = bitfield_u32(b, z24, 8, 0xFF);
        let bl = bitfield_u32(b, z24, 0, 0xFF);
        [r, g, bl, c255_u]
    };
    let dp00 = fetch_depth(&mut b, c00);
    let d_half_lbl = b.id();
    let d_full_lbl = b.id();
    let d_done_lbl = b.id();
    b.branch_if(do_half, d_half_lbl, d_full_lbl, d_done_lbl);
    b.label(d_half_lbl);
    let dp10 = fetch_depth(&mut b, c10);
    let dp01 = fetch_depth(&mut b, c01);
    let dp11 = fetch_depth(&mut b, c11);
    let dvars = [var_r, var_g, var_b, var_a];
    for i in 0..4 {
        let s0 = b.emit_res(op::I_ADD, u32_ty, &[dp00[i], dp10[i]]);
        let s1 = b.emit_res(op::I_ADD, u32_ty, &[dp01[i], dp11[i]]);
        let sum = b.emit_res(op::I_ADD, u32_ty, &[s0, s1]);
        let avg = b.emit_res(op::SHIFT_RIGHT_LOGICAL, u32_ty, &[sum, c2_u]);
        b.store(dvars[i], avg);
    }
    b.emit(op::BRANCH, &[d_done_lbl]);
    b.label(d_full_lbl);
    for i in 0..4 {
        b.store(dvars[i], dp00[i]);
    }
    b.emit(op::BRANCH, &[d_done_lbl]);
    b.label(d_done_lbl);
    b.emit(op::BRANCH, &[sampled_merge]);

    // Color path: OpImageFetch from `efb_color` (R8G8B8A8_UNORM) -> exact 0..255 channels.
    b.label(color_lbl);
    let img_c = b.load(img_sampled_ty, efb_color_var);
    let fetch_color = |b: &mut SpvBuilder, coord: u32| -> [u32; 4] {
        let cv = b.emit_res(op::IMAGE_FETCH, vec4_ty, &[img_c, coord, enums::IMG_OP_LOD, c0_i]);
        let to_u8 = |b: &mut SpvBuilder, idx: u32| -> u32 {
            let f = b.extract(f32_ty, cv, idx);
            let cl = b.glsl(f32_ty, enums::GLSL_FCLAMP, &[f, f0, f1]);
            let sc = b.emit_res(op::F_MUL, f32_ty, &[cl, f255]);
            let rd = b.emit_res(op::F_ADD, f32_ty, &[sc, f0_5]);
            b.emit_res(op::CONVERT_F_TO_U, u32_ty, &[rd])
        };
        let cr = to_u8(b, 0);
        let cg = to_u8(b, 1);
        let cb = to_u8(b, 2);
        let ca_raw = to_u8(b, 3);
        let ca = b.emit_res(op::SELECT, u32_ty, &[has_a_flag, ca_raw, c255_u]);
        [cr, cg, cb, ca]
    };
    let cp00 = fetch_color(&mut b, c00);
    let c_half_lbl = b.id();
    let c_full_lbl = b.id();
    let c_done_lbl = b.id();
    b.branch_if(do_half, c_half_lbl, c_full_lbl, c_done_lbl);
    b.label(c_half_lbl);
    let cp10 = fetch_color(&mut b, c10);
    let cp01 = fetch_color(&mut b, c01);
    let cp11 = fetch_color(&mut b, c11);
    for i in 0..4 {
        let s0 = b.emit_res(op::I_ADD, u32_ty, &[cp00[i], cp10[i]]);
        let s1 = b.emit_res(op::I_ADD, u32_ty, &[cp01[i], cp11[i]]);
        let sum = b.emit_res(op::I_ADD, u32_ty, &[s0, s1]);
        let avg = b.emit_res(op::SHIFT_RIGHT_LOGICAL, u32_ty, &[sum, c2_u]);
        b.store(dvars[i], avg);
    }
    b.emit(op::BRANCH, &[c_done_lbl]);
    b.label(c_full_lbl);
    for i in 0..4 {
        b.store(dvars[i], cp00[i]);
    }
    b.emit(op::BRANCH, &[c_done_lbl]);
    b.label(c_done_lbl);
    b.emit(op::BRANCH, &[sampled_merge]);

    b.label(sampled_merge);
    let r = b.load(u32_ty, var_r);
    let g = b.load(u32_ty, var_g);
    let bl = b.load(u32_ty, var_b);
    let a = b.load(u32_ty, var_a);

    // BT.601 intensity Y = (4096 + 66*R + 129*G + 25*B) >> 8
    let c66 = b.const_u32(66);
    let c129 = b.const_u32(129);
    let c25 = b.const_u32(25);
    let c4096 = b.const_u32(4096);
    let y_r = b.emit_res(op::I_MUL, u32_ty, &[r, c66]);
    let y_g = b.emit_res(op::I_MUL, u32_ty, &[g, c129]);
    let y_b = b.emit_res(op::I_MUL, u32_ty, &[bl, c25]);
    let y_s0 = b.emit_res(op::I_ADD, u32_ty, &[c4096, y_r]);
    let y_s1 = b.emit_res(op::I_ADD, u32_ty, &[y_g, y_b]);
    let y_sum = b.emit_res(op::I_ADD, u32_ty, &[y_s0, y_s1]);
    let y_val = b.emit_res(op::SHIFT_RIGHT_LOGICAL, u32_ty, &[y_sum, c8_u]);
    let use_yuv = b.emit_res(op::I_NOT_EQUAL, bool_ty, &[int_yuv, c0_u]);
    let ri = b.emit_res(op::SELECT, u32_ty, &[use_yuv, y_val, r]);

    // Quantized 4-bit helper for R4/RA4: (v & 0xF0) | (v >> 4)
    let mask_f0 = b.const_u32(0xF0);
    let q4 = |b: &mut SpvBuilder, v: u32| -> u32 {
        let hi = b.emit_res(op::BITWISE_AND, u32_ty, &[v, mask_f0]);
        let lo = b.emit_res(op::SHIFT_RIGHT_LOGICAL, u32_ty, &[v, c4_u]);
        b.emit_res(op::BITWISE_OR, u32_ty, &[hi, lo])
    };
    let ri4 = q4(&mut b, ri);
    let a4 = q4(&mut b, a);

    // Format swizzles matching Flipper EfbCopyFormat when sampled back as a texture.
    let cases: [(u32, [u32; 4]); 13] = [
        (c0_u, [ri4, ri4, ri4, ri4]),
        (c1_u, [ri, ri, ri, ri]),
        (c2_u, [ri4, ri4, ri4, a4]),
        (c3_u, [ri, ri, ri, a]),
        (c4_u, [r, g, bl, c255_u]),
        (c5_u, [r, g, bl, a]),
        (c6_u, [r, g, bl, a]),
        (c7_u, [a, a, a, a]),
        (c8_u, [ri, ri, ri, ri]),
        (c9_u, [g, g, g, g]),
        (c10_u, [bl, bl, bl, bl]),
        (c11_u, [r, r, r, g]),
        (c12_u, [g, g, g, bl]),
    ];
    let mut out_ch = [r, g, bl, a];
    for (cf, vals) in cases {
        let eq = b.emit_res(op::I_EQUAL, bool_ty, &[fmt, cf]);
        for i in 0..4 {
            out_ch[i] = b.emit_res(op::SELECT, u32_ty, &[eq, vals[i], out_ch[i]]);
        }
    }

    let mut out_f = [0u32; 4];
    for i in 0..4 {
        let fv = b.emit_res(op::CONVERT_U_TO_F, f32_ty, &[out_ch[i]]);
        out_f[i] = b.emit_res(op::F_MUL, f32_ty, &[fv, f_inv255]);
    }
    let out_vec = b.emit_res(op::COMPOSITE_CONSTRUCT, vec4_ty, &out_f);

    let dst_y = b.emit_res(op::I_ADD, u32_ty, &[gy, dst_y_px]);
    let dst_ix = b.emit_res(op::BITCAST, i32_ty, &[gx]);
    let dst_iy = b.emit_res(op::BITCAST, i32_ty, &[dst_y]);
    let dst_coord = b.emit_res(op::COMPOSITE_CONSTRUCT, ivec2_ty, &[dst_ix, dst_iy]);
    let img_dst = b.load(img_storage_ty, dst_img_var);
    b.emit(op::IMAGE_WRITE, &[img_dst, dst_coord, out_vec]);

    b.emit(op::BRANCH, &[done_lbl]);
    b.label(done_lbl);

    b.entry_point(enums::EXEC_GL_COMPUTE, main_id, "main", &[gid_var]);
    b.exec_mode(main_id, enums::MODE_LOCAL_SIZE, &[8, 8, 1]);
    b.finish()
}

/// Emits the post-process FXAA compute SPIR-V 1.3 shader (`local_size = (8, 8, 1)`).
#[must_use]
pub fn build_fxaa_compute_spirv() -> Vec<u32> {
    build_post_compute_spirv(true)
}

/// Emits the Bob / Blend / Weave deinterlace + EFB-to-XFB blit compute SPIR-V 1.3 shader
/// (`local_size = (8, 8, 1)`).
#[must_use]
pub fn build_deinterlace_blit_spirv() -> Vec<u32> {
    build_post_compute_spirv(false)
}

fn build_post_compute_spirv(is_fxaa: bool) -> Vec<u32> {
    let mut b = SpvBuilder::new();
    let u32_ty = b.ty_u32();
    let f32_ty = b.ty_f32();
    let bool_ty = b.ty_bool();
    let vec3_ty = b.ty_vec3();
    let vec4_ty = b.ty_vec4();
    let uvec3_ty = b.ty_uvec3();
    let uvec4_ty = b.ty_uvec4();

    // PostParams UBO (binding 0)
    let ubo_ty = b.ty_struct(&[uvec4_ty, uvec4_ty, vec4_ty]);
    b.decorate(ubo_ty, enums::DEC_BLOCK, &[]);
    b.member_decorate(ubo_ty, 0, enums::DEC_OFFSET, &[0]);
    b.member_decorate(ubo_ty, 1, enums::DEC_OFFSET, &[16]);
    b.member_decorate(ubo_ty, 2, enums::DEC_OFFSET, &[32]);
    let ubo_var = b.global_var(enums::SC_UNIFORM, ubo_ty);
    b.decorate(ubo_var, enums::DEC_DESCRIPTOR_SET, &[0]);
    b.decorate(ubo_var, enums::DEC_BINDING, &[0]);

    let rt_u32 = b.ty_runtime_array(u32_ty);
    b.decorate(rt_u32, enums::DEC_ARRAY_STRIDE, &[4]);
    let ssbo_ro_ty = b.ty_struct(&[rt_u32]);
    b.decorate(ssbo_ro_ty, enums::DEC_BLOCK, &[]);
    b.member_decorate(ssbo_ro_ty, 0, enums::DEC_OFFSET, &[0]);
    b.member_decorate(ssbo_ro_ty, 0, enums::DEC_NON_WRITABLE, &[]);
    let ssbo_rw_ty = b.ty_struct(&[rt_u32]);
    b.decorate(ssbo_rw_ty, enums::DEC_BLOCK, &[]);
    b.member_decorate(ssbo_rw_ty, 0, enums::DEC_OFFSET, &[0]);

    let src_buf = b.global_var(enums::SC_STORAGE_BUFFER, ssbo_ro_ty);
    b.decorate(src_buf, enums::DEC_DESCRIPTOR_SET, &[0]);
    b.decorate(src_buf, enums::DEC_BINDING, &[1]);

    let dst_buf = b.global_var(enums::SC_STORAGE_BUFFER, ssbo_rw_ty);
    b.decorate(dst_buf, enums::DEC_DESCRIPTOR_SET, &[0]);
    b.decorate(dst_buf, enums::DEC_BINDING, &[2]);

    let prev_buf = if !is_fxaa {
        let v = b.global_var(enums::SC_STORAGE_BUFFER, ssbo_ro_ty);
        b.decorate(v, enums::DEC_DESCRIPTOR_SET, &[0]);
        b.decorate(v, enums::DEC_BINDING, &[3]);
        Some(v)
    } else {
        None
    };

    let gid_var = b.global_var(enums::SC_INPUT, uvec3_ty);
    b.decorate(gid_var, enums::DEC_BUILT_IN, &[enums::BUILTIN_GLOBAL_INVOCATION_ID]);

    let c0_i = b.const_i32(0);
    let c1_i = b.const_i32(1);
    let c0_u = b.const_u32(0);
    let c1_u = b.const_u32(1);
    let c2_u = b.const_u32(2);
    let f0 = b.const_f32(0.0);
    let f0_5 = b.const_f32(0.5);
    let f1 = b.const_f32(1.0);
    let f255 = b.const_f32(255.0);
    let f_inv255 = b.const_f32(1.0 / 255.0);

    let ptr_ubo_uvec4 = b.ty_ptr(enums::SC_UNIFORM, uvec4_ty);
    let ptr_ssbo_u32 = b.ty_ptr(enums::SC_STORAGE_BUFFER, u32_ty);

    let main_id = b.begin_main();
    let gid = b.load(uvec3_ty, gid_var);
    let gx = b.extract(u32_ty, gid, 0);
    let gy = b.extract(u32_ty, gid, 1);

    let dims_ptr = b.access_chain(ptr_ubo_uvec4, ubo_var, &[c0_i]);
    let dims = b.load(uvec4_ty, dims_ptr);
    let src_w = b.extract(u32_ty, dims, 0);
    let src_h = b.extract(u32_ty, dims, 1);
    let dst_w = b.extract(u32_ty, dims, 2);
    let dst_h = b.extract(u32_ty, dims, 3);

    let in_x = b.emit_res(op::U_LESS_THAN, bool_ty, &[gx, dst_w]);
    let in_y = b.emit_res(op::U_LESS_THAN, bool_ty, &[gy, dst_h]);
    let in_bounds = b.emit_res(op::LOGICAL_AND, bool_ty, &[in_x, in_y]);

    let body_lbl = b.id();
    let done_lbl = b.id();
    b.branch_if(in_bounds, body_lbl, done_lbl, done_lbl);
    b.label(body_lbl);

    let mode_ptr = b.access_chain(ptr_ubo_uvec4, ubo_var, &[c1_i]);
    let mode_v = b.load(uvec4_ty, mode_ptr);
    let mode_id = b.extract(u32_ty, mode_v, 0);
    let odd_field = b.extract(u32_ty, mode_v, 1);

    let max_x = b.emit_res(op::I_SUB, u32_ty, &[src_w, c1_u]);
    let max_y = b.emit_res(op::I_SUB, u32_ty, &[src_h, c1_u]);
    let gx_sw = b.emit_res(op::I_MUL, u32_ty, &[gx, src_w]);
    let sx = b.emit_res(op::U_DIV, u32_ty, &[gx_sw, dst_w]);
    let gy_sh = b.emit_res(op::I_MUL, u32_ty, &[gy, src_h]);
    let sy = b.emit_res(op::U_DIV, u32_ty, &[gy_sh, dst_h]);
    let sx_c = b.glsl(u32_ty, enums::GLSL_UCLAMP, &[sx, c0_u, max_x]);
    let sy_c = b.glsl(u32_ty, enums::GLSL_UCLAMP, &[sy, c0_u, max_y]);

    let sy_row = b.emit_res(op::I_MUL, u32_ty, &[sy_c, src_w]);
    let center_idx = b.emit_res(op::I_ADD, u32_ty, &[sy_row, sx_c]);
    let c_ptr = b.access_chain(ptr_ssbo_u32, src_buf, &[c0_i, center_idx]);
    let p_center = b.load(u32_ty, c_ptr);

    let out_packed = if is_fxaa {
        let fxaa_flag = b.extract(u32_ty, mode_v, 2);
        let fxaa_en = b.emit_res(op::I_NOT_EQUAL, bool_ty, &[fxaa_flag, c0_u]);

        let sx_gt0 = b.emit_res(op::U_GREATER_THAN, bool_ty, &[sx_c, c0_u]);
        let sx_m1 = b.emit_res(op::I_SUB, u32_ty, &[sx_c, c1_u]);
        let xm = b.emit_res(op::SELECT, u32_ty, &[sx_gt0, sx_m1, c0_u]);
        let sx_p1 = b.emit_res(op::I_ADD, u32_ty, &[sx_c, c1_u]);
        let xp = b.glsl(u32_ty, enums::GLSL_UCLAMP, &[sx_p1, c0_u, max_x]);

        let sy_gt0 = b.emit_res(op::U_GREATER_THAN, bool_ty, &[sy_c, c0_u]);
        let sy_m1 = b.emit_res(op::I_SUB, u32_ty, &[sy_c, c1_u]);
        let ym = b.emit_res(op::SELECT, u32_ty, &[sy_gt0, sy_m1, c0_u]);
        let sy_p1 = b.emit_res(op::I_ADD, u32_ty, &[sy_c, c1_u]);
        let yp = b.glsl(u32_ty, enums::GLSL_UCLAMP, &[sy_p1, c0_u, max_y]);

        let idx_l = b.emit_res(op::I_ADD, u32_ty, &[sy_row, xm]);
        let idx_r = b.emit_res(op::I_ADD, u32_ty, &[sy_row, xp]);
        let ym_row = b.emit_res(op::I_MUL, u32_ty, &[ym, src_w]);
        let idx_u = b.emit_res(op::I_ADD, u32_ty, &[ym_row, sx_c]);
        let yp_row = b.emit_res(op::I_MUL, u32_ty, &[yp, src_w]);
        let idx_d = b.emit_res(op::I_ADD, u32_ty, &[yp_row, sx_c]);

        let pl_ptr = b.access_chain(ptr_ssbo_u32, src_buf, &[c0_i, idx_l]);
        let pr_ptr = b.access_chain(ptr_ssbo_u32, src_buf, &[c0_i, idx_r]);
        let pu_ptr = b.access_chain(ptr_ssbo_u32, src_buf, &[c0_i, idx_u]);
        let pd_ptr = b.access_chain(ptr_ssbo_u32, src_buf, &[c0_i, idx_d]);

        let pl = b.load(u32_ty, pl_ptr);
        let pr = b.load(u32_ty, pr_ptr);
        let pu = b.load(u32_ty, pu_ptr);
        let pd = b.load(u32_ty, pd_ptr);

        let c_mid = unpack_rgba(&mut b, p_center, f_inv255);
        let c_l = unpack_rgba(&mut b, pl, f_inv255);
        let c_r = unpack_rgba(&mut b, pr, f_inv255);
        let c_u = unpack_rgba(&mut b, pu, f_inv255);
        let c_d = unpack_rgba(&mut b, pd, f_inv255);

        let w_r = b.const_f32(0.299);
        let w_g = b.const_f32(0.587);
        let w_b = b.const_f32(0.114);
        let luma_w = b.const_composite(vec3_ty, &[w_r, w_g, w_b]);
        let lm = luma_of(&mut b, c_mid, luma_w);
        let ll = luma_of(&mut b, c_l, luma_w);
        let lr = luma_of(&mut b, c_r, luma_w);
        let lu = luma_of(&mut b, c_u, luma_w);
        let ld = luma_of(&mut b, c_d, luma_w);

        let min_lr = b.glsl(f32_ty, enums::GLSL_FMIN, &[ll, lr]);
        let min_ud = b.glsl(f32_ty, enums::GLSL_FMIN, &[lu, ld]);
        let min_n = b.glsl(f32_ty, enums::GLSL_FMIN, &[min_lr, min_ud]);
        let lmin = b.glsl(f32_ty, enums::GLSL_FMIN, &[lm, min_n]);

        let max_lr = b.glsl(f32_ty, enums::GLSL_FMAX, &[ll, lr]);
        let max_ud = b.glsl(f32_ty, enums::GLSL_FMAX, &[lu, ld]);
        let max_n = b.glsl(f32_ty, enums::GLSL_FMAX, &[max_lr, max_ud]);
        let lmax = b.glsl(f32_ty, enums::GLSL_FMAX, &[lm, max_n]);

        let range = b.emit_res(op::F_SUB, f32_ty, &[lmax, lmin]);
        let thresh = b.const_f32(0.0833);
        let is_edge = b.emit_res(op::F_ORD_GREATER_THAN, bool_ty, &[range, thresh]);

        let s_lr = b.emit_res(op::F_ADD, vec4_ty, &[c_l, c_r]);
        let s_ud = b.emit_res(op::F_ADD, vec4_ty, &[c_u, c_d]);
        let s_all = b.emit_res(op::F_ADD, vec4_ty, &[s_lr, s_ud]);
        let f_qtr = b.const_f32(0.25);
        let avg = b.emit_res(op::VECTOR_TIMES_SCALAR, vec4_ty, &[s_all, f_qtr]);
        let v4_half = b.const_composite(vec4_ty, &[f0_5, f0_5, f0_5, f0_5]);
        let blended = b.glsl(vec4_ty, enums::GLSL_FMIX, &[c_mid, avg, v4_half]);
        let aa_packed = pack_rgba(&mut b, blended, f0, f1, f255);
        let apply = b.emit_res(op::LOGICAL_AND, bool_ty, &[fxaa_en, is_edge]);
        b.emit_res(op::SELECT, u32_ty, &[apply, aa_packed, p_center])
    } else {
        let sy_p1 = b.emit_res(op::I_ADD, u32_ty, &[sy_c, c1_u]);
        let sy_next = b.glsl(u32_ty, enums::GLSL_UCLAMP, &[sy_p1, c0_u, max_y]);
        let next_row = b.emit_res(op::I_MUL, u32_ty, &[sy_next, src_w]);
        let next_idx = b.emit_res(op::I_ADD, u32_ty, &[next_row, sx_c]);
        let n_ptr = b.access_chain(ptr_ssbo_u32, src_buf, &[c0_i, next_idx]);
        let p_next = b.load(u32_ty, n_ptr);

        let c_cur = unpack_rgba(&mut b, p_center, f_inv255);
        let c_nxt = unpack_rgba(&mut b, p_next, f_inv255);
        let v4_half = b.const_composite(vec4_ty, &[f0_5, f0_5, f0_5, f0_5]);
        let c_blend = b.glsl(vec4_ty, enums::GLSL_FMIX, &[c_cur, c_nxt, v4_half]);
        let p_blend = pack_rgba(&mut b, c_blend, f0, f1, f255);

        let p_prev_ptr =
            b.access_chain(ptr_ssbo_u32, prev_buf.expect("prev buf"), &[c0_i, center_idx]);
        let p_prev = b.load(u32_ty, p_prev_ptr);
        let row_parity = b.emit_res(op::BITWISE_AND, u32_ty, &[gy, c1_u]);
        let use_prev = b.emit_res(op::I_NOT_EQUAL, bool_ty, &[row_parity, odd_field]);
        let p_weave = b.emit_res(op::SELECT, u32_ty, &[use_prev, p_prev, p_center]);

        let is_blend = b.emit_res(op::I_EQUAL, bool_ty, &[mode_id, c1_u]);
        let is_weave = b.emit_res(op::I_EQUAL, bool_ty, &[mode_id, c2_u]);
        let m1 = b.emit_res(op::SELECT, u32_ty, &[is_blend, p_blend, p_center]);
        b.emit_res(op::SELECT, u32_ty, &[is_weave, p_weave, m1])
    };

    let dst_row = b.emit_res(op::I_MUL, u32_ty, &[gy, dst_w]);
    let dst_idx = b.emit_res(op::I_ADD, u32_ty, &[dst_row, gx]);
    let dst_ptr = b.access_chain(ptr_ssbo_u32, dst_buf, &[c0_i, dst_idx]);
    // XFB presentation is opaque RGB (YUYV scanout has no alpha channel); force A = 0xFF.
    let alpha_ff = b.const_u32(0xFF00_0000);
    let out_opaque = b.emit_res(op::BITWISE_OR, u32_ty, &[out_packed, alpha_ff]);
    b.store(dst_ptr, out_opaque);

    b.emit(op::BRANCH, &[done_lbl]);
    b.label(done_lbl);

    b.entry_point(enums::EXEC_GL_COMPUTE, main_id, "main", &[gid_var]);
    b.exec_mode(main_id, enums::MODE_LOCAL_SIZE, &[8, 8, 1]);
    b.finish()
}

fn emit_apply_swap(b: &mut SpvBuilder, color: u32, table_id: u32, tables: &[u32; 4]) -> u32 {
    let f32_ty = b.ty_f32();
    let u32_ty = b.ty_u32();
    let bool_ty = b.ty_bool();
    let vec4_ty = b.ty_vec4();

    let c1 = b.const_u32(1);
    let c2 = b.const_u32(2);
    let c3 = b.const_u32(3);

    let eq1 = b.emit_res(op::I_EQUAL, bool_ty, &[table_id, c1]);
    let eq2 = b.emit_res(op::I_EQUAL, bool_ty, &[table_id, c2]);
    let eq3 = b.emit_res(op::I_EQUAL, bool_ty, &[table_id, c3]);
    let mut sw = select_uvec4(b, eq1, tables[1], tables[0]);
    sw = select_uvec4(b, eq2, tables[2], sw);
    sw = select_uvec4(b, eq3, tables[3], sw);

    let r = b.extract(f32_ty, color, 0);
    let g = b.extract(f32_ty, color, 1);
    let bl = b.extract(f32_ty, color, 2);
    let a = b.extract(f32_ty, color, 3);

    let mut out = [0u32; 4];
    for (ch, slot) in out.iter_mut().enumerate() {
        let sel = b.extract(u32_ty, sw, ch as u32);
        let s1 = b.emit_res(op::I_EQUAL, bool_ty, &[sel, c1]);
        let s2 = b.emit_res(op::I_EQUAL, bool_ty, &[sel, c2]);
        let s3 = b.emit_res(op::I_EQUAL, bool_ty, &[sel, c3]);
        let v1 = b.emit_res(op::SELECT, f32_ty, &[s1, g, r]);
        let v2 = b.emit_res(op::SELECT, f32_ty, &[s2, bl, v1]);
        *slot = b.emit_res(op::SELECT, f32_ty, &[s3, a, v2]);
    }
    b.construct(vec4_ty, &out)
}

fn emit_scale_factor(b: &mut SpvBuilder, scale: u32, f1: u32, f2: u32, f4: u32, f0_5: u32) -> u32 {
    let f32_ty = b.ty_f32();
    let bool_ty = b.ty_bool();
    let c1 = b.const_u32(1);
    let c2 = b.const_u32(2);
    let c3 = b.const_u32(3);
    let eq1 = b.emit_res(op::I_EQUAL, bool_ty, &[scale, c1]);
    let eq2 = b.emit_res(op::I_EQUAL, bool_ty, &[scale, c2]);
    let eq3 = b.emit_res(op::I_EQUAL, bool_ty, &[scale, c3]);
    let s1 = b.emit_res(op::SELECT, f32_ty, &[eq1, f2, f1]);
    let s2 = b.emit_res(op::SELECT, f32_ty, &[eq2, f4, s1]);
    b.emit_res(op::SELECT, f32_ty, &[eq3, f0_5, s2])
}

#[allow(clippy::too_many_arguments)]
fn emit_color_arg(
    b: &mut SpvBuilder,
    arg: u32,
    regs: &[u32; 4],
    tex: u32,
    ras: u32,
    konst: u32,
    v3_one: u32,
    v3_half: u32,
    v3_zero: u32,
) -> u32 {
    let vec3_ty = b.ty_vec3();
    let bool_ty = b.ty_bool();
    let rgb =
        |b: &mut SpvBuilder, v4: u32| b.emit_res(op::VECTOR_SHUFFLE, vec3_ty, &[v4, v4, 0, 1, 2]);
    let aaa =
        |b: &mut SpvBuilder, v4: u32| b.emit_res(op::VECTOR_SHUFFLE, vec3_ty, &[v4, v4, 3, 3, 3]);

    let candidates = [
        rgb(b, regs[0]),
        aaa(b, regs[0]),
        rgb(b, regs[1]),
        aaa(b, regs[1]),
        rgb(b, regs[2]),
        aaa(b, regs[2]),
        rgb(b, regs[3]),
        aaa(b, regs[3]),
        rgb(b, tex),
        aaa(b, tex),
        rgb(b, ras),
        aaa(b, ras),
        v3_one,
        v3_half,
        konst,
        v3_zero,
    ];
    let mut cur = candidates[15];
    for (idx, &cand) in candidates.iter().enumerate().take(15) {
        let ci = b.const_u32(idx as u32);
        let eq = b.emit_res(op::I_EQUAL, bool_ty, &[arg, ci]);
        cur = select_vec(b, 3, eq, cand, cur);
    }
    cur
}

fn emit_alpha_arg(
    b: &mut SpvBuilder,
    arg: u32,
    regs: &[u32; 4],
    tex: u32,
    ras: u32,
    konst_a: u32,
    f0: u32,
) -> u32 {
    let f32_ty = b.ty_f32();
    let bool_ty = b.ty_bool();
    let candidates = [
        b.extract(f32_ty, regs[0], 3),
        b.extract(f32_ty, regs[1], 3),
        b.extract(f32_ty, regs[2], 3),
        b.extract(f32_ty, regs[3], 3),
        b.extract(f32_ty, tex, 3),
        b.extract(f32_ty, ras, 3),
        konst_a,
        f0,
    ];
    let mut cur = candidates[7];
    for (idx, &cand) in candidates.iter().enumerate().take(7) {
        let ci = b.const_u32(idx as u32);
        let eq = b.emit_res(op::I_EQUAL, bool_ty, &[arg, ci]);
        cur = b.emit_res(op::SELECT, f32_ty, &[eq, cand, cur]);
    }
    cur
}

fn emit_konst_rgb(b: &mut SpvBuilder, sel: u32, k: &[u32; 4]) -> u32 {
    let vec3_ty = b.ty_vec3();
    let bool_ty = b.ty_bool();
    let fracs = [
        1.0f32,
        223.0 / 255.0,
        191.0 / 255.0,
        159.0 / 255.0,
        128.0 / 255.0,
        96.0 / 255.0,
        64.0 / 255.0,
        32.0 / 255.0,
    ];
    let f0 = b.const_f32(0.0);
    let mut cur = b.const_composite(vec3_ty, &[f0, f0, f0]);
    for (i, &val) in fracs.iter().enumerate() {
        let fv = b.const_f32(val);
        let v3 = b.const_composite(vec3_ty, &[fv, fv, fv]);
        let ci = b.const_u32(i as u32);
        let eq = b.emit_res(op::I_EQUAL, bool_ty, &[sel, ci]);
        cur = select_vec(b, 3, eq, v3, cur);
    }
    for (i, &kv) in k.iter().enumerate() {
        let v3 = b.emit_res(op::VECTOR_SHUFFLE, vec3_ty, &[kv, kv, 0, 1, 2]);
        let ci = b.const_u32((12 + i) as u32);
        let eq = b.emit_res(op::I_EQUAL, bool_ty, &[sel, ci]);
        cur = select_vec(b, 3, eq, v3, cur);
    }
    for comp in 0..4u32 {
        for (i, &kv) in k.iter().enumerate() {
            let v3 = b.emit_res(op::VECTOR_SHUFFLE, vec3_ty, &[kv, kv, comp, comp, comp]);
            let ci = b.const_u32(16 + comp * 4 + i as u32);
            let eq = b.emit_res(op::I_EQUAL, bool_ty, &[sel, ci]);
            cur = select_vec(b, 3, eq, v3, cur);
        }
    }
    cur
}

fn emit_konst_alpha(b: &mut SpvBuilder, sel: u32, k: &[u32; 4]) -> u32 {
    let f32_ty = b.ty_f32();
    let bool_ty = b.ty_bool();
    let fracs = [
        1.0f32,
        223.0 / 255.0,
        191.0 / 255.0,
        159.0 / 255.0,
        128.0 / 255.0,
        96.0 / 255.0,
        64.0 / 255.0,
        32.0 / 255.0,
    ];
    let mut cur = b.const_f32(0.0);
    for (i, &val) in fracs.iter().enumerate() {
        let fv = b.const_f32(val);
        let ci = b.const_u32(i as u32);
        let eq = b.emit_res(op::I_EQUAL, bool_ty, &[sel, ci]);
        cur = b.emit_res(op::SELECT, f32_ty, &[eq, fv, cur]);
    }
    for comp in 0..4u32 {
        for (i, &kv) in k.iter().enumerate() {
            let v = b.extract(f32_ty, kv, comp);
            let ci = b.const_u32(16 + comp * 4 + i as u32);
            let eq = b.emit_res(op::I_EQUAL, bool_ty, &[sel, ci]);
            cur = b.emit_res(op::SELECT, f32_ty, &[eq, v, cur]);
        }
    }
    cur
}

fn emit_u32_compare(b: &mut SpvBuilder, a: u32, r: u32, mode: u32) -> u32 {
    let bool_ty = b.ty_bool();
    let c_false = b.emit_res(op::I_NOT_EQUAL, bool_ty, &[a, a]);
    let c_true = b.emit_res(op::I_EQUAL, bool_ty, &[a, a]);
    let ops = [
        c_false,
        b.emit_res(op::U_LESS_THAN, bool_ty, &[a, r]),
        b.emit_res(op::I_EQUAL, bool_ty, &[a, r]),
        b.emit_res(op::U_LESS_THAN_EQUAL, bool_ty, &[a, r]),
        b.emit_res(op::U_GREATER_THAN, bool_ty, &[a, r]),
        b.emit_res(op::I_NOT_EQUAL, bool_ty, &[a, r]),
        b.emit_res(op::U_GREATER_THAN_EQUAL, bool_ty, &[a, r]),
        c_true,
    ];
    let mut cur = ops[7];
    for (i, &res) in ops.iter().enumerate().take(7) {
        let ci = b.const_u32(i as u32);
        let eq = b.emit_res(op::I_EQUAL, bool_ty, &[mode, ci]);
        cur = b.emit_res(op::SELECT, bool_ty, &[eq, res, cur]);
    }
    cur
}

fn unpack_rgba(b: &mut SpvBuilder, packed: u32, inv255: u32) -> u32 {
    let f32_ty = b.ty_f32();
    let vec4_ty = b.ty_vec4();
    let mut ch = [0u32; 4];
    for (i, slot) in ch.iter_mut().enumerate() {
        let byte_u = bitfield_u32(b, packed, (i * 8) as u32, 0xFF);
        let byte_f = b.emit_res(op::CONVERT_U_TO_F, f32_ty, &[byte_u]);
        *slot = b.emit_res(op::F_MUL, f32_ty, &[byte_f, inv255]);
    }
    b.construct(vec4_ty, &ch)
}

fn pack_rgba(b: &mut SpvBuilder, rgba: u32, f0: u32, f1: u32, f255: u32) -> u32 {
    let u32_ty = b.ty_u32();
    let f32_ty = b.ty_f32();
    let s8 = b.const_u32(8);
    let s16 = b.const_u32(16);
    let s24 = b.const_u32(24);
    let mut parts = [0u32; 4];
    for (i, slot) in parts.iter_mut().enumerate() {
        let c = b.extract(f32_ty, rgba, i as u32);
        let cl = b.glsl(f32_ty, enums::GLSL_FCLAMP, &[c, f0, f1]);
        let sc = b.emit_res(op::F_MUL, f32_ty, &[cl, f255]);
        *slot = b.emit_res(op::CONVERT_F_TO_U, u32_ty, &[sc]);
    }
    let p1 = b.emit_res(op::SHIFT_LEFT_LOGICAL, u32_ty, &[parts[1], s8]);
    let p2 = b.emit_res(op::SHIFT_LEFT_LOGICAL, u32_ty, &[parts[2], s16]);
    let p3 = b.emit_res(op::SHIFT_LEFT_LOGICAL, u32_ty, &[parts[3], s24]);
    let o01 = b.emit_res(op::BITWISE_OR, u32_ty, &[parts[0], p1]);
    let o23 = b.emit_res(op::BITWISE_OR, u32_ty, &[p2, p3]);
    b.emit_res(op::BITWISE_OR, u32_ty, &[o01, o23])
}

fn luma_of(b: &mut SpvBuilder, rgba: u32, weights: u32) -> u32 {
    let vec3_ty = b.ty_vec3();
    let f32_ty = b.ty_f32();
    let rgb = b.emit_res(op::VECTOR_SHUFFLE, vec3_ty, &[rgba, rgba, 0, 1, 2]);
    b.emit_res(op::DOT, f32_ty, &[rgb, weights])
}
