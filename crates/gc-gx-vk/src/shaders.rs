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

/// GPU vertex format uploaded into the storage buffer (`set = 0, binding = 0`, 176 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GpuVertex {
    /// Homogeneous clip-space position `(x, y, z, w)`.
    pub clip_pos: [f32; 4],
    /// Lit color channel 0 normalized to `[0.0, 1.0]` RGBA.
    pub color0: [f32; 4],
    /// Lit color channel 1 normalized to `[0.0, 1.0]` RGBA.
    pub color1: [f32; 4],
    /// Texture coordinates `0..8` packed as `(s, t, q, 0)`.
    pub uv: [[f32; 4]; 8],
}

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
}

const _: () = assert!(std::mem::size_of::<TevUniforms>() == 1056);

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

/// Compute shader uniform parameters for GPU-resident EFB-to-Texture conversion (`set = 0, binding = 0`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EfbCopyParams {
    /// `[src_width, src_height, dst_width, dst_height]`
    pub dims: [u32; 4],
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

/// Emits the Uber-Vertex SPIR-V 1.3 shader reading [`GpuVertex`] from `set=0, binding=0`
/// and `TevUniforms` from `set=0, binding=1`.
#[must_use]
pub fn build_uber_vertex_spirv() -> Vec<u32> {
    let mut b = SpvBuilder::new();
    let f32_ty = b.ty_f32();
    let i32_ty = b.ty_i32();
    let vec4_ty = b.ty_vec4();
    let uvec4_ty = b.ty_uvec4();

    // GpuVertex struct (11 x vec4 = 176 bytes; stride = 176)
    let uv_arr_ty = b.ty_array(vec4_ty, 8);
    b.decorate(uv_arr_ty, enums::DEC_ARRAY_STRIDE, &[16]);
    let vtx_struct = b.ty_struct(&[vec4_ty, vec4_ty, vec4_ty, uv_arr_ty]);
    b.member_decorate(vtx_struct, 0, enums::DEC_OFFSET, &[0]);
    b.member_decorate(vtx_struct, 1, enums::DEC_OFFSET, &[16]);
    b.member_decorate(vtx_struct, 2, enums::DEC_OFFSET, &[32]);
    b.member_decorate(vtx_struct, 3, enums::DEC_OFFSET, &[48]);

    let vtx_rt_arr = b.ty_runtime_array(vtx_struct);
    b.decorate(vtx_rt_arr, enums::DEC_ARRAY_STRIDE, &[176]);
    let vtx_ssbo_ty = b.ty_struct(&[vtx_rt_arr]);
    b.decorate(vtx_ssbo_ty, enums::DEC_BLOCK, &[]);
    b.member_decorate(vtx_ssbo_ty, 0, enums::DEC_OFFSET, &[0]);
    b.member_decorate(vtx_ssbo_ty, 0, enums::DEC_NON_WRITABLE, &[]);
    let vtx_ssbo = b.global_var(enums::SC_STORAGE_BUFFER, vtx_ssbo_ty);
    b.decorate(vtx_ssbo, enums::DEC_DESCRIPTOR_SET, &[0]);
    b.decorate(vtx_ssbo, enums::DEC_BINDING, &[0]);

    // UBO header (meta + viewport_fog)
    let ubo_ty = b.ty_struct(&[uvec4_ty, vec4_ty]);
    b.decorate(ubo_ty, enums::DEC_BLOCK, &[]);
    b.member_decorate(ubo_ty, 0, enums::DEC_OFFSET, &[0]);
    b.member_decorate(ubo_ty, 1, enums::DEC_OFFSET, &[16]);
    let ubo_var = b.global_var(enums::SC_UNIFORM, ubo_ty);
    b.decorate(ubo_var, enums::DEC_DESCRIPTOR_SET, &[0]);
    b.decorate(ubo_var, enums::DEC_BINDING, &[1]);

    // Built-in gl_VertexIndex (Input)
    let vtx_idx_var = b.global_var(enums::SC_INPUT, i32_ty);
    b.decorate(vtx_idx_var, enums::DEC_BUILT_IN, &[enums::BUILTIN_VERTEX_INDEX]);

    // Built-in gl_PerVertex { vec4 gl_Position; } (Output)
    let per_vtx_ty = b.ty_struct(&[vec4_ty]);
    b.decorate(per_vtx_ty, enums::DEC_BLOCK, &[]);
    b.member_decorate(per_vtx_ty, 0, enums::DEC_BUILT_IN, &[enums::BUILTIN_POSITION]);
    let per_vtx_var = b.global_var(enums::SC_OUTPUT, per_vtx_ty);

    // Stage outputs: loc 0 = color0, loc 1 = color1, loc 2..9 = uv0..uv7
    let out_c0 = b.global_var(enums::SC_OUTPUT, vec4_ty);
    b.decorate(out_c0, enums::DEC_LOCATION, &[0]);
    let out_c1 = b.global_var(enums::SC_OUTPUT, vec4_ty);
    b.decorate(out_c1, enums::DEC_LOCATION, &[1]);
    let mut out_uvs = [0u32; 8];
    for (i, slot) in out_uvs.iter_mut().enumerate() {
        let v = b.global_var(enums::SC_OUTPUT, vec4_ty);
        b.decorate(v, enums::DEC_LOCATION, &[(2 + i) as u32]);
        *slot = v;
    }

    let c0_i = b.const_i32(0);
    let c1_i = b.const_i32(1);
    let c2_i = b.const_i32(2);
    let c3_i = b.const_i32(3);

    let main_id = b.begin_main();
    let idx = b.load(i32_ty, vtx_idx_var);

    let ptr_ssbo_vec4 = b.ty_ptr(enums::SC_STORAGE_BUFFER, vec4_ty);
    let ptr_ubo_vec4 = b.ty_ptr(enums::SC_UNIFORM, vec4_ty);
    let ptr_out_vec4 = b.ty_ptr(enums::SC_OUTPUT, vec4_ty);

    let pos_ptr = b.access_chain(ptr_ssbo_vec4, vtx_ssbo, &[c0_i, idx, c0_i]);
    let clip_pos = b.load(vec4_ty, pos_ptr);
    let vf_ptr = b.access_chain(ptr_ubo_vec4, ubo_var, &[c1_i]);
    let vf = b.load(vec4_ty, vf_ptr);
    let y_flip = b.extract(f32_ty, vf, 0);

    let cx = b.extract(f32_ty, clip_pos, 0);
    let cy = b.extract(f32_ty, clip_pos, 1);
    let cz = b.extract(f32_ty, clip_pos, 2);
    let cw = b.extract(f32_ty, clip_pos, 3);

    // Flipper clip space: y_vk = cy * y_flip, z_vk = cz + cw (maps Flipper [-w, 0] -> Vulkan [0, w])
    let vk_y = b.emit_res(op::F_MUL, f32_ty, &[cy, y_flip]);
    let vk_z = b.emit_res(op::F_ADD, f32_ty, &[cz, cw]);
    let vk_pos = b.construct(vec4_ty, &[cx, vk_y, vk_z, cw]);
    let gl_pos_ptr = b.access_chain(ptr_out_vec4, per_vtx_var, &[c0_i]);
    b.store(gl_pos_ptr, vk_pos);

    let c0_ptr = b.access_chain(ptr_ssbo_vec4, vtx_ssbo, &[c0_i, idx, c1_i]);
    let col0 = b.load(vec4_ty, c0_ptr);
    b.store(out_c0, col0);

    let c1_ptr = b.access_chain(ptr_ssbo_vec4, vtx_ssbo, &[c0_i, idx, c2_i]);
    let col1 = b.load(vec4_ty, c1_ptr);
    b.store(out_c1, col1);

    for (i, &out_uv) in out_uvs.iter().enumerate() {
        let ci = b.const_i32(i as i32);
        let uv_ptr = b.access_chain(ptr_ssbo_vec4, vtx_ssbo, &[c0_i, idx, c3_i, ci]);
        let uv = b.load(vec4_ty, uv_ptr);
        b.store(out_uv, uv);
    }

    let mut iface = vec![vtx_idx_var, per_vtx_var, out_c0, out_c1];
    iface.extend_from_slice(&out_uvs);
    b.entry_point(enums::EXEC_VERTEX, main_id, "main", &iface);
    b.finish()
}

/// Emits the full 16-stage Flipper TEV Uber-Fragment SPIR-V 1.3 shader.
#[must_use]
pub fn build_uber_fragment_spirv() -> Vec<u32> {
    build_fragment_spirv_inner(None, false)
}

/// Emits a specialized TEV Fragment SPIR-V 1.3 shader tailored to `key`,
/// unrolling only the active stage count and omitting disabled indirect,
/// compare, fog, alpha-test, Z-texture, and dual-source paths.
#[must_use]
pub fn build_specialized_fragment_spirv(key: &PipelineKey) -> Vec<u32> {
    build_fragment_spirv_inner(Some(key), false)
}

/// Emits a specialized TEV Fragment SPIR-V 1.3 shader with optional dual-source
/// output (`Index 1`) when `key.uses_dual_src() && allow_dual_src`.
#[must_use]
pub fn build_specialized_fragment_spirv_with_caps(
    key: &PipelineKey,
    allow_dual_src: bool,
) -> Vec<u32> {
    build_fragment_spirv_inner(Some(key), allow_dual_src && key.uses_dual_src())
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
    ]);
    b.decorate(ubo_ty, enums::DEC_BLOCK, &[]);
    let offsets = [0u32, 16, 32, 48, 112, 176, 240, 496, 752, 848, 976, 992, 1008];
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

    let max_stages = match spec {
        Some(pk) => usize::from(pk.num_tev_stages).clamp(1, 16),
        None => 16,
    };

    for stage in 0..max_stages {
        let stage_i = b.const_i32(stage as i32);
        let stage_u = b.const_u32(stage as u32);
        let run_lbl = b.id();
        let skip_lbl = b.id();

        if spec.is_none() {
            let active = b.emit_res(op::U_LESS_THAN, bool_ty, &[stage_u, num_stages_dyn]);
            b.branch_if(active, run_lbl, skip_lbl, skip_lbl);
            b.label(run_lbl);
        }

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
        let after_sample_lbl = b.id();
        b.branch_if(tex_en, sample_lbl, after_sample_lbl, after_sample_lbl);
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

        let c_clamp = bitfield_u32(&mut b, cc, 19, 1);
        let do_c_clamp = b.emit_res(op::I_NOT_EQUAL, bool_ty, &[c_clamp, c0_u]);
        let clamped_01 = b.glsl(vec3_ty, enums::GLSL_FCLAMP, &[res_rgb, v3_zero, v3_one]);
        let clamped_11 = b.glsl(vec3_ty, enums::GLSL_FCLAMP, &[res_rgb, v3_neg4, v3_pos4]);
        res_rgb = select_vec(&mut b, 3, do_c_clamp, clamped_01, clamped_11);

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
        let ac_01 = b.glsl(f32_ty, enums::GLSL_FCLAMP, &[res_a, f0, f1]);
        let ac_11 = b.glsl(f32_ty, enums::GLSL_FCLAMP, &[res_a, fneg4, f4]);
        res_a = b.emit_res(op::SELECT, f32_ty, &[do_a_clamp, ac_01, ac_11]);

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

        if spec.is_none() {
            b.emit(op::BRANCH, &[skip_lbl]);
            b.label(skip_lbl);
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

    // Z-texture (BPMEM_ZTEX1 / BPMEM_ZTEX2): compute 24-bit depth and optionally write FragDepth
    let fc_val = b.load(vec4_ty, frag_coord_var);
    let fc_x = b.extract(f32_ty, fc_val, 0);
    let fc_z = b.extract(f32_ty, fc_val, 2);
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

/// Emits the GPU-resident EFB-to-Texture conversion compute SPIR-V 1.3 shader
/// (`local_size = (8, 8, 1)`), preserving exact alpha, channel swizzles,
/// intensity YUV, half-scale 2x2 box averaging, and depth formats.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn build_efb_copy_tex_spirv() -> Vec<u32> {
    let mut b = SpvBuilder::new();
    let u32_ty = b.ty_u32();
    let f32_ty = b.ty_f32();
    let bool_ty = b.ty_bool();
    let uvec3_ty = b.ty_uvec3();
    let uvec4_ty = b.ty_uvec4();

    // EfbCopyParams UBO (binding 0): dims + flags
    let ubo_ty = b.ty_struct(&[uvec4_ty, uvec4_ty]);
    b.decorate(ubo_ty, enums::DEC_BLOCK, &[]);
    b.member_decorate(ubo_ty, 0, enums::DEC_OFFSET, &[0]);
    b.member_decorate(ubo_ty, 1, enums::DEC_OFFSET, &[16]);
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

    let gid_var = b.global_var(enums::SC_INPUT, uvec3_ty);
    b.decorate(gid_var, enums::DEC_BUILT_IN, &[enums::BUILTIN_GLOBAL_INVOCATION_ID]);

    let c0_i = b.const_i32(0);
    let c1_i = b.const_i32(1);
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
    let c16_u = b.const_u32(16);
    let c24_u = b.const_u32(24);
    let c255_u = b.const_u32(255);
    let f0 = b.const_f32(0.0);
    let f0_5 = b.const_f32(0.5);
    let f1 = b.const_f32(1.0);
    let f_zmax = b.const_f32(16_777_215.0);

    let ptr_ubo_uvec4 = b.ty_ptr(enums::SC_UNIFORM, uvec4_ty);
    let ptr_ssbo_u32 = b.ty_ptr(enums::SC_STORAGE_BUFFER, u32_ty);

    let main_id = b.begin_main();
    let gid = b.load(uvec3_ty, gid_var);
    let gx = b.extract(u32_ty, gid, 0);
    let gy = b.extract(u32_ty, gid, 1);

    let p_dims = b.access_chain(ptr_ubo_uvec4, ubo_var, &[c0_i]);
    let dims = b.load(uvec4_ty, p_dims);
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

    let p_flags = b.access_chain(ptr_ubo_uvec4, ubo_var, &[c1_i]);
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

    let read_px = |b: &mut SpvBuilder, px: u32, py: u32| -> u32 {
        let row = b.emit_res(op::I_MUL, u32_ty, &[py, src_w]);
        let idx = b.emit_res(op::I_ADD, u32_ty, &[row, px]);
        let ptr = b.access_chain(ptr_ssbo_u32, src_buf, &[c0_i, idx]);
        b.load(u32_ty, ptr)
    };

    let depth_word_to_rgba = |b: &mut SpvBuilder, word: u32| -> [u32; 4] {
        let df = b.emit_res(op::BITCAST, f32_ty, &[word]);
        let cl = b.glsl(f32_ty, enums::GLSL_FCLAMP, &[df, f0, f1]);
        let sc = b.emit_res(op::F_MUL, f32_ty, &[cl, f_zmax]);
        let rd = b.emit_res(op::F_ADD, f32_ty, &[sc, f0_5]);
        let z24 = b.emit_res(op::CONVERT_F_TO_U, u32_ty, &[rd]);
        let r = bitfield_u32(b, z24, 16, 0xFF);
        let g = bitfield_u32(b, z24, 8, 0xFF);
        let bl = bitfield_u32(b, z24, 0, 0xFF);
        [r, g, bl, c255_u]
    };

    let depth_flag = b.emit_res(op::I_NOT_EQUAL, bool_ty, &[is_depth, c0_u]);
    let has_a_flag = b.emit_res(op::I_NOT_EQUAL, bool_ty, &[efb_has_alpha, c0_u]);
    let decode_word = |b: &mut SpvBuilder, word: u32| -> [u32; 4] {
        let cr = bitfield_u32(b, word, 0, 0xFF);
        let cg = bitfield_u32(b, word, 8, 0xFF);
        let cb = bitfield_u32(b, word, 16, 0xFF);
        let ca_raw = bitfield_u32(b, word, 24, 0xFF);
        let ca = b.emit_res(op::SELECT, u32_ty, &[has_a_flag, ca_raw, c255_u]);
        let dz = depth_word_to_rgba(b, word);
        [
            b.emit_res(op::SELECT, u32_ty, &[depth_flag, dz[0], cr]),
            b.emit_res(op::SELECT, u32_ty, &[depth_flag, dz[1], cg]),
            b.emit_res(op::SELECT, u32_ty, &[depth_flag, dz[2], cb]),
            b.emit_res(op::SELECT, u32_ty, &[depth_flag, dz[3], ca]),
        ]
    };

    let w00 = read_px(&mut b, sx0, sy0);
    let p00 = decode_word(&mut b, w00);
    let sx0_p1 = b.emit_res(op::I_ADD, u32_ty, &[sx0, c1_u]);
    let sx1 = b.glsl(u32_ty, enums::GLSL_UCLAMP, &[sx0_p1, c0_u, max_x]);
    let sy0_p1 = b.emit_res(op::I_ADD, u32_ty, &[sy0, c1_u]);
    let sy1 = b.glsl(u32_ty, enums::GLSL_UCLAMP, &[sy0_p1, c0_u, max_y]);
    let w10 = read_px(&mut b, sx1, sy0);
    let p10 = decode_word(&mut b, w10);
    let w01 = read_px(&mut b, sx0, sy1);
    let p01 = decode_word(&mut b, w01);
    let w11 = read_px(&mut b, sx1, sy1);
    let p11 = decode_word(&mut b, w11);

    let mut ch = [0u32; 4];
    for i in 0..4 {
        let s0 = b.emit_res(op::I_ADD, u32_ty, &[p00[i], p10[i]]);
        let s1 = b.emit_res(op::I_ADD, u32_ty, &[p01[i], p11[i]]);
        let sum = b.emit_res(op::I_ADD, u32_ty, &[s0, s1]);
        let avg = b.emit_res(op::SHIFT_RIGHT_LOGICAL, u32_ty, &[sum, c2_u]);
        ch[i] = b.emit_res(op::SELECT, u32_ty, &[do_half, avg, p00[i]]);
    }
    let [r, g, bl, a] = ch;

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

    // Format swizzles matching Flipper EfbCopyFormat when sampled back as a texture:
    // 0: R4 -> [ri4, ri4, ri4, ri4]
    // 1,8: R8/R8Alt -> [ri, ri, ri, ri]
    // 2: Ra4 -> [ri4, ri4, ri4, a4]
    // 3: Ra8 -> [ri, ri, ri, a]
    // 4: Rgb565 -> [r, g, b, 255]
    // 5: Rgb5A3 -> [r, g, b, a]
    // 6: Rgba8 -> [r, g, b, a]
    // 7: A8 -> [a, a, a, a]
    // 9: G8 -> [g, g, g, g]
    // 10: B8 -> [b, b, b, b]
    // 11: Rg8 (IA8: alpha=R, intensity=G) -> [g, g, g, r]
    // 12: Gb8 (IA8: alpha=G, intensity=B) -> [b, b, b, g]
    let pack = |b: &mut SpvBuilder, cr: u32, cg: u32, cb: u32, ca: u32| -> u32 {
        let p1 = b.emit_res(op::SHIFT_LEFT_LOGICAL, u32_ty, &[cg, c8_u]);
        let p2 = b.emit_res(op::SHIFT_LEFT_LOGICAL, u32_ty, &[cb, c16_u]);
        let p3 = b.emit_res(op::SHIFT_LEFT_LOGICAL, u32_ty, &[ca, c24_u]);
        let o01 = b.emit_res(op::BITWISE_OR, u32_ty, &[cr, p1]);
        let o23 = b.emit_res(op::BITWISE_OR, u32_ty, &[p2, p3]);
        b.emit_res(op::BITWISE_OR, u32_ty, &[o01, o23])
    };

    let p_rgba = pack(&mut b, r, g, bl, a);
    let p_rgb565 = pack(&mut b, r, g, bl, c255_u);
    let p_r4 = pack(&mut b, ri4, ri4, ri4, ri4);
    let p_r8 = pack(&mut b, ri, ri, ri, ri);
    let p_ra4 = pack(&mut b, ri4, ri4, ri4, a4);
    let p_ra8 = pack(&mut b, ri, ri, ri, a);
    let p_a8 = pack(&mut b, a, a, a, a);
    let p_g8 = pack(&mut b, g, g, g, g);
    let p_b8 = pack(&mut b, bl, bl, bl, bl);
    let p_rg8 = pack(&mut b, g, g, g, r);
    let p_gb8 = pack(&mut b, bl, bl, bl, g);

    let cases = [
        (c0_u, p_r4),
        (c1_u, p_r8),
        (c2_u, p_ra4),
        (c3_u, p_ra8),
        (c4_u, p_rgb565),
        (c5_u, p_rgba),
        (c6_u, p_rgba),
        (c7_u, p_a8),
        (c8_u, p_r8),
        (c9_u, p_g8),
        (c10_u, p_b8),
        (c11_u, p_rg8),
        (c12_u, p_gb8),
    ];
    let mut out_packed = p_rgba;
    for (cf, val) in cases {
        let eq = b.emit_res(op::I_EQUAL, bool_ty, &[fmt, cf]);
        out_packed = b.emit_res(op::SELECT, u32_ty, &[eq, val, out_packed]);
    }

    let dst_row = b.emit_res(op::I_MUL, u32_ty, &[gy, dst_w]);
    let dst_idx = b.emit_res(op::I_ADD, u32_ty, &[dst_row, gx]);
    let dst_ptr = b.access_chain(ptr_ssbo_u32, dst_buf, &[c0_i, dst_idx]);
    b.store(dst_ptr, out_packed);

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
