//! Flipper Transform Unit (XF): matrix memory, hardware lights, lighting
//! channels, texture coordinate generation, viewport/projection transforms,
//! frustum clipping, and face culling.
//!
//! Triangle/line Sutherland-Hodgman frustum clipping follows Dolphin's software
//! clipper reference, which incorporates BSD-3-Clause work by Markus Trenkwalder
//! (Copyright 2007-2008 Markus Trenkwalder; see `ATTRIBUTION.md`).

use forge_state::state_struct;

use crate::bp::BpState;
use crate::cp::InputVertex;

/// XF register address constants.
pub mod addr {
    /// Position matrix RAM base (`0x0000..0x0100`, 256 floats).
    pub const POS_MATRICES: u16 = 0x0000;
    /// Normal matrix RAM base (`0x0400..0x0460`, 96 floats).
    pub const NORMAL_MATRICES: u16 = 0x0400;
    /// Dual-texgen post-matrix RAM base (`0x0500..0x0600`, 256 floats).
    pub const POST_MATRICES: u16 = 0x0500;
    /// Hardware light RAM base (`0x0600..0x0680`, 8 lights x 16 words).
    pub const LIGHTS: u16 = 0x0600;
    /// Clip disable register (`0x1005`).
    pub const CLIP_DISABLE: u16 = 0x1005;
    /// Input vertex specification (`0x1008`).
    pub const INVTXSPEC: u16 = 0x1008;
    /// Number of color channels (`0x1009`).
    pub const NUM_CHAN: u16 = 0x1009;
    /// Ambient color channel 0 (`0x100A`).
    pub const AMB_COLOR_0: u16 = 0x100A;
    /// Ambient color channel 1 (`0x100B`).
    pub const AMB_COLOR_1: u16 = 0x100B;
    /// Material color channel 0 (`0x100C`).
    pub const MAT_COLOR_0: u16 = 0x100C;
    /// Material color channel 1 (`0x100D`).
    pub const MAT_COLOR_1: u16 = 0x100D;
    /// Color channel 0 lighting config (`0x100E`).
    pub const COLOR_CHAN_0: u16 = 0x100E;
    /// Color channel 1 lighting config (`0x100F`).
    pub const COLOR_CHAN_1: u16 = 0x100F;
    /// Alpha channel 0 lighting config (`0x1010`).
    pub const ALPHA_CHAN_0: u16 = 0x1010;
    /// Alpha channel 1 lighting config (`0x1011`).
    pub const ALPHA_CHAN_1: u16 = 0x1011;
    /// Dual-texgen enable (`0x1012`).
    pub const DUAL_TEX: u16 = 0x1012;
    /// Matrix index A (`0x1018`).
    pub const MATRIX_INDEX_A: u16 = 0x1018;
    /// Matrix index B (`0x1019`).
    pub const MATRIX_INDEX_B: u16 = 0x1019;
    /// Viewport parameters (`0x101A..=0x101F`).
    pub const VIEWPORT: u16 = 0x101A;
    /// Projection parameters (`0x1020..=0x1026`).
    pub const PROJECTION: u16 = 0x1020;
    /// Number of texgens (`0x103F`).
    pub const NUM_TEX_GENS: u16 = 0x103F;
    /// Texgen configuration registers (`0x1040..=0x1047`).
    pub const TEX_MTX_INFO: u16 = 0x1040;
    /// Dual-texgen post-matrix info (`0x1050..=0x1057`).
    pub const POST_MTX_INFO: u16 = 0x1050;
}

/// Hardware light definition (16 words in XF light RAM `0x0600..0x0680`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Light {
    /// Reserved words 0..3.
    pub reserved: [u32; 3],
    /// Light color in big-endian `0xRRGGBBAA` word layout (`[R, G, B, A]`).
    pub color: [u8; 4],
    /// Cosine attenuation coefficients `(a0, a1, a2)`.
    pub cos_att: [f32; 3],
    /// Distance attenuation coefficients `(k0, k1, k2)`.
    pub dist_att: [f32; 3],
    /// Light position `(x, y, z)` (or specular direction).
    pub pos: [f32; 3],
    /// Light direction `(dx, dy, dz)` (or specular half-angle).
    pub dir: [f32; 3],
}

state_struct!(Light { reserved, color, cos_att, dist_att, pos, dir });

impl Light {
    /// Writes one of the 16 32-bit words of this light object.
    pub fn write_word(&mut self, word_idx: usize, val: u32) {
        match word_idx {
            0..=2 => self.reserved[word_idx] = val,
            3 => self.color = val.to_be_bytes(),
            4..=6 => self.cos_att[word_idx - 4] = f32::from_bits(val),
            7..=9 => self.dist_att[word_idx - 7] = f32::from_bits(val),
            10..=12 => self.pos[word_idx - 10] = f32::from_bits(val),
            13..=15 => self.dir[word_idx - 13] = f32::from_bits(val),
            _ => {}
        }
    }
}

/// XF viewport parameters (`0x101A..=0x101F`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Viewport {
    /// Half-width scale (`wd`).
    pub wd: f32,
    /// Half-height scale (`ht`, normally negative on GC).
    pub ht: f32,
    /// Depth range (`far - near`, scaled to 24-bit integer depth).
    pub z_range: f32,
    /// X screen origin (plus 342 hardware bias).
    pub x_orig: f32,
    /// Y screen origin (plus 342 hardware bias).
    pub y_orig: f32,
    /// Far Z value (in 24-bit depth units).
    pub far_z: f32,
}

impl Default for Viewport {
    fn default() -> Self {
        Self {
            wd: 320.0,
            ht: -240.0,
            z_range: 16_777_215.0,
            x_orig: 320.0 + 342.0,
            y_orig: 240.0 + 342.0,
            far_z: 16_777_215.0,
        }
    }
}

state_struct!(Viewport { wd, ht, z_range, x_orig, y_orig, far_z });

/// XF projection parameters (`0x1020..=0x1026`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Projection {
    /// Six raw projection coefficients (`p0..p5`).
    pub raw: [f32; 6],
    /// `0` = Perspective, `1` = Orthographic.
    pub ortho: bool,
}

impl Default for Projection {
    fn default() -> Self {
        Self { raw: [1.0, 0.0, 1.0, 0.0, -1.0, 0.0], ortho: true }
    }
}

state_struct!(Projection { raw, ortho });

/// Complete Flipper Transform Unit (XF) register state.
#[derive(Clone, Debug, PartialEq)]
pub struct XfState {
    /// Position / texture matrix RAM (`0x0000..0x0100`, 64 rows x 4 floats).
    pub pos_matrices: [f32; 256],
    /// Normal matrix RAM (`0x0400..0x0460`, 32 rows x 3 floats).
    pub normal_matrices: [f32; 96],
    /// Dual-texgen post-transform matrix RAM (`0x0500..0x0600`, 64 rows x 4 floats).
    pub post_matrices: [f32; 256],
    /// Eight hardware light objects (`0x0600..0x0680`).
    pub lights: [Light; 8],
    /// `CLIP_DISABLE` (`0x1005`).
    pub clip_disable: u32,
    /// `INVTXSPEC` (`0x1008`).
    pub invtxspec: u32,
    /// Active color channel count (`0x1009`, `0..=2`).
    pub num_chan: u32,
    /// Channel 0 & 1 ambient colors (`0x100A`, `0x100B`, big-endian `RRGGBBAA`).
    pub amb_color: [u32; 2],
    /// Channel 0 & 1 material colors (`0x100C`, `0x100D`, big-endian `RRGGBBAA`).
    pub mat_color: [u32; 2],
    /// Color channel 0 & 1 lighting control registers (`0x100E`, `0x100F`).
    pub color_chan: [u32; 2],
    /// Alpha channel 0 & 1 lighting control registers (`0x1010`, `0x1011`).
    pub alpha_chan: [u32; 2],
    /// Dual-texgen post-matrix transform enable (`0x1012`, bit 0).
    pub dual_tex_enabled: bool,
    /// Matrix index A (`0x1018`).
    pub matrix_index_a: u32,
    /// Matrix index B (`0x1019`).
    pub matrix_index_b: u32,
    /// Viewport transform parameters (`0x101A..=0x101F`).
    pub viewport: Viewport,
    /// Projection parameters (`0x1020..=0x1026`).
    pub projection: Projection,
    /// Number of active texgens (`0x103F`, `0..=8`).
    pub num_tex_gen: u32,
    /// Texgen configuration registers (`0x1040..=0x1047`).
    pub tex_mtx_info: [u32; 8],
    /// Dual-texgen post-matrix configuration registers (`0x1050..=0x1057`).
    pub post_mtx_info: [u32; 8],
}

impl Default for XfState {
    fn default() -> Self {
        let mut s = Self {
            pos_matrices: [0.0; 256],
            normal_matrices: [0.0; 96],
            post_matrices: [0.0; 256],
            lights: [Light::default(); 8],
            clip_disable: 0,
            invtxspec: 0,
            num_chan: 1,
            amb_color: [0; 2],
            mat_color: [0xFFFF_FFFF; 2],
            color_chan: [0; 2],
            alpha_chan: [0; 2],
            dual_tex_enabled: false,
            matrix_index_a: 0,
            matrix_index_b: 0,
            viewport: Viewport::default(),
            projection: Projection::default(),
            num_tex_gen: 0,
            tex_mtx_info: [0; 8],
            post_mtx_info: [0; 8],
        };
        // Initialize slot 0 matrices to identity so direct-clip-space draws work cleanly.
        s.pos_matrices[0] = 1.0;
        s.pos_matrices[5] = 1.0;
        s.pos_matrices[10] = 1.0;
        s.normal_matrices[0] = 1.0;
        s.normal_matrices[4] = 1.0;
        s.normal_matrices[8] = 1.0;
        s.post_matrices[0] = 1.0;
        s.post_matrices[5] = 1.0;
        s.post_matrices[10] = 1.0;
        s
    }
}

state_struct!(XfState {
    pos_matrices,
    normal_matrices,
    post_matrices,
    lights,
    clip_disable,
    invtxspec,
    num_chan,
    amb_color,
    mat_color,
    color_chan,
    alpha_chan,
    dual_tex_enabled,
    matrix_index_a,
    matrix_index_b,
    viewport,
    projection,
    num_tex_gen,
    tex_mtx_info,
    post_mtx_info,
});

/// Transformed vertex produced by the XF unit and consumed by clipping & rasterization.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct OutputVertex {
    /// Modelview-space position `(x, y, z)`.
    pub mv_pos: [f32; 3],
    /// Homogeneous clip-space position `(x, y, z, w)`.
    pub clip_pos: [f32; 4],
    /// Screen-space position `(x, y, z)` after perspective divide and viewport transform.
    pub screen_pos: [f32; 3],
    /// Transformed normal (`[0]`, normalized), tangent (`[1]`), and binormal (`[2]`).
    pub normal: [[f32; 3]; 3],
    /// Lit output colors for channels 0 and 1 in `[R, G, B, A]` float form (`0..=255`).
    pub color: [[f32; 4]; 2],
    /// Generated texture coordinates `(s, t, q)` for up to 8 texgens.
    pub tex_coords: [[f32; 3]; 8],
}

impl OutputVertex {
    /// Linearly interpolates between `a` (`t = 0`) and `b` (`t = 1`).
    #[must_use]
    pub fn lerp(t: f32, a: &Self, b: &Self) -> Self {
        let mut out = Self::default();
        for i in 0..3 {
            out.mv_pos[i] = a.mv_pos[i] + (b.mv_pos[i] - a.mv_pos[i]) * t;
            out.screen_pos[i] = a.screen_pos[i] + (b.screen_pos[i] - a.screen_pos[i]) * t;
        }
        for i in 0..4 {
            out.clip_pos[i] = a.clip_pos[i] + (b.clip_pos[i] - a.clip_pos[i]) * t;
        }
        for n in 0..3 {
            for c in 0..3 {
                out.normal[n][c] = a.normal[n][c] + (b.normal[n][c] - a.normal[n][c]) * t;
            }
        }
        for ch in 0..2 {
            for c in 0..4 {
                out.color[ch][c] = a.color[ch][c] + (b.color[ch][c] - a.color[ch][c]) * t;
            }
        }
        for tc in 0..8 {
            for c in 0..3 {
                out.tex_coords[tc][c] =
                    a.tex_coords[tc][c] + (b.tex_coords[tc][c] - a.tex_coords[tc][c]) * t;
            }
        }
        out
    }
}

impl XfState {
    /// Resets XF state to power-on defaults.
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Writes a single 32-bit word to XF address `reg`.
    pub fn write_reg(&mut self, reg: u16, val: u32) {
        if reg < 0x0100 {
            self.pos_matrices[reg as usize] = f32::from_bits(val);
            return;
        }
        if (0x0400..0x0460).contains(&reg) {
            self.normal_matrices[(reg - 0x0400) as usize] = f32::from_bits(val);
            return;
        }
        if (0x0500..0x0600).contains(&reg) {
            self.post_matrices[(reg - 0x0500) as usize] = f32::from_bits(val);
            return;
        }
        if (0x0600..0x0680).contains(&reg) {
            let off = (reg - 0x0600) as usize;
            self.lights[off / 16].write_word(off % 16, val);
            return;
        }
        match reg {
            addr::CLIP_DISABLE => self.clip_disable = val & 7,
            addr::INVTXSPEC => self.invtxspec = val & 0xFF,
            addr::NUM_CHAN => self.num_chan = val & 3,
            addr::AMB_COLOR_0 => self.amb_color[0] = val,
            addr::AMB_COLOR_1 => self.amb_color[1] = val,
            addr::MAT_COLOR_0 => self.mat_color[0] = val,
            addr::MAT_COLOR_1 => self.mat_color[1] = val,
            addr::COLOR_CHAN_0 => self.color_chan[0] = val,
            addr::COLOR_CHAN_1 => self.color_chan[1] = val,
            addr::ALPHA_CHAN_0 => self.alpha_chan[0] = val,
            addr::ALPHA_CHAN_1 => self.alpha_chan[1] = val,
            addr::DUAL_TEX => self.dual_tex_enabled = (val & 1) != 0,
            addr::MATRIX_INDEX_A => self.matrix_index_a = val,
            addr::MATRIX_INDEX_B => self.matrix_index_b = val,
            0x101A => self.viewport.wd = f32::from_bits(val),
            0x101B => self.viewport.ht = f32::from_bits(val),
            0x101C => self.viewport.z_range = f32::from_bits(val),
            0x101D => self.viewport.x_orig = f32::from_bits(val),
            0x101E => self.viewport.y_orig = f32::from_bits(val),
            0x101F => self.viewport.far_z = f32::from_bits(val),
            0x1020..=0x1025 => self.projection.raw[(reg - 0x1020) as usize] = f32::from_bits(val),
            0x1026 => self.projection.ortho = (val & 1) != 0,
            addr::NUM_TEX_GENS => self.num_tex_gen = val & 0x0F,
            0x1040..=0x1047 => self.tex_mtx_info[(reg - 0x1040) as usize] = val,
            0x1050..=0x1057 => self.post_mtx_info[(reg - 0x1050) as usize] = val,
            _ => {}
        }
    }

    /// Loads `count` big-endian 32-bit words starting at `base_addr`.
    pub fn load_xf_regs(&mut self, base_addr: u16, count: u8, bytes: &[u8]) {
        for i in 0..usize::from(count) {
            let off = i * 4;
            if off + 4 > bytes.len() {
                break;
            }
            let val =
                u32::from_be_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]);
            self.write_reg(base_addr.wrapping_add(i as u16), val);
        }
    }

    /// Transforms an [`InputVertex`] through position, normal, color/alpha lighting,
    /// and texture coordinate generation into an [`OutputVertex`].
    #[must_use]
    pub fn transform_vertex(&self, src: &InputVertex, bp: &BpState) -> OutputVertex {
        let mut dst = OutputVertex::default();
        self.transform_position(src, &mut dst);
        self.transform_normal(src, &mut dst);
        self.transform_color(src, &mut dst);
        self.transform_tex_coords(src, &mut dst, bp);
        dst
    }

    fn transform_position(&self, src: &InputVertex, dst: &mut OutputVertex) {
        let base = (usize::from(src.pos_mtx) * 4).min(self.pos_matrices.len() - 12);
        let m = &self.pos_matrices[base..base + 12];
        let [x, y, z] = src.position;
        let mv = [
            m[0] * x + m[1] * y + m[2] * z + m[3],
            m[4] * x + m[5] * y + m[6] * z + m[7],
            m[8] * x + m[9] * y + m[10] * z + m[11],
        ];
        dst.mv_pos = mv;

        let p = &self.projection.raw;
        if self.projection.ortho {
            dst.clip_pos = [p[0] * mv[0] + p[1], p[2] * mv[1] + p[3], p[4] * mv[2] + p[5], 1.0];
        } else {
            dst.clip_pos = [
                p[0] * mv[0] + p[1] * mv[2],
                p[2] * mv[1] + p[3] * mv[2],
                (p[4] * mv[2] + p[5]) * (1.0 - 1e-7),
                -mv[2],
            ];
        }
    }

    fn transform_normal(&self, src: &InputVertex, dst: &mut OutputVertex) {
        let base = (usize::from(src.pos_mtx & 31) * 3).min(self.normal_matrices.len() - 9);
        let m = &self.normal_matrices[base..base + 9];
        for n in 0..3 {
            let [x, y, z] = src.normal[n];
            dst.normal[n] = [
                m[0] * x + m[1] * y + m[2] * z,
                m[3] * x + m[4] * y + m[5] * z,
                m[6] * x + m[7] * y + m[8] * z,
            ];
        }
        dst.normal[0] = normalize3(dst.normal[0]);
    }

    fn transform_color(&self, src: &InputVertex, dst: &mut OutputVertex) {
        let chans = (self.num_chan as usize).min(2);
        for ch in 0..chans {
            let col_reg = self.color_chan[ch];
            let mat_src_vtx = (col_reg & 1) != 0;
            let enable_lit = ((col_reg >> 1) & 1) != 0;
            let light_mask = ((col_reg >> 2) & 0x0F) | (((col_reg >> 11) & 0x0F) << 4);
            let amb_src_vtx = ((col_reg >> 6) & 1) != 0;
            let diffuse_fn = (col_reg >> 7) & 3;
            let attn_fn = (col_reg >> 9) & 3;

            let mat_rgba =
                if mat_src_vtx { src.color[ch] } else { self.mat_color[ch].to_be_bytes() };

            let mut out_rgba = mat_rgba;
            if enable_lit {
                let amb_rgba =
                    if amb_src_vtx { src.color[ch] } else { self.amb_color[ch].to_be_bytes() };
                let mut accum =
                    [f32::from(amb_rgba[0]), f32::from(amb_rgba[1]), f32::from(amb_rgba[2])];
                for i in 0..8 {
                    if (light_mask & (1 << i)) != 0 {
                        self.accumulate_light_rgb(
                            dst.mv_pos,
                            dst.normal[0],
                            i,
                            diffuse_fn,
                            attn_fn,
                            &mut accum,
                        );
                    }
                }
                for c in 0..3 {
                    let l = (accum[c] as i32).clamp(0, 255);
                    out_rgba[c] = ((i32::from(mat_rgba[c]) * (l + (l >> 7))) >> 8) as u8;
                }
            }

            // Alpha lighting channel
            let alp_reg = self.alpha_chan[ch];
            let alp_mat_vtx = (alp_reg & 1) != 0;
            let alp_enable = ((alp_reg >> 1) & 1) != 0;
            let alp_mask = ((alp_reg >> 2) & 0x0F) | (((alp_reg >> 11) & 0x0F) << 4);
            let alp_amb_vtx = ((alp_reg >> 6) & 1) != 0;
            let alp_diff = (alp_reg >> 7) & 3;
            let alp_attn = (alp_reg >> 9) & 3;

            let mat_a =
                if alp_mat_vtx { src.color[ch][3] } else { (self.mat_color[ch] & 0xFF) as u8 };
            if alp_enable {
                let mut accum_a = if alp_amb_vtx {
                    f32::from(src.color[ch][3])
                } else {
                    f32::from((self.amb_color[ch] & 0xFF) as u8)
                };
                for i in 0..8 {
                    if (alp_mask & (1 << i)) != 0 {
                        self.accumulate_light_alpha(
                            dst.mv_pos,
                            dst.normal[0],
                            i,
                            alp_diff,
                            alp_attn,
                            &mut accum_a,
                        );
                    }
                }
                let l = (accum_a as i32).clamp(0, 255);
                out_rgba[3] = ((i32::from(mat_a) * (l + (l >> 7))) >> 8) as u8;
            } else {
                out_rgba[3] = mat_a;
            }

            dst.color[ch] = [
                f32::from(out_rgba[0]),
                f32::from(out_rgba[1]),
                f32::from(out_rgba[2]),
                f32::from(out_rgba[3]),
            ];
        }
    }

    fn compute_light_attenuation(
        light: &Light,
        ldir: &mut [f32; 3],
        normal: [f32; 3],
        diffuse_fn: u32,
        attn_fn: u32,
    ) -> f32 {
        match attn_fn {
            0 | 2 => {
                *ldir = normalize3(*ldir);
                if *ldir == [0.0, 0.0, 0.0] {
                    *ldir = normal;
                }
                1.0
            }
            1 => {
                // Specular attenuation
                *ldir = normalize3(*ldir);
                let attn =
                    if dot3(*ldir, normal) >= 0.0 { dot3(light.dir, normal).max(0.0) } else { 0.0 };
                let att_len = [1.0, attn, attn * attn];
                let dist_att =
                    if diffuse_fn != 0 { normalize3(light.dist_att) } else { light.dist_att };
                safe_div(dot3(att_len, light.cos_att).max(0.0), dot3(att_len, dist_att))
            }
            _ => {
                // Spot attenuation
                let dist2 = dot3(*ldir, *ldir);
                let dist = dist2.sqrt();
                if dist > 0.0 {
                    ldir[0] /= dist;
                    ldir[1] /= dist;
                    ldir[2] /= dist;
                }
                let attn = dot3(*ldir, light.dir).max(0.0);
                let cos_att =
                    light.cos_att[0] + light.cos_att[1] * attn + light.cos_att[2] * attn * attn;
                let dist_att =
                    light.dist_att[0] + light.dist_att[1] * dist + light.dist_att[2] * dist2;
                safe_div(cos_att.max(0.0), dist_att)
            }
        }
    }

    fn accumulate_light_rgb(
        &self,
        pos: [f32; 3],
        normal: [f32; 3],
        light_idx: usize,
        diffuse_fn: u32,
        attn_fn: u32,
        accum: &mut [f32; 3],
    ) {
        let light = &self.lights[light_idx];
        let mut ldir = [light.pos[0] - pos[0], light.pos[1] - pos[1], light.pos[2] - pos[2]];
        let attn = Self::compute_light_attenuation(light, &mut ldir, normal, diffuse_fn, attn_fn);
        let diff = match diffuse_fn {
            0 => 1.0,
            1 => dot3(ldir, normal),
            _ => dot3(ldir, normal).max(0.0),
        };
        let scale = attn * diff;
        accum[0] += f32::from(light.color[0]) * scale;
        accum[1] += f32::from(light.color[1]) * scale;
        accum[2] += f32::from(light.color[2]) * scale;
    }

    fn accumulate_light_alpha(
        &self,
        pos: [f32; 3],
        normal: [f32; 3],
        light_idx: usize,
        diffuse_fn: u32,
        attn_fn: u32,
        accum: &mut f32,
    ) {
        let light = &self.lights[light_idx];
        let mut ldir = [light.pos[0] - pos[0], light.pos[1] - pos[1], light.pos[2] - pos[2]];
        let attn = Self::compute_light_attenuation(light, &mut ldir, normal, diffuse_fn, attn_fn);
        let diff = match diffuse_fn {
            0 => 1.0,
            1 => dot3(ldir, normal),
            _ => dot3(ldir, normal).max(0.0),
        };
        *accum += f32::from(light.color[3]) * attn * diff;
    }

    fn transform_tex_coords(&self, src: &InputVertex, dst: &mut OutputVertex, bp: &BpState) {
        let count = (self.num_tex_gen as usize).min(8);
        for i in 0..count {
            let info = self.tex_mtx_info[i];
            let proj_stq = ((info >> 1) & 1) != 0;
            let input_abc1 = ((info >> 2) & 1) != 0;
            let texgen_type = (info >> 4) & 7;
            let source_row = (info >> 7) & 0x1F;
            let emboss_src = ((info >> 12) & 7) as usize;
            let emboss_light = ((info >> 15) & 7) as usize;

            match texgen_type {
                0 => {
                    // Regular matrix transform
                    let mut in_v = match source_row {
                        0 => src.position,
                        1 => src.normal[0],
                        3 => src.normal[1],
                        4 => src.normal[2],
                        5..=12 => {
                            let tc = src.tex_coords[(source_row - 5) as usize];
                            [tc[0], tc[1], 1.0]
                        }
                        _ => [0.0, 0.0, 1.0],
                    };
                    for c in &mut in_v {
                        if c.is_nan() {
                            *c = 1.0;
                        }
                    }

                    let base = (usize::from(src.tex_mtx[i]) * 4).min(self.pos_matrices.len() - 12);
                    let m = &self.pos_matrices[base..base + 12];
                    let mut out = if input_abc1 {
                        let ox = m[0] * in_v[0] + m[1] * in_v[1] + m[2] * in_v[2] + m[3];
                        let oy = m[4] * in_v[0] + m[5] * in_v[1] + m[6] * in_v[2] + m[7];
                        let oz = if proj_stq {
                            m[8] * in_v[0] + m[9] * in_v[1] + m[10] * in_v[2] + m[11]
                        } else {
                            1.0
                        };
                        [ox, oy, oz]
                    } else {
                        let ox = m[0] * in_v[0] + m[1] * in_v[1] + m[2] + m[3];
                        let oy = m[4] * in_v[0] + m[5] * in_v[1] + m[6] + m[7];
                        let oz = if proj_stq {
                            m[8] * in_v[0] + m[9] * in_v[1] + m[10] + m[11]
                        } else {
                            1.0
                        };
                        [ox, oy, oz]
                    };

                    if self.dual_tex_enabled {
                        let post = self.post_mtx_info[i];
                        let p_idx = (post & 0x3F) as usize;
                        let p_norm = ((post >> 8) & 1) != 0;
                        let p_base = (p_idx * 4).min(self.post_matrices.len() - 12);
                        let pm = &self.post_matrices[p_base..p_base + 12];
                        let tv = if p_norm { normalize3(out) } else { out };
                        out = [
                            pm[0] * tv[0] + pm[1] * tv[1] + pm[2] * tv[2] + pm[3],
                            pm[4] * tv[0] + pm[5] * tv[1] + pm[6] * tv[2] + pm[7],
                            pm[8] * tv[0] + pm[9] * tv[1] + pm[10] * tv[2] + pm[11],
                        ];
                    }

                    if out[2] == 0.0 {
                        out[0] = (out[0] * 0.5).clamp(-1.0, 1.0);
                        out[1] = (out[1] * 0.5).clamp(-1.0, 1.0);
                    }
                    dst.tex_coords[i] = out;
                }
                1 => {
                    // Emboss bump mapping
                    let light = &self.lights[emboss_light];
                    let ldir = normalize3([
                        light.pos[0] - dst.mv_pos[0],
                        light.pos[1] - dst.mv_pos[1],
                        light.pos[2] - dst.mv_pos[2],
                    ]);
                    let d1 = dot3(ldir, dst.normal[1]);
                    let d2 = dot3(ldir, dst.normal[2]);
                    let base_tc = dst.tex_coords[emboss_src];
                    dst.tex_coords[i] = [base_tc[0] + d1, base_tc[1] + d2, base_tc[2]];
                }
                2 => {
                    dst.tex_coords[i] = [dst.color[0][0] / 255.0, dst.color[0][1] / 255.0, 1.0];
                }
                3 => {
                    dst.tex_coords[i] = [dst.color[1][0] / 255.0, dst.color[1][1] / 255.0, 1.0];
                }
                _ => {
                    dst.tex_coords[i] = [0.0, 0.0, 1.0];
                }
            }
        }

        for i in 0..count {
            let s_scale = ((bp.tex_coords[i].s & 0xFFFF) + 1) as f32;
            let t_scale = ((bp.tex_coords[i].t & 0xFFFF) + 1) as f32;
            dst.tex_coords[i][0] *= s_scale;
            dst.tex_coords[i][1] *= t_scale;
        }
    }

    /// Performs perspective divide and viewport mapping on `v.clip_pos` into `v.screen_pos`.
    pub fn perspective_divide(&self, v: &mut OutputVertex) {
        let inv_w = if v.clip_pos[3] != 0.0 { 1.0 / v.clip_pos[3] } else { 0.0 };
        v.screen_pos[0] = v.clip_pos[0] * inv_w * self.viewport.wd + self.viewport.x_orig;
        v.screen_pos[1] = v.clip_pos[1] * inv_w * self.viewport.ht + self.viewport.y_orig;
        v.screen_pos[2] = v.clip_pos[2] * inv_w * self.viewport.z_range + self.viewport.far_z;
    }

    /// Returns true if the triangle `(v0, v1, v2)` is back-facing in clip space.
    #[must_use]
    pub fn is_backface(&self, v0: &OutputVertex, v1: &OutputVertex, v2: &OutputVertex) -> bool {
        let [x0, y0, _, w0] = v0.clip_pos;
        let [x1, y1, _, w1] = v1.clip_pos;
        let [x2, y2, _, w2] = v2.clip_pos;
        let normal_z =
            (x0 * w2 - x2 * w0) * y1 + (x2 * y0 - x0 * y2) * w1 + (y2 * w0 - y0 * w2) * x1;
        let mut backface = normal_z <= 0.0;
        if self.viewport.ht > 0.0 {
            backface = !backface;
        }
        backface
    }
}

/// Computes the 6-bit frustum outcode for `v.clip_pos`.
#[must_use]
pub fn clip_mask(v: &OutputVertex) -> u8 {
    let [x, y, z, w] = v.clip_pos;
    let mut mask = 0u8;
    if w - x < 0.0 {
        mask |= 0x01;
    }
    if x + w < 0.0 {
        mask |= 0x02;
    }
    if w - y < 0.0 {
        mask |= 0x04;
    }
    if y + w < 0.0 {
        mask |= 0x08;
    }
    if w * z > 0.0 {
        mask |= 0x10;
    }
    if z + w < 0.0 {
        mask |= 0x20;
    }
    mask
}

/// Pre-allocated Sutherland-Hodgman triangle clipper (zero heap allocations).
#[derive(Clone, Debug)]
pub struct TriangleClipper {
    verts: [OutputVertex; 36],
    in_list: [usize; 16],
    out_list: [usize; 16],
}

impl Default for TriangleClipper {
    fn default() -> Self {
        Self { verts: [OutputVertex::default(); 36], in_list: [0; 16], out_list: [0; 16] }
    }
}

impl TriangleClipper {
    /// Clips triangle `(v0, v1, v2)` against the Flipper view frustum (`-w <= x,y <= w`, `-w <= z <= 0`),
    /// writing resulting triangle vertex triplets into `out_tris` and returning the triangle count.
    pub fn clip_triangle(
        &mut self,
        v0: OutputVertex,
        v1: OutputVertex,
        v2: OutputVertex,
        disable_clip: bool,
        out_tris: &mut [(OutputVertex, OutputVertex, OutputVertex); 12],
    ) -> usize {
        let m0 = clip_mask(&v0);
        let m1 = clip_mask(&v1);
        let m2 = clip_mask(&v2);
        if (m0 & m1 & m2) != 0 {
            return 0;
        }
        let mask = m0 | m1 | m2;
        if mask == 0
            || (disable_clip
                && v0.clip_pos[3] >= 0.0
                && v1.clip_pos[3] >= 0.0
                && v2.clip_pos[3] >= 0.0)
        {
            out_tris[0] = (v0, v1, v2);
            return 1;
        }

        self.verts[0] = v0;
        self.verts[1] = v1;
        self.verts[2] = v2;
        let mut num_verts = 3usize;
        let mut n = 3usize;
        self.in_list[0] = 0;
        self.in_list[1] = 1;
        self.in_list[2] = 2;

        // Flipper clip planes:
        // +X: -x + w >= 0, -X: x + w >= 0
        // +Y: -y + w >= 0, -Y: y + w >= 0
        // +Z (near = 0): -z >= 0 (or Dolphin uses (0,0,0,1) for w >= 0 and (0,0,-1,0) for z <= 0)
        // -Z (far = -w): z + w >= 0
        const PLANES: [(u8, [f32; 4]); 6] = [
            (0x01, [-1.0, 0.0, 0.0, 1.0]),
            (0x02, [1.0, 0.0, 0.0, 1.0]),
            (0x04, [0.0, -1.0, 0.0, 1.0]),
            (0x08, [0.0, 1.0, 0.0, 1.0]),
            (0x10, [0.0, 0.0, -1.0, 0.0]),
            (0x20, [0.0, 0.0, 1.0, 1.0]),
        ];

        for &(bit, plane) in &PLANES {
            if (mask & bit) == 0 {
                continue;
            }
            let mut idx_prev = self.in_list[0];
            let mut dp_prev = dot4(self.verts[idx_prev].clip_pos, plane);
            let mut out_count = 0usize;
            self.in_list[n] = self.in_list[0];

            for j in 1..=n {
                let idx = self.in_list[j];
                let dp = dot4(self.verts[idx].clip_pos, plane);
                if dp_prev >= 0.0 && out_count < self.out_list.len() {
                    self.out_list[out_count] = idx_prev;
                    out_count += 1;
                }
                if ((dp <= 0.0 && dp_prev > 0.0) || (dp > 0.0 && dp_prev <= 0.0))
                    && num_verts < self.verts.len()
                    && out_count < self.out_list.len()
                {
                    let new_v = if dp < 0.0 {
                        let t = dp / (dp - dp_prev);
                        OutputVertex::lerp(t, &self.verts[idx], &self.verts[idx_prev])
                    } else {
                        let t = dp_prev / (dp_prev - dp);
                        OutputVertex::lerp(t, &self.verts[idx_prev], &self.verts[idx])
                    };
                    self.verts[num_verts] = new_v;
                    self.out_list[out_count] = num_verts;
                    num_verts += 1;
                    out_count += 1;
                }
                idx_prev = idx;
                dp_prev = dp;
            }

            if out_count < 3 {
                return 0;
            }
            self.in_list[..out_count].copy_from_slice(&self.out_list[..out_count]);
            n = out_count;
        }

        let mut tri_count = 0usize;
        let v_root = self.verts[self.in_list[0]];
        for j in 2..n {
            if tri_count >= out_tris.len() {
                break;
            }
            out_tris[tri_count] =
                (v_root, self.verts[self.in_list[j - 1]], self.verts[self.in_list[j]]);
            tri_count += 1;
        }
        tri_count
    }

    /// Clips a line segment `(v0, v1)` against the frustum, returning the clipped endpoints if visible.
    #[must_use]
    pub fn clip_line(v0: OutputVertex, v1: OutputVertex) -> Option<(OutputVertex, OutputVertex)> {
        let m0 = clip_mask(&v0);
        let m1 = clip_mask(&v1);
        if (m0 & m1) != 0 {
            return None;
        }
        let mask = m0 | m1;
        if mask == 0 {
            return Some((v0, v1));
        }

        let mut t0 = 0.0f32;
        let mut t1 = 0.0f32;
        const PLANES: [(u8, [f32; 4]); 6] = [
            (0x01, [-1.0, 0.0, 0.0, 1.0]),
            (0x02, [1.0, 0.0, 0.0, 1.0]),
            (0x04, [0.0, -1.0, 0.0, 1.0]),
            (0x08, [0.0, 1.0, 0.0, 1.0]),
            (0x10, [0.0, 0.0, -1.0, 0.0]),
            (0x20, [0.0, 0.0, 1.0, 1.0]),
        ];
        for &(bit, plane) in &PLANES {
            if (mask & bit) == 0 {
                continue;
            }
            let dp0 = dot4(v0.clip_pos, plane);
            let dp1 = dot4(v1.clip_pos, plane);
            if dp0 < 0.0 && dp1 < 0.0 {
                return None;
            }
            if dp1 < 0.0 {
                let t = dp1 / (dp1 - dp0);
                if t > t1 {
                    t1 = t;
                }
            } else if dp0 < 0.0 {
                let t = dp0 / (dp0 - dp1);
                if t > t0 {
                    t0 = t;
                }
            }
        }
        if t0 + t1 > 1.0 {
            return None;
        }
        let out0 = if m0 != 0 { OutputVertex::lerp(t0, &v0, &v1) } else { v0 };
        let out1 = if m1 != 0 { OutputVertex::lerp(t1, &v1, &v0) } else { v1 };
        Some((out0, out1))
    }
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn dot4(a: [f32; 4], b: [f32; 4]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
}

#[inline]
fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let len2 = dot3(v, v);
    if len2 > 0.0 {
        let inv = 1.0 / len2.sqrt();
        [v[0] * inv, v[1] * inv, v[2] * inv]
    } else {
        [0.0, 0.0, 0.0]
    }
}

#[inline]
fn safe_div(n: f32, d: f32) -> f32 {
    if d == 0.0 { if n > 0.0 { 1.0 } else { 0.0 } } else { n / d }
}
