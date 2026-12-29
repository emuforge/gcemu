//! Pipeline key specialization, Flipper block-tiled texture cache with fast
//! 64-bit word content hashing, epoch-based draw-call caching, GPU-resident
//! EFB-to-Texture tracking, and disk-persisted `VkPipelineCache` helpers.

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasher, Hasher};
use std::path::{Path, PathBuf};

use gc_gx::bp::{BpState, PixelFormat, reg};
use gc_gx::events::Primitive;
use gc_gx::texture::{TextureFormat, TlutFormat, decode_texel_rgba8_tmem, decode_texture};

/// Fast zero-dependency non-cryptographic 64-bit `FxHasher` for internal
/// Vulkan pipeline, descriptor-set, and texture lookup tables (eliminating
/// per-draw SipHash overhead on hot render loops).
#[derive(Clone, Copy, Debug, Default)]
pub struct FxHasher {
    hash: u64,
}

impl FxHasher {
    const K: u64 = 0x517C_C1B7_2722_0A95;

    #[inline(always)]
    fn mix(&mut self, word: u64) {
        self.hash = (self.hash.rotate_left(5) ^ word).wrapping_mul(Self::K);
    }
}

impl Hasher for FxHasher {
    #[inline(always)]
    fn finish(&self) -> u64 {
        self.hash
    }

    #[inline(always)]
    fn write(&mut self, bytes: &[u8]) {
        let (chunks, rem) = bytes.as_chunks::<8>();
        for &c in chunks {
            self.mix(u64::from_ne_bytes(c));
        }
        let (chunks4, rem4) = rem.as_chunks::<4>();
        for &c in chunks4 {
            self.mix(u64::from(u32::from_ne_bytes(c)));
        }
        for &b in rem4 {
            self.mix(u64::from(b));
        }
    }

    #[inline(always)]
    fn write_u8(&mut self, i: u8) {
        self.mix(u64::from(i));
    }

    #[inline(always)]
    fn write_u16(&mut self, i: u16) {
        self.mix(u64::from(i));
    }

    #[inline(always)]
    fn write_u32(&mut self, i: u32) {
        self.mix(u64::from(i));
    }

    #[inline(always)]
    fn write_u64(&mut self, i: u64) {
        self.mix(i);
    }

    #[inline(always)]
    fn write_usize(&mut self, i: usize) {
        self.mix(i as u64);
    }
}

/// Zero-size [`BuildHasher`] producing [`FxHasher`] instances.
#[derive(Clone, Copy, Debug, Default)]
pub struct FxBuildHasher;

impl BuildHasher for FxBuildHasher {
    type Hasher = FxHasher;

    #[inline(always)]
    fn build_hasher(&self) -> FxHasher {
        FxHasher { hash: 0 }
    }
}

/// Fast internal hash map using [`FxBuildHasher`].
pub type FxHashMap<K, V> = HashMap<K, V, FxBuildHasher>;

/// Fast internal hash set using [`FxBuildHasher`].
pub type FxHashSet<K> = HashSet<K, FxBuildHasher>;

/// Compact 16-byte Dolphin-style per-stage TEV specialization descriptor
/// (corresponding to Dolphin `pixel_shader_uid_data::stagehash[i]`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct TevStageUid {
    /// Packed `TEV_COLOR_ENV` (`24` bits: `d, c, b, a, bias, op, clamp, scale, dest`).
    pub cc: u32,
    /// Packed `TEV_ALPHA_ENV` (`24` bits) with `rswap`/`tswap` bits (`0..4`) zeroed
    /// because swap tables are resolved directly into `swaps`.
    pub ac: u32,
    /// Packed order: `texmap[2:0] | (texcoord[2:0] << 3) | (tex_en << 6) | (chan[2:0] << 7)`.
    pub order: u16,
    /// Packed konst selectors: `kc[4:0]` (only if used by `cc`) | `(ka[4:0] << 8)` (only if used by `ac`).
    pub ksel: u16,
    /// Resolved 4-channel swap tables: `ras_swap[7:0]` | `(tex_swap[7:0] << 8)` (`0xE4` = identity).
    pub swaps: u16,
    /// Reserved padding (always zero).
    pub _pad: u16,
    /// Packed 21-bit `IND_CMD` (only populated when `num_ind_stages > 0`).
    pub ind_cmd: u32,
}

impl TevStageUid {
    /// Zeroed stage descriptor (const-constructible for `to_uber_key`).
    pub const ZERO: Self = Self { cc: 0, ac: 0, order: 0, ksel: 0, swaps: 0, _pad: 0, ind_cmd: 0 };

    /// Identity 4-channel swap (`[0, 1, 2, 3]` -> `0 | (1<<2) | (2<<4) | (3<<6)`).
    pub const IDENTITY_SWAP: u8 = 0xE4;

    /// Returns whether texture sampling is enabled for this TEV stage.
    #[inline]
    #[must_use]
    pub const fn tex_en(self) -> bool {
        ((self.order >> 6) & 1) != 0
    }

    /// Returns the constant texture map unit (`0..=7`).
    #[inline]
    #[must_use]
    pub const fn texmap(self) -> u8 {
        (self.order & 7) as u8
    }

    /// Returns the constant texture coordinate index (`0..=7`).
    #[inline]
    #[must_use]
    pub const fn texcoord(self) -> u8 {
        ((self.order >> 3) & 7) as u8
    }

    /// Returns the constant rasterized color channel (`0, 1, 5, 6, 7`).
    #[inline]
    #[must_use]
    pub const fn chan(self) -> u8 {
        ((self.order >> 7) & 7) as u8
    }

    /// Returns the constant color `KONST` selector (`0..=31`).
    #[inline]
    #[must_use]
    pub const fn kc(self) -> u8 {
        (self.ksel & 0x1F) as u8
    }

    /// Returns the constant alpha `KONST` selector (`0..=31`).
    #[inline]
    #[must_use]
    pub const fn ka(self) -> u8 {
        ((self.ksel >> 8) & 0x1F) as u8
    }

    /// Returns the resolved rasterized color swap mask (`r | (g<<2) | (b<<4) | (a<<6)`).
    #[inline]
    #[must_use]
    pub const fn ras_swap(self) -> u8 {
        (self.swaps & 0xFF) as u8
    }

    /// Returns the resolved texture sample swap mask (`r | (g<<2) | (b<<4) | (a<<6)`).
    #[inline]
    #[must_use]
    pub const fn tex_swap(self) -> u8 {
        ((self.swaps >> 8) & 0xFF) as u8
    }
}

#[inline]
const fn pack_swap_table(sw: [usize; 4]) -> u8 {
    ((sw[0] as u8) & 3)
        | (((sw[1] as u8) & 3) << 2)
        | (((sw[2] as u8) & 3) << 4)
        | (((sw[3] as u8) & 3) << 6)
}

#[inline]
const fn cc_uses_input(cc: u32, id: u32) -> bool {
    (cc & 15) == id || ((cc >> 4) & 15) == id || ((cc >> 8) & 15) == id || ((cc >> 12) & 15) == id
}

#[inline]
const fn ac_uses_input(ac: u32, id: u32) -> bool {
    ((ac >> 4) & 7) == id
        || ((ac >> 7) & 7) == id
        || ((ac >> 10) & 7) == id
        || ((ac >> 13) & 7) == id
}

/// Evaluates Dolphin's compile-time alpha test pretest (`0 = Pass`, `1 = Fail`, `2 = Dynamic`).
#[inline]
const fn alpha_test_pretest(comp0: u32, comp1: u32, logic: u32) -> u8 {
    match logic {
        // AND
        0 => {
            if comp0 == 7 && comp1 == 7 {
                0
            } else if comp0 == 0 || comp1 == 0 {
                1
            } else {
                2
            }
        }
        // OR
        1 => {
            if comp0 == 7 || comp1 == 7 {
                0
            } else if comp0 == 0 && comp1 == 0 {
                1
            } else {
                2
            }
        }
        // XOR
        2 => {
            if (comp0 == 7 && comp1 == 0) || (comp0 == 0 && comp1 == 7) {
                0
            } else if (comp0 == 0 && comp1 == 0) || (comp0 == 7 && comp1 == 7) {
                1
            } else {
                2
            }
        }
        // XNOR
        _ => {
            if (comp0 == 7 && comp1 == 7) || (comp0 == 0 && comp1 == 0) {
                0
            } else if (comp0 == 7 && comp1 == 0) || (comp0 == 0 && comp1 == 7) {
                1
            } else {
                2
            }
        }
    }
}

/// Canonical key identifying a specialized Vulkan graphics pipeline for Flipper GX
/// (Dolphin `PixelShaderUid` + compact `VertexShaderUid` + fixed-function raster state).
#[derive(Clone, Copy, Debug)]
pub struct PipelineKey {
    /// Active TEV stage count (`1..=16`).
    pub num_tev_stages: u8,
    /// Active vertex color channels interpolated from VS -> FS (`0..=2`).
    pub num_color_chans: u8,
    /// Active texcoord outputs interpolated from VS -> FS as `vec3` (`0..=8`).
    pub num_tex_gens: u8,
    /// Active indirect texture stages (`0..=4`).
    pub num_ind_stages: u8,
    /// True if vertex shader must emit line/point quad corner expansion (`Points`/`Lines`).
    pub prim_has_corner: bool,
    /// True if indirect texturing stages are enabled (`num_ind_stages > 0`).
    pub has_indirect: bool,
    /// True if any active TEV stage uses compare mode (`c_bias == 3 || a_bias == 3`).
    pub has_tev_compare: bool,
    /// Alpha test pretest: `0` = Always Pass (no `OpKill`), `1` = Always Fail, `2` = Dynamic.
    pub alpha_test_mode: u8,
    /// Packed alpha compare ops (`comp0 | (comp1 << 3) | (logic << 6)`) when `alpha_test_mode == 2`.
    pub alpha_test_ops: u8,
    /// True if alpha test can reject pixels (`alpha_test_mode != 0`).
    pub alpha_test_enabled: bool,
    /// Flipper `ZCompLoc` (`ZCONTROL[6]`): depth test before alpha test.
    pub early_z: bool,
    /// Active fog curve (`0` = disabled, `2` = Lin, `4` = Exp, `5` = Exp2, `6` = BackExp, `7` = BackExp2).
    pub fog_type: u8,
    /// True if fog projection is orthographic (`FOG_PARAM_3[20]`, only when `fog_type != 0`).
    pub fog_ortho: bool,
    /// True if fog range adjustment is enabled (`FOG_RANGE[10]`, only when `fog_type != 0`).
    pub fog_range_enabled: bool,
    /// True if fog is enabled (`fog_type != 0`).
    pub fog_enabled: bool,
    /// Z-texture operation (`0` = Disabled, `1` = Add, `2` = Replace).
    pub ztex_op: u8,
    /// Z-texture format (`0` = U8, `1` = U16, `2` = U24, only when `ztex_op != 0`).
    pub ztex_fmt: u8,
    /// True if fragment shader writes `gl_FragDepth` via Z-texture (`ztex_op != 0 && !early_z`).
    pub ztex_depth_write: bool,
    /// True if Z-freeze (`GENMODE[19]`) overrides fragment depth from the reference triangle plane.
    pub zfreeze: bool,
    /// Depth test enabled (`ZMODE[0]`).
    pub depth_test: bool,
    /// Depth write enabled (`ZMODE[4]`).
    pub depth_write: bool,
    /// Depth compare op (`ZMODE[3:1]`).
    pub depth_func: u8,
    /// Blend enabled (`BLENDMODE[0]`).
    pub blend_enable: bool,
    /// Blend subtract (`BLENDMODE[11]`).
    pub blend_subtract: bool,
    /// Source blend factor (`BLENDMODE[10:8]`).
    pub src_factor: u8,
    /// Destination blend factor (`BLENDMODE[7:5]`).
    pub dst_factor: u8,
    /// Logic op enabled (`!blend_enable && BLENDMODE[1]`).
    pub logic_op_enable: bool,
    /// Logic op mode (`BLENDMODE[15:12]`).
    pub logic_mode: u8,
    /// Color write enabled (`BLENDMODE[3]`).
    pub color_write: bool,
    /// Alpha write enabled (`BLENDMODE[4]`).
    pub alpha_write: bool,
    /// True if EFB pixel format carries an alpha channel (`RGBA6_Z24`).
    pub target_has_alpha: bool,
    /// True if constant destination alpha override (`BPMEM_DSTALPHA[8]`) is active.
    pub dst_alpha_enable: bool,
    /// Cull mode (`GENMODE[15:14]`, forced to `0` for points and lines).
    pub cull_mode: u8,
    /// True if using the full 16-stage hybrid ubershader instead of specialized shader.
    pub is_uber: bool,
    /// Indirect stage references (`texmap | (texcoord << 3)` for `0..num_ind_stages`).
    pub ind_ref: [u8; 4],
    /// Specialized per-stage TEV configurations (`0..num_tev_stages` active when `!is_uber`).
    pub stages: [TevStageUid; 16],
}

impl PartialEq for PipelineKey {
    fn eq(&self, other: &Self) -> bool {
        if self.is_uber != other.is_uber
            || self.depth_test != other.depth_test
            || self.depth_write != other.depth_write
            || self.depth_func != other.depth_func
            || self.blend_enable != other.blend_enable
            || self.blend_subtract != other.blend_subtract
            || self.src_factor != other.src_factor
            || self.dst_factor != other.dst_factor
            || self.logic_op_enable != other.logic_op_enable
            || self.logic_mode != other.logic_mode
            || self.color_write != other.color_write
            || self.alpha_write != other.alpha_write
            || self.target_has_alpha != other.target_has_alpha
            || self.dst_alpha_enable != other.dst_alpha_enable
            || self.cull_mode != other.cull_mode
        {
            return false;
        }
        if self.is_uber {
            return true;
        }
        if self.num_tev_stages != other.num_tev_stages
            || self.num_color_chans != other.num_color_chans
            || self.num_tex_gens != other.num_tex_gens
            || self.num_ind_stages != other.num_ind_stages
            || self.prim_has_corner != other.prim_has_corner
            || self.has_indirect != other.has_indirect
            || self.has_tev_compare != other.has_tev_compare
            || self.alpha_test_mode != other.alpha_test_mode
            || self.alpha_test_ops != other.alpha_test_ops
            || self.early_z != other.early_z
            || self.fog_type != other.fog_type
            || self.fog_ortho != other.fog_ortho
            || self.fog_range_enabled != other.fog_range_enabled
            || self.ztex_op != other.ztex_op
            || self.ztex_fmt != other.ztex_fmt
            || self.ztex_depth_write != other.ztex_depth_write
            || self.zfreeze != other.zfreeze
            || self.ind_ref != other.ind_ref
        {
            return false;
        }
        let n = usize::from(self.num_tev_stages).min(16);
        self.stages[..n] == other.stages[..n]
    }
}

impl Eq for PipelineKey {}

impl std::hash::Hash for PipelineKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        let fixed_bits: u64 = u64::from(self.is_uber)
            | (u64::from(self.depth_test) << 1)
            | (u64::from(self.depth_write) << 2)
            | (u64::from(self.depth_func) << 3)
            | (u64::from(self.blend_enable) << 6)
            | (u64::from(self.blend_subtract) << 7)
            | (u64::from(self.src_factor) << 8)
            | (u64::from(self.dst_factor) << 11)
            | (u64::from(self.logic_op_enable) << 14)
            | (u64::from(self.logic_mode) << 15)
            | (u64::from(self.color_write) << 19)
            | (u64::from(self.alpha_write) << 20)
            | (u64::from(self.target_has_alpha) << 21)
            | (u64::from(self.dst_alpha_enable) << 22)
            | (u64::from(self.cull_mode) << 23);
        state.write_u64(fixed_bits);
        if self.is_uber {
            return;
        }
        let shader_hdr: u64 = u64::from(self.num_tev_stages)
            | (u64::from(self.num_color_chans) << 5)
            | (u64::from(self.num_tex_gens) << 7)
            | (u64::from(self.num_ind_stages) << 11)
            | (u64::from(self.prim_has_corner) << 14)
            | (u64::from(self.alpha_test_mode) << 15)
            | (u64::from(self.alpha_test_ops) << 17)
            | (u64::from(self.early_z) << 25)
            | (u64::from(self.fog_type) << 26)
            | (u64::from(self.fog_ortho) << 29)
            | (u64::from(self.fog_range_enabled) << 30)
            | (u64::from(self.ztex_op) << 31)
            | (u64::from(self.ztex_fmt) << 33)
            | (u64::from(self.ztex_depth_write) << 35)
            | (u64::from(self.zfreeze) << 36);
        state.write_u64(shader_hdr);
        if self.num_ind_stages > 0 {
            state.write_u32(u32::from_ne_bytes(self.ind_ref));
        }
        let n = usize::from(self.num_tev_stages).min(16);
        for st in &self.stages[..n] {
            state.write_u32(st.cc);
            state.write_u32(st.ac);
            state.write_u16(st.order);
            state.write_u16(st.ksel);
            state.write_u16(st.swaps);
            if st.ind_cmd != 0 {
                state.write_u32(st.ind_cmd);
            }
        }
    }
}

impl PipelineKey {
    /// Derives a [`PipelineKey`] directly from the current Flipper [`BpState`]
    /// assuming triangle topology.
    #[must_use]
    pub fn from_bp(bp: &BpState, is_uber: bool) -> Self {
        Self::from_bp_with_prim(bp, Primitive::Triangles, is_uber)
    }

    /// Derives a [`PipelineKey`] from `bp` and the primitive topology `prim`,
    /// disabling face culling for `Points`, `Lines`, and `LineStrip` per Flipper hardware.
    #[must_use]
    pub fn from_bp_with_prim(bp: &BpState, prim: Primitive, is_uber: bool) -> Self {
        Self::from_bp_with_prim_and_flip(bp, prim, is_uber, false)
    }

    /// Derives a [`PipelineKey`] from `bp`, primitive topology `prim`, and viewport
    /// handedness flip (`(viewport.wd < 0) ^ (viewport.ht > 0)` swaps `Front <-> Back`).
    #[must_use]
    pub fn from_bp_with_prim_and_flip(
        bp: &BpState,
        prim: Primitive,
        is_uber: bool,
        flip_cull: bool,
    ) -> Self {
        let zmode = bp.regs[reg::ZMODE as usize];
        let blend = bp.regs[reg::BLENDMODE as usize];
        let gen_mode = bp.regs[reg::GENMODE as usize];

        let blend_enable = (blend & 1) != 0;
        let logic_op_enable = !blend_enable && ((blend >> 1) & 1) != 0;
        let target_has_alpha = bp.pixel_format() == PixelFormat::Rgba6Z24;
        let color_write = ((blend >> 3) & 1) != 0;
        let alpha_write = target_has_alpha && ((blend >> 4) & 1) != 0;
        let dst_alpha_enable = ((bp.regs[reg::CONSTANT_ALPHA as usize] >> 8) & 1) != 0
            && alpha_write
            && target_has_alpha;

        // Canonicalize disabled fixed-function fields so stale register bits left over
        // from prior draws never trigger duplicate Vulkan pipeline or ubershader compiles.
        let depth_test = (zmode & 1) != 0;
        let depth_write = depth_test && ((zmode >> 4) & 1) != 0;
        let depth_func = if depth_test { ((zmode >> 1) & 7) as u8 } else { 7 };

        let blend_subtract = blend_enable && ((blend >> 11) & 1) != 0;
        let (src_factor, dst_factor) = if blend_enable && !blend_subtract {
            let strip_da = |f: u8| match f {
                6 => 1, // DstAlpha -> One when target has no alpha
                7 => 0, // InvDstAlpha -> Zero when target has no alpha
                _ => f,
            };
            let sf = ((blend >> 8) & 7) as u8;
            let df = ((blend >> 5) & 7) as u8;
            if target_has_alpha { (sf, df) } else { (strip_da(sf), strip_da(df)) }
        } else {
            (0, 0)
        };
        let logic_mode = if logic_op_enable { ((blend >> 12) & 0x0F) as u8 } else { 0 };

        let prim_has_corner =
            matches!(prim, Primitive::Lines | Primitive::LineStrip | Primitive::Points);
        let raw_cull = ((gen_mode >> 14) & 3) as u8;
        let cull_mode = if prim_has_corner {
            0
        } else if flip_cull {
            match raw_cull {
                1 => 2,
                2 => 1,
                other => other,
            }
        } else {
            raw_cull
        };

        if is_uber {
            return Self {
                num_tev_stages: 16,
                num_color_chans: 2,
                num_tex_gens: 8,
                num_ind_stages: 4,
                prim_has_corner: true,
                has_indirect: true,
                has_tev_compare: true,
                alpha_test_mode: 2,
                alpha_test_ops: 0,
                alpha_test_enabled: true,
                early_z: false,
                fog_type: 2,
                fog_ortho: false,
                fog_range_enabled: true,
                fog_enabled: true,
                ztex_op: 2,
                ztex_fmt: 2,
                ztex_depth_write: true,
                zfreeze: false,
                depth_test,
                depth_write,
                depth_func,
                blend_enable,
                blend_subtract,
                src_factor,
                dst_factor,
                logic_op_enable,
                logic_mode,
                color_write,
                alpha_write,
                target_has_alpha,
                dst_alpha_enable,
                cull_mode,
                is_uber: true,
                ind_ref: [0; 4],
                stages: [TevStageUid::ZERO; 16],
            };
        }

        let alpha_cmp = bp.regs[reg::ALPHA_COMPARE as usize];
        let comp0 = (alpha_cmp >> 16) & 7;
        let comp1 = (alpha_cmp >> 19) & 7;
        let logic = (alpha_cmp >> 22) & 3;
        let alpha_test_mode = alpha_test_pretest(comp0, comp1, logic);
        let alpha_test_ops =
            if alpha_test_mode == 2 { (comp0 | (comp1 << 3) | (logic << 6)) as u8 } else { 0 };

        let fog_p3 = bp.regs[reg::FOG_PARAM_3 as usize];
        let fog_type = ((fog_p3 >> 21) & 7) as u8;
        let fog_ortho = fog_type != 0 && ((fog_p3 >> 20) & 1) != 0;
        let fog_range_enabled =
            fog_type != 0 && ((bp.regs[reg::FOG_RANGE as usize] >> 10) & 1) != 0;

        let ztex2 = bp.regs[reg::ZTEX_2 as usize];
        let ztex_op = ((ztex2 >> 2) & 3) as u8;
        let ztex_fmt = if ztex_op != 0 { (ztex2 & 3) as u8 } else { 0 };
        let zfreeze = bp.zfreeze();
        let early_z = bp.early_z() && !zfreeze;
        let ztex_depth_write = ztex_op != 0 && !early_z;

        let num_tev = bp.num_tev_stages().clamp(1, 16);
        let num_color_chans = (((gen_mode >> 4) & 7).min(2)) as u8;
        let num_tex_gens = (bp.num_tex_gens().min(8)) as u8;
        let num_ind = bp.num_ind_stages().min(4);
        let has_indirect = num_ind > 0;

        let mut ind_ref = [0u8; 4];
        if has_indirect {
            let iref = bp.regs[reg::IREF as usize];
            for (i, slot) in ind_ref.iter_mut().enumerate().take(num_ind) {
                let tm = ((iref >> (i * 6)) & 7) as u8;
                let tc_raw = ((iref >> (i * 6 + 3)) & 7) as u8;
                let tc = if tc_raw < num_tex_gens { tc_raw } else { 0 };
                *slot = tm | (tc << 3);
            }
        }

        let swap_packed = [
            pack_swap_table(bp.swap_table(0)),
            pack_swap_table(bp.swap_table(1)),
            pack_swap_table(bp.swap_table(2)),
            pack_swap_table(bp.swap_table(3)),
        ];

        let mut stages = [TevStageUid::default(); 16];
        let mut has_tev_compare = false;
        for (s, dst) in stages.iter_mut().enumerate().take(num_tev) {
            let cc = bp.regs[reg::TEV_COLOR_ENV as usize + s * 2] & 0x00FF_FFFF;
            let raw_ac = bp.regs[reg::TEV_ALPHA_ENV as usize + s * 2] & 0x00FF_FFFF;
            if ((cc >> 16) & 3) == 3 || ((raw_ac >> 16) & 3) == 3 {
                has_tev_compare = true;
            }
            let ac = raw_ac & !0x0F;
            let tref = bp.regs[reg::TREF as usize + (s >> 1)];
            let odd = (s & 1) * 12;
            let raw_order = (tref >> odd) & 0x3FF;
            let tex_en = ((raw_order >> 6) & 1) != 0;
            let texmap = if tex_en { (raw_order & 7) as u16 } else { 0 };
            let raw_tc = ((raw_order >> 3) & 7) as u8;
            let texcoord = if tex_en && raw_tc < num_tex_gens { u16::from(raw_tc) } else { 0 };
            let raw_chan = ((raw_order >> 7) & 7) as u16;
            let uses_ras = cc_uses_input(cc, 10) || cc_uses_input(cc, 11) || ac_uses_input(ac, 5);
            let chan = if uses_ras { raw_chan } else { 7 };
            let order = texmap | (texcoord << 3) | (u16::from(tex_en) << 6) | (chan << 7);

            let kc = if cc_uses_input(cc, 14) { u16::from(bp.konst_color_sel(s)) } else { 0 };
            let ka = if ac_uses_input(ac, 6) { u16::from(bp.konst_alpha_sel(s)) } else { 0 };
            let ksel = kc | (ka << 8);

            let ras_swap = if uses_ras && matches!(chan, 0 | 1) {
                swap_packed[(raw_ac & 3) as usize]
            } else {
                TevStageUid::IDENTITY_SWAP
            };
            let tex_swap = if tex_en {
                swap_packed[((raw_ac >> 2) & 3) as usize]
            } else {
                TevStageUid::IDENTITY_SWAP
            };
            let swaps = u16::from(ras_swap) | (u16::from(tex_swap) << 8);

            // Even when `num_ind_stages == 0`, indirect coordinate wrapping (`sw`/`tw`) and
            // `add_prev` still execute on Flipper hardware; mask off indirect-texel fields when
            // no indirect stages are active so stale bits don't split pipeline keys.
            let raw_ind = bp.regs[reg::IND_CMD as usize + s] & 0x001F_FFFF;
            let ind_cmd = if has_indirect { raw_ind } else { raw_ind & 0x0017_E000 };
            *dst = TevStageUid { cc, ac, order, ksel, swaps, _pad: 0, ind_cmd };
        }

        Self {
            num_tev_stages: num_tev as u8,
            num_color_chans,
            num_tex_gens,
            num_ind_stages: num_ind as u8,
            prim_has_corner,
            has_indirect,
            has_tev_compare,
            alpha_test_mode,
            alpha_test_ops,
            alpha_test_enabled: alpha_test_mode != 0,
            early_z,
            fog_type,
            fog_ortho,
            fog_range_enabled,
            fog_enabled: fog_type != 0,
            ztex_op,
            ztex_fmt,
            ztex_depth_write,
            zfreeze,
            depth_test,
            depth_write,
            depth_func,
            blend_enable,
            blend_subtract,
            src_factor,
            dst_factor,
            logic_op_enable,
            logic_mode,
            color_write,
            alpha_write,
            target_has_alpha,
            dst_alpha_enable,
            cull_mode,
            is_uber: false,
            ind_ref,
            stages,
        }
    }

    /// Returns true if constant destination alpha is enabled alongside source-alpha
    /// color blending, requiring dual-source blending output (`Index 1`).
    #[must_use]
    pub const fn uses_dual_src(&self) -> bool {
        self.dst_alpha_enable
            && self.blend_enable
            && !self.blend_subtract
            && (matches!(self.src_factor, 4 | 5) || matches!(self.dst_factor, 4 | 5))
    }

    /// Returns true if `OpExecutionMode EarlyFragmentTests` should be emitted for
    /// this specialized fragment shader (Dolphin `PixelShaderGen` `early_depth` rule).
    #[must_use]
    pub const fn uses_early_fragment_tests(&self) -> bool {
        !self.is_uber
            && !self.ztex_depth_write
            && !self.zfreeze
            && (self.alpha_test_mode == 0 || self.early_z)
    }

    /// Returns the matching 16-stage TEV ubershader key sharing the exact same
    /// fixed-function rasterization, depth, blend, and logic-op state so an
    /// uncompiled specialized pipeline can immediately draw via the precompiled
    /// ubershader with zero shader-compilation stutter.
    #[must_use]
    pub const fn to_uber_key(self) -> Self {
        Self {
            num_tev_stages: 16,
            num_color_chans: 2,
            num_tex_gens: 8,
            num_ind_stages: 4,
            prim_has_corner: true,
            has_indirect: true,
            has_tev_compare: true,
            alpha_test_mode: 2,
            alpha_test_ops: 0,
            alpha_test_enabled: true,
            early_z: false,
            fog_type: 2,
            fog_ortho: false,
            fog_range_enabled: true,
            fog_enabled: true,
            ztex_op: 2,
            ztex_fmt: 2,
            ztex_depth_write: true,
            zfreeze: false,
            is_uber: true,
            ind_ref: [0; 4],
            stages: [TevStageUid::ZERO; 16],
            ..self
        }
    }
}

/// Lookup key for a decoded GameCube block-tiled texture in MEM1/TMEM or a
/// GPU-resident EFB-to-Texture copy.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct TextureKey {
    /// Physical MEM1 byte address (or TMEM even bank offset when manually managed).
    pub addr: u32,
    /// TMEM odd bank offset for manually-managed split `RGBA8` textures (`0` otherwise).
    pub odd_addr: u32,
    /// Texture width in texels (`1..=1024`).
    pub width: u16,
    /// Texture height in texels (`1..=1024`).
    pub height: u16,
    /// Raw Flipper texture format code (or `EfbCopyFormat` code when `is_efb_copy`).
    pub format_raw: u8,
    /// TLUT TMEM byte offset (for C4/C8/C14X2 formats).
    pub tlut_offset: u32,
    /// Raw TLUT format code.
    pub tlut_format_raw: u8,
    /// 64-bit hash of the active TLUT bytes (`0` for non-paletted textures and EFB copies).
    /// Keeps multi-palette textures sharing one MEM1 address and TMEM TLUT slot (such as
    /// multi-layer packed fonts) independently cached across draws in the same batch.
    pub tlut_hash: u64,
    /// True when texture resides in TMEM (`TX_SETIMAGE1[21]`).
    pub manual_tmem: bool,
    /// True when backed by a GPU-resident EFB-to-Texture copy (no CPU upload).
    pub is_efb_copy: bool,
}

/// Cached CPU-decoded RGBA8888 texture entry with content hash and MEM1 range.
#[derive(Clone, Debug)]
pub struct CachedTextureEntry {
    /// Lookup key.
    pub key: TextureKey,
    /// Fast 64-bit hash of the encoded source bytes + active TLUT bytes.
    pub content_hash: u64,
    /// Encoded source byte length in MEM1 (for dirty-range overlap checks).
    pub byte_len: u32,
    /// Monotonic generation counter incremented whenever content changes.
    pub generation: u64,
    /// Cache epoch on which `content_hash` was last verified against MEM1/TMEM.
    pub validated_epoch: u64,
    /// Paletted cache epoch on which TLUT bytes were last verified.
    pub validated_pal_epoch: u64,
    /// Decoded linear RGBA8888 pixels (`width * height * 4`).
    pub rgba: Vec<u8>,
}

/// Metadata tracking an active GPU-resident EFB-to-Texture copy at `dest_addr`.
#[derive(Clone, Copy, Debug)]
struct EfbTexRecord {
    key: TextureKey,
    dest_stride: u32,
    byte_len: u32,
    sentinel_hash: u64,
}

/// Result of resolving a texture unit in [`TextureCache::resolve_unit_or_efb`].
#[derive(Debug)]
pub enum ResolvedTexture<'a> {
    /// Normal MEM1/TMEM CPU-decoded texture (`newly_updated` signals GPU upload).
    Decoded(&'a CachedTextureEntry, bool),
    /// GPU-resident EFB-to-Texture copy already live in Vulkan VRAM (zero upload).
    GpuEfb(TextureKey),
}

/// Per-unit O(1) register-signature cache avoiding HashMap lookups across
/// consecutive draws binding the same texture unit within the same epoch.
#[derive(Clone, Copy, Debug, Default)]
struct UnitFastCache {
    valid: bool,
    image0: u32,
    image1: u32,
    image2: u32,
    image3: u32,
    tlut: u32,
    epoch: u64,
    pal_epoch: u64,
    efb_gen: u64,
    is_paletted: bool,
    key: TextureKey,
}

/// TMEM alias linking a manually preloaded TMEM bank range (`BPMEM_PRELOAD_MODE`)
/// back to a live GPU-resident EFB-to-Texture copy at `src_addr` (zero PCIe readback).
#[derive(Clone, Copy, Debug)]
struct TmemEfbAlias {
    src_addr: u32,
    byte_len: u32,
}

/// Content-hashed Flipper texture cache supporting all GC block-tiled formats,
/// TMEM-preloaded split `RGBA8`, epoch-based zero-hash draw hits, and
/// GPU-resident EFB-to-Texture tracking.
#[derive(Clone, Debug)]
pub struct TextureCache {
    entries: FxHashMap<TextureKey, CachedTextureEntry>,
    efb_copies: FxHashMap<u32, EfbTexRecord>,
    tmem_efb_aliases: FxHashMap<u32, TmemEfbAlias>,
    gpu_sampled_efb_addrs: FxHashSet<u32>,
    pending_evictions: Vec<TextureKey>,
    unit_fast: [UnitFastCache; 8],
    next_generation: u64,
    epoch: u64,
    paletted_epoch: u64,
    efb_gen: u64,
    hits: u64,
    misses: u64,
}

impl Default for TextureCache {
    fn default() -> Self {
        Self::new()
    }
}

impl TextureCache {
    /// Creates an empty Flipper texture cache.
    #[must_use]
    pub fn new() -> Self {
        Self {
            entries: FxHashMap::default(),
            efb_copies: FxHashMap::default(),
            tmem_efb_aliases: FxHashMap::default(),
            gpu_sampled_efb_addrs: FxHashSet::default(),
            pending_evictions: Vec::new(),
            unit_fast: [UnitFastCache::default(); 8],
            next_generation: 0,
            epoch: 1,
            paletted_epoch: 1,
            efb_gen: 1,
            hits: 0,
            misses: 0,
        }
    }

    /// Number of currently cached texture entries (MEM1/TMEM + GPU EFB copies).
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len() + self.efb_copies.len()
    }

    /// Returns true if the cache holds no entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty() && self.efb_copies.is_empty()
    }

    /// Cache hit counter.
    #[must_use]
    pub const fn hits(&self) -> u64 {
        self.hits
    }

    /// Cache miss/re-upload counter.
    #[must_use]
    pub const fn misses(&self) -> u64 {
        self.misses
    }

    /// Current combined validation epoch tag (used for O(1) draw-state cache invalidation).
    #[must_use]
    pub const fn epoch(&self) -> u64 {
        self.epoch ^ self.paletted_epoch.rotate_left(32)
    }

    /// Advances the validation epoch (O(1)) without evicting cached entries.
    ///
    /// Called on `GXInvalidateTexAll` and frame boundaries so textures are
    /// re-verified once on next bind via fast 64-bit word hashing, while
    /// repeated draws within the same epoch hit in O(1) with zero hashing.
    pub fn bump_epoch(&mut self) {
        self.epoch = self.epoch.wrapping_add(1).max(1);
    }

    /// Advances only the paletted TLUT validation epoch (O(1)) on `GXLoadTlut`
    /// so non-paletted textures remain O(1)-valid with zero re-hashing while
    /// paletted (`C4`/`C8`/`C14X2`) textures re-verify their TLUT hash on next bind.
    pub fn bump_paletted_epoch(&mut self) {
        self.paletted_epoch = self.paletted_epoch.wrapping_add(1).max(1);
    }

    /// Invalidates all entries (e.g. on console reset or savestate load).
    pub fn invalidate_all(&mut self) {
        self.entries.clear();
        self.efb_copies.clear();
        self.tmem_efb_aliases.clear();
        self.gpu_sampled_efb_addrs.clear();
        self.pending_evictions.clear();
        self.unit_fast = [UnitFastCache::default(); 8];
        self.efb_gen = self.efb_gen.wrapping_add(1).max(1);
        self.bump_epoch();
        self.bump_paletted_epoch();
    }

    /// Invalidates only paletted (`C4`/`C8`/`C14X2`) entries on `GXLoadTlut`,
    /// preserving all non-paletted (`CMPR`/`RGB565`/`RGB5A3`/`RGBA8`/`I*`/`IA*`) textures.
    pub fn invalidate_paletted(&mut self) {
        self.unit_fast = [UnitFastCache::default(); 8];
        self.entries.retain(|k, _| {
            !matches!(
                TextureFormat::from_raw(k.format_raw),
                Some(TextureFormat::C4 | TextureFormat::C8 | TextureFormat::C14X2)
            )
        });
    }

    /// Invalidates only manually managed TMEM entries on `BPMEM_PRELOAD_MODE`.
    pub fn invalidate_tmem(&mut self) {
        self.unit_fast = [UnitFastCache::default(); 8];
        self.entries.retain(|k, _| !k.manual_tmem);
        if !self.tmem_efb_aliases.is_empty() {
            self.tmem_efb_aliases.clear();
            self.efb_gen = self.efb_gen.wrapping_add(1).max(1);
        }
    }

    /// Processes `BPMEM_PRELOAD_MODE`, selectively invalidating overwritten TMEM entries
    /// and aliasing TMEM preloads sourced from a live GPU-resident EFB-to-Texture copy
    /// directly to VRAM (zero PCIe readback, full internal resolution).
    pub fn on_tmem_preload(&mut self, bp: &BpState) {
        const BP_GC_ADDR_MASK: u32 = 0x01FF_FFFF;
        const TMEM_LINE_SIZE: u32 = 32;
        let mode = bp.regs[gc_gx::bp::reg::PRELOAD_MODE as usize];
        let count = mode & 0x7FFF;
        let preload_type = (mode >> 15) & 3;
        if count == 0 || preload_type == 0 {
            return;
        }
        let src_addr = (bp.regs[gc_gx::bp::reg::PRELOAD_ADDR as usize] << 5) & BP_GC_ADDR_MASK;
        let even_addr =
            (bp.regs[gc_gx::bp::reg::PRELOAD_TMEM_EVEN as usize] & 0x7FFF) * TMEM_LINE_SIZE;
        let even_bytes = count.saturating_mul(TMEM_LINE_SIZE);
        let even_end = even_addr.saturating_add(even_bytes);
        let odd_range = if preload_type == 3 {
            let odd_addr =
                (bp.regs[gc_gx::bp::reg::PRELOAD_TMEM_ODD as usize] & 0x7FFF) * TMEM_LINE_SIZE;
            Some((odd_addr, odd_addr.saturating_add(even_bytes)))
        } else {
            None
        };

        self.unit_fast = [UnitFastCache::default(); 8];
        self.entries.retain(|k, entry| {
            if !k.manual_tmem {
                return true;
            }
            let e_start = k.addr;
            let e_end = e_start.saturating_add(entry.byte_len.max(TMEM_LINE_SIZE));
            let overlaps_even = e_start < even_end && e_end > even_addr;
            let overlaps_odd = odd_range.is_some_and(|(os, oe)| {
                let o_start = k.odd_addr;
                let o_end = o_start.saturating_add(entry.byte_len.max(TMEM_LINE_SIZE));
                (e_start < oe && e_end > os) || (k.odd_addr != 0 && o_start < oe && o_end > os)
            });
            !(overlaps_even || overlaps_odd)
        });

        let prev_alias_len = self.tmem_efb_aliases.len();
        self.tmem_efb_aliases.retain(|&a_start, alias| {
            let a_end = a_start.saturating_add(alias.byte_len.max(TMEM_LINE_SIZE));
            a_end <= even_addr || a_start >= even_end
        });
        let removed = self.tmem_efb_aliases.len() != prev_alias_len;

        if self.efb_copies.contains_key(&src_addr) {
            self.tmem_efb_aliases
                .insert(even_addr, TmemEfbAlias { src_addr, byte_len: even_bytes.max(32) });
            self.efb_gen = self.efb_gen.wrapping_add(1).max(1);
        } else if removed {
            self.efb_gen = self.efb_gen.wrapping_add(1).max(1);
        }
    }

    /// Invalidates any MEM1-backed texture or EFB copy overlapping `[start_addr, start_addr + len)`.
    pub fn invalidate_range(&mut self, start_addr: u32, len: u32) {
        if len == 0 {
            return;
        }
        self.unit_fast = [UnitFastCache::default(); 8];
        self.efb_gen = self.efb_gen.wrapping_add(1).max(1);
        let end_addr = start_addr.saturating_add(len);
        self.entries.retain(|k, entry| {
            if k.manual_tmem {
                return true;
            }
            let e_start = k.addr;
            let e_end = e_start.saturating_add(entry.byte_len);
            e_end <= start_addr || e_start >= end_addr
        });
        self.efb_copies.retain(|&addr, rec| {
            let e_end = addr.saturating_add(rec.byte_len);
            e_end <= start_addr || addr >= end_addr
        });
        if !self.tmem_efb_aliases.is_empty() {
            let efb_copies = &self.efb_copies;
            self.tmem_efb_aliases.retain(|_, alias| efb_copies.contains_key(&alias.src_addr));
        }
    }

    /// Drains any evicted paletted texture keys so the Vulkan worker can destroy
    /// their stale `VkImage`s cleanly on a subsequent fence wait.
    pub fn drain_evictions(&mut self, dst: &mut Vec<TextureKey>) {
        if !self.pending_evictions.is_empty() {
            dst.append(&mut self.pending_evictions);
        }
    }

    /// Invalidates only CPU-decoded MEM1 cache entries overlapping `[start_addr, start_addr + len)`
    /// while preserving GPU-resident `efb_copies` (used when compositing a partial band copy into
    /// a parent GPU EFB texture).
    pub fn invalidate_cpu_entries_range(&mut self, start_addr: u32, len: u32) {
        if len == 0 {
            return;
        }
        let end_addr = start_addr.saturating_add(len);
        self.efb_gen = self.efb_gen.wrapping_add(1).max(1);
        for fc in &mut self.unit_fast {
            fc.valid = false;
        }
        self.entries.retain(|k, entry| {
            if k.manual_tmem {
                return true;
            }
            let e_start = k.addr;
            let e_end = e_start.saturating_add(entry.byte_len);
            e_end <= start_addr || e_start >= end_addr
        });
    }

    /// Finds an active parent GPU EFB-to-Texture copy whose address range contains a
    /// matching-width, matching-format, tile-row-aligned sub-band write at `dest_addr`
    /// (matching Dolphin's `DoPartialTextureUpdates` for multi-band EFB-to-Texture copies).
    #[must_use]
    pub fn find_overlapping_efb_parent(
        &self,
        dest_addr: u32,
        dst_w: u16,
        copy_format_raw: u8,
        dest_stride: u32,
        tile_h: u32,
    ) -> Option<(TextureKey, u16)> {
        if dest_stride == 0 || tile_h == 0 {
            return None;
        }
        for (&parent_addr, rec) in &self.efb_copies {
            if parent_addr < dest_addr
                && dest_addr < parent_addr.saturating_add(rec.byte_len)
                && rec.key.width == dst_w
                && rec.key.format_raw == copy_format_raw
                && rec.dest_stride == dest_stride
            {
                let delta = dest_addr - parent_addr;
                if delta.is_multiple_of(dest_stride) {
                    let dst_y = (delta / dest_stride).saturating_mul(tile_h);
                    if dst_y < u32::from(rec.key.height) {
                        return Some((rec.key, dst_y as u16));
                    }
                }
            }
        }
        None
    }

    /// Registers a GPU-resident EFB-to-Texture copy at `dest_addr` so subsequent
    /// draws sampling `dest_addr` bind the VRAM image directly with zero PCIe readback.
    #[allow(clippy::too_many_arguments)]
    pub fn register_efb_copy(
        &mut self,
        dest_addr: u32,
        dst_w: u16,
        dst_h: u16,
        copy_format_raw: u8,
        dest_stride: u32,
        byte_len: u32,
        mem1: &[u8],
    ) -> TextureKey {
        self.invalidate_range(dest_addr, byte_len.max(32));
        let key = TextureKey {
            addr: dest_addr,
            odd_addr: 0,
            width: dst_w,
            height: dst_h,
            format_raw: copy_format_raw,
            tlut_offset: 0,
            tlut_format_raw: 0,
            tlut_hash: 0,
            manual_tmem: false,
            is_efb_copy: true,
        };
        let sentinel_hash = mem1_sentinel_hash(mem1, dest_addr);
        self.efb_copies.insert(
            dest_addr,
            EfbTexRecord { key, dest_stride, byte_len: byte_len.max(32), sentinel_hash },
        );
        key
    }

    /// Returns true if an EFB-to-Texture copy at `dest_addr` has already been
    /// bound and sampled by the GPU as a VRAM render target without CPU overwrite.
    #[must_use]
    pub fn is_gpu_sampled_efb(&self, dest_addr: u32) -> bool {
        self.gpu_sampled_efb_addrs.contains(&dest_addr)
    }

    /// Refreshes the MEM1 sentinel hash for a registered EFB-to-Texture entry after
    /// writing block-tiled pixels into `mem1`, so subsequent GPU binds still hit the
    /// upscaled VRAM image directly without re-uploading from MEM1.
    pub fn update_efb_sentinel(&mut self, dest_addr: u32, mem1: &[u8]) {
        if let Some(rec) = self.efb_copies.get_mut(&dest_addr) {
            rec.sentinel_hash = mem1_sentinel_hash(mem1, dest_addr);
        }
    }

    /// Fast draw-time texture resolution returning `(key, optional_new_rgba)` with
    /// an O(1) per-unit register-signature cache that skips `HashMap` probes across
    /// repeated draws within the same epoch.
    #[inline]
    pub fn resolve_unit_for_draw(
        &mut self,
        bp: &BpState,
        mem1: &[u8],
        unit_idx: usize,
    ) -> Option<(TextureKey, Option<Vec<u8>>)> {
        let u_idx = unit_idx & 7;
        let unit = &bp.tex_units[u_idx];
        let fc = &self.unit_fast[u_idx];
        if fc.valid
            && fc.image0 == unit.image0
            && fc.image1 == unit.image1
            && fc.image2 == unit.image2
            && fc.image3 == unit.image3
            && fc.tlut == unit.tlut
            && fc.epoch == self.epoch
            && (!fc.is_paletted || fc.pal_epoch == self.paletted_epoch)
            && fc.efb_gen == self.efb_gen
        {
            self.hits += 1;
            return Some((fc.key, None));
        }
        let (key, new_rgba, cacheable) = match self.resolve_unit_or_efb(bp, mem1, u_idx)? {
            ResolvedTexture::GpuEfb(key) => (key, None, false),
            ResolvedTexture::Decoded(entry, updated) => {
                (entry.key, if updated { Some(entry.rgba.clone()) } else { None }, true)
            }
        };
        if cacheable {
            let is_paletted = matches!(
                TextureFormat::from_raw(key.format_raw),
                Some(TextureFormat::C4 | TextureFormat::C8 | TextureFormat::C14X2)
            );
            self.unit_fast[u_idx] = UnitFastCache {
                valid: true,
                image0: unit.image0,
                image1: unit.image1,
                image2: unit.image2,
                image3: unit.image3,
                tlut: unit.tlut,
                epoch: self.epoch,
                pal_epoch: self.paletted_epoch,
                efb_gen: self.efb_gen,
                is_paletted,
                key,
            };
        }
        Some((key, new_rgba))
    }

    /// Resolves texture unit `unit_idx` (`0..8`), checking GPU-resident EFB copies
    /// first, then using the O(1) epoch-validated cache fast path, and falling back
    /// to fast 64-bit word content-hash verification and decoding.
    pub fn resolve_unit_or_efb(
        &mut self,
        bp: &BpState,
        mem1: &[u8],
        unit_idx: usize,
    ) -> Option<ResolvedTexture<'_>> {
        let unit = &bp.tex_units[unit_idx & 7];
        let manual = unit.cache_manually_managed();
        if !self.efb_copies.is_empty() {
            let efb_addr = if manual {
                self.tmem_efb_aliases.get(&(unit.tmem_even_addr() as u32)).map(|a| a.src_addr)
            } else {
                Some(unit.image_base_addr())
            };
            if let Some(addr) = efb_addr
                && let Some(&rec) = self.efb_copies.get(&addr)
            {
                let dims_match =
                    rec.key.width == unit.width() as u16 && rec.key.height == unit.height() as u16;
                let fmt_match = efb_copy_format_matches_tex(rec.key.format_raw, unit.format_raw());
                // Verify CPU/DMA did not overwrite MEM1 at `addr` since the EFB copy,
                // and that dimensions and format match the bound texture unit.
                let cur_sentinel = mem1_sentinel_hash(mem1, addr);
                if cur_sentinel == rec.sentinel_hash {
                    if dims_match && fmt_match {
                        self.gpu_sampled_efb_addrs.insert(addr);
                        self.hits += 1;
                        return Some(ResolvedTexture::GpuEfb(rec.key));
                    }
                } else {
                    self.efb_copies.remove(&addr);
                    self.gpu_sampled_efb_addrs.remove(&addr);
                    if !self.tmem_efb_aliases.is_empty() {
                        self.tmem_efb_aliases.retain(|_, alias| alias.src_addr != addr);
                    }
                    self.efb_gen = self.efb_gen.wrapping_add(1).max(1);
                }
            }
        }
        // O(1) zero-hash fast path when already validated in the current epoch.
        let fmt = TextureFormat::from_raw(unit.format_raw())?;
        let tlut_offset = unit.tlut_tmem_addr() as u32;
        let tlut_hash = compute_tlut_hash(bp, fmt, tlut_offset);
        let key = TextureKey {
            addr: if manual { unit.tmem_even_addr() as u32 } else { unit.image_base_addr() },
            odd_addr: if manual && fmt == TextureFormat::Rgba8 {
                unit.tmem_odd_addr() as u32
            } else {
                0
            },
            width: unit.width() as u16,
            height: unit.height() as u16,
            format_raw: unit.format_raw(),
            tlut_offset,
            tlut_format_raw: unit.tlut_format_raw(),
            tlut_hash,
            manual_tmem: manual,
            is_efb_copy: false,
        };
        let is_paletted =
            matches!(fmt, TextureFormat::C4 | TextureFormat::C8 | TextureFormat::C14X2);
        if self.entries.get(&key).is_some_and(|existing| {
            existing.validated_epoch == self.epoch
                && (!is_paletted || existing.validated_pal_epoch == self.paletted_epoch)
        }) {
            self.hits += 1;
            return Some(ResolvedTexture::Decoded(self.entries.get(&key)?, false));
        }

        let (entry, updated) = self.resolve_unit_with_key(bp, mem1, unit, fmt, key)?;
        Some(ResolvedTexture::Decoded(entry, updated))
    }

    /// Resolves texture unit `unit_idx` (`0..8`) from `bp` and `mem1`, verifying
    /// content hash and decoding only on cache miss or content-hash change.
    ///
    /// Returns `(entry, newly_updated)`.
    pub fn resolve_unit(
        &mut self,
        bp: &BpState,
        mem1: &[u8],
        unit_idx: usize,
    ) -> Option<(&CachedTextureEntry, bool)> {
        let unit = &bp.tex_units[unit_idx & 7];
        let fmt = TextureFormat::from_raw(unit.format_raw())?;
        let manual = unit.cache_manually_managed();
        let addr = if manual { unit.tmem_even_addr() as u32 } else { unit.image_base_addr() };
        let odd_addr =
            if manual && fmt == TextureFormat::Rgba8 { unit.tmem_odd_addr() as u32 } else { 0 };
        let tlut_offset = unit.tlut_tmem_addr() as u32;
        let tlut_hash = compute_tlut_hash(bp, fmt, tlut_offset);
        let key = TextureKey {
            addr,
            odd_addr,
            width: unit.width() as u16,
            height: unit.height() as u16,
            format_raw: unit.format_raw(),
            tlut_offset,
            tlut_format_raw: unit.tlut_format_raw(),
            tlut_hash,
            manual_tmem: manual,
            is_efb_copy: false,
        };
        self.resolve_unit_with_key(bp, mem1, unit, fmt, key)
    }

    fn resolve_unit_with_key(
        &mut self,
        bp: &BpState,
        mem1: &[u8],
        _unit: &gc_gx::bp::TexUnit,
        fmt: TextureFormat,
        key: TextureKey,
    ) -> Option<(&CachedTextureEntry, bool)> {
        let width = usize::from(key.width);
        let height = usize::from(key.height);
        let manual = key.manual_tmem;
        let addr = key.addr;
        let odd_addr = key.odd_addr;
        let tlut_off = key.tlut_offset;
        let tlut_fmt_raw = key.tlut_format_raw;

        let byte_len = fmt.mip_byte_size(width, height);
        let is_split_rgba8 = manual && fmt == TextureFormat::Rgba8;
        let (src_slice, src_gb_slice): (&[u8], &[u8]) = if is_split_rgba8 {
            let half_len = byte_len / 2;
            let even_start = (addr as usize).min(bp.tmem.len());
            let even_end = even_start.saturating_add(half_len).min(bp.tmem.len());
            let odd_start = (odd_addr as usize).min(bp.tmem.len());
            let odd_end = odd_start.saturating_add(half_len).min(bp.tmem.len());
            (&bp.tmem[even_start..even_end], &bp.tmem[odd_start..odd_end])
        } else if manual {
            let start = (addr as usize).min(bp.tmem.len());
            let end = start.saturating_add(byte_len).min(bp.tmem.len());
            (&bp.tmem[start..end], &[])
        } else if mem1.is_empty() {
            (&[], &[])
        } else {
            let start = (addr as usize) % mem1.len();
            let end = start.saturating_add(byte_len).min(mem1.len());
            (&mem1[start..end], &[])
        };

        let tlut_slice = &bp.tmem[(tlut_off as usize).min(bp.tmem.len())..];
        let mut hash = fast_hash64_sampled(src_slice);
        if is_split_rgba8 {
            hash = fast_hash64_sampled_extend(hash, src_gb_slice);
        }
        if key.tlut_hash != 0 {
            hash ^= key.tlut_hash.rotate_left(17);
        }

        // Bound stale palette variants per source texture so animated-palette effects
        // never grow VRAM unboundedly while multi-layer fonts keep all active palettes cached.
        if key.tlut_hash != 0 && !self.entries.contains_key(&key) {
            let mut same_src_count = 0usize;
            let mut oldest_stale: Option<(TextureKey, u64)> = None;
            for (&k, e) in &self.entries {
                if k.addr == key.addr
                    && k.width == key.width
                    && k.height == key.height
                    && k.format_raw == key.format_raw
                    && k.manual_tmem == key.manual_tmem
                {
                    same_src_count += 1;
                    if e.validated_epoch != self.epoch
                        && oldest_stale.is_none_or(|(_, g)| e.generation < g)
                    {
                        oldest_stale = Some((k, e.generation));
                    }
                }
            }
            if same_src_count >= 16
                && let Some((evict_key, _)) = oldest_stale
            {
                self.entries.remove(&evict_key);
                self.pending_evictions.push(evict_key);
            }
        }

        match self.entries.entry(key) {
            std::collections::hash_map::Entry::Occupied(mut occ) => {
                let existing = occ.get_mut();
                if existing.content_hash == hash {
                    existing.validated_epoch = self.epoch;
                    existing.validated_pal_epoch = self.paletted_epoch;
                    self.hits += 1;
                    return Some((occ.into_mut(), false));
                }
                self.misses += 1;
                self.next_generation += 1;
                let generation = self.next_generation;
                let mut rgba = vec![0u8; width * height * 4];
                if is_split_rgba8 {
                    for y in 0..height {
                        for x in 0..width {
                            let px = decode_texel_rgba8_tmem(src_slice, src_gb_slice, x, y, width);
                            let off = (y * width + x) * 4;
                            rgba[off..off + 4].copy_from_slice(&px);
                        }
                    }
                } else {
                    decode_texture(
                        &mut rgba,
                        src_slice,
                        width,
                        height,
                        fmt,
                        tlut_slice,
                        TlutFormat::from_raw(tlut_fmt_raw),
                    );
                }
                *existing = CachedTextureEntry {
                    key,
                    content_hash: hash,
                    byte_len: byte_len as u32,
                    generation,
                    validated_epoch: self.epoch,
                    validated_pal_epoch: self.paletted_epoch,
                    rgba,
                };
                Some((occ.into_mut(), true))
            }
            std::collections::hash_map::Entry::Vacant(vac) => {
                self.misses += 1;
                self.next_generation += 1;
                let generation = self.next_generation;
                let mut rgba = vec![0u8; width * height * 4];
                if is_split_rgba8 {
                    for y in 0..height {
                        for x in 0..width {
                            let px = decode_texel_rgba8_tmem(src_slice, src_gb_slice, x, y, width);
                            let off = (y * width + x) * 4;
                            rgba[off..off + 4].copy_from_slice(&px);
                        }
                    }
                } else {
                    decode_texture(
                        &mut rgba,
                        src_slice,
                        width,
                        height,
                        fmt,
                        tlut_slice,
                        TlutFormat::from_raw(tlut_fmt_raw),
                    );
                }
                let entry = vac.insert(CachedTextureEntry {
                    key,
                    content_hash: hash,
                    byte_len: byte_len as u32,
                    generation,
                    validated_epoch: self.epoch,
                    validated_pal_epoch: self.paletted_epoch,
                    rgba,
                });
                Some((entry, true))
            }
        }
    }
}

/// Returns the canonical path `<cache_dir>/vk-pipeline-cache.bin`.
#[must_use]
pub fn pipeline_cache_path(cache_dir: &Path) -> PathBuf {
    cache_dir.join("vk-pipeline-cache.bin")
}

/// Loads raw persisted `VkPipelineCache` bytes from `<cache_dir>/vk-pipeline-cache.bin` if present.
#[must_use]
pub fn load_pipeline_cache_bytes(cache_dir: &Path) -> Vec<u8> {
    std::fs::read(pipeline_cache_path(cache_dir)).unwrap_or_default()
}

/// Persists raw `VkPipelineCache` bytes atomically to `<cache_dir>/vk-pipeline-cache.bin`.
///
/// # Errors
/// Returns an error string if creating the directory or writing the cache file fails.
pub fn save_pipeline_cache_bytes(cache_dir: &Path, bytes: &[u8]) -> Result<(), String> {
    if bytes.is_empty() {
        return Ok(());
    }
    std::fs::create_dir_all(cache_dir)
        .map_err(|e| format!("failed to create Vulkan cache dir: {e}"))?;
    let path = pipeline_cache_path(cache_dir);
    let tmp = path.with_extension("bin.tmp");
    std::fs::write(&tmp, bytes).map_err(|e| format!("failed to write Vulkan cache: {e}"))?;
    std::fs::rename(&tmp, &path).map_err(|e| format!("failed to persist Vulkan cache: {e}"))?;
    Ok(())
}

/// 64-bit FNV-1a hash helper.
#[must_use]
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    fnv1a64_extend(0xCBF2_9CE4_8422_2325, bytes)
}

fn fnv1a64_extend(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
    }
    hash
}

/// Sample count for large texture cache content hashing, matching Dolphin's
/// default `GFX_SAFE_TEXTURE_CACHE_COLOR_SAMPLES = 128`. Textures `<= 1024`
/// bytes (`<= 128` 8-byte words) are hashed completely with `step == 1`.
const TEX_HASH_SAMPLES: usize = 128;

/// Fast 64-bit word-at-a-time content hash (8 bytes per iteration).
#[inline]
fn fast_hash64(bytes: &[u8]) -> u64 {
    fast_hash64_extend_strided(0x9E37_79B9_7F4A_7C15 ^ (bytes.len() as u64), bytes, 0)
}

/// Fast Dolphin-style sampled 64-bit texture hash (`128` strided 8-byte samples
/// across large textures, full hash for `<= 1024` bytes, plus tail bytes).
#[inline]
fn fast_hash64_sampled(bytes: &[u8]) -> u64 {
    fast_hash64_extend_strided(
        0x9E37_79B9_7F4A_7C15 ^ (bytes.len() as u64),
        bytes,
        TEX_HASH_SAMPLES,
    )
}

/// Extends a sampled 64-bit texture hash with another buffer (e.g. split RGBA8 GB bank).
#[inline]
fn fast_hash64_sampled_extend(h: u64, bytes: &[u8]) -> u64 {
    fast_hash64_extend_strided(h ^ (bytes.len() as u64), bytes, TEX_HASH_SAMPLES)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
unsafe fn fast_hash64_extend_sse42(mut h: u64, bytes: &[u8], samples: usize) -> u64 {
    use std::arch::x86_64::_mm_crc32_u64;
    const MUL0: u64 = 0x517C_C1B7_2722_0A95;
    const MUL1: u64 = 0x9E37_79B1_85EB_CA87;
    const MUL2: u64 = 0xC2B2_AE3D_27D4_EB4F;
    const MUL3: u64 = 0x1656_67B1_9E37_79F9;

    let words = bytes.len() / 8;
    let step = if samples == 0 || words <= samples { 1 } else { words / samples };
    if step == 1 {
        // 4-way parallel hardware CRC32C (32 bytes per iteration).
        let (blocks, tail32) = bytes.as_chunks::<32>();
        if !blocks.is_empty() {
            let mut h0 = h;
            let mut h1 = h ^ MUL1;
            let mut h2 = h ^ MUL2;
            let mut h3 = h ^ MUL3;
            for b in blocks {
                let w0 = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
                let w1 = u64::from_le_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]);
                let w2 =
                    u64::from_le_bytes([b[16], b[17], b[18], b[19], b[20], b[21], b[22], b[23]]);
                let w3 =
                    u64::from_le_bytes([b[24], b[25], b[26], b[27], b[28], b[29], b[30], b[31]]);
                h0 = _mm_crc32_u64(h0, w0);
                h1 = _mm_crc32_u64(h1, w1);
                h2 = _mm_crc32_u64(h2, w2);
                h3 = _mm_crc32_u64(h3, w3);
            }
            h = (h0 ^ (h1 << 32)).wrapping_mul(MUL0).wrapping_add(h2 ^ (h3 << 32));
        }
        let (chunks, rem) = tail32.as_chunks::<8>();
        for &c in chunks {
            h = _mm_crc32_u64(h, u64::from_le_bytes(c));
        }
        if !rem.is_empty() {
            let mut tail = 0u64;
            for (i, &b) in rem.iter().enumerate() {
                tail |= u64::from(b) << (i * 8);
            }
            h = _mm_crc32_u64(h, tail);
        }
    } else {
        // Dolphin-style strided 4-way hardware CRC32C (`step` 8-byte words between samples).
        let stride = step * 8;
        let stride4 = stride * 4;
        let end = words * 8;
        let mut h0 = h;
        let mut h1 = h ^ MUL1;
        let mut h2 = h ^ MUL2;
        let mut h3 = h ^ MUL3;
        let mut off = 0usize;
        while off + stride4 <= end {
            // SAFETY: `off + stride * 3 + 8 <= off + stride4 <= end <= bytes.len()`.
            let (w0, w1, w2, w3) = unsafe {
                let p = bytes.as_ptr();
                (
                    p.add(off).cast::<u64>().read_unaligned(),
                    p.add(off + stride).cast::<u64>().read_unaligned(),
                    p.add(off + stride * 2).cast::<u64>().read_unaligned(),
                    p.add(off + stride * 3).cast::<u64>().read_unaligned(),
                )
            };
            h0 = _mm_crc32_u64(h0, w0);
            h1 = _mm_crc32_u64(h1, w1);
            h2 = _mm_crc32_u64(h2, w2);
            h3 = _mm_crc32_u64(h3, w3);
            off += stride4;
        }
        while off < end {
            // SAFETY: `off + 8 <= end <= bytes.len()`.
            let w = unsafe { bytes.as_ptr().add(off).cast::<u64>().read_unaligned() };
            h0 = _mm_crc32_u64(h0, w);
            off += stride;
        }
        // Always include the final 8 bytes + any remainder so tail edits are detected too.
        if end >= 8 {
            // SAFETY: `end >= 8` and `end <= bytes.len()`.
            let last_w = unsafe { bytes.as_ptr().add(end - 8).cast::<u64>().read_unaligned() };
            h1 = _mm_crc32_u64(h1, last_w);
        }
        let rem = &bytes[end..];
        if !rem.is_empty() {
            let mut tail = 0u64;
            for (i, &b) in rem.iter().enumerate() {
                tail |= u64::from(b) << (i * 8);
            }
            h2 = _mm_crc32_u64(h2, tail);
        }
        h = (h0 ^ (h1 << 32)).wrapping_mul(MUL0).wrapping_add(h2 ^ (h3 << 32));
    }
    h ^= h >> 33;
    h = h.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    h ^= h >> 33;
    h
}

#[inline]
fn fast_hash64_extend_strided(mut h: u64, bytes: &[u8], samples: usize) -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        use std::sync::atomic::{AtomicU8, Ordering};
        static HAS_SSE42: AtomicU8 = AtomicU8::new(0);
        let mut flag = HAS_SSE42.load(Ordering::Relaxed);
        if flag == 0 {
            flag = if std::arch::is_x86_feature_detected!("sse4.2") { 2 } else { 1 };
            HAS_SSE42.store(flag, Ordering::Relaxed);
        }
        if flag == 2 {
            // SAFETY: Runtime feature check confirmed SSE4.2 support.
            return unsafe { fast_hash64_extend_sse42(h, bytes, samples) };
        }
    }
    const MUL0: u64 = 0x517C_C1B7_2722_0A95;
    const MUL1: u64 = 0x9E37_79B1_85EB_CA87;
    const MUL2: u64 = 0xC2B2_AE3D_27D4_EB4F;
    const MUL3: u64 = 0x1656_67B1_9E37_79F9;

    let words = bytes.len() / 8;
    let step = if samples == 0 || words <= samples { 1 } else { words / samples };
    if step > 1 {
        let stride = step * 8;
        let end = words * 8;
        let mut h0 = h;
        let mut h1 = h ^ MUL1;
        let mut off = 0usize;
        while off < end {
            let b = &bytes[off..off + 8];
            let w = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
            h0 = (h0 ^ w).wrapping_mul(MUL0);
            off += stride;
        }
        if end >= 8 {
            let b = &bytes[end - 8..end];
            let w = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
            h1 = (h1 ^ w).wrapping_mul(MUL2);
        }
        let rem = &bytes[end..];
        if !rem.is_empty() {
            let mut tail = 0u64;
            for (i, &b) in rem.iter().enumerate() {
                tail |= u64::from(b) << (i * 8);
            }
            h0 = (h0 ^ tail).wrapping_mul(MUL3);
        }
        h = (h0 ^ h1.rotate_left(29)).wrapping_mul(MUL0);
        h ^= h >> 33;
        h = h.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
        h ^= h >> 33;
        return h;
    }

    // 4-way parallel 32-byte stride for high ILP on modern x86-64/ARM64 pipelines.
    let (blocks, tail32) = bytes.as_chunks::<32>();
    if !blocks.is_empty() {
        let mut h0 = h;
        let mut h1 = h ^ MUL1;
        let mut h2 = h ^ MUL2;
        let mut h3 = h ^ MUL3;
        for b in blocks {
            let w0 = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
            let w1 = u64::from_le_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]);
            let w2 = u64::from_le_bytes([b[16], b[17], b[18], b[19], b[20], b[21], b[22], b[23]]);
            let w3 = u64::from_le_bytes([b[24], b[25], b[26], b[27], b[28], b[29], b[30], b[31]]);
            h0 = (h0.rotate_left(5) ^ w0).wrapping_mul(MUL0);
            h1 = (h1.rotate_left(7) ^ w1).wrapping_mul(MUL1);
            h2 = (h2.rotate_left(11) ^ w2).wrapping_mul(MUL2);
            h3 = (h3.rotate_left(13) ^ w3).wrapping_mul(MUL3);
        }
        h = (h0 ^ h1.rotate_left(17)).wrapping_mul(MUL0).wrapping_add(h2 ^ h3.rotate_left(29));
    }

    let (chunks, rem) = tail32.as_chunks::<8>();
    for &c in chunks {
        let word = u64::from_le_bytes(c);
        h = (h.rotate_left(5) ^ word).wrapping_mul(MUL0);
    }
    if !rem.is_empty() {
        let mut tail = 0u64;
        for (i, &b) in rem.iter().enumerate() {
            tail |= u64::from(b) << (i * 8);
        }
        h = (h.rotate_left(5) ^ tail).wrapping_mul(MUL0);
    }
    h ^= h >> 33;
    h = h.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    h ^= h >> 33;
    h
}

#[inline]
fn compute_tlut_hash(bp: &BpState, fmt: TextureFormat, tlut_off: u32) -> u64 {
    let tlut_len = match fmt {
        TextureFormat::C4 => 32,
        TextureFormat::C8 => 512,
        TextureFormat::C14X2 => 32768,
        _ => return 0,
    };
    let start = (tlut_off as usize).min(bp.tmem.len());
    let end = start.saturating_add(tlut_len).min(bp.tmem.len());
    fast_hash64(&bp.tmem[start..end]).max(1)
}

#[inline]
fn mem1_sentinel_hash(mem1: &[u8], addr: u32) -> u64 {
    if mem1.is_empty() {
        return 0;
    }
    let start = (addr as usize) % mem1.len();
    let end = start.saturating_add(64).min(mem1.len());
    fast_hash64(&mem1[start..end])
}

/// Returns true if a GPU-resident EFB-to-Texture copy encoded with `EfbCopyFormat`
/// `efb_fmt` is compatible with a texture unit sampling `TextureFormat` `tex_fmt`.
#[inline]
const fn efb_copy_format_matches_tex(efb_fmt: u8, tex_fmt: u8) -> bool {
    match efb_fmt {
        0 => tex_fmt == 0,                  // R4 -> I4
        1 | 7 | 8 | 9 | 10 => tex_fmt == 1, // R8 / A8 / R8Alt / G8 / B8 -> I8
        2 => tex_fmt == 2,                  // Ra4 -> IA4
        3 | 11 | 12 => tex_fmt == 3,        // Ra8 / Rg8(Z16) / Gb8(Z16L) -> IA8
        4 => tex_fmt == 4,                  // Rgb565 -> RGB565
        5 => tex_fmt == 5,                  // Rgb5A3 -> RGB5A3
        6 => tex_fmt == 6,                  // Rgba8 -> RGBA8
        _ => false,
    }
}
