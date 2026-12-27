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

/// Canonical key identifying a specialized Vulkan graphics pipeline for Flipper GX.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PipelineKey {
    /// Active TEV stage count (`1..=16`).
    pub num_tev_stages: u8,
    /// True if indirect texturing stages are enabled (`num_ind_stages > 0`).
    pub has_indirect: bool,
    /// True if any active TEV stage uses compare mode (`c_bias == 3 || a_bias == 3`).
    pub has_tev_compare: bool,
    /// True if alpha test can reject pixels (not `Always && Always`).
    pub alpha_test_enabled: bool,
    /// True if fog is enabled (`fog_type != 0`).
    pub fog_enabled: bool,
    /// True if fragment shader writes `gl_FragDepth` via Z-texture (`ztex_op != 0 && !early_z`).
    pub ztex_depth_write: bool,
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
    /// True if using the full 16-stage ubershader instead of specialized shader.
    pub is_uber: bool,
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
        let alpha_cmp = bp.regs[reg::ALPHA_COMPARE as usize];
        let comp0 = (alpha_cmp >> 16) & 7;
        let comp1 = (alpha_cmp >> 19) & 7;
        let logic = (alpha_cmp >> 22) & 3;
        let alpha_always = logic == 0 && comp0 == 7 && comp1 == 7;

        let fog_type = (bp.regs[reg::FOG_PARAM_3 as usize] >> 21) & 7;
        let ztex_op = (bp.regs[reg::ZTEX_2 as usize] >> 2) & 3;
        let zmode = bp.regs[reg::ZMODE as usize];
        let blend = bp.regs[reg::BLENDMODE as usize];
        let gen_mode = bp.regs[reg::GENMODE as usize];
        let num_tev = bp.num_tev_stages();
        let has_indirect = is_uber || bp.num_ind_stages() > 0;
        let has_tev_compare = is_uber
            || (0..num_tev).any(|s| {
                let cc = bp.regs[reg::TEV_COLOR_ENV as usize + s * 2];
                let ac = bp.regs[reg::TEV_ALPHA_ENV as usize + s * 2];
                ((cc >> 16) & 3) == 3 || ((ac >> 16) & 3) == 3
            });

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

        let raw_cull = ((gen_mode >> 14) & 3) as u8;
        let cull_mode = match prim {
            Primitive::Lines | Primitive::LineStrip | Primitive::Points => 0,
            _ => raw_cull,
        };

        Self {
            num_tev_stages: if is_uber { 16 } else { num_tev as u8 },
            has_indirect,
            has_tev_compare,
            alpha_test_enabled: is_uber || !alpha_always,
            fog_enabled: is_uber || fog_type != 0,
            ztex_depth_write: is_uber || (ztex_op != 0 && !bp.early_z()),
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
            is_uber,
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

    /// Returns the matching 16-stage TEV ubershader key sharing the exact same
    /// fixed-function rasterization, depth, blend, and logic-op state so an
    /// uncompiled specialized pipeline can immediately draw via the precompiled
    /// ubershader with zero shader-compilation stutter.
    #[must_use]
    pub const fn to_uber_key(self) -> Self {
        Self {
            num_tev_stages: 16,
            has_indirect: true,
            has_tev_compare: true,
            alpha_test_enabled: true,
            fog_enabled: true,
            ztex_depth_write: true,
            is_uber: true,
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

/// Content-hashed Flipper texture cache supporting all GC block-tiled formats,
/// TMEM-preloaded split `RGBA8`, epoch-based zero-hash draw hits, and
/// GPU-resident EFB-to-Texture tracking.
#[derive(Clone, Debug)]
pub struct TextureCache {
    entries: FxHashMap<TextureKey, CachedTextureEntry>,
    efb_copies: FxHashMap<u32, EfbTexRecord>,
    gpu_sampled_efb_addrs: FxHashSet<u32>,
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
            gpu_sampled_efb_addrs: FxHashSet::default(),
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
        self.gpu_sampled_efb_addrs.clear();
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
    }

    /// Registers a GPU-resident EFB-to-Texture copy at `dest_addr` so subsequent
    /// draws sampling `dest_addr` bind the VRAM image directly with zero PCIe readback.
    pub fn register_efb_copy(
        &mut self,
        dest_addr: u32,
        dst_w: u16,
        dst_h: u16,
        copy_format_raw: u8,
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
            manual_tmem: false,
            is_efb_copy: true,
        };
        let sentinel_hash = mem1_sentinel_hash(mem1, dest_addr);
        self.efb_copies
            .insert(dest_addr, EfbTexRecord { key, byte_len: byte_len.max(32), sentinel_hash });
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
        if !manual && !self.efb_copies.is_empty() {
            let addr = unit.image_base_addr();
            if let Some(&rec) = self.efb_copies.get(&addr) {
                // Verify CPU/DMA did not overwrite MEM1 at `addr` since the EFB copy.
                let cur_sentinel = mem1_sentinel_hash(mem1, addr);
                if cur_sentinel == rec.sentinel_hash {
                    self.gpu_sampled_efb_addrs.insert(addr);
                    self.hits += 1;
                    return Some(ResolvedTexture::GpuEfb(rec.key));
                }
                self.efb_copies.remove(&addr);
                self.gpu_sampled_efb_addrs.remove(&addr);
                self.efb_gen = self.efb_gen.wrapping_add(1).max(1);
            }
        }
        // O(1) zero-hash fast path when already validated in the current epoch.
        let fmt = TextureFormat::from_raw(unit.format_raw())?;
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
            tlut_offset: unit.tlut_tmem_addr() as u32,
            tlut_format_raw: unit.tlut_format_raw(),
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
        let key = TextureKey {
            addr,
            odd_addr,
            width: unit.width() as u16,
            height: unit.height() as u16,
            format_raw: unit.format_raw(),
            tlut_offset: unit.tlut_tmem_addr() as u32,
            tlut_format_raw: unit.tlut_format_raw(),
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
        let tlut_hash_len = match fmt {
            TextureFormat::C4 => 32,
            TextureFormat::C8 => 512,
            TextureFormat::C14X2 => 32768,
            _ => 0,
        };
        let mut hash = fast_hash64(src_slice);
        if is_split_rgba8 {
            hash = fast_hash64_extend(hash, src_gb_slice);
        }
        if tlut_hash_len > 0 {
            let t_end = tlut_hash_len.min(tlut_slice.len());
            hash = fast_hash64_extend(hash, &tlut_slice[..t_end]);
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

/// Fast 64-bit word-at-a-time content hash (8 bytes per iteration).
#[inline]
fn fast_hash64(bytes: &[u8]) -> u64 {
    fast_hash64_extend(0x9E37_79B9_7F4A_7C15 ^ (bytes.len() as u64), bytes)
}

#[inline]
fn fast_hash64_extend(mut h: u64, bytes: &[u8]) -> u64 {
    const MUL0: u64 = 0x517C_C1B7_2722_0A95;
    const MUL1: u64 = 0x9E37_79B1_85EB_CA87;
    const MUL2: u64 = 0xC2B2_AE3D_27D4_EB4F;
    const MUL3: u64 = 0x1656_67B1_9E37_79F9;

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
fn mem1_sentinel_hash(mem1: &[u8], addr: u32) -> u64 {
    if mem1.is_empty() {
        return 0;
    }
    let start = (addr as usize) % mem1.len();
    let end = start.saturating_add(64).min(mem1.len());
    fast_hash64(&mem1[start..end])
}
