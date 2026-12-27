//! Pipeline key specialization, Flipper block-tiled texture cache with content
//! hashing and dirty-range invalidation, and disk-persisted `VkPipelineCache`
//! helpers.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use gc_gx::bp::{BpState, reg};
use gc_gx::texture::{TextureFormat, TlutFormat, decode_texture};

/// Canonical key identifying a specialized Vulkan graphics pipeline for Flipper GX.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PipelineKey {
    /// Active TEV stage count (`1..=16`).
    pub num_tev_stages: u8,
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
    /// Color write enabled (`BLENDMODE[3]`).
    pub color_write: bool,
    /// Alpha write enabled (`BLENDMODE[4]`).
    pub alpha_write: bool,
    /// Cull mode (`GENMODE[15:14]`).
    pub cull_mode: u8,
    /// True if using the full 16-stage ubershader instead of specialized shader.
    pub is_uber: bool,
}

impl PipelineKey {
    /// Derives a [`PipelineKey`] directly from the current Flipper [`BpState`].
    #[must_use]
    pub fn from_bp(bp: &BpState, is_uber: bool) -> Self {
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

        Self {
            num_tev_stages: if is_uber { 16 } else { bp.num_tev_stages() as u8 },
            alpha_test_enabled: is_uber || !alpha_always,
            fog_enabled: is_uber || fog_type != 0,
            ztex_depth_write: is_uber || (ztex_op != 0 && !bp.early_z()),
            depth_test: (zmode & 1) != 0,
            depth_write: ((zmode >> 4) & 1) != 0,
            depth_func: ((zmode >> 1) & 7) as u8,
            blend_enable: (blend & 1) != 0,
            blend_subtract: ((blend >> 11) & 1) != 0,
            src_factor: ((blend >> 8) & 7) as u8,
            dst_factor: ((blend >> 5) & 7) as u8,
            color_write: ((blend >> 3) & 1) != 0,
            alpha_write: ((blend >> 4) & 1) != 0,
            cull_mode: ((gen_mode >> 14) & 3) as u8,
            is_uber,
        }
    }
}

/// Lookup key for a decoded GameCube block-tiled texture in MEM1/TMEM.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TextureKey {
    /// Physical MEM1 byte address (or TMEM offset when manually managed).
    pub addr: u32,
    /// Texture width in texels (`1..=1024`).
    pub width: u16,
    /// Texture height in texels (`1..=1024`).
    pub height: u16,
    /// Raw Flipper texture format code.
    pub format_raw: u8,
    /// TLUT TMEM byte offset (for C4/C8/C14X2 formats).
    pub tlut_offset: u32,
    /// Raw TLUT format code.
    pub tlut_format_raw: u8,
    /// True when texture resides in TMEM (`TX_SETIMAGE1[21]`).
    pub manual_tmem: bool,
}

/// Cached CPU-decoded RGBA8888 texture entry with content hash and MEM1 range.
#[derive(Clone, Debug)]
pub struct CachedTextureEntry {
    /// Lookup key.
    pub key: TextureKey,
    /// FNV-1a 64-bit hash of the encoded source bytes + active TLUT bytes.
    pub content_hash: u64,
    /// Encoded source byte length in MEM1 (for dirty-range overlap checks).
    pub byte_len: u32,
    /// Monotonic generation counter incremented whenever content changes.
    pub generation: u64,
    /// Decoded linear RGBA8888 pixels (`width * height * 4`).
    pub rgba: Vec<u8>,
}

/// Content-hashed Flipper texture cache supporting all GC block-tiled formats
/// and MEM1 dirty-range invalidation (for EFB-to-Texture writes).
#[derive(Clone, Debug, Default)]
pub struct TextureCache {
    entries: HashMap<TextureKey, CachedTextureEntry>,
    next_generation: u64,
    hits: u64,
    misses: u64,
}

impl TextureCache {
    /// Creates an empty Flipper texture cache.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of currently cached texture entries.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns true if the cache holds no entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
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

    /// Invalidates all entries (e.g. on console reset or `BPMEM_TEXINVALIDATE`).
    pub fn invalidate_all(&mut self) {
        self.entries.clear();
    }

    /// Invalidates any MEM1-backed texture overlapping `[start_addr, start_addr + len)`.
    ///
    /// Called whenever an EFB-to-Texture or EFB-to-XFB copy writes into MEM1.
    pub fn invalidate_range(&mut self, start_addr: u32, len: u32) {
        if len == 0 {
            return;
        }
        let end_addr = start_addr.saturating_add(len);
        self.entries.retain(|k, entry| {
            if k.manual_tmem {
                return true;
            }
            let e_start = k.addr;
            let e_end = e_start.saturating_add(entry.byte_len);
            e_end <= start_addr || e_start >= end_addr
        });
    }

    /// Resolves texture unit `unit_idx` (`0..8`) from `bp` and `mem1`, decoding
    /// only on cache miss or content-hash change.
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
        let width = unit.width() as usize;
        let height = unit.height() as usize;
        let manual = unit.cache_manually_managed();
        let addr = if manual { unit.tmem_even_addr() as u32 } else { unit.image_base_addr() };
        let tlut_off = unit.tlut_tmem_addr() as u32;
        let tlut_fmt_raw = unit.tlut_format_raw();

        let key = TextureKey {
            addr,
            width: width as u16,
            height: height as u16,
            format_raw: unit.format_raw(),
            tlut_offset: tlut_off,
            tlut_format_raw: tlut_fmt_raw,
            manual_tmem: manual,
        };

        let byte_len = fmt.mip_byte_size(width, height);
        let src_slice: &[u8] = if manual {
            let start = (addr as usize).min(bp.tmem.len());
            let end = start.saturating_add(byte_len).min(bp.tmem.len());
            &bp.tmem[start..end]
        } else if mem1.is_empty() {
            &[]
        } else {
            let start = (addr as usize) % mem1.len();
            let end = start.saturating_add(byte_len).min(mem1.len());
            &mem1[start..end]
        };

        let tlut_slice = &bp.tmem[(tlut_off as usize).min(bp.tmem.len())..];
        let tlut_hash_len = match fmt {
            TextureFormat::C4 => 32,
            TextureFormat::C8 => 512,
            TextureFormat::C14X2 => 32768,
            _ => 0,
        };
        let mut hash = fnv1a64(src_slice);
        if tlut_hash_len > 0 {
            let t_end = tlut_hash_len.min(tlut_slice.len());
            hash = fnv1a64_extend(hash, &tlut_slice[..t_end]);
        }

        if let Some(existing) = self.entries.get(&key)
            && existing.content_hash == hash
        {
            self.hits += 1;
            return Some((self.entries.get(&key)?, false));
        }

        self.misses += 1;
        self.next_generation += 1;
        let generation = self.next_generation;
        let mut rgba = vec![0u8; width * height * 4];
        decode_texture(
            &mut rgba,
            src_slice,
            width,
            height,
            fmt,
            tlut_slice,
            TlutFormat::from_raw(tlut_fmt_raw),
        );

        self.entries.insert(
            key,
            CachedTextureEntry {
                key,
                content_hash: hash,
                byte_len: byte_len as u32,
                generation,
                rgba,
            },
        );
        Some((self.entries.get(&key)?, true))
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
