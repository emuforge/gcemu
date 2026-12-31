//! Dedicated-thread Vulkan 1.1+ Flipper GX hardware renderer (M8).
//!
//! Consumes Flipper GX commands directly through [`gc_gx::GxFrontend`] and
//! [`gc_gx::GxEventSink`] without duplicating FIFO/VCD/VAT/CP/XF/BP/PE parsing.
//!
//! This is one of the two named crates permitted to contain `unsafe` code
//! (Vulkan 1.1+ FFI via `ash`, isolated in [`vulkan`] and [`worker`]). Every
//! `unsafe` block carries an explicit `// SAFETY:` justification.
#![deny(unsafe_op_in_unsafe_fn)]

pub mod cache;
pub mod shaders;
pub mod share;
pub mod spv;
mod vertex_simd;
pub mod vulkan;
mod worker;

use std::path::PathBuf;
use std::sync::mpsc;
use std::thread::JoinHandle;

use gc_gx::bp::{BpState, CullMode, PixelFormat, reg};
use gc_gx::cp::{CpState, RawGpuVertex};
use gc_gx::events::{DrawPacket, EfbCopyRequest, GxEventSink, Primitive};
use gc_gx::fifo::{GxFrontend, GxState};
use gc_gx::pe::PeState;
use gc_gx::texture::{encode_efb_to_texture, encode_efb_to_texture_with_fmt};
use gc_gx::xf::XfState;
use gc_types::map::{EFB_HEIGHT, EFB_WIDTH};
use gc_types::{GxBackend, GxRenderConfig, IrqLine, PiIrq};

use crate::cache::{PipelineKey, TextureCache};
use crate::shaders::{GpuVertex, TevUniforms, XF_HDR_WORDS};
#[cfg(target_os = "android")]
pub use crate::share::AhbFrame;
#[cfg(target_os = "macos")]
pub use crate::share::IosurfaceFrame;
#[cfg(unix)]
pub use crate::share::{DmabufFrame, SharedBufferExport, SharedFrame, SharedPresent};
pub use crate::vulkan::{DeviceInfo, DeviceKind, enumerate_devices};
pub use crate::worker::WorkerInitInfo;
use crate::worker::{
    AsyncEfbRamSyncCmd, BoundTexSlot, CompletedEfbRamSync, EfbClearCmd, GpuDrawCall,
    GpuEfbCopyTexCmd, GxBatchOp, GxCmd, GxFrameBatch, MAX_SLOT_DRAWS, MAX_SLOT_EFB_COPIES,
    MAX_SLOT_INDICES, MAX_SLOT_VERTICES, MAX_SLOT_XF_POOL_WORDS, MappedBuf, TextureUpload,
    pack_sampler_idx, spawn_worker,
};

/// O(1) generation-counter snapshot of the most recent draw call so consecutive
/// display-list primitives with identical BP/viewport state coalesce in ~3 ns,
/// and same-dimension texture-only BP register switches skip rebuilding
/// [`PipelineKey`] and 1.5 KiB [`TevUniforms`] with zero extra copies.
#[derive(Clone, Copy, Debug, Default)]
struct LastDrawState {
    valid: bool,
    bp_gen: u64,
    bp_non_tex_gen: u64,
    vp_gen: u64,
    prim_is_pt_line: bool,
    tex_epoch: u64,
    render_scale: u32,
    zfreeze_active: bool,
    tex_dims: [(u16, u16); 8],
    pipe_idx: u16,
    ubo_idx: u32,
    viewport: [f32; 4],
    depth_range: [f32; 2],
    scissor: [i32; 4],
}

impl LastDrawState {
    #[inline]
    const fn matches(
        &self,
        vp_gen: u64,
        bp_gen: u64,
        prim_is_pt_line: bool,
        tex_epoch: u64,
        render_scale: u32,
    ) -> bool {
        self.valid
            && self.bp_gen == bp_gen
            && self.vp_gen == vp_gen
            && self.prim_is_pt_line == prim_is_pt_line
            && self.tex_epoch == tex_epoch
            && self.render_scale == render_scale
    }

    #[inline]
    const fn matches_non_tex(
        &self,
        vp_gen: u64,
        bp_non_tex_gen: u64,
        prim_is_pt_line: bool,
        render_scale: u32,
        zfreeze_active: bool,
    ) -> bool {
        self.valid
            && !zfreeze_active
            && !self.zfreeze_active
            && self.bp_non_tex_gen == bp_non_tex_gen
            && self.vp_gen == vp_gen
            && self.prim_is_pt_line == prim_is_pt_line
            && self.render_scale == render_scale
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn capture_full(
        &mut self,
        vp_gen: u64,
        bp_gen: u64,
        bp_non_tex_gen: u64,
        prim_is_pt_line: bool,
        tex_epoch: u64,
        render_scale: u32,
        zfreeze_active: bool,
        tex_dims: [(u16, u16); 8],
        pipe_idx: u16,
        ubo_idx: u32,
        viewport: [f32; 4],
        depth_range: [f32; 2],
        scissor: [i32; 4],
    ) {
        self.valid = true;
        self.bp_gen = bp_gen;
        self.bp_non_tex_gen = bp_non_tex_gen;
        self.vp_gen = vp_gen;
        self.prim_is_pt_line = prim_is_pt_line;
        self.tex_epoch = tex_epoch;
        self.render_scale = render_scale;
        self.zfreeze_active = zfreeze_active;
        self.tex_dims = tex_dims;
        self.pipe_idx = pipe_idx;
        self.ubo_idx = ubo_idx;
        self.viewport = viewport;
        self.depth_range = depth_range;
        self.scissor = scissor;
    }
}

/// Deferred last non-zfreeze triangle reference inside the active batch, resolved
/// into `zfreeze_ref` only when a draw enables `bp.zfreeze()` or right before the
/// batch is submitted (matching Dolphin's lazy Z-Freeze plane evaluation).
#[derive(Clone, Copy, Debug)]
struct PendingZFreezeTri {
    tri_start: u32,
    x_orig: f32,
    y_orig: f32,
    wd: f32,
    ht: f32,
    far_z: f32,
    z_range: f32,
}

/// Incremental arena allocator into `batch.xf_pool` (`Vec<[u32; 4]>`), appending
/// ONLY the XF sub-blocks (`pos_matrices`, `normal_matrices`, `post_matrices`,
/// `lights`) whose generation counters advanced since the previous draw, plus a
/// compact 18-word (`288`-byte) draw header!
#[derive(Clone, Copy, Debug, Default)]
struct XfUniformCache {
    batch_valid: bool,
    pos_valid: bool,
    norm_valid: bool,
    post_valid: bool,
    lights_valid: bool,
    last_hdr_off: u32,
    pos_off: u32,
    norm_off: u32,
    post_off: u32,
    lights_off: u32,
    pos_rows_uploaded: usize,
    norm_rows_uploaded: usize,
    pos_mtx_gen: u64,
    norm_mtx_gen: u64,
    post_mtx_gen: u64,
    lights_gen: u64,
    regs_gen: u64,
    viewport_gen: u64,
    bp_tc_gen: u64,
}

#[inline]
fn f4_to_u4(v: [f32; 4]) -> [u32; 4] {
    [v[0].to_bits(), v[1].to_bits(), v[2].to_bits(), v[3].to_bits()]
}

impl XfUniformCache {
    #[inline]
    fn invalidate_batch(&mut self) {
        self.batch_valid = false;
        self.pos_valid = false;
        self.norm_valid = false;
        self.post_valid = false;
        self.lights_valid = false;
        self.pos_rows_uploaded = 0;
        self.norm_rows_uploaded = 0;
    }

    #[inline]
    fn reset_all(&mut self) {
        *self = Self::default();
    }

    /// Ensures the current `xf` + `bp` texgen state is present in `xf_pool`,
    /// lazily skipping unused normal/post/light sub-blocks and uploading only the
    /// active prefix of `pos_matrices` / `normal_matrices` referenced by the draw.
    #[inline]
    fn sync_and_push(
        &mut self,
        xf: &XfState,
        bp: &BpState,
        supports_depth_clamp_clip: bool,
        needed_pos_rows: usize,
        needed_norm_rows: usize,
        xf_pool: &mut MappedBuf<[u32; 4]>,
    ) -> u32 {
        let needed_pos = needed_pos_rows.clamp(3, 64);
        let needed_norm = needed_norm_rows.clamp(3, 32);
        let need_norm = xf.need_norm0() || xf.need_ntb();
        if self.batch_valid
            && self.pos_mtx_gen == xf.pos_mtx_gen
            && needed_pos <= self.pos_rows_uploaded
            && (!need_norm
                || (self.norm_valid
                    && self.norm_mtx_gen == xf.norm_mtx_gen
                    && needed_norm <= self.norm_rows_uploaded))
            && self.post_mtx_gen == xf.post_mtx_gen
            && self.lights_gen == xf.lights_gen
            && self.regs_gen == xf.regs_gen
            && self.viewport_gen == xf.viewport_gen
            && self.bp_tc_gen == bp.tex_coord_gen
        {
            return self.last_hdr_off;
        }
        let fresh = !self.batch_valid;
        let post_skip = xf.post_skip_mask();
        let need_post = xf.dual_tex_enabled && post_skip != 0xFF;
        let need_lights = xf.any_lit() || xf.need_ntb();

        let pos_dirty = !self.pos_valid
            || self.pos_mtx_gen != xf.pos_mtx_gen
            || needed_pos > self.pos_rows_uploaded;
        let norm_dirty = need_norm
            && (!self.norm_valid
                || self.norm_mtx_gen != xf.norm_mtx_gen
                || needed_norm > self.norm_rows_uploaded);
        let post_dirty = need_post && (!self.post_valid || self.post_mtx_gen != xf.post_mtx_gen);
        let lights_dirty = need_lights && (!self.lights_valid || self.lights_gen != xf.lights_gen);
        let regs_dirty =
            fresh || self.regs_gen != xf.regs_gen || self.viewport_gen != xf.viewport_gen;
        let tc_dirty = fresh || self.bp_tc_gen != bp.tex_coord_gen;

        if !(pos_dirty || norm_dirty || post_dirty || lights_dirty || regs_dirty || tc_dirty) {
            return self.last_hdr_off;
        }

        let base_len = xf_pool.len();
        let spare = xf_pool.spare_slice_mut();
        let mut cursor = 0usize;

        if pos_dirty {
            self.pos_mtx_gen = xf.pos_mtx_gen;
            self.pos_off = (base_len + cursor) as u32;
            self.pos_valid = true;
            let row_count = needed_pos.min(64);
            self.pos_rows_uploaded = row_count;
            if cursor + row_count <= spare.len() {
                // SAFETY: `xf.pos_matrices` has 64 contiguous `[f32; 4]` rows (`256` f32s)
                // with identical 16-byte layout to `[u32; 4]`, non-overlapping with `spare`.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        xf.pos_matrices.as_ptr().cast::<[u32; 4]>(),
                        spare.as_mut_ptr().add(cursor),
                        row_count,
                    );
                }
                cursor += row_count;
            }
        }
        if norm_dirty {
            self.norm_mtx_gen = xf.norm_mtx_gen;
            self.norm_off = (base_len + cursor) as u32;
            self.norm_valid = true;
            let row_count = needed_norm.min(32);
            self.norm_rows_uploaded = row_count;
            let (rows, _) = xf.normal_matrices.as_chunks::<3>();
            let rows = &rows[..row_count.min(rows.len())];
            if cursor + rows.len() <= spare.len() {
                for (dst, &r) in spare[cursor..cursor + rows.len()].iter_mut().zip(rows.iter()) {
                    *dst = f4_to_u4([r[0], r[1], r[2], 0.0]);
                }
                cursor += rows.len();
            }
        }
        if post_dirty {
            self.post_mtx_gen = xf.post_mtx_gen;
            self.post_off = (base_len + cursor) as u32;
            self.post_valid = true;
            let row_count = 64usize;
            if cursor + row_count <= spare.len() {
                // SAFETY: `xf.post_matrices` has 64 contiguous `[f32; 4]` rows (`256` f32s)
                // with identical 16-byte layout to `[u32; 4]`, non-overlapping with `spare`.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        xf.post_matrices.as_ptr().cast::<[u32; 4]>(),
                        spare.as_mut_ptr().add(cursor),
                        row_count,
                    );
                }
                cursor += row_count;
            }
        }
        if lights_dirty {
            self.lights_gen = xf.lights_gen;
            self.lights_off = (base_len + cursor) as u32;
            self.lights_valid = true;
            if cursor + 40 <= spare.len() {
                for l in &xf.lights {
                    let dist_att0 = if l.dist_att[0].abs() < 1e-5
                        && l.dist_att[1].abs() < 1e-5
                        && l.dist_att[2].abs() < 1e-5
                    {
                        1e-5
                    } else {
                        l.dist_att[0]
                    };
                    // Match Dolphin `VertexShaderManager.cpp`: normalize light direction in
                    // `f64` and sanitize `NaN`/`Inf` so uninitialized direction slots never
                    // overflow or poison spotlight/specular dot products.
                    let sanitize = |v: f32| -> f32 {
                        if v.is_nan() {
                            0.0
                        } else if v.is_infinite() {
                            if v.is_sign_positive() { 1.0 } else { -1.0 }
                        } else {
                            v
                        }
                    };
                    let dx = f64::from(l.dir[0]);
                    let dy = f64::from(l.dir[1]);
                    let dz = f64::from(l.dir[2]);
                    let inv_norm = 1.0 / (dx * dx + dy * dy + dz * dz).sqrt();
                    let dir = [
                        sanitize((dx * inv_norm) as f32),
                        sanitize((dy * inv_norm) as f32),
                        sanitize((dz * inv_norm) as f32),
                    ];
                    spare[cursor] = f4_to_u4([
                        f32::from(l.color[0]),
                        f32::from(l.color[1]),
                        f32::from(l.color[2]),
                        f32::from(l.color[3]),
                    ]);
                    spare[cursor + 1] = f4_to_u4([l.cos_att[0], l.cos_att[1], l.cos_att[2], 0.0]);
                    spare[cursor + 2] = f4_to_u4([dist_att0, l.dist_att[1], l.dist_att[2], 0.0]);
                    spare[cursor + 3] = f4_to_u4([l.pos[0], l.pos[1], l.pos[2], 0.0]);
                    spare[cursor + 4] = f4_to_u4([dir[0], dir[1], dir[2], 0.0]);
                    cursor += 5;
                }
            }
        }
        self.regs_gen = xf.regs_gen;
        self.viewport_gen = xf.viewport_gen;
        self.bp_tc_gen = bp.tex_coord_gen;

        let hdr_off = (base_len + cursor) as u32;
        if cursor + XF_HDR_WORDS <= spare.len() {
            let hdr = &mut spare[cursor..cursor + XF_HDR_WORDS];
            // 0: sub-block offsets
            hdr[0] = [
                self.pos_off,
                if self.norm_valid { self.norm_off } else { 0 },
                if self.post_valid { self.post_off } else { 0 },
                if self.lights_valid { self.lights_off } else { 0 },
            ];
            // 1..2: projection + ortho + y_flip
            let p = &xf.projection.raw;
            hdr[1] = f4_to_u4([p[0], p[1], p[2], p[3]]);
            hdr[2] = f4_to_u4([
                p[4],
                p[5],
                if xf.projection.ortho { 1.0 } else { 0.0 },
                if xf.viewport.ht < 0.0 { -1.0 } else { 1.0 },
            ]);
            // 3: meta
            let flags = u32::from(xf.dual_tex_enabled)
                | (u32::from(xf.need_norm0()) << 1)
                | (u32::from(xf.need_ntb()) << 2)
                | (u32::from(xf.post_skip_mask()) << 8);
            let x_flip: f32 = if xf.viewport.wd < 0.0 { -1.0 } else { 1.0 };
            hdr[3] = [
                (xf.num_chan as usize).min(2) as u32,
                (xf.num_tex_gen as usize).min(8) as u32,
                flags,
                x_flip.to_bits(),
            ];
            // 4..5: amb_color[0..2]
            for (i, amb) in xf.amb_color.iter().enumerate() {
                let a = amb.to_be_bytes();
                hdr[4 + i] =
                    f4_to_u4([f32::from(a[0]), f32::from(a[1]), f32::from(a[2]), f32::from(a[3])]);
            }
            // 6..7: mat_color[0..2]
            for (i, mat) in xf.mat_color.iter().enumerate() {
                let m = mat.to_be_bytes();
                hdr[6 + i] =
                    f4_to_u4([f32::from(m[0]), f32::from(m[1]), f32::from(m[2]), f32::from(m[3])]);
            }
            // 8: chan_ctrl
            hdr[8] = [xf.color_chan[0], xf.color_chan[1], xf.alpha_chan[0], xf.alpha_chan[1]];
            // 9..10: tex_mtx_info
            hdr[9] =
                [xf.tex_mtx_info[0], xf.tex_mtx_info[1], xf.tex_mtx_info[2], xf.tex_mtx_info[3]];
            hdr[10] =
                [xf.tex_mtx_info[4], xf.tex_mtx_info[5], xf.tex_mtx_info[6], xf.tex_mtx_info[7]];
            // 11..12: post_mtx_info
            hdr[11] = [
                xf.post_mtx_info[0],
                xf.post_mtx_info[1],
                xf.post_mtx_info[2],
                xf.post_mtx_info[3],
            ];
            hdr[12] = [
                xf.post_mtx_info[4],
                xf.post_mtx_info[5],
                xf.post_mtx_info[6],
                xf.post_mtx_info[7],
            ];
            // 13..16: tex_scales
            for i in 0..4 {
                let t0 = &bp.tex_coords[i * 2];
                let t1 = &bp.tex_coords[i * 2 + 1];
                hdr[13 + i] = f4_to_u4([
                    ((t0.s & 0xFFFF) + 1) as f32,
                    ((t0.t & 0xFFFF) + 1) as f32,
                    ((t1.s & 0xFFFF) + 1) as f32,
                    ((t1.t & 0xFFFF) + 1) as f32,
                ]);
            }
            // 17: line_pt
            let lp = bp.regs[reg::LINE_PT_WIDTH as usize];
            let line_half_ndc = ((lp & 0xFF).max(6) as f32) / (12.0 * 320.0);
            let pt_rx = (((lp >> 8) & 0xFF).max(6) as f32) / (12.0 * 320.0);
            let pt_ry = (((lp >> 8) & 0xFF).max(6) as f32) / (12.0 * 240.0);
            hdr[17] = f4_to_u4([line_half_ndc, pt_rx, pt_ry, 0.0]);
            // 18: vertex-stage depth range [z_scale, z_bias, 0, 0]
            let (z_scale, z_bias) =
                if supports_depth_clamp_clip && needs_vertex_depth_range(&xf.viewport) {
                    (xf.viewport.z_range / 16_777_215.0, xf.viewport.far_z / 16_777_215.0)
                } else {
                    (1.0, 1.0)
                };
            hdr[18] = f4_to_u4([z_scale, z_bias, 0.0, 0.0]);
            cursor += XF_HDR_WORDS;
        }
        xf_pool.advance_len(cursor);

        self.last_hdr_off = hdr_off;
        self.batch_valid = true;
        hdr_off
    }
}

/// Dedicated-thread Vulkan 1.1+ Flipper GX hardware backend implementing
/// [`gc_types::GxBackend`].
pub struct VulkanGxBackend {
    config: GxRenderConfig,
    cache_dir: Option<PathBuf>,
    /// Shared Flipper GX frontend (CP/GP FIFO/VCD/VAT/XF/BP/PE/TMEM).
    pub frontend: GxFrontend,
    /// Content-hashed Flipper block-tiled texture cache.
    pub tex_cache: TextureCache,
    /// Adapter and zero-copy capabilities discovered on worker init.
    pub info: WorkerInitInfo,

    cmd_tx: mpsc::SyncSender<GxCmd>,
    recycle_rx: Option<mpsc::Receiver<GxFrameBatch>>,
    efb_ram_rx: mpsc::Receiver<CompletedEfbRamSync>,
    efb_ram_epoch: u64,
    worker_handle: Option<JoinHandle<()>>,
    active_batch: Option<GxFrameBatch>,
    last_draw_state: LastDrawState,
    xf_cache: XfUniformCache,
    last_rgba: Vec<u8>,
    last_rgba_valid: bool,
    last_width: u32,
    last_height: u32,
    odd_field: bool,
    /// When driven by `gc-core`'s VI state machine, tracks the real VI field parity
    /// (`true` = odd/top field) instead of toggling heuristically on every XFB/present call.
    vi_odd_field: Option<bool>,
    use_specialized: bool,
    used_shared_present: bool,
    snapshot_dirty: bool,
    efb_gpu_color_dirty: bool,
    efb_gpu_depth_dirty: bool,
    efb_color_valid_tiles: [u64; 2],
    efb_depth_valid_tiles: [u64; 2],
    force_efb_copy_to_ram: bool,
    has_presented_xfb: bool,
    tex_invalidated_this_frame: bool,
    /// Persistent Z-freeze reference plane `[dz_dx, dz_dy, z_origin]` in normalized `[0, 1]` depth per EFB pixel.
    zfreeze_ref: [f32; 3],
    /// Deferred last non-zfreeze triangle in `active_batch` for lazy Z-Freeze evaluation.
    zfreeze_pending: Option<PendingZFreezeTri>,
    /// Cached `(addr, width, height, line_stride)` sent to the worker for multi-band XFB stitching.
    last_vi_target: (u32, u32, u32, u32),
}

impl std::fmt::Debug for VulkanGxBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VulkanGxBackend")
            .field("config", &self.config)
            .field("device", &self.info.device_info)
            .field("last_dims", &(self.last_width, self.last_height))
            .finish()
    }
}

impl VulkanGxBackend {
    /// Initializes a Vulkan 1.1+ Flipper GX hardware backend on a dedicated
    /// `"gc-gx-vk"` render thread.
    ///
    /// # Errors
    /// Returns a player-facing error when no compatible Vulkan 1.1+ GPU/ICD is
    /// available so `GpuMode::Automatic` can gracefully fall back to `SoftwareGx`.
    pub fn new(config: GxRenderConfig) -> Result<Self, String> {
        Self::new_with_cache_dir(config, None)
    }

    /// Initializes a Vulkan 1.1+ Flipper GX backend with a disk cache directory
    /// for persisting `<cache_dir>/vk-pipeline-cache.bin`.
    ///
    /// # Errors
    /// Returns a player-facing error when Vulkan initialization fails.
    pub fn new_with_cache_dir(
        config: GxRenderConfig,
        cache_dir: Option<PathBuf>,
    ) -> Result<Self, String> {
        let spawned = spawn_worker(config, cache_dir.clone())?;
        let scale = config.render_scale.clamp(1, 8);
        let init_w = u32::from(EFB_WIDTH) * scale;
        let init_h = 480 * scale;
        Ok(Self {
            config,
            cache_dir,
            frontend: GxFrontend::default(),
            tex_cache: TextureCache::new(),
            info: spawned.info,
            cmd_tx: spawned.cmd_tx,
            recycle_rx: Some(spawned.recycle_rx),
            efb_ram_rx: spawned.efb_ram_rx,
            efb_ram_epoch: 1,
            worker_handle: Some(spawned.handle),
            active_batch: Some(spawned.initial_batch),
            last_draw_state: LastDrawState::default(),
            xf_cache: XfUniformCache::default(),
            last_rgba: vec![0u8; (init_w as usize) * (init_h as usize) * 4],
            last_rgba_valid: true,
            last_width: init_w,
            last_height: init_h,
            odd_field: false,
            vi_odd_field: None,
            use_specialized: true,
            used_shared_present: false,
            snapshot_dirty: false,
            efb_gpu_color_dirty: false,
            efb_gpu_depth_dirty: false,
            efb_color_valid_tiles: [0; 2],
            efb_depth_valid_tiles: [0; 2],
            force_efb_copy_to_ram: false,
            has_presented_xfb: false,
            tex_invalidated_this_frame: false,
            zfreeze_ref: [0.0, 0.0, 1.0],
            zfreeze_pending: None,
            last_vi_target: (0, 0, 0, 0),
        })
    }

    /// Returns the active render configuration.
    #[must_use]
    pub const fn config(&self) -> GxRenderConfig {
        self.config
    }

    /// Returns the selected Vulkan adapter info.
    #[must_use]
    pub fn device_info(&self) -> &DeviceInfo {
        &self.info.device_info
    }

    /// Returns true if at least one EFB-to-XFB presentation copy has been submitted
    /// via GX since reset (false for CPU-only MEM1 XFB homebrew before GX presents).
    #[must_use]
    pub const fn has_presented_xfb(&self) -> bool {
        self.has_presented_xfb
    }

    /// Returns true if Android `VK_ANDROID_external_memory_android_hardware_buffer` +
    /// `SYNC_FD` zero-copy presentation is supported on this Vulkan device.
    #[must_use]
    pub const fn supports_android_ahb(&self) -> bool {
        self.info.supports_android_ahb
    }

    /// Immutable reference to the underlying Flipper [`GxState`].
    #[must_use]
    pub const fn gx_state(&self) -> &GxState {
        &self.frontend.state
    }

    /// Mutable reference to the underlying Flipper [`GxState`].
    #[must_use]
    pub const fn gx_state_mut(&mut self) -> &mut GxState {
        &mut self.frontend.state
    }

    /// Updates the active VI field parity (`true` = odd/top, `false` = even/bottom) so
    /// interlaced Blend/Weave deinterlacing uses VI's exact field parity rather than
    /// toggling on both `CopyXfb` and `Present`.
    pub fn set_odd_field(&mut self, odd: bool) {
        self.vi_odd_field = Some(odd);
        self.odd_field = odd;
    }

    #[inline]
    fn resolve_present_odd_field(&mut self) -> bool {
        if let Some(odd) = self.vi_odd_field {
            odd
        } else {
            self.odd_field = !self.odd_field;
            self.odd_field
        }
    }

    /// Selects whether to compile specialized per-state TEV pipelines (`true`) or
    /// always use the precompiled 16-stage ubershader (`false`).
    pub fn set_use_specialized_pipelines(&mut self, enable: bool) {
        self.use_specialized = enable;
    }

    /// Selects whether specialized TEV pipelines compile asynchronously on the
    /// background compiler thread using the precompiled ubershader as a 0 ms
    /// fallback (`true`, default) or compile synchronously on first draw (`false`).
    pub fn set_async_pipeline_compile(&mut self, enable: bool) {
        let _ = self.cmd_tx.send(GxCmd::SetAsyncCompile { enable });
    }

    /// Controls whether EFB-to-Texture copies always write back block-tiled pixels
    /// into MEM1 (`true`) or use adaptive VRAM caching (`false`, default: syncs to
    /// MEM1 for targets not yet bound as GPU-only textures, keeping recurring GPU
    /// render targets stall-free).
    pub fn set_efb_copy_to_ram(&mut self, enable: bool) {
        self.force_efb_copy_to_ram = enable;
    }

    /// Updates the active VI XFB scanout target `(addr, width, height, line_stride)`
    /// so partial / multi-band XFB copies are stitched at presentation time matching
    /// Dolphin's `TextureCacheBase::StitchXFBCopy`.
    pub fn set_vi_xfb_target(&mut self, addr: u32, width: u32, height: u32, stride: u32) {
        let target = (addr, width, height, stride);
        if self.last_vi_target != target {
            self.last_vi_target = target;
            let _ = self.cmd_tx.send(GxCmd::SetViXfbTarget { addr, width, height, stride });
            if addr != 0 {
                self.snapshot_dirty = true;
            }
        }
    }

    /// Drains completed asynchronous EFB-to-RAM readbacks from finished GPU frame slots
    /// and writes their Flipper block-tiled pixels/depth into `mem1` without blocking.
    fn drain_completed_efb_ram(&mut self, mem1: &mut [u8]) {
        if mem1.is_empty() {
            return;
        }
        while let Ok(done) = self.efb_ram_rx.try_recv() {
            let c = done.cmd;
            if c.epoch != self.efb_ram_epoch || self.tex_cache.is_gpu_sampled_efb(c.target_addr) {
                continue;
            }
            apply_efb_rect_to_pe(
                &mut self.frontend.state.pe,
                c.src_left,
                c.src_top,
                c.src_width,
                c.src_height,
                c.is_depth,
                c.pixel_format,
                &done.bytes,
            );
            encode_efb_to_texture_with_fmt(
                &self.frontend.state.pe,
                c.pixel_format,
                mem1,
                c.dest_addr,
                c.dest_stride,
                c.src_left,
                c.src_top,
                c.src_width,
                c.src_height,
                c.format,
                c.half_scale,
                c.intensity_yuv,
                c.is_depth,
            );
            self.tex_cache.update_efb_sentinel(c.target_addr, mem1);
        }
    }

    /// Submits raw GX FIFO bytes with full MEM1 access for display lists, indexed
    /// vertices, textures, and EFB copies.
    pub fn submit_fifo_with_mem(&mut self, bytes: &[u8], mem1: &mut [u8]) {
        self.drain_completed_efb_ram(mem1);
        let (Some(batch), Some(recycle_rx)) =
            (self.active_batch.as_mut(), self.recycle_rx.as_ref())
        else {
            return;
        };
        let mut collector = VkBatchCollector {
            tex_cache: &mut self.tex_cache,
            batch,
            last_draw_state: &mut self.last_draw_state,
            xf_cache: &mut self.xf_cache,
            cmd_tx: &self.cmd_tx,
            recycle_rx,
            odd_field: &mut self.odd_field,
            vi_odd_field: self.vi_odd_field,
            render_scale: self.config.render_scale.clamp(1, 8),
            use_specialized: self.use_specialized,
            supports_depth_clamp_clip: self.info.supports_depth_clamp_clip,
            used_shared_present: self.used_shared_present,
            snapshot_dirty: &mut self.snapshot_dirty,
            efb_gpu_color_dirty: &mut self.efb_gpu_color_dirty,
            efb_gpu_depth_dirty: &mut self.efb_gpu_depth_dirty,
            force_efb_copy_to_ram: self.force_efb_copy_to_ram,
            has_presented_xfb: &mut self.has_presented_xfb,
            efb_ram_epoch: self.efb_ram_epoch,
            tex_invalidated_this_frame: &mut self.tex_invalidated_this_frame,
            zfreeze_ref: &mut self.zfreeze_ref,
            zfreeze_pending: &mut self.zfreeze_pending,
        };
        self.frontend.submit_fifo_to(bytes, mem1, &mut collector);
    }

    /// Drains the MEM1 GP FIFO ring buffer (`CPReadPointer` -> `CPWritePointer` /
    /// `CPBreakpoint`) into the Vulkan renderer.
    pub fn process_gp_fifo(&mut self, mem1: &mut [u8]) {
        self.drain_completed_efb_ram(mem1);
        let (Some(batch), Some(recycle_rx)) =
            (self.active_batch.as_mut(), self.recycle_rx.as_ref())
        else {
            return;
        };
        let mut collector = VkBatchCollector {
            tex_cache: &mut self.tex_cache,
            batch,
            last_draw_state: &mut self.last_draw_state,
            xf_cache: &mut self.xf_cache,
            cmd_tx: &self.cmd_tx,
            recycle_rx,
            odd_field: &mut self.odd_field,
            vi_odd_field: self.vi_odd_field,
            render_scale: self.config.render_scale.clamp(1, 8),
            use_specialized: self.use_specialized,
            supports_depth_clamp_clip: self.info.supports_depth_clamp_clip,
            used_shared_present: self.used_shared_present,
            snapshot_dirty: &mut self.snapshot_dirty,
            efb_gpu_color_dirty: &mut self.efb_gpu_color_dirty,
            efb_gpu_depth_dirty: &mut self.efb_gpu_depth_dirty,
            force_efb_copy_to_ram: self.force_efb_copy_to_ram,
            has_presented_xfb: &mut self.has_presented_xfb,
            efb_ram_epoch: self.efb_ram_epoch,
            tex_invalidated_this_frame: &mut self.tex_invalidated_this_frame,
            zfreeze_ref: &mut self.zfreeze_ref,
            zfreeze_pending: &mut self.zfreeze_pending,
        };
        self.frontend.process_gp_fifo_to(mem1, &mut collector);
    }

    /// Reads a 16-bit CP MMIO register (`0x0C00_0000`).
    #[must_use]
    pub fn read_cp_mmio16(&self, offset: u16) -> u16 {
        self.frontend.state.cp.read_mmio16(offset)
    }

    /// Writes a 16-bit CP MMIO register (`0x0C00_0000`).
    pub fn write_cp_mmio16(&mut self, offset: u16, value: u16) {
        self.frontend.state.cp.write_mmio16(offset, value);
    }

    /// Reads a 16-bit PE MMIO register (`0x0C00_1000`, side-effect-free).
    #[must_use]
    pub fn read_pe_mmio16(&self, offset: u16) -> u16 {
        self.frontend.state.pe.read_mmio16(offset)
    }

    /// Reads a 16-bit PE MMIO register (`0x0C00_1000`), clearing `bbox_active`
    /// on `PE_BBOX_*` reads to match Flipper hardware.
    #[must_use]
    pub fn read_pe_mmio16_mut(&mut self, offset: u16) -> u16 {
        self.frontend.state.pe.read_mmio16_mut(offset)
    }

    /// Writes a 16-bit PE MMIO register (`0x0C00_1000`).
    pub fn write_pe_mmio16(&mut self, offset: u16, value: u16) {
        self.frontend.state.pe.write_mmio16(offset, value);
    }

    /// Synchronizes only the 64x64 EFB color or depth tile containing `addr` into
    /// `frontend.state.pe` on demand (matching Dolphin's `FramebufferManager` EFB peek
    /// tile cache: 16 KiB / 4,096 px per tile instead of 1.35 MiB / 337,920 px full-EFB).
    fn sync_efb_tile_to_cpu(&mut self, addr: u32, is_depth: bool) {
        const TILE: u16 = 64;
        const TILES_X: usize = (EFB_WIDTH as usize).div_ceil(TILE as usize);
        let x = ((addr >> 2) & 0x3FF) as u16;
        let y = ((addr >> 12) & 0x3FF) as u16;
        if x >= EFB_WIDTH || y >= EFB_HEIGHT {
            return;
        }
        if is_depth {
            if self.efb_gpu_depth_dirty {
                self.efb_depth_valid_tiles = [0; 2];
                self.efb_gpu_depth_dirty = false;
            }
        } else if self.efb_gpu_color_dirty {
            self.efb_color_valid_tiles = [0; 2];
            self.efb_gpu_color_dirty = false;
        }
        let tx = usize::from(x / TILE);
        let ty = usize::from(y / TILE);
        let bit = ty * TILES_X + tx;
        let word = bit >> 6;
        let mask = 1u64 << (bit & 63);
        let valid_tiles = if is_depth {
            &mut self.efb_depth_valid_tiles
        } else {
            &mut self.efb_color_valid_tiles
        };
        if (valid_tiles[word] & mask) != 0 {
            return;
        }
        let src_left = (tx as u16) * TILE;
        let src_top = (ty as u16) * TILE;
        let src_width = TILE.min(EFB_WIDTH - src_left);
        let src_height = TILE.min(EFB_HEIGHT - src_top);
        let Some(batch) = self.take_active_batch() else {
            return;
        };
        let (tx_ch, rx_ch) = mpsc::sync_channel(1);
        if self
            .cmd_tx
            .send(GxCmd::SyncEfbRectToCpu {
                batch,
                src_left,
                src_top,
                src_width,
                src_height,
                is_depth,
                post_clear: None,
                reply: tx_ch,
            })
            .is_ok()
            && let Ok(Ok(bytes)) = rx_ch.recv()
        {
            let fmt = self.frontend.state.bp.pixel_format();
            apply_efb_rect_to_pe(
                &mut self.frontend.state.pe,
                src_left,
                src_top,
                src_width,
                src_height,
                is_depth,
                fmt,
                &bytes,
            );
            let valid_tiles = if is_depth {
                &mut self.efb_depth_valid_tiles
            } else {
                &mut self.efb_color_valid_tiles
            };
            valid_tiles[word] |= mask;
        }
    }

    /// Performs a 32-bit EFB CPU peek (`0x0800_0000` / `0xC800_0000` color or
    /// `0x0840_0000` / `0xC840_0000` Z24 depth), syncing only the 64x64 tile
    /// containing `(x, y)` from Vulkan VRAM on demand when dirty.
    #[must_use]
    pub fn read_efb32(&mut self, addr: u32) -> u32 {
        let is_depth = (addr & 0x0040_0000) != 0;
        self.sync_efb_tile_to_cpu(addr, is_depth);
        let state = &self.frontend.state;
        state.pe.read_efb32(addr, &state.bp)
    }

    /// Performs a 32-bit EFB CPU poke (`0x0800_0000` / `0xC800_0000`), syncing any
    /// dirty GPU tile first so subsequent peeks see both prior GPU draws and the poke.
    pub fn write_efb32(&mut self, addr: u32, value: u32) {
        let is_depth = (addr & 0x0040_0000) != 0;
        self.sync_efb_tile_to_cpu(addr, is_depth);
        let state = &mut self.frontend.state;
        state.pe.write_efb32(addr, value, &state.bp);
    }

    /// Reads active PI interrupt flags (`CP`, `PE_TOKEN`, `PE_FINISH`).
    #[must_use]
    pub const fn irq_mask(&self) -> u32 {
        self.frontend.state.irq_mask()
    }

    /// Synchronizes `CP`, `PE_TOKEN`, and `PE_FINISH` IRQs onto `irq_line`.
    pub fn sync_irqs(&self, irq_line: &mut dyn IrqLine) {
        let mask = self.irq_mask();
        irq_line.set_irq(PiIrq::CP, (mask & PiIrq::CP) != 0);
        irq_line.set_irq(PiIrq::PE_TOKEN, (mask & PiIrq::PE_TOKEN) != 0);
        irq_line.set_irq(PiIrq::PE_FINISH, (mask & PiIrq::PE_FINISH) != 0);
    }

    /// Renders the latest EFB rectangle into an exported Unix opaque-FD ring slot
    /// for zero-copy `forge_app::Screen::share` presentation.
    #[cfg(unix)]
    pub fn present_shared(
        &mut self,
        width: u16,
        height: u16,
        released_ids: Vec<u32>,
    ) -> Result<Option<SharedPresent>, String> {
        let batch = self
            .take_active_batch()
            .ok_or_else(|| "gc-gx-vk worker batch slab unavailable".to_string())?;
        let (tx, rx) = mpsc::sync_channel(1);
        let odd_field = self.resolve_present_odd_field();
        self.cmd_tx
            .send(GxCmd::PresentShared {
                batch,
                src_left: 0,
                src_top: 0,
                src_width: width.clamp(1, EFB_WIDTH),
                src_height: height.clamp(1, EFB_HEIGHT),
                odd_field,
                released_ids,
                reply: tx,
            })
            .map_err(|_| "gc-gx-vk worker channel closed".to_string())?;
        let res = rx.recv().map_err(|_| "gc-gx-vk worker terminated".to_string())??;
        if res.is_some() {
            self.used_shared_present = true;
        }
        Ok(res)
    }

    #[cfg(all(test, unix))]
    fn readback_shared_slot(&self, id: u32, width: u32, height: u32) -> Result<Vec<u8>, String> {
        let (tx, rx) = mpsc::sync_channel(1);
        self.cmd_tx
            .send(GxCmd::ReadbackSharedSlot { id, width, height, reply: tx })
            .map_err(|_| "gc-gx-vk worker channel closed".to_string())?;
        let (_, _, rgba) = rx.recv().map_err(|_| "gc-gx-vk worker terminated".to_string())??;
        Ok(rgba)
    }

    /// Reclaims unpresented `Screen::share` slots dropped before OpenGL presented them
    /// (for example on savestate load or reset), preventing a Vulkan semaphore deadlock
    /// on unsignaled `released_sem`.
    #[cfg(unix)]
    pub fn discard_shared_slots(&mut self, ids: Vec<u32>) {
        if ids.is_empty() {
            return;
        }
        let (tx, rx) = mpsc::sync_channel(1);
        if self.cmd_tx.send(GxCmd::DiscardShared { ids, reply: tx }).is_ok() {
            let _ = rx.recv();
        }
    }

    /// Clears transient GPU batch, draw-reuse, XF cache, Z-freeze, and VRAM texture state
    /// after restoring a savestate while preserving the just-loaded [`Self::frontend`] state.
    pub fn on_state_loaded(&mut self) {
        self.tex_cache.invalidate_all();
        if let Some(batch) = self.active_batch.as_mut() {
            batch.clear();
        }
        self.last_draw_state.valid = false;
        self.xf_cache.reset_all();
        self.odd_field = false;
        self.vi_odd_field = None;
        self.used_shared_present = false;
        self.snapshot_dirty = false;
        self.efb_gpu_color_dirty = false;
        self.efb_gpu_depth_dirty = false;
        self.efb_color_valid_tiles = [0; 2];
        self.efb_depth_valid_tiles = [0; 2];
        self.has_presented_xfb = false;
        self.efb_ram_epoch = self.efb_ram_epoch.wrapping_add(1).max(1);
        self.tex_invalidated_this_frame = false;
        self.zfreeze_ref = [0.0, 0.0, 1.0];
        self.zfreeze_pending = None;
        self.last_vi_target = (0, 0, 0, 0);
        let (tx, rx) = mpsc::sync_channel(1);
        if self.cmd_tx.send(GxCmd::Reset { reply: tx }).is_ok() {
            let _ = rx.recv();
        }
        while self.efb_ram_rx.try_recv().is_ok() {}
    }

    /// Renders the latest EFB rectangle into an exported Linux DMA-BUF ring slot.
    #[cfg(unix)]
    pub fn present_dmabuf(
        &mut self,
        width: u16,
        height: u16,
        released_ids: Vec<u32>,
    ) -> Result<Option<DmabufFrame>, String> {
        let batch = self
            .take_active_batch()
            .ok_or_else(|| "gc-gx-vk worker batch slab unavailable".to_string())?;
        let (tx, rx) = mpsc::sync_channel(1);
        let odd_field = self.resolve_present_odd_field();
        self.cmd_tx
            .send(GxCmd::PresentDmabuf {
                batch,
                src_left: 0,
                src_top: 0,
                src_width: width.clamp(1, EFB_WIDTH),
                src_height: height.clamp(1, EFB_HEIGHT),
                odd_field,
                released_ids,
                reply: tx,
            })
            .map_err(|_| "gc-gx-vk worker channel closed".to_string())?;
        let res = rx.recv().map_err(|_| "gc-gx-vk worker terminated".to_string())??;
        if res.is_some() {
            self.used_shared_present = true;
        }
        Ok(res)
    }

    /// Renders the latest EFB rectangle into an exported macOS MoltenVK `IOSurface` ring slot
    /// for zero-copy Metal presentation (`video_metal.rs`) or hardware video encoding.
    #[cfg(target_os = "macos")]
    pub fn present_iosurface(
        &mut self,
        width: u16,
        height: u16,
        released_ids: Vec<u32>,
    ) -> Result<Option<IosurfaceFrame>, String> {
        let batch = self
            .take_active_batch()
            .ok_or_else(|| "gc-gx-vk worker batch slab unavailable".to_string())?;
        let (tx, rx) = mpsc::sync_channel(1);
        let odd_field = self.resolve_present_odd_field();
        self.cmd_tx
            .send(GxCmd::PresentIosurface {
                batch,
                src_left: 0,
                src_top: 0,
                src_width: width.clamp(1, EFB_WIDTH),
                src_height: height.clamp(1, EFB_HEIGHT),
                odd_field,
                released_ids,
                reply: tx,
            })
            .map_err(|_| "gc-gx-vk worker channel closed".to_string())?;
        let res = rx.recv().map_err(|_| "gc-gx-vk worker terminated".to_string())??;
        if res.is_some() {
            self.used_shared_present = true;
        }
        Ok(res)
    }

    /// Renders the latest EFB rectangle into an exported Android `AHardwareBuffer` ring slot
    /// with explicit `SYNC_FD` ready/release fencing for zero-copy OpenGL ES presentation.
    #[cfg(target_os = "android")]
    pub fn present_android_ahb(
        &mut self,
        width: u16,
        height: u16,
        released: Vec<(u32, Option<std::os::fd::OwnedFd>)>,
    ) -> Result<Option<AhbFrame>, String> {
        let batch = self
            .take_active_batch()
            .ok_or_else(|| "gc-gx-vk worker batch slab unavailable".to_string())?;
        let (tx, rx) = mpsc::sync_channel(1);
        let odd_field = self.resolve_present_odd_field();
        self.cmd_tx
            .send(GxCmd::PresentAndroidAhb {
                batch,
                src_left: 0,
                src_top: 0,
                src_width: width.clamp(1, EFB_WIDTH),
                src_height: height.clamp(1, EFB_HEIGHT),
                odd_field,
                released,
                reply: tx,
            })
            .map_err(|_| "gc-gx-vk worker channel closed".to_string())?;
        let res = rx.recv().map_err(|_| "gc-gx-vk worker terminated".to_string())??;
        if res.is_some() {
            self.used_shared_present = true;
        }
        Ok(res)
    }

    fn take_active_batch(&mut self) -> Option<GxFrameBatch> {
        self.last_draw_state.valid = false;
        self.xf_cache.invalidate_batch();
        let replacement = self.recycle_rx.as_ref()?.recv().ok()?;
        let active = self.active_batch.as_mut()?;
        resolve_pending_zfreeze(&mut self.zfreeze_pending, active, &mut self.zfreeze_ref);
        active.pad_tail_for_idvs();
        Some(std::mem::replace(active, replacement))
    }
}

impl Drop for VulkanGxBackend {
    fn drop(&mut self) {
        let mut returned_batches = Vec::with_capacity(4);
        if let Some(active) = self.active_batch.take() {
            returned_batches.push(active);
        }
        let recycle_rx = self.recycle_rx.take();
        let _ = self.cmd_tx.send(GxCmd::Shutdown {
            cache_dir: self.cache_dir.clone(),
            returned_batches,
            recycle_rx,
        });
        if let Some(handle) = self.worker_handle.take() {
            let _ = handle.join();
        }
    }
}

impl GxBackend for VulkanGxBackend {
    fn set_config(&mut self, config: GxRenderConfig) {
        self.config = config;
        let (tx, rx) = mpsc::sync_channel(1);
        if self.cmd_tx.send(GxCmd::SetConfig { config, reply: tx }).is_ok() {
            let _ = rx.recv();
        }
    }

    fn submit_fifo(&mut self, bytes: &[u8]) {
        self.submit_fifo_with_mem(bytes, &mut []);
    }

    fn copy_efb_to_xfb(&mut self, _xfb_addr: u32, width: u16, height: u16) {
        if width == 0 || height == 0 {
            return;
        }
        let Some(batch) = self.take_active_batch() else {
            return;
        };
        let out_buf = std::mem::take(&mut self.last_rgba);
        let (tx, rx) = mpsc::sync_channel(1);
        let odd_field = self.resolve_present_odd_field();
        if self
            .cmd_tx
            .send(GxCmd::CopyAndReadback {
                batch,
                src_left: 0,
                src_top: 0,
                src_width: width.clamp(1, EFB_WIDTH),
                src_height: height.clamp(1, EFB_HEIGHT),
                odd_field,
                post_clear: None,
                out_buf,
                reply: tx,
            })
            .is_ok()
            && let Ok(Ok((w, h, rgba))) = rx.recv()
        {
            self.last_width = w;
            self.last_height = h;
            self.last_rgba = rgba;
            self.last_rgba_valid = true;
            self.snapshot_dirty = false;
        }
    }

    fn readout_rgba(&mut self, out_rgba: &mut Vec<u8>) -> (u32, u32) {
        if self.snapshot_dirty || !self.last_rgba_valid {
            let out_buf = std::mem::take(out_rgba);
            let (tx, rx) = mpsc::sync_channel(1);
            if self.cmd_tx.send(GxCmd::ReadbackSnapshot { out_buf, reply: tx }).is_ok()
                && let Ok(Ok((w, h, rgba))) = rx.recv()
            {
                self.last_width = w;
                self.last_height = h;
                *out_rgba = rgba;
                self.snapshot_dirty = false;
                self.last_rgba_valid = false;
                return (self.last_width, self.last_height);
            }
            self.snapshot_dirty = false;
        }
        let len = (self.last_width as usize) * (self.last_height as usize) * 4;
        out_rgba.resize(len, 0);
        let n = len.min(self.last_rgba.len());
        out_rgba[..n].copy_from_slice(&self.last_rgba[..n]);
        (self.last_width, self.last_height)
    }

    fn reset(&mut self) {
        self.frontend.reset();
        self.tex_cache.invalidate_all();
        if let Some(batch) = self.active_batch.as_mut() {
            batch.clear();
        }
        self.last_draw_state.valid = false;
        self.xf_cache.reset_all();
        self.odd_field = false;
        self.vi_odd_field = None;
        self.used_shared_present = false;
        self.snapshot_dirty = false;
        self.efb_gpu_color_dirty = false;
        self.efb_gpu_depth_dirty = false;
        self.efb_color_valid_tiles = [0; 2];
        self.efb_depth_valid_tiles = [0; 2];
        self.has_presented_xfb = false;
        self.efb_ram_epoch = self.efb_ram_epoch.wrapping_add(1).max(1);
        self.tex_invalidated_this_frame = false;
        self.zfreeze_ref = [0.0, 0.0, 1.0];
        self.zfreeze_pending = None;
        self.last_vi_target = (0, 0, 0, 0);
        let (tx, rx) = mpsc::sync_channel(1);
        if self.cmd_tx.send(GxCmd::Reset { reply: tx }).is_ok() {
            let _ = rx.recv();
        }
        while self.efb_ram_rx.try_recv().is_ok() {}
        let scale = self.config.render_scale.clamp(1, 8);
        self.last_width = u32::from(EFB_WIDTH) * scale;
        self.last_height = 480 * scale;
        self.last_rgba.resize((self.last_width as usize) * (self.last_height as usize) * 4, 0);
        self.last_rgba.fill(0);
        self.last_rgba_valid = true;
    }
}

/// Bridges `gc-gx`'s [`GxEventSink`] into recycled Vulkan [`GxFrameBatch`] commands.
struct VkBatchCollector<'a> {
    tex_cache: &'a mut TextureCache,
    batch: &'a mut GxFrameBatch,
    last_draw_state: &'a mut LastDrawState,
    xf_cache: &'a mut XfUniformCache,
    cmd_tx: &'a mpsc::SyncSender<GxCmd>,
    recycle_rx: &'a mpsc::Receiver<GxFrameBatch>,
    odd_field: &'a mut bool,
    vi_odd_field: Option<bool>,
    render_scale: u32,
    use_specialized: bool,
    supports_depth_clamp_clip: bool,
    used_shared_present: bool,
    snapshot_dirty: &'a mut bool,
    efb_gpu_color_dirty: &'a mut bool,
    efb_gpu_depth_dirty: &'a mut bool,
    force_efb_copy_to_ram: bool,
    has_presented_xfb: &'a mut bool,
    efb_ram_epoch: u64,
    tex_invalidated_this_frame: &'a mut bool,
    zfreeze_ref: &'a mut [f32; 3],
    zfreeze_pending: &'a mut Option<PendingZFreezeTri>,
}

impl VkBatchCollector<'_> {
    fn flush_batch_async(&mut self) {
        if self.batch.is_empty() {
            return;
        }
        resolve_pending_zfreeze(self.zfreeze_pending, self.batch, self.zfreeze_ref);
        self.batch.pad_tail_for_idvs();
        self.last_draw_state.valid = false;
        self.xf_cache.invalidate_batch();
        let Ok(replacement) = self.recycle_rx.recv() else {
            self.batch.clear();
            return;
        };
        let flushed = std::mem::replace(self.batch, replacement);
        let _ = self.cmd_tx.send(GxCmd::SubmitBatch { batch: flushed });
    }

    fn bind_tex_unit(
        &mut self,
        bp: &BpState,
        mem1: &[u8],
        unit: usize,
        bound_textures: &mut [BoundTexSlot; 8],
    ) {
        if bound_textures[unit].is_some() {
            return;
        }
        let Some((key, new_rgba)) = self.tex_cache.resolve_unit_for_draw(bp, mem1, unit) else {
            return;
        };
        self.tex_cache.drain_evictions(&mut self.batch.evict_textures);
        let mode0 = bp.tex_units[unit].mode0;
        let wrap_s = (mode0 & 3) as u8;
        let wrap_t = ((mode0 >> 2) & 3) as u8;
        let mag_linear = ((mode0 >> 4) & 1) != 0;
        let min_linear = ((mode0 >> 7) & 1) != 0;
        let s_idx = pack_sampler_idx(wrap_s, wrap_t, mag_linear, min_linear);
        bound_textures[unit] = Some((key, s_idx));
        if let Some(rgba) = new_rgba {
            self.batch.texture_uploads.push(TextureUpload { key, rgba });
        }
    }
    fn finish_draw(
        &mut self,
        primitive: Primitive,
        first_index: u32,
        index_count: u32,
        xf: &XfState,
        bp: &BpState,
        mem1: &[u8],
    ) {
        if index_count == 0 {
            return;
        }
        let zfreeze = bp.zfreeze();
        if !zfreeze && index_count >= 3 {
            let (x_off, y_off) = bp.scissor_offset();
            *self.zfreeze_pending = Some(PendingZFreezeTri {
                tri_start: first_index + index_count - 3,
                x_orig: xf.viewport.x_orig - x_off as f32,
                y_orig: xf.viewport.y_orig - y_off as f32,
                wd: xf.viewport.wd,
                ht: xf.viewport.ht,
                far_z: xf.viewport.far_z,
                z_range: xf.viewport.z_range,
            });
        } else if zfreeze {
            resolve_pending_zfreeze(self.zfreeze_pending, self.batch, self.zfreeze_ref);
        }

        // Fast ~3 ns draw-coalescing path via O(1) generation counters: when BP/viewport/epoch
        // match the immediately preceding draw, extend its index range directly even if XF
        // matrices, lights, or material colors changed (each vertex carries its own `xf_hdr_off`).
        let prim_is_pt_line =
            matches!(primitive, Primitive::Lines | Primitive::LineStrip | Primitive::Points);
        let tex_epoch = self.tex_cache.epoch();
        if let Some(&GxBatchOp::Draw(prev_idx)) = self.batch.ops.last()
            && self.last_draw_state.matches(
                xf.viewport_gen,
                bp.generation,
                prim_is_pt_line,
                tex_epoch,
                self.render_scale,
            )
        {
            let prev = &mut self.batch.draws[prev_idx];
            if prev.first_index.saturating_add(prev.index_count) == first_index {
                prev.index_count = prev.index_count.saturating_add(index_count);
                return;
            }
        }

        // Resolve textures bound by both active TEV stages (`TREF`) and indirect stages (`IREF`).
        let mut bound_textures: [BoundTexSlot; 8] = [None; 8];
        let num_tev = bp.num_tev_stages();
        for stage in 0..num_tev {
            let tref = bp.regs[reg::TREF as usize + (stage >> 1)];
            let odd = (stage & 1) * 12;
            if ((tref >> (odd + 6)) & 1) != 0 {
                let unit = ((tref >> odd) & 7) as usize;
                self.bind_tex_unit(bp, mem1, unit, &mut bound_textures);
            }
        }
        let num_ind = bp.num_ind_stages();
        if num_ind > 0 {
            let iref = bp.regs[reg::IREF as usize];
            for ind_s in 0..num_ind {
                let unit = ((iref >> (ind_s * 6)) & 7) as usize;
                self.bind_tex_unit(bp, mem1, unit, &mut bound_textures);
            }
        }

        let mut tex_dims = [(0u16, 0u16); 8];
        for (i, slot) in bound_textures.iter().enumerate() {
            if slot.is_some() {
                let tu = &bp.tex_units[i];
                tex_dims[i] = (tu.width() as u16, tu.height() as u16);
            }
        }

        // Texture-only fast path: when only BP texture-unit registers (`0x80..=0xBF`) or
        // TMEM/TLUT commands changed and active texture dimensions match, `PipelineKey`,
        // viewport/scissor/depth_range, and `TevUniforms` are guaranteed unchanged.
        if self.last_draw_state.matches_non_tex(
            xf.viewport_gen,
            bp.non_tex_gen,
            prim_is_pt_line,
            self.render_scale,
            zfreeze,
        ) && tex_dims == self.last_draw_state.tex_dims
        {
            let pipe_idx = self.last_draw_state.pipe_idx;
            let ubo_idx = self.last_draw_state.ubo_idx;
            let viewport = self.last_draw_state.viewport;
            let depth_range = self.last_draw_state.depth_range;
            let scissor = self.last_draw_state.scissor;
            self.last_draw_state.bp_gen = bp.generation;
            self.last_draw_state.tex_epoch = tex_epoch;

            if let Some(&GxBatchOp::Draw(prev_idx)) = self.batch.ops.last() {
                let prev = &mut self.batch.draws[prev_idx];
                if prev.first_index.saturating_add(prev.index_count) == first_index
                    && prev.pipe_idx == pipe_idx
                    && prev.ubo_idx == ubo_idx
                    && prev.bound_textures == bound_textures
                {
                    prev.index_count = prev.index_count.saturating_add(index_count);
                    return;
                }
            }

            let draw_idx = self.batch.draws.len();
            self.batch.draws.push(GpuDrawCall {
                pipe_idx,
                ubo_idx,
                first_index,
                index_count,
                viewport,
                depth_range,
                scissor,
                bound_textures,
            });
            self.batch.ops.push(GxBatchOp::Draw(draw_idx));
            return;
        }

        let flip_cull = (xf.viewport.wd < 0.0) ^ (xf.viewport.ht > 0.0);
        let key = PipelineKey::from_bp_with_prim_and_flip(
            bp,
            primitive,
            !self.use_specialized,
            flip_cull,
        );
        let uniforms =
            build_tev_uniforms(xf, bp, &bound_textures, self.render_scale, *self.zfreeze_ref);

        let (x_off, y_off) = bp.scissor_offset();
        let vp_w = xf.viewport.wd.abs() * 2.0;
        let vp_h = xf.viewport.ht.abs() * 2.0;
        let vp_x = xf.viewport.x_orig - x_off as f32 - xf.viewport.wd.abs();
        let vp_y = xf.viewport.y_orig - y_off as f32 - xf.viewport.ht.abs();
        let (near_z, far_z) =
            if self.supports_depth_clamp_clip && needs_vertex_depth_range(&xf.viewport) {
                (0.0, 1.0)
            } else {
                (
                    ((xf.viewport.far_z - xf.viewport.z_range) / 16_777_215.0).clamp(0.0, 1.0),
                    (xf.viewport.far_z / 16_777_215.0).clamp(0.0, 1.0),
                )
            };
        let (sc_l, sc_t, sc_r, sc_b) = bp.scissor_rect();
        let viewport = [vp_x, vp_y, vp_w, vp_h];
        let depth_range = [near_z, far_z];
        let scissor = [sc_l, sc_t, (sc_r - sc_l).max(1), (sc_b - sc_t).max(1)];

        // Secondary coalescing check when an unrelated BP register changed without altering
        // effective PipelineKey/TevUniforms/textures (checked against `prev.ubo_idx` directly
        // so reused earlier UBO slots also coalesce cleanly!).
        if let Some(&GxBatchOp::Draw(prev_idx)) = self.batch.ops.last() {
            let prev = &mut self.batch.draws[prev_idx];
            if prev.first_index.saturating_add(prev.index_count) == first_index
                && self.batch.pipeline_keys[usize::from(prev.pipe_idx)] == key
                && prev.bound_textures == bound_textures
                && prev.viewport == viewport
                && prev.depth_range == depth_range
                && prev.scissor == scissor
                && self.batch.ubo_buf.matches_slot(prev.ubo_idx, &uniforms)
            {
                let pipe_idx = prev.pipe_idx;
                let ubo_idx = prev.ubo_idx;
                prev.index_count = prev.index_count.saturating_add(index_count);
                self.last_draw_state.capture_full(
                    xf.viewport_gen,
                    bp.generation,
                    bp.non_tex_gen,
                    prim_is_pt_line,
                    tex_epoch,
                    self.render_scale,
                    zfreeze,
                    tex_dims,
                    pipe_idx,
                    ubo_idx,
                    viewport,
                    depth_range,
                    scissor,
                );
                return;
            }
        }

        let pipe_idx = self.batch.intern_pipeline_key(key);
        let ubo_idx = self.batch.ubo_buf.push_or_reuse(&uniforms);
        self.last_draw_state.capture_full(
            xf.viewport_gen,
            bp.generation,
            bp.non_tex_gen,
            prim_is_pt_line,
            tex_epoch,
            self.render_scale,
            zfreeze,
            tex_dims,
            pipe_idx,
            ubo_idx,
            viewport,
            depth_range,
            scissor,
        );
        let draw_idx = self.batch.draws.len();
        self.batch.draws.push(GpuDrawCall {
            pipe_idx,
            ubo_idx,
            first_index,
            index_count,
            viewport,
            depth_range,
            scissor,
            bound_textures,
        });
        self.batch.ops.push(GxBatchOp::Draw(draw_idx));
    }
}

impl GxEventSink for VkBatchCollector<'_> {
    #[inline]
    fn needs_cpu_xf_transform(&self) -> bool {
        false
    }

    fn on_draw_raw(
        &mut self,
        primitive: Primitive,
        vat: u8,
        num_verts: usize,
        vtx_bytes: &[u8],
        cp: &CpState,
        xf: &XfState,
        bp: &BpState,
        pe: &mut PeState,
        mem1: &[u8],
    ) {
        if num_verts == 0 {
            return;
        }
        let est_verts = match primitive {
            Primitive::Points | Primitive::Lines | Primitive::LineStrip => {
                num_verts.saturating_mul(4)
            }
            _ => num_verts,
        };
        let est_indices = num_verts.saturating_mul(6);
        let est_ext_words = num_verts.saturating_mul(cp.vat_ext_words(vat));
        if self.batch.draws.len() >= MAX_SLOT_DRAWS
            || self.batch.ubo_buf.len() >= MAX_SLOT_DRAWS
            || self.batch.xf_pool.len().saturating_add(256).saturating_add(est_ext_words)
                >= MAX_SLOT_XF_POOL_WORDS
            || self.batch.vertices.len().saturating_add(est_verts) >= MAX_SLOT_VERTICES
            || self.batch.indices.len().saturating_add(est_indices) >= MAX_SLOT_INDICES
        {
            self.flush_batch_async();
        }

        let (needed_pos, needed_norm) = needed_matrix_rows(cp, xf, cp.vat_mtx_mask(vat));
        let xf_hdr_off = self.xf_cache.sync_and_push(
            xf,
            bp,
            self.supports_depth_clamp_clip,
            needed_pos,
            needed_norm,
            &mut self.batch.xf_pool,
        );
        let first_index = self.batch.indices.len() as u32;
        emit_raw_topology_indexed(
            primitive,
            vat,
            num_verts,
            vtx_bytes,
            xf_hdr_off,
            cp,
            mem1,
            &mut self.batch.vertices,
            &mut self.batch.xf_pool,
            &mut self.batch.indices,
        );
        let index_count = (self.batch.indices.len() as u32) - first_index;
        if index_count > 0 {
            *self.efb_gpu_color_dirty = true;
            *self.efb_gpu_depth_dirty = true;
            if pe.bbox_active {
                update_vulkan_bbox(
                    primitive,
                    self.batch.vertices.as_slice(),
                    &self.batch.indices.as_slice()
                        [first_index as usize..(first_index + index_count) as usize],
                    xf,
                    bp,
                    pe,
                );
            }
        }
        self.finish_draw(primitive, first_index, index_count, xf, bp, mem1);
    }

    fn on_draw(
        &mut self,
        packet: DrawPacket<'_>,
        _cp: &CpState,
        xf: &XfState,
        bp: &BpState,
        pe: &mut PeState,
        mem1: &[u8],
    ) {
        let n = packet.vertices.len();
        if n == 0 {
            return;
        }
        let est_verts = match packet.primitive {
            Primitive::Points | Primitive::Lines | Primitive::LineStrip => n.saturating_mul(4),
            _ => n,
        };
        let est_indices = n.saturating_mul(6);
        let est_ext_words = n.saturating_mul(5);
        if self.batch.draws.len() >= MAX_SLOT_DRAWS
            || self.batch.ubo_buf.len() >= MAX_SLOT_DRAWS
            || self.batch.xf_pool.len().saturating_add(256).saturating_add(est_ext_words)
                >= MAX_SLOT_XF_POOL_WORDS
            || self.batch.vertices.len().saturating_add(est_verts) >= MAX_SLOT_VERTICES
            || self.batch.indices.len().saturating_add(est_indices) >= MAX_SLOT_INDICES
        {
            self.flush_batch_async();
        }

        let xf_hdr_off = self.xf_cache.sync_and_push(
            xf,
            bp,
            self.supports_depth_clamp_clip,
            64,
            32,
            &mut self.batch.xf_pool,
        );
        let first_index = self.batch.indices.len() as u32;
        emit_input_topology_indexed(
            packet.primitive,
            packet.vertices,
            xf_hdr_off,
            &mut self.batch.vertices,
            &mut self.batch.xf_pool,
            &mut self.batch.indices,
        );
        let index_count = (self.batch.indices.len() as u32) - first_index;
        if index_count > 0 {
            *self.efb_gpu_color_dirty = true;
            *self.efb_gpu_depth_dirty = true;
            if pe.bbox_active {
                update_vulkan_bbox(
                    packet.primitive,
                    self.batch.vertices.as_slice(),
                    &self.batch.indices.as_slice()
                        [first_index as usize..(first_index + index_count) as usize],
                    xf,
                    bp,
                    pe,
                );
            }
        }
        self.finish_draw(packet.primitive, first_index, index_count, xf, bp, mem1);
    }

    fn on_efb_copy(
        &mut self,
        req: &EfbCopyRequest,
        bp: &BpState,
        pe: &mut PeState,
        mem1: &mut [u8],
    ) {
        // GPU-resident EFB-to-Texture (`copy_to_xfb == false`): always updates the VRAM
        // render-target cache for upscaled GPU sampling. Adaptively writes exact block-tiled
        // pixels to MEM1 for targets not yet observed as GPU-only textures (or when
        // `force_efb_copy_to_ram` is enabled), keeping recurring multi-copy/frame GPU targets
        // 100% stall-free while preserving exact CPU-visible MEM1 readback parity.
        if !req.copy_to_xfb {
            self.last_draw_state.valid = false;
            if self.batch.efb_copy_count >= MAX_SLOT_EFB_COPIES {
                self.flush_batch_async();
            }
            let dst_w = if req.half_scale { req.src_width.div_ceil(2) } else { req.src_width };
            let dst_h = if req.half_scale { req.src_height.div_ceil(2) } else { req.src_height };
            let tile_h: u32 = if req.format == gc_gx::EfbCopyFormat::R4 { 8 } else { 4 };
            let copy_bytes =
                req.dest_stride.saturating_mul(u32::from(dst_h).div_ceil(tile_h)).max(32);

            // Check Dolphin-style partial EFB-to-Texture sub-band compositing: if this
            // copy lands on a tile-row boundary inside an existing GPU EFB texture of the
            // same width, stride, and format (e.g. multi-band 640x480 copies writing top
            // half at `base` and bottom half at `base + 240*stride`), composite directly
            // into the parent GPU image at `dst_y` instead of evicting the parent.
            let parent = self.tex_cache.find_overlapping_efb_parent(
                req.dest_addr,
                dst_w.max(1),
                req.format as u8,
                req.dest_stride,
                tile_h,
            );
            let (efb_key, dst_y, target_addr) = if let Some((parent_key, sub_y)) = parent {
                self.tex_cache.invalidate_cpu_entries_range(req.dest_addr, copy_bytes);
                (parent_key, sub_y, parent_key.addr)
            } else {
                let key = self.tex_cache.register_efb_copy(
                    req.dest_addr,
                    dst_w.max(1),
                    dst_h.max(1),
                    req.format as u8,
                    req.dest_stride,
                    copy_bytes,
                    mem1,
                );
                (key, 0, req.dest_addr)
            };

            let needs_ram_sync = !mem1.is_empty()
                && (self.force_efb_copy_to_ram || !self.tex_cache.is_gpu_sampled_efb(target_addr));

            self.batch.ops.push(GxBatchOp::EfbCopyToTex(GpuEfbCopyTexCmd {
                key: efb_key,
                src_left: req.src_left,
                src_top: req.src_top,
                src_width: req.src_width,
                src_height: req.src_height,
                dst_y,
                copy_format: req.format as u8,
                half_scale: req.half_scale,
                intensity_yuv: req.intensity_yuv,
                is_depth: req.is_depth,
                efb_has_alpha: bp.pixel_format() == PixelFormat::Rgba6Z24,
            }));
            self.batch.efb_copy_count += 1;

            if needs_ram_sync {
                if self.force_efb_copy_to_ram || !*self.has_presented_xfb {
                    let post_clear = req.clear.then(|| build_clear_cmd(req, bp));
                    resolve_pending_zfreeze(self.zfreeze_pending, self.batch, self.zfreeze_ref);
                    self.batch.pad_tail_for_idvs();
                    self.xf_cache.invalidate_batch();
                    let Ok(replacement) = self.recycle_rx.recv() else {
                        return;
                    };
                    let batch = std::mem::replace(self.batch, replacement);
                    let (tx, rx) = mpsc::sync_channel(1);
                    if self
                        .cmd_tx
                        .send(GxCmd::SyncEfbRectToCpu {
                            batch,
                            src_left: req.src_left,
                            src_top: req.src_top,
                            src_width: req.src_width,
                            src_height: req.src_height,
                            is_depth: req.is_depth,
                            post_clear,
                            reply: tx,
                        })
                        .is_ok()
                        && let Ok(Ok(bytes)) = rx.recv()
                    {
                        let fmt = bp.pixel_format();
                        apply_efb_rect_to_pe(
                            pe,
                            req.src_left,
                            req.src_top,
                            req.src_width,
                            req.src_height,
                            req.is_depth,
                            fmt,
                            &bytes,
                        );
                        encode_efb_to_texture(
                            pe,
                            bp,
                            mem1,
                            req.dest_addr,
                            req.dest_stride,
                            req.src_left,
                            req.src_top,
                            req.src_width,
                            req.src_height,
                            req.format,
                            req.half_scale,
                            req.intensity_yuv,
                            req.is_depth,
                        );
                        self.tex_cache.update_efb_sentinel(target_addr, mem1);
                    }
                    if req.clear {
                        *self.efb_gpu_color_dirty = true;
                        *self.efb_gpu_depth_dirty = true;
                    }
                    return;
                }

                // Live gameplay (`has_presented_xfb && !force_efb_copy_to_ram`): record the
                // CPU-read EFB copy asynchronously inline in the active batch so GPU layout
                // transitions coalesce and the CPU thread never stalls mid-frame on
                // `vkWaitForFences` (Dolphin-style "Defer EFB Copies to RAM").
                let sync_idx = self.batch.async_efb_ram_syncs.len();
                self.batch.async_efb_ram_syncs.push(AsyncEfbRamSyncCmd {
                    dest_addr: req.dest_addr,
                    target_addr,
                    dest_stride: req.dest_stride,
                    src_left: req.src_left,
                    src_top: req.src_top,
                    src_width: req.src_width,
                    src_height: req.src_height,
                    format: req.format,
                    half_scale: req.half_scale,
                    intensity_yuv: req.intensity_yuv,
                    is_depth: req.is_depth,
                    pixel_format: bp.pixel_format(),
                    epoch: self.efb_ram_epoch,
                });
                self.batch.ops.push(GxBatchOp::AsyncEfbRamSync(sync_idx));
            }

            if req.clear {
                self.batch.ops.push(GxBatchOp::Clear(build_clear_cmd(req, bp)));
                *self.efb_gpu_color_dirty = true;
                *self.efb_gpu_depth_dirty = true;
            }
            return;
        }

        // EFB-to-XFB presentation copy (`copy_to_xfb == true`).
        *self.has_presented_xfb = true;
        if req.clear {
            *self.efb_gpu_color_dirty = true;
            *self.efb_gpu_depth_dirty = true;
        }
        resolve_pending_zfreeze(self.zfreeze_pending, self.batch, self.zfreeze_ref);
        self.batch.pad_tail_for_idvs();
        self.last_draw_state.valid = false;
        self.xf_cache.invalidate_batch();
        let post_clear = req.clear.then(|| build_clear_cmd(req, bp));
        let Ok(replacement) = self.recycle_rx.recv() else {
            return;
        };
        let batch = std::mem::replace(self.batch, replacement);
        let odd_field = if let Some(odd) = self.vi_odd_field {
            *self.odd_field = odd;
            odd
        } else {
            *self.odd_field = !*self.odd_field;
            *self.odd_field
        };
        if !*self.tex_invalidated_this_frame {
            self.tex_cache.bump_epoch();
        }
        *self.tex_invalidated_this_frame = false;

        // Always use the asynchronous GPU-only XFB path across all Vulkan scales (1x..=8x)
        // and FXAA settings: zero mid-frame GPU fence stalls, zero CPU RGBA->YUV422 encode,
        // and zero CPU YUV422->RGBA decode. Zero-copy presenters copy directly into their
        // ring slot (`stage_readback = false`), while host readback (`gc-core::readout_rgba`)
        // waits once at end of frame on the already-staged slot (`stage_readback = true`).
        let _ = self.cmd_tx.send(GxCmd::CopyXfbGpuOnly {
            batch,
            dest_addr: req.dest_addr,
            dest_stride: req.dest_stride,
            src_left: req.src_left,
            src_top: req.src_top,
            src_width: req.src_width,
            src_height: req.src_height,
            y_scale: req.y_scale,
            odd_field,
            post_clear,
            stage_readback: !self.used_shared_present,
        });
        *self.snapshot_dirty = true;
    }

    fn on_tlut_load(&mut self, _bp: &BpState) {
        // Bump only the paletted TLUT epoch (O(1)): non-paletted textures remain O(1)-valid
        // with zero re-hashing, while paletted textures re-verify their TLUT hash and
        // re-decode ONLY if TLUT bytes actually changed.
        self.last_draw_state.valid = false;
        self.tex_cache.bump_paletted_epoch();
    }

    fn on_tmem_preload(&mut self, bp: &BpState) {
        self.last_draw_state.valid = false;
        // Guard against mid-batch clobbering: if an earlier draw in the current batch
        // bound a decoded manual-TMEM texture in the range about to be overwritten,
        // flush the batch so `record_texture_uploads` cannot overwrite that VkImage
        // before the earlier draw executes.
        if !self.batch.draws.is_empty() {
            let mode = bp.regs[reg::PRELOAD_MODE as usize];
            let count = mode & 0x7FFF;
            let preload_type = (mode >> 15) & 3;
            if count > 0 && preload_type != 0 {
                let even_addr = (bp.regs[reg::PRELOAD_TMEM_EVEN as usize] & 0x7FFF) * 32;
                let even_end = even_addr.saturating_add(count.saturating_mul(32));
                let overlaps_prior_tmem = self.batch.draws.iter().any(|d| {
                    d.bound_textures.iter().flatten().any(|(k, _)| {
                        k.manual_tmem
                            && !k.is_efb_copy
                            && k.addr < even_end
                            && k.addr.saturating_add(32) > even_addr
                    })
                });
                if overlaps_prior_tmem {
                    self.flush_batch_async();
                }
            }
        }
        self.tex_cache.on_tmem_preload(bp);
    }

    fn on_tex_invalidate(&mut self, _bp: &BpState) {
        // Bump epoch (O(1)) without evicting cached GPU textures: next bind verifies
        // fast 64-bit content hash and re-uploads ONLY if source bytes actually changed.
        self.tex_cache.bump_epoch();
        *self.tex_invalidated_this_frame = true;
    }
}

/// Computes the exact prefix of `pos_matrices` (`3..=64`) and `normal_matrices`
/// (`3..=32`) rows needed by a draw so `XfUniformCache` avoids uploading unused matrix
/// banks into `xf_pool` on every per-object matrix update.
#[inline]
fn needed_matrix_rows(cp: &CpState, xf: &XfState, vat_mtx_mask: u16) -> (usize, usize) {
    if vat_mtx_mask != 0 {
        return (64, 32);
    }
    let mtx_a = cp.matrix_index_a;
    let mtx_b = cp.matrix_index_b;
    let mut max_pos = ((mtx_a & 0x3F).min(61) + 3) as usize;
    let max_norm = ((mtx_a & 0x1F).min(29) + 3) as usize;
    let num_tg = (xf.num_tex_gen as usize).min(8);
    for (t, &info) in xf.tex_mtx_info.iter().enumerate().take(num_tg) {
        let tg_type = (info >> 4) & 7;
        if tg_type == 0 {
            let t_idx =
                if t < 4 { (mtx_a >> (6 + t * 6)) & 0x3F } else { (mtx_b >> ((t - 4) * 6)) & 0x3F };
            max_pos = max_pos.max(((t_idx.min(61)) + 3) as usize);
        }
    }
    (max_pos, max_norm)
}

/// Returns true when the Flipper XF viewport depth range lies outside Vulkan's
/// `[0.0, 1.0]` viewport depth bounds or is inverted (`z_range < 0`), requiring
/// vertex-stage depth scaling + `depthClamp` (Dolphin `UseVertexDepthRange`).
#[inline]
fn needs_vertex_depth_range(vp: &gc_gx::xf::Viewport) -> bool {
    let near = vp.far_z - vp.z_range;
    vp.z_range < 0.0
        || vp.far_z < 0.0
        || vp.far_z > 16_777_215.0
        || near < 0.0
        || near > 16_777_215.0
}

/// Copies a 1x GPU-synced EFB color (`RGBA8`) or depth (`D32_SFLOAT` -> 24-bit integer Z)
/// rectangle into [`PeState`] for on-demand CPU EFB peeks or MEM1 EFB-to-Texture encoding.
#[allow(clippy::too_many_arguments)]
fn apply_efb_rect_to_pe(
    pe: &mut PeState,
    src_left: u16,
    src_top: u16,
    src_width: u16,
    src_height: u16,
    is_depth: bool,
    fmt: PixelFormat,
    bytes: &[u8],
) {
    let w = usize::from(src_width.clamp(1, EFB_WIDTH));
    let h = usize::from(src_height.clamp(1, EFB_HEIGHT));
    for dy in 0..h {
        let y = src_top.saturating_add(dy as u16);
        if y >= EFB_HEIGHT {
            break;
        }
        for dx in 0..w {
            let x = src_left.saturating_add(dx as u16);
            if x >= EFB_WIDTH {
                break;
            }
            let off = (dy * w + dx) * 4;
            if off + 4 > bytes.len() {
                return;
            }
            if is_depth {
                let d = f32::from_le_bytes([
                    bytes[off],
                    bytes[off + 1],
                    bytes[off + 2],
                    bytes[off + 3],
                ]);
                let z24 = (d.clamp(0.0, 1.0) * 16_777_215.0 + 0.5) as u32;
                pe.set_depth(x, y, z24.min(0x00FF_FFFF), fmt);
            } else {
                pe.write_color_rgba(
                    x,
                    y,
                    [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]],
                    fmt,
                    true,
                    true,
                );
            }
        }
    }
}

/// Projects a single [`RawGpuVertex`] into Flipper clip space `[x, y, z, w]` (including
/// line/point corner expansion) for CPU-side `PE_BBOX` tracking when `pe.bbox_active` is set.
#[inline]
fn raw_vertex_clip_pos(v: &RawGpuVertex, xf: &XfState, bp: &BpState) -> [f32; 4] {
    let p_base = ((v.mtx_a & 0x3F) as usize * 4).min(244);
    let pm = &xf.pos_matrices[p_base..p_base + 12];
    let [px, py, pz] = v.pos;
    let mv_x = pm[0] * px + pm[1] * py + pm[2] * pz + pm[3];
    let mv_y = pm[4] * px + pm[5] * py + pm[6] * pz + pm[7];
    let mv_z = pm[8] * px + pm[9] * py + pm[10] * pz + pm[11];

    let pr = &xf.projection.raw;
    let (mut cx, mut cy, cz, cw) = if xf.projection.ortho {
        (pr[0] * mv_x + pr[1], pr[2] * mv_y + pr[3], pr[4] * mv_z + pr[5], 1.0f32)
    } else {
        (pr[0] * mv_x + pr[1] * mv_z, pr[2] * mv_y + pr[3] * mv_z, pr[4] * mv_z + pr[5], -mv_z)
    };

    let corner = (v.mtx_b >> 24) & 7;
    if corner != 0 {
        let lp = bp.regs[reg::LINE_PT_WIDTH as usize];
        let line_half = ((lp & 0xFF).max(6) as f32) / (12.0 * 320.0);
        let pt_rx = (((lp >> 8) & 0xFF).max(6) as f32) / (12.0 * 320.0);
        let pt_ry = (((lp >> 8) & 0xFF).max(6) as f32) / (12.0 * 240.0);
        let y_sign = if xf.viewport.ht < 0.0 { -1.0f32 } else { 1.0f32 };
        let (ox, oy) = match corner {
            1 => (0.0, line_half * y_sign),
            2 => (-pt_rx, -pt_ry * y_sign),
            3 => (pt_rx, -pt_ry * y_sign),
            4 => (pt_rx, pt_ry * y_sign),
            5 => (-pt_rx, pt_ry * y_sign),
            _ => (0.0, 0.0),
        };
        cx += ox * cw;
        cy += oy * cw;
    }

    [cx, cy, cz, cw]
}

/// Lazily resolves a deferred non-zfreeze triangle inside `batch` into
/// `out_plane` (`[dz_dx, dz_dy, z_origin]`, normalized to `[0.0, 1.0]` per native
/// 1x EFB pixel) using the vertex's own `xf_pool` header and matrix bank.
#[cold]
#[inline(never)]
fn resolve_pending_zfreeze(
    pending: &mut Option<PendingZFreezeTri>,
    batch: &GxFrameBatch,
    out_plane: &mut [f32; 3],
) {
    let Some(p) = pending.take() else {
        return;
    };
    let tri_start = p.tri_start as usize;
    let idxs = batch.indices.as_slice();
    let (Some(&i0), Some(&i1), Some(&i2)) =
        (idxs.get(tri_start), idxs.get(tri_start + 1), idxs.get(tri_start + 2))
    else {
        return;
    };
    let verts = batch.vertices.as_slice();
    let (Some(v0), Some(v1), Some(v2)) =
        (verts.get(i0 as usize), verts.get(i1 as usize), verts.get(i2 as usize))
    else {
        return;
    };
    let pool = batch.xf_pool.as_slice();
    let u4_to_f4 = |w: [u32; 4]| {
        [f32::from_bits(w[0]), f32::from_bits(w[1]), f32::from_bits(w[2]), f32::from_bits(w[3])]
    };
    let to_screen = |v: &GpuVertex| -> Option<[f32; 3]> {
        let hdr_off = v.xf_hdr_off as usize;
        if hdr_off + XF_HDR_WORDS > pool.len() {
            return None;
        }
        let pos_off = pool[hdr_off][0] as usize;
        let row = ((v.mtx_a & 0x3F) as usize).min(61);
        if pos_off + row + 3 > pool.len() {
            return None;
        }
        let r0 = u4_to_f4(pool[pos_off + row]);
        let r1 = u4_to_f4(pool[pos_off + row + 1]);
        let r2 = u4_to_f4(pool[pos_off + row + 2]);
        let [px, py, pz] = v.pos;
        let mv_x = r0[0] * px + r0[1] * py + r0[2] * pz + r0[3];
        let mv_y = r1[0] * px + r1[1] * py + r1[2] * pz + r1[3];
        let mv_z = r2[0] * px + r2[1] * py + r2[2] * pz + r2[3];

        let p0123 = u4_to_f4(pool[hdr_off + 1]);
        let p45oy = u4_to_f4(pool[hdr_off + 2]);
        let ortho = p45oy[2] != 0.0;
        let (mut cx, mut cy, cz, cw) = if ortho {
            (
                p0123[0] * mv_x + p0123[1],
                p0123[2] * mv_y + p0123[3],
                p45oy[0] * mv_z + p45oy[1],
                1.0f32,
            )
        } else {
            (
                p0123[0] * mv_x + p0123[1] * mv_z,
                p0123[2] * mv_y + p0123[3] * mv_z,
                p45oy[0] * mv_z + p45oy[1],
                -mv_z,
            )
        };
        let corner = (v.mtx_b >> 24) & 7;
        if corner != 0 {
            let lp = u4_to_f4(pool[hdr_off + 17]);
            let y_sign = p45oy[3];
            let (ox, oy) = match corner {
                1 => (0.0, lp[0] * y_sign),
                2 => (-lp[1], -lp[2] * y_sign),
                3 => (lp[1], -lp[2] * y_sign),
                4 => (lp[1], lp[2] * y_sign),
                5 => (-lp[1], lp[2] * y_sign),
                _ => (0.0, 0.0),
            };
            cx += ox * cw;
            cy += oy * cw;
        }
        if cw.abs() < 1e-12 {
            return None;
        }
        let inv_w = 1.0 / cw;
        let sx = p.x_orig + (cx * inv_w) * p.wd;
        let sy = p.y_orig + (cy * inv_w) * p.ht;
        let sz = (p.far_z + (cz * inv_w) * p.z_range) / 16_777_215.0;
        Some([sx, sy, sz])
    };
    let (Some(p0), Some(p1), Some(p2)) = (to_screen(v0), to_screen(v1), to_screen(v2)) else {
        return;
    };
    let dx1 = p1[0] - p0[0];
    let dy1 = p1[1] - p0[1];
    let dx2 = p2[0] - p0[0];
    let dy2 = p2[1] - p0[1];
    let det = dx1 * dy2 - dx2 * dy1;
    if det.abs() < 1e-6 {
        return;
    }
    let inv_det = 1.0 / det;
    let dz1 = p1[2] - p0[2];
    let dz2 = p2[2] - p0[2];
    let dz_dx = (dz1 * dy2 - dz2 * dy1) * inv_det;
    let dz_dy = (dx1 * dz2 - dx2 * dz1) * inv_det;
    let z_orig = p0[2] - dz_dx * p0[0] - dz_dy * p0[1];
    *out_plane = [dz_dx, dz_dy, z_orig];
}

/// Updates Flipper `PE_BBOX` `[left, right, top, bottom]` for a draw submitted while
/// `pe.bbox_active` is enabled (zero cost on draws when `bbox_active == false`).
#[cold]
#[inline(never)]
fn update_vulkan_bbox(
    primitive: Primitive,
    vertices: &[GpuVertex],
    indices: &[u32],
    xf: &XfState,
    bp: &BpState,
    pe: &mut PeState,
) {
    let prim_is_pt_line =
        matches!(primitive, Primitive::Lines | Primitive::LineStrip | Primitive::Points);
    let cull = if prim_is_pt_line { CullMode::None } else { bp.cull_mode() };
    if cull == CullMode::All {
        return;
    }
    let alpha_cmp = bp.regs[reg::ALPHA_COMPARE as usize];
    let comp0 = (alpha_cmp >> 16) & 7;
    let comp1 = (alpha_cmp >> 19) & 7;
    let logic = (alpha_cmp >> 22) & 3;
    if (logic == 0 && (comp0 == 0 || comp1 == 0)) || (logic == 1 && comp0 == 0 && comp1 == 0) {
        return;
    }

    let (x_off, y_off) = bp.scissor_offset();
    let (raw_l, raw_t, raw_r, raw_b) = bp.scissor_rect();
    let sc_l = raw_l.clamp(0, i32::from(EFB_WIDTH) - 1);
    let sc_t = raw_t.clamp(0, i32::from(EFB_HEIGHT) - 1);
    let sc_r = raw_r.clamp(0, i32::from(EFB_WIDTH) - 1);
    let sc_b = raw_b.clamp(0, i32::from(EFB_HEIGHT) - 1);
    if sc_l > sc_r || sc_t > sc_b {
        return;
    }

    let vp = &xf.viewport;
    let vp_xorig = vp.x_orig - x_off as f32;
    let vp_yorig = vp.y_orig - y_off as f32;
    let disable_clip = (xf.clip_disable & 1) != 0;

    for tri in indices.as_chunks::<3>().0 {
        let (Some(v0), Some(v1), Some(v2)) = (
            vertices.get(tri[0] as usize),
            vertices.get(tri[1] as usize),
            vertices.get(tri[2] as usize),
        ) else {
            continue;
        };
        let c0 = raw_vertex_clip_pos(v0, xf, bp);
        let c1 = raw_vertex_clip_pos(v1, xf, bp);
        let c2 = raw_vertex_clip_pos(v2, xf, bp);

        if cull != CullMode::None {
            let normal_z = (c0[0] * c2[3] - c2[0] * c0[3]) * c1[1]
                + (c2[0] * c0[1] - c0[0] * c2[1]) * c1[3]
                + (c2[1] * c0[3] - c0[1] * c2[3]) * c1[0];
            let mut backface = normal_z <= 0.0;
            if vp.ht > 0.0 {
                backface = !backface;
            }
            let culled = match cull {
                CullMode::Front => !backface,
                CullMode::Back => backface,
                _ => false,
            };
            if culled {
                continue;
            }
        }

        if !disable_clip {
            let outcode = |c: [f32; 4]| -> u8 {
                let mut m = 0u8;
                if c[0] < -c[3] {
                    m |= 1;
                }
                if c[0] > c[3] {
                    m |= 2;
                }
                if c[1] < -c[3] {
                    m |= 4;
                }
                if c[1] > c[3] {
                    m |= 8;
                }
                if c[2] < -c[3] {
                    m |= 16;
                }
                if c[2] > 0.0 {
                    m |= 32;
                }
                m
            };
            if (outcode(c0) & outcode(c1) & outcode(c2)) != 0 {
                continue;
            }
        }

        // Clip triangle against near plane `w >= 1e-6` before perspective divide.
        const W_EPS: f32 = 1e-6;
        let inp = [c0, c1, c2];
        let mut poly = [[0.0f32; 4]; 6];
        let mut poly_len = 0usize;
        for i in 0..3 {
            let a = inp[i];
            let b = inp[(i + 1) % 3];
            let a_in = a[3] >= W_EPS;
            let b_in = b[3] >= W_EPS;
            if a_in {
                poly[poly_len] = a;
                poly_len += 1;
            }
            if a_in != b_in {
                let t = (W_EPS - a[3]) / (b[3] - a[3]);
                poly[poly_len] = [
                    a[0] + (b[0] - a[0]) * t,
                    a[1] + (b[1] - a[1]) * t,
                    a[2] + (b[2] - a[2]) * t,
                    W_EPS,
                ];
                poly_len += 1;
            }
        }
        if poly_len < 3 {
            continue;
        }

        let mut min_x = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for c in &poly[..poly_len] {
            let inv_w = 1.0 / c[3];
            let sx = (c[0] * inv_w) * vp.wd + vp_xorig;
            let sy = (c[1] * inv_w) * vp.ht + vp_yorig;
            if sx < min_x {
                min_x = sx;
            }
            if sx > max_x {
                max_x = sx;
            }
            if sy < min_y {
                min_y = sy;
            }
            if sy > max_y {
                max_y = sy;
            }
        }

        if !min_x.is_finite() || !max_x.is_finite() || !min_y.is_finite() || !max_y.is_finite() {
            continue;
        }
        let ix0 = ((min_x - 0.5).ceil() as i32).max(sc_l);
        let ix1 = ((max_x - 0.5).floor() as i32).min(sc_r);
        let iy0 = ((min_y - 0.5).ceil() as i32).max(sc_t);
        let iy1 = ((max_y - 0.5).floor() as i32).min(sc_b);
        if ix0 <= ix1 && iy0 <= iy1 {
            pe.update_bbox(ix0 as u16, iy0 as u16);
            pe.update_bbox(ix1 as u16, iy1 as u16);
        }
    }
}

#[inline]
fn pack_input_vertex(
    v: &gc_gx::cp::InputVertex,
    xf_hdr_off: u32,
    xf_pool: &mut MappedBuf<[u32; 4]>,
) -> RawGpuVertex {
    let mtx_a = u32::from(v.pos_mtx & 0x3F)
        | (u32::from(v.tex_mtx[0] & 0x3F) << 6)
        | (u32::from(v.tex_mtx[1] & 0x3F) << 12)
        | (u32::from(v.tex_mtx[2] & 0x3F) << 18)
        | (u32::from(v.tex_mtx[3] & 0x3F) << 24);
    let mtx_b = u32::from(v.tex_mtx[4] & 0x3F)
        | (u32::from(v.tex_mtx[5] & 0x3F) << 6)
        | (u32::from(v.tex_mtx[6] & 0x3F) << 12)
        | (u32::from(v.tex_mtx[7] & 0x3F) << 18);
    let has_uv_hi = v.tex_coords[2..8].iter().any(|&t| t != [0.0; 2]);
    let has_nrm12 = v.normal[1] != [0.0; 3] || v.normal[2] != [0.0; 3];
    let ext_off = if has_uv_hi {
        let base_word = xf_pool.len();
        let spare = xf_pool.spare_slice_mut();
        if spare.len() >= 5 {
            spare[0] =
                [v.normal[1][0].to_bits(), v.normal[1][1].to_bits(), v.normal[1][2].to_bits(), 0];
            spare[1] =
                [v.normal[2][0].to_bits(), v.normal[2][1].to_bits(), v.normal[2][2].to_bits(), 0];
            spare[2] = f4_to_u4([
                v.tex_coords[2][0],
                v.tex_coords[2][1],
                v.tex_coords[3][0],
                v.tex_coords[3][1],
            ]);
            spare[3] = f4_to_u4([
                v.tex_coords[4][0],
                v.tex_coords[4][1],
                v.tex_coords[5][0],
                v.tex_coords[5][1],
            ]);
            spare[4] = f4_to_u4([
                v.tex_coords[6][0],
                v.tex_coords[6][1],
                v.tex_coords[7][0],
                v.tex_coords[7][1],
            ]);
            xf_pool.advance_len(5);
            ((base_word as u32) + 1) | gc_gx::cp::EXT_OFF_HAS_UV_HI
        } else {
            0
        }
    } else if has_nrm12 {
        let base_word = xf_pool.len();
        let spare = xf_pool.spare_slice_mut();
        if spare.len() >= 2 {
            spare[0] =
                [v.normal[1][0].to_bits(), v.normal[1][1].to_bits(), v.normal[1][2].to_bits(), 0];
            spare[1] =
                [v.normal[2][0].to_bits(), v.normal[2][1].to_bits(), v.normal[2][2].to_bits(), 0];
            xf_pool.advance_len(2);
            (base_word as u32) + 1
        } else {
            0
        }
    } else {
        0
    };
    RawGpuVertex {
        pos: v.position,
        mtx_a,
        nrm0: v.normal[0],
        mtx_b,
        color0: u32::from_le_bytes(v.color[0]),
        color1: u32::from_le_bytes(v.color[1]),
        xf_hdr_off,
        ext_off,
        uv01: [v.tex_coords[0][0], v.tex_coords[0][1], v.tex_coords[1][0], v.tex_coords[1][1]],
    }
}

#[inline]
fn emit_indices_for_raw_range(
    prim: Primitive,
    base: u32,
    count: usize,
    out_verts: &mut MappedBuf<GpuVertex>,
    out_indices: &mut MappedBuf<u32>,
) {
    match prim {
        Primitive::Quads | Primitive::Quads2 => {
            let quads = count / 4;
            let spare = out_indices.spare_slice_mut();
            let fit_quads = (spare.len() / 6).min(quads);
            for (q, dst) in spare[..fit_quads * 6].as_chunks_mut::<6>().0.iter_mut().enumerate() {
                let b = base + (q as u32) * 4;
                *dst = [b, b + 1, b + 2, b, b + 2, b + 3];
            }
            out_indices.advance_len(fit_quads * 6);
        }
        Primitive::Triangles => {
            let valid = (count / 3) * 3;
            let spare = out_indices.spare_slice_mut();
            let n = valid.min(spare.len());
            for (i, dst) in spare[..n].iter_mut().enumerate() {
                *dst = base + i as u32;
            }
            out_indices.advance_len(n);
        }
        Primitive::TriangleStrip => {
            if count < 3 {
                return;
            }
            let tris = count - 2;
            let spare = out_indices.spare_slice_mut();
            let fit_tris = (spare.len() / 3).min(tris);
            let pairs = fit_tris / 2;
            for (p, dst) in spare[..pairs * 6].as_chunks_mut::<6>().0.iter_mut().enumerate() {
                let b = base + 2 + (p as u32) * 2;
                *dst = [b - 2, b - 1, b, b, b - 1, b + 1];
            }
            if (fit_tris & 1) != 0 {
                let b = base + 2 + (pairs as u32) * 2;
                let off = pairs * 6;
                spare[off] = b - 2;
                spare[off + 1] = b - 1;
                spare[off + 2] = b;
            }
            out_indices.advance_len(fit_tris * 3);
        }
        Primitive::TriangleFan => {
            if count < 3 {
                return;
            }
            let tris = count - 2;
            let spare = out_indices.spare_slice_mut();
            let fit_tris = (spare.len() / 3).min(tris);
            for (t, dst) in spare[..fit_tris * 3].as_chunks_mut::<3>().0.iter_mut().enumerate() {
                let i = (t as u32) + 2;
                *dst = [base, base + i - 1, base + i];
            }
            out_indices.advance_len(fit_tris * 3);
        }
        Primitive::Lines | Primitive::LineStrip => {
            if count < 2 {
                return;
            }
            // Duplicate the `count` decoded vertices with corner_code=1 (+Y line thickness offset)
            let b_us = base as usize;
            let dup_base = out_verts.len() as u32;
            for k in 0..count {
                let mut v = out_verts.as_slice()[b_us + k];
                v.mtx_b = (v.mtx_b & 0x00FF_FFFF) | (1u32 << 24);
                out_verts.push(v);
            }
            let step = if prim == Primitive::Lines { 2 } else { 1 };
            let mut i = 0u32;
            while i + 1 < count as u32 {
                let a = base + i;
                let b_v = base + i + 1;
                let a2 = dup_base + i;
                let b2 = dup_base + i + 1;
                out_indices.extend_from_slice(&[a, b_v, b2, a, b2, a2]);
                i += step;
            }
        }
        Primitive::Points => {
            // Expand each decoded point vertex into 4 quad corners (corner codes 2..=5).
            let b_us = base as usize;
            for k in 0..count {
                let mut ll = out_verts.as_slice()[b_us + k];
                let clean_b = ll.mtx_b & 0x00FF_FFFF;
                ll.mtx_b = clean_b | (2u32 << 24);
                out_verts.as_mut_slice()[b_us + k] = ll;
                let mut lr = ll;
                lr.mtx_b = clean_b | (3u32 << 24);
                let mut ur = ll;
                ur.mtx_b = clean_b | (4u32 << 24);
                let mut ul = ll;
                ul.mtx_b = clean_b | (5u32 << 24);
                let p_ll = base + k as u32;
                let p_lr = out_verts.len() as u32;
                out_verts.extend_from_slice(&[lr, ur, ul]);
                let p_ur = p_lr + 1;
                let p_ul = p_lr + 2;
                out_indices.extend_from_slice(&[p_ll, p_ul, p_lr, p_ur, p_lr, p_ul]);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_raw_topology_indexed(
    prim: Primitive,
    vat: u8,
    num_verts: usize,
    vtx_bytes: &[u8],
    xf_hdr_off: u32,
    cp: &CpState,
    mem1: &[u8],
    out_verts: &mut MappedBuf<GpuVertex>,
    xf_pool: &mut MappedBuf<[u32; 4]>,
    out_indices: &mut MappedBuf<u32>,
) {
    let valid_count = match prim {
        Primitive::Quads | Primitive::Quads2 => num_verts & !3,
        Primitive::Triangles => (num_verts / 3) * 3,
        Primitive::TriangleStrip | Primitive::TriangleFan => {
            if num_verts < 3 {
                0
            } else {
                num_verts
            }
        }
        Primitive::Lines | Primitive::LineStrip => {
            if num_verts < 2 {
                0
            } else {
                num_verts
            }
        }
        Primitive::Points => num_verts,
    };
    if valid_count == 0 {
        return;
    }
    let base = out_verts.len() as u32;
    let ext_base_word = xf_pool.len() as u32;
    let mut ext_written = 0usize;
    let written = vertex_simd::decode_vertices_raw_simd(
        cp,
        vtx_bytes,
        valid_count,
        vat,
        xf_hdr_off,
        mem1,
        out_verts.spare_slice_mut(),
        xf_pool.spare_slice_mut(),
        ext_base_word,
        &mut ext_written,
    )
    .unwrap_or_else(|| {
        cp.decode_vertices_raw_slice(
            vtx_bytes,
            valid_count,
            vat,
            xf_hdr_off,
            mem1,
            out_verts.spare_slice_mut(),
            xf_pool.spare_slice_mut(),
            ext_base_word,
            &mut ext_written,
        )
    });
    out_verts.advance_len(written);
    if ext_written > 0 {
        xf_pool.advance_len(ext_written);
    }
    if written > 0 {
        emit_indices_for_raw_range(prim, base, written, out_verts, out_indices);
    }
}

fn emit_input_topology_indexed(
    prim: Primitive,
    input_verts: &[gc_gx::cp::InputVertex],
    xf_hdr_off: u32,
    out_verts: &mut MappedBuf<GpuVertex>,
    xf_pool: &mut MappedBuf<[u32; 4]>,
    out_indices: &mut MappedBuf<u32>,
) {
    let n = input_verts.len();
    let valid_count = match prim {
        Primitive::Quads | Primitive::Quads2 => n & !3,
        Primitive::Triangles => (n / 3) * 3,
        Primitive::TriangleStrip | Primitive::TriangleFan => {
            if n < 3 {
                0
            } else {
                n
            }
        }
        Primitive::Lines | Primitive::LineStrip => {
            if n < 2 {
                0
            } else {
                n
            }
        }
        Primitive::Points => n,
    };
    if valid_count == 0 {
        return;
    }
    let base = out_verts.len() as u32;
    for v in &input_verts[..valid_count] {
        let raw = pack_input_vertex(v, xf_hdr_off, xf_pool);
        out_verts.push(raw);
    }
    let written = (out_verts.len() as u32).saturating_sub(base) as usize;
    if written > 0 {
        emit_indices_for_raw_range(prim, base, written, out_verts, out_indices);
    }
}

fn build_tev_uniforms(
    xf: &XfState,
    bp: &BpState,
    bound_textures: &[BoundTexSlot; 8],
    render_scale: u32,
    zfreeze_ref: [f32; 3],
) -> TevUniforms {
    let mut u = TevUniforms::default();
    let num_tev = bp.num_tev_stages().clamp(1, 16);
    let num_ind = bp.num_ind_stages().min(4);
    let fog_p3 = bp.regs[reg::FOG_PARAM_3 as usize];
    let fog_type = (fog_p3 >> 21) & 7;
    let num_tex_gens = (bp.num_tex_gens() as u32) & 0x0F;
    u.meta = [
        num_tev as u32,
        num_ind as u32,
        bp.regs[reg::ALPHA_COMPARE as usize],
        fog_type
            | (if fog_type != 0 { ((fog_p3 >> 20) & 1) << 3 } else { 0 })
            | (num_tex_gens << 4),
    ];

    let decode_f20 = |raw: u32| -> f32 {
        let sign = (raw >> 19) & 1;
        let exp = (raw >> 11) & 0xFF;
        let mant = raw & 0x7FF;
        f32::from_bits((sign << 31) | (exp << 23) | (mant << 12))
    };
    let y_flip = if xf.viewport.ht < 0.0 { -1.0 } else { 1.0 };
    let (fog_a, fog_c) = if fog_type != 0 {
        (decode_f20(bp.regs[reg::FOG_PARAM_0 as usize]), decode_f20(fog_p3))
    } else {
        (0.0, 0.0)
    };
    u.viewport_fog = [y_flip, fog_a, fog_c, 1.0];

    let const_alpha_reg = bp.regs[reg::CONSTANT_ALPHA as usize];
    let blend = bp.regs[reg::BLENDMODE as usize];
    let dst_alpha_en = ((const_alpha_reg >> 8) & 1) != 0
        && ((blend >> 4) & 1) != 0
        && bp.pixel_format() == PixelFormat::Rgba6Z24;
    let (fr, fg, fb) = if fog_type != 0 {
        let fc = bp.regs[reg::FOG_COLOR as usize];
        (
            f32::from(((fc >> 16) & 0xFF) as u8) / 255.0,
            f32::from(((fc >> 8) & 0xFF) as u8) / 255.0,
            f32::from((fc & 0xFF) as u8) / 255.0,
        )
    } else {
        (0.0, 0.0, 0.0)
    };
    let dst_a_f =
        if dst_alpha_en { f32::from((const_alpha_reg & 0xFF) as u8) / 255.0 } else { 0.0 };
    u.fog_color = [fr, fg, fb, dst_a_f];

    for i in 0..4 {
        for c in 0..4 {
            u.tev_reg[i][c] = f32::from(bp.tev_colors[i][c]) / 255.0;
            u.konst[i][c] = f32::from(bp.tev_konst[i][c]) / 255.0;
        }
        let sw = bp.swap_table(i);
        u.swap_table[i] = [sw[0] as u32, sw[1] as u32, sw[2] as u32, sw[3] as u32];
    }

    // Populate ONLY active TEV stages (`0..num_tev`) and active indirect stages (`0..num_ind`)
    // so stale unused BP registers never break UBO deduplication or draw coalescing.
    let iref = bp.regs[reg::IREF as usize];
    for s in 0..num_tev {
        let cc = bp.regs[reg::TEV_COLOR_ENV as usize + s * 2];
        let ac = bp.regs[reg::TEV_ALPHA_ENV as usize + s * 2];
        let tref = bp.regs[reg::TREF as usize + (s >> 1)];
        let odd = (s & 1) * 12;
        let order = (tref >> odd) & 0x3FF;
        let kc = u32::from(bp.konst_color_sel(s));
        let ka = u32::from(bp.konst_alpha_sel(s));
        u.stages[s] = [cc, ac, order, kc | (ka << 8)];
        if num_ind > 0 {
            let (i_map, i_tc, i_sc) = if s < num_ind {
                let tm = (iref >> (s * 6)) & 7;
                let tc = (iref >> (s * 6 + 3)) & 7;
                let scale_reg = bp.regs[reg::RAS1_SS0 as usize + (s >> 1)];
                let sh = (s & 1) * 8;
                let ss = (scale_reg >> sh) & 0x0F;
                let ts = (scale_reg >> (sh + 4)) & 0x0F;
                (tm, tc, ss | (ts << 8))
            } else {
                (0, 0, 0)
            };
            u.ind_stages[s] = [bp.regs[reg::IND_CMD as usize + s], i_map, i_tc, i_sc];
        } else {
            let wrap_only = bp.regs[reg::IND_CMD as usize + s] & 0x0017_E000;
            u.ind_stages[s] = [wrap_only, 0, 0, 0];
        }
    }
    if num_ind > num_tev {
        for s in num_tev..num_ind {
            let tm = (iref >> (s * 6)) & 7;
            let tc = (iref >> (s * 6 + 3)) & 7;
            let scale_reg = bp.regs[reg::RAS1_SS0 as usize + (s >> 1)];
            let sh = (s & 1) * 8;
            let ss = (scale_reg >> sh) & 0x0F;
            let ts = (scale_reg >> (sh + 4)) & 0x0F;
            u.ind_stages[s] = [0, tm, tc, ss | (ts << 8)];
        }
    }

    if num_ind > 0 {
        for m in 0..3 {
            let im = bp.ind_mtx(m);
            let scale = 2.0f32.powi(im.scale() - 17);
            u.ind_mtx[m * 2] = [
                im.ma() as f32 / 1024.0,
                im.mb() as f32 / 1024.0,
                im.mc() as f32 / 1024.0,
                im.md() as f32 / 1024.0,
            ];
            u.ind_mtx[m * 2 + 1] = [im.me() as f32 / 1024.0, im.mf() as f32 / 1024.0, scale, 0.0];
        }
    }

    for (i, slot) in bound_textures.iter().enumerate() {
        if slot.is_some() {
            let tu = &bp.tex_units[i];
            u.tex_inv_size[i] = [1.0 / (tu.width() as f32), 1.0 / (tu.height() as f32), 0.0, 0.0];
        } else {
            u.tex_inv_size[i] = [0.0; 4];
        }
    }

    let ztex2 = bp.regs[reg::ZTEX_2 as usize];
    let ztex_op = (ztex2 >> 2) & 3;
    if ztex_op != 0 {
        let ztex1 = bp.regs[reg::ZTEX_1 as usize] & 0x00FF_FFFF;
        u.ztex = [ztex1, ztex2 & 3, ztex_op, u32::from(bp.early_z())];
    }

    let (b_mag, b_shift, range_word) = if fog_type != 0 {
        let bm = bp.regs[reg::FOG_B_MAG as usize] & 0x00FF_FFFF;
        let bs = bp.regs[reg::FOG_B_EXP as usize] & 0x1F;
        let range_base = bp.regs[reg::FOG_RANGE as usize];
        let range_en = ((range_base >> 10) & 1) != 0 && xf.viewport.wd != 0.0;
        let center_biased = (((range_base & 0x3FF) as i32 - 342) + 512).clamp(0, 4095) as u32;
        if range_en {
            let mut ks = [0.0f32; 10];
            for (idx, slot) in ks.iter_mut().enumerate() {
                let word = bp.regs[reg::FOG_RANGE as usize + 1 + (idx / 2)];
                let raw = if (idx & 1) == 0 { (word >> 12) & 0xFFF } else { word & 0xFFF };
                *slot = (raw as f32 / 256.0) * 4.0;
            }
            let inv_vp_wd = if xf.viewport.wd != 0.0 { 1.0 / xf.viewport.wd } else { 0.0 };
            let inv_scale = 1.0 / (render_scale.max(1) as f32);
            u.fog_range_k = [
                [ks[0], ks[1], ks[2], ks[3]],
                [ks[4], ks[5], ks[6], ks[7]],
                [ks[8], ks[9], inv_vp_wd, inv_scale],
            ];
            (bm, bs, 1 | (center_biased << 1))
        } else {
            (bm, bs, 0)
        }
    } else {
        (0, 0, 0)
    };
    u.fog_params_b = [b_mag, b_shift, range_word, u32::from(dst_alpha_en)];
    u.zfreeze_plane = if bp.zfreeze() {
        [zfreeze_ref[0], zfreeze_ref[1], zfreeze_ref[2], 1.0 / (render_scale.max(1) as f32)]
    } else {
        [0.0, 0.0, 1.0, 0.0]
    };
    u
}

fn build_clear_cmd(req: &EfbCopyRequest, bp: &BpState) -> EfbClearCmd {
    let ar = bp.regs[reg::CLEAR_AR as usize];
    let gb = bp.regs[reg::CLEAR_GB as usize];
    let clear_z = bp.regs[reg::CLEAR_Z as usize] & 0x00FF_FFFF;
    let blend = bp.regs[reg::BLENDMODE as usize];
    // Flipper RGB8_Z24 and RGB565_Z16 have no alpha plane (implicit 0xFF alpha); forcing
    // clear alpha = 1.0 matches hardware semantics and keeps `efb_alpha_opaque` true for
    // direct GPU scanout and EFB-to-Texture fast paths.
    let clear_alpha = if bp.pixel_format() == PixelFormat::Rgba6Z24 {
        f32::from(((ar >> 8) & 0xFF) as u8) / 255.0
    } else {
        1.0
    };
    EfbClearCmd {
        left: req.src_left,
        top: req.src_top,
        width: req.src_width,
        height: req.src_height,
        color_rgba: [
            f32::from((ar & 0xFF) as u8) / 255.0,
            f32::from(((gb >> 8) & 0xFF) as u8) / 255.0,
            f32::from((gb & 0xFF) as u8) / 255.0,
            clear_alpha,
        ],
        depth: (clear_z as f32) / 16_777_215.0,
        clear_color: ((blend >> 3) & 1) != 0,
        clear_depth: bp.z_update_enable(),
    }
}

#[cfg(test)]
mod tests {
    use std::process::Command;
    use std::sync::{Mutex, MutexGuard, OnceLock};

    use gc_gx::{BpState, SoftwareGx, bp, opcode, pe, xf};
    use gc_types::{DeinterlaceMode, GxBackend, GxRenderConfig, PiIrq, TextureFilter};

    use crate::cache::ResolvedTexture;

    use super::*;
    use crate::cache::{PipelineKey, TextureCache};
    use crate::shaders::{
        build_deinterlace_blit_spirv, build_efb_copy_tex_spirv, build_fxaa_compute_spirv,
        build_specialized_fragment_spirv, build_specialized_fragment_spirv_with_caps,
        build_specialized_vertex_spirv, build_uber_fragment_spirv, build_uber_vertex_spirv,
    };
    use crate::spv::validate_spirv_words;

    /// Shared headless Vulkan backend across unit tests so sequential tests do not
    /// exhaust process `ulimit -n` external-FD limits on repeated `VkInstance` teardown
    /// and can run safely even under parallel `cargo test`.
    fn shared_test_vk() -> MutexGuard<'static, VulkanGxBackend> {
        static VK: OnceLock<Mutex<VulkanGxBackend>> = OnceLock::new();
        let mtx = VK.get_or_init(|| {
            Mutex::new(
                VulkanGxBackend::new(GxRenderConfig::default())
                    .expect("Vulkan init failed despite enumerated device"),
            )
        });
        // Verify both sync specialized mode and hybrid async ubershader mode produce identical pixels.
        let mut guard = mtx.lock().unwrap_or_else(|e| e.into_inner());
        guard.set_config(GxRenderConfig::default());
        guard.set_use_specialized_pipelines(true);
        guard.set_async_pipeline_compile(false);
        guard.set_efb_copy_to_ram(false);
        guard.reset();
        guard
    }

    fn run_external_spirv_val(name: &str, words: &[u32]) {
        let Ok(status) = Command::new("spirv-val").arg("--version").output() else {
            return;
        };
        if !status.status.success() {
            return;
        }
        let path = std::env::temp_dir().join(format!("gc_gx_vk_{name}_{}.spv", std::process::id()));
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for &w in words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        std::fs::write(&path, &bytes).expect("write temp spv");
        let out = Command::new("spirv-val")
            .args(["--target-env", "vulkan1.1"])
            .arg(&path)
            .output()
            .expect("invoke spirv-val");
        let _ = std::fs::remove_file(&path);
        assert!(
            out.status.success(),
            "spirv-val failed for {name}:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    fn emitted_spirv_modules_pass_structural_and_khronos_validation() {
        let vert = build_uber_vertex_spirv();
        validate_spirv_words(&vert).expect("uber vertex SPIR-V invalid");
        run_external_spirv_val("uber_vert", &vert);

        let uber_frag = build_uber_fragment_spirv();
        validate_spirv_words(&uber_frag).expect("uber fragment SPIR-V invalid");
        run_external_spirv_val("uber_frag", &uber_frag);

        let spec_key = PipelineKey::from_bp(&BpState::default(), false);
        assert!(spec_key.uses_early_fragment_tests());
        let spec_vert = build_specialized_vertex_spirv(&spec_key);
        validate_spirv_words(&spec_vert).expect("specialized vertex SPIR-V invalid");
        run_external_spirv_val("spec_vert", &spec_vert);
        let spec_frag = build_specialized_fragment_spirv(&spec_key);
        validate_spirv_words(&spec_frag).expect("specialized fragment SPIR-V invalid");
        run_external_spirv_val("spec_frag", &spec_frag);

        // Specialized 1-stage TEX0 * RAS0 opaque shader with EarlyFragmentTests & compact varyings
        let mut bp_fast = BpState::default();
        bp_fast.write_reg(bp::reg::GENMODE, 1 | (1 << 4)); // 1 texgen, 1 color chan, 1 TEV stage
        bp_fast.write_reg(bp::reg::TREF, 1 << 6); // tex0 on unit 0, ras0
        bp_fast
            .write_reg(bp::reg::TEV_COLOR_ENV, 15 | (10 << 4) | (8 << 8) | (15 << 12) | (1 << 19));
        bp_fast.write_reg(
            bp::reg::TEV_ALPHA_ENV,
            (7 << 4) | (5 << 7) | (4 << 10) | (7 << 13) | (1 << 19),
        );
        let fast_key = PipelineKey::from_bp(&bp_fast, false);
        assert!(fast_key.uses_early_fragment_tests());
        let fast_vert = build_specialized_vertex_spirv(&fast_key);
        let fast_frag = build_specialized_fragment_spirv(&fast_key);
        validate_spirv_words(&fast_vert).expect("fast spec vertex invalid");
        validate_spirv_words(&fast_frag).expect("fast spec frag invalid");
        run_external_spirv_val("fast_spec_vert", &fast_vert);
        run_external_spirv_val("fast_spec_frag", &fast_frag);

        // Specialized alpha-test (dynamic GEqual && Always, AND Always-Fail mode)
        let mut bp_atest = bp_fast.clone();
        bp_atest.write_reg(bp::reg::ALPHA_COMPARE, 128 | (6 << 16) | (7 << 19));
        let atest_key = PipelineKey::from_bp(&bp_atest, false);
        assert_eq!(atest_key.alpha_test_mode, 2);
        assert!(!atest_key.uses_early_fragment_tests());
        let atest_frag = build_specialized_fragment_spirv(&atest_key);
        validate_spirv_words(&atest_frag).expect("alpha test frag invalid");
        run_external_spirv_val("atest_spec_frag", &atest_frag);

        let mut bp_afail = bp_fast.clone();
        bp_afail.write_reg(bp::reg::ALPHA_COMPARE, 0); // Never && Never -> Always Fail
        let afail_key = PipelineKey::from_bp(&bp_afail, false);
        assert_eq!(afail_key.alpha_test_mode, 1);
        let afail_frag = build_specialized_fragment_spirv(&afail_key);
        validate_spirv_words(&afail_frag).expect("alpha fail frag invalid");
        run_external_spirv_val("afail_spec_frag", &afail_frag);

        let mut bp_ztex = BpState::default();
        bp_ztex.write_reg(bp::reg::ZTEX_2, (2 << 2) | 2); // U24 Replace, early_z = false
        let ztex_key = PipelineKey::from_bp(&bp_ztex, false);
        assert!(ztex_key.ztex_depth_write);
        assert!(!ztex_key.uses_early_fragment_tests());
        let ztex_frag = build_specialized_fragment_spirv(&ztex_key);
        validate_spirv_words(&ztex_frag).expect("ztex fragment SPIR-V invalid");
        run_external_spirv_val("ztex_frag", &ztex_frag);

        let fxaa = build_fxaa_compute_spirv();
        validate_spirv_words(&fxaa).expect("FXAA compute SPIR-V invalid");
        run_external_spirv_val("fxaa_comp", &fxaa);

        let deint = build_deinterlace_blit_spirv();
        validate_spirv_words(&deint).expect("deinterlace compute SPIR-V invalid");
        run_external_spirv_val("deint_comp", &deint);

        let efb_copy = build_efb_copy_tex_spirv();
        validate_spirv_words(&efb_copy).expect("EFB-to-Texture compute SPIR-V invalid");
        run_external_spirv_val("efb_copy_comp", &efb_copy);

        // Validate specialized shader with indirect texturing + TEV compare + fog + range + dual-src dst_alpha
        let mut bp_full = BpState::default();
        bp_full.write_reg(bp::reg::GENMODE, 2 | (2 << 4) | (1 << 16) | (1 << 10)); // 2 uv, 2 col, 1 ind, 2 TEV
        bp_full.write_reg(bp::reg::TEV_COLOR_ENV, 3 << 16); // compare mode
        bp_full.write_reg(bp::reg::IND_CMD, (1 << 9) | (1 << 13)); // mtx 1 + wrap 256
        bp_full.write_reg(bp::reg::FOG_PARAM_3, 5 << 21); // Exp2 perspective fog
        bp_full.write_reg(bp::reg::FOG_RANGE, (1 << 10) | 342); // fog range enabled
        bp_full.write_reg(bp::reg::ZCONTROL, 1); // Rgba6Z24
        bp_full.write_reg(bp::reg::BLENDMODE, 1 | (1 << 3) | (1 << 4) | (4 << 8) | (5 << 5));
        bp_full.write_reg(bp::reg::CONSTANT_ALPHA, (1 << 8) | 0x80);
        let full_key = PipelineKey::from_bp_with_prim(&bp_full, Primitive::Points, false);
        assert!(full_key.has_indirect && full_key.has_tev_compare && full_key.uses_dual_src());
        assert!(full_key.prim_has_corner && full_key.fog_range_enabled);
        let full_vert = build_specialized_vertex_spirv(&full_key);
        let full_frag = build_specialized_fragment_spirv_with_caps(&full_key, true);
        validate_spirv_words(&full_vert).expect("full specialized vertex SPIR-V invalid");
        validate_spirv_words(&full_frag).expect("full specialized fragment SPIR-V invalid");
        run_external_spirv_val("full_spec_vert", &full_vert);
        run_external_spirv_val("full_spec_frag", &full_frag);
    }

    #[test]
    fn pipeline_key_hashing_and_specialization_differentiation() {
        let mut bp = BpState::default();
        let k_default = PipelineKey::from_bp(&bp, false);
        let k_uber = PipelineKey::from_bp(&bp, true);
        assert_ne!(k_default, k_uber);
        assert_eq!(k_default.num_tev_stages, 1);
        assert_eq!(k_uber.num_tev_stages, 16);
        assert!(!k_default.alpha_test_enabled);
        assert!(k_uber.alpha_test_enabled);

        // Enable 3 TEV stages + fog + depth test
        bp.write_reg(bp::reg::GENMODE, 2 << 10);
        bp.write_reg(bp::reg::FOG_PARAM_3, 2 << 21);
        bp.write_reg(bp::reg::ZMODE, 1 | (3 << 1) | (1 << 4));
        let k_custom = PipelineKey::from_bp(&bp, false);
        assert_eq!(k_custom.num_tev_stages, 3);
        assert!(k_custom.fog_enabled);
        assert!(k_custom.depth_test && k_custom.depth_write);
        assert_ne!(k_custom, k_default);
    }

    #[test]
    fn texture_cache_hashing_hits_and_dirty_range_invalidation() {
        let mut cache = TextureCache::new();
        let mut bp = BpState::default();
        let mut mem1 = vec![0u8; 0x8000];

        // Configure 4x4 RGBA8 texture at 0x2000 (64 bytes)
        bp.write_reg(0x88, 3 | (3 << 10) | (6 << 20));
        bp.write_reg(0x94, 0x2000 >> 5);
        mem1[0x2000] = 0xFF; // A
        mem1[0x2001] = 0x80; // R

        let (e1, upd1) = cache.resolve_unit(&bp, &mem1, 0).expect("resolve 1");
        assert!(upd1);
        assert_eq!(e1.rgba[0], 0x80);
        assert_eq!(cache.misses(), 1);
        assert_eq!(cache.hits(), 0);

        // Second lookup with unchanged MEM1 is a cache hit
        let (_, upd2) = cache.resolve_unit(&bp, &mem1, 0).expect("resolve 2");
        assert!(!upd2);
        assert_eq!(cache.hits(), 1);

        // Mutate MEM1 in place -> hash mismatch triggers re-decode
        mem1[0x2001] = 0xCC;
        let (e3, upd3) = cache.resolve_unit(&bp, &mem1, 0).expect("resolve 3");
        assert!(upd3);
        assert_eq!(e3.rgba[0], 0xCC);
        assert_eq!(cache.misses(), 2);

        // Dirty-range invalidation outside [0x2000, 0x2040) keeps entry; overlapping removes it
        cache.invalidate_range(0x1000, 0x1000);
        assert_eq!(cache.len(), 1);
        cache.invalidate_range(0x2020, 0x40);
        assert!(cache.is_empty());
    }

    fn build_red_triangle_fifo() -> Vec<u8> {
        let mut fifo = Vec::new();
        let push_cp = |buf: &mut Vec<u8>, sub: u8, val: u32| {
            buf.push(opcode::LOAD_CP_REG);
            buf.push(sub);
            buf.extend_from_slice(&val.to_be_bytes());
        };
        let push_bp = |buf: &mut Vec<u8>, reg: u8, val24: u32| {
            buf.push(opcode::LOAD_BP_REG);
            buf.push(reg);
            buf.push(((val24 >> 16) & 0xFF) as u8);
            buf.push(((val24 >> 8) & 0xFF) as u8);
            buf.push((val24 & 0xFF) as u8);
        };
        let push_xf = |buf: &mut Vec<u8>, base: u16, words: &[u32]| {
            buf.push(opcode::LOAD_XF_REG);
            let hdr = (((words.len() as u32) - 1) << 16) | u32::from(base);
            buf.extend_from_slice(&hdr.to_be_bytes());
            for &w in words {
                buf.extend_from_slice(&w.to_be_bytes());
            }
        };

        push_xf(&mut fifo, xf::addr::NUM_CHAN, &[1]);
        push_xf(&mut fifo, xf::addr::COLOR_CHAN_0, &[1]);
        push_xf(&mut fifo, xf::addr::ALPHA_CHAN_0, &[1]);
        push_xf(
            &mut fifo,
            xf::addr::VIEWPORT,
            &[
                320.0f32.to_bits(),
                (-240.0f32).to_bits(),
                16_777_215.0f32.to_bits(),
                (320.0f32 + 342.0).to_bits(),
                (240.0f32 + 342.0).to_bits(),
                16_777_215.0f32.to_bits(),
            ],
        );
        push_xf(
            &mut fifo,
            xf::addr::PROJECTION,
            &[
                1.0f32.to_bits(),
                0.0f32.to_bits(),
                1.0f32.to_bits(),
                0.0f32.to_bits(),
                1.0f32.to_bits(),
                0.0f32.to_bits(),
                1,
            ],
        );
        push_bp(&mut fifo, bp::reg::GENMODE, 1 << 4);
        push_bp(&mut fifo, bp::reg::TREF, 0);
        push_bp(
            &mut fifo,
            bp::reg::TEV_COLOR_ENV,
            10 | (15 << 4) | (15 << 8) | (15 << 12) | (1 << 19),
        );
        push_bp(
            &mut fifo,
            bp::reg::TEV_ALPHA_ENV,
            (5 << 4) | (7 << 7) | (7 << 10) | (7 << 13) | (1 << 19),
        );
        push_cp(&mut fifo, 0x50, (1 << 9) | (1 << 13));
        push_cp(&mut fifo, 0x60, 0);
        push_cp(&mut fifo, 0x70, 1 | (4 << 1) | (5 << 14));

        fifo.push(0x90); // GX_DRAW_TRIANGLES, VAT 0
        fifo.extend_from_slice(&3u16.to_be_bytes());
        for p in [[0.0f32, 0.5, -0.5], [-0.5, -0.5, -0.5], [0.5, -0.5, -0.5]] {
            for f in p {
                fifo.extend_from_slice(&f.to_be_bytes());
            }
            fifo.extend_from_slice(&[255, 0, 0, 255]);
        }

        // EFB-to-XFB 640x480 copy + PE_FINISH
        push_bp(&mut fifo, bp::reg::EFB_TL, 0);
        push_bp(&mut fifo, bp::reg::EFB_WH, (479 << 10) | 639);
        push_bp(&mut fifo, bp::reg::EFB_ADDR, 0x0001_0000 >> 5);
        push_bp(&mut fifo, bp::reg::EFB_STRIDE, (640 * 2) >> 5);
        push_bp(&mut fifo, bp::reg::COPY_Y_SCALE, 256);
        push_bp(&mut fifo, bp::reg::TRIGGER_EFB_COPY, (1 << 14) | 3);
        push_bp(&mut fifo, bp::reg::SET_DRAW_DONE, 0x02);
        fifo
    }

    #[test]
    fn headless_vulkan_device_renders_triangle_with_software_gx_pixel_parity() {
        let Ok(devices) = enumerate_devices() else {
            return;
        };
        if devices.is_empty() {
            return;
        }

        let cache_dir =
            std::env::temp_dir().join(format!("gc_gx_vk_cache_test_{}", std::process::id()));
        let fifo = build_red_triangle_fifo();

        // 1. Render reference 1x frame with SoftwareGx
        let mut sw = SoftwareGx::new(GxRenderConfig::default());
        let mut sw_mem1 = vec![0u8; 0x20_0000];
        sw.write_pe_mmio16(pe::pe_reg::CTRL, pe::pe_ctrl_bits::FINISH_ENABLE);
        sw.submit_fifo_with_mem(&fifo, &mut sw_mem1);
        let mut sw_rgba = Vec::new();
        let (sw_w, sw_h) = sw.readout_rgba(&mut sw_rgba);

        // 2. Render identical FIFO stream on real Vulkan GPU via VulkanGxBackend (1x)
        let mut vk_gx =
            VulkanGxBackend::new_with_cache_dir(GxRenderConfig::default(), Some(cache_dir.clone()))
                .expect("Vulkan init failed despite enumerated device");
        let mut vk_mem1 = vec![0u8; 0x20_0000];
        vk_gx.write_pe_mmio16(pe::pe_reg::CTRL, pe::pe_ctrl_bits::FINISH_ENABLE);
        vk_gx.submit_fifo_with_mem(&fifo, &mut vk_mem1);
        let mut vk_rgba = Vec::new();
        let (vk_w, vk_h) = vk_gx.readout_rgba(&mut vk_rgba);

        assert_eq!((vk_w, vk_h), (sw_w, sw_h));
        assert_eq!(vk_gx.irq_mask() & PiIrq::PE_FINISH, PiIrq::PE_FINISH);

        // Verify center pixel (320, 240) is red and corner (0, 0) is black on BOTH SoftwareGx and Vulkan
        let center = (240 * 640 + 320) * 4;
        assert!(sw_rgba[center] > 235 && sw_rgba[center + 1] < 20 && sw_rgba[center + 2] < 20);
        assert!(
            vk_rgba[center] > 235 && vk_rgba[center + 1] < 20 && vk_rgba[center + 2] < 20,
            "Vulkan center pixel mismatch: {:?}",
            &vk_rgba[center..center + 4]
        );
        assert_eq!(&vk_rgba[0..4], &[0, 0, 0, 255]);

        // Verify 1x Vulkan runs asynchronously without stalling on MEM1 YUV422 encoding
        // (and marks `has_presented_xfb` so `gc-core` reads RGBA directly from Vulkan).
        assert!(vk_gx.has_presented_xfb());
        assert_eq!(vk_mem1[0x0001_0000 + (240 * 640 + 320) * 2], 0);

        // 3. Test live config update to 2x scale + FXAA + Blend deinterlace + 4x anisotropy
        vk_gx.set_config(GxRenderConfig {
            render_scale: 2,
            fxaa: true,
            anisotropy: 4,
            texture_filter: TextureFilter::Bilinear,
            deinterlace: DeinterlaceMode::Blend,
        });
        vk_gx.submit_fifo_with_mem(&fifo, &mut vk_mem1);
        let (vk2_w, vk2_h) = vk_gx.readout_rgba(&mut vk_rgba);
        assert_eq!((vk2_w, vk2_h), (1280, 960));
        let center_2x = (480 * 1280 + 640) * 4;
        assert!(vk_rgba[center_2x] > 235 && vk_rgba[center_2x + 1] < 20);

        // 4. Verify VkPipelineCache persisted to disk on drop
        drop(vk_gx);
        let cache_file = cache::pipeline_cache_path(&cache_dir);
        assert!(cache_file.exists(), "expected vk-pipeline-cache.bin to be persisted");
        let _ = std::fs::remove_dir_all(&cache_dir);
    }

    #[test]
    fn headless_vulkan_textured_quad_ubershader_and_shared_ring() {
        let Ok(devices) = enumerate_devices() else {
            return;
        };
        if devices.is_empty() {
            return;
        }

        let mut vk_gx = shared_test_vk();
        vk_gx.set_use_specialized_pipelines(false); // Force 16-stage TEV ubershader path

        let mut mem1 = vec![0u8; 0x20_0000];
        // Put a 4x4 solid green RGBA8 tile at 0x4000 (A=255, R=0, G=255, B=0)
        for i in 0..16 {
            mem1[0x4000 + i * 2] = 255; // A
            mem1[0x4000 + i * 2 + 1] = 0; // R
            mem1[0x4000 + 32 + i * 2] = 255; // G
            mem1[0x4000 + 32 + i * 2 + 1] = 0; // B
        }

        let mut fifo = Vec::new();
        let push_cp = |buf: &mut Vec<u8>, sub: u8, val: u32| {
            buf.push(opcode::LOAD_CP_REG);
            buf.push(sub);
            buf.extend_from_slice(&val.to_be_bytes());
        };
        let push_bp = |buf: &mut Vec<u8>, reg: u8, val24: u32| {
            buf.push(opcode::LOAD_BP_REG);
            buf.push(reg);
            buf.push(((val24 >> 16) & 0xFF) as u8);
            buf.push(((val24 >> 8) & 0xFF) as u8);
            buf.push((val24 & 0xFF) as u8);
        };
        let push_xf = |buf: &mut Vec<u8>, base: u16, words: &[u32]| {
            buf.push(opcode::LOAD_XF_REG);
            let hdr = (((words.len() as u32) - 1) << 16) | u32::from(base);
            buf.extend_from_slice(&hdr.to_be_bytes());
            for &w in words {
                buf.extend_from_slice(&w.to_be_bytes());
            }
        };

        // Configure XF: 1 texgen from Tex0 (SourceRow::Tex0 = 5)
        push_xf(&mut fifo, xf::addr::NUM_CHAN, &[0]);
        push_xf(&mut fifo, xf::addr::NUM_TEX_GENS, &[1]);
        push_xf(&mut fifo, xf::addr::TEX_MTX_INFO, &[5 << 7]); // Regular ST AB11 from Tex0
        push_xf(
            &mut fifo,
            xf::addr::PROJECTION,
            &[
                1.0f32.to_bits(),
                0.0f32.to_bits(),
                1.0f32.to_bits(),
                0.0f32.to_bits(),
                1.0f32.to_bits(),
                0.0f32.to_bits(),
                1,
            ],
        );

        // Configure BP: 1 texgen, 1 TEV stage sampling unit 0 -> TexColor output
        push_bp(&mut fifo, bp::reg::GENMODE, 1);
        push_bp(&mut fifo, bp::reg::SU_SSIZE, 3); // scale = 4
        push_bp(&mut fifo, bp::reg::SU_SSIZE + 1, 3); // scale = 4
        push_bp(&mut fifo, 0x88, 3 | (3 << 10) | (6 << 20)); // unit 0: 4x4 RGBA8
        push_bp(&mut fifo, 0x94, 0x4000 >> 5);
        push_bp(&mut fifo, bp::reg::TREF, 1 << 6); // stage 0: texmap=0, tc=0, enable=1
        push_bp(
            &mut fifo,
            bp::reg::TEV_COLOR_ENV,
            8 | (15 << 4) | (15 << 8) | (15 << 12) | (1 << 19),
        );
        push_bp(
            &mut fifo,
            bp::reg::TEV_ALPHA_ENV,
            (4 << 4) | (7 << 7) | (7 << 10) | (7 << 13) | (1 << 19),
        );

        // CP: Pos=Direct XYZ F32, Tex0=Direct ST F32
        push_cp(&mut fifo, 0x50, 1 << 9);
        push_cp(&mut fifo, 0x60, 1);
        push_cp(&mut fifo, 0x70, 1 | (4 << 1) | (1 << 21) | (4 << 22));

        // Draw textured Quad covering center (320, 240)
        fifo.push(0x80); // GX_DRAW_QUADS
        fifo.extend_from_slice(&4u16.to_be_bytes());
        let quad = [
            ([-0.5f32, 0.5, -0.5], [0.0f32, 0.0]),
            ([-0.5, -0.5, -0.5], [0.0, 1.0]),
            ([0.5, -0.5, -0.5], [1.0, 1.0]),
            ([0.5, 0.5, -0.5], [1.0, 0.0]),
        ];
        for (p, uv) in quad {
            for f in p {
                fifo.extend_from_slice(&f.to_be_bytes());
            }
            for f in uv {
                fifo.extend_from_slice(&f.to_be_bytes());
            }
        }
        vk_gx.submit_fifo_with_mem(&fifo, &mut mem1);
        vk_gx.copy_efb_to_xfb(0, 640, 480);

        let mut rgba = Vec::new();
        let (w, h) = vk_gx.readout_rgba(&mut rgba);
        assert_eq!((w, h), (640, 480));
        let center = (240 * 640 + 320) * 4;
        assert!(
            rgba[center] < 20 && rgba[center + 1] > 235 && rgba[center + 2] < 20,
            "expected green textured pixel, got {:?}",
            &rgba[center..center + 4]
        );
        assert_eq!(vk_gx.tex_cache.len(), 1);

        #[cfg(unix)]
        if vk_gx.info.supports_sharing {
            let shared = vk_gx.present_shared(640, 480, vec![]).expect("present_shared failed");
            let present = shared.expect("expected shared ring slot");
            // On the first shared-ring call across the test process all 4 slots are exported;
            // subsequent tests reusing the shared backend reuse the existing 4-slot ring.
            assert!(present.new_buffers.len() == 4 || present.new_buffers.is_empty());
            assert_eq!(present.frame.size, (640, 480));
        }
    }

    #[test]
    fn headless_vulkan_ztex_replace_clear_swap_tables_and_per_draw_textures() {
        let Ok(devices) = enumerate_devices() else {
            return;
        };
        if devices.is_empty() {
            return;
        }

        let mut mem1 = vec![0u8; 0x20_0000];
        // Texture 0 at 0x4000: 4x4 RGBA8 Z-texture = 0xFFFFFF (R=255, G=255, B=255, A=0)
        for i in 0..16 {
            mem1[0x4000 + i * 2] = 0; // A
            mem1[0x4000 + i * 2 + 1] = 255; // R
            mem1[0x4000 + 32 + i * 2] = 255; // G
            mem1[0x4000 + 32 + i * 2 + 1] = 255; // B
        }
        // Texture A at 0x5000: 4x4 RGBA8 solid RED (A=255, R=255, G=0, B=0)
        for i in 0..16 {
            mem1[0x5000 + i * 2] = 255; // A
            mem1[0x5000 + i * 2 + 1] = 255; // R
            mem1[0x5000 + 32 + i * 2] = 0; // G
            mem1[0x5000 + 32 + i * 2 + 1] = 0; // B
        }
        // Texture B at 0x6000: 4x4 RGBA8 solid GREEN (A=255, R=0, G=255, B=0)
        for i in 0..16 {
            mem1[0x6000 + i * 2] = 255; // A
            mem1[0x6000 + i * 2 + 1] = 0; // R
            mem1[0x6000 + 32 + i * 2] = 255; // G
            mem1[0x6000 + 32 + i * 2 + 1] = 0; // B
        }

        let mut fifo = Vec::new();
        let push_cp = |buf: &mut Vec<u8>, sub: u8, val: u32| {
            buf.push(opcode::LOAD_CP_REG);
            buf.push(sub);
            buf.extend_from_slice(&val.to_be_bytes());
        };
        let push_bp = |buf: &mut Vec<u8>, reg: u8, val24: u32| {
            buf.push(opcode::LOAD_BP_REG);
            buf.push(reg);
            buf.push(((val24 >> 16) & 0xFF) as u8);
            buf.push(((val24 >> 8) & 0xFF) as u8);
            buf.push((val24 & 0xFF) as u8);
        };
        let push_xf = |buf: &mut Vec<u8>, base: u16, words: &[u32]| {
            buf.push(opcode::LOAD_XF_REG);
            let hdr = (((words.len() as u32) - 1) << 16) | u32::from(base);
            buf.extend_from_slice(&hdr.to_be_bytes());
            for &w in words {
                buf.extend_from_slice(&w.to_be_bytes());
            }
        };
        let push_quad = |buf: &mut Vec<u8>, x0: f32, x1: f32, y0: f32, y1: f32, z: f32| {
            buf.push(0x80); // GX_DRAW_QUADS
            buf.extend_from_slice(&4u16.to_be_bytes());
            for (p, uv) in [
                ([x0, y1, z], [0.0f32, 0.0]),
                ([x1, y1, z], [1.0, 0.0]),
                ([x1, y0, z], [1.0, 1.0]),
                ([x0, y0, z], [0.0, 1.0]),
            ] {
                for f in p {
                    buf.extend_from_slice(&f.to_be_bytes());
                }
                for f in uv {
                    buf.extend_from_slice(&f.to_be_bytes());
                }
            }
        };

        // XF: 1 texgen, identity ortho projection (clip_z = z)
        push_xf(&mut fifo, xf::addr::NUM_CHAN, &[0]);
        push_xf(&mut fifo, xf::addr::NUM_TEX_GENS, &[1]);
        push_xf(&mut fifo, xf::addr::TEX_MTX_INFO, &[5 << 7]);
        push_xf(
            &mut fifo,
            xf::addr::PROJECTION,
            &[
                1.0f32.to_bits(),
                0.0f32.to_bits(),
                1.0f32.to_bits(),
                0.0f32.to_bits(),
                1.0f32.to_bits(),
                0.0f32.to_bits(),
                1,
            ],
        );
        push_cp(&mut fifo, 0x50, 1 << 9);
        push_cp(&mut fifo, 0x60, 1);
        push_cp(&mut fifo, 0x70, 1 | (4 << 1) | (1 << 21) | (4 << 22));

        // Swap table 1: swap R <-> B (R=2, G=1, B=0, A=3)
        push_bp(&mut fifo, bp::reg::TEV_KSEL + 2, 2 | (1 << 2));
        push_bp(&mut fifo, bp::reg::TEV_KSEL + 3, 3 << 2);

        // Draw 0: Full-screen Z-texture clear at clip_z = -1.0 (near plane!) writing Z = 0xFFFFFF
        // via ZTexOp::Replace + ZTexFormat::U24 (late Z, early_z = false), color = (0,0,0,0).
        push_bp(&mut fifo, bp::reg::GENMODE, 1);
        push_bp(&mut fifo, bp::reg::SU_SSIZE, 3);
        push_bp(&mut fifo, bp::reg::SU_SSIZE + 1, 3);
        push_bp(&mut fifo, 0x88, 3 | (3 << 10) | (6 << 20)); // 4x4 RGBA8
        push_bp(&mut fifo, 0x94, 0x4000 >> 5);
        push_bp(&mut fifo, bp::reg::TREF, 1 << 6);
        push_bp(&mut fifo, bp::reg::ZCONTROL, 1); // Rgba6Z24, early_z = false
        push_bp(&mut fifo, bp::reg::ZMODE, 1 | (7 << 1) | (1 << 4)); // test=on, Always, write=on
        push_bp(&mut fifo, bp::reg::ZTEX_1, 0);
        push_bp(&mut fifo, bp::reg::ZTEX_2, (2 << 2) | 2); // U24 Replace
        push_bp(
            &mut fifo,
            bp::reg::TEV_COLOR_ENV,
            15 | (15 << 4) | (15 << 8) | (15 << 12) | (1 << 19),
        );
        push_bp(
            &mut fifo,
            bp::reg::TEV_ALPHA_ENV,
            (7 << 4) | (7 << 7) | (7 << 10) | (7 << 13) | (1 << 19),
        );
        push_quad(&mut fifo, -1.0, 1.0, -1.0, 1.0, -1.0);

        // Draw 1: Left quad at clip_z = -0.5 (mid depth, fails LEqual if Draw 0 wrote Z=0!),
        // sampling RED texture A through swap table 1 (R <-> B -> BLUE!).
        push_bp(&mut fifo, bp::reg::ZCONTROL, 1 | (1 << 6)); // early_z = true
        push_bp(&mut fifo, bp::reg::ZMODE, 1 | (3 << 1) | (1 << 4)); // test=on, LEqual, write=on
        push_bp(&mut fifo, bp::reg::ZTEX_2, 0); // ZTex disabled
        push_bp(&mut fifo, 0x94, 0x5000 >> 5); // Texture A (RED)
        push_bp(
            &mut fifo,
            bp::reg::TEV_COLOR_ENV,
            8 | (15 << 4) | (15 << 8) | (15 << 12) | (1 << 19),
        );
        push_bp(
            &mut fifo,
            bp::reg::TEV_ALPHA_ENV,
            (1 << 2) | (4 << 4) | (7 << 7) | (7 << 10) | (7 << 13) | (1 << 19), // tswap = 1
        );
        push_quad(&mut fifo, -0.8, -0.1, -0.5, 0.5, -0.5);

        // Draw 2 (same batch!): Right quad at clip_z = -0.5 sampling GREEN texture B (tswap = 0).
        push_bp(&mut fifo, 0x94, 0x6000 >> 5); // Texture B (GREEN)
        push_bp(
            &mut fifo,
            bp::reg::TEV_ALPHA_ENV,
            (4 << 4) | (7 << 7) | (7 << 10) | (7 << 13) | (1 << 19), // tswap = 0
        );
        push_quad(&mut fifo, 0.1, 0.8, -0.5, 0.5, -0.5);

        // EFB-to-XFB copy
        push_bp(&mut fifo, bp::reg::EFB_TL, 0);
        push_bp(&mut fifo, bp::reg::EFB_WH, (479 << 10) | 639);
        push_bp(&mut fifo, bp::reg::EFB_ADDR, 0x0001_0000 >> 5);
        push_bp(&mut fifo, bp::reg::EFB_STRIDE, (640 * 2) >> 5);
        push_bp(&mut fifo, bp::reg::COPY_Y_SCALE, 256);
        push_bp(&mut fifo, bp::reg::TRIGGER_EFB_COPY, (1 << 14) | 3);

        let mut sw = SoftwareGx::new(GxRenderConfig::default());
        let mut sw_mem1 = mem1.clone();
        sw.submit_fifo_with_mem(&fifo, &mut sw_mem1);
        let mut sw_rgba = Vec::new();
        sw.readout_rgba(&mut sw_rgba);

        let mut vk_gx = shared_test_vk();
        let mut vk_mem1 = mem1;
        vk_gx.submit_fifo_with_mem(&fifo, &mut vk_mem1);
        let mut vk_rgba = Vec::new();
        let (w, h) = vk_gx.readout_rgba(&mut vk_rgba);
        assert_eq!((w, h), (640, 480));

        // Left pixel (160, 240): BLUE (RED texture swapped via TEV_KSEL table 1)
        let left = (240 * 640 + 160) * 4;
        assert!(
            sw_rgba[left] < 20 && sw_rgba[left + 1] < 20 && sw_rgba[left + 2] > 235,
            "SoftwareGx left pixel mismatch: {:?}",
            &sw_rgba[left..left + 4]
        );
        assert!(
            vk_rgba[left] < 20
                && vk_rgba[left + 1] < 20
                && vk_rgba[left + 2] > 235
                && vk_rgba[left + 3] == 255,
            "Vulkan left pixel mismatch: {:?}",
            &vk_rgba[left..left + 4]
        );

        // Right pixel (480, 240): GREEN (distinct texture B bound in same batch)
        let right = (240 * 640 + 480) * 4;
        assert!(
            sw_rgba[right] < 20 && sw_rgba[right + 1] > 235 && sw_rgba[right + 2] < 20,
            "SoftwareGx right pixel mismatch: {:?}",
            &sw_rgba[right..right + 4]
        );
        assert!(
            vk_rgba[right] < 20
                && vk_rgba[right + 1] > 235
                && vk_rgba[right + 2] < 20
                && vk_rgba[right + 3] == 255,
            "Vulkan right pixel mismatch: {:?}",
            &vk_rgba[right..right + 4]
        );

        // Corner pixel (0, 0): opaque black (A=255 forced on XFB blit despite A=0 clear)
        assert_eq!(&vk_rgba[0..4], &[0, 0, 0, 255]);
    }

    #[test]
    fn pipeline_key_point_line_cull_logic_op_and_dst_alpha() {
        let mut bp = BpState::default();
        bp.write_reg(bp::reg::GENMODE, (2 << 14) | (1 << 16)); // cull=Back, 1 ind stage
        bp.write_reg(bp::reg::TEV_COLOR_ENV, 3 << 16); // compare mode
        bp.write_reg(bp::reg::ZCONTROL, 1); // Rgba6Z24
        bp.write_reg(bp::reg::BLENDMODE, (1 << 1) | (1 << 3) | (1 << 4) | (6 << 12)); // LogicOp XOR
        bp.write_reg(bp::reg::CONSTANT_ALPHA, (1 << 8) | 0x40);

        let k_tri = PipelineKey::from_bp_with_prim(&bp, Primitive::Triangles, false);
        assert_eq!(k_tri.cull_mode, 2);
        assert!(k_tri.has_indirect);
        assert!(k_tri.has_tev_compare);
        assert!(k_tri.logic_op_enable);
        assert_eq!(k_tri.logic_mode, 6);
        assert!(k_tri.target_has_alpha);
        assert!(k_tri.dst_alpha_enable);
        assert!(!k_tri.uses_dual_src());

        // Points and lines must disable face culling per Flipper hardware.
        for prim in [Primitive::Points, Primitive::Lines, Primitive::LineStrip] {
            let k = PipelineKey::from_bp_with_prim(&bp, prim, false);
            assert_eq!(k.cull_mode, 0, "expected CullMode::None for {prim:?}");
        }

        // Blend with SrcAlpha + DstAlpha requires dual-source output.
        bp.write_reg(bp::reg::BLENDMODE, 1 | (1 << 3) | (1 << 4) | (4 << 8) | (5 << 5));
        let k_dual = PipelineKey::from_bp_with_prim(&bp, Primitive::Triangles, false);
        assert!(k_dual.uses_dual_src());
    }

    #[test]
    fn texture_cache_tmem_split_rgba8_and_selective_invalidation() {
        let mut cache = TextureCache::new();
        let mut bp = BpState::default();
        let mut mem1 = vec![0u8; 0x8000];

        // Unit 0: TMEM-preloaded split RGBA8 4x4 (AR at even 0x1000, GB at odd 0x2000).
        // SETIMAGE0 = 4x4 RGBA8 (fmt=6), SETIMAGE1 = even=0x1000>>5 | manual(bit21),
        // SETIMAGE2 = odd=0x2000>>5.
        bp.write_reg(0x88, 3 | (3 << 10) | (6 << 20));
        bp.write_reg(0x8C, (0x1000 >> 5) | (1 << 21));
        bp.write_reg(0x90, 0x2000 >> 5);
        for i in 0..16 {
            bp.tmem[0x1000 + i * 2] = 0xAA; // A
            bp.tmem[0x1000 + i * 2 + 1] = 0x11; // R
            bp.tmem[0x2000 + i * 2] = 0x22; // G
            bp.tmem[0x2000 + i * 2 + 1] = 0x33; // B
        }
        let (entry, upd) = cache.resolve_unit(&bp, &mem1, 0).expect("resolve split TMEM RGBA8");
        assert!(upd);
        assert_eq!(&entry.rgba[0..4], &[0x11, 0x22, 0x33, 0xAA]);

        // Unit 1: MEM1 C8 paletted texture at 0x3000.
        bp.write_reg(0x89, 7 | (3 << 10) | (9 << 20)); // 8x4 C8
        bp.write_reg(0x95, 0x3000 >> 5);
        let (_, upd_c8) = cache.resolve_unit(&bp, &mem1, 1).expect("resolve C8");
        assert!(upd_c8);

        // Unit 2: MEM1 RGBA8 texture at 0x4000.
        bp.write_reg(0x8A, 3 | (3 << 10) | (6 << 20)); // 4x4 RGBA8
        bp.write_reg(0x96, 0x4000 >> 5);
        mem1[0x4000] = 0xFF;
        mem1[0x4001] = 0x77;
        let (_, upd_mem) = cache.resolve_unit(&bp, &mem1, 2).expect("resolve MEM1 RGBA8");
        assert!(upd_mem);
        assert_eq!(cache.len(), 3);

        // Selective paletted invalidation keeps both TMEM RGBA8 and MEM1 RGBA8 intact.
        cache.invalidate_paletted();
        assert_eq!(cache.len(), 2);

        // Selective TMEM invalidation removes only the manual_tmem entry.
        cache.invalidate_tmem();
        assert_eq!(cache.len(), 1);

        // Epoch-based O(1) hit via resolve_unit_or_efb, then detects change after bump_epoch.
        let hits_before = cache.hits();
        assert!(matches!(
            cache.resolve_unit_or_efb(&bp, &mem1, 2),
            Some(ResolvedTexture::Decoded(_, false))
        ));
        assert_eq!(cache.hits(), hits_before + 1);
        mem1[0x4001] = 0x99;
        cache.bump_epoch();
        match cache.resolve_unit_or_efb(&bp, &mem1, 2) {
            Some(ResolvedTexture::Decoded(e, true)) => assert_eq!(e.rgba[0], 0x99),
            other => panic!("expected updated decoded entry after bump_epoch, got {other:?}"),
        }
    }

    #[test]
    fn headless_vulkan_gpu_efb_to_tex_alpha_compare_indirect_and_perspective_fog() {
        let Ok(devices) = enumerate_devices() else {
            return;
        };
        if devices.is_empty() {
            return;
        }

        let mem1 = vec![0u8; 0x20_0000];
        let mut fifo = Vec::new();
        let push_cp = |buf: &mut Vec<u8>, sub: u8, val: u32| {
            buf.push(opcode::LOAD_CP_REG);
            buf.push(sub);
            buf.extend_from_slice(&val.to_be_bytes());
        };
        let push_bp = |buf: &mut Vec<u8>, reg: u8, val24: u32| {
            buf.push(opcode::LOAD_BP_REG);
            buf.push(reg);
            buf.push(((val24 >> 16) & 0xFF) as u8);
            buf.push(((val24 >> 8) & 0xFF) as u8);
            buf.push((val24 & 0xFF) as u8);
        };
        let push_xf = |buf: &mut Vec<u8>, base: u16, words: &[u32]| {
            buf.push(opcode::LOAD_XF_REG);
            let hdr = (((words.len() as u32) - 1) << 16) | u32::from(base);
            buf.extend_from_slice(&hdr.to_be_bytes());
            for &w in words {
                buf.extend_from_slice(&w.to_be_bytes());
            }
        };
        let encode_f20 = |v: f32| -> u32 {
            let bits = v.to_bits();
            let sign = (bits >> 31) & 1;
            let exp = (bits >> 23) & 0xFF;
            let mant = (bits >> 12) & 0x7FF;
            (sign << 19) | (exp << 11) | mant
        };

        // XF: 1 color channel, 1 texgen, identity ortho projection
        push_xf(&mut fifo, xf::addr::NUM_CHAN, &[1]);
        push_xf(&mut fifo, xf::addr::COLOR_CHAN_0, &[1]);
        push_xf(&mut fifo, xf::addr::ALPHA_CHAN_0, &[1]);
        push_xf(&mut fifo, xf::addr::NUM_TEX_GENS, &[1]);
        push_xf(&mut fifo, xf::addr::TEX_MTX_INFO, &[5 << 7]);
        push_xf(
            &mut fifo,
            xf::addr::PROJECTION,
            &[
                1.0f32.to_bits(),
                0.0f32.to_bits(),
                1.0f32.to_bits(),
                0.0f32.to_bits(),
                1.0f32.to_bits(),
                0.0f32.to_bits(),
                1,
            ],
        );
        push_cp(&mut fifo, 0x50, (1 << 9) | (1 << 13));
        push_cp(&mut fifo, 0x60, 1);
        push_cp(&mut fifo, 0x70, 1 | (4 << 1) | (5 << 14) | (1 << 21) | (4 << 22));

        let push_col_quad =
            |buf: &mut Vec<u8>, x0: f32, x1: f32, y0: f32, y1: f32, z: f32, rgba: [u8; 4]| {
                buf.push(0x80);
                buf.extend_from_slice(&4u16.to_be_bytes());
                for (p, uv) in [
                    ([x0, y1, z], [0.0f32, 0.0]),
                    ([x1, y1, z], [1.0, 0.0]),
                    ([x1, y0, z], [1.0, 1.0]),
                    ([x0, y0, z], [0.0, 1.0]),
                ] {
                    for f in p {
                        buf.extend_from_slice(&f.to_be_bytes());
                    }
                    buf.extend_from_slice(&rgba);
                    for f in uv {
                        buf.extend_from_slice(&f.to_be_bytes());
                    }
                }
            };

        // Pass 1: Draw translucent RED (R=255, G=0, B=0, A=128) into RGBA6_Z24 EFB and
        // copy to GPU EFB-to-Texture at 0x8000 (RGBA8) with post-clear to solid BLUE.
        push_bp(&mut fifo, bp::reg::ZCONTROL, 1 | (1 << 6)); // Rgba6Z24, early_z = true
        push_bp(&mut fifo, bp::reg::BLENDMODE, (1 << 3) | (1 << 4)); // color+alpha write, no blend
        push_bp(&mut fifo, bp::reg::GENMODE, 1 | (1 << 4));
        push_bp(&mut fifo, bp::reg::TREF, 0);
        push_bp(
            &mut fifo,
            bp::reg::TEV_COLOR_ENV,
            10 | (15 << 4) | (15 << 8) | (15 << 12) | (1 << 19),
        );
        push_bp(
            &mut fifo,
            bp::reg::TEV_ALPHA_ENV,
            (5 << 4) | (7 << 7) | (7 << 10) | (7 << 13) | (1 << 19),
        );
        push_col_quad(&mut fifo, -1.0, 1.0, -1.0, 1.0, -0.5, [255, 0, 0, 128]);

        // EFB-to-Texture copy (copy_to_xfb = 0, format = RGBA8 (6), clear = 1 to blue [0,0,255,255])
        // over the full 640x480 EFB so the cleared blue background covers Pass 2 at (112, 240).
        push_bp(&mut fifo, bp::reg::CLEAR_AR, 255 << 8);
        push_bp(&mut fifo, bp::reg::CLEAR_GB, 255);
        push_bp(&mut fifo, bp::reg::CLEAR_Z, 0x00FF_FFFF);
        push_bp(&mut fifo, bp::reg::EFB_TL, 0);
        push_bp(&mut fifo, bp::reg::EFB_WH, (479 << 10) | 639); // 640x480
        push_bp(&mut fifo, bp::reg::EFB_ADDR, 0x8000 >> 5);
        push_bp(&mut fifo, bp::reg::EFB_STRIDE, (640 * 4 * 4) >> 5);
        push_bp(&mut fifo, bp::reg::TRIGGER_EFB_COPY, (1 << 11) | (6 << 4) | 3);

        // Pass 2 (Left): Sample EFB-to-Texture (640x480 at 0x8000) with SRC_ALPHA / INV_SRC_ALPHA
        // over the cleared BLUE background -> alpha=128 blends red + blue to purple (~128, 0, 128)!
        push_bp(&mut fifo, bp::reg::SU_SSIZE, 639);
        push_bp(&mut fifo, bp::reg::SU_SSIZE + 1, 479);
        push_bp(&mut fifo, 0x88, 639 | (479 << 10) | (6 << 20)); // unit 0: 640x480 RGBA8
        push_bp(&mut fifo, 0x94, 0x8000 >> 5);
        push_bp(&mut fifo, bp::reg::TREF, 1 << 6); // sample unit 0
        push_bp(
            &mut fifo,
            bp::reg::BLENDMODE,
            1 | (1 << 3) | (1 << 4) | (4 << 8) | (5 << 5), // SrcAlpha / InvSrcAlpha
        );
        push_bp(
            &mut fifo,
            bp::reg::TEV_COLOR_ENV,
            8 | (15 << 4) | (15 << 8) | (15 << 12) | (1 << 19),
        );
        push_bp(
            &mut fifo,
            bp::reg::TEV_ALPHA_ENV,
            (4 << 4) | (7 << 7) | (7 << 10) | (7 << 13) | (1 << 19),
        );
        push_col_quad(&mut fifo, -0.9, -0.4, -0.5, 0.5, -0.5, [255, 255, 255, 255]);

        // Pass 3 (Center): TEV Compare Mode (c_bias = 3, R8 >, a=1.0 > b=0.5 -> c=GREEN, d=0).
        // Also tests consecutive draw coalescing (2 adjacent halves with identical state).
        push_bp(&mut fifo, bp::reg::BLENDMODE, (1 << 3) | (1 << 4));
        push_bp(&mut fifo, bp::reg::TREF, 0);
        // a=12(ONE), b=13(HALF), c=10(RASC=green), d=15(ZERO), bias=3(compare), op=0(GT), scale=0(R8)
        push_bp(
            &mut fifo,
            bp::reg::TEV_COLOR_ENV,
            15 | (10 << 4) | (13 << 8) | (12 << 12) | (3 << 16) | (1 << 19),
        );
        push_bp(
            &mut fifo,
            bp::reg::TEV_ALPHA_ENV,
            (5 << 4) | (7 << 7) | (7 << 10) | (7 << 13) | (1 << 19),
        );
        push_col_quad(&mut fifo, -0.25, 0.0, -0.5, 0.5, -0.5, [0, 255, 0, 255]);
        push_col_quad(&mut fifo, 0.0, 0.25, -0.5, 0.5, -0.5, [0, 255, 0, 255]);

        // Pass 4 (Right): Perspective Linear Fog (proj=0, fsel=2) blending BLACK quad halfway
        // toward WHITE fog color (A=0.5, B_mag=0x00800000, B_shift=0, C=0, z=0.5 -> denom=0 -> wait:
        // set B_mag=0x00FF_FFFF, z=0.5=0x7FFFFF -> denom=0x800000, A=0.25 -> ze=0.5!).
        push_bp(&mut fifo, bp::reg::FOG_PARAM_0, encode_f20(0.25));
        push_bp(&mut fifo, bp::reg::FOG_B_MAG, 0x00FF_FFFF);
        push_bp(&mut fifo, bp::reg::FOG_B_EXP, 0);
        push_bp(&mut fifo, bp::reg::FOG_PARAM_3, (2 << 21) | encode_f20(0.0)); // Persp Linear
        push_bp(&mut fifo, bp::reg::FOG_COLOR, 0x00FF_FFFF); // White fog
        push_bp(
            &mut fifo,
            bp::reg::TEV_COLOR_ENV,
            10 | (15 << 4) | (15 << 8) | (15 << 12) | (1 << 19),
        );
        push_col_quad(&mut fifo, 0.4, 0.9, -0.5, 0.5, -0.5, [0, 0, 0, 255]);

        // Final EFB-to-XFB copy with post_clear = 1 (clear to black) to also verify XFB snapshot!
        push_bp(&mut fifo, bp::reg::CLEAR_AR, 0);
        push_bp(&mut fifo, bp::reg::CLEAR_GB, 0);
        push_bp(&mut fifo, bp::reg::EFB_TL, 0);
        push_bp(&mut fifo, bp::reg::EFB_WH, (479 << 10) | 639);
        push_bp(&mut fifo, bp::reg::EFB_ADDR, 0x0001_0000 >> 5);
        push_bp(&mut fifo, bp::reg::EFB_STRIDE, (640 * 2) >> 5);
        push_bp(&mut fifo, bp::reg::COPY_Y_SCALE, 256);
        push_bp(&mut fifo, bp::reg::TRIGGER_EFB_COPY, (1 << 14) | (1 << 11) | 3);

        let mut sw = SoftwareGx::new(GxRenderConfig::default());
        let mut sw_mem1 = mem1.clone();
        sw.submit_fifo_with_mem(&fifo, &mut sw_mem1);
        let mut sw_rgba = Vec::new();
        sw.readout_rgba(&mut sw_rgba);

        let mut vk_gx = shared_test_vk();
        let mut vk_mem1 = mem1;
        vk_gx.submit_fifo_with_mem(&fifo, &mut vk_mem1);
        let mut vk_rgba = Vec::new();
        let (w, h) = vk_gx.readout_rgba(&mut vk_rgba);
        assert_eq!((w, h), (640, 480));

        // Left (x=112, y=240): blended purple (~128, 0, 128) proving EFB-to-Texture kept alpha=128!
        let left = (240 * 640 + 112) * 4;
        assert!(
            (100..=156).contains(&vk_rgba[left])
                && vk_rgba[left + 1] < 20
                && (100..=156).contains(&vk_rgba[left + 2]),
            "EFB-to-Texture alpha blend mismatch: vk={:?} sw={:?}",
            &vk_rgba[left..left + 4],
            &sw_rgba[left..left + 4]
        );

        // Center (x=320, y=240): bright GREEN from TEV Compare Mode (R8 >)
        let center = (240 * 640 + 320) * 4;
        assert!(
            vk_rgba[center] < 20 && vk_rgba[center + 1] > 235 && vk_rgba[center + 2] < 20,
            "TEV compare mismatch: vk={:?} sw={:?}",
            &vk_rgba[center..center + 4],
            &sw_rgba[center..center + 4]
        );

        // Right (x=528, y=240): mid-grey (~128, 128, 128) from Perspective Fog matching SoftwareGx!
        let right = (240 * 640 + 528) * 4;
        assert!(
            (105..=150).contains(&vk_rgba[right])
                && (105..=150).contains(&vk_rgba[right + 1])
                && (105..=150).contains(&vk_rgba[right + 2]),
            "Perspective fog mismatch: vk={:?} sw={:?}",
            &vk_rgba[right..right + 4],
            &sw_rgba[right..right + 4]
        );
        assert!(
            vk_rgba[right].abs_diff(sw_rgba[right]) <= 6,
            "Vulkan vs SoftwareGx perspective fog delta too large: vk={:?} sw={:?}",
            &vk_rgba[right..right + 4],
            &sw_rgba[right..right + 4]
        );

        // Verify PresentShared after post_clear still serves the preserved XFB snapshot cleanly.
        #[cfg(unix)]
        if vk_gx.info.supports_sharing {
            let shared = vk_gx.present_shared(640, 480, vec![]).expect("present_shared failed");
            let present = shared.expect("expected shared frame from preserved XFB snapshot");
            assert_eq!(present.frame.size, (640, 480));
        }
    }

    #[cfg(unix)]
    #[test]
    fn headless_vulkan_present_shared_preserves_xfb_snapshot_with_trailing_draws() {
        let Ok(devices) = enumerate_devices() else {
            return;
        };
        if devices.is_empty() {
            return;
        }
        let Ok(mut vk_gx) = VulkanGxBackend::new(GxRenderConfig::default()) else {
            return;
        };
        if !vk_gx.info.supports_sharing {
            return;
        }
        vk_gx.set_use_specialized_pipelines(true);
        vk_gx.set_async_pipeline_compile(false);
        vk_gx.set_efb_copy_to_ram(false);
        let push_bp = |buf: &mut Vec<u8>, reg: u8, val: u32| {
            buf.push(opcode::LOAD_BP_REG);
            buf.extend_from_slice(&((u32::from(reg) << 24) | (val & 0x00FF_FFFF)).to_be_bytes());
        };
        let push_cp = |buf: &mut Vec<u8>, reg: u8, val: u32| {
            buf.push(opcode::LOAD_CP_REG);
            buf.push(reg);
            buf.extend_from_slice(&val.to_be_bytes());
        };
        let push_xf = |buf: &mut Vec<u8>, addr: u16, words: &[u32]| {
            buf.push(opcode::LOAD_XF_REG);
            let hdr = (((words.len() - 1) as u32) << 16) | u32::from(addr);
            buf.extend_from_slice(&hdr.to_be_bytes());
            for &w in words {
                buf.extend_from_slice(&w.to_be_bytes());
            }
        };

        let mut mem1 = vec![0u8; 0x0020_0000];
        let mut fifo = Vec::new();
        // Configure solid vertex-color quad pipeline with color+alpha write, ortho projection.
        push_xf(&mut fifo, xf::addr::NUM_CHAN, &[1]);
        push_xf(&mut fifo, xf::addr::COLOR_CHAN_0, &[1]);
        push_xf(&mut fifo, xf::addr::ALPHA_CHAN_0, &[1]);
        push_xf(&mut fifo, xf::addr::NUM_TEX_GENS, &[0]);
        push_xf(
            &mut fifo,
            xf::addr::PROJECTION,
            &[
                1.0f32.to_bits(),
                0.0f32.to_bits(),
                1.0f32.to_bits(),
                0.0f32.to_bits(),
                1.0f32.to_bits(),
                0.0f32.to_bits(),
                1,
            ],
        );
        push_xf(
            &mut fifo,
            0,
            &[
                1.0f32.to_bits(),
                0.0f32.to_bits(),
                0.0f32.to_bits(),
                0.0f32.to_bits(),
                0.0f32.to_bits(),
                1.0f32.to_bits(),
                0.0f32.to_bits(),
                0.0f32.to_bits(),
                0.0f32.to_bits(),
                0.0f32.to_bits(),
                1.0f32.to_bits(),
                0.0f32.to_bits(),
            ],
        );
        push_xf(
            &mut fifo,
            xf::addr::VIEWPORT,
            &[
                320.0f32.to_bits(),
                (-240.0f32).to_bits(),
                16_777_215.0f32.to_bits(),
                (320.0f32 + 342.0).to_bits(),
                (240.0f32 + 342.0).to_bits(),
                16_777_215.0f32.to_bits(),
            ],
        );
        push_cp(&mut fifo, 0x50, (1 << 9) | (1 << 13)); // POS + COL0 direct
        push_cp(&mut fifo, 0x60, 0); // MATIDX
        push_cp(&mut fifo, 0x70, 1 | (4 << 1) | (5 << 14)); // F32 XYZ + RGBA8
        push_bp(&mut fifo, bp::reg::GENMODE, 1 << 4); // 1 color chan, 1 TEV stage
        push_bp(&mut fifo, bp::reg::ZCONTROL, 1 | (1 << 6)); // Rgba6Z24
        push_bp(&mut fifo, bp::reg::BLENDMODE, (1 << 3) | (1 << 4));
        push_bp(&mut fifo, bp::reg::ZMODE, 0);
        push_bp(
            &mut fifo,
            bp::reg::TEV_COLOR_ENV,
            10 | (15 << 4) | (15 << 8) | (15 << 12) | (1 << 19),
        );
        push_bp(
            &mut fifo,
            bp::reg::TEV_ALPHA_ENV,
            (5 << 4) | (7 << 7) | (7 << 10) | (7 << 13) | (1 << 19),
        );
        push_bp(&mut fifo, bp::reg::SCISSOR_TL, 342 | (342 << 12));
        push_bp(&mut fifo, bp::reg::SCISSOR_BR, (342 + 639) | ((342 + 479) << 12));
        push_bp(&mut fifo, bp::reg::SCISSOR_OFFSET, 171 | (171 << 10));
        push_bp(&mut fifo, bp::reg::CLEAR_AR, 0);
        push_bp(&mut fifo, bp::reg::CLEAR_GB, 0);
        push_bp(&mut fifo, bp::reg::EFB_TL, 0);
        push_bp(&mut fifo, bp::reg::EFB_WH, 639 | (479 << 10));
        push_bp(&mut fifo, bp::reg::EFB_ADDR, 0x0001_0000 >> 5);
        push_bp(&mut fifo, bp::reg::EFB_STRIDE, (640 * 2) >> 5);
        push_bp(&mut fifo, bp::reg::COPY_Y_SCALE, 256);

        let push_full_quad = |buf: &mut Vec<u8>, rgba: [u8; 4]| {
            buf.push(0x80); // DRAW_QUADS
            buf.extend_from_slice(&4u16.to_be_bytes());
            for (x, y) in [(-1.0f32, 1.0f32), (1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)] {
                for c in [x, y, -0.5] {
                    buf.extend_from_slice(&c.to_be_bytes());
                }
                buf.extend_from_slice(&rgba);
            }
        };

        // Frame 1: draw RED, copy EFB -> XFB with clear-to-black, then immediately queue
        // trailing BLUE next-frame draws before vblank (the exact 30 FPS race that caused
        // shaking/back-and-forth jumps in Super Mario Sunshine and other titles).
        push_full_quad(&mut fifo, [240, 20, 20, 255]);
        push_bp(&mut fifo, bp::reg::TRIGGER_EFB_COPY, (1 << 14) | (1 << 11));
        push_full_quad(&mut fifo, [20, 40, 240, 255]);
        vk_gx.submit_fifo_with_mem(&fifo, &mut mem1);

        let p1 = vk_gx
            .present_shared(640, 480, vec![])
            .expect("present_shared 1 failed")
            .expect("expected shared slot 1");
        let rgba1 = vk_gx
            .readback_shared_slot(p1.frame.id, 640, 480)
            .expect("readback_shared_slot 1 failed");
        let mid = (240 * 640 + 320) * 4;
        assert!(
            rgba1[mid] > 200 && rgba1[mid + 2] < 50,
            "vblank 1 must present completed RED XFB snapshot, not trailing BLUE draws: {:?}",
            &rgba1[mid..mid + 4]
        );

        // Idle vblank 2 (empty batch): must continue holding RED snapshot.
        let p2 = vk_gx
            .present_shared(640, 480, vec![p1.frame.id])
            .expect("present_shared 2 failed")
            .expect("expected shared slot 2");
        let rgba2 = vk_gx
            .readback_shared_slot(p2.frame.id, 640, 480)
            .expect("readback_shared_slot 2 failed");
        assert!(
            rgba2[mid] > 200 && rgba2[mid + 2] < 50,
            "idle vblank 2 must hold RED XFB snapshot: {:?}",
            &rgba2[mid..mid + 4]
        );

        // Now trigger XFB copy with zero new draws (now on steady-state `has_xfb_snapshot` path),
        // queue trailing GREEN draws before vblank 3, and verify `present_shared` shows BLUE
        // (preserving the earlier trailing BLUE draws, NOT jumping ahead to GREEN).
        let mut copy_and_green = Vec::new();
        push_bp(&mut copy_and_green, bp::reg::TRIGGER_EFB_COPY, (1 << 14) | (1 << 11));
        push_full_quad(&mut copy_and_green, [20, 240, 40, 255]);
        vk_gx.submit_fifo_with_mem(&copy_and_green, &mut mem1);

        let p3 = vk_gx
            .present_shared(640, 480, vec![])
            .expect("present_shared 3 failed")
            .expect("expected shared slot 3");
        let rgba3 = vk_gx
            .readback_shared_slot(p3.frame.id, 640, 480)
            .expect("readback_shared_slot 3 failed");
        assert!(
            rgba3[mid + 1] < 60 && rgba3[mid + 2] > 200,
            "steady-state vblank 3 must present completed BLUE snapshot, not trailing GREEN: {:?}",
            &rgba3[mid..mid + 4]
        );

        let p4 = vk_gx
            .present_shared(640, 480, vec![])
            .expect("present_shared 4 failed")
            .expect("expected shared slot 4");
        let rgba4 = vk_gx
            .readback_shared_slot(p4.frame.id, 640, 480)
            .expect("readback_shared_slot 4 failed");
        assert!(
            rgba4[mid + 1] < 60 && rgba4[mid + 2] > 200,
            "steady-state idle vblank 4 must hold BLUE snapshot: {:?}",
            &rgba4[mid..mid + 4]
        );

        // Final XFB copy with zero new draws must contain the preserved trailing GREEN draws.
        let mut copy_only = Vec::new();
        push_bp(&mut copy_only, bp::reg::TRIGGER_EFB_COPY, (1 << 14) | (1 << 11));
        vk_gx.submit_fifo_with_mem(&copy_only, &mut mem1);
        let mut final_rgba = Vec::new();
        let (fw, fh) = vk_gx.readout_rgba(&mut final_rgba);
        assert_eq!((fw, fh), (640, 480));
        assert!(
            final_rgba[mid + 1] > 200 && final_rgba[mid + 2] < 60,
            "trailing GREEN draws must be preserved for the next XFB copy: {:?}",
            &final_rgba[mid..mid + 4]
        );
    }

    #[test]
    fn headless_vulkan_gpu_xf_lighting_dual_tex_points_and_coalescing() {
        let Ok(devices) = enumerate_devices() else {
            return;
        };
        if devices.is_empty() {
            return;
        }

        let mut mem1 = vec![0u8; 0x20_0000];
        // 4x4 RGBA8 checkerboard texture at 0x4000:
        // top half (y=0..2): RED, bottom half (y=2..4): GREEN.
        for y in 0..4usize {
            for x in 0..4usize {
                let idx = (y * 4 + x) * 2;
                let is_green = y >= 2;
                mem1[0x4000 + idx] = 255; // A
                mem1[0x4000 + idx + 1] = if is_green { 0 } else { 255 }; // R
                mem1[0x4000 + 32 + idx] = if is_green { 255 } else { 0 }; // G
                mem1[0x4000 + 32 + idx + 1] = 0; // B
            }
        }

        let mut fifo = Vec::new();
        let push_cp = |buf: &mut Vec<u8>, sub: u8, val: u32| {
            buf.push(opcode::LOAD_CP_REG);
            buf.push(sub);
            buf.extend_from_slice(&val.to_be_bytes());
        };
        let push_bp = |buf: &mut Vec<u8>, reg: u8, val24: u32| {
            buf.push(opcode::LOAD_BP_REG);
            buf.push(reg);
            buf.push(((val24 >> 16) & 0xFF) as u8);
            buf.push(((val24 >> 8) & 0xFF) as u8);
            buf.push((val24 & 0xFF) as u8);
        };
        let push_xf = |buf: &mut Vec<u8>, base: u16, words: &[u32]| {
            buf.push(opcode::LOAD_XF_REG);
            let hdr = (((words.len() as u32) - 1) << 16) | u32::from(base);
            buf.extend_from_slice(&hdr.to_be_bytes());
            for &w in words {
                buf.extend_from_slice(&w.to_be_bytes());
            }
        };

        // Load two position matrices:
        // Slot 0 (idx 0): translate (-0.5, 0.0, 0.0)
        // Slot 1 (idx 3 -> offset 12): translate (+0.5, 0.0, 0.0)
        let mtx_left: [u32; 12] = [
            1.0f32.to_bits(),
            0.0f32.to_bits(),
            0.0f32.to_bits(),
            (-0.5f32).to_bits(),
            0.0f32.to_bits(),
            1.0f32.to_bits(),
            0.0f32.to_bits(),
            0.0f32.to_bits(),
            0.0f32.to_bits(),
            0.0f32.to_bits(),
            1.0f32.to_bits(),
            0.0f32.to_bits(),
        ];
        let mtx_right: [u32; 12] = [
            1.0f32.to_bits(),
            0.0f32.to_bits(),
            0.0f32.to_bits(),
            0.5f32.to_bits(),
            0.0f32.to_bits(),
            1.0f32.to_bits(),
            0.0f32.to_bits(),
            0.0f32.to_bits(),
            0.0f32.to_bits(),
            0.0f32.to_bits(),
            1.0f32.to_bits(),
            0.0f32.to_bits(),
        ];
        push_xf(&mut fifo, 0x0000, &mtx_left);
        push_xf(&mut fifo, 0x000C, &mtx_right);
        // Load identity normal matrices for slots 3 (0x0409) and 6 (0x0412) too.
        let nrm_ident: [u32; 9] = [
            1.0f32.to_bits(),
            0.0f32.to_bits(),
            0.0f32.to_bits(),
            0.0f32.to_bits(),
            1.0f32.to_bits(),
            0.0f32.to_bits(),
            0.0f32.to_bits(),
            0.0f32.to_bits(),
            1.0f32.to_bits(),
        ];
        push_xf(&mut fifo, 0x0409, &nrm_ident);
        push_xf(&mut fifo, 0x0412, &nrm_ident);

        // Dual-texgen post-matrix 0 (XF 0x0500): translate T by +0.75 so input UV (0.25, 0.0)
        // maps into the bottom GREEN half of the checkerboard texture!
        let post_mtx: [u32; 12] = [
            1.0f32.to_bits(),
            0.0f32.to_bits(),
            0.0f32.to_bits(),
            0.0f32.to_bits(),
            0.0f32.to_bits(),
            1.0f32.to_bits(),
            0.0f32.to_bits(),
            0.75f32.to_bits(),
            0.0f32.to_bits(),
            0.0f32.to_bits(),
            1.0f32.to_bits(),
            0.0f32.to_bits(),
        ];
        push_xf(&mut fifo, 0x0500, &post_mtx);

        // XF lighting: 1 color channel, material=register(0xFF8040FF), ambient=0,
        // light 0 white at (0, 0, 10), diffuse=Clamp(2), attn=Dir(2).
        push_xf(&mut fifo, xf::addr::NUM_CHAN, &[1]);
        push_xf(&mut fifo, xf::addr::MAT_COLOR_0, &[0xFF80_40FF]);
        push_xf(&mut fifo, xf::addr::AMB_COLOR_0, &[0x0000_00FF]);
        push_xf(&mut fifo, xf::addr::COLOR_CHAN_0, &[(1 << 1) | (1 << 2) | (2 << 7) | (2 << 9)]);
        push_xf(&mut fifo, xf::addr::ALPHA_CHAN_0, &[0]);
        push_xf(&mut fifo, xf::addr::LIGHTS + 3, &[0xFFFF_FFFF]);
        push_xf(
            &mut fifo,
            xf::addr::LIGHTS + 10,
            &[0.0f32.to_bits(), 0.0f32.to_bits(), 10.0f32.to_bits()],
        );
        push_xf(&mut fifo, xf::addr::NUM_TEX_GENS, &[1]);
        push_xf(&mut fifo, xf::addr::DUAL_TEX, &[1]);
        push_xf(&mut fifo, xf::addr::TEX_MTX_INFO, &[5 << 7]); // Regular ST from Tex0
        push_xf(&mut fifo, xf::addr::POST_MTX_INFO, &[0]); // post_mtx idx 0
        push_xf(
            &mut fifo,
            xf::addr::PROJECTION,
            &[
                1.0f32.to_bits(),
                0.0f32.to_bits(),
                1.0f32.to_bits(),
                0.0f32.to_bits(),
                1.0f32.to_bits(),
                0.0f32.to_bits(),
                1,
            ],
        );

        // BP: TEV stage 0 multiplies TexColor * RasColor (left/right quads)
        push_bp(&mut fifo, bp::reg::GENMODE, 1 | (1 << 4));
        push_bp(&mut fifo, bp::reg::SU_SSIZE, 3);
        push_bp(&mut fifo, bp::reg::SU_SSIZE + 1, 3);
        push_bp(&mut fifo, 0x88, 3 | (3 << 10) | (6 << 20)); // unit 0: 4x4 RGBA8
        push_bp(&mut fifo, 0x94, 0x4000 >> 5);
        push_bp(&mut fifo, bp::reg::TREF, 1 << 6);
        // a=ZERO(15), b=TEXC(8), c=RASC(10), d=ZERO(15), clamp=1
        push_bp(
            &mut fifo,
            bp::reg::TEV_COLOR_ENV,
            15 | (10 << 4) | (8 << 8) | (15 << 12) | (1 << 19),
        );
        push_bp(
            &mut fifo,
            bp::reg::TEV_ALPHA_ENV,
            (5 << 4) | (7 << 7) | (7 << 10) | (7 << 13) | (1 << 19),
        );

        // CP: PosMatIdx + Pos XYZ F32 + Normal F32 + Tex0 ST F32
        push_cp(&mut fifo, 0x50, 1 | (1 << 9) | (1 << 11));
        push_cp(&mut fifo, 0x60, 1);
        push_cp(&mut fifo, 0x70, 1 | (4 << 1) | (4 << 10) | (1 << 21) | (4 << 22));

        let push_lit_quad = |buf: &mut Vec<u8>, pos_mtx: u8| {
            buf.push(0x80); // GX_DRAW_QUADS
            buf.extend_from_slice(&4u16.to_be_bytes());
            for p in [[-0.2f32, 0.2, -0.5], [-0.2, -0.2, -0.5], [0.2, -0.2, -0.5], [0.2, 0.2, -0.5]]
            {
                buf.push(pos_mtx);
                for f in p {
                    buf.extend_from_slice(&f.to_be_bytes());
                }
                for f in [0.0f32, 0.0, 1.0] {
                    buf.extend_from_slice(&f.to_be_bytes());
                }
                // Input UV (0.25, 0.0) -> dual-tex post-matrix shifts T to 0.75 (GREEN half)
                for f in [0.25f32, 0.0] {
                    buf.extend_from_slice(&f.to_be_bytes());
                }
            }
        };

        // Draw 1 (left, pos_mtx=0) + XF pos_matrix write + Draw 2 (right, pos_mtx=3):
        // Both share identical BP state so unified XfPool must coalesce them into ONE GpuDrawCall!
        push_lit_quad(&mut fifo, 0);
        // Mutate an unused pos_matrix slot (offset 24) to force xf.generation bump between draws.
        push_xf(&mut fifo, 0x0018, &[1.0f32.to_bits()]);
        push_lit_quad(&mut fifo, 3);

        // First submit ONLY the two coalesced quads to VulkanGxBackend and verify active_batch.draws.len() == 1!
        let mut vk_gx = shared_test_vk();
        let mut vk_mem1 = mem1.clone();
        vk_gx.submit_fifo_with_mem(&fifo, &mut vk_mem1);
        assert_eq!(
            vk_gx.active_batch.as_ref().expect("active batch").draws.len(),
            1,
            "expected consecutive draws across XF pos_matrix writes to coalesce into 1 GpuDrawCall"
        );

        // Now add a white Point sprite at screen center (320, 240) and EFB-to-XFB copy.
        let mut fifo_tail = Vec::new();
        push_xf(&mut fifo_tail, xf::addr::MAT_COLOR_0, &[0xFFFF_FFFF]);
        push_bp(&mut fifo_tail, bp::reg::TREF, 0);
        push_bp(
            &mut fifo_tail,
            bp::reg::TEV_COLOR_ENV,
            10 | (15 << 4) | (15 << 8) | (15 << 12) | (1 << 19),
        );
        push_bp(&mut fifo_tail, bp::reg::LINE_PT_WIDTH, (48 << 8) | 12); // 8px point sprite
        // Use identity pos_matrix slot 6 (offset 24): put identity at offset 24
        push_xf(
            &mut fifo_tail,
            0x0018,
            &[
                1.0f32.to_bits(),
                0.0f32.to_bits(),
                0.0f32.to_bits(),
                0.0f32.to_bits(),
                0.0f32.to_bits(),
                1.0f32.to_bits(),
                0.0f32.to_bits(),
                0.0f32.to_bits(),
                0.0f32.to_bits(),
                0.0f32.to_bits(),
                1.0f32.to_bits(),
                0.0f32.to_bits(),
            ],
        );
        fifo_tail.push(0xB8); // GX_DRAW_POINTS
        fifo_tail.extend_from_slice(&1u16.to_be_bytes());
        fifo_tail.push(6); // PosMatIdx = 6 (identity at offset 24)
        for f in [0.0f32, 0.0, -0.5] {
            fifo_tail.extend_from_slice(&f.to_be_bytes());
        }
        for f in [0.0f32, 0.0, 1.0] {
            fifo_tail.extend_from_slice(&f.to_be_bytes());
        }
        for f in [0.0f32, 0.0] {
            fifo_tail.extend_from_slice(&f.to_be_bytes());
        }

        push_bp(&mut fifo_tail, bp::reg::EFB_TL, 0);
        push_bp(&mut fifo_tail, bp::reg::EFB_WH, (479 << 10) | 639);
        push_bp(&mut fifo_tail, bp::reg::EFB_ADDR, 0x0001_0000 >> 5);
        push_bp(&mut fifo_tail, bp::reg::EFB_STRIDE, (640 * 2) >> 5);
        push_bp(&mut fifo_tail, bp::reg::COPY_Y_SCALE, 256);
        push_bp(&mut fifo_tail, bp::reg::TRIGGER_EFB_COPY, (1 << 14) | 3);

        vk_gx.submit_fifo_with_mem(&fifo_tail, &mut vk_mem1);
        let mut vk_rgba = Vec::new();
        let (w, h) = vk_gx.readout_rgba(&mut vk_rgba);
        assert_eq!((w, h), (640, 480));

        // Compare pixel-for-pixel against SoftwareGx!
        let mut sw = SoftwareGx::new(GxRenderConfig::default());
        let mut sw_mem1 = mem1;
        sw.submit_fifo_with_mem(&fifo, &mut sw_mem1);
        sw.submit_fifo_with_mem(&fifo_tail, &mut sw_mem1);
        let mut sw_rgba = Vec::new();
        sw.readout_rgba(&mut sw_rgba);

        // Left (160, 240) and Right (480, 240): GREEN texture (0, 255, 0) * lit material (255, 128, 64)
        // = (0, ~128, 0) proving PosMatIdx + GPU XF lighting + Dual-Tex post-matrix all match SoftwareGx!
        for (label, x) in [("left", 160usize), ("right", 480usize)] {
            let p = (240 * 640 + x) * 4;
            assert!(
                sw_rgba[p] < 10 && (115..=140).contains(&sw_rgba[p + 1]) && sw_rgba[p + 2] < 10,
                "SoftwareGx {label} lit+dual-tex pixel unexpected: {:?}",
                &sw_rgba[p..p + 4]
            );
            assert!(
                vk_rgba[p] < 10
                    && vk_rgba[p + 1].abs_diff(sw_rgba[p + 1]) <= 4
                    && vk_rgba[p + 2] < 10,
                "Vulkan {label} GPU-XF parity mismatch: vk={:?} sw={:?}",
                &vk_rgba[p..p + 4],
                &sw_rgba[p..p + 4]
            );
        }

        // Center (320, 240): white 8px point sprite expanded in GPU-XF vertex shader!
        let center = (240 * 640 + 320) * 4;
        assert!(
            vk_rgba[center] > 240 && vk_rgba[center + 1] > 240 && vk_rgba[center + 2] > 240,
            "Vulkan point sprite mismatch: vk={:?} sw={:?}",
            &vk_rgba[center..center + 4],
            &sw_rgba[center..center + 4]
        );
    }

    #[test]
    fn headless_vulkan_efb_peek_z24_tev_11bit_konst_mem1_and_pe_bbox() {
        let Ok(devices) = enumerate_devices() else {
            return;
        };
        if devices.is_empty() {
            return;
        }

        let mut vk_gx = shared_test_vk();
        let mut mem1 = vec![0u8; 0x20_0000];

        let push_cp = |buf: &mut Vec<u8>, sub: u8, val: u32| {
            buf.push(opcode::LOAD_CP_REG);
            buf.push(sub);
            buf.extend_from_slice(&val.to_be_bytes());
        };
        let push_bp = |buf: &mut Vec<u8>, reg: u8, val24: u32| {
            buf.push(opcode::LOAD_BP_REG);
            buf.push(reg);
            buf.push(((val24 >> 16) & 0xFF) as u8);
            buf.push(((val24 >> 8) & 0xFF) as u8);
            buf.push((val24 & 0xFF) as u8);
        };
        let push_xf = |buf: &mut Vec<u8>, base: u16, words: &[u32]| {
            buf.push(opcode::LOAD_XF_REG);
            let hdr = (((words.len() as u32) - 1) << 16) | u32::from(base);
            buf.extend_from_slice(&hdr.to_be_bytes());
            for &w in words {
                buf.extend_from_slice(&w.to_be_bytes());
            }
        };
        let push_tev_reg = |buf: &mut Vec<u8>, idx: u8, is_konst: bool, rgba: [i16; 4]| {
            let kbit = if is_konst { 1u32 << 23 } else { 0 };
            let ra = kbit | (((rgba[3] as u32) & 0x7FF) << 12) | ((rgba[0] as u32) & 0x7FF);
            let bg = kbit | (((rgba[1] as u32) & 0x7FF) << 12) | ((rgba[2] as u32) & 0x7FF);
            push_bp(buf, 0xE0 + idx * 2, ra);
            push_bp(buf, 0xE1 + idx * 2, bg);
        };
        let pack_tev_color = |a: u32, b: u32, c: u32, d: u32, bias: u32, clamp: u32| -> u32 {
            (d & 0xF)
                | ((c & 0xF) << 4)
                | ((b & 0xF) << 8)
                | ((a & 0xF) << 12)
                | ((bias & 3) << 16)
                | ((clamp & 1) << 19)
        };
        let pack_tev_alpha = |a: u32, b: u32, c: u32, d: u32, clamp: u32| -> u32 {
            ((d & 7) << 4)
                | ((c & 7) << 7)
                | ((b & 7) << 10)
                | ((a & 7) << 13)
                | ((clamp & 1) << 19)
        };
        let push_quad =
            |buf: &mut Vec<u8>, x0: f32, y0: f32, x1: f32, y1: f32, z: f32, rgba: [u8; 4]| {
                buf.push(0x80); // GX_DRAW_QUADS
                buf.extend_from_slice(&4u16.to_be_bytes());
                for p in [[x0, y1, z], [x1, y1, z], [x1, y0, z], [x0, y0, z]] {
                    for f in p {
                        buf.extend_from_slice(&f.to_be_bytes());
                    }
                    buf.extend_from_slice(&rgba);
                }
            };
        let copy_and_read_rgba8 =
            |vk: &mut VulkanGxBackend, mem: &mut [u8], x: usize, y: usize| -> [u8; 4] {
                let mut copy = Vec::new();
                let tex_addr = 0x0002_0000usize;
                push_bp(&mut copy, bp::reg::EFB_TL, 0);
                push_bp(&mut copy, bp::reg::EFB_WH, (63 << 10) | 63);
                push_bp(&mut copy, bp::reg::EFB_STRIDE, (64 / 4) * 2);
                push_bp(&mut copy, bp::reg::EFB_ADDR, (tex_addr as u32) >> 5);
                push_bp(&mut copy, bp::reg::TRIGGER_EFB_COPY, 6 << 4); // RGBA8 EFB-to-Texture
                vk.submit_fifo_with_mem(&copy, mem);

                let tile_base = tex_addr + ((y >> 2) * 16 + (x >> 2)) * 64;
                let idx = ((y & 3) << 2) | (x & 3);
                let a = mem[tile_base + idx * 2];
                let r = mem[tile_base + idx * 2 + 1];
                let g = mem[tile_base + 32 + idx * 2];
                let b = mem[tile_base + 32 + idx * 2 + 1];
                [r, g, b, a]
            };

        // Init 64x64 ortho pipeline matching tools/hwtests/gx_tev_efb.c.
        let mut init = Vec::new();
        push_xf(
            &mut init,
            xf::addr::PROJECTION,
            &[
                1.0f32.to_bits(),
                0.0f32.to_bits(),
                1.0f32.to_bits(),
                0.0f32.to_bits(),
                (-1.0f32).to_bits(),
                0.0f32.to_bits(),
                1,
            ],
        );
        push_xf(
            &mut init,
            xf::addr::VIEWPORT,
            &[
                32.0f32.to_bits(),
                (-32.0f32).to_bits(),
                16_777_215.0f32.to_bits(),
                (342.0f32 + 32.0).to_bits(),
                (342.0f32 + 32.0).to_bits(),
                16_777_215.0f32.to_bits(),
            ],
        );
        push_xf(&mut init, xf::addr::NUM_CHAN, &[1]);
        push_xf(&mut init, xf::addr::COLOR_CHAN_0, &[1]);
        push_xf(&mut init, xf::addr::ALPHA_CHAN_0, &[1]);
        push_cp(&mut init, 0x50, (1 << 9) | (1 << 13));
        push_cp(&mut init, 0x60, 0);
        push_cp(&mut init, 0x70, 1 | (4 << 1) | (1 << 13) | (5 << 14) | (1 << 30));
        push_bp(&mut init, bp::reg::SCISSOR_TL, (342 << 12) | 342);
        push_bp(&mut init, bp::reg::SCISSOR_BR, ((342 + 63) << 12) | (342 + 63));
        push_bp(&mut init, bp::reg::SCISSOR_OFFSET, (171 << 10) | 171);
        push_bp(&mut init, bp::reg::ZCONTROL, 0);
        push_bp(&mut init, bp::reg::ZMODE, 1 | (7 << 1) | (1 << 4));
        push_bp(&mut init, bp::reg::BLENDMODE, (1 << 3) | (1 << 4));
        push_bp(&mut init, bp::reg::ALPHA_COMPARE, (7 << 16) | (7 << 19) | (1 << 22));
        push_bp(&mut init, bp::reg::TREF, 0);
        vk_gx.submit_fifo_with_mem(&init, &mut mem1);

        // 1. EFB CPU poke/peek + PE_ALPHAREAD + GPU-drawn Z24 depth peek & color peek.
        vk_gx.write_pe_mmio16(pe::pe_reg::ALPHACONF, (1 << 3) | (1 << 4));
        let col_10_12 = 0xC800_0000 | (12 << 12) | (10 << 2);
        let z_10_12 = 0xC840_0000 | (12 << 12) | (10 << 2);
        vk_gx.write_efb32(col_10_12, 0x5512_3456);
        vk_gx.write_efb32(z_10_12, 0x00AB_CDE0);
        vk_gx.write_pe_mmio16(pe::pe_reg::ALPHAREAD, 0);
        assert_eq!(vk_gx.read_efb32(col_10_12), 0x0012_3456);
        vk_gx.write_pe_mmio16(pe::pe_reg::ALPHAREAD, 1);
        assert_eq!(vk_gx.read_efb32(col_10_12), 0xFF12_3456);
        assert_eq!(vk_gx.read_efb32(z_10_12), 0x00AB_CDE0);

        let mut draw_z = Vec::new();
        push_bp(&mut draw_z, bp::reg::GENMODE, 1 << 4);
        push_bp(&mut draw_z, bp::reg::TEV_COLOR_ENV, pack_tev_color(15, 15, 15, 10, 0, 1));
        push_bp(&mut draw_z, bp::reg::TEV_ALPHA_ENV, pack_tev_alpha(7, 7, 7, 5, 1));
        push_quad(&mut draw_z, -1.0, -1.0, 1.0, 1.0, 0.25, [0x33, 0x66, 0x99, 0xFF]);
        vk_gx.submit_fifo_with_mem(&draw_z, &mut mem1);

        let z_drawn = vk_gx.read_efb32(0xC840_0000 | (32 << 12) | (32 << 2));
        assert!(
            (0x00BF_FFFE..=0x00C0_0000).contains(&z_drawn),
            "expected GPU Z24 peek ~0xBFFFFF, got {z_drawn:#08X}"
        );
        let c_drawn = vk_gx.read_efb32(0xC800_0000 | (32 << 12) | (32 << 2));
        assert_eq!(c_drawn, 0xFF33_6699);

        // 2. TEV 11-bit signed unclamped math (-200 + 150 = -50; + 180 = 130) + R8_GT compare -> MEM1.
        let mut tev11 = Vec::new();
        push_tev_reg(&mut tev11, 1, false, [-200, -100, -50, 0]);
        push_tev_reg(&mut tev11, 2, false, [180, 140, 90, 255]);
        push_tev_reg(&mut tev11, 3, false, [150, 120, 60, 255]);
        push_bp(&mut tev11, bp::reg::GENMODE, (1 << 4) | (1 << 10)); // 2 stages
        push_bp(&mut tev11, bp::reg::TEV_COLOR_ENV, pack_tev_color(6, 15, 15, 2, 0, 0));
        push_bp(&mut tev11, bp::reg::TEV_ALPHA_ENV, pack_tev_alpha(7, 7, 7, 7, 1));
        push_bp(&mut tev11, bp::reg::TEV_COLOR_ENV + 2, pack_tev_color(4, 15, 15, 0, 0, 1));
        push_bp(&mut tev11, bp::reg::TEV_ALPHA_ENV + 2, pack_tev_alpha(7, 7, 7, 7, 1));
        push_quad(&mut tev11, -1.0, -1.0, 1.0, 1.0, 0.5, [255, 255, 255, 255]);
        vk_gx.submit_fifo_with_mem(&tev11, &mut mem1);
        let px11 = copy_and_read_rgba8(&mut vk_gx, &mut mem1, 32, 32);
        assert_eq!(&px11[0..3], &[130, 160, 100], "11-bit signed TEV MEM1 mismatch: {px11:?}");

        // Compare R8_GT: 120 > 100 -> (77, 88, 99), then 100 > 120 -> (0, 0, 0).
        let mut cmp_t = Vec::new();
        push_tev_reg(&mut cmp_t, 1, false, [120, 0, 0, 0]);
        push_tev_reg(&mut cmp_t, 2, false, [100, 0, 0, 0]);
        push_tev_reg(&mut cmp_t, 3, false, [77, 88, 99, 255]);
        push_bp(&mut cmp_t, bp::reg::GENMODE, 1 << 4);
        push_bp(&mut cmp_t, bp::reg::TEV_COLOR_ENV, pack_tev_color(2, 4, 6, 15, 3, 1));
        push_quad(&mut cmp_t, -1.0, -1.0, 1.0, 1.0, 0.5, [255, 255, 255, 255]);
        vk_gx.submit_fifo_with_mem(&cmp_t, &mut mem1);
        assert_eq!(&copy_and_read_rgba8(&mut vk_gx, &mut mem1, 32, 32)[0..3], &[77, 88, 99]);

        let mut cmp_f = Vec::new();
        push_bp(&mut cmp_f, bp::reg::TEV_COLOR_ENV, pack_tev_color(4, 2, 6, 15, 3, 1));
        push_quad(&mut cmp_f, -1.0, -1.0, 1.0, 1.0, 0.5, [255, 255, 255, 255]);
        vk_gx.submit_fifo_with_mem(&cmp_f, &mut mem1);
        assert_eq!(&copy_and_read_rgba8(&mut vk_gx, &mut mem1, 32, 32)[0..3], &[0, 0, 0]);

        // 3. TEV Konst selectors -> MEM1 readback.
        let mut k_setup = Vec::new();
        push_tev_reg(&mut k_setup, 0, true, [11, 22, 33, 44]);
        push_tev_reg(&mut k_setup, 1, true, [55, 66, 77, 88]);
        push_tev_reg(&mut k_setup, 2, true, [99, 110, 121, 132]);
        push_tev_reg(&mut k_setup, 3, true, [143, 154, 165, 176]);
        push_bp(&mut k_setup, bp::reg::TEV_COLOR_ENV, pack_tev_color(15, 15, 15, 14, 0, 1));
        vk_gx.submit_fifo_with_mem(&k_setup, &mut mem1);

        for (kcsel, exp) in [
            (0u32, [255u8, 255, 255]),
            (4, [128, 128, 128]),
            (7, [32, 32, 32]),
            (12, [11, 22, 33]),
            (19, [143, 143, 143]),
            (22, [110, 110, 110]),
            (28, [44, 44, 44]),
        ] {
            let mut k_draw = Vec::new();
            push_bp(&mut k_draw, bp::reg::TEV_KSEL, kcsel << 4);
            push_quad(&mut k_draw, -1.0, -1.0, 1.0, 1.0, 0.5, [255, 255, 255, 255]);
            vk_gx.submit_fifo_with_mem(&k_draw, &mut mem1);
            let got = copy_and_read_rgba8(&mut vk_gx, &mut mem1, 32, 32);
            assert_eq!(&got[0..3], &exp, "Konst selector {kcsel} mismatch: {got:?}");
        }

        // 4. PE_BBOX tracking on Vulkan (Paper Mario TTYD path).
        let mut bbox_fifo = Vec::new();
        push_bp(&mut bbox_fifo, bp::reg::TEV_COLOR_ENV, pack_tev_color(15, 15, 15, 10, 0, 1));
        push_bp(&mut bbox_fifo, bp::reg::CLEAR_BBOX_1, 639); // left=639, right=0
        push_bp(&mut bbox_fifo, bp::reg::CLEAR_BBOX_2, 527); // top=527, bottom=0
        push_quad(&mut bbox_fifo, -0.5, -0.5, 0.5, 0.5, 0.5, [255, 0, 0, 255]);
        vk_gx.submit_fifo_with_mem(&bbox_fifo, &mut mem1);

        let left = vk_gx.read_pe_mmio16_mut(pe::pe_reg::BBOX_LEFT);
        let right = vk_gx.read_pe_mmio16_mut(pe::pe_reg::BBOX_RIGHT);
        let top = vk_gx.read_pe_mmio16_mut(pe::pe_reg::BBOX_TOP);
        let bottom = vk_gx.read_pe_mmio16_mut(pe::pe_reg::BBOX_BOTTOM);
        assert!((14..=18).contains(&left), "unexpected bbox left={left}");
        assert!((45..=49).contains(&right), "unexpected bbox right={right}");
        assert!((14..=18).contains(&top), "unexpected bbox top={top}");
        assert!((45..=49).contains(&bottom), "unexpected bbox bottom={bottom}");
        assert!(!vk_gx.gx_state().pe.bbox_active);

        // 5. Verify adaptive EFB-to-Texture RAM sync vs GPU-sampled fast path:
        // Target 0x0002_0000 was read on CPU (never bound as GPU texture) -> stays unmarked.
        assert!(!vk_gx.tex_cache.is_gpu_sampled_efb(0x0002_0000));
        // Binding 0x0002_0000 as a GPU texture unit marks it as a GPU render target so
        // subsequent copies stay 100% async VRAM-only with zero CPU stall.
        let mut sample_efb = Vec::new();
        push_bp(&mut sample_efb, 0x88, 63 | (63 << 10) | (6 << 20)); // unit 0: 64x64 RGBA8
        push_bp(&mut sample_efb, 0x94, 0x0002_0000 >> 5);
        push_bp(&mut sample_efb, bp::reg::TREF, 1 << 6);
        push_quad(&mut sample_efb, -0.5, -0.5, 0.5, 0.5, 0.5, [255, 255, 255, 255]);
        vk_gx.submit_fifo_with_mem(&sample_efb, &mut mem1);
        assert!(vk_gx.tex_cache.is_gpu_sampled_efb(0x0002_0000));
    }

    #[test]
    fn headless_vulkan_hybrid_async_ubershader_compile_and_swap() {
        let Ok(devices) = enumerate_devices() else {
            return;
        };
        if devices.is_empty() {
            return;
        }

        let fifo = build_red_triangle_fifo();
        let mut vk_gx = shared_test_vk();
        vk_gx.set_async_pipeline_compile(true);
        let mut mem1 = vec![0u8; 0x20_0000];

        // First submission uses immediate pre-warmed ubershader fallback while
        // the background compiler thread compiles the specialized pipeline.
        vk_gx.submit_fifo_with_mem(&fifo, &mut mem1);
        let mut rgba1 = Vec::new();
        let (w1, h1) = vk_gx.readout_rgba(&mut rgba1);
        assert_eq!((w1, h1), (640, 480));
        let center = (240 * 640 + 320) * 4;
        assert!(
            rgba1[center] > 235 && rgba1[center + 1] < 20 && rgba1[center + 2] < 20,
            "hybrid async ubershader frame 1 mismatch: {:?}",
            &rgba1[center..center + 4]
        );

        // Wait briefly for background compile completion and render frame 2 via
        // the seamlessly swapped specialized pipeline -> pixel-identical output!
        std::thread::sleep(std::time::Duration::from_millis(50));
        vk_gx.submit_fifo_with_mem(&fifo, &mut mem1);
        let mut rgba2 = Vec::new();
        let (w2, h2) = vk_gx.readout_rgba(&mut rgba2);
        assert_eq!((w2, h2), (640, 480));
        assert_eq!(rgba1, rgba2);
    }

    #[test]
    fn headless_vulkan_64b_vertex_ext_tex2_and_ubo_dedup() {
        let Ok(devices) = enumerate_devices() else {
            return;
        };
        if devices.is_empty() {
            return;
        }

        let mut vk_gx = shared_test_vk();
        let mut mem1 = vec![0u8; 0x20_0000];
        // Write a solid bright-cyan 4x4 RGBA8 tile at 0x40000 in MEM1.
        let tex_addr = 0x4_0000usize;
        for i in 0..16 {
            mem1[tex_addr + i * 2] = 0xFF; // A
            mem1[tex_addr + i * 2 + 1] = 0x00; // R
            mem1[tex_addr + 32 + i * 2] = 0xFF; // G
            mem1[tex_addr + 32 + i * 2 + 1] = 0xFF; // B
        }

        let push_cp = |buf: &mut Vec<u8>, sub: u8, val: u32| {
            buf.push(opcode::LOAD_CP_REG);
            buf.push(sub);
            buf.extend_from_slice(&val.to_be_bytes());
        };
        let push_bp = |buf: &mut Vec<u8>, reg: u8, val24: u32| {
            buf.push(opcode::LOAD_BP_REG);
            buf.extend_from_slice(
                &(((u32::from(reg)) << 24) | (val24 & 0x00FF_FFFF)).to_be_bytes(),
            );
        };
        let push_xf_u32 = |buf: &mut Vec<u8>, base: u16, words: &[u32]| {
            buf.push(opcode::LOAD_XF_REG);
            buf.extend_from_slice(&((words.len() - 1) as u16).to_be_bytes());
            buf.extend_from_slice(&base.to_be_bytes());
            for &w in words {
                buf.extend_from_slice(&w.to_be_bytes());
            }
        };
        let push_xf_f32 = |buf: &mut Vec<u8>, base: u16, floats: &[f32]| {
            let words: Vec<u32> = floats.iter().map(|f| f.to_bits()).collect();
            push_xf_u32(buf, base, &words);
        };

        let mut fifo = Vec::new();
        push_xf_f32(
            &mut fifo,
            0x0000,
            &[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        );
        push_xf_f32(&mut fifo, 0x101A, &[320.0, -240.0, 16_777_215.0, 320.0, 240.0, 16_777_215.0]);
        push_xf_f32(&mut fifo, 0x1020, &[1.0, 0.0, 1.0, 0.0, 1.0, 0.0]);
        push_xf_u32(&mut fifo, 0x1026, &[1]); // ortho
        push_xf_u32(&mut fifo, 0x1009, &[1]); // 1 color chan
        push_xf_u32(&mut fifo, 0x100E, &[1]); // reg mat color
        push_xf_u32(&mut fifo, 0x1010, &[1]);
        push_xf_u32(&mut fifo, 0x100C, &[0xFFFF_FFFF]);
        push_xf_u32(&mut fifo, 0x103F, &[3]); // 3 texgens (0, 1, 2)
        // TexGen 2 reads source = TEX2 (input_row = 6 -> bits 7..10 = 6)
        push_xf_u32(&mut fifo, 0x1040, &[4 << 7, 5 << 7, 6 << 7]);

        push_bp(&mut fifo, bp::reg::SCISSOR_TL, 0);
        push_bp(&mut fifo, bp::reg::SCISSOR_BR, (479 << 12) | 639);
        push_bp(&mut fifo, bp::reg::SCISSOR_OFFSET, 0);
        push_bp(&mut fifo, bp::reg::GENMODE, 3 | (1 << 4)); // 3 texgens, 1 TEV stage
        push_bp(&mut fifo, bp::reg::ZMODE, 0);
        push_bp(&mut fifo, bp::reg::BLENDMODE, 0x18);
        push_bp(&mut fifo, bp::reg::ALPHA_COMPARE, (7 << 16) | (7 << 19));
        // Unit 0: 4x4 RGBA8 at 0x40000
        push_bp(&mut fifo, 0x80, 0);
        push_bp(&mut fifo, 0x88, 3 | (3 << 10) | (6 << 20));
        push_bp(&mut fifo, 0x94, (tex_addr as u32) >> 5);
        push_bp(&mut fifo, bp::reg::SU_SSIZE + 4, 3); // texcoord 2 scale s=4, t=4
        push_bp(&mut fifo, bp::reg::SU_SSIZE + 5, 3);
        // TEV stage 0: texmap=0, texcoord=2, tex_en=1, output = TEXC
        push_bp(&mut fifo, bp::reg::TREF, (2 << 3) | (1 << 6));
        push_bp(
            &mut fifo,
            bp::reg::TEV_COLOR_ENV,
            8 | (15 << 4) | (15 << 8) | (15 << 12) | (1 << 19),
        );
        push_bp(
            &mut fifo,
            bp::reg::TEV_ALPHA_ENV,
            (4 << 4) | (7 << 7) | (7 << 10) | (7 << 13) | (1 << 19),
        );
        // VCD: Pos Direct + Tex2 Direct (triggers 64B vertex + ext_pool spill!)
        push_cp(&mut fifo, 0x50, 1 << 9);
        push_cp(&mut fifo, 0x60, 1 << 4);
        push_cp(&mut fifo, 0x70, 1 | (4 << 1));
        push_cp(&mut fifo, 0x80, (1 << 9) | (4 << 10));

        fifo.push(0x80); // GX_DRAW_QUADS
        fifo.extend_from_slice(&4u16.to_be_bytes());
        for (p, uv) in [
            ([-0.5f32, 0.5, -0.5], [0.0f32, 0.0]),
            ([0.5, 0.5, -0.5], [1.0, 0.0]),
            ([0.5, -0.5, -0.5], [1.0, 1.0]),
            ([-0.5, -0.5, -0.5], [0.0, 1.0]),
        ] {
            for f in p {
                fifo.extend_from_slice(&f.to_be_bytes());
            }
            for f in uv {
                fifo.extend_from_slice(&f.to_be_bytes());
            }
        }
        // Second quad with different scissor (prevents coalescing, tests MappedUboBuf dedup!)
        push_bp(&mut fifo, bp::reg::SCISSOR_BR, (478 << 12) | 638);
        fifo.push(0x80);
        fifo.extend_from_slice(&4u16.to_be_bytes());
        for (p, uv) in [
            ([-0.5f32, 0.5, -0.5], [0.0f32, 0.0]),
            ([0.5, 0.5, -0.5], [1.0, 0.0]),
            ([0.5, -0.5, -0.5], [1.0, 1.0]),
            ([-0.5, -0.5, -0.5], [0.0, 1.0]),
        ] {
            for f in p {
                fifo.extend_from_slice(&f.to_be_bytes());
            }
            for f in uv {
                fifo.extend_from_slice(&f.to_be_bytes());
            }
        }

        vk_gx.submit_fifo_with_mem(&fifo, &mut mem1);
        {
            let b = vk_gx.active_batch.as_ref().expect("active batch");
            assert_eq!(b.draws.len(), 2, "expected 2 uncoalesced draws");
            assert_eq!(
                b.ubo_buf.len(),
                1,
                "expected identical TevUniforms to deduplicate to 1 UBO"
            );
            assert!(b.vertices.as_slice().iter().all(|v| v.ext_off > 0));
        }

        vk_gx.copy_efb_to_xfb(0x1_0000, 640, 480);
        let mut rgba = Vec::new();
        let (w, h) = vk_gx.readout_rgba(&mut rgba);
        assert_eq!((w, h), (640, 480));
        let center = (240 * 640 + 320) * 4;
        assert!(
            rgba[center] < 15 && rgba[center + 1] > 240 && rgba[center + 2] > 240,
            "expected cyan tex2 sampled via ext_off in XfPool, got {:?}",
            &rgba[center..center + 4]
        );
    }

    #[test]
    fn headless_vulkan_tbdr_multi_efb_copy_fxaa_weave_and_load_op_clear() {
        let Ok(devices) = enumerate_devices() else {
            return;
        };
        if devices.is_empty() {
            return;
        }

        let mut vk_gx = shared_test_vk();
        vk_gx.set_config(GxRenderConfig {
            render_scale: 1,
            fxaa: true,
            deinterlace: DeinterlaceMode::Weave,
            ..Default::default()
        });
        let mut mem1 = vec![0u8; 0x20_0000];

        let push_cp = |buf: &mut Vec<u8>, sub: u8, val: u32| {
            buf.push(opcode::LOAD_CP_REG);
            buf.push(sub);
            buf.extend_from_slice(&val.to_be_bytes());
        };
        let push_bp = |buf: &mut Vec<u8>, reg: u8, val24: u32| {
            buf.push(opcode::LOAD_BP_REG);
            buf.push(reg);
            buf.push(((val24 >> 16) & 0xFF) as u8);
            buf.push(((val24 >> 8) & 0xFF) as u8);
            buf.push((val24 & 0xFF) as u8);
        };
        let push_xf = |buf: &mut Vec<u8>, base: u16, words: &[u32]| {
            buf.push(opcode::LOAD_XF_REG);
            let hdr = (((words.len() as u32) - 1) << 16) | u32::from(base);
            buf.extend_from_slice(&hdr.to_be_bytes());
            for &w in words {
                buf.extend_from_slice(&w.to_be_bytes());
            }
        };
        let push_quad = |buf: &mut Vec<u8>, x0: f32, y0: f32, x1: f32, y1: f32, rgba: [u8; 4]| {
            buf.push(0x80); // GX_DRAW_QUADS
            buf.extend_from_slice(&4u16.to_be_bytes());
            for (p, uv) in [
                ([x0, y1, -0.5f32], [0.0f32, 0.0]),
                ([x1, y1, -0.5], [1.0, 0.0]),
                ([x1, y0, -0.5], [1.0, 1.0]),
                ([x0, y0, -0.5], [0.0, 1.0]),
            ] {
                for f in p {
                    buf.extend_from_slice(&f.to_be_bytes());
                }
                buf.extend_from_slice(&rgba);
                for f in uv {
                    buf.extend_from_slice(&f.to_be_bytes());
                }
            }
        };

        let mut fifo1 = Vec::new();
        push_xf(
            &mut fifo1,
            0x0000,
            &[
                1.0f32.to_bits(),
                0.0f32.to_bits(),
                0.0f32.to_bits(),
                0.0f32.to_bits(),
                0.0f32.to_bits(),
                1.0f32.to_bits(),
                0.0f32.to_bits(),
                0.0f32.to_bits(),
                0.0f32.to_bits(),
                0.0f32.to_bits(),
                1.0f32.to_bits(),
                0.0f32.to_bits(),
            ],
        );
        push_xf(
            &mut fifo1,
            xf::addr::PROJECTION,
            &[
                1.0f32.to_bits(),
                0.0f32.to_bits(),
                1.0f32.to_bits(),
                0.0f32.to_bits(),
                1.0f32.to_bits(),
                0.0f32.to_bits(),
                1,
            ],
        );
        push_xf(
            &mut fifo1,
            xf::addr::VIEWPORT,
            &[
                320.0f32.to_bits(),
                (-240.0f32).to_bits(),
                16_777_215.0f32.to_bits(),
                320.0f32.to_bits(),
                240.0f32.to_bits(),
                16_777_215.0f32.to_bits(),
            ],
        );
        push_xf(&mut fifo1, xf::addr::NUM_CHAN, &[1]);
        push_xf(&mut fifo1, xf::addr::COLOR_CHAN_0, &[1]);
        push_xf(&mut fifo1, xf::addr::ALPHA_CHAN_0, &[1]);
        push_xf(&mut fifo1, 0x103F, &[1]); // 1 texgen
        push_xf(&mut fifo1, 0x1040, &[4 << 7]); // TEX0

        // VCD: Pos Direct + Color0 Direct + Tex0 Direct
        push_cp(&mut fifo1, 0x50, (1 << 9) | (1 << 13));
        push_cp(&mut fifo1, 0x60, 1);
        push_cp(&mut fifo1, 0x70, 1 | (4 << 1) | (1 << 13) | (5 << 14) | (1 << 21) | (4 << 22));

        push_bp(&mut fifo1, bp::reg::SCISSOR_TL, 0);
        push_bp(&mut fifo1, bp::reg::SCISSOR_BR, (639 << 12) | 479);
        push_bp(&mut fifo1, bp::reg::SCISSOR_OFFSET, 0);
        push_bp(&mut fifo1, bp::reg::ZCONTROL, 0);
        push_bp(&mut fifo1, bp::reg::ZMODE, 1 | (7 << 1) | (1 << 4));
        push_bp(&mut fifo1, bp::reg::BLENDMODE, (1 << 3) | (1 << 4));
        push_bp(&mut fifo1, bp::reg::ALPHA_COMPARE, (7 << 16) | (7 << 19) | (1 << 22));
        push_bp(&mut fifo1, bp::reg::GENMODE, 1 | (1 << 4));
        push_bp(&mut fifo1, bp::reg::SU_SSIZE, 63);
        push_bp(&mut fifo1, bp::reg::SU_SSIZE + 1, 63);

        // Pass 1: draw solid RED, copy 64x64 EFB -> tex #1 at 0x0003_0000.
        push_bp(&mut fifo1, bp::reg::TREF, 0);
        push_bp(
            &mut fifo1,
            bp::reg::TEV_COLOR_ENV,
            10 | (15 << 4) | (15 << 8) | (15 << 12) | (1 << 19),
        );
        push_bp(
            &mut fifo1,
            bp::reg::TEV_ALPHA_ENV,
            (5 << 4) | (7 << 7) | (7 << 10) | (7 << 13) | (1 << 19),
        );
        push_quad(&mut fifo1, -1.0, -1.0, 1.0, 1.0, [255, 0, 0, 255]);
        push_bp(&mut fifo1, bp::reg::EFB_TL, 0);
        push_bp(&mut fifo1, bp::reg::EFB_WH, (63 << 10) | 63);
        push_bp(&mut fifo1, bp::reg::EFB_STRIDE, (64 / 4) * 2);
        push_bp(&mut fifo1, bp::reg::EFB_ADDR, 0x0003_0000 >> 5);
        push_bp(&mut fifo1, bp::reg::TRIGGER_EFB_COPY, 6 << 4);

        // Pass 2: draw solid BLUE, copy 64x64 EFB -> tex #2 at 0x0003_4000 (back-to-back!).
        push_quad(&mut fifo1, -1.0, -1.0, 1.0, 1.0, [0, 0, 255, 255]);
        push_bp(&mut fifo1, bp::reg::EFB_ADDR, 0x0003_4000 >> 5);
        push_bp(&mut fifo1, bp::reg::TRIGGER_EFB_COPY, 6 << 4);

        // Pass 3: sample tex #1 (RED) on left half and tex #2 (BLUE) on right half.
        push_bp(&mut fifo1, 0x80, 0);
        push_bp(&mut fifo1, 0x88, 63 | (63 << 10) | (6 << 20));
        push_bp(&mut fifo1, 0x94, 0x0003_0000 >> 5);
        push_bp(&mut fifo1, bp::reg::TREF, 1 << 6);
        push_bp(
            &mut fifo1,
            bp::reg::TEV_COLOR_ENV,
            8 | (15 << 4) | (15 << 8) | (15 << 12) | (1 << 19),
        );
        push_quad(&mut fifo1, -1.0, -1.0, 0.0, 1.0, [255, 255, 255, 255]);

        push_bp(&mut fifo1, 0x94, 0x0003_4000 >> 5);
        push_quad(&mut fifo1, 0.0, -1.0, 1.0, 1.0, [255, 255, 255, 255]);

        // Present Frame 1a (odd field, no clear) then Frame 1b (even field, WITH color+depth clear)
        // so both Weave fields hold RED/BLUE regardless of prior tests' `prev_field_buf` contents,
        // and Frame 1b exercises the TBDR `render_pass_clear` (`LOAD_OP_CLEAR`) path.
        push_bp(&mut fifo1, bp::reg::CLEAR_AR, 0xFF00); // A=255, R=0
        push_bp(&mut fifo1, bp::reg::CLEAR_GB, 0xFF00); // G=255, B=0
        push_bp(&mut fifo1, bp::reg::CLEAR_Z, 0xFF_FFFF);
        push_bp(&mut fifo1, bp::reg::EFB_TL, 0);
        push_bp(&mut fifo1, bp::reg::EFB_WH, (479 << 10) | 639);
        push_bp(&mut fifo1, bp::reg::EFB_ADDR, 0x0001_0000 >> 5);
        push_bp(&mut fifo1, bp::reg::EFB_STRIDE, (640 * 2) >> 5);
        push_bp(&mut fifo1, bp::reg::COPY_Y_SCALE, 256);
        push_bp(&mut fifo1, bp::reg::TRIGGER_EFB_COPY, (1 << 14) | 3);

        vk_gx.submit_fifo_with_mem(&fifo1, &mut mem1);
        assert!(vk_gx.tex_cache.is_gpu_sampled_efb(0x0003_0000));
        assert!(vk_gx.tex_cache.is_gpu_sampled_efb(0x0003_4000));

        // Frame 1b: now both targets are GPU-sampled -> do TWO back-to-back EFB-to-Texture copies
        // inside a SINGLE Vulkan command buffer (exercising TBDR WAR/WAW barriers on `out_buf_a`
        // and `out_buf_b`), sample both, and present with Weave + FXAA + full color+depth clear
        // (`render_pass_clear` `LOAD_OP_CLEAR`).
        let mut fifo1b = Vec::new();
        push_bp(&mut fifo1b, bp::reg::TREF, 0);
        push_bp(
            &mut fifo1b,
            bp::reg::TEV_COLOR_ENV,
            10 | (15 << 4) | (15 << 8) | (15 << 12) | (1 << 19),
        );
        push_quad(&mut fifo1b, -1.0, -1.0, 1.0, 1.0, [255, 0, 0, 255]);
        push_bp(&mut fifo1b, bp::reg::EFB_TL, 0);
        push_bp(&mut fifo1b, bp::reg::EFB_WH, (63 << 10) | 63);
        push_bp(&mut fifo1b, bp::reg::EFB_STRIDE, (64 / 4) * 2);
        push_bp(&mut fifo1b, bp::reg::EFB_ADDR, 0x0003_0000 >> 5);
        push_bp(&mut fifo1b, bp::reg::TRIGGER_EFB_COPY, 6 << 4);

        push_quad(&mut fifo1b, -1.0, -1.0, 1.0, 1.0, [0, 0, 255, 255]);
        push_bp(&mut fifo1b, bp::reg::EFB_ADDR, 0x0003_4000 >> 5);
        push_bp(&mut fifo1b, bp::reg::TRIGGER_EFB_COPY, 6 << 4);

        push_bp(&mut fifo1b, 0x94, 0x0003_0000 >> 5);
        push_bp(&mut fifo1b, bp::reg::TREF, 1 << 6);
        push_bp(
            &mut fifo1b,
            bp::reg::TEV_COLOR_ENV,
            8 | (15 << 4) | (15 << 8) | (15 << 12) | (1 << 19),
        );
        push_quad(&mut fifo1b, -1.0, -1.0, 0.0, 1.0, [255, 255, 255, 255]);
        push_bp(&mut fifo1b, 0x94, 0x0003_4000 >> 5);
        push_quad(&mut fifo1b, 0.0, -1.0, 1.0, 1.0, [255, 255, 255, 255]);

        push_bp(&mut fifo1b, bp::reg::EFB_TL, 0);
        push_bp(&mut fifo1b, bp::reg::EFB_WH, (479 << 10) | 639);
        push_bp(&mut fifo1b, bp::reg::EFB_ADDR, 0x0001_0000 >> 5);
        push_bp(&mut fifo1b, bp::reg::EFB_STRIDE, (640 * 2) >> 5);
        push_bp(&mut fifo1b, bp::reg::TRIGGER_EFB_COPY, (1 << 14) | (1 << 11) | 3);

        vk_gx.submit_fifo_with_mem(&fifo1b, &mut mem1);
        let mut rgba1 = Vec::new();
        let (w1, h1) = vk_gx.readout_rgba(&mut rgba1);
        assert_eq!((w1, h1), (640, 480));

        // After Frame 1b (even field), even rows (y=240) hold exact RED (left) and BLUE (right).
        let f1_left = (240 * 640 + 160) * 4;
        let f1_right = (240 * 640 + 480) * 4;
        assert!(
            rgba1[f1_left] > 245 && rgba1[f1_left + 1] < 10 && rgba1[f1_left + 2] < 10,
            "Frame 1b left EFB-copy #1 mismatch: {:?}",
            &rgba1[f1_left..f1_left + 4]
        );
        assert!(
            rgba1[f1_right] < 10 && rgba1[f1_right + 1] < 10 && rgba1[f1_right + 2] > 245,
            "Frame 1b right EFB-copy #2 mismatch: {:?}",
            &rgba1[f1_right..f1_right + 4]
        );

        // Frame 2 (odd field, NO draws): odd rows come from the cleared GREEN EFB (`LOAD_OP_CLEAR`),
        // while even rows retain Frame 1b's RED/BLUE via `prev_field_buf` Weave barriers (FXAA
        // smooths alternating scanlines ~75%/25% across the 1px vertical edge).
        let mut fifo2 = Vec::new();
        push_bp(&mut fifo2, bp::reg::TRIGGER_EFB_COPY, (1 << 14) | 3);
        vk_gx.submit_fifo_with_mem(&fifo2, &mut mem1);
        let mut rgba2 = Vec::new();
        let (w2, h2) = vk_gx.readout_rgba(&mut rgba2);
        assert_eq!((w2, h2), (640, 480));

        let f2_clear_odd = (241 * 640 + 160) * 4;
        assert!(
            rgba2[f2_clear_odd + 1] > 175,
            "Frame 2 LOAD_OP_CLEAR odd scanline mismatch: {:?}",
            &rgba2[f2_clear_odd..f2_clear_odd + 4]
        );
        let f2_prev_left = (240 * 640 + 160) * 4;
        let f2_prev_right = (240 * 640 + 480) * 4;
        assert!(
            rgba2[f2_prev_left] > 175 && rgba2[f2_prev_left + 2] < 20,
            "Frame 2 Weave prev_field left mismatch: {:?}",
            &rgba2[f2_prev_left..f2_prev_left + 4]
        );
        assert!(
            rgba2[f2_prev_right] < 20 && rgba2[f2_prev_right + 2] > 175,
            "Frame 2 Weave prev_field right mismatch: {:?}",
            &rgba2[f2_prev_right..f2_prev_right + 4]
        );

        // Frame 3 (even field, NO draws): check both direct EFB color+depth readback (exact
        // 0x00FF00 green and 0xFFFFFF Z24 from `render_pass_clear` `LOAD_OP_CLEAR`) and Weave output.
        assert_eq!(
            vk_gx.read_efb32(0xC800_0000 | (240 << 12) | (320 << 2)),
            0x0000_FF00,
            "EFB color was not cleared to exact GREEN by render_pass_clear"
        );
        assert_eq!(
            vk_gx.read_efb32(0xC840_0000 | (240 << 12) | (320 << 2)),
            0x00FF_FFFF,
            "EFB depth was not cleared to exact 0xFFFFFF by render_pass_clear"
        );
        vk_gx.submit_fifo_with_mem(&fifo2, &mut mem1);
        let mut rgba3 = Vec::new();
        let (w3, h3) = vk_gx.readout_rgba(&mut rgba3);
        assert_eq!((w3, h3), (640, 480));
        let f3_even = (240 * 640 + 160) * 4;
        assert!(
            rgba3[f3_even] < 20 && rgba3[f3_even + 1] > 235 && rgba3[f3_even + 2] < 20,
            "Frame 3 GREEN after LOAD_OP_CLEAR mismatch: {:?}",
            &rgba3[f3_even..f3_even + 4]
        );
    }

    #[test]
    fn headless_vulkan_mali_idvs_zmode0_and_uber_11bit_tev_regression() {
        let Ok(devices) = enumerate_devices() else {
            return;
        };
        if devices.is_empty() {
            return;
        }
        let mut vk_gx = shared_test_vk();
        vk_gx.set_use_specialized_pipelines(false); // Exercise ubershader (`DepthReplacing` + `OpLoopMerge`)
        let mut mem1 = vec![0u8; 0x20_0000];

        let push_cp = |buf: &mut Vec<u8>, sub: u8, val: u32| {
            buf.push(opcode::LOAD_CP_REG);
            buf.push(sub);
            buf.extend_from_slice(&val.to_be_bytes());
        };
        let push_bp = |buf: &mut Vec<u8>, reg: u8, val24: u32| {
            buf.push(opcode::LOAD_BP_REG);
            buf.push(reg);
            buf.push(((val24 >> 16) & 0xFF) as u8);
            buf.push(((val24 >> 8) & 0xFF) as u8);
            buf.push((val24 & 0xFF) as u8);
        };
        let push_xf = |buf: &mut Vec<u8>, base: u16, words: &[u32]| {
            buf.push(opcode::LOAD_XF_REG);
            let hdr = (((words.len() as u32) - 1) << 16) | u32::from(base);
            buf.extend_from_slice(&hdr.to_be_bytes());
            for &w in words {
                buf.extend_from_slice(&w.to_be_bytes());
            }
        };
        let push_tev_reg = |buf: &mut Vec<u8>, idx: u8, rgba: [i16; 4]| {
            let ra = (((rgba[3] as u32) & 0x7FF) << 12) | ((rgba[0] as u32) & 0x7FF);
            let bg = (((rgba[1] as u32) & 0x7FF) << 12) | ((rgba[2] as u32) & 0x7FF);
            push_bp(buf, 0xE0 + idx * 2, ra);
            push_bp(buf, 0xE1 + idx * 2, bg);
        };
        let pack_tev_color = |a: u32, b: u32, c: u32, d: u32, clamp: u32| -> u32 {
            (d & 0xF)
                | ((c & 0xF) << 4)
                | ((b & 0xF) << 8)
                | ((a & 0xF) << 12)
                | ((clamp & 1) << 19)
        };
        let pack_tev_alpha = |clamp: u32| -> u32 {
            (7 << 4) | (7 << 7) | (7 << 10) | (7 << 13) | ((clamp & 1) << 19)
        };

        // 1. Non-multiple-of-4 vertex count (3-vertex `0x90` triangle) + `ZMODE = 0` (`depth_test = false`)
        //    under the ubershader (`DepthReplacing`) + 2-stage unclamped 11-bit signed TEV (`-200 + 150 = -50`,
        //    then `-50 + 180 = 130` -> RGB `(130, 160, 100)`).
        let mut fifo = Vec::new();
        push_xf(
            &mut fifo,
            xf::addr::PROJECTION,
            &[1.0f32.to_bits(), 0, 1.0f32.to_bits(), 0, 1.0f32.to_bits(), 0, 1],
        );
        push_xf(&mut fifo, xf::addr::NUM_CHAN, &[1]);
        push_xf(&mut fifo, xf::addr::COLOR_CHAN_0, &[1]);
        push_xf(&mut fifo, xf::addr::ALPHA_CHAN_0, &[1]);
        push_cp(&mut fifo, 0x50, (1 << 9) | (1 << 13));
        push_cp(&mut fifo, 0x60, 0);
        push_cp(&mut fifo, 0x70, 1 | (4 << 1) | (1 << 13) | (5 << 14) | (1 << 30));
        push_bp(&mut fifo, bp::reg::ZCONTROL, 0);
        push_bp(&mut fifo, bp::reg::ZMODE, 0); // depth_test = false!
        push_bp(&mut fifo, bp::reg::BLENDMODE, (1 << 3) | (1 << 4));
        push_bp(&mut fifo, bp::reg::TREF, 0);
        push_tev_reg(&mut fifo, 1, [-200, -100, -50, 0]);
        push_tev_reg(&mut fifo, 2, [180, 140, 90, 255]);
        push_tev_reg(&mut fifo, 3, [150, 120, 60, 255]);
        push_bp(&mut fifo, bp::reg::GENMODE, (1 << 4) | (1 << 10)); // 2 stages
        push_bp(&mut fifo, bp::reg::TEV_COLOR_ENV, pack_tev_color(6, 15, 15, 2, 0));
        push_bp(&mut fifo, bp::reg::TEV_ALPHA_ENV, pack_tev_alpha(1));
        push_bp(&mut fifo, bp::reg::TEV_COLOR_ENV + 2, pack_tev_color(4, 15, 15, 0, 1));
        push_bp(&mut fifo, bp::reg::TEV_ALPHA_ENV + 2, pack_tev_alpha(1));
        fifo.push(0x90); // GX_DRAW_TRIANGLES (3 verts: non-multiple-of-4 IDVS packet)
        fifo.extend_from_slice(&3u16.to_be_bytes());
        for p in [[0.0f32, 0.8, -0.5], [-0.8, -0.8, -0.5], [0.8, -0.8, -0.5]] {
            for x in p {
                fifo.extend_from_slice(&x.to_be_bytes());
            }
            fifo.extend_from_slice(&[255, 255, 255, 255]);
        }
        vk_gx.submit_fifo_with_mem(&fifo, &mut mem1);
        vk_gx.copy_efb_to_xfb(0, 640, 480);

        let mut rgba = Vec::new();
        let (w, h) = vk_gx.readout_rgba(&mut rgba);
        assert_eq!((w, h), (640, 480));
        let center = (240 * 640 + 320) * 4;
        assert_eq!(
            &rgba[center..center + 4],
            &[130, 160, 100, 255],
            "Mali IDVS + ZMODE=0 + ubershader 11-bit signed TEV regression failed"
        );
    }

    #[test]
    fn headless_vulkan_4x_direct_bob_efb_tex_and_weave_switch() {
        let Ok(devices) = enumerate_devices() else {
            return;
        };
        if devices.is_empty() {
            return;
        }

        let cfg = GxRenderConfig {
            render_scale: 4,
            fxaa: false,
            deinterlace: DeinterlaceMode::Bob,
            ..GxRenderConfig::default()
        };
        let mut vk_gx = match VulkanGxBackend::new(cfg) {
            Ok(vk) => vk,
            Err(e) => {
                eprintln!("skipping 4x direct Bob Vulkan test: {e}");
                return;
            }
        };
        let mut mem1 = vec![0u8; 0x0040_0000];

        let push_bp = |fifo: &mut Vec<u8>, r: u8, val: u32| {
            fifo.push(opcode::LOAD_BP_REG);
            fifo.extend_from_slice(&(((u32::from(r)) << 24) | (val & 0x00FF_FFFF)).to_be_bytes());
        };
        let push_cp = |fifo: &mut Vec<u8>, r: u8, val: u32| {
            fifo.push(opcode::LOAD_CP_REG);
            fifo.push(r);
            fifo.extend_from_slice(&val.to_be_bytes());
        };
        let push_xf = |fifo: &mut Vec<u8>, addr: u16, words: &[u32]| {
            fifo.push(opcode::LOAD_XF_REG);
            fifo.extend_from_slice(&((words.len() as u16) - 1).to_be_bytes());
            fifo.extend_from_slice(&addr.to_be_bytes());
            for w in words {
                fifo.extend_from_slice(&w.to_be_bytes());
            }
        };

        // 1. RGB8_Z24 frame at 4x: draw orange quad, EFB-to-Texture (Rgba8 full + Rgb565 half_scale
        //    GPU-to-GPU image copy/blit fast paths), sample the half_scale EFB texture onto the
        //    right half, then copy EFB -> XFB with `clear = 1` and `CLEAR_AR` alpha = 0 (must
        //    keep `efb_alpha_opaque == true` on RGB8_Z24!).
        let mut fifo = Vec::new();
        push_xf(
            &mut fifo,
            xf::addr::PROJECTION,
            &[1.0f32.to_bits(), 0, 1.0f32.to_bits(), 0, 1.0f32.to_bits(), 0, 1],
        );
        push_xf(&mut fifo, xf::addr::NUM_CHAN, &[1]);
        push_xf(&mut fifo, xf::addr::COLOR_CHAN_0, &[1]);
        push_xf(&mut fifo, xf::addr::ALPHA_CHAN_0, &[1]);
        push_xf(&mut fifo, xf::addr::NUM_TEX_GENS, &[1]);
        push_xf(&mut fifo, xf::addr::TEX_MTX_INFO, &[5 << 7]); // direct tex0
        push_cp(&mut fifo, 0x50, (1 << 9) | (1 << 13)); // pos + clr0
        push_cp(&mut fifo, 0x60, 1); // tex0 direct
        push_cp(&mut fifo, 0x70, 1 | (4 << 1) | (1 << 13) | (5 << 14) | (1 << 21) | (4 << 22));
        push_bp(&mut fifo, bp::reg::ZCONTROL, 0); // RGB8_Z24
        push_bp(&mut fifo, bp::reg::ZMODE, 1 | (7 << 1) | (1 << 4));
        push_bp(&mut fifo, bp::reg::BLENDMODE, (1 << 3) | (1 << 4));
        push_bp(&mut fifo, bp::reg::CLEAR_AR, 0x0000_0010); // alpha=0, R=16
        push_bp(&mut fifo, bp::reg::CLEAR_GB, 0x0000_2030); // G=32, B=48
        push_bp(&mut fifo, bp::reg::CLEAR_Z, 0x00FF_FFFF);
        push_bp(&mut fifo, bp::reg::GENMODE, 1 | (1 << 4)); // 1 texgen, 1 color chan, 1 TEV stage
        push_bp(&mut fifo, bp::reg::TREF, 0);
        // Stage 0: output ras color (d = 10 = RASC)
        push_bp(
            &mut fifo,
            bp::reg::TEV_COLOR_ENV,
            10 | (15 << 4) | (15 << 8) | (15 << 12) | (1 << 19),
        );
        push_bp(
            &mut fifo,
            bp::reg::TEV_ALPHA_ENV,
            (5 << 4) | (7 << 7) | (7 << 10) | (7 << 13) | (1 << 19),
        );
        // Draw solid orange quad covering the left half (x: -1..0, y: -1..1).
        fifo.push(0x80); // QUADS
        fifo.extend_from_slice(&4u16.to_be_bytes());
        for (x, y) in [(-1.0f32, 1.0f32), (0.0, 1.0), (0.0, -1.0), (-1.0, -1.0)] {
            for c in [x, y, -0.5] {
                fifo.extend_from_slice(&c.to_be_bytes());
            }
            fifo.extend_from_slice(&[220, 110, 40, 255]);
            fifo.extend_from_slice(&0.0f32.to_be_bytes());
            fifo.extend_from_slice(&0.0f32.to_be_bytes());
        }
        // EFB-to-Texture copy of left half (320x480) -> half_scale Rgb565 (160x240) at 0x0010_0000.
        push_bp(&mut fifo, bp::reg::EFB_TL, 0);
        push_bp(&mut fifo, bp::reg::EFB_WH, 319 | (479 << 10));
        push_bp(&mut fifo, bp::reg::EFB_ADDR, 0x0010_0000 >> 5);
        push_bp(&mut fifo, bp::reg::EFB_STRIDE, (160 * 2) >> 5);
        push_bp(&mut fifo, bp::reg::TRIGGER_EFB_COPY, (4 << 4) | (1 << 9)); // Rgb565 + half_scale
        // Bind that half_scale GPU EFB texture on unit 0 and draw it on the right half (x: 0..1).
        push_bp(&mut fifo, bp::reg::SU_SSIZE, 159);
        push_bp(&mut fifo, bp::reg::SU_SSIZE + 1, 239);
        push_bp(&mut fifo, 0x80, 0); // TX_SETMODE0
        push_bp(&mut fifo, 0x88, 159 | (239 << 10) | (4 << 20)); // TX_SETIMAGE0
        push_bp(&mut fifo, 0x94, 0x0010_0000 >> 5); // TX_SETIMAGE3
        push_bp(&mut fifo, bp::reg::TREF, 1 << 6); // enable texmap 0, texcoord 0
        // Stage 0: output tex color (d = 8 = TEXC)
        push_bp(
            &mut fifo,
            bp::reg::TEV_COLOR_ENV,
            8 | (15 << 4) | (15 << 8) | (15 << 12) | (1 << 19),
        );
        push_bp(
            &mut fifo,
            bp::reg::TEV_ALPHA_ENV,
            (4 << 4) | (7 << 7) | (7 << 10) | (7 << 13) | (1 << 19),
        );
        fifo.push(0x80); // QUADS
        fifo.extend_from_slice(&4u16.to_be_bytes());
        for (x, y, u, v) in [
            (0.0f32, 1.0f32, 0.0f32, 0.0f32),
            (1.0, 1.0, 1.0, 0.0),
            (1.0, -1.0, 1.0, 1.0),
            (0.0, -1.0, 0.0, 1.0),
        ] {
            for c in [x, y, -0.5] {
                fifo.extend_from_slice(&c.to_be_bytes());
            }
            fifo.extend_from_slice(&[255, 255, 255, 255]);
            fifo.extend_from_slice(&u.to_be_bytes());
            fifo.extend_from_slice(&v.to_be_bytes());
        }
        // EFB-to-XFB copy (640x480) with `clear = 1`.
        push_bp(&mut fifo, bp::reg::EFB_TL, 0);
        push_bp(&mut fifo, bp::reg::EFB_WH, 639 | (479 << 10));
        push_bp(&mut fifo, bp::reg::EFB_ADDR, 0x0020_0000 >> 5);
        push_bp(&mut fifo, bp::reg::EFB_STRIDE, (640 * 2) >> 5);
        push_bp(&mut fifo, bp::reg::TRIGGER_EFB_COPY, (1 << 11) | (1 << 14)); // clear + XFB
        vk_gx.submit_fifo_with_mem(&fifo, &mut mem1);

        let mut rgba = Vec::new();
        let (w, h) = vk_gx.readout_rgba(&mut rgba);
        assert_eq!((w, h), (640 * 4, 480 * 4));
        let left_px = (((240 * 4) * (640 * 4) + (160 * 4)) as usize) * 4;
        let right_px = (((240 * 4) * (640 * 4) + (480 * 4)) as usize) * 4;
        assert_eq!(&rgba[left_px..left_px + 4], &[220, 110, 40, 255]);
        assert_eq!(
            &rgba[right_px..right_px + 4],
            &[220, 110, 40, 255],
            "4x half_scale GPU-to-GPU EFB-to-Texture blit mismatch"
        );

        // Repeat readout_rgba() without a new frame must return identical pixels (no lost staged slot).
        let mut rgba_repeat = Vec::new();
        let (rw, rh) = vk_gx.readout_rgba(&mut rgba_repeat);
        assert_eq!((rw, rh), (w, h));
        assert_eq!(&rgba_repeat[right_px..right_px + 4], &[220, 110, 40, 255]);

        // 2. RGBA6_Z24 draw with alpha = 0 at 4x Bob: direct fast path must still force alpha = 255
        //    on readout_rgba()!
        let mut fifo2 = Vec::new();
        push_bp(&mut fifo2, bp::reg::ZCONTROL, 1); // RGBA6_Z24
        push_bp(&mut fifo2, bp::reg::TREF, 0);
        push_bp(
            &mut fifo2,
            bp::reg::TEV_COLOR_ENV,
            10 | (15 << 4) | (15 << 8) | (15 << 12) | (1 << 19),
        );
        push_bp(
            &mut fifo2,
            bp::reg::TEV_ALPHA_ENV,
            (5 << 4) | (7 << 7) | (7 << 10) | (7 << 13) | (1 << 19),
        );
        fifo2.push(0x80);
        fifo2.extend_from_slice(&4u16.to_be_bytes());
        for (x, y) in [(-1.0f32, 1.0f32), (1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)] {
            for c in [x, y, -0.5] {
                fifo2.extend_from_slice(&c.to_be_bytes());
            }
            fifo2.extend_from_slice(&[50, 180, 90, 0]); // alpha = 0!
            fifo2.extend_from_slice(&0.0f32.to_be_bytes());
            fifo2.extend_from_slice(&0.0f32.to_be_bytes());
        }
        push_bp(&mut fifo2, bp::reg::EFB_TL, 0);
        push_bp(&mut fifo2, bp::reg::EFB_WH, 639 | (479 << 10));
        push_bp(&mut fifo2, bp::reg::EFB_ADDR, 0x0020_0000 >> 5);
        push_bp(&mut fifo2, bp::reg::EFB_STRIDE, (640 * 2) >> 5);
        push_bp(&mut fifo2, bp::reg::TRIGGER_EFB_COPY, 1 << 14);
        vk_gx.submit_fifo_with_mem(&fifo2, &mut mem1);

        let (w2, h2) = vk_gx.readout_rgba(&mut rgba);
        assert_eq!((w2, h2), (640 * 4, 480 * 4));
        assert_eq!(
            &rgba[left_px..left_px + 4],
            &[50, 180, 90, 255],
            "4x RGBA6_Z24 direct Bob readout must force opaque alpha = 255"
        );

        // 3. Live Bob -> Weave -> Bob switch must cleanly populate prev_field_buf in Weave mode.
        vk_gx.set_config(GxRenderConfig { deinterlace: DeinterlaceMode::Weave, ..cfg });
        vk_gx.submit_fifo_with_mem(&fifo2, &mut mem1);
        let (w3, h3) = vk_gx.readout_rgba(&mut rgba);
        assert_eq!((w3, h3), (640 * 4, 480 * 4));
        vk_gx.set_config(cfg);
        vk_gx.submit_fifo_with_mem(&fifo2, &mut mem1);
        let (w4, h4) = vk_gx.readout_rgba(&mut rgba);
        assert_eq!((w4, h4), (640 * 4, 480 * 4));
        assert_eq!(&rgba[left_px..left_px + 4], &[50, 180, 90, 255]);

        // 4. Pipelined 4x Linux DMA-BUF zero-copy presentation (Frame 1 fallback, Frame 2
        //    pipelined directly inside CopyXfbGpuOnly, duplicate frame returning Ok(None),
        //    and on-demand readout_rgba() reading from `last_dmabuf_snapshot`).
        #[cfg(unix)]
        if vk_gx.info.supports_dmabuf {
            // Frame 1: activates dmabuf_active and copies staged frame.
            let f1 = vk_gx
                .present_dmabuf(640, 480, vec![])
                .expect("present_dmabuf frame 1 failed")
                .expect("expected dmabuf frame 1");
            assert_eq!(f1.size, (640 * 4, 480 * 4));
            // Frame 2: CopyXfbGpuOnly pipelines straight into DMA-BUF slot.
            vk_gx.submit_fifo_with_mem(&fifo, &mut mem1);
            let f2 = vk_gx
                .present_dmabuf(640, 480, vec![f1.id])
                .expect("present_dmabuf frame 2 failed")
                .expect("expected pipelined dmabuf frame 2");
            assert_eq!(f2.size, (640 * 4, 480 * 4));
            // Duplicate vblank with no new XFB copy rotates the ring with the last completed
            // frame so 60 Hz streaming hosts keep delivering smoothly on static/30 FPS scenes.
            let dup = vk_gx
                .present_dmabuf(640, 480, vec![f2.id])
                .expect("present_dmabuf duplicate frame failed")
                .expect("expected repeated dmabuf frame on static vblank");
            assert_eq!(dup.size, (640 * 4, 480 * 4));
            assert_ne!(dup.id, f2.id);
            // On-demand savestate/screenshot readout still sees Frame 2 from last_dmabuf_snapshot.
            let mut snap_rgba = Vec::new();
            let (sw, sh) = vk_gx.readout_rgba(&mut snap_rgba);
            assert_eq!((sw, sh), (640 * 4, 480 * 4));
            assert_eq!(&snap_rgba[right_px..right_px + 4], &[220, 110, 40, 255]);
        }
    }

    #[test]
    fn vulkan_multi_band_xfb_stitching_and_dummy_clear_isolation() {
        let cfg = GxRenderConfig {
            render_scale: 1,
            deinterlace: DeinterlaceMode::Bob,
            fxaa: false,
            ..GxRenderConfig::default()
        };
        let Ok(mut vk_gx) = VulkanGxBackend::new(cfg) else {
            return;
        };
        let mut mem1 = vec![0u8; 4 * 1024 * 1024];

        // Configure VI target to 512x450, line_stride = 1024 at 0x0020_0000
        // (mirrors 3xMSAA half-height EFB games such as Rogue Squadron II/III).
        let xfb_base: u32 = 0x0020_0000;
        let line_stride: u32 = 512 * 2;
        vk_gx.set_vi_xfb_target(xfb_base, 512, 450, line_stride);

        let mut fifo = Vec::new();
        let push_bp = |fifo: &mut Vec<u8>, r: u8, val: u32| {
            fifo.push(opcode::LOAD_BP_REG);
            fifo.extend_from_slice(&(((u32::from(r)) << 24) | (val & 0x00FF_FFFF)).to_be_bytes());
        };
        let push_cp = |fifo: &mut Vec<u8>, r: u8, val: u32| {
            fifo.push(opcode::LOAD_CP_REG);
            fifo.push(r);
            fifo.extend_from_slice(&val.to_be_bytes());
        };
        let push_xf = |fifo: &mut Vec<u8>, addr: u16, words: &[u32]| {
            fifo.push(opcode::LOAD_XF_REG);
            fifo.extend_from_slice(&((words.len() as u16) - 1).to_be_bytes());
            fifo.extend_from_slice(&addr.to_be_bytes());
            for w in words {
                fifo.extend_from_slice(&w.to_be_bytes());
            }
        };
        let f2u = f32::to_bits;

        // Ortho full-screen quad setup, TEV stage 0 outputs vertex color.
        push_xf(
            &mut fifo,
            0x0000,
            &[
                f2u(1.0),
                f2u(0.0),
                f2u(0.0),
                f2u(0.0),
                f2u(0.0),
                f2u(1.0),
                f2u(0.0),
                f2u(0.0),
                f2u(0.0),
                f2u(0.0),
                f2u(1.0),
                f2u(0.0),
            ],
        );
        push_xf(
            &mut fifo,
            xf::addr::PROJECTION,
            &[f2u(1.0), f2u(0.0), f2u(1.0), f2u(0.0), f2u(1.0), f2u(0.0), 1],
        );
        push_xf(&mut fifo, xf::addr::NUM_CHAN, &[1]); // 1 color channel
        push_xf(&mut fifo, xf::addr::COLOR_CHAN_0, &[1]); // color0 = vertex
        push_xf(&mut fifo, xf::addr::ALPHA_CHAN_0, &[1]); // alpha0 = vertex
        push_cp(&mut fifo, 0x50, (1 << 9) | (1 << 13)); // pos + clr0 direct
        push_cp(&mut fifo, 0x70, (1 << 0) | (4 << 1) | (1 << 13) | (5 << 14)); // f32 xyz, rgba8
        push_bp(&mut fifo, bp::reg::GENMODE, 1 << 4); // 1 color chan, 1 TEV stage
        push_bp(&mut fifo, bp::reg::ZMODE, 0);
        push_bp(&mut fifo, bp::reg::BLENDMODE, (1 << 3) | (1 << 4)); // color + alpha write
        push_bp(&mut fifo, bp::reg::TREF, 0);
        push_bp(
            &mut fifo,
            bp::reg::TEV_COLOR_ENV,
            10 | (15 << 4) | (15 << 8) | (15 << 12) | (1 << 19),
        );
        push_bp(
            &mut fifo,
            bp::reg::TEV_ALPHA_ENV,
            (5 << 4) | (7 << 7) | (7 << 10) | (7 << 13) | (1 << 19),
        );

        let emit_quad = |fifo: &mut Vec<u8>, rgba: [u8; 4]| {
            fifo.push(0x80); // Quads
            fifo.extend_from_slice(&4u16.to_be_bytes());
            for (x, y) in [(-1.0f32, 1.0f32), (1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)] {
                for c in [x, y, -0.5] {
                    fifo.extend_from_slice(&c.to_be_bytes());
                }
                fifo.extend_from_slice(&rgba);
            }
        };

        // Band 1: top 512x226 in red -> xfb_base + 0
        emit_quad(&mut fifo, [220, 40, 30, 255]);
        push_bp(&mut fifo, bp::reg::EFB_TL, 0);
        push_bp(&mut fifo, bp::reg::EFB_WH, 511 | (225 << 10));
        push_bp(&mut fifo, bp::reg::EFB_ADDR, xfb_base >> 5);
        push_bp(&mut fifo, bp::reg::EFB_STRIDE, line_stride >> 5);
        push_bp(&mut fifo, bp::reg::TRIGGER_EFB_COPY, (1 << 11) | (1 << 14));

        // Band 2: bottom 512x224 in blue -> xfb_base + 226 * line_stride
        emit_quad(&mut fifo, [30, 80, 230, 255]);
        push_bp(&mut fifo, bp::reg::EFB_TL, 0);
        push_bp(&mut fifo, bp::reg::EFB_WH, 511 | (223 << 10));
        push_bp(&mut fifo, bp::reg::EFB_ADDR, (xfb_base + 226 * line_stride) >> 5);
        push_bp(&mut fifo, bp::reg::EFB_STRIDE, line_stride >> 5);
        push_bp(&mut fifo, bp::reg::TRIGGER_EFB_COPY, (1 << 11) | (1 << 14));

        // Dummy scratch guard-line clear (512x2) to unrelated address (must NOT overwrite XFB!).
        emit_quad(&mut fifo, [0, 255, 0, 255]);
        push_bp(&mut fifo, bp::reg::EFB_TL, 0);
        push_bp(&mut fifo, bp::reg::EFB_WH, 511 | (1 << 10));
        push_bp(&mut fifo, bp::reg::EFB_ADDR, 0x0038_0000 >> 5);
        push_bp(&mut fifo, bp::reg::EFB_STRIDE, line_stride >> 5);
        push_bp(&mut fifo, bp::reg::TRIGGER_EFB_COPY, (1 << 11) | (1 << 14));

        vk_gx.submit_fifo_with_mem(&fifo, &mut mem1);

        let mut rgba = Vec::new();
        let (w, h) = vk_gx.readout_rgba(&mut rgba);
        assert_eq!((w, h), (512, 450), "stitched XFB must match full VI target dimensions");
        let top_px = ((100 * 512 + 256) as usize) * 4;
        let bot_px = ((340 * 512 + 256) as usize) * 4;
        assert_eq!(&rgba[top_px..top_px + 4], &[220, 40, 30, 255], "top band mismatch");
        assert_eq!(&rgba[bot_px..bot_px + 4], &[30, 80, 230, 255], "bottom band mismatch");
    }

    #[test]
    fn vulkan_multi_palette_c4_same_batch_preserves_distinct_tluts() {
        let cfg = GxRenderConfig {
            render_scale: 1,
            deinterlace: DeinterlaceMode::Bob,
            fxaa: false,
            ..GxRenderConfig::default()
        };
        let Ok(mut vk_gx) = VulkanGxBackend::new(cfg) else {
            return;
        };
        let mut mem1 = vec![0u8; 4 * 1024 * 1024];

        // One 8x8 C4 texture at 0x0010_0000 filled with index 1 (0x11 per byte).
        let tex_addr: u32 = 0x0010_0000;
        mem1[tex_addr as usize..tex_addr as usize + 32].fill(0x11);

        // Two RGB565 TLUTs in MEM1 loaded to the SAME TMEM offset 0 in the same batch:
        // Palette A (0x0011_0000): index 1 = pure red (0xF800)
        // Palette B (0x0011_0100): index 1 = pure blue (0x001F)
        let pal_a_addr: u32 = 0x0011_0000;
        let pal_b_addr: u32 = 0x0011_0100;
        mem1[pal_a_addr as usize + 2..pal_a_addr as usize + 4]
            .copy_from_slice(&0xF800u16.to_be_bytes());
        mem1[pal_b_addr as usize + 2..pal_b_addr as usize + 4]
            .copy_from_slice(&0x001Fu16.to_be_bytes());

        let mut fifo = Vec::new();
        let push_bp = |fifo: &mut Vec<u8>, r: u8, val: u32| {
            fifo.push(opcode::LOAD_BP_REG);
            fifo.extend_from_slice(&(((u32::from(r)) << 24) | (val & 0x00FF_FFFF)).to_be_bytes());
        };
        let push_cp = |fifo: &mut Vec<u8>, r: u8, val: u32| {
            fifo.push(opcode::LOAD_CP_REG);
            fifo.push(r);
            fifo.extend_from_slice(&val.to_be_bytes());
        };
        let push_xf = |fifo: &mut Vec<u8>, addr: u16, words: &[u32]| {
            fifo.push(opcode::LOAD_XF_REG);
            fifo.extend_from_slice(&((words.len() as u16) - 1).to_be_bytes());
            fifo.extend_from_slice(&addr.to_be_bytes());
            for w in words {
                fifo.extend_from_slice(&w.to_be_bytes());
            }
        };
        let f2u = f32::to_bits;

        push_xf(
            &mut fifo,
            0x0000,
            &[
                f2u(1.0),
                f2u(0.0),
                f2u(0.0),
                f2u(0.0),
                f2u(0.0),
                f2u(1.0),
                f2u(0.0),
                f2u(0.0),
                f2u(0.0),
                f2u(0.0),
                f2u(1.0),
                f2u(0.0),
            ],
        );
        push_xf(
            &mut fifo,
            xf::addr::PROJECTION,
            &[f2u(1.0), f2u(0.0), f2u(1.0), f2u(0.0), f2u(1.0), f2u(0.0), 1],
        );
        push_xf(&mut fifo, xf::addr::NUM_CHAN, &[0]);
        push_xf(&mut fifo, xf::addr::NUM_TEX_GENS, &[1]);
        push_xf(&mut fifo, xf::addr::TEX_MTX_INFO, &[5 << 7]); // direct tex0
        push_cp(&mut fifo, 0x50, 1 << 9); // pos direct
        push_cp(&mut fifo, 0x60, 1); // tex0 direct
        push_cp(&mut fifo, 0x70, 1 | (4 << 1) | (1 << 21) | (4 << 22)); // f32 xyz, f32 st
        push_bp(&mut fifo, bp::reg::GENMODE, 1); // 1 texgen, 1 TEV stage
        push_bp(&mut fifo, bp::reg::ZMODE, 0);
        push_bp(&mut fifo, bp::reg::BLENDMODE, (1 << 3) | (1 << 4));
        push_bp(&mut fifo, bp::reg::SU_SSIZE, 7);
        push_bp(&mut fifo, bp::reg::SU_SSIZE + 1, 7);
        push_bp(&mut fifo, 0x80, 0); // TX_SETMODE0
        push_bp(&mut fifo, 0x88, 7 | (7 << 10) | (8 << 20)); // 8x8 C4
        push_bp(&mut fifo, 0x94, tex_addr >> 5); // TX_SETIMAGE3
        push_bp(&mut fifo, 0x98, 1 << 10); // TX_SETTLUT: tmem_offset=0, fmt=RGB565 (1)
        push_bp(&mut fifo, bp::reg::TREF, (1 << 6) | (7 << 7)); // tex0 enabled, texcoord0
        // Stage 0: output TEXC (d = 8)
        push_bp(
            &mut fifo,
            bp::reg::TEV_COLOR_ENV,
            8 | (15 << 4) | (15 << 8) | (15 << 12) | (1 << 19),
        );
        push_bp(
            &mut fifo,
            bp::reg::TEV_ALPHA_ENV,
            (4 << 4) | (7 << 7) | (7 << 10) | (7 << 13) | (1 << 19),
        );

        let emit_quad = |fifo: &mut Vec<u8>, x0: f32, x1: f32| {
            fifo.push(0x80);
            fifo.extend_from_slice(&4u16.to_be_bytes());
            for (x, y, u, v) in [
                (x0, 1.0f32, 0.0f32, 0.0f32),
                (x1, 1.0, 1.0, 0.0),
                (x1, -1.0, 1.0, 1.0),
                (x0, -1.0, 0.0, 1.0),
            ] {
                for c in [x, y, -0.5, u, v] {
                    fifo.extend_from_slice(&c.to_be_bytes());
                }
            }
        };

        // Draw 1 (left half): load Palette A -> TMEM offset 0, draw red quad.
        push_bp(&mut fifo, bp::reg::LOAD_TLUT_0, pal_a_addr >> 5);
        push_bp(&mut fifo, bp::reg::LOAD_TLUT_1, 1 << 10); // tmem_offset=0, 1 line (32B)
        emit_quad(&mut fifo, -1.0, 0.0);

        // Draw 2 (right half): overwrite TMEM offset 0 with Palette B, draw blue quad.
        push_bp(&mut fifo, bp::reg::LOAD_TLUT_0, pal_b_addr >> 5);
        push_bp(&mut fifo, bp::reg::LOAD_TLUT_1, 1 << 10); // SAME tmem_offset=0!
        emit_quad(&mut fifo, 0.0, 1.0);

        // Copy EFB -> XFB
        push_bp(&mut fifo, bp::reg::EFB_TL, 0);
        push_bp(&mut fifo, bp::reg::EFB_WH, 639 | (479 << 10));
        push_bp(&mut fifo, bp::reg::EFB_ADDR, 0x0020_0000 >> 5);
        push_bp(&mut fifo, bp::reg::EFB_STRIDE, (640 * 2) >> 5);
        push_bp(&mut fifo, bp::reg::TRIGGER_EFB_COPY, 1 << 14);

        vk_gx.submit_fifo_with_mem(&fifo, &mut mem1);

        let mut rgba = Vec::new();
        let (w, h) = vk_gx.readout_rgba(&mut rgba);
        assert_eq!((w, h), (640, 480));
        let left_px = (240 * 640 + 160) * 4;
        let right_px = (240 * 640 + 480) * 4;
        assert_eq!(
            &rgba[left_px..left_px + 4],
            &[255, 0, 0, 255],
            "left quad must preserve Palette A (red) instead of being clobbered by Palette B"
        );
        assert_eq!(
            &rgba[right_px..right_px + 4],
            &[0, 0, 255, 255],
            "right quad must sample Palette B (blue)"
        );
    }

    #[test]
    fn texture_cache_tmem_preload_aliases_gpu_efb_copy_and_selective_invalidation() {
        let mut cache = TextureCache::new();
        let mem1 = vec![0u8; 0x0020_0000];
        let mut bp = BpState::default();

        // Register a 128x128 RGB565 GPU EFB-to-Texture copy at 0x0010_0000.
        let efb_key = cache.register_efb_copy(0x0010_0000, 128, 128, 4, 1024, 32_768, &mem1);

        // Preload a regular non-EFB 4x4 RGB565 texture at TMEM 0x1000.
        bp.tmem[0x1000..0x1020].fill(0xFF);
        bp.tex_units[1].image0 = 3 | (3 << 10) | (4 << 20);
        bp.tex_units[1].image1 = (0x1000 >> 5) | (1 << 21);
        let (_, updated) = cache.resolve_unit(&bp, &mem1, 1).expect("regular manual TMEM");
        assert!(updated);

        // Preload the EFB copy from 0x0010_0000 into TMEM 0x71FE0 (`type=2`, `count=1024`).
        bp.regs[bp::reg::PRELOAD_ADDR as usize] = 0x0010_0000 >> 5;
        bp.regs[bp::reg::PRELOAD_TMEM_EVEN as usize] = 0x71FE0 / 32;
        bp.regs[bp::reg::PRELOAD_MODE as usize] = (2 << 15) | 1024;
        cache.on_tmem_preload(&bp);

        // Unit 0 samples manual TMEM at 0x71FE0 -> must hit GPU EFB copy directly!
        bp.tex_units[0].image0 = 127 | (127 << 10) | (4 << 20);
        bp.tex_units[0].image1 = (0x71FE0 >> 5) | (1 << 21);
        match cache.resolve_unit_or_efb(&bp, &mem1, 0) {
            Some(ResolvedTexture::GpuEfb(k)) => assert_eq!(k, efb_key),
            other => panic!("expected GpuEfb alias for preloaded EFB copy, got {other:?}"),
        }

        // Unrelated manual TMEM texture at 0x1000 must still be cached (hit without re-decode).
        let (_, updated2) = cache.resolve_unit(&bp, &mem1, 1).expect("still cached");
        assert!(
            !updated2,
            "selective TMEM preload invalidation must preserve non-overlapping slots"
        );

        // Overwriting 0x71FE0 with a non-EFB address clears the EFB alias.
        bp.regs[bp::reg::PRELOAD_ADDR as usize] = 0x0015_0000 >> 5;
        cache.on_tmem_preload(&bp);
        assert!(matches!(
            cache.resolve_unit_or_efb(&bp, &mem1, 0),
            Some(ResolvedTexture::Decoded(_, _))
        ));
    }

    #[test]
    fn vulkan_oversized_depth_range_and_spotlight_dir_overflow_sanitization() {
        let Ok(mut vk_gx) = VulkanGxBackend::new(GxRenderConfig::default()) else {
            return;
        };
        if !vk_gx.info.supports_depth_clamp_clip {
            return;
        }
        let mut mem1 = vec![0u8; 0x0040_0000];
        let mut fifo = Vec::new();
        let push_bp = |fifo: &mut Vec<u8>, r: u8, val: u32| {
            fifo.push(opcode::LOAD_BP_REG);
            fifo.extend_from_slice(&(((u32::from(r)) << 24) | (val & 0x00FF_FFFF)).to_be_bytes());
        };
        let push_cp = |fifo: &mut Vec<u8>, r: u8, val: u32| {
            fifo.push(opcode::LOAD_CP_REG);
            fifo.push(r);
            fifo.extend_from_slice(&val.to_be_bytes());
        };
        let push_xf = |fifo: &mut Vec<u8>, addr: u16, words: &[u32]| {
            fifo.push(opcode::LOAD_XF_REG);
            fifo.extend_from_slice(&((words.len() as u16) - 1).to_be_bytes());
            fifo.extend_from_slice(&addr.to_be_bytes());
            for w in words {
                fifo.extend_from_slice(&w.to_be_bytes());
            }
        };
        let f2u = f32::to_bits;

        push_xf(
            &mut fifo,
            0x0000,
            &[
                f2u(1.0),
                f2u(0.0),
                f2u(0.0),
                f2u(0.0),
                f2u(0.0),
                f2u(1.0),
                f2u(0.0),
                f2u(0.0),
                f2u(0.0),
                f2u(0.0),
                f2u(1.0),
                f2u(0.0),
            ],
        );
        push_xf(
            &mut fifo,
            0x0400,
            &[
                f2u(1.0),
                f2u(0.0),
                f2u(0.0),
                f2u(0.0),
                f2u(1.0),
                f2u(0.0),
                f2u(0.0),
                f2u(0.0),
                f2u(1.0),
            ],
        );
        push_xf(
            &mut fifo,
            xf::addr::PROJECTION,
            &[f2u(1.0), f2u(0.0), f2u(1.0), f2u(0.0), f2u(1.0), f2u(0.0), 1],
        );
        // Light 0: white sun at +Z with uninitialized garbage direction `[5.76e29, -3.86e36, -7.64e12]`
        // and `cos_att = [1, 0, 0]`, `dist_att = [1, 0, 0]` (matches Rogue Leader Death Star sun).
        push_xf(
            &mut fifo,
            0x0600,
            &[
                0,
                0,
                0,
                0xFFFF_FFFF,
                f2u(1.0),
                f2u(0.0),
                f2u(0.0),
                f2u(1.0),
                f2u(0.0),
                f2u(0.0),
                f2u(0.0),
                f2u(0.0),
                f2u(1000.0),
                f2u(5.76e29),
                f2u(-3.86e36),
                f2u(-7.64e12),
            ],
        );
        push_xf(&mut fifo, xf::addr::NUM_CHAN, &[1]);
        push_xf(&mut fifo, xf::addr::NUM_TEX_GENS, &[0]);
        push_xf(&mut fifo, xf::addr::AMB_COLOR_0, &[0x0000_00FF]);
        push_xf(&mut fifo, xf::addr::MAT_COLOR_0, &[0x00FF_00FF]);
        // Color chan 0: mat=reg, enable_light=1, light0=1, amb=reg, diff=clamp(2), attn=spot(3) -> 0x706
        push_xf(&mut fifo, xf::addr::COLOR_CHAN_0, &[0x0706]);
        push_xf(&mut fifo, xf::addr::ALPHA_CHAN_0, &[0x0000]);
        push_cp(&mut fifo, 0x50, (1 << 9) | (1 << 11)); // pos + normal direct
        push_cp(&mut fifo, 0x60, 0);
        push_cp(&mut fifo, 0x70, 1 | (4 << 1) | (4 << 10)); // f32 xyz, f32 nrm
        push_bp(&mut fifo, bp::reg::GENMODE, 1 << 4); // 1 color chan, 1 TEV stage
        push_bp(&mut fifo, bp::reg::ZMODE, 1 | (1 << 1) | (1 << 4)); // Z_TEST=LESS, Z_WRITE=1
        push_bp(&mut fifo, bp::reg::BLENDMODE, (1 << 3) | (1 << 4));
        push_bp(&mut fifo, bp::reg::TREF, 0); // RAS0
        push_bp(
            &mut fifo,
            bp::reg::TEV_COLOR_ENV,
            10 | (15 << 4) | (15 << 8) | (15 << 12) | (1 << 19), // d = RASC
        );
        push_bp(
            &mut fifo,
            bp::reg::TEV_ALPHA_ENV,
            (5 << 4) | (7 << 7) | (7 << 10) | (7 << 13) | (1 << 19),
        );

        let emit_quad_z = |fifo: &mut Vec<u8>, z: f32| {
            fifo.push(0x80);
            fifo.extend_from_slice(&4u16.to_be_bytes());
            for (x, y) in [(-1.0f32, 1.0f32), (1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)] {
                for c in [x, y, z, 0.0, 0.0, 1.0] {
                    fifo.extend_from_slice(&c.to_be_bytes());
                }
            }
        };

        // Draw 1: Background quad (red) with 10x oversized viewport Z (`far_z=z_range=167_772_144`)
        // at `z = -0.5` -> Flipper depth `10 + (-0.5)*10 = 5.0` -> clamped to `1.0` (far plane).
        push_xf(&mut fifo, xf::addr::MAT_COLOR_0, &[0xFF00_00FF]);
        push_xf(
            &mut fifo,
            xf::addr::VIEWPORT,
            &[
                f2u(320.0),
                f2u(-240.0),
                f2u(167_772_144.0),
                f2u(320.0 + 342.0),
                f2u(240.0 + 342.0),
                f2u(167_772_144.0),
            ],
        );
        emit_quad_z(&mut fifo, -0.5);

        // Draw 2: Foreground quad (lit green by spotlight 0!) with standard viewport Z at `z = -0.2`
        // (`depth = 0.8 < 1.0`), which must pass `Z_TEST = LESS` and be brightly lit (no NaN!).
        push_xf(&mut fifo, xf::addr::MAT_COLOR_0, &[0x00FF_00FF]);
        push_xf(
            &mut fifo,
            xf::addr::VIEWPORT,
            &[
                f2u(320.0),
                f2u(-240.0),
                f2u(16_777_215.0),
                f2u(320.0 + 342.0),
                f2u(240.0 + 342.0),
                f2u(16_777_215.0),
            ],
        );
        emit_quad_z(&mut fifo, -0.2);

        push_bp(&mut fifo, bp::reg::EFB_TL, 0);
        push_bp(&mut fifo, bp::reg::EFB_WH, 639 | (479 << 10));
        push_bp(&mut fifo, bp::reg::EFB_ADDR, 0x0020_0000 >> 5);
        push_bp(&mut fifo, bp::reg::EFB_STRIDE, (640 * 2) >> 5);
        push_bp(&mut fifo, bp::reg::TRIGGER_EFB_COPY, 1 << 14);

        vk_gx.submit_fifo_with_mem(&fifo, &mut mem1);

        let mut rgba = Vec::new();
        let (w, h) = vk_gx.readout_rgba(&mut rgba);
        assert_eq!((w, h), (640, 480));
        let px = (240 * 640 + 320) * 4;
        assert!(
            rgba[px] < 16 && rgba[px + 1] > 230 && rgba[px + 2] < 16,
            "foreground lit quad must pass depth test over oversized-Z background and not black out from light.dir overflow, got {:?}",
            &rgba[px..px + 4]
        );
    }

    #[test]
    fn texture_cache_partial_efb_subband_parent_matching() {
        let mut cache = TextureCache::new();
        let mem1 = vec![0u8; 0x0040_0000];
        let mut bp = BpState::default();

        // Register a 640x480 RGB565 GPU EFB-to-Tex parent at 0x0010_0000 (stride 5120 = 4 rows).
        let base_addr = 0x0010_0000u32;
        let stride = 5120u32;
        let byte_len = stride * (480 / 4);
        let parent_key = cache.register_efb_copy(base_addr, 640, 480, 4, stride, byte_len, &mem1);

        // Sub-band copy at +240 scanlines (`+60 * 5120 = +0x4B000`) matches parent at `dst_y = 240`.
        let sub_addr = base_addr + 60 * stride;
        let found = cache.find_overlapping_efb_parent(sub_addr, 640, 4, stride, 4);
        assert_eq!(found, Some((parent_key, 240)));

        // Non-matching stride, format, or unaligned offset must not match.
        assert_eq!(cache.find_overlapping_efb_parent(sub_addr + 32, 640, 4, stride, 4), None);
        assert_eq!(cache.find_overlapping_efb_parent(sub_addr, 640, 6, stride, 4), None);
        assert_eq!(cache.find_overlapping_efb_parent(sub_addr, 320, 4, stride, 4), None);

        // Invalidating CPU entries for the sub-band preserves the parent GPU EFB copy.
        cache.invalidate_cpu_entries_range(sub_addr, byte_len);
        bp.write_reg(0x88, 639 | (479 << 10) | (4 << 20));
        bp.write_reg(0x94, base_addr >> 5);
        assert!(matches!(
            cache.resolve_unit_or_efb(&bp, &mem1, 0),
            Some(ResolvedTexture::GpuEfb(k)) if k == parent_key
        ));
    }

    #[cfg(unix)]
    #[test]
    fn headless_vulkan_discard_unpresented_shared_slots_never_deadlocks() {
        let Ok(devices) = enumerate_devices() else {
            return;
        };
        if devices.is_empty() {
            return;
        }
        let Ok(mut vk_gx) = VulkanGxBackend::new(GxRenderConfig::default()) else {
            return;
        };
        if !vk_gx.info.supports_sharing {
            return;
        }
        // Simulate presenting frames into the 4-slot shared ring and discarding them
        // (as happens on live savestate load or reset before OpenGL ever waits on
        // `ready_sem` or signals `released_sem`). Cycling 10 times wraps the 4-slot ring
        // more than twice and would permanently deadlock the GPU queue if slots were
        // mistakenly marked `FreeReleased` instead of reclaimed via `discard_shared_slots`.
        for _ in 0..10 {
            let present = vk_gx
                .present_shared(640, 480, Vec::new())
                .expect("present_shared")
                .expect("free shared slot");
            vk_gx.discard_shared_slots(vec![present.frame.id]);
            vk_gx.on_state_loaded();
        }
    }

    #[test]
    fn headless_vulkan_async_efb_ram_sync_populates_mem1_without_midframe_stall() {
        let Ok(devices) = enumerate_devices() else {
            return;
        };
        if devices.is_empty() {
            return;
        }
        let cfg = GxRenderConfig { render_scale: 2, ..GxRenderConfig::default() };
        let Ok(mut vk_gx) = VulkanGxBackend::new(cfg) else {
            return;
        };
        let mut mem1 = vec![0u8; 4 * 1024 * 1024];

        let push_bp = |fifo: &mut Vec<u8>, r: u8, val: u32| {
            fifo.push(opcode::LOAD_BP_REG);
            fifo.extend_from_slice(&(((u32::from(r)) << 24) | (val & 0x00FF_FFFF)).to_be_bytes());
        };

        // Frame 1: clear EFB to solid bright green + Z=0x7F8000 and present XFB so `has_presented_xfb == true`.
        let mut f1 = Vec::new();
        push_bp(&mut f1, bp::reg::ZCONTROL, 0); // RGB8_Z24
        push_bp(&mut f1, bp::reg::ZMODE, 1 | (7 << 1) | (1 << 4)); // enable depth write for clear
        push_bp(&mut f1, bp::reg::BLENDMODE, (1 << 3) | (1 << 4)); // enable color + alpha clear
        push_bp(&mut f1, bp::reg::EFB_TL, 0);
        push_bp(&mut f1, bp::reg::EFB_WH, ((479u32) << 10) | 639);
        push_bp(&mut f1, bp::reg::EFB_STRIDE, (640 * 2) >> 5);
        push_bp(&mut f1, bp::reg::EFB_ADDR, 0x0010_0000 >> 5);
        push_bp(&mut f1, bp::reg::CLEAR_AR, (0xFFu32 << 8) | 0x20); // A=255, R=32
        push_bp(&mut f1, bp::reg::CLEAR_GB, (0xE0u32 << 8) | 0x40); // G=224, B=64
        push_bp(&mut f1, bp::reg::CLEAR_Z, 0x007F_8000);
        push_bp(&mut f1, bp::reg::TRIGGER_EFB_COPY, (1 << 14) | (1 << 11)); // XFB copy + clear
        vk_gx.submit_fifo_with_mem(&f1, &mut mem1);
        let mut rgba = Vec::new();
        let _ = vk_gx.readout_rgba(&mut rgba);
        assert!(vk_gx.has_presented_xfb());

        // Frame 2: issue unseen 2x2 CPU-read EFB copies (color + Z24 depth, matching Double Dash
        // sun/light occlusion queries) after XFB present. These enqueue asynchronously via
        // `AsyncEfbRamSync` with zero mid-frame fence stalls and populate MEM1 once the slot finishes.
        let color_addr: usize = 0x0020_0000;
        let depth_addr: usize = 0x0020_0100;
        let mut f2 = Vec::new();
        push_bp(&mut f2, bp::reg::EFB_TL, 0);
        push_bp(&mut f2, bp::reg::EFB_WH, (1u32 << 10) | 1); // 2x2
        push_bp(&mut f2, bp::reg::EFB_STRIDE, 64 >> 5);
        push_bp(&mut f2, bp::reg::ZCONTROL, 0); // RGB8_Z24 color
        push_bp(&mut f2, bp::reg::EFB_ADDR, (color_addr as u32) >> 5);
        push_bp(&mut f2, bp::reg::TRIGGER_EFB_COPY, 6 << 4); // RGBA8 color copy
        push_bp(&mut f2, bp::reg::ZCONTROL, 3); // Z24 depth
        push_bp(&mut f2, bp::reg::EFB_ADDR, (depth_addr as u32) >> 5);
        push_bp(&mut f2, bp::reg::TRIGGER_EFB_COPY, 6 << 4); // Z24X8 depth copy
        push_bp(&mut f2, bp::reg::ZCONTROL, 0);
        push_bp(&mut f2, bp::reg::EFB_WH, ((479u32) << 10) | 639);
        push_bp(&mut f2, bp::reg::EFB_STRIDE, (640 * 2) >> 5);
        push_bp(&mut f2, bp::reg::EFB_ADDR, 0x0010_0000 >> 5);
        push_bp(&mut f2, bp::reg::TRIGGER_EFB_COPY, 1 << 14);
        vk_gx.submit_fifo_with_mem(&f2, &mut mem1);
        let _ = vk_gx.readout_rgba(&mut rgba);
        // Drain completed async EFB-to-RAM readbacks on the next FIFO call.
        vk_gx.submit_fifo_with_mem(&[], &mut mem1);

        // RGBA8 4x4 block in MEM1 stores AR bytes in [0..32] and GB bytes in [32..64].
        // Top-left pixel (0, 0) must reflect the cleared (A=255, R=32, G=224, B=64).
        assert_eq!(mem1[color_addr], 0xFF, "expected async EFB-to-RAM A=255");
        assert!(
            mem1[color_addr + 1].abs_diff(0x20) <= 4
                && mem1[color_addr + 32].abs_diff(0xE0) <= 4
                && mem1[color_addr + 33].abs_diff(0x40) <= 4,
            "expected async EFB-to-RAM RGB~(32,224,64), got R={} G={} B={}",
            mem1[color_addr + 1],
            mem1[color_addr + 32],
            mem1[color_addr + 33]
        );
        // Z24X8 4x4 block stores (A=255, R=Z_hi) in [0..32] and (G=Z_mid, B=Z_lo) in [32..64].
        let z24 = (u32::from(mem1[depth_addr + 1]) << 16)
            | (u32::from(mem1[depth_addr + 32]) << 8)
            | u32::from(mem1[depth_addr + 33]);
        assert!(
            z24.abs_diff(0x007F_8000) <= 0x100,
            "expected async Z24 depth ~0x7F8000, got {z24:#08x}"
        );
    }
}
