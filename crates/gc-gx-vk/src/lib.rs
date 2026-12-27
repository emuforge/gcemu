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
pub mod vulkan;
mod worker;

use std::path::PathBuf;
use std::sync::mpsc;
use std::thread::JoinHandle;

use gc_gx::bp::{BpState, PixelFormat, reg};
use gc_gx::cp::CpState;
use gc_gx::events::{DrawPacket, EfbCopyRequest, GxEventSink, Primitive};
use gc_gx::fifo::{GxFrontend, GxState};
use gc_gx::pe::PeState;
use gc_gx::texture::{XfbScratch, encode_efb_to_xfb};
use gc_gx::xf::{OutputVertex, XfState};
use gc_types::map::{EFB_HEIGHT, EFB_WIDTH};
use gc_types::{GxBackend, GxRenderConfig, IrqLine, PiIrq};

use crate::cache::{PipelineKey, ResolvedTexture, TextureCache};
use crate::shaders::{GpuVertex, TevUniforms};
#[cfg(unix)]
pub use crate::share::{DmabufFrame, SharedBufferExport, SharedFrame, SharedPresent};
pub use crate::vulkan::{DeviceInfo, DeviceKind, enumerate_devices};
pub use crate::worker::WorkerInitInfo;
use crate::worker::{
    BoundTexSlot, EfbClearCmd, GpuDrawCall, GpuEfbCopyTexCmd, GxBatchOp, GxCmd, GxFrameBatch,
    MAX_SLOT_DRAWS, MAX_SLOT_EFB_COPIES, MAX_SLOT_INDICES, MAX_SLOT_VERTICES, TextureUpload,
    pack_sampler_idx, spawn_worker,
};

/// Fast snapshot of the GX state used by the most recent draw call so consecutive
/// display-list primitives with identical state coalesce in ~35 ns without rebuilding
/// `TevUniforms`, recomputing `PipelineKey`, or looking up `TextureCache`.
#[derive(Clone, Debug)]
struct LastDrawState {
    valid: bool,
    bp_regs: [u32; 256],
    tev_colors: [[i16; 4]; 4],
    tev_konst: [[i16; 4]; 4],
    tex_unit_words: [[u32; 7]; 8],
    vp_bits: [u32; 6],
    prim_is_pt_line: bool,
    tex_epoch: u64,
    render_scale: u32,
}

impl Default for LastDrawState {
    fn default() -> Self {
        Self {
            valid: false,
            bp_regs: [0; 256],
            tev_colors: [[0; 4]; 4],
            tev_konst: [[0; 4]; 4],
            tex_unit_words: [[0; 7]; 8],
            vp_bits: [0; 6],
            prim_is_pt_line: false,
            tex_epoch: 0,
            render_scale: 0,
        }
    }
}

impl LastDrawState {
    #[inline]
    fn matches(
        &self,
        xf: &XfState,
        bp: &BpState,
        prim_is_pt_line: bool,
        tex_epoch: u64,
        render_scale: u32,
    ) -> bool {
        if !self.valid
            || self.prim_is_pt_line != prim_is_pt_line
            || self.tex_epoch != tex_epoch
            || self.render_scale != render_scale
        {
            return false;
        }
        let vp = [
            xf.viewport.wd.to_bits(),
            xf.viewport.ht.to_bits(),
            xf.viewport.z_range.to_bits(),
            xf.viewport.x_orig.to_bits(),
            xf.viewport.y_orig.to_bits(),
            xf.viewport.far_z.to_bits(),
        ];
        if self.vp_bits != vp
            || self.tev_colors != bp.tev_colors
            || self.tev_konst != bp.tev_konst
            || self.bp_regs != bp.regs
        {
            return false;
        }
        for (i, tu) in bp.tex_units.iter().enumerate() {
            let cur = [tu.mode0, tu.mode1, tu.image0, tu.image1, tu.image2, tu.image3, tu.tlut];
            if self.tex_unit_words[i] != cur {
                return false;
            }
        }
        true
    }

    #[inline]
    fn capture(
        &mut self,
        xf: &XfState,
        bp: &BpState,
        prim_is_pt_line: bool,
        tex_epoch: u64,
        render_scale: u32,
    ) {
        self.valid = true;
        self.bp_regs = bp.regs;
        self.tev_colors = bp.tev_colors;
        self.tev_konst = bp.tev_konst;
        for (i, tu) in bp.tex_units.iter().enumerate() {
            self.tex_unit_words[i] =
                [tu.mode0, tu.mode1, tu.image0, tu.image1, tu.image2, tu.image3, tu.tlut];
        }
        self.vp_bits = [
            xf.viewport.wd.to_bits(),
            xf.viewport.ht.to_bits(),
            xf.viewport.z_range.to_bits(),
            xf.viewport.x_orig.to_bits(),
            xf.viewport.y_orig.to_bits(),
            xf.viewport.far_z.to_bits(),
        ];
        self.prim_is_pt_line = prim_is_pt_line;
        self.tex_epoch = tex_epoch;
        self.render_scale = render_scale;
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
    recycle_rx: mpsc::Receiver<GxFrameBatch>,
    worker_handle: Option<JoinHandle<()>>,
    active_batch: GxFrameBatch,
    last_draw_state: Box<LastDrawState>,
    xfb_scratch: XfbScratch,
    xfb_rgba_scratch: Vec<u8>,
    last_rgba: Vec<u8>,
    last_width: u32,
    last_height: u32,
    odd_field: bool,
    use_specialized: bool,
    used_shared_present: bool,
    snapshot_dirty: bool,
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
            recycle_rx: spawned.recycle_rx,
            worker_handle: Some(spawned.handle),
            active_batch: GxFrameBatch::new(),
            last_draw_state: Box::default(),
            xfb_scratch: XfbScratch::default(),
            xfb_rgba_scratch: Vec::with_capacity((EFB_WIDTH as usize) * (EFB_HEIGHT as usize) * 4),
            last_rgba: vec![0u8; (init_w as usize) * (init_h as usize) * 4],
            last_width: init_w,
            last_height: init_h,
            odd_field: false,
            use_specialized: true,
            used_shared_present: false,
            snapshot_dirty: false,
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

    /// Selects whether to compile specialized per-state TEV pipelines (`true`) or
    /// always use the precompiled 16-stage ubershader (`false`).
    pub fn set_use_specialized_pipelines(&mut self, enable: bool) {
        self.use_specialized = enable;
    }

    /// Submits raw GX FIFO bytes with full MEM1 access for display lists, indexed
    /// vertices, textures, and EFB copies.
    pub fn submit_fifo_with_mem(&mut self, bytes: &[u8], mem1: &mut [u8]) {
        let mut collector = VkBatchCollector {
            tex_cache: &mut self.tex_cache,
            batch: &mut self.active_batch,
            last_draw_state: &mut self.last_draw_state,
            cmd_tx: &self.cmd_tx,
            recycle_rx: &self.recycle_rx,
            xfb_scratch: &mut self.xfb_scratch,
            xfb_rgba_scratch: &mut self.xfb_rgba_scratch,
            last_rgba: &mut self.last_rgba,
            last_width: &mut self.last_width,
            last_height: &mut self.last_height,
            odd_field: &mut self.odd_field,
            render_scale: self.config.render_scale.clamp(1, 8),
            fxaa: self.config.fxaa,
            use_specialized: self.use_specialized,
            used_shared_present: self.used_shared_present,
            snapshot_dirty: &mut self.snapshot_dirty,
        };
        self.frontend.submit_fifo_to(bytes, mem1, &mut collector);
    }

    /// Drains the MEM1 GP FIFO ring buffer (`CPReadPointer` -> `CPWritePointer` /
    /// `CPBreakpoint`) into the Vulkan renderer.
    pub fn process_gp_fifo(&mut self, mem1: &mut [u8]) {
        let mut collector = VkBatchCollector {
            tex_cache: &mut self.tex_cache,
            batch: &mut self.active_batch,
            last_draw_state: &mut self.last_draw_state,
            cmd_tx: &self.cmd_tx,
            recycle_rx: &self.recycle_rx,
            xfb_scratch: &mut self.xfb_scratch,
            xfb_rgba_scratch: &mut self.xfb_rgba_scratch,
            last_rgba: &mut self.last_rgba,
            last_width: &mut self.last_width,
            last_height: &mut self.last_height,
            odd_field: &mut self.odd_field,
            render_scale: self.config.render_scale.clamp(1, 8),
            fxaa: self.config.fxaa,
            use_specialized: self.use_specialized,
            used_shared_present: self.used_shared_present,
            snapshot_dirty: &mut self.snapshot_dirty,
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
        let batch = self.take_active_batch();
        let (tx, rx) = mpsc::sync_channel(1);
        self.odd_field = !self.odd_field;
        self.cmd_tx
            .send(GxCmd::PresentShared {
                batch,
                src_left: 0,
                src_top: 0,
                src_width: width.clamp(1, EFB_WIDTH),
                src_height: height.clamp(1, EFB_HEIGHT),
                odd_field: self.odd_field,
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

    /// Renders the latest EFB rectangle into an exported Linux DMA-BUF ring slot.
    #[cfg(unix)]
    pub fn present_dmabuf(
        &mut self,
        width: u16,
        height: u16,
        released_ids: Vec<u32>,
    ) -> Result<Option<DmabufFrame>, String> {
        let batch = self.take_active_batch();
        let (tx, rx) = mpsc::sync_channel(1);
        self.odd_field = !self.odd_field;
        self.cmd_tx
            .send(GxCmd::PresentDmabuf {
                batch,
                src_left: 0,
                src_top: 0,
                src_width: width.clamp(1, EFB_WIDTH),
                src_height: height.clamp(1, EFB_HEIGHT),
                odd_field: self.odd_field,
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

    fn take_active_batch(&mut self) -> GxFrameBatch {
        self.last_draw_state.valid = false;
        let replacement = self.recycle_rx.try_recv().unwrap_or_else(|_| GxFrameBatch::new());
        std::mem::replace(&mut self.active_batch, replacement)
    }
}

impl Drop for VulkanGxBackend {
    fn drop(&mut self) {
        let _ = self.cmd_tx.send(GxCmd::Shutdown { cache_dir: self.cache_dir.clone() });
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
        let batch = self.take_active_batch();
        let out_buf = std::mem::take(&mut self.last_rgba);
        let (tx, rx) = mpsc::sync_channel(1);
        self.odd_field = !self.odd_field;
        if self
            .cmd_tx
            .send(GxCmd::CopyAndReadback {
                batch,
                src_left: 0,
                src_top: 0,
                src_width: width.clamp(1, EFB_WIDTH),
                src_height: height.clamp(1, EFB_HEIGHT),
                odd_field: self.odd_field,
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
        }
    }

    fn readout_rgba(&mut self, out_rgba: &mut Vec<u8>) -> (u32, u32) {
        if self.snapshot_dirty {
            let out_buf = std::mem::take(&mut self.last_rgba);
            let (tx, rx) = mpsc::sync_channel(1);
            if self.cmd_tx.send(GxCmd::ReadbackSnapshot { out_buf, reply: tx }).is_ok()
                && let Ok(Ok((w, h, rgba))) = rx.recv()
            {
                self.last_width = w;
                self.last_height = h;
                self.last_rgba = rgba;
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
        self.active_batch.clear();
        self.last_draw_state.valid = false;
        self.used_shared_present = false;
        self.snapshot_dirty = false;
        let (tx, rx) = mpsc::sync_channel(1);
        if self.cmd_tx.send(GxCmd::Reset { reply: tx }).is_ok() {
            let _ = rx.recv();
        }
        let scale = self.config.render_scale.clamp(1, 8);
        self.last_width = u32::from(EFB_WIDTH) * scale;
        self.last_height = 480 * scale;
        self.last_rgba.resize((self.last_width as usize) * (self.last_height as usize) * 4, 0);
        self.last_rgba.fill(0);
    }
}

/// Bridges `gc-gx`'s [`GxEventSink`] into recycled Vulkan [`GxFrameBatch`] commands.
struct VkBatchCollector<'a> {
    tex_cache: &'a mut TextureCache,
    batch: &'a mut GxFrameBatch,
    last_draw_state: &'a mut LastDrawState,
    cmd_tx: &'a mpsc::SyncSender<GxCmd>,
    recycle_rx: &'a mpsc::Receiver<GxFrameBatch>,
    xfb_scratch: &'a mut XfbScratch,
    xfb_rgba_scratch: &'a mut Vec<u8>,
    last_rgba: &'a mut Vec<u8>,
    last_width: &'a mut u32,
    last_height: &'a mut u32,
    odd_field: &'a mut bool,
    render_scale: u32,
    fxaa: bool,
    use_specialized: bool,
    used_shared_present: bool,
    snapshot_dirty: &'a mut bool,
}

impl VkBatchCollector<'_> {
    fn flush_batch_async(&mut self) {
        if self.batch.is_empty() {
            return;
        }
        self.last_draw_state.valid = false;
        let replacement = self.recycle_rx.try_recv().unwrap_or_else(|_| GxFrameBatch::new());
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
        let Some(resolved) = self.tex_cache.resolve_unit_or_efb(bp, mem1, unit) else {
            return;
        };
        let mode0 = bp.tex_units[unit].mode0;
        let wrap_s = (mode0 & 3) as u8;
        let wrap_t = ((mode0 >> 2) & 3) as u8;
        let mag_linear = ((mode0 >> 4) & 1) != 0;
        let min_linear = ((mode0 >> 7) & 1) != 0;
        let s_idx = pack_sampler_idx(wrap_s, wrap_t, mag_linear, min_linear);
        match resolved {
            ResolvedTexture::GpuEfb(key) => {
                bound_textures[unit] = Some((key, s_idx));
            }
            ResolvedTexture::Decoded(entry, newly_updated) => {
                bound_textures[unit] = Some((entry.key, s_idx));
                if newly_updated {
                    self.batch
                        .texture_uploads
                        .push(TextureUpload { key: entry.key, rgba: entry.rgba.clone() });
                }
            }
        }
    }
}

impl GxEventSink for VkBatchCollector<'_> {
    fn on_draw(
        &mut self,
        packet: DrawPacket<'_>,
        _cp: &CpState,
        xf: &XfState,
        bp: &BpState,
        _pe: &mut PeState,
        mem1: &[u8],
    ) {
        let n = packet.vertices.len();
        if n == 0 {
            return;
        }

        // Flush batch early if approaching per-slot draw, vertex, or index limits.
        let est_verts = match packet.primitive {
            Primitive::Points => n.saturating_mul(4),
            Primitive::Lines | Primitive::LineStrip => n.saturating_mul(4),
            _ => n,
        };
        let est_indices = n.saturating_mul(6);
        if self.batch.draws.len() >= MAX_SLOT_DRAWS
            || self.batch.vertices.len().saturating_add(est_verts) >= MAX_SLOT_VERTICES
            || self.batch.indices.len().saturating_add(est_indices) >= MAX_SLOT_INDICES
        {
            self.flush_batch_async();
        }

        let first_index = self.batch.indices.len() as u32;
        emit_topology_indexed(
            packet.primitive,
            packet.vertices,
            xf,
            bp,
            &mut self.batch.vertices,
            &mut self.batch.indices,
        );
        let index_count = (self.batch.indices.len() as u32) - first_index;
        if index_count == 0 {
            return;
        }

        // Fast ~35 ns draw-coalescing path: when BP/XF/viewport/epoch match the immediately
        // preceding draw, extend its index range directly without rebuilding TevUniforms,
        // PipelineKey, or querying TextureCache.
        let prim_is_pt_line =
            matches!(packet.primitive, Primitive::Lines | Primitive::LineStrip | Primitive::Points);
        let tex_epoch = self.tex_cache.epoch();
        if let Some(&GxBatchOp::Draw(prev_idx)) = self.batch.ops.last()
            && self.last_draw_state.matches(xf, bp, prim_is_pt_line, tex_epoch, self.render_scale)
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

        let key = PipelineKey::from_bp_with_prim(bp, packet.primitive, !self.use_specialized);
        let uniforms = build_tev_uniforms(xf, bp, self.render_scale);

        let (x_off, y_off) = bp.scissor_offset();
        let vp_w = xf.viewport.wd.abs() * 2.0;
        let vp_h = xf.viewport.ht.abs() * 2.0;
        let vp_x = xf.viewport.x_orig - x_off as f32 - xf.viewport.wd.abs();
        let vp_y = xf.viewport.y_orig - y_off as f32 - xf.viewport.ht.abs();
        let near_z = ((xf.viewport.far_z - xf.viewport.z_range) / 16_777_215.0).clamp(0.0, 1.0);
        let far_z = (xf.viewport.far_z / 16_777_215.0).clamp(0.0, 1.0);
        let (sc_l, sc_t, sc_r, sc_b) = bp.scissor_rect();
        let viewport = [vp_x, vp_y, vp_w, vp_h];
        let depth_range = [near_z, far_z];
        let scissor = [sc_l, sc_t, (sc_r - sc_l).max(1), (sc_b - sc_t).max(1)];

        self.last_draw_state.capture(xf, bp, prim_is_pt_line, tex_epoch, self.render_scale);

        // Secondary coalescing check when an unrelated BP register changed without altering
        // effective PipelineKey/TevUniforms/textures.
        if let Some(&GxBatchOp::Draw(prev_idx)) = self.batch.ops.last() {
            let prev = &mut self.batch.draws[prev_idx];
            if prev.first_index.saturating_add(prev.index_count) == first_index
                && prev.key == key
                && prev.bound_textures == bound_textures
                && prev.viewport == viewport
                && prev.depth_range == depth_range
                && prev.scissor == scissor
                && prev.uniforms == uniforms
            {
                prev.index_count = prev.index_count.saturating_add(index_count);
                return;
            }
        }

        let draw_idx = self.batch.draws.len();
        self.batch.draws.push(GpuDrawCall {
            key,
            uniforms,
            first_index,
            index_count,
            viewport,
            depth_range,
            scissor,
            bound_textures,
        });
        self.batch.ops.push(GxBatchOp::Draw(draw_idx));
    }

    fn on_efb_copy(
        &mut self,
        req: &EfbCopyRequest,
        bp: &BpState,
        pe: &mut PeState,
        mem1: &mut [u8],
    ) {
        // GPU-resident EFB-to-Texture (`copy_to_xfb == false`): stays strictly in GPU VRAM
        // on the active command buffer with exact alpha/depth/format conversion, ZERO PCIe
        // readback, ZERO fence wait, and NEVER clobbers `last_rgba` or `odd_field`.
        if !req.copy_to_xfb {
            self.last_draw_state.valid = false;
            if self.batch.efb_copy_count >= MAX_SLOT_EFB_COPIES {
                self.flush_batch_async();
            }
            let dst_w = if req.half_scale { req.src_width.div_ceil(2) } else { req.src_width };
            let dst_h = if req.half_scale { req.src_height.div_ceil(2) } else { req.src_height };
            let copy_bytes = req.dest_stride.saturating_mul(u32::from(dst_h)).max(32);
            let efb_key = self.tex_cache.register_efb_copy(
                req.dest_addr,
                dst_w.max(1),
                dst_h.max(1),
                req.format as u8,
                copy_bytes,
                mem1,
            );
            self.batch.ops.push(GxBatchOp::EfbCopyToTex(GpuEfbCopyTexCmd {
                key: efb_key,
                src_left: req.src_left,
                src_top: req.src_top,
                src_width: req.src_width,
                src_height: req.src_height,
                copy_format: req.format as u8,
                half_scale: req.half_scale,
                intensity_yuv: req.intensity_yuv,
                is_depth: req.is_depth,
                efb_has_alpha: bp.pixel_format() == PixelFormat::Rgba6Z24,
            }));
            self.batch.efb_copy_count += 1;
            if req.clear {
                self.batch.ops.push(GxBatchOp::Clear(build_clear_cmd(req, bp)));
            }
            return;
        }

        // EFB-to-XFB presentation copy (`copy_to_xfb == true`).
        self.last_draw_state.valid = false;
        let post_clear = req.clear.then(|| build_clear_cmd(req, bp));
        let replacement = self.recycle_rx.try_recv().unwrap_or_else(|_| GxFrameBatch::new());
        let batch = std::mem::replace(self.batch, replacement);
        *self.odd_field = !*self.odd_field;
        self.tex_cache.bump_epoch();

        // Fast asynchronous GPU-only XFB path when zero-copy presentation is active OR
        // when running >1x / FXAA (where `gc-core` reads `readout_rgba()` at end of frame
        // instead of MEM1 YUV422, letting GPU rendering overlap with CPU/DSP execution!).
        if self.used_shared_present || self.render_scale > 1 || self.fxaa {
            let _ = self.cmd_tx.send(GxCmd::CopyXfbGpuOnly {
                batch,
                src_left: req.src_left,
                src_top: req.src_top,
                src_width: req.src_width,
                src_height: req.src_height,
                odd_field: *self.odd_field,
                post_clear,
                stage_readback: !self.used_shared_present,
            });
            *self.snapshot_dirty = true;
            return;
        }

        let out_buf = std::mem::take(self.last_rgba);
        let (tx, rx) = mpsc::sync_channel(1);
        if self
            .cmd_tx
            .send(GxCmd::CopyAndReadback {
                batch,
                src_left: req.src_left,
                src_top: req.src_top,
                src_width: req.src_width,
                src_height: req.src_height,
                odd_field: *self.odd_field,
                post_clear,
                out_buf,
                reply: tx,
            })
            .is_ok()
            && let Ok(Ok((w, h, rgba))) = rx.recv()
        {
            *self.last_width = w;
            *self.last_height = h;
            *self.snapshot_dirty = false;
            // Mirror 1x XFB to MEM1 when running 1x without FXAA (so VI scanout matches GPU).
            // At >1x or FXAA, `gc-core` reads `readout_rgba()` directly.
            if !mem1.is_empty() && self.render_scale == 1 && !self.fxaa {
                let dst_w = w as usize;
                let dst_h = h as usize;
                let fast_xfb = (req.y_scale - 1.0).abs() < 0.01 && (req.gamma - 1.0).abs() < 0.01;
                if fast_xfb {
                    write_rgba_to_xfb_mem1(
                        &rgba,
                        dst_w,
                        dst_h,
                        mem1,
                        req.dest_addr,
                        req.dest_stride,
                    );
                } else {
                    let fmt = bp.pixel_format();
                    for dy in 0..dst_h {
                        for dx in 0..dst_w {
                            let off = (dy * dst_w + dx) * 4;
                            if off + 4 <= rgba.len() {
                                pe.write_color_rgba(
                                    req.src_left + dx as u16,
                                    req.src_top + dy as u16,
                                    [rgba[off], rgba[off + 1], rgba[off + 2], rgba[off + 3]],
                                    fmt,
                                    true,
                                    true,
                                );
                            }
                        }
                    }
                    encode_efb_to_xfb(
                        pe,
                        bp,
                        self.xfb_scratch,
                        mem1,
                        self.xfb_rgba_scratch,
                        req.dest_addr,
                        req.dest_stride,
                        req.src_left,
                        req.src_top,
                        req.src_width,
                        req.src_height,
                        req.y_scale,
                        req.gamma,
                        req.clamp_top,
                        req.clamp_bottom,
                    );
                }
            }
            *self.last_rgba = rgba;
        }
    }

    fn on_tlut_load(&mut self, _bp: &BpState) {
        // Bump epoch (O(1)): `resolve_unit` hashes TLUT bytes into `content_hash`, so
        // paletted textures whose TLUT actually changed re-decode while unchanged ones
        // and all non-paletted textures remain cached with zero GPU re-upload.
        self.last_draw_state.valid = false;
        self.tex_cache.bump_epoch();
    }

    fn on_tmem_preload(&mut self, _bp: &BpState) {
        self.last_draw_state.valid = false;
        self.tex_cache.invalidate_tmem();
    }

    fn on_tex_invalidate(&mut self, _bp: &BpState) {
        // Bump epoch (O(1)) without evicting cached GPU textures: next bind verifies
        // fast 64-bit content hash and re-uploads ONLY if source bytes actually changed.
        self.tex_cache.bump_epoch();
    }
}

/// Fast 1-pass BT.601 RGBA8888 -> YUV422 (`YUYV`) encoder writing directly into
/// MEM1 XFB without intermediate PE EFB mirror or RGBA re-decode.
fn write_rgba_to_xfb_mem1(
    rgba: &[u8],
    w: usize,
    h: usize,
    mem1: &mut [u8],
    dest_addr: u32,
    dest_stride: u32,
) {
    if mem1.is_empty() || w == 0 || h == 0 || rgba.len() < w * h * 4 {
        return;
    }
    let row_bytes = w * 2;
    let stride = if dest_stride > 0 { dest_stride as usize } else { row_bytes };
    let base = (dest_addr as usize) % mem1.len();

    for y in 0..h {
        let dst_off = base + y * stride;
        if dst_off + row_bytes > mem1.len() {
            break;
        }
        let src_row = &rgba[y * w * 4..(y + 1) * w * 4];
        let dst_row = &mut mem1[dst_off..dst_off + row_bytes];
        let mut x = 0usize;
        while x + 1 < w {
            let o0 = x * 4;
            let o1 = o0 + 4;
            let r0 = i32::from(src_row[o0]);
            let g0 = i32::from(src_row[o0 + 1]);
            let b0 = i32::from(src_row[o0 + 2]);
            let r1 = i32::from(src_row[o1]);
            let g1 = i32::from(src_row[o1 + 1]);
            let b1 = i32::from(src_row[o1 + 2]);

            let y0 = (((66 * r0 + 129 * g0 + 25 * b0 + 128) >> 8) + 16) as u8;
            let y1 = (((66 * r1 + 129 * g1 + 25 * b1 + 128) >> 8) + 16) as u8;
            let rm = r0 + r1;
            let gm = g0 + g1;
            let bm = b0 + b1;
            let u = (((-38 * rm - 74 * gm + 112 * bm + 256) >> 9) + 128).clamp(0, 255) as u8;
            let v = (((112 * rm - 94 * gm - 18 * bm + 256) >> 9) + 128).clamp(0, 255) as u8;

            let d = x * 2;
            dst_row[d] = y0;
            dst_row[d + 1] = u;
            dst_row[d + 2] = y1;
            dst_row[d + 3] = v;
            x += 2;
        }
        if (w & 1) != 0 {
            let o = (w - 1) * 4;
            let r = i32::from(src_row[o]);
            let g = i32::from(src_row[o + 1]);
            let b = i32::from(src_row[o + 2]);
            let d = (w - 1) * 2;
            dst_row[d] = (((66 * r + 129 * g + 25 * b + 128) >> 8) + 16) as u8;
            dst_row[d + 1] = (((-38 * r - 74 * g + 112 * b + 128) >> 8) + 128).clamp(0, 255) as u8;
        }
    }
}

#[inline]
fn to_gpu_vertex(v: &OutputVertex) -> GpuVertex {
    const INV255: f32 = 1.0 / 255.0;
    let mut uv = [[0.0f32; 4]; 8];
    for i in 0..8 {
        uv[i] = [v.tex_coords[i][0], v.tex_coords[i][1], v.tex_coords[i][2], 0.0];
    }
    GpuVertex {
        clip_pos: v.clip_pos,
        color0: [
            v.color[0][0] * INV255,
            v.color[0][1] * INV255,
            v.color[0][2] * INV255,
            v.color[0][3] * INV255,
        ],
        color1: [
            v.color[1][0] * INV255,
            v.color[1][1] * INV255,
            v.color[1][2] * INV255,
            v.color[1][3] * INV255,
        ],
        uv,
    }
}

fn emit_topology_indexed(
    prim: Primitive,
    input_verts: &[gc_gx::cp::InputVertex],
    xf: &XfState,
    bp: &BpState,
    out_verts: &mut Vec<GpuVertex>,
    out_indices: &mut Vec<u32>,
) {
    let n = input_verts.len();
    match prim {
        Primitive::Quads | Primitive::Quads2 => {
            if n < 4 {
                return;
            }
            let base = out_verts.len() as u32;
            let count = n & !3;
            out_verts.reserve(count);
            for v in &input_verts[..count] {
                out_verts.push(to_gpu_vertex(&xf.transform_vertex(v, bp)));
            }
            out_indices.reserve((count / 4) * 6);
            let mut i = 0u32;
            while i + 3 < count as u32 {
                let b = base + i;
                out_indices.extend_from_slice(&[b, b + 1, b + 2, b, b + 2, b + 3]);
                i += 4;
            }
        }
        Primitive::Triangles => {
            if n < 3 {
                return;
            }
            let base = out_verts.len() as u32;
            let count = (n / 3) * 3;
            out_verts.reserve(count);
            for v in &input_verts[..count] {
                out_verts.push(to_gpu_vertex(&xf.transform_vertex(v, bp)));
            }
            out_indices.reserve(count);
            for i in 0..count as u32 {
                out_indices.push(base + i);
            }
        }
        Primitive::TriangleStrip => {
            if n < 3 {
                return;
            }
            let base = out_verts.len() as u32;
            out_verts.reserve(n);
            for v in input_verts {
                out_verts.push(to_gpu_vertex(&xf.transform_vertex(v, bp)));
            }
            out_indices.reserve((n - 2) * 3);
            for i in 2..n as u32 {
                if (i & 1) == 0 {
                    out_indices.extend_from_slice(&[base + i - 2, base + i - 1, base + i]);
                } else {
                    out_indices.extend_from_slice(&[base + i - 1, base + i - 2, base + i]);
                }
            }
        }
        Primitive::TriangleFan => {
            if n < 3 {
                return;
            }
            let base = out_verts.len() as u32;
            out_verts.reserve(n);
            for v in input_verts {
                out_verts.push(to_gpu_vertex(&xf.transform_vertex(v, bp)));
            }
            out_indices.reserve((n - 2) * 3);
            for i in 2..n as u32 {
                out_indices.extend_from_slice(&[base, base + i - 1, base + i]);
            }
        }
        Primitive::Lines | Primitive::LineStrip => {
            if n < 2 {
                return;
            }
            let lp = bp.regs[reg::LINE_PT_WIDTH as usize];
            let half_ndc = ((lp & 0xFF).max(6) as f32) / (12.0 * 320.0);
            let step = if prim == Primitive::Lines { 2 } else { 1 };
            let mut i = 0;
            while i + 1 < n {
                let a = to_gpu_vertex(&xf.transform_vertex(&input_verts[i], bp));
                let b = to_gpu_vertex(&xf.transform_vertex(&input_verts[i + 1], bp));
                let mut a2 = a;
                a2.clip_pos[1] += half_ndc * a.clip_pos[3];
                let mut b2 = b;
                b2.clip_pos[1] += half_ndc * b.clip_pos[3];
                let base = out_verts.len() as u32;
                out_verts.extend_from_slice(&[a, b, b2, a2]);
                out_indices.extend_from_slice(&[
                    base,
                    base + 1,
                    base + 2,
                    base,
                    base + 2,
                    base + 3,
                ]);
                i += step;
            }
        }
        Primitive::Points => {
            let lp = bp.regs[reg::LINE_PT_WIDTH as usize];
            let rx = (((lp >> 8) & 0xFF).max(6) as f32) / (12.0 * 320.0);
            let ry = (((lp >> 8) & 0xFF).max(6) as f32) / (12.0 * 240.0);
            for v in input_verts {
                let c = to_gpu_vertex(&xf.transform_vertex(v, bp));
                let w = c.clip_pos[3];
                let mut ll = c;
                ll.clip_pos[0] -= rx * w;
                ll.clip_pos[1] -= ry * w;
                let mut lr = c;
                lr.clip_pos[0] += rx * w;
                lr.clip_pos[1] -= ry * w;
                let mut ur = c;
                ur.clip_pos[0] += rx * w;
                ur.clip_pos[1] += ry * w;
                let mut ul = c;
                ul.clip_pos[0] -= rx * w;
                ul.clip_pos[1] += ry * w;
                let base = out_verts.len() as u32;
                out_verts.extend_from_slice(&[ll, ul, lr, ur]);
                out_indices.extend_from_slice(&[
                    base,
                    base + 1,
                    base + 2,
                    base + 3,
                    base + 2,
                    base + 1,
                ]);
            }
        }
    }
}

fn build_tev_uniforms(xf: &XfState, bp: &BpState, render_scale: u32) -> TevUniforms {
    let mut u = TevUniforms::default();
    let fog_p3 = bp.regs[reg::FOG_PARAM_3 as usize];
    let num_tex_gens = (bp.num_tex_gens() as u32) & 0x0F;
    u.meta = [
        bp.num_tev_stages() as u32,
        bp.num_ind_stages() as u32,
        bp.regs[reg::ALPHA_COMPARE as usize],
        ((fog_p3 >> 21) & 7) | (((fog_p3 >> 20) & 1) << 3) | (num_tex_gens << 4),
    ];

    let decode_f20 = |raw: u32| -> f32 {
        let sign = (raw >> 19) & 1;
        let exp = (raw >> 11) & 0xFF;
        let mant = raw & 0x7FF;
        f32::from_bits((sign << 31) | (exp << 23) | (mant << 12))
    };
    let y_flip = if xf.viewport.ht < 0.0 { -1.0 } else { 1.0 };
    u.viewport_fog =
        [y_flip, decode_f20(bp.regs[reg::FOG_PARAM_0 as usize]), decode_f20(fog_p3), 1.0];

    let fc = bp.regs[reg::FOG_COLOR as usize];
    let const_alpha_reg = bp.regs[reg::CONSTANT_ALPHA as usize];
    u.fog_color = [
        f32::from(((fc >> 16) & 0xFF) as u8) / 255.0,
        f32::from(((fc >> 8) & 0xFF) as u8) / 255.0,
        f32::from((fc & 0xFF) as u8) / 255.0,
        f32::from((const_alpha_reg & 0xFF) as u8) / 255.0,
    ];

    for i in 0..4 {
        for c in 0..4 {
            u.tev_reg[i][c] = f32::from(bp.tev_colors[i][c]) / 255.0;
            u.konst[i][c] = f32::from(bp.tev_konst[i][c]) / 255.0;
        }
        let sw = bp.swap_table(i);
        u.swap_table[i] = [sw[0] as u32, sw[1] as u32, sw[2] as u32, sw[3] as u32];
    }

    let iref = bp.regs[reg::IREF as usize];
    for s in 0..16 {
        let cc = bp.regs[reg::TEV_COLOR_ENV as usize + s * 2];
        let ac = bp.regs[reg::TEV_ALPHA_ENV as usize + s * 2];
        let tref = bp.regs[reg::TREF as usize + (s >> 1)];
        let odd = (s & 1) * 12;
        let order = (tref >> odd) & 0x3FF;
        let kc = u32::from(bp.konst_color_sel(s));
        let ka = u32::from(bp.konst_alpha_sel(s));
        u.stages[s] = [cc, ac, order, kc | (ka << 8)];
        let (i_map, i_tc, i_sc) = if s < 4 {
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
    }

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

    for i in 0..8 {
        let tu = &bp.tex_units[i];
        u.tex_inv_size[i] = [1.0 / (tu.width() as f32), 1.0 / (tu.height() as f32), 0.0, 0.0];
    }

    let ztex1 = bp.regs[reg::ZTEX_1 as usize] & 0x00FF_FFFF;
    let ztex2 = bp.regs[reg::ZTEX_2 as usize];
    u.ztex = [ztex1, ztex2 & 3, (ztex2 >> 2) & 3, u32::from(bp.early_z())];

    let b_mag = bp.regs[reg::FOG_B_MAG as usize] & 0x00FF_FFFF;
    let b_shift = bp.regs[reg::FOG_B_EXP as usize] & 0x1F;
    let range_base = bp.regs[reg::FOG_RANGE as usize];
    let range_en = ((range_base >> 10) & 1) != 0 && xf.viewport.wd != 0.0;
    let center_biased = (((range_base & 0x3FF) as i32 - 342) + 512).clamp(0, 4095) as u32;
    let blend = bp.regs[reg::BLENDMODE as usize];
    let dst_alpha_en = ((const_alpha_reg >> 8) & 1) != 0
        && ((blend >> 4) & 1) != 0
        && bp.pixel_format() == PixelFormat::Rgba6Z24;
    u.fog_params_b =
        [b_mag, b_shift, u32::from(range_en) | (center_biased << 1), u32::from(dst_alpha_en)];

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
    u
}

fn build_clear_cmd(req: &EfbCopyRequest, bp: &BpState) -> EfbClearCmd {
    let ar = bp.regs[reg::CLEAR_AR as usize];
    let gb = bp.regs[reg::CLEAR_GB as usize];
    let clear_z = bp.regs[reg::CLEAR_Z as usize] & 0x00FF_FFFF;
    let blend = bp.regs[reg::BLENDMODE as usize];
    EfbClearCmd {
        left: req.src_left,
        top: req.src_top,
        width: req.src_width,
        height: req.src_height,
        color_rgba: [
            f32::from((ar & 0xFF) as u8) / 255.0,
            f32::from(((gb >> 8) & 0xFF) as u8) / 255.0,
            f32::from((gb & 0xFF) as u8) / 255.0,
            f32::from(((ar >> 8) & 0xFF) as u8) / 255.0,
        ],
        depth: (clear_z as f32) / 16_777_215.0,
        clear_color: ((blend >> 3) & 1) != 0 || ((blend >> 4) & 1) != 0,
        clear_depth: bp.z_update_enable(),
    }
}

#[cfg(test)]
mod tests {
    use std::process::Command;

    use gc_gx::{BpState, SoftwareGx, bp, opcode, pe, xf};
    use gc_types::{DeinterlaceMode, GxBackend, GxRenderConfig, PiIrq, TextureFilter};

    use super::*;
    use crate::cache::{PipelineKey, TextureCache};
    use crate::shaders::{
        build_deinterlace_blit_spirv, build_efb_copy_tex_spirv, build_fxaa_compute_spirv,
        build_specialized_fragment_spirv, build_specialized_fragment_spirv_with_caps,
        build_uber_fragment_spirv, build_uber_vertex_spirv,
    };
    use crate::spv::validate_spirv_words;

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
        let spec_frag = build_specialized_fragment_spirv(&spec_key);
        validate_spirv_words(&spec_frag).expect("specialized fragment SPIR-V invalid");
        run_external_spirv_val("spec_frag", &spec_frag);

        let mut bp_ztex = BpState::default();
        bp_ztex.write_reg(bp::reg::ZTEX_2, (2 << 2) | 2); // U24 Replace, early_z = false
        let ztex_key = PipelineKey::from_bp(&bp_ztex, false);
        assert!(ztex_key.ztex_depth_write);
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

        // Validate specialized shader with indirect texturing + TEV compare + fog + dual-src dst_alpha
        let mut bp_full = BpState::default();
        bp_full.write_reg(bp::reg::GENMODE, (1 << 16) | (1 << 10)); // 1 ind stage, 2 TEV stages
        bp_full.write_reg(bp::reg::TEV_COLOR_ENV, 3 << 16); // compare mode
        bp_full.write_reg(bp::reg::FOG_PARAM_3, 5 << 21); // Exp2 perspective fog
        bp_full.write_reg(bp::reg::ZCONTROL, 1); // Rgba6Z24
        bp_full.write_reg(bp::reg::BLENDMODE, 1 | (1 << 3) | (1 << 4) | (4 << 8) | (5 << 5));
        bp_full.write_reg(bp::reg::CONSTANT_ALPHA, (1 << 8) | 0x80);
        let full_key = PipelineKey::from_bp(&bp_full, false);
        assert!(full_key.has_indirect && full_key.has_tev_compare && full_key.uses_dual_src());
        let full_frag = build_specialized_fragment_spirv_with_caps(&full_key, true);
        validate_spirv_words(&full_frag).expect("full specialized fragment SPIR-V invalid");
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

        // Verify MEM1 XFB YUV422 output matches between Vulkan readback and SoftwareGx
        let xfb_center = 0x0001_0000 + (240 * 640 + 320) * 2;
        assert_eq!(vk_mem1[xfb_center], sw_mem1[xfb_center]);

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

        let mut vk_gx =
            VulkanGxBackend::new(GxRenderConfig::default()).expect("Vulkan init failed");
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
            let present = shared.expect("expected first shared ring slot");
            assert_eq!(present.new_buffers.len(), 4);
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

        let mut vk_gx =
            VulkanGxBackend::new(GxRenderConfig::default()).expect("Vulkan init failed");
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

        let mut vk_gx =
            VulkanGxBackend::new(GxRenderConfig::default()).expect("Vulkan init failed");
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
}
