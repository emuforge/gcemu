//! Dedicated `"gc-gx-vk"` Vulkan render thread (MTGS-style) with recycled
//! [`GxFrameBatch`] staging buffers, 1-frame async pipelining, 1x-8x internal
//! EFB scaling, FXAA, Bob/Blend/Weave deinterlacing, and Unix zero-copy rings.
#![deny(unsafe_op_in_unsafe_fn)]

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::mpsc;
use std::thread::{self, JoinHandle};

use ash::vk;
use gc_types::map::{EFB_HEIGHT, EFB_WIDTH};
use gc_types::{DeinterlaceMode, GxRenderConfig};

use crate::cache::{PipelineKey, TextureKey};
use crate::shaders::{GpuVertex, PostParams, TevUniforms};
#[cfg(unix)]
use crate::share::{DmabufFrame, DmabufRing, SharedFrame, SharedPresent, SharedRing};
use crate::vulkan::{Buffer, BufferMem, DeviceInfo, Image2D, UBO_SLOT_STRIDE, VkContext};

/// Vertex buffer capacity per frame slot (`131,072` vertices = ~22 MiB).
pub(crate) const MAX_SLOT_VERTICES: usize = 131_072;
/// Uniform slot count per frame slot (`4,096` draws x `1024` bytes = 4 MiB).
pub(crate) const MAX_SLOT_DRAWS: usize = 4096;
/// Maximum per-slot distinct texture binding descriptor sets.
const MAX_SLOT_GFX_SETS: u32 = MAX_SLOT_DRAWS as u32;

/// One bound texture slot: `(TextureKey, wrap_s, wrap_t)`.
pub(crate) type BoundTexSlot = Option<(TextureKey, u8, u8)>;

/// One decoded texture upload queued for the Vulkan render thread.
#[derive(Clone, Debug)]
pub(crate) struct TextureUpload {
    pub(crate) key: TextureKey,
    pub(crate) rgba: Vec<u8>,
}

/// One GPU draw call inside a [`GxFrameBatch`].
#[derive(Clone, Debug)]
pub(crate) struct GpuDrawCall {
    pub(crate) key: PipelineKey,
    pub(crate) uniforms: TevUniforms,
    pub(crate) first_vertex: u32,
    pub(crate) vertex_count: u32,
    pub(crate) viewport: [f32; 4], // [x, y, w, h] at 1x EFB coordinates
    pub(crate) depth_range: [f32; 2], // [min_depth, max_depth] in [0.0, 1.0]
    pub(crate) scissor: [i32; 4],  // [x, y, w, h] at 1x EFB coordinates
    pub(crate) bound_textures: [BoundTexSlot; 8],
}

/// Clear rectangle issued after an EFB copy with `clear = 1`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct EfbClearCmd {
    pub(crate) left: u16,
    pub(crate) top: u16,
    pub(crate) width: u16,
    pub(crate) height: u16,
    pub(crate) color_rgba: [f32; 4],
    pub(crate) depth: f32,
    pub(crate) clear_color: bool,
    pub(crate) clear_depth: bool,
}

/// Ordered GPU operation inside a recycled [`GxFrameBatch`].
#[derive(Clone, Debug)]
pub(crate) enum GxBatchOp {
    Draw(Box<GpuDrawCall>),
    #[allow(dead_code)]
    Clear(EfbClearCmd),
}

/// Pre-allocated CPU->GPU batch transferred to the `"gc-gx-vk"` thread and
/// returned via `recycle_rx` for zero steady-state allocations.
#[derive(Clone, Debug)]
pub(crate) struct GxFrameBatch {
    pub(crate) vertices: Vec<GpuVertex>,
    pub(crate) ops: Vec<GxBatchOp>,
    pub(crate) texture_uploads: Vec<TextureUpload>,
}

impl GxFrameBatch {
    pub(crate) fn new() -> Self {
        Self {
            vertices: Vec::with_capacity(4096),
            ops: Vec::with_capacity(256),
            texture_uploads: Vec::with_capacity(16),
        }
    }

    pub(crate) fn clear(&mut self) {
        self.vertices.clear();
        self.ops.clear();
        self.texture_uploads.clear();
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.ops.is_empty() && self.texture_uploads.is_empty()
    }
}

/// Static adapter metadata returned once when the worker initializes Vulkan.
#[derive(Clone, Debug)]
pub struct WorkerInitInfo {
    /// Selected Vulkan adapter summary.
    pub device_info: DeviceInfo,
    /// Physical device UUID.
    pub device_uuid: [u8; 16],
    /// Driver UUID.
    pub driver_uuid: [u8; 16],
    /// Whether Unix external-memory FD sharing is supported.
    pub supports_sharing: bool,
    /// Whether Linux DMA-BUF export is supported.
    pub supports_dmabuf: bool,
}

/// Readback result `(width, height, rgba8888)`.
pub(crate) type ReadbackResult = Result<(u32, u32, Vec<u8>), String>;

/// Commands accepted by the dedicated `"gc-gx-vk"` worker thread.
pub(crate) enum GxCmd {
    /// Asynchronous mid-frame draw/clear/texture batch submission.
    SubmitBatch { batch: GxFrameBatch },
    /// Live configuration update (recreates EFB attachments if `render_scale` changed).
    SetConfig { config: GxRenderConfig, reply: mpsc::SyncSender<Result<(), String>> },
    /// Executes pending batch, copies/post-processes EFB region, and returns RGBA pixels.
    CopyAndReadback {
        batch: GxFrameBatch,
        src_left: u16,
        src_top: u16,
        src_width: u16,
        src_height: u16,
        odd_field: bool,
        post_clear: Option<EfbClearCmd>,
        out_buf: Vec<u8>,
        reply: mpsc::SyncSender<ReadbackResult>,
    },
    /// Zero-copy Unix `Screen::share` presentation into exported opaque-FD ring buffer.
    #[cfg(unix)]
    PresentShared {
        batch: GxFrameBatch,
        src_left: u16,
        src_top: u16,
        src_width: u16,
        src_height: u16,
        odd_field: bool,
        released_ids: Vec<u32>,
        reply: mpsc::SyncSender<Result<Option<SharedPresent>, String>>,
    },
    /// Zero-copy Linux DMA-BUF presentation into 4-slot ring buffer.
    #[cfg(unix)]
    PresentDmabuf {
        batch: GxFrameBatch,
        src_left: u16,
        src_top: u16,
        src_width: u16,
        src_height: u16,
        odd_field: bool,
        released_ids: Vec<u32>,
        reply: mpsc::SyncSender<Result<Option<DmabufFrame>, String>>,
    },
    /// Resets EFB attachments and clears GPU texture cache.
    Reset { reply: mpsc::SyncSender<()> },
    /// Saves `VkPipelineCache` to `cache_dir` (if configured) and terminates the worker thread.
    Shutdown { cache_dir: Option<PathBuf> },
}

/// Handle bundle returned by [`spawn_worker`].
pub(crate) struct SpawnedWorker {
    pub(crate) cmd_tx: mpsc::SyncSender<GxCmd>,
    pub(crate) recycle_rx: mpsc::Receiver<GxFrameBatch>,
    pub(crate) handle: JoinHandle<()>,
    pub(crate) info: WorkerInitInfo,
}

/// Spawns the dedicated `"gc-gx-vk"` OS render thread and initializes Vulkan 1.1+.
pub(crate) fn spawn_worker(
    config: GxRenderConfig,
    cache_dir: Option<PathBuf>,
) -> Result<SpawnedWorker, String> {
    let (init_tx, init_rx) = mpsc::sync_channel::<Result<WorkerInitInfo, String>>(1);
    let (cmd_tx, cmd_rx) = mpsc::sync_channel::<GxCmd>(8);
    let (recycle_tx, recycle_rx) = mpsc::sync_channel::<GxFrameBatch>(8);

    let handle = thread::Builder::new()
        .name("gc-gx-vk".into())
        .spawn(move || {
            let mut worker = match GpuWorker::new(config, cache_dir.as_deref(), recycle_tx) {
                Ok(w) => {
                    let info = WorkerInitInfo {
                        device_info: w.ctx.device_info.clone(),
                        device_uuid: w.ctx.device_uuid,
                        driver_uuid: w.ctx.driver_uuid,
                        supports_sharing: w.ctx.supports_sharing,
                        supports_dmabuf: w.ctx.supports_dmabuf,
                    };
                    let _ = init_tx.send(Ok(info));
                    w
                }
                Err(e) => {
                    let _ = init_tx.send(Err(e));
                    return;
                }
            };
            worker.run_loop(cmd_rx);
            worker.destroy();
        })
        .map_err(|e| format!("failed to spawn gc-gx-vk thread: {e}"))?;

    let info =
        init_rx.recv().map_err(|_| "gc-gx-vk worker terminated during init".to_string())??;

    Ok(SpawnedWorker { cmd_tx, recycle_rx, handle, info })
}

struct FrameSlot {
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    vtx_buf: Buffer,
    ubo_buf: Buffer,
    post_ubo: Buffer,
    readback_buf: Buffer,
    ds_gfx_pool: vk::DescriptorPool,
    ds_gfx_cache: HashMap<[BoundTexSlot; 8], vk::DescriptorSet>,
    ds_deint: vk::DescriptorSet,
    ds_fxaa: vk::DescriptorSet,
}

struct GpuWorker {
    ctx: VkContext,
    config: GxRenderConfig,
    recycle_tx: mpsc::SyncSender<GxFrameBatch>,
    efb_color: Image2D,
    efb_depth: Image2D,
    efb_fb: vk::Framebuffer,
    fallback_tex: Image2D,
    samplers: [[vk::Sampler; 3]; 3],
    out_buf_a: Buffer,
    out_buf_b: Buffer,
    prev_field_buf: Buffer,
    slots: [FrameSlot; 2],
    slot_idx: usize,
    pipelines: HashMap<PipelineKey, vk::Pipeline>,
    gpu_textures: HashMap<TextureKey, Image2D>,
    #[cfg(unix)]
    shared_ring: SharedRing,
    #[cfg(unix)]
    dmabuf_ring: DmabufRing,
}

impl GpuWorker {
    fn new(
        config: GxRenderConfig,
        cache_dir: Option<&std::path::Path>,
        recycle_tx: mpsc::SyncSender<GxFrameBatch>,
    ) -> Result<Self, String> {
        let ctx = VkContext::new(cache_dir)?;
        let scale = config.render_scale.clamp(1, 8);
        let efb_w = u32::from(EFB_WIDTH) * scale;
        let efb_h = u32::from(EFB_HEIGHT) * scale;

        let mut efb_color = ctx.create_image_2d(
            efb_w,
            efb_h,
            vk::Format::R8G8B8A8_UNORM,
            vk::ImageUsageFlags::COLOR_ATTACHMENT
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST,
            vk::ImageAspectFlags::COLOR,
        )?;
        let mut efb_depth = ctx.create_image_2d(
            efb_w,
            efb_h,
            vk::Format::D32_SFLOAT,
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_DST,
            vk::ImageAspectFlags::DEPTH,
        )?;
        init_efb_images(&ctx, &mut efb_color, &mut efb_depth)?;
        let efb_fb = ctx.create_framebuffer(&efb_color, &efb_depth)?;

        let fallback_tex = ctx.upload_rgba_texture(1, 1, &[255, 255, 255, 255])?;
        let samplers = create_sampler_grid(&ctx, config.texture_filter, config.anisotropy)?;

        let max_out_bytes = (efb_w as u64) * (efb_h as u64) * 4;
        let out_usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::TRANSFER_SRC;
        let out_buf_a = ctx.create_buffer(max_out_bytes, out_usage, BufferMem::DeviceLocal)?;
        let out_buf_b = ctx.create_buffer(max_out_bytes, out_usage, BufferMem::DeviceLocal)?;
        let prev_field_buf = ctx.create_buffer(max_out_bytes, out_usage, BufferMem::DeviceLocal)?;

        let slot0 =
            create_frame_slot(&ctx, max_out_bytes, &out_buf_a, &out_buf_b, &prev_field_buf)?;
        let slot1 =
            create_frame_slot(&ctx, max_out_bytes, &out_buf_a, &out_buf_b, &prev_field_buf)?;

        // Precompile default Uber pipeline so frame 1 never stalls.
        let mut pipelines = HashMap::new();
        let default_uber_key = PipelineKey::from_bp(&gc_gx::BpState::default(), true);
        let uber_pipe = ctx.create_graphics_pipeline(&default_uber_key)?;
        pipelines.insert(default_uber_key, uber_pipe);

        Ok(Self {
            ctx,
            config,
            recycle_tx,
            efb_color,
            efb_depth,
            efb_fb,
            fallback_tex,
            samplers,
            out_buf_a,
            out_buf_b,
            prev_field_buf,
            slots: [slot0, slot1],
            slot_idx: 0,
            pipelines,
            gpu_textures: HashMap::new(),
            #[cfg(unix)]
            shared_ring: SharedRing::new(),
            #[cfg(unix)]
            dmabuf_ring: DmabufRing::new(),
        })
    }

    fn run_loop(&mut self, rx: mpsc::Receiver<GxCmd>) {
        while let Ok(cmd) = rx.recv() {
            match cmd {
                GxCmd::SubmitBatch { mut batch } => {
                    let _ = self.submit_draws_only(&batch);
                    batch.clear();
                    let _ = self.recycle_tx.try_send(batch);
                }
                GxCmd::SetConfig { config, reply } => {
                    let res = self.apply_config(config);
                    let _ = reply.send(res);
                }
                GxCmd::CopyAndReadback {
                    mut batch,
                    src_left,
                    src_top,
                    src_width,
                    src_height,
                    odd_field,
                    post_clear,
                    out_buf,
                    reply,
                } => {
                    let res = self.execute_and_readback(
                        &batch, src_left, src_top, src_width, src_height, odd_field, post_clear,
                        out_buf,
                    );
                    batch.clear();
                    let _ = self.recycle_tx.try_send(batch);
                    let _ = reply.send(res);
                }
                #[cfg(unix)]
                GxCmd::PresentShared {
                    mut batch,
                    src_left,
                    src_top,
                    src_width,
                    src_height,
                    odd_field,
                    released_ids,
                    reply,
                } => {
                    for id in released_ids {
                        self.shared_ring.mark_released(id);
                    }
                    let res = self.execute_present_shared(
                        &batch, src_left, src_top, src_width, src_height, odd_field,
                    );
                    batch.clear();
                    let _ = self.recycle_tx.try_send(batch);
                    let _ = reply.send(res);
                }
                #[cfg(unix)]
                GxCmd::PresentDmabuf {
                    mut batch,
                    src_left,
                    src_top,
                    src_width,
                    src_height,
                    odd_field,
                    released_ids,
                    reply,
                } => {
                    for id in released_ids {
                        self.dmabuf_ring.mark_released(id);
                    }
                    let res = self.execute_present_dmabuf(
                        &batch, src_left, src_top, src_width, src_height, odd_field,
                    );
                    batch.clear();
                    let _ = self.recycle_tx.try_send(batch);
                    let _ = reply.send(res);
                }
                GxCmd::Reset { reply } => {
                    self.ctx.wait_idle();
                    for (_, img) in self.gpu_textures.drain() {
                        self.ctx.destroy_image_2d(img);
                    }
                    let _ = init_efb_images(&self.ctx, &mut self.efb_color, &mut self.efb_depth);
                    let _ = reply.send(());
                }
                GxCmd::Shutdown { cache_dir } => {
                    self.ctx.wait_idle();
                    if let Some(dir) = cache_dir {
                        let _ = self.ctx.persist_pipeline_cache(&dir);
                    }
                    break;
                }
            }
        }
    }

    fn apply_config(&mut self, config: GxRenderConfig) -> Result<(), String> {
        let old_scale = self.config.render_scale.clamp(1, 8);
        let new_scale = config.render_scale.clamp(1, 8);
        let sampler_changed = self.config.texture_filter != config.texture_filter
            || self.config.anisotropy != config.anisotropy;
        self.config = config;

        if old_scale == new_scale && !sampler_changed {
            return Ok(());
        }

        self.ctx.wait_idle();
        if sampler_changed {
            let new_samplers =
                create_sampler_grid(&self.ctx, config.texture_filter, config.anisotropy)?;
            destroy_sampler_grid(&self.ctx, self.samplers);
            self.samplers = new_samplers;
        }
        if old_scale != new_scale {
            let efb_w = u32::from(EFB_WIDTH) * new_scale;
            let efb_h = u32::from(EFB_HEIGHT) * new_scale;
            let mut new_color = self.ctx.create_image_2d(
                efb_w,
                efb_h,
                vk::Format::R8G8B8A8_UNORM,
                vk::ImageUsageFlags::COLOR_ATTACHMENT
                    | vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::TRANSFER_DST,
                vk::ImageAspectFlags::COLOR,
            )?;
            let mut new_depth = self.ctx.create_image_2d(
                efb_w,
                efb_h,
                vk::Format::D32_SFLOAT,
                vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_DST,
                vk::ImageAspectFlags::DEPTH,
            )?;
            init_efb_images(&self.ctx, &mut new_color, &mut new_depth)?;
            let new_fb = self.ctx.create_framebuffer(&new_color, &new_depth)?;

            // SAFETY: Device is idle; old framebuffer and images are unused.
            unsafe { self.ctx.device.destroy_framebuffer(self.efb_fb, None) };
            let old_c = std::mem::replace(&mut self.efb_color, new_color);
            let old_d = std::mem::replace(&mut self.efb_depth, new_depth);
            self.ctx.destroy_image_2d(old_c);
            self.ctx.destroy_image_2d(old_d);
            self.efb_fb = new_fb;

            let max_out_bytes = (efb_w as u64) * (efb_h as u64) * 4;
            let out_usage = vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::TRANSFER_DST
                | vk::BufferUsageFlags::TRANSFER_SRC;
            let new_a = self.ctx.create_buffer(max_out_bytes, out_usage, BufferMem::DeviceLocal)?;
            let new_b = self.ctx.create_buffer(max_out_bytes, out_usage, BufferMem::DeviceLocal)?;
            let new_p = self.ctx.create_buffer(max_out_bytes, out_usage, BufferMem::DeviceLocal)?;
            let old_a = std::mem::replace(&mut self.out_buf_a, new_a);
            let old_b = std::mem::replace(&mut self.out_buf_b, new_b);
            let old_p = std::mem::replace(&mut self.prev_field_buf, new_p);
            self.ctx.destroy_buffer(old_a);
            self.ctx.destroy_buffer(old_b);
            self.ctx.destroy_buffer(old_p);

            for slot in &mut self.slots {
                let new_rb = self.ctx.create_buffer(
                    max_out_bytes,
                    vk::BufferUsageFlags::TRANSFER_DST,
                    BufferMem::HostReadback,
                )?;
                let old_rb = std::mem::replace(&mut slot.readback_buf, new_rb);
                self.ctx.destroy_buffer(old_rb);
                update_compute_descriptors(
                    &self.ctx,
                    slot,
                    &self.out_buf_a,
                    &self.out_buf_b,
                    &self.prev_field_buf,
                );
            }
        }
        Ok(())
    }

    fn upload_batch_textures(&mut self, batch: &GxFrameBatch) -> Result<(), String> {
        for up in &batch.texture_uploads {
            let img = self.ctx.upload_rgba_texture(
                u32::from(up.key.width),
                u32::from(up.key.height),
                &up.rgba,
            )?;
            if let Some(old) = self.gpu_textures.insert(up.key, img) {
                self.ctx.wait_idle();
                self.ctx.destroy_image_2d(old);
            }
        }
        Ok(())
    }

    fn get_or_create_pipeline(&mut self, key: PipelineKey) -> Result<vk::Pipeline, String> {
        if let Some(&pipe) = self.pipelines.get(&key) {
            return Ok(pipe);
        }
        let pipe = self.ctx.create_graphics_pipeline(&key)?;
        self.pipelines.insert(key, pipe);
        Ok(pipe)
    }

    fn next_slot_ready(&mut self) -> Result<usize, String> {
        let idx = self.slot_idx;
        self.slot_idx = (self.slot_idx + 1) % self.slots.len();
        let fence = self.slots[idx].fence;
        // SAFETY: Waiting on and resetting this slot's fence and descriptor pool before reuse.
        unsafe {
            self.ctx
                .device
                .wait_for_fences(&[fence], true, u64::MAX)
                .map_err(|e| format!("wait_for_fences failed: {e}"))?;
            self.ctx
                .device
                .reset_fences(&[fence])
                .map_err(|e| format!("reset_fences failed: {e}"))?;
            self.ctx
                .device
                .reset_descriptor_pool(
                    self.slots[idx].ds_gfx_pool,
                    vk::DescriptorPoolResetFlags::empty(),
                )
                .map_err(|e| format!("reset_descriptor_pool failed: {e}"))?;
        }
        self.slots[idx].ds_gfx_cache.clear();
        Ok(idx)
    }

    fn record_batch_ops(&mut self, slot_idx: usize, batch: &GxFrameBatch) -> Result<(), String> {
        if batch.ops.is_empty() {
            return Ok(());
        }
        let scale = self.config.render_scale.clamp(1, 8) as f32;

        // Upload vertices and per-draw UBOs
        let vtx_count = batch.vertices.len().min(MAX_SLOT_VERTICES);
        self.slots[slot_idx].vtx_buf.write_slice(0, &batch.vertices[..vtx_count]);

        let vtx_handle = self.slots[slot_idx].vtx_buf.handle;
        let vtx_bytes = self.slots[slot_idx].vtx_buf.size;
        let ubo_handle = self.slots[slot_idx].ubo_buf.handle;
        let ds_pool = self.slots[slot_idx].ds_gfx_pool;

        let mut draw_pipes: Vec<(usize, vk::Pipeline, vk::DescriptorSet)> =
            Vec::with_capacity(batch.ops.len());
        let mut draw_slot = 0usize;
        for op in &batch.ops {
            if let GxBatchOp::Draw(d) = op {
                if draw_slot >= MAX_SLOT_DRAWS {
                    break;
                }
                let ubo_off = draw_slot * (UBO_SLOT_STRIDE as usize);
                self.slots[slot_idx]
                    .ubo_buf
                    .write_slice(ubo_off, std::slice::from_ref(&d.uniforms));
                let pipe = self.get_or_create_pipeline(d.key)?;

                let ds_gfx = if let Some(&cached) =
                    self.slots[slot_idx].ds_gfx_cache.get(&d.bound_textures)
                {
                    cached
                } else {
                    let ds = self.ctx.alloc_desc_set_from(ds_pool, self.ctx.ds_layout_gfx)?;
                    let vtx_info = vk::DescriptorBufferInfo {
                        buffer: vtx_handle,
                        offset: 0,
                        range: vtx_bytes,
                    };
                    let ubo_info = vk::DescriptorBufferInfo {
                        buffer: ubo_handle,
                        offset: 0,
                        range: std::mem::size_of::<TevUniforms>() as u64,
                    };
                    let mut img_infos = [vk::DescriptorImageInfo {
                        sampler: self.samplers[1][1],
                        image_view: self.fallback_tex.view,
                        image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    }; 8];
                    for (i, tex_slot) in d.bound_textures.iter().enumerate() {
                        if let Some((k, ws, wt)) = tex_slot {
                            img_infos[i].sampler =
                                self.samplers[(*ws).min(2) as usize][(*wt).min(2) as usize];
                            if let Some(img) = self.gpu_textures.get(k) {
                                img_infos[i].image_view = img.view;
                            }
                        }
                    }
                    let writes = [
                        vk::WriteDescriptorSet::default()
                            .dst_set(ds)
                            .dst_binding(0)
                            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                            .buffer_info(std::slice::from_ref(&vtx_info)),
                        vk::WriteDescriptorSet::default()
                            .dst_set(ds)
                            .dst_binding(1)
                            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC)
                            .buffer_info(std::slice::from_ref(&ubo_info)),
                        vk::WriteDescriptorSet::default()
                            .dst_set(ds)
                            .dst_binding(2)
                            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                            .image_info(&img_infos),
                    ];
                    // SAFETY: `ds` is freshly allocated for this idle slot and all handles are valid.
                    unsafe { self.ctx.device.update_descriptor_sets(&writes, &[]) };
                    self.slots[slot_idx].ds_gfx_cache.insert(d.bound_textures, ds);
                    ds
                };

                draw_pipes.push((draw_slot, pipe, ds_gfx));
                draw_slot += 1;
            }
        }

        let cmd = self.slots[slot_idx].cmd;
        let rp_begin = vk::RenderPassBeginInfo::default()
            .render_pass(self.ctx.render_pass)
            .framebuffer(self.efb_fb)
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D { width: self.efb_color.width, height: self.efb_color.height },
            });

        // SAFETY: `cmd` is recording and `efb_fb` matches `render_pass`.
        unsafe {
            self.ctx.device.cmd_begin_render_pass(cmd, &rp_begin, vk::SubpassContents::INLINE);
        }

        let mut pipe_cursor = 0usize;
        for op in &batch.ops {
            match op {
                GxBatchOp::Draw(d) => {
                    if pipe_cursor >= draw_pipes.len() {
                        break;
                    }
                    let (d_idx, pipe, ds_gfx) = draw_pipes[pipe_cursor];
                    pipe_cursor += 1;
                    let vp = vk::Viewport {
                        x: d.viewport[0] * scale,
                        y: d.viewport[1] * scale,
                        width: (d.viewport[2] * scale).max(1.0),
                        height: (d.viewport[3] * scale).max(1.0),
                        min_depth: d.depth_range[0],
                        max_depth: d.depth_range[1],
                    };
                    let sc_x = ((d.scissor[0] as f32 * scale) as i32)
                        .clamp(0, self.efb_color.width as i32);
                    let sc_y = ((d.scissor[1] as f32 * scale) as i32)
                        .clamp(0, self.efb_color.height as i32);
                    let sc_w = ((d.scissor[2] as f32 * scale) as u32)
                        .min(self.efb_color.width - sc_x as u32);
                    let sc_h = ((d.scissor[3] as f32 * scale) as u32)
                        .min(self.efb_color.height - sc_y as u32);
                    let sc = vk::Rect2D {
                        offset: vk::Offset2D { x: sc_x, y: sc_y },
                        extent: vk::Extent2D { width: sc_w.max(1), height: sc_h.max(1) },
                    };
                    let dyn_off = (d_idx as u32) * (UBO_SLOT_STRIDE as u32);
                    // SAFETY: Recording valid pipeline, dynamic state, descriptor set, and draw command.
                    unsafe {
                        self.ctx.device.cmd_bind_pipeline(
                            cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            pipe,
                        );
                        self.ctx.device.cmd_set_viewport(cmd, 0, &[vp]);
                        self.ctx.device.cmd_set_scissor(cmd, 0, &[sc]);
                        self.ctx.device.cmd_bind_descriptor_sets(
                            cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            self.ctx.pipe_layout_gfx,
                            0,
                            &[ds_gfx],
                            &[dyn_off],
                        );
                        self.ctx.device.cmd_draw(cmd, d.vertex_count, 1, d.first_vertex, 0);
                    }
                }
                GxBatchOp::Clear(cl) => {
                    record_clear_attachment(
                        &self.ctx,
                        cmd,
                        cl,
                        scale,
                        self.efb_color.width,
                        self.efb_color.height,
                    );
                }
            }
        }

        // SAFETY: Matching `cmd_begin_render_pass`.
        unsafe { self.ctx.device.cmd_end_render_pass(cmd) };
        Ok(())
    }

    fn submit_draws_only(&mut self, batch: &GxFrameBatch) -> Result<(), String> {
        if batch.is_empty() {
            return Ok(());
        }
        self.upload_batch_textures(batch)?;
        let slot_idx = self.next_slot_ready()?;
        let cmd = self.slots[slot_idx].cmd;
        let fence = self.slots[slot_idx].fence;
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: `cmd` is idle because `fence` was waited.
        unsafe {
            self.ctx
                .device
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .map_err(|e| format!("reset_command_buffer failed: {e}"))?;
            self.ctx
                .device
                .begin_command_buffer(cmd, &begin)
                .map_err(|e| format!("begin_command_buffer failed: {e}"))?;
        }
        self.record_batch_ops(slot_idx, batch)?;
        // SAFETY: Ending command buffer and submitting asynchronously to graphics queue.
        unsafe {
            self.ctx
                .device
                .end_command_buffer(cmd)
                .map_err(|e| format!("end_command_buffer failed: {e}"))?;
            let submit = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd));
            self.ctx
                .device
                .queue_submit(self.ctx.queue, &[submit], fence)
                .map_err(|e| format!("queue_submit failed: {e}"))?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn record_postprocess_copy(
        &mut self,
        slot_idx: usize,
        src_left: u16,
        src_top: u16,
        src_width: u16,
        src_height: u16,
        odd_field: bool,
    ) -> (u32, u32, vk::Buffer) {
        let scale = self.config.render_scale.clamp(1, 8);
        let x = (u32::from(src_left) * scale).min(self.efb_color.width.saturating_sub(1));
        let y = (u32::from(src_top) * scale).min(self.efb_color.height.saturating_sub(1));
        let w = (u32::from(src_width) * scale).clamp(1, self.efb_color.width - x);
        let h = (u32::from(src_height) * scale).clamp(1, self.efb_color.height - y);
        let cmd = self.slots[slot_idx].cmd;

        self.ctx.transition_image(
            cmd,
            &mut self.efb_color,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
            vk::AccessFlags::TRANSFER_READ,
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
            vk::PipelineStageFlags::TRANSFER,
        );

        let region = vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_offset(vk::Offset3D { x: x as i32, y: y as i32, z: 0 })
            .image_extent(vk::Extent3D { width: w, height: h, depth: 1 });
        // SAFETY: `efb_color` is in `TRANSFER_SRC_OPTIMAL` and `out_buf_a` fits `w * h * 4` bytes.
        unsafe {
            self.ctx.device.cmd_copy_image_to_buffer(
                cmd,
                self.efb_color.handle,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                self.out_buf_a.handle,
                &[region],
            );
        }

        self.ctx.transition_image(
            cmd,
            &mut self.efb_color,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::AccessFlags::TRANSFER_READ,
            vk::AccessFlags::COLOR_ATTACHMENT_WRITE | vk::AccessFlags::COLOR_ATTACHMENT_READ,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
        );

        let mode_id = match self.config.deinterlace {
            DeinterlaceMode::Bob => 0u32,
            DeinterlaceMode::Blend => 1,
            DeinterlaceMode::Weave => 2,
        };
        let params = PostParams {
            dims: [w, h, w, h],
            mode: [mode_id, u32::from(odd_field), u32::from(self.config.fxaa), 0],
            filter: [0.0, 1.0, 0.0, 1.0],
        };
        self.slots[slot_idx].post_ubo.write_slice(0, std::slice::from_ref(&params));

        // Barrier: transfer write -> compute shader read on out_buf_a
        buf_barrier(
            &self.ctx,
            cmd,
            self.out_buf_a.handle,
            vk::AccessFlags::TRANSFER_WRITE,
            vk::AccessFlags::SHADER_READ,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::COMPUTE_SHADER,
        );

        let gx = w.div_ceil(8);
        let gy = h.div_ceil(8);
        let ds_deint = self.slots[slot_idx].ds_deint;
        // SAFETY: Dispatching valid deinterlace compute pipeline with bound descriptor set.
        unsafe {
            self.ctx.device.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.ctx.cp_deint.pipeline,
            );
            self.ctx.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.ctx.cp_deint.layout,
                0,
                &[ds_deint],
                &[],
            );
            self.ctx.device.cmd_dispatch(cmd, gx, gy, 1);
        }

        let final_buf = if self.config.fxaa {
            buf_barrier(
                &self.ctx,
                cmd,
                self.out_buf_b.handle,
                vk::AccessFlags::SHADER_WRITE,
                vk::AccessFlags::SHADER_READ,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
            );
            let ds_fxaa = self.slots[slot_idx].ds_fxaa;
            // SAFETY: Dispatching valid FXAA compute pipeline (`out_buf_b -> out_buf_a`).
            unsafe {
                self.ctx.device.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.ctx.cp_fxaa.pipeline,
                );
                self.ctx.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.ctx.cp_fxaa.layout,
                    0,
                    &[ds_fxaa],
                    &[],
                );
                self.ctx.device.cmd_dispatch(cmd, gx, gy, 1);
            }
            self.out_buf_a.handle
        } else {
            self.out_buf_b.handle
        };

        // Update previous-field buffer for Weave deinterlacing
        let byte_len = (w as u64) * (h as u64) * 4;
        buf_barrier(
            &self.ctx,
            cmd,
            final_buf,
            vk::AccessFlags::SHADER_WRITE,
            vk::AccessFlags::TRANSFER_READ,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::TRANSFER,
        );
        let copy_reg = vk::BufferCopy { src_offset: 0, dst_offset: 0, size: byte_len };
        // SAFETY: Both buffers are sized for `byte_len` and synchronized by the barrier above.
        unsafe {
            self.ctx.device.cmd_copy_buffer(
                cmd,
                final_buf,
                self.prev_field_buf.handle,
                &[copy_reg],
            );
        }

        (w, h, final_buf)
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_and_readback(
        &mut self,
        batch: &GxFrameBatch,
        src_left: u16,
        src_top: u16,
        src_width: u16,
        src_height: u16,
        odd_field: bool,
        post_clear: Option<EfbClearCmd>,
        mut out_buf: Vec<u8>,
    ) -> ReadbackResult {
        self.upload_batch_textures(batch)?;
        let slot_idx = self.next_slot_ready()?;
        let cmd = self.slots[slot_idx].cmd;
        let fence = self.slots[slot_idx].fence;
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);

        // SAFETY: `cmd` is idle after fence wait.
        unsafe {
            self.ctx
                .device
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .map_err(|e| format!("reset_command_buffer failed: {e}"))?;
            self.ctx
                .device
                .begin_command_buffer(cmd, &begin)
                .map_err(|e| format!("begin_command_buffer failed: {e}"))?;
        }

        self.record_batch_ops(slot_idx, batch)?;
        let (w, h, final_buf) = self
            .record_postprocess_copy(slot_idx, src_left, src_top, src_width, src_height, odd_field);

        let byte_len = (w as usize) * (h as usize) * 4;
        let copy_rb = vk::BufferCopy { src_offset: 0, dst_offset: 0, size: byte_len as u64 };
        // SAFETY: Copying post-processed RGBA pixels into the slot's host-visible readback buffer.
        unsafe {
            self.ctx.device.cmd_copy_buffer(
                cmd,
                final_buf,
                self.slots[slot_idx].readback_buf.handle,
                &[copy_rb],
            );
        }

        if let Some(cl) = post_clear {
            let scale = self.config.render_scale.clamp(1, 8) as f32;
            let rp_begin = vk::RenderPassBeginInfo::default()
                .render_pass(self.ctx.render_pass)
                .framebuffer(self.efb_fb)
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: vk::Extent2D {
                        width: self.efb_color.width,
                        height: self.efb_color.height,
                    },
                });
            // SAFETY: Clearing EFB region after the copy completes.
            unsafe {
                self.ctx.device.cmd_begin_render_pass(cmd, &rp_begin, vk::SubpassContents::INLINE);
            }
            record_clear_attachment(
                &self.ctx,
                cmd,
                &cl,
                scale,
                self.efb_color.width,
                self.efb_color.height,
            );
            // SAFETY: Matching `cmd_begin_render_pass`.
            unsafe { self.ctx.device.cmd_end_render_pass(cmd) };
        }

        // SAFETY: Ending command buffer, submitting, and waiting for readback completion.
        unsafe {
            self.ctx
                .device
                .end_command_buffer(cmd)
                .map_err(|e| format!("end_command_buffer failed: {e}"))?;
            let submit = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd));
            self.ctx
                .device
                .queue_submit(self.ctx.queue, &[submit], fence)
                .map_err(|e| format!("queue_submit(readback) failed: {e}"))?;
            self.ctx
                .device
                .wait_for_fences(&[fence], true, u64::MAX)
                .map_err(|e| format!("wait_for_fences(readback) failed: {e}"))?;
        }

        out_buf.resize(byte_len, 0);
        if let Some(mapped) = self.slots[slot_idx].readback_buf.as_slice() {
            let n = byte_len.min(mapped.len());
            out_buf[..n].copy_from_slice(&mapped[..n]);
        }
        Ok((w, h, out_buf))
    }

    #[cfg(unix)]
    fn execute_present_shared(
        &mut self,
        batch: &GxFrameBatch,
        src_left: u16,
        src_top: u16,
        src_width: u16,
        src_height: u16,
        odd_field: bool,
    ) -> Result<Option<SharedPresent>, String> {
        if !self.ctx.supports_sharing {
            return Err("Unix external-memory sharing not supported on this GPU".into());
        }
        let scale = self.config.render_scale.clamp(1, 8);
        let w = u32::from(src_width) * scale;
        let h = u32::from(src_height) * scale;
        let needed = (w as u64) * (h as u64) * 4;
        let new_buffers = self.shared_ring.ensure_capacity(&self.ctx, needed)?;
        let Some((id, dst_buf, _cap, wait_sem, ready_sem)) = self.shared_ring.acquire_free_slot()
        else {
            return Ok(None);
        };

        self.upload_batch_textures(batch)?;
        let slot_idx = self.next_slot_ready()?;
        let cmd = self.slots[slot_idx].cmd;
        let fence = self.slots[slot_idx].fence;
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: `cmd` is idle after fence wait.
        unsafe {
            self.ctx
                .device
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .map_err(|e| format!("reset_command_buffer failed: {e}"))?;
            self.ctx
                .device
                .begin_command_buffer(cmd, &begin)
                .map_err(|e| format!("begin_command_buffer failed: {e}"))?;
        }
        self.record_batch_ops(slot_idx, batch)?;
        let (out_w, out_h, final_buf) = self
            .record_postprocess_copy(slot_idx, src_left, src_top, src_width, src_height, odd_field);
        let copy_reg = vk::BufferCopy {
            src_offset: 0,
            dst_offset: 0,
            size: (out_w as u64) * (out_h as u64) * 4,
        };
        // SAFETY: Copying RGBA output directly into the exported external-memory ring slot.
        unsafe {
            self.ctx.device.cmd_copy_buffer(cmd, final_buf, dst_buf, &[copy_reg]);
            self.ctx
                .device
                .end_command_buffer(cmd)
                .map_err(|e| format!("end_command_buffer failed: {e}"))?;
        }

        let wait_sems = wait_sem.into_iter().collect::<Vec<_>>();
        let wait_stages = [vk::PipelineStageFlags::TRANSFER];
        let mut submit = vk::SubmitInfo::default()
            .command_buffers(std::slice::from_ref(&cmd))
            .signal_semaphores(std::slice::from_ref(&ready_sem));
        if !wait_sems.is_empty() {
            submit = submit.wait_semaphores(&wait_sems).wait_dst_stage_mask(&wait_stages);
        }
        // SAFETY: Submitting with valid semaphore synchronization for zero-copy presentation.
        unsafe {
            self.ctx
                .device
                .queue_submit(self.ctx.queue, &[submit], fence)
                .map_err(|e| format!("queue_submit(shared) failed: {e}"))?;
        }

        Ok(Some(SharedPresent {
            new_buffers,
            frame: SharedFrame { id, size: (out_w, out_h), offset: 0, stride: out_w * 4 },
        }))
    }

    #[cfg(unix)]
    fn execute_present_dmabuf(
        &mut self,
        batch: &GxFrameBatch,
        src_left: u16,
        src_top: u16,
        src_width: u16,
        src_height: u16,
        odd_field: bool,
    ) -> Result<Option<DmabufFrame>, String> {
        if !self.ctx.supports_dmabuf {
            return Err("Linux DMA-BUF export not supported on this GPU".into());
        }
        let scale = self.config.render_scale.clamp(1, 8);
        let w = u32::from(src_width) * scale;
        let h = u32::from(src_height) * scale;
        let needed = (w as u64) * (h as u64) * 4;
        self.dmabuf_ring.ensure_capacity(&self.ctx, needed)?;
        let Some((id, dst_buf, _cap, fd)) = self.dmabuf_ring.acquire_free_slot() else {
            return Ok(None);
        };

        self.upload_batch_textures(batch)?;
        let slot_idx = self.next_slot_ready()?;
        let cmd = self.slots[slot_idx].cmd;
        let fence = self.slots[slot_idx].fence;
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: `cmd` is idle after fence wait.
        unsafe {
            self.ctx
                .device
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .map_err(|e| format!("reset_command_buffer failed: {e}"))?;
            self.ctx
                .device
                .begin_command_buffer(cmd, &begin)
                .map_err(|e| format!("begin_command_buffer failed: {e}"))?;
        }
        self.record_batch_ops(slot_idx, batch)?;
        let (out_w, out_h, final_buf) = self
            .record_postprocess_copy(slot_idx, src_left, src_top, src_width, src_height, odd_field);
        let copy_reg = vk::BufferCopy {
            src_offset: 0,
            dst_offset: 0,
            size: (out_w as u64) * (out_h as u64) * 4,
        };
        // SAFETY: Copying RGBA output directly into the exported DMA-BUF slot and waiting for completion.
        unsafe {
            self.ctx.device.cmd_copy_buffer(cmd, final_buf, dst_buf, &[copy_reg]);
            self.ctx
                .device
                .end_command_buffer(cmd)
                .map_err(|e| format!("end_command_buffer failed: {e}"))?;
            let submit = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd));
            self.ctx
                .device
                .queue_submit(self.ctx.queue, &[submit], fence)
                .map_err(|e| format!("queue_submit(dmabuf) failed: {e}"))?;
            self.ctx
                .device
                .wait_for_fences(&[fence], true, u64::MAX)
                .map_err(|e| format!("wait_for_fences(dmabuf) failed: {e}"))?;
        }

        Ok(Some(DmabufFrame { id, fd, size: (out_w, out_h), offset: 0, stride: out_w * 4 }))
    }

    fn destroy(mut self) {
        self.ctx.wait_idle();
        #[cfg(unix)]
        {
            self.shared_ring.destroy_all(&self.ctx);
            self.dmabuf_ring.destroy_all(&self.ctx);
        }
        for (_, pipe) in self.pipelines.drain() {
            // SAFETY: Device is idle and worker owns all cached pipelines.
            unsafe { self.ctx.device.destroy_pipeline(pipe, None) };
        }
        for (_, img) in self.gpu_textures.drain() {
            self.ctx.destroy_image_2d(img);
        }
        // SAFETY: Device is idle; destroying owned framebuffer, samplers, fences, pools, and buffers.
        unsafe {
            self.ctx.device.destroy_framebuffer(self.efb_fb, None);
        }
        destroy_sampler_grid(&self.ctx, self.samplers);
        for slot in self.slots {
            // SAFETY: Device is idle; destroying slot fence and per-slot descriptor pool.
            unsafe {
                self.ctx.device.destroy_fence(slot.fence, None);
                self.ctx.device.destroy_descriptor_pool(slot.ds_gfx_pool, None);
            }
            self.ctx.destroy_buffer(slot.vtx_buf);
            self.ctx.destroy_buffer(slot.ubo_buf);
            self.ctx.destroy_buffer(slot.post_ubo);
            self.ctx.destroy_buffer(slot.readback_buf);
        }
        self.ctx.destroy_image_2d(self.efb_color);
        self.ctx.destroy_image_2d(self.efb_depth);
        self.ctx.destroy_image_2d(self.fallback_tex);
        self.ctx.destroy_buffer(self.out_buf_a);
        self.ctx.destroy_buffer(self.out_buf_b);
        self.ctx.destroy_buffer(self.prev_field_buf);
    }
}

fn init_efb_images(
    ctx: &VkContext,
    color: &mut Image2D,
    depth: &mut Image2D,
) -> Result<(), String> {
    let cmd = ctx.alloc_cmd_buf()?;
    let fence = ctx.create_fence(false)?;
    let begin =
        vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
    // SAFETY: Recording one-time clear and layout transitions for freshly created EFB images.
    unsafe {
        ctx.device
            .begin_command_buffer(cmd, &begin)
            .map_err(|e| format!("begin_command_buffer(init efb) failed: {e}"))?;
    }
    ctx.transition_image(
        cmd,
        color,
        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        vk::AccessFlags::empty(),
        vk::AccessFlags::TRANSFER_WRITE,
        vk::PipelineStageFlags::TOP_OF_PIPE,
        vk::PipelineStageFlags::TRANSFER,
    );
    ctx.transition_image(
        cmd,
        depth,
        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        vk::AccessFlags::empty(),
        vk::AccessFlags::TRANSFER_WRITE,
        vk::PipelineStageFlags::TOP_OF_PIPE,
        vk::PipelineStageFlags::TRANSFER,
    );
    let clear_col = vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] };
    let clear_z = vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 };
    let range_c = vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    };
    let range_d = vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::DEPTH,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    };
    // SAFETY: Both images are in `TRANSFER_DST_OPTIMAL` layout.
    unsafe {
        ctx.device.cmd_clear_color_image(
            cmd,
            color.handle,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &clear_col,
            &[range_c],
        );
        ctx.device.cmd_clear_depth_stencil_image(
            cmd,
            depth.handle,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &clear_z,
            &[range_d],
        );
    }
    ctx.transition_image(
        cmd,
        color,
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        vk::AccessFlags::TRANSFER_WRITE,
        vk::AccessFlags::COLOR_ATTACHMENT_WRITE | vk::AccessFlags::COLOR_ATTACHMENT_READ,
        vk::PipelineStageFlags::TRANSFER,
        vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
    );
    ctx.transition_image(
        cmd,
        depth,
        vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        vk::AccessFlags::TRANSFER_WRITE,
        vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE
            | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ,
        vk::PipelineStageFlags::TRANSFER,
        vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS,
    );
    // SAFETY: Submitting init command buffer, waiting for completion, and freeing transient objects.
    unsafe {
        ctx.device
            .end_command_buffer(cmd)
            .map_err(|e| format!("end_command_buffer(init efb) failed: {e}"))?;
        let submit = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd));
        ctx.device
            .queue_submit(ctx.queue, &[submit], fence)
            .map_err(|e| format!("queue_submit(init efb) failed: {e}"))?;
        ctx.device
            .wait_for_fences(&[fence], true, u64::MAX)
            .map_err(|e| format!("wait_for_fences(init efb) failed: {e}"))?;
        ctx.device.destroy_fence(fence, None);
        ctx.device.free_command_buffers(ctx.cmd_pool, &[cmd]);
    }
    Ok(())
}

fn create_sampler_grid(
    ctx: &VkContext,
    filter: gc_types::TextureFilter,
    anisotropy: u32,
) -> Result<[[vk::Sampler; 3]; 3], String> {
    let mut grid = [[vk::Sampler::null(); 3]; 3];
    for (ws, row) in grid.iter_mut().enumerate() {
        for (wt, slot) in row.iter_mut().enumerate() {
            *slot = ctx.create_sampler_with_wrap(filter, anisotropy, ws as u8, wt as u8)?;
        }
    }
    Ok(grid)
}

fn destroy_sampler_grid(ctx: &VkContext, samplers: [[vk::Sampler; 3]; 3]) {
    for row in samplers {
        for s in row {
            if s != vk::Sampler::null() {
                // SAFETY: Device is idle and worker owns every sampler in the grid.
                unsafe { ctx.device.destroy_sampler(s, None) };
            }
        }
    }
}

fn create_frame_slot(
    ctx: &VkContext,
    max_out_bytes: u64,
    out_a: &Buffer,
    out_b: &Buffer,
    prev_field: &Buffer,
) -> Result<FrameSlot, String> {
    let cmd = ctx.alloc_cmd_buf()?;
    let fence = ctx.create_fence(true)?;
    let vtx_bytes = (MAX_SLOT_VERTICES * std::mem::size_of::<GpuVertex>()) as u64;
    let ubo_bytes = (MAX_SLOT_DRAWS as u64) * UBO_SLOT_STRIDE;

    let vtx_buf =
        ctx.create_buffer(vtx_bytes, vk::BufferUsageFlags::STORAGE_BUFFER, BufferMem::HostUpload)?;
    let ubo_buf =
        ctx.create_buffer(ubo_bytes, vk::BufferUsageFlags::UNIFORM_BUFFER, BufferMem::HostUpload)?;
    let post_ubo =
        ctx.create_buffer(256, vk::BufferUsageFlags::UNIFORM_BUFFER, BufferMem::HostUpload)?;
    let readback_buf = ctx.create_buffer(
        max_out_bytes,
        vk::BufferUsageFlags::TRANSFER_DST,
        BufferMem::HostReadback,
    )?;

    let ds_gfx_pool = ctx.create_gfx_desc_pool(MAX_SLOT_GFX_SETS)?;
    let ds_deint = ctx.alloc_desc_set(ctx.cp_deint.ds_layout)?;
    let ds_fxaa = ctx.alloc_desc_set(ctx.cp_fxaa.ds_layout)?;

    let slot = FrameSlot {
        cmd,
        fence,
        vtx_buf,
        ubo_buf,
        post_ubo,
        readback_buf,
        ds_gfx_pool,
        ds_gfx_cache: HashMap::with_capacity(64),
        ds_deint,
        ds_fxaa,
    };
    update_compute_descriptors(ctx, &slot, out_a, out_b, prev_field);
    Ok(slot)
}

fn update_compute_descriptors(
    ctx: &VkContext,
    slot: &FrameSlot,
    out_a: &Buffer,
    out_b: &Buffer,
    prev_field: &Buffer,
) {
    let post_info = vk::DescriptorBufferInfo {
        buffer: slot.post_ubo.handle,
        offset: 0,
        range: std::mem::size_of::<PostParams>() as u64,
    };
    let a_info = vk::DescriptorBufferInfo { buffer: out_a.handle, offset: 0, range: out_a.size };
    let b_info = vk::DescriptorBufferInfo { buffer: out_b.handle, offset: 0, range: out_b.size };
    let p_info =
        vk::DescriptorBufferInfo { buffer: prev_field.handle, offset: 0, range: prev_field.size };

    let writes = [
        // Deinterlace: binding 0 = params, 1 = out_a (src), 2 = out_b (dst), 3 = prev_field
        vk::WriteDescriptorSet::default()
            .dst_set(slot.ds_deint)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
            .buffer_info(std::slice::from_ref(&post_info)),
        vk::WriteDescriptorSet::default()
            .dst_set(slot.ds_deint)
            .dst_binding(1)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(std::slice::from_ref(&a_info)),
        vk::WriteDescriptorSet::default()
            .dst_set(slot.ds_deint)
            .dst_binding(2)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(std::slice::from_ref(&b_info)),
        vk::WriteDescriptorSet::default()
            .dst_set(slot.ds_deint)
            .dst_binding(3)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(std::slice::from_ref(&p_info)),
        // FXAA: binding 0 = params, 1 = out_b (src), 2 = out_a (dst)
        vk::WriteDescriptorSet::default()
            .dst_set(slot.ds_fxaa)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
            .buffer_info(std::slice::from_ref(&post_info)),
        vk::WriteDescriptorSet::default()
            .dst_set(slot.ds_fxaa)
            .dst_binding(1)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(std::slice::from_ref(&b_info)),
        vk::WriteDescriptorSet::default()
            .dst_set(slot.ds_fxaa)
            .dst_binding(2)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(std::slice::from_ref(&a_info)),
    ];
    // SAFETY: Updating compute descriptor sets on an idle slot with valid buffers.
    unsafe { ctx.device.update_descriptor_sets(&writes, &[]) };
}

fn buf_barrier(
    ctx: &VkContext,
    cmd: vk::CommandBuffer,
    buffer: vk::Buffer,
    src_access: vk::AccessFlags,
    dst_access: vk::AccessFlags,
    src_stage: vk::PipelineStageFlags,
    dst_stage: vk::PipelineStageFlags,
) {
    let b = vk::BufferMemoryBarrier::default()
        .buffer(buffer)
        .offset(0)
        .size(vk::WHOLE_SIZE)
        .src_access_mask(src_access)
        .dst_access_mask(dst_access)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED);
    // SAFETY: `cmd` is recording and `buffer` is valid.
    unsafe {
        ctx.device.cmd_pipeline_barrier(
            cmd,
            src_stage,
            dst_stage,
            vk::DependencyFlags::empty(),
            &[],
            &[b],
            &[],
        );
    }
}

fn record_clear_attachment(
    ctx: &VkContext,
    cmd: vk::CommandBuffer,
    cl: &EfbClearCmd,
    scale: f32,
    fb_w: u32,
    fb_h: u32,
) {
    let mut atts = Vec::with_capacity(2);
    if cl.clear_color {
        atts.push(vk::ClearAttachment {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            color_attachment: 0,
            clear_value: vk::ClearValue { color: vk::ClearColorValue { float32: cl.color_rgba } },
        });
    }
    if cl.clear_depth {
        atts.push(vk::ClearAttachment {
            aspect_mask: vk::ImageAspectFlags::DEPTH,
            color_attachment: 0,
            clear_value: vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue { depth: cl.depth, stencil: 0 },
            },
        });
    }
    if atts.is_empty() {
        return;
    }
    let x = ((f32::from(cl.left) * scale) as i32).clamp(0, fb_w as i32);
    let y = ((f32::from(cl.top) * scale) as i32).clamp(0, fb_h as i32);
    let w = ((f32::from(cl.width) * scale) as u32).min(fb_w - x as u32);
    let h = ((f32::from(cl.height) * scale) as u32).min(fb_h - y as u32);
    if w == 0 || h == 0 {
        return;
    }
    let rect = vk::ClearRect {
        rect: vk::Rect2D {
            offset: vk::Offset2D { x, y },
            extent: vk::Extent2D { width: w, height: h },
        },
        base_array_layer: 0,
        layer_count: 1,
    };
    // SAFETY: Recording `cmd_clear_attachments` inside an active render pass with clamped bounds.
    unsafe { ctx.device.cmd_clear_attachments(cmd, &atts, &[rect]) };
}
