//! Dedicated `"gc-gx-vk"` Vulkan render thread (MTGS-style) with recycled
//! [`GxFrameBatch`] staging buffers, batched in-command-buffer texture uploads,
//! deferred image destruction (zero `vkDeviceWaitIdle`), GPU-resident
//! EFB-to-Texture conversion, 1x-8x internal EFB scaling, FXAA, Bob/Blend/Weave
//! deinterlacing, XFB snapshot preservation, and Unix zero-copy rings.
#![deny(unsafe_op_in_unsafe_fn)]

use std::marker::PhantomData;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::thread::{self, JoinHandle};

use ash::vk;
use gc_types::map::{EFB_HEIGHT, EFB_WIDTH};
use gc_types::{DeinterlaceMode, GxRenderConfig, TextureFilter};

use crate::cache::{FxHashMap, FxHashSet, PipelineKey, TextureKey};
use crate::shaders::{EfbCopyParams, GpuVertex, PostParams, TevUniforms};
#[cfg(target_os = "android")]
use crate::share::{AhbFrame, AhbRing};
#[cfg(unix)]
use crate::share::{DmabufFrame, DmabufRing, SharedFrame, SharedPresent, SharedRing};
#[cfg(target_os = "macos")]
use crate::share::{IosurfaceFrame, IosurfaceRing};
use crate::vulkan::{Buffer, BufferMem, DeviceInfo, Image2D, UBO_SLOT_STRIDE, VkContext};

/// Number of direct-mapped GPU batch slabs (`2` in-flight `FrameSlot`s + `1`
/// active CPU batch + `1` always-ready recycled slab = provably deadlock-free).
const SLAB_COUNT: usize = 4;
/// Vertex buffer capacity per slab (`131,072` compact 64-byte raw GPU vertices = 8 MiB).
pub(crate) const MAX_SLOT_VERTICES: usize = 131_072;
/// Index buffer capacity per frame slot (`524,288` indices = 2 MiB).
pub(crate) const MAX_SLOT_INDICES: usize = 524_288;
/// Uniform slot count per frame slot (`4,096` draws x `1280` bytes = 5 MiB).
pub(crate) const MAX_SLOT_DRAWS: usize = 4096;
/// Unified GPU `XfPool` capacity in 16-byte `uvec4` words per frame slot (`524,288` = 8 MiB).
pub(crate) const MAX_SLOT_XF_POOL_WORDS: usize = 524_288;
/// Maximum per-slot descriptor sets (`2 * MAX_SLOT_DRAWS` so resetting at
/// `ds_gfx_allocs >= MAX_SLOT_DRAWS` always guarantees a full frame of headroom).
const MAX_SLOT_GFX_SETS: u32 = (MAX_SLOT_DRAWS as u32) * 2;
/// Maximum GPU EFB-to-Texture ops per frame slot (`64` x `256` bytes = 16 KiB UBO).
pub(crate) const MAX_SLOT_EFB_COPIES: usize = 64;
/// Per-slot host-cached staging buffer for asynchronous pipelined EFB-to-RAM readbacks
/// (holds hundreds of CPU-read occlusion/minimap copies per frame with zero mid-frame stalls).
const ASYNC_EFB_RAM_BUF_BYTES: u64 = 2 * 1024 * 1024;
/// Bounded channel capacity for completed asynchronous EFB-to-RAM readbacks.
const ASYNC_EFB_RAM_CHANNEL_CAP: usize = 64;
/// Dynamic UBO stride for [`EfbCopyParams`].
const EFB_COPY_UBO_STRIDE: u64 = 256;
/// Initial per-slot texture upload staging ring size (`8 MiB`, grows on demand).
const INITIAL_TEX_STAGING_BYTES: u64 = 8 * 1024 * 1024;
/// Maximum cached GPU XFB strips for multi-band / partial XFB stitching (Dolphin `StitchXFBCopy`).
const MAX_XFB_STRIPS: usize = 12;
/// Total sampler table size: `3 wrap_s * 3 wrap_t * 2 mag * 2 min = 36`.
const SAMPLER_COUNT: usize = 36;

/// Packs `(wrap_s, wrap_t, mag_linear, min_linear)` into a sampler index `0..36`.
#[inline]
pub(crate) const fn pack_sampler_idx(
    wrap_s: u8,
    wrap_t: u8,
    mag_linear: bool,
    min_linear: bool,
) -> u8 {
    let ws = if wrap_s > 2 { 2 } else { wrap_s };
    let wt = if wrap_t > 2 { 2 } else { wrap_t };
    (ws * 3 + wt) * 4 + (mag_linear as u8) * 2 + (min_linear as u8)
}

/// One bound texture slot: `(TextureKey, packed_sampler_idx)`.
pub(crate) type BoundTexSlot = Option<(TextureKey, u8)>;

/// One decoded texture upload queued for the Vulkan render thread.
#[derive(Clone, Debug)]
pub(crate) struct TextureUpload {
    pub(crate) key: TextureKey,
    pub(crate) rgba: Vec<u8>,
}

/// One GPU indexed draw call inside a [`GxFrameBatch`] (stored flat in `batch.draws`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct GpuDrawCall {
    pub(crate) pipe_idx: u16,
    pub(crate) ubo_idx: u32,
    pub(crate) first_index: u32,
    pub(crate) index_count: u32,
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

/// GPU-resident EFB-to-Texture copy executed inline on the active command buffer
/// with zero PCIe readback and zero fence stall.
#[derive(Clone, Copy, Debug)]
pub(crate) struct GpuEfbCopyTexCmd {
    pub(crate) key: TextureKey,
    pub(crate) src_left: u16,
    pub(crate) src_top: u16,
    pub(crate) src_width: u16,
    pub(crate) src_height: u16,
    /// Destination Y offset in 1x native texels (`0` for full copies; `> 0` for
    /// partial sub-band updates composited into a larger parent GPU EFB texture).
    pub(crate) dst_y: u16,
    pub(crate) copy_format: u8,
    pub(crate) half_scale: bool,
    pub(crate) intensity_yuv: bool,
    pub(crate) is_depth: bool,
    pub(crate) efb_has_alpha: bool,
}

/// Metadata for an asynchronous pipelined EFB-to-RAM readback recorded inline on the
/// active command buffer and harvested once the slot's fence completes (~1 frame later).
#[derive(Clone, Copy, Debug)]
pub(crate) struct AsyncEfbRamSyncCmd {
    pub(crate) dest_addr: u32,
    pub(crate) target_addr: u32,
    pub(crate) dest_stride: u32,
    pub(crate) src_left: u16,
    pub(crate) src_top: u16,
    pub(crate) src_width: u16,
    pub(crate) src_height: u16,
    pub(crate) format: gc_gx::EfbCopyFormat,
    pub(crate) half_scale: bool,
    pub(crate) intensity_yuv: bool,
    pub(crate) is_depth: bool,
    pub(crate) pixel_format: gc_gx::bp::PixelFormat,
    pub(crate) epoch: u64,
}

/// Completed asynchronous EFB-to-RAM pixel/Z24 readback ready for CPU MEM1 block-tile encode.
pub(crate) struct CompletedEfbRamSync {
    pub(crate) cmd: AsyncEfbRamSyncCmd,
    pub(crate) bytes: Vec<u8>,
}

/// Ordered GPU operation inside a recycled [`GxFrameBatch`].
#[derive(Clone, Copy, Debug)]
pub(crate) enum GxBatchOp {
    Draw(usize),
    Clear(EfbClearCmd),
    EfbCopyToTex(GpuEfbCopyTexCmd),
    AsyncEfbRamSync(usize),
}

/// Persistently mapped typed Vulkan staging buffer (`HOST_VISIBLE | HOST_COHERENT`,
/// preferring `HOST_CACHED`) written directly by the CPU emulation thread with
/// zero intermediate `Vec` copies and zero `gc-gx-vk` `memcpy`.
pub(crate) struct MappedBuf<T: Copy> {
    buf: Buffer,
    len: usize,
    cap: usize,
    _marker: PhantomData<T>,
}

impl<T: Copy> MappedBuf<T> {
    fn new(buf: Buffer, cap: usize) -> Self {
        Self { buf, len: 0, cap, _marker: PhantomData }
    }

    #[inline]
    pub(crate) const fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub(crate) fn clear(&mut self) {
        self.len = 0;
    }

    #[inline]
    pub(crate) fn push(&mut self, val: T) {
        if self.len < self.cap {
            let slice = self.buf.as_mut_slice_typed::<T>(self.cap);
            if self.len < slice.len() {
                slice[self.len] = val;
                self.len += 1;
            }
        }
    }

    #[inline]
    pub(crate) fn extend_from_slice(&mut self, src: &[T]) {
        if src.is_empty() || self.len >= self.cap {
            return;
        }
        let slice = self.buf.as_mut_slice_typed::<T>(self.cap);
        let avail = slice.len().saturating_sub(self.len);
        let n = src.len().min(avail);
        slice[self.len..self.len + n].copy_from_slice(&src[..n]);
        self.len += n;
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[T] {
        self.buf.as_slice_typed::<T>(self.len)
    }

    #[inline]
    pub(crate) fn as_mut_slice(&mut self) -> &mut [T] {
        self.buf.as_mut_slice_typed::<T>(self.len)
    }

    #[inline]
    pub(crate) fn spare_slice_mut(&mut self) -> &mut [T] {
        let len = self.len;
        let slice = self.buf.as_mut_slice_typed::<T>(self.cap);
        if len <= slice.len() { &mut slice[len..] } else { &mut [] }
    }

    #[inline]
    pub(crate) fn advance_len(&mut self, n: usize) {
        self.len = self.len.saturating_add(n).min(self.cap);
    }

    #[inline]
    pub(crate) const fn handle(&self) -> vk::Buffer {
        self.buf.handle
    }

    #[inline]
    pub(crate) const fn byte_size(&self) -> u64 {
        self.buf.size
    }

    fn into_buffer(self) -> Buffer {
        self.buf
    }
}

/// Persistently mapped `UBO_SLOT_STRIDE`-aligned `TevUniforms` buffer with
/// inline deduplication across consecutive draws sharing identical TEV state.
pub(crate) struct MappedUboBuf {
    buf: Buffer,
    len: usize,
    cap: usize,
    last: Box<TevUniforms>,
    has_last: bool,
}

impl MappedUboBuf {
    fn new(buf: Buffer, cap: usize) -> Self {
        Self { buf, len: 0, cap, last: Box::new(TevUniforms::default()), has_last: false }
    }

    #[inline]
    pub(crate) const fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub(crate) fn clear(&mut self) {
        self.len = 0;
        self.has_last = false;
    }

    /// Returns true if the already-written dynamic UBO slot `slot_idx` matches `uniforms`.
    #[inline]
    pub(crate) fn matches_slot(&self, slot_idx: u32, uniforms: &TevUniforms) -> bool {
        let idx = slot_idx as usize;
        if idx >= self.len {
            return false;
        }
        if self.has_last && idx + 1 == self.len {
            return &*self.last == uniforms;
        }
        let byte_off = idx * (UBO_SLOT_STRIDE as usize);
        let Some(mapped) = self.buf.as_slice() else {
            return false;
        };
        let sz = std::mem::size_of::<TevUniforms>();
        if byte_off + sz > mapped.len() {
            return false;
        }
        // SAFETY: `TevUniforms` is `#[repr(C)]` plain `u32`/`f32` array data with zero padding.
        let src_bytes = unsafe {
            std::slice::from_raw_parts((uniforms as *const TevUniforms).cast::<u8>(), sz)
        };
        mapped[byte_off..byte_off + sz] == *src_bytes
    }

    /// Writes `uniforms` into the next `UBO_SLOT_STRIDE`-aligned slot unless it
    /// matches the immediately preceding slot, returning the dynamic UBO slot index.
    #[inline]
    pub(crate) fn push_or_reuse(&mut self, uniforms: &TevUniforms) -> u32 {
        if self.has_last && self.len > 0 && &*self.last == uniforms {
            return (self.len - 1) as u32;
        }
        if self.len < self.cap {
            let slot = self.len;
            let byte_off = slot * (UBO_SLOT_STRIDE as usize);
            self.buf.write_slice(byte_off, std::slice::from_ref(uniforms));
            *self.last = *uniforms;
            self.has_last = true;
            self.len += 1;
            slot as u32
        } else {
            self.cap.saturating_sub(1) as u32
        }
    }

    #[inline]
    pub(crate) const fn handle(&self) -> vk::Buffer {
        self.buf.handle
    }

    fn into_buffer(self) -> Buffer {
        self.buf
    }
}

/// Direct-mapped CPU->GPU batch slab transferred to the `"gc-gx-vk"` thread and
/// returned via `recycle_rx` once its GPU fence completes (zero steady-state
/// heap allocations and zero `gc-gx-vk` vertex/index/XF/UBO `memcpy`).
pub(crate) struct GxFrameBatch {
    pub(crate) slab_id: usize,
    pub(crate) vertices: MappedBuf<GpuVertex>,
    pub(crate) indices: MappedBuf<u32>,
    pub(crate) xf_pool: MappedBuf<[u32; 4]>,
    pub(crate) ubo_buf: MappedUboBuf,
    pub(crate) pipeline_keys: Vec<PipelineKey>,
    pub(crate) draws: Vec<GpuDrawCall>,
    pub(crate) ops: Vec<GxBatchOp>,
    pub(crate) texture_uploads: Vec<TextureUpload>,
    pub(crate) evict_textures: Vec<TextureKey>,
    pub(crate) async_efb_ram_syncs: Vec<AsyncEfbRamSyncCmd>,
    pub(crate) efb_copy_count: usize,
}

impl GxFrameBatch {
    fn new_slab(ctx: &VkContext, slab_id: usize) -> Result<Self, String> {
        let vtx_bytes = (MAX_SLOT_VERTICES * std::mem::size_of::<GpuVertex>()) as u64;
        let idx_bytes = (MAX_SLOT_INDICES * std::mem::size_of::<u32>()) as u64;
        let xf_bytes = (MAX_SLOT_XF_POOL_WORDS * std::mem::size_of::<[u32; 4]>()) as u64;
        let ubo_bytes = (MAX_SLOT_DRAWS as u64) * UBO_SLOT_STRIDE;

        let vtx_buf = ctx.create_buffer(
            vtx_bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            BufferMem::HostCachedUpload,
        )?;
        let idx_buf = ctx.create_buffer(
            idx_bytes,
            vk::BufferUsageFlags::INDEX_BUFFER,
            BufferMem::HostCachedUpload,
        )?;
        let xf_buf = ctx.create_buffer(
            xf_bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            BufferMem::HostCachedUpload,
        )?;
        let ubo_buf = ctx.create_buffer(
            ubo_bytes,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            BufferMem::HostCachedUpload,
        )?;

        Ok(Self {
            slab_id,
            vertices: MappedBuf::new(vtx_buf, MAX_SLOT_VERTICES),
            indices: MappedBuf::new(idx_buf, MAX_SLOT_INDICES),
            xf_pool: MappedBuf::new(xf_buf, MAX_SLOT_XF_POOL_WORDS),
            ubo_buf: MappedUboBuf::new(ubo_buf, MAX_SLOT_DRAWS),
            pipeline_keys: Vec::with_capacity(64),
            draws: Vec::with_capacity(512),
            ops: Vec::with_capacity(512),
            texture_uploads: Vec::with_capacity(64),
            evict_textures: Vec::new(),
            async_efb_ram_syncs: Vec::with_capacity(16),
            efb_copy_count: 0,
        })
    }

    pub(crate) fn clear(&mut self) {
        self.vertices.clear();
        self.indices.clear();
        self.xf_pool.clear();
        self.ubo_buf.clear();
        self.pipeline_keys.clear();
        self.draws.clear();
        self.ops.clear();
        self.texture_uploads.clear();
        self.evict_textures.clear();
        self.async_efb_ram_syncs.clear();
        self.efb_copy_count = 0;
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.ops.is_empty() && self.texture_uploads.is_empty() && self.evict_textures.is_empty()
    }

    /// Interns `key` into this batch's deduplicated pipeline-key table and returns its index.
    #[inline]
    pub(crate) fn intern_pipeline_key(&mut self, key: PipelineKey) -> u16 {
        if let Some(last) = self.pipeline_keys.last()
            && *last == key
        {
            return (self.pipeline_keys.len() - 1) as u16;
        }
        if let Some(pos) = self.pipeline_keys.iter().rposition(|k| *k == key) {
            return pos as u16;
        }
        let idx = self.pipeline_keys.len() as u16;
        self.pipeline_keys.push(key);
        idx
    }

    /// Pads the tail of `vertices` up to the next 16-vertex boundary with a copy of
    /// the last valid vertex so mobile TBDR GPUs whose IDVS vertex shader executes
    /// in 4-wide/16-wide packets (such as ARM Mali Valhall) never read uninitialized
    /// `xf_hdr_off` or `pos` words from trailing lanes past `max_vertex_index`.
    pub(crate) fn pad_tail_for_idvs(&mut self) {
        let len = self.vertices.len();
        if len == 0 {
            return;
        }
        let target = len.next_multiple_of(16).min(MAX_SLOT_VERTICES);
        if target > len {
            let last = self.vertices.as_slice()[len - 1];
            let pad_n = target - len;
            let spare = self.vertices.spare_slice_mut();
            let n = pad_n.min(spare.len());
            spare[..n].fill(last);
            self.vertices.advance_len(n);
        }
    }

    fn destroy_buffers(self, ctx: &VkContext) {
        ctx.destroy_buffer(self.vertices.into_buffer());
        ctx.destroy_buffer(self.indices.into_buffer());
        ctx.destroy_buffer(self.xf_pool.into_buffer());
        ctx.destroy_buffer(self.ubo_buf.into_buffer());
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
    /// Whether macOS MoltenVK `VK_EXT_metal_objects` `IOSurface` export is supported.
    pub supports_iosurface: bool,
    /// Whether Android `VK_ANDROID_external_memory_android_hardware_buffer` + `SYNC_FD`
    /// zero-copy export is supported.
    pub supports_android_ahb: bool,
    /// Whether both `depthClamp` and `shaderClipDistance` are supported for vertex-stage
    /// oversized/reversed Flipper viewport depth ranges.
    pub supports_depth_clamp_clip: bool,
}

/// Readback result `(width, height, rgba8888)`.
pub(crate) type ReadbackResult = Result<(u32, u32, Vec<u8>), String>;

/// Commands accepted by the dedicated `"gc-gx-vk"` worker thread.
pub(crate) enum GxCmd {
    /// Asynchronous mid-frame draw/clear/texture/EFB-to-Texture batch submission.
    SubmitBatch { batch: GxFrameBatch },
    /// Live configuration update (recreates EFB attachments if `render_scale` changed).
    SetConfig { config: GxRenderConfig, reply: mpsc::SyncSender<Result<(), String>> },
    /// Toggles hybrid asynchronous specialized pipeline compilation (`true` = zero-stutter
    /// ubershader fallback while background thread compiles; `false` = synchronous compile).
    SetAsyncCompile { enable: bool },
    /// Updates the active VI scanout target `(addr, width, height, line_stride)` so
    /// multi-band / partial XFB copies can be stitched on the GPU matching Dolphin's
    /// `TextureCacheBase::StitchXFBCopy`.
    SetViXfbTarget { addr: u32, width: u32, height: u32, stride: u32 },
    /// Asynchronous GPU-only XFB copy (snapshots XFB before `post_clear`, zero CPU stall).
    /// When `stage_readback` is true, also copies the snapshot into the slot's host readback
    /// buffer on the same submission so a subsequent `ReadbackSnapshot` needs zero extra submit.
    CopyXfbGpuOnly {
        batch: GxFrameBatch,
        dest_addr: u32,
        dest_stride: u32,
        src_left: u16,
        src_top: u16,
        src_width: u16,
        src_height: u16,
        y_scale: f32,
        odd_field: bool,
        post_clear: Option<EfbClearCmd>,
        stage_readback: bool,
    },
    /// Executes pending batch, copies/post-processes EFB region, snapshots XFB,
    /// runs `post_clear`, and returns RGBA pixels.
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
    /// On-demand readback of the latest GPU XFB snapshot (for screenshots/savestates
    /// after asynchronous `CopyXfbGpuOnly`).
    ReadbackSnapshot { out_buf: Vec<u8>, reply: mpsc::SyncSender<ReadbackResult> },
    /// Test-only readback of a `SharedRing` slot buffer to assert exact presented pixels.
    #[cfg(all(test, unix))]
    ReadbackSharedSlot { id: u32, width: u32, height: u32, reply: mpsc::SyncSender<ReadbackResult> },
    /// Flushes `batch`, copies an EFB color (`R8G8B8A8_UNORM`) or depth (`D32_SFLOAT`)
    /// rectangle downsampled to 1x (`src_width * src_height * 4` bytes) for CPU EFB peek
    /// or CPU-visible EFB-to-Texture MEM1 encoding, and optionally applies `post_clear`.
    SyncEfbRectToCpu {
        batch: GxFrameBatch,
        src_left: u16,
        src_top: u16,
        src_width: u16,
        src_height: u16,
        is_depth: bool,
        post_clear: Option<EfbClearCmd>,
        reply: mpsc::SyncSender<Result<Vec<u8>, String>>,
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
    /// Reclaims unpresented Unix `Screen::share` ring slots whose `ready_sem` was
    /// signaled by Vulkan without OpenGL ever waiting on `ready_sem` or signaling
    /// `released_sem` (prevents semaphore deadlock on savestate load or reset).
    #[cfg(unix)]
    DiscardShared { ids: Vec<u32>, reply: mpsc::SyncSender<()> },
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
    /// Zero-copy macOS MoltenVK `IOSurface` presentation into 4-slot ring.
    #[cfg(target_os = "macos")]
    PresentIosurface {
        batch: GxFrameBatch,
        src_left: u16,
        src_top: u16,
        src_width: u16,
        src_height: u16,
        odd_field: bool,
        released_ids: Vec<u32>,
        reply: mpsc::SyncSender<Result<Option<IosurfaceFrame>, String>>,
    },
    /// Zero-copy Android `AHardwareBuffer` + `SYNC_FD` presentation into 4-slot ring.
    #[cfg(target_os = "android")]
    PresentAndroidAhb {
        batch: GxFrameBatch,
        src_left: u16,
        src_top: u16,
        src_width: u16,
        src_height: u16,
        odd_field: bool,
        released: Vec<(u32, Option<std::os::fd::OwnedFd>)>,
        reply: mpsc::SyncSender<Result<Option<AhbFrame>, String>>,
    },
    /// Resets EFB attachments and clears GPU texture cache.
    Reset { reply: mpsc::SyncSender<()> },
    /// Saves `VkPipelineCache` to `cache_dir` (if configured), drains all
    /// direct-mapped batch slabs (including any recycled after preceding async
    /// commands), destroys their Vulkan buffers, and terminates the worker thread.
    Shutdown {
        cache_dir: Option<PathBuf>,
        returned_batches: Vec<GxFrameBatch>,
        recycle_rx: Option<mpsc::Receiver<GxFrameBatch>>,
    },
}

/// Handle bundle returned by [`spawn_worker`].
pub(crate) struct SpawnedWorker {
    pub(crate) cmd_tx: mpsc::SyncSender<GxCmd>,
    pub(crate) recycle_rx: mpsc::Receiver<GxFrameBatch>,
    pub(crate) efb_ram_rx: mpsc::Receiver<CompletedEfbRamSync>,
    pub(crate) initial_batch: GxFrameBatch,
    pub(crate) handle: JoinHandle<()>,
    pub(crate) info: WorkerInitInfo,
}

/// Writes an informational startup line to Android `logcat` (and `stderr` for CLI runs).
#[cfg(target_os = "android")]
fn android_log_info(msg: &str) {
    #[link(name = "log")]
    unsafe extern "C" {
        fn __android_log_write(
            prio: std::ffi::c_int,
            tag: *const std::ffi::c_char,
            text: *const std::ffi::c_char,
        ) -> std::ffi::c_int;
    }
    const ANDROID_LOG_INFO: std::ffi::c_int = 4;
    if let Ok(cmsg) = std::ffi::CString::new(msg) {
        // SAFETY: `c"gcemu"` and `cmsg` are valid NUL-terminated C strings.
        unsafe {
            let _ = __android_log_write(ANDROID_LOG_INFO, c"gcemu".as_ptr(), cmsg.as_ptr());
        }
    }
    eprintln!("{msg}");
}

/// Spawns the dedicated `"gc-gx-vk"` OS render thread and initializes Vulkan 1.1+.
pub(crate) fn spawn_worker(
    config: GxRenderConfig,
    cache_dir: Option<PathBuf>,
) -> Result<SpawnedWorker, String> {
    let (init_tx, init_rx) =
        mpsc::sync_channel::<Result<(WorkerInitInfo, GxFrameBatch), String>>(1);
    let (cmd_tx, cmd_rx) = mpsc::sync_channel::<GxCmd>(8);
    let (recycle_tx, recycle_rx) = mpsc::sync_channel::<GxFrameBatch>(8);
    let (efb_ram_tx, efb_ram_rx) =
        mpsc::sync_channel::<CompletedEfbRamSync>(ASYNC_EFB_RAM_CHANNEL_CAP);

    let handle = thread::Builder::new()
        .name("gc-gx-vk".into())
        .spawn(move || {
            let mut worker =
                match GpuWorker::new(config, cache_dir.as_deref(), recycle_tx, efb_ram_tx) {
                    Ok((w, initial_batch)) => {
                        #[cfg(target_os = "android")]
                        android_log_info(&format!(
                            "[gc-gx-vk] android worker gpu={:?} ahb_zero_copy={}",
                            w.ctx.device_info.name, w.ctx.supports_android_ahb,
                        ));
                        let info = WorkerInitInfo {
                            device_info: w.ctx.device_info.clone(),
                            device_uuid: w.ctx.device_uuid,
                            driver_uuid: w.ctx.driver_uuid,
                            supports_sharing: w.ctx.supports_sharing,
                            supports_dmabuf: w.ctx.supports_dmabuf,
                            supports_iosurface: w.ctx.supports_iosurface,
                            supports_android_ahb: w.ctx.supports_android_ahb,
                            supports_depth_clamp_clip: w.ctx.supports_depth_clamp
                                && w.ctx.supports_clip_distance,
                        };
                        let _ = init_tx.send(Ok((info, initial_batch)));
                        w
                    }
                    Err(e) => {
                        let _ = init_tx.send(Err(e));
                        return;
                    }
                };
            let (returned, recycle_rx) = worker.run_loop(cmd_rx);
            worker.destroy(returned, recycle_rx);
        })
        .map_err(|e| format!("failed to spawn gc-gx-vk thread: {e}"))?;

    let (info, initial_batch) =
        init_rx.recv().map_err(|_| "gc-gx-vk worker terminated during init".to_string())??;

    Ok(SpawnedWorker { cmd_tx, recycle_rx, efb_ram_rx, initial_batch, handle, info })
}

struct SlabDescState {
    ds_gfx_pool: vk::DescriptorPool,
    ds_gfx_cache: FxHashMap<[BoundTexSlot; 8], vk::DescriptorSet>,
    ds_gfx_allocs: u32,
    ds_view_epoch: u64,
    last_bound: Option<([BoundTexSlot; 8], vk::DescriptorSet)>,
}

struct PendingSlotEfbRam {
    cmd: AsyncEfbRamSyncCmd,
    byte_offset: usize,
    sw: u32,
    sh: u32,
    scale: u32,
}

struct FrameSlot {
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    post_ubo: Buffer,
    efb_copy_ubo: Buffer,
    tex_staging: Buffer,
    readback_buf: Buffer,
    efb_ram_buf: Buffer,
    efb_ram_cursor: u64,
    pending_efb_ram: Vec<PendingSlotEfbRam>,
    ds_deint: vk::DescriptorSet,
    ds_fxaa: vk::DescriptorSet,
    ds_efb_copy: [vk::DescriptorSet; MAX_SLOT_EFB_COPIES],
    attached_batch: Option<GxFrameBatch>,
    deferred_destroy_images: Vec<Image2D>,
    deferred_destroy_buffers: Vec<Buffer>,
}

struct StagedReadback {
    slot_idx: usize,
    width: u32,
    height: u32,
    force_opaque: bool,
    fence_waited: bool,
}

/// One GPU-resident RGBA8 XFB strip keyed by its MEM1 destination address and stride,
/// used to stitch multi-band XFB renders (such as 3xMSAA half-height EFB games) and
/// ignore off-screen scratch EFB clears at presentation time.
struct XfbStripEntry {
    dest_addr: u32,
    dest_stride: u32,
    native_w: u32,
    native_h: u32,
    scaled_w: u32,
    scaled_h: u32,
    buf: Buffer,
    generation: u64,
}

#[cfg(unix)]
struct StagedDmabuf {
    slot_idx: usize,
    frame: DmabufFrame,
    fence_waited: bool,
}

#[cfg(target_os = "macos")]
struct StagedIosurface {
    slot_idx: usize,
    frame: IosurfaceFrame,
    fence_waited: bool,
}

#[cfg(target_os = "android")]
struct StagedAhb {
    slot_idx: usize,
    frame: AhbFrame,
    fence_waited: bool,
}

enum CopyXfbTarget {
    #[cfg(target_os = "macos")]
    Iosurface {
        id: u32,
        image: vk::Image,
        old_layout: vk::ImageLayout,
        iosurface: *mut std::ffi::c_void,
        iosurface_id: u32,
        bytes_per_row: u32,
    },
    #[cfg(target_os = "android")]
    Ahb {
        id: u32,
        image: vk::Image,
        old_layout: vk::ImageLayout,
        ahb: *mut std::ffi::c_void,
        ready_sem: vk::Semaphore,
        wait_sem: vk::Semaphore,
        release_fd: Option<std::os::fd::OwnedFd>,
    },
    #[cfg(unix)]
    Dmabuf {
        id: u32,
        buf: vk::Buffer,
        fd: Arc<std::os::fd::OwnedFd>,
    },
    Readback,
    Snapshot,
}

struct GpuWorker {
    ctx: VkContext,
    config: GxRenderConfig,
    recycle_tx: mpsc::SyncSender<GxFrameBatch>,
    efb_ram_tx: mpsc::SyncSender<CompletedEfbRamSync>,
    efb_color: Image2D,
    efb_depth: Image2D,
    efb_fb: vk::Framebuffer,
    efb_alpha_opaque: bool,
    fallback_tex: Image2D,
    samplers: [vk::Sampler; SAMPLER_COUNT],
    out_buf_a: Buffer,
    out_buf_b: Buffer,
    prev_field_buf: Buffer,
    xfb_snapshot_buf: Buffer,
    xfb_snapshot_dims: (u32, u32),
    xfb_snapshot_force_opaque: bool,
    has_xfb_snapshot: bool,
    xfb_strips: Vec<XfbStripEntry>,
    xfb_strip_gen: u64,
    multi_xfb_active: bool,
    vi_xfb_target: Option<(u32, u32, u32, u32)>,
    staged_readback: Option<StagedReadback>,
    slots: [FrameSlot; 2],
    slab_descs: [SlabDescState; SLAB_COUNT],
    slot_idx: usize,
    tex_view_epoch: u64,
    pipelines: FxHashMap<PipelineKey, vk::Pipeline>,
    pending_compiles: FxHashSet<PipelineKey>,
    compile_tx: Option<mpsc::SyncSender<PipelineKey>>,
    compiled_rx: mpsc::Receiver<(PipelineKey, vk::Pipeline)>,
    compile_stop: Arc<AtomicBool>,
    compile_handle: Option<JoinHandle<()>>,
    bg_pipeline_cache: vk::PipelineCache,
    async_pipeline_compile: bool,
    gpu_textures: FxHashMap<TextureKey, Image2D>,
    draw_pipes_scratch: Vec<vk::Pipeline>,
    #[cfg(unix)]
    shared_ring: SharedRing,
    #[cfg(unix)]
    dmabuf_ring: DmabufRing,
    #[cfg(unix)]
    dmabuf_active: bool,
    #[cfg(unix)]
    staged_dmabuf: Option<StagedDmabuf>,
    #[cfg(unix)]
    last_dmabuf_snapshot: Option<(vk::Buffer, u32, u32)>,
    #[cfg(target_os = "macos")]
    iosurface_ring: IosurfaceRing,
    #[cfg(target_os = "macos")]
    iosurface_active: bool,
    #[cfg(target_os = "macos")]
    staged_iosurface: Option<StagedIosurface>,
    #[cfg(target_os = "macos")]
    last_iosurface_snapshot: Option<(vk::Image, u32, u32)>,
    #[cfg(target_os = "android")]
    ahb_ring: AhbRing,
    #[cfg(target_os = "android")]
    ahb_active: bool,
    #[cfg(target_os = "android")]
    staged_ahb: Option<StagedAhb>,
    #[cfg(target_os = "android")]
    last_ahb_snapshot: Option<(vk::Image, u32, u32)>,
}

impl GpuWorker {
    fn new(
        config: GxRenderConfig,
        cache_dir: Option<&std::path::Path>,
        recycle_tx: mpsc::SyncSender<GxFrameBatch>,
        efb_ram_tx: mpsc::SyncSender<CompletedEfbRamSync>,
    ) -> Result<(Self, GxFrameBatch), String> {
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
                | vk::ImageUsageFlags::TRANSFER_DST
                | vk::ImageUsageFlags::SAMPLED,
            vk::ImageAspectFlags::COLOR,
        )?;
        let mut efb_depth = ctx.create_image_2d(
            efb_w,
            efb_h,
            vk::Format::D32_SFLOAT,
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST
                | vk::ImageUsageFlags::SAMPLED,
            vk::ImageAspectFlags::DEPTH,
        )?;
        let max_out_bytes = (efb_w as u64) * (efb_h as u64) * 4;
        let out_usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::TRANSFER_SRC;
        let out_buf_a = ctx.create_buffer(max_out_bytes, out_usage, BufferMem::DeviceLocal)?;
        let out_buf_b = ctx.create_buffer(max_out_bytes, out_usage, BufferMem::DeviceLocal)?;
        let prev_field_buf = ctx.create_buffer(max_out_bytes, out_usage, BufferMem::DeviceLocal)?;
        let xfb_snapshot_buf =
            ctx.create_buffer(max_out_bytes, out_usage, BufferMem::DeviceLocal)?;

        init_efb_images(
            &ctx,
            &mut efb_color,
            &mut efb_depth,
            &[prev_field_buf.handle, xfb_snapshot_buf.handle],
        )?;
        let efb_fb = ctx.create_framebuffer(&efb_color, &efb_depth)?;

        let fallback_tex = ctx.upload_rgba_texture(1, 1, &[255, 255, 255, 255])?;
        let samplers = create_sampler_table(&ctx, config.texture_filter, config.anisotropy)?;

        let slot0 =
            create_frame_slot(&ctx, max_out_bytes, &out_buf_a, &out_buf_b, &prev_field_buf)?;
        let slot1 =
            create_frame_slot(&ctx, max_out_bytes, &out_buf_a, &out_buf_b, &prev_field_buf)?;

        let slab_descs = [
            create_slab_desc_state(&ctx)?,
            create_slab_desc_state(&ctx)?,
            create_slab_desc_state(&ctx)?,
            create_slab_desc_state(&ctx)?,
        ];
        let initial_batch = GxFrameBatch::new_slab(&ctx, 0)?;
        for id in 1..SLAB_COUNT {
            let slab = GxFrameBatch::new_slab(&ctx, id)?;
            let _ = recycle_tx.try_send(slab);
        }

        // Pre-warm common Flipper fixed-function ubershader permutations in a single
        // batched `vkCreateGraphicsPipelines` call (using the compact looped ubershader)
        // so first-seen materials render with 0 ms stall and `"gc-gx-vk-pipe"` stays
        // immediately free for real gameplay specialized pipelines.
        let mut pipelines = FxHashMap::default();
        let (mut all_ubers, bg_ubers) = split_common_ubershader_keys();
        all_ubers.extend(bg_ubers);
        for (k, pipe) in ctx.create_uber_pipelines_batch(&all_ubers)? {
            pipelines.insert(k, pipe);
        }

        // Spawn lightweight background pipeline compiler thread with its own
        // `VkPipelineCache` (merged into the main cache on shutdown) so new
        // specialized TEV pipelines never stall the render thread.
        let bg_pipeline_cache = ctx.create_bg_pipeline_cache(cache_dir)?;
        let compile_ctx = ctx.compile_ctx(bg_pipeline_cache);
        let (compile_tx, compile_rx) = mpsc::sync_channel::<PipelineKey>(256);
        let (compiled_tx, compiled_rx) = mpsc::channel::<(PipelineKey, vk::Pipeline)>();
        let compile_stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&compile_stop);
        let compile_handle = thread::Builder::new()
            .name("gc-gx-vk-pipe".into())
            .spawn(move || {
                while let Ok(key) = compile_rx.recv() {
                    if stop_bg.load(Ordering::Relaxed) {
                        break;
                    }
                    if let Ok(pipe) = compile_ctx.create_graphics_pipeline(&key)
                        && compiled_tx.send((key, pipe)).is_err()
                    {
                        // SAFETY: Receiver dropped; destroy orphan pipeline before exit.
                        unsafe { compile_ctx.device.destroy_pipeline(pipe, None) };
                        break;
                    }
                }
            })
            .ok();

        let pending_compiles = FxHashSet::default();

        Ok((
            Self {
                ctx,
                config,
                recycle_tx,
                efb_ram_tx,
                efb_color,
                efb_depth,
                efb_fb,
                efb_alpha_opaque: true,
                fallback_tex,
                samplers,
                out_buf_a,
                out_buf_b,
                prev_field_buf,
                xfb_snapshot_buf,
                xfb_snapshot_dims: (efb_w, 480 * scale),
                xfb_snapshot_force_opaque: false,
                has_xfb_snapshot: false,
                xfb_strips: Vec::new(),
                xfb_strip_gen: 0,
                multi_xfb_active: false,
                vi_xfb_target: None,
                staged_readback: None,
                slots: [slot0, slot1],
                slab_descs,
                slot_idx: 0,
                tex_view_epoch: 1,
                pipelines,
                pending_compiles,
                compile_tx: compile_handle.as_ref().map(|_| compile_tx),
                compiled_rx,
                compile_stop,
                compile_handle,
                bg_pipeline_cache,
                async_pipeline_compile: true,
                gpu_textures: FxHashMap::default(),
                draw_pipes_scratch: Vec::with_capacity(512),
                #[cfg(unix)]
                shared_ring: SharedRing::new(),
                #[cfg(unix)]
                dmabuf_ring: DmabufRing::new(),
                #[cfg(unix)]
                dmabuf_active: false,
                #[cfg(unix)]
                staged_dmabuf: None,
                #[cfg(unix)]
                last_dmabuf_snapshot: None,
                #[cfg(target_os = "macos")]
                iosurface_ring: IosurfaceRing::new(),
                #[cfg(target_os = "macos")]
                iosurface_active: false,
                #[cfg(target_os = "macos")]
                staged_iosurface: None,
                #[cfg(target_os = "macos")]
                last_iosurface_snapshot: None,
                #[cfg(target_os = "android")]
                ahb_ring: AhbRing::new(),
                #[cfg(target_os = "android")]
                ahb_active: false,
                #[cfg(target_os = "android")]
                staged_ahb: None,
                #[cfg(target_os = "android")]
                last_ahb_snapshot: None,
            },
            initial_batch,
        ))
    }

    fn recycle_batch(&self, mut batch: GxFrameBatch) {
        batch.clear();
        let _ = self.recycle_tx.try_send(batch);
    }

    fn recycle_all_attached_batches(&mut self) {
        for slot in &mut self.slots {
            if let Some(mut old) = slot.attached_batch.take() {
                old.clear();
                let _ = self.recycle_tx.try_send(old);
            }
        }
    }

    fn run_loop(
        &mut self,
        rx: mpsc::Receiver<GxCmd>,
    ) -> (Vec<GxFrameBatch>, Option<mpsc::Receiver<GxFrameBatch>>) {
        while let Ok(cmd) = rx.recv() {
            match cmd {
                GxCmd::SubmitBatch { batch } => {
                    if let Some(returned) = self.submit_draws_only(batch) {
                        self.recycle_batch(returned);
                    }
                }
                GxCmd::SetConfig { config, reply } => {
                    let res = self.apply_config(config);
                    let _ = reply.send(res);
                }
                GxCmd::SetAsyncCompile { enable } => {
                    self.async_pipeline_compile = enable;
                }
                GxCmd::SetViXfbTarget { addr, width, height, stride } => {
                    self.vi_xfb_target = (addr != 0 && width > 0 && height > 0 && stride > 0)
                        .then_some((addr, width, height, stride));
                }
                GxCmd::CopyXfbGpuOnly {
                    batch,
                    dest_addr,
                    dest_stride,
                    src_left,
                    src_top,
                    src_width,
                    src_height,
                    y_scale,
                    odd_field,
                    post_clear,
                    stage_readback,
                } => {
                    if let Some(returned) = self.execute_copy_xfb_async(
                        batch,
                        dest_addr,
                        dest_stride,
                        src_left,
                        src_top,
                        src_width,
                        src_height,
                        y_scale,
                        odd_field,
                        post_clear,
                        stage_readback,
                    ) {
                        self.recycle_batch(returned);
                    }
                }
                GxCmd::CopyAndReadback {
                    batch,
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
                    self.recycle_batch(batch);
                    let _ = reply.send(res);
                }
                GxCmd::ReadbackSnapshot { out_buf, reply } => {
                    let res = self.execute_readback_snapshot(out_buf);
                    let _ = reply.send(res);
                }
                #[cfg(all(test, unix))]
                GxCmd::ReadbackSharedSlot { id, width, height, reply } => {
                    let res = self.execute_readback_shared_slot(id, width, height);
                    let _ = reply.send(res);
                }
                GxCmd::SyncEfbRectToCpu {
                    batch,
                    src_left,
                    src_top,
                    src_width,
                    src_height,
                    is_depth,
                    post_clear,
                    reply,
                } => {
                    let res = self.execute_sync_efb_rect(
                        &batch, src_left, src_top, src_width, src_height, is_depth, post_clear,
                    );
                    self.recycle_batch(batch);
                    let _ = reply.send(res);
                }
                #[cfg(unix)]
                GxCmd::PresentShared {
                    batch,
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
                    let (res, unattached) = self.execute_present_shared(
                        batch, src_left, src_top, src_width, src_height, odd_field,
                    );
                    if let Some(b) = unattached {
                        self.recycle_batch(b);
                    }
                    let _ = reply.send(res);
                }
                #[cfg(unix)]
                GxCmd::DiscardShared { ids, reply } => {
                    self.shared_ring.discard_unpresented(&self.ctx, &ids);
                    let _ = reply.send(());
                }
                #[cfg(unix)]
                GxCmd::PresentDmabuf {
                    batch,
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
                    let (res, unattached) = self.execute_present_dmabuf(
                        batch, src_left, src_top, src_width, src_height, odd_field,
                    );
                    if let Some(b) = unattached {
                        self.recycle_batch(b);
                    }
                    let _ = reply.send(res);
                }
                #[cfg(target_os = "macos")]
                GxCmd::PresentIosurface {
                    batch,
                    src_left,
                    src_top,
                    src_width,
                    src_height,
                    odd_field,
                    released_ids,
                    reply,
                } => {
                    for id in released_ids {
                        self.iosurface_ring.mark_released(id);
                    }
                    let (res, unattached) = self.execute_present_iosurface(
                        batch, src_left, src_top, src_width, src_height, odd_field,
                    );
                    if let Some(b) = unattached {
                        self.recycle_batch(b);
                    }
                    let _ = reply.send(res);
                }
                #[cfg(target_os = "android")]
                GxCmd::PresentAndroidAhb {
                    batch,
                    src_left,
                    src_top,
                    src_width,
                    src_height,
                    odd_field,
                    released,
                    reply,
                } => {
                    for (id, rel_fd) in released {
                        self.ahb_ring.mark_released(id, rel_fd);
                    }
                    let (res, unattached) = self.execute_present_android_ahb(
                        batch, src_left, src_top, src_width, src_height, odd_field,
                    );
                    if let Some(b) = unattached {
                        self.recycle_batch(b);
                    }
                    let _ = reply.send(res);
                }
                GxCmd::Reset { reply } => {
                    self.ctx.wait_idle();
                    for slot in &mut self.slots {
                        slot.pending_efb_ram.clear();
                        slot.efb_ram_cursor = 0;
                    }
                    self.recycle_all_attached_batches();
                    self.drain_all_deferred();
                    for (_, img) in self.gpu_textures.drain() {
                        self.ctx.destroy_image_2d(img);
                    }
                    self.tex_view_epoch = self.tex_view_epoch.wrapping_add(1).max(1);
                    self.has_xfb_snapshot = false;
                    self.xfb_snapshot_force_opaque = false;
                    for strip in self.xfb_strips.drain(..) {
                        self.ctx.destroy_buffer(strip.buf);
                    }
                    self.xfb_strip_gen = 0;
                    self.multi_xfb_active = false;
                    self.vi_xfb_target = None;
                    self.staged_readback = None;
                    self.efb_alpha_opaque = true;
                    #[cfg(unix)]
                    {
                        if let Some(st) = self.staged_dmabuf.take() {
                            self.dmabuf_ring.mark_released(st.frame.id);
                        }
                        self.last_dmabuf_snapshot = None;
                        self.dmabuf_active = false;
                    }
                    #[cfg(target_os = "macos")]
                    {
                        if let Some(st) = self.staged_iosurface.take() {
                            self.iosurface_ring.mark_released(st.frame.id);
                        }
                        self.last_iosurface_snapshot = None;
                        self.iosurface_active = false;
                    }
                    #[cfg(target_os = "android")]
                    {
                        if let Some(st) = self.staged_ahb.take() {
                            self.ahb_ring.mark_released(st.frame.id, None);
                        }
                        self.last_ahb_snapshot = None;
                        self.ahb_active = false;
                    }
                    let _ = init_efb_images(
                        &self.ctx,
                        &mut self.efb_color,
                        &mut self.efb_depth,
                        &[self.prev_field_buf.handle, self.xfb_snapshot_buf.handle],
                    );
                    let _ = reply.send(());
                }
                GxCmd::Shutdown { cache_dir, returned_batches, recycle_rx } => {
                    self.stop_pipeline_compiler();
                    self.ctx.wait_idle();
                    if let Some(dir) = cache_dir {
                        let _ = self.ctx.persist_pipeline_cache(&dir);
                    }
                    return (returned_batches, recycle_rx);
                }
            }
        }
        (Vec::new(), None)
    }

    fn drain_all_deferred(&mut self) {
        for slot in &mut self.slots {
            for img in slot.deferred_destroy_images.drain(..) {
                self.ctx.destroy_image_2d(img);
            }
            for buf in slot.deferred_destroy_buffers.drain(..) {
                self.ctx.destroy_buffer(buf);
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
        self.recycle_all_attached_batches();
        self.drain_all_deferred();
        if sampler_changed {
            let new_samplers =
                create_sampler_table(&self.ctx, config.texture_filter, config.anisotropy)?;
            destroy_sampler_table(&self.ctx, self.samplers);
            self.samplers = new_samplers;
            self.tex_view_epoch = self.tex_view_epoch.wrapping_add(1).max(1);
        }
        if old_scale != new_scale {
            // Evict resolution-dependent GPU EFB copies so they recreate at `new_scale`.
            let efb_keys: Vec<TextureKey> =
                self.gpu_textures.keys().copied().filter(|k| k.is_efb_copy).collect();
            for k in efb_keys {
                if let Some(img) = self.gpu_textures.remove(&k) {
                    self.ctx.destroy_image_2d(img);
                }
            }
            self.tex_view_epoch = self.tex_view_epoch.wrapping_add(1).max(1);
            self.has_xfb_snapshot = false;
            self.xfb_snapshot_force_opaque = false;
            for strip in self.xfb_strips.drain(..) {
                self.ctx.destroy_buffer(strip.buf);
            }
            self.xfb_strip_gen = 0;
            self.multi_xfb_active = false;
            self.staged_readback = None;
            self.efb_alpha_opaque = true;
            #[cfg(unix)]
            {
                if let Some(st) = self.staged_dmabuf.take() {
                    self.dmabuf_ring.mark_released(st.frame.id);
                }
                self.last_dmabuf_snapshot = None;
            }
            #[cfg(target_os = "macos")]
            {
                if let Some(st) = self.staged_iosurface.take() {
                    self.iosurface_ring.mark_released(st.frame.id);
                }
                self.last_iosurface_snapshot = None;
            }
            #[cfg(target_os = "android")]
            {
                if let Some(st) = self.staged_ahb.take() {
                    self.ahb_ring.mark_released(st.frame.id, None);
                }
                self.last_ahb_snapshot = None;
            }

            let efb_w = u32::from(EFB_WIDTH) * new_scale;
            let efb_h = u32::from(EFB_HEIGHT) * new_scale;
            let mut new_color = self.ctx.create_image_2d(
                efb_w,
                efb_h,
                vk::Format::R8G8B8A8_UNORM,
                vk::ImageUsageFlags::COLOR_ATTACHMENT
                    | vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::TRANSFER_DST
                    | vk::ImageUsageFlags::SAMPLED,
                vk::ImageAspectFlags::COLOR,
            )?;
            let mut new_depth = self.ctx.create_image_2d(
                efb_w,
                efb_h,
                vk::Format::D32_SFLOAT,
                vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                    | vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::TRANSFER_DST
                    | vk::ImageUsageFlags::SAMPLED,
                vk::ImageAspectFlags::DEPTH,
            )?;
            let max_out_bytes = (efb_w as u64) * (efb_h as u64) * 4;
            let out_usage = vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::TRANSFER_DST
                | vk::BufferUsageFlags::TRANSFER_SRC;
            let new_a = self.ctx.create_buffer(max_out_bytes, out_usage, BufferMem::DeviceLocal)?;
            let new_b = self.ctx.create_buffer(max_out_bytes, out_usage, BufferMem::DeviceLocal)?;
            let new_p = self.ctx.create_buffer(max_out_bytes, out_usage, BufferMem::DeviceLocal)?;
            let new_s = self.ctx.create_buffer(max_out_bytes, out_usage, BufferMem::DeviceLocal)?;

            init_efb_images(
                &self.ctx,
                &mut new_color,
                &mut new_depth,
                &[new_p.handle, new_s.handle],
            )?;
            let new_fb = self.ctx.create_framebuffer(&new_color, &new_depth)?;

            // SAFETY: Device is idle; old framebuffer and images are unused.
            unsafe { self.ctx.device.destroy_framebuffer(self.efb_fb, None) };
            let old_c = std::mem::replace(&mut self.efb_color, new_color);
            let old_d = std::mem::replace(&mut self.efb_depth, new_depth);
            self.ctx.destroy_image_2d(old_c);
            self.ctx.destroy_image_2d(old_d);
            self.efb_fb = new_fb;

            let old_a = std::mem::replace(&mut self.out_buf_a, new_a);
            let old_b = std::mem::replace(&mut self.out_buf_b, new_b);
            let old_p = std::mem::replace(&mut self.prev_field_buf, new_p);
            let old_s = std::mem::replace(&mut self.xfb_snapshot_buf, new_s);
            self.ctx.destroy_buffer(old_a);
            self.ctx.destroy_buffer(old_b);
            self.ctx.destroy_buffer(old_p);
            self.ctx.destroy_buffer(old_s);

            for slot in &mut self.slots {
                slot.pending_efb_ram.clear();
                slot.efb_ram_cursor = 0;
                let new_rb = self.ctx.create_buffer(
                    max_out_bytes,
                    vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC,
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

    fn drain_compiled_pipelines(&mut self) {
        while let Ok((key, pipe)) = self.compiled_rx.try_recv() {
            self.pending_compiles.remove(&key);
            if let std::collections::hash_map::Entry::Vacant(e) = self.pipelines.entry(key) {
                e.insert(pipe);
            } else {
                // SAFETY: `pipe` was just received from the background thread and never bound.
                unsafe { self.ctx.device.destroy_pipeline(pipe, None) };
            }
        }
    }

    fn stop_pipeline_compiler(&mut self) {
        self.compile_stop.store(true, Ordering::Relaxed);
        self.compile_tx.take();
        if let Some(handle) = self.compile_handle.take() {
            let _ = handle.join();
        }
        self.drain_compiled_pipelines();
        let bg = std::mem::replace(&mut self.bg_pipeline_cache, vk::PipelineCache::null());
        self.ctx.merge_and_destroy_bg_cache(bg);
    }

    fn get_or_create_pipeline(&mut self, key: PipelineKey) -> Result<vk::Pipeline, String> {
        if let Some(&pipe) = self.pipelines.get(&key) {
            return Ok(pipe);
        }
        if self.async_pipeline_compile && !key.is_uber {
            if let Some(tx) = &self.compile_tx
                && self.pending_compiles.insert(key)
                && tx.try_send(key).is_err()
            {
                self.pending_compiles.remove(&key);
            }
            let uber_key = key.to_uber_key();
            if let Some(&uber_pipe) = self.pipelines.get(&uber_key) {
                return Ok(uber_pipe);
            }
            let uber_pipe = self.ctx.create_graphics_pipeline(&uber_key)?;
            self.pipelines.insert(uber_key, uber_pipe);
            return Ok(uber_pipe);
        }
        let pipe = self.ctx.create_graphics_pipeline(&key)?;
        self.pipelines.insert(key, pipe);
        Ok(pipe)
    }

    #[inline]
    fn update_efb_alpha_on_clear(&mut self, cl: &EfbClearCmd) {
        if cl.clear_color {
            if cl.color_rgba[3] < 0.996 {
                self.efb_alpha_opaque = false;
            } else if cl.left == 0
                && cl.top == 0
                && cl.width >= EFB_WIDTH
                && cl.height >= EFB_HEIGHT
            {
                self.efb_alpha_opaque = true;
            }
        }
    }

    #[cfg(unix)]
    fn discard_staged_dmabuf(&mut self) {
        if let Some(st) = self.staged_dmabuf.take() {
            if !st.fence_waited {
                let fence = self.slots[st.slot_idx].fence;
                // SAFETY: Ensure prior GPU write completed before releasing the DMA-BUF slot.
                unsafe {
                    let _ = self.ctx.device.wait_for_fences(&[fence], true, u64::MAX);
                }
            }
            self.dmabuf_ring.mark_released(st.frame.id);
        }
    }

    #[cfg(target_os = "macos")]
    fn discard_staged_iosurface(&mut self) {
        if let Some(st) = self.staged_iosurface.take() {
            if !st.fence_waited {
                let fence = self.slots[st.slot_idx].fence;
                // SAFETY: Ensure prior GPU write completed before releasing the IOSurface slot.
                unsafe {
                    let _ = self.ctx.device.wait_for_fences(&[fence], true, u64::MAX);
                }
            }
            self.iosurface_ring.mark_released(st.frame.id);
        }
    }

    #[cfg(target_os = "android")]
    fn discard_staged_ahb(&mut self) {
        if let Some(st) = self.staged_ahb.take() {
            if !st.fence_waited {
                let fence = self.slots[st.slot_idx].fence;
                // SAFETY: Ensure prior GPU write completed before releasing the AHB slot.
                unsafe {
                    let _ = self.ctx.device.wait_for_fences(&[fence], true, u64::MAX);
                }
            }
            let id = st.frame.id;
            drop(st.frame);
            self.ahb_ring.mark_released(id, None);
        }
    }

    fn release_copy_xfb_target(&mut self, target: CopyXfbTarget) {
        match target {
            #[cfg(target_os = "macos")]
            CopyXfbTarget::Iosurface { id, .. } => self.iosurface_ring.mark_released(id),
            #[cfg(target_os = "android")]
            CopyXfbTarget::Ahb { id, release_fd, .. } => {
                self.ahb_ring.mark_released(id, release_fd);
            }
            #[cfg(unix)]
            CopyXfbTarget::Dmabuf { id, .. } => self.dmabuf_ring.mark_released(id),
            CopyXfbTarget::Readback | CopyXfbTarget::Snapshot => {}
        }
    }

    fn harvest_slot_efb_ram(&mut self, slot_idx: usize) {
        let slot = &mut self.slots[slot_idx];
        slot.efb_ram_cursor = 0;
        if slot.pending_efb_ram.is_empty() {
            return;
        }
        let pending = std::mem::take(&mut slot.pending_efb_ram);
        let Some(mapped) = slot.efb_ram_buf.as_slice() else {
            return;
        };
        for item in pending {
            let req_w = u32::from(item.cmd.src_width).clamp(1, u32::from(EFB_WIDTH));
            let req_h = u32::from(item.cmd.src_height).clamp(1, u32::from(EFB_HEIGHT));
            let out_bytes = (req_w as usize) * (req_h as usize) * 4;
            let src_bytes = (item.sw as usize) * (item.sh as usize) * 4;
            let end = item.byte_offset.saturating_add(src_bytes);
            if end > mapped.len() {
                continue;
            }
            let src = &mapped[item.byte_offset..end];
            let mut out = vec![0u8; out_bytes];
            if item.scale == 1 && item.sw == req_w && item.sh == req_h {
                let n = out.len().min(src.len());
                out[..n].copy_from_slice(&src[..n]);
            } else {
                let half = item.scale / 2;
                for y in 0..req_h {
                    let src_y = (y * item.scale + half).min(item.sh - 1);
                    for x in 0..req_w {
                        let src_x = (x * item.scale + half).min(item.sw - 1);
                        let src_off = ((src_y * item.sw + src_x) as usize) * 4;
                        let dst_off = ((y * req_w + x) as usize) * 4;
                        if src_off + 4 <= src.len() {
                            out[dst_off..dst_off + 4].copy_from_slice(&src[src_off..src_off + 4]);
                        }
                    }
                }
            }
            let _ = self.efb_ram_tx.try_send(CompletedEfbRamSync { cmd: item.cmd, bytes: out });
        }
    }

    fn ensure_efb_color_layout(&mut self, cmd: vk::CommandBuffer, target: vk::ImageLayout) {
        if self.efb_color.layout == target {
            return;
        }
        let (src_access, src_stage) = match self.efb_color.layout {
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL => (
                vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
            ),
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL => {
                (vk::AccessFlags::TRANSFER_READ, vk::PipelineStageFlags::TRANSFER)
            }
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL => {
                (vk::AccessFlags::SHADER_READ, vk::PipelineStageFlags::COMPUTE_SHADER)
            }
            _ => (vk::AccessFlags::MEMORY_WRITE, vk::PipelineStageFlags::ALL_COMMANDS),
        };
        let (dst_access, dst_stage) = match target {
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL => {
                (vk::AccessFlags::TRANSFER_READ, vk::PipelineStageFlags::TRANSFER)
            }
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL => {
                (vk::AccessFlags::SHADER_READ, vk::PipelineStageFlags::COMPUTE_SHADER)
            }
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL => (
                vk::AccessFlags::COLOR_ATTACHMENT_WRITE | vk::AccessFlags::COLOR_ATTACHMENT_READ,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
            ),
            _ => return,
        };
        self.ctx.transition_image(
            cmd,
            &mut self.efb_color,
            target,
            src_access,
            dst_access,
            src_stage,
            dst_stage,
        );
    }

    fn ensure_efb_depth_layout(&mut self, cmd: vk::CommandBuffer, target: vk::ImageLayout) {
        if self.efb_depth.layout == target {
            return;
        }
        let (src_access, src_stage) = match self.efb_depth.layout {
            vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL => (
                vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
            ),
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL => {
                (vk::AccessFlags::TRANSFER_READ, vk::PipelineStageFlags::TRANSFER)
            }
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL => {
                (vk::AccessFlags::SHADER_READ, vk::PipelineStageFlags::COMPUTE_SHADER)
            }
            _ => (vk::AccessFlags::MEMORY_WRITE, vk::PipelineStageFlags::ALL_COMMANDS),
        };
        let (dst_access, dst_stage) = match target {
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL => {
                (vk::AccessFlags::TRANSFER_READ, vk::PipelineStageFlags::TRANSFER)
            }
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL => {
                (vk::AccessFlags::SHADER_READ, vk::PipelineStageFlags::COMPUTE_SHADER)
            }
            vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL => (
                vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ,
                vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS,
            ),
            _ => return,
        };
        self.ctx.transition_image(
            cmd,
            &mut self.efb_depth,
            target,
            src_access,
            dst_access,
            src_stage,
            dst_stage,
        );
    }

    fn next_slot_ready(&mut self) -> Result<usize, String> {
        let idx = self.slot_idx;
        self.slot_idx = (self.slot_idx + 1) % self.slots.len();
        let fence = self.slots[idx].fence;
        // SAFETY: Waiting on and resetting this slot's fence before reuse.
        unsafe {
            self.ctx
                .device
                .wait_for_fences(&[fence], true, u64::MAX)
                .map_err(|e| format!("wait_for_fences failed: {e}"))?;
            self.ctx
                .device
                .reset_fences(&[fence])
                .map_err(|e| format!("reset_fences failed: {e}"))?;
        }
        self.harvest_slot_efb_ram(idx);
        // Any staged readback or zero-copy slot recorded onto `idx` has now finished on the GPU.
        if let Some(ref mut st) = self.staged_readback
            && st.slot_idx == idx
        {
            st.fence_waited = true;
        }
        #[cfg(unix)]
        if let Some(ref mut st) = self.staged_dmabuf
            && st.slot_idx == idx
        {
            st.fence_waited = true;
        }
        #[cfg(target_os = "macos")]
        if let Some(ref mut st) = self.staged_iosurface
            && st.slot_idx == idx
        {
            st.fence_waited = true;
        }
        #[cfg(target_os = "android")]
        if let Some(ref mut st) = self.staged_ahb
            && st.slot_idx == idx
        {
            st.fence_waited = true;
        }
        // Recycle the direct-mapped batch slab whose GPU submission just completed.
        if let Some(mut old_batch) = self.slots[idx].attached_batch.take() {
            old_batch.clear();
            let _ = self.recycle_tx.try_send(old_batch);
        }

        // Safe deferred destruction: fence wait guarantees prior slot submissions completed.
        let old_imgs = std::mem::take(&mut self.slots[idx].deferred_destroy_images);
        for img in old_imgs {
            self.ctx.destroy_image_2d(img);
        }
        let old_bufs = std::mem::take(&mut self.slots[idx].deferred_destroy_buffers);
        for buf in old_bufs {
            self.ctx.destroy_buffer(buf);
        }
        Ok(idx)
    }

    /// Uploads all new/modified CPU-decoded textures in `batch` using `slots[slot_idx].tex_staging`
    /// directly onto `slots[slot_idx].cmd` (zero `vkDeviceWaitIdle`, zero per-texture fences).
    fn record_texture_uploads(
        &mut self,
        slot_idx: usize,
        batch: &GxFrameBatch,
    ) -> Result<(), String> {
        let mut evicted_any = false;
        for &ev_key in &batch.evict_textures {
            if let Some(old) = self.gpu_textures.remove(&ev_key) {
                self.slots[slot_idx].deferred_destroy_images.push(old);
                evicted_any = true;
            }
        }
        if evicted_any {
            self.tex_view_epoch = self.tex_view_epoch.wrapping_add(1).max(1);
            let sd = &mut self.slab_descs[batch.slab_id];
            // SAFETY: `batch` is idle and no draw in this batch has bound from `ds_gfx_pool` yet.
            unsafe {
                self.ctx
                    .device
                    .reset_descriptor_pool(sd.ds_gfx_pool, vk::DescriptorPoolResetFlags::empty())
                    .map_err(|e| format!("reset_descriptor_pool(evict) failed: {e}"))?;
            }
            sd.ds_gfx_cache.clear();
            sd.ds_gfx_allocs = 0;
            sd.last_bound = None;
            sd.ds_view_epoch = self.tex_view_epoch;
        }
        if batch.texture_uploads.is_empty() {
            return Ok(());
        }

        let mut total_bytes = 0u64;
        for up in &batch.texture_uploads {
            let aligned = (up.rgba.len() as u64 + 3) & !3;
            total_bytes = total_bytes.saturating_add(aligned.max(4));
        }
        if total_bytes > self.slots[slot_idx].tex_staging.size {
            let new_cap = total_bytes.next_power_of_two().max(INITIAL_TEX_STAGING_BYTES);
            let new_buf = self.ctx.create_buffer(
                new_cap,
                vk::BufferUsageFlags::TRANSFER_SRC,
                BufferMem::HostUpload,
            )?;
            let old_buf = std::mem::replace(&mut self.slots[slot_idx].tex_staging, new_buf);
            self.slots[slot_idx].deferred_destroy_buffers.push(old_buf);
        }

        let cmd = self.slots[slot_idx].cmd;
        let staging_handle = self.slots[slot_idx].tex_staging.handle;
        let mut cursor = 0usize;

        let mut created_new_view = false;
        for up in &batch.texture_uploads {
            let byte_len = up.rgba.len();
            if byte_len == 0 {
                continue;
            }
            self.slots[slot_idx].tex_staging.write_bytes(cursor, &up.rgba);

            let up_w = u32::from(up.key.width);
            let up_h = u32::from(up.key.height);
            let can_reuse = self
                .gpu_textures
                .get(&up.key)
                .is_some_and(|existing| existing.width == up_w && existing.height == up_h);

            if !can_reuse {
                let img = self.ctx.create_image_2d(
                    up_w,
                    up_h,
                    vk::Format::R8G8B8A8_UNORM,
                    vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED,
                    vk::ImageAspectFlags::COLOR,
                )?;
                if let Some(old) = self.gpu_textures.insert(up.key, img) {
                    self.slots[slot_idx].deferred_destroy_images.push(old);
                }
                created_new_view = true;
            }

            let img = self.gpu_textures.get_mut(&up.key).expect("texture image just ensured");
            let (src_access, src_stage) = if img.layout == vk::ImageLayout::UNDEFINED {
                (vk::AccessFlags::empty(), vk::PipelineStageFlags::TOP_OF_PIPE)
            } else {
                (
                    vk::AccessFlags::SHADER_READ | vk::AccessFlags::TRANSFER_WRITE,
                    vk::PipelineStageFlags::FRAGMENT_SHADER | vk::PipelineStageFlags::TRANSFER,
                )
            };
            self.ctx.transition_image(
                cmd,
                img,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                src_access,
                vk::AccessFlags::TRANSFER_WRITE,
                src_stage,
                vk::PipelineStageFlags::TRANSFER,
            );
            let region = vk::BufferImageCopy::default()
                .buffer_offset(cursor as u64)
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D { width: img.width, height: img.height, depth: 1 });
            // SAFETY: `staging_handle` has valid bytes at `cursor` and `img` is in `TRANSFER_DST_OPTIMAL`.
            unsafe {
                self.ctx.device.cmd_copy_buffer_to_image(
                    cmd,
                    staging_handle,
                    img.handle,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[region],
                );
            }
            self.ctx.transition_image(
                cmd,
                img,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::SHADER_READ,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
            );

            cursor += (byte_len + 3) & !3;
        }
        if created_new_view {
            self.tex_view_epoch = self.tex_view_epoch.wrapping_add(1).max(1);
            // `record_texture_uploads` runs before any draw binds descriptor sets in `batch.slab_id`,
            // so resetting its `ds_gfx_pool` here ensures newly created/replaced views are bound cleanly.
            let sd = &mut self.slab_descs[batch.slab_id];
            // SAFETY: `batch` is not in flight and no draw has bound from this slab's pool yet.
            unsafe {
                self.ctx
                    .device
                    .reset_descriptor_pool(sd.ds_gfx_pool, vk::DescriptorPoolResetFlags::empty())
                    .map_err(|e| format!("reset_descriptor_pool(upload) failed: {e}"))?;
            }
            sd.ds_gfx_cache.clear();
            sd.ds_gfx_allocs = 0;
            sd.last_bound = None;
            sd.ds_view_epoch = self.tex_view_epoch;
        }
        Ok(())
    }

    fn ensure_efb_tex_image(
        &mut self,
        slot_idx: usize,
        slab_id: usize,
        key: TextureKey,
        dst_w: u32,
        dst_h: u32,
    ) -> Result<(), String> {
        let needs_create = match self.gpu_textures.get(&key) {
            Some(img) => img.width != dst_w || img.height != dst_h,
            None => true,
        };
        if needs_create {
            let img = self.ctx.create_image_2d(
                dst_w,
                dst_h,
                vk::Format::R8G8B8A8_UNORM,
                vk::ImageUsageFlags::TRANSFER_DST
                    | vk::ImageUsageFlags::SAMPLED
                    | vk::ImageUsageFlags::STORAGE,
                vk::ImageAspectFlags::COLOR,
            )?;
            if let Some(old) = self.gpu_textures.insert(key, img) {
                self.slots[slot_idx].deferred_destroy_images.push(old);
            }
            self.tex_view_epoch = self.tex_view_epoch.wrapping_add(1).max(1);
            // Evict cached descriptor entries referencing `key` in this slab so subsequent draws
            // in the same command buffer allocate a fresh descriptor set pointing to the new view.
            let sd = &mut self.slab_descs[slab_id];
            sd.ds_gfx_cache
                .retain(|slots, _| !slots.iter().any(|s| s.is_some_and(|(k, _)| k == key)));
            sd.last_bound = None;
        }
        Ok(())
    }

    fn record_efb_copy_to_tex(
        &mut self,
        slot_idx: usize,
        slab_id: usize,
        efb_copy_slot: usize,
        efb_cmd: &GpuEfbCopyTexCmd,
    ) -> Result<(), String> {
        let scale = self.config.render_scale.clamp(1, 8);
        let x = (u32::from(efb_cmd.src_left) * scale).min(self.efb_color.width.saturating_sub(1));
        let y = (u32::from(efb_cmd.src_top) * scale).min(self.efb_color.height.saturating_sub(1));
        let src_w = (u32::from(efb_cmd.src_width) * scale).clamp(1, self.efb_color.width - x);
        let src_h = (u32::from(efb_cmd.src_height) * scale).clamp(1, self.efb_color.height - y);
        let dst_w = if efb_cmd.half_scale { src_w.div_ceil(2) } else { src_w };
        let dst_h = if efb_cmd.half_scale { src_h.div_ceil(2) } else { src_h };
        let tex_w = (u32::from(efb_cmd.key.width).max(1) * scale).max(dst_w);
        let tex_h = (u32::from(efb_cmd.key.height).max(1) * scale).max(dst_h);
        let dst_y_px = u32::from(efb_cmd.dst_y) * scale;
        let copy_w = dst_w.min(tex_w);
        let copy_h = dst_h.min(tex_h.saturating_sub(dst_y_px));
        if copy_w == 0 || copy_h == 0 {
            return Ok(());
        }

        self.ensure_efb_tex_image(slot_idx, slab_id, efb_cmd.key, tex_w, tex_h)?;
        let cmd = self.slots[slot_idx].cmd;

        // Direct GPU-to-GPU image fast path: bypass linear `out_buf_a -> cp_efb_copy -> out_buf_b`
        // (preserving hardware tile compression and avoiding 3 linear buffer passes + compute dispatch)
        // whenever the requested Flipper copy format is identity RGBA/RGB (`Rgb5A3`/`Rgba8` when
        // alpha is preserved or EFB alpha is already opaque, or `Rgb565` when EFB alpha is opaque).
        let direct_rgba_ok = !efb_cmd.is_depth
            && !efb_cmd.intensity_yuv
            && (!efb_cmd.half_scale || (src_w.is_multiple_of(2) && src_h.is_multiple_of(2)))
            && ((matches!(efb_cmd.copy_format, 5 | 6)
                && (efb_cmd.efb_has_alpha || self.efb_alpha_opaque))
                || (efb_cmd.copy_format == 4 && self.efb_alpha_opaque));
        if direct_rgba_ok {
            self.ensure_efb_color_layout(cmd, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
            let target = self.gpu_textures.get_mut(&efb_cmd.key).expect("EFB tex image ensured");
            let (src_access, src_stage) = if target.layout == vk::ImageLayout::UNDEFINED {
                (vk::AccessFlags::empty(), vk::PipelineStageFlags::TOP_OF_PIPE)
            } else {
                (vk::AccessFlags::SHADER_READ, vk::PipelineStageFlags::FRAGMENT_SHADER)
            };
            self.ctx.transition_image(
                cmd,
                target,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                src_access,
                vk::AccessFlags::TRANSFER_WRITE,
                src_stage,
                vk::PipelineStageFlags::TRANSFER,
            );
            if efb_cmd.half_scale {
                let blit_src_w = (copy_w * 2).min(src_w);
                let blit_src_h = (copy_h * 2).min(src_h);
                let blit = vk::ImageBlit {
                    src_subresource: vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    },
                    src_offsets: [
                        vk::Offset3D { x: x as i32, y: y as i32, z: 0 },
                        vk::Offset3D {
                            x: (x + blit_src_w) as i32,
                            y: (y + blit_src_h) as i32,
                            z: 1,
                        },
                    ],
                    dst_subresource: vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    },
                    dst_offsets: [
                        vk::Offset3D { x: 0, y: dst_y_px as i32, z: 0 },
                        vk::Offset3D { x: copy_w as i32, y: (dst_y_px + copy_h) as i32, z: 1 },
                    ],
                };
                // SAFETY: Both images are `R8G8B8A8_UNORM` (guaranteed linear blit support in
                // Vulkan 1.1) in valid transfer layouts with clamped extents.
                unsafe {
                    self.ctx.device.cmd_blit_image(
                        cmd,
                        self.efb_color.handle,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        target.handle,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &[blit],
                        vk::Filter::LINEAR,
                    );
                }
            } else {
                let copy = vk::ImageCopy {
                    src_subresource: vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    },
                    src_offset: vk::Offset3D { x: x as i32, y: y as i32, z: 0 },
                    dst_subresource: vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    },
                    dst_offset: vk::Offset3D { x: 0, y: dst_y_px as i32, z: 0 },
                    extent: vk::Extent3D { width: copy_w, height: copy_h, depth: 1 },
                };
                // SAFETY: Both images are `R8G8B8A8_UNORM` in valid transfer layouts with matching extents.
                unsafe {
                    self.ctx.device.cmd_copy_image(
                        cmd,
                        self.efb_color.handle,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        target.handle,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &[copy],
                    );
                }
            }
            self.ctx.transition_image(
                cmd,
                target,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::SHADER_READ,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
            );
            return Ok(());
        }

        // Direct GPU image-to-image conversion (`cp_efb_copy`, Dolphin `TextureConversionShader`
        // style): reads hardware-tiled `efb_color`/`efb_depth` directly via `OpImageFetch` and
        // writes directly into `target` via `OpImageWrite` (zero linear staging buffers).
        if efb_cmd.is_depth {
            self.ensure_efb_depth_layout(cmd, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        } else {
            self.ensure_efb_color_layout(cmd, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        }

        let target = self.gpu_textures.get_mut(&efb_cmd.key).expect("EFB tex image just ensured");
        let (src_access, src_stage) = if target.layout == vk::ImageLayout::UNDEFINED {
            (vk::AccessFlags::empty(), vk::PipelineStageFlags::TOP_OF_PIPE)
        } else {
            (vk::AccessFlags::SHADER_READ, vk::PipelineStageFlags::FRAGMENT_SHADER)
        };
        self.ctx.transition_image(
            cmd,
            target,
            vk::ImageLayout::GENERAL,
            src_access,
            vk::AccessFlags::SHADER_WRITE,
            src_stage,
            vk::PipelineStageFlags::COMPUTE_SHADER,
        );
        let target_view = target.view;

        let copy_slot = efb_copy_slot.min(MAX_SLOT_EFB_COPIES - 1);
        let params = EfbCopyParams {
            src_rect: [x, y, src_w, src_h],
            dst_rect: [copy_w, copy_h, dst_y_px, 0],
            flags: [
                u32::from(efb_cmd.copy_format),
                u32::from(efb_cmd.half_scale),
                u32::from(efb_cmd.intensity_yuv),
                u32::from(efb_cmd.is_depth) | (u32::from(efb_cmd.efb_has_alpha) << 1),
            ],
        };
        let ubo_off = copy_slot * (EFB_COPY_UBO_STRIDE as usize);
        self.slots[slot_idx].efb_copy_ubo.write_slice(ubo_off, std::slice::from_ref(&params));

        let ds_efb = self.slots[slot_idx].ds_efb_copy[copy_slot];
        let color_view =
            if efb_cmd.is_depth { self.fallback_tex.view } else { self.efb_color.view };
        let depth_view =
            if efb_cmd.is_depth { self.efb_depth.view } else { self.fallback_tex.view };
        let img_c_info = vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: color_view,
            image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        };
        let img_d_info = vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: depth_view,
            image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        };
        let img_dst_info = vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: target_view,
            image_layout: vk::ImageLayout::GENERAL,
        };
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(ds_efb)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(std::slice::from_ref(&img_c_info)),
            vk::WriteDescriptorSet::default()
                .dst_set(ds_efb)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(std::slice::from_ref(&img_d_info)),
            vk::WriteDescriptorSet::default()
                .dst_set(ds_efb)
                .dst_binding(3)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(std::slice::from_ref(&img_dst_info)),
        ];
        let dyn_off = ubo_off as u32;
        // SAFETY: `ds_efb` belongs exclusively to this idle command slot + `copy_slot` index,
        // and all three image views are in their declared layouts.
        unsafe {
            self.ctx.device.update_descriptor_sets(&writes, &[]);
            self.ctx.device.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.ctx.cp_efb_copy.pipeline,
            );
            self.ctx.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.ctx.cp_efb_copy.layout,
                0,
                &[ds_efb],
                &[dyn_off],
            );
            self.ctx.device.cmd_dispatch(cmd, copy_w.div_ceil(8), copy_h.div_ceil(8), 1);
        }

        let target = self.gpu_textures.get_mut(&efb_cmd.key).expect("EFB tex image just ensured");
        self.ctx.transition_image(
            cmd,
            target,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::AccessFlags::SHADER_WRITE,
            vk::AccessFlags::SHADER_READ,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::FRAGMENT_SHADER,
        );
        Ok(())
    }

    fn get_or_alloc_gfx_desc_set(
        &mut self,
        batch: &GxFrameBatch,
        bound_textures: &[BoundTexSlot; 8],
    ) -> Result<vk::DescriptorSet, String> {
        let slab_id = batch.slab_id;
        let sd = &self.slab_descs[slab_id];
        if let Some((ref prev_tex, ds)) = sd.last_bound
            && prev_tex == bound_textures
        {
            return Ok(ds);
        }
        if let Some(&cached) = sd.ds_gfx_cache.get(bound_textures) {
            self.slab_descs[slab_id].last_bound = Some((*bound_textures, cached));
            return Ok(cached);
        }
        let ds_pool = self.slab_descs[slab_id].ds_gfx_pool;
        let ds = self.ctx.alloc_desc_set_from(ds_pool, self.ctx.ds_layout_gfx)?;
        self.slab_descs[slab_id].ds_gfx_allocs += 1;
        let vtx_info = vk::DescriptorBufferInfo {
            buffer: batch.vertices.handle(),
            offset: 0,
            range: batch.vertices.byte_size(),
        };
        let ubo_info = vk::DescriptorBufferInfo {
            buffer: batch.ubo_buf.handle(),
            offset: 0,
            range: std::mem::size_of::<TevUniforms>() as u64,
        };
        let xf_info = vk::DescriptorBufferInfo {
            buffer: batch.xf_pool.handle(),
            offset: 0,
            range: batch.xf_pool.byte_size(),
        };
        let default_sampler = self.samplers[pack_sampler_idx(1, 1, true, true) as usize];
        let mut img_infos = [vk::DescriptorImageInfo {
            sampler: default_sampler,
            image_view: self.fallback_tex.view,
            image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        }; 8];
        for (i, tex_slot) in bound_textures.iter().enumerate() {
            if let Some((k, s_idx)) = tex_slot {
                img_infos[i].sampler = self.samplers[(*s_idx as usize).min(SAMPLER_COUNT - 1)];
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
            vk::WriteDescriptorSet::default()
                .dst_set(ds)
                .dst_binding(3)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&xf_info)),
        ];
        // SAFETY: `ds` is freshly allocated for this idle slab and all handles are valid.
        unsafe { self.ctx.device.update_descriptor_sets(&writes, &[]) };
        let sd = &mut self.slab_descs[slab_id];
        sd.ds_gfx_cache.insert(*bound_textures, ds);
        sd.last_bound = Some((*bound_textures, ds));
        Ok(ds)
    }

    fn record_batch_ops(&mut self, slot_idx: usize, batch: &GxFrameBatch) -> Result<(), String> {
        let slab_id = batch.slab_id;
        // Keep per-slab descriptor sets cached across frames when no texture ImageViews
        // or samplers changed (zero per-frame vkResetDescriptorPool/vkAllocateDescriptorSets).
        if self.slab_descs[slab_id].ds_view_epoch != self.tex_view_epoch
            || self.slab_descs[slab_id].ds_gfx_allocs >= MAX_SLOT_DRAWS as u32
        {
            let sd = &mut self.slab_descs[slab_id];
            // SAFETY: `batch` is idle (not attached to any in-flight `FrameSlot`).
            unsafe {
                self.ctx
                    .device
                    .reset_descriptor_pool(sd.ds_gfx_pool, vk::DescriptorPoolResetFlags::empty())
                    .map_err(|e| format!("reset_descriptor_pool failed: {e}"))?;
            }
            sd.ds_gfx_cache.clear();
            sd.ds_gfx_allocs = 0;
            sd.last_bound = None;
            sd.ds_view_epoch = self.tex_view_epoch;
        }

        self.record_texture_uploads(slot_idx, batch)?;
        if batch.ops.is_empty() {
            return Ok(());
        }
        let scale = self.config.render_scale.clamp(1, 8) as f32;

        // Zero-copy direct-mapped buffers: `vertices`, `indices`, `xf_pool`, and `ubo_buf`
        // were already written directly into coherent host-mapped Vulkan memory on the CPU thread!
        let idx_buf_handle = batch.indices.handle();

        self.drain_compiled_pipelines();
        let draw_limit = batch.draws.len().min(MAX_SLOT_DRAWS);
        let mut draw_pipes = std::mem::take(&mut self.draw_pipes_scratch);
        draw_pipes.clear();
        draw_pipes.reserve(batch.pipeline_keys.len());
        for &pk in &batch.pipeline_keys {
            let p = match self.get_or_create_pipeline(pk) {
                Ok(p) => p,
                Err(e) => {
                    self.draw_pipes_scratch = draw_pipes;
                    return Err(e);
                }
            };
            draw_pipes.push(p);
        }

        let cmd = self.slots[slot_idx].cmd;
        let mut in_render_pass = false;
        let mut bound_pipe = vk::Pipeline::null();
        let mut idx_bound = false;
        let mut bound_vp: Option<[u32; 6]> = None;
        let mut bound_sc: Option<vk::Rect2D> = None;
        let mut bound_ds: Option<(vk::DescriptorSet, u32)> = None;
        let mut efb_copy_slot = 0usize;

        let begin_rp =
            |ctx: &VkContext, cmd: vk::CommandBuffer, fb: vk::Framebuffer, w: u32, h: u32| {
                let rp_begin = vk::RenderPassBeginInfo::default()
                    .render_pass(ctx.render_pass)
                    .framebuffer(fb)
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D { width: w, height: h },
                    });
                // SAFETY: `cmd` is recording and `fb` matches `render_pass`.
                unsafe {
                    ctx.device.cmd_begin_render_pass(cmd, &rp_begin, vk::SubpassContents::INLINE);
                }
            };

        let mut res = Ok(());
        let mut op_idx = 0usize;
        while op_idx < batch.ops.len() {
            let op = batch.ops[op_idx];
            op_idx += 1;
            match op {
                GxBatchOp::Draw(d_idx) => {
                    if d_idx >= draw_limit {
                        continue;
                    }
                    let d = &batch.draws[d_idx];
                    let pk = &batch.pipeline_keys[usize::from(d.pipe_idx)];
                    if pk.target_has_alpha && pk.alpha_write {
                        self.efb_alpha_opaque = false;
                    }
                    let pipe = draw_pipes[usize::from(d.pipe_idx)];
                    // Allocate descriptor set lazily so any preceding EfbCopyToTex image exists!
                    let ds_gfx = match self.get_or_alloc_gfx_desc_set(batch, &d.bound_textures) {
                        Ok(ds) => ds,
                        Err(e) => {
                            res = Err(e);
                            break;
                        }
                    };

                    if !in_render_pass {
                        self.ensure_efb_color_layout(
                            cmd,
                            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                        );
                        self.ensure_efb_depth_layout(
                            cmd,
                            vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                        );
                        begin_rp(
                            &self.ctx,
                            cmd,
                            self.efb_fb,
                            self.efb_color.width,
                            self.efb_color.height,
                        );
                        in_render_pass = true;
                        bound_pipe = vk::Pipeline::null();
                        idx_bound = false;
                        bound_vp = None;
                        bound_sc = None;
                        bound_ds = None;
                    }

                    let vp = vk::Viewport {
                        x: d.viewport[0] * scale,
                        y: d.viewport[1] * scale,
                        width: (d.viewport[2] * scale).max(1.0),
                        height: (d.viewport[3] * scale).max(1.0),
                        min_depth: d.depth_range[0],
                        max_depth: d.depth_range[1],
                    };
                    let vp_key = [
                        vp.x.to_bits(),
                        vp.y.to_bits(),
                        vp.width.to_bits(),
                        vp.height.to_bits(),
                        vp.min_depth.to_bits(),
                        vp.max_depth.to_bits(),
                    ];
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
                    let dyn_off = d.ubo_idx * (UBO_SLOT_STRIDE as u32);
                    let ds_key = (ds_gfx, dyn_off);
                    // SAFETY: Recording valid pipeline, dynamic state, index buffer, descriptor set, and indexed draw.
                    unsafe {
                        if !idx_bound {
                            self.ctx.device.cmd_bind_index_buffer(
                                cmd,
                                idx_buf_handle,
                                0,
                                vk::IndexType::UINT32,
                            );
                            idx_bound = true;
                        }
                        if pipe != bound_pipe {
                            self.ctx.device.cmd_bind_pipeline(
                                cmd,
                                vk::PipelineBindPoint::GRAPHICS,
                                pipe,
                            );
                            bound_pipe = pipe;
                        }
                        if bound_vp != Some(vp_key) {
                            self.ctx.device.cmd_set_viewport(cmd, 0, &[vp]);
                            bound_vp = Some(vp_key);
                        }
                        if bound_sc != Some(sc) {
                            self.ctx.device.cmd_set_scissor(cmd, 0, &[sc]);
                            bound_sc = Some(sc);
                        }
                        if bound_ds != Some(ds_key) {
                            self.ctx.device.cmd_bind_descriptor_sets(
                                cmd,
                                vk::PipelineBindPoint::GRAPHICS,
                                self.ctx.pipe_layout_gfx,
                                0,
                                &[ds_gfx],
                                &[dyn_off],
                            );
                            bound_ds = Some(ds_key);
                        }
                        self.ctx.device.cmd_draw_indexed(
                            cmd,
                            d.index_count,
                            1,
                            d.first_index,
                            0,
                            0,
                        );
                    }
                }
                GxBatchOp::Clear(cl) => {
                    // TBDR `LOAD_OP_CLEAR` fast path: when starting a render pass after an
                    // `EfbCopyToTex` (or frame start) with a full color+depth clear, use
                    // `render_pass_clear` so Apple Silicon and Mali GPUs skip loading old
                    // EFB tiles from RAM before clearing.
                    if !in_render_pass && cl.clear_color && cl.clear_depth {
                        self.ensure_efb_color_layout(
                            cmd,
                            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                        );
                        self.ensure_efb_depth_layout(
                            cmd,
                            vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                        );
                        let fb_w = self.efb_color.width;
                        let fb_h = self.efb_color.height;
                        let x = ((f32::from(cl.left) * scale) as i32).clamp(0, fb_w as i32);
                        let y = ((f32::from(cl.top) * scale) as i32).clamp(0, fb_h as i32);
                        let w = ((f32::from(cl.width) * scale) as u32).min(fb_w - x as u32);
                        let h = ((f32::from(cl.height) * scale) as u32).min(fb_h - y as u32);
                        if w > 0 && h > 0 {
                            let clear_values = [
                                vk::ClearValue {
                                    color: vk::ClearColorValue { float32: cl.color_rgba },
                                },
                                vk::ClearValue {
                                    depth_stencil: vk::ClearDepthStencilValue {
                                        depth: cl.depth,
                                        stencil: 0,
                                    },
                                },
                            ];
                            let rp_begin = vk::RenderPassBeginInfo::default()
                                .render_pass(self.ctx.render_pass_clear)
                                .framebuffer(self.efb_fb)
                                .render_area(vk::Rect2D {
                                    offset: vk::Offset2D { x, y },
                                    extent: vk::Extent2D { width: w, height: h },
                                })
                                .clear_values(&clear_values);
                            // SAFETY: `render_pass_clear` is render-pass compatible with `render_pass`.
                            unsafe {
                                self.ctx.device.cmd_begin_render_pass(
                                    cmd,
                                    &rp_begin,
                                    vk::SubpassContents::INLINE,
                                );
                            }
                            if x == 0 && y == 0 && w == fb_w && h == fb_h {
                                in_render_pass = true;
                                bound_pipe = vk::Pipeline::null();
                                idx_bound = false;
                                bound_vp = None;
                                bound_sc = None;
                                bound_ds = None;
                            } else {
                                // SAFETY: Close sub-rect clear render pass so subsequent draws use full EFB render_area.
                                unsafe { self.ctx.device.cmd_end_render_pass(cmd) };
                            }
                        }
                        self.update_efb_alpha_on_clear(&cl);
                        continue;
                    }
                    if !in_render_pass {
                        self.ensure_efb_color_layout(
                            cmd,
                            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                        );
                        self.ensure_efb_depth_layout(
                            cmd,
                            vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                        );
                        begin_rp(
                            &self.ctx,
                            cmd,
                            self.efb_fb,
                            self.efb_color.width,
                            self.efb_color.height,
                        );
                        in_render_pass = true;
                        bound_pipe = vk::Pipeline::null();
                        idx_bound = false;
                        bound_vp = None;
                        bound_sc = None;
                        bound_ds = None;
                    }
                    record_clear_attachment(
                        &self.ctx,
                        cmd,
                        &cl,
                        scale,
                        self.efb_color.width,
                        self.efb_color.height,
                    );
                    self.update_efb_alpha_on_clear(&cl);
                }
                GxBatchOp::EfbCopyToTex(_) | GxBatchOp::AsyncEfbRamSync(_) => {
                    if in_render_pass {
                        // SAFETY: Matching `cmd_begin_render_pass`.
                        unsafe { self.ctx.device.cmd_end_render_pass(cmd) };
                        in_render_pass = false;
                        bound_pipe = vk::Pipeline::null();
                        idx_bound = false;
                        bound_vp = None;
                        bound_sc = None;
                        bound_ds = None;
                    }
                    // Both `EfbCopyToTex` and `AsyncEfbRamSync` are strictly read-only on
                    // `efb_color`/`efb_depth` and write to disjoint targets (GPU texture
                    // images vs host readback buffer). Group any contiguous copy run so all
                    // `EfbCopyToTex` dispatches execute first (one transition to
                    // `SHADER_READ_ONLY_OPTIMAL`) followed by all `AsyncEfbRamSync` copies
                    // (one transition to `TRANSFER_SRC_OPTIMAL`), eliminating per-copy
                    // layout ping-pong on multi-copy occlusion queries.
                    let run_start = op_idx - 1;
                    while op_idx < batch.ops.len()
                        && matches!(
                            batch.ops[op_idx],
                            GxBatchOp::EfbCopyToTex(_) | GxBatchOp::AsyncEfbRamSync(_)
                        )
                    {
                        op_idx += 1;
                    }
                    let run = &batch.ops[run_start..op_idx];
                    for run_op in run {
                        if let GxBatchOp::EfbCopyToTex(efb_cmd) = *run_op {
                            if let Err(e) = self.record_efb_copy_to_tex(
                                slot_idx,
                                slab_id,
                                efb_copy_slot,
                                &efb_cmd,
                            ) {
                                res = Err(e);
                                break;
                            }
                            efb_copy_slot = efb_copy_slot.saturating_add(1);
                        }
                    }
                    if res.is_err() {
                        break;
                    }
                    for run_op in run {
                        if let GxBatchOp::AsyncEfbRamSync(sync_idx) = *run_op
                            && let Some(&sync_cmd) = batch.async_efb_ram_syncs.get(sync_idx)
                        {
                            let scale_u = self.config.render_scale.clamp(1, 8);
                            let req_w =
                                u32::from(sync_cmd.src_width).clamp(1, u32::from(EFB_WIDTH));
                            let req_h =
                                u32::from(sync_cmd.src_height).clamp(1, u32::from(EFB_HEIGHT));
                            let sx = (u32::from(sync_cmd.src_left) * scale_u)
                                .min(self.efb_color.width.saturating_sub(1));
                            let sy = (u32::from(sync_cmd.src_top) * scale_u)
                                .min(self.efb_color.height.saturating_sub(1));
                            let sw = (req_w * scale_u).clamp(1, self.efb_color.width - sx);
                            let sh = (req_h * scale_u).clamp(1, self.efb_color.height - sy);
                            let needed = (sw as u64) * (sh as u64) * 4;
                            let offset = (self.slots[slot_idx].efb_ram_cursor + 3) & !3;
                            if needed > 0
                                && offset.saturating_add(needed)
                                    <= self.slots[slot_idx].efb_ram_buf.size
                            {
                                let dst_buf = self.slots[slot_idx].efb_ram_buf.handle;
                                if sync_cmd.is_depth {
                                    self.ensure_efb_depth_layout(
                                        cmd,
                                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                                    );
                                    let region = vk::BufferImageCopy::default()
                                        .buffer_offset(offset)
                                        .image_subresource(vk::ImageSubresourceLayers {
                                            aspect_mask: vk::ImageAspectFlags::DEPTH,
                                            mip_level: 0,
                                            base_array_layer: 0,
                                            layer_count: 1,
                                        })
                                        .image_offset(vk::Offset3D {
                                            x: sx as i32,
                                            y: sy as i32,
                                            z: 0,
                                        })
                                        .image_extent(vk::Extent3D {
                                            width: sw,
                                            height: sh,
                                            depth: 1,
                                        });
                                    // SAFETY: `efb_depth` is in `TRANSFER_SRC_OPTIMAL` and `[offset..offset+needed]` fits in `efb_ram_buf`.
                                    unsafe {
                                        self.ctx.device.cmd_copy_image_to_buffer(
                                            cmd,
                                            self.efb_depth.handle,
                                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                                            dst_buf,
                                            &[region],
                                        );
                                    }
                                } else {
                                    self.ensure_efb_color_layout(
                                        cmd,
                                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                                    );
                                    let region = vk::BufferImageCopy::default()
                                        .buffer_offset(offset)
                                        .image_subresource(vk::ImageSubresourceLayers {
                                            aspect_mask: vk::ImageAspectFlags::COLOR,
                                            mip_level: 0,
                                            base_array_layer: 0,
                                            layer_count: 1,
                                        })
                                        .image_offset(vk::Offset3D {
                                            x: sx as i32,
                                            y: sy as i32,
                                            z: 0,
                                        })
                                        .image_extent(vk::Extent3D {
                                            width: sw,
                                            height: sh,
                                            depth: 1,
                                        });
                                    // SAFETY: `efb_color` is in `TRANSFER_SRC_OPTIMAL` and `[offset..offset+needed]` fits in `efb_ram_buf`.
                                    unsafe {
                                        self.ctx.device.cmd_copy_image_to_buffer(
                                            cmd,
                                            self.efb_color.handle,
                                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                                            dst_buf,
                                            &[region],
                                        );
                                    }
                                }
                                self.slots[slot_idx].efb_ram_cursor = offset + needed;
                                self.slots[slot_idx].pending_efb_ram.push(PendingSlotEfbRam {
                                    cmd: sync_cmd,
                                    byte_offset: offset as usize,
                                    sw,
                                    sh,
                                    scale: scale_u,
                                });
                            }
                        }
                    }
                }
            }
        }

        if in_render_pass {
            // SAFETY: Matching `cmd_begin_render_pass`.
            unsafe { self.ctx.device.cmd_end_render_pass(cmd) };
        }
        self.ensure_efb_color_layout(cmd, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL);
        self.ensure_efb_depth_layout(cmd, vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        self.draw_pipes_scratch = draw_pipes;
        res
    }

    fn submit_draws_only(&mut self, batch: GxFrameBatch) -> Option<GxFrameBatch> {
        if batch.is_empty() {
            return Some(batch);
        }
        let Ok(slot_idx) = self.next_slot_ready() else {
            return Some(batch);
        };
        let cmd = self.slots[slot_idx].cmd;
        let fence = self.slots[slot_idx].fence;
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: `cmd` is idle because `fence` was waited.
        let begin_ok = unsafe {
            self.ctx
                .device
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .and_then(|()| self.ctx.device.begin_command_buffer(cmd, &begin))
        };
        if begin_ok.is_err() || self.record_batch_ops(slot_idx, &batch).is_err() {
            return Some(batch);
        }
        // SAFETY: Ending command buffer and submitting asynchronously to graphics queue.
        let sub_ok = unsafe {
            let submit = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd));
            self.ctx
                .device
                .end_command_buffer(cmd)
                .and_then(|()| self.ctx.device.queue_submit(self.ctx.queue, &[submit], fence))
        };
        if sub_ok.is_err() {
            return Some(batch);
        }
        self.slots[slot_idx].attached_batch = Some(batch);
        None
    }

    #[inline]
    fn scaled_efb_rect(
        &self,
        src_left: u16,
        src_top: u16,
        src_width: u16,
        src_height: u16,
    ) -> (u32, u32, u32, u32) {
        let scale = self.config.render_scale.clamp(1, 8);
        let x = (u32::from(src_left) * scale).min(self.efb_color.width.saturating_sub(1));
        let y = (u32::from(src_top) * scale).min(self.efb_color.height.saturating_sub(1));
        let w = (u32::from(src_width) * scale).clamp(1, self.efb_color.width - x);
        let h = (u32::from(src_height) * scale).clamp(1, self.efb_color.height - y);
        (x, y, w, h)
    }

    #[inline]
    fn is_direct_bob(&self) -> bool {
        self.config.deinterlace == DeinterlaceMode::Bob && !self.config.fxaa
    }

    /// Direct 1-pass `efb_color -> dst_bufs` copy used when `Bob && !fxaa`, bypassing
    /// `out_buf_a`, `cp_deint`, `out_buf_b`, and `prev_field_buf`.
    fn record_direct_efb_to_buffers(
        &mut self,
        cmd: vk::CommandBuffer,
        src_left: u16,
        src_top: u16,
        src_width: u16,
        src_height: u16,
        dst_bufs: &[vk::Buffer],
    ) -> (u32, u32) {
        let (x, y, w, h) = self.scaled_efb_rect(src_left, src_top, src_width, src_height);
        for &dst in dst_bufs {
            buf_barrier(
                &self.ctx,
                cmd,
                dst,
                vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
            );
        }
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
        for &dst in dst_bufs {
            // SAFETY: `efb_color` is in `TRANSFER_SRC_OPTIMAL` and `dst` fits `w * h * 4` bytes.
            unsafe {
                self.ctx.device.cmd_copy_image_to_buffer(
                    cmd,
                    self.efb_color.handle,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    dst,
                    &[region],
                );
            }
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
        (w, h)
    }

    /// Direct 1-pass GPU-to-GPU `efb_color -> VkImage` copy on macOS (`IOSurface`) and
    /// Android (`AHardwareBuffer`) when `Bob && !fxaa`, bypassing all intermediate linear
    /// buffers and compute passes.
    #[cfg(any(target_os = "macos", target_os = "android"))]
    #[allow(clippy::too_many_arguments)]
    fn record_direct_efb_to_image(
        &mut self,
        cmd: vk::CommandBuffer,
        src_left: u16,
        src_top: u16,
        src_width: u16,
        src_height: u16,
        dst_img: vk::Image,
        old_layout: vk::ImageLayout,
        dst_w: u32,
        dst_h: u32,
    ) -> (u32, u32) {
        let (x, y, w, h) = self.scaled_efb_rect(src_left, src_top, src_width, src_height);
        let copy_w = w.min(dst_w);
        let copy_h = h.min(dst_h);

        self.ctx.transition_image(
            cmd,
            &mut self.efb_color,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
            vk::AccessFlags::TRANSFER_READ,
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
            vk::PipelineStageFlags::TRANSFER,
        );
        let (src_access, src_stage) = if old_layout == vk::ImageLayout::UNDEFINED {
            (vk::AccessFlags::empty(), vk::PipelineStageFlags::TOP_OF_PIPE)
        } else {
            (
                vk::AccessFlags::MEMORY_READ | vk::AccessFlags::TRANSFER_WRITE,
                vk::PipelineStageFlags::ALL_COMMANDS,
            )
        };
        self.ctx.transition_raw_image(
            cmd,
            dst_img,
            old_layout,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            src_access,
            vk::AccessFlags::TRANSFER_WRITE,
            src_stage,
            vk::PipelineStageFlags::TRANSFER,
        );
        let region = vk::ImageCopy {
            src_subresource: vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            },
            src_offset: vk::Offset3D { x: x as i32, y: y as i32, z: 0 },
            dst_subresource: vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            },
            dst_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
            extent: vk::Extent3D { width: copy_w, height: copy_h, depth: 1 },
        };
        // SAFETY: Both images are `R8G8B8A8_UNORM` in valid transfer layouts with clamped extents.
        unsafe {
            self.ctx.device.cmd_copy_image(
                cmd,
                self.efb_color.handle,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                dst_img,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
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
        self.ctx.transition_raw_image(
            cmd,
            dst_img,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::GENERAL,
            vk::AccessFlags::TRANSFER_WRITE,
            vk::AccessFlags::MEMORY_READ,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::ALL_COMMANDS,
        );
        (copy_w, copy_h)
    }

    #[cfg(any(target_os = "macos", target_os = "android"))]
    #[allow(clippy::too_many_arguments)]
    fn record_buffer_to_image(
        &self,
        cmd: vk::CommandBuffer,
        src_buf: vk::Buffer,
        out_w: u32,
        out_h: u32,
        dst_img: vk::Image,
        old_layout: vk::ImageLayout,
        target_w: u32,
        target_h: u32,
    ) -> (u32, u32) {
        let (src_access, src_stage) = if old_layout == vk::ImageLayout::UNDEFINED {
            (vk::AccessFlags::empty(), vk::PipelineStageFlags::TOP_OF_PIPE)
        } else {
            (
                vk::AccessFlags::MEMORY_READ | vk::AccessFlags::TRANSFER_WRITE,
                vk::PipelineStageFlags::ALL_COMMANDS,
            )
        };
        self.ctx.transition_raw_image(
            cmd,
            dst_img,
            old_layout,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            src_access,
            vk::AccessFlags::TRANSFER_WRITE,
            src_stage,
            vk::PipelineStageFlags::TRANSFER,
        );
        let copy_w = out_w.min(target_w);
        let copy_h = out_h.min(target_h);
        let region = vk::BufferImageCopy::default()
            .buffer_offset(0)
            .buffer_row_length(out_w)
            .buffer_image_height(out_h)
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D { width: copy_w, height: copy_h, depth: 1 });
        // SAFETY: Copying RGBA output directly into the IOSurface-backed `VkImage`.
        unsafe {
            self.ctx.device.cmd_copy_buffer_to_image(
                cmd,
                src_buf,
                dst_img,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[region],
            );
        }
        self.ctx.transition_raw_image(
            cmd,
            dst_img,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::GENERAL,
            vk::AccessFlags::TRANSFER_WRITE,
            vk::AccessFlags::MEMORY_READ,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::ALL_COMMANDS,
        );
        (copy_w, copy_h)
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
        write_snapshot: bool,
    ) -> (u32, u32, vk::Buffer) {
        let (x, y, w, h) = self.scaled_efb_rect(src_left, src_top, src_width, src_height);
        let cmd = self.slots[slot_idx].cmd;

        // TBDR/Mali/MoltenVK WAR+WAW barrier before reusing `out_buf_a` as transfer destination.
        buf_barrier(
            &self.ctx,
            cmd,
            self.out_buf_a.handle,
            vk::AccessFlags::SHADER_READ
                | vk::AccessFlags::SHADER_WRITE
                | vk::AccessFlags::TRANSFER_READ,
            vk::AccessFlags::TRANSFER_WRITE,
            vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::TRANSFER,
        );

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

        buf_barrier(
            &self.ctx,
            cmd,
            self.out_buf_a.handle,
            vk::AccessFlags::TRANSFER_WRITE,
            vk::AccessFlags::SHADER_READ,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::COMPUTE_SHADER,
        );
        // TBDR/Mali/MoltenVK WAR+WAW barrier before `cp_deint` overwrites `out_buf_b`.
        buf_barrier(
            &self.ctx,
            cmd,
            self.out_buf_b.handle,
            vk::AccessFlags::TRANSFER_READ
                | vk::AccessFlags::SHADER_READ
                | vk::AccessFlags::SHADER_WRITE,
            vk::AccessFlags::SHADER_WRITE,
            vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::COMPUTE_SHADER,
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
            // WAR barrier: `cp_deint` read `out_buf_a`; ensure completion before `cp_fxaa` writes it.
            buf_barrier(
                &self.ctx,
                cmd,
                self.out_buf_a.handle,
                vk::AccessFlags::SHADER_READ,
                vk::AccessFlags::SHADER_WRITE,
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

        // Make compute shader output visible to subsequent transfer reads.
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
        // `prev_field_buf` is only read by `cp_deint` in `Weave` mode; skip it in Bob/Blend.
        if self.config.deinterlace == DeinterlaceMode::Weave {
            buf_barrier(
                &self.ctx,
                cmd,
                self.prev_field_buf.handle,
                vk::AccessFlags::SHADER_READ | vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
            );
            // SAFETY: `prev_field_buf` fits `byte_len` and is synchronized by the barriers above.
            unsafe {
                self.ctx.device.cmd_copy_buffer(
                    cmd,
                    final_buf,
                    self.prev_field_buf.handle,
                    &[copy_reg],
                );
            }
            // Make `prev_field_buf` transfer write visible to next frame's `cp_deint` compute read.
            buf_barrier(
                &self.ctx,
                cmd,
                self.prev_field_buf.handle,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::SHADER_READ,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
            );
        }
        if write_snapshot {
            buf_barrier(
                &self.ctx,
                cmd,
                self.xfb_snapshot_buf.handle,
                vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
            );
            // SAFETY: `xfb_snapshot_buf` fits `byte_len` and is synchronized by the barriers above.
            unsafe {
                self.ctx.device.cmd_copy_buffer(
                    cmd,
                    final_buf,
                    self.xfb_snapshot_buf.handle,
                    &[copy_reg],
                );
            }
            self.xfb_snapshot_dims = (w, h);
            self.xfb_snapshot_force_opaque = false;
            self.has_xfb_snapshot = true;
        }

        (w, h, final_buf)
    }

    fn record_post_clear(&mut self, cmd: vk::CommandBuffer, post_clear: Option<EfbClearCmd>) {
        let Some(cl) = post_clear else {
            return;
        };
        if !cl.clear_color && !cl.clear_depth {
            return;
        }
        self.update_efb_alpha_on_clear(&cl);
        let scale = self.config.render_scale.clamp(1, 8) as f32;
        let fb_w = self.efb_color.width;
        let fb_h = self.efb_color.height;
        let x = ((f32::from(cl.left) * scale) as i32).clamp(0, fb_w as i32);
        let y = ((f32::from(cl.top) * scale) as i32).clamp(0, fb_h as i32);
        let w = ((f32::from(cl.width) * scale) as u32).min(fb_w - x as u32);
        let h = ((f32::from(cl.height) * scale) as u32).min(fb_h - y as u32);
        if w == 0 || h == 0 {
            return;
        }

        // TBDR fast path (Apple M2 MoltenVK, Android Mali): when both color and depth are cleared,
        // use `render_pass_clear` (`LOAD_OP_CLEAR`) scoped to the clear rectangle so tile GPUs
        // skip loading old EFB color+depth from system RAM before clearing.
        if cl.clear_color && cl.clear_depth {
            let clear_values = [
                vk::ClearValue { color: vk::ClearColorValue { float32: cl.color_rgba } },
                vk::ClearValue {
                    depth_stencil: vk::ClearDepthStencilValue { depth: cl.depth, stencil: 0 },
                },
            ];
            let rp_begin = vk::RenderPassBeginInfo::default()
                .render_pass(self.ctx.render_pass_clear)
                .framebuffer(self.efb_fb)
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x, y },
                    extent: vk::Extent2D { width: w, height: h },
                })
                .clear_values(&clear_values);
            // SAFETY: `self.efb_fb` is render-pass compatible with `render_pass_clear` (same
            // attachment formats, sample counts, and subpass references) and `render_area` is clamped.
            unsafe {
                self.ctx.device.cmd_begin_render_pass(cmd, &rp_begin, vk::SubpassContents::INLINE);
                self.ctx.device.cmd_end_render_pass(cmd);
            }
            return;
        }

        let rp_begin = vk::RenderPassBeginInfo::default()
            .render_pass(self.ctx.render_pass)
            .framebuffer(self.efb_fb)
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D { width: fb_w, height: fb_h },
            });
        // SAFETY: Partial channel clear preserves the non-cleared attachment via `LOAD_OP_LOAD`.
        unsafe {
            self.ctx.device.cmd_begin_render_pass(cmd, &rp_begin, vk::SubpassContents::INLINE);
        }
        record_clear_attachment(&self.ctx, cmd, &cl, scale, fb_w, fb_h);
        // SAFETY: Matching `cmd_begin_render_pass`.
        unsafe { self.ctx.device.cmd_end_render_pass(cmd) };
    }

    #[allow(clippy::too_many_arguments)]
    fn ensure_xfb_strip_slot(
        &mut self,
        slot_idx: usize,
        dest_addr: u32,
        dest_stride: u32,
        native_w: u32,
        native_h: u32,
        scaled_w: u32,
        scaled_h: u32,
    ) -> Result<vk::Buffer, String> {
        let needed = (scaled_w as u64) * (scaled_h as u64) * 4;
        self.xfb_strip_gen = self.xfb_strip_gen.wrapping_add(1).max(1);
        let strip_gen = self.xfb_strip_gen;

        if let Some(entry) = self.xfb_strips.iter_mut().find(|e| {
            e.dest_addr == dest_addr
                && e.dest_stride == dest_stride
                && e.native_w == native_w
                && e.native_h == native_h
                && e.scaled_w == scaled_w
                && e.scaled_h == scaled_h
                && e.buf.size >= needed
        }) {
            entry.generation = strip_gen;
            return Ok(entry.buf.handle);
        }

        let usage = vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC;
        if self.xfb_strips.len() >= MAX_XFB_STRIPS
            && let Some((evict_idx, _)) =
                self.xfb_strips.iter().enumerate().min_by_key(|(_, e)| e.generation)
        {
            if self.xfb_strips[evict_idx].buf.size >= needed {
                let entry = &mut self.xfb_strips[evict_idx];
                entry.dest_addr = dest_addr;
                entry.dest_stride = dest_stride;
                entry.native_w = native_w;
                entry.native_h = native_h;
                entry.scaled_w = scaled_w;
                entry.scaled_h = scaled_h;
                entry.generation = strip_gen;
                return Ok(entry.buf.handle);
            }
            let new_buf = self.ctx.create_buffer(needed, usage, BufferMem::DeviceLocal)?;
            let handle = new_buf.handle;
            let entry = &mut self.xfb_strips[evict_idx];
            let old_buf = std::mem::replace(&mut entry.buf, new_buf);
            self.slots[slot_idx].deferred_destroy_buffers.push(old_buf);
            entry.dest_addr = dest_addr;
            entry.dest_stride = dest_stride;
            entry.native_w = native_w;
            entry.native_h = native_h;
            entry.scaled_w = scaled_w;
            entry.scaled_h = scaled_h;
            entry.generation = strip_gen;
            return Ok(handle);
        }

        let buf = self.ctx.create_buffer(needed, usage, BufferMem::DeviceLocal)?;
        let handle = buf.handle;
        self.xfb_strips.push(XfbStripEntry {
            dest_addr,
            dest_stride,
            native_w,
            native_h,
            scaled_w,
            scaled_h,
            buf,
            generation: strip_gen,
        });
        Ok(handle)
    }

    fn collect_matching_xfb_strips(&self) -> Option<(u32, u32, u32, u32, Vec<usize>)> {
        if !self.multi_xfb_active {
            return None;
        }
        let (vi_addr, vi_w, vi_h, vi_stride) = self.vi_xfb_target?;
        if vi_addr == 0 || vi_w == 0 || vi_h == 0 || vi_stride == 0 {
            return None;
        }
        let vi_end = vi_addr.saturating_add(vi_h.saturating_mul(vi_stride));
        let mut indices: Vec<usize> = self
            .xfb_strips
            .iter()
            .enumerate()
            .filter_map(|(i, s)| {
                if s.dest_stride != vi_stride {
                    return None;
                }
                let s_end = s.dest_addr.saturating_add(s.native_h.saturating_mul(s.dest_stride));
                (s.dest_addr < vi_end && s_end > vi_addr).then_some(i)
            })
            .collect();
        if indices.is_empty() {
            return None;
        }
        indices.sort_by_key(|&i| self.xfb_strips[i].generation);
        let scale = self.config.render_scale.clamp(1, 8);
        Some((vi_addr, vi_stride, vi_w * scale, vi_h * scale, indices))
    }

    #[allow(clippy::too_many_arguments)]
    fn record_stitch_xfb_to_buffer(
        &self,
        cmd: vk::CommandBuffer,
        dst_buf: vk::Buffer,
        vi_addr: u32,
        vi_stride: u32,
        dst_w: u32,
        dst_h: u32,
        strip_indices: &[usize],
    ) {
        let scale = self.config.render_scale.clamp(1, 8);
        let byte_len = (dst_w as u64) * (dst_h as u64) * 4;
        buf_barrier(
            &self.ctx,
            cmd,
            dst_buf,
            vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE,
            vk::AccessFlags::TRANSFER_WRITE,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::TRANSFER,
        );
        // SAFETY: `dst_buf` fits `byte_len` (4-byte aligned RGBA8) and is transfer-ready.
        unsafe {
            self.ctx.device.cmd_fill_buffer(cmd, dst_buf, 0, byte_len, 0);
        }
        buf_barrier(
            &self.ctx,
            cmd,
            dst_buf,
            vk::AccessFlags::TRANSFER_WRITE,
            vk::AccessFlags::TRANSFER_WRITE,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::TRANSFER,
        );

        let mut row_copies = Vec::new();
        for (pos, &idx) in strip_indices.iter().enumerate() {
            let s = &self.xfb_strips[idx];
            let (nsrc_x, nsrc_y, ndst_x, ndst_y) = if s.dest_addr >= vi_addr {
                let byte_off = s.dest_addr - vi_addr;
                (0u32, 0u32, (byte_off % vi_stride) / 2, byte_off / vi_stride)
            } else {
                let byte_off = vi_addr - s.dest_addr;
                ((byte_off % vi_stride) / 2, byte_off / vi_stride, 0u32, 0u32)
            };
            let sx = nsrc_x.saturating_mul(scale);
            let sy = nsrc_y.saturating_mul(scale);
            let dx = ndst_x.saturating_mul(scale);
            let dy = ndst_y.saturating_mul(scale);
            if sx >= s.scaled_w || sy >= s.scaled_h || dx >= dst_w || dy >= dst_h {
                continue;
            }
            let copy_w = (s.scaled_w - sx).min(dst_w - dx);
            let copy_h = (s.scaled_h - sy).min(dst_h - dy);
            if copy_w == 0 || copy_h == 0 {
                continue;
            }
            buf_barrier(
                &self.ctx,
                cmd,
                s.buf.handle,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::TRANSFER_READ,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
            );
            if sx == 0 && dx == 0 && s.scaled_w == dst_w && copy_w == dst_w {
                let row_bytes = (dst_w as u64) * 4;
                let reg = vk::BufferCopy {
                    src_offset: (sy as u64) * row_bytes,
                    dst_offset: (dy as u64) * row_bytes,
                    size: (copy_h as u64) * row_bytes,
                };
                // SAFETY: Clamped extents fit inside both `s.buf` and `dst_buf`.
                unsafe {
                    self.ctx.device.cmd_copy_buffer(cmd, s.buf.handle, dst_buf, &[reg]);
                }
            } else {
                row_copies.clear();
                row_copies.reserve(copy_h as usize);
                let src_row_bytes = (s.scaled_w as u64) * 4;
                let dst_row_bytes = (dst_w as u64) * 4;
                let copy_row_bytes = (copy_w as u64) * 4;
                for row in 0..copy_h {
                    row_copies.push(vk::BufferCopy {
                        src_offset: ((sy + row) as u64) * src_row_bytes + (sx as u64) * 4,
                        dst_offset: ((dy + row) as u64) * dst_row_bytes + (dx as u64) * 4,
                        size: copy_row_bytes,
                    });
                }
                // SAFETY: Every row copy is clamped to `s.buf` and `dst_buf` bounds.
                unsafe {
                    self.ctx.device.cmd_copy_buffer(cmd, s.buf.handle, dst_buf, &row_copies);
                }
            }
            if pos + 1 < strip_indices.len() {
                buf_barrier(
                    &self.ctx,
                    cmd,
                    dst_buf,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::TRANSFER,
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_copy_xfb_async(
        &mut self,
        batch: GxFrameBatch,
        dest_addr: u32,
        dest_stride: u32,
        src_left: u16,
        src_top: u16,
        src_width: u16,
        src_height: u16,
        y_scale: f32,
        odd_field: bool,
        post_clear: Option<EfbClearCmd>,
        stage_readback: bool,
    ) -> Option<GxFrameBatch> {
        let eff_lines =
            ((f32::from(src_height) * y_scale.max(1.0)).round() as u32).max(u32::from(src_height));
        if dest_addr != 0
            && dest_stride != 0
            && let Some((vi_addr, vi_w, vi_h, _)) = self.vi_xfb_target
        {
            if vi_h >= 120 && eff_lines < (vi_h * 3) / 4 {
                self.multi_xfb_active = true;
            } else if self.multi_xfb_active
                && dest_addr == vi_addr
                && u32::from(src_width) >= vi_w
                && eff_lines >= (vi_h * 3) / 4
            {
                // Transitioned back from multi-band XFB (e.g. menu) to a full-frame
                // single-pass XFB copy; exit stitching mode cleanly without dropping
                // any in-flight strip buffers.
                self.multi_xfb_active = false;
            }
        }

        if self.multi_xfb_active && dest_addr != 0 && dest_stride != 0 {
            self.staged_readback = None;
            #[cfg(unix)]
            self.discard_staged_dmabuf();
            #[cfg(target_os = "macos")]
            self.discard_staged_iosurface();
            #[cfg(target_os = "android")]
            self.discard_staged_ahb();

            let (_, _, scaled_w, scaled_h) =
                self.scaled_efb_rect(src_left, src_top, src_width, src_height);
            let Ok(slot_idx) = self.next_slot_ready() else {
                return Some(batch);
            };
            let Ok(strip_buf) = self.ensure_xfb_strip_slot(
                slot_idx,
                dest_addr,
                dest_stride,
                u32::from(src_width),
                u32::from(src_height),
                scaled_w,
                scaled_h,
            ) else {
                return Some(batch);
            };
            let cmd = self.slots[slot_idx].cmd;
            let fence = self.slots[slot_idx].fence;
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            // SAFETY: `cmd` is idle after fence wait.
            let begin_ok = unsafe {
                self.ctx
                    .device
                    .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                    .and_then(|()| self.ctx.device.begin_command_buffer(cmd, &begin))
            };
            if begin_ok.is_err() || self.record_batch_ops(slot_idx, &batch).is_err() {
                return Some(batch);
            }
            if self.is_direct_bob() && self.efb_alpha_opaque {
                let _ = self.record_direct_efb_to_buffers(
                    cmd,
                    src_left,
                    src_top,
                    src_width,
                    src_height,
                    &[strip_buf],
                );
            } else {
                let (pw, ph, final_buf) = self.record_postprocess_copy(
                    slot_idx, src_left, src_top, src_width, src_height, odd_field, false,
                );
                let copy_reg = vk::BufferCopy {
                    src_offset: 0,
                    dst_offset: 0,
                    size: (pw as u64) * (ph as u64) * 4,
                };
                // SAFETY: `strip_buf` fits `pw * ph * 4` bytes and `final_buf` is transfer-ready.
                unsafe {
                    self.ctx.device.cmd_copy_buffer(cmd, final_buf, strip_buf, &[copy_reg]);
                }
            }
            self.record_post_clear(cmd, post_clear);
            // SAFETY: Ending command buffer and submitting asynchronously (zero CPU stall).
            let sub_ok = unsafe {
                let submit = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd));
                self.ctx
                    .device
                    .end_command_buffer(cmd)
                    .and_then(|()| self.ctx.device.queue_submit(self.ctx.queue, &[submit], fence))
            };
            if sub_ok.is_err() {
                return Some(batch);
            }
            self.slots[slot_idx].attached_batch = Some(batch);
            return None;
        }

        #[cfg(unix)]
        let (_, _, target_w, target_h) =
            self.scaled_efb_rect(src_left, src_top, src_width, src_height);

        // Select pipelined presentation target before beginning the command buffer so any
        // ring resize (`wait_idle`) occurs cleanly outside recording.
        #[cfg_attr(not(unix), allow(unused_mut))]
        let mut target =
            if stage_readback { CopyXfbTarget::Readback } else { CopyXfbTarget::Snapshot };

        #[cfg(target_os = "macos")]
        if !stage_readback && self.iosurface_active && self.ctx.supports_iosurface {
            self.discard_staged_iosurface();
            if !self.iosurface_ring.has_dimensions(target_w, target_h) {
                self.last_iosurface_snapshot = None;
                let _ = self.iosurface_ring.ensure_dimensions(&self.ctx, target_w, target_h);
            }
            if let Some((id, image, old_layout, iosurface, iosurface_id, bytes_per_row)) =
                self.iosurface_ring.acquire_free_slot()
            {
                target = CopyXfbTarget::Iosurface {
                    id,
                    image,
                    old_layout,
                    iosurface,
                    iosurface_id,
                    bytes_per_row,
                };
            }
        }

        #[cfg(target_os = "android")]
        if matches!(target, CopyXfbTarget::Snapshot)
            && !stage_readback
            && self.ahb_active
            && self.ctx.supports_android_ahb
        {
            self.discard_staged_ahb();
            if !self.ahb_ring.has_dimensions(target_w, target_h) {
                self.last_ahb_snapshot = None;
                let _ = self.ahb_ring.ensure_dimensions(&self.ctx, target_w, target_h);
            }
            if let Some((id, image, old_layout, ahb, ready_sem, wait_sem, release_fd)) =
                self.ahb_ring.acquire_free_slot()
            {
                target = CopyXfbTarget::Ahb {
                    id,
                    image,
                    old_layout,
                    ahb,
                    ready_sem,
                    wait_sem,
                    release_fd,
                };
            }
        }

        #[cfg(unix)]
        if matches!(target, CopyXfbTarget::Snapshot)
            && !stage_readback
            && self.dmabuf_active
            && self.ctx.supports_dmabuf
        {
            self.discard_staged_dmabuf();
            let needed = (target_w as u64) * (target_h as u64) * 4;
            if !self.dmabuf_ring.has_capacity(needed) {
                self.last_dmabuf_snapshot = None;
                let _ = self.dmabuf_ring.ensure_capacity(&self.ctx, needed);
            }
            if let Some((id, buf, _cap, fd)) = self.dmabuf_ring.acquire_free_slot() {
                target = CopyXfbTarget::Dmabuf { id, buf, fd };
            }
        }

        let Ok(slot_idx) = self.next_slot_ready() else {
            self.release_copy_xfb_target(target);
            return Some(batch);
        };
        let cmd = self.slots[slot_idx].cmd;
        let fence = self.slots[slot_idx].fence;
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);

        // SAFETY: `cmd` is idle after fence wait.
        let begin_ok = unsafe {
            self.ctx
                .device
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .and_then(|()| self.ctx.device.begin_command_buffer(cmd, &begin))
        };
        if begin_ok.is_err() || self.record_batch_ops(slot_idx, &batch).is_err() {
            self.release_copy_xfb_target(target);
            return Some(batch);
        }

        let direct_bob = self.is_direct_bob();
        let (out_w, out_h, rb_force_opaque) = match &target {
            #[cfg(target_os = "macos")]
            CopyXfbTarget::Iosurface { image, old_layout, .. } => {
                // Metal presenter (`video_metal.rs`) forces alpha = 1.0 in hardware, so
                // every `Bob && !fxaa` frame (including RGBA6_Z24) takes the 1-pass GPU image copy.
                let (cw, ch) = if direct_bob {
                    self.record_direct_efb_to_image(
                        cmd,
                        src_left,
                        src_top,
                        src_width,
                        src_height,
                        *image,
                        *old_layout,
                        target_w,
                        target_h,
                    )
                } else {
                    let (pw, ph, final_buf) = self.record_postprocess_copy(
                        slot_idx, src_left, src_top, src_width, src_height, odd_field, false,
                    );
                    self.record_buffer_to_image(
                        cmd,
                        final_buf,
                        pw,
                        ph,
                        *image,
                        *old_layout,
                        target_w,
                        target_h,
                    )
                };
                self.has_xfb_snapshot = false;
                self.xfb_snapshot_dims = (cw, ch);
                (cw, ch, false)
            }
            #[cfg(target_os = "android")]
            CopyXfbTarget::Ahb { image, old_layout, .. } => {
                // `forge-app` OpenGL ES `PICTURE` shader forces alpha = 1.0 in hardware, so
                // every `Bob && !fxaa` frame (including RGBA6_Z24) takes the 1-pass GPU image copy.
                let (cw, ch) = if direct_bob {
                    self.record_direct_efb_to_image(
                        cmd,
                        src_left,
                        src_top,
                        src_width,
                        src_height,
                        *image,
                        *old_layout,
                        target_w,
                        target_h,
                    )
                } else {
                    let (pw, ph, final_buf) = self.record_postprocess_copy(
                        slot_idx, src_left, src_top, src_width, src_height, odd_field, false,
                    );
                    self.record_buffer_to_image(
                        cmd,
                        final_buf,
                        pw,
                        ph,
                        *image,
                        *old_layout,
                        target_w,
                        target_h,
                    )
                };
                self.has_xfb_snapshot = false;
                self.xfb_snapshot_dims = (cw, ch);
                (cw, ch, false)
            }
            #[cfg(unix)]
            CopyXfbTarget::Dmabuf { buf, .. } => {
                // `forge-app` OpenGL `PICTURE` shader forces alpha = 1.0 in hardware, so
                // every `Bob && !fxaa` frame (including RGBA6_Z24) takes the 1-pass copy.
                let (cw, ch) = if direct_bob {
                    self.record_direct_efb_to_buffers(
                        cmd,
                        src_left,
                        src_top,
                        src_width,
                        src_height,
                        &[*buf],
                    )
                } else {
                    let (pw, ph, final_buf) = self.record_postprocess_copy(
                        slot_idx, src_left, src_top, src_width, src_height, odd_field, false,
                    );
                    let copy_reg = vk::BufferCopy {
                        src_offset: 0,
                        dst_offset: 0,
                        size: (pw as u64) * (ph as u64) * 4,
                    };
                    // SAFETY: `buf` fits `pw * ph * 4` bytes and `final_buf` is transfer-ready.
                    unsafe {
                        self.ctx.device.cmd_copy_buffer(cmd, final_buf, *buf, &[copy_reg]);
                    }
                    (pw, ph)
                };
                self.has_xfb_snapshot = false;
                self.xfb_snapshot_dims = (cw, ch);
                (cw, ch, false)
            }
            CopyXfbTarget::Readback => {
                if self.staged_readback.as_ref().is_some_and(|st| st.slot_idx == slot_idx) {
                    self.staged_readback = None;
                }
                let rb_handle = self.slots[slot_idx].readback_buf.handle;
                let (cw, ch, force_opaque) = if direct_bob {
                    let (dw, dh) = self.record_direct_efb_to_buffers(
                        cmd,
                        src_left,
                        src_top,
                        src_width,
                        src_height,
                        &[rb_handle],
                    );
                    (dw, dh, !self.efb_alpha_opaque)
                } else {
                    let (pw, ph, final_buf) = self.record_postprocess_copy(
                        slot_idx, src_left, src_top, src_width, src_height, odd_field, false,
                    );
                    let copy_rb = vk::BufferCopy {
                        src_offset: 0,
                        dst_offset: 0,
                        size: (pw as u64) * (ph as u64) * 4,
                    };
                    // SAFETY: Staging into this slot's host readback buffer on the same submission.
                    unsafe {
                        self.ctx.device.cmd_copy_buffer(cmd, final_buf, rb_handle, &[copy_rb]);
                    }
                    (pw, ph, false)
                };
                self.has_xfb_snapshot = false;
                self.xfb_snapshot_dims = (cw, ch);
                (cw, ch, force_opaque)
            }
            CopyXfbTarget::Snapshot => {
                // `forge-app` OpenGL `PICTURE` shader forces alpha = 1.0 in hardware, and
                // `readout_rgba` applies `xfb_snapshot_force_opaque` on CPU readback, so
                // every `Bob && !fxaa` frame (including RGBA6_Z24) takes the 1-pass copy.
                let (cw, ch) = if direct_bob {
                    let snap_handle = self.xfb_snapshot_buf.handle;
                    let (dw, dh) = self.record_direct_efb_to_buffers(
                        cmd,
                        src_left,
                        src_top,
                        src_width,
                        src_height,
                        &[snap_handle],
                    );
                    self.xfb_snapshot_dims = (dw, dh);
                    self.xfb_snapshot_force_opaque = !self.efb_alpha_opaque;
                    self.has_xfb_snapshot = true;
                    (dw, dh)
                } else {
                    let (pw, ph, _) = self.record_postprocess_copy(
                        slot_idx, src_left, src_top, src_width, src_height, odd_field, true,
                    );
                    (pw, ph)
                };
                (cw, ch, false)
            }
        };

        self.record_post_clear(cmd, post_clear);

        // SAFETY: Ending command buffer before submitting asynchronously (zero CPU stall).
        if unsafe { self.ctx.device.end_command_buffer(cmd) }.is_err() {
            self.release_copy_xfb_target(target);
            return Some(batch);
        }

        #[cfg(target_os = "android")]
        let ahb_ready_fd =
            if let CopyXfbTarget::Ahb { ready_sem, wait_sem, ref mut release_fd, .. } = target {
                let mut has_wait = false;
                if let Some(fd) = release_fd.take() {
                    if self.ctx.import_sync_fd(wait_sem, fd).is_err() {
                        self.release_copy_xfb_target(target);
                        return Some(batch);
                    }
                    has_wait = true;
                }
                let wait_stages = [vk::PipelineStageFlags::TRANSFER];
                let mut submit = vk::SubmitInfo::default()
                    .command_buffers(std::slice::from_ref(&cmd))
                    .signal_semaphores(std::slice::from_ref(&ready_sem));
                if has_wait {
                    submit = submit
                        .wait_semaphores(std::slice::from_ref(&wait_sem))
                        .wait_dst_stage_mask(&wait_stages);
                }
                // SAFETY: Submitting asynchronously with explicit `SYNC_FD` ready/release fencing.
                if unsafe { self.ctx.device.queue_submit(self.ctx.queue, &[submit], fence) }
                    .is_err()
                {
                    self.release_copy_xfb_target(target);
                    return Some(batch);
                }
                self.ctx.export_sync_fd(ready_sem).ok().flatten()
            } else {
                let submit = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd));
                // SAFETY: Submitting asynchronously (zero CPU stall).
                if unsafe { self.ctx.device.queue_submit(self.ctx.queue, &[submit], fence) }
                    .is_err()
                {
                    self.release_copy_xfb_target(target);
                    return Some(batch);
                }
                None
            };

        #[cfg(not(target_os = "android"))]
        {
            let submit = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd));
            // SAFETY: Submitting asynchronously (zero CPU stall).
            if unsafe { self.ctx.device.queue_submit(self.ctx.queue, &[submit], fence) }.is_err() {
                self.release_copy_xfb_target(target);
                return Some(batch);
            }
        }

        match target {
            #[cfg(target_os = "macos")]
            CopyXfbTarget::Iosurface {
                id, image, iosurface, iosurface_id, bytes_per_row, ..
            } => {
                self.staged_readback = None;
                self.staged_iosurface = Some(StagedIosurface {
                    slot_idx,
                    frame: IosurfaceFrame {
                        id,
                        iosurface,
                        iosurface_id,
                        size: (out_w, out_h),
                        bytes_per_row,
                    },
                    fence_waited: false,
                });
                self.last_iosurface_snapshot = Some((image, out_w, out_h));
            }
            #[cfg(target_os = "android")]
            CopyXfbTarget::Ahb { id, image, ahb, .. } => {
                self.staged_readback = None;
                self.staged_ahb = Some(StagedAhb {
                    slot_idx,
                    frame: AhbFrame::new(id, ahb, (out_w, out_h), ahb_ready_fd),
                    fence_waited: false,
                });
                self.last_ahb_snapshot = Some((image, out_w, out_h));
            }
            #[cfg(unix)]
            CopyXfbTarget::Dmabuf { id, buf, fd } => {
                self.staged_readback = None;
                self.staged_dmabuf = Some(StagedDmabuf {
                    slot_idx,
                    frame: DmabufFrame {
                        id,
                        fd,
                        size: (out_w, out_h),
                        offset: 0,
                        stride: out_w * 4,
                    },
                    fence_waited: false,
                });
                self.last_dmabuf_snapshot = Some((buf, out_w, out_h));
            }
            CopyXfbTarget::Readback => {
                self.staged_readback = Some(StagedReadback {
                    slot_idx,
                    width: out_w,
                    height: out_h,
                    force_opaque: rb_force_opaque,
                    fence_waited: false,
                });
            }
            CopyXfbTarget::Snapshot => {
                self.staged_readback = None;
            }
        }
        self.slots[slot_idx].attached_batch = Some(batch);
        None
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
        let slot_idx = self.next_slot_ready()?;
        self.staged_readback = None;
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
        let (w, h, force_opaque) = if self.is_direct_bob() {
            let rb_handle = self.slots[slot_idx].readback_buf.handle;
            let snap_handle = self.xfb_snapshot_buf.handle;
            let (dw, dh) = self.record_direct_efb_to_buffers(
                cmd,
                src_left,
                src_top,
                src_width,
                src_height,
                &[rb_handle, snap_handle],
            );
            let fo = !self.efb_alpha_opaque;
            self.xfb_snapshot_dims = (dw, dh);
            self.xfb_snapshot_force_opaque = fo;
            self.has_xfb_snapshot = true;
            (dw, dh, fo)
        } else {
            let (pw, ph, final_buf) = self.record_postprocess_copy(
                slot_idx, src_left, src_top, src_width, src_height, odd_field, true,
            );
            let copy_rb = vk::BufferCopy {
                src_offset: 0,
                dst_offset: 0,
                size: (pw as u64) * (ph as u64) * 4,
            };
            // SAFETY: Copying post-processed RGBA pixels into the slot's host-visible readback buffer.
            unsafe {
                self.ctx.device.cmd_copy_buffer(
                    cmd,
                    final_buf,
                    self.slots[slot_idx].readback_buf.handle,
                    &[copy_rb],
                );
            }
            (pw, ph, false)
        };

        self.record_post_clear(cmd, post_clear);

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

        let byte_len = (w as usize) * (h as usize) * 4;
        if let Some(mapped) = self.slots[slot_idx].readback_buf.as_slice() {
            copy_readback_bytes(&mut out_buf, mapped, byte_len, force_opaque);
        } else {
            out_buf.resize(byte_len, 0);
        }
        Ok((w, h, out_buf))
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_sync_efb_rect(
        &mut self,
        batch: &GxFrameBatch,
        src_left: u16,
        src_top: u16,
        src_width: u16,
        src_height: u16,
        is_depth: bool,
        post_clear: Option<EfbClearCmd>,
    ) -> Result<Vec<u8>, String> {
        let scale = self.config.render_scale.clamp(1, 8);
        let req_w = u32::from(src_width).clamp(1, u32::from(EFB_WIDTH));
        let req_h = u32::from(src_height).clamp(1, u32::from(EFB_HEIGHT));
        let sx = (u32::from(src_left) * scale).min(self.efb_color.width.saturating_sub(1));
        let sy = (u32::from(src_top) * scale).min(self.efb_color.height.saturating_sub(1));
        let sw = (req_w * scale).clamp(1, self.efb_color.width - sx);
        let sh = (req_h * scale).clamp(1, self.efb_color.height - sy);

        let slot_idx = self.next_slot_ready()?;
        if self.staged_readback.as_ref().is_some_and(|st| st.slot_idx == slot_idx) {
            self.staged_readback = None;
        }
        let cmd = self.slots[slot_idx].cmd;
        let fence = self.slots[slot_idx].fence;
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: `cmd` is idle after `next_slot_ready` waited on `fence`.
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

        if !batch.is_empty() {
            self.record_batch_ops(slot_idx, batch)?;
        }

        if is_depth {
            self.ctx.transition_image(
                cmd,
                &mut self.efb_depth,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                vk::AccessFlags::TRANSFER_READ,
                vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
                vk::PipelineStageFlags::TRANSFER,
            );
            let region = vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::DEPTH,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_offset(vk::Offset3D { x: sx as i32, y: sy as i32, z: 0 })
                .image_extent(vk::Extent3D { width: sw, height: sh, depth: 1 });
            // SAFETY: `efb_depth` is in `TRANSFER_SRC_OPTIMAL` and `readback_buf` fits `sw * sh * 4`.
            unsafe {
                self.ctx.device.cmd_copy_image_to_buffer(
                    cmd,
                    self.efb_depth.handle,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    self.slots[slot_idx].readback_buf.handle,
                    &[region],
                );
            }
            self.ctx.transition_image(
                cmd,
                &mut self.efb_depth,
                vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                vk::AccessFlags::TRANSFER_READ,
                vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS,
            );
        } else {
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
                .image_offset(vk::Offset3D { x: sx as i32, y: sy as i32, z: 0 })
                .image_extent(vk::Extent3D { width: sw, height: sh, depth: 1 });
            // SAFETY: `efb_color` is in `TRANSFER_SRC_OPTIMAL` and `readback_buf` fits `sw * sh * 4`.
            unsafe {
                self.ctx.device.cmd_copy_image_to_buffer(
                    cmd,
                    self.efb_color.handle,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    self.slots[slot_idx].readback_buf.handle,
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
        }

        self.record_post_clear(cmd, post_clear);

        // SAFETY: Ending command buffer, submitting, and waiting for host readback completion.
        unsafe {
            self.ctx
                .device
                .end_command_buffer(cmd)
                .map_err(|e| format!("end_command_buffer(sync_efb) failed: {e}"))?;
            let submit = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd));
            self.ctx
                .device
                .queue_submit(self.ctx.queue, &[submit], fence)
                .map_err(|e| format!("queue_submit(sync_efb) failed: {e}"))?;
            self.ctx
                .device
                .wait_for_fences(&[fence], true, u64::MAX)
                .map_err(|e| format!("wait_for_fences(sync_efb) failed: {e}"))?;
        }

        let out_bytes = (req_w as usize) * (req_h as usize) * 4;
        let mut out = vec![0u8; out_bytes];
        if let Some(mapped) = self.slots[slot_idx].readback_buf.as_slice() {
            if scale == 1 && sw == req_w && sh == req_h {
                let n = out.len().min(mapped.len());
                out[..n].copy_from_slice(&mapped[..n]);
            } else {
                let half = scale / 2;
                for y in 0..req_h {
                    let src_y = (y * scale + half).min(sh - 1);
                    for x in 0..req_w {
                        let src_x = (x * scale + half).min(sw - 1);
                        let src_off = ((src_y * sw + src_x) as usize) * 4;
                        let dst_off = ((y * req_w + x) as usize) * 4;
                        if src_off + 4 <= mapped.len() {
                            out[dst_off..dst_off + 4]
                                .copy_from_slice(&mapped[src_off..src_off + 4]);
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    fn execute_readback_snapshot(&mut self, mut out_buf: Vec<u8>) -> ReadbackResult {
        if let Some((vi_addr, vi_stride, dst_w, dst_h, strips)) = self.collect_matching_xfb_strips()
        {
            let byte_len = (dst_w as usize) * (dst_h as usize) * 4;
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
            let rb_handle = self.slots[slot_idx].readback_buf.handle;
            self.record_stitch_xfb_to_buffer(
                cmd, rb_handle, vi_addr, vi_stride, dst_w, dst_h, &strips,
            );
            // SAFETY: Submitting stitched XFB readback and waiting for completion.
            unsafe {
                self.ctx
                    .device
                    .end_command_buffer(cmd)
                    .map_err(|e| format!("end_command_buffer(stitch) failed: {e}"))?;
                let submit = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd));
                self.ctx
                    .device
                    .queue_submit(self.ctx.queue, &[submit], fence)
                    .map_err(|e| format!("queue_submit(stitch) failed: {e}"))?;
                self.ctx
                    .device
                    .wait_for_fences(&[fence], true, u64::MAX)
                    .map_err(|e| format!("wait_for_fences(stitch) failed: {e}"))?;
            }
            self.xfb_snapshot_dims = (dst_w, dst_h);
            if let Some(mapped) = self.slots[slot_idx].readback_buf.as_slice() {
                copy_readback_bytes(&mut out_buf, mapped, byte_len, false);
            } else {
                out_buf.resize(byte_len, 0);
            }
            return Ok((dst_w, dst_h, out_buf));
        }

        if let Some(ref mut st) = self.staged_readback {
            let st_slot = st.slot_idx;
            if !st.fence_waited {
                let fence = self.slots[st_slot].fence;
                // SAFETY: Waiting on the async submission that already copied into `readback_buf`.
                unsafe {
                    self.ctx
                        .device
                        .wait_for_fences(&[fence], true, u64::MAX)
                        .map_err(|e| format!("wait_for_fences(staged snapshot) failed: {e}"))?;
                }
                st.fence_waited = true;
            }
            let (slot_idx, w, h, force_opaque) =
                (st.slot_idx, st.width, st.height, st.force_opaque);
            self.harvest_slot_efb_ram(slot_idx);
            let byte_len = (w as usize) * (h as usize) * 4;
            if let Some(mapped) = self.slots[slot_idx].readback_buf.as_slice() {
                copy_readback_bytes(&mut out_buf, mapped, byte_len, force_opaque);
            } else {
                out_buf.resize(byte_len, 0);
            }
            return Ok((w, h, out_buf));
        }

        if self.has_xfb_snapshot {
            let (w, h) = self.xfb_snapshot_dims;
            let force_opaque = self.xfb_snapshot_force_opaque;
            let byte_len = (w as usize) * (h as usize) * 4;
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
            buf_barrier(
                &self.ctx,
                cmd,
                self.xfb_snapshot_buf.handle,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::TRANSFER_READ,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
            );
            let copy_rb = vk::BufferCopy { src_offset: 0, dst_offset: 0, size: byte_len as u64 };
            // SAFETY: Copying preserved GPU XFB snapshot into host readback buffer.
            unsafe {
                self.ctx.device.cmd_copy_buffer(
                    cmd,
                    self.xfb_snapshot_buf.handle,
                    self.slots[slot_idx].readback_buf.handle,
                    &[copy_rb],
                );
                self.ctx
                    .device
                    .end_command_buffer(cmd)
                    .map_err(|e| format!("end_command_buffer failed: {e}"))?;
                let submit = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd));
                self.ctx
                    .device
                    .queue_submit(self.ctx.queue, &[submit], fence)
                    .map_err(|e| format!("queue_submit(snapshot) failed: {e}"))?;
                self.ctx
                    .device
                    .wait_for_fences(&[fence], true, u64::MAX)
                    .map_err(|e| format!("wait_for_fences(snapshot) failed: {e}"))?;
            }
            if let Some(mapped) = self.slots[slot_idx].readback_buf.as_slice() {
                copy_readback_bytes(&mut out_buf, mapped, byte_len, force_opaque);
            } else {
                out_buf.resize(byte_len, 0);
            }
            return Ok((w, h, out_buf));
        }

        #[cfg(target_os = "macos")]
        if let Some((img, w, h)) = self.last_iosurface_snapshot {
            if let Some(ref mut st) = self.staged_iosurface
                && !st.fence_waited
            {
                let fence = self.slots[st.slot_idx].fence;
                // SAFETY: Wait for the staged IOSurface write to finish before reading back.
                unsafe {
                    self.ctx
                        .device
                        .wait_for_fences(&[fence], true, u64::MAX)
                        .map_err(|e| format!("wait_for_fences(iosurface readback) failed: {e}"))?;
                }
                st.fence_waited = true;
            }
            let byte_len = (w as usize) * (h as usize) * 4;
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
            self.ctx.transition_raw_image(
                cmd,
                img,
                vk::ImageLayout::GENERAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::AccessFlags::MEMORY_READ | vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::TRANSFER_READ,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::TRANSFER,
            );
            let region = vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D { width: w, height: h, depth: 1 });
            // SAFETY: `img` is in `TRANSFER_SRC_OPTIMAL` and `readback_buf` fits `w * h * 4`.
            unsafe {
                self.ctx.device.cmd_copy_image_to_buffer(
                    cmd,
                    img,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    self.slots[slot_idx].readback_buf.handle,
                    &[region],
                );
            }
            self.ctx.transition_raw_image(
                cmd,
                img,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::ImageLayout::GENERAL,
                vk::AccessFlags::TRANSFER_READ,
                vk::AccessFlags::MEMORY_READ,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::ALL_COMMANDS,
            );
            // SAFETY: Submitting readback copy and waiting for completion.
            unsafe {
                self.ctx
                    .device
                    .end_command_buffer(cmd)
                    .map_err(|e| format!("end_command_buffer failed: {e}"))?;
                let submit = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd));
                self.ctx
                    .device
                    .queue_submit(self.ctx.queue, &[submit], fence)
                    .map_err(|e| format!("queue_submit(iosurface snapshot) failed: {e}"))?;
                self.ctx
                    .device
                    .wait_for_fences(&[fence], true, u64::MAX)
                    .map_err(|e| format!("wait_for_fences(iosurface snapshot) failed: {e}"))?;
            }
            if let Some(mapped) = self.slots[slot_idx].readback_buf.as_slice() {
                copy_readback_bytes(&mut out_buf, mapped, byte_len, true);
            } else {
                out_buf.resize(byte_len, 0);
            }
            return Ok((w, h, out_buf));
        }

        #[cfg(target_os = "android")]
        if let Some((img, w, h)) = self.last_ahb_snapshot {
            if let Some(ref mut st) = self.staged_ahb
                && !st.fence_waited
            {
                let fence = self.slots[st.slot_idx].fence;
                // SAFETY: Wait for the staged AHB write to finish before reading back.
                unsafe {
                    self.ctx
                        .device
                        .wait_for_fences(&[fence], true, u64::MAX)
                        .map_err(|e| format!("wait_for_fences(ahb readback) failed: {e}"))?;
                }
                st.fence_waited = true;
            }
            let byte_len = (w as usize) * (h as usize) * 4;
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
            // Keep `img` in `GENERAL` layout to avoid layout hazards with concurrent GLES sampling.
            self.ctx.transition_raw_image(
                cmd,
                img,
                vk::ImageLayout::GENERAL,
                vk::ImageLayout::GENERAL,
                vk::AccessFlags::MEMORY_READ | vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::TRANSFER_READ,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::TRANSFER,
            );
            let region = vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D { width: w, height: h, depth: 1 });
            // SAFETY: `img` is in `GENERAL` layout (valid `srcImageLayout`) and `readback_buf` fits `w * h * 4`.
            unsafe {
                self.ctx.device.cmd_copy_image_to_buffer(
                    cmd,
                    img,
                    vk::ImageLayout::GENERAL,
                    self.slots[slot_idx].readback_buf.handle,
                    &[region],
                );
            }
            // SAFETY: Submitting readback copy and waiting for completion.
            unsafe {
                self.ctx
                    .device
                    .end_command_buffer(cmd)
                    .map_err(|e| format!("end_command_buffer failed: {e}"))?;
                let submit = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd));
                self.ctx
                    .device
                    .queue_submit(self.ctx.queue, &[submit], fence)
                    .map_err(|e| format!("queue_submit(ahb snapshot) failed: {e}"))?;
                self.ctx
                    .device
                    .wait_for_fences(&[fence], true, u64::MAX)
                    .map_err(|e| format!("wait_for_fences(ahb snapshot) failed: {e}"))?;
            }
            if let Some(mapped) = self.slots[slot_idx].readback_buf.as_slice() {
                copy_readback_bytes(&mut out_buf, mapped, byte_len, true);
            } else {
                out_buf.resize(byte_len, 0);
            }
            return Ok((w, h, out_buf));
        }

        #[cfg(unix)]
        if let Some((buf, w, h)) = self.last_dmabuf_snapshot {
            if let Some(ref mut st) = self.staged_dmabuf
                && !st.fence_waited
            {
                let fence = self.slots[st.slot_idx].fence;
                // SAFETY: Wait for the staged DMA-BUF write to finish before reading back.
                unsafe {
                    self.ctx
                        .device
                        .wait_for_fences(&[fence], true, u64::MAX)
                        .map_err(|e| format!("wait_for_fences(dmabuf readback) failed: {e}"))?;
                }
                st.fence_waited = true;
            }
            let byte_len = (w as usize) * (h as usize) * 4;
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
            buf_barrier(
                &self.ctx,
                cmd,
                buf,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::TRANSFER_READ,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
            );
            let copy_rb = vk::BufferCopy { src_offset: 0, dst_offset: 0, size: byte_len as u64 };
            // SAFETY: Copying last presented DMA-BUF frame into host readback buffer.
            unsafe {
                self.ctx.device.cmd_copy_buffer(
                    cmd,
                    buf,
                    self.slots[slot_idx].readback_buf.handle,
                    &[copy_rb],
                );
                self.ctx
                    .device
                    .end_command_buffer(cmd)
                    .map_err(|e| format!("end_command_buffer failed: {e}"))?;
                let submit = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd));
                self.ctx
                    .device
                    .queue_submit(self.ctx.queue, &[submit], fence)
                    .map_err(|e| format!("queue_submit(dmabuf snapshot) failed: {e}"))?;
                self.ctx
                    .device
                    .wait_for_fences(&[fence], true, u64::MAX)
                    .map_err(|e| format!("wait_for_fences(dmabuf snapshot) failed: {e}"))?;
            }
            if let Some(mapped) = self.slots[slot_idx].readback_buf.as_slice() {
                copy_readback_bytes(&mut out_buf, mapped, byte_len, true);
            } else {
                out_buf.resize(byte_len, 0);
            }
            return Ok((w, h, out_buf));
        }

        let (w, h) = self.xfb_snapshot_dims;
        out_buf.resize((w as usize) * (h as usize) * 4, 0);
        Ok((w, h, out_buf))
    }

    #[cfg(all(test, unix))]
    fn execute_readback_shared_slot(&mut self, id: u32, width: u32, height: u32) -> ReadbackResult {
        let src_buf = self
            .shared_ring
            .buffer_for_id(id)
            .ok_or_else(|| format!("shared ring slot {id} not found"))?;
        let byte_len = (width as usize) * (height as usize) * 4;
        let slot_idx = self.next_slot_ready()?;
        let cmd = self.slots[slot_idx].cmd;
        let fence = self.slots[slot_idx].fence;
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: `cmd` is idle after fence wait and `src_buf` holds `byte_len` RGBA bytes.
        unsafe {
            self.ctx
                .device
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .map_err(|e| format!("reset_command_buffer failed: {e}"))?;
            self.ctx
                .device
                .begin_command_buffer(cmd, &begin)
                .map_err(|e| format!("begin_command_buffer failed: {e}"))?;
            buf_barrier(
                &self.ctx,
                cmd,
                src_buf,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::TRANSFER_READ,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
            );
            let copy_rb = vk::BufferCopy { src_offset: 0, dst_offset: 0, size: byte_len as u64 };
            self.ctx.device.cmd_copy_buffer(
                cmd,
                src_buf,
                self.slots[slot_idx].readback_buf.handle,
                &[copy_rb],
            );
            self.ctx
                .device
                .end_command_buffer(cmd)
                .map_err(|e| format!("end_command_buffer failed: {e}"))?;
            let submit = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd));
            self.ctx
                .device
                .queue_submit(self.ctx.queue, &[submit], fence)
                .map_err(|e| format!("queue_submit(readback_shared) failed: {e}"))?;
            self.ctx
                .device
                .wait_for_fences(&[fence], true, u64::MAX)
                .map_err(|e| format!("wait_for_fences(readback_shared) failed: {e}"))?;
        }
        let mut out_buf = Vec::new();
        if let Some(mapped) = self.slots[slot_idx].readback_buf.as_slice() {
            copy_readback_bytes(&mut out_buf, mapped, byte_len, false);
        } else {
            out_buf.resize(byte_len, 0);
        }
        Ok((width, height, out_buf))
    }

    #[cfg(unix)]
    fn execute_present_shared(
        &mut self,
        batch: GxFrameBatch,
        src_left: u16,
        src_top: u16,
        src_width: u16,
        src_height: u16,
        odd_field: bool,
    ) -> (Result<Option<SharedPresent>, String>, Option<GxFrameBatch>) {
        if !self.ctx.supports_sharing {
            return (
                Err("Unix external-memory sharing not supported on this GPU".into()),
                Some(batch),
            );
        }
        // Always present the completed XFB snapshot when one exists, even if the next
        // frame has already queued trailing draws in `batch`. Submit those draws separately
        // via `submit_draws_only` after signaling `ready_sem` so the compositor never waits
        // on next-frame work and never displays a half-drawn working EFB.
        let had_batch = !batch.is_empty();
        let stitched = self.collect_matching_xfb_strips();
        let use_snapshot = stitched.is_none() && self.has_xfb_snapshot;
        let staged_rb = if stitched.is_none() && !use_snapshot {
            self.staged_readback.as_ref().map(|st| (st.slot_idx, st.width, st.height))
        } else {
            None
        };
        let scale = self.config.render_scale.clamp(1, 8);
        let (target_w, target_h) = if let Some((_, _, dw, dh, _)) = stitched {
            (dw, dh)
        } else if use_snapshot {
            self.xfb_snapshot_dims
        } else if let Some((_, rw, rh)) = staged_rb {
            (rw, rh)
        } else {
            (u32::from(src_width) * scale, u32::from(src_height) * scale)
        };
        let needed = (target_w as u64) * (target_h as u64) * 4;
        let new_buffers = match self.shared_ring.ensure_capacity(&self.ctx, needed) {
            Ok(nb) => nb,
            Err(e) => return (Err(e), Some(batch)),
        };
        let Some((id, dst_buf, _cap, wait_sem, ready_sem)) = self.shared_ring.acquire_free_slot()
        else {
            return (Ok(None), Some(batch));
        };

        let slot_idx = match self.next_slot_ready() {
            Ok(i) => i,
            Err(e) => return (Err(e), Some(batch)),
        };
        let cmd = self.slots[slot_idx].cmd;
        let fence = self.slots[slot_idx].fence;
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: `cmd` is idle after fence wait.
        if let Err(e) = unsafe {
            self.ctx
                .device
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .map_err(|e| format!("reset_command_buffer failed: {e}"))
                .and_then(|()| {
                    self.ctx
                        .device
                        .begin_command_buffer(cmd, &begin)
                        .map_err(|e| format!("begin_command_buffer failed: {e}"))
                })
        } {
            return (Err(e), Some(batch));
        }

        let used_existing_src = stitched.is_some() || use_snapshot || staged_rb.is_some();
        let (out_w, out_h, direct_copied) =
            if let Some((vi_addr, vi_stride, dw, dh, ref strips)) = stitched {
                self.record_stitch_xfb_to_buffer(cmd, dst_buf, vi_addr, vi_stride, dw, dh, strips);
                self.xfb_snapshot_dims = (dw, dh);
                (dw, dh, true)
            } else if use_snapshot {
                buf_barrier(
                    &self.ctx,
                    cmd,
                    self.xfb_snapshot_buf.handle,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::TRANSFER_READ,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::TRANSFER,
                );
                let copy_reg = vk::BufferCopy {
                    src_offset: 0,
                    dst_offset: 0,
                    size: (target_w as u64) * (target_h as u64) * 4,
                };
                // SAFETY: Copying RGBA snapshot directly into the exported external-memory ring slot.
                unsafe {
                    self.ctx.device.cmd_copy_buffer(
                        cmd,
                        self.xfb_snapshot_buf.handle,
                        dst_buf,
                        &[copy_reg],
                    );
                }
                (target_w, target_h, true)
            } else if let Some((rb_slot, rw, rh)) = staged_rb {
                let src_rb = self.slots[rb_slot].readback_buf.handle;
                buf_barrier(
                    &self.ctx,
                    cmd,
                    src_rb,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::TRANSFER_READ,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::TRANSFER,
                );
                let copy_reg = vk::BufferCopy {
                    src_offset: 0,
                    dst_offset: 0,
                    size: (rw as u64) * (rh as u64) * 4,
                };
                // SAFETY: Copying Frame 1 staged readback buffer into the exported ring slot.
                unsafe {
                    self.ctx.device.cmd_copy_buffer(cmd, src_rb, dst_buf, &[copy_reg]);
                }
                (rw, rh, true)
            } else {
                if let Err(e) = self.record_batch_ops(slot_idx, &batch) {
                    return (Err(e), Some(batch));
                }
                if self.is_direct_bob() {
                    let (dw, dh) = self.record_direct_efb_to_buffers(
                        cmd,
                        src_left,
                        src_top,
                        src_width,
                        src_height,
                        &[dst_buf],
                    );
                    (dw, dh, true)
                } else {
                    let (pw, ph, final_buf) = self.record_postprocess_copy(
                        slot_idx, src_left, src_top, src_width, src_height, odd_field, false,
                    );
                    let copy_reg = vk::BufferCopy {
                        src_offset: 0,
                        dst_offset: 0,
                        size: (pw as u64) * (ph as u64) * 4,
                    };
                    // SAFETY: Copying RGBA output directly into the exported external-memory ring slot.
                    unsafe {
                        self.ctx.device.cmd_copy_buffer(cmd, final_buf, dst_buf, &[copy_reg]);
                    }
                    (pw, ph, true)
                }
            };
        let _ = direct_copied;

        // SAFETY: Ending command buffer before semaphore-synchronized submit.
        if let Err(e) = unsafe {
            self.ctx
                .device
                .end_command_buffer(cmd)
                .map_err(|e| format!("end_command_buffer failed: {e}"))
        } {
            return (Err(e), Some(batch));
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
        if let Err(e) = unsafe {
            self.ctx
                .device
                .queue_submit(self.ctx.queue, &[submit], fence)
                .map_err(|e| format!("queue_submit(shared) failed: {e}"))
        } {
            return (Err(e), Some(batch));
        }

        let unattached = if used_existing_src {
            if had_batch { self.submit_draws_only(batch) } else { Some(batch) }
        } else {
            self.slots[slot_idx].attached_batch = Some(batch);
            None
        };

        (
            Ok(Some(SharedPresent {
                new_buffers,
                frame: SharedFrame { id, size: (out_w, out_h), offset: 0, stride: out_w * 4 },
            })),
            unattached,
        )
    }

    #[cfg(unix)]
    fn execute_present_dmabuf(
        &mut self,
        batch: GxFrameBatch,
        src_left: u16,
        src_top: u16,
        src_width: u16,
        src_height: u16,
        odd_field: bool,
    ) -> (Result<Option<DmabufFrame>, String>, Option<GxFrameBatch>) {
        if !self.ctx.supports_dmabuf {
            return (Err("Linux DMA-BUF export not supported on this GPU".into()), Some(batch));
        }
        self.dmabuf_active = true;

        // Pipelined fast path: `CopyXfbGpuOnly` already copied the finished frame directly
        // into a DMA-BUF ring slot on the GPU while CPU/DSP ran. Wait on its fence, then
        // flush any trailing next-frame draws into the working EFB separately.
        if let Some(st) = self.staged_dmabuf.take() {
            if !st.fence_waited {
                let fence = self.slots[st.slot_idx].fence;
                // SAFETY: Waiting on the already-in-flight GPU submission for this DMA-BUF slot.
                if let Err(e) = unsafe {
                    self.ctx
                        .device
                        .wait_for_fences(&[fence], true, u64::MAX)
                        .map_err(|e| format!("wait_for_fences(staged dmabuf) failed: {e}"))
                } {
                    self.dmabuf_ring.mark_released(st.frame.id);
                    return (Err(e), Some(batch));
                }
            }
            self.harvest_slot_efb_ram(st.slot_idx);
            let unattached =
                if batch.is_empty() { Some(batch) } else { self.submit_draws_only(batch) };
            return (Ok(Some(st.frame)), unattached);
        }

        // Duplicate / 30 FPS even vblank or static frame: no new XFB copy occurred since the
        // last presented frame. Copy the last completed DMA-BUF frame into the next free ring
        // slot so 60 Hz streaming hosts keep rotating cleanly without ever exposing a half-drawn
        // EFB, while still flushing any partial next-frame draws in `batch`.
        let stitched = self.collect_matching_xfb_strips();
        if stitched.is_none()
            && let Some((prev_buf, prev_w, prev_h)) = self.last_dmabuf_snapshot
            && !self.has_xfb_snapshot
            && self.staged_readback.is_none()
        {
            let Some((id, dst_buf, _cap, fd)) = self.dmabuf_ring.acquire_free_slot() else {
                let unattached =
                    if batch.is_empty() { Some(batch) } else { self.submit_draws_only(batch) };
                return (Ok(None), unattached);
            };
            if dst_buf != prev_buf || !batch.is_empty() {
                let slot_idx = match self.next_slot_ready() {
                    Ok(i) => i,
                    Err(e) => {
                        self.dmabuf_ring.mark_released(id);
                        return (Err(e), Some(batch));
                    }
                };
                let cmd = self.slots[slot_idx].cmd;
                let fence = self.slots[slot_idx].fence;
                let begin = vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
                // SAFETY: `cmd` is idle after fence wait.
                if let Err(e) = unsafe {
                    self.ctx
                        .device
                        .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                        .map_err(|e| format!("reset_command_buffer failed: {e}"))
                        .and_then(|()| {
                            self.ctx
                                .device
                                .begin_command_buffer(cmd, &begin)
                                .map_err(|e| format!("begin_command_buffer failed: {e}"))
                        })
                } {
                    self.dmabuf_ring.mark_released(id);
                    return (Err(e), Some(batch));
                }
                if !batch.is_empty()
                    && let Err(e) = self.record_batch_ops(slot_idx, &batch)
                {
                    self.dmabuf_ring.mark_released(id);
                    return (Err(e), Some(batch));
                }
                if dst_buf != prev_buf {
                    buf_barrier(
                        &self.ctx,
                        cmd,
                        prev_buf,
                        vk::AccessFlags::TRANSFER_WRITE,
                        vk::AccessFlags::TRANSFER_READ,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::TRANSFER,
                    );
                    let copy_reg = vk::BufferCopy {
                        src_offset: 0,
                        dst_offset: 0,
                        size: (prev_w as u64) * (prev_h as u64) * 4,
                    };
                    // SAFETY: Copying previous completed DMA-BUF slot into the next distinct ring slot.
                    unsafe {
                        self.ctx.device.cmd_copy_buffer(cmd, prev_buf, dst_buf, &[copy_reg]);
                    }
                }
                // SAFETY: Submitting repeat-frame copy and waiting for completion.
                if let Err(e) = unsafe {
                    self.ctx
                        .device
                        .end_command_buffer(cmd)
                        .map_err(|e| format!("end_command_buffer failed: {e}"))
                        .and_then(|()| {
                            let submit = vk::SubmitInfo::default()
                                .command_buffers(std::slice::from_ref(&cmd));
                            self.ctx
                                .device
                                .queue_submit(self.ctx.queue, &[submit], fence)
                                .map_err(|e| format!("queue_submit(dmabuf repeat) failed: {e}"))
                        })
                        .and_then(|()| {
                            self.ctx
                                .device
                                .wait_for_fences(&[fence], true, u64::MAX)
                                .map_err(|e| format!("wait_for_fences(dmabuf repeat) failed: {e}"))
                        })
                } {
                    self.dmabuf_ring.mark_released(id);
                    return (Err(e), Some(batch));
                }
            }
            self.last_dmabuf_snapshot = Some((dst_buf, prev_w, prev_h));
            return (
                Ok(Some(DmabufFrame {
                    id,
                    fd,
                    size: (prev_w, prev_h),
                    offset: 0,
                    stride: prev_w * 4,
                })),
                Some(batch),
            );
        }

        let had_batch = !batch.is_empty();
        let use_snapshot = stitched.is_none() && self.has_xfb_snapshot;
        let staged_rb = if stitched.is_none() && !use_snapshot {
            self.staged_readback.as_ref().map(|st| (st.slot_idx, st.width, st.height))
        } else {
            None
        };
        let scale = self.config.render_scale.clamp(1, 8);
        let (target_w, target_h) = if let Some((_, _, dw, dh, _)) = stitched {
            (dw, dh)
        } else if use_snapshot {
            self.xfb_snapshot_dims
        } else if let Some((_, rw, rh)) = staged_rb {
            (rw, rh)
        } else {
            (u32::from(src_width) * scale, u32::from(src_height) * scale)
        };
        let needed = (target_w as u64) * (target_h as u64) * 4;
        if !self.dmabuf_ring.has_capacity(needed) {
            self.discard_staged_dmabuf();
            self.last_dmabuf_snapshot = None;
            if let Err(e) = self.dmabuf_ring.ensure_capacity(&self.ctx, needed) {
                return (Err(e), Some(batch));
            }
        }
        let Some((id, dst_buf, _cap, fd)) = self.dmabuf_ring.acquire_free_slot() else {
            return (Ok(None), Some(batch));
        };

        let slot_idx = match self.next_slot_ready() {
            Ok(i) => i,
            Err(e) => {
                self.dmabuf_ring.mark_released(id);
                return (Err(e), Some(batch));
            }
        };
        let cmd = self.slots[slot_idx].cmd;
        let fence = self.slots[slot_idx].fence;
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: `cmd` is idle after fence wait.
        if let Err(e) = unsafe {
            self.ctx
                .device
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .map_err(|e| format!("reset_command_buffer failed: {e}"))
                .and_then(|()| {
                    self.ctx
                        .device
                        .begin_command_buffer(cmd, &begin)
                        .map_err(|e| format!("begin_command_buffer failed: {e}"))
                })
        } {
            self.dmabuf_ring.mark_released(id);
            return (Err(e), Some(batch));
        }

        let (out_w, out_h) = if let Some((vi_addr, vi_stride, dw, dh, ref strips)) = stitched {
            self.record_stitch_xfb_to_buffer(cmd, dst_buf, vi_addr, vi_stride, dw, dh, strips);
            self.xfb_snapshot_dims = (dw, dh);
            if had_batch && let Err(e) = self.record_batch_ops(slot_idx, &batch) {
                self.dmabuf_ring.mark_released(id);
                return (Err(e), Some(batch));
            }
            (dw, dh)
        } else if use_snapshot {
            buf_barrier(
                &self.ctx,
                cmd,
                self.xfb_snapshot_buf.handle,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::TRANSFER_READ,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
            );
            let copy_reg = vk::BufferCopy {
                src_offset: 0,
                dst_offset: 0,
                size: (target_w as u64) * (target_h as u64) * 4,
            };
            // SAFETY: Copying RGBA snapshot directly into the exported DMA-BUF slot.
            unsafe {
                self.ctx.device.cmd_copy_buffer(
                    cmd,
                    self.xfb_snapshot_buf.handle,
                    dst_buf,
                    &[copy_reg],
                );
            }
            if had_batch && let Err(e) = self.record_batch_ops(slot_idx, &batch) {
                self.dmabuf_ring.mark_released(id);
                return (Err(e), Some(batch));
            }
            (target_w, target_h)
        } else if let Some((rb_slot, rw, rh)) = staged_rb {
            let src_rb = self.slots[rb_slot].readback_buf.handle;
            buf_barrier(
                &self.ctx,
                cmd,
                src_rb,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::TRANSFER_READ,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
            );
            let copy_reg = vk::BufferCopy {
                src_offset: 0,
                dst_offset: 0,
                size: (rw as u64) * (rh as u64) * 4,
            };
            // SAFETY: Copying Frame 1 staged readback buffer into the exported DMA-BUF slot.
            unsafe {
                self.ctx.device.cmd_copy_buffer(cmd, src_rb, dst_buf, &[copy_reg]);
            }
            if had_batch && let Err(e) = self.record_batch_ops(slot_idx, &batch) {
                self.dmabuf_ring.mark_released(id);
                return (Err(e), Some(batch));
            }
            (rw, rh)
        } else {
            if let Err(e) = self.record_batch_ops(slot_idx, &batch) {
                self.dmabuf_ring.mark_released(id);
                return (Err(e), Some(batch));
            }
            if self.is_direct_bob() {
                self.record_direct_efb_to_buffers(
                    cmd,
                    src_left,
                    src_top,
                    src_width,
                    src_height,
                    &[dst_buf],
                )
            } else {
                let (pw, ph, final_buf) = self.record_postprocess_copy(
                    slot_idx, src_left, src_top, src_width, src_height, odd_field, false,
                );
                let copy_reg = vk::BufferCopy {
                    src_offset: 0,
                    dst_offset: 0,
                    size: (pw as u64) * (ph as u64) * 4,
                };
                // SAFETY: Copying RGBA output directly into the exported DMA-BUF slot.
                unsafe {
                    self.ctx.device.cmd_copy_buffer(cmd, final_buf, dst_buf, &[copy_reg]);
                }
                (pw, ph)
            }
        };

        // SAFETY: Submitting command buffer and waiting for completion.
        if let Err(e) = unsafe {
            self.ctx
                .device
                .end_command_buffer(cmd)
                .map_err(|e| format!("end_command_buffer failed: {e}"))
                .and_then(|()| {
                    let submit =
                        vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd));
                    self.ctx
                        .device
                        .queue_submit(self.ctx.queue, &[submit], fence)
                        .map_err(|e| format!("queue_submit(dmabuf) failed: {e}"))
                })
                .and_then(|()| {
                    self.ctx
                        .device
                        .wait_for_fences(&[fence], true, u64::MAX)
                        .map_err(|e| format!("wait_for_fences(dmabuf) failed: {e}"))
                })
        } {
            self.dmabuf_ring.mark_released(id);
            return (Err(e), Some(batch));
        }

        self.has_xfb_snapshot = false;
        self.staged_readback = None;
        self.last_dmabuf_snapshot = Some((dst_buf, out_w, out_h));
        (
            Ok(Some(DmabufFrame { id, fd, size: (out_w, out_h), offset: 0, stride: out_w * 4 })),
            Some(batch),
        )
    }

    #[cfg(target_os = "macos")]
    fn execute_present_iosurface(
        &mut self,
        batch: GxFrameBatch,
        src_left: u16,
        src_top: u16,
        src_width: u16,
        src_height: u16,
        odd_field: bool,
    ) -> (Result<Option<IosurfaceFrame>, String>, Option<GxFrameBatch>) {
        if !self.ctx.supports_iosurface {
            return (Err("macOS IOSurface export not supported on this GPU".into()), Some(batch));
        }
        self.iosurface_active = true;

        // Pipelined fast path: `CopyXfbGpuOnly` already copied the finished frame directly
        // into an IOSurface-backed `VkImage` on the GPU while CPU/DSP ran. Wait on its fence,
        // then flush any trailing next-frame draws into the working EFB separately.
        if let Some(st) = self.staged_iosurface.take() {
            if !st.fence_waited {
                let fence = self.slots[st.slot_idx].fence;
                // SAFETY: Waiting on the already-in-flight GPU submission for this IOSurface slot.
                if let Err(e) = unsafe {
                    self.ctx
                        .device
                        .wait_for_fences(&[fence], true, u64::MAX)
                        .map_err(|e| format!("wait_for_fences(staged iosurface) failed: {e}"))
                } {
                    self.iosurface_ring.mark_released(st.frame.id);
                    return (Err(e), Some(batch));
                }
            }
            let unattached =
                if batch.is_empty() { Some(batch) } else { self.submit_draws_only(batch) };
            return (Ok(Some(st.frame)), unattached);
        }

        // Duplicate / 30 FPS even vblank or static frame: no new XFB copy occurred since the
        // last presented frame. Copy the last completed IOSurface into the next free ring slot
        // so 60 Hz Metal / streaming hosts keep rotating cleanly without ever exposing a
        // half-drawn EFB, while still flushing any partial next-frame draws in `batch`.
        let stitched = self.collect_matching_xfb_strips();
        if stitched.is_none()
            && let Some((prev_img, prev_w, prev_h)) = self.last_iosurface_snapshot
            && !self.has_xfb_snapshot
            && self.staged_readback.is_none()
        {
            let Some((id, dst_img, old_layout, iosurface, iosurface_id, bytes_per_row)) =
                self.iosurface_ring.acquire_free_slot()
            else {
                let unattached =
                    if batch.is_empty() { Some(batch) } else { self.submit_draws_only(batch) };
                return (Ok(None), unattached);
            };
            if dst_img != prev_img || !batch.is_empty() {
                let slot_idx = match self.next_slot_ready() {
                    Ok(i) => i,
                    Err(e) => {
                        self.iosurface_ring.mark_released(id);
                        return (Err(e), Some(batch));
                    }
                };
                let cmd = self.slots[slot_idx].cmd;
                let fence = self.slots[slot_idx].fence;
                let begin = vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
                // SAFETY: `cmd` is idle after fence wait.
                if let Err(e) = unsafe {
                    self.ctx
                        .device
                        .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                        .map_err(|e| format!("reset_command_buffer failed: {e}"))
                        .and_then(|()| {
                            self.ctx
                                .device
                                .begin_command_buffer(cmd, &begin)
                                .map_err(|e| format!("begin_command_buffer failed: {e}"))
                        })
                } {
                    self.iosurface_ring.mark_released(id);
                    return (Err(e), Some(batch));
                }
                if !batch.is_empty()
                    && let Err(e) = self.record_batch_ops(slot_idx, &batch)
                {
                    self.iosurface_ring.mark_released(id);
                    return (Err(e), Some(batch));
                }
                if dst_img != prev_img {
                    self.ctx.transition_raw_image(
                        cmd,
                        prev_img,
                        vk::ImageLayout::GENERAL,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        vk::AccessFlags::MEMORY_READ | vk::AccessFlags::TRANSFER_WRITE,
                        vk::AccessFlags::TRANSFER_READ,
                        vk::PipelineStageFlags::ALL_COMMANDS,
                        vk::PipelineStageFlags::TRANSFER,
                    );
                    let (dst_src_access, dst_src_stage) =
                        if old_layout == vk::ImageLayout::UNDEFINED {
                            (vk::AccessFlags::empty(), vk::PipelineStageFlags::TOP_OF_PIPE)
                        } else {
                            (
                                vk::AccessFlags::MEMORY_READ | vk::AccessFlags::TRANSFER_WRITE,
                                vk::PipelineStageFlags::ALL_COMMANDS,
                            )
                        };
                    self.ctx.transition_raw_image(
                        cmd,
                        dst_img,
                        old_layout,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        dst_src_access,
                        vk::AccessFlags::TRANSFER_WRITE,
                        dst_src_stage,
                        vk::PipelineStageFlags::TRANSFER,
                    );
                    let region = vk::ImageCopy {
                        src_subresource: vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: 0,
                            base_array_layer: 0,
                            layer_count: 1,
                        },
                        src_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
                        dst_subresource: vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: 0,
                            base_array_layer: 0,
                            layer_count: 1,
                        },
                        dst_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
                        extent: vk::Extent3D { width: prev_w, height: prev_h, depth: 1 },
                    };
                    // SAFETY: Copying previous completed IOSurface image into the next distinct slot.
                    unsafe {
                        self.ctx.device.cmd_copy_image(
                            cmd,
                            prev_img,
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            dst_img,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            &[region],
                        );
                    }
                    self.ctx.transition_raw_image(
                        cmd,
                        prev_img,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        vk::ImageLayout::GENERAL,
                        vk::AccessFlags::TRANSFER_READ,
                        vk::AccessFlags::MEMORY_READ,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::ALL_COMMANDS,
                    );
                    self.ctx.transition_raw_image(
                        cmd,
                        dst_img,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::ImageLayout::GENERAL,
                        vk::AccessFlags::TRANSFER_WRITE,
                        vk::AccessFlags::MEMORY_READ,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::ALL_COMMANDS,
                    );
                }
                // SAFETY: Submitting repeat-frame copy and waiting for completion.
                if let Err(e) = unsafe {
                    self.ctx
                        .device
                        .end_command_buffer(cmd)
                        .map_err(|e| format!("end_command_buffer(iosurface repeat) failed: {e}"))
                        .and_then(|()| {
                            let submit = vk::SubmitInfo::default()
                                .command_buffers(std::slice::from_ref(&cmd));
                            self.ctx
                                .device
                                .queue_submit(self.ctx.queue, &[submit], fence)
                                .map_err(|e| format!("queue_submit(iosurface repeat) failed: {e}"))
                        })
                        .and_then(|()| {
                            self.ctx.device.wait_for_fences(&[fence], true, u64::MAX).map_err(|e| {
                                format!("wait_for_fences(iosurface repeat) failed: {e}")
                            })
                        })
                } {
                    self.iosurface_ring.mark_released(id);
                    return (Err(e), Some(batch));
                }
            }
            self.last_iosurface_snapshot = Some((dst_img, prev_w, prev_h));
            return (
                Ok(Some(IosurfaceFrame {
                    id,
                    iosurface,
                    iosurface_id,
                    size: (prev_w, prev_h),
                    bytes_per_row,
                })),
                Some(batch),
            );
        }

        let had_batch = !batch.is_empty();
        let use_snapshot = stitched.is_none() && self.has_xfb_snapshot;
        let staged_rb = if stitched.is_none() && !use_snapshot {
            self.staged_readback.as_ref().map(|st| (st.slot_idx, st.width, st.height))
        } else {
            None
        };
        let scale = self.config.render_scale.clamp(1, 8);
        let (target_w, target_h) = if let Some((_, _, dw, dh, _)) = stitched {
            (dw, dh)
        } else if use_snapshot {
            self.xfb_snapshot_dims
        } else if let Some((_, rw, rh)) = staged_rb {
            (rw, rh)
        } else {
            (u32::from(src_width) * scale, u32::from(src_height) * scale)
        };
        if !self.iosurface_ring.has_dimensions(target_w, target_h) {
            self.discard_staged_iosurface();
            self.last_iosurface_snapshot = None;
            if let Err(e) = self.iosurface_ring.ensure_dimensions(&self.ctx, target_w, target_h) {
                return (Err(e), Some(batch));
            }
        }
        let Some((id, dst_img, old_layout, iosurface, iosurface_id, bytes_per_row)) =
            self.iosurface_ring.acquire_free_slot()
        else {
            return (Ok(None), Some(batch));
        };

        let slot_idx = match self.next_slot_ready() {
            Ok(i) => i,
            Err(e) => {
                self.iosurface_ring.mark_released(id);
                return (Err(e), Some(batch));
            }
        };
        let cmd = self.slots[slot_idx].cmd;
        let fence = self.slots[slot_idx].fence;
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: `cmd` is idle after fence wait.
        if let Err(e) = unsafe {
            self.ctx
                .device
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .map_err(|e| format!("reset_command_buffer failed: {e}"))
                .and_then(|()| {
                    self.ctx
                        .device
                        .begin_command_buffer(cmd, &begin)
                        .map_err(|e| format!("begin_command_buffer failed: {e}"))
                })
        } {
            self.iosurface_ring.mark_released(id);
            return (Err(e), Some(batch));
        }

        let (copy_w, copy_h) = if let Some((vi_addr, vi_stride, dw, dh, ref strips)) = stitched {
            let snap_handle = self.xfb_snapshot_buf.handle;
            self.record_stitch_xfb_to_buffer(cmd, snap_handle, vi_addr, vi_stride, dw, dh, strips);
            buf_barrier(
                &self.ctx,
                cmd,
                snap_handle,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::TRANSFER_READ,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
            );
            let dims = self.record_buffer_to_image(
                cmd,
                snap_handle,
                dw,
                dh,
                dst_img,
                old_layout,
                target_w,
                target_h,
            );
            self.xfb_snapshot_dims = (dw, dh);
            if had_batch && let Err(e) = self.record_batch_ops(slot_idx, &batch) {
                self.iosurface_ring.mark_released(id);
                return (Err(e), Some(batch));
            }
            dims
        } else if use_snapshot {
            buf_barrier(
                &self.ctx,
                cmd,
                self.xfb_snapshot_buf.handle,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::TRANSFER_READ,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
            );
            let dims = self.record_buffer_to_image(
                cmd,
                self.xfb_snapshot_buf.handle,
                target_w,
                target_h,
                dst_img,
                old_layout,
                target_w,
                target_h,
            );
            if had_batch && let Err(e) = self.record_batch_ops(slot_idx, &batch) {
                self.iosurface_ring.mark_released(id);
                return (Err(e), Some(batch));
            }
            dims
        } else if let Some((rb_slot, rw, rh)) = staged_rb {
            let src_rb = self.slots[rb_slot].readback_buf.handle;
            buf_barrier(
                &self.ctx,
                cmd,
                src_rb,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::TRANSFER_READ,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
            );
            let dims = self.record_buffer_to_image(
                cmd, src_rb, rw, rh, dst_img, old_layout, target_w, target_h,
            );
            if had_batch && let Err(e) = self.record_batch_ops(slot_idx, &batch) {
                self.iosurface_ring.mark_released(id);
                return (Err(e), Some(batch));
            }
            dims
        } else {
            if let Err(e) = self.record_batch_ops(slot_idx, &batch) {
                self.iosurface_ring.mark_released(id);
                return (Err(e), Some(batch));
            }
            if self.is_direct_bob() {
                self.record_direct_efb_to_image(
                    cmd, src_left, src_top, src_width, src_height, dst_img, old_layout, target_w,
                    target_h,
                )
            } else {
                let (pw, ph, final_buf) = self.record_postprocess_copy(
                    slot_idx, src_left, src_top, src_width, src_height, odd_field, false,
                );
                self.record_buffer_to_image(
                    cmd, final_buf, pw, ph, dst_img, old_layout, target_w, target_h,
                )
            }
        };

        // SAFETY: Submitting command buffer and waiting so the IOSurface pixels are GPU-ready
        // before Metal or a streaming encoder samples it.
        if let Err(e) = unsafe {
            self.ctx
                .device
                .end_command_buffer(cmd)
                .map_err(|e| format!("end_command_buffer(iosurface) failed: {e}"))
                .and_then(|()| {
                    let submit =
                        vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd));
                    self.ctx
                        .device
                        .queue_submit(self.ctx.queue, &[submit], fence)
                        .map_err(|e| format!("queue_submit(iosurface) failed: {e}"))
                })
                .and_then(|()| {
                    self.ctx
                        .device
                        .wait_for_fences(&[fence], true, u64::MAX)
                        .map_err(|e| format!("wait_for_fences(iosurface) failed: {e}"))
                })
        } {
            self.iosurface_ring.mark_released(id);
            return (Err(e), Some(batch));
        }

        self.has_xfb_snapshot = false;
        self.staged_readback = None;
        self.last_iosurface_snapshot = Some((dst_img, copy_w, copy_h));
        (
            Ok(Some(IosurfaceFrame {
                id,
                iosurface,
                iosurface_id,
                size: (copy_w, copy_h),
                bytes_per_row,
            })),
            Some(batch),
        )
    }

    #[cfg(target_os = "android")]
    fn execute_present_android_ahb(
        &mut self,
        batch: GxFrameBatch,
        src_left: u16,
        src_top: u16,
        src_width: u16,
        src_height: u16,
        odd_field: bool,
    ) -> (Result<Option<AhbFrame>, String>, Option<GxFrameBatch>) {
        if !self.ctx.supports_android_ahb {
            return (
                Err("Android AHardwareBuffer export not supported on this GPU".into()),
                Some(batch),
            );
        }
        self.ahb_active = true;

        // Pipelined fast path: `CopyXfbGpuOnly` already copied the finished frame directly
        // into an AHB-backed `VkImage`, signaled `ready_sem`, and exported `ready_fd`.
        // Hand it straight to OpenGL ES with ZERO CPU-GPU fence wait, and flush any
        // trailing next-frame draws into the working EFB separately.
        if let Some(st) = self.staged_ahb.take() {
            let unattached =
                if batch.is_empty() { Some(batch) } else { self.submit_draws_only(batch) };
            return (Ok(Some(st.frame)), unattached);
        }

        // Duplicate / 30 FPS even vblank or static frame: no new XFB copy occurred since the
        // last presented frame. Copy the last completed AHB into the next free ring slot (keeping
        // `prev_img` in `GENERAL` layout so concurrent GLES sampling has zero layout hazard)
        // while flushing any partial next-frame draws in `batch`.
        let stitched = self.collect_matching_xfb_strips();
        if stitched.is_none()
            && let Some((prev_img, prev_w, prev_h)) = self.last_ahb_snapshot
            && !self.has_xfb_snapshot
            && self.staged_readback.is_none()
        {
            let Some((id, dst_img, old_layout, ahb, ready_sem, wait_sem, mut release_fd)) =
                self.ahb_ring.acquire_free_slot()
            else {
                let unattached =
                    if batch.is_empty() { Some(batch) } else { self.submit_draws_only(batch) };
                return (Ok(None), unattached);
            };
            if dst_img == prev_img && batch.is_empty() {
                drop(release_fd);
                return (Ok(Some(AhbFrame::new(id, ahb, (prev_w, prev_h), None))), Some(batch));
            }
            let slot_idx = match self.next_slot_ready() {
                Ok(i) => i,
                Err(e) => {
                    self.ahb_ring.mark_released(id, release_fd);
                    return (Err(e), Some(batch));
                }
            };
            let cmd = self.slots[slot_idx].cmd;
            let fence = self.slots[slot_idx].fence;
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            // SAFETY: `cmd` is idle after fence wait.
            if let Err(e) = unsafe {
                self.ctx
                    .device
                    .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                    .map_err(|e| format!("reset_command_buffer failed: {e}"))
                    .and_then(|()| {
                        self.ctx
                            .device
                            .begin_command_buffer(cmd, &begin)
                            .map_err(|e| format!("begin_command_buffer failed: {e}"))
                    })
            } {
                self.ahb_ring.mark_released(id, release_fd);
                return (Err(e), Some(batch));
            }
            let had_batch = !batch.is_empty();
            if had_batch && let Err(e) = self.record_batch_ops(slot_idx, &batch) {
                self.ahb_ring.mark_released(id, release_fd);
                return (Err(e), Some(batch));
            }
            if dst_img != prev_img {
                self.ctx.transition_raw_image(
                    cmd,
                    prev_img,
                    vk::ImageLayout::GENERAL,
                    vk::ImageLayout::GENERAL,
                    vk::AccessFlags::MEMORY_READ | vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::TRANSFER_READ,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::PipelineStageFlags::TRANSFER,
                );
                let (dst_src_access, dst_src_stage) = if old_layout == vk::ImageLayout::UNDEFINED {
                    (vk::AccessFlags::empty(), vk::PipelineStageFlags::TOP_OF_PIPE)
                } else {
                    (
                        vk::AccessFlags::MEMORY_READ | vk::AccessFlags::TRANSFER_WRITE,
                        vk::PipelineStageFlags::ALL_COMMANDS,
                    )
                };
                self.ctx.transition_raw_image(
                    cmd,
                    dst_img,
                    old_layout,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    dst_src_access,
                    vk::AccessFlags::TRANSFER_WRITE,
                    dst_src_stage,
                    vk::PipelineStageFlags::TRANSFER,
                );
                let region = vk::ImageCopy {
                    src_subresource: vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    },
                    src_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
                    dst_subresource: vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    },
                    dst_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
                    extent: vk::Extent3D { width: prev_w, height: prev_h, depth: 1 },
                };
                // SAFETY: Copying previous AHB (`GENERAL`) into the next distinct ring slot.
                unsafe {
                    self.ctx.device.cmd_copy_image(
                        cmd,
                        prev_img,
                        vk::ImageLayout::GENERAL,
                        dst_img,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &[region],
                    );
                }
                self.ctx.transition_raw_image(
                    cmd,
                    dst_img,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::GENERAL,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::MEMORY_READ,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                );
            }
            // SAFETY: Ending command buffer before `SYNC_FD`-fenced submit.
            if let Err(e) = unsafe {
                self.ctx
                    .device
                    .end_command_buffer(cmd)
                    .map_err(|e| format!("end_command_buffer(ahb repeat) failed: {e}"))
            } {
                self.ahb_ring.mark_released(id, release_fd);
                return (Err(e), Some(batch));
            }
            let mut has_wait = false;
            if let Some(fd) = release_fd.take() {
                if let Err(e) = self.ctx.import_sync_fd(wait_sem, fd) {
                    self.ahb_ring.mark_released(id, None);
                    return (Err(e), Some(batch));
                }
                has_wait = true;
            }
            let wait_stages = [vk::PipelineStageFlags::TRANSFER];
            let mut submit = vk::SubmitInfo::default()
                .command_buffers(std::slice::from_ref(&cmd))
                .signal_semaphores(std::slice::from_ref(&ready_sem));
            if has_wait {
                submit = submit
                    .wait_semaphores(std::slice::from_ref(&wait_sem))
                    .wait_dst_stage_mask(&wait_stages);
            }
            // SAFETY: Submitting repeat-frame copy asynchronously with `SYNC_FD` ready fence.
            if let Err(e) = unsafe {
                self.ctx
                    .device
                    .queue_submit(self.ctx.queue, &[submit], fence)
                    .map_err(|e| format!("queue_submit(ahb repeat) failed: {e}"))
            } {
                self.ahb_ring.mark_released(id, None);
                return (Err(e), Some(batch));
            }
            let ready_fd = self.ctx.export_sync_fd(ready_sem).ok().flatten();
            self.last_ahb_snapshot = Some((dst_img, prev_w, prev_h));
            let unattached = if had_batch {
                self.slots[slot_idx].attached_batch = Some(batch);
                None
            } else {
                Some(batch)
            };
            return (Ok(Some(AhbFrame::new(id, ahb, (prev_w, prev_h), ready_fd))), unattached);
        }

        let had_batch = !batch.is_empty();
        let use_snapshot = stitched.is_none() && self.has_xfb_snapshot;
        let staged_rb = if stitched.is_none() && !use_snapshot {
            self.staged_readback.as_ref().map(|st| (st.slot_idx, st.width, st.height))
        } else {
            None
        };
        let scale = self.config.render_scale.clamp(1, 8);
        let (target_w, target_h) = if let Some((_, _, dw, dh, _)) = stitched {
            (dw, dh)
        } else if use_snapshot {
            self.xfb_snapshot_dims
        } else if let Some((_, rw, rh)) = staged_rb {
            (rw, rh)
        } else {
            (u32::from(src_width) * scale, u32::from(src_height) * scale)
        };
        if !self.ahb_ring.has_dimensions(target_w, target_h) {
            self.discard_staged_ahb();
            self.last_ahb_snapshot = None;
            if let Err(e) = self.ahb_ring.ensure_dimensions(&self.ctx, target_w, target_h) {
                return (Err(e), Some(batch));
            }
        }
        let Some((id, dst_img, old_layout, ahb, ready_sem, wait_sem, mut release_fd)) =
            self.ahb_ring.acquire_free_slot()
        else {
            return (Ok(None), Some(batch));
        };

        let slot_idx = match self.next_slot_ready() {
            Ok(i) => i,
            Err(e) => {
                self.ahb_ring.mark_released(id, release_fd);
                return (Err(e), Some(batch));
            }
        };
        let cmd = self.slots[slot_idx].cmd;
        let fence = self.slots[slot_idx].fence;
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: `cmd` is idle after fence wait.
        if let Err(e) = unsafe {
            self.ctx
                .device
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .map_err(|e| format!("reset_command_buffer failed: {e}"))
                .and_then(|()| {
                    self.ctx
                        .device
                        .begin_command_buffer(cmd, &begin)
                        .map_err(|e| format!("begin_command_buffer failed: {e}"))
                })
        } {
            self.ahb_ring.mark_released(id, release_fd);
            return (Err(e), Some(batch));
        }

        let (copy_w, copy_h) = if let Some((vi_addr, vi_stride, dw, dh, ref strips)) = stitched {
            let snap_handle = self.xfb_snapshot_buf.handle;
            self.record_stitch_xfb_to_buffer(cmd, snap_handle, vi_addr, vi_stride, dw, dh, strips);
            buf_barrier(
                &self.ctx,
                cmd,
                snap_handle,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::TRANSFER_READ,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
            );
            let dims = self.record_buffer_to_image(
                cmd,
                snap_handle,
                dw,
                dh,
                dst_img,
                old_layout,
                target_w,
                target_h,
            );
            self.xfb_snapshot_dims = (dw, dh);
            if had_batch && let Err(e) = self.record_batch_ops(slot_idx, &batch) {
                self.ahb_ring.mark_released(id, release_fd);
                return (Err(e), Some(batch));
            }
            dims
        } else if use_snapshot {
            buf_barrier(
                &self.ctx,
                cmd,
                self.xfb_snapshot_buf.handle,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::TRANSFER_READ,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
            );
            let dims = self.record_buffer_to_image(
                cmd,
                self.xfb_snapshot_buf.handle,
                target_w,
                target_h,
                dst_img,
                old_layout,
                target_w,
                target_h,
            );
            if had_batch && let Err(e) = self.record_batch_ops(slot_idx, &batch) {
                self.ahb_ring.mark_released(id, release_fd);
                return (Err(e), Some(batch));
            }
            dims
        } else if let Some((rb_slot, rw, rh)) = staged_rb {
            let src_rb = self.slots[rb_slot].readback_buf.handle;
            buf_barrier(
                &self.ctx,
                cmd,
                src_rb,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::TRANSFER_READ,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
            );
            let dims = self.record_buffer_to_image(
                cmd, src_rb, rw, rh, dst_img, old_layout, target_w, target_h,
            );
            if had_batch && let Err(e) = self.record_batch_ops(slot_idx, &batch) {
                self.ahb_ring.mark_released(id, release_fd);
                return (Err(e), Some(batch));
            }
            dims
        } else {
            if let Err(e) = self.record_batch_ops(slot_idx, &batch) {
                self.ahb_ring.mark_released(id, release_fd);
                return (Err(e), Some(batch));
            }
            if self.is_direct_bob() {
                self.record_direct_efb_to_image(
                    cmd, src_left, src_top, src_width, src_height, dst_img, old_layout, target_w,
                    target_h,
                )
            } else {
                let (pw, ph, final_buf) = self.record_postprocess_copy(
                    slot_idx, src_left, src_top, src_width, src_height, odd_field, false,
                );
                self.record_buffer_to_image(
                    cmd, final_buf, pw, ph, dst_img, old_layout, target_w, target_h,
                )
            }
        };

        // SAFETY: Ending command buffer before `SYNC_FD`-fenced submit.
        if let Err(e) = unsafe {
            self.ctx
                .device
                .end_command_buffer(cmd)
                .map_err(|e| format!("end_command_buffer(ahb) failed: {e}"))
        } {
            self.ahb_ring.mark_released(id, release_fd);
            return (Err(e), Some(batch));
        }
        let mut has_wait = false;
        if let Some(fd) = release_fd.take() {
            if let Err(e) = self.ctx.import_sync_fd(wait_sem, fd) {
                self.ahb_ring.mark_released(id, None);
                return (Err(e), Some(batch));
            }
            has_wait = true;
        }
        let wait_stages = [vk::PipelineStageFlags::TRANSFER];
        let mut submit = vk::SubmitInfo::default()
            .command_buffers(std::slice::from_ref(&cmd))
            .signal_semaphores(std::slice::from_ref(&ready_sem));
        if has_wait {
            submit = submit
                .wait_semaphores(std::slice::from_ref(&wait_sem))
                .wait_dst_stage_mask(&wait_stages);
        }
        // SAFETY: Submitting asynchronously and exporting `SYNC_FD` ready fence for GLES.
        if let Err(e) = unsafe {
            self.ctx
                .device
                .queue_submit(self.ctx.queue, &[submit], fence)
                .map_err(|e| format!("queue_submit(ahb) failed: {e}"))
        } {
            self.ahb_ring.mark_released(id, None);
            return (Err(e), Some(batch));
        }

        let ready_fd = self.ctx.export_sync_fd(ready_sem).ok().flatten();
        self.has_xfb_snapshot = false;
        self.staged_readback = None;
        self.last_ahb_snapshot = Some((dst_img, copy_w, copy_h));
        let unattached = if had_batch {
            self.slots[slot_idx].attached_batch = Some(batch);
            None
        } else {
            Some(batch)
        };
        (Ok(Some(AhbFrame::new(id, ahb, (copy_w, copy_h), ready_fd))), unattached)
    }

    fn destroy(
        mut self,
        returned_batches: Vec<GxFrameBatch>,
        recycle_rx: Option<mpsc::Receiver<GxFrameBatch>>,
    ) {
        self.stop_pipeline_compiler();
        self.ctx.wait_idle();
        self.drain_all_deferred();
        for batch in returned_batches {
            batch.destroy_buffers(&self.ctx);
        }
        if let Some(rx) = recycle_rx {
            while let Ok(batch) = rx.try_recv() {
                batch.destroy_buffers(&self.ctx);
            }
        }
        #[cfg(unix)]
        {
            self.shared_ring.destroy_all(&self.ctx);
            self.dmabuf_ring.destroy_all(&self.ctx);
        }
        #[cfg(target_os = "macos")]
        self.iosurface_ring.destroy_all(&self.ctx);
        #[cfg(target_os = "android")]
        {
            self.staged_ahb = None;
            self.ahb_ring.destroy_all(&self.ctx);
        }
        for (_, pipe) in self.pipelines.drain() {
            // SAFETY: Device is idle and worker owns all cached pipelines.
            unsafe { self.ctx.device.destroy_pipeline(pipe, None) };
        }
        for (_, img) in self.gpu_textures.drain() {
            self.ctx.destroy_image_2d(img);
        }
        // SAFETY: Device is idle; destroying owned framebuffer.
        unsafe {
            self.ctx.device.destroy_framebuffer(self.efb_fb, None);
        }
        destroy_sampler_table(&self.ctx, self.samplers);
        for sd in self.slab_descs {
            // SAFETY: Device is idle; destroying per-slab graphics descriptor pool.
            unsafe {
                self.ctx.device.destroy_descriptor_pool(sd.ds_gfx_pool, None);
            }
        }
        for slot in self.slots {
            if let Some(batch) = slot.attached_batch {
                batch.destroy_buffers(&self.ctx);
            }
            // SAFETY: Device is idle; destroying slot fence.
            unsafe {
                self.ctx.device.destroy_fence(slot.fence, None);
            }
            self.ctx.destroy_buffer(slot.post_ubo);
            self.ctx.destroy_buffer(slot.efb_copy_ubo);
            self.ctx.destroy_buffer(slot.tex_staging);
            self.ctx.destroy_buffer(slot.readback_buf);
            self.ctx.destroy_buffer(slot.efb_ram_buf);
        }
        self.ctx.destroy_image_2d(self.efb_color);
        self.ctx.destroy_image_2d(self.efb_depth);
        self.ctx.destroy_image_2d(self.fallback_tex);
        self.ctx.destroy_buffer(self.out_buf_a);
        self.ctx.destroy_buffer(self.out_buf_b);
        self.ctx.destroy_buffer(self.prev_field_buf);
        self.ctx.destroy_buffer(self.xfb_snapshot_buf);
        for strip in self.xfb_strips.drain(..) {
            self.ctx.destroy_buffer(strip.buf);
        }
    }
}

fn init_efb_images(
    ctx: &VkContext,
    color: &mut Image2D,
    depth: &mut Image2D,
    zero_bufs: &[vk::Buffer],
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
        for &buf in zero_bufs {
            ctx.device.cmd_fill_buffer(cmd, buf, 0, vk::WHOLE_SIZE, 0);
        }
    }
    for &buf in zero_bufs {
        buf_barrier(
            ctx,
            cmd,
            buf,
            vk::AccessFlags::TRANSFER_WRITE,
            vk::AccessFlags::SHADER_READ | vk::AccessFlags::TRANSFER_READ,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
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

fn create_sampler_table(
    ctx: &VkContext,
    filter: TextureFilter,
    anisotropy: u32,
) -> Result<[vk::Sampler; SAMPLER_COUNT], String> {
    let mut table = [vk::Sampler::null(); SAMPLER_COUNT];
    for ws in 0..3u8 {
        for wt in 0..3u8 {
            for mag in [false, true] {
                for min in [false, true] {
                    let (eff_mag, eff_min) = match filter {
                        TextureFilter::Native => (mag, min),
                        TextureFilter::Nearest => (false, false),
                        TextureFilter::Bilinear => (true, true),
                    };
                    let idx = pack_sampler_idx(ws, wt, mag, min) as usize;
                    table[idx] =
                        ctx.create_sampler_with_filters(eff_mag, eff_min, anisotropy, ws, wt)?;
                }
            }
        }
    }
    Ok(table)
}

fn destroy_sampler_table(ctx: &VkContext, samplers: [vk::Sampler; SAMPLER_COUNT]) {
    for s in samplers {
        if s != vk::Sampler::null() {
            // SAFETY: Device is idle and worker owns every sampler in the table.
            unsafe { ctx.device.destroy_sampler(s, None) };
        }
    }
}

fn create_slab_desc_state(ctx: &VkContext) -> Result<SlabDescState, String> {
    let ds_gfx_pool = ctx.create_gfx_desc_pool(MAX_SLOT_GFX_SETS)?;
    Ok(SlabDescState {
        ds_gfx_pool,
        ds_gfx_cache: FxHashMap::default(),
        ds_gfx_allocs: 0,
        ds_view_epoch: 0,
        last_bound: None,
    })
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
    let efb_copy_ubo_bytes = (MAX_SLOT_EFB_COPIES as u64) * EFB_COPY_UBO_STRIDE;

    let post_ubo =
        ctx.create_buffer(256, vk::BufferUsageFlags::UNIFORM_BUFFER, BufferMem::HostUpload)?;
    let efb_copy_ubo = ctx.create_buffer(
        efb_copy_ubo_bytes,
        vk::BufferUsageFlags::UNIFORM_BUFFER,
        BufferMem::HostUpload,
    )?;
    let tex_staging = ctx.create_buffer(
        INITIAL_TEX_STAGING_BYTES,
        vk::BufferUsageFlags::TRANSFER_SRC,
        BufferMem::HostUpload,
    )?;
    let readback_buf = ctx.create_buffer(
        max_out_bytes,
        vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC,
        BufferMem::HostReadback,
    )?;
    let efb_ram_buf = ctx.create_buffer(
        ASYNC_EFB_RAM_BUF_BYTES,
        vk::BufferUsageFlags::TRANSFER_DST,
        BufferMem::HostReadback,
    )?;

    let ds_deint = ctx.alloc_desc_set(ctx.cp_deint.ds_layout)?;
    let ds_fxaa = ctx.alloc_desc_set(ctx.cp_fxaa.ds_layout)?;
    let mut ds_efb_copy = [vk::DescriptorSet::null(); MAX_SLOT_EFB_COPIES];
    for ds in &mut ds_efb_copy {
        *ds = ctx.alloc_desc_set(ctx.cp_efb_copy.ds_layout)?;
    }

    let slot = FrameSlot {
        cmd,
        fence,
        post_ubo,
        efb_copy_ubo,
        tex_staging,
        readback_buf,
        efb_ram_buf,
        efb_ram_cursor: 0,
        pending_efb_ram: Vec::with_capacity(16),
        ds_deint,
        ds_fxaa,
        ds_efb_copy,
        attached_batch: None,
        deferred_destroy_images: Vec::new(),
        deferred_destroy_buffers: Vec::new(),
    };
    update_compute_descriptors(ctx, &slot, out_a, out_b, prev_field);
    Ok(slot)
}

/// Splits common Flipper fixed-function ubershader permutations into:
/// - `core` (4 permutations pre-warmed synchronously in one batch at startup)
/// - `bg` (additional common 3D/HUD/particle/RGBA6 permutations warmed
///   asynchronously on `"gc-gx-vk-pipe"` during boot with zero startup stall).
fn split_common_ubershader_keys() -> (Vec<PipelineKey>, Vec<PipelineKey>) {
    let default_uber = PipelineKey::from_bp(&gc_gx::BpState::default(), true);
    let base = PipelineKey {
        depth_test: true,
        depth_write: true,
        depth_func: 3, // LEqual
        blend_enable: false,
        blend_subtract: false,
        src_factor: 0,
        dst_factor: 0,
        logic_op_enable: false,
        logic_mode: 0,
        color_write: true,
        alpha_write: false,
        target_has_alpha: false,
        dst_alpha_enable: false,
        cull_mode: 0,
        ..default_uber
    };
    let core = vec![
        default_uber,
        PipelineKey { cull_mode: 2, ..base }, // Opaque 3D, Back cull, LEqual
        PipelineKey { cull_mode: 0, ..base }, // Opaque 3D, No cull, LEqual
        PipelineKey {
            depth_write: false,
            blend_enable: true,
            src_factor: 4,
            dst_factor: 5,
            cull_mode: 0,
            ..base
        }, // Translucent 3D SrcAlpha/InvSrcAlpha
    ];

    let mut bg = Vec::with_capacity(32);
    // Remaining opaque 3D cull & depth_func (LEqual, Less, Always) + depth_write=false
    for cull in [0u8, 1, 2] {
        for depth_func in [3u8, 1, 7] {
            for depth_write in [true, false] {
                let k = PipelineKey { cull_mode: cull, depth_func, depth_write, ..base };
                if !core.contains(&k) && !bg.contains(&k) {
                    bg.push(k);
                }
            }
        }
    }
    // Alpha-blended 3D translucent / decals / particles / shadows
    // (SrcAlpha/InvSrcAlpha, SrcAlpha/One, One/One, Zero/SrcColor, DstColor/Zero)
    for cull in [0u8, 1, 2] {
        for (src_f, dst_f) in [(4u8, 5u8), (4, 1), (1, 1), (0, 2), (2, 0)] {
            for depth_write in [false, true] {
                if depth_write && !matches!((src_f, dst_f), (4, 5)) {
                    continue;
                }
                let k = PipelineKey {
                    depth_write,
                    blend_enable: true,
                    src_factor: src_f,
                    dst_factor: dst_f,
                    cull_mode: cull,
                    ..base
                };
                if !core.contains(&k) && !bg.contains(&k) {
                    bg.push(k);
                }
            }
        }
    }
    // 2D HUD / UI overlays (no depth test/write: canonical depth_func=7)
    for (blend_enable, src_f, dst_f) in
        [(false, 0u8, 0u8), (true, 4, 5), (true, 4, 1), (true, 1, 1)]
    {
        let k = PipelineKey {
            depth_test: false,
            depth_write: false,
            depth_func: 7,
            blend_enable,
            src_factor: src_f,
            dst_factor: dst_f,
            ..base
        };
        if !core.contains(&k) && !bg.contains(&k) {
            bg.push(k);
        }
    }
    // RGBA6_Z24 variants (common for post-process / EFB-to-Texture alpha passes)
    for (blend_enable, src_f, dst_f, depth_write) in
        [(false, 0u8, 0u8, true), (true, 4, 5, false), (true, 4, 5, true), (true, 4, 1, false)]
    {
        for alpha_write in [true, false] {
            let k = PipelineKey {
                target_has_alpha: true,
                alpha_write,
                blend_enable,
                src_factor: src_f,
                dst_factor: dst_f,
                depth_write,
                cull_mode: 0,
                ..base
            };
            if !core.contains(&k) && !bg.contains(&k) {
                bg.push(k);
            }
        }
    }
    (core, bg)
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
    let efb_info = vk::DescriptorBufferInfo {
        buffer: slot.efb_copy_ubo.handle,
        offset: 0,
        range: std::mem::size_of::<EfbCopyParams>() as u64,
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
    let mut efb_writes = Vec::with_capacity(MAX_SLOT_EFB_COPIES);
    for &ds in &slot.ds_efb_copy {
        efb_writes.push(
            vk::WriteDescriptorSet::default()
                .dst_set(ds)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC)
                .buffer_info(std::slice::from_ref(&efb_info)),
        );
    }
    // SAFETY: Updating compute descriptor sets on an idle slot with valid buffers.
    unsafe {
        ctx.device.update_descriptor_sets(&writes, &[]);
        ctx.device.update_descriptor_sets(&efb_writes, &[]);
    }
}

/// Copies RGBA8 bytes while forcing each pixel's alpha channel to `0xFF` in-register
/// (auto-vectorized by LLVM; only runs when bypassing `cp_deint` on `RGBA6_Z24` frames).
#[inline]
fn copy_rgba_force_opaque(dst: &mut [u8], src: &[u8]) {
    let n = dst.len().min(src.len());
    let (dst_chunks, dst_rem) = dst[..n].as_chunks_mut::<4>();
    let (src_chunks, src_rem) = src[..n].as_chunks::<4>();
    for (d, s) in dst_chunks.iter_mut().zip(src_chunks.iter()) {
        *d = [s[0], s[1], s[2], 0xFF];
    }
    if !dst_rem.is_empty() {
        dst_rem.copy_from_slice(src_rem);
    }
}

#[inline]
fn copy_readback_bytes(out_buf: &mut Vec<u8>, mapped: &[u8], byte_len: usize, force_opaque: bool) {
    out_buf.resize(byte_len, 0);
    let n = byte_len.min(mapped.len());
    if force_opaque {
        copy_rgba_force_opaque(&mut out_buf[..n], &mapped[..n]);
    } else {
        out_buf[..n].copy_from_slice(&mapped[..n]);
    }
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
