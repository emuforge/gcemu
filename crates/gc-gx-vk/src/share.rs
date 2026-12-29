//! Unix zero-copy Vulkan external-memory presentation rings (`SharedRing` for
//! `forge-app` `Screen::share` / `Screen::shared` and `DmabufRing` for Linux
//! DRM PRIME DMA-BUF streaming).

#[cfg(unix)]
use std::os::fd::OwnedFd;
#[cfg(unix)]
use std::sync::Arc;

#[cfg(unix)]
use ash::vk;

#[cfg(unix)]
use crate::vulkan::{Buffer, VkContext};

/// Number of buffers in the zero-copy presentation ring.
#[cfg(unix)]
const RING_SLOTS: usize = 4;

/// Exported opaque-FD buffer and binary semaphores handed once to `forge-app`
/// (`Screen::share`).
#[cfg(unix)]
#[derive(Debug)]
pub struct SharedBufferExport {
    /// Unique buffer id referenced by [`SharedFrame::id`].
    pub id: u32,
    /// Dedicated device memory exported as an opaque FD (`VK_KHR_external_memory_fd`).
    pub memory: OwnedFd,
    /// Allocation size in bytes.
    pub allocation: u64,
    /// Buffer size in bytes.
    pub size: u64,
    /// Dedicated allocation flag.
    pub dedicated: bool,
    /// Signaled by Vulkan when the frame in this buffer is ready to display.
    pub ready: OwnedFd,
    /// Signaled by the host compositor when it is done displaying this buffer.
    pub released: OwnedFd,
}

/// Picture coordinates inside a previously exported [`SharedBufferExport`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SharedFrame {
    /// Buffer id matching [`SharedBufferExport::id`].
    pub id: u32,
    /// Output width and height in pixels.
    pub size: (u32, u32),
    /// Byte offset of the first row inside the buffer (always `0`).
    pub offset: u64,
    /// Row stride in bytes (`width * 4`).
    pub stride: u32,
}

/// Output of one zero-copy Vulkan presentation step.
#[cfg(unix)]
#[derive(Debug)]
pub struct SharedPresent {
    /// Newly created or resized ring buffers to import via `Screen::share`.
    pub new_buffers: Vec<SharedBufferExport>,
    /// The frame just rendered into one of the shared buffers.
    pub frame: SharedFrame,
}

/// Linear RGBA8 picture exported as a Linux DRM PRIME DMA-BUF (`DRM_FORMAT_ABGR8888`,
/// `DRM_FORMAT_MOD_LINEAR`).
#[cfg(unix)]
#[derive(Clone, Debug)]
pub struct DmabufFrame {
    /// Non-zero slot identifier unique across ring reallocations.
    pub id: u32,
    /// Shared handle keeping the exported Linux DMA-BUF FD open while presented.
    pub fd: Arc<OwnedFd>,
    /// Output width and height in pixels.
    pub size: (u32, u32),
    /// Byte offset of the first row inside the DMA-BUF (always `0`).
    pub offset: u64,
    /// Row stride in bytes (`width * 4`).
    pub stride: u32,
}

#[cfg(unix)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlotState {
    FreeFresh,
    FreeReleased,
    InUseByHost,
}

#[cfg(unix)]
struct SharedSlot {
    id: u32,
    buffer: Buffer,
    ready_sem: vk::Semaphore,
    released_sem: vk::Semaphore,
    state: SlotState,
}

/// Four-slot exportable GPU buffer ring with explicit host-release tracking.
#[cfg(unix)]
pub(crate) struct SharedRing {
    slots: Vec<SharedSlot>,
    capacity_bytes: u64,
    next_id: u32,
    cursor: usize,
}

#[cfg(unix)]
impl SharedRing {
    pub(crate) fn new() -> Self {
        Self { slots: Vec::new(), capacity_bytes: 0, next_id: 1, cursor: 0 }
    }

    pub(crate) fn destroy_all(&mut self, vk: &VkContext) {
        if self.slots.is_empty() {
            return;
        }
        vk.wait_idle();
        for slot in self.slots.drain(..) {
            vk.destroy_semaphore(slot.ready_sem);
            vk.destroy_semaphore(slot.released_sem);
            vk.destroy_buffer(slot.buffer);
        }
        self.capacity_bytes = 0;
        self.cursor = 0;
    }

    pub(crate) fn ensure_capacity(
        &mut self,
        vk: &VkContext,
        needed_bytes: u64,
    ) -> Result<Vec<SharedBufferExport>, String> {
        let aligned = needed_bytes.next_multiple_of(4096);
        if !self.slots.is_empty() && self.capacity_bytes >= aligned {
            return Ok(Vec::new());
        }
        self.destroy_all(vk);

        let mut exports = Vec::with_capacity(RING_SLOTS);
        for _ in 0..RING_SLOTS {
            let id = self.next_id;
            self.next_id = self.next_id.wrapping_add(1).max(1);
            let (buffer, handles) = match vk.create_exportable_buffer(aligned) {
                Ok(pair) => pair,
                Err(e) => {
                    self.destroy_all(vk);
                    return Err(e);
                }
            };
            exports.push(SharedBufferExport {
                id,
                memory: handles.memory_fd,
                allocation: buffer.allocation_size,
                size: buffer.size,
                dedicated: buffer.dedicated,
                ready: handles.ready_fd,
                released: handles.released_fd,
            });
            self.slots.push(SharedSlot {
                id,
                buffer,
                ready_sem: handles.ready_sem,
                released_sem: handles.released_sem,
                state: SlotState::FreeFresh,
            });
        }
        self.capacity_bytes = aligned;
        self.cursor = 0;
        Ok(exports)
    }

    pub(crate) fn mark_released(&mut self, id: u32) {
        if let Some(slot) = self.slots.iter_mut().find(|s| s.id == id)
            && slot.state == SlotState::InUseByHost
        {
            slot.state = SlotState::FreeReleased;
        }
    }

    /// Reclaims slots whose `ready_sem` was signaled by Vulkan (`state == InUseByHost`)
    /// before being discarded by the host without OpenGL ever waiting on `ready_sem` or
    /// signaling `released_sem` (e.g. pending frames dropped on savestate load or reset).
    ///
    /// Consumes each signaled `ready_sem` with a zero-command-buffer queue wait and resets
    /// the slot to [`SlotState::FreeFresh`] so reusing it never deadlocks on an unsignaled
    /// `released_sem`.
    pub(crate) fn discard_unpresented(&mut self, vk: &VkContext, ids: &[u32]) {
        if ids.is_empty() {
            return;
        }
        let mut wait_sems = Vec::with_capacity(ids.len());
        let mut wait_stages = Vec::with_capacity(ids.len());
        for &id in ids {
            if let Some(slot) = self.slots.iter_mut().find(|s| s.id == id)
                && slot.state == SlotState::InUseByHost
            {
                wait_sems.push(slot.ready_sem);
                wait_stages.push(vk::PipelineStageFlags::TOP_OF_PIPE);
                slot.state = SlotState::FreeFresh;
            }
        }
        if !wait_sems.is_empty() {
            let submit = vk::SubmitInfo::default()
                .wait_semaphores(&wait_sems)
                .wait_dst_stage_mask(&wait_stages);
            // SAFETY: Every semaphore in `wait_sems` was previously signaled by
            // `execute_present_shared` and never waited on by the OpenGL host;
            // consuming them on the same queue restores them to unsignaled state.
            let _ = unsafe { vk.device.queue_submit(vk.queue, &[submit], vk::Fence::null()) };
        }
    }

    #[allow(clippy::type_complexity)]
    pub(crate) fn acquire_free_slot(
        &mut self,
    ) -> Option<(u32, vk::Buffer, u64, Option<vk::Semaphore>, vk::Semaphore)> {
        let n = self.slots.len();
        if n == 0 {
            return None;
        }
        for offset in 0..n {
            let idx = (self.cursor + offset) % n;
            let slot = &mut self.slots[idx];
            let wait_sem = match slot.state {
                SlotState::FreeFresh => None,
                SlotState::FreeReleased => Some(slot.released_sem),
                SlotState::InUseByHost => continue,
            };
            slot.state = SlotState::InUseByHost;
            self.cursor = (idx + 1) % n;
            return Some((slot.id, slot.buffer.handle, slot.buffer.size, wait_sem, slot.ready_sem));
        }
        None
    }

    #[cfg(test)]
    pub(crate) fn buffer_for_id(&self, id: u32) -> Option<vk::Buffer> {
        self.slots.iter().find(|s| s.id == id).map(|s| s.buffer.handle)
    }
}

#[cfg(unix)]
struct DmabufSlot {
    id: u32,
    buffer: Buffer,
    fd: Arc<OwnedFd>,
    in_use: bool,
}

/// Four-slot Linux DMA-BUF ring for pipelined zero-copy streaming encoders.
#[cfg(unix)]
pub(crate) struct DmabufRing {
    slots: Vec<DmabufSlot>,
    capacity_bytes: u64,
    next_id: u32,
    cursor: usize,
}

#[cfg(unix)]
impl DmabufRing {
    pub(crate) fn new() -> Self {
        Self { slots: Vec::new(), capacity_bytes: 0, next_id: 1, cursor: 0 }
    }

    pub(crate) fn destroy_all(&mut self, vk: &VkContext) {
        if self.slots.is_empty() {
            return;
        }
        vk.wait_idle();
        for slot in self.slots.drain(..) {
            vk.destroy_buffer(slot.buffer);
        }
        self.capacity_bytes = 0;
        self.cursor = 0;
    }

    pub(crate) fn has_capacity(&self, needed_bytes: u64) -> bool {
        let aligned = needed_bytes.next_multiple_of(4096);
        !self.slots.is_empty() && self.capacity_bytes >= aligned
    }

    pub(crate) fn ensure_capacity(
        &mut self,
        vk: &VkContext,
        needed_bytes: u64,
    ) -> Result<(), String> {
        let aligned = needed_bytes.next_multiple_of(4096);
        if !self.slots.is_empty() && self.capacity_bytes >= aligned {
            return Ok(());
        }
        self.destroy_all(vk);
        for _ in 0..RING_SLOTS {
            let id = self.next_id;
            self.next_id = self.next_id.wrapping_add(1).max(1);
            let (buffer, fd) = match vk.create_dmabuf_buffer(aligned) {
                Ok(pair) => pair,
                Err(e) => {
                    self.destroy_all(vk);
                    return Err(e);
                }
            };
            self.slots.push(DmabufSlot { id, buffer, fd: Arc::new(fd), in_use: false });
        }
        self.capacity_bytes = aligned;
        self.cursor = 0;
        Ok(())
    }

    pub(crate) fn mark_released(&mut self, id: u32) {
        if let Some(slot) = self.slots.iter_mut().find(|s| s.id == id) {
            slot.in_use = false;
        }
    }

    pub(crate) fn acquire_free_slot(&mut self) -> Option<(u32, vk::Buffer, u64, Arc<OwnedFd>)> {
        let n = self.slots.len();
        if n == 0 {
            return None;
        }
        for offset in 0..n {
            let idx = (self.cursor + offset) % n;
            let slot = &mut self.slots[idx];
            if slot.in_use {
                continue;
            }
            slot.in_use = true;
            self.cursor = (idx + 1) % n;
            return Some((slot.id, slot.buffer.handle, slot.buffer.size, Arc::clone(&slot.fd)));
        }
        None
    }
}

/// RGBA8 picture backed by a macOS `IOSurfaceRef` exported from MoltenVK via
/// `VK_EXT_metal_objects`, for zero-copy Metal presentation or hardware video encoding.
#[cfg(target_os = "macos")]
#[derive(Clone, Copy, Debug)]
pub struct IosurfaceFrame {
    /// Non-zero slot identifier unique across ring reallocations.
    pub id: u32,
    /// Borrowed `IOSurfaceRef` owned by the `IosurfaceRing` slot while presented.
    pub iosurface: *mut std::ffi::c_void,
    /// Global `IOSurfaceID` (`IOSurfaceGetID`).
    pub iosurface_id: u32,
    /// Output width and height in pixels.
    pub size: (u32, u32),
    /// Row stride in bytes (`IOSurfaceGetBytesPerRow`).
    pub bytes_per_row: u32,
}

// SAFETY: `IOSurfaceRef` is a kernel-backed, reference-counted Apple handle safe to pass across
// threads; its lifetime is kept alive by `IosurfaceRing` until `destroy_all` after host release.
#[cfg(target_os = "macos")]
unsafe impl Send for IosurfaceFrame {}

#[cfg(target_os = "macos")]
struct IosurfaceSlot {
    id: u32,
    image: vk::Image,
    memory: vk::DeviceMemory,
    layout: vk::ImageLayout,
    iosurface: *mut std::ffi::c_void,
    iosurface_id: u32,
    bytes_per_row: u32,
    in_use: bool,
}

/// Four-slot macOS `IOSurface` ring for zero-copy Metal presentation and streaming encoders.
#[cfg(target_os = "macos")]
pub(crate) struct IosurfaceRing {
    slots: Vec<IosurfaceSlot>,
    dims: (u32, u32),
    next_id: u32,
    cursor: usize,
}

#[cfg(target_os = "macos")]
impl IosurfaceRing {
    pub(crate) fn new() -> Self {
        Self { slots: Vec::new(), dims: (0, 0), next_id: 1, cursor: 0 }
    }

    pub(crate) fn destroy_all(&mut self, vk: &VkContext) {
        if self.slots.is_empty() {
            return;
        }
        vk.wait_idle();
        for slot in self.slots.drain(..) {
            vk.destroy_raw_image(slot.image, slot.memory);
        }
        self.dims = (0, 0);
        self.cursor = 0;
    }

    pub(crate) fn has_dimensions(&self, width: u32, height: u32) -> bool {
        let target = (width.max(1), height.max(1));
        !self.slots.is_empty() && self.dims == target
    }

    pub(crate) fn ensure_dimensions(
        &mut self,
        vk: &VkContext,
        width: u32,
        height: u32,
    ) -> Result<(), String> {
        let target = (width.max(1), height.max(1));
        if !self.slots.is_empty() && self.dims == target {
            return Ok(());
        }
        self.destroy_all(vk);
        for _ in 0..RING_SLOTS {
            let id = self.next_id;
            self.next_id = self.next_id.wrapping_add(1).max(1);
            let (image, memory, iosurface, iosurface_id, bytes_per_row) =
                match vk.create_iosurface_image(target.0, target.1) {
                    Ok(res) => res,
                    Err(e) => {
                        self.destroy_all(vk);
                        return Err(e);
                    }
                };
            self.slots.push(IosurfaceSlot {
                id,
                image,
                memory,
                layout: vk::ImageLayout::UNDEFINED,
                iosurface,
                iosurface_id,
                bytes_per_row,
                in_use: false,
            });
        }
        self.dims = target;
        self.cursor = 0;
        Ok(())
    }

    pub(crate) fn mark_released(&mut self, id: u32) {
        if let Some(slot) = self.slots.iter_mut().find(|s| s.id == id) {
            slot.in_use = false;
        }
    }

    #[allow(clippy::type_complexity)]
    pub(crate) fn acquire_free_slot(
        &mut self,
    ) -> Option<(u32, vk::Image, vk::ImageLayout, *mut std::ffi::c_void, u32, u32)> {
        let n = self.slots.len();
        if n == 0 {
            return None;
        }
        for offset in 0..n {
            let idx = (self.cursor + offset) % n;
            let slot = &mut self.slots[idx];
            if slot.in_use {
                continue;
            }
            slot.in_use = true;
            let old_layout = slot.layout;
            slot.layout = vk::ImageLayout::GENERAL;
            self.cursor = (idx + 1) % n;
            return Some((
                slot.id,
                slot.image,
                old_layout,
                slot.iosurface,
                slot.iosurface_id,
                slot.bytes_per_row,
            ));
        }
        None
    }
}

/// Owned RAII reference on an Android `AHardwareBuffer*` released on [`Drop`].
/// Stored as a private field on [`AhbFrame`] so callers may partially move
/// [`AhbFrame::ready_fd`] while keeping `ahb` alive until the frame drops.
#[cfg(target_os = "android")]
#[derive(Debug)]
struct AhbRef(*mut std::ffi::c_void);

#[cfg(target_os = "android")]
impl Drop for AhbRef {
    fn drop(&mut self) {
        crate::vulkan::release_ahb(self.0);
    }
}

// SAFETY: `AHardwareBuffer*` is a kernel-backed, reference-counted Android native handle
// safe to release from any thread when `AhbRef` drops.
#[cfg(target_os = "android")]
unsafe impl Send for AhbRef {}

/// RGBA8 picture backed by an Android `AHardwareBuffer` exported from Vulkan via
/// `VK_ANDROID_external_memory_android_hardware_buffer` with explicit `SYNC_FD`
/// ready/release fencing for zero-copy OpenGL ES presentation (`HardwarePicture`).
///
/// Holds its own `AHardwareBuffer_acquire` reference released when the frame drops,
/// so `ahb` remains valid even if the owning `AhbRing` resizes or destroys before presentation.
#[cfg(target_os = "android")]
#[derive(Debug)]
pub struct AhbFrame {
    /// Non-zero slot identifier unique across ring reallocations.
    pub id: u32,
    /// Reference-counted `AHardwareBuffer*` kept alive until this [`AhbFrame`] is dropped.
    pub ahb: *mut std::ffi::c_void,
    /// Output width and height in pixels.
    pub size: (u32, u32),
    /// Vulkan `SYNC_FD` fence signaled when GPU rendering into `ahb` completes.
    pub ready_fd: Option<OwnedFd>,
    _ahb_ref: AhbRef,
}

#[cfg(target_os = "android")]
impl AhbFrame {
    /// Constructs an [`AhbFrame`] after acquiring an independent `AHardwareBuffer`
    /// reference that will be released when the frame drops.
    pub(crate) fn new(
        id: u32,
        ahb: *mut std::ffi::c_void,
        size: (u32, u32),
        ready_fd: Option<OwnedFd>,
    ) -> Self {
        crate::vulkan::acquire_ahb(ahb);
        Self { id, ahb, size, ready_fd, _ahb_ref: AhbRef(ahb) }
    }
}

// SAFETY: `AHardwareBuffer*` is a kernel-backed, reference-counted Android native handle
// safe to pass across threads; `_ahb_ref` owns its own acquired reference released on drop,
// and `OwnedFd` is `Send`.
#[cfg(target_os = "android")]
unsafe impl Send for AhbFrame {}

#[cfg(target_os = "android")]
struct AhbSlot {
    id: u32,
    image: vk::Image,
    memory: vk::DeviceMemory,
    layout: vk::ImageLayout,
    ahb: *mut std::ffi::c_void,
    ready_sem: vk::Semaphore,
    wait_sem: vk::Semaphore,
    release_fd: Option<OwnedFd>,
    in_use: bool,
}

/// Four-slot Android `AHardwareBuffer` ring for zero-copy Vulkan-to-GLES presentation.
#[cfg(target_os = "android")]
pub(crate) struct AhbRing {
    slots: Vec<AhbSlot>,
    dims: (u32, u32),
    next_id: u32,
    cursor: usize,
}

#[cfg(target_os = "android")]
impl AhbRing {
    pub(crate) fn new() -> Self {
        Self { slots: Vec::new(), dims: (0, 0), next_id: 1, cursor: 0 }
    }

    pub(crate) fn destroy_all(&mut self, vk: &VkContext) {
        if self.slots.is_empty() {
            return;
        }
        vk.wait_idle();
        for slot in self.slots.drain(..) {
            drop(slot.release_fd);
            vk.destroy_ahb_image(slot.image, slot.memory, slot.ahb, slot.ready_sem, slot.wait_sem);
        }
        self.dims = (0, 0);
        self.cursor = 0;
    }

    pub(crate) fn has_dimensions(&self, width: u32, height: u32) -> bool {
        let target = (width.max(1), height.max(1));
        !self.slots.is_empty() && self.dims == target
    }

    pub(crate) fn ensure_dimensions(
        &mut self,
        vk: &VkContext,
        width: u32,
        height: u32,
    ) -> Result<(), String> {
        let target = (width.max(1), height.max(1));
        if !self.slots.is_empty() && self.dims == target {
            return Ok(());
        }
        self.destroy_all(vk);
        for _ in 0..RING_SLOTS {
            let id = self.next_id;
            self.next_id = self.next_id.wrapping_add(1).max(1);
            let (image, memory, ahb, ready_sem, wait_sem) =
                match vk.create_ahb_image(target.0, target.1) {
                    Ok(res) => res,
                    Err(e) => {
                        self.destroy_all(vk);
                        return Err(e);
                    }
                };
            self.slots.push(AhbSlot {
                id,
                image,
                memory,
                layout: vk::ImageLayout::UNDEFINED,
                ahb,
                ready_sem,
                wait_sem,
                release_fd: None,
                in_use: false,
            });
        }
        self.dims = target;
        self.cursor = 0;
        Ok(())
    }

    pub(crate) fn mark_released(&mut self, id: u32, release_fd: Option<OwnedFd>) {
        if let Some(slot) = self.slots.iter_mut().find(|s| s.id == id) {
            slot.in_use = false;
            slot.release_fd = release_fd;
        }
    }

    #[allow(clippy::type_complexity)]
    pub(crate) fn acquire_free_slot(
        &mut self,
    ) -> Option<(
        u32,
        vk::Image,
        vk::ImageLayout,
        *mut std::ffi::c_void,
        vk::Semaphore,
        vk::Semaphore,
        Option<OwnedFd>,
    )> {
        let n = self.slots.len();
        if n == 0 {
            return None;
        }
        for offset in 0..n {
            let idx = (self.cursor + offset) % n;
            let slot = &mut self.slots[idx];
            if slot.in_use {
                continue;
            }
            slot.in_use = true;
            let old_layout = slot.layout;
            slot.layout = vk::ImageLayout::GENERAL;
            let release_fd = slot.release_fd.take();
            self.cursor = (idx + 1) % n;
            return Some((
                slot.id,
                slot.image,
                old_layout,
                slot.ahb,
                slot.ready_sem,
                slot.wait_sem,
                release_fd,
            ));
        }
        None
    }
}
