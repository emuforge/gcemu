//! Isolated Vulkan 1.1+ FFI wrapper (`ash 0.38`) with MoltenVK portability,
//! disk-backed `VkPipelineCache`, Flipper graphics/compute pipelines, texture
//! upload, and Unix external-memory FD / DMA-BUF export.
//!
//! All `unsafe` Vulkan calls in `gc-gx-vk` are isolated in this module behind
//! safe RAII methods with explicit `// SAFETY:` justifications.
#![deny(unsafe_op_in_unsafe_fn)]

use std::ffi::{CStr, CString};
#[cfg(target_os = "android")]
use std::os::fd::{AsRawFd, IntoRawFd};
#[cfg(unix)]
use std::os::fd::{FromRawFd, OwnedFd};
use std::path::Path;
use std::ptr::NonNull;

use ash::vk;
use gc_types::TextureFilter;

use crate::cache::{PipelineKey, load_pipeline_cache_bytes, save_pipeline_cache_bytes};
use crate::shaders::{
    build_deinterlace_blit_spirv, build_efb_copy_tex_spirv, build_fxaa_compute_spirv,
    build_specialized_fragment_spirv_with_caps, build_specialized_vertex_spirv_with_caps,
    build_uber_fragment_spirv, build_uber_vertex_spirv_with_caps,
};

/// Dynamic UBO stride in bytes (aligned to 256 bytes, exceeding `sizeof(TevUniforms)` = 1072).
pub const UBO_SLOT_STRIDE: u64 = 1280;

/// Physical Vulkan device classification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceKind {
    /// Dedicated discrete GPU.
    Discrete,
    /// Integrated GPU sharing system memory.
    Integrated,
    /// Virtualized GPU.
    Virtual,
    /// Software CPU Vulkan driver (e.g. llvmpipe).
    Cpu,
    /// Other or unclassified Vulkan adapter.
    Other,
}

/// Summary of an available Vulkan 1.1+ physical device.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceInfo {
    /// Device index in Vulkan enumeration order.
    pub index: usize,
    /// Human-readable adapter name.
    pub name: String,
    /// Adapter classification.
    pub kind: DeviceKind,
}

/// Memory placement for a Vulkan buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BufferMem {
    /// GPU device-local memory.
    DeviceLocal,
    /// Host-visible coherent upload staging memory (prefers BAR/device-local).
    HostUpload,
    /// Host-visible coherent cached streaming memory for direct zero-copy CPU
    /// vertex/index/XF/UBO writes (full L1/L2/L3 cache speed on both writes and
    /// occasional CPU reads such as `PE_BBOX` / `Points` / `Lines`).
    HostCachedUpload,
    /// Host-visible coherent (prefer cached) readback memory.
    HostReadback,
}

/// Owned Vulkan buffer with optional persistent host mapping.
pub struct Buffer {
    /// Vulkan buffer handle.
    pub handle: vk::Buffer,
    /// Backing device memory handle.
    pub memory: vk::DeviceMemory,
    /// Logical byte size requested.
    pub size: u64,
    /// Underlying device memory allocation size (for external memory export).
    #[cfg(unix)]
    pub allocation_size: u64,
    /// Whether this allocation uses a dedicated `VkMemoryDedicatedAllocateInfo`.
    #[cfg(unix)]
    pub dedicated: bool,
    mapped: Option<NonNull<u8>>,
}

// SAFETY: `Buffer` exclusively owns its Vulkan handle, memory, and mapped pointer
// and is only accessed via `&mut self` or synchronized GPU work on the worker thread.
unsafe impl Send for Buffer {}

impl Buffer {
    /// Returns a readable byte slice into a persistently mapped host buffer.
    #[must_use]
    pub fn as_slice(&self) -> Option<&[u8]> {
        let ptr = self.mapped?;
        // SAFETY: `ptr` is mapped for `self.size` bytes and `&self` prevents aliasing writes.
        Some(unsafe { std::slice::from_raw_parts(ptr.as_ptr(), self.size as usize) })
    }

    /// Copies bytes into a persistently mapped host buffer at `byte_offset`.
    pub fn write_bytes(&mut self, byte_offset: usize, src: &[u8]) {
        let Some(ptr) = self.mapped else {
            return;
        };
        if src.is_empty() || (byte_offset + src.len()) as u64 > self.size {
            return;
        }
        // SAFETY: `ptr` is persistently mapped for `self.size` bytes, bounds are checked,
        // `&mut self` ensures exclusive access, and `src` does not overlap GPU memory.
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), ptr.as_ptr().add(byte_offset), src.len());
        }
    }

    /// Returns a readable typed slice into the first `len` elements of a
    /// persistently mapped host buffer (or `&[]` if unmapped/unaligned/out-of-bounds).
    #[must_use]
    pub fn as_slice_typed<T: Copy>(&self, len: usize) -> &[T] {
        let Some(ptr) = self.mapped else {
            return &[];
        };
        let elem_sz = std::mem::size_of::<T>();
        if elem_sz == 0 || len == 0 {
            return &[];
        }
        let Some(byte_len) = len.checked_mul(elem_sz) else {
            return &[];
        };
        if (byte_len as u64) > self.size {
            return &[];
        }
        let typed = ptr.as_ptr().cast::<T>();
        if !typed.is_aligned() {
            return &[];
        }
        // SAFETY: `ptr` is persistently mapped for `self.size >= byte_len` bytes,
        // `typed` is verified aligned for `T`, `T: Copy`, and `&self` prevents aliasing writes.
        unsafe { std::slice::from_raw_parts(typed, len) }
    }

    /// Returns a mutable typed slice into the first `len` elements of a
    /// persistently mapped host buffer (or `&mut []` if unmapped/unaligned/out-of-bounds).
    #[must_use]
    pub fn as_mut_slice_typed<T: Copy>(&mut self, len: usize) -> &mut [T] {
        let Some(ptr) = self.mapped else {
            return &mut [];
        };
        let elem_sz = std::mem::size_of::<T>();
        if elem_sz == 0 || len == 0 {
            return &mut [];
        }
        let Some(byte_len) = len.checked_mul(elem_sz) else {
            return &mut [];
        };
        if (byte_len as u64) > self.size {
            return &mut [];
        }
        let typed = ptr.as_ptr().cast::<T>();
        if !typed.is_aligned() {
            return &mut [];
        }
        // SAFETY: `ptr` is persistently mapped for `self.size >= byte_len` bytes,
        // `typed` is verified aligned for `T`, `T: Copy`, and `&mut self` guarantees exclusive access.
        unsafe { std::slice::from_raw_parts_mut(typed, len) }
    }

    /// Copies a `#[repr(C)]` slice into a persistently mapped host buffer at `byte_offset`.
    pub fn write_slice<T: Copy>(&mut self, byte_offset: usize, src: &[T]) {
        let byte_len = std::mem::size_of_val(src);
        let Some(ptr) = self.mapped else {
            return;
        };
        if byte_len == 0 || (byte_offset + byte_len) as u64 > self.size {
            return;
        }
        // SAFETY: `ptr` is mapped for at least `byte_offset + byte_len` bytes, `&mut self`
        // prevents aliasing, and `T: Copy` has a valid byte representation for GPU upload.
        unsafe {
            std::ptr::copy_nonoverlapping(
                src.as_ptr().cast::<u8>(),
                ptr.as_ptr().add(byte_offset),
                byte_len,
            );
        }
    }
}

/// Exported opaque-FD handles for a shared external-memory buffer and its semaphores.
#[cfg(unix)]
pub struct ExportedHandles {
    /// Exported opaque memory FD.
    pub memory_fd: OwnedFd,
    /// Binary semaphore signaled by Vulkan when frame is ready.
    pub ready_sem: vk::Semaphore,
    /// Exported opaque FD for `ready_sem`.
    pub ready_fd: OwnedFd,
    /// Binary semaphore signaled by host when frame is released.
    pub released_sem: vk::Semaphore,
    /// Exported opaque FD for `released_sem`.
    pub released_fd: OwnedFd,
}

/// Owned 2D Vulkan image + view + memory + current layout.
pub struct Image2D {
    /// Image handle.
    pub handle: vk::Image,
    /// Image view handle.
    pub view: vk::ImageView,
    /// Backing memory handle.
    pub memory: vk::DeviceMemory,
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Image aspect flags (`COLOR` or `DEPTH`).
    pub aspect: vk::ImageAspectFlags,
    /// Last recorded image layout.
    pub layout: vk::ImageLayout,
}

/// Owned Vulkan compute pipeline + layout + descriptor set layout.
pub struct ComputePipeline {
    /// Descriptor set layout.
    pub ds_layout: vk::DescriptorSetLayout,
    /// Pipeline layout.
    pub layout: vk::PipelineLayout,
    /// Compute pipeline handle.
    pub pipeline: vk::Pipeline,
}

/// Acquires an additional kernel reference on a live Android `AHardwareBuffer*`.
#[cfg(target_os = "android")]
pub(crate) fn acquire_ahb(ahb: *mut std::ffi::c_void) {
    #[link(name = "android")]
    unsafe extern "C" {
        fn AHardwareBuffer_acquire(buffer: *mut std::ffi::c_void);
    }
    if !ahb.is_null() {
        // SAFETY: `ahb` is a live `AHardwareBuffer*` owned by an active `AhbRing` slot.
        unsafe { AHardwareBuffer_acquire(ahb) };
    }
}

/// Releases one kernel reference on an Android `AHardwareBuffer*`.
#[cfg(target_os = "android")]
pub(crate) fn release_ahb(ahb: *mut std::ffi::c_void) {
    #[link(name = "android")]
    unsafe extern "C" {
        fn AHardwareBuffer_release(buffer: *mut std::ffi::c_void);
    }
    if !ahb.is_null() {
        // SAFETY: Caller holds an acquired `AHardwareBuffer` reference for `ahb`.
        unsafe { AHardwareBuffer_release(ahb) };
    }
}

fn load_entry() -> Result<ash::Entry, String> {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        let mut candidates: Vec<std::path::PathBuf> = Vec::new();
        if let Ok(exe) = std::env::current_exe() {
            #[cfg(target_os = "macos")]
            if let Some(contents) = exe.parent().and_then(Path::parent) {
                candidates.push(contents.join("Frameworks/libMoltenVK.dylib"));
            }
            #[cfg(target_os = "ios")]
            if let Some(dir) = exe.parent() {
                candidates.push(dir.join("Frameworks/MoltenVK.framework/MoltenVK"));
                candidates.push(dir.join("Frameworks/libMoltenVK.dylib"));
            }
        }
        #[cfg(target_os = "macos")]
        {
            if let Ok(sdk) = std::env::var("VULKAN_SDK")
                && !sdk.is_empty()
            {
                let sdk_lib = Path::new(&sdk).join("lib");
                candidates.push(sdk_lib.join("libvulkan.1.dylib"));
                candidates.push(sdk_lib.join("libMoltenVK.dylib"));
            }
            candidates.extend(
                [
                    "libvulkan.1.dylib",
                    "libvulkan.dylib",
                    "/opt/homebrew/lib/libvulkan.1.dylib",
                    "/opt/homebrew/lib/libMoltenVK.dylib",
                    "/opt/homebrew/opt/molten-vk/lib/libMoltenVK.dylib",
                    "/usr/local/lib/libvulkan.1.dylib",
                    "/usr/local/lib/libMoltenVK.dylib",
                ]
                .map(std::path::PathBuf::from),
            );
        }
        for path in &candidates {
            // SAFETY: Loading a platform Vulkan/MoltenVK loader dynamic library from a known path.
            if let Ok(entry) = unsafe { ash::Entry::load_from(path) } {
                return Ok(entry);
            }
        }
    }
    // SAFETY: Loading the system Vulkan loader shared library has no preconditions.
    unsafe { ash::Entry::load() }.map_err(|e| format!("Vulkan loader unavailable: {e}"))
}

fn create_instance(entry: &ash::Entry) -> Result<ash::Instance, String> {
    let app_name = CString::new("gcemu").map_err(|e| e.to_string())?;
    let app_info = vk::ApplicationInfo::default()
        .application_name(&app_name)
        .application_version(vk::make_api_version(0, 0, 1, 0))
        .engine_name(&app_name)
        .engine_version(vk::make_api_version(0, 0, 1, 0))
        .api_version(vk::API_VERSION_1_1);

    #[allow(unused_mut)]
    let mut exts: Vec<*const std::ffi::c_char> = Vec::new();
    #[allow(unused_mut)]
    let mut flags = vk::InstanceCreateFlags::empty();

    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        // SAFETY: Querying available instance extensions before instance creation.
        if let Ok(avail) = unsafe { entry.enumerate_instance_extension_properties(None) } {
            let port = ash::khr::portability_enumeration::NAME;
            if avail.iter().any(|p| {
                // SAFETY: `extension_name` is a NUL-terminated fixed-size C string from Vulkan.
                unsafe { CStr::from_ptr(p.extension_name.as_ptr()) == port }
            }) {
                exts.push(port.as_ptr());
                flags |= vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR;
            }
        }
    }

    let create_info = vk::InstanceCreateInfo::default()
        .application_info(&app_info)
        .enabled_extension_names(&exts)
        .flags(flags);
    // SAFETY: `create_info`, `app_info`, and `exts` borrow live data for the call duration.
    unsafe { entry.create_instance(&create_info, None) }
        .map_err(|e| format!("vkCreateInstance failed: {e}"))
}

/// Enumerates Vulkan 1.1+ physical devices supporting both graphics and compute queues.
///
/// # Errors
/// Returns an error if no Vulkan loader is installed or device enumeration fails.
pub fn enumerate_devices() -> Result<Vec<DeviceInfo>, String> {
    let entry = load_entry()?;
    let instance = create_instance(&entry)?;
    // SAFETY: `instance` is valid and destroyed before returning.
    let phys = unsafe { instance.enumerate_physical_devices() }
        .map_err(|e| format!("vkEnumeratePhysicalDevices failed: {e}"))?;
    let mut out = Vec::new();
    for (index, pd) in phys.into_iter().enumerate() {
        // SAFETY: `pd` is a valid physical device returned by `instance`.
        let props = unsafe { instance.get_physical_device_properties(pd) };
        if props.api_version < vk::API_VERSION_1_1 {
            continue;
        }
        // SAFETY: `pd` is valid.
        let families = unsafe { instance.get_physical_device_queue_family_properties(pd) };
        let ok = families.iter().any(|q| {
            q.queue_count > 0
                && q.queue_flags.contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
        });
        if !ok {
            continue;
        }
        // SAFETY: `device_name` is a NUL-terminated fixed-size C string from Vulkan.
        let name =
            unsafe { CStr::from_ptr(props.device_name.as_ptr()) }.to_string_lossy().into_owned();
        let kind = match props.device_type {
            vk::PhysicalDeviceType::DISCRETE_GPU => DeviceKind::Discrete,
            vk::PhysicalDeviceType::INTEGRATED_GPU => DeviceKind::Integrated,
            vk::PhysicalDeviceType::VIRTUAL_GPU => DeviceKind::Virtual,
            vk::PhysicalDeviceType::CPU => DeviceKind::Cpu,
            _ => DeviceKind::Other,
        };
        out.push(DeviceInfo { index, name, kind });
    }
    // SAFETY: No child Vulkan objects remain alive on `instance`.
    unsafe { instance.destroy_instance(None) };
    Ok(out)
}

/// Complete Vulkan 1.1+ device context owned by the dedicated `"gc-gx-vk"` render thread.
pub struct VkContext {
    _entry: ash::Entry,
    instance: ash::Instance,
    _physical: vk::PhysicalDevice,
    /// Logical Vulkan device handle.
    pub device: ash::Device,
    /// Graphics + compute queue handle.
    pub queue: vk::Queue,
    /// Queue family index.
    pub queue_family: u32,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    /// Maximum supported sampler anisotropy (`>= 1.0`).
    pub max_anisotropy: f32,
    /// Whether physical device supports `depthClamp`.
    pub supports_depth_clamp: bool,
    /// Whether physical device supports `shaderClipDistance` (required alongside `depthClamp`).
    pub supports_clip_distance: bool,
    /// Whether physical device supports `logicOp`.
    pub supports_logic_op: bool,
    /// Whether physical device supports `dualSrcBlend`.
    pub supports_dual_src_blend: bool,
    /// Selected adapter metadata.
    pub device_info: DeviceInfo,
    /// Physical device UUID (for zero-copy GL/Vulkan sharing match).
    pub device_uuid: [u8; 16],
    /// Driver UUID (for zero-copy GL/Vulkan sharing match).
    pub driver_uuid: [u8; 16],
    /// Whether Unix opaque external memory/semaphore FD export is enabled.
    pub supports_sharing: bool,
    /// Whether Linux DMA-BUF external memory FD export is enabled.
    pub supports_dmabuf: bool,
    /// Whether macOS MoltenVK `VK_EXT_metal_objects` `IOSurface` zero-copy export is enabled.
    pub supports_iosurface: bool,
    /// Whether Android `VK_ANDROID_external_memory_android_hardware_buffer` + `SYNC_FD`
    /// zero-copy export is enabled.
    pub supports_android_ahb: bool,
    #[cfg(unix)]
    ext_mem_fd: Option<ash::khr::external_memory_fd::Device>,
    #[cfg(unix)]
    ext_sem_fd: Option<ash::khr::external_semaphore_fd::Device>,
    #[cfg(target_os = "macos")]
    ext_metal_objects: Option<ash::ext::metal_objects::Device>,
    #[cfg(target_os = "android")]
    ext_ahb: Option<ash::android::external_memory_android_hardware_buffer::Device>,

    /// Command pool for the render thread.
    pub cmd_pool: vk::CommandPool,
    /// Descriptor pool for graphics and compute descriptor sets.
    pub desc_pool: vk::DescriptorPool,
    /// Disk-persisted `VkPipelineCache`.
    pub pipeline_cache: vk::PipelineCache,
    /// Main EFB render pass (`R8G8B8A8_UNORM` color + `D32_SFLOAT` depth, `LOAD_OP_LOAD`).
    pub render_pass: vk::RenderPass,
    /// TBDR-friendly EFB clear render pass (`LOAD_OP_CLEAR` + `STORE_OP_STORE`) avoiding
    /// wasted RAM-to-tile loads on Apple Silicon (MoltenVK) and Android Mali GPUs.
    pub render_pass_clear: vk::RenderPass,
    /// Graphics descriptor set layout (`binding 0 = SSBO`, `1 = UBO_DYNAMIC`, `2 = sampler2D[8]`).
    pub ds_layout_gfx: vk::DescriptorSetLayout,
    /// Graphics pipeline layout.
    pub pipe_layout_gfx: vk::PipelineLayout,
    /// Precompiled Uber-Vertex shader module.
    pub vert_uber_mod: vk::ShaderModule,
    /// Precompiled Uber-Fragment shader module (16-stage TEV).
    pub frag_uber_mod: vk::ShaderModule,
    /// Compute pipeline for Bob/Blend/Weave deinterlace + EFB-to-XFB blit.
    pub cp_deint: ComputePipeline,
    /// Compute pipeline for FXAA post-processing.
    pub cp_fxaa: ComputePipeline,
    /// Compute pipeline for GPU-resident EFB-to-Texture conversion.
    pub cp_efb_copy: ComputePipeline,
}

impl VkContext {
    /// Initializes a Vulkan 1.1+ context on the best available physical device,
    /// loading an existing `VkPipelineCache` from `cache_dir` if provided.
    ///
    /// # Errors
    /// Returns a descriptive error string when no suitable Vulkan 1.1+ GPU is found.
    pub fn new(cache_dir: Option<&Path>) -> Result<Self, String> {
        let entry = load_entry()?;
        let instance = create_instance(&entry)?;

        // SAFETY: `instance` is valid.
        let phys_list = unsafe { instance.enumerate_physical_devices() }
            .map_err(|e| format!("vkEnumeratePhysicalDevices failed: {e}"))?;

        let mut best: Option<(u32, usize, vk::PhysicalDevice, u32, DeviceInfo)> = None;
        for (idx, pd) in phys_list.into_iter().enumerate() {
            // SAFETY: `pd` belongs to `instance`.
            let props = unsafe { instance.get_physical_device_properties(pd) };
            if props.api_version < vk::API_VERSION_1_1 {
                continue;
            }
            // SAFETY: `pd` is valid.
            let families = unsafe { instance.get_physical_device_queue_family_properties(pd) };
            let Some(qf) = families.iter().position(|q| {
                q.queue_count > 0
                    && q.queue_flags.contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
            }) else {
                continue;
            };
            let (score, kind) = match props.device_type {
                vk::PhysicalDeviceType::DISCRETE_GPU => (4, DeviceKind::Discrete),
                vk::PhysicalDeviceType::INTEGRATED_GPU => (3, DeviceKind::Integrated),
                vk::PhysicalDeviceType::VIRTUAL_GPU => (2, DeviceKind::Virtual),
                vk::PhysicalDeviceType::CPU => (1, DeviceKind::Cpu),
                _ => (0, DeviceKind::Other),
            };
            // SAFETY: `device_name` is a NUL-terminated C string from Vulkan.
            let name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            if best.as_ref().is_none_or(|b| score > b.0) {
                best = Some((score, idx, pd, qf as u32, DeviceInfo { index: idx, name, kind }));
            }
        }

        let Some((_, _, physical, queue_family, device_info)) = best else {
            // SAFETY: Destroying instance before returning error.
            unsafe { instance.destroy_instance(None) };
            return Err("No Vulkan 1.1+ device with graphics and compute queue found".into());
        };

        // SAFETY: `physical` is valid.
        let props = unsafe { instance.get_physical_device_properties(physical) };
        // SAFETY: `physical` is valid.
        let feats = unsafe { instance.get_physical_device_features(physical) };
        // SAFETY: `physical` is valid.
        let mem_props = unsafe { instance.get_physical_device_memory_properties(physical) };

        let mut id_props = vk::PhysicalDeviceIDProperties::default();
        let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut id_props);
        // SAFETY: `physical` is valid and `props2` has a valid pNext chain (`id_props`).
        unsafe { instance.get_physical_device_properties2(physical, &mut props2) };
        let device_uuid = id_props.device_uuid;
        let driver_uuid = id_props.driver_uuid;

        // SAFETY: `physical` is valid.
        let avail_exts =
            unsafe { instance.enumerate_device_extension_properties(physical) }.unwrap_or_default();
        let has_ext = |target: &CStr| -> bool {
            avail_exts.iter().any(|p| {
                // SAFETY: `extension_name` is a NUL-terminated fixed-size C string from Vulkan.
                unsafe { CStr::from_ptr(p.extension_name.as_ptr()) == target }
            })
        };

        #[cfg_attr(not(unix), allow(unused_mut))]
        let mut dev_exts: Vec<*const std::ffi::c_char> = Vec::new();
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        {
            let port_sub = ash::khr::portability_subset::NAME;
            if has_ext(port_sub) {
                dev_exts.push(port_sub.as_ptr());
            }
        }
        #[cfg(target_os = "macos")]
        let supports_iosurface = {
            let metal_obj = ash::ext::metal_objects::NAME;
            if has_ext(metal_obj) {
                dev_exts.push(metal_obj.as_ptr());
                true
            } else {
                false
            }
        };
        #[cfg(not(target_os = "macos"))]
        let supports_iosurface = false;

        #[cfg(unix)]
        let (supports_sharing, supports_dmabuf, supports_android_ahb) = {
            let mem_fd = ash::khr::external_memory_fd::NAME;
            let sem_fd = ash::khr::external_semaphore_fd::NAME;
            let dma_buf = ash::ext::external_memory_dma_buf::NAME;
            let can_export_buf = |handle_type: vk::ExternalMemoryHandleTypeFlags,
                                  usage: vk::BufferUsageFlags|
             -> bool {
                let info = vk::PhysicalDeviceExternalBufferInfo::default()
                    .usage(usage)
                    .handle_type(handle_type);
                let mut ext_props = vk::ExternalBufferProperties::default();
                // SAFETY: `physical` is valid and `info`/`ext_props` are valid Vulkan 1.1 structs.
                unsafe {
                    instance.get_physical_device_external_buffer_properties(
                        physical,
                        &info,
                        &mut ext_props,
                    );
                }
                ext_props
                    .external_memory_properties
                    .external_memory_features
                    .contains(vk::ExternalMemoryFeatureFlags::EXPORTABLE)
            };
            let sem_features =
                |handle_type: vk::ExternalSemaphoreHandleTypeFlags| -> vk::ExternalSemaphoreFeatureFlags {
                    let info = vk::PhysicalDeviceExternalSemaphoreInfo::default()
                        .handle_type(handle_type);
                    let mut ext_props = vk::ExternalSemaphoreProperties::default();
                    // SAFETY: `physical` is valid and `info`/`ext_props` are valid Vulkan 1.1 structs.
                    unsafe {
                        instance.get_physical_device_external_semaphore_properties(
                            physical,
                            &info,
                            &mut ext_props,
                        );
                    }
                    ext_props.external_semaphore_features
                };
            let sharing_usage = vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::TRANSFER_DST
                | vk::BufferUsageFlags::TRANSFER_SRC;
            let dmabuf_usage = vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::TRANSFER_DST
                | vk::BufferUsageFlags::TRANSFER_SRC;
            let sharing = has_ext(mem_fd)
                && has_ext(sem_fd)
                && can_export_buf(vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD, sharing_usage)
                && sem_features(vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD)
                    .contains(vk::ExternalSemaphoreFeatureFlags::EXPORTABLE);
            let dmabuf = has_ext(mem_fd)
                && has_ext(dma_buf)
                && can_export_buf(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT, dmabuf_usage);

            #[cfg(target_os = "android")]
            let android_ahb = {
                let ahb_ext = ash::android::external_memory_android_hardware_buffer::NAME;
                let sync_feats = sem_features(vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD);
                let sync_fd_ok = sync_feats.contains(
                    vk::ExternalSemaphoreFeatureFlags::EXPORTABLE
                        | vk::ExternalSemaphoreFeatureFlags::IMPORTABLE,
                );
                let mut ext_img_info = vk::PhysicalDeviceExternalImageFormatInfo::default()
                    .handle_type(
                        vk::ExternalMemoryHandleTypeFlags::ANDROID_HARDWARE_BUFFER_ANDROID,
                    );
                let img_info = vk::PhysicalDeviceImageFormatInfo2::default()
                    .format(vk::Format::R8G8B8A8_UNORM)
                    .ty(vk::ImageType::TYPE_2D)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(
                        vk::ImageUsageFlags::TRANSFER_DST
                            | vk::ImageUsageFlags::TRANSFER_SRC
                            | vk::ImageUsageFlags::SAMPLED,
                    )
                    .push_next(&mut ext_img_info);
                let mut ext_img_props = vk::ExternalImageFormatProperties::default();
                let mut img_props =
                    vk::ImageFormatProperties2::default().push_next(&mut ext_img_props);
                // SAFETY: `physical` is valid and `img_info`/`img_props` pNext chains stay live.
                let img_ok = unsafe {
                    instance.get_physical_device_image_format_properties2(
                        physical,
                        &img_info,
                        &mut img_props,
                    )
                }
                .is_ok()
                    && ext_img_props
                        .external_memory_properties
                        .external_memory_features
                        .contains(vk::ExternalMemoryFeatureFlags::EXPORTABLE);
                let ok = has_ext(ahb_ext) && has_ext(sem_fd) && sync_fd_ok && img_ok;
                if ok {
                    dev_exts.push(ahb_ext.as_ptr());
                    let qff = vk::EXT_QUEUE_FAMILY_FOREIGN_NAME;
                    if has_ext(qff) {
                        dev_exts.push(qff.as_ptr());
                    }
                }
                ok
            };
            #[cfg(not(target_os = "android"))]
            let android_ahb = false;

            if sharing || dmabuf {
                dev_exts.push(mem_fd.as_ptr());
            }
            if sharing || android_ahb {
                dev_exts.push(sem_fd.as_ptr());
            }
            if dmabuf {
                dev_exts.push(dma_buf.as_ptr());
            }
            (sharing, dmabuf, android_ahb)
        };
        #[cfg(not(unix))]
        let (supports_sharing, supports_dmabuf, supports_android_ahb) = {
            let _ = &has_ext;
            (false, false, false)
        };

        let mut enabled_feats = vk::PhysicalDeviceFeatures::default();
        let max_anisotropy = if feats.sampler_anisotropy != 0 {
            enabled_feats.sampler_anisotropy = vk::TRUE;
            props.limits.max_sampler_anisotropy.max(1.0)
        } else {
            1.0
        };
        let supports_depth_clamp = feats.depth_clamp != 0;
        if supports_depth_clamp {
            enabled_feats.depth_clamp = vk::TRUE;
        }
        let supports_clip_distance = feats.shader_clip_distance != 0;
        if supports_clip_distance {
            enabled_feats.shader_clip_distance = vk::TRUE;
        }
        let supports_logic_op = feats.logic_op != 0;
        if supports_logic_op {
            enabled_feats.logic_op = vk::TRUE;
        }
        let supports_dual_src_blend = feats.dual_src_blend != 0;
        if supports_dual_src_blend {
            enabled_feats.dual_src_blend = vk::TRUE;
        }

        let priorities = [1.0f32];
        let q_info = vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family)
            .queue_priorities(&priorities);
        let d_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(std::slice::from_ref(&q_info))
            .enabled_extension_names(&dev_exts)
            .enabled_features(&enabled_feats);

        // SAFETY: `physical` and `d_info` are valid for logical device creation.
        let device = unsafe { instance.create_device(physical, &d_info, None) }.map_err(|e| {
            // SAFETY: Clean up instance on failure.
            unsafe { instance.destroy_instance(None) };
            format!("vkCreateDevice failed: {e}")
        })?;

        // SAFETY: `queue_family` was requested with 1 queue in `d_info`.
        let queue = unsafe { device.get_device_queue(queue_family, 0) };

        #[cfg(unix)]
        let ext_mem_fd = (supports_sharing || supports_dmabuf)
            .then(|| ash::khr::external_memory_fd::Device::new(&instance, &device));
        #[cfg(unix)]
        let ext_sem_fd = (supports_sharing || supports_android_ahb)
            .then(|| ash::khr::external_semaphore_fd::Device::new(&instance, &device));
        #[cfg(target_os = "macos")]
        let ext_metal_objects =
            supports_iosurface.then(|| ash::ext::metal_objects::Device::new(&instance, &device));
        #[cfg(target_os = "android")]
        let ext_ahb = supports_android_ahb.then(|| {
            ash::android::external_memory_android_hardware_buffer::Device::new(&instance, &device)
        });

        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(queue_family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        // SAFETY: `device` is valid.
        let cmd_pool = unsafe { device.create_command_pool(&pool_info, None) }
            .map_err(|e| format!("vkCreateCommandPool failed: {e}"))?;

        let pool_sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: 128,
            },
            vk::DescriptorPoolSize { ty: vk::DescriptorType::UNIFORM_BUFFER, descriptor_count: 64 },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC,
                descriptor_count: 256,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                descriptor_count: 256,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLED_IMAGE,
                descriptor_count: 512,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_IMAGE,
                descriptor_count: 256,
            },
        ];
        let dp_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(256)
            .pool_sizes(&pool_sizes)
            .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET);
        // SAFETY: `device` is valid.
        let desc_pool = unsafe { device.create_descriptor_pool(&dp_info, None) }
            .map_err(|e| format!("vkCreateDescriptorPool failed: {e}"))?;

        let init_cache_bytes = cache_dir.map(load_pipeline_cache_bytes).unwrap_or_default();
        let pc_info = vk::PipelineCacheCreateInfo::default().initial_data(&init_cache_bytes);
        // SAFETY: `device` is valid and `init_cache_bytes` stays alive for the call.
        let pipeline_cache = unsafe { device.create_pipeline_cache(&pc_info, None) }
            .map_err(|e| format!("vkCreatePipelineCache failed: {e}"))?;

        let render_pass = create_efb_render_pass(&device, vk::AttachmentLoadOp::LOAD)?;
        let render_pass_clear = create_efb_render_pass(&device, vk::AttachmentLoadOp::CLEAR)?;
        let (ds_layout_gfx, pipe_layout_gfx) = create_gfx_layouts(&device)?;
        let vert_uber_mod = create_shader_module(
            &device,
            &build_uber_vertex_spirv_with_caps(supports_depth_clamp && supports_clip_distance),
        )?;
        let frag_uber_mod = create_shader_module(&device, &build_uber_fragment_spirv())?;
        let cp_deint = create_compute_pipeline(
            &device,
            pipeline_cache,
            &build_deinterlace_blit_spirv(),
            4,
            false,
        )?;
        let cp_fxaa = create_compute_pipeline(
            &device,
            pipeline_cache,
            &build_fxaa_compute_spirv(),
            3,
            false,
        )?;
        let cp_efb_copy =
            create_efb_copy_compute_pipeline(&device, pipeline_cache, &build_efb_copy_tex_spirv())?;

        Ok(Self {
            _entry: entry,
            instance,
            _physical: physical,
            device,
            queue,
            queue_family,
            mem_props,
            max_anisotropy,
            supports_depth_clamp,
            supports_clip_distance,
            supports_logic_op,
            supports_dual_src_blend,
            device_info,
            device_uuid,
            driver_uuid,
            supports_sharing,
            supports_dmabuf,
            supports_iosurface,
            supports_android_ahb,
            #[cfg(unix)]
            ext_mem_fd,
            #[cfg(unix)]
            ext_sem_fd,
            #[cfg(target_os = "macos")]
            ext_metal_objects,
            #[cfg(target_os = "android")]
            ext_ahb,
            cmd_pool,
            desc_pool,
            pipeline_cache,
            render_pass,
            render_pass_clear,
            ds_layout_gfx,
            pipe_layout_gfx,
            vert_uber_mod,
            frag_uber_mod,
            cp_deint,
            cp_fxaa,
            cp_efb_copy,
        })
    }

    /// Persists the `VkPipelineCache` binary blob into `<cache_dir>/vk-pipeline-cache.bin`.
    pub fn persist_pipeline_cache(&self, cache_dir: &Path) -> Result<(), String> {
        // SAFETY: `device` and `pipeline_cache` are valid.
        let data = unsafe { self.device.get_pipeline_cache_data(self.pipeline_cache) }
            .map_err(|e| format!("vkGetPipelineCacheData failed: {e}"))?;
        save_pipeline_cache_bytes(cache_dir, &data)
    }

    /// Waits for all queued GPU commands on this device to complete.
    pub fn wait_idle(&self) {
        // SAFETY: `device` is valid.
        let _ = unsafe { self.device.device_wait_idle() };
    }

    fn find_memory_type_tiers(
        &self,
        type_bits: u32,
        tiers: &[vk::MemoryPropertyFlags],
    ) -> Result<u32, String> {
        for &want in tiers {
            for i in 0..self.mem_props.memory_type_count {
                if (type_bits & (1 << i)) != 0
                    && self.mem_props.memory_types[i as usize].property_flags.contains(want)
                {
                    return Ok(i);
                }
            }
        }
        Err("No compatible Vulkan memory type found".into())
    }

    fn find_memory_type(
        &self,
        type_bits: u32,
        required: vk::MemoryPropertyFlags,
        preferred: vk::MemoryPropertyFlags,
    ) -> Result<u32, String> {
        if preferred.is_empty() {
            self.find_memory_type_tiers(type_bits, &[required])
        } else {
            self.find_memory_type_tiers(type_bits, &[required | preferred, required])
        }
    }

    /// Allocates a Vulkan buffer with optional persistent host mapping.
    pub fn create_buffer(
        &self,
        size: u64,
        usage: vk::BufferUsageFlags,
        mem: BufferMem,
    ) -> Result<Buffer, String> {
        let size = size.max(256);
        let b_info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: `device` is valid.
        let handle = unsafe { self.device.create_buffer(&b_info, None) }
            .map_err(|e| format!("vkCreateBuffer failed: {e}"))?;
        // SAFETY: `handle` is valid.
        let req = unsafe { self.device.get_buffer_memory_requirements(handle) };
        let hc = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let hcc = hc | vk::MemoryPropertyFlags::HOST_CACHED;
        let dl = vk::MemoryPropertyFlags::DEVICE_LOCAL;
        let (mem_type, fallback_required) = match mem {
            BufferMem::DeviceLocal => {
                (self.find_memory_type_tiers(req.memory_type_bits, &[dl])?, None)
            }
            BufferMem::HostUpload => {
                (self.find_memory_type_tiers(req.memory_type_bits, &[hc | dl, hc])?, Some(hc))
            }
            // Prefer UMA `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT | HOST_CACHED`
            // (Apple Silicon `MTLStorageModeShared` and Android Mali unified RAM), then
            // cached host RAM (discrete GPUs), then plain host-coherent RAM.
            BufferMem::HostCachedUpload | BufferMem::HostReadback => {
                (self.find_memory_type_tiers(req.memory_type_bits, &[hcc | dl, hcc, hc])?, Some(hc))
            }
        };
        let alloc_info =
            vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(mem_type);
        // SAFETY: `alloc_info` uses valid size and memory type index from `req`.
        let memory = match unsafe { self.device.allocate_memory(&alloc_info, None) } {
            Ok(m) => m,
            Err(_) if fallback_required.is_some() => {
                // Retry on plain `HOST_VISIBLE | HOST_COHERENT` heap (e.g. when 256 MiB BAR is full).
                let fallback_type = self.find_memory_type_tiers(
                    req.memory_type_bits,
                    &[fallback_required.unwrap_or(hc)],
                )?;
                let fb_alloc = vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(fallback_type);
                // SAFETY: `fb_alloc` uses valid size and fallback memory type index from `req`.
                unsafe { self.device.allocate_memory(&fb_alloc, None) }.map_err(|e| {
                    // SAFETY: Clean up buffer on allocation failure.
                    unsafe { self.device.destroy_buffer(handle, None) };
                    format!("vkAllocateMemory failed: {e}")
                })?
            }
            Err(e) => {
                // SAFETY: Clean up buffer on allocation failure.
                unsafe { self.device.destroy_buffer(handle, None) };
                return Err(format!("vkAllocateMemory failed: {e}"));
            }
        };
        // SAFETY: `handle` and `memory` were just created with matching requirements.
        unsafe { self.device.bind_buffer_memory(handle, memory, 0) }
            .map_err(|e| format!("vkBindBufferMemory failed: {e}"))?;

        let mapped = if matches!(
            mem,
            BufferMem::HostUpload | BufferMem::HostCachedUpload | BufferMem::HostReadback
        ) {
            // SAFETY: `memory` is host-visible and mapped exclusively for `size` bytes.
            let raw =
                unsafe { self.device.map_memory(memory, 0, size, vk::MemoryMapFlags::empty()) }
                    .map_err(|e| format!("vkMapMemory failed: {e}"))?;
            NonNull::new(raw.cast::<u8>())
        } else {
            None
        };

        Ok(Buffer {
            handle,
            memory,
            size,
            #[cfg(unix)]
            allocation_size: req.size,
            #[cfg(unix)]
            dedicated: false,
            mapped,
        })
    }

    /// Destroys an owned [`Buffer`] and frees its memory.
    pub fn destroy_buffer(&self, buf: Buffer) {
        if buf.mapped.is_some() {
            // SAFETY: `buf.memory` is currently mapped.
            unsafe { self.device.unmap_memory(buf.memory) };
        }
        // SAFETY: `buf` is owned exclusively and not in use by GPU commands.
        unsafe {
            self.device.destroy_buffer(buf.handle, None);
            self.device.free_memory(buf.memory, None);
        }
    }

    /// Destroys a Vulkan semaphore.
    #[cfg(unix)]
    pub fn destroy_semaphore(&self, sem: vk::Semaphore) {
        // SAFETY: `sem` is no longer referenced by pending submissions.
        unsafe { self.device.destroy_semaphore(sem, None) };
    }

    /// Allocates an exportable opaque-FD buffer + binary semaphores on Unix.
    #[cfg(unix)]
    pub fn create_exportable_buffer(&self, size: u64) -> Result<(Buffer, ExportedHandles), String> {
        let Some(ext_mem) = &self.ext_mem_fd else {
            return Err("VK_KHR_external_memory_fd not enabled".into());
        };
        let Some(ext_sem) = &self.ext_sem_fd else {
            return Err("VK_KHR_external_semaphore_fd not enabled".into());
        };
        let mut ext_buf_info = vk::ExternalMemoryBufferCreateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD);
        let b_info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_DST
                    | vk::BufferUsageFlags::TRANSFER_SRC,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .push_next(&mut ext_buf_info);
        // SAFETY: `device` is valid and `ext_buf_info` stays live for the call.
        let handle = unsafe { self.device.create_buffer(&b_info, None) }
            .map_err(|e| format!("create exportable buffer failed: {e}"))?;
        // SAFETY: `handle` is valid.
        let req = unsafe { self.device.get_buffer_memory_requirements(handle) };
        let mem_type = self.find_memory_type(
            req.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            vk::MemoryPropertyFlags::empty(),
        )?;
        let mut export_info = vk::ExportMemoryAllocateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD);
        let mut ded_info = vk::MemoryDedicatedAllocateInfo::default().buffer(handle);
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type)
            .push_next(&mut export_info)
            .push_next(&mut ded_info);
        // SAFETY: `alloc_info` pNext structs stay live for the call.
        let memory = unsafe { self.device.allocate_memory(&alloc_info, None) }.map_err(|e| {
            // SAFETY: Clean up handle on failure.
            unsafe { self.device.destroy_buffer(handle, None) };
            format!("allocate exportable memory failed: {e}")
        })?;
        // SAFETY: `handle` and `memory` match requirements.
        if let Err(e) = unsafe { self.device.bind_buffer_memory(handle, memory, 0) } {
            // SAFETY: Cleaning up freshly allocated buffer and memory on bind failure.
            unsafe {
                self.device.destroy_buffer(handle, None);
                self.device.free_memory(memory, None);
            }
            return Err(format!("bind exportable buffer failed: {e}"));
        }

        let fd_info = vk::MemoryGetFdInfoKHR::default()
            .memory(memory)
            .handle_type(vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD);
        // SAFETY: `memory` was allocated with `OPAQUE_FD` export flag.
        let raw_mem_fd = match unsafe { ext_mem.get_memory_fd(&fd_info) } {
            Ok(fd) => fd,
            Err(e) => {
                // SAFETY: Cleaning up buffer and memory when FD export fails.
                unsafe {
                    self.device.destroy_buffer(handle, None);
                    self.device.free_memory(memory, None);
                }
                return Err(format!("vkGetMemoryFdKHR failed: {e}"));
            }
        };
        // SAFETY: Vulkan transfers ownership of the newly duplicated FD to us.
        let memory_fd = unsafe { OwnedFd::from_raw_fd(raw_mem_fd) };

        let create_exp_sem = || -> Result<(vk::Semaphore, OwnedFd), String> {
            let mut exp = vk::ExportSemaphoreCreateInfo::default()
                .handle_types(vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD);
            let s_info = vk::SemaphoreCreateInfo::default().push_next(&mut exp);
            // SAFETY: `device` is valid.
            let sem = unsafe { self.device.create_semaphore(&s_info, None) }
                .map_err(|e| format!("create exportable semaphore failed: {e}"))?;
            let g_info = vk::SemaphoreGetFdInfoKHR::default()
                .semaphore(sem)
                .handle_type(vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD);
            // SAFETY: `sem` was created with `OPAQUE_FD` export flag.
            let raw_fd = match unsafe { ext_sem.get_semaphore_fd(&g_info) } {
                Ok(fd) => fd,
                Err(e) => {
                    // SAFETY: Cleaning up semaphore on FD export failure.
                    unsafe { self.device.destroy_semaphore(sem, None) };
                    return Err(format!("vkGetSemaphoreFdKHR failed: {e}"));
                }
            };
            // SAFETY: Vulkan transfers ownership of the new FD to us.
            Ok((sem, unsafe { OwnedFd::from_raw_fd(raw_fd) }))
        };

        let (ready_sem, ready_fd) = match create_exp_sem() {
            Ok(pair) => pair,
            Err(e) => {
                // SAFETY: Cleaning up buffer and memory on semaphore creation failure.
                unsafe {
                    self.device.destroy_buffer(handle, None);
                    self.device.free_memory(memory, None);
                }
                return Err(e);
            }
        };
        let (released_sem, released_fd) = match create_exp_sem() {
            Ok(pair) => pair,
            Err(e) => {
                // SAFETY: Cleaning up buffer, memory, and ready semaphore on failure.
                unsafe {
                    self.device.destroy_semaphore(ready_sem, None);
                    self.device.destroy_buffer(handle, None);
                    self.device.free_memory(memory, None);
                }
                return Err(e);
            }
        };
        let buf = Buffer {
            handle,
            memory,
            size,
            allocation_size: req.size,
            dedicated: true,
            mapped: None,
        };
        Ok((buf, ExportedHandles { memory_fd, ready_sem, ready_fd, released_sem, released_fd }))
    }

    /// Allocates a Linux DRM PRIME DMA-BUF exportable buffer.
    #[cfg(unix)]
    pub fn create_dmabuf_buffer(&self, size: u64) -> Result<(Buffer, OwnedFd), String> {
        let Some(ext_mem) = &self.ext_mem_fd else {
            return Err("VK_KHR_external_memory_fd not enabled".into());
        };
        let mut ext_buf_info = vk::ExternalMemoryBufferCreateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
        let b_info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_DST
                    | vk::BufferUsageFlags::TRANSFER_SRC,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .push_next(&mut ext_buf_info);
        // SAFETY: `device` is valid.
        let handle = unsafe { self.device.create_buffer(&b_info, None) }
            .map_err(|e| format!("create dmabuf buffer failed: {e}"))?;
        // SAFETY: `handle` is valid.
        let req = unsafe { self.device.get_buffer_memory_requirements(handle) };
        let mem_type = self.find_memory_type(
            req.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            vk::MemoryPropertyFlags::empty(),
        )?;
        let mut export_info = vk::ExportMemoryAllocateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type)
            .push_next(&mut export_info);
        // SAFETY: `alloc_info` is valid.
        let memory = unsafe { self.device.allocate_memory(&alloc_info, None) }.map_err(|e| {
            // SAFETY: Clean up buffer handle on allocation failure.
            unsafe { self.device.destroy_buffer(handle, None) };
            format!("allocate dmabuf memory failed: {e}")
        })?;
        // SAFETY: `handle` and `memory` match.
        if let Err(e) = unsafe { self.device.bind_buffer_memory(handle, memory, 0) } {
            // SAFETY: Clean up buffer and memory on bind failure.
            unsafe {
                self.device.destroy_buffer(handle, None);
                self.device.free_memory(memory, None);
            }
            return Err(format!("bind dmabuf buffer failed: {e}"));
        }

        let fd_info = vk::MemoryGetFdInfoKHR::default()
            .memory(memory)
            .handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
        // SAFETY: `memory` was allocated with `DMA_BUF_EXT` export flag.
        let raw_fd = match unsafe { ext_mem.get_memory_fd(&fd_info) } {
            Ok(fd) => fd,
            Err(e) => {
                // SAFETY: Clean up buffer and memory on DMA-BUF FD export failure.
                unsafe {
                    self.device.destroy_buffer(handle, None);
                    self.device.free_memory(memory, None);
                }
                return Err(format!("vkGetMemoryFdKHR(DMA_BUF) failed: {e}"));
            }
        };
        // SAFETY: Vulkan transfers ownership of the DMA-BUF FD to us.
        let fd = unsafe { OwnedFd::from_raw_fd(raw_fd) };
        let buf = Buffer {
            handle,
            memory,
            size,
            allocation_size: req.size,
            dedicated: false,
            mapped: None,
        };
        Ok((buf, fd))
    }

    /// Allocates a macOS MoltenVK `VkImage` (`R8G8B8A8_UNORM`) backed by a fresh `IOSurface`
    /// via `VK_EXT_metal_objects` (`VkImportMetalIOSurfaceInfoEXT` + `VkExportMetalIOSurfaceInfoEXT`).
    ///
    /// Returns `(image, memory, iosurface_ref, iosurface_id, bytes_per_row)`.
    #[cfg(target_os = "macos")]
    #[allow(clippy::type_complexity)]
    pub fn create_iosurface_image(
        &self,
        width: u32,
        height: u32,
    ) -> Result<(vk::Image, vk::DeviceMemory, *mut std::ffi::c_void, u32, u32), String> {
        #[link(name = "IOSurface", kind = "framework")]
        unsafe extern "C" {
            fn IOSurfaceGetID(buffer: *mut std::ffi::c_void) -> u32;
            fn IOSurfaceGetBytesPerRow(buffer: *mut std::ffi::c_void) -> usize;
        }

        let Some(ext_metal) = &self.ext_metal_objects else {
            return Err("VK_EXT_metal_objects not enabled".into());
        };
        let w = width.max(1);
        let h = height.max(1);
        let mut import_iosurface =
            vk::ImportMetalIOSurfaceInfoEXT::default().io_surface(std::ptr::null_mut());
        let mut export_flag = vk::ExportMetalObjectCreateInfoEXT::default()
            .export_object_type(vk::ExportMetalObjectTypeFlagsEXT::METAL_IOSURFACE);
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .extent(vk::Extent3D { width: w, height: h, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(
                vk::ImageUsageFlags::TRANSFER_DST
                    | vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::SAMPLED,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .push_next(&mut import_iosurface)
            .push_next(&mut export_flag);
        // SAFETY: `device` is valid and `import_iosurface`/`export_flag` stay live for the call.
        let handle = unsafe { self.device.create_image(&info, None) }
            .map_err(|e| format!("vkCreateImage(IOSurface) failed: {e}"))?;
        // SAFETY: `handle` is valid.
        let req = unsafe { self.device.get_image_memory_requirements(handle) };
        let mem_type = match self.find_memory_type(
            req.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            vk::MemoryPropertyFlags::empty(),
        ) {
            Ok(mt) => mt,
            Err(e) => {
                // SAFETY: Clean up image handle on memory-type lookup failure.
                unsafe { self.device.destroy_image(handle, None) };
                return Err(e);
            }
        };
        let alloc =
            vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(mem_type);
        // SAFETY: `alloc` uses valid requirements from `handle`.
        let memory = unsafe { self.device.allocate_memory(&alloc, None) }.map_err(|e| {
            // SAFETY: Clean up image handle on allocation failure.
            unsafe { self.device.destroy_image(handle, None) };
            format!("vkAllocateMemory(IOSurface) failed: {e}")
        })?;
        // SAFETY: `handle` and `memory` match requirements.
        if let Err(e) = unsafe { self.device.bind_image_memory(handle, memory, 0) } {
            // SAFETY: Clean up image and memory on bind failure.
            unsafe {
                self.device.destroy_image(handle, None);
                self.device.free_memory(memory, None);
            }
            return Err(format!("vkBindImageMemory(IOSurface) failed: {e}"));
        }

        let mut export_iosurface = vk::ExportMetalIOSurfaceInfoEXT::default().image(handle);
        let mut export_info =
            vk::ExportMetalObjectsInfoEXT::default().push_next(&mut export_iosurface);
        // SAFETY: `handle` was created with `METAL_IOSURFACE` export intent and `export_iosurface`
        // remains pinned on the stack for the duration of `vkExportMetalObjectsEXT`.
        unsafe {
            (ext_metal.fp().export_metal_objects_ext)(ext_metal.device(), &raw mut export_info);
        }
        let io_surface = export_iosurface.io_surface;
        if io_surface.is_null() {
            // SAFETY: Clean up image and memory if MoltenVK returned no IOSurface.
            unsafe {
                self.device.destroy_image(handle, None);
                self.device.free_memory(memory, None);
            }
            return Err("vkExportMetalObjectsEXT returned null IOSurfaceRef".into());
        }
        // SAFETY: `io_surface` is a live `IOSurfaceRef` owned by `handle`.
        let iosurface_id = unsafe { IOSurfaceGetID(io_surface) };
        // SAFETY: `io_surface` is a live `IOSurfaceRef` owned by `handle`.
        let bytes_per_row = (unsafe { IOSurfaceGetBytesPerRow(io_surface) } as u32).max(w * 4);
        Ok((handle, memory, io_surface, iosurface_id, bytes_per_row))
    }

    /// Destroys a raw Vulkan image and its backing device memory (used for `IosurfaceRing` slots).
    #[cfg(target_os = "macos")]
    pub fn destroy_raw_image(&self, image: vk::Image, memory: vk::DeviceMemory) {
        // SAFETY: Device is idle and caller exclusively owns `image` and `memory`.
        unsafe {
            self.device.destroy_image(image, None);
            self.device.free_memory(memory, None);
        }
    }

    /// Allocates an Android Vulkan `VkImage` (`R8G8B8A8_UNORM`) backed by a dedicated
    /// `AHardwareBuffer` (`VK_ANDROID_external_memory_android_hardware_buffer`) plus a
    /// `SYNC_FD`-exportable ready semaphore and a release wait semaphore.
    ///
    /// Returns `(image, memory, ahb_ptr, ready_sem, wait_sem)`.
    #[cfg(target_os = "android")]
    #[allow(clippy::type_complexity)]
    pub fn create_ahb_image(
        &self,
        width: u32,
        height: u32,
    ) -> Result<
        (vk::Image, vk::DeviceMemory, *mut std::ffi::c_void, vk::Semaphore, vk::Semaphore),
        String,
    > {
        #[link(name = "android")]
        unsafe extern "C" {
            fn AHardwareBuffer_release(buffer: *mut std::ffi::c_void);
        }

        let Some(ext_ahb) = &self.ext_ahb else {
            return Err("VK_ANDROID_external_memory_android_hardware_buffer not enabled".into());
        };
        if self.ext_sem_fd.is_none() {
            return Err("VK_KHR_external_semaphore_fd not enabled".into());
        }
        let w = width.max(1);
        let h = height.max(1);
        let mut ext_img = vk::ExternalMemoryImageCreateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::ANDROID_HARDWARE_BUFFER_ANDROID);
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .extent(vk::Extent3D { width: w, height: h, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(
                vk::ImageUsageFlags::TRANSFER_DST
                    | vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::SAMPLED,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .push_next(&mut ext_img);
        // SAFETY: `device` is valid and `ext_img` stays live for the duration of the call.
        let handle = unsafe { self.device.create_image(&info, None) }
            .map_err(|e| format!("vkCreateImage(AHB) failed: {e}"))?;
        // SAFETY: `handle` is valid.
        let req = unsafe { self.device.get_image_memory_requirements(handle) };
        let mem_type = match self.find_memory_type(
            req.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            vk::MemoryPropertyFlags::empty(),
        ) {
            Ok(mt) => mt,
            Err(e) => {
                // SAFETY: Clean up image handle on memory-type lookup failure.
                unsafe { self.device.destroy_image(handle, None) };
                return Err(e);
            }
        };
        let mut export_info = vk::ExportMemoryAllocateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::ANDROID_HARDWARE_BUFFER_ANDROID);
        let mut ded_info = vk::MemoryDedicatedAllocateInfo::default().image(handle);
        // Per Vulkan spec VUID-VkMemoryAllocateInfo-pNext-01874, dedicated AHB export
        // allocations MUST set `allocation_size = 0`.
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(0)
            .memory_type_index(mem_type)
            .push_next(&mut export_info)
            .push_next(&mut ded_info);
        // SAFETY: `alloc` and its pNext structs stay live for the call duration.
        let memory = unsafe { self.device.allocate_memory(&alloc, None) }.map_err(|e| {
            // SAFETY: Clean up image handle on allocation failure.
            unsafe { self.device.destroy_image(handle, None) };
            format!("vkAllocateMemory(AHB) failed: {e}")
        })?;
        // SAFETY: `handle` and `memory` match requirements.
        if let Err(e) = unsafe { self.device.bind_image_memory(handle, memory, 0) } {
            // SAFETY: Clean up image and memory on bind failure.
            unsafe {
                self.device.destroy_image(handle, None);
                self.device.free_memory(memory, None);
            }
            return Err(format!("vkBindImageMemory(AHB) failed: {e}"));
        }

        let ahb_info = vk::MemoryGetAndroidHardwareBufferInfoANDROID::default().memory(memory);
        // SAFETY: `memory` was allocated with `ANDROID_HARDWARE_BUFFER_ANDROID` export flag.
        let raw_ahb = match unsafe { ext_ahb.get_memory_android_hardware_buffer(&ahb_info) } {
            Ok(ptr) if !ptr.is_null() => ptr.cast::<std::ffi::c_void>(),
            Ok(_) => {
                // SAFETY: Clean up image and memory if driver returned a null AHB pointer.
                unsafe {
                    self.device.destroy_image(handle, None);
                    self.device.free_memory(memory, None);
                }
                return Err("vkGetMemoryAndroidHardwareBufferANDROID returned null".into());
            }
            Err(e) => {
                // SAFETY: Clean up image and memory on AHB export failure.
                unsafe {
                    self.device.destroy_image(handle, None);
                    self.device.free_memory(memory, None);
                }
                return Err(format!("vkGetMemoryAndroidHardwareBufferANDROID failed: {e}"));
            }
        };

        let mut exp_sem = vk::ExportSemaphoreCreateInfo::default()
            .handle_types(vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD);
        let ready_info = vk::SemaphoreCreateInfo::default().push_next(&mut exp_sem);
        // SAFETY: `device` is valid and `exp_sem` stays live for the call.
        let ready_sem = match unsafe { self.device.create_semaphore(&ready_info, None) } {
            Ok(s) => s,
            Err(e) => {
                // SAFETY: Release AHB reference and clean up image/memory on failure.
                unsafe {
                    AHardwareBuffer_release(raw_ahb);
                    self.device.destroy_image(handle, None);
                    self.device.free_memory(memory, None);
                }
                return Err(format!("vkCreateSemaphore(SYNC_FD ready) failed: {e}"));
            }
        };

        let wait_info = vk::SemaphoreCreateInfo::default();
        // SAFETY: `device` is valid.
        let wait_sem = match unsafe { self.device.create_semaphore(&wait_info, None) } {
            Ok(s) => s,
            Err(e) => {
                // SAFETY: Release AHB reference and clean up semaphore/image/memory on failure.
                unsafe {
                    self.device.destroy_semaphore(ready_sem, None);
                    AHardwareBuffer_release(raw_ahb);
                    self.device.destroy_image(handle, None);
                    self.device.free_memory(memory, None);
                }
                return Err(format!("vkCreateSemaphore(SYNC_FD wait) failed: {e}"));
            }
        };

        Ok((handle, memory, raw_ahb, ready_sem, wait_sem))
    }

    /// Destroys an Android `AhbRing` slot (`AHardwareBuffer_release`, semaphores, image, memory).
    #[cfg(target_os = "android")]
    pub(crate) fn destroy_ahb_image(
        &self,
        image: vk::Image,
        memory: vk::DeviceMemory,
        ahb: *mut std::ffi::c_void,
        ready_sem: vk::Semaphore,
        wait_sem: vk::Semaphore,
    ) {
        // SAFETY: Device is idle and caller exclusively owns all handles and the AHB ref
        // acquired from `vkGetMemoryAndroidHardwareBufferANDROID`.
        unsafe {
            self.device.destroy_semaphore(ready_sem, None);
            self.device.destroy_semaphore(wait_sem, None);
            release_ahb(ahb);
            self.device.destroy_image(image, None);
            self.device.free_memory(memory, None);
        }
    }

    /// Exports a `SYNC_FD` file descriptor from `sem` after a `vkQueueSubmit` signaling it.
    ///
    /// Returns `Ok(None)` when Vulkan reports `-1` (semaphore already signaled).
    #[cfg(target_os = "android")]
    pub fn export_sync_fd(&self, sem: vk::Semaphore) -> Result<Option<OwnedFd>, String> {
        let Some(ext_sem) = &self.ext_sem_fd else {
            return Err("VK_KHR_external_semaphore_fd not enabled".into());
        };
        let info = vk::SemaphoreGetFdInfoKHR::default()
            .semaphore(sem)
            .handle_type(vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD);
        // SAFETY: `sem` was created with `SYNC_FD` export support and has a pending/completed signal.
        let raw_fd = unsafe { ext_sem.get_semaphore_fd(&info) }
            .map_err(|e| format!("vkGetSemaphoreFdKHR(SYNC_FD) failed: {e}"))?;
        if raw_fd < 0 {
            Ok(None)
        } else {
            // SAFETY: Vulkan transfers ownership of the newly exported sync_file FD to us.
            Ok(Some(unsafe { OwnedFd::from_raw_fd(raw_fd) }))
        }
    }

    /// Imports an OpenGL ES release `SYNC_FD` temporarily into `sem` so the next
    /// `vkQueueSubmit` waiting on `sem` stalls on the GPU until presentation finishes.
    #[cfg(target_os = "android")]
    pub fn import_sync_fd(&self, sem: vk::Semaphore, fd: OwnedFd) -> Result<(), String> {
        let Some(ext_sem) = &self.ext_sem_fd else {
            return Err("VK_KHR_external_semaphore_fd not enabled".into());
        };
        let raw_fd = fd.as_raw_fd();
        let info = vk::ImportSemaphoreFdInfoKHR::default()
            .semaphore(sem)
            .flags(vk::SemaphoreImportFlags::TEMPORARY)
            .handle_type(vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD)
            .fd(raw_fd);
        // SAFETY: `sem` is valid; on success Vulkan assumes ownership of `raw_fd`.
        match unsafe { ext_sem.import_semaphore_fd(&info) } {
            Ok(()) => {
                let _ = fd.into_raw_fd();
                Ok(())
            }
            Err(e) => {
                drop(fd);
                Err(format!("vkImportSemaphoreFdKHR(SYNC_FD) failed: {e}"))
            }
        }
    }

    /// Transitions a raw color `vk::Image` layout with a pipeline barrier.
    #[cfg(any(target_os = "macos", target_os = "android"))]
    #[allow(clippy::too_many_arguments)]
    pub fn transition_raw_image(
        &self,
        cmd: vk::CommandBuffer,
        image: vk::Image,
        old_layout: vk::ImageLayout,
        new_layout: vk::ImageLayout,
        src_access: vk::AccessFlags,
        dst_access: vk::AccessFlags,
        src_stage: vk::PipelineStageFlags,
        dst_stage: vk::PipelineStageFlags,
    ) {
        let barrier = vk::ImageMemoryBarrier::default()
            .old_layout(old_layout)
            .new_layout(new_layout)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            })
            .src_access_mask(src_access)
            .dst_access_mask(dst_access);
        // SAFETY: `cmd` is recording and `image` is valid.
        unsafe {
            self.device.cmd_pipeline_barrier(
                cmd,
                src_stage,
                dst_stage,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier],
            );
        }
    }

    /// Creates a 2D Vulkan image and image view.
    pub fn create_image_2d(
        &self,
        width: u32,
        height: u32,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
        aspect: vk::ImageAspectFlags,
    ) -> Result<Image2D, String> {
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D { width: width.max(1), height: height.max(1), depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        // SAFETY: `device` is valid.
        let handle = unsafe { self.device.create_image(&info, None) }
            .map_err(|e| format!("vkCreateImage failed: {e}"))?;
        // SAFETY: `handle` is valid.
        let req = unsafe { self.device.get_image_memory_requirements(handle) };
        let mem_type = self.find_memory_type(
            req.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            vk::MemoryPropertyFlags::empty(),
        )?;
        let alloc =
            vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(mem_type);
        // SAFETY: `alloc` uses valid requirements.
        let memory = unsafe { self.device.allocate_memory(&alloc, None) }.map_err(|e| {
            // SAFETY: Clean up image handle on error.
            unsafe { self.device.destroy_image(handle, None) };
            format!("vkAllocateMemory(image) failed: {e}")
        })?;
        // SAFETY: `handle` and `memory` match requirements.
        unsafe { self.device.bind_image_memory(handle, memory, 0) }
            .map_err(|e| format!("vkBindImageMemory failed: {e}"))?;

        let view_info = vk::ImageViewCreateInfo::default()
            .image(handle)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: aspect,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        // SAFETY: `handle` is bound to memory and `view_info` matches its format/aspect.
        let view = unsafe { self.device.create_image_view(&view_info, None) }
            .map_err(|e| format!("vkCreateImageView failed: {e}"))?;

        Ok(Image2D {
            handle,
            view,
            memory,
            width: width.max(1),
            height: height.max(1),
            aspect,
            layout: vk::ImageLayout::UNDEFINED,
        })
    }

    /// Destroys an owned [`Image2D`].
    pub fn destroy_image_2d(&self, img: Image2D) {
        // SAFETY: `img` is owned exclusively and idle on the GPU.
        unsafe {
            self.device.destroy_image_view(img.view, None);
            self.device.destroy_image(img.handle, None);
            self.device.free_memory(img.memory, None);
        }
    }

    /// Creates a framebuffer attaching `color` and `depth` to `self.render_pass`.
    pub fn create_framebuffer(
        &self,
        color: &Image2D,
        depth: &Image2D,
    ) -> Result<vk::Framebuffer, String> {
        let attachments = [color.view, depth.view];
        let info = vk::FramebufferCreateInfo::default()
            .render_pass(self.render_pass)
            .attachments(&attachments)
            .width(color.width)
            .height(color.height)
            .layers(1);
        // SAFETY: `color.view` and `depth.view` match `self.render_pass` attachments.
        unsafe { self.device.create_framebuffer(&info, None) }
            .map_err(|e| format!("vkCreateFramebuffer failed: {e}"))
    }

    /// Creates a texture sampler honoring explicit `(mag_linear, min_linear)` filters,
    /// `anisotropy` (`1..=16`), and Flipper wrap modes (`0 = Clamp`, `1 = Repeat`, `2 = Mirror`).
    pub fn create_sampler_with_filters(
        &self,
        mag_linear: bool,
        min_linear: bool,
        anisotropy: u32,
        wrap_s: u8,
        wrap_t: u8,
    ) -> Result<vk::Sampler, String> {
        let mag_filter = if mag_linear { vk::Filter::LINEAR } else { vk::Filter::NEAREST };
        let min_filter = if min_linear { vk::Filter::LINEAR } else { vk::Filter::NEAREST };
        let map_wrap = |w: u8| match w & 3 {
            0 => vk::SamplerAddressMode::CLAMP_TO_EDGE,
            1 => vk::SamplerAddressMode::REPEAT,
            _ => vk::SamplerAddressMode::MIRRORED_REPEAT,
        };
        let aniso_level = (anisotropy.clamp(1, 16) as f32).min(self.max_anisotropy);
        let enable_aniso =
            (mag_linear || min_linear) && aniso_level > 1.0 && self.max_anisotropy > 1.0;
        let info = vk::SamplerCreateInfo::default()
            .mag_filter(mag_filter)
            .min_filter(min_filter)
            .mipmap_mode(if min_linear {
                vk::SamplerMipmapMode::LINEAR
            } else {
                vk::SamplerMipmapMode::NEAREST
            })
            .address_mode_u(map_wrap(wrap_s))
            .address_mode_v(map_wrap(wrap_t))
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .anisotropy_enable(enable_aniso)
            .max_anisotropy(aniso_level)
            .max_lod(vk::LOD_CLAMP_NONE);
        // SAFETY: `device` is valid.
        unsafe { self.device.create_sampler(&info, None) }
            .map_err(|e| format!("vkCreateSampler failed: {e}"))
    }

    /// Creates a texture sampler honoring `filter`, `anisotropy` (`1..=16`), and
    /// Flipper wrap modes (`0 = Clamp`, `1 = Repeat`, `2 = Mirror`).
    pub fn create_sampler_with_wrap(
        &self,
        filter: TextureFilter,
        anisotropy: u32,
        wrap_s: u8,
        wrap_t: u8,
    ) -> Result<vk::Sampler, String> {
        let linear = !matches!(filter, TextureFilter::Nearest);
        self.create_sampler_with_filters(linear, linear, anisotropy, wrap_s, wrap_t)
    }

    /// Creates a descriptor pool sized for per-draw graphics texture binding sets.
    pub fn create_gfx_desc_pool(&self, max_sets: u32) -> Result<vk::DescriptorPool, String> {
        let sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: max_sets * 2,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC,
                descriptor_count: max_sets,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                descriptor_count: max_sets * 8,
            },
        ];
        let info = vk::DescriptorPoolCreateInfo::default().max_sets(max_sets).pool_sizes(&sizes);
        // SAFETY: `device` is valid.
        unsafe { self.device.create_descriptor_pool(&info, None) }
            .map_err(|e| format!("vkCreateDescriptorPool(gfx) failed: {e}"))
    }

    /// Allocates one descriptor set from `pool` matching `layout`.
    pub fn alloc_desc_set_from(
        &self,
        pool: vk::DescriptorPool,
        layout: vk::DescriptorSetLayout,
    ) -> Result<vk::DescriptorSet, String> {
        let info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(pool)
            .set_layouts(std::slice::from_ref(&layout));
        // SAFETY: `pool` and `layout` are valid.
        let mut list = unsafe { self.device.allocate_descriptor_sets(&info) }
            .map_err(|e| format!("vkAllocateDescriptorSets(pool) failed: {e}"))?;
        Ok(list.remove(0))
    }
}

/// Thread-safe handle bundle allowing a background pipeline compiler thread to
/// compile specialized Vulkan graphics pipelines concurrently against its own
/// dedicated `VkPipelineCache` (merged into the main cache on shutdown).
#[derive(Clone)]
pub(crate) struct PipelineCompileCtx {
    pub(crate) device: ash::Device,
    pub(crate) pipeline_cache: vk::PipelineCache,
    pub(crate) vert_uber_mod: vk::ShaderModule,
    pub(crate) frag_uber_mod: vk::ShaderModule,
    pub(crate) pipe_layout_gfx: vk::PipelineLayout,
    pub(crate) render_pass: vk::RenderPass,
    pub(crate) supports_depth_clamp: bool,
    pub(crate) supports_clip_distance: bool,
    pub(crate) supports_logic_op: bool,
    pub(crate) supports_dual_src_blend: bool,
}

impl PipelineCompileCtx {
    /// Compiles a Vulkan graphics pipeline for `key` (using either the precompiled
    /// ubershader or a freshly emitted specialized TEV SPIR-V fragment shader).
    pub(crate) fn create_graphics_pipeline(
        &self,
        key: &PipelineKey,
    ) -> Result<vk::Pipeline, String> {
        let use_dual_src = !key.is_uber && self.supports_dual_src_blend && key.uses_dual_src();
        let use_clip_dist = self.supports_depth_clamp && self.supports_clip_distance;
        let spec_vert = if key.is_uber {
            None
        } else {
            Some(create_shader_module(
                &self.device,
                &build_specialized_vertex_spirv_with_caps(key, use_clip_dist),
            )?)
        };
        let spec_frag = if key.is_uber {
            None
        } else {
            match create_shader_module(
                &self.device,
                &build_specialized_fragment_spirv_with_caps(key, use_dual_src),
            ) {
                Ok(m) => Some(m),
                Err(e) => {
                    if let Some(vm) = spec_vert {
                        // SAFETY: Clean up temporary vertex module on fragment creation error.
                        unsafe { self.device.destroy_shader_module(vm, None) };
                    }
                    return Err(e);
                }
            }
        };
        let vert_mod = spec_vert.unwrap_or(self.vert_uber_mod);
        let frag_mod = spec_frag.unwrap_or(self.frag_uber_mod);
        let entry = c"main";

        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(vert_mod)
                .name(entry),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(frag_mod)
                .name(entry),
        ];

        let vtx_in = vk::PipelineVertexInputStateCreateInfo::default();
        let input_asm = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let vp_state =
            vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);

        let cull = match key.cull_mode & 3 {
            1 => vk::CullModeFlags::FRONT,
            2 => vk::CullModeFlags::BACK,
            3 => vk::CullModeFlags::FRONT_AND_BACK,
            _ => vk::CullModeFlags::NONE,
        };
        let raster = vk::PipelineRasterizationStateCreateInfo::default()
            .depth_clamp_enable(use_clip_dist)
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(cull)
            .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
            .line_width(1.0);
        let ms = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);

        // Always keep `depth_test_enable = true` (using `CompareOp::ALWAYS` + `depth_write = false`
        // when Flipper `ZMODE[0] == 0`), which is semantically identical to `depthTestEnable = false`
        // and avoids an ARM Mali Valhall (`Mali-G715`) hardware hang when `OpExecutionMode DepthReplacing`
        // (`FragDepth`) executes with `depthTestEnable = false` on a depth-attached render pass.
        let depth_op =
            if key.depth_test { map_compare_op(key.depth_func) } else { vk::CompareOp::ALWAYS };
        let depth = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(true)
            .depth_write_enable(key.depth_test && key.depth_write)
            .depth_compare_op(depth_op);

        // Match Dolphin RenderState.cpp BlendingState::Generate exactly.
        let mut color_update = key.color_write;
        let mut alpha_update = key.alpha_write && key.target_has_alpha;
        let dst_alpha = key.dst_alpha_enable && alpha_update;
        let mut blend_enable = false;
        let mut src_color = vk::BlendFactor::ONE;
        let mut dst_color = vk::BlendFactor::ZERO;
        let mut color_op = vk::BlendOp::ADD;
        let mut src_alpha = vk::BlendFactor::ONE;
        let mut dst_alpha_f = vk::BlendFactor::ZERO;
        let mut alpha_op = vk::BlendOp::ADD;
        let mut logic_op_enable = false;
        let mut logic_op = vk::LogicOp::COPY;

        if key.blend_enable {
            blend_enable = true;
            if key.blend_subtract {
                src_color = vk::BlendFactor::ONE;
                dst_color = vk::BlendFactor::ONE;
                color_op = vk::BlendOp::REVERSE_SUBTRACT;
                if dst_alpha {
                    src_alpha = vk::BlendFactor::ONE;
                    dst_alpha_f = vk::BlendFactor::ZERO;
                    alpha_op = vk::BlendOp::ADD;
                } else {
                    src_alpha = vk::BlendFactor::ONE;
                    dst_alpha_f = vk::BlendFactor::ONE;
                    alpha_op = vk::BlendOp::REVERSE_SUBTRACT;
                }
            } else {
                let sf = if key.target_has_alpha {
                    key.src_factor
                } else {
                    strip_dst_alpha_factor(key.src_factor)
                };
                let df = if key.target_has_alpha {
                    key.dst_factor
                } else {
                    strip_dst_alpha_factor(key.dst_factor)
                };
                src_color = map_src_blend(sf, use_dual_src);
                dst_color = map_dst_blend(df, use_dual_src);
                color_op = vk::BlendOp::ADD;
                if dst_alpha {
                    src_alpha = vk::BlendFactor::ONE;
                    dst_alpha_f = vk::BlendFactor::ZERO;
                } else {
                    src_alpha = map_alpha_src_blend(sf);
                    dst_alpha_f = map_alpha_dst_blend(df);
                }
                alpha_op = vk::BlendOp::ADD;
            }
        } else if key.logic_op_enable {
            if key.logic_mode == 5 {
                // LogicOp::NoOp fast path
                color_update = false;
                alpha_update = alpha_update && dst_alpha;
            } else if self.supports_logic_op {
                logic_op_enable = true;
                logic_op = map_logic_op(key.logic_mode);
            }
        }

        if !color_update {
            src_color = vk::BlendFactor::ZERO;
            dst_color = vk::BlendFactor::ONE;
        }
        if !alpha_update {
            src_alpha = vk::BlendFactor::ZERO;
            dst_alpha_f = vk::BlendFactor::ONE;
        }

        let mut write_mask = vk::ColorComponentFlags::empty();
        if color_update {
            write_mask |= vk::ColorComponentFlags::R
                | vk::ColorComponentFlags::G
                | vk::ColorComponentFlags::B;
        }
        if alpha_update {
            write_mask |= vk::ColorComponentFlags::A;
        }
        let blend_att = vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(blend_enable)
            .src_color_blend_factor(src_color)
            .dst_color_blend_factor(dst_color)
            .color_blend_op(color_op)
            .src_alpha_blend_factor(src_alpha)
            .dst_alpha_blend_factor(dst_alpha_f)
            .alpha_blend_op(alpha_op)
            .color_write_mask(write_mask);
        let blend = vk::PipelineColorBlendStateCreateInfo::default()
            .logic_op_enable(logic_op_enable)
            .logic_op(logic_op)
            .attachments(std::slice::from_ref(&blend_att));

        let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dyn_info = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);

        let gp_info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vtx_in)
            .input_assembly_state(&input_asm)
            .viewport_state(&vp_state)
            .rasterization_state(&raster)
            .multisample_state(&ms)
            .depth_stencil_state(&depth)
            .color_blend_state(&blend)
            .dynamic_state(&dyn_info)
            .layout(self.pipe_layout_gfx)
            .render_pass(self.render_pass)
            .subpass(0);

        // SAFETY: All pipeline create info references and shader modules are valid.
        let res =
            unsafe { self.device.create_graphics_pipelines(self.pipeline_cache, &[gp_info], None) };
        if let Some(m) = spec_vert {
            // SAFETY: Temporary shader module is no longer needed after pipeline creation.
            unsafe { self.device.destroy_shader_module(m, None) };
        }
        if let Some(m) = spec_frag {
            // SAFETY: Temporary shader module is no longer needed after pipeline creation.
            unsafe { self.device.destroy_shader_module(m, None) };
        }
        match res {
            Ok(mut list) => Ok(list.remove(0)),
            Err((_, e)) => Err(format!("vkCreateGraphicsPipelines failed: {e}")),
        }
    }
}

impl VkContext {
    /// Creates a separate `VkPipelineCache` (seeded from `cache_dir` if present)
    /// for exclusive use by the background async pipeline compiler thread.
    pub(crate) fn create_bg_pipeline_cache(
        &self,
        cache_dir: Option<&Path>,
    ) -> Result<vk::PipelineCache, String> {
        let init_bytes = cache_dir.map(load_pipeline_cache_bytes).unwrap_or_default();
        let pc_info = vk::PipelineCacheCreateInfo::default().initial_data(&init_bytes);
        // SAFETY: `device` is valid and `init_bytes` stays alive for the call.
        unsafe { self.device.create_pipeline_cache(&pc_info, None) }
            .map_err(|e| format!("vkCreatePipelineCache(bg) failed: {e}"))
    }

    /// Merges the background compiler thread's `VkPipelineCache` into the main
    /// cache and destroys it (must be called after joining the compiler thread).
    pub(crate) fn merge_and_destroy_bg_cache(&self, bg_cache: vk::PipelineCache) {
        if bg_cache == vk::PipelineCache::null() {
            return;
        }
        // SAFETY: Background compiler thread has exited so neither cache is in concurrent use.
        unsafe {
            let _ = self.device.merge_pipeline_caches(self.pipeline_cache, &[bg_cache]);
            self.device.destroy_pipeline_cache(bg_cache, None);
        }
    }

    /// Builds a [`PipelineCompileCtx`] targeting `pipeline_cache`.
    pub(crate) fn compile_ctx(&self, pipeline_cache: vk::PipelineCache) -> PipelineCompileCtx {
        PipelineCompileCtx {
            device: self.device.clone(),
            pipeline_cache,
            vert_uber_mod: self.vert_uber_mod,
            frag_uber_mod: self.frag_uber_mod,
            pipe_layout_gfx: self.pipe_layout_gfx,
            render_pass: self.render_pass,
            supports_depth_clamp: self.supports_depth_clamp,
            supports_clip_distance: self.supports_clip_distance,
            supports_logic_op: self.supports_logic_op,
            supports_dual_src_blend: self.supports_dual_src_blend,
        }
    }

    /// Compiles a Vulkan graphics pipeline for `key` (using either the precompiled
    /// ubershader or a freshly emitted specialized TEV SPIR-V fragment shader).
    pub fn create_graphics_pipeline(&self, key: &PipelineKey) -> Result<vk::Pipeline, String> {
        self.compile_ctx(self.pipeline_cache).create_graphics_pipeline(key)
    }

    /// Compiles a batch of ubershader (`key.is_uber == true`) pipelines in a single
    /// `vkCreateGraphicsPipelines` call so driver multi-threading warms common
    /// fixed-function states at startup with minimal wall-clock latency.
    pub fn create_uber_pipelines_batch(
        &self,
        keys: &[PipelineKey],
    ) -> Result<Vec<(PipelineKey, vk::Pipeline)>, String> {
        if keys.is_empty() {
            return Ok(Vec::new());
        }
        let entry = c"main";
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(self.vert_uber_mod)
                .name(entry),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(self.frag_uber_mod)
                .name(entry),
        ];
        let vtx_in = vk::PipelineVertexInputStateCreateInfo::default();
        let input_asm = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let vp_state =
            vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
        let ms = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dyn_info = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);

        let mut rasters = Vec::with_capacity(keys.len());
        let mut depths = Vec::with_capacity(keys.len());
        let mut blend_atts = Vec::with_capacity(keys.len());
        for key in keys {
            let cull = match key.cull_mode & 3 {
                1 => vk::CullModeFlags::FRONT,
                2 => vk::CullModeFlags::BACK,
                3 => vk::CullModeFlags::FRONT_AND_BACK,
                _ => vk::CullModeFlags::NONE,
            };
            rasters.push(
                vk::PipelineRasterizationStateCreateInfo::default()
                    .depth_clamp_enable(self.supports_depth_clamp && self.supports_clip_distance)
                    .polygon_mode(vk::PolygonMode::FILL)
                    .cull_mode(cull)
                    .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
                    .line_width(1.0),
            );
            let depth_op =
                if key.depth_test { map_compare_op(key.depth_func) } else { vk::CompareOp::ALWAYS };
            depths.push(
                vk::PipelineDepthStencilStateCreateInfo::default()
                    .depth_test_enable(true)
                    .depth_write_enable(key.depth_test && key.depth_write)
                    .depth_compare_op(depth_op),
            );

            let color_update = key.color_write;
            let alpha_update = key.alpha_write && key.target_has_alpha;
            let dst_alpha = key.dst_alpha_enable && alpha_update;
            let mut blend_enable = false;
            let mut src_color = vk::BlendFactor::ONE;
            let mut dst_color = vk::BlendFactor::ZERO;
            let mut color_op = vk::BlendOp::ADD;
            let mut src_alpha = vk::BlendFactor::ONE;
            let mut dst_alpha_f = vk::BlendFactor::ZERO;
            let mut alpha_op = vk::BlendOp::ADD;

            if key.blend_enable {
                blend_enable = true;
                if key.blend_subtract {
                    src_color = vk::BlendFactor::ONE;
                    dst_color = vk::BlendFactor::ONE;
                    color_op = vk::BlendOp::REVERSE_SUBTRACT;
                    if dst_alpha {
                        src_alpha = vk::BlendFactor::ONE;
                        dst_alpha_f = vk::BlendFactor::ZERO;
                        alpha_op = vk::BlendOp::ADD;
                    } else {
                        src_alpha = vk::BlendFactor::ONE;
                        dst_alpha_f = vk::BlendFactor::ONE;
                        alpha_op = vk::BlendOp::REVERSE_SUBTRACT;
                    }
                } else {
                    let sf = if key.target_has_alpha {
                        key.src_factor
                    } else {
                        strip_dst_alpha_factor(key.src_factor)
                    };
                    let df = if key.target_has_alpha {
                        key.dst_factor
                    } else {
                        strip_dst_alpha_factor(key.dst_factor)
                    };
                    src_color = map_src_blend(sf, false);
                    dst_color = map_dst_blend(df, false);
                    if dst_alpha {
                        src_alpha = vk::BlendFactor::ONE;
                        dst_alpha_f = vk::BlendFactor::ZERO;
                    } else {
                        src_alpha = map_alpha_src_blend(sf);
                        dst_alpha_f = map_alpha_dst_blend(df);
                    }
                }
            }
            if !color_update {
                src_color = vk::BlendFactor::ZERO;
                dst_color = vk::BlendFactor::ONE;
            }
            if !alpha_update {
                src_alpha = vk::BlendFactor::ZERO;
                dst_alpha_f = vk::BlendFactor::ONE;
            }
            let mut write_mask = vk::ColorComponentFlags::empty();
            if color_update {
                write_mask |= vk::ColorComponentFlags::R
                    | vk::ColorComponentFlags::G
                    | vk::ColorComponentFlags::B;
            }
            if alpha_update {
                write_mask |= vk::ColorComponentFlags::A;
            }
            blend_atts.push(
                vk::PipelineColorBlendAttachmentState::default()
                    .blend_enable(blend_enable)
                    .src_color_blend_factor(src_color)
                    .dst_color_blend_factor(dst_color)
                    .color_blend_op(color_op)
                    .src_alpha_blend_factor(src_alpha)
                    .dst_alpha_blend_factor(dst_alpha_f)
                    .alpha_blend_op(alpha_op)
                    .color_write_mask(write_mask),
            );
        }

        let blends: Vec<_> = blend_atts
            .iter()
            .map(|att| {
                vk::PipelineColorBlendStateCreateInfo::default()
                    .logic_op_enable(false)
                    .logic_op(vk::LogicOp::COPY)
                    .attachments(std::slice::from_ref(att))
            })
            .collect();

        let gp_infos: Vec<_> = (0..keys.len())
            .map(|i| {
                vk::GraphicsPipelineCreateInfo::default()
                    .stages(&stages)
                    .vertex_input_state(&vtx_in)
                    .input_assembly_state(&input_asm)
                    .viewport_state(&vp_state)
                    .rasterization_state(&rasters[i])
                    .multisample_state(&ms)
                    .depth_stencil_state(&depths[i])
                    .color_blend_state(&blends[i])
                    .dynamic_state(&dyn_info)
                    .layout(self.pipe_layout_gfx)
                    .render_pass(self.render_pass)
                    .subpass(0)
            })
            .collect();

        // SAFETY: All slices (`stages`, `rasters`, `depths`, `blends`, `gp_infos`) stay alive
        // across the batched `vkCreateGraphicsPipelines` call and share valid precompiled modules.
        let pipes =
            unsafe { self.device.create_graphics_pipelines(self.pipeline_cache, &gp_infos, None) }
                .map_err(|(_, e)| format!("vkCreateGraphicsPipelines(batch) failed: {e}"))?;
        Ok(keys.iter().copied().zip(pipes).collect())
    }

    /// Allocates a primary command buffer from `self.cmd_pool`.
    pub fn alloc_cmd_buf(&self) -> Result<vk::CommandBuffer, String> {
        let info = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.cmd_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: `cmd_pool` is valid.
        let mut list = unsafe { self.device.allocate_command_buffers(&info) }
            .map_err(|e| format!("vkAllocateCommandBuffers failed: {e}"))?;
        Ok(list.remove(0))
    }

    /// Creates a fence (optionally pre-signaled).
    pub fn create_fence(&self, signaled: bool) -> Result<vk::Fence, String> {
        let flags =
            if signaled { vk::FenceCreateFlags::SIGNALED } else { vk::FenceCreateFlags::empty() };
        let info = vk::FenceCreateInfo::default().flags(flags);
        // SAFETY: `device` is valid.
        unsafe { self.device.create_fence(&info, None) }
            .map_err(|e| format!("vkCreateFence failed: {e}"))
    }

    /// Allocates one descriptor set matching `layout`.
    pub fn alloc_desc_set(
        &self,
        layout: vk::DescriptorSetLayout,
    ) -> Result<vk::DescriptorSet, String> {
        let info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(self.desc_pool)
            .set_layouts(std::slice::from_ref(&layout));
        // SAFETY: `desc_pool` and `layout` are valid.
        let mut list = unsafe { self.device.allocate_descriptor_sets(&info) }
            .map_err(|e| format!("vkAllocateDescriptorSets failed: {e}"))?;
        Ok(list.remove(0))
    }

    /// Transitions `img` from `img.layout` to `new_layout` using a pipeline barrier on `cmd`.
    #[allow(clippy::too_many_arguments)]
    pub fn transition_image(
        &self,
        cmd: vk::CommandBuffer,
        img: &mut Image2D,
        new_layout: vk::ImageLayout,
        src_access: vk::AccessFlags,
        dst_access: vk::AccessFlags,
        src_stage: vk::PipelineStageFlags,
        dst_stage: vk::PipelineStageFlags,
    ) {
        if img.layout == new_layout {
            return;
        }
        let barrier = vk::ImageMemoryBarrier::default()
            .old_layout(img.layout)
            .new_layout(new_layout)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(img.handle)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: img.aspect,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            })
            .src_access_mask(src_access)
            .dst_access_mask(dst_access);
        // SAFETY: `cmd` is recording and `img.handle` is valid.
        unsafe {
            self.device.cmd_pipeline_barrier(
                cmd,
                src_stage,
                dst_stage,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier],
            );
        }
        img.layout = new_layout;
    }

    /// Uploads RGBA8888 pixels via a transient staging buffer into a newly created `Image2D`
    /// in `SHADER_READ_ONLY_OPTIMAL` layout.
    pub fn upload_rgba_texture(
        &self,
        width: u32,
        height: u32,
        rgba: &[u8],
    ) -> Result<Image2D, String> {
        let mut img = self.create_image_2d(
            width,
            height,
            vk::Format::R8G8B8A8_UNORM,
            vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED,
            vk::ImageAspectFlags::COLOR,
        )?;
        let mut staging = self.create_buffer(
            rgba.len().max(4) as u64,
            vk::BufferUsageFlags::TRANSFER_SRC,
            BufferMem::HostUpload,
        )?;
        staging.write_bytes(0, rgba);

        let cmd = self.alloc_cmd_buf()?;
        let fence = self.create_fence(false)?;
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: `cmd` is newly allocated and not in use.
        unsafe {
            self.device
                .begin_command_buffer(cmd, &begin)
                .map_err(|e| format!("begin_command_buffer failed: {e}"))?;
        }
        self.transition_image(
            cmd,
            &mut img,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::AccessFlags::empty(),
            vk::AccessFlags::TRANSFER_WRITE,
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::TRANSFER,
        );
        let region = vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D { width: img.width, height: img.height, depth: 1 });
        // SAFETY: `staging.handle` holds at least `width * height * 4` bytes and `img` is in `TRANSFER_DST_OPTIMAL`.
        unsafe {
            self.device.cmd_copy_buffer_to_image(
                cmd,
                staging.handle,
                img.handle,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[region],
            );
        }
        self.transition_image(
            cmd,
            &mut img,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::AccessFlags::TRANSFER_WRITE,
            vk::AccessFlags::SHADER_READ,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::FRAGMENT_SHADER,
        );
        // SAFETY: Finishing recording, submitting, waiting on fence, and freeing transient resources.
        unsafe {
            self.device
                .end_command_buffer(cmd)
                .map_err(|e| format!("end_command_buffer failed: {e}"))?;
            let submit = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd));
            self.device
                .queue_submit(self.queue, &[submit], fence)
                .map_err(|e| format!("queue_submit(texture) failed: {e}"))?;
            self.device
                .wait_for_fences(&[fence], true, u64::MAX)
                .map_err(|e| format!("wait_for_fences(texture) failed: {e}"))?;
            self.device.destroy_fence(fence, None);
            self.device.free_command_buffers(self.cmd_pool, &[cmd]);
        }
        self.destroy_buffer(staging);
        Ok(img)
    }
}

impl Drop for VkContext {
    fn drop(&mut self) {
        self.wait_idle();
        // SAFETY: All GPU work has completed and `VkContext` owns all listed handles exclusively.
        unsafe {
            self.device.destroy_pipeline(self.cp_efb_copy.pipeline, None);
            self.device.destroy_pipeline_layout(self.cp_efb_copy.layout, None);
            self.device.destroy_descriptor_set_layout(self.cp_efb_copy.ds_layout, None);
            self.device.destroy_pipeline(self.cp_fxaa.pipeline, None);
            self.device.destroy_pipeline_layout(self.cp_fxaa.layout, None);
            self.device.destroy_descriptor_set_layout(self.cp_fxaa.ds_layout, None);
            self.device.destroy_pipeline(self.cp_deint.pipeline, None);
            self.device.destroy_pipeline_layout(self.cp_deint.layout, None);
            self.device.destroy_descriptor_set_layout(self.cp_deint.ds_layout, None);
            self.device.destroy_shader_module(self.vert_uber_mod, None);
            self.device.destroy_shader_module(self.frag_uber_mod, None);
            self.device.destroy_pipeline_layout(self.pipe_layout_gfx, None);
            self.device.destroy_descriptor_set_layout(self.ds_layout_gfx, None);
            self.device.destroy_render_pass(self.render_pass_clear, None);
            self.device.destroy_render_pass(self.render_pass, None);
            self.device.destroy_pipeline_cache(self.pipeline_cache, None);
            self.device.destroy_descriptor_pool(self.desc_pool, None);
            self.device.destroy_command_pool(self.cmd_pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

fn create_shader_module(device: &ash::Device, words: &[u32]) -> Result<vk::ShaderModule, String> {
    let info = vk::ShaderModuleCreateInfo::default().code(words);
    // SAFETY: `words` is a valid aligned slice of SPIR-V u32 words.
    unsafe { device.create_shader_module(&info, None) }
        .map_err(|e| format!("vkCreateShaderModule failed: {e}"))
}

fn create_efb_render_pass(
    device: &ash::Device,
    load_op: vk::AttachmentLoadOp,
) -> Result<vk::RenderPass, String> {
    let attachments = [
        vk::AttachmentDescription::default()
            .format(vk::Format::R8G8B8A8_UNORM)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(load_op)
            .store_op(vk::AttachmentStoreOp::STORE)
            .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
            .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
            .initial_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .final_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL),
        vk::AttachmentDescription::default()
            .format(vk::Format::D32_SFLOAT)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(load_op)
            .store_op(vk::AttachmentStoreOp::STORE)
            .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
            .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
            .initial_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
            .final_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
    ];
    let color_ref = vk::AttachmentReference {
        attachment: 0,
        layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
    };
    let depth_ref = vk::AttachmentReference {
        attachment: 1,
        layout: vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
    };
    let subpass = vk::SubpassDescription::default()
        .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
        .color_attachments(std::slice::from_ref(&color_ref))
        .depth_stencil_attachment(&depth_ref);
    // Explicit TBDR-safe external subpass dependencies for Apple Silicon (MoltenVK)
    // and Android Mali tile load/store synchronization.
    let stage_mask = vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
        | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
        | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS;
    let access_mask = vk::AccessFlags::COLOR_ATTACHMENT_READ
        | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
        | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
        | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE;
    let deps = [
        vk::SubpassDependency {
            src_subpass: vk::SUBPASS_EXTERNAL,
            dst_subpass: 0,
            src_stage_mask: stage_mask,
            dst_stage_mask: stage_mask,
            src_access_mask: access_mask,
            dst_access_mask: access_mask,
            dependency_flags: vk::DependencyFlags::BY_REGION,
        },
        vk::SubpassDependency {
            src_subpass: 0,
            dst_subpass: vk::SUBPASS_EXTERNAL,
            src_stage_mask: stage_mask,
            dst_stage_mask: stage_mask,
            src_access_mask: access_mask,
            dst_access_mask: access_mask,
            dependency_flags: vk::DependencyFlags::BY_REGION,
        },
    ];
    let info = vk::RenderPassCreateInfo::default()
        .attachments(&attachments)
        .subpasses(std::slice::from_ref(&subpass))
        .dependencies(&deps);
    // SAFETY: `device` and `info` are valid.
    unsafe { device.create_render_pass(&info, None) }
        .map_err(|e| format!("vkCreateRenderPass failed: {e}"))
}

fn create_gfx_layouts(
    device: &ash::Device,
) -> Result<(vk::DescriptorSetLayout, vk::PipelineLayout), String> {
    let bindings = [
        vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::VERTEX),
        vk::DescriptorSetLayoutBinding::default()
            .binding(1)
            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default()
            .binding(2)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(8)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default()
            .binding(3)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::VERTEX),
    ];
    let ds_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
    // SAFETY: `device` is valid.
    let ds_layout = unsafe { device.create_descriptor_set_layout(&ds_info, None) }
        .map_err(|e| format!("create_descriptor_set_layout(gfx) failed: {e}"))?;
    let pl_info =
        vk::PipelineLayoutCreateInfo::default().set_layouts(std::slice::from_ref(&ds_layout));
    // SAFETY: `ds_layout` is valid.
    let pipe_layout = unsafe { device.create_pipeline_layout(&pl_info, None) }
        .map_err(|e| format!("create_pipeline_layout(gfx) failed: {e}"))?;
    Ok((ds_layout, pipe_layout))
}

fn create_efb_copy_compute_pipeline(
    device: &ash::Device,
    cache: vk::PipelineCache,
    spirv: &[u32],
) -> Result<ComputePipeline, String> {
    let bindings = [
        vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE),
        vk::DescriptorSetLayoutBinding::default()
            .binding(1)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE),
        vk::DescriptorSetLayoutBinding::default()
            .binding(2)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE),
        vk::DescriptorSetLayoutBinding::default()
            .binding(3)
            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE),
    ];
    let ds_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
    // SAFETY: `device` is valid.
    let ds_layout = unsafe { device.create_descriptor_set_layout(&ds_info, None) }
        .map_err(|e| format!("create_descriptor_set_layout(efb_copy) failed: {e}"))?;
    let pl_info =
        vk::PipelineLayoutCreateInfo::default().set_layouts(std::slice::from_ref(&ds_layout));
    // SAFETY: `ds_layout` is valid.
    let layout = unsafe { device.create_pipeline_layout(&pl_info, None) }
        .map_err(|e| format!("create_pipeline_layout(efb_copy) failed: {e}"))?;

    let shader = create_shader_module(device, spirv)?;
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(shader)
        .name(c"main");
    let cp_info = vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout);
    // SAFETY: `shader` and `layout` are valid; `shader` is destroyed immediately after.
    let res = unsafe { device.create_compute_pipelines(cache, &[cp_info], None) };
    // SAFETY: Shader module no longer needed after pipeline compilation.
    unsafe { device.destroy_shader_module(shader, None) };
    let pipeline = match res {
        Ok(mut v) => v.pop().ok_or_else(|| "empty compute pipeline vec".to_string())?,
        Err((_, e)) => return Err(format!("vkCreateComputePipelines(efb_copy) failed: {e}")),
    };
    Ok(ComputePipeline { ds_layout, layout, pipeline })
}

fn create_compute_pipeline(
    device: &ash::Device,
    cache: vk::PipelineCache,
    spirv: &[u32],
    binding_count: u32,
    dynamic_ubo: bool,
) -> Result<ComputePipeline, String> {
    let mut bindings = Vec::with_capacity(binding_count as usize);
    bindings.push(
        vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(if dynamic_ubo {
                vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC
            } else {
                vk::DescriptorType::UNIFORM_BUFFER
            })
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE),
    );
    for b in 1..binding_count {
        bindings.push(
            vk::DescriptorSetLayoutBinding::default()
                .binding(b)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        );
    }
    let ds_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
    // SAFETY: `device` is valid.
    let ds_layout = unsafe { device.create_descriptor_set_layout(&ds_info, None) }
        .map_err(|e| format!("create_descriptor_set_layout(compute) failed: {e}"))?;
    let pl_info =
        vk::PipelineLayoutCreateInfo::default().set_layouts(std::slice::from_ref(&ds_layout));
    // SAFETY: `ds_layout` is valid.
    let layout = unsafe { device.create_pipeline_layout(&pl_info, None) }
        .map_err(|e| format!("create_pipeline_layout(compute) failed: {e}"))?;
    let module = create_shader_module(device, spirv)?;
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(c"main");
    let cp_info = vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout);
    // SAFETY: `module` and `layout` are valid for pipeline creation.
    let res = unsafe { device.create_compute_pipelines(cache, &[cp_info], None) };
    // SAFETY: Temporary shader module can be destroyed after pipeline compilation.
    unsafe { device.destroy_shader_module(module, None) };
    let pipeline = match res {
        Ok(mut list) => list.remove(0),
        Err((_, e)) => return Err(format!("vkCreateComputePipelines failed: {e}")),
    };
    Ok(ComputePipeline { ds_layout, layout, pipeline })
}

const fn map_compare_op(func: u8) -> vk::CompareOp {
    match func & 7 {
        0 => vk::CompareOp::NEVER,
        1 => vk::CompareOp::LESS,
        2 => vk::CompareOp::EQUAL,
        3 => vk::CompareOp::LESS_OR_EQUAL,
        4 => vk::CompareOp::GREATER,
        5 => vk::CompareOp::NOT_EQUAL,
        6 => vk::CompareOp::GREATER_OR_EQUAL,
        _ => vk::CompareOp::ALWAYS,
    }
}

const fn strip_dst_alpha_factor(f: u8) -> u8 {
    match f & 7 {
        6 => 1, // DstAlpha -> One
        7 => 0, // InvDstAlpha -> Zero
        x => x,
    }
}

const fn map_src_blend(f: u8, dual_src: bool) -> vk::BlendFactor {
    match f & 7 {
        0 => vk::BlendFactor::ZERO,
        1 => vk::BlendFactor::ONE,
        2 => vk::BlendFactor::DST_COLOR,
        3 => vk::BlendFactor::ONE_MINUS_DST_COLOR,
        4 => {
            if dual_src {
                vk::BlendFactor::SRC1_ALPHA
            } else {
                vk::BlendFactor::SRC_ALPHA
            }
        }
        5 => {
            if dual_src {
                vk::BlendFactor::ONE_MINUS_SRC1_ALPHA
            } else {
                vk::BlendFactor::ONE_MINUS_SRC_ALPHA
            }
        }
        6 => vk::BlendFactor::DST_ALPHA,
        _ => vk::BlendFactor::ONE_MINUS_DST_ALPHA,
    }
}

const fn map_dst_blend(f: u8, dual_src: bool) -> vk::BlendFactor {
    match f & 7 {
        0 => vk::BlendFactor::ZERO,
        1 => vk::BlendFactor::ONE,
        2 => vk::BlendFactor::SRC_COLOR,
        3 => vk::BlendFactor::ONE_MINUS_SRC_COLOR,
        4 => {
            if dual_src {
                vk::BlendFactor::SRC1_ALPHA
            } else {
                vk::BlendFactor::SRC_ALPHA
            }
        }
        5 => {
            if dual_src {
                vk::BlendFactor::ONE_MINUS_SRC1_ALPHA
            } else {
                vk::BlendFactor::ONE_MINUS_SRC_ALPHA
            }
        }
        6 => vk::BlendFactor::DST_ALPHA,
        _ => vk::BlendFactor::ONE_MINUS_DST_ALPHA,
    }
}

const fn map_alpha_src_blend(f: u8) -> vk::BlendFactor {
    match f & 7 {
        0 => vk::BlendFactor::ZERO,
        1 => vk::BlendFactor::ONE,
        2 | 6 => vk::BlendFactor::DST_ALPHA,
        3 | 7 => vk::BlendFactor::ONE_MINUS_DST_ALPHA,
        4 => vk::BlendFactor::SRC_ALPHA,
        _ => vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
    }
}

const fn map_alpha_dst_blend(f: u8) -> vk::BlendFactor {
    match f & 7 {
        0 => vk::BlendFactor::ZERO,
        1 => vk::BlendFactor::ONE,
        2 | 4 => vk::BlendFactor::SRC_ALPHA,
        3 | 5 => vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
        6 => vk::BlendFactor::DST_ALPHA,
        _ => vk::BlendFactor::ONE_MINUS_DST_ALPHA,
    }
}

const fn map_logic_op(mode: u8) -> vk::LogicOp {
    match mode & 0x0F {
        0 => vk::LogicOp::CLEAR,
        1 => vk::LogicOp::AND,
        2 => vk::LogicOp::AND_REVERSE,
        3 => vk::LogicOp::COPY,
        4 => vk::LogicOp::AND_INVERTED,
        5 => vk::LogicOp::NO_OP,
        6 => vk::LogicOp::XOR,
        7 => vk::LogicOp::OR,
        8 => vk::LogicOp::NOR,
        9 => vk::LogicOp::EQUIVALENT,
        10 => vk::LogicOp::INVERT,
        11 => vk::LogicOp::OR_REVERSE,
        12 => vk::LogicOp::COPY_INVERTED,
        13 => vk::LogicOp::OR_INVERTED,
        14 => vk::LogicOp::NAND,
        _ => vk::LogicOp::SET,
    }
}
