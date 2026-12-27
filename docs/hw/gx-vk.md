# Flipper GX Vulkan 1.1+ Hardware Renderer (`gc-gx-vk`)

`crates/gc-gx-vk` is gcemu's dedicated-thread Vulkan 1.1+ hardware renderer for the Nintendo
GameCube's Flipper GX pipeline. It consumes Flipper GX commands directly through
`gc_gx::GxFrontend` and `gc_gx::GxEventSink`, eliminating any duplication of CP/GP FIFO,
`CALL_DL`, VCD/VAT, XF, BP, or PE state parsing.

All Vulkan 1.1+ FFI via `ash 0.38` is isolated inside `vulkan.rs` and `worker.rs` under
`#[deny(unsafe_op_in_unsafe_fn)]`, with an explicit `// SAFETY:` justification on every `unsafe`
block. All SPIR-V generation, pipeline keying, and texture caching live in safe Rust.

## Pure-Rust SPIR-V 1.3 Shader Generation

`gc-gx-vk` has zero external C/C++ `glslang` or `shaderc` dependencies. `spv.rs` implements a
self-contained SPIR-V 1.3 (`0x0001_0300`, Vulkan 1.1 baseline) binary module builder and
structural validator. `shaders.rs` generates five shader families, all verified against Khronos
`spirv-val --target-env vulkan1.1`:

1. **Uber-Vertex (`build_uber_vertex_spirv`):** Reads `GpuVertex` attributes from a storage buffer
   (`set = 0, binding = 0`) using `gl_VertexIndex`, maps Flipper clip space (`-w <= z <= 0`,
   inverted Y when `viewport.ht < 0`) into Vulkan NDC (`0 <= z <= w`), and forwards two color
   channels and eight texture coordinates.
2. **Uber-Fragment (`build_uber_fragment_spirv`):** Precompiled at context creation so frame 1
   never stalls on shader compilation. Evaluates up to 16 Flipper TEV combiner stages, `KONST`
   constants, `TEV_REGISTER 0..3`, `TEV_KSEL` RGBA channel swap tables, 8 bound `sampler2D`
   texture units, two-clause alpha test (`OpKill`), Z-texture depth replacement/addition
   (`BPMEM_ZTEX1` / `BPMEM_ZTEX2`, `U8`/`U16`/`U24`, `OpExecutionMode DepthReplacing` +
   `BuiltIn FragDepth`), and fog from `TevUniforms` (`set = 0, binding = 1`).
3. **Specialized TEV Fragment (`build_specialized_fragment_spirv`):** Emits streamlined unrolled
   SPIR-V fragment shaders keyed by `PipelineKey` (exact active stage count, dead-code elimination
   of disabled alpha test and fog, and conditional `DepthReplacing` emission only when
   `ztex_op != 0 && !early_z` so normal 3D draws preserve hardware Early-Z), cached in memory and
   backed by a disk-persisted `VkPipelineCache` at `<cache_dir>/vk-pipeline-cache.bin`.
4. **Deinterlace and EFB-to-XFB Blit Compute (`build_deinterlace_blit_spirv`):** `8x8` compute
   pass supporting progressive copy, `Bob`, `Blend` (vertical 50/50 scanline blend), and `Weave`
   (interleaving current and previous field buffers), forcing opaque alpha (`0xFF`) to match
   Flipper's alpha-less YUV422 XFB scanout.
5. **Post-Process FXAA Compute (`build_fxaa_compute_spirv`):** `8x8` compute pass performing
   4-neighbor luma contrast edge detection and directional anti-aliasing.

## Dedicated Render Thread (`gc-gx-vk`)

Following emuforge's `MTGS` worker pattern (`worker.rs`):

- All Vulkan handles (`VkContext`, render targets, framebuffers, pipelines, descriptor sets,
  semaphores, and zero-copy rings) live exclusively on a dedicated `"gc-gx-vk"` OS thread.
- The CPU/bus thread collects parsed draws, EFB clears, and dirty texture uploads into recycled
  `GxFrameBatch` buffers sent over a bounded channel (`SyncSender<GxCmd>`) and returned via
  `Receiver<GxFrameBatch>`, avoiding steady-state per-frame allocations.
- Dual `FrameSlot`s with per-slot fences, 4,096-draw dynamic UBO rings, and per-slot resettable
  descriptor pools (`ds_gfx_pool` + cached binding sets per distinct `[Option<(TextureKey, wrap_s, wrap_t)>; 8]`)
  batch all draws between EFB copies into a single render pass with exact per-draw texture and
  3x3 wrap-mode (`Clamp`/`Repeat`/`Mirror`) sampler bindings. EFB-to-XFB and EFB-to-Texture copies
  synchronize cleanly when MEM1 readback is requested.

## Scaling, Filtering, Texture Cache, and Portability

- **Internal Resolution Scaling (`1x` to `8x`):** EFB color (`R8G8B8A8_UNORM`) and depth
  (`D32_SFLOAT`) attachments allocate at `640 * scale x 528 * scale` and recreate live on
  `set_config`.
- **Filtering and Anisotropy:** Supports `Native`, `Bilinear`, and `Nearest` sampler overrides and
  `1x`..`16x` anisotropic filtering clamped to physical device limits.
- **Flipper Texture Cache (`cache.rs`):** Decodes all GameCube block-tiled formats via
  `gc-gx::texture`, keyed by `(addr, width, height, format, tlut_offset, tlut_format, manual_tmem)`
  with FNV-1a content hashing and MEM1 dirty-range invalidation on EFB-to-Texture writes.
- **MoltenVK Portability:** On macOS and iOS, `load_entry()` searches app bundle
  `Frameworks/libMoltenVK.dylib` and Homebrew library paths before the system loader and enables
  `VK_KHR_portability_enumeration` + `VK_KHR_portability_subset`.
- **Zero-Copy Presentation (`share.rs`):** On Unix, `SharedRing` exports a 4-slot
  `VK_KHR_external_memory_fd` + `VK_KHR_external_semaphore_fd` opaque-FD ring for `forge-app`'s
  `Screen::share`, and `DmabufRing` exports a 4-slot Linux DRM PRIME DMA-BUF ring for streaming,
  falling back cleanly to mapped host readback (`readout_rgba`) when headless or unsupported.
- **Graceful Fallback:** `VulkanGxBackend::new` returns `Err(String)` when no Vulkan 1.1+ ICD is
  available so `GpuMode::Automatic` seamlessly falls back to `gc-gx`'s `SoftwareGx`.
