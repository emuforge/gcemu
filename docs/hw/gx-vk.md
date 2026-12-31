# Flipper GX Vulkan 1.1+ Hardware Renderer (`gc-gx-vk`)

`crates/gc-gx-vk` is gcemu's dedicated-thread Vulkan 1.1+ hardware renderer for the Nintendo
GameCube's Flipper GX pipeline. It consumes Flipper GX commands directly through
`gc_gx::GxFrontend` and `gc_gx::GxEventSink` (documented in [gx.md](gx.md)), eliminating any
duplication of CP/GP FIFO, `CALL_DL`, VCD/VAT, XF, BP, or PE parsing.

All Vulkan 1.1+ FFI via `ash 0.38` (plus platform external-memory/logging FFI) is isolated inside
`vulkan.rs` and `worker.rs` under `#![deny(unsafe_op_in_unsafe_fn)]`, with an explicit
`// SAFETY:` justification on every `unsafe` block. All SPIR-V generation, pipeline keying, and
texture caching live in safe Rust.

## End-to-End Frame Data Flow

1. **Direct-mapped CPU batch recording (`lib.rs`):** On the emulation thread, `GxFrontend` parses
   GP FIFO opcodes and invokes `VkBatchCollector::on_draw_raw`. `CpState::decode_vertices_raw_slice`
   writes compact 64-byte `RawGpuVertex` records straight into the active slab's persistently
   mapped `HostCachedUpload` Vulkan vertex buffer (`binding 0`). `XfUniformCache` appends only
   dirty XF sub-blocks (`pos_matrices`, `normal_matrices`, `post_matrices`, `lights`) plus an
   18-word (`288`-byte) header into the slab's `uvec4[]` `XfPool` SSBO (`binding 3`).
2. **Draw coalescing (`lib.rs`):** Because every `RawGpuVertex` carries its own `xf_hdr_off`,
   `LastDrawState` compares O(1) BP/viewport/texture/topology generation counters and merges
   consecutive display-list draws across XF matrix, light, and material changes into single
   `vkCmdDrawIndexed` calls. Secondary coalescing canonicalizes inactive TEV/fog/ztex/indirect
   fields in `TevUniforms` and matches directly against `MappedUboBuf::matches_slot`.
3. **Dedicated `"gc-gx-vk"` render thread (`worker.rs`):** At `TRIGGER_EFB_COPY` (`copy_to_xfb = 1`),
   `VkBatchCollector::on_efb_copy` pads vertex tails for Mali IDVS safety, swaps the active slab
   with a recycled slab from a 4-slab lock-free channel ring, and sends `GxCmd::CopyXfbGpuOnly`
   asynchronously across all scales (`1x..=8x`).
4. **Render pass and TBDR execution (`worker.rs`):** The worker uploads dirty decoded textures via
   a per-slot 8 MiB `tex_staging` ring, resolves interned `PipelineKey`s (falling back with 0 ms
   stall to a pre-warmed ubershader while `"gc-gx-vk-pipe"` compiles specialized SSA SPIR-V in the
   background), records `vkCmdDrawIndexed` with dirty-tracked Vulkan state, runs GPU-to-GPU
   `EfbCopyToTex`, and uses `render_pass_clear` (`LOAD_OP_CLEAR`) on full color+depth clears.
5. **Direct 1-pass scanout (`worker.rs`, `share.rs`):** In default `Bob && !fxaa` mode, the worker
   copies `efb_color` in a single pass directly into the active platform zero-copy ring slot
   (macOS `IOSurface`, Android `AHardwareBuffer` + `SYNC_FD`, Linux `DMA-BUF`, Unix `Shared`, or
   staged host readback), followed by `post_clear` on the same command buffer.

## 1. Pure-Rust SPIR-V 1.3 Shader Generation (`spv.rs`, `shaders.rs`)

`gc-gx-vk` has zero external C/C++ `glslang` or `shaderc` dependencies. `spv.rs` implements a
self-contained SPIR-V 1.3 (`0x0001_0300`, Vulkan 1.1 baseline) binary module builder and
structural validator. `shaders.rs` generates six shader families, all validated against Khronos
`spirv-val --target-env vulkan1.1` in unit tests:

### Graphics Descriptor Layout (`set = 0`)

| Binding | Descriptor Type | Contents |
|---|---|---|
| `0` | `STORAGE_BUFFER` | `RawGpuVertex[]` (64 bytes per vertex, 1 cache line) |
| `1` | `UNIFORM_BUFFER_DYNAMIC` | `TevUniforms` (`1056` bytes packed, `UBO_SLOT_STRIDE = 1280` bytes aligned to 256) |
| `2` | `COMBINED_IMAGE_SAMPLER[8]` | 8 Flipper texture units + per-unit samplers from 36-entry sampler table |
| `3` | `STORAGE_BUFFER` | Unified NaN-proof `uvec4[]` `XfPool` (matrices, lights, draw headers, optional NBT / `tex2..7` spill) |

### Shader Families

1. **GPU-XF Vertex Shaders (`build_uber_vertex_spirv`, `build_specialized_vertex_spirv`):**
   - Executes the entire Flipper Transform Unit on the GPU: modelview matrix skinning (`PosMatIdx`),
     perspective/orthographic projection into Vulkan NDC (`0 <= z <= w`, Y-flip when
     `viewport.ht < 0`), line and point-sprite quad corner expansion, conditional normal/NTB
     transform, 2-channel 8-light Flipper hardware lighting (all diffuse/attenuation modes plus
     exact `(mat * (l + (l >> 7))) >> 8` integer scaling), and 8-stage texgen (`Regular` ST/STQ,
     dual-tex post-matrix with identity skipping, `EmbossMap`, `Color0`/`Color1`, `q == 0`
     handling, and `SU_SSIZE`/`SU_TSIZE` scaling).
   - **Compact `VertexShaderUid` specialization:** Emits only active color channels (`0..=2`
     `vec4`) and active texcoord varyings (`0..=8` `vec3`) matching the specialized fragment shader,
     and omits unused corner expansion, normal, lighting, and texgen code.
2. **Uber-Fragment (`build_uber_fragment_spirv`):**
   - Precompiled once at `VkContext::new` so frame 1 never stalls on shader compilation.
   - Evaluates up to 4 indirect stages (`IREF`, `RAS1_SS0/1`, `IND_MTX 0..2`, `IND_CMD 0..15`,
     wrapping, `AlphaBump` channels 5/6), up to 16 TEV stages with 8-bit unsigned input masking
     (`& 0xFF`), compare modes (`R8`/`GR16`/`BGR24`/`RGB8`/`A8`), `KONST`, `TEV_REGISTER 0..3`,
     `TEV_KSEL` swap tables, binary-tree texture dispatch across `sampler2D[8]`, two-clause alpha
     test (`OpKill`), Z-texture (`U8`/`U16`/`U24`, `DepthReplacing` + `FragDepth`), all 5
     perspective/orthographic/range-adjusted fog curves, and constant destination alpha
     (`CONSTANT_ALPHA`, including dual-source `Index 1` blending when paired with `SrcAlpha` /
     `InvSrcAlpha`).
3. **Dolphin `VideoCommon`-Style Specialized Fragment (`build_specialized_fragment_spirv_with_caps`):**
   - Keyed by `PipelineKey` containing `TevStageUid[16]` (16 bytes/stage: `cc`, `ac`, packed
     `order`, `ksel`, resolved `swaps`, `ind_cmd`), active counts (`num_tev_stages`,
     `num_color_chans`, `num_tex_gens`, `num_ind_stages`), compile-time `alpha_test_pretest`
     (`0 = Pass`, `1 = Fail`, `2 = Dynamic`), fog mode, Z-texture mode, and fixed-function raster
     state.
   - Generates pure-SSA, straight-line constant-folded SPIR-V: constant `texmap`/`texcoord` direct
     `OpImageSampleImplicitLod`, compile-time `OpVectorShuffle` swap tables, compile-time Flipper
     `KONST` fractions (`[1.0, 223/255, 191/255, 159/255, 128/255, 96/255, 64/255, 32/255]`),
     algebraic folding of `ZERO`/`ONE` TEV inputs, dead-stage/feature omission, and
     `OpExecutionMode EarlyFragmentTests` whenever `!ztex_depth_write && (alpha_test_mode == 0 ||
     early_z)`.
4. **Hybrid Async Pipeline Compiler (`worker.rs`, `cache.rs`):**
   - At startup, `GpuWorker` pre-warms common fixed-function ubershader permutations in a single
     batched `vkCreateGraphicsPipelines` call and spawns `"gc-gx-vk-pipe"` with its own
     `bg_pipeline_cache`.
   - On a specialized `PipelineKey` miss, draws render immediately with the pre-warmed ubershader
     (0 ms stall) while `"gc-gx-vk-pipe"` compiles the specialized pipeline and swaps it in once
     ready. On shutdown, `bg_pipeline_cache` merges into `pipeline_cache` and persists to
     `<cache_dir>/vk-pipeline-cache.bin`.
5. **GPU-Resident EFB-to-Texture Fast Path & Compute (`record_efb_copy_to_tex`,
   `build_efb_copy_tex_spirv`):**
   - Identity color copies (`Rgba8`/`Rgb5A3` when EFB alpha is preserved or opaque, or `Rgb565`
     when EFB alpha is opaque, with even extents for `half_scale`) execute a single GPU-to-GPU
     `vkCmdCopyImage` (1:1) or `vkCmdBlitImage(..., vk::Filter::LINEAR)` (`half_scale`),
     preserving hardware tile compression and avoiding linear buffer round-trips.
   - All other formats (depth `D32_SFLOAT`, `R4`/`R8`/`RA4`/`RA8`/`A8`/`G8`/`B8`/`RG8`/`GB8`,
     BT.601 `intensity_yuv`, odd-sized half-scale, and partial `dst_y` sub-band compositing) run
     the `8x8` `cp_efb_copy` direct image-to-image compute shader (`OpImageFetch` from hardware-tiled
     `efb_color`/`efb_depth` directly to `OpImageWrite` on the `STORAGE` target `VkImage`, matching
     Dolphin's `TextureConversionShader` with zero intermediate linear staging buffers). Contiguous
     runs of `EfbCopyToTex` and `AsyncEfbRamSync` ops are grouped in `record_batch_ops` so all
     compute dispatches run in `SHADER_READ_ONLY_OPTIMAL` before async readbacks transition once to
     `TRANSFER_SRC_OPTIMAL`.
6. **Deinterlace/Blit & FXAA Compute (`build_deinterlace_blit_spirv`, `build_fxaa_compute_spirv`):**
   - `8x8` compute passes for `Blend` (vertical 50/50 scanline average), `Weave` (interleaving
     `prev_field_buf`), and 4-neighbor luma-contrast FXAA. Completely bypassed in default
     `Bob && !fxaa` mode.

## 2. Memory Slabs, Blending, State Tracking, and Texture Cache

- **4-Slab Direct-Mapped Ring (`worker.rs`):** `SLAB_COUNT = 4` (`2` in-flight `FrameSlot`s + `1`
  active CPU slab + `1` ready recycled slab = provably deadlock-free). Per-slab capacities:
  `131,072` vertices (`8 MiB`), `524,288` indices (`2 MiB`), `4,096` UBO draws (`5 MiB`), and
  `524,288` `XfPool` `uvec4` words (`8 MiB`), all allocated with `BufferMem::HostCachedUpload`
  (preferring unified `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT | HOST_CACHED` on Apple Silicon
  and Android Mali, then cached host RAM on discrete GPUs).
- **Flipper Blending & Rasterization Parity (`vulkan.rs`):** Enables hardware `depthClamp`,
  `logicOp` (all 16 Flipper logic ops + `NoOp` fast path), and `dualSrcBlend` when supported;
  implements Flipper alpha blend factor remapping (`RemoveDstAlphaUsage`, `RemoveDstColorUsage`,
  `RemoveSrcColorUsage`, subtract alpha, `CONSTANT_ALPHA`); and forces `CullMode::NONE` for
  `Points`, `Lines`, and `LineStrip`.
- **Vulkan State Tracking & TBDR Clears (`worker.rs`):** `record_batch_ops` resolves interned
  `batch.pipeline_keys` once per batch, tracks dirty `pipeline`, `viewport`, `scissor`,
  `index_buffer`, and `(ds_gfx, dyn_off)` bindings to eliminate redundant Vulkan calls, uses
  epoch-persistent per-slab descriptor pools (`MAX_SLOT_GFX_SETS = 8192`) with 1-entry inline
  last-bound caches and zero-dependency `FxHashMap`, and uses `render_pass_clear` (`LOAD_OP_CLEAR`)
  when a full color+depth clear begins a render pass after `EfbCopyToTex` or `post_clear`.
- **Flipper Texture Cache (`cache.rs`):** Decodes all GameCube block-tiled formats (including split
  even-AR/odd-GB TMEM `RGBA8`), uses an 8-slot per-unit register-signature cache
  (`resolve_unit_for_draw`), 64-bit word content hashing with O(1) epoch-validated draw hits,
  selective paletted/TMEM/MEM1-range invalidation, and a 36-entry sampler table (`3 wrap_s x
  3 wrap_t x 2 mag x 2 min`) honoring `Native`, `Bilinear`, and `Nearest` modes plus `1x..16x`
  anisotropy clamped to device limits.
- **On-Demand EFB CPU Peek, `PE_BBOX`, and Adaptive EFB-to-Texture MEM1 Sync:**
  - `read_efb32` / `write_efb32` track `efb_gpu_color_dirty` and `efb_gpu_depth_dirty`, syncing the
    requested EFB plane to `PeState` via `GxCmd::SyncEfbRectToCpu` only when the CPU actually
    reads or pokes a dirty plane (zero cost on frames without EFB peeks).
  - When `pe.bbox_active` is armed, `VkBatchCollector` projects emitted primitive geometry through
    XF matrices with Flipper culling and scissor clamping to update `pe.bbox[0..4]` in 2x2 quads
    (zero cost when `bbox_active == false`).
  - EFB-to-Texture copies execute in GPU VRAM for crisp upscaled sampling (coalescing EFB layout
    transitions across consecutive copies). Before interactive XFB presentation starts (e.g.
    bare-metal hardware tests) or when `set_efb_copy_to_ram(true)` is set, unseen copies sync
    synchronously to MEM1 with sentinel refresh. During live gameplay (`has_presented_xfb == true`),
    unseen CPU-read EFB copies (such as 2x2 Z24 lens-flare occlusion queries) record inline into a
    per-slot `HostReadback` buffer (`GxBatchOp::AsyncEfbRamSync`) and harvest once that slot's
    fence naturally completes (~1 frame later), preserving CPU-visible MEM1 readbacks with zero
    mid-frame `vkWaitForFences` stalls.

## 3. Async 1x-8x Scanout and Platform Zero-Copy Presentation Rings

`VkBatchCollector::on_efb_copy` unconditionally uses the asynchronous `GxCmd::CopyXfbGpuOnly` path
across all internal scales (`1x..=8x`) and FXAA settings, eliminating synchronous mid-frame
`CopyAndReadback` fence stalls and CPU RGBA <-> YUV422 MEM1 round-trips at 1x. `gc-core` reads
directly from `VulkanGxBackend::readout_rgba()` whenever `has_presented_xfb()` is true, while
`SoftwareGx` and CPU-only MEM1 XFB homebrew continue using VI MEM1 YUV422 scanout.

`GpuWorker` tracks `efb_alpha_opaque` across clears and draws (and `build_clear_cmd` forces clear
alpha `1.0` for Flipper's alpha-less `RGB8_Z24` and `RGB565_Z16` EFB formats). When
`DeinterlaceMode::Bob` and `!fxaa`, scanout bypasses `out_buf_a`, `out_buf_b`, `cp_deint`, and
`prev_field_buf` (`prev_field_buf` copies run only in `Weave` mode):

| Platform / Mode | Extension & Sync | Ring / Fast Path |
|---|---|---|
| **macOS (`IosurfaceRing`)** | `VK_EXT_metal_objects` (`VkImportMetalIOSurfaceInfoEXT` + `VkExportMetalIOSurfaceInfoEXT`) | 4-slot `IOSurface`-backed `VkImage` ring; `CopyXfbGpuOnly` issues 1-pass `vkCmdCopyImage(efb_color -> IOSurface)` (safe even for `RGBA6_Z24` because `video_metal.rs` forces alpha `1.0`), so `PresentIosurface` only waits on the in-flight fence |
| **Android (`AhbRing`)** | `VK_ANDROID_external_memory_android_hardware_buffer` (dedicated `allocationSize = 0` per `VUID-VkMemoryAllocateInfo-pNext-01874`) + `VK_KHR_external_semaphore_fd` (`SYNC_FD`) + optional `VK_EXT_queue_family_foreign` | 4-slot `AHardwareBuffer`-backed `VkImage` ring; `CopyXfbGpuOnly` imports GLES `release_fd` (`TEMPORARY`), copies `efb_color -> ahb_img` in 1 pass (safe for `RGBA6_Z24` because `forge-app`'s GLES `PICTURE` shader forces alpha `1.0`), signals `ready_sem`, and exports `ready_fd` immediately so `PresentAndroidAhb` hands the frame to OpenGL ES with zero CPU-GPU `vkWaitForFences` stall. Each `AhbFrame` holds an independent RAII `AHardwareBuffer_acquire` / `AHardwareBuffer_release` guard (`AhbRef`) so queued frames remain live across ring resize or worker shutdown |
| **Linux (`DmabufRing`)** | `VK_KHR_external_memory_fd` + `VK_EXT_external_memory_dma_buf` (`DRM_FORMAT_ABGR8888`, linear) | 4-slot DMA-BUF ring; `CopyXfbGpuOnly` copies directly into a free DMA-BUF slot (`vkCmdCopyImageToBuffer` when `Bob && !fxaa`, safe even for `RGBA6_Z24` because `forge-app`'s OpenGL `PICTURE` shader forces alpha `1.0` and `readout_rgba` forces `0xFF` on snapshot readbacks) |
| **Unix (`SharedRing`)** | `VK_KHR_external_memory_fd` + `VK_KHR_external_semaphore_fd` (`OPAQUE_FD`) | 4-slot opaque-FD ring + binary ready/released semaphores for `forge-app` `Screen::share` (`CopyXfbGpuOnly` uses 1-pass `vkCmdCopyImageToBuffer` into `xfb_snapshot_buf` whenever `Bob && !fxaa`) |
| **Host Readback** | Staged per-slot `HostReadback` buffer | `CopyXfbGpuOnly` stages into `readback_buf` on the same submission; `readout_rgba` writes directly into the caller's `out_rgba` (forcing `0xFF` alpha in-register only when `!efb_alpha_opaque`) |

- **Repeat Vblanks and Snapshots:** Static or 30 FPS even vblanks copy the last completed ring slot
  into the next free slot so 60 Hz hosts rotate cleanly without exposing a half-drawn EFB. On-demand
  `ReadbackSnapshot` (for screenshots and savestates) reads cleanly from the staged readback slot,
  `xfb_snapshot_buf`, `last_iosurface_snapshot`, `last_ahb_snapshot` (keeping AHB images in
  `GENERAL` layout to avoid concurrent GLES layout hazards), or `last_dmabuf_snapshot`.

## 4. Apple Silicon (MoltenVK) & Android Mali Valhall Hardening

- **MoltenVK Discovery (`vulkan.rs`):** Searches macOS/iOS app bundle `Frameworks/libMoltenVK.dylib`,
  `VULKAN_SDK`, and Homebrew paths, enables `VK_KHR_portability_enumeration` +
  `VK_KHR_portability_subset`, and gates optional device features (`samplerAnisotropy`,
  `depthClamp`, `logicOp`, `dualSrcBlend`) gracefully.
- **ARM Mali Valhall (`Mali-G715`) Hardware/Driver Fixes:**
  1. **Depth-replace with `ZMODE[0] == 0`:** Always keeps `depth_test_enable = true` (using
     `CompareOp::ALWAYS` with `depth_write = false` when Flipper `ZMODE[0] == 0`), avoiding a
     Mali Valhall GPU hang when `OpExecutionMode DepthReplacing` (`FragDepth`) executes with
     `depthTestEnable = false` on a depth-attached render pass.
  2. **IDVS 4-wide/16-wide vertex packet clamping:** Clamps `VertexIndex` and every `XfPool` SSBO
     load with `GLSL_UMIN` in vertex shaders and pads `GxFrameBatch::vertices` to 16-vertex
     boundaries (`pad_tail_for_idvs`) so Mali IDVS never reads uninitialized `xf_hdr_off` words
     past `max_vertex_index`.
  3. **TEV `.sat` peephole clamp preservation:** Selects dynamic `[lo, hi]` TEV clamp bounds
     (`[0, 1]` vs `[-4, 4]`) before a single `GLSL_FCLAMP` (and reloads the loop stage counter in
     `l_cont`) so Mali Valhall's `.sat` peephole pass cannot clamp negative 11-bit signed TEV
     intermediates to `0.0` across loop iterations.
  4. **Vulkan 1.1 `EXPORTABLE` capability probing:** Queries
     `vkGetPhysicalDeviceExternalBufferProperties`, `vkGetPhysicalDeviceExternalSemaphoreProperties`,
     and `vkGetPhysicalDeviceImageFormatProperties2` before enabling `OPAQUE_FD`, `DMA_BUF_EXT`, or
     `ANDROID_HARDWARE_BUFFER_ANDROID` + `SYNC_FD`, preventing `VK_ERROR_INVALID_EXTERNAL_HANDLE`.
- **Android scheduling:** no thread is bound to a core and none has a raised priority. `apps/gcemu`
  finds the `"gc-gx-vk"` thread by its name and reports it with `gcemu-worker` to the system's
  performance hints (`forge_app::android_perf::PerfHints`). The thread writes one line to `logcat`
  when it starts (`[gc-gx-vk] android worker gpu=... ahb_zero_copy=...`).

## Known Limitations

- Internal resolution scaling (`1x..=8x`) operates on color, depth, and GPU-resident EFB-to-Texture
  copies; CPU EFB peeks (`read_efb32`) downsample back to native `1x` (`640x528`) per Flipper's
  architectural memory map.
- Flipper `zfreeze` and hardware 3-sample MSAA patterns are not yet implemented in `gc-gx-vk`.
- On GPUs lacking `logicOp` or `dualSrcBlend`, affected draws fall back gracefully to standard
  alpha blending without failing device initialization.
