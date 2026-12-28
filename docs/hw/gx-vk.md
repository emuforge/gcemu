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
structural validator. `shaders.rs` generates six shader families, all verified against Khronos
`spirv-val --target-env vulkan1.1`:

1. **Flipper GPU-XF Vertex Shader (`build_uber_vertex_spirv`, `build_specialized_vertex_spirv`):**
   Reads compact 64-byte (1-cache-line) `RawGpuVertex` records (`set = 0, binding = 0`) decoded
   directly from the GP FIFO into persistently mapped Vulkan memory by
   `CpState::decode_vertices_raw_slice` (bypassing CPU `XfState::transform_vertex`, `InputVertex`
   staging, and worker-thread vertex `memcpy` completely) and a unified NaN-proof `uvec4[]`
   `XfPool` SSBO (`set = 0, binding = 3`) addressed per-vertex via `xf_hdr_off` (plus optional
   conditional fetch via `ext_off` when `NBT` normals or `tex2..7` are present). Executes the full
   Flipper Transform Unit on the GPU: modelview matrix skinning (`PosMatIdx`),
   perspective/orthographic projection into Vulkan NDC (`0 <= z <= w`, inverted Y when
   `viewport.ht < 0`), line and point-sprite quad corner expansion, conditional normal and NTB
   transformation, 2-channel 8-light Flipper hardware lighting (all diffuse and attenuation modes
   + exact Flipper `(mat * (l + (l >> 7))) >> 8` integer modulation), and 8-stage texture
   coordinate generation (Regular ST/STQ, Dual-Tex post-matrix with identity skipping, Emboss bump
   mapping, Color0/Color1, `q == 0` handling, and BP `SU_SSIZE`/`SU_TSIZE` scaling). Specialized
   pipelines emit only active color channels (`0..=2` `vec4`) and active texcoords (`0..=8`
   `vec3`) matching the specialized fragment shader and omit inactive line/point corner, normal,
   lighting, and texgen code.
2. **Uber-Fragment (`build_uber_fragment_spirv`):** Precompiled at context creation so frame 1
   never stalls on shader compilation. Evaluates up to 4 indirect texturing stages (`BPMEM_IREF`,
   `RAS1_SS0`/`RAS1_SS1`, `IND_MTX 0..2`, `IND_CMD 0..15`, wrapping, and `BUMP_ALPHA` channels
   5/6), up to 16 Flipper TEV combiner stages with exact 8-bit unsigned input masking (`& 0xFF`)
   and compare mode (`c_bias == 3` / `a_bias == 3`: `R8`, `GR16`, `BGR24`, `RGB8`, `A8`), `KONST`
   constants, `TEV_REGISTER 0..3`, `TEV_KSEL` RGBA channel swap tables, single-sample binary-tree
   texture dispatch across 8 bound `sampler2D` units, two-clause alpha test (`OpKill`), Z-texture
   depth replacement/addition (`BPMEM_ZTEX1` / `BPMEM_ZTEX2`, `U8`/`U16`/`U24`, `DepthReplacing` +
   `FragDepth`), full perspective (`FOG_B_MAG`/`FOG_B_EXP`), orthographic, and range-adjusted
   (`FOG_RANGE`) fog across all 5 Flipper curves (`Lin`, `Exp`, `Exp2`, `BackExp`, `BackExp2`),
   and constant destination alpha (`BPMEM_DSTALPHA`, including dual-source `Index 1` blending when
   combined with `SrcAlpha`/`InvSrcAlpha` color blending).
3. **Dolphin-Style Hybrid Async Specialized TEV Fragment (`build_specialized_fragment_spirv_with_caps`):**
   Emits pure-SSA, straight-line constant-folded SPIR-V fragment shaders keyed by `PipelineKey`
   (including per-stage `TevStageUid` inputs/ops/bias/scale/clamp/dest, constant `texmap`/
   `texcoord` direct `OpImageSampleImplicitLod`, compile-time `OpVectorShuffle` swap tables,
   compile-time Flipper `KONST` fractions, algebraic folding of `ZERO`/`ONE` TEV inputs, exact
   active alpha-test/fog/Z-texture/indirect ops, compact active varyings matching the specialized
   vertex shader, and `OpExecutionMode EarlyFragmentTests` whenever `!ztex_depth_write &&
   (alpha_test_mode == 0 || early_z)`). At startup, `GpuWorker` pre-warms common Flipper
   fixed-function ubershader permutations in a single batched `vkCreateGraphicsPipelines` call and
   spawns a background `"gc-gx-vk-pipe"` compiler thread with its own `VkPipelineCache`. On any new
   `PipelineKey` miss during gameplay, draws immediately render with the matching pre-warmed
   ubershader (0 ms stall) while the background thread compiles the specialized pipeline and swaps
   it in seamlessly once ready; on shutdown, both caches merge into `<cache_dir>/vk-pipeline-cache.bin`.
4. **GPU-Resident EFB-to-Texture Fast Path & Compute (`record_efb_copy_to_tex`,
   `build_efb_copy_tex_spirv`):** When copying EFB color in identity RGBA/RGB formats (`Rgba8` /
   `Rgb5A3` when EFB alpha is preserved or opaque, or `Rgb565` when EFB alpha is opaque, with even
   dimensions for `half_scale`), `record_efb_copy_to_tex` executes a single GPU-to-GPU
   `vkCmdCopyImage` (full-size) or `vkCmdBlitImage` with `vk::Filter::LINEAR` (`half_scale`),
   preserving hardware tile compression and avoiding all intermediate linear buffers and compute
   barriers. All other formats (depth `D32_SFLOAT`, `R4`/`R8`/`RA4`/`RA8`/`A8`/`G8`/`B8`/
   `RG8`/`GB8`, BT.601 `intensity_yuv`, or odd-sized half-scale copies) run the `8x8` compute pass
   directly in GPU VRAM with zero CPU readback or fence stall.
5. **Deinterlace and EFB-to-XFB Blit Compute (`build_deinterlace_blit_spirv`):** `8x8` compute
   pass supporting progressive copy, `Bob`, `Blend` (vertical 50/50 scanline blend), and `Weave`
   (interleaving current and previous field buffers), forcing opaque alpha (`0xFF`) to match
   Flipper's alpha-less YUV422 XFB scanout.
6. **Post-Process FXAA Compute (`build_fxaa_compute_spirv`):** `8x8` compute pass performing
   4-neighbor luma contrast edge detection and directional anti-aliasing.

## Blending, Rasterization, and Dedicated Render Thread (`gc-gx-vk`)

- **Flipper Blending & Rasterization Parity (`vulkan.rs`):** Enables hardware `depthClamp`,
  `logicOp` (all 16 Flipper logic ops + `NoOp` fast path), and `dualSrcBlend` when supported by
  the physical device; implements Flipper alpha blend factor mapping (`RemoveDstAlphaUsage`,
  `RemoveDstColorUsage`, `RemoveSrcColorUsage`, subtract alpha, and `BPMEM_DSTALPHA`); and forces
  `CullMode::NONE` for `Points`, `Lines`, and `LineStrip`.
- **Dedicated `MTGS` Render Thread (`worker.rs`):** All Vulkan handles live exclusively on the
  `"gc-gx-vk"` OS thread (with specialized pipeline compilation offloaded to `"gc-gx-vk-pipe"`).
  Four recycled direct-mapped `GxFrameBatch` slabs (`BufferMem::HostCachedUpload`, `2` in-flight
  `FrameSlot`s + `1` active CPU slab + `1` ready recycled slab) let the emulation thread write
  64-byte vertices, indices, `XfPool` headers, and deduplicated `TevUniforms` (`MappedUboBuf`)
  straight into host-visible coherent Vulkan buffers with zero worker-thread `memcpy` and zero
  steady-state heap allocations. Batched texture uploads copy via per-slot persistently mapped
  `8 MiB` `tex_staging` rings with in-place `Image2D` reuse and 2-slot deferred destruction (zero
  `vkDeviceWaitIdle` or per-texture fence waits). Internal pipeline, texture, and per-slab
  descriptor tables use a fast zero-dependency `FxHasher` plus 1-entry inline last-bound caches
  and epoch-persistent per-slab descriptor pools (`MAX_SLOT_GFX_SETS = 2 * MAX_SLOT_DRAWS`).
- **Incremental `XfPool` Arena and Cross-XF Draw Coalescing (`lib.rs`, `worker.rs`):**
  `XfUniformCache` tracks dirty XF sub-blocks (`pos_matrices`, `normal_matrices`, `post_matrices`,
  `lights`) via `XfState` generation counters, lazily skipping unused normal/post/light sub-blocks
  when disabled, and appends only changed active sub-blocks plus an 18-word header directly into
  the slab's mapped `uvec4[]` `XfPool` SSBO (`binding = 3`). Because each `RawGpuVertex` carries
  its own `xf_hdr_off`, `LastDrawState` compares only O(1) BP/viewport/texture/topology
  generations, merging consecutive display-list draws even across XF matrix, light, and material
  register changes into single `vkCmdDrawIndexed` calls without rebuilding `TevUniforms` or
  querying `TextureCache`. Secondary coalescing canonicalizes inactive TEV stages, unbound texture
  slots, and disabled fog/ztex/indirect fields in `TevUniforms` and compares against
  `MappedUboBuf::matches_slot(prev.ubo_idx, &uniforms)` directly. Inside `record_batch_ops`,
  `GpuWorker` resolves interned `batch.pipeline_keys` once per batch, dirty-tracks `pipeline`,
  `viewport`, `scissor`, and `(ds_gfx, dyn_off)` to eliminate redundant Vulkan state calls, and
  uses `render_pass_clear` (`LOAD_OP_CLEAR`) when a full color+depth clear begins a render pass
  after `EfbCopyToTex`.
- **Direct 1x/2x/4x+ Scanout, Pipelined Zero-Copy Presentation, & Snapshot Preservation:**
  - `VkBatchCollector::on_efb_copy` always uses the asynchronous `CopyXfbGpuOnly` path across
    all Vulkan scales (`1x..=8x`) and FXAA settings (eliminating synchronous mid-frame
    `CopyAndReadback` stalls and CPU RGBA <-> YUV422 MEM1 round-trips at 1x). `gc-core` reads
    directly from `VulkanGxBackend::readout_rgba()` whenever Vulkan has presented an XFB
    (`has_presented_xfb`), while CPU-only MEM1 XFB homebrew and `SoftwareGx` continue using
    VI MEM1 YUV422 scanout.
  - `GpuWorker` tracks `efb_alpha_opaque` across clears and draws (and `build_clear_cmd` forces
    clear alpha `1.0` for Flipper's alpha-less `RGB8_Z24` / `RGB565_Z16` EFB formats). When
    `DeinterlaceMode::Bob` (default progressive mode) and `!fxaa`, scanout completely bypasses
    `out_buf_a`, `out_buf_b`, `cp_deint`, and `prev_field_buf`:
    - **macOS `IOSurface`:** `CopyXfbGpuOnly` issues a single GPU-to-GPU
      `vkCmdCopyImage(efb_color -> IOSurface VkImage)` directly on the active command buffer (safe
      even for `RGBA6_Z24` because `video_metal.rs` forces `alpha = 1.0`) and stashes the in-flight
      slot so `PresentIosurface` only waits on that already-in-flight fence with zero second
      command buffer, zero second submit, and zero linear buffer round-trip.
    - **Android `AHardwareBuffer` (`AhbRing` + `SYNC_FD`):** Uses
      `VK_ANDROID_external_memory_android_hardware_buffer` (dedicated `allocationSize = 0` export
      with `AHardwareBuffer_release` on destroy) and `VK_KHR_external_semaphore_fd` (`SYNC_FD`
      ready-fence export + `TEMPORARY` release-fence import). `CopyXfbGpuOnly` copies directly
      from `efb_color` into the next free AHB slot (`vkCmdCopyImage` in `Bob && !fxaa`, safe even
      for `RGBA6_Z24` because `forge-app`'s GLES `PICTURE` shader forces `alpha = 1.0`), waits on
      the previous GLES `release_fd` on the GPU, signals `ready_sem`, and exports `ready_fd`
      immediately so `PresentAndroidAhb` hands the frame to OpenGL ES (`HardwarePicture`) with
      zero CPU-GPU `vkWaitForFences` stall and zero CPU pixel copies.
    - **Linux `DMA-BUF`:** `CopyXfbGpuOnly` copies directly into a free `DmabufRing` slot
      (`vkCmdCopyImageToBuffer` in `Bob && !fxaa && efb_alpha_opaque`) on the same command buffer,
      so `PresentDmabuf` only waits on that fence with zero second submit.
    - **Unix `Shared` & Host Readback (`gcemu-dev`, Windows, fallback):** Copies directly from
      `efb_color` to `xfb_snapshot_buf` / `readback_buf` in a single pass; host readback forces
      opaque `0xFF` alpha in-register only when `!efb_alpha_opaque`, and `VulkanGxBackend::readout_rgba`
      writes directly into the caller's `out_rgba` buffer (eliminating a duplicate 20 MiB CPU
      `memcpy` at 4x).
  - `prev_field_buf` copies are skipped completely unless `DeinterlaceMode::Weave` is active.
  - On-demand `ReadbackSnapshot` (for screenshots and savestates) reads cleanly from the staged
    readback slot, `xfb_snapshot_buf`, `last_iosurface_snapshot`, `last_ahb_snapshot` (keeping
    the AHB in `GENERAL` layout to avoid concurrent GLES layout hazards), or
    `last_dmabuf_snapshot`, and static or 30 FPS even vblanks repeat the last completed ring slot
    into the next free slot so 60 Hz hosts keep rotating smoothly without presenting a half-drawn EFB.
- **On-Demand EFB CPU Peek, `PE_BBOX`, and Adaptive EFB-to-Texture MEM1 Sync:**
  - `VulkanGxBackend::read_efb32` and `write_efb32` track per-plane dirty flags
    (`efb_gpu_color_dirty`, `efb_gpu_depth_dirty`) and sync `efb_color` (`R8G8B8A8_UNORM`) or
    `efb_depth` (`D32_SFLOAT` converted to 24-bit integer Z) into `PeState` on demand via
    `GxCmd::SyncEfbRectToCpu` only when the CPU actually reads/pokes a dirty EFB plane. Normal
    frames without CPU EFB peeks incur zero stalls, and bursts of consecutive peeks sync only once.
  - When `pe.bbox_active` is enabled (via `BPMEM_CLEARBBOX1/2`), `VkBatchCollector` projects
    emitted primitive geometry through the active XF position/projection/viewport matrices with
    Flipper culling and scissor clamping to update `pe.bbox[0..4]` in 2x2 pixel-quad granularity
    (zero cost when `bbox_active == false`).
  - EFB-to-Texture copies always execute on GPU VRAM for crisp upscaled texture sampling.
    Before interactive XFB presentation begins (e.g. bare-metal/headless tests) for targets not yet
    bound as GPU-only render targets, or whenever `set_efb_copy_to_ram(true)` is enabled, copies
    also write exact block-tiled pixels back to MEM1 (via `gc_gx::texture::encode_efb_to_texture`
    plus sentinel refresh); during active 60 Hz XFB frames, default mode matches Dolphin's
    VRAM-only fast path so multi-copy/frame games remain stall-free.

## Scaling, Filtering, Texture Cache, and Portability

- **Internal Resolution Scaling (`1x` to `8x`):** EFB color (`R8G8B8A8_UNORM`), EFB depth
  (`D32_SFLOAT` with `TRANSFER_SRC`), and GPU-resident EFB-to-Texture copies scale cleanly at
  `1x..=8x` and recreate live on `set_config`.
- **Per-Unit Filtering and Anisotropy:** A 36-entry sampler table (`3 wrap_s x 3 wrap_t x 2 mag x
  2 min`) honors each Flipper texture unit's `TX_SETMODE0` nearest/linear filter bits in `Native`
  mode, `Bilinear`/`Nearest` overrides, and `1x`..`16x` anisotropic filtering clamped to device
  limits.
- **Flipper Texture Cache (`cache.rs`):** Decodes all GameCube block-tiled formats (including
  split even-AR / odd-GB TMEM-preloaded `RGBA8`), tracks GPU-resident EFB-to-Texture entries with
  MEM1 sentinel verification, uses fast `FxHashMap` tables, an 8-slot per-unit register-signature
  fast cache (`resolve_unit_for_draw`), and fast 64-bit word hashing with O(1) epoch-validated
  draw-call hits (skipping redundant frame-end `bump_epoch` when `GXInvalidateTexAll` already ran
  in the frame), plus selective paletted, TMEM, and MEM1 dirty-range invalidation.
- **MoltenVK (Apple Silicon) & Android Mali TBDR Portability (`vulkan.rs`, `worker.rs`, `share.rs`):**
  - Searches macOS/iOS MoltenVK bundle, `VULKAN_SDK`, and Homebrew (`/opt/homebrew/lib/libMoltenVK.dylib`,
    `/opt/homebrew/opt/molten-vk/lib/libMoltenVK.dylib`) paths, enables
    `VK_KHR_portability_enumeration` + `VK_KHR_portability_subset`, and gracefully gates optional
    device features (`samplerAnisotropy`, `depthClamp`, `logicOp`, `dualSrcBlend`) so Mali GPUs
    lacking `logicOp` or `dualSrcBlend` fall back cleanly without failing device init.
  - Uses 3-tier unified-memory-aware allocation (`DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT | HOST_CACHED`
    first for Apple Silicon `MTLStorageModeShared` and Android Mali UMA, falling back to cached
    host RAM on discrete GPUs), explicit `VkSubpassDependency` tile barriers, a dedicated
    `LOAD_OP_CLEAR` TBDR clear render pass (`render_pass_clear`) for full color+depth post-copy
    clears, and full compute/transfer WAR barriers across `out_buf_a`, `out_buf_b`, and
    `prev_field_buf` for multi-EFB-copy + FXAA + Weave pipelines.
  - **ARM Mali Valhall (`Mali-G715`) hardware/compiler hardening:**
    - Always keeps `depth_test_enable = true` (using `CompareOp::ALWAYS` with `depth_write = false`
      when Flipper `ZMODE[0] == 0`), avoiding a Mali Valhall hang when `OpExecutionMode DepthReplacing`
      (`FragDepth`) executes with `depthTestEnable = false` on a depth-attached render pass.
    - Clamps `VertexIndex` and every `XfPool` SSBO load with `GLSL_UMIN` in
      `build_uber_vertex_spirv` and pads `GxFrameBatch::vertices` to 16-vertex boundaries
      (`pad_tail_for_idvs`) so Mali Valhall IDVS 4-wide/16-wide vertex packets never read
      uninitialized `xf_hdr_off` words past `max_vertex_index` into out-of-bounds GPU memory.
    - Selects dynamic `[lo, hi]` TEV clamp bounds (`[0, 1]` vs `[-4, 4]`) before a single
      `GLSL_FCLAMP` (and reloads the loop stage counter in `l_cont`) so Mali Valhall's `.sat`
      peephole pass cannot clamp negative 11-bit signed TEV intermediates to `0.0` across loop
      iterations.
    - Queries Vulkan 1.1 `vkGetPhysicalDeviceExternalBufferProperties` and
      `vkGetPhysicalDeviceExternalSemaphoreProperties` for `EXPORTABLE` support before enabling
      `supports_sharing` (`OPAQUE_FD`) or `supports_dmabuf` (`DMA_BUF_EXT`), preventing
      `VK_ERROR_INVALID_EXTERNAL_HANDLE` on Android Mali drivers.
  - Exports Unix `VK_KHR_external_memory_fd` + `VK_KHR_external_semaphore_fd` (when `EXPORTABLE`),
    Linux DMA-BUF 4-slot rings, macOS MoltenVK `VK_EXT_metal_objects` `IOSurface` 4-slot rings,
    and Android `VK_ANDROID_external_memory_android_hardware_buffer` + `SYNC_FD` 4-slot rings,
    and falls back gracefully to host readback or `SoftwareGx` when unavailable.
