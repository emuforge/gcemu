# Performance

This page records verified, hardware-accurate optimization passes across `gc-jit`, `gc-dsp`,
`gc-dsp-jit` (Macronix DSP LLE + native JIT), `gc-gx` (CPU Flipper GX frontend), and `gc-gx-vk`
(Vulkan 1.1+ Flipper GX), along with how equivalence was checked and what the measurements do
and do not show.

## Measurement setup

- **Date:** 2026-12-27
- **Hosts measured:**
  - Linux `x86_64` with NVIDIA GeForce RTX 3060 (Vulkan 1.1+).
  - macOS `arm64` Apple Silicon M2 (MoltenVK + `IOSurface` zero-copy).
  - Android `arm64-v8a` Google Pixel 8 Pro (Tensor G3 Cortex-X3 + Mali-G715 Vulkan 1.3 +
    `AHardwareBuffer` zero-copy + ADPF).
- **Build:** `cargo build --release -p gcemu-dev` (`lto = "thin"`, `codegen-units = 1`).
- **Workload:** Mario Kart: Double Dash!! (`GM4E01`, NTSC-U, `.rvz` Zstd 128 KiB chunks, read-only)
  used strictly as a repeatable benchmark workload spanning boot, Progressive Scan UI, 3D Lakitu
  intro rendering, and full-screen THP video decoding with 32 kHz DSP audio.
- **Reproduce:**

```text
target/release/gcemu-dev run /path/to/game.rvz --frames N --cpu jit --gpu vulkan --dsp lle --disc-speed fast
target/release/gcemu-dev run /path/to/game.rvz --state /path/to/slot.state --frames 120 --profile --cpu jit --gpu vulkan --scale 2 --fxaa --dsp lle
target/release/gcemu-dev verify /path/to/game.rvz --frames 60 --cpu interpreter --gpu software --dsp lle
```

## Optimization passes

| Round | Commit | Crate(s) | Changes | Why output stays identical |
|---|---|---|---|---|
| 1 | `2cb78e8` | `gc-jit` | Multi-BAT 128 KiB MEM1 fastmem coverage (`DBAT0..3`/`4..7`), general 1..=8 instruction idempotent poll-loop O(1) fast-forward, 2-level inline L1/L2 SMC check (`smc` traps `18,229 -> 0`), runtime-detected VEX-128 FMA3 Paired Singles + scalar FMAs with 2Sum halfway-tie fallback, `FPSCR.NI = 1` fast path, inline FP/PSQ/`lmw`/`stmw`/`mfmsr`/`mtmsr`/cache ops, and O(1) dispatch table entry | Poll fast-forward statically proves side-effect-free, register-idempotent MEM1 loops and aligns cycles to exact loop multiples; FMA3 falls back to exact software 2Sum on halfway ties; L2 SMC checks exact compiled word bits before resuming |
| 2 | `837adda` | `gc-dsp` | Pre-decoded 8-byte `DecodedInst` IRAM/IROM caches (invalidated on IRAM DMA, reset, or savestate load), `has_enabled_exception()` fast check, and bounded-DFS multi-block pure wait-loop fast-forward (`1..=16` instructions) with runtime purity + full `RegSnap` fixed-point verification and idle slice wakeup suppression | Pre-decoded cache is a pure structural projection of IRAM/IROM excluded from `Stateful`/`PartialEq`; wait-loop fast-forward verifies fixed-point register state at runtime and wakes immediately on any mailbox, control, or interrupt event |
| 3 | `e1a91d5` | `gc-gx-vk` | Per-slot resettable descriptor pools with cached per-draw texture descriptor sets, 3x3 wrap-mode sampler grid, 4,096-draw / 131,072-vertex batching, content-hashed MEM1 texture retention across `GXInvalidateTexAll` (`tex_up` stalls `9 -> 0` per frame), removal of premature per-32B-WGP batch flushes, and ZTex `DepthReplacing` isolated to ZTex-active pipelines | Content hashing detects actual MEM1 pixel changes so identical textures skip redundant uploads; isolating `DepthReplacing` preserves Early-Z only where `ztex_op == 0` or `early_z == true` |
| 4 | `b9ec096` | `gc-jit` | Native quantized `psq_l*`/`psq_st*` across all valid GQR types (`f32`/`u8`/`u16`/`i8`/`i16`) and indexed forms using 64-entry `DEQUANTIZE_TABLE`/`QUANTIZE_TABLE`, inline 64-byte Write Gather Pipe (`0xCC00_8000`) staging buffer with out-of-line burst drain, and native `ps_sum0`/`ps_sum1`/`ps_div`/`ps_cmp*`/`ps_res`/`ps_rsqrte`/`fres`/`frsqrte`, rounding `frsp`, and `fctiwz` +/-0.0 paths | Every lowered instruction matches `gc-cpu` bit-for-bit across differential `run_checked` tests (GPR, FPR, CR, XER, FPSCR, WGP bursts, and 24 MiB MEM1); partial WGP staging tails drain cleanly on every JIT exit |
| 5 | `c6ef166` | `gc-gx-vk` | Inline GPU compute shader for EFB-to-Texture (eliminating 14 mid-frame PCIe readbacks/fence waits per frame), persistently mapped per-slot texture staging with zero `vkDeviceWaitIdle`, epoch-validated 64-bit word texture hashing, async `CopyXfbGpuOnly` pipelining, 3-level single-sample SPIR-V texture dispatch, `vkCmdDrawIndexed` + `LastDrawState` coalescing, plus Indirect Texturing, TEV compare, blend/LogicOp/DstAlpha, perspective/ortho/range fog, and TMEM split `RGBA8` | GPU EFB-to-Texture preserves exact alpha, channel swizzles, BT.601 YUV intensity, and 2x2 half-scale averaging; `xfb_snapshot_buf` captures post-processed XFB before `post_clear`; frame-5 Vulkan 2x+FXAA matches Software 1x visually across HUD, fog, shadows, and lighting |
| 6 | `82d82c9` | `gc-gx` | Precompiled `CompiledVat` vertex descriptors with O(1) `vertex_size()` and in-place `decode_vertices_into()`, pre-decoded `XfCompiledCache` with `#[inline(always)]` `transform_vertex` hot path, batched contiguous MEM1 GP FIFO ring spans with deferred `FifoBuffer` compaction, `GxEventSink::needs_cpu_efb_clear()` hardware EFB clear skip, and block-by-block `decode_texture` | `CompiledVat` and `XfCompiledCache` are pure projections of CP/XF register state rebuilt on register write, reset, and savestate load; `SoftwareRenderer` keeps `needs_cpu_efb_clear() == true`; both Vulkan 2x+FXAA and Software 1x produce bit-exact frame hashes |
| 7 | `433662a` | `gc-gx`, `gc-gx-vk` | Moved Flipper XF vertex transform, 2-channel 8-light hardware lighting, and 8-stage texgen onto the Vulkan SPIR-V 1.3 vertex shader (`RawGpuVertex`, unified `XfPool` SSBO, single-pass `decode_vertices_raw`, `GxEventSink::needs_cpu_xf_transform()`, incremental `XfUniformCache`, cross-XF draw coalescing, 4-way ILP texture hashing, separate `paletted_epoch`) | GPU-XF matches `SoftwareGx` pixel-for-pixel across lighting, `PosMatIdx`, Dual-Tex, and point/line expansion; `SoftwareRenderer` keeps `needs_cpu_xf_transform() == true` and exact pinned `GXXB` shape hash |
| 8 | `a4876f5` | `gc-types`, `gc-bus`, `gc-core`, `apps/gcemu` | Added `FastmemArena` MEM1 bus backing (`0x0000_0000`, `0x8000_0000`, `0xC000_0000`), `step_frame_for_present(skip_cpu_scanout)` skipping redundant GPU `readout_rgba()` stalls and ~1 ms/f CPU YUV422 scanout during Unix zero-copy Vulkan presentation, and guarded DSP MMIO read catch-ups on mailbox polling loops | Active VI dimensions are read directly from VI registers without mutating emulated state; DSP catch-up still triggers whenever cycles advance or the DSP event deadline is reached; `BUS0`/`GCEM` shape hashes unchanged |
| 9 | `f15ada6` | `gc-dsp` | Register-only `ExtWb`, `WR == 0xFFFF` fast paths, 64-slot Fibonacci-hashed `CompiledLoop` cache with backward-liveness dead-`SR` elision, `PureOp::MaddLdaxN` FIR run-length fusion, 6 hot 2-op pairs, and cold IFX bailout before mutating architectural state | `CompiledLoop` is a derived cache excluded from `Stateful`/`PartialEq` and cleared on IRAM invalidation; cold IFX bailout reconstructs exact product/PC/loop state so audio output matches single-stepping bit-for-bit (`0xC6F8210E4A9BC372`) |
| 10 | `4724db2` | `gc-jit` | Ported Dolphin `Jit64` Hardware Fastmem (`FastmemArena` + `MOVBE` + async-signal-safe `SIGSEGV` fault redirection/backpatching + 4 KiB `mprotect` SMC), O(N) basic-block GPR (8 host regs + constant propagation) and FPR (12 host XMMs) `RegCache`, `downcount` in `R14`, CR/branch fusion, dead-CR/deferred-`FPRF`, vectorized SSE2 FP/PS guards with branchless `FPSCR.NI` FTZ, and plain supervisor `mfspr` lowering | Differential `run_checked` tests and all 6 bare-metal `.dol` hardware tests (`--check-jit`) match `gc-cpu` bit-for-bit across GPRs, FPRs, CR, XER, FPSCR, WGP bursts, MMIO/SMC faults, and 24 MiB MEM1 |
| 11 | `d65795e` | `gc-types`, `gc-core`, `apps/gcemu`, `apps/gcemu-dev` | Added `Bus::write_gather_pipe_bulk` single-drain MEM1 FIFO copy, `p50`/`p95`/`p99`/`max` hiccup telemetry in `gcemu-dev --profile`, scoped DSP MMIO `--profile` timer to catch-ups, and broke the `Arc<Shared>` reference cycle in `apps/gcemu` so `Machine`/`VulkanGxBackend` drop cleanly and `vk-pipeline-cache.bin` persists on exit | Bulk WGP preserves FIFO wrap and exact deferred `PE_TOKEN`/`PE_FINISH` cycle scheduling; `Weak::upgrade().is_none()` verifies clean teardown |
| 12 | `e629cbc` | `gc-gx`, `gc-gx-vk` | Hybrid Async Ubershaders in `gc-gx-vk` (compact `OpLoopMerge` SPIR-V ubershader, batched startup pre-warm, dedicated `"gc-gx-vk-pipe"` background compiler thread merging `VkPipelineCache`, zero-stall fallback on `PipelineKey` miss, epoch-persistent descriptor sets with `ds_gfx_allocs` capacity tracking), plus fixed-offset `CompiledVat` `decode_raw_idx16_fast` and zero-copy `CALL_DL` in `gc-gx` | Cold and warm pipeline caches produce bit-identical frame hashes (`0x3A2800CA17917A52`); `spirv-val --target-env vulkan1.1` validates all 7 SPIR-V modules; `SoftwareGx` keeps exact pinned `GXXB` shape hash |
| 13 | `b431536`, `392f9dc` | `gc-dsp-jit`, `gc-dsp`, `gc-core` | Ported Dolphin `Core/DSP/Jit/x64/` into `gc-dsp-jit` (2 MiB `CodeMemory`, 8,192-slot direct IRAM+IROM dispatch, 118/125 `MainOp`s + all 25 `ExtOp`s, self-looping `BLOOP`/`BLOOPI` burst kernel with dead-`SR_CMP_MASK` elision, cold IFX bailout, automatic `iram_gen` invalidation) and wired into `gc-core` for default `DspMode::Lle` execution while keeping `gc-dsp` and `gc-core` `#![forbid(unsafe_code)]` | 9/9 differential tests and 120f Luigi Circuit Slot 0 match `DspLle` interpreter bit-for-bit (`final_pc = 0x800EB638`, `fb_hash = 0xF649E000E94E1343`, `128,128` 32 kHz audio samples); `DSP0`/`GCEM` shape hashes unchanged |
| 14 | `2aed21a` | `gc-jit` | Expanded inline WGP staging to 4 KiB (`write_gather_pipe_bulk` + `sync`/`eieio` ordering), added Dolphin `BLR` hardware RSB (`call rel32` + `ret 8`) + inline 64-bit indirect dispatch, extended `Rc=1` compare-branch fusion, inlined `mftb(268/269)`, `rfi`, and `mtspr(HID0)`, added direct C-ABI MMIO + Locked-L1 (`0xE000_0000`) + L2 SMC trampolines, and raised ring code cache to 32 MiB | 23/23 differential `run_checked` tests and all 6 bare-metal `.dol` tests (`--check-jit`) match `gc-cpu` bit-for-bit; `sync`/`eieio` drains WGP before MEM1 reads |
| 15 | `0168aa7` | `gc-gx`, `gc-gx-vk` | Shrunk `RawGpuVertex` 2.25x (`144 B -> 64 B`, spilling optional NBT/`tex2..7` into `XfPool`), decoded vertices directly into 4 recycled coherent mapped Vulkan slabs (eliminating `vtx`/`idx`/`xf`/`ubo` `memcpy` on `gc-gx-vk`), deduplicated `TevUniforms` UBOs, and replaced hot-path SipHash `HashMap`s with zero-dep `FxHasher` + 1-entry inline pipeline/descriptor caches | `spirv-val --target-env vulkan1.1` validates the 64B vertex shader and all 7 SPIR-V modules; Slot 0 1x/2x and Melee frame hashes match bit-for-bit; `SoftwareGx` keeps exact pinned `GXXB` shape hash |
| 16 | `eb61296` | `gc-dsp-jit`, `gc-dsp` | Added direct C-ABI inline IFX callbacks + `DspLle::read_ifx_hot` (`0xFFD3`/`0xFFDD`), pinned `AC0`/`AC1` globally in `RSI`/`RDI`, added inline `emit_test_cond`, same-region `jmp rel32` block chaining, native `SI`/`$ST0..1`/`$SR`, and 8-way compile-time `SrMode` (`0xE000`) specialization for DRAM/COEF `AR3` and circular-WR FIR burst loops | 10/10 differential `gc-dsp-jit` tests and 120f/300f Slot 0 runs match `DspLle` bit-for-bit (`fb_hash = 0xC96E725493E245FF`, `128,128` / `320,320` 32 kHz audio samples); `DSP0` shape hash unchanged |
| 17 | `fc7fdd2` | `gc-jit` | Stopped forcing interpreter on masked `ASYNC_EXCS` while `MSR.EE == 0`, hoisted `JitContext` sync across consecutive native exits, lowered `sc`, `MtmsrExit`, and `DMAU`/`MMCR*`/`PMC*`/`SIA` natively, added VEX-128 3-operand FP/PS + inline `force_25bit` + out-of-line Ole Moller 2Sum FMA tie-breaker stubs, and added single-instruction Path A fastmem stores + out-of-line quantized `psq_*` stubs | 24/24 differential `run_checked` tests (including 6 exact 29-bit halfway-tie FMA cases) and 6/6 bare-metal `.dol` tests (`--check-jit`) match `gc-cpu` bit-for-bit; Slot 0 300f `fb_hash = 0x3A2800CA17917A52` unchanged |
| 18 | `f53d64d` to `864518f` | `gc-jit`, `gc-dsp-jit`, `gc-gx-vk`, `apps/gcemu`, `apps/gcemu-dev` | Ported native `AArch64` Gekko JIT (`JitArm64`, 128-bit NEON, 4 KiB/16 KiB host-page SMC) and native `AArch64` Macronix DSP JIT (`DSP/Jit/arm64`), ported Dolphin SSA specialized fragment/vertex SPIR-V (`PixelShaderUid` + `VertexShaderUid` + `OpExecutionMode EarlyFragmentTests` + Vulkan `StateTracker` dirty tracking), wired macOS `IOSurface` and Android `AHardwareBuffer` zero-copy GPU sharing, fixed Mali-G715 Valhall IDVS/`ZMODE=0`/`.sat` TEV edge cases, and added Android ADPF (`APerformanceHint`) + prime/big-core affinity | 26/26 `gc-jit` + 14/14 `gc-dsp-jit` tests pass bit-exact on both `x86_64` and real `AArch64` hardware (Apple M2 and Pixel 8 Pro); `spirv-val` validates all specialized and ubershader SPIR-V modules; 6/6 bare-metal `.dol` `hwtests` pass across all backends |

## Measured headless results

### Round 1: `gc-jit` (`2cb78e8`)

| Run (`Double-Dash.rvz`, 1x, `--disc-speed fast`) | Before (`e851217`) | After (`2cb78e8`) | Speedup / Notes |
|---|---:|---:|---|
| 60 frames: JIT + Vulkan + DSP LLE | `2.48 fps` (24.16 s, `159.9M` fallbacks) | `47.67 fps` (1.26 s, `365.6K` fallbacks, `smc = 0`) | **19.2x faster**, **437x fewer fallbacks**; exact `fb_hash = 0x713B314CBB50D4F5` |
| 60 frames: JIT + Vulkan + DSP HLE | not measured | `104.64 fps` (0.57 s) | **1.53x** faster than Interpreter + Vulkan + HLE (`68.23 fps`) |
| 60 frames: JIT + Software + DSP LLE | not measured | `13.00 fps` | Exact `fb_hash = 0xF6F196E9C0B1CE09` matching Interpreter (`59,280` audio samples) |
| 600 frames: JIT + Vulkan + DSP LLE | not measured | `21.17 fps` (28.34 s) | Exact `fb_hash = 0x6DAE80B02029054D` matching Interpreter (`21.83 fps`) and HLE (`45.40 fps`) |

### Round 2: `gc-dsp` LLE (`837adda`)

| Run (`Double-Dash.rvz`, JIT + Vulkan + DSP LLE 1x) | Before (`2cb78e8`) | After (`837adda`) | Speedup / Parity |
|---|---:|---:|---|
| 60 frames | `52.06 fps` (1.15 s) | `112.62 fps` (0.53 s) | **2.16x** (matches HLE `119.93 fps` baseline); exact `fb_hash = 0x6A9E2D42CA263D41`, `39,024` audio samples |
| 180 frames | `48.14 fps` (3.74 s) | `110.58 fps` (1.63 s) | **2.30x** (`gc_dsp::lle` CPU share `43.5% -> 8.63%`); exact `fb_hash = 0x61211818BD714E3D`, `167,152` audio samples |
| 600 frames | `25.02 fps` (23.98 s) | `49.76` to `50.57 fps` (11.87 to 12.06 s) | **2.0x** (`gc_dsp::lle::ops::run_cycles` down to `4.18%` CPU, matching HLE `48.01 fps`); exact `fb_hash`, `615,600` audio samples |

### Round 3: `gc-gx-vk` (`e1a91d5`) and full 3D / THP progression (`1c093c7`)

| Run (`Double-Dash.rvz`, JIT + DSP LLE, `--disc-speed fast`) | Measured throughput | Notes |
|---|---:|---|
| 2,100 frames: Vulkan 1x (`e1a91d5`, 3D Lakitu scene) | `84.20 fps` (24.94 s) | 298 to 380 3D draws/frame on RTX 3060 |
| 1,200 frames: Vulkan 2x + FXAA (`e1a91d5`, 3D Lakitu scene) | `73.51 fps` (16.32 s) | `1216x896` upscaled + FXAA (vs 1x Software `11.93 fps` over 1,043 frames) |
| 1,800 frames: Vulkan 1x (`1c093c7`, THP opening cutscene) | `40.79 fps` | Full-screen `608x448` software-decoded THP video + `1,916,064` 32 kHz stereo samples |
| 2,600 frames: Vulkan 1x (`1c093c7`, THP opening cutscene) | `29.21 fps` | Sustained THP/JPEG decode frames + `2,770,256` 32 kHz stereo samples |

### Rounds 4 to 6: Active 3D racing gameplay (`b9ec096`, `c6ef166`, `82d82c9`)

Measured on an active 3D race savestate (Luigi Circuit, `Double-Dash.rvz`, `13,751` draws/frame,
`66,329` vertices/frame, `5,005` WGP bursts/frame, `smc = 0`, `--profile`):

| Metric (`Double-Dash.rvz`, Luigi Circuit 3D race) | Baseline (`470c817`) | After Round 4 (`b9ec096`) | After Round 5 (`c6ef166`) | After Round 6 (`82d82c9`) | Speedup / Parity |
|---|---:|---:|---:|---:|---|
| JIT interpreter fallbacks (`interp/f`) | `57,015.3/f` | `5,908.3/f` (30f) | `5,908.3/f` | `5,908.3/f` | **9.65x fewer fallbacks** |
| Rust <-> JIT entries (`entries/f`) | `63,546.7/f` | `16,228.5/f` (10f) | `16,228.5/f` | `16,228.5/f` | **3.92x fewer transitions** |
| `cpu_jit` time (vs `70.30 ms/f` Interpreter) | not isolated | `8.90 ms/f` (30f avg) / `7.49 ms/f` (warm) | `8.90 ms/f` | `7.49 ms/f` (warm) | **9.4x faster** than Interpreter (`133.5 fps` CPU headroom) |
| `gx_fifo` time (Vulkan 2x + FXAA + DSP LLE, 120f) | `791.26 ms/f` | `791.26 ms/f` | `10.442 ms/f` | **`5.977 ms/f`** | **75.8x** in Round 5, **132.4x** total (`-42.8%` in Round 6) |
| End-to-end frame rate (Vulkan 2x + FXAA + DSP LLE, 120f) | `1.24 fps` (`806.5 ms/f`) | `1.24 fps` | `40.61 fps` (`23.83 ms/f`) | **`~52 fps`** (`-4.465 ms/f` `gx_fifo` drop) | **>40x** end-to-end speedup; exact Vulkan 2x `fb_hash = 0x6E343D045EFC31F7` and Software 1x `fb_hash = 0xD0ADF9217B3C0434` |

### Rounds 7 to 10: GPU-XF, DSP LLE loop cache, and Hardware Fastmem + RegCache (`433662a` to `4724db2`)

Measured with `target/release/gcemu-dev --cpu jit --gpu vulkan --dsp lle --disc-speed fast --profile`:

| Workload | Before | After (`433662a` to `4724db2`) | Speedup / Parity |
|---|---:|---:|---|
| Luigi Circuit 3D race (`120f`, Vulkan 2x + FXAA + DSP LLE): `gx_fifo` | `5.684 ms/f` (`82d82c9`) / `791.26 ms/f` (`470c817`) | **`3.17 to 3.30 ms/f`** (`433662a`) | **1.75x** over Round 6 (**~245x** over baseline) |
| Luigi Circuit 3D race (`120f`, DSP LLE): `dsp` (deterministic `--cpu interp`) | `4.580 to 4.618 ms/f` | **`3.115 ms/f`** (`f15ada6`) | **1.48x**; bit-exact 120f audio hash `0xC6F8210E4A9BC372` (`128,128` samples) |
| Luigi Circuit 3D race (`120f`, Vulkan 2x + FXAA + DSP LLE): `cpu_jit` | `8.406 ms/f` (`37,009 entries/f`) | **`5.219 ms/f`** (`11,233.3 entries/f`, `4724db2`) | **1.61x** faster CPU, **3.3x** fewer JIT entries |
| Luigi Circuit 3D race (`120f`, Vulkan 2x + FXAA + DSP LLE): end-to-end | `1.24 fps` (`806.5 ms/f`, `470c817`) | **`67.37 fps`** (`14.664 ms/f`, `4724db2`) | **54.3x** end-to-end speedup; exact `fb_hash = 0xE82B28DB7C4FAAC8` matching interpreter |
| Super Smash Bros. Melee (`240f`, Vulkan 1x + DSP LLE): `gx_fifo` / total | `2.10 ms/f` / `11.59 ms/f` | **`0.954 ms/f`** / **`5.118 ms/f`** (`186.91 fps`, `433662a`) | **2.2x** faster `gx_fifo`, **2.26x** faster total |
| F-Zero GX (`60f`, Vulkan 1x + DSP LLE): `cpu_jit` / total | `103.900 ms/f` (`9.47 fps`, `422,487 interp/f`) | **`18.427 ms/f`** (**`52.41 fps`**, `105,820 interp/f`, `4724db2`) | **5.64x** faster `cpu_jit`, **4.0x** fewer fallbacks; exact `fb_hash = 0xE9B6DAE8E49548F5` |
| Super Monkey Ball 2 (`150f`, Vulkan 1x + DSP LLE) | hung at frame 119 | **`121.83 fps`** (`cpu_jit = 6.556 ms/f`, `4724db2`) | Runs cleanly past frame 119 to frame 150+ (`258,236` non-black pixels, `114,352` audio samples) |

### Rounds 11 to 14: Hybrid Async Ubershaders, bulk WGP, direct MMIO, and Macronix DSP JIT (`d65795e` to `392f9dc`)

Measured with `target/release/gcemu-dev --cpu jit --gpu vulkan --dsp lle --disc-speed fast --profile`:

| Workload | Before Round 2 (`7640f56`) | After Round 2 (`392f9dc`) | Speedup / Parity |
|---|---:|---:|---|
| Luigi Circuit 3D race (`300f`, Vulkan 2x + FXAA + DSP LLE, cold `VkPipelineCache`) | `14.28 ms` p50, `23.77 ms` p99, `49` frames `> 16.67 ms` (`42` shader spikes) | **`109.17 fps`** (`8.387 ms/f`, `p50 = 8.194 ms`, `p95 = 9.287 ms`, **`p99 = 9.636 ms`**, `over_16.67ms = 2` warmup only) | **0 cold shader spikes**; `cpu_jit = 3.542`, `gx_fifo = 1.801`, `dsp = 2.426`, `scanout = 0.471 ms/f` |
| Luigi Circuit 3D race (`300f`, Vulkan 2x + FXAA + DSP LLE, warm `VkPipelineCache`) | `12.80 ms` p50, `17.81 ms` p99, `7` frames `> 16.67 ms` | **`107.26 fps`** (`8.544 ms/f`, `p50 = 8.334 ms`, `p99 = 11.248 ms`, **`over_16.67ms = 1`** frame #1 only) | **0 gameplay spikes across frames 2..300**; exact `fb_hash = 0x3A2800CA17917A52`, `320,320` audio samples |
| Luigi Circuit 3D race (`120f`, JIT + `DspJit` vs Interpreter + `DspLle`, 2x + FXAA) | `76.91 fps` (`12.218 ms/f`) | **`98.38 fps`** (`9.382 ms/f` vs `12.63 fps` interp) | **100% bit-exact parity** (`final_pc = 0x800EB638`, `fb_hash = 0xF649E000E94E1343`, `128,128` samples) |
| Macronix DSP microbench (`120f x 500k` insts, pure Zelda FIR / mixed branchy + FIR) | `1.448 ms/f` (`345.3 MOPS`) / `2.484 ms/f` (`201.3 MOPS`) | **`0.488 ms/f`** (**`1,025.2 MOPS`**) / **`0.592 ms/f`** (`844.1 MOPS`) | **2.97x** FIR speedup, **4.19x** mixed branchy + FIR speedup; 100% bit-exact |
| Super Smash Bros. Melee (`240f`, Vulkan 1x + DSP LLE): `gx_fifo` / total | `0.954 ms/f` / `5.118 ms/f` | **`0.620 ms/f`** / **`3.376 ms/f`** (`278.69 fps`, `e629cbc`) | **1.54x** faster GX, `p50 = 3.102 ms`, `p95 = 3.455 ms` |
| Metroid Prime 2 (`180f`, Vulkan 1x + DSP LLE): `cpu_jit` / `interp/f` | `24.52 ms/f` (`76,902/f`) | **`4.451 ms/f`** (`224.6/f`, **`148.20 fps`**, `2aed21a`) | **5.51x** faster CPU, **-99.7%** fallbacks |
| F-Zero GX (`120f`, Vulkan 1x + DSP LLE): `cpu_jit` / total | `12.28 ms/f` (`59,401/f`) | **`4.383 ms/f`** (**`177.70 fps`**, `2aed21a`) | **2.80x** faster CPU |
| Soulcalibur II (`180f`, Vulkan 1x + DSP LLE): `cpu_jit` / `interp/f` | `13.67 ms/f` (`180,965/f`) | **`6.063 ms/f`** (`232.6/f`, **`105.04 fps`**, `2aed21a`) | **2.25x** faster CPU, **-99.9%** fallbacks |
| Metal Gear Solid: The Twin Snakes Disc 2 (`180f`, Vulkan 1x + DSP LLE): `cpu_jit` | `12.48 ms/f` (`177,414/f`) | **`7.417 ms/f`** (**`113.11 fps`**, `p50 = 4.361 ms`, `2aed21a`) | **1.68x** faster CPU, **-77%** fallbacks |

### Rounds 15 to 17: Live CPU reductions across GX streaming, DSP JIT, and Gekko JIT (`0168aa7` to `fc7fdd2`)

Measured with `target/release/gcemu-dev --cpu jit --gpu vulkan --disc-speed fast --profile` on
Luigi Circuit 3D race (`300f`, Vulkan 2x + FXAA):

| Metric / Workload | Before Round 3 (`392f9dc`) | After Round 3 (`fc7fdd2`) | Speedup / Parity |
|---|---:|---:|---|
| `gx_fifo` / `scanout` (`0168aa7`, 300f, 2x + FXAA + DSP LLE) | `1.801 ms/f` / `0.482 ms/f` (`10.13%` `memcpy`, `1.61%` SipHash) | **`1.401 to 1.418 ms/f`** / **`0.425 to 0.455 ms/f`** (`0.52%` `memcpy`, `0.00%` SipHash) | **20x** less Vulkan `memcpy`, SipHash eliminated; exact `fb_hash = 0x3A2800CA17917A52` |
| `dsp` (`eb61296`, 120f, 2x + DSP LLE) | `2.202 to 2.389 ms/f` | **`0.954 to 0.980 ms/f`** (`352x` fewer fallbacks, `33x` fewer native entries) | **2.4x to 2.5x** faster live DSP LLE; exact `fb_hash = 0xC96E725493E245FF` |
| Macronix DSP microbench (`120f x 500k` insts, FIR / mixed branchy+FIR) | `0.488 ms/f` (`1,025.2 MOPS`) / `0.592 ms/f` (`844.1 MOPS`) | **`0.460 ms/f`** (**`1,087.6 MOPS`**) / **`0.513 ms/f`** (**`973.9 MOPS`**) | **3.14x** FIR and **4.58x** mixed speedup over fused `DspLle` |
| `cpu_jit` (`fc7fdd2`, 300f, 2x + FXAA + DSP LLE) | `3.542 ms/f` (`3,096 interp/f`, `3,672 entries/f`) | **`2.59 to 2.71 ms/f`** (`135.4 interp/f`, `2,430.8 entries/f`) | **23x** fewer fallbacks; **`150.15 to 156.57 fps`** (`total = 5.65 to 5.93 ms/f`, `p50 = 5.32 ms`) |
| `cpu_jit` & total (`fc7fdd2`, 300f, 2x + FXAA + DSP HLE) | not isolated | **`2.04 to 2.17 ms/f`** (`62.8 interp/f`, `1,554.9 entries/f`) | **`183.81 to 185.19 fps`** (`total = 4.55 to 4.67 ms/f`) |

### Multi-platform real-hardware results (Linux `x86_64`, macOS Apple M2, Android Pixel 8 Pro)

Measured on the active 3D Luigi Circuit racing workload (`Double-Dash.rvz`, default `DspMode::Lle`
with native `gc-dsp-jit`, `--disc-speed fast`) and live standalone `apps/gcemu`:

| Platform / Hardware | Configuration | Measured speed / CPU | Notes |
|---|---|---|---|
| **Linux `x86_64`** (RTX 3060, live standalone `gcemu`) | 60 Hz real-time, Vulkan 1x, DSP LLE (`DspJit`), zero-copy GPU sharing | **`31.8%` total process CPU** | Down from `54.82%` before Round 3; `0` late frames, `0` audio underruns |
| **macOS `arm64`** (Apple M2, MoltenVK + `IOSurface` zero-copy) | Headless `gcemu-dev`, `AArch64` Gekko JIT + `AArch64` DSP JIT, 1x / 2x / 4x | **1x: `249.6 fps`**, **2x: `210.3 fps`**, **4x: `93.4 fps`** | Specialized Dolphin SSA SPIR-V + `EarlyFragmentTests` + 16 KiB host-page Fastmem SMC |
| **Android `arm64-v8a`** (Pixel 8 Pro, Tensor G3 + Mali-G715) | Unpinned `gcemu-dev` / APK, 1x Vulkan, DSP LLE (`AArch64` `DspJit`), `adpf=true`, `ahb_zero_copy=true` | **`80.04 fps`** (`p50 = 10.30 ms/f`) | Up from `8.62 fps` before ADPF + prime/big-core affinity (`9.3x` unpinned real-device gain); `AArch64` DSP JIT microbench hits **`1,259 MOPS` (`7.11x`)** |

The Android row was measured with threads bound to the big cores and with raised priorities, which
gcemu no longer does: `apps/gcemu` gives the system performance hints instead, and `gcemu-dev`, which
has no app around it, gives none. That was not measured again.

## Equivalence verification

- **`gc-jit`:** 26/26 unit tests (verified on both Linux `x86_64` and real `AArch64` on Apple M2
  and Pixel 8 Pro) including `run_checked` differential state comparison (GPRs, FPRs, CR, XER,
  FPSCR, LR, CTR, PC, cycles, and 24 MiB MEM1) against `gc-cpu`, covering live `FastmemArena`
  zero-check Path A loads/stores, MMIO `SIGSEGV` backpatching, 4 KiB and 16 KiB host-page SMC,
  >8 GPR / >12 FPR `RegCache` spill pressure, 4 KiB bulk WGP + `sync`, `BLR` RSB, extended `Rc=1`
  branch fusion, `mftb`/`rfi`/`sc`/`MtmsrExit`/`HID0`, direct MMIO + Locked-L1 trampolines,
  VEX-128 / NEON FP/PS + 2Sum FMA ties, `FPSCR.C` preservation, branchless `NI=1` FTZ, and
  quantized `psq_*`.
- **`gc-dsp` and `gc-dsp-jit`:** 21/21 `gc-dsp` + 14/14 `gc-dsp-jit` differential unit tests
  (verified on both `x86_64` and `AArch64`) matching `DspLle::step` bit-for-bit across ALU,
  saturation, `BLOOP`/`BLOOPI` DRAM/COEF `AR3` FIR kernels, circular `WR`, inline IFX callbacks,
  block chaining, `$SR`/`$ST0..1`/`SI`, and `free_dsp_rom` boot, with pinned `DSP0` v1 shape hash
  (`0xea63_86ff_2085_cdc1`) intact.
- **`gc-gx`:** 21/21 unit tests including `CompiledVat` and `XfCompiledCache` savestate reload
  equivalence, 64B `RawGpuVertex` + `Index8` + `XfPool` NBT/`tex2` spill,
  `GxEventSink::needs_cpu_efb_clear()`, and pinned `SoftwareGx` shape hash
  (`0x087F_185A_F64F_6B7B`).
- **`gc-gx-vk`:** 16/16 unit and headless GPU tests including Khronos `spirv-val --target-env
  vulkan1.1` validation on all specialized SSA and ubershader SPIR-V 1.3 modules, Hybrid Async
  Ubershader compile and seamless swap, `OpExecutionMode EarlyFragmentTests` rules, compact
  `VertexShaderUid` varyings, UBO deduplication, GPU-XF lighting/Dual-Tex/coalescing parity,
  on-demand EFB color/Z24 peek, `PE_BBOX`, GPU EFB-to-Texture alpha/MEM1 parity, TEV compare,
  perspective fog vs `SoftwareGx`, `PresentShared` post-clear snapshot, and 1x pixel + MEM1
  YUV422 XFB parity against `SoftwareGx`.
- **Clean-room bare-metal `.dol` hardware accuracy tests (`gcemu-dev hwtest tools/hwtests/build`):**
  **6/6 PASS (26/26 subtests)** covering `cpu_fpu_fprf`, `cpu_paired_singles`, `cpu_int_mmu`,
  `gx_tev_efb`, `gx_lighting_fog_ind`, and `bus_vi_exi_dsp` across Software 1x, Vulkan 1x, Vulkan
  2x, `JIT + DspJit`, and JIT `--check-jit` lockstep.
- **Savestate round-trip:** `gcemu-dev verify` and `GCEM` v1 shape hash (`0x26B2_2B35_7C58_1396`)
  verified across all optimization commits.

## What these numbers do not show

- Headless `gcemu-dev` throughput excludes desktop window presentation, compositor latency, VSync,
  and live host audio pacing overhead (except where explicitly marked as live standalone `gcemu`).
- Mobile GPU performance outside Mali-G715 (such as Qualcomm Adreno or PowerVR) and Windows
  `aarch64` have not been benchmarked on physical hardware yet.
- Frame #1 cold JIT compilation on a fresh savestate load is a one-time cold-cache warmup spike
  before steady-state `p50`/`p99` frame times settle across subsequent frames.
