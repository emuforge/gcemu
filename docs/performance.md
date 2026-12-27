# Performance

This page records verified, hardware-accurate optimization passes across `gc-jit`, `gc-dsp`
(Macronix DSP LLE), `gc-gx` (CPU Flipper GX frontend), and `gc-gx-vk` (Vulkan 1.1+ Flipper GX),
along with how equivalence was checked and what the measurements do and do not show.

## Measurement setup

- **Date:** 2026-12-27
- **Host:** Linux `x86_64` with NVIDIA GeForce RTX 3060 (Vulkan 1.1+).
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

## Equivalence verification

- **`gc-jit`:** 18/18 unit tests including `run_checked` differential state comparison (GPRs,
  FPRs, CR, XER, FPSCR, LR, CTR, PC, cycles, and 24 MiB MEM1) against `gc-cpu`, covering quantized
  `psq_*` (all types/scales/indexed), 68-byte inline WGP multi-burst staging, `ps_sum*`/`ps_div`/
  `ps_cmp*`/`ps_res`/`ps_rsqrte`/`fres`/`frsqrte`/rounding `frsp`/`fctiwz`, multi-word `stfd` L2
  SMC invalidation, and `aarch64` clippy verification.
- **`gc-dsp`:** 19/19 unit tests including `timed_lazy_catch_up_matches_single_cycle_stepping`,
  `lle_multiblock_pure_wait_loop_fast_forward_is_bit_exact_and_wakes_on_irq`, and pinned `DSP0`
  v1 shape hash (`0xea63_86ff_2085_cdc1`).
- **`gc-gx`:** 19/19 unit tests including `CompiledVat` and `XfCompiledCache` savestate reload
  equivalence, `GxEventSink::needs_cpu_efb_clear()`, and pinned `SoftwareGx` shape hash
  (`0x087F_185A_F64F_6B7B`).
- **`gc-gx-vk`:** 9/9 unit and headless GPU tests including Khronos `spirv-val --target-env
  vulkan1.1` validation on all 7 generated SPIR-V 1.3 modules, GPU EFB-to-Texture alpha
  preservation, TEV compare, perspective fog vs `SoftwareGx`, `PresentShared` post-clear snapshot,
  and 1x pixel + MEM1 YUV422 XFB parity against `SoftwareGx`.
- **Savestate round-trip:** `gcemu-dev verify` and `GCEM` v1 shape hash (`0x26B2_2B35_7C58_1396`)
  verified across all optimization commits.

## What these numbers do not show

- Headless `gcemu-dev` throughput excludes desktop window presentation, compositor latency, VSync,
  and live host audio pacing overhead in standalone `apps/gcemu` or `apps/gcemu-core`.
- Native `AArch64` (+ NEON) JIT performance on Apple Silicon and Android ARM64 hardware has not
  been benchmarked yet (only cross-compiled/linted from Linux `x86_64`).
- Further `gc-jit` lowering of the remaining `~5,908/f` interpreter fallbacks (and THP/JPEG video
  decoding frames at `29` to `41 fps`) remains the next optimization target to push active 3D
  2x+FXAA + DSP LLE racing gameplay above a locked `60 fps` with headroom.
