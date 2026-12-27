# Performance

This page records verified, hardware-accurate optimization passes across `gc-jit`, `gc-dsp`
(Macronix DSP LLE), and `gc-gx-vk` (Vulkan 1.1+ Flipper GX), along with how equivalence was
checked and what the measurements do and do not show.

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
target/release/gcemu-dev verify /path/to/game.rvz --frames 60 --cpu interpreter --gpu software --dsp lle
```

## Optimization passes

| Round | Commit | Crate(s) | Changes | Why output stays identical |
|---|---|---|---|---|
| 1 | `2cb78e8` | `gc-jit` | Multi-BAT 128 KiB MEM1 fastmem coverage (`DBAT0..3`/`4..7`), general 1..=8 instruction idempotent poll-loop O(1) fast-forward, 2-level inline L1/L2 SMC check (`smc` traps `18,229 -> 0`), runtime-detected VEX-128 FMA3 Paired Singles + scalar FMAs with 2Sum halfway-tie fallback, `FPSCR.NI = 1` fast path, inline FP/PSQ/`lmw`/`stmw`/`mfmsr`/`mtmsr`/cache ops, and O(1) dispatch table entry | Poll fast-forward statically proves side-effect-free, register-idempotent MEM1 loops and aligns cycles to exact loop multiples; FMA3 falls back to exact software 2Sum on halfway ties; L2 SMC checks exact compiled word bits before resuming |
| 2 | `837adda` | `gc-dsp` | Pre-decoded 8-byte `DecodedInst` IRAM/IROM caches (invalidated on IRAM DMA, reset, or savestate load), `has_enabled_exception()` fast check, and bounded-DFS multi-block pure wait-loop fast-forward (`1..=16` instructions) with runtime purity + full `RegSnap` fixed-point verification and idle slice wakeup suppression | Pre-decoded cache is a pure structural projection of IRAM/IROM excluded from `Stateful`/`PartialEq`; wait-loop fast-forward verifies fixed-point register state at runtime and wakes immediately on any mailbox, control, or interrupt event |
| 3 | `e1a91d5` | `gc-gx-vk` | Per-slot resettable descriptor pools with cached per-draw texture descriptor sets, 3x3 wrap-mode sampler grid, 4,096-draw / 131,072-vertex batching, content-hashed MEM1 texture retention across `GXInvalidateTexAll` (`tex_up` stalls `9 -> 0` per frame), removal of premature per-32B-WGP batch flushes, and ZTex `DepthReplacing` isolated to ZTex-active pipelines | Content hashing detects actual MEM1 pixel changes so identical textures skip redundant uploads; isolating `DepthReplacing` preserves Early-Z only where `ztex_op == 0` or `early_z == true` |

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

## Equivalence verification

- **`gc-jit`:** 14/14 unit tests including `run_checked` differential state comparison (GPRs,
  FPRs, CR, XER, FPSCR, LR, CTR, PC, cycles, and 24 MiB MEM1) against `gc-cpu`, plus multi-word
  `stfd` data+code L2 SMC invalidation regression coverage and `aarch64` clippy verification.
- **`gc-dsp`:** 19/19 unit tests including `timed_lazy_catch_up_matches_single_cycle_stepping`,
  `lle_multiblock_pure_wait_loop_fast_forward_is_bit_exact_and_wakes_on_irq`, and pinned `DSP0`
  v1 shape hash (`0xea63_86ff_2085_cdc1`).
- **`gc-gx-vk`:** 6/6 unit and headless GPU tests including Khronos `spirv-val --target-env
  vulkan1.1` validation on all generated SPIR-V 1.3 modules and 1x pixel + MEM1 YUV422 XFB parity
  against `SoftwareGx`.
- **Savestate round-trip:** `gcemu-dev verify` and `GCEM` v1 shape hash (`0x26B2_2B35_7C58_1396`)
  verified across all optimization commits.

## What these numbers do not show

- Headless `gcemu-dev` throughput excludes desktop window presentation, compositor latency, VSync,
  and live host audio pacing overhead in standalone `apps/gcemu` or `apps/gcemu-core`.
- Native `AArch64` (+ NEON) JIT performance on Apple Silicon and Android ARM64 hardware has not
  been benchmarked yet (only cross-compiled/linted from Linux `x86_64`).
- Heavy CPU-side THP/JPEG video decoding frames (`29` to `41 fps` at frames 1,800 to 2,600) remain
  the next optimization target for `gc-jit` (register allocation and additional inline opcodes).
