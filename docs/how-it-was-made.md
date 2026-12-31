# How it was made

This page records how gcemu was designed, built, and verified by an owner working alongside a
coordinated swarm of coding agents on the [emuforge](https://github.com/emuforge) harness. It is
for anyone who wants to audit how the emulator came together or follow the same process for
another console. Full upstream credits and license boundaries live in
[ATTRIBUTION.md](../ATTRIBUTION.md).

## Owner decisions and agent work

| Area | Owner decided | Agents did |
|---|---|---|
| Scope and license | GameCube-only emulator (`GPL-3.0-or-later`), zero Wii or Triforce subsystems, zero per-game INI hacks, zero accuracy-breaking speed hacks, selective clean-scoped port of Dolphin (`53f2f92cea`, `GPL-2.0-or-later`) | Audited Dolphin's `LICENSES/`, SPDX headers, and `Sys/GC/` to exclude non-GPL and proprietary files; maintained `deny.toml` and `ATTRIBUTION.md` |
| Built-in ROMs and fonts | Zero proprietary Nintendo IPL or DSP ROM dumps; Apache-2.0 Droid Sans replacement fonts, GameCube DSP HLE default, and Dolphin's legal `free_dsp_rom` v0.4 for selectable DSP LLE | Implemented `gc-ipl` HLE BS1/BS2 boot, `OSLowMem`, Apploader, EXI RTC/SRAM, LFSR font descrambler, GC-only DSP HLE, and embedded `free_dsp_rom` v0.4 in `gc-dsp` |
| Architecture and options | Frozen `gc-types` contract layer, `#![forbid(unsafe_code)]` everywhere except JIT/Vulkan/FFI crates, single flat menu ordered most-used to least-used, dual `forge-c` + `libretro` exports, isolated bring-up forge branch later merged upstream into `emuforge/forge` | Implemented all 15 crates in parallel lanes (`gc-cpu`, `gc-jit`, `gc-bus`, `gc-dvd`, `gc-dsp`, `gc-dsp-jit`, `gc-gx`, `gc-gx-vk`, `gc-ipl`, `gc-core`, and the four apps) |
| Visual identity | Chose brand-free hardware-inspired logo proposals and reviewed studio-lit Indigo GameCube controller art against real hardware | Designed 4 original logo candidates on the `emu` grid and authored the `resvg`-compatible `gcemu-controller.svg` and `gcemu-layout.toml` |
| Hardware testing and sign-off | Playtested live builds across Linux `x86_64`, Apple Silicon macOS (M2), Android (Pixel 8 Pro), and Windows 11, flagging frame-pacing hiccups, CPU usage, and mobile stalls | Profiled live workloads with `perf`, GDB opcode sampling, `spirv-val`, bare-metal `.dol` hardware tests, and cross-platform builds; implemented targeted fixes |

## Build order and architecture milestones

1. **Survey and frozen contracts (`gc-types`):** Before writing emulator code, a read-only survey
   inventoried Dolphin `53f2f92cea`'s GameCube-only modules and licenses, confirmed RVZ/WIA header
   layout, and froze `gc-types` (486 MHz `Cycle` master clock, exact rational `Domain` ratios,
   `Timed`/`Deadline` lazy catch-up scheduler, `Bus`/`DmaMemory`/`GxBackend` traits, and
   `forge-state` serialization conventions).
2. **Parallel hardware subsystems:** Independent lanes built `gc-cpu` (PowerPC 750CXe + Paired
   Singles + MMU + Locked L1 + WGP), `gc-bus` (MEM1/ARAM, PI/MI/VI/SI/EXI/AI, 4-port controllers,
   16 MiB raw Memory Cards), `gc-dvd` (RVZ/WIA/ISO/GCM/CISO/GCZ + CC0-1.0 lossless RVZ padding +
   `ReadAt` disc streaming), `gc-dsp` (Macronix DSP LLE + optional GC HLE + ARAM/AI/DTK DMA),
   `gc-ipl` (HLE BS1/BS2 + Apploader + Droid Sans Yay0 fonts), `gc-gx` (CP/XF/BP/TEV/PE + exact
   1x software renderer), and `gc-core` (`GCEM` v1 versioned savestates).
3. **Pure-Rust Vulkan 1.1+ renderer (`gc-gx-vk`):** Built on `ash` with a zero-C-dependency
   SPIR-V 1.3 builder validated by Khronos `spirv-val`. Evolved from CPU-XF ubershaders to
   GPU-side Flipper XF (`XfPool` SSBO), Hybrid Async Ubershaders with background pipeline
   compilation, Dolphin-style specialized SSA fragment and vertex shaders (`PixelShaderUid` +
   `VertexShaderUid` + `OpExecutionMode EarlyFragmentTests`), persistent `vk-pipeline-cache.bin`,
   and zero-copy GPU presentation on Linux (`Screen::share` / DMA-BUF), macOS (`IOSurface` via
   `VK_EXT_metal_objects`), and Android (`AHardwareBuffer` + `SYNC_FD`).
4. **Native dynamic recompilers (`gc-jit` and `gc-dsp-jit`):** Built on `forge-jit-memory`
   (`CodeMemory` W^X / `MAP_JIT` and 4 GiB `FastmemArena`):
   - `gc-jit` ported Dolphin `Jit64` and `JitArm64` concepts for both `x86_64` (SSE2/FMA3/MOVBE)
     and `AArch64` (128-bit NEON, 4 KiB and 16 KiB Apple Silicon host-page SMC protection),
     adding Hardware Fastmem with async-signal-safe `SIGSEGV` backpatching, basic-block GPR/FPR
     register caching, 4 KiB bulk inline WGP staging, `BLR` hardware RSB, inline `mftb`/`rfi`/
     `sc`/`mtmsr`/`HID0`, and direct C-ABI MMIO/Locked-L1 trampolines.
   - `gc-dsp-jit` ported Dolphin `Core/DSP/Jit/x64/` and `Core/DSP/Jit/arm64/` into a dedicated
     crate (keeping `gc-dsp` and `gc-core` `#![forbid(unsafe_code)]`), compiling 118/125 `MainOp`s
     and all 25 `ExtOp`s natively on both `x86_64` and `AArch64` with inline IFX callbacks and
     self-looping `BLOOP`/`BLOOPI` burst kernels.
5. **Packaging and multi-platform bring-up:** Added `apps/gcemu` (`Pace::Own` live core with
   `SoundFeed` audio-clock pacing), `apps/gcemu-core` (dual `forge-c` v0.7 and `libretro`
   exports), `apps/gcemu-dev` (including `hwtest` and `--check-jit`), `apps/gcemu-lab`, GitHub CI
   and release workflows, macOS ARM64 `.app` packaging with MoltenVK, iOS ARM64 `.ipa` packaging
   with MoltenVK, Windows `x86_64` MSVC `+crt-static` builds, and Android `arm64-v8a` APK
   packaging.

## Verification and real-hardware findings

- **Clean-room bare-metal `.dol` hardware tests (`tools/hwtests/`):** Six standalone GameCube
  `.dol` tests compiled with `clang --target=powerpc-none-eabi -mcpu=750` and `ld.lld`
  (`cpu_fpu_fprf`, `cpu_paired_singles`, `cpu_int_mmu`, `gx_tev_efb`, `gx_lighting_fog_ind`, and
  `bus_vi_exi_dsp`; 26 subtests total) run automatically under `gcemu-dev hwtest` across Software
  1x, Vulkan 1x/2x, `JIT + DspJit`, and `--check-jit` lockstep against `gc-cpu`.
- **Differential and savestate invariants:** Every `Timed` subsystem is tested with
  `lazy_matches_stepped`, both JITs carry bit-exact differential test suites against their
  interpreters, and all `forge-state` sections pin deterministic v1 shape hashes (`PWR0`, `CPU0`,
  `BUS0`, `DI00`, `EIPL`, `SRAM`, `APLD`, `DSP0`, `GXXB`, `GCEM`).
- **Bugs caught by real hardware and playtesting:**
  - *Progressive scan prompt on launch:* Comparing `gc-ipl` against Dolphin showed that retail
    games expect `VI_DTV_STATUS` component-cable bit 0 set while SRAM bit 7 and `OSLowMem[0xEC]`
    remain `0` at boot so holding `B` still triggers 480p without nagging on every start.
  - *Apple M2 MoltenVK zero-copy:* Wiring `VK_EXT_metal_objects` (`IOSurface`) between MoltenVK
    and `forge-app`'s Metal backend removed CPU readback stalls and enabled 4x rendering above
    90 fps on Apple Silicon.
  - *Pixel 8 Pro Mali-G715 (Valhall) GPU quirks:* Live device runs exposed three mobile Vulkan
    edge cases fixed cleanly in `gc-gx-vk`: Valhall IDVS vertex-prefetch bounds (fixed with SSBO
    `GLSL_UMIN` clamping + 16-vertex tail padding), `ZMODE=0` depth-disable hang (fixed with
    `depth_test_enable = true`, `CompareOp::ALWAYS`, `depth_write = false`), and TEV signed
    11-bit clamping behavior (fixed with exact integer clamp instructions).
  - *Pixel 8 Pro Tensor G3 scheduler throttling:* Live profiling showed Android's EAS governor
    demoting unhinted emulator threads to 402 MHz cores between frames (`8.62 fps` unpinned vs
    `98.75 fps` pinned to Cortex-X3). Adding dynamic `libandroid.so` ADPF (`APerformanceHint`
    API 33+), topology-aware prime/big-core `sched_setaffinity`, `setpriority`, and
    `AHardwareBuffer` zero-copy raised unpinned real-device speed to `80+ fps` with `p50 = 10.3 ms`.

## What this can and cannot show

- Automated unit tests, `spirv-val`, `--check-jit`, and the 6 clean-room `.dol` hardware tests
  prove internal consistency and hardware-level correctness on the tested paths, not full-library
  compatibility.
- Real-device testing has covered Linux `x86_64` (NVIDIA Vulkan), macOS ARM64 (Apple M2
  MoltenVK), Android `arm64-v8a` (Pixel 8 Pro Mali-G715), and Windows 11 `x86_64` (MSVC). Other
  mobile GPUs (Adreno, PowerVR), Windows `aarch64`, and external `dolphin-emu/hwtests` runs
  remain to be verified.
- Per-game playability belongs solely in the compatibility database, and only after a game has
  been played to its ending. See [Performance](performance.md), [Status](status.md), and
  [emuforge's from-scratch guide](https://github.com/emuforge/harness/blob/main/guides/from-scratch.md).
