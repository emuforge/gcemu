# Architecture

How gcemu's crates fit together, how its single-clock time base and lazy catch-up scheduler work,
how GameCube hardware subsystems communicate, and how the threaded Vulkan 1.1+ renderer and native
Gekko JIT stay decoupled and fast.

## Crate Dependency DAG

gcemu splits the Nintendo GameCube into eleven library crates and four application crates arranged
in five strictly acyclic layers. Cross-crate communication goes exclusively through the frozen
contracts in `gc-types`, enabling parallel subsystem development without circular dependencies or
file collisions.

```text
Layer 0:  gc-types (clocks, map, irq, sched, pad, config, bus/dma/gx/dsp/dvd traits)
              |
Layer 1:  gc-cpu    gc-dvd    gc-dsp    gc-gx    gc-ipl
              \        |      /   \      |        /
Layer 2:  gc-jit   gc-bus  gc-dsp-jit  gc-gx-vk
              \        |      |          /
Layer 3:            gc-core (Machine, forge-state savestates)
                       |
Layer 4:  apps/gcemu   apps/gcemu-core   apps/gcemu-dev   apps/gcemu-lab
```

- **`#![forbid(unsafe_code)]` everywhere except named crates:** Only `gc-jit` (executable code
  emission and fastmem signal/VEH handling on `forge-jit-memory`), `gc-dsp-jit` (native Macronix
  DSP code emission on `forge-jit-memory`), `gc-gx-vk` (Vulkan 1.1+ FFI via `ash`), the Android
  `activity` / ADPF entry points in `apps/gcemu`, and the `forge_c::export!` / `libretro` FFI
  macros in `apps/gcemu-core` use `unsafe`. Every `unsafe` block carries an explicit `// SAFETY:`
  comment.
- **Isolated local forge (`../gcemu-forge`):** During bring-up, `Cargo.toml` references the
  isolated local clone of `emuforge/forge` at `../gcemu-forge` so `repos/forge` remains untouched.
  GameCube-specific enhancements (thresholded analog L/R trigger pressure handling in `Controls`
  and GameCube mobile touch layouts) live cleanly inside `../gcemu-forge` until upstreamed.

## Clock Domains and Single-Clock Time Base

All timing uses one monotonic 64-bit integer counter: 486 MHz Gekko CPU [`Cycle`]s
(`gc_types::clock::GEKKO_HZ = 486_000_000`). Subordinate hardware clocks are exact rational
`Domain` ratios derived from `GEKKO_HZ`, eliminating floating-point drift across subsystems:

| Hardware domain | Frequency | Exact ratio to Gekko (`486 MHz`) | `gc_types::clock::Domain` |
|---|---|---|---|
| Gekko PowerPC 750CXe CPU | 486 MHz | `1 : 1` | Master `Cycle` |
| Flipper <-> 1T-SRAM (MEM1) bus | 324 MHz | `3 : 2` | `SRAM_1T_BUS_HZ` |
| Gekko <-> Flipper front-side bus | 162 MHz | `3 : 1` | `Domain::BUS` |
| Macronix DSP & ARAM bus | 81 MHz | `6 : 1` | `Domain::DSP` |
| Timebase (`TB`) & Decrementer (`DEC`) | 40.5 MHz | `12 : 1` (`TIMER_RATIO = 12`) | `Domain::TIMEBASE` |
| Audio Interface (48 kHz) | 48 kHz | `10,125 : 1` | `Domain::AI_48KHZ` |
| Audio Interface (32 kHz) | 32 kHz | `30,375 : 2` | `Domain::AI_32KHZ` |

Nominal frame durations are exact integer cycle budgets:
- **NTSC / PAL60 (`60_000 / 1_001` Hz):** `8,108,100` Gekko cycles per frame.
- **PAL (`50` Hz):** `9,720,000` Gekko cycles per frame.

## Lazy Catch-Up Scheduler (`Timed` & `Deadline`)

Following the proven emuforge single-clock scheduler pattern (`ps2emu`, `n64emu`, `ps1emu`):

1. **One deadline integer in the CPU hot loop:** `SystemBus::deadline` (`gc_types::sched::Deadline`)
   holds the earliest `Cycle` at which any peripheral (`VI`, `DEC`, `DSP`, `DI`, `SI`, `EXI`, `AI`,
   `CP/PE`) can raise an interrupt or produce externally observable state.
2. **Silent idle peripherals:** Idle subsystems return `gc_types::sched::NEVER` (`Cycle::MAX`) from
   `Timed::next_event()` so they cause zero scheduler wakeups when inactive.
3. **Catch-up on demand:** The CPU (`gc-cpu` or `gc-jit`) runs tightly up to `deadline.at()` using
   a monomorphized `B: Bus` trait (no dynamic dispatch on memory reads/writes). Whenever the CPU
   reaches `deadline`, or reads/writes a timed MMIO register before `deadline`, only the affected
   subsystem catches up to `now` in one batch (`Timed::catch_up(now)`).
4. **Verified equivalence:** Every `Timed` subsystem is unit-tested with
   `gc_types::sched::lazy_matches_stepped` to prove lazy batching produces bit-identical state to
   single-cycle stepping.
5. **Safe wait-loop fast-forwarding:** Proven side-effect-free polling loops (waiting on `VI`/`PE`/
   `PI` status bits or `mftb` timebase polls) can safely advance the cycle counter directly to
   `deadline - 1` without altering observable behavior.

## Memory Map and Subsystem Boundaries

- **24 MiB MEM1 (`0x0000_0000` physical, `0x8000_0000` cached, `0xC000_0000` uncached):** Retail
  1T-SRAM owned by `gc-bus`. All GameCube BAT mappings (`>= 128 KiB`) and MEM1 aliases are multiples
  of both 4 KiB and Apple Silicon's 16 KiB host page size, allowing hardware `FastmemArena`
  mapping on Linux, Android, and macOS ARM64 alongside a masked software-fastmem fallback on
  Windows.
- **16 MiB ARAM:** Owned by `gc-bus`, transferred via `DmaMemory` by `gc-dsp` ARAM DMA.
- **Locked L1 Data Cache (`0xE000_0000`, 16 KiB) & Write Gather Pipe (`0xCC00_8000`):** Handled in
  `gc-cpu` / `gc-jit`; 32-byte WGP bursts flush directly through `Bus::write_gather_pipe` into the
  PI/CP GX FIFO.
- **Flipper MMIO (`0x0C00_0000` / `0xCC00_0000`):** `CP` (`+0x0000`), `PE` (`+0x1000`), `VI`
  (`+0x2000`), `PI` (`+0x3000`), `MI` (`+0x4000`), `DSP` (`+0x5000`), `DI` (`+0x6000`), `SI`
  (`+0x6400`), `EXI` (`+0x6800`), `AI` (`+0x6C00`).
- **Interrupts:** All peripherals signal `PiIrq` lines into `gc-bus` (`PI_INTERRUPT_CAUSE` /
  `PI_INTERRUPT_MASK`), which asserts `Bus::external_irq_pending()` to Gekko (`MSR.EE`).
- **Macronix DSP:** `gc-dsp` runs low-level Macronix DSP emulation with Dolphin's legal
  `free_dsp_rom` v0.4 by default (`DspMode::Lle`), accelerated by `gc-dsp-jit` on `x86_64` and
  `AArch64` hosts when JIT CPU execution is active, with optional GameCube DSP HLE (`DspMode::Hle`,
  covering AX, Zelda, Card, Init, and GBA ucodes) selectable via setting.
- **Disc streaming (`gc-dvd`):** `DiscImage` (driven through `DiscDrive`) reads ISO/GCM, CISO,
  GCZ, and compressed RVZ/WIA images over any `ReadAt` random-access source (files, memory, or HTTP
  Range/callback streams) backed by a bounded LRU block cache and sequential read-ahead, without
  buffering full 1.4 GiB discs in RAM.
- **Built-in HLE IPL:** `gc-ipl` boots discs and DOL/ELF executables directly (BS1/BS2,
  `OSLowMem`, Apploader, SRAM/RTC setup, and legal Droid Sans replacement Shift-JIS/ANSI fonts)
  with no proprietary Nintendo IPL ROM required.

## Threaded Vulkan 1.1+ Renderer (`gc-gx-vk`)

Mirroring the proven `ps2-gs-vk` and `nx2-render` architecture:

- **Dedicated render thread:** `gc-gx` parses CP FIFO commands and decodes compact 64-byte
  `RawGpuVertex` records straight into 4 recycled host-visible mapped Vulkan slabs; `gc-gx-vk`
  consumes batches on a dedicated Vulkan worker thread with async pipelining so GPU work overlaps
  the next frame's CPU emulation.
- **Dolphin-style specialized SPIR-V 1.3 + Hybrid Async Ubershaders:** Pure-Rust SPIR-V 1.3
  emission (zero C/C++ shader compiler dependencies, validated by `spirv-val`) builds specialized
  SSA fragment (`PixelShaderUid` with `OpExecutionMode EarlyFragmentTests` whenever early-Z is
  valid) and compact-varying vertex (`VertexShaderUid`) pipelines on a background compiler thread,
  using a compact looped TEV ubershader on cache misses with zero frame stalls and persisting
  compiled pipelines to `vk-pipeline-cache.bin`.
- **3D base enhancements:** 1x to 8x EFB internal resolution scaling, FXAA post-processing, 2x to
  16x anisotropic filtering, hardware GPU EFB-to-Texture compute copies, on-demand EFB color/Z24
  CPU peek and `PE_BBOX`, and optional deinterlacing (`Bob`/`Blend`/`Weave`) and texture filtering
  overrides.
- **Cross-platform & zero-copy presentation:** MoltenVK portability (`VK_KHR_portability_subset`)
  with zero-copy macOS `IOSurface` (`VK_EXT_metal_objects`), Android `AHardwareBuffer` + `SYNC_FD`
  zero-copy export, Linux `VK_KHR_external_memory_fd` (`Screen::share`) and DRM PRIME DMA-BUF
  export for `emuserver-session` streaming, and automatic triple-buffered CPU RGBA8888 fallback
  everywhere.

## Native Gekko and Macronix DSP JITs (`gc-jit`, `gc-dsp-jit`)

Built on `forge-jit-memory` (`CodeMemory` W^X / `MAP_JIT` and 4 GiB `FastmemArena`):

- **Targets:** Native `x86_64` (SSE2/FMA3/MOVBE) and `AArch64` (128-bit NEON, 4 KiB and 16 KiB
  Apple Silicon host-page SMC protection) across Linux, macOS Apple Silicon, Windows (`+crt-static`
  with masked software-fastmem fallback), and Android `arm64-v8a`.
- **Gekko JIT (`gc-jit`):** 32 MiB ring-partitioned code cache, Hardware Fastmem with
  async-signal-safe `SIGSEGV` fault redirection/backpatching, O(N) basic-block GPR/FPR `RegCache`,
  4 KiB bulk inline WGP staging, `BLR` hardware RSB, inline `mftb`/`rfi`/`sc`/`mtmsr`/`HID0`,
  direct C-ABI MMIO + Locked-L1 trampolines, 2-level exact-word SMC invalidation, and `--check-jit`
  differential equivalence testing against `gc-cpu`.
- **Macronix DSP JIT (`gc-dsp-jit`):** 2 MiB `CodeMemory` with 8,192-slot direct IRAM+IROM
  dispatch, 118/125 `MainOp`s and all 25 `ExtOp`s natively compiled on both `x86_64` and `AArch64`,
  self-looping `BLOOP`/`BLOOPI` burst kernels, inline IFX callbacks, and automatic `iram_gen`
  invalidation.

## Live-Core App Architecture (`apps/gcemu` & `apps/gcemu-core`)

`apps/gcemu` implements `forge_app::standalone::Console` as a `Pace::Own` live core:
- A background emulation worker thread paces frames against `SoundFeed` audio consumption (with a
  bounded wall-clock fallback when headless), uses dynamic `libandroid.so` ADPF
  (`APerformanceHint`) + prime/big-core CPU affinity on Android to prevent mobile EAS throttling,
  pushes frames through zero-copy GPU sharing (`Screen::share` / DMA-BUF / `IOSurface` /
  `AHardwareBuffer`) or triple-buffered RGBA, and publishes debounced off-UI-thread snapshots for
  Slot A and Slot B 16 MiB memory cards (`cards/slot_a.sav`, `cards/slot_b.sav`).
- `apps/gcemu-core` exports both `forge_c::export!(gcemu::CORE, gcemu::ASSETS)` (`emuforge_*` v0.6
  ABI, including zero-copy GPU frame handles and disc streaming) and `libretro` (`retro_*` ABI)
  so `emuforge/frontend` and external front ends load `gcemu` dynamically with zero static core
  coupling.
