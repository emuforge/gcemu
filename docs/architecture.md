# Architecture

How gcemu's crates fit together, how its single-clock time base and lazy catch-up scheduler work,
how GameCube hardware subsystems communicate, and how the threaded Vulkan 1.1+ renderer and native
Gekko JIT stay decoupled and fast.

## Crate Dependency DAG

gcemu splits the Nintendo GameCube into ten library crates and four application crates arranged in
five strictly acyclic layers. Cross-crate communication goes exclusively through the frozen
contracts in `gc-types`, enabling parallel subsystem development without circular dependencies or
file collisions.

```text
Layer 0:  gc-types (clocks, map, irq, sched, pad, config, bus/dma/gx/dsp/dvd traits)
              |
Layer 1:  gc-cpu    gc-dvd    gc-dsp    gc-gx    gc-ipl
              \        |        |        |        /
Layer 2:  gc-jit   gc-bus  (owns DI/DSP/GX/IPL)  gc-gx-vk
              \        |                         /
Layer 3:            gc-core (Machine, forge-state savestates)
                       |
Layer 4:  apps/gcemu   apps/gcemu-core   apps/gcemu-dev   apps/gcemu-lab
```

- **`#![forbid(unsafe_code)]` everywhere except named crates:** Only `gc-jit` (executable code
  emission on `forge-jit-memory`), `gc-gx-vk` (Vulkan 1.1+ FFI via `ash`), the Android `activity`
  entry point in `apps/gcemu`, and the `forge_c::export!` FFI macro in `apps/gcemu-core` use
  `unsafe`. Every `unsafe` block carries an explicit `// SAFETY:` comment.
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
  `free_dsp_rom` v0.4 by default (`DspMode::Lle`), with optional GameCube DSP HLE (`DspMode::Hle`,
  covering AX, Zelda, Card, Init, and GBA ucodes) selectable via setting.
- **Built-in HLE IPL:** `gc-ipl` boots discs and DOL/ELF executables directly (BS1/BS2,
  `OSLowMem`, Apploader, SRAM/RTC setup, and legal Droid Sans replacement Shift-JIS/ANSI fonts)
  with no proprietary Nintendo IPL ROM required.

## Threaded Vulkan 1.1+ Renderer Plan (`gc-gx-vk`)

Mirroring the proven `ps2-gs-vk` and `nx2-render` architecture:

- **Dedicated render thread:** `gc-gx` parses CP FIFO commands and maintains authoritative state;
  `gc-gx-vk` consumes recycled command/draw batches on a dedicated Vulkan worker thread with
  1-frame async pipelining so GPU work overlaps the next frame's CPU emulation.
- **Zero-stutter pure-Rust shader pipeline:** Pure-Rust SPIR-V generation for Flipper XF/TEV
  programs backed by a hybrid ubershader fallback and disk-persisted `VkPipelineCache`, plus
  extended dynamic state where available to minimize pipeline permutations.
- **3D base enhancements:** 1x to 8x EFB internal resolution scaling, FXAA post-processing, 2x to
  16x anisotropic filtering, hardware EFB-to-XFB / EFB-to-Texture / CPU EFB peek/poke support, and
  optional deinterlacing (`Bob`/`Blend`/`Weave`) and texture filtering overrides.
- **Cross-platform & zero-copy presentation:** MoltenVK portability (`VK_KHR_portability_subset`)
  for macOS/iOS, plus Unix `VK_KHR_external_memory_fd` (`Screen::share`) and Linux DRM PRIME
  dmabuf export for `emuserver-session` streaming, with automatic triple-buffered CPU RGBA8888
  fallback everywhere.

## Native Gekko JIT Plan (`gc-jit`)

Built on `forge-jit-memory` (`CodeMemory` W^X / `MAP_JIT` and `FastmemArena`):

- **Targets:** Native `x86_64` (SSE2/AVX2 for Paired Singles) and `AArch64` (128-bit NEON for
  Paired Singles) across Linux, macOS Apple Silicon, Windows, and Android.
- **Design:** Ring-partitioned code cache (oldest-partition eviction without full flushes),
  direct 2-way branch chaining and self-loop back-edges, register caching across hot blocks,
  2-level exact-word SMC invalidation + `icbi` handling, hardware fastmem with masked MEM1
  fallback, and `--check-jit` differential equivalence testing against `gc-cpu`.

## Live-Core App Architecture (`apps/gcemu` & `apps/gcemu-core`)

`apps/gcemu` implements `forge_app::standalone::Console` as a `Pace::Own` live core:
- A background emulation worker thread paces frames against `SoundFeed` audio consumption (with a
  bounded wall-clock fallback when headless), pushes frames through a triple-buffered RGBA or
  zero-copy Unix GPU-sharing mailbox, and publishes debounced off-UI-thread snapshots for Slot A
  and Slot B 16 MiB memory cards (`cards/slot_a.sav`, `cards/slot_b.sav`).
- `apps/gcemu-core` exports `forge_c::export!(gcemu::CORE, gcemu::ASSETS)` (`emuforge_*` v0.2 ABI)
  so `emuforge/frontend` and external front ends load `gcemu` dynamically with zero static core
  coupling.
