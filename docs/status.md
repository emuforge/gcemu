# Status

What works today, and what does not. [Roadmap](../ROADMAP.md) says what comes next. What games do
on gcemu belongs in its compatibility database, never here.

## The console

Every hardware subsystem has its own crate, shared interfaces in `gc-types`, versioned
`forge-state` serialization ([Savestates](savestates.md)), and a hardware reference page in
[The hardware](hw/README.md) ([Architecture](architecture.md)).

| Subsystem | Crate | Status |
|---|---|---|
| Shared clocks, memory map, IRQs, scheduler, traits | `gc-types` | Implemented (`#![forbid(unsafe_code)]`; 486 MHz Gekko time base, exact rational `Domain` clocks for 162 MHz Flipper bus, 81 MHz DSP, 40.5 MHz TB/DEC, and 48/32 kHz AI, `Timed`/`Deadline`, retail MEM1/ARAM/EFB/MMIO constants, `PiIrq`, `PadInput`, `GxRenderConfig`, `PowerOn`, `DspMode::Hle` default, `PWR0` v1 pinned shape hash) |
| Gekko CPU (PowerPC 750CXe + Paired Singles + MMU + L1/WGP) | `gc-cpu` | Implemented (`#![forbid(unsafe_code)]`; full integer ALU, rotates, branches, CR, load/store/atomic/multiple/string/cache ops, IEEE-754 FPU with all 4 rounding modes, `FPSCR.C` preservation on FP/PS compares, and single-FMA 2Sum tie-breaking, all 25 Paired Singles ops + `psq_*` with `GQR0..7`, IBAT/DBAT + SR/SDR1/PTEG/TLB MMU, 16 KiB Locked L1 + DMA, 128-byte WGP bursts, 40.5 MHz Timebase/Decrementer, exceptions, O(1) wait-loop fast-forward, `CPU0` v1 pinned shape hash; [CPU](hw/cpu.md)) |
| Gekko native `x86_64` and `AArch64` JIT | `gc-jit` | Implemented and verified on real `x86_64` and `AArch64` hardware (`forge-jit-memory`; 32 MiB ring-partitioned `CodeMemory` cache, Hardware Fastmem on 4 GiB `FastmemArena` with `MOVBE`/NEON + async-signal-safe `SIGSEGV` fault redirection/backpatching + 4 KiB and 16 KiB Apple Silicon host-page `mprotect`/L2 SMC + Windows software-fastmem fallback, SoA pre-baked host DTLB pointers + 2048-entry inline paged DTLB stubs, O(N) basic-block GPR/FPR `RegCache` with constant propagation, `BLR` hardware RSB + inline indirect dispatch, extended `Rc=1` CR/branch fusion, inline `mftb`/`rfi`/`sc`/`mtmsr`/`HID0` and direct C-ABI MMIO + Locked-L1 trampolines, VEX-128 / NEON FP/PS + 2Sum FMA ties + branchless `FPSCR.NI` FTZ, quantized `psq_*`, 16 KiB bulk inline WGP staging, 26/26 differential tests on Linux `x86_64`, macOS M2, and Android Pixel 8 Pro; [JIT](hw/jit.md), [Performance](performance.md)) |
| Disc containers and Drive Interface (DI) | `gc-dvd` | Implemented (`#![forbid(unsafe_code)]`; RVZ/WIA with Zstd/Bzip2/LZMA/LZMA2/Purge decompression and CC0-1.0 `LaggedFibonacciGenerator` lossless padding, ISO/GCM, CISO, GCZ, standalone DOL/ELF loaders, `ReadAt` disc streaming with bounded LRU chunk cache and sequential read-ahead, `boot.bin`/`bi2.bin`/Apploader/FST parsing, canonical title identification, `0x0C00_6000` DI commands, CAV optical timing vs Fast mode, `Timed` lazy catch-up, `DI00` v1 pinned shape hash; [DVD](hw/dvd.md)) |
| Bus, MEM1/ARAM, PI/MI/VI/SI/EXI/AI, controllers, Memory Cards | `gc-bus` | Implemented (`#![forbid(unsafe_code)]`; zero-alloc 486 MHz `EventScheduler` + `Deadline` lazy catch-up, 24 MiB MEM1 with `FastmemArena` `0x0000_0000`/`0x8000_0000`/`0xC000_0000` aliasing + heap fallback, 16 MiB ARAM, PI/MI, VI NTSC/PAL/PAL60 timing + field parity tracking + BT.601 YUV422-to-RGBA8 scanout with `Bob`/`Blend`/`Weave` deinterlacing, SI 4-port Joybus controllers with modes 0..7 + independent analog L/R triggers/clicks + rumble, EXI Ch0..2 + 16 MiB raw Slot A/B Memory Cards with `dirty_generation()`, AI sample counter, `BUS0` v1 pinned shape hash excluding external card flash; [Bus](hw/bus.md), [Controllers](hw/controllers.md)) |
| Built-in HLE IPL and legal Droid Sans replacement fonts | `gc-ipl` | Implemented (`#![forbid(unsafe_code)]`; embedded Apache-2.0 Droid Sans Shift-JIS and Windows-1252 Yay0 fonts, exact IPL LFSR `descramble`, EXI Ch0 Dev1 ROM/RTC/SRAM/UART/EUART with drainable 4,096-line UART log, 68-byte SRAM checksum/flags/flash-ID for progressive-scan boot behavior, `OSLowMem` setup, native Apploader session + PowerPC boot trampoline, DOL/ELF loaders, `EIPL`/`SRAM`/`APLD` v1 pinned shape hashes; [HLE IPL](hw/ipl.md)) |
| Macronix DSP (HLE default + LLE) and audio | `gc-dsp` | Implemented (`#![forbid(unsafe_code)]`; GC-only DSP HLE default covering ROM/INIT/Zelda/AX/CARD/GBA ucodes, plus selectable hardware-accurate 16-bit Macronix DSP LLE using embedded legal `free_dsp_rom` v0.4 IROM/DROM with 125 main + 25 extended opcodes, 40-bit accumulators, hardware loops, pre-decoded IRAM/IROM + 64-slot `CompiledLoop` straight-line FIR cache, pure wait-loop fast-forward, circular addressing, and ARAM/ADPCM accelerator, DSP MMIO mailboxes, ARAM DMA, AI 32/48 kHz DMA, DTK `StreamADPCM`, `Timed` lazy catch-up, `DSP0` v1 pinned shape hash; [DSP](hw/dsp.md)) |
| Macronix DSP native `x86_64` and `AArch64` JIT | `gc-dsp-jit` | Implemented and verified on real `x86_64` and `AArch64` hardware (`forge-jit-memory`; 2 MiB `CodeMemory`, 8,192-slot direct IRAM+IROM dispatch table with automatic `iram_gen` invalidation, System V / Win64 / AAPCS64 / `MAP_JIT` trampolines, 118/125 `MainOp`s + all 25 `ExtOp`s natively compiled, pinned `AC0`/`AC1`, self-looping `BLOOP`/`BLOOPI` burst kernel with dead-`SR_CMP_MASK` elision and SR/WR specialization, direct inline IFX callbacks, `verified_idle` O(1) wait-loop fast-forward, 14/14 bit-exact differential tests against `DspLle`; [DSP JIT](hw/dsp-jit.md), [Performance](performance.md)) |
| Flipper GX frontend and exact 1x software renderer | `gc-gx` | Implemented (`#![forbid(unsafe_code)]`; CP FIFO with batched MEM1 spans + zero-copy `CALL_DL` display lists, precompiled `CompiledVat` fixed-offset vertex descriptors + single-pass 64B `RawGpuVertex` decoding, `XfCompiledCache` transform/lighting/8 texgens/frustum clipper, BP 256-register bank + 1 MiB TMEM + all GC block-tiled texture formats including `CMPR` and TLUTs, 16-stage integer TEV combiner + indirect texturing + fog + alpha test, PE 640x528 EFB + EFB-to-XFB/Texture copies + CPU peek/poke + `PE_BBOX` + `PE_TOKEN`/`PE_FINISH` IRQs, zero-alloc `GxEventSink` with hardware XF/clear skip hooks, 2x2 quad 1x software rasterizer, `GXXB` v1 pinned shape hash; [GX](hw/gx.md)) |
| Flipper GX Vulkan 1.1+ threaded hardware renderer | `gc-gx-vk` | Implemented (`ash` 0.38; pure-Rust SPIR-V 1.3 builder validated by `spirv-val`, specialized SSA fragment (`PixelShaderUid` + `OpExecutionMode EarlyFragmentTests`) and compact-varying vertex (`VertexShaderUid`) pipelines paired with Hybrid Async Ubershaders on background `"gc-gx-vk-pipe"` thread, Vulkan `StateTracker` dirty tracking + cross-XF indexed draw coalescing, 4 direct-mapped coherent slabs + 64B `RawGpuVertex` + SSSE3 vertex decode + sampled texture hashing, direct image-to-image GPU EFB-to-Texture conversion shader (zero linear staging buffers), pipelined async EFB-to-RAM readbacks with coalesced transitions, 64x64 GPU EFB peek tile cache + `PE_BBOX`, smooth `show_after` frame publication with VI field parity, FXAA + 1-pass Linux Bob/Blend/Weave deinterlace, 1x to 8x EFB scaling, up to 16x AF, Mali-G715 Valhall IDVS/`ZMODE=0`/`.sat` TEV safety, persistent disk `vk-pipeline-cache.bin`, MoltenVK portability + macOS `IOSurface` (`VK_EXT_metal_objects`), Android `AHardwareBuffer` + `SYNC_FD`, Linux `Screen::share` + DMA-BUF ring, and graceful software fallback; [Vulkan GX](hw/gx-vk.md)) |
| Core machine coordinator and savestates | `gc-core` | Implemented (`#![forbid(unsafe_code)]`; monomorphized `CoreBus` with `write_gather_pipe_bulk`, `GekkoJit` + `DspJit` + `VulkanGxBackend`/`SoftwareGx` integration, `load_stream` / `ReadAt` disc streaming, on-demand Vulkan EFB peek/poke forwarding, zero-copy `step_frame_for_present` with VI field parity, HLE BS2 + Apploader + DOL/ELF boot, clean load/unload/reset, disc swapping, Slot A/B memory card management, `compare_against` JIT differential check, portable `GCEM` v1 savestates with pinned shape hash `0x26B2_2B35_7C58_1396`) |

## The app

- `apps/gcemu`: Standalone Nintendo GameCube emulator (`forge-app::standalone`, `Pace::Own` live
  core on a dedicated `"gcemu-worker"` thread with `SoundFeed` audio-clock pacing, smooth
  `show_after` frame publication, and wall-clock fallback, `forge-app`'s shared mini-frontend
  in-game pause menu in 16 languages, Android performance hints from `forge_app::android_perf`,
  32 kHz to 48 kHz stereo resampling, zero-copy GPU sharing on Linux `Screen::share`/DMA-BUF,
  macOS `IOSurface`, and Android `AHardwareBuffer` plus triple-buffered RGBA fallback, debounced
  off-UI-thread 16 MiB Slot A/B memory card persistence, 4-port GameCube input with independent
  analog L/R triggers and digital clicks, 16 flat settings with `dsp = HLE` default, multi-disc
  swapping, embedded studio-lit indigo GameCube controller SVG/layout, and
  Linux/macOS/iOS/Windows/Android packaging; [Using gcemu](using.md)).
- `apps/gcemu-core`: Dual-ABI live core `cdylib` exporting both `forge-c` v0.7 (`emuforge_*`
  including zero-copy GPU frame handles and disc streaming) and `libretro` (`retro_*`) with
  embedded controller art, icon, and canonical `identify`, consumed by
  [emuforge frontend](https://emuforge.org/frontend/) and [emuserver](https://emuforge.org/server/).
- `apps/gcemu-dev`: Headless developer runner implementing `info`, `run`, `verify`, and `hwtest`
  (running clean-room bare-metal `.dol` accuracy suites under `tools/hwtests/`), backend and
  scaling flags, `--state`, `--profile`, `--check-jit`, `--dump-frame`, `--trace`, `--osreport`,
  `--state-roundtrip`, and `--json` ([Development](development.md)).
- `apps/gcemu-lab`: Unattended batch runner and interactive Unix-socket lab on `forge-lab`
  implementing `identify`, `sweep`, `summary`, `pack`, `serve`, `ask`, and `reload`
  ([Development](development.md)).

## Commandments not kept yet

[What every core has to have](https://github.com/emuforge/harness/blob/main/guides/commandments.md),
and what remains before 1.0:

| | Missing |
|---|---|
| 2 | Multi-platform CI and release workflows (`.github/workflows/ci.yml` and `report.yml`) cover Linux (`x86_64`, `arm64`, glibc and musl), macOS (`arm64` + MoltenVK), iOS (`arm64` + MoltenVK), Windows (`x86_64` MSVC `+crt-static`), and Android (`arm64-v8a`); Windows `arm64` packaging remains future work |
| 8 | Verified `gc-jit`, `gc-dsp`, `gc-dsp-jit`, `gc-gx`, and `gc-gx-vk` optimization passes are recorded across Linux `x86_64`, Apple M2, and Pixel 8 Pro in [Performance](performance.md); an automatic speed standard and moving `overscan`/`deinterlace`/`texture_filter` into plug-in extra crates remain pending |
| 9 | Clean-room bare-metal `.dol` accuracy suite (`tools/hwtests/`, 6/6 passing across Software, Vulkan 1x/2x, and JIT `--check-jit`) is wired into `gcemu-dev hwtest`; running the external `dolphin-emu/hwtests` suite, full app-as-player tests, and publishing library sweeps to the compatibility database remain pending |
| 10 | Nothing is missing (`GPL-3.0-or-later`, complete upstream credits in `ATTRIBUTION.md`, enforced by `deny.toml`) |

## Known gaps and guesses

- **Host performance profile hold (`perf_profile`):** Planned in [Features](features.md), not yet
  wired in `apps/gcemu`.
- **Non-MVP GameCube peripherals:** Broadband Adapter, Modem, Game Boy Advance link cable, DK
  Bongos, Microphone, and ASCII Keyboard are not emulated.
- **Subsystem details:** Individual `docs/hw/*.md` pages record hardware edge cases and open
  questions for each subsystem.
