# Roadmap

Where gcemu is going. `docs/status.md` says where it is today. gcemu is a GameCube-only emulator
in Rust under `GPL-3.0-or-later`, ported selectively from Dolphin's GameCube subsystems with zero
Wii, Triforce, or per-game INI hacks. Each milestone ends with a verified commit that builds,
passes its tests, and ships its matching `docs/hw/` page. Commits are never squashed.

gcemu is a **live core** (`Pace::Own`, matching `ps2emu` and `xbemu`): it has no replay standard,
so rewind, fast-forward, and deterministic movie playback are not in its base, and it exports
`forge-c` v0.7 and `libretro` from `apps/gcemu-core`.

0. **M0 - Decisions and scaffold.** *Decided* by the owner on 2026-12-27: `GPL-3.0-or-later`,
   GameCube-only Dolphin port (pinned to Dolphin `53f2f92cea5b38fb5cc3308a9a1c13ad04842ecf`;
   `dolphin-emu/hwtests` `f28077b139eec18967f60db6ce1e15b182dfeac0` used strictly as external
   reference), isolated local `forge` copy at `../gcemu-forge`, DSP LLE with legal
   `free_dsp_rom` v0.4 as the default (with DSP HLE selectable), Vulkan 1.1+ hardware renderer
   plus exact 1x software renderer, and the Step 2 options placement in `docs/features.md`. Zero
   emulator Rust code in this commit.
1. **M1 - Interface freeze and workspace stubs.** Root `Cargo.toml` (`lto = "thin"`,
   `codegen-units = 1` release profile), frozen `crates/gc-types` (486 MHz Gekko clock domain,
   162 MHz Flipper bus, 81 MHz DSP, 40.5 MHz Timebase/Decrementer, memory map, `PiIrq` masks,
   `Timed`/`Deadline` lazy scheduler, bus/DMA/GX/DSP/DVD/pad traits, `forge-state` types),
   compiling stubs for all 10 crates and 4 apps, and `docs/architecture.md`.
2. **M2 - Gekko CPU (`gc-cpu`).** Full PowerPC 750CXe interpreter: GPR/FPR/Paired Singles
   (`ps_*`, `psq_l`/`psq_st` with GQR0-7), CR/XER/FPSCR/SPRs, IBAT/DBAT + Segment/Page MMU, L1
   cache + Locked L1 DMA + Write Gather Pipe (`0xCC00_8000`), exceptions, DEC/TB, and unit tests
   plus `docs/hw/cpu.md`.
3. **M3 - Disc containers and DI (`gc-dvd`).** RVZ/WIA (Zstd decompression + RVZ raw/PRNG
   exception decoding via `LaggedFibonacciGenerator`), ISO/GCM/CISO/GCZ/DOL/ELF readers,
   `boot.bin`/`bi2.bin`/Apploader/FST parsing, canonical 6-char Game ID + disc/rev identity, DI
   register/DMA state machine (Console/Fast speed), and `docs/hw/dvd.md`.
4. **M4 - Bus, peripherals, and built-in HLE IPL (`gc-bus`, `gc-ipl`).** Unified single-clock
   `Deadline` scheduler, 24 MiB MEM1 + 16 MiB ARAM, PI/MI/VI (480i/480p/576i/PAL60 YUV422 XFB
   scanout), SI (Joybus 4-port GC controllers with analog L/R triggers, digital clicks, C-stick,
   and rumble), EXI (SRAM/RTC, 16 MiB Memory Cards Slot A/B), and built-in HLE IPL (BS1/BS2 boot,
   `OSLowMem`, Apploader/DOL loading, legal Droid Sans replacement Shift-JIS and ANSI fonts) plus
   `docs/hw/bus.md`, `docs/hw/ipl.md`, and `docs/hw/controllers.md`.
5. **M5 - Macronix DSP and audio (`gc-dsp`).** Hardware-accurate DSP LLE interpreter running legal
   `free_dsp_rom` v0.4 (default) plus optional DSP HLE (GC AX, Zelda, Card, Init, GBA ucodes),
   ARAM DMA engine, and AI 32/48 kHz stereo output plus `docs/hw/dsp.md`.
6. **M6 - Flipper GX 1x software renderer (`gc-gx`).** CP FIFO + display lists, XF vertex loader,
   matrices, lighting, and texgen, BP 16-stage TEV combiner, indirect textures, alpha/Z/fog/blend,
   PE 640x528 EFB, EFB-to-XFB / EFB-to-Texture / EFB-to-RAM copies, and `GxBackend` trait plus
   `docs/hw/gx.md`. First unattended boot and 1x frame render verification.
7. **M7 - Core assembly and front ends (`gc-core`, `apps/*`).** `Machine`, versioned `forge-state`
   savestates (excluding external memory cards), clean load/unload/reset, standalone app
   (`apps/gcemu`), `forge-c` v0.7 + `libretro` live core (`apps/gcemu-core`), developer CLI
   (`apps/gcemu-dev`), compatibility lab (`apps/gcemu-lab`), brand-free logo, and GameCube
   controller SVG/layout.
8. **M8 - Vulkan 1.1+ hardware renderer (`gc-gx-vk`).** Dedicated render thread with recycled
   frame batches, pure-Rust SPIR-V TEV/XF shader builder + ubershader fallback + disk
   `VkPipelineCache`, 1x-8x EFB scaling, FXAA, 2x-16x anisotropic filtering, deinterlacing, EFB
   access/copies, MoltenVK macOS portability, and zero-copy Unix `Screen::share` / dmabuf
   presentation with CPU fallback plus `docs/hw/gx-vk.md`.
9. **M9 - Gekko native JIT (`gc-jit`).** Native `x86_64` and `AArch64` (+ NEON Paired Singles)
   recompiler on `forge-jit-memory` (W^X / `MAP_JIT`), ring-partitioned code cache, block
   chaining, fastmem with software fallback, SMC invalidation, differential `--check-jit`
   verification against `gc-cpu`, and benchmarks in `docs/performance.md`.
10. **M10 - Polish, packaging, CI, and extras.** Complete user/developer/savestate docs, CI and
    platform packages, and owner-approved default-built extras (`deinterlace`, `texture_filter`,
    `overscan`), each off and zero-cost by default.
