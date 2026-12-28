# Releases

Release notes for versioned releases of gcemu, newest first. Update this page on `main` with a
`## <version>` section before cutting a version tag with `./harness release gcemu <version>`.
Per-game test outcomes belong in the compatibility database, never here.

## Unreleased (0.1.0 bring-up)

Initial local bring-up of gcemu, a GameCube-only emulator in Rust under `GPL-3.0-or-later`
ported selectively from Dolphin's GameCube subsystems with zero Wii, Triforce, or per-game INI
hacks, and zero proprietary Nintendo BIOS/IPL or DSP ROM files required.

### Baseline highlights

- **Gekko CPU (`gc-cpu`) and native `x86_64`/`AArch64` JIT (`gc-jit`):** Full PowerPC 750CXe
  interpreter paired with native `x86_64` (SSE2/FMA3/MOVBE) and `AArch64` (128-bit NEON, 4 KiB
  and 16 KiB Apple Silicon host-page SMC) dynamic recompilers on `forge-jit-memory` featuring
  Hardware Fastmem (`FastmemArena` + `SIGSEGV` backpatching + Windows software-fastmem fallback),
  GPR/FPR `RegCache`, 4 KiB bulk inline WGP staging, `BLR` hardware RSB, inline `mftb`/`rfi`/`sc`/
  `mtmsr`/`HID0`, direct C-ABI MMIO/Locked-L1 trampolines, and differential `--check-jit`
  verification.
- **Flipper GX software (`gc-gx`) and Vulkan 1.1+ (`gc-gx-vk`) renderers:** Full CP FIFO /
  display-list / VCD / VAT / XF / BP / 16-stage TEV / PE / 640x528 EFB frontend with exact 1x
  reference software rendering and a dedicated-thread Vulkan 1.1+ hardware renderer using pure-Rust
  SPIR-V 1.3 shaders (`spirv-val` validated), Dolphin-style specialized SSA fragment/vertex
  pipelines (`PixelShaderUid` + `VertexShaderUid` + `OpExecutionMode EarlyFragmentTests`), Hybrid
  Async Ubershaders with persistent `vk-pipeline-cache.bin`, GPU-side Flipper XF (`XfPool` SSBO),
  GPU EFB-to-Texture compute copies, `1x` to `8x` internal resolution, FXAA, up to `16x`
  anisotropic filtering, `Bob`/`Blend`/`Weave` deinterlacing, Mali-G715 Valhall compatibility,
  MoltenVK portability + macOS `IOSurface` zero-copy, Android `AHardwareBuffer` + `SYNC_FD`
  zero-copy, and Linux `Screen::share` / DMA-BUF presentation.
- **Macronix DSP (`gc-dsp`) and native `x86_64`/`AArch64` DSP JIT (`gc-dsp-jit`):** Low-level
  16-bit DSP emulation using Dolphin's legal `free_dsp_rom` v0.4 as the default (`DspMode::Lle`)
  accelerated by native `x86_64` and `AArch64` dynamic recompilers (118/125 `MainOp`s, all 25
  `ExtOp`s, inline IFX callbacks, self-looping `BLOOP`/`BLOOPI` burst kernels), plus optional
  GameCube-only DSP HLE (ROM/INIT/Zelda/AX/CARD/GBA), ARAM DMA, AI 32/48 kHz DMA, and DTK
  `StreamADPCM`.
- **Bus, disc streaming, and HLE IPL (`gc-bus`, `gc-dvd`, `gc-ipl`):** 486 MHz single-clock
  `Deadline` lazy scheduler, 24 MiB MEM1 + 16 MiB ARAM, PI/MI/VI (BT.601 YUV422 scanout), SI
  4-port GameCube controllers (independent analog L/R triggers + full-pull digital clicks +
  C-stick + rumble), EXI 16 MiB raw Memory Cards (Slot A/B), RVZ/WIA/ISO/GCM/CISO/GCZ/DOL/ELF
  disc loaders with `ReadAt` disc streaming (bounded LRU cache + sequential read-ahead) and
  CC0-1.0 RVZ lossless padding reconstruction, and built-in HLE BS1/BS2 IPL with legal Apache-2.0
  Droid Sans replacement fonts.
- **Apps, dual live-core ABI, and multi-platform packaging (`apps/gcemu`, `apps/gcemu-core`,
  `apps/gcemu-dev`, `apps/gcemu-lab`):** Standalone `Pace::Own` live core app across Linux
  `x86_64`/`aarch64`, macOS Apple Silicon `.app` + MoltenVK, Windows `x86_64` MSVC `+crt-static`,
  and Android `arm64-v8a` APK (with dynamic `libandroid.so` ADPF `APerformanceHint` + prime/big
  core affinity), studio-lit brand-free Indigo GameCube controller SVG/layout, dual `forge-c` v0.6
  + `libretro` shared library (`apps/gcemu-core`), headless `gcemu-dev` CLI with clean-room
  bare-metal `.dol` `hwtest` runner (6/6 passing), and `forge-lab` runner.

### Known limitations

- Migrating `Cargo.toml` from the isolated local `../gcemu-forge` checkout to an upstreamed
  `emuforge/forge` git revision and publishing remote CI releases remain pending prior to tagging
  `0.1.0`.
- Host Linux `perf_profile` hold and non-MVP peripherals (BBA, Modem, GBA Link, DK Bongos,
  Microphone, ASCII Keyboard) are not yet implemented.

See [Using gcemu](using.md), [Status](status.md), [Features](features.md),
[Architecture](architecture.md), [Performance](performance.md), [Savestates](savestates.md),
[How it was made](how-it-was-made.md), [Development](development.md), [Releasing](releasing.md),
and [Roadmap](../ROADMAP.md).
