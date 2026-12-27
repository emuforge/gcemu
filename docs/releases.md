# Releases

Release notes for versioned releases of gcemu, newest first. Update this page on `main` with a
`## <version>` section before cutting a version tag with `./harness release gcemu <version>`.
Per-game test outcomes belong in the compatibility database, never here.

## Unreleased (0.1.0 bring-up)

Initial local bring-up of gcemu, a GameCube-only emulator in Rust under `GPL-3.0-or-later`
ported selectively from Dolphin's GameCube subsystems with zero Wii, Triforce, or per-game INI
hacks, and zero proprietary Nintendo BIOS/IPL or DSP ROM files required.

### Baseline highlights

- **Gekko CPU (`gc-cpu`) and native JIT (`gc-jit`):** Full PowerPC 750CXe interpreter (integer
  ALU, rotates, IEEE-754 FPU with all 4 rounding modes, 25 Paired Singles ops, `psq_*` with
  `GQR0..7`, BAT/SR/PTEG/TLB MMU, 16 KiB Locked L1 + DMA, 128-byte Write Gather Pipe, 40.5 MHz
  Timebase/Decrementer, and exceptions) paired with native `x86_64` (+ SSE2) and `AArch64`
  (+ NEON) dynamic recompilers on `forge-jit-memory` with ring-partitioned code cache, 2-level
  SMC invalidation, and differential equivalence checking.
- **Flipper GX software (`gc-gx`) and Vulkan 1.1+ (`gc-gx-vk`) renderers:** Full CP FIFO /
  display-list / VCD / VAT / XF / BP / 16-stage TEV / PE / 640x528 EFB frontend with exact 1x
  reference software rendering and a dedicated-thread Vulkan 1.1+ hardware renderer using pure-Rust
  SPIR-V 1.3 shader generation (zero C/C++ shader compiler deps), 16-stage TEV ubershader +
  specialized pipeline cache, `1x` to `8x` internal resolution, FXAA, up to `16x` anisotropic
  filtering, `Bob`/`Blend`/`Weave` deinterlacing, MoltenVK portability, and zero-copy Unix
  `Screen::share` / Linux DMA-BUF presentation.
- **Macronix DSP (`gc-dsp`):** Low-level 16-bit DSP emulation using Dolphin's legal
  `free_dsp_rom` v0.4 as the default (`DspMode::Lle`), plus optional GameCube-only DSP HLE
  (ROM/INIT/Zelda/AX/CARD/GBA), ARAM DMA, AI 32/48 kHz DMA, and DTK `StreamADPCM`.
- **Bus, disc containers, and HLE IPL (`gc-bus`, `gc-dvd`, `gc-ipl`):** 486 MHz single-clock
  `Deadline` lazy scheduler, 24 MiB MEM1 + 16 MiB ARAM, PI/MI/VI (BT.601 YUV422 scanout), SI
  4-port GameCube controllers (independent analog L/R triggers + full-pull digital clicks +
  C-stick + rumble), EXI 16 MiB raw Memory Cards (Slot A/B), RVZ/WIA/ISO/GCM/CISO/GCZ/DOL/ELF
  disc/executable loaders with CC0-1.0 RVZ lossless padding reconstruction, and built-in HLE
  BS1/BS2 IPL with legal Apache-2.0 Droid Sans replacement fonts.
- **Apps and live core (`apps/gcemu`, `apps/gcemu-core`, `apps/gcemu-dev`, `apps/gcemu-lab`):**
  Standalone `Pace::Own` live core app with brand-free logo and indigo GameCube controller SVG
  and layout TOML, pure `forge-c` v0.2 shared library exporting 39 `emuforge_*` symbols, headless
  developer CLI, and `forge-lab` unattended compatibility runner.

### Known limitations

- Native `gc-jit` optimization passes (multi-instruction idle wait-loop fast-forwarding and
  additional native opcode coverage) are in progress.
- Remote CI workflows and upstream `emuforge/forge` integration (migrating out of the isolated
  local `../gcemu-forge` checkout) remain pending prior to launch.

See [Using gcemu](using.md), [Status](status.md), [Features](features.md),
[Architecture](architecture.md), [Savestates](savestates.md), [Development](development.md),
[Releasing](releasing.md), and [Roadmap](../ROADMAP.md).
