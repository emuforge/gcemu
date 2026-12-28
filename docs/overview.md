# Nintendo GameCube games, in pure Rust

gcemu emulates the Nintendo GameCube from disc images (`.rvz`, `.wia`, `.iso`, `.gcm`, `.ciso`,
`.gcz`) and standalone `.dol` / `.elf` executables. It is a work in progress and is not considered
stable yet: [Status](status.md) says what is implemented and what is still in progress.

**There is no proprietary IPL or DSP ROM to supply.** gcemu includes its own built-in HLE IPL
boot sequence (`gc-ipl`), legal Apache-2.0 Droid Sans replacement Shift-JIS and Windows-1252
fonts, and Dolphin's legal `free_dsp_rom` v0.4 for low-level Macronix DSP emulation, so your own
game is the only file it needs ([HLE IPL](hw/ipl.md), [DSP](hw/dsp.md)).

## Where it comes from

gcemu is a GameCube-only Rust port informed by the GameCube subsystems of the
[Dolphin Emulator Project](https://github.com/dolphin-emu/dolphin) (pinned at commit
`53f2f92cea5b38fb5cc3308a9a1c13ad04842ecf`, `GPL-2.0-or-later`), licensed under
`GPL-3.0-or-later`. Wii, Triforce, per-game INI hacks, cheats, UI, and non-Vulkan graphics
backends are deliberately excluded so the core emulates GameCube hardware cleanly without
per-game workarounds. [Attribution](../ATTRIBUTION.md) lists every upstream source, copyright
holder, and license.

It builds on emuforge's shared `forge` libraries (`forge-app`, `forge-c`, `forge-state`,
`forge-lab`, `forge-jit-memory`, and `forge-firmware`), hosted in an isolated local checkout
(`../gcemu-forge`) during initial bring-up.

If somebody is missing or something is wrong in our attribution, please say so: that comes first.

## What we built

- **Full GameCube-only hardware core on a single 486 MHz time base:** Gekko PowerPC 750CXe
  interpreter with Paired Singles, BAT/page MMU, 16 KiB Locked L1 + DMA, and 128-byte Write
  Gather Pipe (`gc-cpu`), paired with native `x86_64` (+ SSE2) and `AArch64` (+ 128-bit NEON)
  dynamic recompilers (`gc-jit`); Flipper GX exact 1x software renderer (`gc-gx`) and
  dedicated-thread Vulkan 1.1+ hardware renderer (`gc-gx-vk`, pure-Rust SPIR-V 1.3 shaders with
  16-stage TEV ubershader + specialized cache, 1x to 8x EFB scaling, FXAA, up to 16x anisotropic
  filtering, MoltenVK portability, and zero-copy Unix `Screen::share` / Linux DMA-BUF
  presentation); Macronix 16-bit DSP LLE with legal `free_dsp_rom` v0.4 as the default plus
  optional GC-only DSP HLE (`gc-dsp`); 486 MHz `Deadline` lazy-catch-up bus (`gc-bus`) with 24
  MiB MEM1, 16 MiB ARAM, PI/MI/VI/SI/EXI/AI, 4-port GameCube controllers (independent analog L/R
  triggers + full-pull digital clicks + C-stick + rumble), and 16 MiB Slot A/B Memory Cards;
  pure-Rust RVZ/WIA/ISO/GCM/CISO/GCZ/DOL/ELF reader (`gc-dvd`); and built-in HLE IPL (`gc-ipl`)
  ([Architecture](architecture.md), [Status](status.md), [Performance](performance.md)).
- **Standalone app, `forge-c` v0.6 live core, dev runner, and lab:** `apps/gcemu` (`Pace::Own`
  live core with brand-free logo, indigo GameCube controller SVG/layout, 16 flat settings,
  ten versioned savestate slots, and external Slot A/B memory cards preserved across savestates),
  `apps/gcemu-core` (dual-export `forge-c` v0.6 + `libretro` shared library exporting 39 `emuforge_*` and 25 `retro_*` symbols),
  `apps/gcemu-dev`, and `apps/gcemu-lab` ([Using gcemu](using.md), [Savestates](savestates.md),
  [Development](development.md)).
