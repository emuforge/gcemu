# Nintendo GameCube games, in pure Rust

gcemu emulates the Nintendo GameCube from disc images (`.rvz`, `.wia`, `.iso`, `.gcm`, `.ciso`,
`.gcz`) and standalone `.dol` / `.elf` executables. It is an alpha emulator under active
development: [Status](status.md) says what is implemented and what is still in progress.

**There is no proprietary IPL or DSP ROM to supply.** gcemu includes its own built-in HLE IPL
boot sequence (`gc-ipl`), legal Apache-2.0 Droid Sans replacement Shift-JIS and Windows-1252
fonts, GameCube DSP HLE by default, and Dolphin's legal `free_dsp_rom` v0.4 for selectable
low-level Macronix DSP emulation, so your own game is the only file it needs
([HLE IPL](hw/ipl.md), [DSP](hw/dsp.md)).

## Where it comes from

gcemu is a GameCube-only Rust port informed by the GameCube subsystems of the
[Dolphin Emulator Project](https://github.com/dolphin-emu/dolphin) (pinned at commit
`53f2f92cea5b38fb5cc3308a9a1c13ad04842ecf`, `GPL-2.0-or-later`), licensed under
`GPL-3.0-or-later`. Wii, Triforce, per-game INI hacks, cheats, UI, and non-Vulkan graphics
backends are deliberately excluded so the core emulates GameCube hardware cleanly without
per-game workarounds. [Attribution](../ATTRIBUTION.md) lists every upstream source, copyright
holder, and license.

It builds on emuforge's shared `forge` libraries (`forge-app`, `forge-c`, `forge-disc`,
`forge-libretro`, `forge-state`, `forge-lab`, `forge-jit-memory`, and `forge-firmware`), pinned
directly to upstream [emuforge/forge](https://github.com/emuforge/forge).

If somebody is missing or something is wrong in our attribution, please say so: that comes first.

## What we added

- **Full GameCube-only hardware core on a single 486 MHz time base:** Gekko PowerPC 750CXe
  interpreter with Paired Singles, BAT/page MMU, 16 KiB Locked L1 + DMA, and 128-byte Write
  Gather Pipe (`gc-cpu`), paired with native `x86_64` (+ SSE2/FMA3/MOVBE) and `AArch64` (+
  128-bit NEON) dynamic recompilers (`gc-jit`); Flipper GX exact 1x software renderer (`gc-gx`)
  and dedicated-thread Vulkan 1.1+ hardware renderer (`gc-gx-vk`, pure-Rust SPIR-V 1.3 shaders
  with specialized pipelines + Hybrid Async Ubershaders, direct image-to-image EFB-to-Texture
  conversion shader, pipelined async EFB-to-RAM readbacks, smooth `show_after` frame publication
  with VI field parity, 1x to 8x EFB scaling, FXAA, up to 16x anisotropic filtering, MoltenVK
  portability, and zero-copy Linux `Screen::share`/DMA-BUF, macOS `IOSurface`, and Android
  `AHardwareBuffer` presentation); Macronix 16-bit DSP (`gc-dsp`) defaulting to GC-only DSP HLE
  with selectable hardware-accurate DSP LLE (`free_dsp_rom` v0.4) accelerated by native `x86_64`
  and `AArch64` dynamic recompilers (`gc-dsp-jit`); 486 MHz `Deadline` lazy-catch-up bus
  (`gc-bus`) with 24 MiB MEM1, 16 MiB ARAM, PI/MI/VI/SI/EXI/AI, 4-port GameCube controllers
  (independent analog L/R triggers + full-pull digital clicks + C-stick + rumble), and 16 MiB Slot
  A/B Memory Cards; pure-Rust RVZ/WIA/ISO/GCM/CISO/GCZ/DOL/ELF `ReadAt` streaming reader
  (`gc-dvd`); and built-in HLE IPL (`gc-ipl`)
  ([Architecture](architecture.md), [Status](status.md), [Performance](performance.md)).
- **Standalone app, `emuforge` frontend, `emuserver` streaming, and developer tools:**
  `apps/gcemu` (`Pace::Own` live core with `forge-app`'s shared mini-frontend in-game pause menu
  in 16 languages, indigo GameCube controller SVG/layout, 16 flat settings, ten versioned
  savestate slots, and external Slot A/B memory cards preserved across savestates),
  `apps/gcemu-core` (dual-export `forge-c` v0.7 + `libretro` shared library consumed by the
  [emuforge frontend](https://emuforge.org/frontend/) and [emuserver](https://emuforge.org/server/)
  for browser streaming and native pairing; there is no WebAssembly build for this native
  Vulkan/JIT core), `apps/gcemu-dev`, and `apps/gcemu-lab` ([Using gcemu](using.md),
  [Savestates](savestates.md), [Development](development.md)).
