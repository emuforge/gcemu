# Nintendo GameCube games, in pure Rust

gcemu emulates the Nintendo GameCube from disc images (`.rvz`, `.wia`, `.iso`, `.gcm`, `.ciso`,
`.gcz`) and standalone `.dol` / `.elf` executables. It is a work in progress and is not considered
stable yet: [Status](status.md) says what is implemented and what is still in progress.

**There is no proprietary BIOS, IPL, or DSP ROM to supply.** gcemu includes its own HLE IPL boot
sequence (`gc-ipl`), legal replacement Shift-JIS and ANSI fonts (Droid Sans under `Apache-2.0`),
and Dolphin's legal `free_dsp_rom` v0.4 for low-level Macronix DSP emulation, so your own game is
the only file it needs.

## Where it comes from

gcemu is a GameCube-only Rust port informed by the GameCube subsystems of the
[Dolphin Emulator Project](https://github.com/dolphin-emu/dolphin) (pinned at commit
`53f2f92cea5b38fb5cc3308a9a1c13ad04842ecf`, `GPL-2.0-or-later`), licensed under
`GPL-3.0-or-later`. Wii, Triforce, per-game INI hacks, cheats, UI, and non-Vulkan graphics
backends are deliberately excluded so the core stays focused strictly on GameCube hardware.
[Attribution](../ATTRIBUTION.md) lists every upstream source, copyright holder, and license.

It builds on emuforge's shared `forge` libraries (`forge-app`, `forge-c`, `forge-state`,
`forge-lab`, `forge-jit-memory`, `forge-firmware`, and `forge-menu`), hosted in an isolated local
copy (`../gcemu-forge`) during initial bring-up.

If somebody is missing or something is wrong in our attribution, please say so: that comes first.

## What we are building

- **Accurate GameCube-only hardware core:** Gekko PowerPC 750CXe CPU with paired singles, BAT and
  page MMU, locked L1 cache, and write gather pipe (`gc-cpu`), paired with native `x86_64` and
  `AArch64` (+ NEON) dynamic recompilers (`gc-jit`); Flipper GX exact 1x software renderer
  (`gc-gx`) and dedicated-thread Vulkan 1.1+ hardware renderer (`gc-gx-vk`, 1x to 8x EFB scale,
  FXAA, 2x to 16x anisotropic filtering, MoltenVK portability, and zero-copy Unix `Screen::share`
  and dmabuf presentation); Macronix DSP LLE with `free_dsp_rom` v0.4 as the default plus optional
  DSP HLE (`gc-dsp`); unified single-clock `Deadline` bus (`gc-bus`) covering MEM1, ARAM, PI, MI,
  VI, SI (4-port GameCube controllers with analog L/R triggers, digital full-press clicks,
  C-stick, and rumble), EXI (SRAM, RTC, and 16 MiB Slot A/B memory cards), and AI; RVZ/WIA/ISO/GCM
  disc reader (`gc-dvd`); and built-in HLE IPL (`gc-ipl`).
- **Standard emuforge apps and live-core interface:** standalone app (`apps/gcemu`), `forge-c`
  v0.2 live core (`apps/gcemu-core`), headless developer CLI (`apps/gcemu-dev`), and compatibility
  lab (`apps/gcemu-lab`).
