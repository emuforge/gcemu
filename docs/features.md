# Features

gcemu implements the
[base](https://github.com/emuforge/harness/blob/main/guides/commandments.md#the-base) that every
emuforge core has, and emulates Nintendo GameCube hardware only. **State** is *done*, *started*,
*planned*, or *not for this console* with the reason.

gcemu is a **live core** (`Pace::Own`, matching `ps2emu` and `xbemu`): it has no replay standard,
so rewind, fast-forward, and deterministic movie tests are not in its base, and it exports
`forge-c` v0.2 from `apps/gcemu-core`.

## The base

| Feature | State |
|---|---|
| Standard wrapping: standalone (`apps/gcemu`), `--core`, `--control`, and `forge-c` v0.2 (`apps/gcemu-core`) | planned |
| libretro | planned, through forge's live-core adapter (no libretro dual-export; live core uses `forge-c`) |
| WebAssembly | not for this console: live core requiring Vulkan 1.1+ and native JITs |
| Game loading straight from file on the command line (`.rvz`, `.wia`, `.iso`, `.gcm`, `.ciso`, `.gcz`, `.dol`, `.elf`) and base CLI flags | planned |
| Shared `forge-menu` overlay: pause, savestates, controls, flat settings, reset, and quit | planned |
| Window and fullscreen, aspect ratio (`4:3`, `Console`, `Stretch`, `16:9`), integer scaling, VSync, on-screen FPS, screenshots | planned |
| Sound output (32/48 kHz stereo) and volume | planned |
| Up to four GameCube controllers (hot-plugged, Main Stick, C-Stick, analog L/R triggers + digital full-press clicks, rumble) and keyboard | planned |
| Standard emuforge button mapping with full remapping and embedded GC controller SVG/layout | planned |
| Console saves: external 16 MiB (2043-block) Memory Cards in Slot A and Slot B (`cards/slot_a.sav`, `cards/slot_b.sav`), preserved across savestates | planned |
| Ten savestate slots per game with thumbnails and `--state` startup (`forge-state` versioned sections) | planned |
| Flat settings ordered most-used to least-used, kept between runs, applied live where hardware allows | planned |
| Rewind and fast forward | not for this console: a live core has no replay standard |
| 3D picture options: Renderer (`Automatic`, `Vulkan`, `Software`), Internal resolution (`1x` to `8x`), FXAA anti-aliasing, Anisotropic filtering (`Off`, `2x` to `16x`) | planned |
| Console display/system options: Progressive scan (480p Digital AV flag), PAL60 (EuRGB60), Region (`Auto`, `NTSC-U`, `NTSC-J`, `PAL`), System language (SRAM) | planned |
| Disc drive speed (`Console`, `Fast`) and multi-disc swapping | planned |
| CPU engine (`Automatic`, `JIT`, `Interpreter`) and `--cpu` | planned |
| Audio DSP mode (`LLE`, `HLE`, default `LLE` with legal `free_dsp_rom` v0.4) | planned |
| Rumble, with setting to disable (pauses while menu is open) | planned |
| Host performance profile hold (Linux) | planned |
| Widescreen setting of the console's own | not for this console: GameCube has no system-wide widescreen flag; games that support 16:9 expose it in-game |

## The console's hardware

| Hardware | State |
|---|---|
| Disc images: `.rvz` (Zstd + lossless RVZ packing), `.wia`, `.iso`, `.gcm`, `.ciso`, `.gcz`, and standalone `.dol` / `.elf` | planned |
| Gekko CPU (PowerPC 750CXe, 486 MHz): integer, FPU, Paired Singles (`ps_*`, `psq_*` + GQR0-7), BAT + Segment/Page MMU, Locked L1 cache + DMA, Write Gather Pipe, exceptions, DEC/TB | planned |
| Native `x86_64` and `AArch64` (+ NEON) Gekko JIT (`gc-jit`) on `forge-jit-memory` | planned |
| Unified 24 MiB MEM1 + 16 MiB ARAM bus, PI, MI, VI (NTSC 480i/480p, PAL 576i/PAL60 YUV422 scanout), SI, EXI, AI, and DI | planned |
| Flipper GX (CP FIFO, XF transform/lighting/texgen, BP 16-stage TEV combiner, PE 640x528 EFB, EFB copies/readback): exact 1x software renderer (`gc-gx`) and Vulkan 1.1+ hardware renderer (`gc-gx-vk`) | planned |
| Macronix 16-bit DSP (81 MHz): hardware-accurate DSP LLE with legal `free_dsp_rom` v0.4 (default) plus optional DSP HLE (GC AX, Zelda, Card, Init, GBA ucodes), ARAM DMA, and AI streaming | planned |
| Built-in HLE IPL (`gc-ipl`): BS1/BS2 boot, `OSLowMem`, Apploader/DOL loading, SRAM/RTC init, and legal Droid Sans replacement Shift-JIS/ANSI fonts | planned |
| Four-port GameCube controllers (buttons, Main Stick, C-Stick, analog L/R triggers with digital click, rumble) | planned |
| Slot A and Slot B 16 MiB raw flash Memory Cards | planned |

## Locked-in Options Placement (Owner Decision 2026-12-27)

Settings are one flat list ordered most-used to least-used (Commandment 5). Default-built extras
are compiled in by default, **disabled / authentic by default**, and carry zero measurable cost
when disabled.

| Candidate | Bucket | Standalone / `--core` | `forge-c` / Libretro | WebAssembly | Default / Notes |
|---|---|---|---|---|---|
| `gpu` (Renderer) | Core / Base | Yes | Yes | N/A | `Automatic` (`Vulkan`, `Software`). At reset. |
| `render_scale` (Internal resolution) | Core / Base | Yes | Yes | N/A | `1x` (`1x`, `2x`, `3x`, `4x`, `6x`, `8x`). Live. |
| `fxaa` (FXAA anti-aliasing) | Core / Base | Yes | Yes | N/A | `Off`. Live. |
| `anisotropy` (Anisotropic filtering) | Core / Base | Yes | Yes | N/A | `Off` (`2x`, `4x`, `8x`, `16x`). Live. |
| `progressive_scan` (Progressive scan 480p) | Core / Base | Yes | Yes | N/A | `On` (GC Digital AV + SRAM flag). At reset. |
| `pal60` (PAL60 60 Hz) | Core / Base | Yes | Yes | N/A | `On` (PAL EuRGB60 SRAM flag). At reset. |
| `region` (Console region) | Core / Base | Yes | Yes | N/A | `Auto` (`NTSC-U`, `NTSC-J`, `PAL`). At reset. |
| `language` (System language) | Core / Base | Yes | Yes | N/A | `English` (SRAM language byte). At reset. |
| `disc_speed` (Disc drive speed) | Core / Base | Yes | Yes | N/A | `Console` (`Console`, `Fast`). Live. |
| `cpu` (CPU execution engine) | Core / Base | Yes | Yes | N/A | `Automatic` (`JIT`, `Interpreter`). At reset. |
| `dsp` (Audio DSP mode) | Core / Base | Yes | Yes | N/A | `LLE` (`LLE` with `free_dsp_rom` v0.4, `HLE` optional). At reset. |
| `slot_a_card`, `slot_b_card` (Memory cards) | Core / Base | Yes (`Controls`) | Yes | N/A | Slot A `On`, Slot B `Off`. At reset. |
| `perf_profile` (Host performance profile) | Core / Base | Yes (Linux) | Host-owned | N/A | `On`. Live. |
| `deinterlace` (Interlaced XFB deinterlacing) | Default-Built Extra | Yes | Yes | N/A | `Bob` (`Bob`, `Blend`, `Weave`); zero cost when progressive. Live. |
| `texture_filter` (Texture filtering override) | Default-Built Extra | Yes | Yes | N/A | `Native` (`Native`, `Bilinear`, `Nearest`). Live. |
| `overscan` (VI border overscan crop) | Default-Built Extra | Yes | Yes | N/A | `Off` (`forge-extra-overscan`). Live. |
| Widescreen projection hack | Optional Extra | Plug-in | Plug-in / Skip | N/A | Out of core (no native console 16:9 flag). |
| HD texture packs | Optional Extra | Plug-in | Plug-in | N/A | Out of core (`extras/hd-textures`). |
| Post-process CRT / FSR shaders | Optional Extra | Plug-in | Skip in libretro | N/A | Out of core. |
| CPU clock override (over/underclock) | Optional Extra | Plug-in | Plug-in | N/A | Out of core (`forge-extra-speed`). |
| Action Replay / Gecko cheats | Optional Extra | Plug-in | Skip in libretro | N/A | Out of core. |
| Wii & Triforce subsystems/options | Excluded | No | No | No | GameCube-only emulator. |
| Per-game INI hacks & game-ID workarounds | Excluded | No | No | No | Violates Commandment 7. |
| Accuracy-breaking GPU/CPU speed hacks (skip EFB CPU access, EFB-to-texture-only, fast depth, VBI skip, unsafe dual-core races) | Excluded | No | No | No | Emulate hardware accurately; optimize without breaking accuracy. |
| Exotic USB/HID drivers & non-MVP peripherals (BBA, Modem, GBA Link, Bongos, Mic, Keyboard) | Excluded (MVP) | No | No | No | Gamepad-first core (Commandment 4). |
