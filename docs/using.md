# Using gcemu

How to run Nintendo GameCube disc images and executables, configure GameCube controls and
settings, manage Slot A/B memory cards and savestates, and use gcemu across supported platforms
and the emuforge ecosystem.

## Ways to run gcemu

- **Standalone app (`gcemu`):** Native desktop and mobile builds with `forge-app`'s shared
  mini-frontend in-game pause menu (16 languages with OS locale detection, DPI-aware landscape
  and portrait layouts, savestate slot cards with thumbnails, and mouse, keyboard, gamepad, and
  touch navigation).
- **[emuforge frontend](https://emuforge.org/frontend/):** Multi-system desktop and mobile app
  that downloads SHA-256-verified `forge-c` core packages (`libgcemu_core`) on demand and shares
  Slot A/B memory cards and savestates with standalone builds.
- **[emuserver](https://emuforge.org/server/):** Self-hosted library server that streams GameCube
  games from the server to any web browser (with Linux DMA-BUF zero-copy hardware encoding),
  pairs with the `emuforge` app for native playback, streams disc images on demand over `ReadAt`,
  and syncs saves and savestates across devices.
- **No WebAssembly (`wasmemu`) build:** Because `gcemu` is a native Vulkan 1.1+ and JIT live
  core, it is not built for WebAssembly. Browser play is provided through `emuserver` streaming.

## Starting a game

gcemu loads Nintendo GameCube media directly with no proprietary IPL or DSP ROM required
([HLE IPL](hw/ipl.md), [DSP](hw/dsp.md)):

| Format | Description |
|---|---|
| `.rvz` | Dolphin RVZ compressed GameCube disc image (Zstd/Bzip2/LZMA/LZMA2/Purge with lossless padding) |
| `.wia` | WIA compressed GameCube disc image |
| `.iso`, `.gcm` | Uncompressed 1.46 GB GameCube miniDVD image |
| `.ciso` | Compact ISO sparse GameCube disc image |
| `.gcz` | Zlib block-compressed GameCube disc image |
| `.dol` | Standalone GameCube DOL executable |
| `.elf` | Standalone 32-bit big-endian PowerPC ELF executable |

Running `gcemu` with no arguments opens the file picker. From the command line:

```text
gcemu [GAME] [options]
```

Options and `GAME` may appear in any order, and option values may also be written as
`--name=value`.

| Option | Effect |
|---|---|
| `--fullscreen` | Start in fullscreen and save the setting |
| `--volume N` | Set output volume (`0` to `100`) for this run |
| `--cpu NAME` | Choose the CPU backend for this run (`automatic`, `jit`, or `interpreter`) |
| `--state STATE` | Start from a savestate: a slot number (`0` to `9`) or a file path |
| `--data-dir DIR` | Override where saves, memory cards, savestates, screenshots, and settings live |
| `--log LEVEL` | Log verbosity: `off`, `error`, `warn`, `info` (default), `debug`, or `trace` |
| `--frames N` | Stop after `N` frames (for unattended runs) |
| `--screenshot-at N` | Save a screenshot after `N` frames |
| `--screenshot-dir DIR` | Override where screenshots are saved (default: `screenshots/` in the data directory) |
| `--env NAME=VALUE` | Set an environment variable before the core starts |
| `--play-record FILE` | Write a session record to `FILE` when the game exits |
| `--control[=PATH]` | Open the Unix control socket at `PATH` or `$XDG_RUNTIME_DIR/emuforge/gcemu-<pid>.sock` |
| `--core` | Run as a front-end core process controlled with JSON on stdin and stdout (takes no `GAME`, hides the menu) |
| `--install-desktop` | Install `gcemu.desktop` and the 256x256 PNG icon into `~/.local/share` on Linux |
| `--version`, `-V` | Print the version (and build commit when stamped) and exit |
| `--help`, `-h` | Print command-line usage and exit |

Exit codes: `0` exited normally, `1` game could not start, `2` invalid command line, `3` running
game stopped with an error.

## Controls

gcemu supports up to four hot-plugged GameCube controllers (ports 1 to 4) with octagonal Main
Stick and C-Stick axes, independent analog L/R triggers (`0..=255`) with separate full-pull
digital clicks (engaging at pressure `>= 240`), and rumble. The keyboard controls Player 1. Every
control can be remapped from the in-game menu (`Controls`) or edited in `controls.txt`.

### Hotkeys

Keyboard hotkeys work at any time, including while the menu is open. Gamepad chord hotkeys hold
`Hotkey Enable` (`Select` by default). All hotkeys can be customized in `hotkeys.txt`.

| Action | Keyboard | Gamepad default |
|---|---|---|
| Open / close menu | `F1` or `Escape` | `Guide`, `L3 + R3`, or `Select + West` |
| Save state to selected slot | `F2` | `Select + R1` |
| Load state from selected slot | `F4` | `Select + L1` |
| Previous / next savestate slot | `F6` / `F7` | `Select + D-Pad Left` / `Right` |
| Reset console | `F9` | `Select + North` |
| Toggle fullscreen | `F11`, `Alt+Enter`, or double-click | Unbound |
| Take screenshot | `F12` | `Select + R2` |
| Quit game | Menu -> `Quit` | `Select + Start` |

gcemu is a live core (`Pace::Own`) with no replay standard, so fast forward and rewind are not
active.

### Default GameCube controller mapping

| GameCube control | Control name | Standard gamepad | Keyboard (Player 1) | Analog |
|---|---|---|---|---|
| D-Pad Up / Down / Left / Right | `up`, `down`, `left`, `right` | D-Pad | Arrow keys | No |
| A | `a` | South (`south`) | `Z` | No |
| B | `b` | West (`west`) | `C` | No |
| X | `x` | East (`east`) | `X` | No |
| Y | `y` | North (`north`) | `V` | No |
| Z | `z` | R1 / RB (`r1`) | `2` | No |
| L Trigger (analog + click) | `l` | L2 / LT (`l2`) | `Q` | Yes |
| R Trigger (analog + click) | `r` | R2 / RT (`r2`) | `E` | Yes |
| Start / Pause | `start` | Start (`start`) | `Enter` | No |
| Control Stick X / Y | `stick_left`, `stick_right`, `stick_down`, `stick_up` | Left Stick (`left_x`, `left_y`) | `A`, `D`, `S`, `W` | Axis |
| C-Stick X / Y | `c_stick_left`, `c_stick_right`, `c_stick_down`, `c_stick_up` | Right Stick (`right_x`, `right_y`) | `J`, `L`, `K`, `I` | Axis |

## Settings

Settings are exposed as one flat list stored in `settings.txt` and edited from the in-game menu
(Memory Card Slot A and Slot B toggles appear at the top of the `Controls` page).

| Setting (`settings.txt`) | Menu label | Values | Default | Applies |
|---|---|---|---|---|
| `fullscreen` | Fullscreen | Off, On | Off | Live |
| `aspect` | Aspect | `4:3`, `Console`, `Stretch`, `16:9` | `4:3` | Live |
| `integer_scale` | Integer scaling | Off, On | Off | Live |
| `vsync` | VSync | Off, On | Off | Live |
| `show_fps` | Show FPS | Off, On | Off | Live |
| `volume` | Volume | `0%` to `100%` (step `5%`) | `100%` | Live |
| `rumble` | Rumble | Off, On | On | Live |
| `gpu` | Renderer | `Automatic`, `Vulkan`, `Software` | `Automatic` | At reset |
| `render_scale` | Internal resolution | `1x`, `2x`, `3x`, `4x`, `6x`, `8x` | `1x` | Live |
| `fxaa` | FXAA anti-aliasing | Off, On | Off | Live |
| `anisotropy` | Anisotropic filtering | `Off`, `2x`, `4x`, `8x`, `16x` | `Off` | Live |
| `texture_filter` | Texture filtering | `Native`, `Bilinear`, `Nearest` | `Native` | Live |
| `deinterlace` | Deinterlacing | `Bob`, `Blend`, `Weave` | `Bob` | Live |
| `overscan` | Overscan crop | Off, On | Off | Live |
| `progressive_scan` | Progressive scan (480p) | Off, On | On | At reset |
| `pal60` | PAL60 (60 Hz) | Off, On | On | At reset |
| `region` | Region | `Auto`, `NTSC-U`, `NTSC-J`, `PAL` | `Auto` | At reset |
| `language` | System language | `English`, `German`, `French`, `Spanish`, `Italian`, `Dutch` | `English` | At reset |
| `disc_speed` | Disc speed | `Console`, `Fast` | `Console` | Live |
| `cpu` | CPU | `Automatic`, `JIT`, `Interpreter` | `Automatic` | At reset |
| `dsp` | Audio DSP | `HLE`, `LLE` | `HLE` | At reset |
| `slot_a_card` | Memory card A | Off, On (in `Controls`) | On | At reset |
| `slot_b_card` | Memory card B | Off, On (in `Controls`) | Off | At reset |

Rumble pauses automatically while the in-game menu is open.

## Data directory and savestates

Default data directory per platform (override with `--data-dir DIR`):

| Platform | Default path |
|---|---|
| Linux | `$XDG_DATA_HOME/gcemu` (or `~/.local/share/gcemu`) |
| macOS | `~/Library/Application Support/gcemu` |
| Windows | `%APPDATA%\gcemu` |
| Android | `Android/data/org.emuforge.gcemu/files` |
| iOS | App container `Documents` directory |

```text
<data-dir>/
  settings.txt                  # flat app and GameCube settings
  controls.txt                  # GameCube controller gamepad and keyboard mappings
  hotkeys.txt                   # keyboard hotkeys and gamepad hotkey chords
  shaders/
    vk-pipeline-cache.bin       # persisted Vulkan pipeline cache
  cards/
    slot_a.sav                  # 16 MiB (2043-block) Memory Card in Slot A
    slot_b.sav                  # 16 MiB (2043-block) Memory Card in Slot B
  states/<title-id>/
    slot0.state .. slot9.state  # ten savestate slots per title
    slot0.bmp .. slot9.bmp      # preview picture per occupied slot
  screenshots/
    *.jpg                       # screenshots taken with F12 or --screenshot-at
```

**Memory cards are preserved across savestates.** `cards/slot_a.sav` and `cards/slot_b.sav` are
stored outside savestates so loading an older savestate never overwrites player game saves. See
[Savestates](savestates.md) for format details.

## Platform notes and `forge-c` live core

- **Linux (`x86_64`, `aarch64`; glibc and musl):** Native `x86_64` and `AArch64` Gekko (`gc-jit`)
  and Macronix DSP (`gc-dsp-jit`) JITs, Vulkan 1.1+ threaded Flipper GX rendering with zero-copy
  Unix `Screen::share` and Linux DMA-BUF presentation (including zero-copy encoding under
  `emuserver`), and automatic fallback to the exact 1x software GX renderer. Run
  `gcemu --install-desktop` to install the desktop entry and icon into `~/.local/share`.
- **macOS (`arm64`, Apple Silicon):** Packaged as `gcemu.app` with bundled `libMoltenVK.dylib`,
  `LSSupportsGameMode`, and `packaging/macos/gcemu.entitlements`
  (`com.apple.security.cs.allow-jit` for hardened-runtime signing). `gc-gx-vk` runs on MoltenVK
  with `VK_KHR_portability_enumeration`, `VK_KHR_portability_subset`, and zero-copy `IOSurface`
  sharing (`VK_EXT_metal_objects`). Native `AArch64` Gekko and DSP JITs run on `forge-jit-memory`
  with `MAP_JIT` and 16 KiB `mach_vm_remap` Hardware Fastmem.
- **iOS (`arm64`):** Packaged as an unsigned/ad-hoc `.ipa` (`org.emuforge.gcemu`) with bundled
  `MoltenVK.framework` for sideloading (AltStore, SideStore, Sideloadly, TrollStore, Feather),
  plus `-core.zip` for the iOS `emuforge` app. Standard iOS devices without JIT entitlements fall
  back cleanly to the Gekko and DSP interpreters.
- **Android (`arm64-v8a`):** Packaged as `org.emuforge.gcemu` (`ForgeActivity` NativeActivity)
  with an adaptive indigo launcher icon (`packaging/android/`), built-in `"gc"` octagonal-stick
  touch controls, Android ADPF performance hints (`forge_app::android_perf`), Vulkan 1.1+
  rendering with `AHardwareBuffer` + `SYNC_FD` zero-copy presentation, and native `AArch64`
  Gekko and DSP JITs on dual-mapped `memfd` code memory and 4 KiB Hardware Fastmem.
- **Windows (`x86_64`):** Portable standalone zip linked with static MSVC CRT (`+crt-static`),
  native Win64 `gc-jit` and `gc-dsp-jit` (with masked software-fastmem fallback), and Vulkan
  1.1+ rendering with automatic software fallback.
- **`forge-c` v0.7 + `libretro` live core (`apps/gcemu-core`):** Dual-export shared library
  (`libgcemu_core.so`, `libgcemu_core.dylib`, or `gcemu_core.dll`) exporting `emuforge_*` and
  `retro_*` symbols with zero-copy GPU frame handles, `ReadAt` disc streaming, embedded indigo
  GameCube controller SVG, 20-control octagonal-stick layout TOML, icon PNG, and canonical
  `emuforge_identify`.
