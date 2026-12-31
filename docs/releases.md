# Releases

Release notes for versioned releases of gcemu, newest first. Update this page on `main` with a
`## <version>` section before cutting a version tag with `./harness release gcemu <version>`.
Per-game test outcomes belong in the compatibility database, never here.

## 0.1.0 - Alpha baseline

First tagged alpha baseline release of gcemu, a Nintendo GameCube-only emulator in Rust under
`GPL-3.0-or-later`. gcemu emulates retail GameCube hardware with zero Wii, Triforce, or per-game
INI hacks, and requires no proprietary Nintendo IPL, font, or DSP ROM files: your own game is the
only file needed.

### Supported media and hardware

- **Disc images and executables:** `.rvz` (Zstd, Bzip2, LZMA, LZMA2, and Purge decompression with
  CC0-1.0 lossless padding reconstruction), `.wia`, `.iso`, `.gcm`, `.ciso`, `.gcz`, and
  standalone `.dol` / `.elf` binaries, all readable over `ReadAt` streaming with a bounded LRU
  chunk cache and sequential read-ahead (`gc-dvd`).
- **Gekko CPU (`gc-cpu`) and native `x86_64`/`AArch64` JIT (`gc-jit`):** Full PowerPC 750CXe
  interpreter paired with native `x86_64` (SSE2/FMA3/MOVBE) and `AArch64` (128-bit NEON, 4 KiB
  and 16 KiB Apple Silicon host-page SMC) dynamic recompilers on `forge-jit-memory` featuring
  Hardware Fastmem (`FastmemArena` + `SIGSEGV` backpatching + Windows software-fastmem fallback),
  SoA pre-baked host DTLB pointers and 2048-entry inline paged DTLB stubs, GPR/FPR `RegCache`,
  16 KiB bulk inline WGP staging, `BLR` hardware RSB, inline `mftb`/`rfi`/`sc`/`mtmsr`/`HID0`,
  direct C-ABI MMIO/Locked-L1 trampolines, and `--check-jit` differential verification.
- **Flipper GX software (`gc-gx`) and Vulkan 1.1+ (`gc-gx-vk`) renderers:** Full CP FIFO,
  display lists, VCD/VAT, XF, BP, 16-stage integer TEV, and 640x528 EFB frontend with exact 1x
  software rendering and a dedicated-thread Vulkan 1.1+ hardware renderer featuring pure-Rust
  SPIR-V 1.3 shaders (`spirv-val` validated), specialized SSA fragment and compact-varying vertex
  pipelines (`PixelShaderUid` + `VertexShaderUid` + `OpExecutionMode EarlyFragmentTests`), Hybrid
  Async Ubershaders with persistent `vk-pipeline-cache.bin`, direct image-to-image GPU
  EFB-to-Texture conversion shader (zero linear staging buffers), pipelined async EFB-to-RAM
  readbacks with coalesced layout transitions, 64x64 GPU EFB peek tile cache and `PE_BBOX`,
  smooth `show_after` frame publication with VI field parity tracking, `1x` to `8x` internal
  resolution scaling, FXAA, up to `16x` anisotropic filtering, `Bob`/`Blend`/`Weave`
  deinterlacing (including 1-pass Linux Bob scanout), Mali-G715 Valhall compatibility, MoltenVK
  portability with macOS `IOSurface` zero-copy, Android `AHardwareBuffer` + `SYNC_FD` zero-copy,
  and Linux `Screen::share` / DMA-BUF presentation.
- **Macronix DSP (`gc-dsp`) and native `x86_64`/`AArch64` DSP JIT (`gc-dsp-jit`):** Defaults to
  GameCube-only DSP HLE (`DspMode::Hle` covering ROM, INIT, Zelda, AX, CARD, and GBA ucodes),
  with hardware-accurate 16-bit Macronix DSP LLE (`DspMode::Lle` using Dolphin's legal
  `free_dsp_rom` v0.4) selectable in settings and accelerated by native `x86_64` and `AArch64`
  dynamic recompilers (118/125 main opcodes, all 25 extended opcodes, SR/WR-specialized block
  variants, self-looping `BLOOP`/`BLOOPI` burst kernels, and inline IFX callbacks), plus ARAM
  DMA, AI 32/48 kHz DMA, and DTK `StreamADPCM`.
- **Bus, controllers, memory cards, HLE IPL, and savestates (`gc-bus`, `gc-ipl`, `gc-core`):**
  486 MHz single-clock `Deadline` lazy catch-up scheduler, 24 MiB MEM1 + 16 MiB ARAM, PI/MI/VI
  (BT.601 YUV422 scanout with field parity), 4-port GameCube controllers (independent analog L/R
  triggers, full-pull digital clicks, C-stick, rumble), external 16 MiB Slot A and Slot B raw
  Memory Cards (`cards/slot_a.sav`, `cards/slot_b.sav`) preserved across savestates, built-in HLE
  BS1/BS2 IPL with legal Apache-2.0 Droid Sans Shift-JIS and Windows-1252 replacement fonts, and
  versioned `GCEM` v1 savestates (ten slots per title with thumbnails, portable between Software
  and Vulkan renderers).

### Shared menu, ecosystem, and published platforms

- **Standalone app with shared `forge-app` mini-frontend menu (`apps/gcemu`):** `Pace::Own` live
  core featuring `forge-app`'s in-game pause menu (16 languages with automatic OS locale
  detection, DPI-aware landscape and portrait layouts, savestate slot cards with thumbnails, and
  mouse, keyboard, gamepad, and touch navigation), 16 flat settings ordered most-used to
  least-used, multi-disc swapping, studio-lit brand-free indigo GameCube controller art and
  octagonal-stick touch layout, and Android ADPF performance hints (`forge_app::android_perf`).
- **emuforge ecosystem (`apps/gcemu-core`):** Dual-export `forge-c` v0.7 + `libretro` core
  library with zero-copy GPU frame handles and `ReadAt` disc streaming, downloadable on demand
  with SHA-256 verification by the [emuforge frontend](https://emuforge.org/frontend/) and usable
  with [emuserver](https://emuforge.org/server/) to stream GameCube games to any browser (with
  Linux DMA-BUF zero-copy encoding), pair with native apps, stream disc images on demand, and
  sync saves and savestates across devices.
- **Developer and lab tools (`apps/gcemu-dev`, `apps/gcemu-lab`):** Headless CLI runner with
  clean-room bare-metal `.dol` accuracy test suite (`tools/hwtests/`), `--check-jit`, `--profile`,
  and `forge-lab` sweep/serve/reload commands.
- **Published platforms (`.github/workflows/ci.yml`):**
  - **Linux (`x86_64`, `aarch64`; glibc and musl):** standalone AppImage and `.tar.gz`,
    `-core.zip` (`libgcemu_core.so`), `-lab.tar.gz`, and split debug symbols.
  - **macOS (`arm64`, Apple Silicon):** `gcemu.app` `.zip` with bundled `libMoltenVK.dylib` and
    `-core.zip` (`libgcemu_core.dylib`).
  - **iOS (`arm64`):** unsigned/ad-hoc `.ipa` with bundled `MoltenVK.framework` for sideloading
    and `-core.zip`.
  - **Windows (`x86_64`):** portable standalone `.zip` (`+crt-static` MSVC), `-core.zip`
    (`gcemu_core.dll`), and split debug symbols.
  - **Android (`arm64-v8a`):** signed `.apk` (`org.emuforge.gcemu`) and `-core.zip`
    (`libgcemu_core.so`).
  - **WebAssembly:** Not built (`gcemu` is a native Vulkan 1.1+ and JIT live core; browser play
    is available through `emuserver` streaming).

### Known limitations

- This is an alpha baseline release: hardware edge cases, GPU/JIT performance, and game
  compatibility remain under active development.
- Host Linux `perf_profile` hold is planned and not yet wired in `apps/gcemu`.
- Non-MVP GameCube peripherals (Broadband Adapter, Modem, Game Boy Advance link cable, DK Bongos,
  Microphone, and ASCII Keyboard) are not emulated.
- Standard iOS devices without JIT entitlements fall back to the Gekko and DSP interpreters.

See [Using gcemu](using.md), [Status](status.md), [Features](features.md),
[Architecture](architecture.md), [Performance](performance.md), [Savestates](savestates.md),
[How it was made](how-it-was-made.md), [Development](development.md), [Releasing](releasing.md),
[Roadmap](../ROADMAP.md), and the
[compatibility database](https://emuforge.org/emulators/gcemu/compatibility/).
