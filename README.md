<p align="center">
  <img src="assets/logo/gcemu-text.svg" alt="gcemu" width="420">
</p>

A Nintendo GameCube emulator in Rust, part of [emuforge](https://emuforge.org).

> **Alpha release (`0.1.0`):** `gcemu` is an alpha baseline under active development. Features,
> performance, and game compatibility continue to improve rapidly.

## Ways to run gcemu

- **Standalone app (`gcemu`):** Native desktop and mobile builds for Linux (`x86_64`, `arm64`,
  glibc and musl), macOS (Apple Silicon with bundled MoltenVK), iOS (`arm64` `.ipa` with bundled
  MoltenVK), Windows (`x86_64`), and Android (`arm64-v8a`), featuring `forge-app`'s shared
  mini-frontend in-game pause menu (16 languages with OS locale detection, DPI-aware landscape
  and portrait layouts, savestate slot cards with thumbnails, and mouse, keyboard, gamepad, and
  touch navigation).
- **[emuforge frontend](https://emuforge.org/frontend/):** Multi-system desktop and mobile app
  that downloads SHA-256-verified `forge-c` cores on demand and shares Slot A/B memory cards and
  savestates with standalone builds.
- **[emuserver](https://emuforge.org/server/):** Self-hosted library server that streams GameCube
  games from your server to any web browser (with Linux DMA-BUF zero-copy hardware encoding),
  pairs with the `emuforge` app for native playback, streams disc images on demand, and syncs
  saves and savestates across devices.
- **No WebAssembly build:** `gcemu` is a native Vulkan 1.1+ and JIT live core with no WebAssembly
  (`wasmemu`) build; browser play is provided through `emuserver` streaming.

## Links

- **Documentation:** <https://emuforge.org/emulators/gcemu/docs/>
- **What games do on it:** <https://emuforge.org/emulators/gcemu/compatibility/>
- **Status:** [docs/status.md](docs/status.md)
- **Releases:** [docs/releases.md](docs/releases.md)
- **Roadmap:** [ROADMAP.md](ROADMAP.md)
- **To help,** with an agent or without, start from the
  [harness](https://github.com/emuforge/harness).

gcemu builds on the work of the Dolphin Emulator Project and others, which
[ATTRIBUTION.md](ATTRIBUTION.md) credits. You need your own games. None are here, and please do
not ask for any.

GPL-3.0-or-later (`COPYING`).
