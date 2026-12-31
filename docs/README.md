# gcemu

A Nintendo GameCube emulator core in Rust, part of [emuforge](https://emuforge.org). These pages
are built from the `docs/` folder of the repository at `main`. Per-game test results belong in
the compatibility database, never here.

## Ways to run gcemu

- **Standalone app (`gcemu`):** Native builds for Linux (`x86_64`, `arm64`, glibc and musl),
  macOS (Apple Silicon with MoltenVK), iOS (`arm64` `.ipa` with MoltenVK), Windows (`x86_64`),
  and Android (`arm64-v8a`), using `forge-app`'s shared mini-frontend in-game pause menu (16
  languages with OS locale detection, DPI-aware landscape and portrait layouts, savestate slot
  cards with thumbnails, and mouse, keyboard, gamepad, and touch navigation).
- **[emuforge frontend](https://emuforge.org/frontend/):** Multi-system desktop and mobile app
  that downloads SHA-256-verified `forge-c` cores on demand and shares Slot A/B memory cards and
  savestates with standalone builds.
- **[emuserver](https://emuforge.org/server/):** Self-hosted library server that streams GameCube
  games from your server to any web browser (with Linux DMA-BUF zero-copy hardware encoding),
  pairs with the `emuforge` app for native playback, streams disc images on demand, and syncs
  saves and savestates across devices.
- **Browser play:** `gcemu` is a native Vulkan 1.1+ and JIT live core with no WebAssembly
  (`wasmemu`) build; browser play is served through `emuserver` streaming.

## Using and building

- **[Using gcemu](using.md)**: running games, ways to play across the emuforge ecosystem,
  GameCube controls, flat settings, data directory, memory cards, and platform notes.
- **[Status](status.md)**: implemented subsystems and apps, commandments remaining, and known gaps.
- **[Features](features.md)**: emuforge base features, GameCube hardware coverage, and locked-in
  options placement.
- **[Development](development.md)**: building, `tools/check.sh`, `gcemu-dev`, and `gcemu-lab`.
- **[Releasing](releasing.md)**: CI workflows, published release artifacts across platforms,
  provenance attestation verification, and local release builds.
- **[Releases](releases.md)**: release notes for versioned releases.

## Design

- **[Architecture](architecture.md)**: crate DAG, 486 MHz single-clock time base, lazy catch-up
  scheduler, Vulkan render-thread design, and native JIT architecture.
- **[Performance](performance.md)**: verified `gc-jit`, `gc-dsp` LLE, `gc-dsp-jit`, and
  `gc-gx-vk` optimization passes and headless benchmark measurements.
- **[Savestates](savestates.md)**: versioned `forge-state` sections, pinned shape hashes, and
  external Slot A/B memory card rules.
- **[How it was made](how-it-was-made.md)**: owner decisions, agent work, build order, and
  verification history.

## Hardware and formats

- **[The hardware](hw/README.md)**: a page for each major part of the GameCube, its formats, and
  our built-in HLE IPL.

License: `GPL-3.0-or-later`. Full credits are in [Attribution](../ATTRIBUTION.md).
