# gcemu

A Nintendo GameCube emulator core in Rust, part of [emuforge](https://emuforge.org). These pages
are built from the `docs/` folder of the repository at `main`. Per-game test results belong in
the compatibility database, never here.

## Using and building

- **[Using gcemu](using.md)**: running games, GameCube controls, flat settings, data directory,
  memory cards, and platform notes.
- **[Status](status.md)**: implemented subsystems and apps, commandments remaining, and known gaps.
- **[Features](features.md)**: emuforge base features, GameCube hardware coverage, and locked-in
  options placement.
- **[Development](development.md)**: building, `tools/check.sh`, `gcemu-dev`, and `gcemu-lab`.
- **[Releasing](releasing.md)**: local release builds, `forge-c` symbol verification, and planned
  CI release artifacts.
- **[Releases](releases.md)**: release notes for versioned releases.

## Design

- **[Architecture](architecture.md)**: crate DAG, 486 MHz single-clock time base, lazy catch-up
  scheduler, Vulkan render-thread design, and JIT plan.
- **[Performance](performance.md)**: verified `gc-jit`, `gc-dsp` LLE, and `gc-gx-vk` optimization
  passes and headless benchmark measurements.
- **[Savestates](savestates.md)**: versioned `forge-state` sections, pinned shape hashes, and
  external Slot A/B memory card rules.

## Hardware and formats

- **[The hardware](hw/README.md)**: a page for each major part of the GameCube, its formats, and
  our built-in HLE IPL.

License: `GPL-3.0-or-later`. Full credits are in [Attribution](../ATTRIBUTION.md).
