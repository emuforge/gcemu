# gcemu

A Nintendo GameCube emulator core in Rust, part of [emuforge](https://emuforge.org). These pages
are built from the `docs/` folder of the repository at `main`. Per-game test results belong in
the compatibility database, never here.

## Using and building

- **[Status](status.md)**: what subsystems and apps are implemented, commandments remaining, and
  known gaps.
- **[Features](features.md)**: emuforge base features, console hardware coverage, and optional
  extras.

## Design

- **[Architecture](architecture.md)**: crate DAG, 486 MHz single-clock time base, lazy catch-up
  scheduler, Vulkan render-thread design, and JIT plan.

## Hardware and formats

- **[The hardware](hw/README.md)**: a page for each major part of the GameCube and its formats.

License: `GPL-3.0-or-later`. Full credits are in [Attribution](../ATTRIBUTION.md).
