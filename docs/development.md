# Development

You need the Rust toolchain pinned in `rust-toolchain.toml`. During bring-up, `Cargo.toml`
references the isolated local `forge` checkout at `../gcemu-forge` (leaving `../forge` untouched).

```text
cargo build --release
cargo test --workspace
tools/check.sh          # format, clippy, tests, licenses, markdown
tools/check.sh clippy   # run one part: format, clippy, tests, licenses, or markdown
```

`tools/check.sh` uses `cargo-deny` and `forge-docs`:

```text
cargo install --locked cargo-deny
cargo install --locked --git https://github.com/emuforge/forge forge-docs
```

## Playing and building the `forge-c` live core

Build and run the standalone app (`apps/gcemu`):

```text
cargo run --release -p gcemu -- path/to/game.rvz
```

Build the pure `forge-c` v0.2 live core shared library (`apps/gcemu-core`, outputting
`target/release/libgcemu_core.so`, `libgcemu_core.dylib`, or `gcemu_core.dll`):

```text
cargo build --release -p gcemu-core
```

See [Using gcemu](using.md) for all standalone CLI options, controls, and settings, and
[Performance](performance.md) for verified headless benchmarks and optimization passes.

## Headless developer runner (`gcemu-dev`)

`apps/gcemu-dev` runs `gc-core` headless on GameCube disc images (`.rvz`, `.wia`, `.iso`, `.gcm`,
`.ciso`, `.gcz`) or standalone `.dol` / `.elf` binaries.

```text
gcemu-dev [info|run|verify] <game_path> [options]
```

Subcommands:

- `info <game_path>`: prints canonical title identity (Game ID, region, title, disc/revision,
  format) without booting.
- `run <game_path>` (default if no subcommand is given): boots via HLE BS2 / Apploader (or loads
  the DOL/ELF directly) and steps `--frames N` frames.
- `verify <game_path>`: runs with `--state-roundtrip` enabled by default, saving and reloading
  state halfway through the run and asserting non-failing restoration.

Implemented flags:

| Flag | Values / Effect |
|---|---|
| `--frames N` | Number of frames to step (default: `10`) |
| `--cpu auto\|jit\|interpreter` | CPU execution backend (default: `auto`) |
| `--dsp lle\|hle` | Macronix DSP backend (`lle` default with `free_dsp_rom` v0.4, or `hle`) |
| `--gpu auto\|vulkan\|software` | Flipper GX backend (default: `auto`) |
| `--scale 1..8` | Internal Vulkan EFB resolution scale (default: `1`) |
| `--fxaa` | Enable FXAA post-process anti-aliasing |
| `--anisotropy 1\|2\|4\|8\|16` | Anisotropic texture filtering level (default: `1`) |
| `--filter native\|bilinear\|nearest` | Texture filtering override (default: `native`) |
| `--deinterlace bob\|blend\|weave` | Interlaced XFB deinterlacing mode (default: `bob`) |
| `--disc-speed console\|fast` | Optical drive timing mode (default: `console`) |
| `--cache-dir DIR` | Directory for Vulkan `vk-pipeline-cache.bin` persistence |
| `--check-jit` | Run interpreter lockstep differential check against `gc-jit` |
| `--dump-frame PATH` | Write the final RGBA8 framebuffer as `.png` or `.ppm` |
| `--trace` | Print per-frame CPU/VI/GX/DSP/DI telemetry |
| `--osreport` | Print Apploader and EXI UART `OSReport` lines |
| `--state-roundtrip` | Save and reload `forge-state` mid-run and verify integrity |
| `--json` | Emit machine-readable JSON summary |

`apps/gcemu-dev` also declares an opt-in `firmware` Cargo feature (`--features firmware`, off by
default) pulling in `forge-firmware` for future local IPL boundary work; it is never enabled on
core crates, standard builds, or CI.

## Compatibility lab (`gcemu-lab`)

`apps/gcemu-lab` is the unattended batch runner and interactive session server built on
`forge-lab` and `gc-core`. It opens every game strictly read-only, runs hardware-accurate base
settings (`Interpreter`, `Software`, `Lle`, `Console`, `1x`, zero extras), isolates each title in
a per-title subprocess with timeout, refuses titles on `forge_lab::data::BLOCKED`, and refuses
`pack` on `-dirty` working trees.

```text
gcemu-lab identify GAME|FOLDER...
gcemu-lab sweep GAME|FOLDER... [--jobs N] [--seconds N] [--again OUTCOME] [--out DIR]
gcemu-lab summary [--out DIR]
gcemu-lab pack FOLDER --database DIR [--out DIR]
gcemu-lab serve GAME [--out DIR]
gcemu-lab ask SOCKET COMMAND...
gcemu-lab reload GAME [--seconds N] [--frames N]
```

`OUTCOME` is one of `running`, `relaunched`, `exited`, `fatal`, `boot-error`, `crashed`, `hung`.
`DIR` defaults to `local/lab` (`local/lab/serve` for `serve`).

## External hardware test suite reference

`dolphin-emu/hwtests` (pinned reference commit `f28077b139eec18967f60db6ce1e15b182dfeac0`,
`GPL-2.0`) is kept outside the repository strictly as an external behavioral reference and
hardware test suite (see [`ATTRIBUTION.md`](../ATTRIBUTION.md)). No code from `hwtests` is
copied into `gcemu`.

## Documentation

All pages are Markdown under `docs/`. Validate structure, links, and formatting with:

```text
forge-docs check .
```
