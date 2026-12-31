# Development

You need the Rust toolchain pinned in `rust-toolchain.toml`. Shared libraries are pinned to
upstream [emuforge/forge](https://github.com/emuforge/forge) in `Cargo.toml`.

```text
cargo build --release
cargo test --workspace
tools/check.sh          # format, clippy, tests, bins, licenses, markdown
tools/check.sh clippy   # run one part: format, clippy, tests, bins, licenses, or markdown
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

Build the dual-export `forge-c` v0.7 + `libretro` live core shared library (`apps/gcemu-core`,
outputting `target/release/libgcemu_core.so`, `libgcemu_core.dylib`, or `gcemu_core.dll`):

```text
cargo build --release -p gcemu-core
```

Cross-check Android (`arm64-v8a`) and build a local APK using the shared `forge` scripts (from a
harness checkout where `../forge` sits beside `gcemu`):

```text
ANDROID_HOME=~/Android/Sdk cargo ndk -t arm64-v8a -P 30 clippy -p gcemu -p gcemu-core --lib -- -D warnings
ANDROID_HOME=~/Android/Sdk ../forge/tools/android-apk.sh gcemu org.emuforge.gcemu gcemu target/android/gcemu.apk
```

On an Apple Silicon Mac with Homebrew `molten-vk`, build and sign a local `gcemu.app` bundle:

```text
ARCHS=arm64 MOLTENVK=brew ../forge/release/build-macos.sh . maclocal
```

See [Using gcemu](using.md) for all standalone CLI options, controls, and settings, and
[Performance](performance.md) for verified headless benchmarks and optimization passes.

## Headless developer runner (`gcemu-dev`)

`apps/gcemu-dev` runs `gc-core` headless on GameCube disc images (`.rvz`, `.wia`, `.iso`, `.gcm`,
`.ciso`, `.gcz`) or standalone `.dol` / `.elf` binaries.

```text
gcemu-dev [info|run|verify|hwtest] <game_or_dir_path> [options]
```

Subcommands:

- `info <game_path>`: prints canonical title identity (Game ID, region, title, disc/revision,
  format) without booting.
- `run <game_path>` (default if no subcommand is given): boots via HLE BS2 / Apploader (or loads
  the DOL/ELF directly) and steps `--frames N` frames.
- `verify <game_path>`: runs with `--state-roundtrip` enabled by default, saving and reloading
  state halfway through the run and asserting non-failing restoration.
- `hwtest <path|dir>`: runs a single bare-metal `.dol` / `.elf` hardware test or every `.dol` in a
  directory, drains EXI UART `OSReport` output per frame, checks pass/fail summary markers
  (`--expect-pass`, `--fail-pattern`), and exits non-zero if any test fails.

Implemented flags:

| Flag | Values / Effect |
|---|---|
| `--frames N` | Number of frames to step (default: `10`) |
| `--max-frames N` | Maximum frames to run per test in `hwtest` before timing out (default: `10`) |
| `--state PATH` | Load a `GCEM` v1 savestate before stepping frames |
| `--profile` | Print per-subsystem millisecond and counter breakdown (`cpu_jit`, `gx_fifo`, `dsp`, `scanout`, `vi_bus`, `di`) |
| `--cpu auto\|jit\|interpreter` | CPU execution backend (default: `auto`) |
| `--dsp lle\|hle` | Macronix DSP backend (`hle` default, or `lle` with `free_dsp_rom` v0.4) |
| `--gpu auto\|vulkan\|software` | Flipper GX backend (default: `auto`) |
| `--scale 1..8` | Internal Vulkan EFB resolution scale (default: `1`) |
| `--fxaa` | Enable FXAA post-process anti-aliasing |
| `--anisotropy 1\|2\|4\|8\|16` | Anisotropic texture filtering level (default: `1`) |
| `--filter native\|bilinear\|nearest` | Texture filtering override (default: `native`) |
| `--deinterlace bob\|blend\|weave` | Interlaced XFB deinterlacing mode (default: `bob`) |
| `--disc-speed console\|fast` | Optical drive timing mode (default: `console`) |
| `--cache-dir DIR` | Directory for Vulkan `vk-pipeline-cache.bin` persistence |
| `--expect-pass TEXT` | Substring required in `hwtest` EXI UART output (default checks `[SUMMARY] ... PASS`) |
| `--fail-pattern TEXT` | Substring that marks a `hwtest` run as failed |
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
`forge-lab` and `gc-core`. It opens every game strictly read-only, runs base settings
(`Automatic` CPU/GPU, `Hle` DSP, `Console` disc speed, `1x` scale, zero extras; `sweep` and
`serve` accept `--cpu`, `--gpu`, and `--dsp` overrides, while `reload` uses deterministic
`Interpreter`, `Software`, and `Lle`), isolates each title in a per-title subprocess with timeout,
refuses titles on `forge_lab::data::BLOCKED`, and refuses `pack` on `-dirty` working trees.

```text
gcemu-lab identify GAME|FOLDER...
gcemu-lab sweep GAME|FOLDER... [--jobs N] [--seconds N] [--again OUTCOME] [--out DIR] [--cpu auto|jit|interpreter] [--gpu auto|vulkan|software] [--dsp lle|hle]
gcemu-lab summary [--out DIR]
gcemu-lab pack FOLDER --database DIR [--out DIR]
gcemu-lab serve GAME [--out DIR] [--cpu auto|jit|interpreter] [--gpu auto|vulkan|software] [--dsp lle|hle]
gcemu-lab ask SOCKET COMMAND...
gcemu-lab reload GAME [--seconds N] [--frames N]
```

`OUTCOME` is one of `running`, `relaunched`, `exited`, `fatal`, `boot-error`, `crashed`, `hung`.
`DIR` defaults to `local/lab` (`local/lab/serve` for `serve`).

## Bare-metal hardware accuracy tests (`tools/hwtests`)

`tools/hwtests/` contains a clean-room (`GPL-3.0-or-later`) bare-metal GameCube `.dol` hardware
accuracy test suite compiled with stock host `clang --target=powerpc-none-eabi -mcpu=750` and
`ld.lld`, with zero dependency on `devkitPPC` or `libogc`. Tests report structured results over
EXI Ch0 Dev1 UART (`0x0080_0400`) covering Gekko FPU/`FPRF`/`NI`/2Sum FMA (`cpu_fpu_fprf.dol`),
Paired Singles + quantized `psq_*` (`cpu_paired_singles.dol`), integer/MMU/Locked L1 DMA
(`cpu_int_mmu.dol`), Flipper 11-bit TEV/compare/Konst/EFB peek-poke/`PE_BBOX` (`gx_tev_efb.dol`),
XF lighting/fog/indirect texturing/swap tables (`gx_lighting_fog_ind.dol`), and VI/EXI/SRAM/IPL
fonts/ARAM DMA/DSP LLE boot handshake (`bus_vi_exi_dsp.dol`).

Build and run the full suite across Software, Vulkan, and JIT lockstep:

```text
python3 tools/hwtests/build.py
target/release/gcemu-dev hwtest tools/hwtests/build --max-frames 3 --dsp lle --gpu vulkan
target/release/gcemu-dev hwtest tools/hwtests/build --max-frames 3 --dsp lle --cpu jit --gpu software --check-jit
```

`tools/hwtests/build/` is gitignored and rebuilt on demand.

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
