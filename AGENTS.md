# gcemu: rules for agents and humans

gcemu is a GameCube-only emulator core in Rust, part of
[emuforge](https://emuforge.org). Start from the
[harness](https://github.com/emuforge/harness):
[the ten commandments](https://github.com/emuforge/harness/blob/main/guides/commandments.md),
the [spec](https://github.com/emuforge/harness/blob/main/guides/spec.md),
the [rules](https://github.com/emuforge/harness/blob/main/guides/rules.md),
[porting](https://github.com/emuforge/harness/blob/main/guides/porting.md), and
[cores and front ends](https://github.com/emuforge/harness/blob/main/guides/frontends.md)
all hold here. MUST, SHOULD and MAY are used as in RFC 2119.

- `docs/status.md` says what works, `docs/features.md` which features there are,
  `docs/using.md` how to run and configure it, `docs/releasing.md` what CI builds,
  `docs/savestates.md` the savestate layout, `docs/releases.md` the release notes
  for every version tag, and `ROADMAP.md` what comes next. Keep all of `docs/`
  (including `overview.md`, `architecture.md`, `performance.md`, and `hw/*.md`) in
  sync with the code in the same piece of work (no HTML, no em dashes, no per-game
  compatibility counts, verified with `forge-docs check .`), and update
  `docs/releases.md` on `main` before cutting any release
  ([documentation](https://github.com/emuforge/harness/blob/main/guides/documentation.md)).
- `ATTRIBUTION.md` names what this derives from. Nothing is ported before its
  license is checked and it is credited there. The base is source code and a test,
  and its project is not contacted.

## Scope & License

- **GameCube only.** Wii (`IOS`, `MEM2`, `Hollywood`, `Wiimote`, `AXWii`), Triforce, and
  non-GameCube hardware are strictly out of scope.
- **License:** `GPL-3.0-or-later` (`COPYING`). Every ported file or algorithm MUST come from a
  license-checked source credited in `ATTRIBUTION.md`. NEVER copy code from `GPL-2.0`-only files
  (such as `dolphin-emu/hwtests` or `TAP_Win32.h`) or any Nintendo proprietary binary.
- **Zero per-game hacks.** Commandment 7 is absolute: never inspect a game ID to apply timing,
  graphics, or memory workarounds. Emulate GameCube hardware accurately.
- **Shared forge dependency:** `Cargo.toml` pins upstream `emuforge/forge` at a specific commit.
  What knows no console and the next emulator needs belongs in `emuforge/forge` or the harness in
  the same piece of work, not duplicated here.

## Code

- Every crate has `#![forbid(unsafe_code)]`, except the named crates that require `unsafe`:
  - `gc-jit` (Gekko executable code emission, fastmem signal/VEH handling, and W^X / `MAP_JIT`
    via `forge-jit-memory`)
  - `gc-dsp-jit` (Macronix DSP executable code emission via `forge-jit-memory`)
  - `gc-gx-vk` (Vulkan 1.1+ FFI via `ash`)
  - `apps/gcemu` (Android `activity` entry point on `target_os = "android"` only; all other
    targets enforce `#![forbid(unsafe_code)]`)
  - `apps/gcemu-core` (`forge_c::export!` and `forge_libretro::export!` C FFI entry points and
    FFI tests).
  Every `unsafe` block MUST carry a `// SAFETY:` comment (`undocumented_unsafe_blocks = "deny"`).
- `crates/gc-core` is a pure library with no window, sound device, gamepad, or front-end code.
  A game can be unloaded and another loaded, and several cores can run at once.
- **Single-clock lazy catch-up:** All subsystems run on the 486 MHz Gekko `Cycle` time base via
  `gc_types::sched::{Timed, Deadline}`.
- **DSP default:** High-level GameCube DSP ucode emulation (`DspMode::Hle`) is the default, with
  hardware-accurate Macronix DSP LLE (`DspMode::Lle` with legal `free_dsp_rom` v0.4, accelerated
  by `gc-dsp-jit`) selectable as a core setting.
- **Settings:** One flat list in `apps/gcemu`, ordered most-used to least-used, with no
  "Advanced" submenus.
- **Built-in IPL and ROMs:** No Nintendo BIOS, IPL, font ROM, or DSP ROM is needed, shipped, or
  used in tests. Built-in replacements (`gc-ipl`, legal Droid Sans fonts, `free_dsp_rom` v0.4)
  are part of the core.
- **Savestates:** Versioned `forge-state` sections with pinned shape-hash tests. From the first
  stable release onward, layout changes bump the section version while keeping readers for older
  versions. External Memory Cards (`cards/slot_a.sav`, `cards/slot_b.sav`) are never overwritten
  by loading a savestate.
- `//!` on every module and `///` on every public item. Never use em dashes (U+2014).

## Parallel Ownership Rules

- `gc-types` is the frozen cross-crate contract. Do not modify `gc-types` unilaterally while
  parallel subsystem crates are being built.
- Each subsystem worker owns strictly its assigned crate (`crates/gc-<part>/`) and its matching
  documentation page (`docs/hw/<part>.md`).

## Tests

- Name tests as a sentence that must be true. A fix carries a test that fails without it.
- Verify hardware accuracy with unit tests, `lazy_matches_stepped`, JIT `--check-jit`
  differential tests, and clean-room bare-metal `.dol` tests (`tools/hwtests/` via
  `gcemu-dev hwtest`).
- A test that needs a person's own game passes, with a printed note, when it is not present.

## Working

- Commit each logical, verified milestone as it is built. Never squash milestone commits.
- `tools/check.sh` (`format`, `clippy`, `tests`, `bins`, `licenses`, `markdown`) MUST pass
  before every push. Say which checks ran, and which did not.
- Documentation and comments describe what is there, without diaries. No comparison with other
  projects.
- Never add `Co-authored-by:` or AI attribution lines to commits. Never push without explicit
  owner instruction.
