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

## Scope & License

- **GameCube only.** Wii (`IOS`, `MEM2`, `Hollywood`, `Wiimote`, `AXWii`), Triforce, and
  non-GameCube hardware are strictly out of scope.
- **License:** `GPL-3.0-or-later` (`COPYING`). Every ported file or algorithm MUST come from a
  license-checked source credited in `ATTRIBUTION.md`. NEVER copy code from `GPL-2.0`-only files
  (such as `dolphin-emu/hwtests` or `TAP_Win32.h`) or any Nintendo proprietary binary.
- **Zero per-game hacks.** Commandment 7 is absolute: never inspect a game ID to apply timing,
  graphics, or memory workarounds. Emulate GameCube hardware accurately.
- **Isolated local forge:** During bring-up, `Cargo.toml` references the isolated local copy at
  `../gcemu-forge`. Never modify `../forge` directly.

## Code

- Every crate has `#![forbid(unsafe_code)]`, except the two named crates that require `unsafe`:
  - `gc-jit` (executable code emission and W^X / `MAP_JIT` via `forge-jit-memory`)
  - `gc-gx-vk` (Vulkan 1.1+ FFI via `ash`)
  - Android `activity` entry point in `apps/gcemu` (`#[unsafe(no_mangle)] android_main`).
  Every `unsafe` block MUST carry a `// SAFETY:` comment (`undocumented_unsafe_blocks = "deny"`).
- `crates/gc-core` is a pure library with no window, sound device, gamepad, or front-end code.
- **Single-clock lazy catch-up:** All subsystems run on the 486 MHz Gekko `Cycle` time base via
  `gc_types::sched::{Timed, Deadline}`.
- **DSP default:** High-level DSP ucode emulation (`DspMode::Hle`, matching Dolphin's default) is
  the default, with Macronix DSP LLE (`DspMode::Lle` with legal `free_dsp_rom` v0.4) selectable as
  a core setting.
- **Settings:** One flat list in `apps/gcemu`, ordered most-used to least-used, with no
  "Advanced" submenus.
- **Savestates:** Versioned `forge-state` sections with pinned shape-hash tests. External Memory
  Cards (`cards/slot_a.sav`, `cards/slot_b.sav`) are never overwritten by loading a savestate.
- `//!` on every module and `///` on every public item. Never use em dashes (U+2014).

## Parallel Ownership Rules

- `gc-types` is the frozen cross-crate contract. Do not modify `gc-types` unilaterally while
  parallel subsystem crates are being built.
- Each subsystem worker owns strictly its assigned crate (`crates/gc-<part>/`) and its matching
  documentation page (`docs/hw/<part>.md`).

## Working

- Commit each milestone once it builds and passes its tests. Never squash milestone commits.
- Run `tools/check.sh` before finishing any milestone.
- Never add `Co-authored-by:` or AI attribution lines to commits. Never push without explicit
  owner instruction.
