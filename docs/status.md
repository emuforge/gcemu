# Status

What works today, and what does not. [Roadmap](../ROADMAP.md) says what comes next. What games do
on gcemu belongs in its compatibility database on emuforge.org, and never here.

## The console

Every part has its crate, its shared interfaces (`gc-types`), and its own `docs/hw/` page as it
is implemented ([Architecture](architecture.md)).

| Subsystem | Crate | Status |
|---|---|---|
| Shared clocks, memory map, IRQs, scheduler, traits | `gc-types` | Implemented (M1 interface freeze: 486 MHz clock domains, `Timed`/`Deadline`, retail memory map, `PiIrq`, `PadInput`, `GxRenderConfig`, `PowerOn`, `DspMode::Lle` default, `forge-state` impls and unit tests) |
| Gekko CPU (PowerPC 750CXe + Paired Singles + MMU + L1/WGP) | `gc-cpu` | Stub (M1); implementation planned in M2 |
| Gekko native `x86_64` and `AArch64` JIT | `gc-jit` | Stub (M1); implementation planned in M9 |
| Disc containers (RVZ/WIA/ISO/GCM/CISO/GCZ/DOL/ELF) and DI | `gc-dvd` | Stub (M1); implementation planned in M3 |
| Bus, MEM1/ARAM, PI/MI/VI/SI/EXI/AI, GC controllers, Memory Cards | `gc-bus` | Stub (M1); implementation planned in M4 |
| Built-in HLE IPL and legal Droid Sans replacement fonts | `gc-ipl` | Stub (M1); implementation planned in M4 |
| Macronix DSP (LLE with `free_dsp_rom` v0.4 default + HLE) and AI | `gc-dsp` | Stub (M1); implementation planned in M5 |
| Flipper GX frontend and exact 1x software renderer | `gc-gx` | Stub (M1); implementation planned in M6 |
| Flipper GX Vulkan 1.1+ threaded hardware renderer | `gc-gx-vk` | Stub (M1); implementation planned in M8 |
| Core machine coordinator and `forge-state` savestates | `gc-core` | Stub (M1); implementation planned in M7 |

## The app

- `apps/gcemu`: Stub (M1) with frozen `BUTTONS`, `AXES`, `ANALOG`, `SETTINGS`, `EMULATOR`, `CORE`, `ASSETS`; full worker/audio/video/card wiring in M7.
- `apps/gcemu-core`: Stub (M1) exporting `forge_c::export!(gcemu::CORE, gcemu::ASSETS)`.
- `apps/gcemu-dev`: Stub (M1); expanded in M2-M7.
- `apps/gcemu-lab`: Stub (M1); wired on `forge-lab` in M7.

## Commandments not kept yet

[What every core has to have](https://github.com/emuforge/harness/blob/main/guides/commandments.md),
and what is missing during M1 interface freeze:

| | Missing |
|---|---|
| 1-9 | Workspace interfaces and compiling stubs only (M1); hardware subsystems and app wiring proceed in M2 through M10 per [Roadmap](../ROADMAP.md) |
| 10 | Nothing is missing (`GPL-3.0-or-later`, full upstream credits in `ATTRIBUTION.md`, enforced by `deny.toml`) |

## Known gaps and guesses

None yet; hardware behavioral notes will be recorded in each `docs/hw/` page as M2 through M9 land.
