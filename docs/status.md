# Status

What works today, and what does not. [Roadmap](../ROADMAP.md) says what comes next. What games do
on gcemu belongs in its compatibility database on emuforge.org, and never here.

## The console

Every part has its crate, its shared interfaces (`gc-types`), and its own `docs/hw/` page as it
is implemented.

| Subsystem | Crate | Status |
|---|---|---|
| Shared clocks, memory map, IRQs, scheduler, traits | `gc-types` | Planned (M1) |
| Gekko CPU (PowerPC 750CXe + Paired Singles + MMU + L1/WGP) | `gc-cpu` | Planned (M2) |
| Gekko native `x86_64` and `AArch64` JIT | `gc-jit` | Planned (M9) |
| Disc containers (RVZ/WIA/ISO/GCM/CISO/GCZ/DOL/ELF) and DI | `gc-dvd` | Planned (M3) |
| Bus, MEM1/ARAM, PI/MI/VI/SI/EXI/AI, GC controllers, Memory Cards | `gc-bus` | Planned (M4) |
| Built-in HLE IPL and legal Droid Sans replacement fonts | `gc-ipl` | Planned (M4) |
| Macronix DSP (LLE with `free_dsp_rom` v0.4 default + HLE) and AI | `gc-dsp` | Planned (M5) |
| Flipper GX frontend and exact 1x software renderer | `gc-gx` | Planned (M6) |
| Flipper GX Vulkan 1.1+ threaded hardware renderer | `gc-gx-vk` | Planned (M8) |
| Core machine coordinator and `forge-state` savestates | `gc-core` | Planned (M7) |

## The app

- `apps/gcemu`: Planned (M7)
- `apps/gcemu-core`: Planned (M7)
- `apps/gcemu-dev`: Planned (M7)
- `apps/gcemu-lab`: Planned (M7)

## Commandments not kept yet

[What every core has to have](https://github.com/emuforge/harness/blob/main/guides/commandments.md),
and what is missing during initial scaffold (M0):

| | Missing |
|---|---|
| 1-9 | Initial repository scaffold only (M0); implementation begins in M1 through M10 per [Roadmap](../ROADMAP.md) |
| 10 | Nothing is missing (`GPL-3.0-or-later`, full upstream credits in `ATTRIBUTION.md`, enforced by `deny.toml`) |

## Known gaps and guesses

None recorded yet (no emulator code written in M0).
