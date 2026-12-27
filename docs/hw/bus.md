# Flipper System Bus, Memory Map, and Peripherals (`gc-bus`)

How `crates/gc-bus` implements the Nintendo GameCube's unified 486 MHz single-clock
event scheduler, 24 MiB MEM1 and 16 MiB ARAM backing store, and core Flipper
memory-mapped peripherals (`PI`, `MI`, `VI`, `SI`, `EXI`, `AI`) with `#![forbid(unsafe_code)]`.

## Crate Decoupling

`gc-bus` depends only on `gc-types` and `forge-state`. Subordinate subsystems attach
through clean trait boundaries so parallel crate development stays acyclic:

| Subsystem | Physical Base | Hook Trait |
|---|---|---|
| Command Processor (`CP`) & Pixel Engine (`PE`) | `0x0C00_0000` / `0x0C00_1000` | `GxMmio` (`gc-bus`) + `GxBackend` (`gc-types`) |
| Digital Signal Processor (`DSP`) | `0x0C00_5000` | `DspInterface` (`gc-types`) |
| DVD Drive Interface (`DI`) | `0x0C00_6000` | `DiMmio` (`gc-bus`) |
| IPL MaskROM, SRAM, RTC (`EXI` Ch0 Dev1) | `0x0C00_6800` (CS=2) | `ExiDevice` (`gc-bus`) |

## Unified 486 MHz `Deadline` Event Scheduler (`scheduler.rs`)

All hardware clocks share the 486 MHz Gekko cycle counter (`Cycle`):

- `EventScheduler` stores pending timestamps in a fixed `[Cycle; 8]` array indexed by
  `EventKind` (`ViHalfLine`, `SiTransfer`, `ExiMemcardACmd`, `ExiMemcardADma`,
  `ExiMemcardBCmd`, `ExiMemcardBDma`, `AiStream`, `External`) with zero heap allocations
  in steady-state execution.
- A cached `Deadline` tracks the earliest active slot so the CPU loop only compares its
  cycle counter against one integer.
- Lazy advancement (`Timed::catch_up`) is verified against single-cycle stepping by
  `lazy_matches_stepped` tests in `scheduler.rs`, `vi.rs`, and `ai.rs`.

## Memory Map (`MemoryBacking`)

- **MEM1 (24 MiB):** Pre-allocated once at power-on (`0x0000_0000..0x0180_0000`), also
  accessible through standard BAT-mapped cached (`0x8000_0000`) and uncached
  (`0xC000_0000`) windows. Big-endian 8/16/32/64-bit accessors inline directly on the
  hot path.
- **ARAM (16 MiB):** Pre-allocated once at power-on and exposed via `DmaMemory` for
  DSP/ARAM DMA transfers.
- **GX Write Gather Pipe (`0x0C00_8000` / `0xCC00_8000`):** 32-byte WGP bursts advance
  `PI_FIFO_WPTR` (wrapping from `PI_FIFO_END` back to `PI_FIFO_BASE` with bit 29 set),
  write into MEM1, and stream directly to the attached `GxBackend::submit_fifo`.

## Processor Interface (`PI`, `0x0C00_3000`, `pi.rs`)

- `PI_INTERRUPT_CAUSE` (`0x00`, write-1-to-clear on maskable bits `0x3FFF`; read-only
  `RST_BUTTON` bit 16 defaults to `1` = unpressed) and `PI_INTERRUPT_MASK` (`0x04`).
- `PI_FIFO_BASE` (`0x0C`), `PI_FIFO_END` (`0x10`), `PI_FIFO_WPTR` (`0x14`), and
  `PI_FIFO_RESET` (`0x18`, triggers `GxMmio::reset_fifo`).
- `PI_RESET_CODE` (`0x24`, clearing bit 2 triggers `DiMmio::reset_drive`).
- `PI_FLIPPER_REV` (`0x2C`, read-only `0x2465_00B1` retail Flipper Rev C) and
  `PI_FLIPPER_BUS_STRENGTH` (`0x30`, default `0x0249_2492`).
- External Gekko IRQ pin asserts whenever `(cause & mask & PiIrq::MASKABLE_BITS) != 0`.

## Memory Interface (`MI`, `0x0C00_4000`, `mi.rs`)

- Four 1 KiB page-granularity protected memory regions (`0x000..0x00E`), protection
  type (`0x010`), interrupt mask/flag (`0x01C`/`0x01E`), protection violation address
  (`0x022`/`0x024`), and ten 32-bit performance counter timers (`0x032..0x058`).

## Video Interface (`VI`, `0x0C00_2000`, `vi.rs`)

- Presets for **NTSC** (480i at 27 MHz / 480p at 54 MHz, exact `8,108,100` Gekko cycles
  per field/frame = 59.94 Hz), **PAL** (576i at 27 MHz, exact `9,720,000` cycles per
  field = 50 Hz), and **PAL60** (59.94 Hz).
- `VI_DTV_STATUS` (`0x6E`) reflects `PowerOn::progressive_scan` (bit 0) and NTSC-J
  region flag (bit 1).
- Live 1-based vertical (`0x2C`) and horizontal (`0x2E`) beam positions are computed
  directly from `now - half_line_start_cycle` inside `read16`/`write16` without advancing
  or consuming scheduled half-line events (`si_polls`, `field_finished`); half-line
  stepping runs strictly inside the scheduled VI timer callback (`catch_up_events`).
- `half_line_count` always spans the full two-field odd + even cycle (`1050` in 480i,
  `1250` in 576i, `2100` in 480p at 54 MHz), firing field completion at both
  `odd_last_hl` and `even_last_hl` so even-field `VCT` interrupts work in all modes.
- Four programmable display interrupts `DI0..3` (`0x30..0x3E`) latch `IR_INT` (bit 31)
  when `(VCT, half_line)` matches and assert `PiIrq::VI` when `IR_MASK` (bit 28) is set.
- Periodic SI controller poll triggers occur at `half_line = 15` after VSync and every
  `2 * SI_POLL.X` half-lines thereafter.
- **XFB Scanout (`scanout_xfb_rgba`):** Converts big-endian YUV422 (`YUYV`) XFB rows in
  MEM1 to RGBA8 using integer BT.601 math (`yuyv_pair_to_rgba`), supporting progressive
  480p scanout and interlaced `Bob`, `Blend`, and `Weave` deinterlacing with reusable
  buffers (zero steady-state allocations).

## Expansion Interface (`EXI`, `0x0C00_6800`, `exi.rs`)

- Three channels spaced at `0x14`-byte strides (`CSR`, `MAR`, `LENGTH`, `CR`, `DATA`).
- Supports 1..4 byte immediate read/write/read-write transfers and MEM1 DMA transfers,
  aggregating `EXIINT`, `TCINT`, and `EXTINT` onto `PiIrq::EXI`.
- Channel 0 Device 0 and Channel 1 Device 0 host the built-in 16 MiB Memory Card Slots A
  and B (`memcard.rs`); Channel 0 Device 1 delegates to `ExiDevice` (`gc-ipl`).

## Audio Interface (`AI`, `0x0C00_6C00`, `ai.rs`)

- Tracks `AI_CONTROL` (`0x00`: `PSTAT`, `AISFR`, `AIINTMSK`, `AIINT`, `AIINTVLD`,
  `SCRESET`, `AIDFR`), `AI_VOLUME` (`0x04`), `AI_SAMPLE_COUNTER` (`0x08`), and
  `AI_INTERRUPT_TIMING` (`0x0C`).
- Advances the disc streaming sample counter lazily using `Domain::AI_48KHZ` /
  `Domain::AI_32KHZ` ratios and raises `PiIrq::AI` when `sample_counter` crosses
  `interrupt_timing`.

## Savestates (`BUS0` v1)

`SystemBus` serializes under `forge-state` section `BUS0` version `1`: MEM1, ARAM,
scheduler slots, PI, MI, VI, SI, EXI channel/card protocol state, AI, pads, video
standard, and cycle counters. The 16 MiB Memory Card flash arrays are explicitly
excluded from savestates per Commandment 6 and persisted separately via `MemoryCard::data`
and `MemoryCard::dirty_generation`.
