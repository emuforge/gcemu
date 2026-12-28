# Flipper System Bus, Memory Map, and Peripherals (`gc-bus`)

`gc-bus` (`crates/gc-bus`) implements the Nintendo GameCube's unified 486 MHz single-clock
event scheduler, 24 MiB MEM1 and 16 MiB ARAM memory backing, and core Flipper memory-mapped
peripherals (`PI`, `MI`, `VI`, `SI`, `EXI`, `AI`) with `#![forbid(unsafe_code)]`.

## Physical and Standard Virtual Memory Map (`gc-types/src/map.rs`)

| Physical Range | Standard Virtual (BAT) | Size | Subsystem / Window |
|---|---|---|---|
| `0x0000_0000..0x0180_0000` | `0x8000_0000` (cached), `0xC000_0000` (uncached) | 24 MiB | Main 1T-SRAM (`MEM1`) |
| `0x0800_0000..0x0840_0000` | `0xC800_0000..0xCC00_0000` | 4 MiB window | Embedded Framebuffer (`EFB`, 640x528 direct poke/peek) |
| `0x0C00_0000..0x0C00_0FFF` | `0xCC00_0000` | 4 KiB | Command Processor (`CP`, via `GxMmio`) |
| `0x0C00_1000..0x0C00_1FFF` | `0xCC00_1000` | 4 KiB | Pixel Engine (`PE`, via `GxMmio`) |
| `0x0C00_2000..0x0C00_2FFF` | `0xCC00_2000` | 4 KiB | Video Interface (`VI`, `vi.rs`) |
| `0x0C00_3000..0x0C00_3FFF` | `0xCC00_3000` | 4 KiB | Processor Interface (`PI`, `pi.rs`) |
| `0x0C00_4000..0x0C00_4FFF` | `0xCC00_4000` | 4 KiB | Memory Interface (`MI`, `mi.rs`) |
| `0x0C00_5000..0x0C00_5FFF` | `0xCC00_5000` | 4 KiB | Digital Signal Processor (`DSP`, via `DspInterface`) |
| `0x0C00_6000..0x0C00_63FF` | `0xCC00_6000` | 1 KiB | DVD Drive Interface (`DI`, via `DiMmio`) |
| `0x0C00_6400..0x0C00_67FF` | `0xCC00_6400` | 1 KiB | Serial Interface (`SI`, `si.rs`) |
| `0x0C00_6800..0x0C00_6BFF` | `0xCC00_6800` | 1 KiB | Expansion Interface (`EXI`, `exi.rs`) |
| `0x0C00_6C00..0x0C00_6FFF` | `0xCC00_6C00` | 1 KiB | Audio Interface (`AI`, `ai.rs`) |
| `0x0C00_8000..0x0C00_8FFF` | `0xCC00_8000` | 4 KiB page | GX Write Gather Pipe (`WGP`, 32-byte burst sink) |
| `0xE000_0000..0xE000_3FFF` | `0xE000_0000` (`0x40000` BAT window) | 16 KiB | Gekko Locked L1 Data Cache (intercepted inside `gc-cpu`) |
| Separate DSP bus | N/A | 16 MiB | Auxiliary RAM (`ARAM`, accessed via DSP DMA) |

`gc-bus` depends only on `gc-types` and `forge-state`. Subordinate subsystems attach through
trait hooks (`GxMmio` + `GxBackend`, `DspInterface`, `DiMmio`, and `ExiDevice` on EXI Ch0 Dev1).

## Clock Domains and Unified 486 MHz Scheduler (`scheduler.rs`)

All peripherals run on the exact integer clock ratios defined in `gc_types::clock`:

| Domain | Frequency | Ratio (`gekko : own`) | Used By |
|---|---|---|---|
| `GEKKO_HZ` | 486,000,000 Hz | `1 : 1` | Master `Cycle` timestamp, CPU, scheduler |
| `SRAM_1T_BUS_HZ` | 324,000,000 Hz | `3 : 2` | MEM1 1T-SRAM |
| `Domain::BUS` | 162,000,000 Hz | `3 : 1` | Flipper GX / CP / PE / PI / VI |
| `Domain::DSP` | 81,000,000 Hz | `6 : 1` | Macronix DSP core & ARAM DMA |
| `Domain::TIMEBASE` | 40,500,000 Hz | `12 : 1` | PowerPC `TBU`/`TBL` & `DEC` |
| `Domain::AI_48KHZ` | 48,000 Hz | `10,125 : 1` | Disc streaming / 48 kHz AI sample counter |
| `Domain::AI_32KHZ` | 32,000 Hz | `30,375 : 2` | 32 kHz AI sample counter & DSP `AID` DMA |

`EventScheduler` stores pending timestamps in a fixed `[Cycle; 8]` array indexed by `EventKind`
(`ViHalfLine`, `SiTransfer`, `ExiMemcardACmd`, `ExiMemcardADma`, `ExiMemcardBCmd`,
`ExiMemcardBDma`, `AiStream`, `External`) with zero steady-state heap allocations. A cached
`Deadline` exposes the earliest active timestamp so the CPU loop checks a single `u64`.
Lazy peripheral advancement (`Timed::catch_up`) is verified against single-cycle stepping by
`lazy_matches_stepped` tests in `scheduler.rs`, `vi.rs`, and `ai.rs`.

## Processor Interface (`PI`, `0x0C00_3000`, `pi.rs`)

### Register Map

| Offset | Name | Access | Details |
|---|---|---|---|
| `0x00` | `PI_INTSR` (`INTERRUPT_CAUSE`) | R / W1C | Maskable cause bits `0..=13` (W1C); read-only `RST_BUTTON` (`bit 16`, `1` = unpressed) |
| `0x04` | `PI_INTMR` (`INTERRUPT_MASK`) | RW | Interrupt enable mask (`MASKABLE_BITS = 0x0000_3FFF`) |
| `0x0C` | `PI_FIFO_BASE` | RW | CPU GX FIFO ring start physical address (masked `0x03FF_FFE0`) |
| `0x10` | `PI_FIFO_END` | RW | CPU GX FIFO ring end physical address (masked `0x03FF_FFE0`) |
| `0x14` | `PI_FIFO_WPTR` | RW | Current write pointer; bit 29 (`0x2000_0000`) latches on wrap-around |
| `0x18` | `PI_FIFO_RESET` | W | Writing resets CPU/GX FIFO pointers via `GxMmio::reset_fifo` |
| `0x24` | `PI_RESET_CODE` | RW | Clearing `bit 2` resets the DVD drive (`DiMmio::reset_drive`) |
| `0x2C` | `PI_FLIPPER_REV` | R | `0x2465_00B1` (retail Flipper Rev C hardware ID) |
| `0x30` | `PI_FLIPPER_BUS_STRENGTH` | RW | Default `0x0249_2492` |

### IRQ Routing (`PiIrq`)

Gekko's External Interrupt pin (`0x0500`) asserts whenever
`(PI_INTSR & PI_INTMR & 0x0000_3FFF) != 0`:

| Bit | Mask | Source | Bit | Mask | Source |
|---|---|---|---|---|---|
| `0` | `0x0001` | `PI` (error) | `7` | `0x0080` | `MI` (MEM1 protection violation) |
| `1` | `0x0002` | `RSW` (reset switch) | `8` | `0x0100` | `VI` (display interrupts `DI0..3`) |
| `2` | `0x0004` | `DI` (DVD drive) | `9` | `0x0200` | `PE_TOKEN` (GX draw token) |
| `3` | `0x0008` | `SI` (controllers) | `10` | `0x0400` | `PE_FINISH` (GX frame finish) |
| `4` | `0x0010` | `EXI` (memory cards / IPL) | `11` | `0x0800` | `CP` (FIFO hi/lo watermark) |
| `5` | `0x0020` | `AI` (streaming sample IRQ) | `12` | `0x1000` | `DEBUG` (hardware debugger) |
| `6` | `0x0040` | `DSP` (mail / ARAM / AID) | `13` | `0x2000` | `HSP` (high-speed port) |

### Step-by-Step: GX Write Gather Pipe Burst

1. Gekko stores vertex/command bytes to `0xCC00_8000` (mapped to `0x0C00_8000` with
   `HID2.WPE == 1`); `gc-jit` stages up to 4 KiB (128 bursts) in `JitContext::wgp_buf`.
2. Each 32-byte burst writes into MEM1 at `PI_FIFO_WPTR & 0x03FF_FFE0`, increments
   `PI_FIFO_WPTR` by 32 (wrapping to `PI_FIFO_BASE | (1 << 29)` when reaching `PI_FIFO_END`),
   and streams directly into `GxBackend::submit_fifo` (`write_gather_pipe_bulk` drains staged
   bursts in a single call).

## Memory Interface (`MI`, `0x0C00_4000`, `mi.rs`)

- Protected MEM1 ranges `REGION0_FIRST..REGION3_LAST` (`0x000..0x00E`, 1 KiB page granularity),
  `PROT_TYPE` (`0x010`, 2 bits per region: none / RO / WO / RW), `IRQ_MASK` (`0x01C`),
  `IRQ_FLAG` (`0x01E`, routes to `PiIrq::MI`), `PROT_ADDR_HI`/`LO` (`0x022`/`0x024`), and ten
  32-bit performance counter timers `TIMER0..TIMER9` (`0x032..0x058`).

## Video Interface (`VI`, `0x0C00_2000`, `vi.rs`)

### Register Map (16-bit Big-Endian)

| Offset | Register | Purpose |
|---|---|---|
| `0x00` | `VERTICAL_TIMING` (`VTR`) | Active half-lines (`ACV`) and equalization pulse width (`EQU`) |
| `0x02` | `CONTROL` (`DCR`) | Enable (`bit 0`), reset (`bit 1`), non-interlaced/progressive (`bit 2`), 3D (`bit 3`), format (`bits 9:8`: `0` NTSC, `1` PAL, `2` MPAL, `3` Debug) |
| `0x04..0x0A` | `H_TIMING_0/1` | Half-line width (`HLW`), horizontal sync, blanking, colorburst |
| `0x0C..0x1A` | `VBLANK_ODD/EVEN`, `BURST_ODD/EVEN` | Pre/post-blanking half-lines per field |
| `0x1C..0x2A` | `TFBL`/`TFBR`, `BFBL`/`BFBR` | Top and bottom XFB physical addresses (`POFF` shift + `XOF` offset) |
| `0x2C` / `0x2E` | `VERTICAL_BEAM` (`VCT`) / `HORIZONTAL_BEAM` (`HCT`) | Live 1-based beam position computed on read from `now - half_line_start_cycle` |
| `0x30..0x3E` | `DI0..DI3` (`HI`/`LO`) | Programmable `(VCT, HCT)` display interrupts: `IR_INT` (`bit 31`, W0C), `IR_MASK` (`bit 28`) -> `PiIrq::VI` |
| `0x40..0x46` | `LATCH0/1` | Light-gun / trigger beam latches |
| `0x48` / `0x4A` | `HSW` / `HSR` | Horizontal stride (`STD`) / width (`WPL`) and scaling factor |
| `0x4C..0x66` | `FCT0..FCT6` | 7-tap vertical anti-flicker filter coefficients |
| `0x6C` | `CLOCK_SELECT` | `0` = 27 MHz (480i/576i), `1` = 54 MHz (480p progressive) |
| `0x6E` | `VI_DTV_STATUS` | `bit 0` = component cable / progressive scan (`PowerOn::progressive_scan`), `bit 1` = NTSC-J |

### Scan Timing and XFB Scanout

- **Exact Field / Frame Cycles:**
  - **NTSC 480i** (27 MHz): `1050` half-lines per two-field cycle, exact `8,108,100` Gekko cycles
    per field (`59.940 Hz`).
  - **NTSC 480p** (54 MHz): `2100` half-lines per two-frame cycle (`1050` per progressive frame),
    exact `8,108,100` cycles per frame (`59.940 Hz`).
  - **PAL 576i** (27 MHz): `1250` half-lines per two-field cycle, exact `9,720,000` cycles per
    field (`50.000 Hz`).
  - **PAL60** (27 MHz): `59.940 Hz` NTSC timing with PAL color encoding.
- **Live Beam Reads vs Scheduled Half-Line Callbacks:** `read16`/`write16` compute `(VCT, HCT)`
  directly from `now - half_line_start_cycle` without mutating scheduled events, while half-line
  stepping (`si_polls` starting at `half_line = 15` after VSync and repeating every
  `2 * SI_POLL.X` half-lines, `DI0..3` latches, and `odd_last_hl`/`even_last_hl` field
  completion) runs strictly inside `catch_up_events`.
- **XFB Scanout (`scanout_xfb_rgba`):** Decodes big-endian YUV422 (`YUYV`) XFB rows in MEM1 to
  RGBA8 using integer BT.601 math (`yuyv_pair_to_rgba`), supporting progressive 480p and
  interlaced `Bob`, `Blend`, and `Weave` deinterlacing with zero steady-state allocations.

## Expansion Interface (`EXI`, `0x0C00_6800`, `exi.rs`)

Three channels spaced at `EXI_CHANNEL_STRIDE = 0x14` bytes (`Ch0 = 0x00`, `Ch1 = 0x14`,
`Ch2 = 0x28`):

| Offset | Register | Key Bits |
|---|---|---|
| `+0x00` | `CSR` | `EXIINTMASK` (`0`), `EXIINT` (`1`, W1C), `TCINTMASK` (`2`), `TCINT` (`3`, W1C), `CLK` (`6:4`), `CS` (`9:7`, chip select bitmask), `EXTINTMASK` (`10`), `EXTINT` (`11`, W1C), `EXT` (`12`, card present), `ROMDIS` (`13`) |
| `+0x04` | `MAR` | DMA MEM1 physical base (32-byte aligned) |
| `+0x08` | `LENGTH` | DMA byte length (32-byte aligned) |
| `+0x0C` | `CR` | `TSTART` (`0`), `DMA` (`1`: `0` = immediate 1..4 B via `DATA`, `1` = MEM1 DMA), `RW` (`3:2`: `0` read, `1` write, `2` read-write), `TLEN` (`5:4`: `0..3` = `1..4` bytes) |
| `+0x10` | `DATA` | 32-bit big-endian immediate transfer shift register |

Device routing:
- **Channel 0, CS bit 0 (Dev 0):** Slot A 16 MiB Memory Card (`memcard.rs`).
- **Channel 0, CS bit 1 (Dev 1):** Built-in HLE IPL MaskROM, RTC, 64-byte SRAM, and UART
  `OSReport` console (`gc-ipl`, see [ipl.md](ipl.md)).
- **Channel 1, CS bit 0 (Dev 0):** Slot B 16 MiB Memory Card (`memcard.rs`).
- Any enabled `EXIINT`, `TCINT`, or `EXTINT` across channels 0..2 asserts `PiIrq::EXI`.

## Audio Interface (`AI`, `0x0C00_6C00`, `ai.rs`)

| Offset | Register | Bit Definitions |
|---|---|---|
| `0x00` | `AI_CONTROL` | `PSTAT` (`0`, disc stream playing), `AISFR` (`1`, `0` = 32 kHz / `1` = 48 kHz stream), `AIINTMSK` (`2`), `AIINT` (`3`, W1C), `AIINTVLD` (`4`, allow IRQ clear), `SCRESET` (`5`, reset sample counter), `AIDFR` (`6`, `0` = 48 kHz / `1` = 32 kHz DSP DMA rate) |
| `0x04` | `AI_VOLUME` | Left (`bits 7:0`) and right (`bits 15:8`) disc-stream volume (`0..=255`) |
| `0x08` | `AI_SAMPLE_COUNTER` | Read-only stereo sample count advanced lazily via `Domain::AI_48KHZ` / `AI_32KHZ` |
| `0x0C` | `AI_INTERRUPT_TIMING` | Sample threshold that latches `AIINT` and asserts `PiIrq::AI` when crossed |

## Savestates (`BUS0` v1)

`SystemBus` implements `forge_state::Stateful` under section `BUS0` v1 (MEM1, ARAM, scheduler
slots, PI, MI, VI, SI, EXI channel and Memory Card command FSM state, AI, pads, video standard,
and cycle counters). The two 16 MiB Memory Card flash arrays are excluded from savestates per
Commandment 6 and persisted independently via `MemoryCard::data` / `dirty_generation`.

## Known Gaps and Sources

- **Not modeled:** `EXI` Ch0 Dev2 (Serial Port 1 / Broadband Adapter) and `EXI` Ch2 (AD16
  debugger) respond as empty sockets; `MI` memory protection checks do not fault DMA writes.
- **Sources:** YAGCD (Yet Another GameCube Documentation) and Dolphin Emulator
  (`Source/Core/Core/HW/{ProcessorInterface,MemoryInterface,VideoInterface,EXI,AudioInterface}*`,
  `GPL-2.0-or-later`, pinned commit in [ATTRIBUTION.md](../../ATTRIBUTION.md)).
