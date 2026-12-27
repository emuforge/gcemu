# GameCube Controllers (`SI`) and Memory Cards (`EXI`)

How `gc-bus` emulates the 4-port GameCube Joybus controller interface (`crates/gc-bus/src/si.rs`)
and 16 MiB Slot A/B EXI Memory Cards (`crates/gc-bus/src/memcard.rs`), and how host analog
triggers map cleanly from `forge-app`.

## Serial Interface (`0x0C00_6400`, `si.rs`)

- **Registers:**
  - Channels 0..3 (`0x00..0x2C`, `0x0C` stride): `SICnOUTBUF`, `SICnINBUFH`, `SICnINBUFL`.
    Reading `INBUFH` or `INBUFL` clears that channel's `RDST` status bit and refreshes
    `SI_COM_CSR.RDSTINT`.
  - `SI_POLL` (`0x30`): configures scanline poll interval `X` (bits 16..25, default `492`),
    polls per frame `Y`, per-channel enable bits `EN0..3` (bits `7..=4`, honored by
    `SerialInterface::poll_devices` so disabled ports are skipped without asserting
    `RDST` or `NOREP`), and VBlank copy bits `VBCPY0..3`.
  - `SI_COM_CSR` (`0x34`): selects channel, input/output byte counts (`0` encodes `128`
    bytes), `RDSTINT`/`TCINT` status (W1C) and masks, `COMERR`, and `TSTART` (bit 0).
  - `SI_STATUS_REG` (`0x38`): per-channel `UNRUN`, `OVRUN`, `COLL`, `NOREP` (W1C),
    `WRST`, `RDST`, plus global `WR` (bit 31) to dispatch channel output commands.
  - `SI_IO_BUFFER` (`0x80..0xFF`): 128-byte big-endian Joybus command/response RAM.
  - Both 32-bit and 16-bit accesses are handled across `0x00..0xFF` (`write16` /
    `write16_with_pads` preserve W1C/trigger semantics on `< 0x80`; note Dolphin's
    `SI.cpp` only registers 16-bit MMIO handlers on `SI_IO_BUFFER`).

## 4-Port GameCube Controller Protocol (`GcControllerChannel`)

Each connected port responds as a standard GameCube controller (`SI_GC_CONTROLLER_ID = 0x0900_0000`):

| Joybus Command | Opcode | Response | Behavior |
|---|---|---|---|
| Status / Reset | `0x00` / `0xFF` | 3 bytes (`09 00 00`) | Reports standard GameCube controller with rumble motor |
| Direct Poll | `0x40` | 8 bytes | Updates analog mode (`0..=7`) and rumble motor; returns packed buttons, sticks, and analog triggers |
| Get Origin | `0x41` | 10 bytes | Returns neutral calibration origin (`0x80` centered sticks, `0` triggers) |
| Recalibrate | `0x42` | 10 bytes | Returns calibration origin |
| Set Game ID | `0x1D` | 0 bytes | Acknowledged with no response |

### Analog L/R Triggers vs. Full-Pull Digital Clicks

Real GameCube L and R shoulders provide two distinct inputs per trigger:

1. **Continuous analog travel (`0..=255`):** `PadInput::trigger_l` and `PadInput::trigger_r`,
   packed into `INBUFL` according to the active Joybus mode (`mode 3` default: full 8-bit
   `c_stick_x`, `c_stick_y`, `trigger_l`, `trigger_r`; modes `0..7` all supported verbatim).
2. **Full-pull digital click (`pad_buttons::L` = `0x0040`, `pad_buttons::R` = `0x0020`):**
   Packed into the upper 16 bits of `INBUFH` alongside `A`, `B`, `X`, `Y`, `Z`, `Start`,
   D-Pad, and `USE_ORIGIN` (`0x0080`).

In our isolated `repos/gcemu-forge`, `Controls::trigger_pct` controls when a modern
gamepad's analog `L2`/`R2` pull engages the digital click bit without clamping the
continuous `0..=255` pressure value, preserving light-press mechanics (for example
running while spraying in *Super Mario Sunshine* or light-shielding in *Super Smash Bros.
Melee*).

### Rumble Motor Control

Direct output commands (`0x40` via `SICnOUTBUF` + `SI_STATUS_REG.WR`, or via `SI_IO_BUFFER`
`CMD_DIRECT`) decode the motor byte into `RumbleCommand`:

- `0`: `RumbleCommand::Stop` (coast to stop)
- `1`: `RumbleCommand::Rumble` (motor on)
- `2`: `RumbleCommand::StopHard` (active brake)

`SystemBus::rumble(port)` exposes each port's live motor state for `forge-app`'s
`Console::rumble` / `Console::motors` callbacks.

## 16 MiB GameCube Memory Cards (`memcard.rs`)

Slots A (`EXI` Ch0 Dev0) and B (`EXI` Ch1 Dev0) emulate standard Nintendo 128 Mbit
(16 MiB, 2,043 usable 8 KiB blocks) raw Memory Cards:

- **Formatting (`format_16mb_image`):** Produces valid Nintendo 5-block system areas
  (Header, Directory + Backup Directory, BAT + Backup BAT) with exact 16-bit additive and
  inverse checksums (`calculate_memcard_checksums`) and `0xFF`-erased user blocks.
- **EXI Commands:** `0x00` Nintendo ID (`0x80` dummy + `0x0000_0080`), `0x52` Read Array
  (512-byte sector-wrapped sequential reads + DMA read), `0x81` Set Interrupt, `0x83`
  Read Status (`BUSY | UNLOCKED | READY`), `0x85` Read Flash ID (`0xC221`), `0x87`/`0x88`
  Wake/Sleep, `0x89` Clear Status, `0xF1` 8 KiB Sector Erase, `0xF2` 128-byte Page
  Program (+ DMA write), and `0xF4` Chip Erase.
- **Persistence Outside Savestates (Commandment 6):** Every flash mutation increments
  `MemoryCard::dirty_generation()`. `forge-app` persists `cards/slot_a.sav` and
  `cards/slot_b.sav` using `MemoryCard::data()` and `dirty_generation()`, while
  `Stateful` excludes the 16 MiB flash array from savestates.
