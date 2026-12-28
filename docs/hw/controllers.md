# GameCube Controllers (`SI`) and Memory Cards (`EXI`)

How `gc-bus` emulates the 4-port GameCube Joybus Serial Interface (`crates/gc-bus/src/si.rs`)
and 16 MiB Slot A/B EXI Memory Cards (`crates/gc-bus/src/memcard.rs`), and how physical gamepads,
touch controls, and SVG controller visuals connect through `forge-app`.

## Serial Interface (`SI`, `0x0C00_6400`, `si.rs`)

### Register Map

`SI` supports both 32-bit and 16-bit big-endian accesses across `0x00..=0xFF` (preserving W1C
and transfer-start semantics on registers below `0x80`):

| Offset | Register | Bits / Behavior |
|---|---|---|
| `0x00` + `0x0C*n` | `SICnOUTBUF` (`n = 0..3`) | 24-bit Joybus poll command sent to channel `n` (`[cmd, mode, motor]` in bits `23:0`) |
| `0x04` + `0x0C*n` | `SICnINBUFH` (`n = 0..3`) | Upper 32 bits of Joybus response (`ERRSTAT`, `ERR_LATCH`, button bits, Main Stick X/Y). Reading clears `SI_STATUS.RDST[n]` and refreshes `RDSTINT`. |
| `0x08` + `0x0C*n` | `SICnINBUFL` (`n = 0..3`) | Lower 32 bits of Joybus response (C-Stick X/Y, Analog L/R triggers, sub-button fields). Reading also clears `RDST[n]`. |
| `0x30` | `SI_POLL` | `X` (`bits 25:16`, half-line poll period, default `492`), `Y` (`bits 15:8`, polls/frame), `EN0..3` (`bits 7:4`, per-port poll enable; disabled ports are skipped without asserting `RDST`/`NOREP`), `VBCPY0..3` (`bits 3:0`, copy `OUTBUF` at VBlank) |
| `0x34` | `SI_COM_CSR` | `TCINT` (`31`, W1C), `TCINTMSK` (`30`), `COMERR` (`29`), `RDSTINT` (`28`, W1C), `RDSTINTMSK` (`27`), `OUTLNGTH` (`22:16`, `0` = 128 B), `INLNGTH` (`14:8`, `0` = 128 B), `CHANNEL` (`2:1`), `TSTART` (`0`, starts `SI_IO_BUFFER` transaction) |
| `0x38` | `SI_STATUS_REG` | `WR` (`31`, copies all 4 `OUTBUF` commands when written `1`); per-channel 8-bit blocks (`Ch0 = 31:24`..`Ch3 = 7:0`) holding `RDST` (`bit 5`), `WRST` (`bit 4`), `NOREP` (`bit 3`, W1C), `COLL` (`bit 2`, W1C), `OVRUN` (`bit 1`, W1C), `UNRUN` (`bit 0`, W1C) |
| `0x3C` | `SI_EXI_LOCK` | Clock lock register (`bit 31`) |
| `0x80..0xFF` | `SI_IO_BUFFER` | 128-byte big-endian Joybus command/response RAM used by `SI_COM_CSR.TSTART` |

Either `(RDSTINT & RDSTINTMSK) != 0` or `(TCINT & TCINTMSK) != 0` asserts `PiIrq::SI` (`bit 3`).

## 4-Port GameCube Joybus Protocol (`GcControllerChannel`)

Each connected port responds with standard GameCube controller ID `0x0900_0000` (standard analog
controller with rumble motor):

| Opcode | Command | Request Bytes | Response Bytes | Behavior |
|---|---|---|---|---|
| `0x00` | `CMD_STATUS` | 1 | 3 (`09 00 00`) | Reports controller type, rumble support, and active analog mode |
| `0xFF` | `CMD_RESET` | 1 | 3 (`09 00 00`) | Resets rumble to `Stop` and returns controller ID |
| `0x40` | `CMD_DIRECT` | 3 (`40 mode motor`) | 8 | Updates analog packing mode (`0..=7`) and rumble motor; returns 64-bit pad state |
| `0x41` | `CMD_ORIGIN` | 1 | 10 | Returns neutral calibration origin (`0x80` centered sticks, `0` triggers) and clears `GET_ORIGIN` |
| `0x42` | `CMD_RECALIBRATE` | 3 | 10 | Recalibrates neutral origin (returns same 10-byte packet) |
| `0x1D` | `CMD_SET_GAME_ID` | 1..11 | 0 | Acknowledged silently |

### Step-by-Step: Periodic Controller Poll

1. VI triggers `SerialInterface::poll_devices` at `half_line = 15` after VSync and every
   `2 * SI_POLL.X` half-lines thereafter.
2. For each channel `0..=3` with `SI_POLL.EN[n] == 1`:
   - If connected, `GcControllerChannel` decodes `SICnOUTBUF` (updating mode and rumble motor),
     packs the 64-bit pad state into `SICnINBUFH`/`SICnINBUFL`, and sets `RDST[n]`.
   - If disconnected, `NOREP[n]` latches instead (games detect hot-plug/unplug cleanly).
3. Reading `SICnINBUFH` or `SICnINBUFL` clears `RDST[n]`, and `RDSTINT` updates accordingly.

### 64-Bit Controller Wire Format (`PadInput`)

`SICnINBUFH` (upper 32 bits):

| Bits (MSB=31) | Field | Bit Masks (`gc_types::pad::pad_buttons`) |
|---|---|---|
| `31` | `ERR_STATUS` (`0x8000`) | Latched communication error |
| `30` | `ERR_LATCH` | Cleared when `INBUFH` read |
| `29` | `GET_ORIGIN` (`0x2000`) | Set on boot/reset until `CMD_ORIGIN` (`0x41`) is sent |
| `28` | `START` (`0x1000`) | Start/Pause button |
| `27..24` | `Y`, `X`, `B`, `A` | `0x0800`, `0x0400`, `0x0200`, `0x0100` |
| `23` | `USE_ORIGIN` (`0x0080`) | Always `1` on standard controllers |
| `22..20` | `L`, `R`, `Z` | Full-pull digital `L` (`0x0040`), full-pull digital `R` (`0x0020`), `Z` (`0x0010`) |
| `19..16` | `UP`, `DOWN`, `RIGHT`, `LEFT` | D-Pad (`0x0008`, `0x0004`, `0x0002`, `0x0001`) |
| `15..8` | Main Stick X | `0x00` = full left, `0x80` = center (`STICK_CENTER`), `0xFF` = full right |
| `7..0` | Main Stick Y | `0x00` = full down, `0x80` = center, `0xFF` = full up |

`SICnINBUFL` (lower 32 bits) packs C-Stick X/Y, Analog L/R (`0..=255`), and Analog A/B according
to the active Joybus mode (`0..=7`, default `mode 3`: full 8-bit `c_stick_x` in `31:24`,
`c_stick_y` in `23:16`, `trigger_l` in `15:8`, `trigger_r` in `7:0`; all 8 modes implemented
verbatim).

### Analog L/R Travel vs Full-Pull Digital Click

Real GameCube L and R triggers provide both continuous analog travel (`0..=255`) and a tactile
digital click switch at full depression (`pad_buttons::L` / `pad_buttons::R`). `forge-app`'s
`Controls::trigger_pct` threshold sets when a modern gamepad's `L2`/`R2` pull engages the digital
click bit without clamping continuous `trigger_l`/`trigger_r` travel, preserving light-press
mechanics.

### Rumble Motor Control

Byte 0 of `CMD_DIRECT` (`0x40`) decodes to `RumbleCommand`: `0` = `Stop` (coast), `1` = `Rumble`
(motor active), `2` = `StopHard` (active brake). `SystemBus::rumble(port)` feeds `forge-app`'s
`Console::rumble` / `Console::motors` callbacks for all 4 ports.

## Host Touch Controls and Controller Layout Assets

- **Mobile Touch Overlay (`forge-app` `"gc"` preset):** Provides dedicated portrait and landscape
  layouts matching the physical GameCube button layout: oversized teal `A` (`#24B286`), crimson
  `B` (`#D6363E`), grey `X`/`Y`/`Start`, indigo `Z` (`#5E48C0`), shoulder `L`/`R` (mapped to full
  `255` analog + digital click), D-Pad, and dual analog Main Stick and C-Stick.
- **Settings Controller Visual (`assets/controller/`):** `gcemu-controller.svg` and
  `gcemu-layout.toml` define the interactive binding highlight map used by the frontend settings
  screen for all 12 buttons, both sticks, and analog triggers.

## 16 MiB GameCube Memory Cards (`EXI`, `memcard.rs`)

Slots A (`EXI` Ch0 Dev0) and B (`EXI` Ch1 Dev0) emulate standard Nintendo 128 Mbit (16 MiB,
2,048 total 8 KiB blocks = 5 system blocks + 2,043 usable save blocks, supporting standard
59 / 251 / 1019 / 2043 block capacities in raw `.sav`/`.raw` format):

- **Formatting (`format_16mb_image`):** Initializes the 5-block system area (Block 0 Header,
  Blocks 1-2 Directory + Backup Directory, Blocks 3-4 BAT + Backup BAT) with exact 16-bit
  additive and inverse checksums (`calculate_memcard_checksums`) and `0xFF`-erased user blocks.
- **EXI Flash Commands:**

| Opcode | Command | Behavior |
|---|---|---|
| `0x00` | Read Device ID | Returns `0x80` dummy byte + `0x0000_0080` (128 Mbit Nintendo card) |
| `0x52` | Read Array | 4-byte address + 4 dummy bytes; 512-byte sector-wrapped sequential immediate or DMA read |
| `0x81` | Set Interrupt | Enables/disables card `EXIINT` completion interrupt |
| `0x83` | Read Status | Returns `BUSY | UNLOCKED | READY` status byte |
| `0x85` | Read Flash ID | Returns `0xC221` (Macronix 128 Mbit flash ID) |
| `0x87` / `0x88` | Wake / Sleep | Power state toggle |
| `0x89` | Clear Status | Clears latched status flags |
| `0xF1` | Sector Erase | Erases one 8 KiB block to `0xFF` (scheduled completion via `ExiMemcard*Cmd`) |
| `0xF2` | Page Program | Programs 128-byte page (AND-with-flash semantics) via immediate or DMA write |
| `0xF4` | Chip Erase | Erases entire 16 MiB flash to `0xFF` |

- **Persistence Outside Savestates (Commandment 6):** Flash mutations increment
  `MemoryCard::dirty_generation()`. `forge-app` persists `cards/slot_a.sav` and
  `cards/slot_b.sav` outside savestate snapshots so reloading a savestate never overwrites newer
  Memory Card saves.

## Known Gaps and Sources

- **Not modeled:** Game Boy Advance link cable (`GBA` Joybus), DK Bongos / Keyboard / Steering
  Wheel peripheral IDs, and `.gci` folder-sync virtual cards (raw 16 MiB images only).
- **Sources:** YAGCD Joybus/EXI specifications and Dolphin Emulator (`Source/Core/Core/HW/SI/`,
  `Source/Core/Core/HW/EXI/EXI_DeviceMemoryCard.cpp`, `GPL-2.0-or-later`, pinned commit in
  [ATTRIBUTION.md](../../ATTRIBUTION.md)).
