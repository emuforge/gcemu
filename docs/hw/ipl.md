# Built-in HLE IPL, EXI RTC/SRAM, and Replacement Fonts

`gc-ipl` (`crates/gc-ipl`) provides a self-contained, `#![forbid(unsafe_code)]` Nintendo GameCube
Initial Program Loader (IPL) replacement so gcemu boots retail GameCube discs and standalone
`.dol` / `.elf` binaries with zero proprietary Nintendo IPL files (Commandment 3).

## Legal Replacement Fonts

Games calling `OSInitFont` read Yay0-compressed bitmap font blobs from EXI Channel 0 Device 1:

| Font | File | Size | IEEE CRC32 | IPL ROM Offset | License |
|---|---|---|---|---|---|
| Shift-JIS | `crates/gc-ipl/data/font_japanese.bin` | 259,626 B | `0x9AC7_F0C7` | `0x001A_FF00` | Google Droid Sans (`Apache-2.0`) via Dolphin `gc-font-tool` (`GPL-2.0-or-later`) |
| Windows-1252 (ANSI) | `crates/gc-ipl/data/font_western.bin` | 6,478 B | `0x6FE1_F772` | `0x001F_CF00` | Google Droid Sans (`Apache-2.0`) via Dolphin `gc-font-tool` (`GPL-2.0-or-later`) |

`gc_ipl::fonts::descramble` implements the hardware LFSR XOR stream (reversed by Segher
Boessenkool, 2008) used on real GameCube IPL ROMs across `0x0000_0100..0x001A_FF00`.

## EXI Channel 0 Device 1 (`ExiIplDevice`)

`ExiIplDevice` handles 4-byte big-endian EXI command latching (`is_write = bit 31`,
`address = (cmd >> 6) & 0x01FF_FFFF`) and serves:

- `0x0000_0000..0x0020_0000`: 2 MiB virtual IPL ROM space (region revision header at `0x0056`,
  Shift-JIS font at `0x001A_FF00`, ANSI font at `0x001F_CF00`).
- `0x0080_0000..0x0080_0044`: 68-byte combined RTC (4 bytes, seconds since 2000-01-01
  `0x386D_4380`) + 64-byte SRAM (`Sram`). RTC advances deterministically from
  `PowerOn::rtc_gc_secs + now / 486_000_000`.
- `0x0080_0400..0x0080_0450`: UART FIFO capturing `OSReport` diagnostic lines.
- `0x00C0_0000..0x00C0_0008`: EUART handshake and FIFO.

Wii-only RTC registers (`0x0084_0000`) are intentionally omitted.

## SRAM Layout and Checksums (`Sram`)

`Sram` follows the 68-byte GameCube layout (`0x00..0x04` RTC, `0x04..0x18` `SramSettings`,
`0x18..0x44` `SramSettingsEx`):

- `checksum` (`0x04..0x06`) and `checksum_inv` (`0x06..0x08`) are the 16-bit big-endian additive
  sums of `word` and `!word` over the four 16-bit words from `rtc_bias` (`0x10`) through `flags`
  (`0x17`).
- `flags` (`0x17`) encodes stereo audio (`bit 2`), out-of-box completion (`bit 3`), and
  progressive scan (`bit 7`). `ntd` (`0x15`) encodes EuRGB60 / PAL60 (`bit 6`), and `language`
  (`0x16`) stores the hardware language index (`0..=5`).
- `Sram::set_card_flash_id` derives the Memory Card Slot A/B unlock flash IDs and checksums from
  the card's 20-byte header.

## HLE BS1/BS2 Boot, `OSLowMem`, and Executable Loaders

- **`lowmem::populate_lowmem`** initializes `0x8000_0000..0x8000_3100` (`boot.bin[0..0x20]`,
  `0x0D15_EA5E` magic, 24 MiB physical/simulated MEM1 size, retail console type `0x0000_0001`,
  TV format code at `0x00CC`, 16 MiB ARAM size, 162 MHz bus clock, 486 MHz CPU clock, `bi2.bin`
  at `0x817F_E000`, boot Timebase ticks at `0x30D8`, progressive flag at `0x30E4`, and default
  `rfi` instructions at all 15 PowerPC exception vectors).
- **`boot::InitialCpuState::for_gc`** supplies exact BS2 Gekko CPU startup registers (`MSR =
  0x0000_2032`, `HID0 = 0x0011_C464`, `HID1 = 0x8000_0000`, `HID2 = 0xE000_0000`, `IBAT0`/`DBAT0`
  cached MEM1, `DBAT1` uncached MEM1/EFB/MMIO, and NTSC/PAL `r1`/`r2`/`r13` pointers).
- **`boot::prepare_apploader_boot` & `ApploaderSession`** load the disc Apploader from `0x2440`
  to `0x8120_0000`, install the `OSReport` `blr` stub (`0x8130_0000`) and PowerPC trampoline
  (`0x8130_0020`), and drive `app_entry -> app_init -> app_main (disc reads) -> app_close -> PC`.
- **`exec::DolImage` & `exec::ElfImage`** parse and load standalone GameCube `.dol` and 32-bit
  big-endian PowerPC `.elf` binaries directly into MEM1 with BSS zeroing.

## Savestates

`Sram` (`SRAM` v1), `ExiIplDevice` (`EIPL` v1), and `ApploaderSession` implement
`forge_state::Stateful` with pinned `StateIo::probe().shape_hash()` unit tests. Static font ROM
data is excluded from savestates.

## Open Questions

- Verify on a real GameCube whether any retail title reads undocumented bytes outside `0x0000..0x0100`,
  `0x001A_FF00..0x001F_A14D`, or `0x001F_CF00..0x001F_F475` in the EXI IPL ROM space.
