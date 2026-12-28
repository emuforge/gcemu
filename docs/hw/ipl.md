# Built-in HLE IPL, EXI RTC/SRAM, and Replacement Firmware (`gc-ipl`)

`gc-ipl` (`crates/gc-ipl`) provides a clean-room, `#![forbid(unsafe_code)]` Nintendo GameCube
Initial Program Loader (BS1/BS2) replacement, EXI Channel 0 Device 1 (MaskROM/RTC/SRAM/UART),
and standalone `.dol`/`.elf` loader so `gcemu` boots retail GameCube discs and homebrew with
zero proprietary Nintendo ROM files (Commandment 3).

## Built-in Legal Replacement Assets

### Replacement System Fonts (`fonts.rs`)

Games calling `OSInitFont` read Yay0-compressed bitmap font blobs over EXI Channel 0 Device 1.
`gc-ipl` embeds clean-room replacement fonts compiled from Google Droid Sans (`Apache-2.0`) via
Dolphin's `gc-font-tool` (`GPL-2.0-or-later`):

| Font | File | Size | IEEE CRC32 | IPL ROM Offset | License |
|---|---|---|---|---|---|
| Shift-JIS (Japanese) | `crates/gc-ipl/data/font_japanese.bin` | 259,626 B | `0x9AC7_F0C7` | `0x001A_FF00` | Google Droid Sans (`Apache-2.0`) / `gc-font-tool` (`GPL-2.0-or-later`) |
| Windows-1252 (ANSI) | `crates/gc-ipl/data/font_western.bin` | 6,478 B | `0x6FE1_F772` | `0x001F_CF00` | Google Droid Sans (`Apache-2.0`) / `gc-font-tool` (`GPL-2.0-or-later`) |

`gc_ipl::fonts::descramble` also implements the hardware LFSR XOR descrambler (reversed by
Segher Boessenkool, 2008) spanning `0x0000_0100..0x001A_FF00` on retail IPL MaskROMs.

### Free DSP ROMs (`free_dsp_rom` v0.4)

Alongside `gc-ipl`, `crates/gc-dsp/src/roms.rs` embeds Dolphin's clean-room legal free DSP
instruction ROM (`dsp_rom.bin`, 8,192 bytes = 4,096 16-bit words) and coefficient ROM
(`dsp_coef.bin`, 4,096 bytes = 2,048 signed `i16` coefficients) v0.4 (`GPL-2.0-or-later`,
verified by pinned byte-swapped Adler-32 checksum tests) so full LLE DSP audio boots cleanly
without any proprietary Nintendo DSP ROM dump (see [dsp.md](dsp.md)).

## EXI Channel 0 Device 1 (`ExiIplDevice`, `exi.rs`)

When EXI Channel 0 asserts chip-select bit 1 (`CS = 2`), the first 4-byte transfer latches a
big-endian command word with `is_write = bit 31` (`0x8000_0000`) and
`address = (cmd >> 6) & 0x01FF_FFFF`, routing subsequent transfers to:

| EXI Address Range | Size | Target |
|---|---|---|
| `0x0000_0000..0x0020_0000` | 2 MiB | Virtual IPL MaskROM: region revision string at `0x0056`, Shift-JIS font at `0x001A_FF00`, ANSI font at `0x001F_CF00` |
| `0x0080_0000..0x0080_0044` | 68 B | Combined 4-byte RTC (`0x00..0x04`) + 64-byte battery-backed SRAM (`0x04..0x44`) |
| `0x0080_0400..0x0080_0450` | 80 B | UART FIFO capturing `OSReport` diagnostic lines |
| `0x00C0_0000..0x00C0_0008` | 8 B | EUART handshake and FIFO |

Wii-only RTC registers (`0x0084_0000`) are intentionally omitted. The RTC counter advances
deterministically as `PowerOn::rtc_gc_secs + (now / 486_000_000)` seconds since the GameCube
epoch `2000-01-01 00:00:00 UTC` (`GC_EPOCH_UNIX = 0x386D_4380`).

## SRAM Layout and Checksums (`sram.rs`)

| Offset | Size | Field | Details |
|---|---|---|---|
| `0x00` | 4 B | `RTC` | Live 32-bit big-endian GameCube epoch seconds |
| `0x04` | 2 B | `checksum` | Big-endian 16-bit additive sum of the 4 words at `0x10..0x18` |
| `0x06` | 2 B | `checksum_inv` | Big-endian 16-bit additive sum of `!word` over `0x10..0x18` |
| `0x08` | 8 B | `ead0` / `ead1` | Extended AD16 / boot flags |
| `0x10` | 4 B | `rtc_bias` | Signed bias added by `OSGetTime` to raw EXI RTC |
| `0x14` | 1 B | `vi_hoffset` | Signed horizontal display offset (`i8`) |
| `0x15` | 1 B | `ntd` | `bit 6` (`0x40`) = EuRGB60 / PAL60 mode |
| `0x16` | 1 B | `language` | System language (`0` English, `1` German, `2` French, `3` Spanish, `4` Italian, `5` Dutch) |
| `0x17` | 1 B | `flags` | `bit 2` (`0x04`) = Stereo audio, `bit 3` (`0x08`) = OOBE complete, `bit 6` (`0x40`) = boot to menu, `bit 7` (`0x80`) = **Progressive Scan (480p)** |
| `0x18` / `0x24` | 12 B each | `flash_id_a` / `flash_id_b` | Memory Card Slot A/B unlock flash IDs (`Sram::set_card_flash_id`) |
| `0x3E` | 2 B | `flash_id_csum` | Slot A/B flash ID checksum bytes |

### Progressive-Scan SRAM Flag Behavior

When `PowerOn::progressive_scan` is enabled, `gc-ipl` sets `SRAM.flags` bit 7 (`0x80`), sets
`OSLowMem` `0x8000_30E4` = `1`, and `gc-bus` sets `VI_DTV_STATUS` (`0x0C00_206E`) bit 0 = `1`.
Titles querying `OSGetProgressiveMode()` and `VIGetDTVStatus()` automatically select 480p
progressive video (54 MHz VI clock) without requiring the user to hold `B` during boot.

## HLE BS2 Boot Sequence, `OSLowMem`, and Apploader (`lowmem.rs`, `boot.rs`)

### Step-by-Step: Retail Disc Boot

1. **Initial Gekko CPU State (`InitialCpuState::for_gc`):**
   - `MSR = 0x0000_2032` (`FP | IR | DR | RI`), `HID0 = 0x0011_C464`, `HID1 = 0x8000_0000`,
     `HID2 = 0xE000_0000` (`LSQE | WPE | PSE`).
   - `IBAT0U/L = 0x8000_1FFF / 0x0000_0002`, `DBAT0U/L = 0x8000_1FFF / 0x0000_0002` (cached
     MEM1), `DBAT1U/L = 0xC000_1FFF / 0x0000_002A` (uncached MEM1/EFB/MMIO, cache-inhibited,
     guarded).
   - NTSC/PAL BS2 stack and small-data pointers: `r1 = 0x8156_6550` (NTSC) / `0x815E_DCA8` (PAL),
     `r2 = 0x8146_5CC0` / `0x814B_5B20`, `r13 = 0x8146_5320` / `0x814B_4FC0`.
2. **`OSLowMem` Initialization (`0x8000_0000..0x8000_3100`, `lowmem::populate_lowmem`):**
   - Copies disc header `boot.bin[0x00..0x20]` to `0x8000_0000`, writes `0x0D15_EA5E` magic at
     `0x0020`, `version = 1` at `0x0024`, physical & simulated MEM1 size (`0x0180_0000`) at
     `0x0028` and `0x00F0`, `bi2.bin` pointer (`0x817F_E000`, copied from disc `0x0440..0x2440`)
     at `0x00F4`, retail console type (`0x0000_0001`) at `0x002C`, TV format (`0` NTSC, `1` PAL,
     `5` EURGB60) at `0x00CC`, ARAM size (`0x0100_0000`) at `0x00D0`, bus clock (`162_000_000`)
     at `0x00F8`, CPU clock (`486_000_000`) at `0x00FC`, boot Timebase ticks at `0x30D8`,
     progressive flag at `0x30E4`, and default `rfi` (`0x4C00_0064`) stubs at all 15 PowerPC
     exception vectors (`0x0100..0x0F00`).
3. **Apploader Execution (`boot::prepare_apploader_boot` & `ApploaderSession`):**
   - Reads the 32-byte Apploader header at disc offset `0x2440` and loads the Apploader binary +
     trailer to `0x8120_0000`.
   - Installs an `OSReport` `blr` (`0x4E80_0020`) stub at `0x8130_0000` and a minimal PowerPC
     trampoline at `0x8130_0020`.
   - Drives the standard 4-stage Apploader ABI:
     1. `app_entry(0x8000_3100, 0x8000_3104, 0x8000_3108)` populates pointers to `app_init`,
        `app_main`, and `app_close`.
     2. `app_init(0x8130_0000)` passes the `OSReport` callback.
     3. Loop `app_main(0x8130_0004, 0x8130_0008, 0x8130_000C)`: each non-zero return specifies
        `(ram_dst, length, disc_offset)` to read from `DiscImage` into MEM1 (loading the game's
        main `.dol`, FST, and `bi2` overrides) until `app_main` returns `0`.
     4. `app_close()` returns the game's main entry point in `r3`, which BS2 jumps to directly.

### Standalone Executable Loaders (`exec.rs`)

- **`DolImage`:** Parses standard GameCube `.dol` headers (up to 7 text and 11 data sections,
  BSS address/length, and entry PC), loading all sections into MEM1 and zeroing BSS.
- **`ElfImage`:** Parses 32-bit big-endian PowerPC `PT_LOAD` ELF program headers directly into
  MEM1 with BSS zeroing.

## Savestates and Open Questions

- **Savestates:** `Sram` (`SRAM` v1), `ExiIplDevice` (`EIPL` v1), and `ApploaderSession`
  implement `forge_state::Stateful` with pinned `StateIo::probe().shape_hash()` tests. Static
  font ROM arrays are excluded from savestates.
- **Open questions:** Verify on real GameCube hardware whether any retail title reads
  undocumented bytes outside `0x0000..0x0100`, `0x001A_FF00..0x001F_A14D`, or
  `0x001F_CF00..0x001F_F475` in EXI IPL ROM space.
- **Sources:** YAGCD BS2/OSLowMem/SRAM specifications, Segher Boessenkool's IPL descrambler, and
  Dolphin Emulator (`Source/Core/Core/Boot/`, `HW/EXI/EXI_DeviceIPL.cpp`, `GPL-2.0-or-later`,
  pinned commit in [ATTRIBUTION.md](../../ATTRIBUTION.md)).
