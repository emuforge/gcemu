# Savestates

How gcemu saves and restores Nintendo GameCube console state using `forge-state`. `gc-core`
serializes the full console deterministically through `Machine::save_state_bytes` and
`Machine::load_state_bytes` while keeping external 16 MiB Slot A and Slot B memory card flash
images and disc images outside savestates (Commandment 6).

## File format and sections

Standalone and `forge-c` savestate files wrap the raw `GCEM` payload with `forge_state::pack`
(emulator name, canonical game ID, and FNV-1a integrity hash). `forge_state::unpack` rejects
corrupted files or states belonging to another emulator or game.

Every section uses a four-byte ASCII tag, a version number, a byte length, and little-endian
unpadded fields.

### Top-level `Machine` layout (`GCEM` v1)

`Machine::state` wraps all machine metadata and subsystem sections inside `GCEM` v1 (pinned
aggregate shape hash `0x26B2_2B35_7C58_1396`):

| Order | Tag | Version | Crate | Pinned `shape_hash` | Contents |
|---|---|---|---|---|---|
| Root | `GCEM` | 1 | `gc-core` | `0x26B2_2B35_7C58_1396` | `PowerOn`, `VideoStandard`, `DeinterlaceMode`, `last_field_even`, `frame_count`, followed by all subsystem sections below |
| 1 | `CPU0` | 1 | `gc-cpu` | `0xF8B5_FF24_23E3_1DFB` | `cycles`, `pc`, `gpr[32]`, `fpr[32]` (`ps0`/`ps1`), `cr`, `xer`, `lr`, `ctr`, `msr`, `fpscr`, `spr`, `sr[16]`, 16 KiB Locked L1 cache, 128-byte WGP buffer, TLBs, `DEC`/`TB`, and pending exception state |
| 2 | `BUS0` | 1 | `gc-bus` | `0x3039_B676_164D_1E45` | 24 MiB `MEM1`, 16 MiB `ARAM`, `EventScheduler` deadlines, `PI`, `MI`, `VI` (timing/registers/display interrupts), `SI` (Joybus channels & 4-port pad protocol state), `EXI` (channels 0..2 registers & Memory Card protocol state, **excluding 16 MiB card flash bytes**), and `AI` |
| 3 | `DI00` | 1 | `gc-dvd` | `0xD3D7_AAC9_31AE_360F` | `DI_SR`, `DI_CVR`, `DI_CMDBUF0..2`, `DI_MAR`, `DI_LENGTH`, `DI_CR`, `DI_IMMBUF`, `DI_CFG`, drive seek/read phase, 1 MiB read-ahead cache cursor, and `DiscSpeed` (external disc image excluded) |
| 4 | `DSP0` | 1 | `gc-dsp` | `0xea63_86ff_2085_cdc1` | `DspMode`, DSP MMIO mailboxes/CSR, ARAM DMA & AI DMA registers/state, DTK `StreamADPCM` decoder state, LLE Macronix DSP registers/stacks/8 KiB IRAM/8 KiB DRAM/accelerator state, and HLE ucode handler state (static `free_dsp_rom` excluded) |
| 5 | `GXXB` | 1 | `gc-gx` / `gc-core` | `0x087F_185A_F64F_6B7B` | Wrapper around the 5 GX sub-sections (`GXCP` v1, `GXXF` v1, `GXBP` v1, `GXPE` v1 including 640x528 EFB color+depth planes, and `GXFF` v1 FIFO buffer) |
| 6 | `EIPL` | 1 | `gc-ipl` | `0x6C5C_2D80_96C8_D850` | Nested `SRAM` v1 (pinned `0x34C3_8558_49A3_2613`, 68-byte RTC + SRAM), `rtc_base_secs`, `pal_header`, EXI command/cursor latch state (static Droid Sans font ROMs excluded) |

Standalone helper sections also pinned in unit tests: `PWR0` v1 (`0xB1AA_DD1F_71EB_41B7` in
`gc-types`) and `APLD` v1 (`0xDAF9_722E_EE17_0EE6` in `gc-ipl`).

## Save and load protocol

- **Single bidirectional function:** Every `Stateful::state(&mut self, io: &mut StateIo)` handles
  both saving and loading so serialization and deserialization cannot drift apart.
- **Renderer portability (`GXXB`):** `ActiveGx` in `gc-core` serializes the authoritative
  `GxFrontend` state (CP/XF/BP/TMEM/PE/EFB/FIFO) in the exact `GXXB` format regardless of whether
  `SoftwareGx` or `VulkanGxBackend` is active, so savestates transfer cleanly between software
  and Vulkan renderers.
- **JIT and scheduler coherency on load:** Loading a state clears `GekkoJit` translated blocks
  and DMA dirty ranges, flushes stale audio samples, re-synchronizes `PiIrq` lines, and refreshes
  `EventScheduler` deadlines.
- **Memory cards never overwritten:** Slot A and Slot B 16 MiB raw flash images live in
  `cards/slot_a.sav` and `cards/slot_b.sav` outside the savestate stream.

## Versioning rules

- Every section's wire layout is pinned by a unit test comparing `StateIo::probe().shape_hash()`
  against a constant literal.
- Before the first stable release, sections remain at version 1 and update their pinned hashes
  when fields change.
- From the first stable release onward, any layout change bumps that section's version while
  preserving backward-compatible readers for all earlier versions.
