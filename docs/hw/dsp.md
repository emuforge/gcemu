# Digital Signal Processor (Macronix DSP) and Audio Interface

How the Nintendo GameCube's Macronix 16-bit DSP, ARAM DMA engine, Audio DMA
(`AID`), and Audio Interface (`AI` / DTK streaming) work, how `gc-dsp` emulates
them, and where its facts and legal replacement ROMs come from.

## Hardware Overview

Flipper integrates a custom 16-bit Macronix DSP running at **81 MHz**
(`GEKKO_HZ / 6`, `gc_types::clock::Domain::DSP`) alongside a dedicated **16 MiB
ARAM** bus, an Audio DMA engine (`0xCC00_5030`), and an Audio Interface
(`0xCC00_6C00`) driving 32 kHz or 48 kHz stereo PCM to the DAC.

### DSP Memories and Registers

| Region | Address space | Size | Notes |
|---|---|---|---|
| IRAM | IMEM `0x0000..=0x0FFF` | 8 KiB (4,096 words) | Writable via DSP internal DMA (`IDMAIn`), initialized to `HALT` (`0x0021`) |
| IROM | IMEM `0x8000..=0x8FFF` | 8 KiB (4,096 words) | Reset vector `0x8000`; boot loader and common mixing routines |
| DRAM | DMEM `0x0000..=0x0FFF` | 8 KiB (4,096 words) | Working scratchpad RAM, DMA-accessible from MEM1 (`DDMAIn` / `DDMAOut`) |
| DROM (COEF) | DMEM `0x1000..=0x17FF` | 4 KiB (2,048 words) | 4-tap polyphase resampling coefficient tables |
| IFX registers | DMEM `0xFF00..=0xFFFF` | 256 words | Mailboxes, DSP DMA, ARAM/ADPCM accelerator, `DIRQ` |

Core register file:
- Four address registers (`AR0..3`), four index/increment registers (`IX0..3`),
  and four circular wrap registers (`WR0..3`, initialized to `0xFFFF`).
- Four hardware stacks (`ST0` call, `ST1` data/`SR`, `ST2` loop end address,
  `ST3` loop counter; depth 32).
- Two 40-bit primary accumulators (`AC0`, `AC1`, composed of 8-bit sign-extended
  `.h`, 16-bit `.m`, and 16-bit `.l`) with optional 40-bit saturation and
  sign-extension (`SR.S40`), two 32-bit secondary accumulators (`AX0`, `AX1`),
  and a split 40-bit multiplier product register (`PRODL`/`PRODM`/`PRODH`/`PRODM2`).
- Status register (`SR`) carrying carry, overflow, sticky overflow, arithmetic
  zero, sign, over-s32, top-2-bits-equal, logic zero, interrupt enables,
  multiply x2/x1 (`M2`/`M0`), 40-bit mode (`SET40`/`SET16`), and unsigned
  `MULX` mode (`SET15`/`CLR15`).

### MMIO Maps

- **DSP and DMA (`0x0C00_5000` / `0xCC00_5000`, 16-bit registers):**
  - `+0x00..+0x06`: CPU-to-DSP (`CMBH`/`CMBL`) and DSP-to-CPU (`DMBH`/`DMBL`)
    32-bit mailboxes. Bit 31 of the high word acts as the unread/ready flag:
    writing the low word sets bit 31, and reading the low word clears bit 31.
  - `+0x0A` (`DSP_CONTROL`): shares bits `0x0C07` (`DSPReset`, `DSPAssertInt`,
    `DSPHalt`, `DSPInitCode`, `DSPInit`) with the DSP core and holds write-1-to-clear
    interrupt flags (`INT_AID` `0x0008`, `INT_ARAM` `0x0020`, `INT_DSP` `0x0080`),
    their enable masks (`0x0010`, `0x0040`, `0x0100`), and `DMAState` (`0x0200`).
    Any unmasked active bit asserts `PiIrq::DSP`.
  - `+0x12..+0x1A`: `AR_INFO`, `AR_MODE` (read-only `1`), `AR_REFRESH` (`156`).
  - `+0x20..+0x2A`: ARAM DMA (`MEM1 <-> 16 MiB ARAM`, 32-byte aligned, hardware
    rate `246` Gekko cycles per 32-byte block, 64 MiB address mirroring, 4 MiB
    mirroring when `(AR_INFO & 0xF) == 4`, and unpopulated `>= 16 MiB` expansion
    reads zero-filling MEM1 while advancing both DMA address registers).
  - `+0x30..+0x3A`: Audio DMA (`AID`), pulling 32-byte (8 stereo frame) big-endian
    `[Right, Left]` PCM blocks from MEM1 at 4 kHz (32 kHz output = `121,500`
    Gekko cycles/block) or 6 kHz (48 kHz output = `81,000` Gekko cycles/block).
- **Audio Interface (`0x0C00_6C00` / `0xCC00_6C00`, 32-bit registers):**
  - `+0x00` (`AI_CONTROL`): `PSTAT` (streaming enable), `AISFR` (0=32 kHz,
    1=48 kHz), `AIINTMSK`, `AIINT` (W1C), `AIINTVLD`, `SCRESET`, and `AIDFR`
    (0=48 kHz, 1=32 kHz).
  - `+0x04` (`AI_VOLUME`): 8-bit left and right DTK streaming volumes.
  - `+0x08` (`AI_SAMPLE_COUNTER`) and `+0x0C` (`AI_INTERRUPT_TIMING`): asserts
    `PiIrq::AI` when `AI_SAMPLE_COUNTER` crosses `AI_INTERRUPT_TIMING`.

## How `gc-dsp` Emulates It

- **Legal free DSP ROMs (Commandment 3):** `gc-dsp` embeds Dolphin's clean-room
  legal replacement `free_dsp_rom` v0.4 (`data/dsp_rom.bin`, 8,192 bytes,
  byte-swapped Adler-32 `0xe789b5a5`; `data/dsp_coef.bin`, 4,096 bytes,
  byte-swapped Adler-32 `0xa4a575f5`) via `include_bytes!` and verifies both
  checksums in unit tests. No Nintendo DSP ROM is required.
- **Default LLE backend (`DspMode::Lle`):** Implements the full 125 main opcodes
  and 25 parallel extended opcodes via an 8-byte pre-decoded instruction cache
  for both IRAM and IROM (`DecodedInst`, derived from raw words and invalidated
  automatically on IRAM DMA, reset, or savestate load), hardware loops
  (`LOOP`/`LOOPI`/`BLOOP`/`BLOOPI`), circular addressing wrap (`WR0..3` with
  non-wrapping `0xFFFF` fast paths), exception vectors (`0x0002..0x000E`) with
  a masked-interrupt fast check (`has_enabled_exception`), internal DMA, and
  the shared ARAM/ADPCM accelerator (`0xFFD1..0xFFDF`). Parallel extended
  opcodes commit `AR0..3` immediately and defer register-only accumulator/AX
  updates through a compact `ExtWb` enum instead of a general writeback log.
  Straight-line hardware loops (`<= 32` instructions) are compiled on first
  entry into a 64-slot Fibonacci-hashed derived cache (`CompiledLoop`) with
  backward-liveness dead-`SR_CMP_MASK` elision (preserving sticky overflow),
  compact 4-byte `PureOp` micro-ops (including run-length `MaddLdaxN` FIR tap
  fusion and 2-op super-op fusion), hoisted local registers and `SR`/product
  state, const-specialized `NO_WRAP` (`WR0..3 == 0xFFFF`) execution, and exact
  cold IFX bailout before mutating architectural state. During IMEM decode, a
  bounded DFS statically tags side-effect-free single- and multi-block polling
  cycles (`1..=16` instructions, including jump-linked wait loops and inner
  polls inside outer hardware loops); at runtime, `run_cycles` verifies dynamic
  purity and full register fixed-point idempotence before fast-forwarding exact
  integer loop iterations in O(1) and suppressing idle slice wakeups until an
  external mailbox, control, or interrupt event arrives, keeping lazy catch-up
  100% bit-identical to single-cycle stepping.
- **Optional HLE backend (`DspMode::Hle`):** Implements retail GameCube
  microcodes only (`ROM`, `INIT`, `Zelda` including *Mario Kart: Double Dash!!*
  CRC `0x2FCDF1EC`, `AX` GameCube, `CARD`, and `GBA`) with a `MailHandler`
  queue and 10-mail `PrepareBootUCode` / `SwapUCode` switching. Mixing runs
  voice-outer over fixed stack/pre-allocated buffers (zero heap allocations in
  hot loops). All Wii (`AXWii`, `NO_ARAM` Zelda) and Triforce paths are excluded.
- **Scheduling and savestates:** `Dsp` implements `gc_types::DspInterface`,
  `gc_types::Timed` (returning `NEVER` when idle and verified with
  `lazy_matches_stepped`), and `forge_state::Stateful` (versioned `DSP0` v1
  section with a pinned shape hash test).

## References

- Dolphin Emulator Project (`53f2f92cea5b38fb5cc3308a9a1c13ad04842ecf`,
  `GPL-2.0-or-later`): `Core/DSP/*`, `Core/HW/DSP.{cpp,h}`, `Core/HW/DSPLLE/*`,
  `Core/HW/DSPHLE/*`, `Core/HW/AudioInterface.{cpp,h}`,
  `Core/HW/StreamADPCM.{cpp,h}`, and `docs/DSP/free_dsp_rom/` (`dsp_rom.ds`,
  `generate_coefs.py`).
- Additional copyrights noted in Dolphin sources: Duddie & Tratax (DSP core),
  hcs & destop (`in_cube` DTK `StreamADPCM`), and the Dolphin `free_dsp_rom`
  authors (LM, delroth, stgn, ligfx, Tilka, Pokechu22).
