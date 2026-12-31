# Digital Signal Processor (Macronix DSP) and Audio Interface

How the Nintendo GameCube's 81 MHz Macronix 16-bit DSP, ARAM DMA engine, Audio
DMA (`AID`), and Audio Interface (`AI` / DTK streaming) work, how `crates/gc-dsp`
emulates them with `#![forbid(unsafe_code)]`, and where its facts and legal
replacement ROMs come from.

## Hardware Overview and Clock Domains

Flipper integrates a custom 16-bit Macronix DSP running at **81 MHz**
(`GEKKO_HZ / 6`, `gc_types::clock::Domain::DSP`) alongside a dedicated **16 MiB
ARAM** bus, an Audio DMA engine (`0x0C00_5030`), and an Audio Interface
(`0x0C00_6C00`) driving 32 kHz or 48 kHz stereo PCM to the DAC.

| Domain / Event | Frequency / Period | Exact 486 MHz Gekko Cycles |
|---|---|---|
| Macronix DSP core clock | `81,000,000 Hz` (`GEKKO_HZ / 6`) | `6` cycles per DSP instruction |
| Active LLE catch-up slice | `2,100` DSP instructions | `12,600` Gekko cycles (`LLE_SLICE_CYCLES`) |
| `CR_INIT_CODE` clear delay | `130` timebase ticks (`40.5 MHz`) | `1,560` Gekko cycles (`130 * 12`) |
| ARAM DMA transfer rate | 32-byte burst | `246` Gekko cycles per 32-byte block |
| Audio DMA (`AID`) at 32 kHz | 4,000 blocks/s (8 stereo frames / 32 B) | `121,500` Gekko cycles per block |
| Audio DMA (`AID`) at 48 kHz | 6,000 blocks/s (8 stereo frames / 32 B) | `81,000` Gekko cycles per block |
| Initial `INT_AID` delay on enable | Startup latency | `200` Gekko cycles |
| DTK ADPCM block (`AIS`) at 48 kHz | 28 stereo samples (32 B) | `283,500` Gekko cycles |
| DTK ADPCM block (`AIS`) at 32 kHz | 28 stereo samples (32 B) | `425,250` Gekko cycles |

## DSP Address Spaces

The Macronix DSP uses a Harvard architecture with separate 16-bit word-addressed
instruction memory (IMEM) and data memory (DMEM):

| Region | Address Space (16-bit words) | Size | Notes |
|---|---|---|---|
| **IRAM** | IMEM `0x0000..=0x0FFF` | 8 KiB (`4,096` words) | Writable via DSP internal DMA (`IDMAIn`), initialized to `HALT` (`0x0021`) on reset |
| **IROM** | IMEM `0x8000..=0x8FFF` | 8 KiB (`4,096` words) | Read-only boot ROM; reset vector `0x8000` (`free_dsp_rom` v0.4) |
| **DRAM** | DMEM `0x0000..=0x0FFF` | 8 KiB (`4,096` words) | Working scratchpad RAM, DMA-accessible from MEM1 (`DDMAIn` / `DDMAOut`) |
| **DROM (COEF)** | DMEM `0x1000..=0x17FF` | 4 KiB (`2,048` words) | Read-only 4-tap polyphase resampling coefficient tables (`dsp_coef.bin`), mirrored at `0x1800..=0x1FFF` |
| **IFX registers** | DMEM `0xFF00..=0xFFFF` | 256 words | Mailboxes, DSP internal DMA, ARAM/ADPCM accelerator, ADPCM coefficients, `DIRQ` |

DMEM is partitioned into four 1,024-word banks (`addr & 0xFC00`). When parallel
dual-load extended opcodes (`LD*`, `LDAX*`) read from `AR[sreg]` and `AR3` in
the same 1,024-word bank (`(ar[sreg] ^ ar[3]) & 0xFC00 == 0`), real hardware
returns the first read's value for both destinations (`is_same_mem_area` quirk),
which both `gc-dsp` and [gc-dsp-jit](dsp-jit.md) preserve exactly.

## Register File, Circular Addressing, and Status Register

### Register Map (`0x00..=0x1F`)

| Index | Register | Width | Role |
|---|---|---|---|
| `0x00..=0x03` | `AR0..AR3` | 16-bit | Indirect DMEM address pointers (`AR3` is the secondary pointer for `LD*`/`LDAX*`/`LS*`/`SL*`) |
| `0x04..=0x07` | `IX0..IX3` | 16-bit (signed) | Index / stride registers for `NR`, `SN`, `LN`, `ADDARN`, `SUBARN`, and `*N`/`*M`/`*NM` ext ops |
| `0x08..=0x0B` | `WR0..WR3` | 16-bit | Circular wrap masks (initialized to `0xFFFF` on reset for linear 16-bit wrap) |
| `0x0C..=0x0F` | `ST0..ST3` | 16-bit | Hardware stack tops: `ST0` call/return, `ST1` data/saved `SR`, `ST2` loop end PC, `ST3` loop count |
| `0x10..=0x11` | `AC0.H`, `AC1.H` | 8-bit signed | Upper 8 guard bits (`bits 32..=39`) of 40-bit accumulators `AC0` / `AC1` |
| `0x12` | `CR` | 8-bit (`0x00FF`) | Configuration / high-byte page base for 8-bit short addressing (`LRS`/`SRS`/`SRSH`) |
| `0x13` | `SR` | 16-bit | Status register (`SR_100` bit 8 always forced to `0` on write) |
| `0x14..=0x17` | `PRODL`, `PRODM`, `PRODH`, `PRODM2` | 16 / 16 / 8 / 16-bit | Split 40-bit multiplier product (`prod = PRODL + (PRODM << 16) + (PRODH << 32) + (PRODM2 << 16)`) |
| `0x18..=0x1B` | `AX0.L`, `AX1.L`, `AX0.H`, `AX1.H` | 16-bit | Two 32-bit secondary accumulators (`AX0`, `AX1`) feeding multiplier inputs |
| `0x1C..=0x1D` | `AC0.L`, `AC1.L` | 16-bit | Low 16 bits (`bits 0..=15`) of `AC0` / `AC1` |
| `0x1E..=0x1F` | `AC0.M`, `AC1.M` | 16-bit | Mid 16 bits (`bits 16..=31`) of `AC0` / `AC1` (saturates to `0x7FFF`/`0x8000` on read and sign-extends on write when `SR.S40 = 1`) |

### Circular Addressing (`WR0..WR3`)

Each address register `AR[r]` pairs with wrap register `WR[r]`. When `WR[r] == 0xFFFF`,
increment/decrement wraps cleanly modulo 65,536. For arbitrary `WR[r] != 0xFFFF`,
hardware defines a power-of-two window mask `m = (WR[r] | 1) << 1` (selecting
all bits up through the next power of two above `WR[r]`):

- **Increment by +1 (`IAR`, `IR`, `L`, `S`, etc.):** Compute `nar = ar + 1`.
  If `(nar ^ ar) > ((wr | 1) << 1)`, subtract `wr + 1` to wrap back to the
  circular buffer base.
- **Decrement by -1 (`DAR`, `DR`):** Compute `nar = ar + wr`. If
  `((nar ^ ar) & ((wr | 1) << 1)) > wr`, subtract `wr + 1`.
- **Signed stride add/sub (`ADDARN`, `SUBARN`, `NR`, `LN`, `SN`, `*N`/`*M`):**
  Sign-extend `ix = IX[r] as i16` and apply the hardware bit-boundary wrap check
  using `mx = (wr | 1) << 1` and `dar = (nar ^ ar ^ ix) & mask`, wrapping by
  `±(wr + 1)` whenever the step crosses the circular window boundary (handling
  `ix == -32768` cleanly).

### Status Register (`SR`) Bit Definitions

| Bit | Mask | Name | Semantics |
|---|---|---|---|
| `0` | `0x0001` | `C` (`SR_CARRY`) | Arithmetic carry / borrow flag (`SR_CMP_MASK`) |
| `1` | `0x0002` | `O` (`SR_OVERFLOW`) | Signed 40-bit arithmetic overflow (`SR_CMP_MASK`) |
| `2` | `0x0004` | `Z` (`SR_ARITH_ZERO`) | Result equals zero (`SR_CMP_MASK`) |
| `3` | `0x0008` | `S` (`SR_SIGN`) | Result is negative (bit 39 for 40-bit ops, bit 15 for 16-bit ops) (`SR_CMP_MASK`) |
| `4` | `0x0010` | `AS` (`SR_OVER_S32`) | 40-bit accumulator value does not fit in signed 32-bit (`val != (val as i32) as i64`) (`SR_CMP_MASK`) |
| `5` | `0x0020` | `TT` (`SR_TOP2BITS`) | Bits 31 and 30 of accumulator (or bits 15 and 14 for 16-bit ops) are equal (`SR_CMP_MASK`) |
| `6` | `0x0040` | `LZ` (`SR_LOGIC_ZERO`) | Set by `ANDF`/`ANDCF` logic test ops (and `SBSET`/`SBCLR` bit 0) |
| `7` | `0x0080` | `OUI` (`SR_OVERFLOW_STICKY`) | Sticky latch of `SR_OVERFLOW` (cleared only by explicit `SR` write or `SBCLR #1`) |
| `8` | `0x0100` | `SR_100` | Unimplemented hardware bit; forced to `0` on writes to `$SR` |
| `9` | `0x0200` | `IE` (`SR_INT_ENABLE`) | Global enable for internal DSP exceptions (vectors `0x0002..=0x000C`) |
| `11` | `0x0800` | `EIE` (`SR_EXT_INT_ENABLE`) | Secondary external interrupt enable bit (note: bit 7 external IRQ fires independently of `IE`) |
| `13` | `0x2000` | `AM` (`SR_MUL_MODIFY`) | Multiplier shift mode: `0` = `M2` (multiply result shifted left by 1, default for Q1.15 fixed point), `1` = `M0` (unshifted) |
| `14` | `0x4000` | `SXM` (`SR_40_MODE_BIT`) | `1` = 40-bit saturation/sign-extension mode (`SET40`), `0` = 16-bit mode (`SET16`) |
| `15` | `0x8000` | `SU` (`SR_MUL_UNSIGNED`) | `1` = `MULX` treats `AX0.L`/`AX1.L` as unsigned (`SET15`), `0` = signed (`CLR15`) |

Bits `0..=5` form `SR_CMP_MASK = 0x003F`, which arithmetic and shift
instructions overwrite unconditionally (preserving bit 7 `SR_OVERFLOW_STICKY`
on add/sub/cmp operations).

### Hardware Stacks, Hardware Loops, and Exceptions

Four dedicated 32-deep circular stacks back `ST0..ST3`:
- **`ST0` (Call stack):** Pushed by `CALL`/`CALLR`, exceptions, and hardware
  loop entry (stores loop start PC); popped by `RET`, `RTI`, and loop exit.
- **`ST1` (Data / `SR` stack):** General data stack plus automatic `SR` save on
  exception entry and restore on `RTI`.
- **`ST2` (Loop end PC)** and **`ST3` (Loop counter):** Pushed by `LOOP`,
  `LOOPI`, `BLOOP`, and `BLOOPI`. When the instruction whose last word sits at
  `ST2` finishes and `ST3 != 0`, `ST3` decrements; if non-zero, `PC` branches
  back to `ST0`, otherwise `ST0`, `ST2`, and `ST3` are popped. A zero initial
  count skips the loop body immediately (`PC = end_pc + 1`).

| Exception Bit | Vector PC | Source | Masking |
|---|---|---|---|
| Bit 1 | `0x0002` | `StackOverflow` (stack pointer overflow/underflow) | Requires `SR.IE` (`0x0200`) |
| Bit 3 | `0x0006` | `AccelRawReadOverflow` (raw `ACDRAW` read reached `ACEA`) | Requires `SR.IE` (`0x0200`) |
| Bit 4 | `0x0008` | `AccelRawWriteOverflow` (raw `ACDRAW` write completed) | Requires `SR.IE` (`0x0200`) |
| Bit 5 | `0x000A` | `AccelSampleReadOverflow` (`ACCOV`: ADPCM/PCM sample hit `ACEA`) | Requires `SR.IE` (`0x0200`) |
| Bit 7 | `0x000E` | `ExternalInterrupt` (`CR_EXTERNAL_INT` from Gekko CPU) | Unmasked by `SR.IE` (`0x80` always checked) |

When an enabled exception fires, the DSP pushes `PC` onto `ST0`, pushes `SR`
onto `ST1`, clears `SR.IE`, clears the taken exception bit, and vectors to
`vector_index * 2`.

### Parallel Main + Extended Opcode Pipeline

Most DSP ALU and multiplier opcodes execute a 16-bit instruction combining one
`MainOp` (125 total opcodes) and one parallel `ExtOp` (25 opcodes: `DR`, `IR`,
`NR`, `MV`, `S`, `SN`, `L`, `LN`, `LS*`, `SL*`, `LD*`, `LDAX*`):
1. **Pre-main (`ExtOp` read & address update):** Any `ExtOp` memory reads/writes
   sample the pre-instruction `AR`, `AC`, and `DMEM` values, update `AR0..3`
   immediately, and stage register destination values into deferred writebacks.
2. **Main (`MainOp`):** Executes using the pre-`ExtOp` accumulator/AX register
   values and updates `AC0`/`AC1`/`PROD`/`SR`.
3. **Post-main (`ExtOp` register commit):** Commits staged `ExtOp` destination
   writes (`AX0`/`AX1`/`AC0`/`AC1`) so parallel loads overwrite the target
   register after `MainOp` consumes its old value.

## Internal IFX Register Map (`0xFF00..=0xFFFF`)

| DMEM Addr | Offset | Name | Access | Behavior |
|---|---|---|---|---|
| `0xFFA0..0xFFAF` | `0xA0..0xAF` | `COEF_A1_0..A2_7` | R/W | 8 pairs of signed 16-bit ADPCM predictor coefficients (`a1`, `a2`) |
| `0xFFC9` | `0xC9` | `IFX_DSCR` | R/W | DSP DMA control: bit 0 = direction (`0` MEM1->DSP, `1` DSP->MEM1), bit 1 = target (`0` DRAM, `1` IRAM) |
| `0xFFCB` | `0xCB` | `IFX_DSBL` | R/W | DSP DMA transfer length in bytes (writing triggers immediate internal DMA; `IDMAIn` bumps `iram_gen`) |
| `0xFFCD` | `0xCD` | `IFX_DSPA` | R/W | DSP DMA destination/source word address in DRAM or IRAM |
| `0xFFCE..0xFFCF` | `0xCE..0xCF` | `IFX_DSMAH` / `IFX_DSMAL` | R/W | DSP DMA 32-bit MEM1 physical address (`mem1_phys`) |
| `0xFFD1` | `0xD1` | `IFX_FORMAT` | R/W | Accelerator sample format: bits `0..=1` size (`0` = 4-bit ADPCM, `1` = 8-bit PCM, `2` = 16-bit PCM), bits `2..=3` decode mode |
| `0xFFD3` | `0xD3` | `IFX_ACDRAW` | R/W | Raw ARAM read/write at `current_address` (advances address; raises `AccelRawReadOverflow` / `AccelRawWriteOverflow`) |
| `0xFFD4..0xFFD5` | `0xD4..0xD5` | `IFX_ACSAH` / `IFX_ACSAL` | R/W | Accelerator loop start address (`30`-bit mask `0x3FFF_FFFF`) |
| `0xFFD6..0xFFD7` | `0xD6..0xD7` | `IFX_ACEAH` / `IFX_ACEAL` | R/W | Accelerator loop end address (`30`-bit mask `0x3FFF_FFFF`) |
| `0xFFD8..0xFFD9` | `0xD8..0xD9` | `IFX_ACCAH` / `IFX_ACCAL` | R/W | Accelerator current playback address (`0xBFFF_FFFF` mask) |
| `0xFFDA` | `0xDA` | `IFX_PRED_SCALE` | R/W | ADPCM header byte (`0x7F` mask): bits `4..=6` predictor index (`0..7`), bits `0..=3` scale shift (`1 << scale`) |
| `0xFFDB` | `0xDB` | `IFX_YN1` | R/W | Signed 16-bit ADPCM history sample `y[n-1]` |
| `0xFFDC` | `0xDC` | `IFX_YN2` | R/W | Signed 16-bit ADPCM history sample `y[n-2]`; writing clears the `reads_stopped` (`ACCOV`) latch |
| `0xFFDD` | `0xDD` | `IFX_ACDSAMP` | R | Decodes and returns next ADPCM/PCM16/PCM8 sample, updates `yn1`/`yn2`/`pred_scale`, and latches `ACCOV` (`0x000A`) on loop end |
| `0xFFDE` | `0xDE` | `IFX_GAIN` | R/W | Signed 16-bit PCM gain multiplier (`0x0800` = 1.0x) |
| `0xFFDF` | `0xDF` | `IFX_ACIN` | R/W | MMIO PCM input sample register |
| `0xFFEF` | `0xEF` | `IFX_AMDM` | R/W | ARAM DMA mode / status mirror |
| `0xFFFB` | `0xFB` | `IFX_DIRQ` | W | Writing bit 0 (`1`) asserts `INT_DSP` onto CPU `DSP_CONTROL` (`PiIrq::DSP`) |
| `0xFFFC..0xFFFD` | `0xFC..0xFD` | `IFX_DMBH` / `IFX_DMBL` | R/W | DSP-to-CPU mailbox (writing `DMBL` sets bit 31 unread flag) |
| `0xFFFE..0xFFFF` | `0xFE..0xFF` | `IFX_CMBH` / `IFX_CMBL` | R/W | CPU-to-DSP mailbox (reading `CMBL` clears bit 31 unread flag) |

## CPU MMIO Register Maps

### DSP, ARAM DMA, and Audio DMA (`0x0C00_5000` / `0xCC00_5000`, 16-bit)

| Offset | Register | Access | Fields and Behavior |
|---|---|---|---|
| `+0x00..+0x02` | `DSP_MAIL_TO_DSP_HI` / `LO` | R/W | CPU -> DSP 32-bit mailbox (`CMBH`/`CMBL`); writing `LO` sets bit 31 unread flag |
| `+0x04..+0x06` | `DSP_MAIL_FROM_DSP_HI` / `LO` | R | DSP -> CPU 32-bit mailbox (`DMBH`/`DMBL`); reading `LO` clears bit 31 unread flag |
| `+0x0A` | `DSP_CONTROL` | R/W | Bits `0x0C07` shared with DSP core (`bit 0` `CR_RESET`, `bit 1` `CR_EXTERNAL_INT`, `bit 2` `CR_HALT`, `bit 10` `CR_INIT_CODE`, `bit 11` `CR_INIT`); W1C IRQ flags `INT_AID` (`0x0008`), `INT_ARAM` (`0x0020`), `INT_DSP` (`0x0080`); IRQ masks `INT_AID_MASK` (`0x0010`), `INT_ARAM_MASK` (`0x0040`), `INT_DSP_MASK` (`0x0100`); read-only `DMAState` (`0x0200`). Any unmasked active bit asserts `PiIrq::DSP`. |
| `+0x12` | `AR_INFO` | R/W | ARAM size/layout info (`(AR_INFO & 0xF) == 4` enables 4 MiB mirroring) |
| `+0x16` | `AR_MODE` | R | Read-only `1` (ARAM initialized and ready) |
| `+0x1A` | `AR_REFRESH` | R/W | ARAM DRAM refresh rate (power-on default `156`) |
| `+0x20..+0x22` | `AR_DMA_MMADDR_H` / `L` | R/W | 32-byte aligned MEM1 physical address (`0x01FF_FFE0`) |
| `+0x24..+0x26` | `AR_DMA_ARADDR_H` / `L` | R/W | 32-byte aligned ARAM address (64 MiB mirror space, 16 MiB populated) |
| `+0x28..+0x2A` | `AR_DMA_CNT_H` / `L` | R/W | Bit 31 direction (`0` = MEM1->ARAM, `1` = ARAM->MEM1), bits `0..=30` byte count; writing `CNT_L` starts DMA (`DMAState = 1`, completes after `(len / 32) * 246` Gekko cycles, raising `INT_ARAM`). Unpopulated `>= 16 MiB` ARAM reads zero-fill MEM1 while advancing both address registers. |
| `+0x30..+0x32` | `AUDIO_DMA_START_HI` / `LO` | R/W | 32-byte aligned MEM1 source address for Audio DMA (`AID`) |
| `+0x36` | `AUDIO_DMA_CONTROL_LEN` | R/W | Bit 15 = `Enable`, bits `0..=14` = transfer length in 32-byte (8 stereo frame) blocks. Pulls big-endian `[Right, Left]` `i16` pairs from MEM1 at 4 kHz (32 kHz) or 6 kHz (48 kHz) and raises `INT_AID` when `remaining_blocks` reaches `0` (reloading from `START` / `LEN`). |
| `+0x3A` | `AUDIO_DMA_BLOCKS_LEFT` | R | Zero-based count of remaining 32-byte blocks in the active AID transfer |

### Audio Interface (`0x0C00_6C00` / `0xCC00_6C00`, 32-bit)

| Offset | Register | Access | Bit Layout and Behavior |
|---|---|---|---|
| `+0x00` | `AI_CONTROL` | R/W | `bit 0` `PSTAT` (DTK streaming enable), `bit 1` `AISFR` (`0`=32 kHz, `1`=48 kHz, power-on `1`), `bit 2` `AIINTMSK`, `bit 3` `AIINT` (W1C), `bit 4` `AIINTVLD`, `bit 5` `SCRESET` (write 1 resets `AI_SAMPLE_COUNTER`), `bit 6` `AIDFR` (`0`=48 kHz, `1`=32 kHz, power-on `1`). Asserts `PiIrq::AI` when `(AIINT & AIINTMSK) != 0`. |
| `+0x04` | `AI_VOLUME` | R/W | Bits `0..=7` = left DTK volume (`0..255`), bits `8..=15` = right DTK volume (`0..255`) |
| `+0x08` | `AI_SAMPLE_COUNTER` | R | Counts elapsed AIS stereo samples while `PSTAT = 1` |
| `+0x0C` | `AI_INTERRUPT_TIMING` | R/W | Sample counter target; crossing this threshold latches `AIINT` (if `AIINTVLD = 1`) |

## Step-by-Step Walkthrough: Booting `free_dsp_rom` and Streaming Audio

1. **Power-on and unhalt:** The CPU clears `CR_HALT` (`DSP_CONTROL` bit 2) and
   sets `CR_RESET` (`bit 0`). The DSP jumps to `PC = 0x8000` in embedded
   `free_dsp_rom` v0.4 (`WR0..3 = 0xFFFF`).
2. **Boot handshake:** `free_dsp_rom` initializes registers, writes the ready
   signature `0x8071_FEED` to `IFX_DMBH` / `IFX_DMBL` (`0xFFFC`/`0xFFFD`), and
   enters a pure polling loop waiting on `IFX_CMBH` bit 15.
3. **IRAM microcode upload:** The CPU sends a 10-mail upload sequence
   (`0x80F3_A001` IRAM MEM1 address, `0x80F3_C002` IRAM length, `0x80F3_B002`
   DRAM address, `0x80F3_D001` start PC, etc.). `free_dsp_rom` programs
   `IFX_DSMAH`/`DSMAL`/`DSPA`/`DSCR`/`DSBL`, triggering `IDMAIn` from MEM1 into
   IRAM (which bumps `DspLle::iram_gen()` so derived caches and `gc-dsp-jit`
   invalidate IRAM), then jumps into the uploaded audio microcode.
4. **Audio DMA (`AID`) output:** The microcode mixes voices from ARAM (via
   `IFX_ACDSAMP` / `IFX_ACDRAW` and `DROM` polyphase coefficients) into a
   big-endian `[R, L]` stereo ring buffer in MEM1 and signals the CPU via
   `IFX_DIRQ` (`INT_DSP`). The CPU arms `AUDIO_DMA_START` and
   `AUDIO_DMA_CONTROL_LEN` (`bit 15 = 1`). Every `121,500` cycles (32 kHz) or
   `81,000` cycles (48 kHz), `AudioDma` fetches 32 bytes (8 stereo frames),
   byte-swaps `[R, L]` into host `[L, R]`, mixes any scaled DTK `StreamADPCM`
   samples from `AI`, and emits interleaved stereo `i16` frames to `AudioSink`.

## How `gc-dsp` Emulates It

- **Legal free DSP ROMs (Commandment 3):** `gc-dsp` embeds Dolphin's clean-room
  `free_dsp_rom` v0.4 (`data/dsp_rom.bin`, 8,192 bytes, byte-swapped Adler-32
  `0xe789b5a5`; `data/dsp_coef.bin`, 4,096 bytes, byte-swapped Adler-32
  `0xa4a575f5`) via `include_bytes!` and verifies both checksums in unit tests.
  No Nintendo DSP ROM is required.
- **Selectable LLE backend (`DspMode::Lle`):**
  - Pre-decoded 8-byte `DecodedInst` caches for both IRAM and IROM (invalidated
    automatically on IRAM DMA, reset, or savestate load).
  - Compact register-only `ExtWb` deferred writeback for parallel extended ops
    and `WR == 0xFFFF` fast paths.
  - Derived 64-slot Fibonacci-hashed `CompiledLoop` cache for straight-line
    hardware loops (`<= 32` instructions) with backward-liveness dead-`SR_CMP_MASK`
    elision (preserving sticky overflow), `PureOp::MaddLdaxN` FIR tap fusion,
    and exact cold IFX bailout before mutating architectural state.
  - Static bounded-DFS detection and runtime fixed-point idempotence verification
    of side-effect-free polling loops (`1..=16` instructions), fast-forwarding
    exact integer iterations in O(1) and suppressing idle slice wakeups until a
    mailbox, control, or interrupt event arrives.
  - Accelerated transparently by the native `x86_64` / `aarch64` dynamic
    recompiler in [gc-dsp-jit](dsp-jit.md).
- **Default HLE backend (`DspMode::Hle`):** Implements retail GameCube
  microcodes only via `HashEctor` CRC classification: `ROM` (`0x8071_FEED`),
  `INIT` (`0x8054_4348`), `CARD` (`0x65d6cc6f`), `GBA` (`0xdd7e72d5`),
  `Zelda` / JAudio (`0x2fcdf1ec`, `0x86840740`, `0x6ca33a6d`, `0x6ba3b3ea`,
  `0x24b22038`, `0xdf059f68`, `0x4be6a5cb`, `0x267fd05a`, `0x42f64ac4`,
  `0x56d36052`), and GameCube `AX` (`0x3ad3b7ac`, `0x3daf59b9`, `0x4e8a8b21`,
  `0x07f88145`, `0xe2136399`, `0x3389a79e`), with `MailHandler` queueing and
  `0xCDD1_0001` (`MAIL_NEW_UCODE`) 10-mail task switching. All voice mixing runs
  voice-outer over pre-allocated buffers with zero hot-loop heap allocations.
  All Wii (`AXWii`, `NO_ARAM` Zelda) and Triforce paths are excluded.
- **Scheduling and savestates:** `Dsp` implements `gc_types::DspInterface`,
  `gc_types::Timed` (returning `NEVER` when idle and verified with
  `lazy_matches_stepped`), and `forge_state::Stateful` (versioned `DSP0` v1
  section with pinned shape hash `0xea63_86ff_2085_cdc1`).

## Known Gaps and Simplifications

- DSP internal DMA (`IDMAIn`/`DDMAIn`/`DDMAOut` via `IFX_DSBL`) transfers
  synchronously when `IFX_DSBL` is written rather than stretching across
  individual bus cycles, matching Dolphin's LLE behavior.
- Exact per-instruction pipeline stalls between multi-word IRAM fetches and
  DRAM refresh cycles are not modeled; every DSP instruction executes in 1
  Macronix DSP cycle (6 Gekko cycles).

## References

- Dolphin Emulator Project (`53f2f92cea5b38fb5cc3308a9a1c13ad04842ecf`,
  `GPL-2.0-or-later`): `Core/DSP/*`, `Core/HW/DSP.{cpp,h}`, `Core/HW/DSPLLE/*`,
  `Core/HW/DSPHLE/*`, `Core/HW/AudioInterface.{cpp,h}`,
  `Core/HW/StreamADPCM.{cpp,h}`, and `docs/DSP/free_dsp_rom/` (`dsp_rom.ds`,
  `generate_coefs.py`).
- Additional copyrights noted in Dolphin sources: Duddie & Tratax (DSP core),
  hcs & destop (`in_cube` DTK `StreamADPCM`), and the Dolphin `free_dsp_rom`
  authors (LM, delroth, stgn, ligfx, Tilka, Pokechu22).
