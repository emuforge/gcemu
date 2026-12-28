# Gekko CPU (`gc-cpu`)

The Nintendo GameCube's main processor is an IBM **Gekko** (PowerPC 750CXe derivative, `PVR =
0x0008_3214`) clocked at **486 MHz**. It is a 32-bit big-endian superscalar PowerPC core extended
with a 2x32-bit Paired Singles SIMD floating-point unit, 8 Graphics Quantization Registers
(`GQR0..GQR7`), a 16 KiB software-lockable L1 data cache with a dedicated DMA engine, and a
128-byte Write Gather Pipe feeding Flipper's GX command FIFO.

`gc-cpu` (`crates/gc-cpu`) implements a portable, `#![forbid(unsafe_code)]`, zero-allocation
interpreter monomorphized over `gc_types::Bus`. It serves both as the fallback execution engine
and as the bit-exact reference oracle for [`gc-jit`](jit.md).

## Clocks and Timers

All timing derives from the single 486 MHz Gekko `Cycle` counter (`gc_types::clock`):

| Clock Domain | Frequency | Exact Ratio to Gekko | Source Constant |
|---|---|---|---|
| Gekko CPU core | 486 MHz | 1:1 (`Cycle`) | `GEKKO_HZ = 486_000_000` |
| 1T-SRAM main memory bus | 324 MHz | 2/3 of Gekko | `SRAM_1T_BUS_HZ = 324_000_000` |
| Flipper front-side bus | 162 MHz | 1/3 of Gekko (`Domain::BUS`) | `FLIPPER_BUS_HZ = 162_000_000` |
| Macronix DSP & ARAM | 81 MHz | 1/6 of Gekko (`Domain::DSP`) | `DSP_HZ = 81_000_000` |
| Timebase (`TBU`:`TBL`) & Decrementer (`DEC`) | 40.5 MHz | 1/12 of Gekko (`TIMER_RATIO = 12`) | `TIMEBASE_HZ = 40_500_000` |

- **Timebase (`TBU` / `TBL`):** 64-bit monotonic counter derived lazily as
  `(cycles - tb_base_cycle) / 12 + tb_base_value`. Readable in user and supervisor modes via
  `mftb` (`TBR 268` = `TBL`, `TBR 269` = `TBU`) and writable in supervisor mode via `mtspr`
  (`SPR 284` = `TL_W`, `SPR 285` = `TU_W`), which re-anchors `tb_base_cycle` and `tb_base_value`.
- **Decrementer (`DEC`, `SPR 22`):** 32-bit signed down-counter running at 40.5 MHz. Reading
  `DEC` returns `dec_base_value.wrapping_sub(((cycles - dec_base_cycle) / 12) as u32)`. Writing a
  non-negative value (`bit 31 == 0`) schedules a one-shot Decrementer exception (`0x0900`) at
  `cycles + value * 12` (the exact transition from `0` to `0xFFFF_FFFF`). Writing a negative
  value (`bit 31 == 1`, such as `0xFFFF_FFFF`) cancels any pending timer event
  (`next_event() == u64::MAX`), and a software `mtspr DEC` that transitions bit 31 from `0` to
  `1` latches `exc_bits::DECREMENTER` immediately. Delivery waits until `MSR.EE == 1`.

## Architectural Register File

### General-Purpose, Condition, and Control Registers

- **32 GPRs (`r0..r31`):** 32-bit integer registers. In base-plus-displacement and indexed
  addressing modes (plus `addi`/`addis`), `rA = 0` encodes literal `0` rather than `r0`.
- **Condition Register (`CR`, 32 bits):** Eight 4-bit big-endian fields `CR0..CR7`, where
  `CR[i]` occupies bits `(31 - 4*i)..=(28 - 4*i)` with bit weights `LT = 8` (bit 3), `GT = 4`
  (bit 2), `EQ = 2` (bit 1), and `SO/UN = 1` (bit 0).
- **Fixed-Point Exception Register (`XER`, `SPR 1`):**
  - `SO` (`bit 31`, `0x8000_0000`): Sticky Summary Overflow, copied into `CR0[SO]` on `Rc = 1`
    and `CR[crfd][SO]` on integer compares.
  - `OV` (`bit 30`, `0x4000_0000`): Overflow from `OE = 1` arithmetic; setting `OV` also latches `SO`.
  - `CA` (`bit 29`, `0x2000_0000`): Carry out from `addic`, `subfic`, `addc`/`adde`/`addme`/
    `addze`, `subfc`/`subfe`/`subfme`/`subfze`, and `sraw`/`srawi`.
  - `BYTE_CMP_MASK` (`bits 15:8`, `0x0000_FF00`) and `BYTE_COUNT_MASK` (`bits 6:0`, `0x0000_007F`,
    used by `lswx`/`stswx`).
- **Link Register (`LR`, `SPR 8`) and Count Register (`CTR`, `SPR 9`):** 32-bit branch target
  and loop counter registers (`LR & !3` and `CTR & !3` form indirect branch targets).

### Paired Floating-Point Registers (`f0..f31`) and `FPSCR`

Every FPR is a 128-bit `Fpr { ps0: u64, ps1: u64 }` pair storing two IEEE-754 double-precision
values (`f64` bit patterns):

- Standard double-precision instructions (`lfd`, `fadd`, `fmul`, `fmr`, `fsel`, `fctiwz`, etc.)
  read and write `ps0` while preserving `ps1` verbatim.
- Standard single-precision instructions (`lfs`, `fadds`, `fmuls`, `fmadds`, `fres`, `frsp`, etc.)
  round their result to single precision, widen to `f64`, and duplicate that bit pattern into
  both `ps0` and `ps1` (preserving the Paired Singles duplicate invariant when `HID2.PSE == 1`).
- Paired Singles instructions operate simultaneously on `(ps0, ps1)`.

`FPSCR` (32 bits) controls rounding, Non-IEEE mode, and exception flags:

| Bits (LSB=0) | Mask | Field | Meaning |
|---|---|---|---|
| `31` | `0x8000_0000` | `FX` | Sticky floating-point exception summary |
| `30` | `0x4000_0000` | `FEX` | Enabled exception summary (`OR` of `XX/ZX/UX/OX/VX` & enables) |
| `29` | `0x2000_0000` | `VX` | Invalid operation summary |
| `28..25` | `0x1E00_0000` | `OX`, `UX`, `ZX`, `XX` | Overflow, Underflow, Zero Divide, Inexact sticky flags |
| `24..19` | `0x01F8_0000` | `VXSNAN`..`VXVC` | Detailed invalid-operation cause flags |
| `18` | `0x0004_0000` | `FR` | Fraction Rounded (magnitude increased during rounding) |
| `17` | `0x0002_0000` | `FI` | Fraction Inexact |
| `16` | `0x0001_0000` | `FPRF.C` | Class bit (distinguishes `-0.0`, denormals, qNaN; **preserved** by `fcmpu`/`fcmpo`/`ps_cmp*`!) |
| `15..12` | `0x0000_F000` | `FPCC` (`FL`/`FG`/`FE`/`FU`) | Result sign/class and compare outcome (written to `CR[crfd]` on `fcmpu`/`fcmpo`/`ps_cmp*`) |
| `10..8` | `0x0000_0700` | `VXSOFT`, `VXSQRT`, `VXCVI` | Software, square-root, and integer-convert invalid flags |
| `7..3` | `0x0000_00F8` | `VE`, `OE`, `UE`, `ZE`, `XE` | Exception enable masks |
| `2` | `0x0000_0004` | `NI` | Non-IEEE mode: flushes single-precision subnormals to signed zero (including pre-rounding FTZ) |
| `1..0` | `0x0000_0003` | `RN` | Rounding mode: `0` = nearest-even, `1` = toward zero, `2` = +Inf, `3` = -Inf |

### Gekko Hardware Implementation & Quantization SPRs

- **`HID0` (`SPR 1008`):** Cache and execution controls. `ICE` (`bit 15`), `DCE` (`bit 14`, gates
  `dcbz` fast-zeroing), `ILOCK` (`bit 13`), `DLOCK` (`bit 12`), and self-clearing flash
  invalidates `ICFI` (`bit 11`) and `DCFI` (`bit 10`, cleared immediately on `mtspr HID0`).
- **`HID1` (`SPR 1009`):** Read-only PLL clock ratio (`GEKKO_HID1_DEFAULT = 0x8000_0000`, 3x 162 MHz).
- **`HID2` (`SPR 920`):** Gekko extensions (`WRITE_MASK = 0xF0FF_0000`):
  - `LSQE` (`bit 31`, `0x8000_0000`): Enables D-form quantized loads/stores (`psq_l`/`psq_lu`/
    `psq_st`/`psq_stu`).
  - `WPE` (`bit 30`, `0x4000_0000`): Enables the Write Gather Pipe at `WPAR`.
  - `PSE` (`bit 29`, `0x2000_0000`): Enables Paired Singles arithmetic and indexed `psq_*x` ops.
  - `LCE` (`bit 28`, `0x1000_0000`): Enables the 16 KiB Locked L1 Data Cache at `0xE000_0000`.
  - `DMAQL` (`bits 27:24`, `0x0F00_0000`): Read-only Locked L1 DMA queue length (always `0`
    because DMA completes synchronously).
- **`HID4` (`SPR 1011`):** `SBE` (`bit 25`, `0x0200_0000`) enables extended BATs `IBAT4..7` and
  `DBAT4..7` (`SPR 560..575`).
- **`GQR0..GQR7` (`SPR 912..919`):** Paired Singles quantization descriptors packed as:
  - `LD_SCALE` (`bits 29:24`): 6-bit two's-complement shift `s` in `-32..=31`; dequantization
    multiplies loaded integers by `2^(-s)`.
  - `LD_TYPE` (`bits 18:16`): Load data format (`0` = `f32`, `4` = `u8`, `5` = `u16`, `6` = `i8`,
    `7` = `i16`; types `1..=3` are reserved and treated as `f32`).
  - `ST_SCALE` (`bits 13:8`): 6-bit two's-complement shift `s`; quantization multiplies `f32`
    lanes by `2^(+s)` before saturating to the target integer range.
  - `ST_TYPE` (`bits 2:0`): Store data format (same encoding as `LD_TYPE`).
- **`WPAR` (`SPR 921`):** Write Gather Pipe physical page address (`bits 31:5`, default
  `0x0C00_8000`); bit 0 (`BNE`) is read-only `0` (empty). Writing `WPAR` resets the 128-byte
  WGP staging buffer.
- **`DMAU` (`SPR 922`) & `DMAL` (`SPR 923`):** Locked L1 DMA engine (`DMAU[31:5]` = MEM1 base,
  `DMAU[4:0]` = upper length bits; `DMAL[31:5]` = Locked L1 offset, `DMAL[4]` = direction
  `0 = Store L1->MEM1` / `1 = Load MEM1->L1`, `DMAL[3:2]` = lower length bits, `DMAL[1]` = `DMA_T`
  trigger, `DMAL[0]` = `DMA_F` flush). Total 32-byte blocks = `(DMAU[4:0] << 2) | DMAL[3:2]`,
  where `0` transfers `128` blocks (4,096 bytes).
- **`ECID_U/M/L` (`SPR 924..926`):** Read-only 96-bit chip ID (`0x0D96_E200`, `0x1840_C00D`,
  `0x82BB_08E8`).
- **Performance Monitors (`MMCR0`/`MMCR1`/`PMC1..4`/`SIA`, `SPR 952..958`)** and user-mode
  read-only aliases (`UMMCR0`/`UMMCR1`/`UPMC1..4`/`USIA`, `SPR 936..942`).

## Instruction Set and Hardware FP Nuances

`gc-cpu` executes the complete retail GameCube Gekko ISA:

- **Integer ALU, Shifts, & Rotates (`alu.rs`):** All add/subtract/negate forms with exact
  `XER.CA`/`OV`/`SO` and `CR0`; `mulli`, `mullw`, `mulhw`, `mulhwu`, `divw` (including hardware
  divide-by-zero and `INT_MIN / -1` results), `divwu`; logical ops; `cntlzw`, `extsb`, `extsh`;
  `slw`, `srw`, `sraw`, `srawi` (6-bit shift count `rB & 63`, yielding `0` or sign-fill for
  `>= 32`); `rlwimi`, `rlwinm`, `rlwnm` (including wrapping `ME < MB` masks); `cmp`/`cmpl`/
  `cmpi`/`cmpli`; `tw`/`twi`.
- **Branches & CR (`branch.rs`):** `b`/`ba`/`bl`/`bla`, `bc`/`bca`/`bcl`/`bcla`, `bclr`, `bcctr`,
  all 8 CR bit logical ops (`crand`..`crxor`), `mcrf`, `mfcr`, `mtcrf`, `mcrxr`.
- **Memory & Cache (`load_store.rs`):** Byte, halfword, word, byte-reversed (`lhbrx`/`lwbrx`/
  `sthbrx`/`stwbrx`), multiple (`lmw`/`stmw`), string (`lswi`/`lswx`/`stswi`/`stswx`), atomic
  reservation (`lwarx`/`stwcx.`), external control (`eciwx`/`ecowx`), and cache/sync ops
  (`dcbf`, `dcbi`, `dcbst`, `dcbt`, `dcbtst`, `dcbz`, `dcbz_l`, `dcba`, `icbi`, `sync`, `isync`,
  `eieio`, `tlbie`, `tlbsync`).
- **IEEE-754 FPU & Paired Singles (`fpu.rs`, `paired.rs`):**
  - All 4 `FPSCR.RN` rounding modes implemented in pure safe Rust via error-free transformations.
  - **25-bit `frC` Truncation (`force_25bit`):** Single-precision multiplies and FMAs (`fmuls`,
    `fmadds`, `fmsubs`, `fnmadds`, `fnmsubs`, `ps_mul*`, `ps_madd*`, `ps_msub`, `ps_nmadd`,
    `ps_nmsub`) round the `frC` multiplier operand to a 25-bit significand before multiplication.
  - **Single-Rounding FMA Tie-Breaking (Ole Moller 2Sum):** Computing `a * c +/- b` in `f64` and
    rounding to `f32` can double-round when the `f64` sum lands on an exact 29-bit halfway point
    (`bits & 0x1FFF_FFFF == 0x1000_0000`). Both `gc-cpu` and `gc-jit` detect this tie and compute
    the exact residual via Ole Moller's 2Sum (`a' = b_sign - val`, `b' = val + a'`,
    `err = fma(a, c, a') + (b_sign - b')`), nudging the LSB by `+/-1` according to `sign(err) ^
    sign(val)` so rounding to `f32` matches Gekko's infinitely precise single-rounded FMA.
  - **Exact Hardware Reciprocal Tables:** `fres`/`ps_res` and `frsqrte`/`ps_rsqrte` use Gekko's
    exact 32-entry `[base, dec]` lookup tables (`FRES_TABLE`, `FRSQRTE_TABLE`).
  - **Non-IEEE Mode (`FPSCR.NI`):** Flushes single-precision subnormal results to signed zero,
    including Gekko's pre-rounding subnormal flush on single-precision arithmetic (`fmadds` et al.).
  - **Quantized Paired Singles (`psq_l*`, `psq_st*`):** Scalar (`W = 1`, setting `ps1 = 1.0`) and
    paired (`W = 0`) loads/stores across all 5 valid GQR types (`f32`, `u8`, `u16`, `i8`, `i16`)
    with 6-bit signed power-of-two scaling, `f32` FTZ on Type 0 stores, and integer saturation.

## MMU, Locked L1 Cache, and Write Gather Pipe (`mmu.rs`)

### Address Translation Order (Step by Step)

1. **Real Mode (`MSR.IR == 0` for fetch, `MSR.DR == 0` for data):** Effective address `EA` maps
   1:1 to physical address `PA = EA`.
2. **Block Address Translation (`IBAT0..3`, `DBAT0..3`, plus `4..7` when `HID4.SBE == 1`):**
   Each BAT pair encodes upper `BEPI` (`bits 31:17`), block length mask `BL` (`bits 12:2`,
   covering `128 KiB` to `256 MiB`), supervisor/user valid bits `VS`/`VP` (`bits 1:0`), and lower
   `BRPN` (`bits 31:17`), `WIMG` (`bits 6:3`), and protection `PP` (`bits 1:0`). `gc-cpu`
   pre-decodes active BATs into 32,768-entry 128 KiB lookup tables for O(1) translation of
   standard retail mappings (`0x8000_0000` cached MEM1, `0xC000_0000` uncached MEM1, `0xCC00_0000`
   Flipper MMIO, `0xE000_0000` Locked L1).
3. **Segment + Hashed Page Table Walk (on BAT miss):** `SR[EA >> 28]` supplies `T` (direct-store
   fault), `Ks`/`Kp`, `N` (no-execute), and 24-bit `VSID`. A 2-way 64-set software TLB (separate
   I-TLB and D-TLB, invalidated by `tlbie`, `mtsr`, `mtsrin`, and `mtspr SDR1`) caches
   translations; TLB misses walk the primary (`H = 0`) and secondary (`H = 1`) 64-byte PTEGs
   rooted at `SDR1`, updating `R` (referenced) and `C` (changed) bits and checking `PP`.

### Locked L1 Data Cache (`0xE000_0000`) & Write Gather Pipe (`0xCC00_8000`)

- **Locked L1:** When `HID2.LCE == 1`, physical addresses `0xE000_0000..0xE000_4000` (and `dcbz_l`
  zeroing 32-byte lines) access a dedicated 16 KiB array inside `Gekko` (`locked_l1`) without
  touching `Bus`. `mtspr DMAL` with `DMA_T = 1` transfers 32-byte blocks between `locked_l1` and
  physical MEM1 via `Bus`.
- **Write Gather Pipe:** When `HID2.WPE == 1`, stores targeting the physical `WPAR` page
  (default `0x0C00_8000`, virtual `0xCC00_8000`) append big-endian bytes into a 128-byte staging
  ring (`wgp_buf`); whenever `>= 32` bytes accumulate, 32-byte bursts flush to
  `Bus::write_gather_pipe` (advancing `PI_FIFO_WPTR` and feeding Flipper GX).

## Exceptions, `MSR`, and `SRR0` / `SRR1`

`MSR` layout (32 bits): `POW` (`18`), `ILE` (`16`), `EE` (`15`), `PR` (`14`), `FP` (`13`),
`ME` (`12`), `FE0` (`11`), `SE` (`10`), `BE` (`9`), `FE1` (`8`), `IP` (`6`, selects
`0xFFF0_0xxx` vs `0x0000_0xxx`), `IR` (`5`), `DR` (`4`), `PM` (`2`), `RI` (`1`), `LE` (`0`).

On exception entry: `SRR0 = pc` (faulting instruction for synchronous exceptions, next PC for
`sc` and async interrupts), `SRR1 = (msr & 0x87C0_FFFF) | cause_bits`, `MSR.LE = MSR.ILE`, and
`MSR &= !0x0004_EF36` (`EE`, `PR`, `FP`, `FE0/1`, `SE`, `BE`, `IR`, `DR`, `RI`, `POW` cleared).
`rfi` restores `MSR = (MSR & !0x87C0_FFFF) | (SRR1 & 0x87C0_FFFF) & !POW` and jumps to `SRR0 & !3`.

| Vector Offset | Exception | Masking / Cause |
|---|---|---|
| `0x0100` | System Reset | Non-maskable |
| `0x0200` | Machine Check | `MSR.ME` |
| `0x0300` | Data Storage Interrupt (DSI) | Sets `DAR` + `DSISR` |
| `0x0400` | Instruction Storage Interrupt (ISI) | Sets `SRR1` fault bits |
| `0x0500` | External Interrupt | Masked by `MSR.EE`; driven by `PI_INTSR & PI_INTMR` |
| `0x0600` | Alignment | Unaligned FP / `lwarx` / `stwcx.` / `dcbz`; sets `DAR` + `DSISR` |
| `0x0700` | Program | Illegal opcode, privileged op in user mode, trap `tw`/`twi`, enabled FP exception |
| `0x0800` | Floating-Point Unavailable | Any FP/PS op while `MSR.FP == 0` |
| `0x0900` | Decrementer | Masked by `MSR.EE`; latched on `DEC` `0 -> -1` |
| `0x0C00` | System Call (`sc`) | Synchronous (`SRR0 = pc + 4`) |
| `0x0F00` | Performance Monitor | Masked by `MSR.EE` |

## Wait-Loop Fast-Forwarding and Savestates

- **Wait-Loop Fast-Forwarding (`wait.rs`):** `run_slice` detects short side-effect-free backward
  loops (`b .`, unchanged-state RAM polls, monotonic `mftb` delay loops) and skips whole
  iterations in O(1) up to `min(deadline, dec_fire_cycle, mftb_target)`, leaving final iterations
  to execute normally for cycle-exact equivalence.
- **Savestates (`CPU0` v1):** `Gekko` serializes all GPRs, FPRs, CR, XER, FPSCR, MSR, PC/NPC,
  SPRs, TLB sets, Timebase/DEC anchors, Locked L1, and WGP staging buffer; derived BAT tables
  rebuild on load (layout pinned by `StateIo::probe().shape_hash()`).

## Known Gaps and Sources

- **Not modeled:** L1/L2 cache line timing penalties (cache ops except `dcbz`/`dcbz_l`/`icbi`
  behave as architectural no-ops), `SE` single-step / `BE` branch trace exceptions, and
  performance-monitor hardware event counting (`PMC1..4` remain writable storage).
- **Sources:** IBM *Gekko RISC Microprocessor User's Manual*, PowerPC 750CXe / 32-bit PEM, and
  Dolphin Emulator (`Source/Core/Core/PowerPC/`, `Common/FloatUtils.*`, `HW/GPFifo.cpp`,
  `HW/SystemTimers.cpp`, `GPL-2.0-or-later`, pinned commit in [ATTRIBUTION.md](../../ATTRIBUTION.md)).
