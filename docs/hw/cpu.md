# Gekko CPU (`gc-cpu`)

The Nintendo GameCube's main processor is an IBM **Gekko** (PowerPC 750CXe derivative) clocked at
**486 MHz**. It is a 32-bit big-endian PowerPC core extended with a 2x32-bit Paired Singles SIMD
floating-point unit, 8 Graphics Quantization Registers (`GQR0`..`GQR7`), a 16 KiB software-lockable
L1 data cache with DMA engine, and a 128-byte Write Gather Pipe feeding Flipper's GX command FIFO.

`gc-cpu` implements a portable, `#![forbid(unsafe_code)]`, zero-allocation interpreter monomorphized
over `gc_types::Bus`.

## Clocks and Timers

All timing uses the single 486 MHz Gekko `Cycle` counter (`gc_types::clock`):

| Clock | Frequency | Exact Ratio |
|---|---|---|
| Gekko CPU core | 486 MHz | 1:1 (`Cycle`) |
| Flipper front-side bus | 162 MHz | 1/3 of Gekko |
| PowerPC Timebase (`TBU`:`TBL`) & Decrementer (`DEC`) | 40.5 MHz | 1/12 of Gekko (`TIMER_RATIO = 12`) |

- **Timebase (`TBU`/`TBL`):** Derived lazily from `(cycles - tb_base_cycle) / 12 + tb_base_value`.
  Readable in user mode via `mftb` (SPR 268/269) and writable in supervisor mode via `mtspr`
  (SPR 284/285).
- **Decrementer (`DEC`):** Counts down at 40.5 MHz. Writing a non-negative value (`bit 31 == 0`)
  schedules a one-shot Decrementer exception (`0x0900`) at `cycles + value * 12` (matching
  Dolphin's `SystemTimers::DecrementerSet`), delivered once `MSR.EE == 1`. Writing a negative
  value (`bit 31 == 1`, such as `0xFFFF_FFFF`) disables the pending event (`next_event() == u64::MAX`)
  instead of scheduling a 106-second wrap, while software `mtspr DEC` transitions from `bit 31 == 0`
  to `1` latch `0x0900` immediately. `Gekko::next_event()` reports the exact next `DEC` fire cycle
  (or `u64::MAX` when disabled) to the scheduler.

## Instruction Set Coverage

`gc-cpu` decodes and executes the complete retail GameCube Gekko ISA:

- **Integer ALU & Rotates:** All add/subtract/negate forms with exact `XER.CA`, `XER.OV`, sticky
  `XER.SO`, and `CR0` updates; `mulli`, `mullw`, `mulhw`, `mulhwu`, `divw` (including divide-by-zero
  and `INT_MIN / -1` Gekko hardware overflow results), `divwu`; logical ops, `cntlzw`, `extsb`,
  `extsh`, `slw`, `srw`, `sraw`, `srawi`; rotate-and-mask (`rlwimi`, `rlwinm`, `rlwnm`) including
  wrapping `ME < MB` masks; `cmp`/`cmpl`/`cmpi`/`cmpli`; `tw`/`twi`.
- **Branches & Condition Register:** `b`/`ba`/`bl`/`bla`, `bc`/`bca`/`bcl`/`bcla`, `bclr`, `bcctr`,
  all 8 CR bit logical ops (`crand`, `crandc`, `creqv`, `crnand`, `crnor`, `cror`, `crorc`,
  `crxor`), `mcrf`, `mfcr`, `mtcrf`, and `mcrxr`.
- **Loads, Stores, and Cache Ops:** Byte, halfword (zero and sign-extended), and word loads/stores
  with D/U/X/UX addressing; byte-reversed (`lhbrx`, `lwbrx`, `sthbrx`, `stwbrx`); multiple
  (`lmw`, `stmw`); string (`lswi`, `lswx`, `stswi`, `stswx`); atomic reservation (`lwarx`,
  `stwcx.`); external control (`eciwx`, `ecowx`); and cache/sync instructions (`dcbf`, `dcbi`,
  `dcbst`, `dcbt`, `dcbtst`, `dcbz`, `dcbz_l`, `dcba`, `icbi`, `sync`, `isync`, `eieio`, `tlbie`,
  `tlbsync`).
- **IEEE-754 FPU:** Full double and single precision arithmetic (`fadd`, `fsub`, `fmul`, `fdiv`,
  `fmadd`, `fmsub`, `fnmadd`, `fnmsub`), `fmr`, `fabs`, `fnabs`, `fneg`, `fsel`, `frsp`, `fctiw`,
  `fctiwz`, `fcmpu`, `fcmpo`, `mffs`, `mcrfs`, `mtfsb0`, `mtfsb1`, `mtfsfi`, `mtfsf`.
  - All 4 IEEE-754 rounding modes (`FPSCR.RN`) are implemented in pure safe Rust using error-free
    residual adjustments (2Sum / FMA remainders).
  - Single-precision FMAs emulate Gekko's 25-bit `frC` truncation and single-rounding tie-breaking
    via Ole Moller's 2Sum correction.
  - `fres` and `frsqrte` use Gekko's exact 32-entry hardware approximation tables.
  - Non-IEEE mode (`FPSCR.NI`) flushes subnormal outputs to signed zero, including Gekko's
    pre-rounding single-precision subnormal flush quirk.
- **Gekko Paired Singles:** All 25 SIMD arithmetic, merge, select, reciprocal, and compare ops
  (`ps_add`, `ps_sub`, `ps_mul`, `ps_div`, `ps_madd`, `ps_msub`, `ps_nmadd`, `ps_nmsub`,
  `ps_madds0/1`, `ps_muls0/1`, `ps_sum0/1`, `ps_merge00/01/10/11`, `ps_mr`, `ps_neg`, `ps_abs`,
  `ps_nabs`, `ps_sel`, `ps_res`, `ps_rsqrte`, `ps_cmpu0/1`, `ps_cmpo0/1`) plus quantized loads and
  stores (`psq_l`, `psq_lu`, `psq_lx`, `psq_lux`, `psq_st`, `psq_stu`, `psq_stx`, `psq_stux`)
  supporting `GQR0`..`GQR7` types (`f32`, `u8`, `u16`, `i8`, `i16`), 6-bit signed power-of-two
  scales, paired (`W = 0`) and scalar (`W = 1`, `ps1 = 1.0`) modes, and `HID2.PSE` / `HID2.LSQE`
  privilege gating.

## MMU, Locked L1 Cache, and Write Gather Pipe

- **BAT Translation:** `IBAT0..3` and `DBAT0..3` (plus `IBAT4..7` and `DBAT4..7` when
  `HID4.SBE == 1`) are pre-decoded into 32,768-entry 128 KiB lookup tables, giving O(1) translation
  for standard GameCube mappings (`0x8000_0000` cached MEM1, `0xC000_0000` uncached MEM1,
  `0xCC00_0000` Flipper MMIO, `0xE000_0000` Locked L1) while checking `MSR.PR` (`VS`/`VP`) and `PP`
  protection bits.
- **Segment Registers and Page Table Walk:** On BAT miss, `SR0..15` and `SDR1` drive a 2-way
  64-set software TLB (separate data and instruction TLBs, invalidated by `tlbie`, `mtsr`,
  `mtsrin`, and `mtspr SDR1`) backed by primary (`H = 0`) and secondary (`H = 1`) hashed PTEG walks
  in physical memory, updating `R`/`C` bits and enforcing `SR.N` no-execute and `Ks`/`Kp`/`PP`
  permissions.
- **Locked L1 Data Cache:** When `HID2.LCE == 1`, accesses to physical `0xE000_0000..0xE000_4000`
  (and `dcbz_l`) operate on a dedicated 16 KiB buffer. Writing `DMA_L` with `DMA_T = 1` transfers
  1..=128 32-byte blocks (`0` encodes `128` = 4 KiB) between Locked L1 and physical memory.
- **Write Gather Pipe:** When `HID2.WPE == 1`, writes targeting the `WPAR` page (default
  `0x0C00_8000`, virtual `0xCC00_8000`) accumulate in a 128-byte staging buffer and flush 32-byte
  bursts directly to `Bus::write_gather_pipe`. Writing `WPAR` resets the staging buffer.

## Exceptions and Idle Wait-Loop Fast-Forwarding

- **Exceptions:** Supports System Reset (`0x0100`), Machine Check (`0x0200`), DSI (`0x0300`), ISI
  (`0x0400`), External Interrupt (`0x0500`), Alignment (`0x0600`), Program (`0x0700`), FP
  Unavailable (`0x0800`), Decrementer (`0x0900`), System Call (`0x0C00`), and Performance Monitor
  (`0x0F00`), honoring `MSR.IP` (`0x0000_0xxx` vs `0xFFF0_0xxx`), `MSR.EE`, `MSR.ILE`/`LE`,
  `SRR0`, `SRR1`, `DAR`, `DSISR`, and `rfi`.
- **Wait-Loop Fast-Forwarding:** `run_slice` tracks short side-effect-free backward-branch loops
  (`b .`, unchanged-state RAM polling loops, and monotonic `mftb` delay loops) and skips whole
  iterations in O(1) up to `min(deadline, dec_fire_cycle, mftb_target)`, leaving final iterations
  to execute normally so architectural state matches single-stepping bit-for-bit.

## Savestates

`Gekko` implements `forge_state::Stateful` under section tag `CPU0` v1, saving all architectural
registers, SPRs, TLB sets, Timebase/DEC anchors, Locked L1 contents, and Write Gather Pipe staging
buffer. Derived BAT lookup tables and the wait-loop detector are rebuilt on load. The layout is
pinned by a `StateIo::probe().shape_hash()` unit test.

## References

- IBM *Gekko RISC Microprocessor User's Manual* and PowerPC 750CXe / PowerPC Programming
  Environments Manual (32-bit).
- Dolphin Emulator Project (`Source/Core/Core/PowerPC/`, `Common/FloatUtils.*`, `HW/GPFifo.cpp`,
  `HW/SystemTimers.cpp`, `GPL-2.0-or-later`, pinned commit in `ATTRIBUTION.md`), including PearPC
  MMU page table logic by Sebastian Biallas (`GPL-2.0-or-later`).
