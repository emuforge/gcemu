# Gekko Dynamic Recompiler (`gc-jit`)

`gc-jit` is `gcemu`'s native `x86_64` (+ SSE2) and `AArch64` (+ NEON) dynamic recompiler for the
Nintendo GameCube IBM Gekko (PowerPC 750CXe) CPU. It is built directly on `forge-jit-memory` for
W^X / `MAP_JIT` executable code allocation across Linux, Android, macOS Apple Silicon, and Windows.

`gc-jit` is one of the named crates permitted to contain `unsafe` code (isolated to entering
compiled blocks and patching branch links inside `forge_jit_memory::CodeMemory`), with
`#[deny(unsafe_op_in_unsafe_fn)]` and `// SAFETY:` comments on every `unsafe` block.

## Ring-Partitioned Code Cache (`code_parts.rs`)

Executable memory is allocated once via `forge_jit_memory::CodeMemory` and divided into **8 ring
partitions of 2 MiB each** (16 MiB total, configurable via `GekkoJit::with_partitions`):

- Partition 0 reserves its prefix for permanent ABI trampolines (`enter`, `exit`, `dispatch`,
  `uncompiled`).
- When the active partition has fewer than `MAX_BLOCK_BYTES` (32 KiB) left, the allocator advances
  to the next partition. On wrap-around, only the oldest partition is reclaimed (`Dropped`): every
  block inside it is removed from the dispatch table and all incoming direct jumps from surviving
  partitions are unlinked back to their `uncompiled` stubs before new bytes are written.
- A wide tagged direct-mapped dispatch table (`262,144` x 16-byte `DispatchEntry` slots indexed by
  `(pc >> 2) & 0x3FFFF`) accelerates indirect branches (`bclr`, `bcctr`) in O(1).

## Self-Modifying Code Coherency (`smc.rs`)

GameCube titles frequently load overlays, apploaders, and DOL segments into 24 MiB MEM1, and
often place mutable globals on the same 4 KiB page as compiled code. `gc-jit` maintains a
two-level SMC bitmap covering MEM1:

- **Level 1 (`code_pages[6145]`):** 1 byte per 4 KiB physical page, tested inline on the hot path
  of every compiled MEM1 store in a single byte load.
- **Level 2 (`word_bitmap`):** 1 bit per 32-bit physical instruction word (`98,304` x `u64`),
  checked out-of-line whenever Level 1 hits a mixed code+data 4 KiB page. Stores targeting data
  words resume natively with zero Rust exit; only genuine instruction-word overwrites exit with
  `exit_reason::SMC`, invalidate the page, unlink incoming direct jumps, and step via `gc-cpu`.
  DMA and `icbi` calls to `GekkoJit::invalidate_range(phys, len)` also consult `word_bitmap` to
  skip data-only pages.

## Native Lowering and Block Chaining

### `x86_64` Backend (`x64.rs`, `backend_x64.rs`)

- **ABI & Register Pinning:** Supports both System V AMD64 (`rdi`/`rsi`) and Win64 (`rcx`/`rdx`)
  calling conventions. Pins `&mut JitContext` in `rbp`, `Gekko::gpr` in `r12`, `Bus::mem1` in
  `r13`, live `cycles` in `r14`, and `limit` in `r15`, with O(1) direct-mapped `dispatch` entry
  bypassing `HashMap` lookups on the hot loop.
- **Natively Lowered Instructions:**
  - Integer ALU (`addi`, `addis`, `addic[.]`, `subfic`, `mulli`, `add[.]`, `addc[.]`, `adde[.]`,
    `addze[.]`, `addme[.]`, `subf[.]`, `subfc[.]`, `subfe[.]`, `subfze[.]`, `subfme[.]`, `neg[.]`,
    `mullw[.]`, `mulhw[.]`, `mulhwu[.]`, `divw[.]`, `divwu[.]`, logical ops, `cntlzw[.]`,
    `extsb[.]`, `extsh[.]`, `slw[.]`, `srw[.]`, `sraw[.]`, `srawi[.]`, `cmp`, `cmpl`, `cmpi`,
    `cmpli`).
  - Rotates and masks (`rlwimi[.]`, `rlwinm[.]`, `rlwnm[.]`).
  - Condition Register, MSR, cache, and fast SPRs (`crand`..`crxor`, `mcrf`, `mfcr`, `mtcrf`,
    `mfmsr`, inline `mtmsr` fast path for `MSR.EE`/`MSR.RI` toggling when no interrupt is pending,
    `mfspr`/`mtspr` for `LR`/`CTR`/`XER`/`SRR0`/`SRR1`/`SPRG0..3`/`GQR0..7`/`DAR`/`DSISR`,
    `dcbst`/`dcbf`/`dcbi` no-ops, and inline `dcbz` MEM1 32-byte zeroing).
  - Inline big-endian MEM1 loads and stores (`lbz*`, `lhz*`, `lha*`, `lwz*`, `stb*`, `sth*`,
    `stw*`, `lhbrx`, `lwbrx`, `sthbrx`, `stwbrx`, `lmw`, `stmw`, `lfs*`, `lfd*`, `stfs*`, `stfd*`,
    `stfiwx`, and full quantized `psq_l*`/`psq_lx*`/`psq_st*`/`psq_stx*` across all valid GQR
    types `f32`/`u8`/`u16`/`i8`/`i16` and 6-bit signed scales) supporting real mode
    (`MSR.DR == 0`) and arbitrary supervisor BAT splits covering 24 MiB MEM1 at `0x8000_0000` /
    `0xC000_0000` (including retail GameCube OS's 16 MiB + 8 MiB `DBAT0..3` layout), with
    out-of-line **inline 32-byte Write Gather Pipe (`0xCC00_8000`) staging** in `JitContext` for
    `stb`/`sth`/`stw`/`stfs`/`stfd`/`psq_st` vertex bursts and clean interpreter fallback for
    MMIO, EFB, Locked L1, and page-table misses.
  - Inline SSE2 + runtime-detected VEX-128 FMA3 scalar FPU (`fadd`, `fsub`, `fmul`, `fdiv`,
    `fadds`, `fsubs`, `fmuls`, `fdivs`, `fmadd`, `fmsub`, `fnmadd`, `fnmsub`, `fmadds`, `fmsubs`,
    `fnmadds`, `fnmsubs`, exact 32-entry table `fres`/`frsqrte`, full rounding `frsp`, `fctiwz`
    including `+/-0.0`, `fcmpu`, `fcmpo`, `fsel`, `fmr`, `fabs`, `fnabs`, `fneg`) and Paired
    Singles (`ps_add`, `ps_sub`, `ps_mul`, `ps_div`, `ps_sum0`, `ps_sum1`, `ps_muls0`, `ps_muls1`,
    `ps_madd`, `ps_msub`, `ps_nmadd`, `ps_nmsub`, `ps_madds0`, `ps_madds1`, exact 32-entry table
    `ps_res`/`ps_rsqrte`, `ps_cmpu0/1`, `ps_cmpo0/1`, `ps_sel`, `ps_mr`, `ps_neg`, `ps_abs`,
    `ps_nabs`, `ps_merge00/01/10/11`) with full `FPSCR.NI` support, exact `FPSCR.FPRF` updates,
    and automatic fallback on NaN, Inf, subnormals, 2Sum halfway ties, or non-25-bit `frC`
    operands.
  - **2-Way Static Block Chaining, Page-Boundary Chaining, & O(1) Idle Wait-Loop Fast-Forwarding:**
    `b`, `bc`, and blocks ending at a 4 KiB page boundary or `MAX_BLOCK_INSNS` emit 5-byte
    patchable `jmp rel32` slots patched in-place once targets compile. Unconditional `b .` loops
    and general 1..=8 instruction side-effect-free idempotent MEM1/register polling self-loops
    (`(written_gprs & read_before_write_gprs) == 0`) advance `cycles` to `limit` in O(1) with
    exact per-iteration cycle alignment.
  - **Interpreter Fallback:** Rare/complex instructions (`lsw*`/`stsw*`, `rfi`, `sc`, non-float
    quantized `psq_*`, `OE=1`, exceptions, and MMU updates) cleanly commit prior cycles and hand
    off to `gc-cpu::Gekko::step`.

### `AArch64` + NEON Backend (`a64.rs`, `backend_a64.rs`)

- Wired directly into `GekkoJit` on `#[cfg(target_arch = "aarch64")]` (Linux ARM64, Android ARM64,
  macOS Apple Silicon `MAP_JIT`, Windows ARM64) sharing the same ring-partitioned `CodeParts`,
  `SmcBitmap`, direct-mapped dispatch table, and in-place `b rel26` link/unlink lifecycle as
  `x86_64`.
- Emits AAPCS64 prologues/epilogues (`X19`..`X23` pinned context, GPR, MEM1, cycles, limit),
  integer ALU (including exact PowerPC `slw`/`srw` zeroing when `(rB & 0x20) != 0` via
  `tst w1, #0x20` + `csel`), rotates, `rev`/`rev16` big-endian swaps, dynamically patched `b.cc`
  cycle-limit guards + `b rel26` block links, `b .` O(1) wait-loop skips, and 128-bit NEON
  `.2d`/`.2s` Paired Singles instructions (`fadd.2d`, `fsub.2d`, `fmul.2d`, `fneg.2d`, `fabs.2d`,
  `fcvtn`, `fcvtl`, `trn1.2d`, `trn2.2d`, `ext.16b`).

## Differential Equivalence Checker

`GekkoJit::run_checked` runs any guest slice through both the native JIT and a cloned `gc-cpu`
interpreter on a cloned `Bus`, asserting bit-for-bit equality across all 32 GPRs, all 32 paired
FPRs, `CR`, `XER`, `FPSCR`, `LR`, `CTR`, `PC`, `cycles`, and MEM1.
