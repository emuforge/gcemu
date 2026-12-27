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

GameCube titles frequently load overlays, apploaders, and DOL segments into 24 MiB MEM1. `gc-jit`
maintains a two-level SMC bitmap covering MEM1:

- **Level 1 (`code_pages[6145]`):** 1 byte per 4 KiB physical page, tested inline by every
  compiled MEM1 store in a single byte load. If a store hits a code page, the block exits with
  `exit_reason::SMC`, invalidates the affected page, unlinks incoming direct jumps, and steps the
  store cleanly via `gc-cpu`.
- **Level 2 (`word_bitmap`):** 1 bit per 32-bit physical instruction word so DMA and `icbi` calls
  to `GekkoJit::invalidate_range(phys, len)` skip pages that hold only data.

## Native Lowering and Block Chaining

### `x86_64` Backend (`x64.rs`, `backend_x64.rs`)

- **ABI & Register Pinning:** Supports both System V AMD64 (`rdi`/`rsi`) and Win64 (`rcx`/`rdx`)
  calling conventions. Pins `&mut JitContext` in `rbp`, `Gekko::gpr` in `r12`, `Bus::mem1` in
  `r13`, live `cycles` in `r14`, and `limit` in `r15`.
- **Natively Lowered Instructions:**
  - Integer ALU (`addi`, `addis`, `addic[.]`, `subfic`, `mulli`, `add[.]`, `addc[.]`, `adde[.]`,
    `addze[.]`, `subf[.]`, `neg[.]`, `mullw[.]`, `mulhw[.]`, `mulhwu[.]`, logical ops, `cntlzw[.]`,
    `extsb[.]`, `extsh[.]`, `slw[.]`, `srw[.]`, `srawi[.]`, `cmp`, `cmpl`, `cmpi`, `cmpli`).
  - Rotates and masks (`rlwimi[.]`, `rlwinm[.]`, `rlwnm[.]`).
  - Condition Register and fast SPRs (`crand`..`crxor`, `mcrf`, `mfcr`, `mtcrf`, `mfspr`/`mtspr`
    for `LR`/`CTR`/`XER`).
  - Inline big-endian MEM1 loads and stores (`lbz*`, `lhz*`, `lha*`, `lwz*`, `stb*`, `sth*`,
    `stw*`, `lhbrx`, `lwbrx`, `sthbrx`, `stwbrx`) using `bswap`/`rol16` for real-mode (`MSR.DR == 0`)
    and standard GameCube cached/uncached BAT (`0x8000_0000` / `0xC000_0000`) accesses, with
    out-of-line interpreter fallback for MMIO, EFB, Locked L1, WGP, and page-table misses.
  - Inline SSE2 FPU and Paired Singles (`fadd`, `fsub`, `fmul`, `fsel`, `fmr`, `fabs`, `fnabs`,
    `fneg`, `ps_add`, `ps_sub`, `ps_mul`, `ps_muls0`, `ps_muls1`, `ps_sel`, `ps_mr`, `ps_neg`,
    `ps_abs`, `ps_nabs`, `ps_merge00/01/10/11`) with exact `FPSCR.FPRF` updates and automatic
    out-of-line fallback on NaN, Inf, subnormals, or non-25-bit `frC` operands.
  - **2-Way Static Block Chaining & Self-Loop Back-Edges:** `b` and `bc` emit 5-byte patchable
    `jmp rel32` slots patched in-place once targets compile. Self-loops branch directly to the
    block entry; unconditional `b .` wait loops fast-forward `cycles` to `limit` in O(1).
  - **Interpreter Fallback:** Rare/complex instructions (`lmw`/`stmw`, `lsw*`/`stsw*`, `rfi`, `sc`,
    `psq_*`, `divw`, `fdiv`, `OE=1`, exceptions, and MMU updates) cleanly commit prior cycles and
    hand off to `gc-cpu::Gekko::step`.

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
