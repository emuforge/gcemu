# Gekko Dynamic Recompiler (`gc-jit`)

`gc-jit` is `gcemu`'s native `x86_64` (+ SSE2 / FMA3 / MOVBE) and `AArch64` (+ NEON) dynamic
recompiler for the Nintendo GameCube IBM Gekko (PowerPC 750CXe) CPU, modeled on Dolphin's
`Jit64` lowering architecture. It is built directly on `forge-jit-memory` for W^X / `MAP_JIT`
executable code allocation and 4 GiB Hardware Fastmem across Linux, Android, macOS Apple
Silicon, and Windows.

`gc-jit` is one of the named crates permitted to contain `unsafe` code (entering compiled
blocks, patching direct branch links and fastmem stubs inside `forge_jit_memory::CodeMemory`,
and registering the async-signal-safe `FastmemGuard` fault callback), with
`#[deny(unsafe_op_in_unsafe_fn)]` and `// SAFETY:` comments on every `unsafe` block.

## Ring-Partitioned Code Cache (`code_parts.rs`)

Executable memory is allocated once via `forge_jit_memory::CodeMemory` and divided into **8 ring
partitions of 4 MiB each** (32 MiB total, configurable via `GekkoJit::with_partitions`):

- Partition 0 reserves its prefix for permanent ABI trampolines (`enter`, `exit`, `dispatch`,
  `uncompiled`, `mmio_read`, `mmio_write`, and `l2_smc`).
- Keeping MMIO/Locked-L1 dispatch and Level-2 SMC checks in shared permanent trampolines (plus
  omitting MMIO/WGP stub code on stack/SDA `r1`/`r2`/`r13` accesses) keeps compiled blocks compact
  and eliminates mid-race ring-partition evictions on retail titles.
- When the active partition has fewer than `MAX_BLOCK_BYTES` (32 KiB) left, the allocator advances
  to the next partition. On wrap-around, only the oldest partition is reclaimed (`Dropped`): every
  block inside it is removed from the dispatch table, its per-partition fastmem fault slice is
  cleared in O(1), and all incoming direct jumps from surviving partitions are unlinked back to
  their `uncompiled` stubs before new bytes are written.
- A wide tagged direct-mapped dispatch table (`262,144` x 16-byte `DispatchEntry` slots indexed by
  `(pc >> 2) & 0x3FFFF`) accelerates indirect branches (`bclr`, `bcctr`) and Rust-to-native entry
  in O(1) (refilling the dispatch slot on `blocks` map hits).

## Hardware Fastmem & Self-Modifying Code Coherency (`smc.rs`, `lib.rs`)

On hosts where `Bus::fastmem_arena_base()` returns a 4 GiB `forge_jit_memory::FastmemArena`
aliasing 24 MiB MEM1 at `0x0000_0000`, `0x8000_0000`, and `0xC000_0000` with 4 KiB host pages
(Linux/macOS `x86_64`), supervisor BAT MEM1 blocks (`fast_mem1_mode == 2`) pin `R13` to the
arena base and emit direct big-endian `[r13 + reg + disp]` accesses using runtime-detected
`MOVBE` (falling back to `mov` + `bswap`):

- **Zero-Check Single-Instruction Loads & Stores:** Once a base GPR is proven to point into a
  high MEM1/MMIO/WGP/Locked-L1 region (or loaded from a high constant), subsequent D-form loads
  (`lwz`, `lbz`, `lhz`, `lha`, `lfs`, `lfd`) and stores (`stw`, `sth`, `stb`, `stfs`, `stfd`,
  `stfiwx`) emit a single `[r13 + r_a + simm]` instruction with zero bounds checks and zero `lea`.
  Backpatched `stfs`/`stfd`/`stfiwx`/`psq_st` WGP stubs write their already-converted `rdx`/`rcx`
  payload directly into `ctx.wgp_buf` with zero reconversion.
- **Per-Partition O(1) Fault Table, Backpatching, & Direct MMIO / Locked-L1 Trampolines:** Each
  ring partition maintains a strictly monotonically sorted `Vec<FastmemFaultEntry>` (zero sorting
  ever required). On `SIGSEGV` (MMIO, Write Gather Pipe `0xCC00_8000`, EFB, Locked L1
  `0xE000_0000..=0xE000_3FFF`, or `mprotect` ReadOnly MEM1 code pages), the async-signal-safe
  `fastmem_fault_callback` locates the owning partition, binary-searches its sorted fault slice,
  buffers up to 64 fault events per slice, and redirects `RIP` directly to the block's compact
  out-of-line stub. After native exit, non-MEM1 sites (MMIO, Locked L1, and WGP bursts) are
  backpatched in-place with a 5-byte `jmp rel32` to their stub on first fault, and mixed-page
  MEM1 store sites are backpatched after 4 hits.
  - **Direct C-ABI MMIO & Locked-L1 Dispatch:** Backpatched integer load/store stubs call the
    permanent `mmio_read` / `mmio_write` ABI trampolines in partition 0 (preserving all cached
    GPRs and XMMs on both System V and Win64). Aligned MMIO reads (`0xCC00_0000..=0xCC00_7FFF`
    and real-mode `0x0C00_0000..=0x0C00_7FFF`) and non-DMA MMIO writes (`CP`, `PE`, `VI`, `MI`,
    `SI`, `AI`, `PI_INTSR`/`PI_INTMR`, and `DSP` mailbox/CSR) execute directly on `Bus` without
    exiting `run_slice_native` (exiting cleanly with `LIMIT` if an access asserts an immediate
    external IRQ while `MSR.EE == 1`, and deferring `CP`/`PE`/`PI` accesses while WGP bytes are
    staged). `HID2.LCE == 1` Locked L1 Data Cache accesses (`0xE000_0000..=0xE000_3FFF`) and
    polymorphic MEM1 reloads execute inline inside the trampoline with zero Rust call.
- **Hardware `mprotect` + Two-Level SMC Bitmap:** Compiled MEM1 4 KiB pages are write-protected
  across all arena aliases (`fastmem_protect_mem1_page`). Store faults on ReadOnly code pages
  call the permanent `l2_smc` trampoline to check Level-2 `word_bitmap` (`98,304` x `u64`, 1 bit
  per 32-bit word): harmless data writes on mixed code+data pages write directly through
  canonical RW `mem1_ptr` and resume natively, while genuine instruction overwrites exit with
  `exit_reason::SMC`, invalidate and unprotect the page, and step via `gc-cpu`.
- **Software Fastmem Fallback:** On Windows, real mode (`MSR.DR == 0`), or non-arena buses,
  `R13` holds `mem1_ptr` and compiled loads/stores use masked bounds checks plus the Level-1
  `code_pages[6145]` / `l2_smc` inline SMC guard, direct MMIO/Locked-L1 load trampolines, and
  out-of-line 4 KiB WGP staging.

## Native Lowering, Register Cache, and Block Chaining

### `x86_64` Backend (`analyze.rs`, `regcache.rs`, `x64.rs`, `backend_x64.rs`, `backend_x64_fp.rs`)

- **ABI & Dolphin-Style Register Pinning:** Supports both System V AMD64 (`rdi`/`rsi`) and Win64
  (`rcx`/`rdx`, preserving callee-saved `Xmm6..=Xmm15`). Pins `&mut JitContext` in `rbp`,
  `Gekko::gpr` in `r12`, `fastmem_ptr` in `r13`, and Dolphin-style `downcount` (`limit - cycles`)
  in `r14` (turning every block exit into a single `sub r14, cycles; jle limit_lbl` and freeing
  `r15` as an 8th allocatable GPR!). Caches `LR`, `CTR`, unpacked `cr_fields[0..8]`, and
  `xer_so` directly inside `JitContext`'s `disp8` header, and embeds the 16-byte-aligned
  `FpConsts` table directly inside `JitContext` so SSE2/VEX-128 FP/PS ops reference
  `[rbp + disp]` with zero pointer reload.
- **Hoisted Entry/Exit Sync, Mode Specialization, & Masked Asynchronous Exceptions:**
  `run_slice_native` keeps unpacked `cr_fields`, `xer`, `lr`, `ctr`, `fpscr`, and mode-invariant
  pointers (`fastmem_ptr`, `wgp_fast_ea`, `mmio_fast_ok`, `locked_l1_ptr`, `tb_anchor_*`) live in
  `JitContext` across consecutive native exits (`LIMIT`, `UNCOMPILED`, `WGP_FLUSH`), syncing back
  to `Gekko` only on interpreter steps or slice return. The compilation `mode` tag specializes
  both `GQR0 == 0` (eliding `spr_ptr`/`GQR0` checks and enabling single-instruction `[r13 + r_a + simm]`
  Type 0 `psq_l`/`psq_st`, while moving quantized types `4..=7` out-of-line for L1i locality) and
  `XER.SO == 0` (eliding `xer_so` loads on every `cmp` / `Rc=1` CR update). Latched asynchronous
  exceptions (`DECREMENTER`, `EXTERNAL_INT`, `PERF_MON`) remain masked while `MSR.EE == 0`,
  keeping critical sections in native JIT code until `mtmsr` or `rfi` re-enables `MSR.EE`.
- **Basic-Block Liveness & Dolphin `RegCache` (`analyze.rs`, `regcache.rs`):**
  - Single-pass O(N) forward+backward basic-block analysis computes per-instruction GPR/FPR
    next-use distances (Belady furthest-next-use eviction), dead CR field masks, and deferred
    `FPSCR.FPRF` overwrite opportunities.
  - **`GprCache`:** Allocates 8 host GPRs (`rbx`, `rsi`, `rdi`, `r8`..`r11`, `r15`) with
    compile-time 32-bit constant propagation (`GprLoc::Imm`), base-address and 4-byte alignment
    tracking, atomic `prepare_faultable_write`/`commit_faultable_write` for faulting loads, and
    EFLAGS-preserving `flush_all` + cold out-of-line `RegFlushSnapshot` flushes.
  - **`FprCache`:** Allocates 12 host XMM registers (`xmm4..=xmm15`) holding full 128-bit
    `{ps0, ps1}` pairs with single-precision `fpr_is_single` tracking (eliding redundant 25-bit
    `frC` mantissa checks inside basic blocks), subnormal-free `no_subnormal_f32` tracking
    (enabling 4-instruction `psq_st` Type 0 stores after `NI == 1` arithmetic), and batched
    single-pointer flushes.
- **Compare-Branch Fusion, Dead-CR, & Deferred `FPRF`:**
  - Fuses `cmp`/`cmpl`/`cmpi`/`cmpli`/`andi.`/`andis.` as well as `or.` (incl. `mr.`), `and.`,
    `xor.`, `rlwinm.`, `add.`, and `subf.` with an immediately following conditional branch
    (`bc`/`bclr`/`bcctr`) directly off host EFLAGS (updating `cr_fields` and flushing registers
    via EFLAGS-preserving `lea`/`cmov`/`mov`/`movupd`, or constant-folding both when operands are
    known immediates; `add.`/`subf.` emit `test32_rr` so `OF=0` matches PowerPC signed-zero CR0
    semantics on overflow).
  - Elides dead `CR[0..7]` writes overwritten later in the same block before any read or slow
    exit, and defers `FPSCR.FPRF` updates until the last FP writer (recovering exact `FPRF` in
    cold slow-exit stubs if an intervening instruction exits early).
- **Natively Lowered Instructions:**
  - Integer ALU (`addi`, `addis`, `addic[.]`, `subfic`, `mulli`, `add[.]`, `addc[.]`, `adde[.]`,
    `addze[.]`, `addme[.]`, `subf[.]`, `subfc[.]`, `subfe[.]`, `subfze[.]`, `subfme[.]`, `neg[.]`,
    `mullw[.]`, `mulhw[.]`, `mulhwu[.]`, `divw[.]`, `divwu[.]`, logical ops, `cntlzw[.]`,
    `extsb[.]`, `extsh[.]`, `slw[.]`, `srw[.]`, `sraw[.]`, `srawi[.]`, `cmp`, `cmpl`, `cmpi`,
    `cmpli`) and rotates/masks (`rlwimi[.]`, `rlwinm[.]`, `rlwnm[.]`).
  - Condition Register, MSR, System Call, Timebase, Interrupt Return, cache, and fast SPRs
    (`crand`..`crxor`, `mcrf`, `mfcr`, `mtcrf`, `mfmsr`, inline `mtmsr` fast path for
    `MSR.EE`/`MSR.RI` plus native `LIMIT` exit on mode/IRQ changes when `FE0|FE1 == 0`, inline
    `sc` saving `SRR0`/`SRR1` and branching to `0x0C00`/`0xFFF0_0C00`, inline `rfi` restoring
    `MSR` from `SRR1` and jumping directly to `SRR0 & !3` or exiting cleanly with `LIMIT` on
    mode/IRQ change, inline `mftb`/`mfspr` for `TBL(268)`/`TBU(269)` via exact 64-bit unsigned
    division by 12 (`mulhi(x, 0xAAAA_AAAA_AAAA_AAAB) >> 3`), `mfspr` for `LR`/`CTR`/`XER`, user
    perf aliases, and all static supervisor SPRs including `IBAT*`/`DBAT*`/`HID*`/`GQR*`/`WPAR`/
    `IABR`, `mtspr` for `LR`/`CTR`/`XER`/`HID0` (self-clearing `ICFI`/`DCFI`)/`SRR*`/`SPRG*`/
    `GQR*`/`DAR`/`DSISR`/`DMAU`/`MMCR*`/`PMC*`/`SIA`, cache no-ops, `sync`/`eieio` flushing any
    staged WGP bytes, and inline `dcbz` 32-byte MEM1 zeroing).
  - Inline big-endian MEM1 loads/stores (`lbz*`, `lhz*`, `lha*`, `lwz*`, `stb*`, `sth*`, `stw*`,
    `lhbrx`, `lwbrx`, `sthbrx`, `stwbrx`, `lmw`, `stmw`, `lfs*`, `lfd*`, `stfs*` with 2-inst
    `cvtsd2ss + movd` single fast path, `stfd*`, `stfiwx`, and quantized
    `psq_l*`/`psq_lx*`/`psq_st*`/`psq_stx*` across all valid GQR types `f32`/`u8`/`u16`/`i8`/
    `i16`, using SWAR Inf/NaN + `cvtps2pd` and branchless SSE2 FTZ + `cvtpd2ps` on Type 0) with
    **bulk 4 KiB (128-burst) inline Write Gather Pipe (`0xCC00_8000`) staging** drained via
    `Bus::write_gather_pipe_bulk` (preserving exact partial head/tail alignment and flushing
    immediately on `sync`/`eieio`).
  - Vectorized SSE2 + runtime-detected VEX-128 AVX/FMA3 scalar FPU (`fadd[s]`, `fsub[s]`,
    `fmul[s]`, `fdiv[s]`, `fmadd[s]`, `fmsub[s]`, `fnmadd[s]`, `fnmsub[s]`, exact 32-entry table
    `fres`/`frsqrte`, `frsp`, `fctiwz`, `fcmpu`, `fcmpo` preserving `FPSCR.C`, branchless `fsel`,
    `fmr`, `fabs`, `fnabs`, `fneg`) and Paired Singles (`ps_add`, `ps_sub`, `ps_mul`, `ps_div`,
    `ps_sum0/1`, `ps_muls0/1`, `ps_madd`, `ps_msub`, `ps_nmadd`, `ps_nmsub`, `ps_madds0/1`,
    `ps_res`/`ps_rsqrte`, `ps_cmpu0/1`, `ps_cmpo0/1` preserving `FPSCR.C`, branchless `ps_sel`,
    `ps_mr`, `ps_neg`, `ps_abs`, `ps_nabs`, `ps_merge00/01/10/11`) using embedded 16-byte-aligned
    `JitContext::fp_consts`, vectorized SSE2/VEX-128 `force_25bit` mantissa rounding (`andpd` +
    `paddq`) for non-single `frC` operands, out-of-line Ole Moller 2Sum tie-breaker stubs for
    exact 29-bit FMA halfway ties (zero interpreter fallback), and branchless flush-to-zero when
    `FPSCR.NI == 1` (including pre-rounding `fmadds` subnormal FTZ).
  - **2-Way Static Block Chaining, Dolphin `BLR` Hardware RSB Optimization, Inline Direct-Mapped
    Indirect Dispatch, & O(1) Idle Wait-Loop Fast-Forwarding:**
    `b`, `bc`, and page-boundary/block-end exits emit 5-byte patchable `jmp rel32` slots patched
    in-place once targets compile. Subroutine calls (`bl`, excluding `bl +4` PIC idioms and
    self-recursion) push a `(mode << 32) | fallthrough` tag and emit a patchable `call rel32`
    (capped at 64 nested frames via `min_rsp`), allowing `bclr` (`LK=0`) to validate `[rsp + 8]`
    and execute `ret 8` through the host CPU's hardware Return Stack Buffer directly into the
    caller's fallthrough jump; mismatched returns and `bcctr` fall through to an inline
    single-compare 64-bit `(mode << 32) | pc` `DispatchEntry` lookup. Unconditional `b .` and
    general 1..=8 instruction idempotent polling loops advance `downcount` to `0` in O(1) with
    exact cycle alignment.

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
