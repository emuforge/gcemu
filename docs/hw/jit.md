# Gekko Dynamic Recompiler (`gc-jit`)

`gc-jit` (`crates/gc-jit`) is `gcemu`'s native `x86_64` (+ SSE2 / VEX-128 AVX / FMA3 / MOVBE)
and `AArch64` (+ NEON) dynamic recompiler for the IBM Gekko CPU, modeled on Dolphin's `Jit64`
and `JitArm64` lowering architectures. It runs on `forge-jit-memory` across Linux, Android
`arm64-v8a`, macOS Apple Silicon (`MAP_JIT`), and Windows.

`gc-jit` is one of the named crates permitted to contain `unsafe` code (entering executable
buffers, patching direct branch links and fastmem stubs inside `forge_jit_memory::CodeMemory`,
and registering the async-signal-safe `FastmemGuard` fault callback), enforced with
`#![deny(unsafe_op_in_unsafe_fn)]` and `// SAFETY:` comments on every `unsafe` block.

## Ring-Partitioned Code Cache (`code_parts.rs`)

Executable memory is allocated once via `forge_jit_memory::CodeMemory` and divided into **8 ring
partitions of 4 MiB each** (32 MiB total, configurable via `GekkoJit::with_partitions`):

- **W^X and I-Cache Hygiene (`forge-jit-memory`):**
  - On macOS Apple Silicon, `CodeMemory` uses `MAP_JIT`, toggles per-thread write protection
    around pushes/patches via `pthread_jit_write_protect_np(0/1)`, and flushes the instruction
    cache with `sys_icache_invalidate`.
  - On Linux and Android (`x86_64` and `AArch64`), `CodeMemory` dual-maps an RW alias and an RX
    alias over `memfd_create` (`MFD_CLOEXEC | MFD_EXEC` with fallback), flushing AArch64 caches
    by `CTR_EL0` line size (`dc cvau` / `dsb ish` / `ic ivau` / `dsb ish` / `isb`).
- **Permanent Partition-0 Trampolines:** Partition 0 reserves its prefix for 7 permanent ABI
  trampolines (`enter`, `exit`, `dispatch`, `uncompiled`, `mmio_read`, `mmio_write`, `l2_smc`).
  Keeping MMIO/Locked-L1 dispatch and Level-2 SMC checks out of compiled blocks keeps hot blocks
  compact and prevents mid-frame ring-partition churn.
- **Partition Eviction & Unlinking:** When the active partition has fewer than `MAX_BLOCK_BYTES`
  (32 KiB) remaining, allocation advances to the next partition. On wrap-around, only the oldest
  partition is dropped (`Dropped`): its blocks are removed from the dispatch table, its
  per-partition fastmem fault slice clears in O(1), and every incoming direct branch from
  surviving partitions is unlinked back to its `uncompiled` fallback before reuse.
- **Direct-Mapped Dispatch Table:** `262,144` x 16-byte `DispatchEntry { pc: u32, mode: u32,
  code: *const u8 }` slots indexed by `(pc >> 2) & 0x3_FFFF` accelerate indirect branches
  (`bclr`, `bcctr`) and Rust-to-native entry in O(1) with a single 64-bit `(mode << 32) | pc`
  tag compare.

## Compilation Mode Tag & Entry/Exit Sync (`lib.rs`, `context.rs`)

Each compiled block key is `(mode << 32) | pc`, where the 12-bit `mode` tag specializes code
generation on immutable block assumptions:

| Mode Bits | Meaning | Optimization Enabled |
|---|---|---|
| `1:0` | `fast_mem1_mode` (`0` off, `1` real mode, `2` standard GC BAT) | Inline MEM1 / Hardware Fastmem loads & stores |
| `2` | `supervisor` (`MSR.PR == 0`) | Inline `mfmsr`, `mtmsr`, `rfi`, supervisor `mfspr`/`mtspr` |
| `3` | `big_endian` (`MSR.LE == 0`) | Inline `lmw`/`stmw` |
| `4` | `fp_enabled` (`MSR.FP == 1`) | Inline FP loads/stores, moves, selects, compares |
| `5` | `fp_arith_fast` (`FP == 1`, `FE0/1 == 0`, `FPSCR.RN == 0`) | Native IEEE-754 RN-even arithmetic |
| `6` | `ps_enabled` (`FP == 1 && HID2.PSE == 1`) | Native SSE2/AVX and NEON `.2d` Paired Singles |
| `7` | `psq_enabled` (`ps_enabled && HID2.LSQE == 1`) | Inline D-form `psq_l*`/`psq_st*` |
| `8` | `use_fastmem` (`FastmemArena` active + `fast_mem1_mode == 2`) | Zero-check 4 GiB arena loads/stores |
| `9` | `fp_ni` (`FPSCR.NI == 1`) | Branchless single-precision FTZ (including pre-rounding `fmadds`) |
| `10` | `gqr0_is_zero` (`GQR0 == 0`) | Elides `GQR0` checks on Type 0 `psq_l`/`psq_st` |
| `11` | `xer_so_zero` (`XER.SO == 0`) | Elides `xer_so` loads on `cmp` and `Rc = 1` CR writes |

`run_slice_native` keeps unpacked `cr_fields[0..8]`, `xer`, `lr`, `ctr`, `fpscr`, and mode
pointers (`fastmem_ptr`, `wgp_fast_ea`, `mmio_fast_ok`, `locked_l1_ptr`, `tb_anchor_*`) live in
`JitContext` across consecutive native exits (`LIMIT`, `UNCOMPILED`, `WGP_FLUSH`), syncing back
to `Gekko` only on interpreter steps or slice exit. Latched asynchronous exceptions
(`EXTERNAL_INT | DECREMENTER | PERF_MON`) stay masked while `MSR.EE == 0`, keeping OS critical
sections inside native JIT code until `mtmsr` or `rfi` re-enables `MSR.EE`.

## Hardware Fastmem & Host-Page SMC Coherency (`smc.rs`, `lib.rs`)

When `Bus::fastmem_arena_base()` provides a 4 GiB `forge_jit_memory::FastmemArena` aliasing
24 MiB MEM1 at `0x0000_0000`, `0x8000_0000`, and `0xC000_0000` with a power-of-two host page
size in `4 KiB..=64 KiB` (4 KiB on Linux/Android `x86_64` and `AArch64`; 16 KiB via
`mach_vm_remap` on Apple Silicon macOS), `fast_mem1_mode == 2` pins the arena base (`R13` on
`x86_64`, `X21` on `AArch64`):

1. **Zero-Check Memory Accesses:** Once a base GPR is proven to point into a high MEM1/MMIO/WGP/
   Locked-L1 address (or loaded from a high constant), D-form loads/stores skip high-bit and
   alignment guards (`[r13 + r_a + simm]` with `MOVBE` on `x86_64`; `[x21, w_ea, uxtw]` +
   `rev`/`rev16` on `AArch64`).
2. **Async-Signal-Safe Fault Redirection (`SIGSEGV` / `SIGBUS`):** Each ring partition appends
   `FastmemFaultEntry { fault_pc, stub_pc, is_store, patched, mem1_faults }` in strictly
   increasing PC order (O(1) append, zero sorting, O(1) eviction). On a fault (MMIO, WGP
   `0xCC00_8000`, EFB, Locked L1 `0xE000_0000..=0xE000_3FFF`, or a write-protected MEM1 code
   page), `fastmem_fault_callback` locates the owning partition, binary-searches its fault slice,
   records up to 64 events for post-exit backpatching, and redirects `RIP` (`x86_64`) or `PC`
   (`AArch64`) to the block's out-of-line stub. The 16 KiB Locked L1 Data Cache
   (`0xE000_0000..=0xE000_3FFF`) is mapped directly into the arena as Region 1 (starting at
   `AliasProt::None` and toggled to `AliasProt::ReadWrite` only while `HID2.LCE == 1` and a DBAT
   maps `0xE000_0000`), so aligned integer, FP, and paired-single Type 0 accesses execute as a
   single host instruction with zero fault or backpatch.
3. **In-Place Backpatching:** After native exit, non-MEM1 sites (MMIO, WGP, Locked L1 fallback)
   backpatch on first fault and mixed-page ReadOnly MEM1 store sites backpatch after 4 hits:
   - `x86_64`: 5-byte `jmp rel32` (faulting instruction padded to `>= 5` bytes at compile time).
   - `AArch64`: single 4-byte `b rel26` directly overwriting the 4-byte `ldr`/`str` word.
4. **Direct C-ABI MMIO & Locked-L1 Stubs:** Backpatched integer load/store stubs call
   partition-0 `mmio_read` / `mmio_write` trampolines (saving all live caller-saved GPRs and
   XMM/NEON vectors across System V, Win64, and AAPCS64). Aligned MMIO reads (`0xCC00_0000..7FFF`
   / `0x0C00_0000..7FFF`) and non-DMA MMIO writes (`CP`, `PE`, `VI`, `MI`, `SI`, `AI`,
   `PI_INTSR`/`PI_INTMR`, non-DMA `DSP`) run directly on `Bus` without exiting `run_slice_native`
   (exiting cleanly with `LIMIT` if an immediate `MSR.EE == 1` IRQ asserts, and deferring
   `CP`/`PE`/`PI` accesses while WGP bytes are staged). Locked L1 (`0xE000_0000..3FFF`) and
   polymorphic MEM1 reloads run inline inside the integer trampolines and FP/PS fault stubs
   (`FpLoadFaultStub`, `FastmemStoreStub`, `WgpStoreStub`, `PsqIntLoadStub`, `PsqIntStoreStub`)
   so shared sites never poison subsequent MEM1 accesses and quantized `psq_l`/`psq_st`
   (`u8`/`u16`/`i8`/`i16`) on Locked L1 stay native.
5. **Host-Page-Granularity `mprotect` + Two-Level SMC Bitmap:**
   - Compiled MEM1 blocks mark 4 KiB pages in `code_pages[6145]` and individual instruction words
     in `word_bitmap[98_304]` (1 bit per 32-bit word).
   - Hardware write protection (`fastmem_protect_mem1_page`) is tracked per enclosing host page
     (`pages_per_host = bus.fastmem_page_size() >> 12`: 1 on 4 KiB Linux/Android, 4 on 16 KiB
     Apple Silicon). Unprotecting a 4 KiB guest page checks that **every** sibling 4 KiB page in
     the enclosing host PTE has `code_pages == 0`, preventing invalidation of one block on 16 KiB
     Apple Silicon from unprotecting adjacent compiled code pages.
   - Store faults on a write-protected host page call `l2_smc` to test `word_bitmap`: clean data
     writes on mixed code+data pages write through canonical RW `mem1_ptr` and resume natively;
     true instruction overwrites exit with `exit_reason::SMC`, invalidate, unprotect if clean,
     and step in `gc-cpu`.
6. **Software Fastmem Fallback:** On Windows, real mode (`MSR.DR == 0`), or non-arena buses, the
   memory base holds `mem1_ptr`, using masked bounds checks, Level-1/Level-2 SMC guards, direct
   MMIO/Locked-L1 load trampolines, and out-of-line 4 KiB WGP staging.

## Basic-Block Analysis & Register Allocation (`analyze.rs`)

Single-pass O(N) forward+backward analysis over up to `MAX_BLOCK_INSNS = 64` instructions per
basic block computes:

- Per-instruction GPR and FPR next-use distances for Belady furthest-next-use eviction.
- Dead CR field masks (`cr_dead_after`), eliding CR updates overwritten before any read/exit.
- Deferred `FPSCR.FPRF` flags (`fprf_overwritten_later`), skipping intermediate `FPRF` updates
  and recovering exact `FPRF` inside cold slow-exit stubs from the producing FPR lane.
- Compare-branch fusion eligibility (`can_fuse_cr_branch`) for `cmp*` and `Rc = 1` ALU ops
  immediately followed by `bc`/`bclr`/`bcctr` testing LT, GT, or EQ without CTR decrement.

### Architecture Comparison (`x86_64` vs `AArch64`)

| Aspect | `x86_64` (`regcache.rs`, `backend_x64*.rs`) | `AArch64` (`regcache_a64.rs`, `backend_a64*.rs`) |
|---|---|---|
| Pinned host registers | `rbp` ctx, `r12` gpr, `r13` fastmem, `r14` downcount | `x19` ctx, `x20` gpr, `x21` fastmem, `x22` downcount, `x23` fpr |
| Platform-reserved | `rsp` | `sp`, `x18` (strictly untouched: Darwin & Android SCS), `x29`/`x30` |
| Allocatable GPR cache | 8 GPRs (`rbx`, `rsi`, `rdi`, `r8..r11`, `r15`) | 17 GPRs (`x4..x15`, `x24..x28`) |
| Allocatable FPR/PS cache | 12 XMMs (`xmm4..xmm15`, 128-bit `{ps0, ps1}`) | 24 NEON V-regs (`v8..v31`, 128-bit `{ps0, ps1}`; `d8..d15` saved) |
| Emitter scratch | `rax`, `rcx`, `rdx`; `xmm0..xmm3` | `x0..x3`, `x16`, `x17`; `v0..v7` |
| Direct block chaining | 5-byte `jmp rel32` / `call rel32` | 4-byte `b rel26` / `bl rel26` |
| `bl`/`blr` RSB frame | `push (mode<<32)\|ret_pc; call rel32` + `ret 8` | `adr x17, ret_lbl; stp x17, tag, [sp, #-16]!; bl rel26` + `ldp x30, tag; ret` |
| Fastmem access & swap | `[r13 + r_a + simm]` + `MOVBE` (or `mov`+`bswap`) | `[x21, w_ea, uxtw]` + `rev`/`rev16` |
| Fastmem backpatch | 5-byte `jmp rel32` | 4-byte `b rel26` |
| Rotates & shifts | `rol`/`and`, masked `shl`/`shr` | Single-insn `ubfm`/`bfi`/`extr`, 64-bit `lslv`/`lsrv` (`slw`/`srw`) |
| CR & carry updates | `cmov` + `lea` (EFLAGS preserved), `setb` | `cset`/`csinc`/`lslv`/`bfi` (NZCV preserved), SWAR `mfcr`/`mtcrf` |
| Paired Singles SIMD | SSE2 / runtime VEX-128 AVX + FMA3 | Native NEON `.2d`/`.2s` (`fadd`/`fmul`/`fdiv`/`fmla`/`fcvtn`/`fcvtl`/`trn`/`ext`) |
| `ps_sel` / `fsel` | `cmppd LE` + `andpd`/`andnpd`/`orpd` | 2-insn `fcmge.2d #0.0` + `bsl.16b` / `fcmp #0.0` + `fcsel` |
| `FPSCR.FPCC` compare | Mask & OR preserving bit 16 (`FPSCR.C`) | Single `bfi w, w, #12, #4` preserving bit 16 (`FPSCR.C`) |
| `mftb` (`x / 12`) | `mul rdx` (`0xAAAA_AAAA_AAAA_AAAB`) + `shr 3` | `umulh` (`0xAAAA_AAAA_AAAA_AAAB`) + `lsr #3` |

## Shared Lowering Highlights

Both backends implement identical bit-exact lowering semantics:

- **Constant Propagation & Base Proofs:** `GprCache` folds compile-time constants (`GprLoc::Imm`),
  tracks high BAT base registers and 4-byte alignment proofs, and uses atomic
  `prepare_faultable_write`/`commit_faultable_write` so faulting loads preserve pre-instruction
  register state in cold `RegFlushSnapshot` stubs.
- **Vectorized `force_25bit` & Out-of-Line 2Sum FMA Ties:** Non-single `frC` multipliers apply
  Gekko's 25-bit rounding inline in SSE2/AVX or NEON (`(x & keep) + (x & round)`), bailing only
  on `f64` subnormals. Single-precision and Paired Singles FMAs test for exact 29-bit halfway
  ties (`(bits & 0x1FFF_FFFF) == 0x1000_0000`) and branch to an out-of-line Ole Moller 2Sum stub
  (zero interpreter fallbacks).
- **Bulk 4 KiB Write Gather Pipe Staging:** Stores to `wgp_fast_ea` (`0xCC00_8000`) append up to
  4 KiB (128 bursts) into `JitContext::wgp_buf`, drained via `Bus::write_gather_pipe_bulk` on
  threshold, slice end, or `sync`/`eieio` while preserving partial head/tail bursts.
- **Quantized `psq_l*` / `psq_st*`:** Type 0 (`f32`) executes inline with hardware fastmem, SWAR
  Inf/NaN checks, `cvtps2pd`/`fcvtl`, and branchless FTZ `cvtpd2ps`/`fcvtn` (eliding FTZ when
  `FprCache::is_no_subnormal_f32` holds); quantized integer types `4..=7` (`u8`/`u16`/`i8`/`i16`)
  live in out-of-line stubs so hot Type 0 matrix/skinning blocks stay small in L1i.
- **System & Idle Loops:** Inline `sc`, `rfi`, `mtmsr` (fast EE/RI update or clean `LIMIT` exit
  on mode/IRQ change), `mfmsr`, `mftb`, `mfspr`/`mtspr`, `lmw`/`stmw`, `dcbz`, and O(1)
  cycle-exact fast-forwarding for `b .` and proven 1..=8 instruction idempotent polling loops.

## Verification

- **Differential Equivalence (`GekkoJit::run_checked`):** Runs guest code through both the native
  JIT and a cloned `gc-cpu` interpreter on a cloned `Bus`, asserting bit-exact equality of all
  32 GPRs, all 32 paired FPRs, `CR`, `XER`, `FPSCR`, `LR`, `CTR`, `PC`, `cycles`, and MEM1.
- **Unit & Hardware Suites:** 26 unit/differential tests in `crates/gc-jit/src/tests.rs` (and
  exhaustive AArch64 bitmask-immediate + label-fixup tests in `a64.rs`) verified on both Linux
  `x86_64` and real `AArch64` hardware, plus the bare-metal `.dol` hardware test suite
  (`gcemu-dev hwtest --cpu jit --check-jit`) checking CPU ALU, FPU `FPRF`/`FPSCR.C`, Paired
  Singles, MMU/BAT, and Locked L1 DMA parity.
