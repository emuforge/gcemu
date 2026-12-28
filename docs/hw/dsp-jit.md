# Macronix DSP Native JIT (`gc-dsp-jit`)

How `gc-dsp-jit` compiles Nintendo GameCube Macronix 16-bit DSP low-level
execution (`DspLle`) into native `x86_64` and `aarch64` machine code on top of
`forge_jit_memory::CodeMemory` while keeping `gc-dsp` `#![forbid(unsafe_code)]`,
preserving bit-exact architectural parity with `DspLle::step`, and providing a
transparent interpreter fallback on other hosts.

## Architecture Overview

`gc-dsp-jit` is an optional acceleration crate wrapping `&mut gc_dsp::lle::DspLle`.
All persistent architectural state and savestate serialization (`DSP0` v1,
pinned hash `0xea63_86ff_2085_cdc1`) remain owned by `gc-dsp`; the JIT holds
only derived, disposable machine code, direct-mapped block pointers, and
per-PC variant chains.

| Component | Location | Role |
|---|---|---|
| `DspJit` | `src/lib.rs` | Public entry point (`run_cycles`, `clear`, `invalidate_iram`, `is_native`, `stats`), automatic `iram_gen` invalidation, `verified_idle` O(1) wait-loop fast-forwarding, per-PC variant chain management on AArch64, and transparent fallback to `DspLle::run_cycles` |
| `JitContext` | `src/context.rs` | Flat `#[repr(C)]` execution context with all hot fields within short immediate offset (`0..128`), exit reason codes (`0..=6`), and exact `sync_from_lle` / `sync_to_lle` (`prod_clrp` / `prod_dirty` and `step_counter` sync) |
| `Asm` (`x86_64`) | `src/x64.rs` | Self-contained `x86_64` encoder supporting 8/16/32/64-bit moves, ALU, `imul`, shifts, SIB memory ops, `cmovcc`, local labels, and cross-buffer `rel32` branches/calls |
| `emit_trampolines` / `compile_block` (`x86_64`) | `src/emit.rs` | Permanent System V + Win64 ABI trampolines, shared in-buffer micro-helpers, basic-block compiler, direct `jmp rel32` chaining, and verified fast self-looping `BLOOP`/`BLOOPI` burst and fast-SR-mode compilers |
| `Asm` (`aarch64`) | `src/a64.rs` | Self-contained A64 encoder (`x0..x30`, strictly omitting `x18`), logical-immediate bitmask encoder, bitfield ops (`sbfx`/`ubfx`/`bfi`/`sbfiz`), `madd`/`msub`, conditional ops (`csel`/`cset`/`csinc`/`csneg`), scaled/register-offset load-stores, local labels, and `b`/`bl`/`b.cond` rel26/rel19 fixups |
| `emit_trampolines` / `compile_block` (`aarch64`) | `src/emit_a64.rs` | Permanent AAPCS64 trampolines, full callee-saved register-file pinning (`x19..w28`), `SR & 0xE000` + `WR == 0xFFFF` variant chain compiler, direct `b rel26` block chaining, and verified zero-check `BLOOP`/`BLOOPI` burst kernel |

### `JitContext` Exit Protocol

Native code communicates with the Rust dispatch loop through `ctx.exit_reason`:

| Code | Constant | Meaning and Handling in `DspJit::run_cycles` |
|---|---|---|
| `0` | `EXIT_DONE` | Slice exhausted (`cycles_left == 0`), DSP halted (`CR_HALT`), or enabled exception pending |
| `1` | `EXIT_COMPILE` | Reached an uncompiled `blocks[slot]`; compile basic block at `ctx.pc`, patch pending links, re-enter |
| `2` | `EXIT_SHORT_SLICE` | Remaining `cycles_left < block_inst_count`; sync to `DspLle` and finish short tail via `DspLle::run_cycles` |
| `3` | `EXIT_FALLBACK` | Cold opcode (`HALT`, `RTI`, `ILRR*`, `$ST2`/`$ST3`/`$PROD*`) or dynamic `ST2` mid-block guard hit; step once via `DspLle::step` |
| `4` | `EXIT_WAIT_CHECK` | Taken backward `Jcc` into a statically tagged pure wait-loop entry with `cycles_left >= 16`; attempt `DspLle::try_verify_idle_at_pc` for O(1) idle fast-forward |
| `5` | `EXIT_EVENT` | An inline `jit_read_ifx` / `jit_write_ifx` callback raised a new DSP exception or modified IRAM (`iram_gen`); flush and service immediately |
| `6` | `EXIT_VARIANT` | AArch64 specialized variant guard missed `(SR & 0xE000, WR == 0xFFFF)`; compile next specialized variant (up to `MAX_VARIANTS = 4`) or generic tail and patch the predecessor's `b rel26` miss branch |

### Code Memory, W^X Hygiene, and Block Table Layout

- **Code buffer (`2 MiB`):** A single 2 MiB `forge_jit_memory::CodeMemory`
  region (matching Dolphin's `COMPILED_CODE_SIZE`):
  - **macOS `aarch64` (Apple Silicon):** Uses `MAP_JIT` with
    `pthread_jit_write_protect_np(0/1)` W^X toggling and
    `sys_icache_invalidate` on every `push` and in-place `patch`.
  - **Linux / Android `aarch64` (e.g. Pixel 8 Pro `arm64-v8a`):** Uses
    dual-mapped `memfd_create` (separate RW write alias and RX execute alias,
    requiring Android API 30+) with explicit `dc cvau` / `dsb ish` / `ic ivau`
    / `dsb ish` / `isb` instruction-cache maintenance on every `push` and
    `patch`.
  - **Windows `x86_64`:** Uses dual-mapped `CreateFileMappingW` +
    `MapViewOfFile` with `FlushInstructionCache`.
  - When the 2 MiB buffer fills up, `DspJit::clear` resets the allocator and
    re-emits only the permanent trampolines.
- **Direct-mapped block table (`8,192` slots):** Covers both IRAM
  (`0x0000..=0x0FFF` -> slots `0..4096`) and IROM (`0x8000..=0x8FFF` -> slots
  `4096..8192`) via `slot = ((pc >> 3) & 0x1000) | (pc & 0x0FFF)`. Uncompiled
  slots point to `compile_exit_stub`, eliminating hash lookups on indirect
  dispatch.
- **Automatic IRAM invalidation:** `DspJit` tracks `DspLle::iram_gen()`.
  Whenever `IDMAIn` IRAM DMA, reset, or savestate load increments `iram_gen`,
  `DspJit` resets IRAM slots `0..4096` back to `compile_exit_stub`, drops
  pending IRAM patch sites and IRAM variant chains, and re-runs
  `analyze_loop_ends` on IRAM without discarding compiled IROM blocks.

## Host Register Pinning and Trampolines

### `x86_64` (System V + Win64 ABI)

`enter_dispatcher` saves callee-saved registers for the host ABI (System V on
Linux/macOS, Win64 on Windows), loads pinned registers from `JitContext`, and
jumps straight into `dispatch_pc`:

| Host Register | Pinned Value | Notes |
|---|---|---|
| `RBP` | `&mut JitContext` | Hot state within signed `disp8` (`0..128`); `reg_stacks_ptr` mutates `DspLle::reg_stacks` in place instead of copying 256 B per exit |
| `RSI` | `ac[0]: i64` | Globally pinned 40-bit sign-extended accumulator 0 across all basic blocks and helpers |
| `RDI` | `ac[1]: i64` | Globally pinned 40-bit sign-extended accumulator 1 across all basic blocks and helpers |
| `R12` | `DspLle::dram.as_mut_ptr()` | 4,096-word DRAM direct SIB base |
| `R13` | `DspLle::coef.as_ptr()` | 2,048-word DROM/COEF direct SIB base (temporarily aliased to `R12` or `coef_ptr - 0x2000` inside verified fast loops so `AR3` reads/writes DRAM or COEF without extra checks, then restored on exit) |
| `R14` | `cycles_left: i64` | Exact DSP cycle downcounter; `step_counter` is derived in `sync_to_lle` |
| `R15` | `prod: i64` | 40-bit sign-extended multiplier product register (lazily sign-extended) |
| `RBX` | `blocks.as_ptr()` | Direct-mapped 8,192-entry block table (temporarily repurposed inside verified burst loops and fast-mode self-loops to pack `AX0\|AX1`, then reloaded from `[RBP + OFF_BLOCKS_PTR]`) |

### `aarch64` (AAPCS64 ABI)

`enter_dispatcher` saves AAPCS64 callee-saved registers `x19..x30` (16-byte stack
aligned), loads the entire hot DSP register file into `x19..x28`, and branches
directly into `dispatch_pc`. Because every pinned DSP register sits in an
AAPCS64 callee-saved GPR, C-ABI Rust IFX callbacks (`jit_read_ifx` /
`jit_write_ifx`) preserve all hot DSP state automatically; IFX trampolines only
spill live scratch registers `x8..x15` and `x29`/`x30`. Register `x18` is
omitted from `a64.rs` and never emitted (reserved as the Darwin platform
register on macOS and Shadow Call Stack on Android).

| Host Register | Pinned Value | Notes |
|---|---|---|
| `x19` | `&mut JitContext` | Hot state within scaled unsigned immediate offsets (`0..128`) |
| `x20` | `DspLle::dram.as_mut_ptr()` | 4,096-word DRAM base (`ldrh`/`strh` with `uxtw #1`) |
| `x21` | `DspLle::coef.as_ptr()` | 2,048-word DROM/COEF base |
| `x22` | `cycles_left: i64` | Exact DSP cycle downcounter |
| `x23` | `prod: i64` | 40-bit multiplier product (lazily sign-extended via `sext40`; uses native `madd`/`msub` in `M0` and `mul` + `add ..., lsl #1` in `M2`) |
| `x24` / `x25` | `ac[0]` / `ac[1]` | Globally pinned 40-bit sign-extended accumulators |
| `w26` / `w27` | `AX0` / `AX1` | Globally pinned packed `AX.H << 16 \| AX.L` (extracted via `sbfx`/`ubfx`, updated via `bfi`) |
| `w28` | `SR` | Globally pinned status register (eliminating per-op `SR` loads/stores) |
| `x5`..`x8`, `x15` | Burst loop pointers and counter | Hold live DRAM/COEF byte pointers (`base + AR[r] * 2`) for `AR0..3` and the `st[3] - 1` iteration counter inside verified zero-check `BLOOP`/`BLOOPI` burst loops |

Shared in-buffer micro-helpers (`h_update_sr64`/`h_sr64`,
`h_update_sr16`/`h_sr16`, `h_inc_ar_wrap`/`h_inc_wrap`,
`h_dec_ar_wrap`/`h_dec_wrap`, `h_increase_ar_wrap`/`h_increase_wrap`,
`h_decrease_ar_wrap`/`h_decrease_wrap`, `h_push_stack`/`h_push`,
`h_pop_stack`/`h_pop`, `h_read_dmem_slow`/`h_rd_slow`,
`h_write_dmem_slow`/`h_wr_slow`) use custom register ABIs preserving all pinned
accumulators with zero Rust FFI transitions on the hot path. Branch conditions
(`Jcc`, `Jmprcc`, `Call`, `Callr`, `Ret`, `Ifcc`) emit inline flag tests
(`tbz`/`tbnz`/`eor` on `aarch64`, `bt`/`test` on `x86_64`). Cold IFX accesses
(`addr >= 0xF000`) invoke aligned C-ABI trampolines (`jit_read_ifx` calling
`DspLle::read_ifx_hot` for inline `IFX_ACDRAW` raw ARAM and `IFX_ACDSAMP` 4-bit
ADPCM streaming, and `jit_write_ifx`) directly from native code without exiting
the dispatcher.

## Basic-Block Compilation, Variant Chains, and Block Chaining

`compile_block` reads `DspLle::decoded_inst(pc)` directly from `gc-dsp`'s
pre-decoded IRAM/IROM table (zero duplicated decoder tables) and compiles up to
64 instructions per block (`MAX_BLOCK_INSTS`), stopping at branches, `IFcc`,
writes to `$SR` / `SBSET` on interrupt-enable bits, statically analyzed
`LOOP`/`LOOPI`/`BLOOP`/`BLOOPI` end addresses, or cold fallback instructions
(`HALT`, `RTI`, `ILRR*`, `$ST2`/`$ST3`, and `$PROD*` direct register ops).
`SI`, `$ST0`, `$ST1`, and `$SR` register ops compile natively.

- **Direct block-to-block chaining:** Same-region block edges (straight-line
  fallthrough, unconditional `JMP`, both edges of conditional `Jcc`,
  unconditional `CALL`, and hardware loop-pop exits) emit direct branches
  (`5`-byte `jmp rel32` on `x86_64`, `4`-byte `b rel26` on `aarch64`) initially
  targeting `dispatch_pc`. As each target block compiles, `DspJit` patches all
  waiting `PatchSite`s in place via `CodeMemory::patch` so control jumps
  directly between compiled blocks without touching the indirect block table.
- **Mode-specialized variant chains (`aarch64`):** Each compiled PC snapshots
  its entry `(SR & 0xE000, WR == [0xFFFF; 4])` into a guard at block entry,
  specializing 40-bit saturation (`SR_40_MODE_BIT`), `M2`/`M0` multiply shift
  (`SR_MUL_MODIFY`), `MULX` signedness (`SR_MUL_UNSIGNED`), and linear
  `WR == 0xFFFF` increments at compile time. On guard miss, a cold stub emits a
  patchable `b rel26` followed by `EXIT_VARIANT`. Up to `MAX_VARIANTS = 4`
  specialized variants chain linearly via patched `b rel26` miss links; if a
  block observes a 5th distinct mode combination, `DspJit` appends one
  unguarded generic tail variant so all modes stay native with bounded code
  size.
- **Idle wait-loop fast-forward (`EXIT_WAIT_CHECK`):** Pure wait-loop entries
  compile natively, while taken backward `Jcc` jumps targeting a statically
  tagged pure wait-loop entry emit a `cycles_left >= 16` check that returns
  `EXIT_WAIT_CHECK`, allowing `DspLle::try_verify_idle_at_pc` to fast-forward
  genuine idle loops in O(1) while active polling loops stay in native code.

## Verified Zero-Check `BLOOP`/`BLOOPI` Burst Kernel

For straight-line hardware self-loops (`!ends_on_branch && !ends_on_sr_write &&
ends_on_loop_end`) with fixed `±1` `AR` updates and no `WR` or `SR`-mode writes,
`analyze_fast_loop` computes per-`AR` `[min_access, max_access]`, net per-iteration
`AR` deltas, whether `AR3` is written, and which `AR[0..3]` registers pair with
`AR3` in `LD`/`LDAX`. Both backends emit an up-front invariant check once at
loop entry:

1. Active self-loop: `st[3] >= 2`, `st[0] == start_pc`, `st[2] == last_word_pc`,
   and `ifx_event == 0`.
2. Verified mode: `wr == [0xFFFF; 4]` and `SR & 0xE000` matches the compile-time
   snapshot (already guaranteed by the entry variant guard on `aarch64`).
3. Exact cycle budget: `cycles_left >= st[3] * count` (subtracted once up front).
4. Full-burst memory bounds (`S = st[3]`):
   - Every accessed `AR[r]` (`r in 0..3`) satisfies
     `ar[r] + (S - 1) * net_delta[r] + max_access[r] < 0x1000` (strictly DRAM).
   - Accessed `AR3` satisfies either:
     - **DRAM path (`AR3 < 0x1000`):** full burst stays `< 0x1000`, and for any
       `LD`/`LDAX` paired `AR[s]`, both `AR3` and `AR[s]` stay inside single,
       disjoint 1,024-word DRAM banks (`(ar[s] ^ ar[3]) & 0xFC00 != 0` proved
       for every iteration), or
     - **COEF path (`0x1000 <= AR3 < 0x1800`, read-only):** `!written_ar3` and
       full burst stays `< 0x1800` (disjoint from DRAM `AR[0..3]` automatically).

When all proofs pass:
- **Hot `S - 1` iterations:** Execute with zero per-instruction bounds, IFX,
  circular-wrap, or `is_same_mem_area` checks; coalesced `AR` offsets updated
  once per iteration (live byte pointers `x5..x8` with immediate `ldrh`/`strh`
  offsets on `aarch64`, SIB displacements on `x86_64`); and loop-carried
  dead-`SR_CMP_MASK` elision (preserving `SR_OVERFLOW_STICKY` bit 7 via inline
  signed 40-bit overflow checks).
- **Final 1 iteration:** Executes the exact same zero-check body with live-out
  `SR_CMP_MASK` enabled, commits final `AR0..3` once (`ar[r] += S * net_delta[r]`),
  pops `ST0`/`ST2`/`ST3`, sets `PC = end_pc`, and direct-chains to `end_pc`.
- Any boundary crossing, short slice, circular `WR`, or same-bank `AR3` falls
  through cleanly to the 100%-exact general loop body.

## Bit-Exactness Guarantees and Verification

Bit-exact parity with `DspLle::step` is enforced by five structural invariants:
1. **Exact cycle-count guard** (`cycles_left >= count` at every block entry,
   guaranteeing zero cycle overshoot even on 1-cycle slices).
2. **Dynamic `ST2` mid-block guard** on multi-instruction blocks whenever
   `st[3] != 0` and `st[2]` falls strictly inside `start_pc..last_word_pc`.
3. **Inline IFX callbacks with post-instruction cold `EventStub`s** that flush
   `prod` and account completed instructions immediately when an IFX access
   raises an exception or updates `iram_gen`.
4. **Deferred `ExtOp` writeback** in dedicated scratch registers (`R10`/`R11` on
   `x86_64`, `x10`/`x11` on `aarch64`) before committing after `MainOp`.
5. **Up-front burst-loop boundary and disjoint-bank proofs** with transparent
   general-path fallback.

Differential test suite (`crates/gc-dsp-jit/src/tests.rs` and `src/a64.rs`):
- **14/14 tests PASS** on both Linux `x86_64` and real Google Pixel 8 Pro
  (`aarch64-linux-android` API 30, `43111FDJG00078`), including:
  - 3 NDK `aarch64-linux-android30-clang` + `llvm-objdump` bit-exact A64
    instruction encoding, branch-fixup, and logical-immediate unit tests.
  - Lockstep `DspJit` vs `DspLle::step` differential checks across 40-bit ALU
    saturation/flags/shifts, MAC + circular wrap + same-bank `LDAX`, Zelda FIR
    loops + `IFcc`/`SRBITH`, IFX accelerator `ACCOV` bailout + IRAM invalidation,
    `free_dsp_rom` v0.4 boot + `verified_idle`, dynamic `ST2` mid-block guard,
    fast-loop DRAM/COEF boundary crossings, inline IFX + DRAM `AR3` bursts across
    all 8 `SrMode`s, and `variant_chain_overflow_to_generic_and_iram_invalidation`.
- Cross-checked with `cargo clippy --all-targets -- -D warnings` on
  `x86_64-unknown-linux-gnu`, `aarch64-unknown-linux-musl`, and
  `aarch64-apple-darwin` (0 warnings).

## Measured Benchmarks

Release microbenchmarks (`GC_DSP_JIT_BENCH=1`, 120 frames x 500,000 DSP
instructions = 60,000,000 instructions per workload, asserting 100% bit-exact
state equality against `DspLle::run_cycles` at frame 120):

| Host | Workload | `DspLle` Interpreter | `DspJit` Native | Speedup |
|---|---|---|---|---|
| Pixel 8 Pro (`aarch64-linux-android`, ARM64) | `zelda_fir_workload` | `2.746 ms/f` (`182.0 MOPS`) | `0.397 ms/f` (`1,259.4 MOPS`) | `6.92x` |
| Pixel 8 Pro (`aarch64-linux-android`, ARM64) | `mixed_branchy_and_fir_workload` | `3.122 ms/f` (`160.2 MOPS`) | `0.439 ms/f` (`1,138.7 MOPS`) | `7.11x` |
| Linux `x86_64` (see [Performance](../performance.md)) | `zelda_fir_workload` | `1.448 ms/f` (`345.3 MOPS`) | `0.460 ms/f` (`1,087.6 MOPS`) | `3.14x` |
| Linux `x86_64` (see [Performance](../performance.md)) | `mixed_branchy_and_fir_workload` | `2.484 ms/f` (`201.3 MOPS`) | `0.513 ms/f` (`973.9 MOPS`) | `4.58x` |

On live Linux `x86_64` 3D gameplay profiling ([Performance](../performance.md),
commit `eb61296`), native `DspJit` reduced DSP LLE frame time from
`2.202..2.389 ms/f` down to `0.954..0.980 ms/f` (`2.4x..2.5x` live reduction,
`352x` fewer fallbacks, `33x` fewer native entries). Apple Silicon M2
(`aarch64-apple-darwin`) runs the same `emit_a64.rs` backend over `MAP_JIT`
W^X + `sys_icache_invalidate` (standalone M2 `GC_DSP_JIT_BENCH=1` MOPS numbers
have not yet been recorded separately from full-app runs).

## Platform Support and Safety

- On `x86_64` (Linux, Windows, macOS) and `aarch64` (macOS Apple Silicon,
  Android `arm64-v8a`, Linux ARM64), `DspJit::new()` allocates a 2 MiB
  `CodeMemory` via `forge_jit_memory`. If executable memory allocation is denied
  by the host OS or sandbox, `DspJit` logs no error and transparently falls back
  to `DspLle::run_cycles`.
- On other targets (`wasm32`, etc.), `DspJit` compiles with zero `unsafe` code
  and delegates directly to `DspLle::run_cycles`.
- `gc-dsp-jit` enforces `#![deny(unsafe_op_in_unsafe_fn)]` with explicit
  `// SAFETY:` documentation on every `unsafe` block (trampoline entry,
  in-place `CodeMemory::patch` block/variant linking, and stack-scoped IFX host
  callbacks); `a64.rs` and `emit_a64.rs` contain zero `unsafe` blocks, and
  `gc-dsp` remains `#![forbid(unsafe_code)]`.

## Attribution

Architecture, register-pinning strategy, 2 MiB `CodeMemory` / 8,192-slot
direct block table, loop-end analysis, and Macronix DSP `x86_64` codegen
semantics reference Dolphin's `Source/Core/Core/DSP/Jit/x64/`
(`DSPEmitter.cpp`, `DSPJitTables.cpp`, `DSPJitArithmetic.cpp`,
`DSPJitBranch.cpp`, `DSPJitExtOps.cpp`, `DSPJitLoadStore.cpp`,
`DSPJitMultiplier.cpp`, `DSPJitCCUtil.cpp`; GPL-2.0-or-later, additional
copyrights by Duddie & Tratax), ported to Rust for GameCube only under
GPL-3.0-or-later. Dolphin has no ARM64 DSP JIT; the `aarch64` encoder
(`a64.rs`) and backend (`emit_a64.rs`) implement the same bit-exact Macronix
DSP semantics natively from scratch.
