# Macronix DSP Native JIT (`gc-dsp-jit`)

How `gc-dsp-jit` compiles Nintendo GameCube Macronix 16-bit DSP low-level
execution (`DspLle`) into native `x86_64` and `aarch64` machine code on top of
`forge_jit_memory::CodeMemory` while keeping `gc-dsp` `#![forbid(unsafe_code)]`,
preserving bit-exact architectural parity with `DspLle::step`, and providing a
transparent interpreter fallback on other hosts.

## Architecture Overview

`gc-dsp-jit` is an optional acceleration crate wrapping `&mut gc_dsp::lle::DspLle`.
All persistent architectural state and savestate serialization (`DSP0` v1) remain
owned by `gc-dsp`; the JIT holds only derived, disposable machine code and
block-dispatch tables.

| Component | Location | Role |
|---|---|---|
| `DspJit` | `src/lib.rs` | Public entry point (`run_cycles`, `clear`, `invalidate_iram`, `is_native`, `stats`), automatic `iram_gen` invalidation, `verified_idle` O(1) wait-loop fast-forwarding, per-PC variant chain management on AArch64, and transparent fallback to `DspLle::run_cycles` |
| `JitContext` | `src/context.rs` | Flat `#[repr(C)]` execution context with all hot fields within short immediate offset (`0..128`), `EXIT_VARIANT` guard-miss exit code, and exact `sync_from_lle` / `sync_to_lle` (`prod_clrp` / `prod_dirty` and `step_counter` sync) |
| `Asm` (`x86_64`) | `src/x64.rs` | Self-contained `x86_64` encoder supporting 8/16/32/64-bit moves, ALU, `imul`, shifts, SIB memory ops, `cmovcc`, local labels, and cross-buffer relative branches/calls |
| `emit_trampolines` / `compile_block` (`x86_64`) | `src/emit.rs` | Permanent System V + Win64 ABI trampolines, shared in-buffer micro-helpers, basic-block compiler, and verified fast self-looping `BLOOP`/`BLOOPI` burst compiler |
| `Asm` (`aarch64`) | `src/a64.rs` | Self-contained A64 encoder supporting `x0..x30` (strictly omitting `x18`), logical immediate encoding, bitfield ops (`sbfx`/`ubfx`/`bfi`/`sbfiz`), conditional ops (`csel`/`cset`/`csinc`/`csneg`), scaled/register-offset load-stores, local labels, and `b`/`bl`/`b.cond` rel26/rel19 fixups |
| `emit_trampolines` / `compile_block` (`aarch64`) | `src/emit_a64.rs` | Permanent AAPCS64 trampolines, shared in-buffer micro-helpers, `SR`-mode/`WR`-specialized variant chain compiler, direct `b rel26` block chaining, and verified zero-check `BLOOP`/`BLOOPI` burst compiler |

### Memory and Block Table Layout

- **Code buffer:** A single 2 MiB `forge_jit_memory::CodeMemory` region (matching
  Dolphin's `COMPILED_CODE_SIZE`). On macOS ARM64, `CodeMemory` uses `MAP_JIT`
  with `pthread_jit_write_protect_np` W^X toggling and `sys_icache_invalidate`;
  on Linux/Android ARM64, it uses dual-mapped `memfd_create` with explicit
  `dc cvau` / `dsb ish` / `ic ivau` / `dsb ish` / `isb` cache maintenance on
  every push and in-place patch. When the buffer fills up, `DspJit::clear`
  resets the allocator and re-emits only the permanent trampolines.
- **Direct-mapped block table:** `8,192` function-pointer slots covering both
  IRAM (`0x0000..=0x0FFF` -> slots `0..4096`) and IROM (`0x8000..=0x8FFF` ->
  slots `4096..8192`). Uncompiled entries point to `compile_exit_stub`, so
  dispatching a compiled block requires zero hash lookups or branch misses.
- **Automatic IRAM invalidation:** `DspJit` tracks `DspLle::iram_gen()`. Whenever
  IRAM DMA (`IDMAIn`), reset, or savestate load increments `iram_gen`, `DspJit`
  resets IRAM slots `0..4096` back to `compile_exit_stub`, clears IRAM variant
  chains, and re-runs the static hardware loop-end analyzer on IRAM without
  discarding compiled IROM blocks.

### Host Register Pinning and Trampolines (`x86_64`)

`enter_dispatcher` saves callee-saved registers for the host ABI (System V on
Linux/macOS, Win64 on Windows), loads pinned registers from `JitContext`, and
jumps straight into `dispatch_pc`:

| Host register | Pinned value | Notes |
|---|---|---|
| `RBP` | `&mut JitContext` | Hot state within signed `disp8` (`0..128`), with `reg_stacks_ptr` modifying `DspLle::reg_stacks` in place instead of copying 256 B per exit |
| `RSI` | `ac[0]: i64` | Globally pinned 40-bit sign-extended accumulator 0 across all basic blocks and helpers |
| `RDI` | `ac[1]: i64` | Globally pinned 40-bit sign-extended accumulator 1 across all basic blocks and helpers |
| `R12` | `DspLle::dram.as_mut_ptr()` | 4,096-word DRAM direct SIB base |
| `R13` | `DspLle::coef.as_ptr()` | 2,048-word DROM/COEF direct SIB base (temporarily aliased to `R12` or `coef_ptr - 0x2000` inside verified fast loops so `AR3` reads/writes DRAM or COEF without extra checks, then restored on exit) |
| `R14` | `cycles_left: i64` | Exact DSP cycle downcounter; `step_counter` is derived in `sync_to_lle` |
| `R15` | `prod: i64` | 40-bit sign-extended multiplier product register |
| `RBX` | `blocks.as_ptr()` | Direct-mapped 8,192-entry block table (temporarily repurposed inside verified burst loops and fast-mode self-loops to pack `AX0\|AX1`, then reloaded from `[RBP + OFF_BLOCKS_PTR]`) |

### Host Register Pinning and Trampolines (`aarch64`)

`enter_dispatcher` saves AAPCS64 callee-saved registers `x19..x30`, loads the
entire hot DSP register file into `x19..x28`, and branches directly into
`dispatch_pc`. Because all pinned state lives in AAPCS64 callee-saved registers,
C-ABI Rust IFX callbacks (`jit_read_ifx` / `jit_write_ifx`) preserve every
pinned register automatically; IFX trampolines only spill live scratch registers
`x8..x15` and `x29`/`x30`. Register `x18` is omitted from `a64.rs` and never
touched (reserved as the platform register on Darwin/macOS and Shadow Call Stack
on Android).

| Host register | Pinned value | Notes |
|---|---|---|
| `x19` | `&mut JitContext` | Hot state within scaled immediate offsets (`0..128`) |
| `x20` | `DspLle::dram.as_mut_ptr()` | 4,096-word DRAM base (`ldrh`/`strh` with `uxtw #1`) |
| `x21` | `DspLle::coef.as_ptr()` | 2,048-word DROM/COEF base |
| `x22` | `cycles_left: i64` | Exact DSP cycle downcounter |
| `x23` | `prod: i64` | 40-bit multiplier product (lazily sign-extended via `sext40`) |
| `x24` / `x25` | `ac[0]` / `ac[1]` | Globally pinned 40-bit sign-extended accumulators |
| `w26` / `w27` | `AX0` / `AX1` | Globally pinned packed `AX.H << 16 \| AX.L` (extracted via `sbfx`/`ubfx`, updated via `bfi`) |
| `w28` | `SR` | Globally pinned status register (eliminating per-op `SR` memory traffic) |
| `x5`..`x8`, `x15` | Burst loop pointers & counter | Temporarily hold live DRAM/COEF byte pointers for `AR0..3` and the `st[3] - 1` counter inside verified zero-check `BLOOP`/`BLOOPI` burst loops |

Shared in-buffer micro-helpers (`h_update_sr64`/`h_sr64`,
`h_update_sr16`/`h_sr16`, `h_inc_ar_wrap`/`h_inc_wrap`,
`h_dec_ar_wrap`/`h_dec_wrap`, `h_increase_ar_wrap`/`h_increase_wrap`,
`h_decrease_ar_wrap`/`h_decrease_wrap`, `h_push_stack`/`h_push`,
`h_pop_stack`/`h_pop`, `h_read_dmem_slow`/`h_rd_slow`,
`h_write_dmem_slow`/`h_wr_slow`) use custom register ABIs preserving all pinned
accumulators with zero Rust FFI transitions on the hot path, while DSP branch
conditions (`Jcc`, `Jmprcc`, `Call`, `Callr`, `Ret`, `Ifcc`) emit inline flag
checks. Cold IFX accesses (`addr >= 0xF000`) invoke aligned host C-ABI
trampolines (`jit_read_ifx` via `DspLle::read_ifx_hot` for inline `IFX_ACDRAW`
raw ARAM and `IFX_ACDSAMP` 4-bit ADPCM streaming, and `jit_write_ifx`) directly
from native code without exiting the dispatcher.

## Basic-Block Compilation and Bit-Exactness Guarantees

`compile_block` reads `DspLle::decoded_inst(pc)` directly from `gc-dsp`'s
pre-decoded IRAM/IROM table (zero duplicated decoder tables) and compiles up to
64 instructions per block, stopping at branches, `IFcc`, writes to `$SR` /
`SBSET` on interrupt-enable bits, statically analyzed
`LOOP`/`LOOPI`/`BLOOP`/`BLOOPI` end addresses, or cold fallback instructions
(`HALT`, `RTI`, `ILRR*`, `$ST2`/`$ST3`, and `$PROD*` direct register ops).
`SI`, `$ST0`, `$ST1`, and `$SR` register ops compile natively.

Same-region block edges (straight-line fallthrough, unconditional `JMP`, both
edges of conditional `Jcc`, unconditional `CALL`, and hardware loop-pop exits)
emit direct chains (`5`-byte `jmp rel32` on `x86_64`, `4`-byte `b rel26` on
`aarch64`) patched in place via `CodeMemory::patch` as targets compile,
bypassing `dispatch_pc`'s indirect jump table. Pure wait-loop entries compile
natively, and taken backward `Jcc` jumps into a statically tagged wait-loop
entry trigger `EXIT_WAIT_CHECK` (`cycles_left >= 16`) so genuine idle loops
still fast-forward in O(1) while active loops stay native.

On `aarch64`, each basic block compiles up to `4` mode-specialized variants
guarded on `(SR & 0xE000, WR == [0xFFFF; 4])` and chained via patched `b rel26`
guard-miss branches; if a hot PC sees more than `4` distinct mode combinations,
`DspJit` appends a single unguarded generic variant to the tail of the chain so
all modes stay compiled without unbounded code growth.

Bit-exact parity with `DspLle::step` is enforced by five structural invariants:

1. **Exact cycle-count guard:** Every block entry checks `cycles_left >= count`,
   guaranteeing zero cycle overshoot even on 1-cycle slices. Short tails
   (`< count`) finish in one shot via `DspLle::run_cycles` without per-cycle
   trampoline round-trips.
2. **Dynamic `ST2` mid-block guard:** Multi-instruction blocks check at entry
   whether `st[3] != 0` and `st[2]` falls strictly inside `start_pc..last_word_pc`.
   If software writes `ST2` dynamically without a static `BLOOP`, execution bails
   to `DspLle::step` with zero mismatch.
3. **Direct inline IFX callbacks with post-instruction event stubs:** Memory
   reads/writes touching `addr >= 0xF000` (mailboxes, DSP DMA, ARAM/ADPCM
   accelerator, `DIRQ`) execute inline through the slow DMEM helpers to
   `jit_read_ifx` / `jit_write_ifx`. Only when an IFX access actually raises a
   new DSP exception or modifies IRAM (`iram_gen`) does the callback set
   `ctx.ifx_event = 1`, causing a deferred cold event stub to flush `prod` /
   `AX` state, account completed instructions, and return `EXIT_EVENT`
   immediately after that instruction finishes.
4. **Inline constant-register access and deferred extended writeback:**
   Parallel `ExtOp`s read memory/registers into scratch registers (`R10`/`R11`
   on `x86_64`, `x10`/`x11` on `aarch64`) before `MainOp` runs and commit
   deferred register writes after `MainOp` without spilling to memory. Core
   register operands (`LRI`, `LRIS`, `LR`, `SR`, `SI`, `MRR`, `LRR*`, `SRR*`,
   `LRS`, `SRS`, `SRSH`) emit direct inline loads/stores.
5. **Verified fast self-looping `BLOOP`/`BLOOPI` burst kernels:**
   For straight-line hardware loops with fixed `±1` `AR` updates and no `WR` or
   `SR`-mode writes, both backends snapshot the loop's entry `SR` arithmetic
   mode (`SR_40_MODE_BIT`, `SR_MUL_MODIFY`, `SR_MUL_UNSIGNED`) and emit an
   up-front invariant check (`st[3] >= 2`, `st[0] == start_pc`,
   `st[2] == last_word_pc`, `wr == [0xFFFF; 4]`, matching `SR & 0xE000`,
   `ifx_event == 0`, `cycles_left >= st[3] * count`, end-of-loop `AR0..2 < 0x1000`,
   and `AR3` verified either in DRAM `< 0x1000` with disjoint 1K banks for
   `Ld`/`Ldax` or in read-only COEF `0x1000..0x1800`). When satisfied, the first
   `st[3] - 1` iterations execute with zero per-instruction bounds/IFX/wrap
   checks, coalesced `AR` offsets updated once per iteration (using live byte
   pointers `x5..x8` on `aarch64` and SIB displacements on `x86_64`),
   loop-carried dead-`SR_CMP_MASK` elision (preserving `SR_OVERFLOW_STICKY`),
   and register-pinned `AC0`, `AC1`, and packed `AX0|AX1`, followed by one final
   full-`SR` fast iteration. Any boundary crossing or mode mismatch
   transparently falls through to the general 100%-exact loop body.

## Benchmarks

Release benchmarks (`GC_DSP_JIT_BENCH=1`, 120 frames x 500,000 DSP instructions
= 60M instructions per workload, asserting 100% bit-exact state equality against
`DspLle::run_cycles` at frame 120):

| Host | Workload | `DspLle` interpreter | `DspJit` native | Speedup |
|---|---|---|---|---|
| Pixel 8 Pro (`aarch64-linux-android`, ARM64) | `zelda_fir_workload` | `2.662 ms/f` (`187.8 MOPS`) | `0.399 ms/f` (`1,254.2 MOPS`) | `6.68x` |
| Pixel 8 Pro (`aarch64-linux-android`, ARM64) | `mixed_branchy_and_fir_workload` | `3.164 ms/f` (`158.0 MOPS`) | `0.438 ms/f` (`1,142.7 MOPS`) | `7.23x` |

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
  callbacks), while `gc-dsp` remains `#![forbid(unsafe_code)]`.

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
