# Macronix DSP Native `x86_64` JIT (`gc-dsp-jit`)

How `gc-dsp-jit` compiles Nintendo GameCube Macronix 16-bit DSP low-level
execution (`DspLle`) into native `x86_64` machine code on top of
`forge_jit_memory::CodeMemory` while keeping `gc-dsp` `#![forbid(unsafe_code)]`,
preserving bit-exact architectural parity with `DspLle::step`, and providing a
transparent interpreter fallback on non-`x86_64` hosts.

## Architecture Overview

`gc-dsp-jit` is an optional acceleration crate wrapping `&mut gc_dsp::lle::DspLle`.
All persistent architectural state and savestate serialization (`DSP0` v1) remain
owned by `gc-dsp`; the JIT holds only derived, disposable machine code and
block-dispatch tables.

| Component | Location | Role |
|---|---|---|
| `DspJit` | `src/lib.rs` | Public entry point (`run_cycles`, `clear`, `invalidate_iram`, `is_native`, `stats`), automatic `iram_gen` invalidation, `verified_idle` O(1) wait-loop fast-forwarding, and transparent fallback to `DspLle::run_cycles` |
| `JitContext` | `src/context.rs` | Flat `#[repr(C)]` execution context pinned in `RBP` with all hot fields within `disp8` (`0..128`) and exact `sync_from_lle` / `sync_to_lle` (`prod_clrp` / `prod_dirty` and `step_counter` sync) |
| `Asm` | `src/x64.rs` | Self-contained `x86_64` encoder supporting 8/16/32/64-bit moves, ALU, `imul`, shifts, SIB memory ops, `cmovcc`, local labels, and cross-buffer relative branches/calls |
| `emit_trampolines` / `compile_block` | `src/emit.rs` | Permanent System V + Win64 ABI trampolines, shared in-buffer micro-helpers, basic-block compiler, and verified fast self-looping `BLOOP`/`BLOOPI` burst compiler |

### Memory and Block Table Layout

- **Code buffer:** A single 2 MiB `forge_jit_memory::CodeMemory` region (matching
  Dolphin's `COMPILED_CODE_SIZE`). When the buffer fills up, `DspJit::clear`
  resets the allocator and re-emits only the permanent trampolines.
- **Direct-mapped block table:** `8,192` function-pointer slots covering both
  IRAM (`0x0000..=0x0FFF` -> slots `0..4096`) and IROM (`0x8000..=0x8FFF` ->
  slots `4096..8192`). Uncompiled entries point to `compile_exit_stub`, so
  dispatching a compiled block requires zero hash lookups or branch misses.
- **Automatic IRAM invalidation:** `DspJit` tracks `DspLle::iram_gen()`. Whenever
  IRAM DMA (`IDMAIn`), reset, or savestate load increments `iram_gen`, `DspJit`
  resets IRAM slots `0..4096` back to `compile_exit_stub` and re-runs the static
  hardware loop-end analyzer on IRAM without discarding compiled IROM blocks.

### Host Register Pinning and Trampolines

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

Shared in-buffer micro-helpers (`h_update_sr64`, `h_update_sr16`,
`h_inc_ar_wrap`, `h_dec_ar_wrap`, `h_increase_ar_wrap`, `h_decrease_ar_wrap`,
`h_push_stack`, `h_pop_stack`, `h_read_dmem_slow`, `h_write_dmem_slow`) use a
custom register ABI preserving `RSI`/`RDI` (`AC0`/`AC1`) with zero Rust FFI
transitions on the hot path, while DSP branch conditions (`Jcc`, `Jmprcc`,
`Call`, `Callr`, `Ret`, `Ifcc`) emit inline 2-to-6 instruction flag checks.
Cold IFX accesses (`addr >= 0xF000`) invoke aligned System V / Win64 C-ABI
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
emit direct 5-byte `jmp rel32` chains patched in place via `CodeMemory::patch`
as targets compile, bypassing `dispatch_pc`'s indirect jump table. Pure
wait-loop entries compile natively, and taken backward `Jcc` jumps into a
statically tagged wait-loop entry trigger `EXIT_WAIT_CHECK` (`cycles_left >= 16`)
so genuine idle loops still fast-forward in O(1) while active loops stay native.

Bit-exact parity with `DspLle::step` is enforced by five structural invariants:

1. **Exact cycle-count guard:** Every block entry checks `cycles_left >= count`
   (`cmp r14, count; jl exit_short_slice`), guaranteeing zero cycle overshoot
   even on 1-cycle slices. Short tails (`< count`) finish in one shot via
   `DspLle::run_cycles` without per-cycle trampoline round-trips.
2. **Dynamic `ST2` mid-block guard:** Multi-instruction blocks check at entry
   whether `st[3] != 0` and `st[2]` falls strictly inside `start_pc..last_word_pc`.
   If software writes `ST2` dynamically without a static `BLOOP`, execution bails
   to `DspLle::step` with zero mismatch.
3. **Direct inline IFX callbacks with post-instruction event stubs:** Memory
   reads/writes touching `addr >= 0xF000` (mailboxes, DSP DMA, ARAM/ADPCM
   accelerator, `DIRQ`) execute inline through `h_read_dmem_slow` /
   `h_write_dmem_slow` -> `jit_read_ifx` / `jit_write_ifx`. Only when an IFX
   access actually raises a new DSP exception or modifies IRAM (`iram_gen`) does
   the callback set `ctx.ifx_event = 1`, causing a deferred cold `EventStub` to
   flush `prod` / `AX` state, account completed instructions, and return
   `EXIT_EVENT` immediately after that instruction finishes.
4. **Inline constant-register access and `R10`/`R11` extended writeback:**
   Parallel `ExtOp`s read memory/registers into `R10`/`R11` before `MainOp` runs
   and commit deferred register writes after `MainOp` without spilling to memory.
   Core register operands (`LRI`, `LRIS`, `LR`, `SR`, `SI`, `MRR`, `LRR*`,
   `SRR*`, `LRS`, `SRS`, `SRSH`) emit direct inline loads/stores.
5. **Verified fast self-looping `BLOOP`/`BLOOPI` burst and fast-SR-mode kernels:**
   For straight-line hardware loops with fixed `±1` `AR` updates and no `WR` or
   `SR`-mode writes, `compile_block` snapshots the loop's entry `SR` arithmetic
   mode (`SR_40_MODE_BIT`, `SR_MUL_MODIFY`, `SR_MUL_UNSIGNED`) and emits an
   up-front invariant check (`st[3] >= 2`, `st[0] == start_pc`,
   `st[2] == last_word_pc`, `wr == [0xFFFF; 4]`, matching `SR & 0xE000`,
   `ifx_event == 0`, `cycles_left >= st[3] * count`, end-of-loop `AR0..2 < 0x1000`,
   and `AR3` verified either in DRAM `< 0x1000` with disjoint 1K banks for
   `Ld`/`Ldax` or in read-only COEF `0x1000..0x1800`). When satisfied, the first
   `st[3] - 1` iterations execute with zero per-instruction bounds/IFX/wrap
   checks, coalesced SIB `AR` displacements updated once per iteration,
   loop-carried dead-`SR_CMP_MASK` elision (preserving `SR_OVERFLOW_STICKY` via
   an inline signed 40-bit overflow check), and register-pinned `AC0` (`RSI`),
   `AC1` (`RDI`), and packed `AX0|AX1` (`RBX`), followed by one final full-`SR`
   fast iteration. Dynamic-`AR` or circular-`WR` multiplier self-loops (such as
   resamplers and circular FIR filters) compile a fast-SR-mode self-loop kernel
   with compile-time `SR` mode specialization, per-`AR` verified `WR == 0xFFFF`
   fast increments, and packed `AX0|AX1` caching in `RBX`. Any boundary
   crossing or mode mismatch transparently falls through to the general
   100%-exact loop body.

## Platform Support and Safety

- On `x86_64` (Linux, Windows, macOS), `DspJit::new()` allocates a 2 MiB
  `CodeMemory` via `forge_jit_memory`. If executable memory allocation is denied
  by the host OS or sandbox, `DspJit` logs no error and transparently falls back
  to `DspLle::run_cycles`.
- On non-`x86_64` targets (`aarch64`, `wasm32`, etc.), `DspJit` compiles with
  zero `unsafe` code and delegates directly to `DspLle::run_cycles`.
- `gc-dsp-jit` enforces `#![deny(unsafe_op_in_unsafe_fn)]` with explicit
  `// SAFETY:` documentation on every `unsafe` block (trampoline entry,
  in-place `CodeMemory::patch` block linking, and stack-scoped IFX host
  callbacks), while `gc-dsp` remains `#![forbid(unsafe_code)]`.

## Attribution

Architecture, register-pinning strategy, 2 MiB `CodeMemory` / 8,192-slot
direct block table, loop-end analysis, and Macronix DSP `x86_64` codegen
semantics reference Dolphin's `Source/Core/Core/DSP/Jit/x64/`
(`DSPEmitter.cpp`, `DSPJitTables.cpp`, `DSPJitArithmetic.cpp`,
`DSPJitBranch.cpp`, `DSPJitExtOps.cpp`, `DSPJitLoadStore.cpp`,
`DSPJitMultiplier.cpp`, `DSPJitCCUtil.cpp`; GPL-2.0-or-later, additional
copyrights by Duddie & Tratax), ported to Rust for GameCube only under
GPL-3.0-or-later.
