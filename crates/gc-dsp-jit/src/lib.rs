//! Native `x86_64` dynamic recompiler for the Nintendo GameCube Macronix 16-bit DSP
//! built on `forge-jit-memory`.
//!
//! Ported from Dolphin's `Core/DSP/Jit/x64/` (`DSPEmitter`, `DSPJitTables`,
//! `DSPJitArithmetic`, `DSPJitBranch`, `DSPJitExtOps`, `DSPJitLoadStore`,
//! `DSPJitMultiplier`, `DSPJitCCUtil`; `GPL-2.0-or-later` -> `GPL-3.0-or-later`).
//!
//! Keeps `crates/gc-dsp` `#![forbid(unsafe_code)]` while accelerating default
//! hardware-accurate DSP LLE execution on `x86_64` hosts and falling back
//! transparently to `DspLle::run_cycles` on non-`x86_64` hosts or when executable
//! code memory is unavailable.

#![deny(unsafe_op_in_unsafe_fn)]

#[cfg(target_arch = "x86_64")]
mod context;
#[cfg(target_arch = "x86_64")]
mod emit;
#[cfg(target_arch = "x86_64")]
mod x64;

#[cfg(test)]
mod tests;

use gc_dsp::lle::DspLle;
use gc_types::DmaMemory;

/// Execution statistics collected by [`DspJit`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DspJitStats {
    /// Total basic blocks compiled into native `x86_64` code.
    pub compiled_blocks: u64,
    /// Total interpreter fallback single steps (`EXIT_FALLBACK` + `EXIT_SHORT_SLICE`).
    pub fallback_steps: u64,
    /// Total cache resets due to IRAM invalidation or code-buffer wrap.
    pub cache_resets: u64,
}

#[cfg(target_arch = "x86_64")]
mod native {
    use std::collections::HashMap;

    use forge_jit_memory::CodeMemory;
    use gc_dsp::lle::DspLle;
    use gc_types::DmaMemory;

    use crate::DspJitStats;
    use crate::context::{
        EXIT_COMPILE, EXIT_DONE, EXIT_EVENT, EXIT_FALLBACK, EXIT_SHORT_SLICE, EXIT_WAIT_CHECK,
        JitContext,
    };
    use crate::emit::{PatchSite, Trampolines, analyze_loop_ends, compile_block, emit_trampolines};

    /// Default executable code cache size (2 MiB, matching Dolphin `COMPILED_CODE_SIZE`).
    const CODE_MEM_BYTES: usize = 2 * 1024 * 1024;
    /// Total direct-mapped block table slots (`0..4096` IRAM + `4096..8192` IROM).
    const BLOCK_SLOTS: usize = 8192;

    type EnterFn = unsafe extern "C" fn(*mut JitContext);

    /// Stack-scoped host handle passed via `JitContext::host_ptr` during a native run
    /// for direct C-ABI IFX callbacks (`jit_read_ifx` / `jit_write_ifx`).
    struct JitHost<'a> {
        dsp: &'a mut DspLle,
        dma: &'a mut dyn DmaMemory,
    }

    extern "C" fn jit_read_ifx(ctx: *mut JitContext, addr: u16) -> u32 {
        // SAFETY: `ctx` points to the live stack-scoped `JitContext` for the entire duration
        // of `enter_dispatcher` and is exclusively accessed by this thread.
        let ctx = unsafe { &mut *ctx };
        // SAFETY: `ctx.host_ptr` points to the live stack-scoped `JitHost` for the entire
        // duration of `enter_dispatcher`, and no Rust reference to `dsp.dram`/`dsp.coef` is held.
        let host = unsafe { &mut *ctx.host_ptr.cast::<JitHost<'_>>() };
        let old_exc = host.dsp.exceptions;
        let val = host.dsp.read_ifx_hot(addr, host.dma);
        let new_exc = host.dsp.exceptions;
        if new_exc != old_exc {
            ctx.exceptions = new_exc;
            ctx.ifx_event = 1;
        }
        u32::from(val)
    }

    extern "C" fn jit_write_ifx(ctx: *mut JitContext, addr: u16, val: u16) {
        // SAFETY: `ctx` points to the live stack-scoped `JitContext` for the entire duration
        // of `enter_dispatcher` and is exclusively accessed by this thread.
        let ctx = unsafe { &mut *ctx };
        // SAFETY: `ctx.host_ptr` points to the live stack-scoped `JitHost` for the entire
        // duration of `enter_dispatcher`, and no Rust reference to `dsp.dram`/`dsp.coef` is held.
        let host = unsafe { &mut *ctx.host_ptr.cast::<JitHost<'_>>() };
        let old_exc = host.dsp.exceptions;
        let old_gen = host.dsp.iram_gen();
        host.dsp.write_ifx(addr, val, host.dma);
        let new_exc = host.dsp.exceptions;
        if new_exc != old_exc {
            ctx.exceptions = new_exc;
            ctx.ifx_event = 1;
        }
        if host.dsp.iram_gen() != old_gen {
            ctx.ifx_event = 1;
        }
    }

    /// Active `x86_64` native Macronix DSP JIT engine.
    pub struct NativeDspJit {
        code_mem: CodeMemory,
        tramp: Trampolines,
        code_base: *const u8,
        enter_ptr: *const u8,
        compile_stub_ptr: *const u8,
        blocks: Box<[*const u8; BLOCK_SLOTS]>,
        pending_links: HashMap<usize, Vec<usize>>,
        iram_loop_ends: Box<[bool; 4096]>,
        irom_loop_ends: Box<[bool; 4096]>,
        irom_analyzed: bool,
        last_iram_gen: u32,
        ctx: JitContext,
        pub stats: DspJitStats,
    }

    // SAFETY: `NativeDspJit` owns its `CodeMemory` and dispatch table exclusively;
    // raw code pointers point strictly inside `self.code_mem` and are never shared across threads.
    unsafe impl Send for NativeDspJit {}

    impl std::fmt::Debug for NativeDspJit {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("NativeDspJit")
                .field("code_used", &self.code_mem.used())
                .field("code_cap", &self.code_mem.capacity())
                .field("stats", &self.stats)
                .finish()
        }
    }

    #[inline(always)]
    const fn pc_to_slot(pc: u16) -> Option<usize> {
        if (pc & 0x7000) != 0 {
            return None;
        }
        Some((((pc >> 3) & 0x1000) | (pc & 0x0fff)) as usize)
    }

    impl NativeDspJit {
        pub fn try_new() -> Option<Self> {
            let mut code_mem = CodeMemory::new(CODE_MEM_BYTES).ok()?;
            let tramp = emit_trampolines(&mut code_mem);
            let code_base = code_mem.next().wrapping_sub(code_mem.used());
            let enter_ptr = code_base.wrapping_add(tramp.enter_dispatcher);
            let compile_stub_ptr = code_base.wrapping_add(tramp.compile_exit_stub);
            let blocks = Box::new([compile_stub_ptr; BLOCK_SLOTS]);
            Some(Self {
                code_mem,
                tramp,
                code_base,
                enter_ptr,
                compile_stub_ptr,
                blocks,
                pending_links: HashMap::new(),
                iram_loop_ends: Box::new([false; 4096]),
                irom_loop_ends: Box::new([false; 4096]),
                irom_analyzed: false,
                last_iram_gen: u32::MAX,
                ctx: JitContext::new(jit_read_ifx, jit_write_ifx),
                stats: DspJitStats::default(),
            })
        }

        pub fn clear(&mut self) {
            self.code_mem.reset();
            self.tramp = emit_trampolines(&mut self.code_mem);
            self.code_base = self.code_mem.next().wrapping_sub(self.code_mem.used());
            self.enter_ptr = self.code_base.wrapping_add(self.tramp.enter_dispatcher);
            self.compile_stub_ptr = self.code_base.wrapping_add(self.tramp.compile_exit_stub);
            self.blocks.fill(self.compile_stub_ptr);
            self.pending_links.clear();
            self.last_iram_gen = u32::MAX;
            self.stats.cache_resets = self.stats.cache_resets.wrapping_add(1);
        }

        pub fn invalidate_iram(&mut self) {
            self.blocks[..4096].fill(self.compile_stub_ptr);
            self.pending_links.retain(|&slot, _| slot >= 4096);
            self.last_iram_gen = u32::MAX;
            if self.code_mem.used() > self.code_mem.capacity() - 128 * 1024 {
                self.clear();
            }
        }

        fn ensure_analyzed(&mut self, dsp: &DspLle) {
            if !self.irom_analyzed {
                analyze_loop_ends(dsp, 0x8000, &mut self.irom_loop_ends);
                self.irom_analyzed = true;
            }
            let iram_gen = dsp.iram_gen();
            if iram_gen != self.last_iram_gen {
                if self.code_mem.used() > self.code_mem.capacity() - 128 * 1024 {
                    self.clear();
                } else {
                    self.blocks[..4096].fill(self.compile_stub_ptr);
                    self.pending_links.retain(|&slot, _| slot >= 4096);
                }
                analyze_loop_ends(dsp, 0x0000, &mut self.iram_loop_ends);
                self.last_iram_gen = iram_gen;
            }
        }

        pub fn run_cycles(&mut self, dsp: &mut DspLle, mut cycles: u64, dma: &mut dyn DmaMemory) {
            if cycles == 0 || dsp.is_halted() {
                return;
            }

            // Fast path 1: already parked in a fixed-point-verified pure idle wait loop.
            if let Some((loop_pc, loop_len)) = dsp.verified_idle()
                && !dsp.has_enabled_exception()
                && dsp.pc == loop_pc
            {
                let len = u64::from(loop_len);
                if cycles >= len {
                    let skip = (cycles / len) * len;
                    dsp.step_counter = dsp.step_counter.wrapping_add(skip);
                    cycles -= skip;
                    if cycles == 0 {
                        return;
                    }
                }
            }

            self.ensure_analyzed(dsp);

            while cycles > 0 && !dsp.is_halted() {
                // Re-check verified idle loop after any fallback / wait verification.
                if let Some((loop_pc, loop_len)) = dsp.verified_idle()
                    && !dsp.has_enabled_exception()
                    && dsp.pc == loop_pc
                {
                    let len = u64::from(loop_len);
                    if cycles >= len {
                        let skip = (cycles / len) * len;
                        dsp.step_counter = dsp.step_counter.wrapping_add(skip);
                        cycles -= skip;
                        if cycles == 0 {
                            break;
                        }
                    }
                }

                // Small slices (`<= 4` cycles) finish faster directly than paying context sync.
                if cycles <= 4 {
                    while cycles > 0 && !dsp.is_halted() {
                        dsp.step(dma);
                        cycles -= 1;
                    }
                    self.ensure_analyzed(dsp);
                    break;
                }

                // If an exception is enabled right now, let `dsp.step` vector it bit-exact.
                if dsp.has_enabled_exception() {
                    dsp.step(dma);
                    cycles -= 1;
                    self.stats.fallback_steps += 1;
                    self.ensure_analyzed(dsp);
                    continue;
                }

                // Sync state into flat C context and run native dispatcher!
                let blocks_ptr = self.blocks.as_ptr();
                let mut host = JitHost { dsp, dma };
                let host_ptr = (&raw mut host).cast::<()>();
                self.ctx.sync_from_lle(host.dsp, cycles, blocks_ptr, host_ptr);

                // SAFETY: `self.enter_ptr` points to our permanent `enter_dispatcher`
                // trampoline inside `self.code_mem`, built for this host ABI (`extern "C"`),
                // and `self.ctx` + `host` outlive the call with valid `dram_ptr`, `coef_ptr`,
                // `blocks_ptr`, `reg_stacks_ptr`, and `host_ptr` pointers.
                unsafe {
                    let entry: EnterFn = std::mem::transmute(self.enter_ptr);
                    entry(&mut self.ctx);
                }

                self.ctx.sync_to_lle(host.dsp, cycles);
                let dsp = host.dsp;
                let dma = host.dma;
                cycles = self.ctx.cycles_left.max(0) as u64;

                match self.ctx.exit_reason {
                    EXIT_DONE => break,
                    EXIT_EVENT => {
                        self.ensure_analyzed(dsp);
                    }
                    EXIT_COMPILE => {
                        let pc = dsp.pc;
                        if let Some(slot) = pc_to_slot(pc) {
                            let mut new_patches: Vec<PatchSite> = Vec::new();
                            let loop_ends = if pc < 0x1000 {
                                &self.iram_loop_ends
                            } else {
                                &self.irom_loop_ends
                            };
                            let ptr = if let Some(p) = compile_block(
                                dsp,
                                pc,
                                loop_ends,
                                &self.tramp,
                                &self.blocks,
                                self.code_base,
                                self.compile_stub_ptr,
                                &mut self.code_mem,
                                &mut new_patches,
                            ) {
                                p
                            } else {
                                self.clear();
                                self.ensure_analyzed(dsp);
                                new_patches.clear();
                                let loop_ends = if pc < 0x1000 {
                                    &self.iram_loop_ends
                                } else {
                                    &self.irom_loop_ends
                                };
                                compile_block(
                                    dsp,
                                    pc,
                                    loop_ends,
                                    &self.tramp,
                                    &self.blocks,
                                    self.code_base,
                                    self.compile_stub_ptr,
                                    &mut self.code_mem,
                                    &mut new_patches,
                                )
                                .expect("block must fit after fresh CodeMemory reset")
                            };
                            self.blocks[slot] = ptr;
                            for patch in new_patches {
                                self.pending_links
                                    .entry(patch.target_slot)
                                    .or_default()
                                    .push(patch.disp_buf_off);
                            }
                            if let Some(sites) = self.pending_links.remove(&slot) {
                                let target_off = (ptr as usize) - (self.code_base as usize);
                                for disp_buf_off in sites {
                                    let rel = (target_off as isize) - ((disp_buf_off + 4) as isize);
                                    let disp = i32::try_from(rel)
                                        .expect("DSP JIT CodeMemory fits in rel32");
                                    let at = self.code_base.wrapping_add(disp_buf_off);
                                    // SAFETY: `NativeDspJit` holds exclusive `&mut self` (no code
                                    // in `self.code_mem` is executing), `at` points to the 4-byte
                                    // `rel32` displacement of an emitted `jmp rel32` inside
                                    // `self.code_mem`, and `ptr` is a valid compiled block entry.
                                    unsafe {
                                        self.code_mem.patch(at, &disp.to_le_bytes());
                                    }
                                }
                            }
                            self.stats.compiled_blocks += 1;
                        } else {
                            dsp.step(dma);
                            cycles = cycles.saturating_sub(1);
                            self.stats.fallback_steps += 1;
                            self.ensure_analyzed(dsp);
                        }
                    }
                    EXIT_WAIT_CHECK => {
                        if let Some(rem) = dsp.try_verify_idle_at_pc(cycles, dma) {
                            cycles = rem;
                            self.ensure_analyzed(dsp);
                        } else {
                            dsp.step(dma);
                            cycles = cycles.saturating_sub(1);
                            self.stats.fallback_steps += 1;
                            self.ensure_analyzed(dsp);
                        }
                    }
                    EXIT_SHORT_SLICE => {
                        // Finish the remaining short tail (`< block_len <= 64`) in one shot
                        // without bouncing back and forth across the JIT trampoline!
                        dsp.run_cycles(cycles, dma);
                        self.stats.fallback_steps += cycles;
                        self.ensure_analyzed(dsp);
                        break;
                    }
                    EXIT_FALLBACK => {
                        dsp.step(dma);
                        cycles = cycles.saturating_sub(1);
                        self.stats.fallback_steps += 1;
                        self.ensure_analyzed(dsp);
                    }
                    _ => break,
                }
            }
        }
    }
}

/// Native Macronix 16-bit DSP dynamic recompiler handle.
///
/// Uses the native `x86_64` JIT backend on supported hosts and falls back
/// transparently to `DspLle::run_cycles` on non-`x86_64` hosts or if
/// `CodeMemory` allocation is unsupported.
#[derive(Debug)]
pub struct DspJit {
    #[cfg(target_arch = "x86_64")]
    inner: Option<native::NativeDspJit>,
}

impl Default for DspJit {
    fn default() -> Self {
        Self::new()
    }
}

impl DspJit {
    /// Creates a new Macronix DSP JIT instance (allocating executable code memory
    /// on `x86_64`, or falling back cleanly to interpreter mode if unavailable).
    #[must_use]
    pub fn new() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            Self { inner: native::NativeDspJit::try_new() }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            Self {}
        }
    }

    /// Returns true if the native `x86_64` JIT backend is active.
    #[must_use]
    pub const fn is_native(&self) -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            self.inner.is_some()
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    }

    /// Returns execution and compilation counters.
    #[must_use]
    pub fn stats(&self) -> DspJitStats {
        #[cfg(target_arch = "x86_64")]
        {
            self.inner.as_ref().map_or_else(DspJitStats::default, |j| j.stats)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            DspJitStats::default()
        }
    }

    /// Invalidates all compiled IRAM blocks (e.g. after DSP reset or IRAM upload).
    pub fn invalidate_iram(&mut self) {
        #[cfg(target_arch = "x86_64")]
        if let Some(j) = self.inner.as_mut() {
            j.invalidate_iram();
        }
    }

    /// Clears the entire compiled code cache (IRAM and IROM).
    pub fn clear(&mut self) {
        #[cfg(target_arch = "x86_64")]
        if let Some(j) = self.inner.as_mut() {
            j.clear();
        }
    }

    /// Executes `cycles` Macronix DSP cycles (at 81 MHz), returning early if halted.
    ///
    /// Maintains 100% bit-exact parity with `DspLle::step` across all architectural
    /// state (`AR`, `IX`, `WR`, `ST`, `CR`, `SR`, `PROD`, `AX`, `AC`, `PC`, `DRAM`,
    /// stacks, exceptions, `step_counter`, and verified idle loops).
    pub fn run_cycles(&mut self, dsp: &mut DspLle, cycles: u64, dma: &mut dyn DmaMemory) {
        #[cfg(target_arch = "x86_64")]
        if let Some(j) = self.inner.as_mut() {
            j.run_cycles(dsp, cycles, dma);
            return;
        }
        dsp.run_cycles(cycles, dma);
    }
}
