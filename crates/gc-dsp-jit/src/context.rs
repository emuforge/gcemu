//! Flat `#[repr(C)]` execution context pinned in `RBP` (`x86_64`) or `x19`
//! (`aarch64`) during native DSP JIT execution.
//!
//! All hot registers (`ar`, `ix`, `wr`, `st`, `ax_l`, `ax_h`, `ac`, `prod`,
//! `cycles_left`, `cr`, `sr`, `pc`, `control_reg`, `exceptions`, `ifx_event`,
//! `dram_ptr`, `coef_ptr`, `blocks_ptr`, `reg_stacks_ptr`) sit within signed
//! `disp8` (`0..128`) of the context base, and `reg_stacks` is referenced in place via
//! `reg_stacks_ptr` (zero 256-byte stack copying on entry/exit).

#![cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#![allow(dead_code)]

use std::mem::offset_of;

use gc_dsp::lle::DspLle;

/// Native execution exited because `cycles_left <= 0` or `CR_HALT` was set.
pub const EXIT_DONE: u32 = 0;
/// Native execution reached an uncompiled PC (`ctx.pc` needs compilation).
pub const EXIT_COMPILE: u32 = 1;
/// Native execution encountered a block longer than remaining `cycles_left`.
pub const EXIT_SHORT_SLICE: u32 = 2;
/// Native execution bailed out cleanly before a rare opcode or pending exception.
pub const EXIT_FALLBACK: u32 = 3;
/// Native execution took a backward jump to a statically-tagged pure wait-loop entry.
pub const EXIT_WAIT_CHECK: u32 = 4;
/// Direct IFX helper raised an exception or invalidated IRAM; re-check without re-stepping.
pub const EXIT_EVENT: u32 = 5;
/// AArch64 only: a specialized block variant's `SR`-mode / `WR` guard missed, so a
/// new variant must be compiled for `ctx.pc` and linked behind the missing one.
pub const EXIT_VARIANT: u32 = 6;

/// C-ABI callback signature for direct IFX reads (`addr >= 0xF000`).
pub type ReadIfxFn = extern "C" fn(*mut JitContext, u16) -> u32;
/// C-ABI callback signature for direct IFX writes (`addr >= 0xF000`).
pub type WriteIfxFn = extern "C" fn(*mut JitContext, u16, u16);

/// Flat C-layout DSP JIT execution state pinned in `RBP`.
#[repr(C)]
pub struct JitContext {
    /// Address registers `AR0..AR3` (`0..8`).
    pub ar: [u16; 4],
    /// Index registers `IX0..IX3` (`8..16`).
    pub ix: [u16; 4],
    /// Wrap registers `WR0..WR3` (`16..24`).
    pub wr: [u16; 4],
    /// Stack top registers `ST0..ST3` (`24..32`).
    pub st: [u16; 4],
    /// Secondary accumulator low parts `AX0.L`, `AX1.L` (`32..36`).
    pub ax_l: [u16; 2],
    /// Secondary accumulator high parts `AX0.H`, `AX1.H` (`36..40`).
    pub ax_h: [u16; 2],
    /// Primary 40-bit sign-extended accumulators `AC0`, `AC1` (`40..56`).
    pub ac: [i64; 2],
    /// 40-bit sign-extended product register (cached in `R15` during native run, `56..64`).
    pub prod: i64,
    /// Remaining DSP cycles in this slice (cached in `R14` during native run, `64..72`).
    pub cycles_left: i64,
    /// Configuration / short-addressing page register (`CR`, `72..74`).
    pub cr: u16,
    /// Status register (`SR`, `74..76`).
    pub sr: u16,
    /// Program counter (`PC`, `76..78`).
    pub pc: u16,
    /// Control register (`CR_HALT`, `78..80`).
    pub control_reg: u16,
    /// Pending exception bitmask (`80`).
    pub exceptions: u8,
    /// Non-zero if `R15` (`prod`) was written by a non-`CLRP` instruction (`81`).
    pub prod_dirty: u8,
    /// Non-zero if the most recent product write was `CLRP` (`82`).
    pub prod_clrp: u8,
    /// Non-zero if an inline IFX callback raised an exception or modified IRAM (`83`).
    pub ifx_event: u8,
    /// Native trampoline exit reason (`EXIT_*`, `84..88`).
    pub exit_reason: u32,
    /// Hardware stack pointers for `ST0..ST3` (`88..92`).
    pub reg_stack_ptrs: [u8; 4],
    /// Padding (`92..96`).
    pub _pad0: u32,
    /// Pointer to `DspLle::dram` (`4,096` words, pinned in `R12`, `96..104`).
    pub dram_ptr: *mut u16,
    /// Pointer to `DspLle::coef` (`2,048` words, pinned in `R13`, `104..112`).
    pub coef_ptr: *const u16,
    /// Pointer to the 8,192-entry direct block dispatch table (pinned in `RBX`, `112..120`).
    pub blocks_ptr: *const *const u8,
    /// Pointer to `DspLle::reg_stacks` (`4 x 32` words, modified in place, `120..128`).
    pub reg_stacks_ptr: *mut u16,
    /// Opaque pointer to stack-scoped `JitHost` (`dsp` + `dma`) during native run (`128..136`).
    pub host_ptr: *mut (),
    /// Function pointer for direct IFX reads (`136..144`).
    pub read_ifx_fn: ReadIfxFn,
    /// Function pointer for direct IFX writes (`144..152`).
    pub write_ifx_fn: WriteIfxFn,
}

pub const OFF_AR: i32 = offset_of!(JitContext, ar) as i32;
pub const OFF_IX: i32 = offset_of!(JitContext, ix) as i32;
pub const OFF_WR: i32 = offset_of!(JitContext, wr) as i32;
pub const OFF_ST: i32 = offset_of!(JitContext, st) as i32;
pub const OFF_AX_L: i32 = offset_of!(JitContext, ax_l) as i32;
pub const OFF_AX_H: i32 = offset_of!(JitContext, ax_h) as i32;
pub const OFF_AC: i32 = offset_of!(JitContext, ac) as i32;
pub const OFF_PROD: i32 = offset_of!(JitContext, prod) as i32;
pub const OFF_CYCLES_LEFT: i32 = offset_of!(JitContext, cycles_left) as i32;
pub const OFF_CR: i32 = offset_of!(JitContext, cr) as i32;
pub const OFF_SR: i32 = offset_of!(JitContext, sr) as i32;
pub const OFF_PC: i32 = offset_of!(JitContext, pc) as i32;
pub const OFF_CONTROL_REG: i32 = offset_of!(JitContext, control_reg) as i32;
pub const OFF_EXCEPTIONS: i32 = offset_of!(JitContext, exceptions) as i32;
pub const OFF_PROD_DIRTY: i32 = offset_of!(JitContext, prod_dirty) as i32;
pub const OFF_PROD_CLRP: i32 = offset_of!(JitContext, prod_clrp) as i32;
pub const OFF_IFX_EVENT: i32 = offset_of!(JitContext, ifx_event) as i32;
pub const OFF_EXIT_REASON: i32 = offset_of!(JitContext, exit_reason) as i32;
pub const OFF_REG_STACK_PTRS: i32 = offset_of!(JitContext, reg_stack_ptrs) as i32;
pub const OFF_DRAM_PTR: i32 = offset_of!(JitContext, dram_ptr) as i32;
pub const OFF_COEF_PTR: i32 = offset_of!(JitContext, coef_ptr) as i32;
pub const OFF_BLOCKS_PTR: i32 = offset_of!(JitContext, blocks_ptr) as i32;
pub const OFF_REG_STACKS_PTR: i32 = offset_of!(JitContext, reg_stacks_ptr) as i32;
pub const OFF_READ_IFX_FN: i32 = offset_of!(JitContext, read_ifx_fn) as i32;
pub const OFF_WRITE_IFX_FN: i32 = offset_of!(JitContext, write_ifx_fn) as i32;

const _: () = {
    assert!(OFF_REG_STACKS_PTR <= 120);
};

impl JitContext {
    /// Creates a zero-initialized context wired to the supplied direct IFX callbacks.
    #[must_use]
    pub const fn new(read_ifx_fn: ReadIfxFn, write_ifx_fn: WriteIfxFn) -> Self {
        Self {
            ar: [0; 4],
            ix: [0; 4],
            wr: [0xffff; 4],
            st: [0; 4],
            ax_l: [0; 2],
            ax_h: [0; 2],
            ac: [0; 2],
            prod: 0,
            cycles_left: 0,
            cr: 0,
            sr: 0,
            pc: 0,
            control_reg: 0,
            exceptions: 0,
            prod_dirty: 0,
            prod_clrp: 0,
            ifx_event: 0,
            exit_reason: EXIT_DONE,
            reg_stack_ptrs: [0; 4],
            _pad0: 0,
            dram_ptr: std::ptr::null_mut(),
            coef_ptr: std::ptr::null(),
            blocks_ptr: std::ptr::null(),
            reg_stacks_ptr: std::ptr::null_mut(),
            host_ptr: std::ptr::null_mut(),
            read_ifx_fn,
            write_ifx_fn,
        }
    }

    /// Loads live DSP state and buffer pointers from `dsp` before entering native code.
    #[inline]
    pub fn sync_from_lle(
        &mut self,
        dsp: &mut DspLle,
        cycles: u64,
        blocks_ptr: *const *const u8,
        host_ptr: *mut (),
    ) {
        self.ar = dsp.ar;
        self.ix = dsp.ix;
        self.wr = dsp.wr;
        self.st = dsp.st;
        self.ax_l = dsp.ax_l;
        self.ax_h = dsp.ax_h;
        self.ac = dsp.ac;
        self.prod = dsp.get_long_product();
        self.cycles_left = cycles as i64;
        self.cr = dsp.cr;
        self.sr = dsp.sr;
        self.pc = dsp.pc;
        self.control_reg = dsp.control_reg;
        self.exceptions = dsp.exceptions;
        self.prod_dirty = 0;
        self.prod_clrp = 0;
        self.ifx_event = 0;
        self.exit_reason = EXIT_DONE;
        self.reg_stack_ptrs = dsp.reg_stack_ptrs;
        self.dram_ptr = dsp.dram.as_mut_ptr();
        self.coef_ptr = dsp.coef.as_ptr();
        self.blocks_ptr = blocks_ptr;
        self.reg_stacks_ptr = dsp.reg_stacks.as_mut_ptr().cast::<u16>();
        self.host_ptr = host_ptr;
    }

    /// Commits live DSP state back into `dsp` after exiting native code.
    #[inline]
    pub fn sync_to_lle(&self, dsp: &mut DspLle, cycles_in: u64) {
        dsp.ar = self.ar;
        dsp.ix = self.ix;
        dsp.wr = self.wr;
        dsp.st = self.st;
        dsp.ax_l = self.ax_l;
        dsp.ax_h = self.ax_h;
        dsp.ac = self.ac;
        if self.prod_clrp != 0 {
            dsp.prod_l = 0x0000;
            dsp.prod_m = 0xfff0;
            dsp.prod_h = 0x00ff;
            dsp.prod_m2 = 0x0010;
        } else if self.prod_dirty != 0 {
            dsp.set_long_product(self.prod);
        }
        let rem = self.cycles_left.max(0) as u64;
        dsp.step_counter = dsp.step_counter.wrapping_add(cycles_in.saturating_sub(rem));
        dsp.cr = self.cr;
        dsp.sr = self.sr;
        dsp.pc = self.pc;
        dsp.control_reg = self.control_reg;
        dsp.exceptions = self.exceptions;
        dsp.reg_stack_ptrs = self.reg_stack_ptrs;
    }
}
