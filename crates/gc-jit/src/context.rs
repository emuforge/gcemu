//! Shared `#[repr(C)]` runtime context pinned in a callee-saved register while
//! executing compiled native Gekko blocks.

use gc_cpu::regs::Fpr;

/// Size of the tagged direct-mapped dispatch table (`1 << 18` = 262,144 slots = 4 MiB).
pub const DISPATCH_LEN: usize = 1 << 18;
/// Index mask for `(pc >> 2) & DISPATCH_MASK`.
pub const DISPATCH_MASK: u32 = (DISPATCH_LEN as u32) - 1;

/// Exit reasons written to [`JitContext::exit_reason`] when returning to Rust.
pub mod exit_reason {
    /// Cycle counter reached or passed `limit`.
    pub const LIMIT: u32 = 0;
    /// Branch/dispatch landed on a PC with no compiled block yet.
    pub const UNCOMPILED: u32 = 1;
    /// Instruction requires the interpreter (MMIO, exception, `sc`, `rfi`, `psq_*`, etc.).
    pub const INTERP_STEP: u32 = 2;
    /// Compiled store targeted a 4 KiB MEM1 page containing compiled code.
    pub const SMC: u32 = 3;
}

/// Tagged direct-mapped dispatch table entry (`16` bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct DispatchEntry {
    /// Guest virtual PC tag (`u32::MAX` = empty).
    pub pc: u32,
    /// Active compilation mode tag (encodes `MSR.IR/DR/FP` + `HID2.PSE` + `FPSCR` mode).
    pub mode: u32,
    /// Executable host code entry pointer.
    pub code: *const u8,
}

impl DispatchEntry {
    /// Sentinel empty entry redirecting straight to the uncompiled-block exit trampoline.
    #[inline]
    #[must_use]
    pub const fn empty(uncompiled_trampoline: *const u8) -> Self {
        Self { pc: u32::MAX, mode: u32::MAX, code: uncompiled_trampoline }
    }
}

/// Runtime execution context pinned in `RBP` (`x86_64`) or `X19` (`AArch64`).
///
/// All hot fields sit within the first 128 bytes so `x86_64` uses compact
/// 1-byte signed displacements (`disp8`).
#[repr(C)]
pub struct JitContext {
    /// Pointer to `Gekko::gpr[0]` (32 x `u32`).
    pub gpr_ptr: *mut u32,
    /// Pointer to `Gekko::fpr[0]` (32 x [`Fpr`]).
    pub fpr_ptr: *mut Fpr,
    /// Pointer to `Gekko::spr[0]` (1024 x `u32`).
    pub spr_ptr: *mut u32,
    /// Pointer to `Bus::mem1_mut()` backing RAM (or null if empty).
    pub mem1_ptr: *mut u8,
    /// Pointer to `SmcBitmap::code_pages` (1 byte per 4 KiB MEM1 page).
    pub code_pages_ptr: *const u8,
    /// Pointer to `SmcBitmap::word_bitmap` (1 bit per 32-bit MEM1 instruction word).
    pub word_bitmap_ptr: *const u64,
    /// Pointer to the direct-mapped [`DispatchEntry`] table.
    pub dispatch_ptr: *const DispatchEntry,
    /// Host pointer to the shared epilogue trampoline returning to Rust.
    pub exit_trampoline: *const u8,
    /// Host pointer to the fast direct-mapped PC dispatch stub.
    pub dispatch_stub: *const u8,
    /// Length of MEM1 backing RAM in bytes (up to 24 MiB).
    pub mem1_len: u32,
    /// Effective-to-physical MEM1 fast-path mode:
    /// - `0`: disabled (fallback to interpreter on loads/stores)
    /// - `1`: real-mode (`MSR.DR == 0`, `phys = ea` if `ea < mem1_len`)
    /// - `2`: standard GameCube BAT (`0x8000_0000` / `0xC000_0000` -> `0x0000_0000`)
    pub fast_mem1_mode: u32,
    /// Cached `Gekko::cr` (updated in place by compiled code).
    pub cr: u32,
    /// Cached `Gekko::xer` (updated in place by compiled code).
    pub xer: u32,
    /// Cached `Gekko::fpscr` (updated in place by compiled code).
    pub fpscr: u32,
    /// Active compilation mode tag for dispatch validation.
    pub mode: u32,
    /// Current / exiting guest PC.
    pub pc: u32,
    /// Reason for returning to Rust (see [`exit_reason`]).
    pub exit_reason: u32,
    /// Physical address of a store that hit an SMC code page (`exit_reason::SMC`).
    pub smc_phys: u32,
    /// Cached `Gekko::msr` (read by `mfmsr`, updated inline by fast-path `mtmsr`).
    pub msr: u32,
    /// Non-zero if an external/CPU interrupt is pending (guards inline `mtmsr` EE=1).
    pub irq_pending: u32,
    /// Number of O(1) wait-loop fast-forwards performed during this native entry.
    pub wait_skips: u32,
    /// Current 486 MHz Gekko cycle counter.
    pub cycles: u64,
    /// Current execution slice deadline (`min(caller_deadline, cpu.next_event())`).
    pub limit: u64,
}

impl Default for JitContext {
    fn default() -> Self {
        Self {
            gpr_ptr: core::ptr::null_mut(),
            fpr_ptr: core::ptr::null_mut(),
            spr_ptr: core::ptr::null_mut(),
            mem1_ptr: core::ptr::null_mut(),
            code_pages_ptr: core::ptr::null(),
            word_bitmap_ptr: core::ptr::null(),
            dispatch_ptr: core::ptr::null(),
            exit_trampoline: core::ptr::null(),
            dispatch_stub: core::ptr::null(),
            mem1_len: 0,
            fast_mem1_mode: 0,
            cr: 0,
            xer: 0,
            fpscr: 0,
            mode: 0,
            pc: 0,
            exit_reason: 0,
            smc_phys: 0,
            msr: 0,
            irq_pending: 0,
            wait_skips: 0,
            cycles: 0,
            limit: 0,
        }
    }
}
