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
    /// Inline Write Gather Pipe staging buffer reached `wgp_limit` and needs a burst flush.
    pub const WGP_FLUSH: u32 = 4;
}

/// Dequantization scale factors `2^(-scale)` for 6-bit signed `GQR.LD_SCALE`
/// (exact bit-for-bit match with `gc-cpu/src/paired.rs`).
#[allow(dead_code)]
pub static DEQUANTIZE_TABLE: [f32; 64] = [
    1.0,
    1.0 / (1u64 << 1) as f32,
    1.0 / (1u64 << 2) as f32,
    1.0 / (1u64 << 3) as f32,
    1.0 / (1u64 << 4) as f32,
    1.0 / (1u64 << 5) as f32,
    1.0 / (1u64 << 6) as f32,
    1.0 / (1u64 << 7) as f32,
    1.0 / (1u64 << 8) as f32,
    1.0 / (1u64 << 9) as f32,
    1.0 / (1u64 << 10) as f32,
    1.0 / (1u64 << 11) as f32,
    1.0 / (1u64 << 12) as f32,
    1.0 / (1u64 << 13) as f32,
    1.0 / (1u64 << 14) as f32,
    1.0 / (1u64 << 15) as f32,
    1.0 / (1u64 << 16) as f32,
    1.0 / (1u64 << 17) as f32,
    1.0 / (1u64 << 18) as f32,
    1.0 / (1u64 << 19) as f32,
    1.0 / (1u64 << 20) as f32,
    1.0 / (1u64 << 21) as f32,
    1.0 / (1u64 << 22) as f32,
    1.0 / (1u64 << 23) as f32,
    1.0 / (1u64 << 24) as f32,
    1.0 / (1u64 << 25) as f32,
    1.0 / (1u64 << 26) as f32,
    1.0 / (1u64 << 27) as f32,
    1.0 / (1u64 << 28) as f32,
    1.0 / (1u64 << 29) as f32,
    1.0 / (1u64 << 30) as f32,
    1.0 / (1u64 << 31) as f32,
    (1u64 << 32) as f32,
    (1u64 << 31) as f32,
    (1u64 << 30) as f32,
    (1u64 << 29) as f32,
    (1u64 << 28) as f32,
    (1u64 << 27) as f32,
    (1u64 << 26) as f32,
    (1u64 << 25) as f32,
    (1u64 << 24) as f32,
    (1u64 << 23) as f32,
    (1u64 << 22) as f32,
    (1u64 << 21) as f32,
    (1u64 << 20) as f32,
    (1u64 << 19) as f32,
    (1u64 << 18) as f32,
    (1u64 << 17) as f32,
    (1u64 << 16) as f32,
    (1u64 << 15) as f32,
    (1u64 << 14) as f32,
    (1u64 << 13) as f32,
    (1u64 << 12) as f32,
    (1u64 << 11) as f32,
    (1u64 << 10) as f32,
    (1u64 << 9) as f32,
    (1u64 << 8) as f32,
    (1u64 << 7) as f32,
    (1u64 << 6) as f32,
    (1u64 << 5) as f32,
    (1u64 << 4) as f32,
    (1u64 << 3) as f32,
    (1u64 << 2) as f32,
    (1u64 << 1) as f32,
];

/// Quantization scale factors `2^(+scale)` for 6-bit signed `GQR.ST_SCALE`
/// (exact bit-for-bit match with `gc-cpu/src/paired.rs`).
#[allow(dead_code)]
pub static QUANTIZE_TABLE: [f32; 64] = [
    1.0,
    (1u64 << 1) as f32,
    (1u64 << 2) as f32,
    (1u64 << 3) as f32,
    (1u64 << 4) as f32,
    (1u64 << 5) as f32,
    (1u64 << 6) as f32,
    (1u64 << 7) as f32,
    (1u64 << 8) as f32,
    (1u64 << 9) as f32,
    (1u64 << 10) as f32,
    (1u64 << 11) as f32,
    (1u64 << 12) as f32,
    (1u64 << 13) as f32,
    (1u64 << 14) as f32,
    (1u64 << 15) as f32,
    (1u64 << 16) as f32,
    (1u64 << 17) as f32,
    (1u64 << 18) as f32,
    (1u64 << 19) as f32,
    (1u64 << 20) as f32,
    (1u64 << 21) as f32,
    (1u64 << 22) as f32,
    (1u64 << 23) as f32,
    (1u64 << 24) as f32,
    (1u64 << 25) as f32,
    (1u64 << 26) as f32,
    (1u64 << 27) as f32,
    (1u64 << 28) as f32,
    (1u64 << 29) as f32,
    (1u64 << 30) as f32,
    (1u64 << 31) as f32,
    1.0 / (1u64 << 32) as f32,
    1.0 / (1u64 << 31) as f32,
    1.0 / (1u64 << 30) as f32,
    1.0 / (1u64 << 29) as f32,
    1.0 / (1u64 << 28) as f32,
    1.0 / (1u64 << 27) as f32,
    1.0 / (1u64 << 26) as f32,
    1.0 / (1u64 << 25) as f32,
    1.0 / (1u64 << 24) as f32,
    1.0 / (1u64 << 23) as f32,
    1.0 / (1u64 << 22) as f32,
    1.0 / (1u64 << 21) as f32,
    1.0 / (1u64 << 20) as f32,
    1.0 / (1u64 << 19) as f32,
    1.0 / (1u64 << 18) as f32,
    1.0 / (1u64 << 17) as f32,
    1.0 / (1u64 << 16) as f32,
    1.0 / (1u64 << 15) as f32,
    1.0 / (1u64 << 14) as f32,
    1.0 / (1u64 << 13) as f32,
    1.0 / (1u64 << 12) as f32,
    1.0 / (1u64 << 11) as f32,
    1.0 / (1u64 << 10) as f32,
    1.0 / (1u64 << 9) as f32,
    1.0 / (1u64 << 8) as f32,
    1.0 / (1u64 << 7) as f32,
    1.0 / (1u64 << 6) as f32,
    1.0 / (1u64 << 5) as f32,
    1.0 / (1u64 << 4) as f32,
    1.0 / (1u64 << 3) as f32,
    1.0 / (1u64 << 2) as f32,
    1.0 / (1u64 << 1) as f32,
];

/// Exact Gekko hardware `fres` / `ps_res` 32-entry approximation table (Dolphin reference,
/// GPL-2.0-or-later), stored as `[base, dec]` pairs.
#[allow(dead_code)]
pub static FRES_TABLE: [[i32; 2]; 32] = [
    [0x7f_f800, 0x3e1],
    [0x78_3800, 0x3a7],
    [0x70_ea00, 0x371],
    [0x6a_0800, 0x340],
    [0x63_8800, 0x313],
    [0x5d_6200, 0x2ea],
    [0x57_9000, 0x2c4],
    [0x52_0800, 0x2a0],
    [0x4c_c800, 0x27f],
    [0x47_ca00, 0x261],
    [0x43_0800, 0x245],
    [0x3e_8000, 0x22a],
    [0x3a_2c00, 0x212],
    [0x36_0800, 0x1fb],
    [0x32_1400, 0x1e5],
    [0x2e_4a00, 0x1d1],
    [0x2a_a800, 0x1be],
    [0x27_2c00, 0x1ac],
    [0x23_d600, 0x19b],
    [0x20_9e00, 0x18b],
    [0x1d_8800, 0x17c],
    [0x1a_9000, 0x16e],
    [0x17_ae00, 0x15b],
    [0x14_f800, 0x15b],
    [0x12_4400, 0x143],
    [0x0f_be00, 0x143],
    [0x0d_3800, 0x12d],
    [0x0a_de00, 0x12d],
    [0x08_8400, 0x11a],
    [0x06_5000, 0x11a],
    [0x04_1c00, 0x108],
    [0x02_0c00, 0x106],
];

/// Exact Gekko hardware `frsqrte` / `ps_rsqrte` 32-entry approximation table (Dolphin reference,
/// GPL-2.0-or-later), stored as `[base, dec]` pairs.
#[allow(dead_code)]
pub static FRSQRTE_TABLE: [[i32; 2]; 32] = [
    [0x1a7_e800, -0x568],
    [0x17c_b800, -0x4f3],
    [0x155_2800, -0x48d],
    [0x130_c000, -0x435],
    [0x10f_2000, -0x3e7],
    [0x0ef_f000, -0x3a2],
    [0x0d2_e000, -0x365],
    [0x0b7_c000, -0x32e],
    [0x09e_5000, -0x2fc],
    [0x086_7000, -0x2d0],
    [0x06f_f000, -0x2a8],
    [0x05a_b800, -0x283],
    [0x046_a000, -0x261],
    [0x033_9800, -0x243],
    [0x021_8800, -0x226],
    [0x010_5800, -0x20b],
    [0x3ff_a000, -0x7a4],
    [0x3c2_9000, -0x700],
    [0x38a_a000, -0x670],
    [0x357_2000, -0x5f2],
    [0x327_9000, -0x584],
    [0x2fb_7000, -0x524],
    [0x2d2_6000, -0x4cc],
    [0x2ac_0000, -0x47e],
    [0x288_1000, -0x43a],
    [0x266_5000, -0x3fa],
    [0x246_8000, -0x3c2],
    [0x228_7000, -0x38e],
    [0x20c_1000, -0x35e],
    [0x1f1_2000, -0x332],
    [0x1d7_9000, -0x30a],
    [0x1bf_4000, -0x2e6],
];

/// 16-byte aligned SSE2 floating-point constant table referenced by compiled
/// `x86_64` code via [`JitContext::fp_consts_ptr`].
#[repr(C, align(16))]
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub struct FpConsts {
    /// `[0x7FFF_FFFF_FFFF_FFFF; 2]` (clears sign bits of both `f64` lanes).
    pub abs_mask: [u64; 2],
    /// `[0x8000_0000_0000_0000; 2]` (sign bits of both `f64` lanes).
    pub sign_mask: [u64; 2],
    /// `[f64::from(f32::MIN_POSITIVE).to_bits(); 2]` (`2^-126`, smallest normal `f32`).
    pub min_norm_f32: [u64; 2],
    /// `[0x47EF_FFFF_EFFF_FFFF; 2]` (largest `f64` strictly below `f32` overflow to Inf).
    pub max_norm_f32: [u64; 2],
    /// `[0x0010_0000_0000_0000; 2]` (`2^-1022`, smallest normal `f64`).
    pub min_norm_f64: [u64; 2],
    /// `[0x7FEF_FFFF_FFFF_FFFF; 2]` (`f64::MAX`, largest finite `f64`).
    pub max_norm_f64: [u64; 2],
    /// `[0x0000_0000_1FFF_FFFF; 2]` (low 29-bit mask for FMA single double-rounding check).
    pub mask_29bit: [u64; 2],
    /// `[0x0000_0000_1000_0000; 2]` (exact halfway 29-bit value for FMA single check).
    pub half_29bit: [u64; 2],
    /// `[0xFFFF_FFFF_F800_0000; 2]` (25-bit mantissa keep mask for `force_25bit`).
    pub mask_25bit_keep: [u64; 2],
    /// `[0x0000_0000_0800_0000; 2]` (25-bit mantissa round bit for `force_25bit`).
    pub mask_25bit_round: [u64; 2],
}

/// Static 16-byte aligned [`FpConsts`] instance shared across all JIT blocks.
#[allow(dead_code)]
pub static FP_CONSTS: FpConsts = FpConsts {
    abs_mask: [0x7FFF_FFFF_FFFF_FFFF; 2],
    sign_mask: [0x8000_0000_0000_0000; 2],
    min_norm_f32: [0x3810_0000_0000_0000; 2],
    max_norm_f32: [0x47EF_FFFF_F000_0000; 2],
    min_norm_f64: [0x0010_0000_0000_0000; 2],
    max_norm_f64: [0x7FEF_FFFF_FFFF_FFFF; 2],
    mask_29bit: [0x0000_0000_1FFF_FFFF; 2],
    half_29bit: [0x0000_0000_1000_0000; 2],
    mask_25bit_keep: [0xFFFF_FFFF_F800_0000; 2],
    mask_25bit_round: [0x0000_0000_0800_0000; 2],
};

/// Target capacity (in bytes) of the inline Write Gather Pipe staging buffer
/// (`512 x 32-byte` GX vertex bursts = 16 KiB) before flushing out to `Bus`.
pub const WGP_STAGING_CAP: usize = 16384;
/// Backing size of [`JitContext::wgp_buf`] (includes 32-byte tail headroom so an
/// 8-byte store right below `wgp_limit` never overflows).
pub const WGP_STAGING_BUF_LEN: usize = WGP_STAGING_CAP + 32;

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

/// Number of entries in the JIT's direct-mapped software DTLB caches (2048 x 4 KiB = 8 MiB).
pub const DTLB_LEN: usize = 2048;
/// Bitmask for indexing [`DTLB_LEN`].
pub const DTLB_MASK: u32 = (DTLB_LEN as u32) - 1;
/// Invalid virtual-page tag sentinel (`0xFFFF_FFFF`, never matches `ea & 0xFFFF_F000`).
pub const DTLB_INVALID: u32 = 0xFFFF_FFFF;

/// Runtime execution context pinned in `RBP` (`x86_64`) or `X19` (`AArch64`).
///
/// All hot fields sit within the first 128 bytes so `x86_64` uses compact
/// 1-byte signed displacements (`disp8`), and `fp_consts` is 16-byte aligned
/// directly inside `JitContext` so SSE2/AVX ops access `[rbp + disp]` with zero
/// pointer reload.
#[repr(C, align(16))]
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
    /// Base pointer pinned in `R13` during native execution: 4 GiB hardware
    /// fastmem arena base when active, or canonical `mem1_ptr` otherwise.
    pub fastmem_ptr: *mut u8,
    /// Unpacked per-field Condition Register bytes (`cr_fields[i] = CR[i] & 0xF`, `0..=7`)
    /// for single-byte branchless `CR` writes and `test` reads on `x86_64`.
    pub cr_fields: [u8; 8],
    /// Cached `XER.SO` bit (`0` or `1`) for single-instruction `CR` update without flags clobber.
    pub xer_so: u8,
    /// Padding for 4-byte alignment.
    pub _pad0: [u8; 3],
    /// Cached `Gekko::spr[spr::LR]` directly inside `disp8` range (avoids `spr_ptr` chase).
    pub lr: u32,
    /// Cached `Gekko::spr[spr::CTR]` directly inside `disp8` range (avoids `spr_ptr` chase).
    pub ctr: u32,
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
    /// Active Write Gather Pipe 4 KiB effective page (`0xCC00_8000` or `0x0C00_8000`; `1` = off).
    pub wgp_fast_ea: u32,
    /// Number of bytes currently buffered inside [`Self::wgp_buf`].
    pub wgp_len: u32,
    /// Flush threshold (`32 - cpu.wgp_buffered_bytes()`).
    pub wgp_limit: u32,
    /// Reserved padding for 8-byte alignment.
    pub _pad1: u32,
    /// Pointer to [`DEQUANTIZE_TABLE`] (64 x `f32`).
    pub dequant_table_ptr: *const f32,
    /// Pointer to [`QUANTIZE_TABLE`] (64 x `f32`).
    pub quant_table_ptr: *const f32,
    /// Pointer to [`FRES_TABLE`] (32 x `[i32; 2]`).
    pub fres_table_ptr: *const [i32; 2],
    /// Pointer to [`FRSQRTE_TABLE`] (32 x `[i32; 2]`).
    pub frsqrte_table_ptr: *const [i32; 2],
    /// Pointer to 16-byte aligned [`FP_CONSTS`] SSE2 constant table.
    pub fp_consts_ptr: *const FpConsts,
    /// Saved host `RSP` on native entry for instant unwinding of `bl`/`blr` host call frames.
    pub saved_rsp: u64,
    /// Lower bound (`saved_rsp - 1024`) capping nested `bl` host stack depth at 64 frames.
    pub min_rsp: u64,
    /// Anchored Gekko cycle matching `tb_base_cycle (mod 12)` (`u64::MAX` when unavailable).
    pub tb_anchor_cycle: u64,
    /// 64-bit Timebase value at [`Self::tb_anchor_cycle`].
    pub tb_anchor_val: u64,
    /// Non-zero when `0xCC00_0000..=0xCC00_7FFF` maps 1:1 R/W to physical `0x0C00_0000..=0x0C00_7FFF`.
    pub mmio_fast_ok: u32,
    /// Host-endian payload value passed to [`Self::mmio_write_fn`].
    pub mmio_val: u32,
    /// Type-erased `&mut B` (`B: Bus`) pointer valid during `run_slice_native`.
    pub bus_ptr: *mut (),
    /// Type-erased `&mut Gekko` pointer valid during `run_slice_native` (for MMU TLB misses).
    pub cpu_ptr: *mut (),
    /// Permanent ABI trampoline saving/restoring cached host regs around `mmio_read_fn`.
    pub mmio_read_tramp: *const u8,
    /// Permanent ABI trampoline saving/restoring cached host regs around `mmio_write_fn`.
    pub mmio_write_tramp: *const u8,
    /// Permanent helper trampoline performing Level-2 `word_bitmap` SMC check.
    pub l2_smc_tramp: *const u8,
    /// Permanent ABI trampoline executing `mtspr DMA_L` Locked L1 DMA inline.
    pub l1_dma_tramp: *const u8,
    /// Pointer to `Gekko::locked_l1[0]` (16 KiB) when `HID2.LCE == 1` and mapped, else null.
    pub locked_l1_ptr: *mut u8,
    /// Monomorphized `unsafe extern "C" fn(*mut JitContext, u32, u32, u64) -> u64` MMIO read helper.
    pub mmio_read_fn: *const (),
    /// Monomorphized `unsafe extern "C" fn(*mut JitContext, u32, u32, u64) -> u64` MMIO write helper.
    pub mmio_write_fn: *const (),
    /// Monomorphized `unsafe extern "C" fn(*mut JitContext, u32, u32, u64) -> u64` MMU read helper.
    pub mmu_read_fn: *const (),
    /// Monomorphized `unsafe extern "C" fn(*mut JitContext, u32, u32, u64) -> u64` MMU write helper.
    pub mmu_write_fn: *const (),
    /// Monomorphized `unsafe extern "C" fn(*mut JitContext, u32, u32, u64) -> u64` Locked L1 DMA helper.
    pub l1_dma_fn: *const (),
    /// Embedded 16-byte aligned SSE2/AVX FP constant table directly addressable off `RBP`.
    pub fp_consts: FpConsts,
    /// Inline 4 KiB (+32B headroom) Write Gather Pipe staging buffer (drained into `Bus`).
    pub wgp_buf: [u8; WGP_STAGING_BUF_LEN],
    /// Direct-mapped 2048-entry read DTLB virtual page tags (`va_page` or [`DTLB_INVALID`]).
    pub dtlb_r_tag: [u32; DTLB_LEN],
    /// Direct-mapped 2048-entry write DTLB virtual page tags (clean non-code MEM1 pages only).
    pub dtlb_w_tag: [u32; DTLB_LEN],
    /// Pre-baked host MEM1 page pointers (`mem1_ptr + phys_page`) for read DTLB hits.
    pub dtlb_r_host: [*mut u8; DTLB_LEN],
    /// Pre-baked host MEM1 page pointers (`mem1_ptr + phys_page`) for write DTLB hits.
    pub dtlb_w_host: [*mut u8; DTLB_LEN],
}

const _: () = {
    assert!(core::mem::align_of::<JitContext>() >= 16);
    assert!(core::mem::offset_of!(JitContext, fp_consts).is_multiple_of(16));
};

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
            fastmem_ptr: core::ptr::null_mut(),
            cr_fields: [0; 8],
            xer_so: 0,
            _pad0: [0; 3],
            lr: 0,
            ctr: 0,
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
            wgp_fast_ea: 1,
            wgp_len: 0,
            wgp_limit: 32,
            _pad1: 0,
            dequant_table_ptr: DEQUANTIZE_TABLE.as_ptr(),
            quant_table_ptr: QUANTIZE_TABLE.as_ptr(),
            fres_table_ptr: FRES_TABLE.as_ptr(),
            frsqrte_table_ptr: FRSQRTE_TABLE.as_ptr(),
            fp_consts_ptr: &raw const FP_CONSTS,
            saved_rsp: 0,
            min_rsp: 0,
            tb_anchor_cycle: u64::MAX,
            tb_anchor_val: 0,
            mmio_fast_ok: 0,
            mmio_val: 0,
            bus_ptr: core::ptr::null_mut(),
            cpu_ptr: core::ptr::null_mut(),
            mmio_read_tramp: core::ptr::null(),
            mmio_write_tramp: core::ptr::null(),
            l2_smc_tramp: core::ptr::null(),
            l1_dma_tramp: core::ptr::null(),
            locked_l1_ptr: core::ptr::null_mut(),
            mmio_read_fn: core::ptr::null(),
            mmio_write_fn: core::ptr::null(),
            mmu_read_fn: core::ptr::null(),
            mmu_write_fn: core::ptr::null(),
            l1_dma_fn: core::ptr::null(),
            fp_consts: FP_CONSTS,
            wgp_buf: [0; WGP_STAGING_BUF_LEN],
            dtlb_r_tag: [DTLB_INVALID; DTLB_LEN],
            dtlb_w_tag: [DTLB_INVALID; DTLB_LEN],
            dtlb_r_host: [core::ptr::null_mut(); DTLB_LEN],
            dtlb_w_host: [core::ptr::null_mut(); DTLB_LEN],
        }
    }
}
