//! Native `x86_64` and `AArch64` (+ NEON) dynamic recompiler for the Nintendo
//! GameCube IBM Gekko (PowerPC 750CXe) CPU on `forge-jit-memory`.
//!
//! This is one of the named crates in `gcemu` permitted to contain `unsafe`
//! code (entering executable buffers in `forge_jit_memory::CodeMemory` and
//! patching direct branch links). Every `unsafe` block carries a `// SAFETY:`
//! comment (`#[deny(unsafe_op_in_unsafe_fn)]`).
#![deny(unsafe_op_in_unsafe_fn)]

#[cfg(any(target_arch = "aarch64", test))]
pub(crate) mod a64;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64", test))]
pub(crate) mod analyze;
#[cfg(any(target_arch = "aarch64", test))]
pub(crate) mod backend_a64;
#[cfg(any(target_arch = "aarch64", test))]
pub(crate) mod backend_a64_fp;
#[cfg(any(target_arch = "aarch64", test))]
pub(crate) mod backend_a64_fpmem;
#[cfg(target_arch = "x86_64")]
pub(crate) mod backend_x64;
#[cfg(target_arch = "x86_64")]
pub(crate) mod backend_x64_fp;
pub(crate) mod code_parts;
pub(crate) mod context;
#[cfg(target_arch = "x86_64")]
pub(crate) mod regcache;
#[cfg(any(target_arch = "aarch64", test))]
pub(crate) mod regcache_a64;
pub(crate) mod smc;
#[cfg(target_arch = "x86_64")]
pub(crate) mod x64;

use std::collections::HashMap;
use std::fmt;

#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
use forge_jit_memory::{FastmemGuard, FaultInfo};
use gc_cpu::Gekko;
use gc_cpu::mmu::{AccessKind, Translation};
use gc_cpu::regs::{Fpr, exc_bits, fpscr_bits, hid2_bits, hid4_bits, msr_bits, spr};
use gc_types::map::MEM1_SIZE;
use gc_types::{Bus, Cycle};

use crate::code_parts::{CodeParts, DEFAULT_PART_BYTES, DEFAULT_PART_COUNT, Dropped};
use crate::context::{
    DISPATCH_LEN, DISPATCH_MASK, DispatchEntry, JitContext, WGP_STAGING_CAP, exit_reason,
};
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
use crate::smc::MEM1_PAGES;
use crate::smc::SmcBitmap;

#[cfg(target_arch = "aarch64")]
use crate::a64::Asm64;
#[cfg(target_arch = "aarch64")]
use crate::backend_a64::{A64Config, MAX_BLOCK_INSNS_A64, compile_block_a64, emit_a64_trampolines};
#[cfg(target_arch = "x86_64")]
use crate::backend_x64::{CompileConfig, MAX_BLOCK_INSNS, compile_block_x64, emit_x64_trampolines};
#[cfg(target_arch = "x86_64")]
use crate::x64::Asm;

/// Diagnostic counters for [`GekkoJit`] execution, linking, SMC, and evictions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct JitStats {
    /// Total basic blocks compiled into native host code.
    pub blocks_compiled: u64,
    /// Total native block entries from Rust.
    pub entries: u64,
    /// Total direct static branch patches linked (`jmp rel32` / `b rel26`).
    pub direct_links: u64,
    /// Total ring partitions evicted to reclaim code space.
    pub parts_evicted: u64,
    /// Total compiled blocks dropped by partition eviction.
    pub blocks_evicted: u64,
    /// Total self-modifying code traps detected by compiled stores.
    pub smc_hits: u64,
    /// Total explicit range invalidations (`icbi` / DMA).
    pub range_invalidations: u64,
    /// Total interpreter fallback steps executed.
    pub interp_steps: u64,
    /// Total `b .` O(1) wait-loop fast-forwards executed natively.
    pub wait_skips: u64,
}

/// Architectural state mismatch reported by [`GekkoJit::run_checked`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JitDiff {
    /// Guest PC where the divergence was detected.
    pub pc: u32,
    /// Human-readable description of the mismatched register or memory word.
    pub detail: String,
}

impl fmt::Display for JitDiff {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "JIT mismatch at PC {:#010x}: {}", self.pc, self.detail)
    }
}

impl std::error::Error for JitDiff {}

/// Permanent native ABI trampolines emitted at the start of partition 0.
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
#[derive(Clone, Copy, Debug)]
struct Trampolines {
    enter: *const u8,
    exit: *const u8,
    dispatch: *const u8,
    uncompiled: *const u8,
}

/// Outgoing direct-branch patch site inside a compiled block.
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
#[derive(Clone, Copy, Debug)]
struct OutgoingPatch {
    patch_addr: *const u8,
    fallback_addr: *const u8,
    target_key: u64,
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    is_call: bool,
}

/// Incoming direct-branch site targeting a specific guest block key.
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
#[derive(Clone, Copy, Debug)]
struct IncomingLink {
    src_key: u64,
    patch_addr: *const u8,
    fallback_addr: *const u8,
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    is_call: bool,
}

/// Metadata for one compiled block resident in the ring-partitioned code cache.
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
#[derive(Clone, Debug)]
struct BlockMeta {
    pc: u32,
    mode: u32,
    code: *const u8,
    code_len: usize,
    #[allow(dead_code)]
    insn_count: u32,
    #[allow(dead_code)]
    cycles: u32,
    outgoing: Vec<OutgoingPatch>,
}

/// Architecture-independent compiled block payload handed to the shared cache installer.
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
struct NativeBlock {
    code: Vec<u8>,
    insn_count: u32,
    cycles: u32,
    /// `(patch_offset, fallback_offset, target_pc, is_call)` relative to the block start.
    patches: Vec<(usize, usize, u32, bool)>,
    /// Hardware fastmem fault sites: `(fault_offset, stub_offset, is_store)`.
    fastmem_sites: Vec<(usize, usize, bool)>,
    is_self_spin: bool,
}

/// Sorted mapping from one faulting hardware-fastmem host PC to its out-of-line
/// recovery stub, searched inside the async-signal-safe `SIGSEGV`/`SIGBUS` callback.
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct FastmemFaultEntry {
    fault_pc: usize,
    stub_pc: usize,
    is_store: u8,
    patched: u8,
    mem1_faults: u16,
}

/// Maximum fastmem fault events buffered during one native execution slice so
/// multiple returning WGP/mixed-page faults are all backpatched on exit.
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
const MAX_PENDING_FAULTS: usize = 64;

/// Single recorded fault event for post-exit backpatching.
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct PendingFault {
    fault_pc: usize,
    stub_pc: usize,
    guest_addr: u32,
    is_store: u8,
}

/// Maximum ring partitions supported by the async-signal-safe fastmem fault table.
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
const MAX_FASTMEM_PARTS: usize = 16;

/// One ring partition's monotonically sorted slice of fastmem fault entries.
///
/// Because each `CodeParts` partition appends blocks strictly monotonically upward,
/// entries pushed into a partition are ALWAYS sorted by `fault_pc` in O(1) time
/// with zero sorting ever required, and partition eviction is O(1) `clear()`.
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
#[repr(C)]
#[derive(Clone, Copy)]
struct FaultPartSlice {
    range_start: usize,
    range_end: usize,
    ptr: *const FastmemFaultEntry,
    len: usize,
}

#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
impl Default for FaultPartSlice {
    fn default() -> Self {
        Self { range_start: 0, range_end: 0, ptr: core::ptr::null(), len: 0 }
    }
}

/// Async-signal-safe context passed to [`fastmem_fault_callback`].
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
#[repr(C)]
struct FaultHandlerCtx {
    part_count: usize,
    parts: [FaultPartSlice; MAX_FASTMEM_PARTS],
    pending_len: usize,
    pending: [PendingFault; MAX_PENDING_FAULTS],
}

#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
impl Default for FaultHandlerCtx {
    fn default() -> Self {
        Self {
            part_count: 0,
            parts: [FaultPartSlice::default(); MAX_FASTMEM_PARTS],
            pending_len: 0,
            pending: [PendingFault::default(); MAX_PENDING_FAULTS],
        }
    }
}

/// Async-signal-safe `SIGSEGV`/`SIGBUS` handler callback: locates the ring partition
/// owning `info.pc`, binary-searches its monotonically sorted `FastmemFaultEntry`
/// slice, records the fault for post-exit backpatching, and redirects host PC
/// straight to the block's out-of-line stub.
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
unsafe fn fastmem_fault_callback(ctx_ptr: *mut (), info: FaultInfo) -> Option<usize> {
    if ctx_ptr.is_null() {
        return None;
    }
    // SAFETY: `ctx_ptr` points to `GekkoJit::fault_ctx` which lives for the entire
    // `FastmemGuard` scope, and every `parts[p]` slice is immutable while compiled
    // code runs on this thread.
    let ctx = unsafe { &mut *ctx_ptr.cast::<FaultHandlerCtx>() };
    let mut found: Option<FastmemFaultEntry> = None;
    let pcount = ctx.part_count.min(MAX_FASTMEM_PARTS);
    for &part in ctx.parts.iter().take(pcount) {
        if info.pc >= part.range_start
            && info.pc < part.range_end
            && part.len > 0
            && !part.ptr.is_null()
        {
            // SAFETY: `part.ptr` is valid for `part.len` sorted elements during native execution.
            let entries = unsafe { core::slice::from_raw_parts(part.ptr, part.len) };
            let idx = entries.binary_search_by_key(&info.pc, |e| e.fault_pc).ok()?;
            found = Some(entries[idx]);
            break;
        }
    }
    let entry = found?;
    let n = ctx.pending_len;
    if n < MAX_PENDING_FAULTS {
        ctx.pending[n] = PendingFault {
            fault_pc: entry.fault_pc,
            stub_pc: entry.stub_pc,
            guest_addr: info.guest_addr,
            is_store: entry.is_store,
        };
        ctx.pending_len = n + 1;
    }
    Some(entry.stub_pc)
}

/// Direct C-ABI MMIO read helper invoked from `FastmemLoadStub` via `mmio_read_tramp`.
///
/// Returns `(val as u64) | ((cost as u64) << 32) | ((irq_now as u64) << 63)`.
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
unsafe extern "C" fn jit_mmio_read<B: Bus>(
    ctx_ptr: *mut JitContext,
    phys: u32,
    kind: u32,
    now: u64,
) -> u64 {
    // SAFETY: `ctx_ptr` and `ctx.bus_ptr` are valid, exclusively borrowed for this
    // synchronous native slice (`bus_ptr` is cleared immediately upon slice exit).
    let ctx = unsafe { &mut *ctx_ptr };
    let bank = phys & 0xFFFF_FC00;
    if ctx.wgp_len != 0 && matches!(bank, 0x0C00_0000 | 0x0C00_1000 | 0x0C00_3000) {
        return u64::MAX;
    }
    // SAFETY: `ctx.bus_ptr` points to the exclusively borrowed `&mut B` for this slice.
    let bus = unsafe { &mut *ctx.bus_ptr.cast::<B>() };
    let (val, cost) = match kind {
        1 => {
            let (v, c) = bus.read8(phys, now);
            (u32::from(v), c)
        }
        2 => {
            let (v, c) = bus.read16(phys, now);
            (u32::from(v), c)
        }
        6 => {
            let (v, c) = bus.read16(phys, now);
            (v as i16 as i32 as u32, c)
        }
        _ => bus.read32(phys, now),
    };
    if bus.external_irq_pending() {
        ctx.irq_pending = 1;
    }
    let early_evt = bus.next_event_cycle() < ctx.limit;
    let irq_now = u64::from((ctx.irq_pending != 0 && (ctx.msr & msr_bits::EE) != 0) || early_evt);
    u64::from(val) | (u64::from(cost) << 32) | (irq_now << 63)
}

/// Direct C-ABI MMIO write helper invoked from `FastmemStoreStub` via `mmio_write_tramp`.
///
/// Returns `u64::MAX` (without touching `bus`) if `phys` belongs to a DMA/FIFO-reset
/// MMIO bank (`PI`, `DI`, `EXI`, or `DSP AR_DMA_CNT`) that requires outer-loop SMC
/// invalidation, otherwise returns `(cost as u64) | ((irq_now as u64) << 63)`.
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
unsafe extern "C" fn jit_mmio_write<B: Bus>(
    ctx_ptr: *mut JitContext,
    phys: u32,
    size: u32,
    now: u64,
) -> u64 {
    let bank = phys & 0xFFFF_FC00;
    let safe = matches!(
        bank,
        0x0C00_0000 | 0x0C00_1000 | 0x0C00_2000 | 0x0C00_4000 | 0x0C00_6400 | 0x0C00_6C00
    ) || (bank == 0x0C00_5000 && !(0x0C00_5028..=0x0C00_502F).contains(&phys))
        || matches!(phys, 0x0C00_3000 | 0x0C00_3004);
    if !safe {
        return u64::MAX;
    }
    // SAFETY: `ctx_ptr` and `ctx.bus_ptr` are valid, exclusively borrowed for this
    // synchronous native slice (`bus_ptr` is cleared immediately upon slice exit).
    let ctx = unsafe { &mut *ctx_ptr };
    if ctx.wgp_len != 0 && matches!(bank, 0x0C00_0000 | 0x0C00_1000 | 0x0C00_3000) {
        return u64::MAX;
    }
    // SAFETY: `ctx.bus_ptr` points to the exclusively borrowed `&mut B` for this slice.
    let bus = unsafe { &mut *ctx.bus_ptr.cast::<B>() };
    let val = ctx.mmio_val;
    let cost = match size {
        1 => bus.write8(phys, val as u8, now),
        2 => bus.write16(phys, val as u16, now),
        _ => bus.write32(phys, val, now),
    };
    if bus.external_irq_pending() {
        ctx.irq_pending = 1;
    }
    let early_evt = bus.next_event_cycle() < ctx.limit;
    let irq_now = u64::from((ctx.irq_pending != 0 && (ctx.msr & msr_bits::EE) != 0) || early_evt);
    u64::from(cost) | (irq_now << 63)
}

/// Direct C-ABI paged-MMU read helper invoked on `dtlb_r` miss from `mmio_read_tramp`.
///
/// Translates `ea` through `Gekko::translate(Read)`. If it maps to a single-page MEM1
/// location, caches the 4 KiB translation in `ctx.dtlb_r` (supervisor DR=1) and returns
/// the host-endian value; returns `u64::MAX` on DSI fault, cross-page, or non-MEM1 access.
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
unsafe extern "C" fn jit_mmu_read<B: Bus>(
    ctx_ptr: *mut JitContext,
    ea: u32,
    kind: u32,
    _now: u64,
) -> u64 {
    let size = match kind {
        1 => 1usize,
        2 | 6 => 2,
        4 => 4,
        _ => return u64::MAX,
    };
    if ((ea & 0xFFF) as usize) + size > 4096 {
        return u64::MAX;
    }
    // SAFETY: `ctx_ptr` is valid and exclusively borrowed for `run_slice_native`.
    let ctx = unsafe { &mut *ctx_ptr };
    // SAFETY: `ctx.cpu_ptr` points to the exclusively borrowed `&mut Gekko` for this slice.
    let cpu = unsafe { &mut *ctx.cpu_ptr.cast::<Gekko>() };
    // SAFETY: `ctx.bus_ptr` points to the exclusively borrowed `&mut B` for this slice.
    let bus = unsafe { &mut *ctx.bus_ptr.cast::<B>() };
    cpu.msr = ctx.msr;
    let phys = match cpu.translate(bus, ea, AccessKind::Read) {
        Translation::Mapped { phys, .. } => phys,
        _ => return u64::MAX,
    };
    let (val, mem1_len) = {
        let mem1 = bus.mem1();
        let p = phys as usize;
        if p + size > mem1.len() {
            return u64::MAX;
        }
        let v = match kind {
            1 => u32::from(mem1[p]),
            2 => u32::from(u16::from_be_bytes([mem1[p], mem1[p + 1]])),
            6 => u16::from_be_bytes([mem1[p], mem1[p + 1]]) as i16 as i32 as u32,
            _ => u32::from_be_bytes([mem1[p], mem1[p + 1], mem1[p + 2], mem1[p + 3]]),
        };
        (v, mem1.len())
    };
    if (ctx.msr & (msr_bits::DR | msr_bits::PR)) == msr_bits::DR
        && !ctx.mem1_ptr.is_null()
        && ((phys & 0xFFFF_F000) as usize) + 4096 <= mem1_len
    {
        let va_page = ea & 0xFFFF_F000;
        let phys_page = phys & 0xFFFF_F000;
        let host_page = ctx.mem1_ptr.wrapping_add(phys_page as usize);
        let idx = ((va_page >> 12) & context::DTLB_MASK) as usize;
        ctx.dtlb_r_tag[idx] = va_page;
        ctx.dtlb_r_host[idx] = host_page;
        let page = (phys_page >> 12) as usize;
        // SAFETY: `ctx.code_pages_ptr` points to `SmcBitmap::code_pages` (`MEM1_PAGES` bytes).
        let has_code = page < MEM1_PAGES && unsafe { *ctx.code_pages_ptr.add(page) } != 0;
        if !has_code
            && matches!(
                cpu.translate(bus, ea, AccessKind::Write),
                Translation::Mapped { phys: wp, .. } if (wp & 0xFFFF_F000) == phys_page
            )
        {
            ctx.dtlb_w_tag[idx] = va_page;
            ctx.dtlb_w_host[idx] = host_page;
        }
    }
    u64::from(val)
}

/// Direct C-ABI paged-MMU write helper invoked on `dtlb_w` miss from `mmio_write_tramp`.
///
/// Translates `ea` through `Gekko::translate(Write)`. If it maps to a single-page MEM1
/// location with NO compiled JIT code (`code_pages[phys >> 12] == 0`), caches the 4 KiB
/// translation in `ctx.dtlb_w` (supervisor DR=1), writes the value, and returns `0`;
/// returns `u64::MAX` on DSI fault, cross-page, SMC code-page hazard, or non-MEM1 access.
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
unsafe extern "C" fn jit_mmu_write<B: Bus>(
    ctx_ptr: *mut JitContext,
    ea: u32,
    size: u32,
    _now: u64,
) -> u64 {
    let sz = match size {
        1 => 1usize,
        2 => 2,
        4 => 4,
        _ => return u64::MAX,
    };
    if ((ea & 0xFFF) as usize) + sz > 4096 {
        return u64::MAX;
    }
    // SAFETY: `ctx_ptr` is valid and exclusively borrowed for `run_slice_native`.
    let ctx = unsafe { &mut *ctx_ptr };
    // SAFETY: `ctx.cpu_ptr` points to the exclusively borrowed `&mut Gekko` for this slice.
    let cpu = unsafe { &mut *ctx.cpu_ptr.cast::<Gekko>() };
    // SAFETY: `ctx.bus_ptr` points to the exclusively borrowed `&mut B` for this slice.
    let bus = unsafe { &mut *ctx.bus_ptr.cast::<B>() };
    cpu.msr = ctx.msr;
    let phys = match cpu.translate(bus, ea, AccessKind::Write) {
        Translation::Mapped { phys, .. } => phys,
        _ => return u64::MAX,
    };
    let p = phys as usize;
    let page = p >> 12;
    if page >= MEM1_PAGES {
        return u64::MAX;
    }
    // SAFETY: `ctx.code_pages_ptr` points to `SmcBitmap::code_pages` (`MEM1_PAGES` bytes).
    let has_code = unsafe { *ctx.code_pages_ptr.add(page) } != 0;
    if has_code {
        return u64::MAX;
    }
    let mem1 = bus.mem1_mut();
    if p + sz > mem1.len() {
        return u64::MAX;
    }
    if (ctx.msr & (msr_bits::DR | msr_bits::PR)) == msr_bits::DR
        && !ctx.mem1_ptr.is_null()
        && ((phys & 0xFFFF_F000) as usize) + 4096 <= mem1.len()
    {
        let va_page = ea & 0xFFFF_F000;
        let phys_page = phys & 0xFFFF_F000;
        let host_page = ctx.mem1_ptr.wrapping_add(phys_page as usize);
        let idx = ((va_page >> 12) & context::DTLB_MASK) as usize;
        ctx.dtlb_r_tag[idx] = va_page;
        ctx.dtlb_r_host[idx] = host_page;
        ctx.dtlb_w_tag[idx] = va_page;
        ctx.dtlb_w_host[idx] = host_page;
    }
    let val = ctx.mmio_val;
    match sz {
        1 => mem1[p] = val as u8,
        2 => {
            let b = (val as u16).to_be_bytes();
            mem1[p] = b[0];
            mem1[p + 1] = b[1];
        }
        _ => {
            let b = val.to_be_bytes();
            mem1[p..p + 4].copy_from_slice(&b);
        }
    }
    0
}

/// Direct C-ABI Locked L1 Cache DMA helper invoked from `mtspr DMA_L` (`l1_dma_tramp`).
///
/// If the DMA targets MEM1 (`L1 -> MEM1`) and overlaps any compiled JIT code page,
/// returns `u64::MAX` without modifying state so the caller falls back cleanly for
/// full SMC invalidation; otherwise executes the DMA inline and returns its bus cost.
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
unsafe extern "C" fn jit_l1_dma<B: Bus>(
    ctx_ptr: *mut JitContext,
    val: u32,
    _unused: u32,
    _now: u64,
) -> u64 {
    // SAFETY: `ctx_ptr`, `ctx.cpu_ptr`, and `ctx.bus_ptr` are valid and exclusively
    // borrowed for the synchronous duration of `run_slice_native`.
    let ctx = unsafe { &mut *ctx_ptr };
    // SAFETY: `ctx.cpu_ptr` points to `&mut Gekko` for this slice.
    let cpu = unsafe { &mut *ctx.cpu_ptr.cast::<Gekko>() };
    // SAFETY: `ctx.bus_ptr` points to `&mut B` for this slice.
    let bus = unsafe { &mut *ctx.bus_ptr.cast::<B>() };

    let req = gc_cpu::regs::L1DmaRequest::from_regs(cpu.spr[spr::DMAU], val);
    if !req.trigger {
        cpu.spr[spr::DMAL] = val;
        return 0;
    }
    let total_bytes = (req.num_blocks as usize) * 32;
    if !req.load_to_lc {
        // Check whether any destination MEM1 page carries compiled JIT code.
        let phys_base = (req.mem_addr & 0x01FF_FFFF) as usize;
        let start_page = phys_base >> 12;
        let end_page = (phys_base + total_bytes.saturating_sub(1)) >> 12;
        for p in start_page..=end_page {
            // SAFETY: `ctx.code_pages_ptr` points to `SmcBitmap::code_pages` (`MEM1_PAGES` bytes).
            if p < MEM1_PAGES && unsafe { *ctx.code_pages_ptr.add(p) } != 0 {
                return u64::MAX;
            }
        }
    }
    cpu.spr[spr::DMAL] = val;
    cpu.execute_l1_dma(bus);
    u64::from(cpu.take_pending_bus_cost())
}

/// CPU execution mode flags governing native code generation for a basic block.
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct ModeFlags {
    fast_mem1_mode: u32,
    mem1_len: u32,
    use_fastmem: bool,
    supervisor: bool,
    big_endian: bool,
    fp_enabled: bool,
    fp_arith_fast: bool,
    fp_ni: bool,
    ps_enabled: bool,
    psq_enabled: bool,
    gqr0_is_zero: bool,
    xer_so_zero: bool,
}

/// Native `x86_64` / `AArch64` Gekko dynamic recompiler.
pub struct GekkoJit {
    #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
    code: Option<CodeParts>,
    #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
    trampolines: Option<Trampolines>,
    #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
    dispatch: Vec<DispatchEntry>,
    #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
    blocks: HashMap<u64, BlockMeta>,
    #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
    incoming: HashMap<u64, Vec<IncomingLink>>,
    /// Non-IBAT (paged virtual memory) block entries `(key, page_va, page_phys)` bucketed by
    /// 6-bit PowerPC TLB set `((pc >> 12) & 0x3F)` so `tlbie` only evicts blocks whose
    /// virtual-to-physical mapping actually changed instead of flushing unaffected pages.
    #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
    paged_blocks_by_tlb_set: Box<[Vec<(u64, u32, u32)>; 64]>,
    #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
    smc: SmcBitmap,
    #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
    ctx: Box<JitContext>,
    #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
    scratch_keys: Vec<u64>,
    #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
    scratch_insts: Vec<u32>,
    #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
    dbat_cache_key: ([u32; 17], u32),
    #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
    dbat_cache_ok: bool,
    #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
    dbat_wgp_ok: bool,
    #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
    dbat_l1_ok: bool,
    #[cfg(target_arch = "x86_64")]
    has_fma: bool,
    #[cfg(target_arch = "x86_64")]
    has_movbe: bool,
    #[cfg(target_arch = "x86_64")]
    has_sse41: bool,
    #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
    fastmem_faults: Vec<Vec<FastmemFaultEntry>>,
    #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
    fault_ctx: Box<FaultHandlerCtx>,
    #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
    active_fastmem_base: usize,
    #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
    active_fastmem_page_size: usize,
    #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
    fastmem_l1_prot_rw: Option<bool>,
    #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
    fastmem_l1_seeded_base: usize,
    #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
    protected_pages: Box<[bool; MEM1_PAGES]>,
    #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
    pending_unprotect: Vec<usize>,
    #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
    need_unprotect_all: bool,
    #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
    last_mmu_mode: u32,
    #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
    last_mem1_ptr: *mut u8,
    #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
    tb_anchor_cycle: u64,
    #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
    tb_anchor_val: u64,
    #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
    tb_anchor_valid: bool,
    #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
    fallback_counts: Option<HashMap<(u32, u32, u8), u64>>,
    stats: JitStats,
}

// SAFETY: `GekkoJit` owns its `CodeParts`, `JitContext`, and dispatch table exclusively;
// raw pointers stored inside `BlockMeta`/`DispatchEntry` point strictly into `self.code`.
unsafe impl Send for GekkoJit {}

impl fmt::Debug for GekkoJit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GekkoJit")
            .field("supported", &Self::is_supported())
            .field("compiled_blocks", &self.compiled_blocks())
            .field("stats", &self.stats)
            .finish()
    }
}

impl Default for GekkoJit {
    fn default() -> Self {
        Self::new()
    }
}

impl GekkoJit {
    /// Creates a new Gekko JIT with the default 8 x 2 MiB (16 MiB) ring-partitioned code cache.
    ///
    /// If the host OS denies executable JIT memory, the instance stays valid and
    /// transparently falls back to `gc-cpu`'s interpreter.
    #[must_use]
    pub fn new() -> Self {
        Self::with_partitions(DEFAULT_PART_COUNT, DEFAULT_PART_BYTES)
    }

    /// Creates a new Gekko JIT with custom ring partition count and size (power of two > 32 KiB).
    #[must_use]
    pub fn with_partitions(part_count: usize, part_bytes: usize) -> Self {
        #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
        {
            #[cfg(target_arch = "x86_64")]
            let max_insns = MAX_BLOCK_INSNS;
            #[cfg(target_arch = "aarch64")]
            let max_insns = MAX_BLOCK_INSNS_A64;

            let mut jit = Self {
                code: None,
                trampolines: None,
                dispatch: Vec::new(),
                blocks: HashMap::new(),
                incoming: HashMap::new(),
                paged_blocks_by_tlb_set: Box::new(core::array::from_fn(|_| Vec::new())),
                smc: SmcBitmap::new(),
                ctx: Box::new(JitContext::default()),
                scratch_keys: Vec::new(),
                scratch_insts: Vec::with_capacity(max_insns),
                dbat_cache_key: ([0; 17], 0),
                dbat_cache_ok: false,
                dbat_wgp_ok: false,
                dbat_l1_ok: false,
                #[cfg(target_arch = "x86_64")]
                has_fma: std::is_x86_feature_detected!("fma"),
                #[cfg(target_arch = "x86_64")]
                has_movbe: std::is_x86_feature_detected!("movbe"),
                #[cfg(target_arch = "x86_64")]
                has_sse41: std::is_x86_feature_detected!("sse4.1"),
                fastmem_faults: (0..part_count.min(MAX_FASTMEM_PARTS))
                    .map(|_| Vec::new())
                    .collect(),
                fault_ctx: Box::new(FaultHandlerCtx::default()),
                active_fastmem_base: 0,
                active_fastmem_page_size: 4096,
                fastmem_l1_prot_rw: None,
                fastmem_l1_seeded_base: 0,
                protected_pages: Box::new([false; MEM1_PAGES]),
                pending_unprotect: Vec::new(),
                need_unprotect_all: false,
                last_mmu_mode: u32::MAX,
                last_mem1_ptr: core::ptr::null_mut(),
                tb_anchor_cycle: u64::MAX,
                tb_anchor_val: 0,
                tb_anchor_valid: false,
                fallback_counts: None,
                stats: JitStats::default(),
            };
            if let Ok(mut parts) = CodeParts::new(part_count, part_bytes) {
                #[cfg(target_arch = "x86_64")]
                let (
                    bytes,
                    exit_off,
                    dispatch_off,
                    uncomp_off,
                    mmio_read_off,
                    mmio_write_off,
                    l2_smc_off,
                    l1_dma_off,
                ) = emit_x64_trampolines();
                #[cfg(target_arch = "aarch64")]
                let (
                    bytes,
                    exit_off,
                    dispatch_off,
                    uncomp_off,
                    mmio_read_off,
                    mmio_write_off,
                    l2_smc_off,
                    l1_dma_off,
                ) = {
                    let (b, o) = emit_a64_trampolines();
                    (
                        b,
                        o.exit,
                        o.dispatch,
                        o.uncompiled,
                        o.mmio_read,
                        o.mmio_write,
                        o.l2_smc,
                        0usize,
                    )
                };

                if let Some(base) = parts.memory.push(&bytes) {
                    parts.begin();
                    let tramp = Trampolines {
                        enter: base,
                        exit: base.wrapping_add(exit_off),
                        dispatch: base.wrapping_add(dispatch_off),
                        uncompiled: base.wrapping_add(uncomp_off),
                    };
                    jit.dispatch = vec![DispatchEntry::empty(tramp.uncompiled); DISPATCH_LEN];
                    jit.ctx.exit_trampoline = tramp.exit;
                    jit.ctx.dispatch_stub = tramp.dispatch;
                    jit.ctx.dispatch_ptr = jit.dispatch.as_ptr();
                    jit.ctx.code_pages_ptr = jit.smc.code_pages.as_ptr();
                    jit.ctx.word_bitmap_ptr = jit.smc.word_bitmap.as_ptr();
                    jit.ctx.mmio_read_tramp = base.wrapping_add(mmio_read_off);
                    jit.ctx.mmio_write_tramp = base.wrapping_add(mmio_write_off);
                    jit.ctx.l2_smc_tramp = base.wrapping_add(l2_smc_off);
                    jit.ctx.l1_dma_tramp = base.wrapping_add(l1_dma_off);
                    jit.trampolines = Some(tramp);
                    jit.code = Some(parts);
                }
            }
            jit
        }

        #[cfg(not(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows))))]
        {
            let _ = (part_count, part_bytes);
            Self { stats: JitStats::default() }
        }
    }

    /// Returns whether this host target supports the native Gekko JIT.
    #[must_use]
    pub const fn is_supported() -> bool {
        cfg!(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))
    }

    /// Returns whether executable code memory is active on this instance.
    #[must_use]
    pub const fn is_active(&self) -> bool {
        #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
        {
            self.code.is_some() && self.trampolines.is_some()
        }
        #[cfg(not(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows))))]
        {
            false
        }
    }

    /// Returns the number of compiled basic blocks currently cached.
    #[must_use]
    pub fn compiled_blocks(&self) -> usize {
        #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
        {
            self.blocks.len()
        }
        #[cfg(not(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows))))]
        {
            0
        }
    }

    /// Returns runtime diagnostic statistics.
    #[must_use]
    pub const fn stats(&self) -> JitStats {
        self.stats
    }

    /// Enables or disables per-site interpreter fallback profiling (`(pc, opcode, reason)`).
    /// Zero overhead when disabled (default).
    pub fn set_fallback_profiling(&mut self, enabled: bool) {
        #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
        {
            self.fallback_counts = if enabled { Some(HashMap::new()) } else { None };
        }
        #[cfg(not(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows))))]
        {
            let _ = enabled;
        }
    }

    /// Returns the top interpreter fallback sites sorted by descending count:
    /// `(count, pc, opcode_word, reason)` where reason is:
    /// `0` = irq/exc/limit, `1` = compile_failed, `2` = INTERP_STEP, `3` = SMC.
    #[must_use]
    pub fn top_fallbacks(&self, limit: usize) -> Vec<(u64, u32, u32, u8)> {
        #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
        {
            let Some(map) = &self.fallback_counts else {
                return Vec::new();
            };
            let mut items: Vec<(u64, u32, u32, u8)> =
                map.iter().map(|(&(pc, word, kind), &cnt)| (cnt, pc, word, kind)).collect();
            items.sort_by_key(|a| std::cmp::Reverse(a.0));
            items.truncate(limit);
            items
        }
        #[cfg(not(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows))))]
        {
            let _ = limit;
            Vec::new()
        }
    }

    #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
    #[inline]
    fn record_fallback<B: Bus>(&mut self, cpu: &mut Gekko, bus: &mut B, kind: u8) {
        if let Some(map) = &mut self.fallback_counts {
            let pc = cpu.pc;
            let word = match cpu.translate(bus, pc, AccessKind::Execute) {
                Translation::Mapped { phys, .. } => bus.read32(phys, cpu.cycles).0,
                _ => 0,
            };
            *map.entry((pc, word, kind)).or_insert(0) += 1;
        }
    }

    /// Invalidates all cached compiled blocks, dispatch entries, and SMC bitmaps.
    pub fn clear(&mut self) {
        #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
        {
            self.blocks.clear();
            self.incoming.clear();
            for bucket in self.paged_blocks_by_tlb_set.iter_mut() {
                bucket.clear();
            }
            self.smc.clear();
            self.clear_dtlb();
            for part in &mut self.fastmem_faults {
                part.clear();
            }
            for p in 0..self.fastmem_faults.len().min(MAX_FASTMEM_PARTS) {
                self.fault_ctx.parts[p].len = 0;
            }
            self.pending_unprotect.clear();
            self.need_unprotect_all = true;
            self.fastmem_l1_prot_rw = None;
            self.last_mmu_mode = u32::MAX;
            self.tb_anchor_valid = false;
            self.tb_anchor_cycle = u64::MAX;
            if let Some(tramp) = self.trampolines {
                self.dispatch.fill(DispatchEntry::empty(tramp.uncompiled));
            }
            if let Some(code) = &mut self.code {
                code.clear_blocks();
            }
        }
    }

    /// Invalidates any compiled blocks overlapping physical MEM1 range `[phys, phys + len)`
    /// (called on DMA writes, Apploader/DOL loads, `icbi`, or SMC hits).
    pub fn invalidate_range(&mut self, phys: u32, len: u32) {
        #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
        {
            if !self.smc.range_has_code(phys, len) {
                return;
            }
            self.stats.range_invalidations += 1;
            let start = (phys as usize).min(MEM1_SIZE);
            let end = start.saturating_add(len as usize).min(MEM1_SIZE);
            if start < end {
                let pages_per_host = (self.active_fastmem_page_size >> 12).max(1);
                let mask = !(pages_per_host - 1);
                let first_base = (start >> 12) & mask;
                let last_base = ((end - 1) >> 12) & mask;
                let mut base = first_base;
                while base <= last_base {
                    if self.protected_pages[base] {
                        self.pending_unprotect.push(base);
                    }
                    base += pages_per_host;
                }
            }
            self.scratch_keys.clear();
            let mut keys = core::mem::take(&mut self.scratch_keys);
            self.smc.invalidate_range(phys, len, &mut keys);
            for key in keys.drain(..) {
                self.evict_block_key(key, None);
            }
            self.scratch_keys = keys;
        }
        #[cfg(not(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows))))]
        {
            let _ = (phys, len);
        }
    }

    /// Executes guest code until `cpu.cycles >= deadline`.
    pub fn run_until<B: Bus>(&mut self, cpu: &mut Gekko, bus: &mut B, deadline: Cycle) {
        let _ = self.run_slice(cpu, bus, deadline);
    }

    /// Executes guest code until `cpu.cycles >= deadline`, returning elapsed Gekko cycles.
    pub fn run_slice<B: Bus>(&mut self, cpu: &mut Gekko, bus: &mut B, deadline: Cycle) -> Cycle {
        #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
        {
            if self.code.is_none() || self.trampolines.is_none() {
                return cpu.run_slice(bus, deadline);
            }
            self.run_slice_native(cpu, bus, deadline)
        }
        #[cfg(not(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows))))]
        {
            cpu.run_slice(bus, deadline)
        }
    }

    /// Differential equivalence checker: runs `cpu` under the native JIT alongside a
    /// cloned `gc-cpu` interpreter on a cloned `bus`, verifying bit-exact equivalence
    /// of GPRs, FPRs, CR, XER, FPSCR, LR, CTR, PC, cycles, and MEM1.
    ///
    /// # Errors
    /// Returns [`JitDiff`] describing the first detected architectural divergence.
    pub fn run_checked<B: Bus + Clone>(
        &mut self,
        cpu: &mut Gekko,
        bus: &mut B,
        deadline: Cycle,
    ) -> Result<Cycle, JitDiff> {
        let mut ref_cpu = cpu.clone();
        let mut ref_bus = bus.clone();

        let jit_cycles = self.run_slice(cpu, bus, deadline);
        let target = ref_cpu.cycles + jit_cycles;
        ref_cpu.run_slice(&mut ref_bus, target);

        compare_cpu_state(cpu, &ref_cpu, bus, &ref_bus)?;
        Ok(jit_cycles)
    }
}

/// Compares architectural CPU state and MEM1 between JIT and reference interpreter.
pub fn compare_cpu_state<B: Bus>(
    jit_cpu: &Gekko,
    ref_cpu: &Gekko,
    jit_bus: &B,
    ref_bus: &B,
) -> Result<(), JitDiff> {
    if jit_cpu.pc != ref_cpu.pc {
        return Err(JitDiff {
            pc: jit_cpu.pc,
            detail: format!("PC jit={:#010x} ref={:#010x}", jit_cpu.pc, ref_cpu.pc),
        });
    }
    if jit_cpu.cycles != ref_cpu.cycles {
        return Err(JitDiff {
            pc: jit_cpu.pc,
            detail: format!("cycles jit={} ref={}", jit_cpu.cycles, ref_cpu.cycles),
        });
    }
    for i in 0..32 {
        if jit_cpu.gpr[i] != ref_cpu.gpr[i] {
            return Err(JitDiff {
                pc: jit_cpu.pc,
                detail: format!("r{i} jit={:#010x} ref={:#010x}", jit_cpu.gpr[i], ref_cpu.gpr[i]),
            });
        }
    }
    for i in 0..32 {
        let jf: Fpr = jit_cpu.fpr[i];
        let rf: Fpr = ref_cpu.fpr[i];
        if jf != rf {
            return Err(JitDiff {
                pc: jit_cpu.pc,
                detail: format!(
                    "f{i} jit=({:#018x},{:#018x}) ref=({:#018x},{:#018x})",
                    jf.ps0, jf.ps1, rf.ps0, rf.ps1
                ),
            });
        }
    }
    if jit_cpu.cr != ref_cpu.cr {
        return Err(JitDiff {
            pc: jit_cpu.pc,
            detail: format!("CR jit={:#010x} ref={:#010x}", jit_cpu.cr, ref_cpu.cr),
        });
    }
    if jit_cpu.xer != ref_cpu.xer {
        return Err(JitDiff {
            pc: jit_cpu.pc,
            detail: format!("XER jit={:#010x} ref={:#010x}", jit_cpu.xer, ref_cpu.xer),
        });
    }
    if jit_cpu.fpscr != ref_cpu.fpscr {
        return Err(JitDiff {
            pc: jit_cpu.pc,
            detail: format!("FPSCR jit={:#010x} ref={:#010x}", jit_cpu.fpscr, ref_cpu.fpscr),
        });
    }
    if jit_cpu.spr[spr::LR] != ref_cpu.spr[spr::LR] {
        return Err(JitDiff {
            pc: jit_cpu.pc,
            detail: format!(
                "LR jit={:#010x} ref={:#010x}",
                jit_cpu.spr[spr::LR],
                ref_cpu.spr[spr::LR]
            ),
        });
    }
    if jit_cpu.spr[spr::CTR] != ref_cpu.spr[spr::CTR] {
        return Err(JitDiff {
            pc: jit_cpu.pc,
            detail: format!(
                "CTR jit={:#010x} ref={:#010x}",
                jit_cpu.spr[spr::CTR],
                ref_cpu.spr[spr::CTR]
            ),
        });
    }
    if jit_bus.mem1() != ref_bus.mem1() {
        let first_diff =
            jit_bus.mem1().iter().zip(ref_bus.mem1().iter()).position(|(a, b)| a != b).unwrap_or(0);
        return Err(JitDiff {
            pc: jit_cpu.pc,
            detail: format!(
                "MEM1 differs at {first_diff:#010x} (jit={:#04x} ref={:#04x})",
                jit_bus.mem1()[first_diff],
                ref_bus.mem1()[first_diff]
            ),
        });
    }
    Ok(())
}

#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
impl GekkoJit {
    #[inline]
    fn block_key(mode: u32, pc: u32) -> u64 {
        (u64::from(mode) << 32) | u64::from(pc)
    }

    /// Checks whether active Data BATs (`DBAT0..3`, plus `DBAT4..7` when `HID4.SBE == 1`)
    /// map the full physical MEM1 range `[0, mem1_len)` read/write at both
    /// `0x8000_0000` (cached) and `0xC000_0000` (uncached).
    ///
    /// Supports arbitrary multi-BAT splits such as retail GameCube OS's 16 MiB + 8 MiB
    /// mapping (`DBAT0` + `DBAT2` and `DBAT1` + `DBAT3`).
    fn dbat_maps_standard_mem1(&mut self, spr_regs: &[u32; 1024], mem1_len: u32) -> bool {
        let sbe = spr_regs[spr::HID4] & hid4_bits::SBE;
        let bat0 = &spr_regs[spr::DBAT0U..spr::DBAT0U + 8];
        if self.dbat_cache_key.1 == mem1_len
            && self.dbat_cache_key.0[16] == sbe
            && self.dbat_cache_key.0[0..8] == *bat0
            && (sbe == 0 || self.dbat_cache_key.0[8..16] == spr_regs[spr::DBAT4U..spr::DBAT4U + 8])
        {
            return self.dbat_cache_ok;
        }
        let mut key = [0u32; 17];
        key[0..8].copy_from_slice(bat0);
        if sbe != 0 {
            key[8..16].copy_from_slice(&spr_regs[spr::DBAT4U..spr::DBAT4U + 8]);
        }
        key[16] = sbe;

        let chunks = ((mem1_len as usize) + 0x1_FFFF) >> 17;
        let mut wgp_ok = false;
        let mut l1_ok = false;
        let ok = if chunks == 0 || chunks > 192 {
            false
        } else {
            let mut cached = [0u8; 192];
            let mut uncached = [0u8; 192];
            let count = if sbe != 0 { 8 } else { 4 };
            for i in 0..count {
                let batu = key[i * 2];
                let batl = key[i * 2 + 1];
                let vp = (batu & 1) != 0;
                let vs = ((batu >> 1) & 1) != 0;
                if !vp && !vs {
                    continue;
                }
                let bl = (batu >> 2) & 0x7FF;
                let bepi = (batu >> 17) & 0x7FFF;
                let brpn = (batl >> 17) & 0x7FFF;
                let pp = batl & 3;
                let rw_sup = vs && pp == 2;
                // Check whether 0xCC00_0000 (slot 0x6600) maps R/W to physical 0x0C00_0000 (0x0600).
                if (0x6600u32 & !bl) == bepi {
                    let phys = brpn | (0x6600u32 & bl);
                    wgp_ok = rw_sup && phys == 0x0600;
                }
                // Check whether 0xE000_0000 (slot 0x7000) maps R/W 1:1 to physical 0xE000_0000.
                if (0x7000u32 & !bl) == bepi {
                    let phys = brpn | (0x7000u32 & bl);
                    l1_ok = rw_sup && phys == 0x7000;
                }
                for slot in 0..chunks {
                    let s = slot as u32;
                    let vc = 0x4000 + s;
                    if (vc & !bl) == bepi {
                        let phys = brpn | (vc & bl);
                        cached[slot] = u8::from(rw_sup && phys == s);
                    }
                    let vu = 0x6000 + s;
                    if (vu & !bl) == bepi {
                        let phys = brpn | (vu & bl);
                        uncached[slot] = u8::from(rw_sup && phys == s);
                    }
                }
            }
            cached[..chunks].iter().all(|&v| v == 1) && uncached[..chunks].iter().all(|&v| v == 1)
        };

        self.dbat_cache_key = (key, mem1_len);
        self.dbat_cache_ok = ok;
        self.dbat_wgp_ok = wgp_ok;
        self.dbat_l1_ok = l1_ok;
        ok
    }

    fn compute_mode<B: Bus>(
        &mut self,
        cpu: &Gekko,
        bus: &B,
        fastmem_available: bool,
    ) -> (u32, ModeFlags) {
        let mem1_len = bus.mem1().len().min(MEM1_SIZE) as u32;
        let supervisor = (cpu.msr & msr_bits::PR) == 0;
        let big_endian = (cpu.msr & msr_bits::LE) == 0;
        let fast_mem1_mode = if mem1_len < 4096 {
            0
        } else if (cpu.msr & msr_bits::DR) == 0 {
            1
        } else if supervisor && self.dbat_maps_standard_mem1(&cpu.spr, mem1_len) {
            2
        } else {
            0
        };
        let use_fastmem = fastmem_available && fast_mem1_mode == 2;
        let fp_enabled = (cpu.msr & msr_bits::FP) != 0;
        let fp_exc_active = (cpu.msr & (msr_bits::FE0 | msr_bits::FE1)) != 0
            && (cpu.fpscr & fpscr_bits::ANY_E) != 0;
        let fp_arith_fast = fp_enabled && !fp_exc_active && (cpu.fpscr & fpscr_bits::RN_MASK) == 0;
        let fp_ni = (cpu.fpscr & fpscr_bits::NI) != 0;
        let hid2 = cpu.spr[spr::HID2];
        let ps_enabled = fp_enabled && (hid2 & hid2_bits::PSE) != 0;
        let psq_enabled = ps_enabled && (hid2 & hid2_bits::LSQE) != 0;
        let gqr0_is_zero = cpu.spr[spr::GQR0] == 0;
        let xer_so_zero = (cpu.xer & gc_cpu::regs::xer_bits::SO) == 0;
        let ir_enabled = (cpu.msr & msr_bits::IR) != 0;
        let mode = fast_mem1_mode
            | (u32::from(supervisor) << 2)
            | (u32::from(big_endian) << 3)
            | (u32::from(fp_enabled) << 4)
            | (u32::from(fp_arith_fast) << 5)
            | (u32::from(ps_enabled) << 6)
            | (u32::from(psq_enabled) << 7)
            | (u32::from(use_fastmem) << 8)
            | (u32::from(fp_ni) << 9)
            | (u32::from(gqr0_is_zero) << 10)
            | (u32::from(xer_so_zero) << 11)
            | (u32::from(ir_enabled) << 12);
        (
            mode,
            ModeFlags {
                fast_mem1_mode,
                mem1_len,
                use_fastmem,
                supervisor,
                big_endian,
                fp_enabled,
                fp_arith_fast,
                fp_ni,
                ps_enabled,
                psq_enabled,
                gqr0_is_zero,
                xer_so_zero,
            },
        )
    }

    fn compile_native(
        &self,
        start_pc: u32,
        insts: &[u32],
        mode: u32,
        flags: ModeFlags,
    ) -> Option<NativeBlock> {
        #[cfg(target_arch = "x86_64")]
        {
            let cfg = CompileConfig {
                mode,
                fast_mem1_mode: flags.fast_mem1_mode,
                mem1_len: flags.mem1_len,
                use_fastmem: flags.use_fastmem,
                supervisor: flags.supervisor,
                big_endian: flags.big_endian,
                fp_enabled: flags.fp_enabled,
                fp_arith_fast: flags.fp_arith_fast,
                fp_ni: flags.fp_ni,
                ps_enabled: flags.ps_enabled,
                psq_enabled: flags.psq_enabled,
                gqr0_is_zero: flags.gqr0_is_zero,
                xer_so_zero: flags.xer_so_zero,
                has_fma: self.has_fma,
                has_movbe: self.has_movbe,
                has_sse41: self.has_sse41,
            };
            let c = compile_block_x64(start_pc, insts, cfg)?;
            let mut patches = Vec::with_capacity(c.branch_patches.len());
            for p in &c.branch_patches {
                let rel_bytes = &c.code[p.offset + 1..p.offset + 5];
                let rel =
                    i32::from_le_bytes([rel_bytes[0], rel_bytes[1], rel_bytes[2], rel_bytes[3]]);
                let fallback_off = ((p.offset + 5) as isize + rel as isize) as usize;
                patches.push((p.offset, fallback_off, p.target_pc, p.is_call));
            }
            Some(NativeBlock {
                code: c.code,
                insn_count: c.insn_count,
                cycles: c.cycles,
                patches,
                fastmem_sites: c
                    .fastmem_sites
                    .into_iter()
                    .map(|s| (s.fault_offset, s.stub_offset, s.is_store))
                    .collect(),
                is_self_spin: c.is_self_spin,
            })
        }

        #[cfg(target_arch = "aarch64")]
        {
            let cfg = A64Config {
                mode,
                fast_mem1_mode: flags.fast_mem1_mode,
                mem1_len: flags.mem1_len,
                use_fastmem: flags.use_fastmem,
                supervisor: flags.supervisor,
                big_endian: flags.big_endian,
                fp_enabled: flags.fp_enabled,
                fp_arith_fast: flags.fp_arith_fast,
                fp_ni: flags.fp_ni,
                ps_enabled: flags.ps_enabled,
                psq_enabled: flags.psq_enabled,
                gqr0_is_zero: flags.gqr0_is_zero,
                xer_so_zero: flags.xer_so_zero,
            };
            let c = compile_block_a64(start_pc, insts, cfg)?;
            Some(NativeBlock {
                code: c.code,
                insn_count: c.insn_count,
                cycles: c.cycles,
                patches: c.branch_patches,
                fastmem_sites: c
                    .fastmem_sites
                    .into_iter()
                    .map(|s| (s.fault_offset, s.stub_offset, s.is_store))
                    .collect(),
                is_self_spin: c.is_self_spin,
            })
        }
    }

    fn sync_fault_part(&mut self, part_idx: usize) {
        if let Some(code) = &self.code
            && part_idx < MAX_FASTMEM_PARTS
            && let Some(v) = self.fastmem_faults.get(part_idx)
        {
            let r = code.part_range(part_idx);
            self.fault_ctx.part_count = self.fastmem_faults.len().min(MAX_FASTMEM_PARTS);
            self.fault_ctx.parts[part_idx] = FaultPartSlice {
                range_start: r.start,
                range_end: r.end,
                ptr: v.as_ptr(),
                len: v.len(),
            };
        }
    }

    fn sync_fastmem_unprotects<B: Bus>(&mut self, bus: &B) {
        let pages_per_host = (self.active_fastmem_page_size >> 12).max(1);
        if self.need_unprotect_all {
            let mut base = 0usize;
            while base < MEM1_PAGES {
                if self.protected_pages[base] {
                    bus.fastmem_protect_mem1_page(base, false);
                    self.protected_pages[base] = false;
                }
                base += pages_per_host;
            }
            self.pending_unprotect.clear();
            self.need_unprotect_all = false;
            return;
        }
        if !self.pending_unprotect.is_empty() {
            let mask = !(pages_per_host - 1);
            for p in self.pending_unprotect.drain(..) {
                let base = p & mask;
                let end = (base + pages_per_host).min(MEM1_PAGES);
                if self.protected_pages[base]
                    && self.smc.code_pages[base..end].iter().all(|&c| c == 0)
                {
                    bus.fastmem_protect_mem1_page(base, false);
                    self.protected_pages[base] = false;
                }
            }
        }
    }

    fn handle_post_exit_fastmem_backpatch(&mut self) {
        let count = self.fault_ctx.pending_len;
        if count == 0 {
            return;
        }
        self.fault_ctx.pending_len = 0;

        for i in 0..count {
            let pf = self.fault_ctx.pending[i];
            let Some(entry) = self.fastmem_faults.iter_mut().find_map(|part| {
                part.binary_search_by_key(&pf.fault_pc, |e| e.fault_pc)
                    .ok()
                    .map(|idx| &mut part[idx])
            }) else {
                continue;
            };
            if entry.patched != 0 {
                continue;
            }

            // Non-MEM1 faults (MMIO, WGP `0xCC00_8000`, EFB, Locked L1) are backpatched
            // immediately on first fault; mixed-page ReadOnly MEM1 store faults are
            // backpatched after 4 hits so hot globals on code pages never trap repeatedly.
            let bat_phys = (pf.guest_addr & 0xBFFF_FFFF).wrapping_add(0x8000_0000);
            let is_mem1_alias =
                (pf.guest_addr & 0x8000_0000) != 0 && (bat_phys as usize) < MEM1_SIZE;
            let should_patch = if !is_mem1_alias {
                true
            } else if pf.is_store != 0 {
                entry.mem1_faults = entry.mem1_faults.saturating_add(1);
                entry.mem1_faults >= 4
            } else {
                false
            };

            #[cfg(target_arch = "x86_64")]
            if should_patch
                && let Some(bytes) = Asm::encode_jmp_rel32(pf.fault_pc, pf.stub_pc)
                && let Some(code) = &mut self.code
            {
                // SAFETY: No compiled code runs here, and `pf.fault_pc` was padded to >= 5 bytes
                // at compile time so a 5-byte `jmp rel32` to `pf.stub_pc` overwrites it cleanly.
                if unsafe { code.patch(pf.fault_pc as *const u8, &bytes) } {
                    entry.patched = 1;
                }
            }

            #[cfg(target_arch = "aarch64")]
            if should_patch
                && let Some(word) = Asm64::encode_b_rel26(pf.fault_pc, pf.stub_pc)
                && let Some(code) = &mut self.code
            {
                let bytes = word.to_le_bytes();
                // SAFETY: No compiled code runs here, and `pf.fault_pc` is a single 4-byte
                // AArch64 load/store instruction overwritten by a 4-byte `b rel26` to `pf.stub_pc`.
                if unsafe { code.patch(pf.fault_pc as *const u8, &bytes) } {
                    entry.patched = 1;
                }
            }
        }
    }

    fn sync_tb_anchor(&mut self, cpu: &mut Gekko) {
        let saved = cpu.cycles;
        let tb0 = cpu.timebase();
        if self.tb_anchor_valid && saved >= self.tb_anchor_cycle {
            let diff = saved - self.tb_anchor_cycle;
            if self.tb_anchor_val.wrapping_add(diff / 12) == tb0 {
                let to_next = 12 - (diff % 12);
                cpu.cycles = saved.saturating_add(to_next);
                let tb_next = cpu.timebase();
                cpu.cycles = saved.saturating_add(to_next - 1);
                let tb_prev = cpu.timebase();
                cpu.cycles = saved;
                if tb_prev == tb0 && tb_next == tb0.wrapping_add(1) {
                    return;
                }
            }
        }
        // Cold path (boot, savestate load, or `mtspr TL_W/TU_W`): find exact phase `r` in 0..12
        // via 4-step binary search on pure `const fn Gekko::timebase()`.
        cpu.cycles = saved.saturating_add(12);
        let tb12 = cpu.timebase();
        cpu.cycles = saved;
        if tb12 != tb0.wrapping_add(1) {
            self.tb_anchor_valid = false;
            self.tb_anchor_cycle = u64::MAX;
            self.tb_anchor_val = 0;
            return;
        }
        let mut lo = 1u64;
        let mut hi = 12u64;
        while lo < hi {
            let mid = (lo + hi) >> 1;
            cpu.cycles = saved.saturating_add(mid);
            if cpu.timebase() != tb0 {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        cpu.cycles = saved;
        let r = 12 - lo;
        if saved >= r {
            self.tb_anchor_cycle = saved - r;
            self.tb_anchor_val = tb0;
            self.tb_anchor_valid = true;
        } else {
            self.tb_anchor_valid = false;
            self.tb_anchor_cycle = u64::MAX;
            self.tb_anchor_val = 0;
        }
    }

    fn run_slice_native<B: Bus>(&mut self, cpu: &mut Gekko, bus: &mut B, deadline: Cycle) -> Cycle {
        let start_cycles = cpu.cycles;
        let tramp = self.trampolines.expect("checked active");

        // Probe hardware 4 GiB fastmem arena (supports both 4 KiB Linux/Android
        // and 16 KiB Apple Silicon / 64 KiB ARM64 Linux host pages).
        let host_page_size = bus.fastmem_page_size();
        let arena_base: Option<*mut u8> = {
            let mem1_len_check = bus.mem1().len();
            if mem1_len_check == MEM1_SIZE
                && (4096..=65536).contains(&host_page_size)
                && host_page_size.is_power_of_two()
                && MEM1_SIZE.is_multiple_of(host_page_size)
            {
                bus.fastmem_arena_base()
            } else {
                None
            }
        };

        {
            let base_usize = arena_base.map_or(0, |p| p as usize);
            let page_sz = if base_usize != 0 { host_page_size } else { 4096 };
            if base_usize != self.active_fastmem_base || page_sz != self.active_fastmem_page_size {
                self.active_fastmem_base = base_usize;
                self.active_fastmem_page_size = page_sz;
                self.fastmem_l1_prot_rw = None;
                self.protected_pages.fill(false);
                self.pending_unprotect.clear();
                self.need_unprotect_all = false;
                if base_usize != 0 {
                    let pages_per_host = (page_sz >> 12).max(1);
                    let mut base = 0usize;
                    while base < MEM1_PAGES {
                        let end = (base + pages_per_host).min(MEM1_PAGES);
                        if self.smc.code_pages[base..end].iter().any(|&c| c != 0) {
                            bus.fastmem_protect_mem1_page(base, true);
                            self.protected_pages[base] = true;
                        }
                        base += pages_per_host;
                    }
                }
            }
            if base_usize != 0 {
                if self.fastmem_l1_seeded_base != base_usize {
                    if let Some(l1) = bus.fastmem_locked_l1_mut() {
                        l1.copy_from_slice(&*cpu.locked_l1);
                    }
                    self.fastmem_l1_seeded_base = base_usize;
                }
                self.sync_fastmem_unprotects(bus);
            }
        }

        // Install the thread-local hardware fastmem SIGSEGV/SIGBUS handler ONCE per `run_slice`.
        let _fastmem_guard = if let Some(base) = arena_base {
            let ctx_ptr = (&raw mut *self.fault_ctx).cast::<()>();
            // SAFETY: `self.fault_ctx` lives for the entire duration of `_fastmem_guard`
            // (dropped before returning from `run_slice_native`), and `fastmem_fault_callback`
            // is strictly async-signal-safe.
            unsafe { FastmemGuard::enter(base, fastmem_fault_callback, ctx_ptr).ok() }
        } else {
            None
        };
        let fastmem_available = _fastmem_guard.is_some();

        // Hoist invariant host buffer pointers out of the hot execution loop.
        self.ctx.gpr_ptr = cpu.gpr.as_mut_ptr();
        self.ctx.fpr_ptr = cpu.fpr.as_mut_ptr();
        self.ctx.spr_ptr = cpu.spr.as_mut_ptr();
        self.ctx.mmio_read_fn = jit_mmio_read::<B> as *const ();
        self.ctx.mmio_write_fn = jit_mmio_write::<B> as *const ();
        self.ctx.mmu_read_fn = jit_mmu_read::<B> as *const ();
        self.ctx.mmu_write_fn = jit_mmu_write::<B> as *const ();
        self.ctx.l1_dma_fn = jit_l1_dma::<B> as *const ();
        self.sync_tb_anchor(cpu);
        let mem1 = bus.mem1_mut();
        let mem1_ptr = mem1.as_mut_ptr();
        if mem1_ptr != self.last_mem1_ptr {
            self.last_mem1_ptr = mem1_ptr;
            self.clear_dtlb();
        }
        self.ctx.mem1_ptr = mem1_ptr;
        let mem1_len_clamped = mem1.len().min(MEM1_SIZE) as u32;
        self.ctx.mem1_len = mem1_len_clamped;
        let locked_l1_base_ptr = bus
            .fastmem_locked_l1_mut()
            .map_or_else(|| cpu.locked_l1.as_mut_ptr(), |l| l.as_mut_ptr());
        let fastmem_active_base = arena_base.map_or(0, |p| p as usize);

        // Asynchronous PowerPC exceptions are masked when `MSR.EE == 0`: only
        // synchronous exceptions (or async exceptions while `EE == 1`) require stepping
        // via the interpreter, avoiding falling back to interp for entire critical sections!
        const ASYNC_EXCS: u32 = exc_bits::EXTERNAL_INT | exc_bits::DECREMENTER | exc_bits::PERF_MON;
        const MODE_MSR_MASK: u32 = msr_bits::PR
            | msr_bits::LE
            | msr_bits::DR
            | msr_bits::IR
            | msr_bits::FP
            | msr_bits::FE0
            | msr_bits::FE1;
        const MODE_FPSCR_MASK: u32 = fpscr_bits::RN_MASK | fpscr_bits::NI | fpscr_bits::ANY_E;

        // Keep unpacked `cr_fields`, `xer`, `lr`, `ctr`, `fpscr`, and mode cache live
        // in `self.ctx` across consecutive native exits (`UNCOMPILED`, `WGP_FLUSH`, `LIMIT`),
        // syncing back to `cpu` only when `cpu.step(bus)` runs or when the slice ends.
        let mut ctx_live = false;
        let mut cached_mode: Option<(u32, ModeFlags, u32, u32)> = None;
        let mut inval_buf: Vec<(u32, u32)> = Vec::new();
        self.apply_cpu_invalidations(cpu, bus, fastmem_available, &mut inval_buf);

        let min_end = start_cycles.saturating_add(1);
        while cpu.cycles < deadline.min(bus.next_event_cycle().max(min_end)) {
            let eff_deadline = deadline.min(bus.next_event_cycle().max(min_end));
            let limit = eff_deadline.min(cpu.next_event());
            let ext_irq = bus.external_irq_pending();
            let sync_exc = (cpu.exceptions & !ASYNC_EXCS) != 0;
            let async_exc = (cpu.exceptions & ASYNC_EXCS) != 0 || ext_irq;
            let irq_ready = (cpu.msr & msr_bits::EE) != 0 && async_exc;

            if sync_exc || irq_ready || cpu.cycles >= limit {
                if ctx_live {
                    Self::sync_ctx_to_cpu(&self.ctx, cpu);
                    ctx_live = false;
                }
                self.record_fallback(cpu, bus, 0);
                let _ = cpu.step(bus);
                self.stats.interp_steps += 1;
                self.apply_cpu_invalidations(cpu, bus, fastmem_available, &mut inval_buf);
                cached_mode = None;
                self.sync_tb_anchor(cpu);
                continue;
            }

            let cur_msr_mode = cpu.msr & MODE_MSR_MASK;
            let cur_fpscr_mode =
                if ctx_live { self.ctx.fpscr } else { cpu.fpscr } & MODE_FPSCR_MASK;
            let (mode, flags) = if let Some((m, f, c_msr, c_fpscr)) = cached_mode
                && cur_msr_mode == c_msr
                && cur_fpscr_mode == c_fpscr
            {
                (m, f)
            } else {
                if ctx_live {
                    cpu.fpscr = self.ctx.fpscr;
                }
                let (m, f) = self.compute_mode(cpu, bus, fastmem_available);
                cached_mode = Some((m, f, cur_msr_mode, cur_fpscr_mode));

                // Configure mode-invariant `self.ctx` fields once per mode change!
                let wpe = (cpu.spr[spr::HID2] & hid2_bits::WPE) != 0;
                let wpar_std = (cpu.spr[spr::WPAR] & 0xFFFF_F000) == 0x0C00_8000;
                self.ctx.wgp_fast_ea = if wpe && wpar_std {
                    if f.fast_mem1_mode == 1 {
                        0x0C00_8000
                    } else if f.fast_mem1_mode == 2 && self.dbat_wgp_ok {
                        0xCC00_8000
                    } else {
                        1
                    }
                } else {
                    1
                };
                self.ctx.fastmem_ptr =
                    if f.use_fastmem { arena_base.unwrap_or(mem1_ptr) } else { mem1_ptr };
                self.ctx.tb_anchor_cycle = self.tb_anchor_cycle;
                self.ctx.tb_anchor_val = self.tb_anchor_val;
                self.ctx.mmio_fast_ok = if f.fast_mem1_mode == 2 && self.dbat_wgp_ok {
                    2
                } else if f.fast_mem1_mode == 1 {
                    1
                } else {
                    0
                };
                let lce = (cpu.spr[spr::HID2] & hid2_bits::LCE) != 0;
                let l1_enabled =
                    lce && (f.fast_mem1_mode == 1 || (f.fast_mem1_mode == 2 && self.dbat_l1_ok));
                let want_l1_prot = f.use_fastmem && l1_enabled;
                if fastmem_active_base != 0 && self.fastmem_l1_prot_rw != Some(want_l1_prot) {
                    bus.fastmem_protect_locked_l1(want_l1_prot);
                    self.fastmem_l1_prot_rw = Some(want_l1_prot);
                }
                self.ctx.locked_l1_ptr =
                    if l1_enabled { locked_l1_base_ptr } else { core::ptr::null_mut() };
                self.ctx.fast_mem1_mode = f.fast_mem1_mode;
                self.ctx.mode = m;
                let mmu_mode = (cpu.msr & (msr_bits::DR | msr_bits::PR)) | (f.fast_mem1_mode << 16);
                if mmu_mode != self.last_mmu_mode {
                    self.last_mmu_mode = mmu_mode;
                    self.clear_dtlb();
                }
                (m, f)
            };

            // O(1) direct-mapped dispatch lookup avoids SipHash HashMap::get on 99.9% of entries!
            let slot = ((cpu.pc >> 2) & DISPATCH_MASK) as usize;
            let disp_entry = self.dispatch[slot];
            let block_ptr = if disp_entry.pc == cpu.pc && disp_entry.mode == mode {
                disp_entry.code
            } else {
                let key = Self::block_key(mode, cpu.pc);
                if let Some(meta) = self.blocks.get(&key) {
                    let code = meta.code;
                    self.dispatch[slot] = DispatchEntry { pc: cpu.pc, mode, code };
                    code
                } else {
                    match self.compile_and_install(cpu, bus, mode, flags) {
                        Some((ptr, _)) => ptr,
                        None => {
                            if ctx_live {
                                Self::sync_ctx_to_cpu(&self.ctx, cpu);
                                ctx_live = false;
                            }
                            self.record_fallback(cpu, bus, 1);
                            let _ = cpu.step(bus);
                            self.stats.interp_steps += 1;
                            self.apply_cpu_invalidations(
                                cpu,
                                bus,
                                fastmem_available,
                                &mut inval_buf,
                            );
                            cached_mode = None;
                            self.sync_tb_anchor(cpu);
                            continue;
                        }
                    }
                }
            };

            if !ctx_live {
                Self::sync_cpu_to_ctx(cpu, &mut self.ctx);
                ctx_live = true;
            }

            self.fault_ctx.pending_len = 0;
            self.ctx.bus_ptr = (&raw mut *bus).cast::<()>();
            self.ctx.cpu_ptr = (&raw mut *cpu).cast::<()>();
            self.ctx.irq_pending = u32::from(async_exc || sync_exc);
            self.ctx.wait_skips = 0;
            self.ctx.pc = cpu.pc;
            self.ctx.exit_reason = exit_reason::LIMIT;
            self.ctx.smc_phys = 0;
            self.ctx.cycles = cpu.cycles;
            self.ctx.limit = limit;
            self.ctx.wgp_len = 0;
            self.ctx.wgp_limit =
                (WGP_STAGING_CAP as u32).saturating_sub(cpu.wgp_buffered_bytes() as u32).max(1);

            self.stats.entries += 1;

            // SAFETY: `tramp.enter` is our permanent native ABI prologue in `self.code`,
            // `block_ptr` is a valid compiled block inside `self.code`, and all raw pointers
            // inside `self.ctx` borrow `cpu`, `bus`, `self.dispatch`, and `self.smc` exclusively
            // for the synchronous duration of this call.
            unsafe {
                let entry: unsafe extern "C" fn(*mut JitContext, *const u8) =
                    core::mem::transmute(tramp.enter);
                entry(&raw mut *self.ctx, block_ptr);
            }

            self.ctx.bus_ptr = core::ptr::null_mut();
            self.ctx.cpu_ptr = core::ptr::null_mut();
            self.handle_post_exit_fastmem_backpatch();

            cpu.msr = self.ctx.msr;
            cpu.pc = self.ctx.pc;
            cpu.npc = self.ctx.pc;
            cpu.cycles = self.ctx.cycles;
            self.stats.wait_skips += u64::from(self.ctx.wait_skips);

            // Drain any inline Write Gather Pipe bytes staged in `self.ctx.wgp_buf`
            // (up to 4 KiB / 128 bursts per native slice) using `Bus::write_gather_pipe_bulk`
            // so vertex submission loops drain GP FIFO once instead of 128 times.
            if self.ctx.wgp_len > 0 {
                let len = (self.ctx.wgp_len as usize).min(self.ctx.wgp_buf.len());
                self.ctx.wgp_len = 0;
                let mut offset = 0usize;
                let existing = cpu.wgp_buffered_bytes();
                if existing > 0 {
                    let fill = (32 - existing).min(len);
                    let mut head = [0u8; 32];
                    head[..fill].copy_from_slice(&self.ctx.wgp_buf[..fill]);
                    cpu.wgp_write(bus, &head[..fill]);
                    offset = fill;
                }
                let rem = len - offset;
                let bulk_len = rem & !31;
                if bulk_len > 0 {
                    bus.write_gather_pipe_bulk(
                        &self.ctx.wgp_buf[offset..offset + bulk_len],
                        cpu.cycles,
                    );
                    offset += bulk_len;
                }
                if offset < len {
                    let tail_len = len - offset;
                    let mut tail = [0u8; 32];
                    tail[..tail_len].copy_from_slice(&self.ctx.wgp_buf[offset..len]);
                    cpu.wgp_write(bus, &tail[..tail_len]);
                }
            }

            match self.ctx.exit_reason {
                exit_reason::LIMIT | exit_reason::UNCOMPILED | exit_reason::WGP_FLUSH => {}
                exit_reason::INTERP_STEP => {
                    if cpu.cycles < deadline {
                        Self::sync_ctx_to_cpu(&self.ctx, cpu);
                        ctx_live = false;
                        self.record_fallback(cpu, bus, 2);
                        let _ = cpu.take_last_paged_dtlb();
                        let _ = cpu.step(bus);
                        self.stats.interp_steps += 1;
                        self.apply_cpu_invalidations(cpu, bus, fastmem_available, &mut inval_buf);
                        self.warm_dtlb_from_cpu(cpu, bus);
                        cached_mode = None;
                        self.sync_tb_anchor(cpu);
                    }
                }
                exit_reason::SMC => {
                    self.stats.smc_hits += 1;
                    let smc_phys = self.ctx.smc_phys;
                    self.invalidate_range(smc_phys, 8);
                    if fastmem_available {
                        self.sync_fastmem_unprotects(bus);
                    }
                    if cpu.cycles < deadline {
                        Self::sync_ctx_to_cpu(&self.ctx, cpu);
                        ctx_live = false;
                        self.record_fallback(cpu, bus, 3);
                        let _ = cpu.step(bus);
                        self.stats.interp_steps += 1;
                        self.apply_cpu_invalidations(cpu, bus, fastmem_available, &mut inval_buf);
                        cached_mode = None;
                        self.sync_tb_anchor(cpu);
                    }
                }
                _ => {}
            }
        }

        if ctx_live {
            Self::sync_ctx_to_cpu(&self.ctx, cpu);
        }

        cpu.cycles.saturating_sub(start_cycles)
    }

    #[inline]
    fn clear_dtlb(&mut self) {
        self.ctx.dtlb_r_tag.fill(context::DTLB_INVALID);
        self.ctx.dtlb_w_tag.fill(context::DTLB_INVALID);
    }

    #[inline]
    fn invalidate_dtlb_tlb_set(&mut self, set: usize) {
        let mut idx = set & 0x3F;
        while idx < context::DTLB_LEN {
            self.ctx.dtlb_r_tag[idx] = context::DTLB_INVALID;
            self.ctx.dtlb_w_tag[idx] = context::DTLB_INVALID;
            idx += 64;
        }
    }

    #[inline]
    fn warm_dtlb_from_cpu<B: Bus>(&mut self, cpu: &mut Gekko, bus: &mut B) {
        if let Some((va_page, phys_page, is_write)) = cpu.take_last_paged_dtlb()
            && (cpu.msr & (msr_bits::DR | msr_bits::PR)) == msr_bits::DR
            && !self.ctx.mem1_ptr.is_null()
            && ((phys_page as usize) + 4096) <= self.ctx.mem1_len as usize
        {
            let idx = ((va_page >> 12) & context::DTLB_MASK) as usize;
            let page = (phys_page >> 12) as usize;
            let has_code = page >= MEM1_PAGES || self.smc.code_pages[page] != 0;
            let host_page = self.ctx.mem1_ptr.wrapping_add(phys_page as usize);
            if is_write {
                if !has_code {
                    self.ctx.dtlb_r_tag[idx] = va_page;
                    self.ctx.dtlb_r_host[idx] = host_page;
                    self.ctx.dtlb_w_tag[idx] = va_page;
                    self.ctx.dtlb_w_host[idx] = host_page;
                }
            } else {
                self.ctx.dtlb_r_tag[idx] = va_page;
                self.ctx.dtlb_r_host[idx] = host_page;
                if !has_code
                    && matches!(
                        cpu.translate(bus, va_page, AccessKind::Write),
                        Translation::Mapped { phys: wp, .. } if (wp & 0xFFFF_F000) == phys_page
                    )
                {
                    self.ctx.dtlb_w_tag[idx] = va_page;
                    self.ctx.dtlb_w_host[idx] = host_page;
                }
            }
        }
    }

    fn evict_stale_paged_tlb_set(&mut self, cpu: &Gekko, mem1: &[u8], set: usize) {
        if self.paged_blocks_by_tlb_set[set].is_empty() {
            return;
        }
        let mut entries = core::mem::take(&mut self.paged_blocks_by_tlb_set[set]);
        let mut kept = Vec::with_capacity(entries.len());
        let mut last_va = u32::MAX;
        let mut last_phys: Option<u32> = None;
        for (key, page_va, page_phys) in entries.drain(..) {
            if !self.blocks.contains_key(&key) {
                continue;
            }
            let cur_phys = if page_va == last_va {
                last_phys
            } else {
                last_va = page_va;
                last_phys = cpu.peek_exec_page_phys(mem1, page_va);
                last_phys
            };
            if cur_phys == Some(page_phys) {
                kept.push((key, page_va, page_phys));
            } else {
                self.evict_block_key(key, None);
            }
        }
        self.paged_blocks_by_tlb_set[set] = kept;
    }

    #[inline]
    fn apply_cpu_invalidations<B: Bus>(
        &mut self,
        cpu: &mut Gekko,
        bus: &mut B,
        fastmem_available: bool,
        inval_buf: &mut Vec<(u32, u32)>,
    ) {
        let inv = cpu.drain_jit_invalidations(inval_buf);
        if inv.all || inv.paged_all || inv.tlb_sets != 0 || inv.clear_dtlb {
            let _ = cpu.take_last_paged_dtlb();
        }
        if inv.all {
            self.clear();
            if fastmem_available {
                self.sync_fastmem_unprotects(bus);
            }
            inval_buf.clear();
            return;
        }
        if inv.paged_all {
            let mem1 = bus.mem1();
            for set in 0..64 {
                self.evict_stale_paged_tlb_set(cpu, mem1, set);
            }
            self.clear_dtlb();
        } else if inv.tlb_sets != 0 {
            let mem1 = bus.mem1();
            let mut mask = inv.tlb_sets;
            while mask != 0 {
                let set = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                self.invalidate_dtlb_tlb_set(set);
                self.evict_stale_paged_tlb_set(cpu, mem1, set);
            }
        }
        if inv.clear_dtlb {
            self.clear_dtlb();
        }
        if !inval_buf.is_empty() {
            for &(phys, len) in inval_buf.iter() {
                self.invalidate_range(phys, len);
            }
            if fastmem_available {
                self.sync_fastmem_unprotects(bus);
            }
            inval_buf.clear();
        }
    }

    #[inline]
    fn sync_cpu_to_ctx(cpu: &Gekko, ctx: &mut JitContext) {
        ctx.cr = cpu.cr;
        let cr = cpu.cr;
        for (i, field) in ctx.cr_fields.iter_mut().enumerate() {
            *field = ((cr >> (28 - i * 4)) & 0xF) as u8;
        }
        ctx.xer_so = (cpu.xer >> 31) as u8;
        ctx.lr = cpu.spr[spr::LR];
        ctx.ctr = cpu.spr[spr::CTR];
        ctx.xer = cpu.xer;
        ctx.fpscr = cpu.fpscr;
        ctx.msr = cpu.msr;
    }

    #[inline]
    fn sync_ctx_to_cpu(ctx: &JitContext, cpu: &mut Gekko) {
        let mut cr = 0u32;
        for (i, &field) in ctx.cr_fields.iter().enumerate() {
            cr |= u32::from(field & 0xF) << (28 - i * 4);
        }
        cpu.cr = cr;
        cpu.spr[spr::LR] = ctx.lr;
        cpu.spr[spr::CTR] = ctx.ctr;
        cpu.xer = ctx.xer;
        cpu.fpscr = ctx.fpscr;
        cpu.msr = ctx.msr;
    }

    fn compile_and_install<B: Bus>(
        &mut self,
        cpu: &mut Gekko,
        bus: &mut B,
        mode: u32,
        flags: ModeFlags,
    ) -> Option<(*const u8, bool)> {
        let start_pc = cpu.pc;
        let (start_phys, start_wi) = match cpu.translate(bus, start_pc, AccessKind::Execute) {
            Translation::Mapped { phys, wi } if (phys as usize) + 4 <= bus.mem1().len() => {
                (phys, wi)
            }
            _ => return None,
        };

        #[cfg(target_arch = "x86_64")]
        let max_insns = MAX_BLOCK_INSNS;
        #[cfg(target_arch = "aarch64")]
        let max_insns = MAX_BLOCK_INSNS_A64;

        // Fetch up to max_insns contiguous words within the same 4 KiB page, consulting
        // Gekko's L1 I-Cache first when `HID0.ICE == 1 && !wi` so self-zeroing `dcbz`
        // loops (such as `OSReboot` / `reboot.bin`) see their cached cache-line instructions.
        self.scratch_insts.clear();
        let start_page = start_pc & !0xFFF;
        for i in 0..max_insns {
            let ea = start_pc.wrapping_add((i as u32) * 4);
            if (ea & !0xFFF) != start_page {
                break;
            }
            let phys = start_phys.wrapping_add((i as u32) * 4);
            let word = if let Some(cached) = cpu.peek_icache_word(phys, start_wi) {
                cached
            } else {
                let p = phys as usize;
                let mem1 = bus.mem1();
                if p + 4 > mem1.len() {
                    break;
                }
                u32::from_be_bytes([mem1[p], mem1[p + 1], mem1[p + 2], mem1[p + 3]])
            };
            self.scratch_insts.push(word);
        }

        let compiled = self.compile_native(start_pc, &self.scratch_insts, mode, flags)?;
        cpu.fill_icache_lines(bus, start_phys, compiled.insn_count, start_wi);

        // Ensure room in the ring-partitioned code cache, evicting & unlinking oldest partition if needed.
        if let Some(dropped) = self.code.as_mut()?.make_room() {
            self.handle_dropped_partition(dropped);
        }

        let code_ptr = self.code.as_mut()?.push(&compiled.code)?;
        let key = Self::block_key(mode, start_pc);

        let mut outgoing = Vec::with_capacity(compiled.patches.len());
        let mut target_keys = Vec::with_capacity(compiled.patches.len());
        for &(patch_off, fallback_off, target_pc, is_call) in &compiled.patches {
            let patch_addr = code_ptr.wrapping_add(patch_off);
            let fallback_addr = code_ptr.wrapping_add(fallback_off);
            let target_key = Self::block_key(mode, target_pc);
            outgoing.push(OutgoingPatch { patch_addr, fallback_addr, target_key, is_call });
            target_keys.push(target_key);
        }

        self.code.as_mut()?.note(key, code_ptr, target_keys.iter().copied());
        let first_code_page = (start_phys as usize) >> 12;
        let last_code_page = ((start_phys as usize)
            .saturating_add((compiled.insn_count as usize).saturating_mul(4).saturating_sub(1)))
            >> 12;
        let mut newly_marked_code_page = false;
        for p in first_code_page..=last_code_page.min(MEM1_PAGES - 1) {
            if self.smc.code_pages[p] == 0 {
                newly_marked_code_page = true;
                break;
            }
        }
        self.smc.mark_block(start_phys, compiled.insn_count, key);
        if newly_marked_code_page {
            // Ensure no cached `dtlb_w` entry bypasses SMC checks on this newly-compiled page.
            self.ctx.dtlb_w_tag.fill(context::DTLB_INVALID);
        }
        if !cpu.is_ibat_mapped(start_pc) {
            let tlb_set = ((start_pc >> 12) & 0x3F) as usize;
            self.paged_blocks_by_tlb_set[tlb_set].push((
                key,
                start_pc & !0xFFF,
                start_phys & !0xFFF,
            ));
        }

        if self.active_fastmem_base != 0 && compiled.insn_count > 0 {
            let start = start_phys as usize;
            let end = start.saturating_add((compiled.insn_count as usize) * 4).min(MEM1_SIZE);
            if start < end {
                let pages_per_host = (self.active_fastmem_page_size >> 12).max(1);
                let mask = !(pages_per_host - 1);
                let first_base = (start >> 12) & mask;
                let last_base = ((end - 1) >> 12) & mask;
                let mut base = first_base;
                while base <= last_base {
                    if !self.protected_pages[base] {
                        bus.fastmem_protect_mem1_page(base, true);
                        self.protected_pages[base] = true;
                    }
                    base += pages_per_host;
                }
            }
        }
        if !compiled.fastmem_sites.is_empty()
            && let Some(code) = &self.code
        {
            let part_idx = code.active_part();
            if let Some(part_vec) = self.fastmem_faults.get_mut(part_idx) {
                let base_pc = code_ptr as usize;
                for &(fault_offset, stub_offset, is_store) in &compiled.fastmem_sites {
                    part_vec.push(FastmemFaultEntry {
                        fault_pc: base_pc + fault_offset,
                        stub_pc: base_pc + stub_offset,
                        is_store: u8::from(is_store),
                        patched: 0,
                        mem1_faults: 0,
                    });
                }
            }
            self.sync_fault_part(part_idx);
        }

        // Install into direct-mapped dispatch table.
        let slot = ((start_pc >> 2) & DISPATCH_MASK) as usize;
        self.dispatch[slot] = DispatchEntry { pc: start_pc, mode, code: code_ptr };

        // Link outgoing jumps to already-compiled targets.
        for out in &outgoing {
            self.incoming.entry(out.target_key).or_default().push(IncomingLink {
                src_key: key,
                patch_addr: out.patch_addr,
                fallback_addr: out.fallback_addr,
                is_call: out.is_call,
            });
            if let Some(target_meta) = self.blocks.get(&out.target_key) {
                self.patch_direct_branch(out.patch_addr, target_meta.code, out.is_call, true);
            }
        }

        // Link any existing blocks that were waiting for this target key.
        if let Some(waiters) = self.incoming.get(&key).cloned() {
            for link in waiters {
                if self.blocks.contains_key(&link.src_key) {
                    self.patch_direct_branch(link.patch_addr, code_ptr, link.is_call, true);
                }
            }
        }

        let is_spin = compiled.is_self_spin;
        self.blocks.insert(
            key,
            BlockMeta {
                pc: start_pc,
                mode,
                code: code_ptr,
                code_len: compiled.code.len(),
                insn_count: compiled.insn_count,
                cycles: compiled.cycles,
                outgoing,
            },
        );
        self.stats.blocks_compiled += 1;
        Some((code_ptr, is_spin))
    }

    fn patch_direct_branch(
        &mut self,
        at: *const u8,
        target: *const u8,
        is_call: bool,
        count_link: bool,
    ) {
        let Some(code) = &mut self.code else {
            return;
        };
        #[cfg(target_arch = "x86_64")]
        let encoded = if is_call {
            Asm::encode_call_rel32(at as usize, target as usize)
        } else {
            Asm::encode_jmp_rel32(at as usize, target as usize)
        };
        #[cfg(target_arch = "x86_64")]
        let patched = if let Some(bytes) = encoded {
            // SAFETY: No compiled code runs during compilation/linking/unlinking, and `at` is
            // a 5-byte `jmp rel32` or `call rel32` slot inside an active block in `self.code`.
            unsafe { code.patch(at, &bytes) }
        } else {
            false
        };
        #[cfg(target_arch = "aarch64")]
        let encoded = if is_call {
            Asm64::encode_bl_rel26(at as usize, target as usize)
        } else {
            Asm64::encode_b_rel26(at as usize, target as usize)
        };
        #[cfg(target_arch = "aarch64")]
        let patched = if let Some(word) = encoded {
            let bytes = word.to_le_bytes();
            // SAFETY: No compiled code runs during compilation/linking/unlinking, and `at` is
            // a 4-byte `b rel26` or `bl rel26` slot inside an active block in `self.code`.
            unsafe { code.patch(at, &bytes) }
        } else {
            false
        };
        if patched && count_link {
            self.stats.direct_links += 1;
        }
    }

    fn handle_dropped_partition(&mut self, dropped: Dropped) {
        self.stats.parts_evicted += 1;
        if let Some(part) = self.fastmem_faults.get_mut(dropped.part_index) {
            part.clear();
            self.sync_fault_part(dropped.part_index);
        }
        for &(key, code_ptr) in &dropped.blocks {
            if self.blocks.get(&key).is_some_and(|m| m.code == code_ptr) {
                self.evict_block_key(key, Some(&dropped));
                self.stats.blocks_evicted += 1;
            }
        }
        // Prune stale incoming links whose source lived in the dropped partition.
        for target_key in &dropped.targets {
            if let Some(links) = self.incoming.get_mut(target_key) {
                links.retain(|l| !dropped.contains(l.patch_addr));
            }
        }
    }

    fn evict_block_key(&mut self, key: u64, dropped: Option<&Dropped>) {
        let Some(meta) = self.blocks.remove(&key) else {
            return;
        };
        // Note: `CodeParts` is strictly bump-allocated per ring partition and never overwrites
        // an evicted block in place before `handle_dropped_partition()` / `clear()` clears the
        // entire partition's `fastmem_faults[p]` vector. Leaving unreachable entries in
        // `fastmem_faults[p]` preserves monotonic sorting and avoids an O(N) `retain()` scan on
        // every `tlbie` / `icbi` eviction (O(N^2) in paged-code titles like Rogue Squadron).
        let _ = meta.code_len;
        let slot = ((meta.pc >> 2) & DISPATCH_MASK) as usize;
        if self.dispatch[slot].pc == meta.pc
            && self.dispatch[slot].mode == meta.mode
            && self.dispatch[slot].code == meta.code
            && let Some(tramp) = self.trampolines
        {
            self.dispatch[slot] = DispatchEntry::empty(tramp.uncompiled);
        }

        // Unlink every live block that had a direct jump into this evicted block.
        if let Some(links) = self.incoming.remove(&key) {
            for link in links {
                if dropped.is_some_and(|d| d.contains(link.patch_addr)) {
                    continue;
                }
                if self.blocks.contains_key(&link.src_key) {
                    self.patch_direct_branch(
                        link.patch_addr,
                        link.fallback_addr,
                        link.is_call,
                        false,
                    );
                }
            }
        }

        // Remove our outgoing link records from target incoming lists.
        for out in meta.outgoing {
            if let Some(links) = self.incoming.get_mut(&out.target_key) {
                links.retain(|l| l.src_key != key);
            }
        }
    }
}

#[cfg(test)]
mod tests;
