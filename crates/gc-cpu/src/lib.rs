//! Nintendo GameCube IBM Gekko (PowerPC 750CXe) CPU interpreter, Paired Singles,
//! BAT/SR/Page Table MMU, 16 KiB Locked L1 Data Cache, and Write Gather Pipe.
//!
//! All execution paths are `#![forbid(unsafe_code)]`, zero-allocation in hot
//! loops, and monomorphized over [`gc_types::Bus`].
#![forbid(unsafe_code)]

pub mod alu;
pub mod branch;
pub mod decode;
pub mod fpu;
pub mod load_store;
pub mod mmu;
pub mod paired;
pub mod regs;
pub mod system;
pub mod wait;

use forge_state::{StateIo, Stateful};
use gc_types::map::{GX_FIFO_PHYSICAL_BASE, LOCKED_L1_SIZE};
use gc_types::{Bus, Cost, Cycle};

use crate::load_store::AddrMode;
use crate::mmu::{BAT_PAGE_COUNT, InstructionCache, TLB_SETS, WGP_BUFFER_SIZE};
use crate::regs::{
    Fpr, GEKKO_ECID_L, GEKKO_ECID_M, GEKKO_ECID_U, GEKKO_HID1_DEFAULT, GEKKO_PVR, TlbSet, exc_bits,
    hid2_bits, msr_bits, prog_cause, spr,
};
use crate::wait::{WaitAction, WaitStats, WaitWatch};

/// Retail Nintendo GameCube reset vector (`0xFFF0_0100`).
pub const RESET_VECTOR: u32 = 0xFFF0_0100;

/// Pending JIT code-cache and DTLB invalidations reported by [`Gekko`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct JitInvalidation {
    /// Flush the entire JIT code cache and DTLB (`HID0.ICFI`, `IBAT*`, `HID4`, reset, load).
    pub all: bool,
    /// Evict all non-IBAT (paged virtual memory) JIT blocks and flush DTLB (`mtsr`, `SDR1`).
    pub paged_all: bool,
    /// Bitmask of 64 TLB sets (`0..64`) invalidated by `tlbie` (evict matching paged blocks + DTLB sets).
    pub tlb_sets: u64,
    /// Clear the JIT's software DTLB cache (`DBAT*` updates without changing IBAT code).
    pub clear_dtlb: bool,
}

/// IBM Gekko PowerPC 750CXe processor state.
#[derive(Clone, Debug)]
pub struct Gekko {
    /// Current instruction address (`CIA` / `PC`).
    pub pc: u32,
    /// Next instruction address (`NIA` / `NPC`).
    pub npc: u32,
    /// General-purpose 32-bit integer registers (`r0`..`r31`).
    pub gpr: [u32; 32],
    /// Floating-point / Paired Single registers (`f0`..`f31`, `ps0` and `ps1`).
    pub fpr: [Fpr; 32],
    /// Condition Register (`CR`, packed 8 x 4-bit fields `CR0`..`CR7`).
    pub cr: u32,
    /// Fixed-Point Exception Register (`XER`).
    pub xer: u32,
    /// Machine State Register (`MSR`).
    pub msr: u32,
    /// Floating-Point Status and Control Register (`FPSCR`).
    pub fpscr: u32,
    /// Segment Registers (`SR0`..`SR15`).
    pub sr: [u32; 16],
    /// Special Purpose Registers (`SPR0`..`SPR1023`).
    pub spr: Box<[u32; 1024]>,
    /// Pending exception bitmask (see [`regs::exc_bits`]).
    pub exceptions: u32,
    /// Cause bits for pending Program exception (placed in `SRR1`).
    pub(crate) program_cause: u32,
    /// Cause bits for pending ISI exception (placed in `SRR1`).
    pub(crate) isi_cause: u32,
    /// Active `lwarx` reservation flag.
    pub reserve: bool,
    /// Active `lwarx` reserved effective address.
    pub reserve_address: u32,
    /// Total 486 MHz Gekko cycles executed since reset.
    pub cycles: Cycle,
    /// Anchored Timebase value (`TB` at `tb_base_cycle`).
    pub(crate) tb_base_value: u64,
    /// Cycle timestamp at which `tb_base_value` was anchored.
    pub(crate) tb_base_cycle: Cycle,
    /// Anchored Decrementer value (`DEC` at `dec_base_cycle`).
    pub(crate) dec_value: u32,
    /// Cycle timestamp at which `dec_value` was anchored.
    pub(crate) dec_base_cycle: Cycle,
    /// Earliest Gekko cycle at which `DEC` crosses `0 -> 0xFFFF_FFFF`.
    pub(crate) dec_fire_cycle: Cycle,
    /// Cached physical base of the hashed page table from `SDR1`.
    pub(crate) pagetable_base: u32,
    /// Cached hash mask of the hashed page table from `SDR1`.
    pub(crate) pagetable_mask: u32,
    /// 2-way 64-set Data and Instruction software TLBs (`[DATA_TLB, INST_TLB]`).
    pub(crate) tlb: Box<[[TlbSet; TLB_SETS]; 2]>,
    /// 16 KiB Locked L1 Data Cache backing store (`0xE000_0000..0xE000_4000`).
    pub locked_l1: Box<[u8; LOCKED_L1_SIZE]>,
    /// 128-byte Write Gather Pipe staging buffer.
    pub(crate) wgp_buf: [u8; WGP_BUFFER_SIZE],
    /// Number of valid bytes currently staged in `wgp_buf`.
    pub(crate) wgp_len: u8,
    /// Bus wait-state cost accumulated during the current instruction (not state).
    pub(crate) pending_bus_cost: Cost,
    /// Pre-decoded 128 KiB Instruction BAT table (rebuilt from SPRs on load).
    pub(crate) ibat_table: Box<[u32; BAT_PAGE_COUNT]>,
    /// Pre-decoded 128 KiB Data BAT table (rebuilt from SPRs on load).
    pub(crate) dbat_table: Box<[u32; BAT_PAGE_COUNT]>,
    /// Side-effect-free idle wait-loop detector (not savestate).
    pub(crate) wait_watch: WaitWatch,
    /// 32 KiB 8-way set-associative L1 Instruction Cache (not savestate).
    pub(crate) icache: Box<InstructionCache>,
    /// Set when `HID0.ICFI`, `IBAT*`, `HID4`, or reset require a full JIT flush.
    pub(crate) jit_inval_all: bool,
    /// Set when `mtsr`, `mtsrin`, or `SDR1` invalidate all non-IBAT paged JIT blocks.
    pub(crate) jit_inval_paged_all: bool,
    /// Bitmask of 64 TLB sets invalidated by `tlbie`.
    pub(crate) jit_inval_tlb_sets: u64,
    /// Set when `DBAT*` writes require clearing the JIT's software DTLB cache.
    pub(crate) jit_inval_dtlb: bool,
    /// Pending physical `(addr, len)` ranges invalidated by `icbi` or L1->MEM1 DMA.
    pub(crate) jit_inval_ranges: Vec<(u32, u32)>,
    /// Most recent supervisor paged-MEM1 translation `(va_page, phys_page, is_write)` for
    /// warming `GekkoJit`'s software DTLB after FP/PS interpreter fallbacks (not savestate).
    pub(crate) last_paged_dtlb: Option<(u32, u32, bool)>,
}

impl Default for Gekko {
    fn default() -> Self {
        Self::new()
    }
}

impl Gekko {
    /// Creates a power-on Gekko CPU instance initialized to reset state.
    #[must_use]
    pub fn new() -> Self {
        let mut cpu = Self {
            pc: RESET_VECTOR,
            npc: RESET_VECTOR,
            gpr: [0; 32],
            fpr: [Fpr::default(); 32],
            cr: 0,
            xer: 0,
            msr: 0,
            fpscr: 0,
            sr: [0; 16],
            spr: Box::new([0; 1024]),
            exceptions: 0,
            program_cause: 0,
            isi_cause: 0,
            reserve: false,
            reserve_address: 0,
            cycles: 0,
            tb_base_value: 0,
            tb_base_cycle: 0,
            dec_value: u32::MAX,
            dec_base_cycle: 0,
            dec_fire_cycle: u64::MAX,
            pagetable_base: 0,
            pagetable_mask: 0,
            tlb: Box::new([[TlbSet::INVALID; TLB_SETS]; 2]),
            locked_l1: Box::new([0; LOCKED_L1_SIZE]),
            wgp_buf: [0; WGP_BUFFER_SIZE],
            wgp_len: 0,
            pending_bus_cost: 0,
            ibat_table: Box::new([0; BAT_PAGE_COUNT]),
            dbat_table: Box::new([0; BAT_PAGE_COUNT]),
            wait_watch: WaitWatch::default(),
            icache: Box::new(InstructionCache::new()),
            jit_inval_all: false,
            jit_inval_paged_all: false,
            jit_inval_tlb_sets: 0,
            jit_inval_dtlb: false,
            jit_inval_ranges: Vec::new(),
            last_paged_dtlb: None,
        };
        cpu.reset();
        cpu
    }

    /// Resets the Gekko CPU to the standard retail GameCube power-on state.
    pub fn reset(&mut self) {
        self.pc = RESET_VECTOR;
        self.npc = RESET_VECTOR;
        self.gpr.fill(0);
        self.fpr.fill(Fpr::default());
        self.cr = 0;
        self.xer = 0;
        self.msr = 0;
        self.fpscr = 0;
        self.sr.fill(0);
        self.spr.fill(0);

        self.spr[spr::PVR] = GEKKO_PVR;
        self.spr[spr::HID1] = GEKKO_HID1_DEFAULT;
        self.spr[spr::ECID_U] = GEKKO_ECID_U;
        self.spr[spr::ECID_M] = GEKKO_ECID_M;
        self.spr[spr::ECID_L] = GEKKO_ECID_L;
        self.spr[spr::WPAR] = GX_FIFO_PHYSICAL_BASE;
        self.spr[spr::DEC] = u32::MAX;

        self.exceptions = 0;
        self.program_cause = 0;
        self.isi_cause = 0;
        self.reserve = false;
        self.reserve_address = 0;
        self.cycles = 0;

        self.tb_base_value = 0;
        self.tb_base_cycle = 0;
        self.dec_value = u32::MAX;
        self.dec_base_cycle = 0;
        self.dec_fire_cycle = u64::MAX;

        self.pagetable_base = 0;
        self.pagetable_mask = 0;
        self.invalidate_all_tlbs();
        self.locked_l1.fill(0);
        self.wgp_buf.fill(0);
        self.wgp_len = 0;
        self.pending_bus_cost = 0;
        self.rebuild_bats();
        self.wait_watch.reset();
        self.icache.clear();
        self.jit_inval_all = true;
        self.jit_inval_paged_all = false;
        self.jit_inval_tlb_sets = 0;
        self.jit_inval_dtlb = true;
        self.jit_inval_ranges.clear();
        self.last_paged_dtlb = None;
    }

    /// Invalidates all L1 Instruction Cache entries (e.g., on `HID0.ICFI` or reset).
    pub fn invalidate_icache_all(&mut self) {
        self.icache.clear();
        self.jit_inval_all = true;
    }

    /// Invalidates L1 Instruction Cache sets overlapping physical range `[phys, phys + len)`.
    pub fn invalidate_icache_range(&mut self, phys: u32, len: u32) {
        self.icache.invalidate_range(phys, len);
    }

    /// Peeks a cached instruction word at physical address `phys` when `HID0.ICE == 1 && !wi`.
    #[inline]
    #[must_use]
    pub fn peek_icache_word(&self, phys: u32, wi: bool) -> Option<u32> {
        if !wi
            && (self.spr[spr::HID0] & crate::regs::hid0_bits::ICE) != 0
            && (phys as usize) < gc_types::map::MEM1_SIZE
        {
            self.icache.peek_word(phys)
        } else {
            None
        }
    }

    /// Populates the 32-byte L1 I-Cache lines covering `[phys, phys + insn_count * 4)`
    /// when `HID0.ICE == 1 && HID0.ILOCK == 0 && !wi`, mirroring Gekko hardware fetch.
    pub fn fill_icache_lines<B: Bus>(&mut self, bus: &mut B, phys: u32, insn_count: u32, wi: bool) {
        let hid0 = self.spr[spr::HID0];
        if wi
            || insn_count == 0
            || (hid0 & crate::regs::hid0_bits::ICE) == 0
            || (hid0 & crate::regs::hid0_bits::ILOCK) != 0
        {
            return;
        }
        let start_line = phys & !31;
        let end_line = phys.saturating_add(insn_count.saturating_mul(4).saturating_sub(1)) & !31;
        let mut line = start_line;
        loop {
            if (line as usize) + 32 <= gc_types::map::MEM1_SIZE {
                let _ = self.icache.read_word(bus, line, self.cycles, false);
            }
            if line >= end_line {
                break;
            }
            line = line.wrapping_add(32);
        }
    }

    /// Records a physical range that `GekkoJit` must invalidate after stepping this CPU.
    #[inline]
    pub(crate) fn record_jit_inval_range(&mut self, phys: u32, len: u32) {
        if self.jit_inval_ranges.len() >= 64 {
            self.jit_inval_all = true;
            self.jit_inval_ranges.clear();
        } else {
            self.jit_inval_ranges.push((phys, len));
        }
    }

    /// Drains any pending JIT invalidations signaled by `icbi`, `HID0.ICFI`, `tlbie`,
    /// `mtsr`/`mtsrin`, `SDR1`, `IBAT`/`DBAT`/`HID4`, or L1->MEM1 DMA.
    #[inline]
    pub fn drain_jit_invalidations(&mut self, out: &mut Vec<(u32, u32)>) -> JitInvalidation {
        let inv = JitInvalidation {
            all: self.jit_inval_all,
            paged_all: self.jit_inval_paged_all,
            tlb_sets: self.jit_inval_tlb_sets,
            clear_dtlb: self.jit_inval_dtlb,
        };
        self.jit_inval_all = false;
        self.jit_inval_paged_all = false;
        self.jit_inval_tlb_sets = 0;
        self.jit_inval_dtlb = false;
        if !self.jit_inval_ranges.is_empty() {
            if inv.all {
                self.jit_inval_ranges.clear();
            } else {
                out.append(&mut self.jit_inval_ranges);
            }
        }
        inv
    }

    /// Pops the most recent supervisor paged-MEM1 translation `(va_page, phys_page, is_write)`
    /// recorded by interpreter data accesses so `GekkoJit` can warm `dtlb_r`/`dtlb_w`.
    #[inline]
    pub const fn take_last_paged_dtlb(&mut self) -> Option<(u32, u32, bool)> {
        self.last_paged_dtlb.take()
    }

    /// Enables or disables O(1) idle wait-loop fast-forwarding.
    pub const fn set_wait_loop_fast_forward(&mut self, enabled: bool) {
        self.wait_watch.enabled = enabled;
        if !enabled {
            self.wait_watch.reset();
        }
    }

    /// Returns telemetry counters for O(1) idle wait-loop fast-forwarding.
    #[must_use]
    pub const fn wait_stats(&self) -> WaitStats {
        self.wait_watch.stats
    }

    /// Raises a Program exception (`0x0700`) with `cause` bits placed into `SRR1`.
    #[inline]
    pub fn raise_program(&mut self, cause: u32) {
        self.program_cause = cause;
        self.exceptions |= exc_bits::PROGRAM;
    }

    /// Asserts a System Reset exception (`0x0100`).
    #[inline]
    pub fn raise_reset(&mut self) {
        self.exceptions |= exc_bits::RESET;
    }

    /// Asserts a Machine Check exception (`0x0200`).
    #[inline]
    pub fn raise_machine_check(&mut self) {
        self.exceptions |= exc_bits::MACHINE_CHECK;
    }

    /// Asserts an External Interrupt (`0x0500`, delivered when `MSR.EE == 1`).
    #[inline]
    pub fn raise_external_irq(&mut self) {
        self.exceptions |= exc_bits::EXTERNAL_INT;
    }

    /// Enters an exception vector using standard PowerPC 750CXe `SRR0`/`SRR1`/`MSR` rules.
    fn enter_exception(&mut self, vector_offset: u32, srr0: u32, srr1_extra: u32, clear_mask: u32) {
        let prefix = if (self.msr & msr_bits::IP) != 0 { 0xFFF0_0000 } else { 0x0000_0000 };
        self.spr[spr::SRR0] = srr0;
        self.spr[spr::SRR1] = (self.msr & msr_bits::SRR1_MASK) | srr1_extra;
        if (self.msr & msr_bits::ILE) != 0 {
            self.msr |= msr_bits::LE;
        } else {
            self.msr &= !msr_bits::LE;
        }
        self.msr &= !clear_mask;
        self.pc = prefix | vector_offset;
        self.npc = self.pc;
        self.wait_watch.reset();
    }

    /// Dispatches pending synchronous exceptions generated by the current instruction.
    ///
    /// Returns `true` if a synchronous exception redirected `pc` (so normal `pc = npc`
    /// advancement should be skipped).
    fn take_synchronous_exception(&mut self) -> bool {
        let exc = self.exceptions;
        if (exc & exc_bits::RESET) != 0 {
            self.exceptions &= !exc_bits::RESET;
            self.enter_exception(0x0100, self.pc, 0, msr_bits::EXCEPTION_CLEAR_MASK);
            return true;
        }
        if (exc & exc_bits::MACHINE_CHECK) != 0 {
            self.exceptions &= !exc_bits::MACHINE_CHECK;
            self.enter_exception(0x0200, self.pc, 0, msr_bits::MCHECK_CLEAR_MASK);
            return true;
        }
        if (exc & exc_bits::ISI) != 0 {
            self.exceptions &= !exc_bits::ISI;
            let cause = self.isi_cause;
            self.isi_cause = 0;
            self.enter_exception(0x0400, self.pc, cause, msr_bits::EXCEPTION_CLEAR_MASK);
            return true;
        }
        if (exc & exc_bits::PROGRAM) != 0 {
            self.exceptions &= !exc_bits::PROGRAM;
            let cause = self.program_cause;
            self.program_cause = 0;
            self.enter_exception(0x0700, self.pc, cause, msr_bits::EXCEPTION_CLEAR_MASK);
            return true;
        }
        if (exc & exc_bits::FPU_UNAVAILABLE) != 0 {
            self.exceptions &= !exc_bits::FPU_UNAVAILABLE;
            self.enter_exception(0x0800, self.pc, 0, msr_bits::EXCEPTION_CLEAR_MASK);
            return true;
        }
        if (exc & exc_bits::DSI) != 0 {
            self.exceptions &= !exc_bits::DSI;
            self.enter_exception(0x0300, self.pc, 0, msr_bits::EXCEPTION_CLEAR_MASK);
            return true;
        }
        if (exc & exc_bits::ALIGNMENT) != 0 {
            self.exceptions &= !exc_bits::ALIGNMENT;
            self.enter_exception(0x0600, self.pc, 0, msr_bits::EXCEPTION_CLEAR_MASK);
            return true;
        }
        if (exc & exc_bits::SYSCALL) != 0 {
            self.exceptions &= !exc_bits::SYSCALL;
            self.enter_exception(0x0C00, self.npc, 0, msr_bits::EXCEPTION_CLEAR_MASK);
            return true;
        }
        false
    }

    /// Dispatches pending asynchronous interrupts (`EXT_INT`, `PERF_MON`, `DEC`)
    /// when `MSR.EE == 1`, saving `self.pc` into `SRR0`.
    fn take_asynchronous_exception<B: Bus>(&mut self, bus: &B) -> bool {
        if (self.msr & msr_bits::EE) == 0 {
            return false;
        }
        if bus.external_irq_pending() || (self.exceptions & exc_bits::EXTERNAL_INT) != 0 {
            self.exceptions &= !exc_bits::EXTERNAL_INT;
            self.enter_exception(0x0500, self.pc, 0, msr_bits::EXCEPTION_CLEAR_MASK);
            return true;
        }
        if (self.exceptions & exc_bits::PERF_MON) != 0 {
            self.exceptions &= !exc_bits::PERF_MON;
            self.enter_exception(0x0F00, self.pc, 0, msr_bits::EXCEPTION_CLEAR_MASK);
            return true;
        }
        if (self.exceptions & exc_bits::DECREMENTER) != 0 {
            self.exceptions &= !exc_bits::DECREMENTER;
            self.enter_exception(0x0900, self.pc, 0, msr_bits::EXCEPTION_CLEAR_MASK);
            return true;
        }
        false
    }

    /// Executes a single Gekko instruction (or takes one pending exception) on `bus`,
    /// returning the number of 486 MHz Gekko cycles elapsed.
    pub fn step<B: Bus>(&mut self, bus: &mut B) -> Cycle {
        self.sync_decrementer();

        // Check reset / machine-check / asynchronous interrupts before instruction fetch.
        if (self.exceptions & (exc_bits::RESET | exc_bits::MACHINE_CHECK)) != 0
            && self.take_synchronous_exception()
        {
            self.cycles = self.cycles.wrapping_add(1);
            return 1;
        }
        if self.take_asynchronous_exception(bus) {
            self.cycles = self.cycles.wrapping_add(1);
            return 1;
        }

        self.pending_bus_cost = 0;
        self.npc = self.pc.wrapping_add(4);

        let Some(inst) = self.fetch_instruction(bus, self.pc) else {
            let _ = self.take_synchronous_exception();
            let elapsed = 1 + u64::from(self.pending_bus_cost);
            self.cycles = self.cycles.wrapping_add(elapsed);
            self.sync_decrementer();
            return elapsed;
        };

        self.wait_watch.record_inst(inst);

        let base_cycles = decode::instruction_cycles(inst);

        // Paired Single enable gating (`HID2.PSE` and `HID2.LSQE`).
        let hid2 = self.spr[spr::HID2];
        if decode::is_paired_single(inst) {
            if (hid2 & hid2_bits::PSE) == 0
                || (decode::is_psq_non_indexed(inst) && (hid2 & hid2_bits::LSQE) == 0)
            {
                self.raise_program(prog_cause::ILLEGAL);
            } else if (self.msr & msr_bits::FP) == 0 {
                self.exceptions |= exc_bits::FPU_UNAVAILABLE;
            } else {
                self.execute_inst(bus, inst);
            }
        } else if decode::uses_fpu(inst) && (self.msr & msr_bits::FP) == 0 {
            self.exceptions |= exc_bits::FPU_UNAVAILABLE;
        } else {
            self.execute_inst(bus, inst);
        }

        if !self.take_synchronous_exception() {
            self.pc = self.npc;
        }

        let elapsed = u64::from(base_cycles) + u64::from(self.pending_bus_cost);
        self.cycles = self.cycles.wrapping_add(elapsed);
        self.sync_decrementer();
        elapsed
    }

    /// Runs instructions in a tight monomorphized slice until `self.cycles >= deadline`,
    /// applying O(1) idle wait-loop fast-forwarding when safe.
    ///
    /// Returns the total number of Gekko cycles advanced.
    pub fn run_slice<B: Bus>(&mut self, bus: &mut B, deadline: Cycle) -> Cycle {
        let start = self.cycles;
        let min_end = start.saturating_add(1);
        let mut effective_deadline = deadline.min(bus.next_event_cycle().max(min_end));
        while self.cycles < effective_deadline {
            let prev_pc = self.pc;
            let _ = self.step(bus);
            effective_deadline = deadline.min(bus.next_event_cycle().max(min_end));

            // Check for a taken backward branch to fast-forward idle polling loops in O(1).
            if self.pc <= prev_pc
                && self.cycles < effective_deadline
                && ((self.msr & msr_bits::EE) == 0 || !bus.external_irq_pending())
            {
                let limit = effective_deadline.min(self.dec_fire_cycle);
                let tb = self.timebase();
                if let WaitAction::Advance(skip) = self.wait_watch.on_backward_branch(
                    self.pc,
                    prev_pc,
                    self.cycles,
                    limit,
                    &self.gpr,
                    self.cr,
                    self.xer,
                    self.fpscr,
                    self.spr[spr::LR],
                    self.spr[spr::CTR],
                    tb,
                ) {
                    self.cycles = self.cycles.wrapping_add(skip);
                    self.sync_decrementer();
                }
            }
        }
        self.cycles.saturating_sub(start)
    }

    /// Executes instructions until `self.cycles >= deadline` (alias for [`Self::run_slice`]).
    #[inline]
    pub fn run_until<B: Bus>(&mut self, bus: &mut B, deadline: Cycle) {
        let _ = self.run_slice(bus, deadline);
    }

    /// Decodes and executes a single 32-bit Gekko instruction word.
    #[inline]
    fn execute_inst<B: Bus>(&mut self, bus: &mut B, inst: u32) {
        match decode::opcd(inst) {
            3 => self.op_twi(inst),
            4 => self.execute_table4(bus, inst),
            7 => self.op_mulli(inst),
            8 => self.op_subfic(inst),
            10 => self.op_cmpli(inst),
            11 => self.op_cmpi(inst),
            12 => self.op_addic(inst),
            13 => self.op_addic_rc(inst),
            14 => self.op_addi(inst),
            15 => self.op_addis(inst),
            16 => self.op_bc(inst),
            17 => self.op_sc(),
            18 => self.op_b(inst),
            19 => self.execute_table19(inst),
            20 => self.op_rlwimi(inst),
            21 => self.op_rlwinm(inst),
            23 => self.op_rlwnm(inst),
            24 => self.op_ori(inst),
            25 => self.op_oris(inst),
            26 => self.op_xori(inst),
            27 => self.op_xoris(inst),
            28 => self.op_andi_rc(inst),
            29 => self.op_andis_rc(inst),
            31 => self.execute_table31(bus, inst),
            32 => self.op_lwz(bus, inst, AddrMode::D),
            33 => self.op_lwz(bus, inst, AddrMode::U),
            34 => self.op_lbz(bus, inst, AddrMode::D),
            35 => self.op_lbz(bus, inst, AddrMode::U),
            36 => self.op_stw(bus, inst, AddrMode::D),
            37 => self.op_stw(bus, inst, AddrMode::U),
            38 => self.op_stb(bus, inst, AddrMode::D),
            39 => self.op_stb(bus, inst, AddrMode::U),
            40 => self.op_lhz(bus, inst, AddrMode::D),
            41 => self.op_lhz(bus, inst, AddrMode::U),
            42 => self.op_lha(bus, inst, AddrMode::D),
            43 => self.op_lha(bus, inst, AddrMode::U),
            44 => self.op_sth(bus, inst, AddrMode::D),
            45 => self.op_sth(bus, inst, AddrMode::U),
            46 => self.op_lmw(bus, inst),
            47 => self.op_stmw(bus, inst),
            48 => self.op_lfs(bus, inst, AddrMode::D),
            49 => self.op_lfs(bus, inst, AddrMode::U),
            50 => self.op_lfd(bus, inst, AddrMode::D),
            51 => self.op_lfd(bus, inst, AddrMode::U),
            52 => self.op_stfs(bus, inst, AddrMode::D),
            53 => self.op_stfs(bus, inst, AddrMode::U),
            54 => self.op_stfd(bus, inst, AddrMode::D),
            55 => self.op_stfd(bus, inst, AddrMode::U),
            56 => self.op_psq_l(bus, inst, false),
            57 => self.op_psq_l(bus, inst, true),
            59 => self.execute_table59(inst),
            60 => self.op_psq_st(bus, inst, false),
            61 => self.op_psq_st(bus, inst, true),
            63 => self.execute_table63(inst),
            _ => self.raise_program(prog_cause::ILLEGAL),
        }
    }

    fn execute_table4<B: Bus>(&mut self, bus: &mut B, inst: u32) {
        // First check 5-bit A-form Paired Single ops.
        match decode::subop5(inst) {
            10 => return self.op_ps_sum0(inst),
            11 => return self.op_ps_sum1(inst),
            12 => return self.op_ps_muls0(inst),
            13 => return self.op_ps_muls1(inst),
            14 => return self.op_ps_madds0(inst),
            15 => return self.op_ps_madds1(inst),
            18 => return self.op_ps_div(inst),
            20 => return self.op_ps_sub(inst),
            21 => return self.op_ps_add(inst),
            23 => return self.op_ps_sel(inst),
            24 => return self.op_ps_res(inst),
            25 => return self.op_ps_mul(inst),
            26 => return self.op_ps_rsqrte(inst),
            28 => return self.op_ps_msub(inst),
            29 => return self.op_ps_madd(inst),
            30 => return self.op_ps_nmsub(inst),
            31 => return self.op_ps_nmadd(inst),
            _ => {}
        }

        // Next check 6-bit indexed quantized load/store ops.
        match decode::subop6(inst) {
            6 => return self.op_psq_lx(bus, inst, false),
            7 => return self.op_psq_stx(bus, inst, false),
            38 => return self.op_psq_lx(bus, inst, true),
            39 => return self.op_psq_stx(bus, inst, true),
            _ => {}
        }

        // Finally check 10-bit X-form Paired Single ops and `dcbz_l`.
        match decode::subop10(inst) {
            0 => self.op_ps_cmpu0(inst),
            32 => self.op_ps_cmpo0(inst),
            40 => self.op_ps_neg(inst),
            64 => self.op_ps_cmpu1(inst),
            72 => self.op_ps_mr(inst),
            96 => self.op_ps_cmpo1(inst),
            136 => self.op_ps_nabs(inst),
            264 => self.op_ps_abs(inst),
            528 => self.op_ps_merge00(inst),
            560 => self.op_ps_merge01(inst),
            592 => self.op_ps_merge10(inst),
            624 => self.op_ps_merge11(inst),
            1014 => self.op_dcbz_l(bus, inst),
            _ => self.raise_program(prog_cause::ILLEGAL),
        }
    }

    fn execute_table19(&mut self, inst: u32) {
        match decode::subop10(inst) {
            0 => self.op_mcrf(inst),
            16 => self.op_bclr(inst),
            33 => self.op_crnor(inst),
            50 => self.op_rfi(),
            129 => self.op_crandc(inst),
            150 => {} // isync
            193 => self.op_crxor(inst),
            225 => self.op_crnand(inst),
            257 => self.op_crand(inst),
            289 => self.op_creqv(inst),
            417 => self.op_crorc(inst),
            449 => self.op_cror(inst),
            528 => self.op_bcctr(inst),
            _ => self.raise_program(prog_cause::ILLEGAL),
        }
    }

    fn execute_table31<B: Bus>(&mut self, bus: &mut B, inst: u32) {
        match decode::subop10(inst) {
            0 => self.op_cmp(inst),
            4 => self.op_tw(inst),
            8 | 520 => self.op_subfc(inst),
            10 | 522 => self.op_addc(inst),
            11 => self.op_mulhwu(inst),
            19 => self.op_mfcr(inst),
            20 => self.op_lwarx(bus, inst),
            23 => self.op_lwz(bus, inst, AddrMode::X),
            24 => self.op_slw(inst),
            26 => self.op_cntlzw(inst),
            28 => self.op_and(inst),
            32 => self.op_cmpl(inst),
            40 | 552 => self.op_subf(inst),
            54 | 86 | 246 | 278 | 598 | 758 | 854 => {
                // dcbst, dcbf, dcbtst, dcbt, sync, dcba, eieio
            }
            982 => self.op_icbi(bus, inst),
            55 => self.op_lwz(bus, inst, AddrMode::Ux),
            60 => self.op_andc(inst),
            75 => self.op_mulhw(inst),
            83 => self.op_mfmsr(inst),
            87 => self.op_lbz(bus, inst, AddrMode::X),
            104 | 616 => self.op_neg(inst),
            119 => self.op_lbz(bus, inst, AddrMode::Ux),
            124 => self.op_nor(inst),
            136 | 648 => self.op_subfe(inst),
            138 | 650 => self.op_adde(inst),
            144 => self.op_mtcrf(inst),
            146 => self.op_mtmsr(inst),
            150 => self.op_stwcx(bus, inst),
            151 => self.op_stw(bus, inst, AddrMode::X),
            183 => self.op_stw(bus, inst, AddrMode::Ux),
            200 | 712 => self.op_subfze(inst),
            202 | 714 => self.op_addze(inst),
            210 => self.op_mtsr(inst),
            215 => self.op_stb(bus, inst, AddrMode::X),
            232 | 744 => self.op_subfme(inst),
            234 | 746 => self.op_addme(inst),
            235 | 747 => self.op_mullw(inst),
            242 => self.op_mtsrin(inst),
            247 => self.op_stb(bus, inst, AddrMode::Ux),
            266 | 778 => self.op_add(inst),
            279 => self.op_lhz(bus, inst, AddrMode::X),
            284 => self.op_eqv(inst),
            306 => self.op_tlbie(inst),
            310 => self.op_eciwx(bus, inst),
            311 => self.op_lhz(bus, inst, AddrMode::Ux),
            316 => self.op_xor(inst),
            339 => self.op_mfspr(inst),
            343 => self.op_lha(bus, inst, AddrMode::X),
            371 => self.op_mftb(inst),
            375 => self.op_lha(bus, inst, AddrMode::Ux),
            407 => self.op_sth(bus, inst, AddrMode::X),
            412 => self.op_orc(inst),
            438 => self.op_ecowx(bus, inst),
            439 => self.op_sth(bus, inst, AddrMode::Ux),
            444 => self.op_or(inst),
            459 | 971 => self.op_divwu(inst),
            467 => self.op_mtspr(bus, inst),
            470 => self.op_dcbi(inst),
            476 => self.op_nand(inst),
            491 | 1003 => self.op_divw(inst),
            512 => self.op_mcrxr(inst),
            533 => self.op_lswx(bus, inst),
            534 => self.op_lwbrx(bus, inst),
            535 => self.op_lfs(bus, inst, AddrMode::X),
            536 => self.op_srw(inst),
            566 => self.op_tlbsync(),
            567 => self.op_lfs(bus, inst, AddrMode::Ux),
            595 => self.op_mfsr(inst),
            597 => self.op_lswi(bus, inst),
            599 => self.op_lfd(bus, inst, AddrMode::X),
            631 => self.op_lfd(bus, inst, AddrMode::Ux),
            659 => self.op_mfsrin(inst),
            661 => self.op_stswx(bus, inst),
            662 => self.op_stwbrx(bus, inst),
            663 => self.op_stfs(bus, inst, AddrMode::X),
            695 => self.op_stfs(bus, inst, AddrMode::Ux),
            725 => self.op_stswi(bus, inst),
            727 => self.op_stfd(bus, inst, AddrMode::X),
            759 => self.op_stfd(bus, inst, AddrMode::Ux),
            790 => self.op_lhbrx(bus, inst),
            792 => self.op_sraw(inst),
            824 => self.op_srawi(inst),
            918 => self.op_sthbrx(bus, inst),
            922 => self.op_extsh(inst),
            954 => self.op_extsb(inst),
            983 => self.op_stfiwx(bus, inst),
            1014 => self.op_dcbz(bus, inst),
            _ => self.raise_program(prog_cause::ILLEGAL),
        }
    }

    fn execute_table59(&mut self, inst: u32) {
        match decode::subop5(inst) {
            18 => self.op_fdivs(inst),
            20 => self.op_fsubs(inst),
            21 => self.op_fadds(inst),
            24 => self.op_fres(inst),
            25 => self.op_fmuls(inst),
            28 => self.op_fmsubs(inst),
            29 => self.op_fmadds(inst),
            30 => self.op_fnmsubs(inst),
            31 => self.op_fnmadds(inst),
            _ => self.raise_program(prog_cause::ILLEGAL),
        }
    }

    fn execute_table63(&mut self, inst: u32) {
        match decode::subop5(inst) {
            18 => return self.op_fdiv(inst),
            20 => return self.op_fsub(inst),
            21 => return self.op_fadd(inst),
            23 => return self.op_fsel(inst),
            25 => return self.op_fmul(inst),
            26 => return self.op_frsqrte(inst),
            28 => return self.op_fmsub(inst),
            29 => return self.op_fmadd(inst),
            30 => return self.op_fnmsub(inst),
            31 => return self.op_fnmadd(inst),
            _ => {}
        }

        match decode::subop10(inst) {
            0 => self.op_fcmpu(inst),
            12 => self.op_frsp(inst),
            14 => self.op_fctiw(inst),
            15 => self.op_fctiwz(inst),
            32 => self.op_fcmpo(inst),
            38 => self.op_mtfsb1(inst),
            40 => self.op_fneg(inst),
            64 => self.op_mcrfs(inst),
            70 => self.op_mtfsb0(inst),
            72 => self.op_fmr(inst),
            134 => self.op_mtfsfi(inst),
            136 => self.op_fnabs(inst),
            264 => self.op_fabs(inst),
            583 => self.op_mffs(inst),
            711 => self.op_mtfsf(inst),
            _ => self.raise_program(prog_cause::ILLEGAL),
        }
    }
}

impl Stateful for Gekko {
    fn state(&mut self, io: &mut StateIo) {
        io.section(*b"CPU0", 1, |io, _| {
            self.pc.state(io);
            self.npc.state(io);
            self.gpr.state(io);
            self.fpr.state(io);
            self.cr.state(io);
            self.xer.state(io);
            self.msr.state(io);
            self.fpscr.state(io);
            self.sr.state(io);
            self.spr.state(io);
            self.exceptions.state(io);
            self.program_cause.state(io);
            self.isi_cause.state(io);
            self.reserve.state(io);
            self.reserve_address.state(io);
            self.cycles.state(io);
            self.tb_base_value.state(io);
            self.tb_base_cycle.state(io);
            self.dec_value.state(io);
            self.dec_base_cycle.state(io);
            self.dec_fire_cycle.state(io);
            self.pagetable_base.state(io);
            self.pagetable_mask.state(io);
            self.tlb.state(io);
            io.bytes(&mut *self.locked_l1);
            io.bytes(&mut self.wgp_buf);
            self.wgp_len.state(io);
        });

        if io.loading() {
            self.pending_bus_cost = 0;
            self.rebuild_bats();
            self.wait_watch.reset();
            self.icache.clear();
            self.jit_inval_all = true;
            self.jit_inval_paged_all = false;
            self.jit_inval_tlb_sets = 0;
            self.jit_inval_dtlb = true;
            self.jit_inval_ranges.clear();
        }
    }
}

#[cfg(test)]
mod tests;
