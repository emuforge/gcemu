//! Gekko PowerPC 750CXe MMU, BAT tables, Segment Registers, Page Table walk,
//! 16 KiB Locked L1 Data Cache, and 128-byte Write Gather Pipe.

use gc_types::map::{LOCKED_L1_BASE, LOCKED_L1_SIZE, MEM1_SIZE};
use gc_types::{Bus, Cost};

use crate::Gekko;
use crate::regs::{L1DmaRequest, TlbSet, Wpar, exc_bits, hid2_bits, hid4_bits, msr_bits, spr};

/// Number of 128 KiB BAT table slots covering the full 32-bit effective address space.
pub const BAT_PAGE_COUNT: usize = 1 << (32 - BAT_INDEX_SHIFT);
/// Bit shift for 128 KiB BAT granularity (`1 << 17`).
pub const BAT_INDEX_SHIFT: u32 = 17;
/// Mask for offset inside a 128 KiB BAT page (`0x1_FFFF`).
pub const BAT_PAGE_MASK: u32 = (1 << BAT_INDEX_SHIFT) - 1;

/// BAT entry bit: valid in supervisor mode (`MSR.PR == 0`, `BATU.VS`).
const BAT_VALID_SUPERVISOR: u32 = 1 << 0;
/// BAT entry bit: valid in user mode (`MSR.PR == 1`, `BATU.VP`).
const BAT_VALID_USER: u32 = 1 << 1;
/// BAT entry bit: write-through or cache-inhibited (`(WIMG & 0b1100) != 0`).
const BAT_WI: u32 = 1 << 2;
/// BAT entry bits 4..3: 2-bit access protection (`BATL.PP`).
const BAT_PP_SHIFT: u32 = 3;
/// Mask extracting the physical block base (`bits 31..17`).
const BAT_PHYS_MASK: u32 = !BAT_PAGE_MASK;

/// Hardware page size for Segment/Page Table translation (4 KiB).
const HW_PAGE_SIZE: u32 = 4096;
/// Hardware page offset mask (`0xFFF`).
const HW_PAGE_MASK: u32 = HW_PAGE_SIZE - 1;
/// Number of sets in each 2-way software TLB (64 sets = 128 entries).
pub const TLB_SETS: usize = 64;
/// Index of Data TLB in [`Gekko::tlb`].
pub const DATA_TLB: usize = 0;
/// Index of Instruction TLB in [`Gekko::tlb`].
pub const INST_TLB: usize = 1;

/// Write Gather Pipe burst size flushed to the GX FIFO (32 bytes).
pub const WGP_BURST_SIZE: usize = 32;
/// Write Gather Pipe internal buffer capacity (128 bytes).
pub const WGP_BUFFER_SIZE: usize = 128;

/// Number of sets in the Gekko 32 KiB 8-way set-associative L1 Instruction Cache.
const ICACHE_SETS: usize = 128;
/// Associativity (ways per set) of the Gekko L1 Instruction Cache.
const ICACHE_WAYS: usize = 8;

/// 32 KiB 8-way set-associative Gekko L1 Instruction Cache (128 sets x 8 ways x 32 bytes).
///
/// Mirrors real PowerPC 750CXe Harvard I-Cache semantics (and Dolphin `PPCCache.cpp`):
/// populated on cacheable instruction fetches when `HID0.ICE == 1` and invalidated
/// only by `icbi`, `HID0.ICFI`, or DMA writes. This allows self-zeroing `dcbz` loops
/// (such as Nintendo SDK `OSReboot` / `reboot.bin`) to execute cleanly from I-Cache.
#[derive(Clone, Debug)]
pub struct InstructionCache {
    valid: [u8; ICACHE_SETS],
    next_way: [u8; ICACHE_SETS],
    tags: [[u32; ICACHE_WAYS]; ICACHE_SETS],
    lines: [[[u32; 8]; ICACHE_WAYS]; ICACHE_SETS],
}

impl Default for InstructionCache {
    fn default() -> Self {
        Self::new()
    }
}

impl InstructionCache {
    /// Creates an empty invalidated 32 KiB L1 Instruction Cache.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            valid: [0; ICACHE_SETS],
            next_way: [0; ICACHE_SETS],
            tags: [[0; ICACHE_WAYS]; ICACHE_SETS],
            lines: [[[0; 8]; ICACHE_WAYS]; ICACHE_SETS],
        }
    }

    /// Invalidates all 128 sets (`HID0.ICFI` or reset).
    pub fn clear(&mut self) {
        self.valid.fill(0);
        self.next_way.fill(0);
    }

    /// Invalidates all 8 ways of the cache set matching physical address `phys` (`icbi`).
    #[inline]
    pub fn invalidate_set(&mut self, phys: u32) {
        let set = ((phys >> 5) & 0x7F) as usize;
        self.valid[set] = 0;
    }

    /// Invalidates all cache sets overlapping `[phys, phys + len)` (DMA writes).
    pub fn invalidate_range(&mut self, phys: u32, len: u32) {
        if len == 0 {
            return;
        }
        if len >= (ICACHE_SETS as u32) * 32 {
            self.clear();
            return;
        }
        let start = phys & !31;
        let end = phys.saturating_add(len.saturating_sub(1)) & !31;
        let mut cur = start;
        loop {
            self.invalidate_set(cur);
            if cur >= end {
                break;
            }
            cur = cur.wrapping_add(32);
        }
    }

    /// Looks up a single 32-bit word in the L1 I-Cache without populating on miss.
    #[inline]
    #[must_use]
    pub fn peek_word(&self, phys: u32) -> Option<u32> {
        let set = ((phys >> 5) & 0x7F) as usize;
        let tag = phys & !31;
        let word_idx = ((phys >> 2) & 7) as usize;
        let vmask = self.valid[set];
        if vmask != 0 {
            for way in 0..ICACHE_WAYS {
                if (vmask & (1u8 << way)) != 0 && self.tags[set][way] == tag {
                    return Some(self.lines[set][way][word_idx]);
                }
            }
        }
        None
    }

    /// Reads one 32-bit instruction word at physical MEM1 address `phys`,
    /// filling its 32-byte cache line on miss unless `locked` (`HID0.ILOCK`).
    #[inline]
    pub fn read_word<B: Bus>(
        &mut self,
        bus: &mut B,
        phys: u32,
        cycles: gc_types::Cycle,
        locked: bool,
    ) -> (u32, Cost) {
        let set = ((phys >> 5) & 0x7F) as usize;
        let tag = phys & !31;
        let word_idx = ((phys >> 2) & 7) as usize;
        let vmask = self.valid[set];
        if vmask != 0 {
            for way in 0..ICACHE_WAYS {
                if (vmask & (1u8 << way)) != 0 && self.tags[set][way] == tag {
                    return (self.lines[set][way][word_idx], 0);
                }
            }
        }
        if locked {
            return bus.read32(phys, cycles);
        }
        let way = usize::from(self.next_way[set]) & (ICACHE_WAYS - 1);
        self.next_way[set] = ((way + 1) & (ICACHE_WAYS - 1)) as u8;
        let mut total_cost = 0u32;
        let line = &mut self.lines[set][way];
        let mem1 = bus.mem1();
        if (tag as usize) + 32 <= mem1.len() {
            let slice = &mem1[tag as usize..(tag as usize) + 32];
            for (i, &chunk) in slice.as_chunks::<4>().0.iter().enumerate() {
                line[i] = u32::from_be_bytes(chunk);
            }
        } else {
            for (i, slot) in line.iter_mut().enumerate() {
                let (w, c) = bus.read32(tag.wrapping_add((i * 4) as u32), cycles);
                *slot = w;
                total_cost = total_cost.saturating_add(c);
            }
        }
        self.tags[set][way] = tag;
        self.valid[set] |= 1u8 << way;
        (line[word_idx], total_cost)
    }
}

/// Memory access intent used for translation, permissions, and R/C bit updates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AccessKind {
    /// Data read.
    Read,
    /// Data write.
    Write,
    /// Instruction fetch.
    Execute,
}

/// Result of translating an effective address through BATs or SR+Page Table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Translation {
    /// Translated to physical address (`phys`), with write-through/cache-inhibited flag (`wi`).
    Mapped {
        /// 32-bit translated physical address.
        phys: u32,
        /// `true` if `W` or `I` bit is set in WIMG.
        wi: bool,
    },
    /// Segment register has `T = 1` (direct-store segment; ignored by `dcbz`).
    DirectStore,
    /// Translation failed due to missing page / BAT entry.
    PageFault,
    /// Translation matched an entry whose protection bits forbid this access.
    ProtectionFault,
    /// Instruction fetch hit a no-execute segment (`SR.N == 1`).
    NoExecuteFault,
}

/// Checks whether a BAT protection field (`PP`) permits `kind`.
#[inline(always)]
const fn bat_pp_allows(pp: u32, kind: AccessKind) -> bool {
    match kind {
        AccessKind::Read | AccessKind::Execute => pp != 0,
        AccessKind::Write => pp == 2,
    }
}

/// Checks whether a Page Table Entry's `(Ks, Kp, PP)` permissions permit `kind`
/// under privilege mode `user_mode` (`MSR.PR != 0`).
#[inline(always)]
const fn pte_pp_allows(sr: u32, pp: u32, user_mode: bool, kind: AccessKind) -> bool {
    let key = if user_mode { (sr >> 29) & 1 } else { (sr >> 30) & 1 };
    if key == 0 {
        // Key = 0: PP 00/01/10 = R/W, PP 11 = R/O.
        match kind {
            AccessKind::Read | AccessKind::Execute => true,
            AccessKind::Write => pp != 3,
        }
    } else {
        // Key = 1: PP 00 = no access, PP 01/11 = R/O, PP 10 = R/W.
        match kind {
            AccessKind::Read | AccessKind::Execute => pp != 0,
            AccessKind::Write => pp == 2,
        }
    }
}

/// Populates four BAT registers (`base_spr`..`base_spr + 7`) into `table`.
fn populate_bat_group(spr_regs: &[u32; 1024], table: &mut [u32; BAT_PAGE_COUNT], base_spr: usize) {
    for i in 0..4 {
        let batu = spr_regs[base_spr + i * 2];
        let batl = spr_regs[base_spr + i * 2 + 1];
        let vp = (batu & 1) != 0;
        let vs = ((batu >> 1) & 1) != 0;
        if !vp && !vs {
            continue;
        }
        let bl = (batu >> 2) & 0x7FF;
        let bepi = (batu >> 17) & 0x7FFF;
        let brpn = (batl >> 17) & 0x7FFF;
        let wimg = (batl >> 3) & 0xF;
        let pp = batl & 0x3;

        let mut flags = pp << BAT_PP_SHIFT;
        if vs {
            flags |= BAT_VALID_SUPERVISOR;
        }
        if vp {
            flags |= BAT_VALID_USER;
        }
        if (wimg & 0b1100) != 0 {
            flags |= BAT_WI;
        }

        // Enumerate all sub-blocks matched by the BL mask.
        for j in 0..=bl {
            if (j & bl) == j {
                let virt_slot = ((bepi | j) & 0x7FFF) as usize;
                let phys_base = ((brpn | j) & 0x7FFF) << BAT_INDEX_SHIFT;
                table[virt_slot] = phys_base | flags;
            }
        }
    }
}

impl Gekko {
    /// Rebuilds the cached Instruction BAT lookup table from `IBAT0..3` (and `IBAT4..7` if `HID4.SBE`).
    pub fn rebuild_ibat(&mut self) {
        self.ibat_table.fill(0);
        populate_bat_group(&self.spr, &mut self.ibat_table, spr::IBAT0U);
        if (self.spr[spr::HID4] & hid4_bits::SBE) != 0 {
            populate_bat_group(&self.spr, &mut self.ibat_table, spr::IBAT4U);
        }
    }

    /// Rebuilds the cached Data BAT lookup table from `DBAT0..3` (and `DBAT4..7` if `HID4.SBE`).
    pub fn rebuild_dbat(&mut self) {
        self.dbat_table.fill(0);
        populate_bat_group(&self.spr, &mut self.dbat_table, spr::DBAT0U);
        if (self.spr[spr::HID4] & hid4_bits::SBE) != 0 {
            populate_bat_group(&self.spr, &mut self.dbat_table, spr::DBAT4U);
        }
    }

    /// Rebuilds both IBAT and DBAT lookup tables.
    pub fn rebuild_bats(&mut self) {
        self.rebuild_ibat();
        self.rebuild_dbat();
    }

    /// Updates cached `pagetable_base` and `pagetable_mask` after a write to `SDR1`.
    pub fn update_sdr1(&mut self) {
        let sdr = self.spr[spr::SDR1];
        let htaborg = (sdr >> 16) & 0xFFFF;
        let htabmask = sdr & 0x1FF;
        self.pagetable_base = htaborg << 16;
        self.pagetable_mask = (htabmask << 16) | 0xFFC0;
        self.invalidate_all_tlbs();
    }

    /// Invalidates all entries in both instruction and data software TLBs.
    pub fn invalidate_all_tlbs(&mut self) {
        for set in &mut self.tlb[DATA_TLB] {
            set.invalidate();
        }
        for set in &mut self.tlb[INST_TLB] {
            set.invalidate();
        }
    }

    /// Invalidates both instruction and data TLB sets matching effective address `ea` (`tlbie`).
    pub fn invalidate_tlb_entry(&mut self, ea: u32) {
        let idx = ((ea >> 12) as usize) & (TLB_SETS - 1);
        self.tlb[DATA_TLB][idx].invalidate();
        self.tlb[INST_TLB][idx].invalidate();
    }

    /// Returns true if instruction address `ea` is translated by real mode (`MSR.IR == 0`)
    /// or an active Instruction BAT entry (unaffected by `tlbie`, `mtsr`, or `SDR1`).
    #[inline]
    #[must_use]
    pub fn is_ibat_mapped(&self, ea: u32) -> bool {
        if (self.msr & msr_bits::IR) == 0 {
            return true;
        }
        let entry = self.ibat_table[(ea >> BAT_INDEX_SHIFT) as usize];
        let valid_bit =
            if (self.msr & msr_bits::PR) != 0 { BAT_VALID_USER } else { BAT_VALID_SUPERVISOR };
        (entry & valid_bit) != 0
    }

    /// Translates effective address `ea` for `kind`, consulting BATs first and
    /// then the Segment Registers + TLB + hashed Page Table in `bus`.
    ///
    /// When translation is disabled (`MSR.IR == 0` for execute, `MSR.DR == 0`
    /// for data), returns the identity physical address immediately.
    pub fn translate<B: Bus>(&mut self, bus: &mut B, ea: u32, kind: AccessKind) -> Translation {
        let translate_enabled = match kind {
            AccessKind::Execute => (self.msr & msr_bits::IR) != 0,
            AccessKind::Read | AccessKind::Write => (self.msr & msr_bits::DR) != 0,
        };
        if !translate_enabled {
            return Translation::Mapped { phys: ea, wi: false };
        }

        let user_mode = (self.msr & msr_bits::PR) != 0;
        let mode_bit = if user_mode { BAT_VALID_USER } else { BAT_VALID_SUPERVISOR };

        // Fast path: O(1) BAT lookup (handles 0x8000_0000 / 0xC000_0000 MEM1, EFB, MMIO, Locked L1).
        let entry = match kind {
            AccessKind::Execute => self.ibat_table[(ea >> BAT_INDEX_SHIFT) as usize],
            AccessKind::Read | AccessKind::Write => {
                self.dbat_table[(ea >> BAT_INDEX_SHIFT) as usize]
            }
        };
        if (entry & mode_bit) != 0 {
            let pp = (entry >> BAT_PP_SHIFT) & 0x3;
            if !bat_pp_allows(pp, kind) {
                return Translation::ProtectionFault;
            }
            let phys = (entry & BAT_PHYS_MASK) | (ea & BAT_PAGE_MASK);
            return Translation::Mapped { phys, wi: (entry & BAT_WI) != 0 };
        }

        // Slow path: Segment Register + 2-way software TLB + Hashed Page Table walk.
        self.translate_page(bus, ea, kind, user_mode)
    }

    /// Translates `ea` via Segment Registers, 2-way TLB, and `SDR1` Page Table walk.
    fn translate_page<B: Bus>(
        &mut self,
        bus: &mut B,
        ea: u32,
        kind: AccessKind,
        user_mode: bool,
    ) -> Translation {
        let sr_idx = (ea >> 28) as usize;
        let sr = self.sr[sr_idx];

        // Direct-store segment (SR.T == 1).
        if (sr >> 31) != 0 {
            return Translation::DirectStore;
        }
        // No-execute segment (SR.N == 1) for instruction fetches.
        if kind == AccessKind::Execute && ((sr >> 28) & 1) != 0 {
            return Translation::NoExecuteFault;
        }

        let vsid = sr & 0x00FF_FFFF;
        let tag = ea >> 12;
        let set_idx = (tag as usize) & (TLB_SETS - 1);
        let tlb_idx = if kind == AccessKind::Execute { INST_TLB } else { DATA_TLB };

        // Check 2-way software TLB first.
        let mut need_c_update = false;
        {
            let set = &mut self.tlb[tlb_idx][set_idx];
            for way in 0..2 {
                if set.tag[way] == tag && set.vsid[way] == vsid {
                    let pte_hi = set.pte_hi[way];
                    let pp = pte_hi & 0x3;
                    if !pte_pp_allows(sr, pp, user_mode, kind) {
                        return Translation::ProtectionFault;
                    }
                    if kind == AccessKind::Write && ((pte_hi >> 7) & 1) == 0 {
                        // C bit not yet set in memory PTE; fall through to update PTE in RAM.
                        set.pte_hi[way] = pte_hi | (1 << 7);
                        need_c_update = true;
                        break;
                    }
                    set.recent = way as u32;
                    let phys = set.paddr[way] | (ea & HW_PAGE_MASK);
                    let wi = ((pte_hi >> 3) & 0b1100) != 0;
                    return Translation::Mapped { phys, wi };
                }
            }
        }

        // Hashed Page Table walk (primary H=0, then secondary H=1).
        let page_index = (ea >> 12) & 0xFFFF;
        let api = (ea >> 22) & 0x3F;
        let mut hash = vsid ^ page_index;
        let mut target_pte_lo = (1u32 << 31) | (vsid << 7) | api;

        for pass in 0..2 {
            if pass == 1 {
                hash = !hash;
                target_pte_lo |= 1 << 6; // H = 1
            }

            let mut pteg_addr = ((hash << 6) & self.pagetable_mask) | self.pagetable_base;
            for _ in 0..8 {
                let (pte_lo, _) = bus.read32(pteg_addr, self.cycles);
                if pte_lo == target_pte_lo {
                    let (mut pte_hi, _) = bus.read32(pteg_addr + 4, self.cycles);
                    let pp = pte_hi & 0x3;
                    if !pte_pp_allows(sr, pp, user_mode, kind) {
                        return Translation::ProtectionFault;
                    }

                    // Update Referenced (R, bit 8) and Changed (C, bit 7) bits in memory.
                    let old_pte_hi = pte_hi;
                    pte_hi |= 1 << 8; // R = 1
                    if kind == AccessKind::Write {
                        pte_hi |= 1 << 7; // C = 1
                    }
                    if pte_hi != old_pte_hi {
                        let _ = bus.write32(pteg_addr + 4, pte_hi, self.cycles);
                    }

                    if !need_c_update {
                        let set = &mut self.tlb[tlb_idx][set_idx];
                        let victim =
                            usize::from(set.recent == 0 && set.tag[0] != TlbSet::INVALID_TAG);
                        set.recent = victim as u32;
                        set.tag[victim] = tag;
                        set.vsid[victim] = vsid;
                        set.paddr[victim] = pte_hi & !HW_PAGE_MASK;
                        set.pte_hi[victim] = pte_hi;
                    }

                    let phys = (pte_hi & !HW_PAGE_MASK) | (ea & HW_PAGE_MASK);
                    let wi = ((pte_hi >> 3) & 0b1100) != 0;
                    return Translation::Mapped { phys, wi };
                }
                pteg_addr = pteg_addr.wrapping_add(8);
            }
        }

        Translation::PageFault
    }

    /// Raises a Data Storage Interrupt (`DSI`, vector `0x0300`) with exact `DAR` and `DSISR`.
    #[inline]
    pub fn raise_dsi(&mut self, ea: u32, write: bool, protection: bool) {
        let cause = if protection { 1u32 << 27 } else { 1u32 << 30 };
        let store = if write { 1u32 << 25 } else { 0 };
        self.spr[spr::DSISR] = cause | store;
        self.spr[spr::DAR] = ea;
        self.exceptions |= exc_bits::DSI;
    }

    /// Raises an Instruction Storage Interrupt (`ISI`, vector `0x0400`) with exact `SRR1` cause bits.
    #[inline]
    pub fn raise_isi(&mut self, cause_bits: u32) {
        self.isi_cause = cause_bits;
        self.exceptions |= exc_bits::ISI;
    }

    /// Raises an Alignment exception (`0x0600`) with `DAR` set to `ea`.
    #[inline]
    pub fn raise_alignment(&mut self, ea: u32) {
        self.spr[spr::DAR] = ea;
        self.spr[spr::DSISR] = 0;
        self.exceptions |= exc_bits::ALIGNMENT;
    }

    /// Side-effect-free read-only lookup of the physical 4 KiB page currently mapped
    /// for instruction fetch at `ea_page` (via `SR` + `SDR1` Hashed Page Table in `mem1`),
    /// without mutating TLB entries or PTE `R`/`C` bits.
    #[must_use]
    pub fn peek_exec_page_phys(&self, mem1: &[u8], ea_page: u32) -> Option<u32> {
        let user_mode = (self.msr & msr_bits::PR) != 0;
        let sr = self.sr[(ea_page >> 28) as usize];
        if (sr >> 31) != 0 || ((sr >> 28) & 1) != 0 {
            return None;
        }
        let vsid = sr & 0x00FF_FFFF;
        let page_index = (ea_page >> 12) & 0xFFFF;
        let api = (ea_page >> 22) & 0x3F;
        let mut hash = vsid ^ page_index;
        let mut target_pte_lo = (1u32 << 31) | (vsid << 7) | api;

        for pass in 0..2 {
            if pass == 1 {
                hash = !hash;
                target_pte_lo |= 1 << 6;
            }
            let mut pteg_addr = ((hash << 6) & self.pagetable_mask) | self.pagetable_base;
            for _ in 0..8 {
                let p = pteg_addr as usize;
                if p + 8 > mem1.len() {
                    break;
                }
                let pte_lo = u32::from_be_bytes([mem1[p], mem1[p + 1], mem1[p + 2], mem1[p + 3]]);
                if pte_lo == target_pte_lo {
                    let pte_hi =
                        u32::from_be_bytes([mem1[p + 4], mem1[p + 5], mem1[p + 6], mem1[p + 7]]);
                    let pp = pte_hi & 0x3;
                    if !pte_pp_allows(sr, pp, user_mode, AccessKind::Execute) {
                        return None;
                    }
                    return Some(pte_hi & !HW_PAGE_MASK);
                }
                pteg_addr = pteg_addr.wrapping_add(8);
            }
        }
        None
    }

    /// Translates `ea` for data access, raising `DSI` on fault and returning `None`.
    #[inline]
    fn translate_data<B: Bus>(&mut self, bus: &mut B, ea: u32, write: bool) -> Option<(u32, bool)> {
        let kind = if write { AccessKind::Write } else { AccessKind::Read };
        match self.translate(bus, ea, kind) {
            Translation::Mapped { phys, wi } => {
                if (self.msr & (msr_bits::DR | msr_bits::PR)) == msr_bits::DR
                    && (ea & 0x8000_0000) == 0
                    && ((phys & 0xFFFF_F000) as usize) + 4096 <= MEM1_SIZE
                {
                    self.last_paged_dtlb = Some((ea & 0xFFFF_F000, phys & 0xFFFF_F000, write));
                }
                Some((phys, wi))
            }
            Translation::ProtectionFault => {
                self.raise_dsi(ea, write, true);
                None
            }
            Translation::PageFault | Translation::DirectStore | Translation::NoExecuteFault => {
                self.raise_dsi(ea, write, false);
                None
            }
        }
    }

    /// Returns `true` if `phys` falls inside the active 16 KiB Locked L1 Data Cache.
    #[inline(always)]
    const fn is_locked_l1(&self, phys: u32) -> bool {
        (self.spr[spr::HID2] & hid2_bits::LCE) != 0
            && phys >= LOCKED_L1_BASE
            && phys < LOCKED_L1_BASE + LOCKED_L1_SIZE as u32
    }

    /// Returns `true` if a data write to `phys` should route to the Write Gather Pipe.
    #[inline(always)]
    const fn is_wgp_write(&self, phys: u32) -> bool {
        if (self.spr[spr::HID2] & hid2_bits::WPE) == 0 {
            return false;
        }
        let wpar_page = Wpar(self.spr[spr::WPAR]).gb_addr() & 0xFFFF_F000;
        (phys & 0xFFFF_F000) == wpar_page
    }

    /// Appends `bytes` to the 128-byte Write Gather Pipe buffer and flushes any
    /// full 32-byte bursts to [`Bus::write_gather_pipe`].
    pub fn wgp_write<B: Bus>(&mut self, bus: &mut B, bytes: &[u8]) {
        let mut len = usize::from(self.wgp_len);
        for &b in bytes {
            if len < WGP_BUFFER_SIZE {
                self.wgp_buf[len] = b;
                len += 1;
            }
            if len >= WGP_BURST_SIZE {
                let mut burst = [0u8; WGP_BURST_SIZE];
                burst.copy_from_slice(&self.wgp_buf[..WGP_BURST_SIZE]);
                let rem = len - WGP_BURST_SIZE;
                self.wgp_buf.copy_within(WGP_BURST_SIZE..len, 0);
                len = rem;
                self.wgp_len = len as u8;
                bus.write_gather_pipe(&burst, self.cycles);
            }
        }
        self.wgp_len = len as u8;
    }

    /// Resets the Write Gather Pipe buffer (invoked on `mtspr WPAR`).
    #[inline(always)]
    pub const fn wgp_reset(&mut self) {
        self.wgp_len = 0;
    }

    /// Returns the number of bytes currently buffered in the Write Gather Pipe.
    #[inline(always)]
    #[must_use]
    pub const fn wgp_buffered_bytes(&self) -> usize {
        self.wgp_len as usize
    }

    /// Executes a Locked L1 <-> Memory DMA transfer triggered by `mtspr DMA_L`.
    pub fn execute_l1_dma<B: Bus>(&mut self, bus: &mut B) {
        let req = L1DmaRequest::from_regs(self.spr[spr::DMAU], self.spr[spr::DMAL]);
        if !req.trigger {
            return;
        }
        let total_bytes = (req.num_blocks as usize) * 32;
        let lc_idx = (req.lc_addr as usize) & (LOCKED_L1_SIZE - 1);
        let mem_off = req.mem_addr as usize;
        if lc_idx + total_bytes <= LOCKED_L1_SIZE
            && mem_off.checked_add(total_bytes).is_some_and(|e| e <= bus.mem1().len())
        {
            if req.load_to_lc {
                if bus.fastmem_locked_l1().is_some() {
                    let mut tmp = [0u8; 4096];
                    tmp[..total_bytes].copy_from_slice(&bus.mem1()[mem_off..mem_off + total_bytes]);
                    if let Some(l1_mut) = bus.fastmem_locked_l1_mut() {
                        l1_mut[lc_idx..lc_idx + total_bytes].copy_from_slice(&tmp[..total_bytes]);
                    }
                } else {
                    self.locked_l1[lc_idx..lc_idx + total_bytes]
                        .copy_from_slice(&bus.mem1()[mem_off..mem_off + total_bytes]);
                }
            } else {
                if bus.fastmem_locked_l1().is_some() {
                    let mut tmp = [0u8; 4096];
                    if let Some(l1) = bus.fastmem_locked_l1() {
                        tmp[..total_bytes].copy_from_slice(&l1[lc_idx..lc_idx + total_bytes]);
                    }
                    bus.mem1_mut()[mem_off..mem_off + total_bytes]
                        .copy_from_slice(&tmp[..total_bytes]);
                } else {
                    bus.mem1_mut()[mem_off..mem_off + total_bytes]
                        .copy_from_slice(&self.locked_l1[lc_idx..lc_idx + total_bytes]);
                }
                let phys_base = req.mem_addr & 0x01FF_FFFF;
                self.icache.invalidate_range(phys_base, total_bytes as u32);
                self.record_jit_inval_range(phys_base, total_bytes as u32);
            }
            self.spr[spr::DMAL] &= !(1 << 1);
            return;
        }
        if req.load_to_lc {
            // Memory -> Locked L1
            let mut offset = 0usize;
            while offset < total_bytes {
                let (word, cost) =
                    bus.read32(req.mem_addr.wrapping_add(offset as u32), self.cycles);
                self.pending_bus_cost = self.pending_bus_cost.saturating_add(cost);
                let lc_off = ((req.lc_addr as usize).wrapping_add(offset)) & (LOCKED_L1_SIZE - 1);
                let bytes = word.to_be_bytes();
                let l1 = if let Some(l) = bus.fastmem_locked_l1_mut() {
                    l
                } else {
                    &mut *self.locked_l1
                };
                for (i, &b) in bytes.iter().enumerate() {
                    l1[(lc_off + i) & (LOCKED_L1_SIZE - 1)] = b;
                }
                offset += 4;
            }
        } else {
            // Locked L1 -> Memory
            let mut offset = 0usize;
            while offset < total_bytes {
                let lc_off = ((req.lc_addr as usize).wrapping_add(offset)) & (LOCKED_L1_SIZE - 1);
                let word = {
                    let l1 = bus.fastmem_locked_l1().unwrap_or(&*self.locked_l1);
                    u32::from_be_bytes([
                        l1[lc_off],
                        l1[(lc_off + 1) & (LOCKED_L1_SIZE - 1)],
                        l1[(lc_off + 2) & (LOCKED_L1_SIZE - 1)],
                        l1[(lc_off + 3) & (LOCKED_L1_SIZE - 1)],
                    ])
                };
                let cost = bus.write32(req.mem_addr.wrapping_add(offset as u32), word, self.cycles);
                self.pending_bus_cost = self.pending_bus_cost.saturating_add(cost);
                offset += 4;
            }
            let phys_base = req.mem_addr & 0x01FF_FFFF;
            self.icache.invalidate_range(phys_base, total_bytes as u32);
            self.record_jit_inval_range(phys_base, total_bytes as u32);
        }
        // Clear trigger bit once transfer completes.
        self.spr[spr::DMAL] &= !(1 << 1);
    }

    /// Takes and resets the accumulated bus wait-state cost from inline JIT helpers.
    #[inline]
    pub fn take_pending_bus_cost(&mut self) -> Cost {
        core::mem::take(&mut self.pending_bus_cost)
    }

    /// Fetches a 32-bit big-endian instruction word at effective address `ea`.
    ///
    /// Returns `None` if translation raises an `ISI` exception.
    pub fn fetch_instruction<B: Bus>(&mut self, bus: &mut B, ea: u32) -> Option<u32> {
        let (phys, wi) = match self.translate(bus, ea, AccessKind::Execute) {
            Translation::Mapped { phys, wi } => (phys, wi),
            Translation::PageFault => {
                self.raise_isi(1 << 30);
                return None;
            }
            Translation::NoExecuteFault | Translation::DirectStore => {
                self.raise_isi(1 << 28);
                return None;
            }
            Translation::ProtectionFault => {
                self.raise_isi(1 << 27);
                return None;
            }
        };

        if self.is_locked_l1(phys) {
            let idx = (phys - LOCKED_L1_BASE) as usize;
            let l1 = bus.fastmem_locked_l1().unwrap_or(&*self.locked_l1);
            return Some(u32::from_be_bytes([
                l1[idx],
                l1[(idx + 1) & (LOCKED_L1_SIZE - 1)],
                l1[(idx + 2) & (LOCKED_L1_SIZE - 1)],
                l1[(idx + 3) & (LOCKED_L1_SIZE - 1)],
            ]));
        }

        let hid0 = self.spr[spr::HID0];
        if (hid0 & crate::regs::hid0_bits::ICE) != 0 && !wi && (phys as usize) < MEM1_SIZE {
            let locked = (hid0 & crate::regs::hid0_bits::ILOCK) != 0;
            let (word, cost) = self.icache.read_word(bus, phys, self.cycles, locked);
            self.pending_bus_cost = self.pending_bus_cost.saturating_add(cost);
            return Some(word);
        }

        let (word, cost) = bus.read32(phys, self.cycles);
        self.pending_bus_cost = self.pending_bus_cost.saturating_add(cost);
        Some(word)
    }

    /// Reads an 8-bit unsigned value from effective address `ea`.
    pub fn read8<B: Bus>(&mut self, bus: &mut B, ea: u32) -> Option<u8> {
        let (phys, _) = self.translate_data(bus, ea, false)?;
        if self.is_locked_l1(phys) {
            let l1 = bus.fastmem_locked_l1().unwrap_or(&*self.locked_l1);
            return Some(l1[(phys - LOCKED_L1_BASE) as usize]);
        }
        if phys as usize >= MEM1_SIZE {
            self.wait_watch.mark_mmio_read();
        }
        let (val, cost) = bus.read8(phys, self.cycles);
        self.pending_bus_cost = self.pending_bus_cost.saturating_add(cost);
        Some(val)
    }

    /// Reads a big-endian 16-bit unsigned value from effective address `ea`.
    pub fn read16<B: Bus>(&mut self, bus: &mut B, ea: u32) -> Option<u16> {
        if (ea & !HW_PAGE_MASK) != (ea.wrapping_add(1) & !HW_PAGE_MASK) {
            let b0 = self.read8(bus, ea)?;
            let b1 = self.read8(bus, ea.wrapping_add(1))?;
            return Some(u16::from_be_bytes([b0, b1]));
        }
        let (phys, _) = self.translate_data(bus, ea, false)?;
        if self.is_locked_l1(phys) {
            let idx = (phys - LOCKED_L1_BASE) as usize;
            let l1 = bus.fastmem_locked_l1().unwrap_or(&*self.locked_l1);
            return Some(u16::from_be_bytes([l1[idx], l1[(idx + 1) & (LOCKED_L1_SIZE - 1)]]));
        }
        if phys as usize >= MEM1_SIZE {
            self.wait_watch.mark_mmio_read();
        }
        let (val, cost) = bus.read16(phys, self.cycles);
        self.pending_bus_cost = self.pending_bus_cost.saturating_add(cost);
        Some(val)
    }

    /// Reads a big-endian 32-bit unsigned value from effective address `ea`.
    pub fn read32<B: Bus>(&mut self, bus: &mut B, ea: u32) -> Option<u32> {
        if (ea & !HW_PAGE_MASK) != (ea.wrapping_add(3) & !HW_PAGE_MASK) {
            let mut bytes = [0u8; 4];
            for (i, slot) in bytes.iter_mut().enumerate() {
                *slot = self.read8(bus, ea.wrapping_add(i as u32))?;
            }
            return Some(u32::from_be_bytes(bytes));
        }
        let (phys, _) = self.translate_data(bus, ea, false)?;
        if self.is_locked_l1(phys) {
            let idx = (phys - LOCKED_L1_BASE) as usize;
            let l1 = bus.fastmem_locked_l1().unwrap_or(&*self.locked_l1);
            return Some(u32::from_be_bytes([
                l1[idx],
                l1[(idx + 1) & (LOCKED_L1_SIZE - 1)],
                l1[(idx + 2) & (LOCKED_L1_SIZE - 1)],
                l1[(idx + 3) & (LOCKED_L1_SIZE - 1)],
            ]));
        }
        if phys as usize >= MEM1_SIZE {
            self.wait_watch.mark_mmio_read();
        }
        let (val, cost) = bus.read32(phys, self.cycles);
        self.pending_bus_cost = self.pending_bus_cost.saturating_add(cost);
        Some(val)
    }

    /// Reads a big-endian 64-bit unsigned value from effective address `ea`.
    pub fn read64<B: Bus>(&mut self, bus: &mut B, ea: u32) -> Option<u64> {
        if (ea & !HW_PAGE_MASK) != (ea.wrapping_add(7) & !HW_PAGE_MASK) {
            let hi = self.read32(bus, ea)?;
            let lo = self.read32(bus, ea.wrapping_add(4))?;
            return Some((u64::from(hi) << 32) | u64::from(lo));
        }
        let (phys, _) = self.translate_data(bus, ea, false)?;
        if self.is_locked_l1(phys) {
            let idx = (phys - LOCKED_L1_BASE) as usize;
            let l1 = bus.fastmem_locked_l1().unwrap_or(&*self.locked_l1);
            let mut bytes = [0u8; 8];
            for (i, slot) in bytes.iter_mut().enumerate() {
                *slot = l1[(idx + i) & (LOCKED_L1_SIZE - 1)];
            }
            return Some(u64::from_be_bytes(bytes));
        }
        if phys as usize >= MEM1_SIZE {
            self.wait_watch.mark_mmio_read();
        }
        let (val, cost) = bus.read64(phys, self.cycles);
        self.pending_bus_cost = self.pending_bus_cost.saturating_add(cost);
        Some(val)
    }

    /// Writes an 8-bit value to effective address `ea`.
    pub fn write8<B: Bus>(&mut self, bus: &mut B, ea: u32, val: u8) -> bool {
        self.wait_watch.mark_dirty();
        let Some((phys, _)) = self.translate_data(bus, ea, true) else {
            return false;
        };
        if self.is_wgp_write(phys) {
            self.wgp_write(bus, &[val]);
            return true;
        }
        if self.is_locked_l1(phys) {
            let l1 =
                if let Some(l) = bus.fastmem_locked_l1_mut() { l } else { &mut *self.locked_l1 };
            l1[(phys - LOCKED_L1_BASE) as usize] = val;
            return true;
        }
        let cost = bus.write8(phys, val, self.cycles);
        self.pending_bus_cost = self.pending_bus_cost.saturating_add(cost);
        true
    }

    /// Writes a big-endian 16-bit value to effective address `ea`.
    pub fn write16<B: Bus>(&mut self, bus: &mut B, ea: u32, val: u16) -> bool {
        self.wait_watch.mark_dirty();
        if (ea & !HW_PAGE_MASK) != (ea.wrapping_add(1) & !HW_PAGE_MASK) {
            let bytes = val.to_be_bytes();
            return self.write8(bus, ea, bytes[0])
                && self.write8(bus, ea.wrapping_add(1), bytes[1]);
        }
        let Some((phys, _)) = self.translate_data(bus, ea, true) else {
            return false;
        };
        if self.is_wgp_write(phys) {
            self.wgp_write(bus, &val.to_be_bytes());
            return true;
        }
        if self.is_locked_l1(phys) {
            let idx = (phys - LOCKED_L1_BASE) as usize;
            let bytes = val.to_be_bytes();
            let l1 =
                if let Some(l) = bus.fastmem_locked_l1_mut() { l } else { &mut *self.locked_l1 };
            l1[idx] = bytes[0];
            l1[(idx + 1) & (LOCKED_L1_SIZE - 1)] = bytes[1];
            return true;
        }
        let cost = bus.write16(phys, val, self.cycles);
        self.pending_bus_cost = self.pending_bus_cost.saturating_add(cost);
        true
    }

    /// Writes a big-endian 32-bit value to effective address `ea`.
    pub fn write32<B: Bus>(&mut self, bus: &mut B, ea: u32, val: u32) -> bool {
        self.wait_watch.mark_dirty();
        if (ea & !HW_PAGE_MASK) != (ea.wrapping_add(3) & !HW_PAGE_MASK) {
            let bytes = val.to_be_bytes();
            for (i, &b) in bytes.iter().enumerate() {
                if !self.write8(bus, ea.wrapping_add(i as u32), b) {
                    return false;
                }
            }
            return true;
        }
        let Some((phys, _)) = self.translate_data(bus, ea, true) else {
            return false;
        };
        if self.is_wgp_write(phys) {
            self.wgp_write(bus, &val.to_be_bytes());
            return true;
        }
        if self.is_locked_l1(phys) {
            let idx = (phys - LOCKED_L1_BASE) as usize;
            let l1 =
                if let Some(l) = bus.fastmem_locked_l1_mut() { l } else { &mut *self.locked_l1 };
            for (i, &b) in val.to_be_bytes().iter().enumerate() {
                l1[(idx + i) & (LOCKED_L1_SIZE - 1)] = b;
            }
            return true;
        }
        let cost = bus.write32(phys, val, self.cycles);
        self.pending_bus_cost = self.pending_bus_cost.saturating_add(cost);
        true
    }

    /// Writes a big-endian 64-bit value to effective address `ea`.
    pub fn write64<B: Bus>(&mut self, bus: &mut B, ea: u32, val: u64) -> bool {
        self.wait_watch.mark_dirty();
        if (ea & !HW_PAGE_MASK) != (ea.wrapping_add(7) & !HW_PAGE_MASK) {
            return self.write32(bus, ea, (val >> 32) as u32)
                && self.write32(bus, ea.wrapping_add(4), val as u32);
        }
        let Some((phys, _)) = self.translate_data(bus, ea, true) else {
            return false;
        };
        if self.is_wgp_write(phys) {
            self.wgp_write(bus, &val.to_be_bytes());
            return true;
        }
        if self.is_locked_l1(phys) {
            let idx = (phys - LOCKED_L1_BASE) as usize;
            let l1 =
                if let Some(l) = bus.fastmem_locked_l1_mut() { l } else { &mut *self.locked_l1 };
            for (i, &b) in val.to_be_bytes().iter().enumerate() {
                l1[(idx + i) & (LOCKED_L1_SIZE - 1)] = b;
            }
            return true;
        }
        let cost = bus.write64(phys, val, self.cycles);
        self.pending_bus_cost = self.pending_bus_cost.saturating_add(cost);
        true
    }

    /// Zeroes a 32-byte cache line at effective address `ea` (`dcbz` / `dcbz_l`).
    ///
    /// Ignores direct-store segments (`SR.T == 1`) per PowerPC PEM, raises `DSI`
    /// on page/protection fault, and writes directly to Locked L1 or `bus`.
    pub fn clear_cache_line<B: Bus>(&mut self, bus: &mut B, ea: u32) {
        self.wait_watch.mark_dirty();
        let line_ea = ea & !31;
        let phys = match self.translate(bus, line_ea, AccessKind::Write) {
            Translation::Mapped { phys, .. } => phys,
            Translation::DirectStore => return,
            Translation::ProtectionFault => {
                self.raise_dsi(line_ea, true, true);
                return;
            }
            Translation::PageFault | Translation::NoExecuteFault => {
                self.raise_dsi(line_ea, true, false);
                return;
            }
        };

        if self.is_locked_l1(phys) {
            let idx = (phys - LOCKED_L1_BASE) as usize;
            let l1 =
                if let Some(l) = bus.fastmem_locked_l1_mut() { l } else { &mut *self.locked_l1 };
            for i in 0..32 {
                l1[(idx + i) & (LOCKED_L1_SIZE - 1)] = 0;
            }
            return;
        }

        let mut total_cost: Cost = 0;
        for off in (0..32u32).step_by(4) {
            total_cost =
                total_cost.saturating_add(bus.write32(phys.wrapping_add(off), 0, self.cycles));
        }
        self.pending_bus_cost = self.pending_bus_cost.saturating_add(total_cost);
    }
}
