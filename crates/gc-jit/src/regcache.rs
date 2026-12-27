//! Dolphin `Jit64`-style basic-block GPR and FPR register cache for `x86_64`.
//!
//! - **GPR cache (7 host registers):** `Rbx`, `Rsi`, `Rdi`, `R8`, `R9`, `R10`, `R11`
//!   (leaving `Rax`/`Rcx`/`Rdx` as emitter scratch and `Rbp`/`R12`/`R13`/`R14`/`R15`
//!   pinned across blocks), with compile-time 32-bit constant propagation (`GprLoc::Imm`)
//!   and Belady furthest-next-use eviction.
//! - **FPR cache (12 host XMM registers):** `Xmm4..=Xmm15` holding full 128-bit
//!   `{ps0, ps1}` pairs (leaving `Xmm0..=Xmm3` as emitter scratch), with single-pointer
//!   batched flush at block exit and cold-stub snapshots for out-of-line slow exits.
//! - **EFLAGS preservation:** Both [`GprCache::flush_all`] and [`FprCache::flush_all`]
//!   (and [`RegFlushSnapshot::emit_flush`]) emit exclusively `mov`/`movupd` instructions,
//!   leaving `x86_64` EFLAGS 100% intact for fused `cmp` + `jcc` branch exits!

use core::mem::offset_of;

use crate::context::JitContext;
use crate::x64::{Asm, Reg, Xmm};

/// Allocatable host GPR pool (8 registers; `Rax`, `Rcx`, `Rdx` are scratch;
/// `Rbp`, `R12`, `R13`, `R14` are pinned).
pub const GPR_POOL: [Reg; 8] =
    [Reg::Rbx, Reg::Rsi, Reg::Rdi, Reg::R8, Reg::R9, Reg::R10, Reg::R11, Reg::R15];

/// Allocatable host XMM pool (12 registers; `Xmm0..=Xmm3` are scratch).
pub const FPR_POOL: [Xmm; 12] = [
    Xmm::Xmm4,
    Xmm::Xmm5,
    Xmm::Xmm6,
    Xmm::Xmm7,
    Xmm::Xmm8,
    Xmm::Xmm9,
    Xmm::Xmm10,
    Xmm::Xmm11,
    Xmm::Xmm12,
    Xmm::Xmm13,
    Xmm::Xmm14,
    Xmm::Xmm15,
];

/// Current storage location of one PowerPC GPR (`r0..=r31`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GprLoc {
    /// Clean in `Gekko::gpr[r]` (`[r12 + r*4]`).
    Mem,
    /// Known compile-time 32-bit immediate value.
    Imm { val: u32, dirty: bool },
    /// Cached in `GPR_POOL[slot]`.
    Reg { slot: u8, dirty: bool },
}

/// Current storage location of one PowerPC paired FPR (`f0..=f31`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FprLoc {
    /// Clean in `Gekko::fpr[f]` (`[fpr_ptr + f*16]`).
    Mem,
    /// Full 128-bit `{ps0, ps1}` cached in `FPR_POOL[slot]`.
    Reg { slot: u8, dirty: bool },
}

/// Lightweight snapshot of all dirty cached GPRs, dirty constant immediates,
/// dirty cached FPRs, and any deferred `FPSCR.FPRF` update at an instruction
/// boundary, used to emit cold out-of-line slow-exit flushes with zero hot-path cost.
#[derive(Clone, Debug, Default)]
pub struct RegFlushSnapshot {
    /// `(ppc_gpr, host_reg)` pairs that are dirty in host GPRs.
    pub dirty_gprs: Vec<(u8, Reg)>,
    /// `(ppc_gpr, imm_val)` pairs that are dirty compile-time constants.
    pub dirty_imms: Vec<(u8, u32)>,
    /// `(ppc_fpr, host_xmm)` pairs that are dirty in host XMMs.
    pub dirty_fprs: Vec<(u8, Xmm)>,
    /// Optional deferred `FPSCR.FPRF` source `(fpr_idx, is_ps1)` to materialize
    /// from `[fpr_ptr + fpr_idx*16 + (8 if is_ps1 else 0)]` after flushing FPRs.
    pub deferred_fprf: Option<(u8, bool)>,
}

impl RegFlushSnapshot {
    /// Emits `mov` / `movupd` stores flushing every dirty register in this snapshot
    /// back to `Gekko::gpr` and `Gekko::fpr`.
    ///
    /// Preserves `x86_64` EFLAGS and touches only `fpr_ptr_scratch` (if any FPR is dirty).
    pub fn emit_flush(&self, a: &mut Asm, fpr_ptr_scratch: Reg) {
        for &(r, host) in &self.dirty_gprs {
            a.mov32_mr(Reg::R12, i32::from(r) * 4, host);
        }
        for &(r, imm) in &self.dirty_imms {
            a.mov32_mi(Reg::R12, i32::from(r) * 4, imm);
        }
        if !self.dirty_fprs.is_empty() {
            a.mov64_rm(fpr_ptr_scratch, Reg::Rbp, offset_of!(JitContext, fpr_ptr) as i32);
            for &(f, xmm) in &self.dirty_fprs {
                a.movupd_mx(fpr_ptr_scratch, i32::from(f) * 16, xmm);
            }
        }
    }
}

/// Basic-block GPR register cache with constant propagation and base-pointer tracking.
pub struct GprCache {
    loc: [GprLoc; 32],
    host_owner: [Option<u8>; GPR_POOL.len()],
    host_locked: u8,
    /// Bitmask of GPRs statically proven to lie in a valid high MEM1 BAT region
    /// (`[0x7FFF_8000, 0x8180_8000]` or `[0xBFFF_8000, 0xC180_8000]`), so
    /// `[r13 + r + disp]` can never alias physical `0x0000_0000..0x0180_0000`.
    high_base_mask: u32,
    /// Bitmask of GPRs statically proven 4-byte aligned (clears on write).
    aligned4_base_mask: u32,
}

impl Default for GprCache {
    fn default() -> Self {
        Self::new()
    }
}

impl GprCache {
    /// Creates an empty GPR cache (all guest GPRs resident in `[r12 + r*4]`).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            loc: [GprLoc::Mem; 32],
            host_owner: [None; GPR_POOL.len()],
            host_locked: 0,
            high_base_mask: 0,
            aligned4_base_mask: 0,
        }
    }

    /// Returns `true` if `r` is proven in a high BAT MEM1 neighborhood (skip `test eax, eax; jns`).
    #[inline]
    #[must_use]
    pub const fn is_high_base(&self, r: usize) -> bool {
        (self.high_base_mask & (1u32 << r)) != 0
    }

    /// Marks `r` as a proven high BAT MEM1 base (after a successful non-faulting fastmem access).
    #[inline]
    pub fn mark_high_base(&mut self, r: usize) {
        self.high_base_mask |= 1u32 << r;
    }

    /// Returns `true` if `r` is proven 4-byte aligned (skip `test eax, 3; jne` for aligned disp).
    #[inline]
    #[must_use]
    pub const fn is_aligned4(&self, r: usize) -> bool {
        (self.aligned4_base_mask & (1u32 << r)) != 0
    }

    /// Marks `r` as proven 4-byte aligned (after a successful 4-byte aligned FP access).
    #[inline]
    pub fn mark_aligned4(&mut self, r: usize) {
        self.aligned4_base_mask |= 1u32 << r;
    }

    /// Clears base-address proof bits for `r` whenever `r` is modified.
    #[inline]
    fn clear_base_proofs(&mut self, r: usize) {
        let mask = !(1u32 << r);
        self.high_base_mask &= mask;
        self.aligned4_base_mask &= mask;
    }

    /// Returns the known constant value of `r`, if any.
    #[inline]
    #[must_use]
    pub const fn get_imm(&self, r: usize) -> Option<u32> {
        match self.loc[r] {
            GprLoc::Imm { val, .. } => Some(val),
            _ => None,
        }
    }

    /// Returns the host register currently holding `r`, if cached in a register.
    #[inline]
    #[must_use]
    pub const fn get_reg(&self, r: usize) -> Option<Reg> {
        match self.loc[r] {
            GprLoc::Reg { slot, .. } => Some(GPR_POOL[slot as usize]),
            _ => None,
        }
    }

    /// Sets `r` to a known compile-time constant `val` without emitting code.
    pub fn set_imm(&mut self, r: usize, val: u32) {
        self.clear_base_proofs(r);
        if (0x8000_0000..0x8180_0000).contains(&val) || (0xC000_0000..0xC180_0000).contains(&val) {
            self.high_base_mask |= 1u32 << r;
        }
        if (val & 3) == 0 {
            self.aligned4_base_mask |= 1u32 << r;
        }
        if let GprLoc::Reg { slot, .. } = self.loc[r] {
            self.host_owner[slot as usize] = None;
            self.host_locked &= !(1u8 << slot);
        }
        self.loc[r] = GprLoc::Imm { val, dirty: true };
    }

    /// Releases all per-instruction host locks.
    #[inline]
    pub fn unlock_all(&mut self) {
        self.host_locked = 0;
    }

    /// Reads `r` into a scratch register (`Rax`/`Rcx`/`Rdx`) without allocating
    /// a cache slot if `r` is already `Mem` or `Imm`, or copies from its cached host reg.
    pub fn load_into_scratch(&self, a: &mut Asm, dst: Reg, r: usize) {
        match self.loc[r] {
            GprLoc::Mem => a.mov32_rm(dst, Reg::R12, (r * 4) as i32),
            GprLoc::Imm { val, .. } => a.mov32_ri(dst, val),
            GprLoc::Reg { slot, .. } => a.mov32_rr(dst, GPR_POOL[slot as usize]),
        }
    }

    /// Ensures `r` is loaded into a locked host GPR and returns that register.
    pub fn lock_read(&mut self, a: &mut Asm, r: usize, next_use: &[u8; 32]) -> Reg {
        match self.loc[r] {
            GprLoc::Reg { slot, .. } => {
                self.host_locked |= 1u8 << slot;
                GPR_POOL[slot as usize]
            }
            GprLoc::Imm { val, dirty } => {
                let slot = self.alloc_slot(a, next_use);
                let host = GPR_POOL[slot as usize];
                a.mov32_ri(host, val);
                self.host_owner[slot as usize] = Some(r as u8);
                self.host_locked |= 1u8 << slot;
                self.loc[r] = GprLoc::Reg { slot, dirty };
                host
            }
            GprLoc::Mem => {
                let slot = self.alloc_slot(a, next_use);
                let host = GPR_POOL[slot as usize];
                a.mov32_rm(host, Reg::R12, (r * 4) as i32);
                self.host_owner[slot as usize] = Some(r as u8);
                self.host_locked |= 1u8 << slot;
                self.loc[r] = GprLoc::Reg { slot, dirty: false };
                host
            }
        }
    }

    /// Ensures `r` is loaded into a locked host GPR marked dirty (for in-place read-modify-write).
    pub fn lock_read_write(&mut self, a: &mut Asm, r: usize, next_use: &[u8; 32]) -> Reg {
        self.clear_base_proofs(r);
        let reg = self.lock_read(a, r, next_use);
        if let GprLoc::Reg { slot, .. } = self.loc[r] {
            self.loc[r] = GprLoc::Reg { slot, dirty: true };
        }
        reg
    }

    /// Assigns a locked host GPR for overwriting `r` (without loading from `[r12 + r*4]`).
    pub fn lock_write(&mut self, a: &mut Asm, r: usize, next_use: &[u8; 32]) -> Reg {
        self.clear_base_proofs(r);
        if let GprLoc::Reg { slot, .. } = self.loc[r] {
            self.host_locked |= 1u8 << slot;
            self.loc[r] = GprLoc::Reg { slot, dirty: true };
            return GPR_POOL[slot as usize];
        }
        let slot = self.alloc_slot(a, next_use);
        let host = GPR_POOL[slot as usize];
        self.host_owner[slot as usize] = Some(r as u8);
        self.host_locked |= 1u8 << slot;
        self.loc[r] = GprLoc::Reg { slot, dirty: true };
        host
    }

    /// Allocates and locks a host GPR slot for a faultable write (such as a hardware
    /// fastmem load `movbe host, [r13 + rax]`) WITHOUT marking `r` dirty yet so a
    /// `RegFlushSnapshot` captured immediately after preserves `r`'s exact pre-instruction
    /// state if the load faults. Follow with [`Self::commit_faultable_write`] after the
    /// faulting instruction succeeds.
    pub fn prepare_faultable_write(
        &mut self,
        a: &mut Asm,
        r: usize,
        next_use: &[u8; 32],
    ) -> (u8, Reg) {
        if let GprLoc::Reg { slot, .. } = self.loc[r] {
            self.host_locked |= 1u8 << slot;
            return (slot, GPR_POOL[slot as usize]);
        }
        let slot = self.alloc_slot(a, next_use);
        self.host_locked |= 1u8 << slot;
        (slot, GPR_POOL[slot as usize])
    }

    /// Commits a slot previously reserved by [`Self::prepare_faultable_write`] as holding
    /// the new dirty value of `r`.
    pub fn commit_faultable_write(&mut self, r: usize, slot: u8) {
        self.clear_base_proofs(r);
        self.host_owner[slot as usize] = Some(r as u8);
        self.loc[r] = GprLoc::Reg { slot, dirty: true };
    }

    /// Writes `r` from a host register value already in `src` (e.g. `Rax`),
    /// caching it in a host GPR if it is used again later in this block, or
    /// storing directly to `[r12 + r*4]` if dead for the rest of the block.
    pub fn write_from_scratch(&mut self, a: &mut Asm, r: usize, src: Reg, next_use: &[u8; 32]) {
        self.clear_base_proofs(r);
        if let GprLoc::Reg { slot, .. } = self.loc[r] {
            let host = GPR_POOL[slot as usize];
            if host != src {
                a.mov32_rr(host, src);
            }
            self.loc[r] = GprLoc::Reg { slot, dirty: true };
            return;
        }
        if next_use[r] != 255 {
            let host = self.lock_write(a, r, next_use);
            if host != src {
                a.mov32_rr(host, src);
            }
            self.unlock_all();
        } else {
            self.loc[r] = GprLoc::Mem;
            a.mov32_mr(Reg::R12, (r * 4) as i32, src);
        }
    }

    /// Flushes all dirty GPRs and dirty immediates to `[r12 + r*4]` and resets cache state.
    ///
    /// Preserves `x86_64` EFLAGS and all scratch registers (`Rax`, `Rcx`, `Rdx`).
    pub fn flush_all(&mut self, a: &mut Asm) {
        for r in 0..32 {
            match self.loc[r] {
                GprLoc::Mem => {}
                GprLoc::Imm { val, dirty } => {
                    if dirty {
                        a.mov32_mi(Reg::R12, (r * 4) as i32, val);
                    }
                    self.loc[r] = GprLoc::Mem;
                }
                GprLoc::Reg { slot, dirty } => {
                    if dirty {
                        a.mov32_mr(Reg::R12, (r * 4) as i32, GPR_POOL[slot as usize]);
                    }
                    self.host_owner[slot as usize] = None;
                    self.loc[r] = GprLoc::Mem;
                }
            }
        }
        self.host_locked = 0;
        self.high_base_mask = 0;
        self.aligned4_base_mask = 0;
    }

    /// Records all currently dirty GPRs and immediates into `snap` without mutating cache state.
    pub fn capture_dirty(&self, snap: &mut RegFlushSnapshot) {
        for (r, &loc) in self.loc.iter().enumerate() {
            match loc {
                GprLoc::Mem => {}
                GprLoc::Imm { val, dirty } => {
                    if dirty {
                        snap.dirty_imms.push((r as u8, val));
                    }
                }
                GprLoc::Reg { slot, dirty } => {
                    if dirty {
                        snap.dirty_gprs.push((r as u8, GPR_POOL[slot as usize]));
                    }
                }
            }
        }
    }

    /// Allocates a free or Belady-evicted slot in `GPR_POOL`.
    fn alloc_slot(&mut self, a: &mut Asm, next_use: &[u8; 32]) -> u8 {
        for (slot, owner) in self.host_owner.iter().enumerate() {
            if owner.is_none() && (self.host_locked & (1u8 << slot)) == 0 {
                return slot as u8;
            }
        }

        // Evict the unlocked slot with the highest eviction score (furthest next use,
        // preferring clean registers over dirty registers just like Dolphin's ScoreRegister).
        let mut best_slot = 0usize;
        let mut best_score = -1i32;
        for (slot, owner) in self.host_owner.iter().enumerate() {
            if (self.host_locked & (1u8 << slot)) != 0 {
                continue;
            }
            let Some(guest) = *owner else {
                return slot as u8;
            };
            let dist = i32::from(next_use[guest as usize]);
            let dirty = matches!(self.loc[guest as usize], GprLoc::Reg { dirty: true, .. });
            let score = dist + if dirty { 0 } else { 32 };
            if score > best_score {
                best_score = score;
                best_slot = slot;
            }
        }

        let evicted = self.host_owner[best_slot].expect("unlocked GPR slot exists") as usize;
        if let GprLoc::Reg { dirty: true, .. } = self.loc[evicted] {
            a.mov32_mr(Reg::R12, (evicted * 4) as i32, GPR_POOL[best_slot]);
        }
        self.loc[evicted] = GprLoc::Mem;
        self.host_owner[best_slot] = None;
        best_slot as u8
    }
}

/// Basic-block 128-bit paired FPR register cache (`Xmm4..=Xmm15`).
pub struct FprCache {
    loc: [FprLoc; 32],
    host_owner: [Option<u8>; FPR_POOL.len()],
    host_locked: u16,
    /// Bitmask of FPRs statically known to hold 24-bit single-precision values in both
    /// `ps0` and `ps1` (already <= 25-bit mantissa, matching Dolphin's `fprIsSingle`).
    is_single_mask: u32,
    /// Bitmask of FPRs statically guaranteed free of `f32` subnormals in both lanes
    /// (e.g. produced by an `FPSCR.NI == 1` arithmetic op), allowing `psq_st` Type 0
    /// to elide its branchless FTZ sequence.
    no_subnormal_f32_mask: u32,
}

impl Default for FprCache {
    fn default() -> Self {
        Self::new()
    }
}

impl FprCache {
    /// Creates an empty FPR cache (all guest FPRs resident in `Gekko::fpr`).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            loc: [FprLoc::Mem; 32],
            host_owner: [None; FPR_POOL.len()],
            host_locked: 0,
            is_single_mask: 0,
            no_subnormal_f32_mask: 0,
        }
    }

    /// Returns `true` if `f` is statically known to hold single-precision values in both lanes.
    #[inline]
    #[must_use]
    pub const fn is_single(&self, f: usize) -> bool {
        (self.is_single_mask & (1u32 << f)) != 0
    }

    /// Returns `true` if `f` is statically guaranteed free of `f32` subnormals in both lanes.
    #[inline]
    #[must_use]
    pub const fn is_no_subnormal_f32(&self, f: usize) -> bool {
        (self.no_subnormal_f32_mask & (1u32 << f)) != 0
    }

    /// Marks whether `f` is statically known to hold single-precision values in both lanes
    /// (conservatively clears `no_subnormal_f32` unless [`Self::set_no_subnormal_f32`] is called).
    #[inline]
    pub fn set_is_single(&mut self, f: usize, is_single: bool) {
        if is_single {
            self.is_single_mask |= 1u32 << f;
        } else {
            self.is_single_mask &= !(1u32 << f);
        }
        self.no_subnormal_f32_mask &= !(1u32 << f);
    }

    /// Marks whether `f` is statically guaranteed free of `f32` subnormals in both lanes.
    #[inline]
    pub fn set_no_subnormal_f32(&mut self, f: usize, no_subnormal: bool) {
        if no_subnormal {
            self.no_subnormal_f32_mask |= 1u32 << f;
        } else {
            self.no_subnormal_f32_mask &= !(1u32 << f);
        }
    }

    /// Returns the cached host XMM holding `f`, if any.
    #[inline]
    #[must_use]
    pub const fn get_xmm(&self, f: usize) -> Option<Xmm> {
        match self.loc[f] {
            FprLoc::Reg { slot, .. } => Some(FPR_POOL[slot as usize]),
            FprLoc::Mem => None,
        }
    }

    /// Releases all per-instruction XMM locks.
    #[inline]
    pub fn unlock_all(&mut self) {
        self.host_locked = 0;
    }

    /// Ensures full 128-bit `fpr[f]` (`{ps0, ps1}`) is loaded into a locked XMM.
    /// Uses `ptr_scratch` (e.g. `Rdx` or `Rax`) only when loading or spilling from memory.
    pub fn lock_read(
        &mut self,
        a: &mut Asm,
        f: usize,
        next_use: &[u8; 32],
        ptr_scratch: Reg,
    ) -> Xmm {
        if let FprLoc::Reg { slot, .. } = self.loc[f] {
            self.host_locked |= 1u16 << slot;
            return FPR_POOL[slot as usize];
        }
        let slot = self.alloc_slot(a, next_use, ptr_scratch);
        let xmm = FPR_POOL[slot as usize];
        a.mov64_rm(ptr_scratch, Reg::Rbp, offset_of!(JitContext, fpr_ptr) as i32);
        a.movupd_xm(xmm, ptr_scratch, (f * 16) as i32);
        self.host_owner[slot as usize] = Some(f as u8);
        self.host_locked |= 1u16 << slot;
        self.loc[f] = FprLoc::Reg { slot, dirty: false };
        xmm
    }

    /// Ensures `fpr[f]` is loaded in a locked XMM marked dirty (use for scalar double
    /// ops that overwrite `ps0` while preserving `ps1`, or read-modify-write ops).
    pub fn lock_read_write(
        &mut self,
        a: &mut Asm,
        f: usize,
        next_use: &[u8; 32],
        ptr_scratch: Reg,
    ) -> Xmm {
        let xmm = self.lock_read(a, f, next_use, ptr_scratch);
        if let FprLoc::Reg { slot, .. } = self.loc[f] {
            self.loc[f] = FprLoc::Reg { slot, dirty: true };
        }
        xmm
    }

    /// Assigns a locked XMM for overwriting BOTH `ps0` and `ps1` of `fpr[f]` without
    /// loading from memory first.
    pub fn lock_write_both(
        &mut self,
        a: &mut Asm,
        f: usize,
        next_use: &[u8; 32],
        ptr_scratch: Reg,
    ) -> Xmm {
        if let FprLoc::Reg { slot, .. } = self.loc[f] {
            self.host_locked |= 1u16 << slot;
            self.loc[f] = FprLoc::Reg { slot, dirty: true };
            return FPR_POOL[slot as usize];
        }
        let slot = self.alloc_slot(a, next_use, ptr_scratch);
        let xmm = FPR_POOL[slot as usize];
        self.host_owner[slot as usize] = Some(f as u8);
        self.host_locked |= 1u16 << slot;
        self.loc[f] = FprLoc::Reg { slot, dirty: true };
        xmm
    }

    /// Flushes all dirty cached FPRs to `Gekko::fpr` using `ptr_scratch` (loaded once)
    /// and resets cache state. Preserves `x86_64` EFLAGS.
    pub fn flush_all(&mut self, a: &mut Asm, ptr_scratch: Reg) {
        let mut loaded_ptr = false;
        for f in 0..32 {
            if let FprLoc::Reg { slot, dirty } = self.loc[f] {
                if dirty {
                    if !loaded_ptr {
                        a.mov64_rm(ptr_scratch, Reg::Rbp, offset_of!(JitContext, fpr_ptr) as i32);
                        loaded_ptr = true;
                    }
                    a.movupd_mx(ptr_scratch, (f * 16) as i32, FPR_POOL[slot as usize]);
                }
                self.host_owner[slot as usize] = None;
                self.loc[f] = FprLoc::Mem;
            }
        }
        self.host_locked = 0;
        self.is_single_mask = 0;
        self.no_subnormal_f32_mask = 0;
    }

    /// Records all currently dirty FPRs into `snap` without mutating cache state.
    pub fn capture_dirty(&self, snap: &mut RegFlushSnapshot) {
        for (f, &loc) in self.loc.iter().enumerate() {
            if let FprLoc::Reg { slot, dirty: true } = loc {
                snap.dirty_fprs.push((f as u8, FPR_POOL[slot as usize]));
            }
        }
    }

    fn alloc_slot(&mut self, a: &mut Asm, next_use: &[u8; 32], ptr_scratch: Reg) -> u8 {
        for (slot, owner) in self.host_owner.iter().enumerate() {
            if owner.is_none() && (self.host_locked & (1u16 << slot)) == 0 {
                return slot as u8;
            }
        }

        let mut best_slot = 0usize;
        let mut best_score = -1i32;
        for (slot, owner) in self.host_owner.iter().enumerate() {
            if (self.host_locked & (1u16 << slot)) != 0 {
                continue;
            }
            let Some(guest) = *owner else {
                return slot as u8;
            };
            let dist = i32::from(next_use[guest as usize]);
            let dirty = matches!(self.loc[guest as usize], FprLoc::Reg { dirty: true, .. });
            let score = dist + if dirty { 0 } else { 32 };
            if score > best_score {
                best_score = score;
                best_slot = slot;
            }
        }

        let evicted = self.host_owner[best_slot].expect("unlocked FPR slot exists") as usize;
        if let FprLoc::Reg { dirty: true, .. } = self.loc[evicted] {
            a.mov64_rm(ptr_scratch, Reg::Rbp, offset_of!(JitContext, fpr_ptr) as i32);
            a.movupd_mx(ptr_scratch, (evicted * 16) as i32, FPR_POOL[best_slot]);
        }
        self.loc[evicted] = FprLoc::Mem;
        self.host_owner[best_slot] = None;
        best_slot as u8
    }
}
