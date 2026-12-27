//! Dolphin `JitArm64`-style basic-block GPR and FPR register cache for `AArch64`.
//!
//! - **GPR cache (17 host registers):** `X4..=X15` and `X24..=X28` hold guest
//!   `r0..=r31` with compile-time 32-bit constant propagation (`GprLoc::Imm`),
//!   base-pointer proofs, and Belady furthest-next-use eviction. `X0..=X3`,
//!   `X16`, `X17` stay emitter scratch, `X19..=X23` are pinned (`ctx`, `gpr_ptr`,
//!   `fastmem base`, `downcount`, `fpr_ptr`), `X18` is never touched (Darwin /
//!   Android shadow call stack), and `X29`/`X30` keep their AAPCS64 roles.
//! - **FPR cache (24 host V-registers):** `V8..=V31` hold full 128-bit
//!   `{ps0, ps1}` pairs (`V0..=V7` are emitter scratch). The entry trampoline
//!   saves the callee-saved low halves `d8..=d15`.
//! - **NZCV preservation:** every flush emits only `str`/`movz`/`movk`, so host
//!   condition flags stay intact for fused `cmp` + `b.cond` branch exits.

use crate::a64::{Asm64, Reg64, VReg};

/// Pinned `&mut JitContext`.
pub const R_CTX: Reg64 = Reg64::X19;
/// Pinned `Gekko::gpr` pointer.
pub const R_GPR: Reg64 = Reg64::X20;
/// Pinned fastmem base (4 GiB arena or canonical `mem1_ptr`).
pub const R_MEM: Reg64 = Reg64::X21;
/// Pinned signed downcount (`limit - cycles`).
pub const R_DC: Reg64 = Reg64::X22;
/// Pinned `Gekko::fpr` pointer.
pub const R_FPR: Reg64 = Reg64::X23;
/// Scratch register reserved for materializing flush immediates.
pub const R_FLUSH_TMP: Reg64 = Reg64::X17;

/// Allocatable host GPR pool.
pub const GPR_POOL: [Reg64; 17] = [
    Reg64::X4,
    Reg64::X5,
    Reg64::X6,
    Reg64::X7,
    Reg64::X8,
    Reg64::X9,
    Reg64::X10,
    Reg64::X11,
    Reg64::X12,
    Reg64::X13,
    Reg64::X14,
    Reg64::X15,
    Reg64::X24,
    Reg64::X25,
    Reg64::X26,
    Reg64::X27,
    Reg64::X28,
];

/// Caller-saved members of [`GPR_POOL`] that must be preserved around C calls.
pub const GPR_POOL_CALLER_SAVED: [Reg64; 12] = [
    Reg64::X4,
    Reg64::X5,
    Reg64::X6,
    Reg64::X7,
    Reg64::X8,
    Reg64::X9,
    Reg64::X10,
    Reg64::X11,
    Reg64::X12,
    Reg64::X13,
    Reg64::X14,
    Reg64::X15,
];

/// Allocatable host V-register pool.
pub const FPR_POOL: [VReg; 24] = [
    VReg::V8,
    VReg::V9,
    VReg::V10,
    VReg::V11,
    VReg::V12,
    VReg::V13,
    VReg::V14,
    VReg::V15,
    VReg::V16,
    VReg::V17,
    VReg::V18,
    VReg::V19,
    VReg::V20,
    VReg::V21,
    VReg::V22,
    VReg::V23,
    VReg::V24,
    VReg::V25,
    VReg::V26,
    VReg::V27,
    VReg::V28,
    VReg::V29,
    VReg::V30,
    VReg::V31,
];

/// Current storage location of one PowerPC GPR (`r0..=r31`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GprLoc {
    /// Clean in `Gekko::gpr[r]` (`[x20 + r*4]`).
    Mem,
    /// Known compile-time 32-bit immediate value.
    Imm { val: u32, dirty: bool },
    /// Cached in `GPR_POOL[slot]`.
    Reg { slot: u8, dirty: bool },
}

/// Current storage location of one PowerPC paired FPR (`f0..=f31`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FprLoc {
    /// Clean in `Gekko::fpr[f]` (`[x23 + f*16]`).
    Mem,
    /// Full 128-bit `{ps0, ps1}` cached in `FPR_POOL[slot]`.
    Reg { slot: u8, dirty: bool },
}

/// Snapshot of all dirty cached registers at an instruction boundary, used to emit
/// cold out-of-line slow-exit flushes with zero hot-path cost.
#[derive(Clone, Debug, Default)]
pub struct RegFlushSnapshot {
    /// `(ppc_gpr, host_reg)` pairs that are dirty in host GPRs.
    pub dirty_gprs: Vec<(u8, Reg64)>,
    /// `(ppc_gpr, imm_val)` pairs that are dirty compile-time constants.
    pub dirty_imms: Vec<(u8, u32)>,
    /// `(ppc_fpr, host_vreg)` pairs that are dirty in host V-registers.
    pub dirty_fprs: Vec<(u8, VReg)>,
    /// Optional deferred `FPSCR.FPRF` source `(fpr_idx, is_ps1)`.
    pub deferred_fprf: Option<(u8, bool)>,
}

impl RegFlushSnapshot {
    /// Emits stores flushing every dirty register in this snapshot (clobbers only
    /// [`R_FLUSH_TMP`]; preserves NZCV).
    pub fn emit_flush(&self, a: &mut Asm64) {
        for &(r, host) in &self.dirty_gprs {
            a.str32(host, R_GPR, u32::from(r) * 4);
        }
        for &(r, imm) in &self.dirty_imms {
            emit_store_imm(a, r, imm);
        }
        for &(f, v) in &self.dirty_fprs {
            a.str_q(v, R_FPR, u32::from(f) * 16);
        }
    }
}

fn emit_store_imm(a: &mut Asm64, r: u8, imm: u32) {
    if imm == 0 {
        a.str32(Reg64::ZR, R_GPR, u32::from(r) * 4);
    } else {
        a.mov_imm32(R_FLUSH_TMP, imm);
        a.str32(R_FLUSH_TMP, R_GPR, u32::from(r) * 4);
    }
}

/// Basic-block GPR register cache with constant propagation and base-pointer tracking.
pub struct GprCache {
    loc: [GprLoc; 32],
    host_owner: [Option<u8>; GPR_POOL.len()],
    host_locked: u32,
    high_base_mask: u32,
    aligned4_base_mask: u32,
}

impl Default for GprCache {
    fn default() -> Self {
        Self::new()
    }
}

impl GprCache {
    /// Creates an empty GPR cache (all guest GPRs resident in `[x20 + r*4]`).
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

    /// Returns `true` if `r` is proven to lie in a high BAT MEM1 neighborhood.
    #[inline]
    #[must_use]
    pub const fn is_high_base(&self, r: usize) -> bool {
        (self.high_base_mask & (1u32 << r)) != 0
    }

    /// Marks `r` as a proven high BAT MEM1 base.
    #[inline]
    pub fn mark_high_base(&mut self, r: usize) {
        self.high_base_mask |= 1u32 << r;
    }

    /// Returns `true` if `r` is proven 4-byte aligned.
    #[inline]
    #[must_use]
    pub const fn is_aligned4(&self, r: usize) -> bool {
        (self.aligned4_base_mask & (1u32 << r)) != 0
    }

    /// Marks `r` as proven 4-byte aligned.
    #[inline]
    pub fn mark_aligned4(&mut self, r: usize) {
        self.aligned4_base_mask |= 1u32 << r;
    }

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
    pub const fn get_reg(&self, r: usize) -> Option<Reg64> {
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
            self.host_locked &= !(1u32 << slot);
        }
        self.loc[r] = GprLoc::Imm { val, dirty: true };
    }

    /// Releases all per-instruction host locks.
    #[inline]
    pub fn unlock_all(&mut self) {
        self.host_locked = 0;
    }

    /// Reads `r` into a scratch register without allocating a cache slot.
    pub fn load_into_scratch(&self, a: &mut Asm64, dst: Reg64, r: usize) {
        match self.loc[r] {
            GprLoc::Mem => a.ldr32(dst, R_GPR, (r * 4) as u32),
            GprLoc::Imm { val, .. } => a.mov_imm32(dst, val),
            GprLoc::Reg { slot, .. } => {
                let host = GPR_POOL[slot as usize];
                if host != dst {
                    a.mov32(dst, host);
                }
            }
        }
    }

    /// Returns a register holding `r` for reading: the cached host register if
    /// present, `wzr` for constant 0, or `scratch` loaded with the value.
    pub fn read_or_scratch(&self, a: &mut Asm64, r: usize, scratch: Reg64) -> Reg64 {
        match self.loc[r] {
            GprLoc::Reg { slot, .. } => GPR_POOL[slot as usize],
            GprLoc::Imm { val: 0, .. } => Reg64::ZR,
            _ => {
                self.load_into_scratch(a, scratch, r);
                scratch
            }
        }
    }

    /// Ensures `r` is loaded into a locked host GPR and returns that register.
    pub fn lock_read(&mut self, a: &mut Asm64, r: usize, next_use: &[u8; 32]) -> Reg64 {
        match self.loc[r] {
            GprLoc::Reg { slot, .. } => {
                self.host_locked |= 1u32 << slot;
                GPR_POOL[slot as usize]
            }
            GprLoc::Imm { val, dirty } => {
                let slot = self.alloc_slot(a, next_use);
                let host = GPR_POOL[slot as usize];
                a.mov_imm32(host, val);
                self.host_owner[slot as usize] = Some(r as u8);
                self.host_locked |= 1u32 << slot;
                self.loc[r] = GprLoc::Reg { slot, dirty };
                host
            }
            GprLoc::Mem => {
                let slot = self.alloc_slot(a, next_use);
                let host = GPR_POOL[slot as usize];
                a.ldr32(host, R_GPR, (r * 4) as u32);
                self.host_owner[slot as usize] = Some(r as u8);
                self.host_locked |= 1u32 << slot;
                self.loc[r] = GprLoc::Reg { slot, dirty: false };
                host
            }
        }
    }

    /// Ensures `r` is loaded into a locked host GPR marked dirty.
    pub fn lock_read_write(&mut self, a: &mut Asm64, r: usize, next_use: &[u8; 32]) -> Reg64 {
        self.clear_base_proofs(r);
        let reg = self.lock_read(a, r, next_use);
        if let GprLoc::Reg { slot, .. } = self.loc[r] {
            self.loc[r] = GprLoc::Reg { slot, dirty: true };
        }
        reg
    }

    /// Assigns a locked host GPR for overwriting `r` (without loading it).
    pub fn lock_write(&mut self, a: &mut Asm64, r: usize, next_use: &[u8; 32]) -> Reg64 {
        self.clear_base_proofs(r);
        if let GprLoc::Reg { slot, .. } = self.loc[r] {
            self.host_locked |= 1u32 << slot;
            self.loc[r] = GprLoc::Reg { slot, dirty: true };
            return GPR_POOL[slot as usize];
        }
        let slot = self.alloc_slot(a, next_use);
        let host = GPR_POOL[slot as usize];
        self.host_owner[slot as usize] = Some(r as u8);
        self.host_locked |= 1u32 << slot;
        self.loc[r] = GprLoc::Reg { slot, dirty: true };
        host
    }

    /// Reserves and locks a host slot for a faultable write to `r` WITHOUT marking
    /// `r` dirty, so a snapshot captured right after preserves `r`'s old state.
    pub fn prepare_faultable_write(
        &mut self,
        a: &mut Asm64,
        r: usize,
        next_use: &[u8; 32],
    ) -> (u8, Reg64) {
        if let GprLoc::Reg { slot, .. } = self.loc[r] {
            self.host_locked |= 1u32 << slot;
            return (slot, GPR_POOL[slot as usize]);
        }
        let slot = self.alloc_slot(a, next_use);
        self.host_locked |= 1u32 << slot;
        (slot, GPR_POOL[slot as usize])
    }

    /// Commits a slot reserved by [`Self::prepare_faultable_write`] as the new dirty `r`.
    pub fn commit_faultable_write(&mut self, r: usize, slot: u8) {
        self.clear_base_proofs(r);
        if let GprLoc::Reg { slot: old, .. } = self.loc[r]
            && old != slot
        {
            self.host_owner[old as usize] = None;
        }
        self.host_owner[slot as usize] = Some(r as u8);
        self.loc[r] = GprLoc::Reg { slot, dirty: true };
    }

    /// Writes `r` from a scratch register value already in `src`, caching it if it
    /// is used again later in this block, or storing it to memory if dead.
    pub fn write_from_scratch(&mut self, a: &mut Asm64, r: usize, src: Reg64, next_use: &[u8; 32]) {
        self.clear_base_proofs(r);
        if let GprLoc::Reg { slot, .. } = self.loc[r] {
            let host = GPR_POOL[slot as usize];
            if host != src {
                a.mov32(host, src);
            }
            self.loc[r] = GprLoc::Reg { slot, dirty: true };
            return;
        }
        if next_use[r] != 255 {
            let saved_locks = self.host_locked;
            let host = self.lock_write(a, r, next_use);
            if host != src {
                a.mov32(host, src);
            }
            self.host_locked = saved_locks;
        } else {
            self.loc[r] = GprLoc::Mem;
            a.str32(src, R_GPR, (r * 4) as u32);
        }
    }

    /// Flushes all dirty GPRs and immediates to memory and resets cache state
    /// (clobbers only [`R_FLUSH_TMP`]; preserves NZCV).
    pub fn flush_all(&mut self, a: &mut Asm64) {
        for r in 0..32 {
            match self.loc[r] {
                GprLoc::Mem => {}
                GprLoc::Imm { val, dirty } => {
                    if dirty {
                        emit_store_imm(a, r as u8, val);
                    }
                    self.loc[r] = GprLoc::Mem;
                }
                GprLoc::Reg { slot, dirty } => {
                    if dirty {
                        a.str32(GPR_POOL[slot as usize], R_GPR, (r * 4) as u32);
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

    /// Records all currently dirty GPRs and immediates into `snap`.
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

    fn alloc_slot(&mut self, a: &mut Asm64, next_use: &[u8; 32]) -> u8 {
        // Prefer callee-saved slots last so caller-saved spills around C calls stay small?
        // Prefer free slots in pool order.
        for (slot, owner) in self.host_owner.iter().enumerate() {
            if owner.is_none() && (self.host_locked & (1u32 << slot)) == 0 {
                return slot as u8;
            }
        }
        let mut best_slot = usize::MAX;
        let mut best_score = -1i32;
        for (slot, owner) in self.host_owner.iter().enumerate() {
            if (self.host_locked & (1u32 << slot)) != 0 {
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
        assert!(best_slot != usize::MAX, "all AArch64 GPR cache slots locked");
        let evicted = self.host_owner[best_slot].expect("unlocked GPR slot exists") as usize;
        if let GprLoc::Reg { dirty: true, .. } = self.loc[evicted] {
            a.str32(GPR_POOL[best_slot], R_GPR, (evicted * 4) as u32);
        }
        self.loc[evicted] = GprLoc::Mem;
        self.host_owner[best_slot] = None;
        best_slot as u8
    }
}

/// Basic-block 128-bit paired FPR register cache (`V8..=V31`).
pub struct FprCache {
    loc: [FprLoc; 32],
    host_owner: [Option<u8>; FPR_POOL.len()],
    host_locked: u32,
    is_single_mask: u32,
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

    /// Marks whether `f` holds single-precision values in both lanes (clears
    /// `no_subnormal_f32`).
    #[inline]
    pub fn set_is_single(&mut self, f: usize, is_single: bool) {
        if is_single {
            self.is_single_mask |= 1u32 << f;
        } else {
            self.is_single_mask &= !(1u32 << f);
        }
        self.no_subnormal_f32_mask &= !(1u32 << f);
    }

    /// Marks whether `f` is free of `f32` subnormals in both lanes.
    #[inline]
    pub fn set_no_subnormal_f32(&mut self, f: usize, no_subnormal: bool) {
        if no_subnormal {
            self.no_subnormal_f32_mask |= 1u32 << f;
        } else {
            self.no_subnormal_f32_mask &= !(1u32 << f);
        }
    }

    /// Returns the cached host V-register holding `f`, if any.
    #[inline]
    #[must_use]
    pub const fn get_vreg(&self, f: usize) -> Option<VReg> {
        match self.loc[f] {
            FprLoc::Reg { slot, .. } => Some(FPR_POOL[slot as usize]),
            FprLoc::Mem => None,
        }
    }

    /// Releases all per-instruction V-register locks.
    #[inline]
    pub fn unlock_all(&mut self) {
        self.host_locked = 0;
    }

    /// Ensures full 128-bit `fpr[f]` is loaded into a locked V-register.
    pub fn lock_read(&mut self, a: &mut Asm64, f: usize, next_use: &[u8; 32]) -> VReg {
        if let FprLoc::Reg { slot, .. } = self.loc[f] {
            self.host_locked |= 1u32 << slot;
            return FPR_POOL[slot as usize];
        }
        let slot = self.alloc_slot(a, next_use);
        let v = FPR_POOL[slot as usize];
        a.ldr_q(v, R_FPR, (f * 16) as u32);
        self.host_owner[slot as usize] = Some(f as u8);
        self.host_locked |= 1u32 << slot;
        self.loc[f] = FprLoc::Reg { slot, dirty: false };
        v
    }

    /// Ensures `fpr[f]` is loaded in a locked V-register marked dirty.
    pub fn lock_read_write(&mut self, a: &mut Asm64, f: usize, next_use: &[u8; 32]) -> VReg {
        let v = self.lock_read(a, f, next_use);
        if let FprLoc::Reg { slot, .. } = self.loc[f] {
            self.loc[f] = FprLoc::Reg { slot, dirty: true };
        }
        v
    }

    /// Assigns a locked V-register for overwriting BOTH lanes of `fpr[f]`.
    pub fn lock_write_both(&mut self, a: &mut Asm64, f: usize, next_use: &[u8; 32]) -> VReg {
        if let FprLoc::Reg { slot, .. } = self.loc[f] {
            self.host_locked |= 1u32 << slot;
            self.loc[f] = FprLoc::Reg { slot, dirty: true };
            return FPR_POOL[slot as usize];
        }
        let slot = self.alloc_slot(a, next_use);
        let v = FPR_POOL[slot as usize];
        self.host_owner[slot as usize] = Some(f as u8);
        self.host_locked |= 1u32 << slot;
        self.loc[f] = FprLoc::Reg { slot, dirty: true };
        v
    }

    /// Flushes all dirty cached FPRs to `Gekko::fpr` and resets cache state.
    pub fn flush_all(&mut self, a: &mut Asm64) {
        for f in 0..32 {
            if let FprLoc::Reg { slot, dirty } = self.loc[f] {
                if dirty {
                    a.str_q(FPR_POOL[slot as usize], R_FPR, (f * 16) as u32);
                }
                self.host_owner[slot as usize] = None;
                self.loc[f] = FprLoc::Mem;
            }
        }
        self.host_locked = 0;
        self.is_single_mask = 0;
        self.no_subnormal_f32_mask = 0;
    }

    /// Records all currently dirty FPRs into `snap`.
    pub fn capture_dirty(&self, snap: &mut RegFlushSnapshot) {
        for (f, &loc) in self.loc.iter().enumerate() {
            if let FprLoc::Reg { slot, dirty: true } = loc {
                snap.dirty_fprs.push((f as u8, FPR_POOL[slot as usize]));
            }
        }
    }

    fn alloc_slot(&mut self, a: &mut Asm64, next_use: &[u8; 32]) -> u8 {
        for (slot, owner) in self.host_owner.iter().enumerate() {
            if owner.is_none() && (self.host_locked & (1u32 << slot)) == 0 {
                return slot as u8;
            }
        }

        let mut best_slot = usize::MAX;
        let mut best_score = -1i32;
        for (slot, owner) in self.host_owner.iter().enumerate() {
            if (self.host_locked & (1u32 << slot)) != 0 {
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
        assert!(best_slot != usize::MAX, "all AArch64 FPR cache slots locked");
        let evicted = self.host_owner[best_slot].expect("unlocked FPR slot exists") as usize;
        if let FprLoc::Reg { dirty: true, .. } = self.loc[evicted] {
            a.str_q(FPR_POOL[best_slot], R_FPR, (evicted * 16) as u32);
        }
        self.loc[evicted] = FprLoc::Mem;
        self.host_owner[best_slot] = None;
        best_slot as u8
    }
}
