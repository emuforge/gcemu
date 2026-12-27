//! Side-effect-free idle wait-loop detection and O(1) cycle fast-forwarding.
//!
//! GameCube titles and OS routines spend significant time in short polling
//! loops waiting for:
//! - an external or Decrementer interrupt (`b .` or polling a RAM flag), or
//! - a Timebase (`mftb`) / Decrementer (`mfdec`) target timestamp.
//!
//! When a backward branch closes a short, side-effect-free loop with unchanged
//! architectural state (or a recognized monotonic `mftb` delay loop), the
//! execution loop advances `cycles` in O(1) up to just before the earliest
//! wake event (`min(deadline, dec_fire_cycle, mftb_target)`), then runs the
//! final iteration normally so every register and CR bit matches single-stepping
//! bit-for-bit.

use gc_types::{Cycle, TIMER_RATIO};

use crate::decode;

/// Maximum instruction count in a tracked wait-loop body.
const MAX_LOOP_INSTS: usize = 16;

/// Diagnostics counters for wait-loop fast-forwarding (not savestate).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WaitStats {
    /// Number of O(1) fast-forward jumps performed.
    pub skips: u64,
    /// Total Gekko cycles skipped in O(1).
    pub cycles_skipped: u64,
}

/// Result of inspecting a closed backward-branch loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaitAction {
    /// Loop cannot be fast-forwarded safely; continue normal execution.
    None,
    /// Fast-forward `cycles` by this exact amount (leaving final iteration(s)
    /// to execute normally).
    Advance(u64),
}

/// Non-serialized runtime detector for tight side-effect-free polling loops.
#[derive(Clone, Debug)]
pub struct WaitWatch {
    /// Whether O(1) wait-loop fast-forwarding is enabled.
    pub enabled: bool,
    /// Target PC of the candidate loop (start of the loop body).
    anchor_pc: u32,
    /// Whether we have recorded a clean snapshot at `anchor_pc`.
    anchored: bool,
    /// Cycle count at the start of the current iteration.
    anchor_cycles: Cycle,
    /// Snapshot of GPRs at `anchor_pc` to prove unchanged state.
    snap_gpr: [u32; 32],
    /// Snapshot of CR at `anchor_pc`.
    snap_cr: u32,
    /// Snapshot of XER at `anchor_pc`.
    snap_xer: u32,
    /// Snapshot of FPSCR at `anchor_pc`.
    snap_fpscr: u32,
    /// Snapshot of LR and CTR at `anchor_pc`.
    snap_lr: u32,
    snap_ctr: u32,
    /// True if any side effect occurred since `anchor_pc` (store, `mtspr`,
    /// `mtmsr`, exception, cache op, etc.).
    dirty: bool,
    /// True if any MMIO/EFB/non-MEM1 read occurred since `anchor_pc`.
    read_mmio: bool,
    /// True if `mftb` or `mfspr DEC` was executed since `anchor_pc`.
    read_timer: bool,
    /// Captured instructions executed during this iteration (up to `MAX_LOOP_INSTS`).
    insts: [u32; MAX_LOOP_INSTS],
    /// Number of instructions captured since `anchor_pc`.
    inst_len: usize,
    /// Fast-forward telemetry.
    pub stats: WaitStats,
}

impl Default for WaitWatch {
    fn default() -> Self {
        Self::new(true)
    }
}

impl WaitWatch {
    /// Creates a new wait-loop detector.
    #[must_use]
    pub const fn new(enabled: bool) -> Self {
        Self {
            enabled,
            anchor_pc: 0,
            anchored: false,
            anchor_cycles: 0,
            snap_gpr: [0; 32],
            snap_cr: 0,
            snap_xer: 0,
            snap_fpscr: 0,
            snap_lr: 0,
            snap_ctr: 0,
            dirty: false,
            read_mmio: false,
            read_timer: false,
            insts: [0; MAX_LOOP_INSTS],
            inst_len: 0,
            stats: WaitStats { skips: 0, cycles_skipped: 0 },
        }
    }

    /// Clears loop tracking state (called on reset, state load, or exceptions).
    #[inline(always)]
    pub const fn reset(&mut self) {
        self.anchored = false;
        self.dirty = true;
        self.read_mmio = false;
        self.read_timer = false;
        self.inst_len = 0;
    }

    /// Marks the current iteration dirty (store, `mtspr`, `mtmsr`, exception, etc.).
    #[inline(always)]
    pub const fn mark_dirty(&mut self) {
        self.dirty = true;
    }

    /// Marks that an MMIO or EFB read occurred during the current iteration.
    #[inline(always)]
    pub const fn mark_mmio_read(&mut self) {
        self.read_mmio = true;
    }

    /// Marks that `mftb` or `mfspr DEC` was executed during the current iteration.
    #[inline(always)]
    pub const fn mark_timer_read(&mut self) {
        self.read_timer = true;
    }

    /// Records an executed instruction while tracking a loop candidate.
    #[inline(always)]
    pub const fn record_inst(&mut self, inst: u32) {
        if self.anchored {
            if self.inst_len < MAX_LOOP_INSTS {
                self.insts[self.inst_len] = inst;
                self.inst_len += 1;
            } else {
                self.dirty = true;
            }
        }
    }

    /// Called whenever a taken backward branch lands at `target_pc <= branch_pc`.
    ///
    /// Returns [`WaitAction::Advance`] when the completed iteration is proven
    /// side-effect-free and repeatable until `limit`.
    #[allow(clippy::too_many_arguments)]
    pub fn on_backward_branch(
        &mut self,
        target_pc: u32,
        branch_pc: u32,
        now: Cycle,
        limit: Cycle,
        gpr: &[u32; 32],
        cr: u32,
        xer: u32,
        fpscr: u32,
        lr: u32,
        ctr: u32,
        tb_now: u64,
    ) -> WaitAction {
        if !self.enabled || branch_pc.wrapping_sub(target_pc) > (MAX_LOOP_INSTS as u32 * 4) {
            self.reset();
            return WaitAction::None;
        }

        // Fast-path self-branch (`b .`, `0x4800_0000` without LK): unconditionally idle
        // until the next interrupt/event deadline.
        if target_pc == branch_pc
            && self.anchored
            && self.anchor_pc == target_pc
            && !self.dirty
            && self.inst_len == 1
        {
            let loop_cycles = now.saturating_sub(self.anchor_cycles);
            if loop_cycles > 0 && limit > now + loop_cycles {
                let rounds = (limit - now - 1) / loop_cycles;
                if rounds > 0 {
                    let advance = rounds * loop_cycles;
                    self.anchor_cycles = now + advance;
                    self.inst_len = 0;
                    self.stats.skips += 1;
                    self.stats.cycles_skipped += advance;
                    return WaitAction::Advance(advance);
                }
            }
        }

        if self.anchored && self.anchor_pc == target_pc && !self.dirty && !self.read_mmio {
            let loop_cycles = now.saturating_sub(self.anchor_cycles);
            if loop_cycles > 0 && limit > now + loop_cycles {
                // Case 1: Identical-state RAM/register polling loop (no timer reads).
                if !self.read_timer
                    && self.snap_gpr == *gpr
                    && self.snap_cr == cr
                    && self.snap_xer == xer
                    && self.snap_fpscr == fpscr
                    && self.snap_lr == lr
                    && self.snap_ctr == ctr
                {
                    let rounds = (limit - now - 1) / loop_cycles;
                    if rounds > 0 {
                        let advance = rounds * loop_cycles;
                        self.anchor_cycles = now + advance;
                        self.inst_len = 0;
                        self.stats.skips += 1;
                        self.stats.cycles_skipped += advance;
                        return WaitAction::Advance(advance);
                    }
                }

                // Case 2: Monotonic `mftb` delay loop (`while ((mftb() - start) < ticks)` or
                // `while (mftb() < end)`). Compute the exact target cycle so we land 1 tick
                // early and let normal execution complete the final iteration bit-for-bit.
                if self.read_timer
                    && let Some(target_cycle) =
                        detect_mftb_target(&self.insts[..self.inst_len], gpr, now, tb_now)
                {
                    let capped = limit.min(target_cycle);
                    if capped > now + loop_cycles {
                        let rounds = (capped - now - 1) / loop_cycles;
                        if rounds > 0 {
                            let advance = rounds * loop_cycles;
                            self.anchor_cycles = now + advance;
                            self.inst_len = 0;
                            self.stats.skips += 1;
                            self.stats.cycles_skipped += advance;
                            return WaitAction::Advance(advance);
                        }
                    }
                }
            }
        }

        // Start (or restart) an anchor at `target_pc`.
        self.anchor_pc = target_pc;
        self.anchored = true;
        self.anchor_cycles = now;
        self.snap_gpr = *gpr;
        self.snap_cr = cr;
        self.snap_xer = xer;
        self.snap_fpscr = fpscr;
        self.snap_lr = lr;
        self.snap_ctr = ctr;
        self.dirty = false;
        self.read_mmio = false;
        self.read_timer = false;
        self.inst_len = 0;
        WaitAction::None
    }
}

/// Recognizes standard Gekko 3- or 4-instruction `mftb` polling loops and
/// returns the earliest Gekko cycle at which the loop exit condition becomes true.
///
/// Supported patterns (all side-effect-free):
/// 1. 4-instruction elapsed-time loop:
///    - `mftb rCur` (TBR 268 = TBL)
///    - `subf rDiff, rStart, rCur` (`rDiff = rCur - rStart`, `rStart != rCur`, `rStart != rDiff`)
///    - `cmplw crf, rDiff, rLim` or `cmplwi crf, rDiff, uimm`
///    - `blt crf, loop` or `ble crf, loop`
/// 2. 3-instruction absolute-target loop:
///    - `mftb rCur` (TBR 268 = TBL)
///    - `cmplw crf, rCur, rEnd` or `cmplwi crf, rCur, uimm`
///    - `blt crf, loop` or `ble crf, loop`
fn detect_mftb_target(insts: &[u32], gpr: &[u32; 32], now: Cycle, tb_now: u64) -> Option<Cycle> {
    if insts.len() != 3 && insts.len() != 4 {
        return None;
    }

    // Instruction 0: `mftb rCur` (opcd=31, subop10=371, tbr=268 = TBL).
    let i0 = insts[0];
    if decode::opcd(i0) != 31 || decode::subop10(i0) != 371 || decode::spr_index(i0) != 268 {
        return None;
    }
    let r_cur = decode::rd(i0);
    let cur_tbl = tb_now as u32;

    let (val_reg, current_val, cmp_inst, br_inst) = if insts.len() == 4 {
        // Instruction 1: `subf rDiff, rStart, rCur` (opcd=31, subop10=40, OE=0).
        let i1 = insts[1];
        if decode::opcd(i1) != 31 || decode::subop10(i1) != 40 || decode::rb(i1) != r_cur {
            return None;
        }
        let r_diff = decode::rd(i1);
        let r_start = decode::ra(i1);
        if r_start == r_cur || r_start == r_diff {
            return None;
        }
        let elapsed = cur_tbl.wrapping_sub(gpr[r_start]);
        (r_diff, elapsed, insts[2], insts[3])
    } else {
        (r_cur, cur_tbl, insts[1], insts[2])
    };

    // Compare instruction: `cmplw crf, val_reg, rLim` or `cmplwi crf, val_reg, uimm`.
    let (crf, limit_val) = match decode::opcd(cmp_inst) {
        10 => {
            // cmpli
            if decode::ra(cmp_inst) != val_reg {
                return None;
            }
            (decode::crfd(cmp_inst), decode::uimm16(cmp_inst))
        }
        31 if decode::subop10(cmp_inst) == 32 => {
            // cmpl
            if decode::ra(cmp_inst) != val_reg {
                return None;
            }
            let r_lim = decode::rb(cmp_inst);
            if r_lim == r_cur || r_lim == val_reg {
                return None;
            }
            (decode::crfd(cmp_inst), gpr[r_lim])
        }
        _ => return None,
    };

    // Branch instruction: `bc` (opcd=16, LK=0, BO ignores CTR: (bo & 0x14) == 0x04).
    if decode::opcd(br_inst) != 16 || decode::lk(br_inst) {
        return None;
    }
    let bo = decode::bo(br_inst);
    if (bo & 0x14) != 0x04 {
        return None;
    }
    let bi = decode::bi(br_inst);
    let br_crf = bi >> 2;
    if br_crf != crf {
        return None;
    }
    let bit_in_crf = bi & 3; // 0=LT, 1=GT, 2=EQ, 3=SO
    let branch_on_true = (bo & 0x08) != 0;

    // `blt` (branch if LT == 1): continues while current_val < limit_val.
    // `ble` (branch if GT == 0): continues while current_val <= limit_val.
    let remaining_ticks: u32 = if branch_on_true && bit_in_crf == 0 {
        if current_val >= limit_val {
            return None;
        }
        limit_val - current_val
    } else if !branch_on_true && bit_in_crf == 1 {
        if current_val > limit_val {
            return None;
        }
        (limit_val - current_val).checked_add(1)?
    } else {
        return None;
    };

    // Leave at least 2 TB ticks of safety margin so the final iterations run normally.
    if remaining_ticks <= 2 {
        return None;
    }
    let skip_ticks = u64::from(remaining_ticks - 2);
    now.checked_add(skip_ticks.saturating_mul(TIMER_RATIO))
}
