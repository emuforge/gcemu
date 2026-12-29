//! Fast single-pass basic-block liveness, next-use, and branch-fusion analysis
//! modeled on Dolphin's `PPCAnalyst` for `gc-jit`'s `x86_64` and `AArch64` backends.

use gc_cpu::decode;

/// Maximum Gekko instructions compiled into a single basic block.
pub const MAX_BLOCK_INSNS: usize = 64;

/// Per-instruction static read/write summary used for register caching, dead-CR
/// elimination, dead-FPRF deferral, and compare-branch fusion.
#[derive(Clone, Copy, Debug, Default)]
pub struct InsnInfo {
    /// Bitmask of PPC GPRs (`0..32`) read by this instruction.
    pub gpr_read: u32,
    /// Bitmask of PPC GPRs (`0..32`) written by this instruction.
    pub gpr_write: u32,
    /// Bitmask of PPC FPRs (`0..32`) read by this instruction.
    pub fpr_read: u32,
    /// Bitmask of PPC FPRs (`0..32`) written by this instruction.
    pub fpr_write: u32,
    /// Bitmask of CR fields (`0..8`, bit `i` = `CR[i]`) read by this instruction.
    pub cr_read: u8,
    /// Bitmask of CR fields (`0..8`) unconditionally written by this instruction.
    pub cr_write: u8,
    /// `true` if this instruction may read `FPSCR.FPRF`.
    pub reads_fprf: bool,
    /// `true` if this instruction unconditionally overwrites `FPSCR.FPRF` on its fast path.
    pub writes_fprf: bool,
    /// `true` if this instruction can take an out-of-line slow exit (`INTERP_STEP` / `SMC`).
    pub can_slow_exit: bool,
    /// `true` if this instruction terminates the basic block.
    pub is_terminator: bool,
}

/// Analyzed liveness and next-use metadata for one basic block (`len <= MAX_BLOCK_INSNS`).
pub struct BlockAnalysis {
    /// Distance (index `0..MAX_BLOCK_INSNS`, or `255` = unused later in block) to
    /// the next use (read or write) of each GPR strictly AFTER instruction `i`.
    pub gpr_next_use: [[u8; 32]; MAX_BLOCK_INSNS],
    /// Distance (index `0..MAX_BLOCK_INSNS`, or `255` = unused later in block) to
    /// the next use (read or write) of each FPR strictly AFTER instruction `i`.
    pub fpr_next_use: [[u8; 32]; MAX_BLOCK_INSNS],
    /// Bitmask of CR fields (`0..8`) guaranteed to be unconditionally overwritten
    /// later in this block before any read or slow exit.
    pub cr_dead_after: [u8; MAX_BLOCK_INSNS],
    /// `true` if `FPSCR.FPRF` is guaranteed to be overwritten by a later lowered
    /// FP instruction in this block before any `FPSCR.FPRF` read (cold slow-exit
    /// stubs still recover deferred FPRF from the producing FPR lane).
    pub fprf_overwritten_later: [bool; MAX_BLOCK_INSNS],
}

impl BlockAnalysis {
    /// Analyzes `insts` (up to `MAX_BLOCK_INSNS`) in one forward + one backward pass.
    #[must_use]
    pub fn analyze(insts: &[u32]) -> Self {
        let len = insts.len().min(MAX_BLOCK_INSNS);
        let mut info = [InsnInfo::default(); MAX_BLOCK_INSNS];
        let mut eff_len = len;

        for i in 0..len {
            let meta = classify_inst(insts[i]);
            info[i] = meta;
            if meta.is_terminator {
                eff_len = i + 1;
                break;
            }
        }

        let mut gpr_next_use = [[255u8; 32]; MAX_BLOCK_INSNS];
        let mut fpr_next_use = [[255u8; 32]; MAX_BLOCK_INSNS];
        let mut cr_dead_after = [0u8; MAX_BLOCK_INSNS];
        let mut fprf_overwritten_later = [false; MAX_BLOCK_INSNS];

        let mut next_gpr = [255u8; 32];
        let mut next_fpr = [255u8; 32];
        // Bits set in `dead_cr` are guaranteed to be overwritten before any read or slow exit.
        let mut dead_cr = 0u8;
        // `true` iff a later instruction unconditionally overwrites FPRF before any FPRF read.
        let mut fprf_will_be_overwritten = false;

        for i in (0..eff_len).rev() {
            gpr_next_use[i] = next_gpr;
            fpr_next_use[i] = next_fpr;
            cr_dead_after[i] = dead_cr;
            fprf_overwritten_later[i] = fprf_will_be_overwritten;

            let m = info[i];
            let gpr_touch = m.gpr_read | m.gpr_write;
            let mut bits = gpr_touch;
            while bits != 0 {
                let r = bits.trailing_zeros() as usize;
                next_gpr[r] = i as u8;
                bits &= bits - 1;
            }
            let fpr_touch = m.fpr_read | m.fpr_write;
            let mut fbits = fpr_touch;
            while fbits != 0 {
                let f = fbits.trailing_zeros() as usize;
                next_fpr[f] = i as u8;
                fbits &= fbits - 1;
            }

            // Update backward dead-CR mask conservatively across slow exits and reads.
            if m.can_slow_exit {
                dead_cr = 0;
            } else {
                dead_cr |= m.cr_write;
                dead_cr &= !m.cr_read;
            }

            // Update backward FPRF overwrite tracking (slow exits recover deferred FPRF
            // out-of-line, so only genuine FPRF reads or unknown fallbacks force materialization).
            if m.reads_fprf {
                fprf_will_be_overwritten = false;
            } else if m.writes_fprf {
                fprf_will_be_overwritten = true;
            }
        }

        Self { gpr_next_use, fpr_next_use, cr_dead_after, fprf_overwritten_later }
    }
}

/// Returns `true` if `next_inst` is a conditional branch (`bc` / `bclr` / `bcctr`)
/// that consumes only a single LT/GT/EQ bit of `CR[crf]` (no CTR decrement, not SO),
/// making it eligible for direct EFLAGS fusion with a preceding `cmp*` or `Rc=1` op.
#[inline]
#[must_use]
pub fn can_fuse_cr_branch(next_inst: u32, crf: u32) -> bool {
    let op = decode::opcd(next_inst);
    let is_cond_branch = op == 16 || (op == 19 && matches!(decode::subop10(next_inst), 16 | 528));
    if !is_cond_branch {
        return false;
    }
    let bo = decode::bo(next_inst);
    let bi = decode::bi(next_inst);
    // Must NOT decrement CTR (`BO & 4 != 0`), MUST test CR (`BO & 16 == 0`),
    // must test field `crf`, and must test LT (0), GT (1), or EQ (2) (not SO = 3).
    (bo & 4) != 0 && (bo & 16) == 0 && (bi >> 2) == crf && (bi & 3) != 3
}

/// Classifies one Gekko PowerPC instruction conservatively for register liveness
/// and flag/FPRF analysis.
fn classify_inst(inst: u32) -> InsnInfo {
    let mut m = InsnInfo::default();
    let op = decode::opcd(inst);
    let g = |r: usize| 1u32 << r;
    let g_nz = |r: usize| if r == 0 { 0 } else { 1u32 << r };

    match op {
        7 => {
            // mulli
            m.gpr_read = g(decode::ra(inst));
            m.gpr_write = g(decode::rd(inst));
        }
        8 => {
            // subfic
            m.gpr_read = g(decode::ra(inst));
            m.gpr_write = g(decode::rd(inst));
        }
        10 | 11 => {
            // cmpli, cmpi
            m.gpr_read = g(decode::ra(inst));
            m.cr_write = 1u8 << decode::crfd(inst);
        }
        12 | 13 => {
            // addic, addic.
            m.gpr_read = g(decode::ra(inst));
            m.gpr_write = g(decode::rd(inst));
            if op == 13 {
                m.cr_write = 1;
            }
        }
        14 | 15 => {
            // addi, addis
            m.gpr_read = g_nz(decode::ra(inst));
            m.gpr_write = g(decode::rd(inst));
        }
        16 => {
            // bc
            let bo = decode::bo(inst);
            if (bo & 16) == 0 {
                m.cr_read = 1u8 << (decode::bi(inst) >> 2);
            }
            m.is_terminator = true;
        }
        18 => {
            // b / bl
            m.is_terminator = true;
        }
        19 => match decode::subop10(inst) {
            150 => {} // isync
            0 => {
                // mcrf
                m.cr_read = 1u8 << decode::crfs(inst);
                m.cr_write = 1u8 << decode::crfd(inst);
            }
            33 | 129 | 193 | 225 | 257 | 289 | 417 | 449 => {
                let d = 1u8 << (decode::crbd(inst) >> 2);
                m.cr_read =
                    (1u8 << (decode::crba(inst) >> 2)) | (1u8 << (decode::crbb(inst) >> 2)) | d;
            }
            16 | 528 => {
                let bo = decode::bo(inst);
                if (bo & 16) == 0 {
                    m.cr_read = 1u8 << (decode::bi(inst) >> 2);
                }
                m.is_terminator = true;
            }
            _ => {
                m.cr_read = 0xFF;
                m.reads_fprf = true;
                m.can_slow_exit = true;
                m.is_terminator = true;
            }
        },
        20 => {
            // rlwimi[.]
            m.gpr_read = g(decode::rs(inst)) | g(decode::ra(inst));
            m.gpr_write = g(decode::ra(inst));
            if decode::rc(inst) {
                m.cr_write = 1;
            }
        }
        21 => {
            // rlwinm[.]
            m.gpr_read = g(decode::rs(inst));
            m.gpr_write = g(decode::ra(inst));
            if decode::rc(inst) {
                m.cr_write = 1;
            }
        }
        23 => {
            // rlwnm[.]
            m.gpr_read = g(decode::rs(inst)) | g(decode::rb(inst));
            m.gpr_write = g(decode::ra(inst));
            if decode::rc(inst) {
                m.cr_write = 1;
            }
        }
        24..=29 => {
            // ori, oris, xori, xoris, andi., andis.
            m.gpr_read = g(decode::rs(inst));
            m.gpr_write = g(decode::ra(inst));
            if matches!(op, 28 | 29) {
                m.cr_write = 1;
            }
        }
        // Integer D-form loads
        32 | 34 | 40 | 42 => {
            m.gpr_read = g_nz(decode::ra(inst));
            m.gpr_write = g(decode::rd(inst));
            m.can_slow_exit = true;
        }
        33 | 35 | 41 | 43 => {
            m.gpr_read = g(decode::ra(inst));
            m.gpr_write = g(decode::rd(inst)) | g(decode::ra(inst));
            m.can_slow_exit = true;
        }
        // Integer D-form stores
        36 | 38 | 44 => {
            m.gpr_read = g_nz(decode::ra(inst)) | g(decode::rs(inst));
            m.can_slow_exit = true;
        }
        37 | 39 | 45 => {
            m.gpr_read = g(decode::ra(inst)) | g(decode::rs(inst));
            m.gpr_write = g(decode::ra(inst));
            m.can_slow_exit = true;
        }
        46 => {
            // lmw
            m.gpr_read = g_nz(decode::ra(inst));
            let start = decode::rd(inst);
            m.gpr_write = u32::MAX << start;
            m.can_slow_exit = true;
        }
        47 => {
            // stmw
            let start = decode::rs(inst);
            m.gpr_read = g_nz(decode::ra(inst)) | (u32::MAX << start);
            m.can_slow_exit = true;
        }
        // FP D-form loads
        48 | 50 => {
            m.gpr_read = g_nz(decode::ra(inst));
            m.fpr_write = g(decode::rd(inst));
            if op == 50 {
                // lfd preserves ps1
                m.fpr_read = g(decode::rd(inst));
            }
            m.can_slow_exit = true;
        }
        49 | 51 => {
            m.gpr_read = g(decode::ra(inst));
            m.gpr_write = g(decode::ra(inst));
            m.fpr_write = g(decode::rd(inst));
            if op == 51 {
                m.fpr_read = g(decode::rd(inst));
            }
            m.can_slow_exit = true;
        }
        // FP D-form stores
        52 | 54 => {
            m.gpr_read = g_nz(decode::ra(inst));
            m.fpr_read = g(decode::rs(inst));
            m.can_slow_exit = true;
        }
        53 | 55 => {
            m.gpr_read = g(decode::ra(inst));
            m.gpr_write = g(decode::ra(inst));
            m.fpr_read = g(decode::rs(inst));
            m.can_slow_exit = true;
        }
        // psq_l / psq_lu
        56 => {
            m.gpr_read = g_nz(decode::ra(inst));
            m.fpr_write = g(decode::rd(inst));
            m.can_slow_exit = true;
        }
        57 => {
            m.gpr_read = g(decode::ra(inst));
            m.gpr_write = g(decode::ra(inst));
            m.fpr_write = g(decode::rd(inst));
            m.can_slow_exit = true;
        }
        // psq_st / psq_stu
        60 => {
            m.gpr_read = g_nz(decode::ra(inst));
            m.fpr_read = g(decode::rs(inst));
            m.can_slow_exit = true;
        }
        61 => {
            m.gpr_read = g(decode::ra(inst));
            m.gpr_write = g(decode::ra(inst));
            m.fpr_read = g(decode::rs(inst));
            m.can_slow_exit = true;
        }
        31 => classify_table31(inst, &mut m),
        4 => classify_table4(inst, &mut m),
        59 => classify_table59(inst, &mut m),
        63 => classify_table63(inst, &mut m),
        _ => {
            m.cr_read = 0xFF;
            m.reads_fprf = true;
            m.can_slow_exit = true;
            m.is_terminator = true;
        }
    }
    m
}

fn classify_table31(inst: u32, m: &mut InsnInfo) {
    let g = |r: usize| 1u32 << r;
    let g_nz = |r: usize| if r == 0 { 0 } else { 1u32 << r };
    let sub = decode::subop10(inst);
    match sub {
        0 | 32 => {
            m.gpr_read = g(decode::ra(inst)) | g(decode::rb(inst));
            m.cr_write = 1u8 << decode::crfd(inst);
        }
        8 | 10 | 11 | 40 | 75 | 136 | 138 | 235 | 266 => {
            m.gpr_read = g(decode::ra(inst)) | g(decode::rb(inst));
            m.gpr_write = g(decode::rd(inst));
            if decode::rc(inst) {
                m.cr_write = 1;
            }
        }
        104 | 200 | 202 | 232 | 234 => {
            m.gpr_read = g(decode::ra(inst));
            m.gpr_write = g(decode::rd(inst));
            if decode::rc(inst) {
                m.cr_write = 1;
            }
        }
        459 | 491 => {
            m.gpr_read = g(decode::ra(inst)) | g(decode::rb(inst));
            m.gpr_write = g(decode::rd(inst));
            m.can_slow_exit = true;
            if decode::rc(inst) {
                m.cr_write = 1;
            }
        }
        24 | 28 | 60 | 124 | 284 | 316 | 412 | 444 | 476 | 536 | 792 => {
            m.gpr_read = g(decode::rs(inst)) | g(decode::rb(inst));
            m.gpr_write = g(decode::ra(inst));
            if decode::rc(inst) {
                m.cr_write = 1;
            }
        }
        26 | 824 | 922 | 954 => {
            m.gpr_read = g(decode::rs(inst));
            m.gpr_write = g(decode::ra(inst));
            if decode::rc(inst) {
                m.cr_write = 1;
            }
        }
        19 => {
            // mfcr
            m.cr_read = 0xFF;
            m.gpr_write = g(decode::rd(inst));
        }
        144 => {
            // mtcrf
            m.gpr_read = g(decode::rs(inst));
            let crm = decode::crm(inst);
            let mut w = 0u8;
            for f in 0..8 {
                if (crm & (1 << (7 - f))) != 0 {
                    w |= 1u8 << f;
                }
            }
            m.cr_write = w;
        }
        83 => m.gpr_write = g(decode::rd(inst)), // mfmsr
        146 => {
            m.gpr_read = g(decode::rs(inst));
            m.can_slow_exit = true;
        }
        339 => m.gpr_write = g(decode::rd(inst)), // mfspr
        467 => m.gpr_read = g(decode::rs(inst)),  // mtspr
        23 | 87 | 279 | 343 | 534 | 790 => {
            m.gpr_read = g_nz(decode::ra(inst)) | g(decode::rb(inst));
            m.gpr_write = g(decode::rd(inst));
            m.can_slow_exit = true;
        }
        55 | 119 | 311 | 375 => {
            m.gpr_read = g(decode::ra(inst)) | g(decode::rb(inst));
            m.gpr_write = g(decode::rd(inst)) | g(decode::ra(inst));
            m.can_slow_exit = true;
        }
        151 | 215 | 407 | 662 | 918 => {
            m.gpr_read = g_nz(decode::ra(inst)) | g(decode::rb(inst)) | g(decode::rs(inst));
            m.can_slow_exit = true;
        }
        183 | 247 | 439 => {
            m.gpr_read = g(decode::ra(inst)) | g(decode::rb(inst)) | g(decode::rs(inst));
            m.gpr_write = g(decode::ra(inst));
            m.can_slow_exit = true;
        }
        535 | 599 => {
            m.gpr_read = g_nz(decode::ra(inst)) | g(decode::rb(inst));
            m.fpr_write = g(decode::rd(inst));
            if sub == 599 {
                m.fpr_read = g(decode::rd(inst));
            }
            m.can_slow_exit = true;
        }
        567 | 631 => {
            m.gpr_read = g(decode::ra(inst)) | g(decode::rb(inst));
            m.gpr_write = g(decode::ra(inst));
            m.fpr_write = g(decode::rd(inst));
            if sub == 631 {
                m.fpr_read = g(decode::rd(inst));
            }
            m.can_slow_exit = true;
        }
        663 | 727 | 983 => {
            m.gpr_read = g_nz(decode::ra(inst)) | g(decode::rb(inst));
            m.fpr_read = g(decode::rs(inst));
            m.can_slow_exit = true;
        }
        695 | 759 => {
            m.gpr_read = g(decode::ra(inst)) | g(decode::rb(inst));
            m.gpr_write = g(decode::ra(inst));
            m.fpr_read = g(decode::rs(inst));
            m.can_slow_exit = true;
        }
        54 | 86 | 246 | 278 | 470 | 598 | 854 => {}
        1014 => {
            m.gpr_read = g_nz(decode::ra(inst)) | g(decode::rb(inst));
            m.can_slow_exit = true;
        }
        _ => {
            m.cr_read = 0xFF;
            m.reads_fprf = true;
            m.can_slow_exit = true;
            m.is_terminator = true;
        }
    }
}

fn classify_table4(inst: u32, m: &mut InsnInfo) {
    let g = |r: usize| 1u32 << r;
    let g_nz = |r: usize| if r == 0 { 0 } else { 1u32 << r };
    match decode::subop6(inst) {
        6 => {
            m.gpr_read = g_nz(decode::ra(inst)) | g(decode::rb(inst));
            m.fpr_write = g(decode::rd(inst));
            m.can_slow_exit = true;
            return;
        }
        38 => {
            m.gpr_read = g(decode::ra(inst)) | g(decode::rb(inst));
            m.gpr_write = g(decode::ra(inst));
            m.fpr_write = g(decode::rd(inst));
            m.can_slow_exit = true;
            return;
        }
        7 => {
            m.gpr_read = g_nz(decode::ra(inst)) | g(decode::rb(inst));
            m.fpr_read = g(decode::rs(inst));
            m.can_slow_exit = true;
            return;
        }
        39 => {
            m.gpr_read = g(decode::ra(inst)) | g(decode::rb(inst));
            m.gpr_write = g(decode::ra(inst));
            m.fpr_read = g(decode::rs(inst));
            m.can_slow_exit = true;
            return;
        }
        _ => {}
    }
    if decode::rc(inst) {
        m.cr_read = 0xFF;
        m.reads_fprf = true;
        m.can_slow_exit = true;
        m.is_terminator = true;
        return;
    }
    let fa = g(decode::ra(inst));
    let fb = g(decode::rb(inst));
    let fc = g(decode::fc(inst));
    let fd = g(decode::rd(inst));
    match decode::subop5(inst) {
        10 | 11 | 14 | 15 | 28..=31 => {
            m.fpr_read = fa | fb | fc;
            m.fpr_write = fd;
            m.writes_fprf = true;
            m.can_slow_exit = true;
            return;
        }
        12 | 13 | 25 => {
            m.fpr_read = fa | fc;
            m.fpr_write = fd;
            m.writes_fprf = true;
            m.can_slow_exit = true;
            return;
        }
        18 | 20 | 21 => {
            m.fpr_read = fa | fb;
            m.fpr_write = fd;
            m.writes_fprf = true;
            m.can_slow_exit = true;
            return;
        }
        23 => {
            m.fpr_read = fa | fb | fc;
            m.fpr_write = fd;
            return;
        }
        24 | 26 => {
            m.fpr_read = fb;
            m.fpr_write = fd;
            m.writes_fprf = true;
            m.can_slow_exit = true;
            return;
        }
        _ => {}
    }
    match decode::subop10(inst) {
        0 | 32 | 64 | 96 => {
            m.fpr_read = fa | fb;
            m.cr_write = 1u8 << decode::crfd(inst);
            // Compares preserve `FPSCR.C` (bit 16) and only overwrite 4-bit `FPCC`.
            m.reads_fprf = true;
            m.can_slow_exit = true;
        }
        40 | 72 | 136 | 264 => {
            m.fpr_read = fb;
            m.fpr_write = fd;
        }
        528 | 560 | 592 | 624 => {
            m.fpr_read = fa | fb;
            m.fpr_write = fd;
        }
        _ => {
            m.cr_read = 0xFF;
            m.reads_fprf = true;
            m.can_slow_exit = true;
            m.is_terminator = true;
        }
    }
}

fn classify_table59(inst: u32, m: &mut InsnInfo) {
    if decode::rc(inst) {
        m.cr_read = 0xFF;
        m.reads_fprf = true;
        m.can_slow_exit = true;
        m.is_terminator = true;
        return;
    }
    let g = |r: usize| 1u32 << r;
    let fa = g(decode::ra(inst));
    let fb = g(decode::rb(inst));
    let fc = g(decode::fc(inst));
    let fd = g(decode::rd(inst));
    match decode::subop5(inst) {
        18 | 20 | 21 => {
            m.fpr_read = fa | fb;
            m.fpr_write = fd;
            m.writes_fprf = true;
            m.can_slow_exit = true;
        }
        24 => {
            m.fpr_read = fb;
            m.fpr_write = fd;
            m.writes_fprf = true;
            m.can_slow_exit = true;
        }
        25 => {
            m.fpr_read = fa | fc;
            m.fpr_write = fd;
            m.writes_fprf = true;
            m.can_slow_exit = true;
        }
        28..=31 => {
            m.fpr_read = fa | fb | fc;
            m.fpr_write = fd;
            m.writes_fprf = true;
            m.can_slow_exit = true;
        }
        _ => {
            m.cr_read = 0xFF;
            m.reads_fprf = true;
            m.can_slow_exit = true;
            m.is_terminator = true;
        }
    }
}

fn classify_table63(inst: u32, m: &mut InsnInfo) {
    if decode::rc(inst) {
        m.cr_read = 0xFF;
        m.reads_fprf = true;
        m.can_slow_exit = true;
        m.is_terminator = true;
        return;
    }
    let g = |r: usize| 1u32 << r;
    let fa = g(decode::ra(inst));
    let fb = g(decode::rb(inst));
    let fc = g(decode::fc(inst));
    let fd = g(decode::rd(inst));
    match decode::subop5(inst) {
        18 | 20 | 21 => {
            m.fpr_read = fa | fb | fd;
            m.fpr_write = fd;
            m.writes_fprf = true;
            m.can_slow_exit = true;
            return;
        }
        25 => {
            m.fpr_read = fa | fc | fd;
            m.fpr_write = fd;
            m.writes_fprf = true;
            m.can_slow_exit = true;
            return;
        }
        26 => {
            m.fpr_read = fb | fd;
            m.fpr_write = fd;
            m.writes_fprf = true;
            m.can_slow_exit = true;
            return;
        }
        28..=31 => {
            m.fpr_read = fa | fb | fc | fd;
            m.fpr_write = fd;
            m.writes_fprf = true;
            m.can_slow_exit = true;
            return;
        }
        23 => {
            m.fpr_read = fa | fb | fc | fd;
            m.fpr_write = fd;
            return;
        }
        _ => {}
    }
    match decode::subop10(inst) {
        0 | 32 => {
            m.fpr_read = fa | fb;
            m.cr_write = 1u8 << decode::crfd(inst);
            // Compares preserve `FPSCR.C` (bit 16) and only overwrite 4-bit `FPCC`.
            m.reads_fprf = true;
            m.can_slow_exit = true;
        }
        12 => {
            // frsp writes both ps0 & ps1 and FPRF
            m.fpr_read = fb;
            m.fpr_write = fd;
            m.writes_fprf = true;
            m.can_slow_exit = true;
        }
        14 | 15 => {
            // fctiw / fctiwz write ps0 only, preserve ps1
            m.fpr_read = fb | fd;
            m.fpr_write = fd;
            m.can_slow_exit = true;
        }
        40 | 72 | 136 | 264 => {
            m.fpr_read = fb | fd;
            m.fpr_write = fd;
        }
        134 => {
            // mtfsfi
            m.reads_fprf = true;
            m.can_slow_exit = true;
        }
        583 => {
            // mffs writes ps0 only, preserves ps1, reads FPSCR including FPRF
            m.fpr_read = fd;
            m.fpr_write = fd;
            m.reads_fprf = true;
        }
        711 => {
            // mtfsf
            m.fpr_read = fb;
            m.reads_fprf = true;
            m.can_slow_exit = true;
        }
        _ => {
            m.cr_read = 0xFF;
            m.reads_fprf = true;
            m.can_slow_exit = true;
            m.is_terminator = true;
        }
    }
}
