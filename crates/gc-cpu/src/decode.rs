//! PowerPC 750CXe / Gekko 32-bit instruction field decoding helpers.
//!
//! All functions are `#[inline(always)]` `const fn` so instruction decoding
//! compiles to zero-overhead bit shifts and masks.

/// Primary 6-bit opcode (`bits 31..26`).
#[inline(always)]
#[must_use]
pub const fn opcd(inst: u32) -> u32 {
    inst >> 26
}

/// 10-bit extended opcode (`bits 10..1`, used by tables 4, 19, 31, 63).
#[inline(always)]
#[must_use]
pub const fn subop10(inst: u32) -> u32 {
    (inst >> 1) & 0x3FF
}

/// 6-bit extended opcode (`bits 6..1`, used by `psq_lx`/`psq_stx`/`psq_lux`/`psq_stux`).
#[inline(always)]
#[must_use]
pub const fn subop6(inst: u32) -> u32 {
    (inst >> 1) & 0x3F
}

/// 5-bit extended opcode (`bits 5..1`, used by table 4/59/63 A-form FP/PS ops).
#[inline(always)]
#[must_use]
pub const fn subop5(inst: u32) -> u32 {
    (inst >> 1) & 0x1F
}

/// Destination / source GPR or FPR (`bits 25..21`, `rD`/`rS`/`frD`/`frS`).
#[inline(always)]
#[must_use]
pub const fn rd(inst: u32) -> usize {
    ((inst >> 21) & 0x1F) as usize
}

/// Alias for [`rd`] when used as source register `rS` / `frS`.
#[inline(always)]
#[must_use]
pub const fn rs(inst: u32) -> usize {
    rd(inst)
}

/// First operand GPR or FPR (`bits 20..16`, `rA`/`frA`).
#[inline(always)]
#[must_use]
pub const fn ra(inst: u32) -> usize {
    ((inst >> 16) & 0x1F) as usize
}

/// Second operand GPR or FPR (`bits 15..11`, `rB`/`frB`).
#[inline(always)]
#[must_use]
pub const fn rb(inst: u32) -> usize {
    ((inst >> 11) & 0x1F) as usize
}

/// Third operand FPR (`bits 10..6`, `frC`).
#[inline(always)]
#[must_use]
pub const fn fc(inst: u32) -> usize {
    ((inst >> 6) & 0x1F) as usize
}

/// Record bit (`bit 0`, updates `CR0` or `CR1`).
#[inline(always)]
#[must_use]
pub const fn rc(inst: u32) -> bool {
    (inst & 1) != 0
}

/// Overflow enable bit (`bit 10`, updates `XER.OV` and `XER.SO`).
#[inline(always)]
#[must_use]
pub const fn oe(inst: u32) -> bool {
    ((inst >> 10) & 1) != 0
}

/// Branch Link bit (`bit 0`).
#[inline(always)]
#[must_use]
pub const fn lk(inst: u32) -> bool {
    (inst & 1) != 0
}

/// Branch Absolute Address bit (`bit 1`).
#[inline(always)]
#[must_use]
pub const fn aa(inst: u32) -> bool {
    ((inst >> 1) & 1) != 0
}

/// Signed 16-bit immediate (`bits 15..0`), sign-extended to `i32`.
#[inline(always)]
#[must_use]
pub const fn simm16(inst: u32) -> i32 {
    (inst as i16) as i32
}

/// Unsigned 16-bit immediate (`bits 15..0`), zero-extended to `u32`.
#[inline(always)]
#[must_use]
pub const fn uimm16(inst: u32) -> u32 {
    inst & 0xFFFF
}

/// Signed 12-bit immediate (`bits 11..0`, used by `psq_l`/`psq_st`), sign-extended to `i32`.
#[inline(always)]
#[must_use]
pub const fn simm12(inst: u32) -> i32 {
    ((inst << 20) as i32) >> 20
}

/// Signed 26-bit branch displacement (`(inst & 0x03FF_FFFC)` sign-extended).
#[inline(always)]
#[must_use]
pub const fn branch_li(inst: u32) -> u32 {
    ((((inst & 0x03FF_FFFC) as i32) << 6) >> 6) as u32
}

/// Signed 16-bit conditional branch displacement (`(inst & 0xFFFC)` sign-extended).
#[inline(always)]
#[must_use]
pub const fn branch_bd(inst: u32) -> u32 {
    ((inst & 0xFFFC) as i16) as i32 as u32
}

/// Branch option field (`BO`, `bits 25..21`).
#[inline(always)]
#[must_use]
pub const fn bo(inst: u32) -> u32 {
    (inst >> 21) & 0x1F
}

/// Branch CR bit index (`BI`, `bits 20..16`).
#[inline(always)]
#[must_use]
pub const fn bi(inst: u32) -> u32 {
    (inst >> 16) & 0x1F
}

/// Trap condition mask (`TO`, `bits 25..21`).
#[inline(always)]
#[must_use]
pub const fn to(inst: u32) -> u32 {
    (inst >> 21) & 0x1F
}

/// Destination CR / FPSCR field index (`CRFD`, `bits 25..23`).
#[inline(always)]
#[must_use]
pub const fn crfd(inst: u32) -> u32 {
    (inst >> 23) & 0x7
}

/// Source CR / FPSCR field index (`CRFS`, `bits 20..18`).
#[inline(always)]
#[must_use]
pub const fn crfs(inst: u32) -> u32 {
    (inst >> 18) & 0x7
}

/// Destination CR / FPSCR bit index (`CRBD`, `bits 25..21`).
#[inline(always)]
#[must_use]
pub const fn crbd(inst: u32) -> u32 {
    (inst >> 21) & 0x1F
}

/// First source CR bit index (`CRBA`, `bits 20..16`).
#[inline(always)]
#[must_use]
pub const fn crba(inst: u32) -> u32 {
    (inst >> 16) & 0x1F
}

/// Second source CR bit index (`CRBB`, `bits 15..11`).
#[inline(always)]
#[must_use]
pub const fn crbb(inst: u32) -> u32 {
    (inst >> 11) & 0x1F
}

/// `mtcrf` 8-bit field mask (`CRM`, `bits 19..12`).
#[inline(always)]
#[must_use]
pub const fn crm(inst: u32) -> u32 {
    (inst >> 12) & 0xFF
}

/// `mtfsf` 8-bit field mask (`FM`, `bits 24..17`).
#[inline(always)]
#[must_use]
pub const fn fm(inst: u32) -> u32 {
    (inst >> 17) & 0xFF
}

/// `mtfsfi` 4-bit immediate (`IMM`, `bits 15..12`).
#[inline(always)]
#[must_use]
pub const fn mtfsfi_imm(inst: u32) -> u32 {
    (inst >> 12) & 0xF
}

/// Shift amount (`SH`, `bits 15..11`).
#[inline(always)]
#[must_use]
pub const fn sh(inst: u32) -> u32 {
    (inst >> 11) & 0x1F
}

/// Rotate mask begin (`MB`, `bits 10..6`).
#[inline(always)]
#[must_use]
pub const fn mb(inst: u32) -> u32 {
    (inst >> 6) & 0x1F
}

/// Rotate mask end (`ME`, `bits 5..1`).
#[inline(always)]
#[must_use]
pub const fn me(inst: u32) -> u32 {
    (inst >> 1) & 0x1F
}

/// String instruction byte count (`NB`, `bits 15..11`; `0` means `32`).
#[inline(always)]
#[must_use]
pub const fn nb(inst: u32) -> u32 {
    let raw = (inst >> 11) & 0x1F;
    if raw == 0 { 32 } else { raw }
}

/// Segment register index (`SR`, `bits 19..16`).
#[inline(always)]
#[must_use]
pub const fn sr_index(inst: u32) -> usize {
    ((inst >> 16) & 0xF) as usize
}

/// Decoded 10-bit SPR or TBR index with split 5-bit halves reordered (`((raw & 0x1F) << 5) | (raw >> 5)`).
#[inline(always)]
#[must_use]
pub const fn spr_index(inst: u32) -> usize {
    let raw = (inst >> 11) & 0x3FF;
    (((raw & 0x1F) << 5) | (raw >> 5)) as usize
}

/// Non-indexed `psq_l`/`psq_st` scalar flag (`W`, `bit 15`).
#[inline(always)]
#[must_use]
pub const fn psq_w(inst: u32) -> bool {
    ((inst >> 15) & 1) != 0
}

/// Non-indexed `psq_l`/`psq_st` GQR selector (`I`, `bits 14..12`).
#[inline(always)]
#[must_use]
pub const fn psq_i(inst: u32) -> usize {
    ((inst >> 12) & 0x7) as usize
}

/// Indexed `psq_lx`/`psq_stx` scalar flag (`Wx`, `bit 10`).
#[inline(always)]
#[must_use]
pub const fn psq_wx(inst: u32) -> bool {
    ((inst >> 10) & 1) != 0
}

/// Indexed `psq_lx`/`psq_stx` GQR selector (`Ix`, `bits 9..7`).
#[inline(always)]
#[must_use]
pub const fn psq_ix(inst: u32) -> usize {
    ((inst >> 7) & 0x7) as usize
}

/// Builds the 32-bit PowerPC rotate mask from MSB-0 bit positions `mb..=me` (wrapping if `me < mb`).
#[inline(always)]
#[must_use]
pub const fn make_rotation_mask(mask_begin: u32, mask_end: u32) -> u32 {
    let begin = 0xFFFF_FFFFu32 >> mask_begin;
    let end = 0x7FFF_FFFFu32 >> mask_end;
    let mask = begin ^ end;
    if mask_end < mask_begin { !mask } else { mask }
}

/// Returns `true` if `inst` is a non-indexed quantized Paired Single load/store
/// (`psq_l`, `psq_lu`, `psq_st`, `psq_stu`), which requires both `HID2.PSE` and `HID2.LSQE`.
#[inline(always)]
#[must_use]
pub const fn is_psq_non_indexed(inst: u32) -> bool {
    matches!(opcd(inst), 56 | 57 | 60 | 61)
}

/// Returns `true` if `inst` is any Gekko Paired Single instruction requiring `HID2.PSE == 1`.
///
/// Note that `dcbz_l` (primary opcode 4, extended opcode 1014) is gated by `HID2.LCE`,
/// not `HID2.PSE`, so it is explicitly excluded here.
#[inline(always)]
#[must_use]
pub const fn is_paired_single(inst: u32) -> bool {
    let op = opcd(inst);
    if op == 4 { subop10(inst) != 1014 } else { matches!(op, 56 | 57 | 60 | 61) }
}

/// Returns `true` if `inst` uses the FPU and therefore traps with
/// `EXCEPTION_FPU_UNAVAILABLE` (`0x0800`) whenever `MSR.FP == 0`.
#[inline(always)]
#[must_use]
pub const fn uses_fpu(inst: u32) -> bool {
    match opcd(inst) {
        4 => subop10(inst) != 1014,
        48..=57 | 59..=61 | 63 => true,
        31 => matches!(subop10(inst), 535 | 567 | 599 | 631 | 663 | 695 | 727 | 759 | 983),
        _ => false,
    }
}

/// Nominal Gekko execution cycle cost for `inst` (matching Dolphin's `PPCTables`).
#[inline(always)]
#[must_use]
pub const fn instruction_cycles(inst: u32) -> u32 {
    match opcd(inst) {
        7 => 3,        // mulli
        17 => 2,       // sc
        46 | 47 => 11, // lmw / stmw
        4 => {
            if subop10(inst) == 1014 {
                1
            } else {
                match subop5(inst) {
                    18 => 17, // ps_div
                    26 => 2,  // ps_rsqrte
                    _ => 1,
                }
            }
        }
        19 => match subop10(inst) {
            50 => 2, // rfi
            _ => 1,
        },
        31 => match subop10(inst) {
            491 | 1003 | 459 | 971 => 40,    // divw / divwu
            75 | 11 | 235 | 747 => 5,        // mulhw / mulhwu / mullw
            54 | 86 | 470 | 758 | 1014 => 5, // dcbst / dcbf / dcbi / dcba / dcbz
            246 | 278 => 2,                  // dcbtst / dcbt
            467 | 4 => 2,                    // mtspr / tw
            595 | 659 | 598 => 3,            // mfsr / mfsrin / sync
            982 => 4,                        // icbi
            _ => 1,
        },
        59 => match subop5(inst) {
            18 => 17, // fdivs
            _ => 1,
        },
        63 => match subop10(inst) {
            38 | 70 | 134 | 711 => 3, // mtfsb* / mtfsfi / mtfsf
            _ => match subop5(inst) {
                18 => 31, // fdiv
                _ => 1,
            },
        },
        _ => 1,
    }
}
