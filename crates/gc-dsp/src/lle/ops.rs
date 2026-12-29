//! Full Macronix 16-bit DSP instruction pre-decoder, wait-loop analyzer, and
//! tight batched interpreter (125 main + 25 extended opcodes).
//!
//! Reference: Dolphin `Core/DSP/Interpreter/DSPInt{Tables,Arithmetic,Branch,ExtOps,LoadStore,Misc,Multiplier}.cpp`
//! (GPL-2.0-or-later, additional copyrights by Duddie & Tratax).

use std::sync::LazyLock;

use gc_types::DmaMemory;

use crate::lle::{
    CR_HALT, DSP_REG_ACH0, DSP_REG_ACL0, DSP_REG_ACM0, DSP_REG_AR0, DSP_REG_AR3, DSP_REG_AXL0,
    DSP_REG_CR, DSP_REG_SR, DSP_REG_ST0, DSP_REG_ST3, DspLle, SR_40_MODE_BIT, SR_ARITH_ZERO,
    SR_CARRY, SR_CMP_MASK, SR_LOGIC_ZERO, SR_MUL_MODIFY, SR_MUL_UNSIGNED, SR_OVER_S32, SR_OVERFLOW,
    SR_OVERFLOW_STICKY, SR_SIGN, SR_TOP2BITS, StackReg,
};

/// Main opcode tag (125 entries).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
#[allow(missing_docs)]
pub enum MainOp {
    Nop,
    Dar,
    Iar,
    Subarn,
    Addarn,
    Halt,
    Ret,
    Rti,
    Call,
    Ifcc,
    Jcc,
    Jmprcc,
    Callr,
    Sbclr,
    Sbset,
    Lsl,
    Lsr,
    Asl,
    Asr,
    Lsrn,
    Asrn,
    Lri,
    Lr,
    Sr,
    Mrr,
    Si,
    Addis,
    Cmpis,
    Lris,
    Addi,
    Xori,
    Andi,
    Ori,
    Cmpi,
    Andf,
    Andcf,
    Ilrr,
    Ilrrd,
    Ilrri,
    Ilrrn,
    Loop,
    Bloop,
    Loopi,
    Bloopi,
    Lrr,
    Lrrd,
    Lrri,
    Lrrn,
    Srr,
    Srrd,
    Srri,
    Srrn,
    Lrs,
    Srsh,
    Srs,
    // Extended-capable main opcodes (>= 0x3000)
    Xorr,
    Andr,
    Orr,
    Andc,
    Orc,
    Xorc,
    Notc,
    Lsrnrx,
    Asrnrx,
    Lsrnr,
    Asrnr,
    Addr,
    Addax,
    Add,
    Addp,
    Subr,
    Subax,
    Sub,
    Subp,
    Movr,
    Movax,
    Mov,
    Movp,
    Addaxl,
    Incm,
    Inc,
    Decm,
    Dec,
    Neg,
    Movnp,
    Nx,
    Clr,
    Cmp,
    Mulaxh,
    Clrp,
    Tstprod,
    Tstaxh,
    Srbith,
    Mul,
    Asr16,
    Mulmvz,
    Mulac,
    Mulmv,
    Mulx,
    Abs,
    Mulxmvz,
    Mulxac,
    Mulxmv,
    Tst,
    Mulc,
    Cmpaxh,
    Mulcmvz,
    Mulcac,
    Mulcmv,
    Maddx,
    Msubx,
    Maddc,
    Msubc,
    Lsl16,
    Madd,
    Lsr16,
    Msub,
    Addpaxz,
    Clrl,
    Movpz,
}

/// Extended parallel opcode tag (25 entries).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
#[allow(missing_docs)]
pub enum ExtOp {
    NopExt,
    Dr,
    Ir,
    Nr,
    Mv,
    S,
    Sn,
    L,
    Ln,
    Ls,
    Sl,
    Lsn,
    Sln,
    Lsm,
    Slm,
    Lsnm,
    Slnm,
    Ldax,
    Ldaxn,
    Ldaxm,
    Ldaxnm,
    Ld,
    Ldn,
    Ldm,
    Ldnm,
}

/// Pre-decoded 8-byte instruction entry stored in IRAM and IROM decode caches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodedInst {
    /// Decoded main opcode tag.
    pub main: MainOp,
    /// Decoded parallel extended opcode tag (`ExtOp::NopExt` if none or `< 0x3000`).
    pub ext: ExtOp,
    /// Instruction length in 16-bit words (`1` or `2`).
    pub size: u8,
    /// Pure wait-loop and instruction purity metadata:
    /// - bits `0..=4` (`0x1F`): max cycle length (`0` = not a pure cycle entry, `1..=16`)
    /// - bits `5..=6` (`0x60`): per-instruction purity (`0x00` impure, `0x20` always pure,
    ///   `0x40` `LRS` safe IFX, `0x60` `LRS` DRAM/COEF only)
    pub wait_meta: u8,
    /// Raw 16-bit opcode word.
    pub opc: u16,
    /// Pre-fetched immediate / address word (`imem[addr + 1]`).
    pub imm: u16,
}

impl DecodedInst {
    /// Decoded `NOP` instruction (1 word).
    pub const NOP: Self = Self {
        main: MainOp::Nop,
        ext: ExtOp::NopExt,
        size: 1,
        wait_meta: PURITY_ALWAYS,
        opc: 0,
        imm: 0,
    };

    /// Returns true if executing this instruction has zero side effects on memory,
    /// stacks, mailboxes, or accelerator state for the given `CR` page register.
    #[inline(always)]
    pub const fn is_pure(self, cr: u16) -> bool {
        match self.wait_meta & PURITY_MASK {
            PURITY_ALWAYS => true,
            PURITY_LRS_IFX => cr < 0x18 || cr == 0x00ff,
            PURITY_LRS_DRAM => cr < 0x18,
            _ => false,
        }
    }

    /// Returns true if this instruction is a statically-tagged pure wait-loop entry.
    #[inline(always)]
    pub const fn is_pure_wait_entry(self) -> bool {
        (self.wait_meta & WAIT_LEN_MASK) != 0
    }
}

const WAIT_LEN_MASK: u8 = 0x1f;
const PURITY_MASK: u8 = 0x60;
const PURITY_IMPURE: u8 = 0x00;
const PURITY_ALWAYS: u8 = 0x20;
const PURITY_LRS_IFX: u8 = 0x40;
const PURITY_LRS_DRAM: u8 = 0x60;

struct OpTables {
    main: Box<[MainOp; 65_536]>,
    ext: [ExtOp; 256],
}

static OP_TABLES: LazyLock<OpTables> = LazyLock::new(|| {
    const MAIN_PATTERNS: &[(u16, u16, MainOp)] = &[
        (0x0000, 0xfffc, MainOp::Nop),
        (0x0004, 0xfffc, MainOp::Dar),
        (0x0008, 0xfffc, MainOp::Iar),
        (0x000c, 0xfffc, MainOp::Subarn),
        (0x0010, 0xfff0, MainOp::Addarn),
        (0x0021, 0xffff, MainOp::Halt),
        (0x02d0, 0xfff0, MainOp::Ret),
        (0x02f0, 0xfff0, MainOp::Rti),
        (0x02b0, 0xfff0, MainOp::Call),
        (0x0270, 0xfff0, MainOp::Ifcc),
        (0x0290, 0xfff0, MainOp::Jcc),
        (0x1700, 0xff10, MainOp::Jmprcc),
        (0x1710, 0xff10, MainOp::Callr),
        (0x1200, 0xff00, MainOp::Sbclr),
        (0x1300, 0xff00, MainOp::Sbset),
        (0x1400, 0xfec0, MainOp::Lsl),
        (0x1440, 0xfec0, MainOp::Lsr),
        (0x1480, 0xfec0, MainOp::Asl),
        (0x14c0, 0xfec0, MainOp::Asr),
        (0x02ca, 0xffff, MainOp::Lsrn),
        (0x02cb, 0xffff, MainOp::Asrn),
        (0x0080, 0xffe0, MainOp::Lri),
        (0x00c0, 0xffe0, MainOp::Lr),
        (0x00e0, 0xffe0, MainOp::Sr),
        (0x1c00, 0xfc00, MainOp::Mrr),
        (0x1600, 0xff00, MainOp::Si),
        (0x0400, 0xfe00, MainOp::Addis),
        (0x0600, 0xfe00, MainOp::Cmpis),
        (0x0800, 0xf800, MainOp::Lris),
        (0x0200, 0xfeff, MainOp::Addi),
        (0x0220, 0xfeff, MainOp::Xori),
        (0x0240, 0xfeff, MainOp::Andi),
        (0x0260, 0xfeff, MainOp::Ori),
        (0x0280, 0xfeff, MainOp::Cmpi),
        (0x02a0, 0xfeff, MainOp::Andf),
        (0x02c0, 0xfeff, MainOp::Andcf),
        (0x0210, 0xfefc, MainOp::Ilrr),
        (0x0214, 0xfefc, MainOp::Ilrrd),
        (0x0218, 0xfefc, MainOp::Ilrri),
        (0x021c, 0xfefc, MainOp::Ilrrn),
        (0x0040, 0xffe0, MainOp::Loop),
        (0x0060, 0xffe0, MainOp::Bloop),
        (0x1000, 0xff00, MainOp::Loopi),
        (0x1100, 0xff00, MainOp::Bloopi),
        (0x1800, 0xff80, MainOp::Lrr),
        (0x1880, 0xff80, MainOp::Lrrd),
        (0x1900, 0xff80, MainOp::Lrri),
        (0x1980, 0xff80, MainOp::Lrrn),
        (0x1a00, 0xff80, MainOp::Srr),
        (0x1a80, 0xff80, MainOp::Srrd),
        (0x1b00, 0xff80, MainOp::Srri),
        (0x1b80, 0xff80, MainOp::Srrn),
        (0x2000, 0xf800, MainOp::Lrs),
        (0x2800, 0xfe00, MainOp::Srsh),
        (0x2c00, 0xfc00, MainOp::Srs),
        // 3xxx (7-bit extension)
        (0x3000, 0xfc80, MainOp::Xorr),
        (0x3400, 0xfc80, MainOp::Andr),
        (0x3800, 0xfc80, MainOp::Orr),
        (0x3c00, 0xfe80, MainOp::Andc),
        (0x3e00, 0xfe80, MainOp::Orc),
        (0x3080, 0xfe80, MainOp::Xorc),
        (0x3280, 0xfe80, MainOp::Notc),
        (0x3480, 0xfc80, MainOp::Lsrnrx),
        (0x3880, 0xfc80, MainOp::Asrnrx),
        (0x3c80, 0xfe80, MainOp::Lsrnr),
        (0x3e80, 0xfe80, MainOp::Asrnr),
        // 4xxx
        (0x4000, 0xf800, MainOp::Addr),
        (0x4800, 0xfc00, MainOp::Addax),
        (0x4c00, 0xfe00, MainOp::Add),
        (0x4e00, 0xfe00, MainOp::Addp),
        // 5xxx
        (0x5000, 0xf800, MainOp::Subr),
        (0x5800, 0xfc00, MainOp::Subax),
        (0x5c00, 0xfe00, MainOp::Sub),
        (0x5e00, 0xfe00, MainOp::Subp),
        // 6xxx
        (0x6000, 0xf800, MainOp::Movr),
        (0x6800, 0xfc00, MainOp::Movax),
        (0x6c00, 0xfe00, MainOp::Mov),
        (0x6e00, 0xfe00, MainOp::Movp),
        // 7xxx
        (0x7000, 0xfc00, MainOp::Addaxl),
        (0x7400, 0xfe00, MainOp::Incm),
        (0x7600, 0xfe00, MainOp::Inc),
        (0x7800, 0xfe00, MainOp::Decm),
        (0x7a00, 0xfe00, MainOp::Dec),
        (0x7c00, 0xfe00, MainOp::Neg),
        (0x7e00, 0xfe00, MainOp::Movnp),
        // 8xxx
        (0x8000, 0xf700, MainOp::Nx),
        (0x8100, 0xf700, MainOp::Clr),
        (0x8200, 0xff00, MainOp::Cmp),
        (0x8300, 0xff00, MainOp::Mulaxh),
        (0x8400, 0xff00, MainOp::Clrp),
        (0x8500, 0xff00, MainOp::Tstprod),
        (0x8600, 0xfe00, MainOp::Tstaxh),
        (0x8a00, 0xff00, MainOp::Srbith),
        (0x8b00, 0xff00, MainOp::Srbith),
        (0x8c00, 0xff00, MainOp::Srbith),
        (0x8d00, 0xff00, MainOp::Srbith),
        (0x8e00, 0xff00, MainOp::Srbith),
        (0x8f00, 0xff00, MainOp::Srbith),
        // 9xxx
        (0x9000, 0xf700, MainOp::Mul),
        (0x9100, 0xf700, MainOp::Asr16),
        (0x9200, 0xf600, MainOp::Mulmvz),
        (0x9400, 0xf600, MainOp::Mulac),
        (0x9600, 0xf600, MainOp::Mulmv),
        // A-Bxxx
        (0xa000, 0xe700, MainOp::Mulx),
        (0xa100, 0xf700, MainOp::Abs),
        (0xa200, 0xe600, MainOp::Mulxmvz),
        (0xa400, 0xe600, MainOp::Mulxac),
        (0xa600, 0xe600, MainOp::Mulxmv),
        (0xb100, 0xf700, MainOp::Tst),
        // C-Dxxx
        (0xc000, 0xe700, MainOp::Mulc),
        (0xc100, 0xe700, MainOp::Cmpaxh),
        (0xc200, 0xe600, MainOp::Mulcmvz),
        (0xc400, 0xe600, MainOp::Mulcac),
        (0xc600, 0xe600, MainOp::Mulcmv),
        // Exxx
        (0xe000, 0xfc00, MainOp::Maddx),
        (0xe400, 0xfc00, MainOp::Msubx),
        (0xe800, 0xfc00, MainOp::Maddc),
        (0xec00, 0xfc00, MainOp::Msubc),
        // Fxxx
        (0xf000, 0xfe00, MainOp::Lsl16),
        (0xf200, 0xfe00, MainOp::Madd),
        (0xf400, 0xfe00, MainOp::Lsr16),
        (0xf600, 0xfe00, MainOp::Msub),
        (0xf800, 0xfc00, MainOp::Addpaxz),
        (0xfc00, 0xfe00, MainOp::Clrl),
        (0xfe00, 0xfe00, MainOp::Movpz),
    ];

    const EXT_PATTERNS: &[(u16, u16, ExtOp)] = &[
        (0x0000, 0x00fc, ExtOp::NopExt),
        (0x0004, 0x00fc, ExtOp::Dr),
        (0x0008, 0x00fc, ExtOp::Ir),
        (0x000c, 0x00fc, ExtOp::Nr),
        (0x0010, 0x00f0, ExtOp::Mv),
        (0x0020, 0x00e4, ExtOp::S),
        (0x0024, 0x00e4, ExtOp::Sn),
        (0x0040, 0x00c4, ExtOp::L),
        (0x0044, 0x00c4, ExtOp::Ln),
        (0x0080, 0x00ce, ExtOp::Ls),
        (0x0082, 0x00ce, ExtOp::Sl),
        (0x0084, 0x00ce, ExtOp::Lsn),
        (0x0086, 0x00ce, ExtOp::Sln),
        (0x0088, 0x00ce, ExtOp::Lsm),
        (0x008a, 0x00ce, ExtOp::Slm),
        (0x008c, 0x00ce, ExtOp::Lsnm),
        (0x008e, 0x00ce, ExtOp::Slnm),
        // LDAX* must precede LD* because `s == 3` selects LDAX.
        (0x00c3, 0x00cf, ExtOp::Ldax),
        (0x00c7, 0x00cf, ExtOp::Ldaxn),
        (0x00cb, 0x00cf, ExtOp::Ldaxm),
        (0x00cf, 0x00cf, ExtOp::Ldaxnm),
        (0x00c0, 0x00cc, ExtOp::Ld),
        (0x00c4, 0x00cc, ExtOp::Ldn),
        (0x00c8, 0x00cc, ExtOp::Ldm),
        (0x00cc, 0x00cc, ExtOp::Ldnm),
    ];

    let mut main = Box::new([MainOp::Nop; 65_536]);
    for i in 0..65_536usize {
        let inst = i as u16;
        for &(opcode, mask, op) in MAIN_PATTERNS {
            if (inst & mask) == opcode {
                main[i] = op;
                break;
            }
        }
    }

    let mut ext = [ExtOp::NopExt; 256];
    for (i, slot) in ext.iter_mut().enumerate() {
        let inst = i as u16;
        for &(opcode, mask, op) in EXT_PATTERNS {
            if (inst & mask) == opcode {
                *slot = op;
                break;
            }
        }
    }

    OpTables { main, ext }
});

/// Returns the instruction length in 16-bit words (`1` or `2`).
#[inline]
#[must_use]
pub const fn op_size(opc: u16) -> u16 {
    if (opc & 0xfff0) == 0x02b0 // CALLcc
        || (opc & 0xfff0) == 0x0290 // Jcc
        || (opc & 0xffe0) == 0x0060 // BLOOP
        || (opc & 0xffe0) == 0x0080 // LRI
        || (opc & 0xffe0) == 0x00c0 // LR
        || (opc & 0xffe0) == 0x00e0 // SR
        || (opc & 0xff00) == 0x1100 // BLOOPI
        || (opc & 0xff00) == 0x1600 // SI
        || (opc & 0xfeff) == 0x0200 // ADDI
        || (opc & 0xfeff) == 0x0220 // XORI
        || (opc & 0xfeff) == 0x0240 // ANDI
        || (opc & 0xfeff) == 0x0260 // ORI
        || (opc & 0xfeff) == 0x0280 // CMPI
        || (opc & 0xfeff) == 0x02a0 // ANDF
        || (opc & 0xfeff) == 0x02c0
    // ANDCF
    {
        2
    } else {
        1
    }
}

/// Classifies the static side-effect purity of a single decoded DSP instruction.
const fn classify_purity(main: MainOp, ext: ExtOp, opc: u16, imm: u16) -> u8 {
    if !matches!(ext, ExtOp::NopExt) {
        return PURITY_IMPURE;
    }
    match main {
        MainOp::Nop
        | MainOp::Nx
        | MainOp::Clr
        | MainOp::Tst
        | MainOp::Tstaxh
        | MainOp::Tstprod
        | MainOp::Cmp
        | MainOp::Cmpi
        | MainOp::Cmpis
        | MainOp::Cmpaxh
        | MainOp::Andf
        | MainOp::Andcf
        | MainOp::Andi
        | MainOp::Ori
        | MainOp::Xori
        | MainOp::Andr
        | MainOp::Orr
        | MainOp::Xorr
        | MainOp::Andc
        | MainOp::Orc
        | MainOp::Xorc
        | MainOp::Notc
        | MainOp::Mov
        | MainOp::Movr
        | MainOp::Movax
        | MainOp::Lris
        | MainOp::Jcc => PURITY_ALWAYS,
        MainOp::Lri => {
            if is_pure_reg((opc & 0x1f) as usize) {
                PURITY_ALWAYS
            } else {
                PURITY_IMPURE
            }
        }
        MainOp::Mrr => {
            if is_pure_reg((opc & 0x1f) as usize) && is_pure_reg(((opc >> 5) & 0x1f) as usize) {
                PURITY_ALWAYS
            } else {
                PURITY_IMPURE
            }
        }
        MainOp::Lr => {
            if is_pure_reg((opc & 0x1f) as usize)
                && (imm < 0x1800 || matches!(imm, 0xfffe | 0xfffc | 0xffc9))
            {
                PURITY_ALWAYS
            } else {
                PURITY_IMPURE
            }
        }
        MainOp::Lrs => {
            let lo = opc & 0xff;
            if matches!(lo, 0xfe | 0xfc | 0xc9) { PURITY_LRS_IFX } else { PURITY_LRS_DRAM }
        }
        _ => PURITY_IMPURE,
    }
}

/// Bounded DFS searching for a side-effect-free cycle of `1..=16` instructions
/// returning to `start_pc` (following unconditional `JMP` and up to 2 conditional `Jcc` forks).
fn find_pure_cycle_len(
    out: &[DecodedInst; 4096],
    base: u16,
    start_pc: u16,
    cur: usize,
    depth: u8,
    branch_budget: u8,
) -> u8 {
    if depth >= 16 || cur >= 4096 {
        return 0;
    }
    let d = out[cur];
    if (d.wait_meta & PURITY_MASK) == PURITY_IMPURE {
        return 0;
    }
    let next_depth = depth + 1;

    if d.main == MainOp::Jcc {
        let dest = d.imm;
        let is_uncond = (d.opc & 0x0f) == 0x0f;
        let mut best: u8 = 0;

        // Taken branch edge
        if dest == start_pc {
            return next_depth;
        }
        if (dest & 0xf000) == base {
            let taken_budget =
                if is_uncond { branch_budget } else { branch_budget.saturating_sub(1) };
            if is_uncond || branch_budget > 0 {
                let len = find_pure_cycle_len(
                    out,
                    base,
                    start_pc,
                    usize::from(dest & 0x0fff),
                    next_depth,
                    taken_budget,
                );
                if len > best {
                    best = len;
                }
            }
        }

        // Fall-through edge (only if conditional)
        if !is_uncond && branch_budget > 0 {
            let fall = cur + usize::from(d.size);
            if fall < 4096 {
                let fall_pc = base | (fall as u16);
                if fall_pc == start_pc {
                    return next_depth;
                }
                let len =
                    find_pure_cycle_len(out, base, start_pc, fall, next_depth, branch_budget - 1);
                if len > best {
                    best = len;
                }
            }
        }
        return best;
    }

    let next_cur = cur + usize::from(d.size);
    if next_cur < 4096 {
        if (base | (next_cur as u16)) == start_pc {
            return next_depth;
        }
        find_pure_cycle_len(out, base, start_pc, next_cur, next_depth, branch_budget)
    } else {
        0
    }
}

const FLAG_STRAIGHT_SAFE: u8 = 0x01;
const FLAG_DEAD_SR: u8 = 0x02;

/// Returns true if `reg` is a stack, status, or raw product register that
/// cannot be accessed inside the hoisted straight-line hardware loop runner.
const fn is_loop_unsafe_reg(reg: usize) -> bool {
    (reg >= DSP_REG_ST0 && reg <= DSP_REG_ST3)
        || reg == DSP_REG_SR
        || (reg >= crate::lle::DSP_REG_PRODL && reg <= crate::lle::DSP_REG_PRODM2)
}

/// Returns true if the instruction is purely sequential (no control-flow change,
/// no stack push/pop, no direct `SR` mutation, and no raw `PROD*` register access).
const fn is_straight_line_safe(main: MainOp, opc: u16) -> bool {
    match main {
        MainOp::Halt
        | MainOp::Ret
        | MainOp::Rti
        | MainOp::Call
        | MainOp::Callr
        | MainOp::Ifcc
        | MainOp::Jcc
        | MainOp::Jmprcc
        | MainOp::Loop
        | MainOp::Bloop
        | MainOp::Loopi
        | MainOp::Bloopi
        | MainOp::Sbclr
        | MainOp::Sbset
        | MainOp::Srbith => false,
        MainOp::Lri | MainOp::Lr | MainOp::Lrr | MainOp::Lrrd | MainOp::Lrri | MainOp::Lrrn => {
            !is_loop_unsafe_reg((opc & 0x1f) as usize)
        }
        MainOp::Mrr => {
            let src = (opc & 0x1f) as usize;
            let dst = ((opc >> 5) & 0x1f) as usize;
            !is_loop_unsafe_reg(src) && !is_loop_unsafe_reg(dst)
        }
        MainOp::Sr | MainOp::Srr | MainOp::Srrd | MainOp::Srri | MainOp::Srrn => {
            !is_loop_unsafe_reg((opc & 0x1f) as usize)
        }
        _ => true,
    }
}

/// Returns true if `main` only updates `SR_CMP_MASK` with `overflow = false`
/// (cannot set `SR_OVERFLOW_STICKY` and does not touch `SR_LOGIC_ZERO`).
const fn writes_sr_cmp_no_overflow(main: MainOp) -> bool {
    matches!(
        main,
        MainOp::Movr
            | MainOp::Movax
            | MainOp::Mov
            | MainOp::Movp
            | MainOp::Movnp
            | MainOp::Movpz
            | MainOp::Mulmvz
            | MainOp::Mulac
            | MainOp::Mulmv
            | MainOp::Mulxmvz
            | MainOp::Mulxac
            | MainOp::Mulxmv
            | MainOp::Mulcmvz
            | MainOp::Mulcac
            | MainOp::Mulcmv
            | MainOp::Lsl
            | MainOp::Asl
            | MainOp::Lsr
            | MainOp::Asr
            | MainOp::Lsrn
            | MainOp::Asrn
            | MainOp::Lsrnrx
            | MainOp::Asrnrx
            | MainOp::Lsrnr
            | MainOp::Asrnr
            | MainOp::Lsl16
            | MainOp::Lsr16
            | MainOp::Asr16
            | MainOp::Andr
            | MainOp::Orr
            | MainOp::Xorr
            | MainOp::Andc
            | MainOp::Orc
            | MainOp::Xorc
            | MainOp::Notc
            | MainOp::Clr
            | MainOp::Clrl
            | MainOp::Abs
            | MainOp::Addpaxz
            | MainOp::Tst
            | MainOp::Tstprod
            | MainOp::Tstaxh
    )
}

/// Returns true if `main` unconditionally overwrites all 6 bits of `SR_CMP_MASK`
/// without reading any bit of `SR_CMP_MASK`.
const fn overwrites_sr_cmp_unconditionally(main: MainOp) -> bool {
    writes_sr_cmp_no_overflow(main)
        || matches!(
            main,
            MainOp::Addr
                | MainOp::Addax
                | MainOp::Add
                | MainOp::Addp
                | MainOp::Subr
                | MainOp::Subax
                | MainOp::Sub
                | MainOp::Subp
                | MainOp::Addaxl
                | MainOp::Incm
                | MainOp::Inc
                | MainOp::Decm
                | MainOp::Dec
                | MainOp::Neg
                | MainOp::Cmp
                | MainOp::Cmpi
                | MainOp::Cmpis
                | MainOp::Cmpaxh
                | MainOp::Addis
                | MainOp::Addi
        )
}

/// Pre-decodes a 4,096-word IMEM bank (IRAM at `base = 0x0000` or IROM at `base = 0x8000`)
/// and statically tags every side-effect-free polling cycle entry, straight-line
/// hardware-loop safety, and dead-SR-flag opportunities.
pub(crate) fn decode_imem_bank(
    imem: &[u16; 4096],
    out: &mut [DecodedInst; 4096],
    flags: &mut [u8; 4096],
    base: u16,
) {
    let tables = &*OP_TABLES;
    for addr in 0..4096usize {
        let opc = imem[addr];
        let main = tables.main[usize::from(opc)];
        let ext = if opc >= 0x3000 {
            let ext_idx =
                if (opc >> 12) == 0x3 { usize::from(opc & 0x7f) } else { usize::from(opc & 0xff) };
            tables.ext[ext_idx]
        } else {
            ExtOp::NopExt
        };
        let size = op_size(opc) as u8;
        let imm = if addr + 1 < 4096 { imem[addr + 1] } else { 0 };
        let purity = classify_purity(main, ext, opc, imm);
        out[addr] = DecodedInst { main, ext, size, wait_meta: purity, opc, imm };
        flags[addr] = if is_straight_line_safe(main, opc) { FLAG_STRAIGHT_SAFE } else { 0 };
    }

    for addr in 0..4096usize {
        if (flags[addr] & FLAG_STRAIGHT_SAFE) != 0 && writes_sr_cmp_no_overflow(out[addr].main) {
            let next = addr + usize::from(out[addr].size);
            if next < 4096
                && (flags[next] & FLAG_STRAIGHT_SAFE) != 0
                && overwrites_sr_cmp_unconditionally(out[next].main)
            {
                flags[addr] |= FLAG_DEAD_SR;
            }
        }
    }

    for start in 0..4096usize {
        if (out[start].wait_meta & PURITY_MASK) == PURITY_IMPURE {
            continue;
        }
        let start_pc = base | (start as u16);
        let cycle_len = find_pure_cycle_len(out, base, start_pc, start, 0, 2);
        if cycle_len > 0 {
            out[start].wait_meta |= cycle_len & WAIT_LEN_MASK;
        }
    }
}

#[inline]
const fn is_pure_reg(reg: usize) -> bool {
    !(reg >= DSP_REG_ST0 && reg <= DSP_REG_ST3) && reg != DSP_REG_CR && reg != DSP_REG_SR
}

/// Snapshot of register state used to verify fixed-point idempotence of a pure wait loop.
#[derive(Clone, Copy, PartialEq, Eq)]
struct RegSnap {
    ac: [i64; 2],
    ax_l: [u16; 2],
    ax_h: [u16; 2],
    sr: u16,
    cr: u16,
    ar: [u16; 4],
    ix: [u16; 4],
    wr: [u16; 4],
    st: [u16; 4],
    prod_l: u16,
    prod_m: u16,
    prod_h: u16,
    prod_m2: u16,
}

impl RegSnap {
    #[inline(always)]
    const fn capture(dsp: &DspLle) -> Self {
        Self {
            ac: dsp.ac,
            ax_l: dsp.ax_l,
            ax_h: dsp.ax_h,
            sr: dsp.sr,
            cr: dsp.cr,
            ar: dsp.ar,
            ix: dsp.ix,
            wr: dsp.wr,
            st: dsp.st,
            prod_l: dsp.prod_l,
            prod_m: dsp.prod_m,
            prod_h: dsp.prod_h,
            prod_m2: dsp.prod_m2,
        }
    }
}

#[inline(always)]
pub(crate) fn fetch_decoded(dsp: &DspLle, pc: u16) -> DecodedInst {
    if pc < 0x1000 {
        dsp.iram_decoded[usize::from(pc)]
    } else if (pc & 0xf000) == 0x8000 {
        dsp.irom_decoded[usize::from(pc & 0x0fff)]
    } else {
        DecodedInst::NOP
    }
}

/// Register-only deferred writeback for parallel extended opcodes (`ExtOp`).
///
/// Address register updates (`AR0..3`) are applied immediately inside `execute_ext`
/// because no extended-capable `MainOp` (`>= 0x3000`) reads or writes `AR0..3`.
#[derive(Clone, Copy)]
enum ExtWb {
    None,
    Ax { idx: u8, val: u16 },
    AxPair { rreg: u8, hi: u16, lo: u16 },
    LdPair { d0: u8, v0: u16, d1: u8, v1: u16 },
    Acc { idx: u8, val: u16, extend_40: bool },
}

#[inline(always)]
fn apply_ext_wb(dsp: &mut DspLle, wb: ExtWb) {
    match wb {
        ExtWb::None => {}
        ExtWb::Ax { idx, val } => match idx {
            0 => dsp.ax_l[0] = val,
            1 => dsp.ax_l[1] = val,
            2 => dsp.ax_h[0] = val,
            _ => dsp.ax_h[1] = val,
        },
        ExtWb::AxPair { rreg, hi, lo } => {
            let r = usize::from(rreg);
            dsp.ax_h[r] = hi;
            dsp.ax_l[r] = lo;
        }
        ExtWb::LdPair { d0, v0, d1, v1 } => {
            if d0 == 0 {
                dsp.ax_l[0] = v0;
            } else {
                dsp.ax_h[0] = v0;
            }
            if d1 == 0 {
                dsp.ax_l[1] = v1;
            } else {
                dsp.ax_h[1] = v1;
            }
        }
        ExtWb::Acc { idx, val, extend_40 } => match idx {
            0 => dsp.set_ac_l(0, val),
            1 => dsp.set_ac_l(1, val),
            2 => {
                if extend_40 {
                    dsp.ac[0] = i64::from(val as i16) << 16;
                } else {
                    dsp.set_ac_m(0, val);
                }
            }
            _ => {
                if extend_40 {
                    dsp.ac[1] = i64::from(val as i16) << 16;
                } else {
                    dsp.set_ac_m(1, val);
                }
            }
        },
    }
}

#[inline(always)]
const fn ac_m_sat(dsp: &DspLle, idx: usize) -> u16 {
    let acc = dsp.ac[idx];
    if (dsp.sr & SR_40_MODE_BIT) != 0 && acc != (acc as i32) as i64 {
        if acc > 0 { 0x7fff } else { 0x8000 }
    } else {
        ((acc as u64 >> 16) & 0xffff) as u16
    }
}

#[inline(always)]
const fn read_ext_acc(dsp: &DspLle, reg_off: u16) -> u16 {
    match reg_off & 0x3 {
        0 => dsp.ac_l(0),
        1 => dsp.ac_l(1),
        2 => ac_m_sat(dsp, 0),
        _ => ac_m_sat(dsp, 1),
    }
}

/// Validates and caches a compiled straight-line hardware loop body
/// `[start_pc..=end_pc]` (`<= 32` instructions). Returns the cache slot index
/// if valid (`body_insts > 0`), or `None` if the loop is not straight-line safe.
#[inline(always)]
fn lookup_straight_hw_loop(dsp: &mut DspLle, start_pc: u16, end_pc: u16) -> Option<usize> {
    let slot = (u32::from(start_pc).wrapping_mul(2_654_435_761) >> 26) as usize;
    let cached = &dsp.hw_loop_cache[slot];
    if cached.start_pc == start_pc && cached.end_pc == end_pc {
        return (cached.body_insts > 0).then_some(slot);
    }
    compile_straight_hw_loop(dsp, slot, start_pc, end_pc)
}

#[cold]
#[inline(never)]
fn compile_straight_hw_loop(
    dsp: &mut DspLle,
    slot: usize,
    start_pc: u16,
    end_pc: u16,
) -> Option<usize> {
    let (decoded, flags): (&[DecodedInst; 4096], &[u8; 4096]) =
        if start_pc < 0x1000 && end_pc < 0x1000 && start_pc <= end_pc {
            (&dsp.iram_decoded, &dsp.iram_flags)
        } else if (start_pc & 0xf000) == 0x8000 && (end_pc & 0xf000) == 0x8000 && start_pc <= end_pc
        {
            (&dsp.irom_decoded, &dsp.irom_flags)
        } else {
            dsp.hw_loop_cache[slot] = CompiledLoop { start_pc, end_pc, ..CompiledLoop::EMPTY };
            return None;
        };

    let mut idx = usize::from(start_pc & 0x0fff);
    let end_idx = usize::from(end_pc & 0x0fff);
    let mut count = 0usize;
    let mut writes_wr = false;
    let mut raw_insts = [DecodedInst::NOP; 32];
    let mut cur_offs = [0u16; 32];
    let mut next_offs = [0u16; 32];
    while idx <= end_idx {
        if count >= 32 || (flags[idx] & FLAG_STRAIGHT_SAFE) == 0 {
            count = 0;
            break;
        }
        let inst = decoded[idx];
        let next = idx + usize::from(inst.size);
        if next > end_idx + 1 {
            // Last 2-word instruction overran `end_pc`.
            count = 0;
            break;
        }
        if may_write_wr(inst.main, inst.opc) {
            writes_wr = true;
        }
        raw_insts[count] = inst;
        cur_offs[count] = idx as u16;
        next_offs[count] = next as u16;
        count += 1;
        idx = next;
    }

    // Backward liveness pass within the loop body: no straight-line-safe op
    // reads `SR_CMP_MASK`, so any op followed later in the same iteration by an
    // unconditional `SR_CMP_MASK` overwrite has dead `SR_CMP_MASK` (note: ops
    // that can set `SR_OVERFLOW_STICKY` still preserve sticky overflow).
    let mut dead_sr_flags = [false; 32];
    let mut sr_overwritten_later = false;
    for i in (0..count).rev() {
        dead_sr_flags[i] = sr_overwritten_later;
        if overwrites_sr_cmp_unconditionally(raw_insts[i].main) {
            sr_overwritten_later = true;
        }
    }

    let mut body = [LoopInst::EMPTY; 32];
    let mut pure_body = [PureOp::EMPTY; 32];
    let mut pure_inst_off = [0u8; 32];
    let mut pure_pc_off = [0u16; 32];
    let mut pure_len = 0usize;
    let mut pure_ok = count > 0 && !writes_wr;
    let mut writes_prod = false;
    let mut ends_with_clrp = false;

    let mut i = 0usize;
    while i < count {
        let inst = raw_insts[i];
        let dead_sr = dead_sr_flags[i];
        let fast = compile_fast_op(inst, dead_sr);
        body[i] = LoopInst { op: fast, next_off: next_offs[i] };

        if pure_ok {
            // Run-length-fuse consecutive identical `Madd'Ldax` taps into a single
            // `PureOp::MaddLdaxN` micro-op (general FIR / polyphase filter kernel).
            if let FastOp::MaddLdax { m_sreg, x_sreg, x_rreg } = fast {
                let mut run = 1usize;
                while i + run < count {
                    let next_fast = compile_fast_op(raw_insts[i + run], dead_sr_flags[i + run]);
                    if let FastOp::MaddLdax { m_sreg: m2, x_sreg: xs2, x_rreg: xr2 } = next_fast
                        && m2 == m_sreg
                        && xs2 == x_sreg
                        && xr2 == x_rreg
                    {
                        body[i + run] = LoopInst { op: next_fast, next_off: next_offs[i + run] };
                        run += 1;
                    } else {
                        break;
                    }
                }
                pure_inst_off[pure_len] = i as u8;
                pure_pc_off[pure_len] = cur_offs[i];
                if run >= 2 {
                    let packed = m_sreg | (x_sreg << 1) | (x_rreg << 2);
                    pure_body[pure_len] = PureOp::MaddLdaxN { packed, count: run as u8 };
                } else {
                    pure_body[pure_len] = PureOp::MaddLdax { m_sreg, x_sreg, x_rreg };
                }
                pure_len += 1;
                writes_prod = true;
                ends_with_clrp = false;
                i += run;
                continue;
            }

            if let Some(pop) = compile_pure_op(fast) {
                // Fuse adjacent 1-word `PureOp` pairs into compact 4-byte 2-op super-ops.
                if i + 1 < count
                    && raw_insts[i].size == 1
                    && raw_insts[i + 1].size == 1
                    && let next_fast = compile_fast_op(raw_insts[i + 1], dead_sr_flags[i + 1])
                    && let Some(next_pop) = compile_pure_op(next_fast)
                    && let Some((fused, fused_writes_prod)) = fuse_pure_pair(pop, next_pop)
                {
                    body[i + 1] = LoopInst { op: next_fast, next_off: next_offs[i + 1] };
                    pure_inst_off[pure_len] = i as u8;
                    pure_pc_off[pure_len] = cur_offs[i];
                    pure_body[pure_len] = fused;
                    pure_len += 1;
                    if fused_writes_prod {
                        writes_prod = true;
                        ends_with_clrp = false;
                    }
                    i += 2;
                    continue;
                }

                pure_inst_off[pure_len] = i as u8;
                pure_pc_off[pure_len] = cur_offs[i];
                pure_body[pure_len] = pop;
                pure_len += 1;
                match pop {
                    PureOp::ClrpLdax { .. } => {
                        writes_prod = true;
                        ends_with_clrp = true;
                    }
                    PureOp::MaddLdax { .. }
                    | PureOp::MaddLdaxN { .. }
                    | PureOp::MaddS { .. }
                    | PureOp::Madd { .. }
                    | PureOp::MulmvzLdax { .. }
                    | PureOp::MulcacLdax { .. }
                    | PureOp::MaddcS { .. }
                    | PureOp::MulxacL { .. }
                    | PureOp::MulmvzSl { .. }
                    | PureOp::AddrLMulmvzSl { .. }
                    | PureOp::AsrnrxMvMulxacL { .. }
                    | PureOp::LslAslMaddcS { .. }
                    | PureOp::MulcacLdaxMovrS { .. } => {
                        writes_prod = true;
                        ends_with_clrp = false;
                    }
                    _ => {}
                }
            } else {
                pure_ok = false;
            }
        }
        i += 1;
    }

    dsp.hw_loop_cache[slot] = CompiledLoop {
        start_pc,
        end_pc,
        body_insts: count as u16,
        writes_wr,
        pure_ok,
        writes_prod,
        ends_with_clrp,
        pure_len: pure_len as u8,
        pure_inst_off,
        pure_pc_off,
        pure_body,
        body,
    };
    (count > 0).then_some(slot)
}

/// Pre-decoded fused micro-op for hot straight-line hardware loops (`<= 32`
/// instructions), collapsing `(MainOp, ExtOp)` pairs into a single dispatch arm
/// with pre-extracted register indices and zero `ExtWb` boxing.
#[derive(Clone, Copy)]
pub(crate) enum FastOp {
    MaddLdax { m_sreg: u8, x_sreg: u8, x_rreg: u8 },
    MaddS { m_sreg: u8, s_dreg: u8, s_sreg: u8 },
    Madd { m_sreg: u8 },
    ClrpLdax { x_sreg: u8, x_rreg: u8 },
    Movpz { dreg: u8, dead_sr: bool },
    Srri { dreg: u8, sreg: u8 },
    AddaxS { dreg: u8, sreg: u8, s_dreg: u8, s_sreg: u8, dead_sr: bool },
    MulmvzLdax { rreg: u8, sreg: u8, x_sreg: u8, x_rreg: u8, dead_sr: bool },
    AddaxLdax { dreg: u8, sreg: u8, x_sreg: u8, x_rreg: u8, dead_sr: bool },
    MulcacLdax { rreg: u8, treg: u8, sreg: u8, x_sreg: u8, x_rreg: u8, dead_sr: bool },
    MovrS { areg: u8, sreg: u8, s_dreg: u8, s_sreg: u8, dead_sr: bool },
    MaddcS { treg: u8, sreg: u8, s_dreg: u8, s_sreg: u8 },
    AsrnrxMv { dreg: u8, sreg: u8, mv_sreg: u8, mv_dreg: u8, dead_sr: bool },
    MulxacL { rreg: u8, treg: u8, sreg: u8, l_sreg: u8, l_dreg: u8, dead_sr: bool },
    AddrL { dreg: u8, sreg: u8, l_sreg: u8, l_dreg: u8, dead_sr: bool },
    MulmvzSl { rreg: u8, sreg: u8, sl_sreg: u8, sl_dreg: u8, dead_sr: bool },
    AndrL { dreg: u8, sreg: u8, l_sreg: u8, l_dreg: u8, dead_sr: bool },
    AndrLn { dreg: u8, sreg: u8, l_sreg: u8, l_dreg: u8, dead_sr: bool },
    Andr { dreg: u8, sreg: u8, dead_sr: bool },
    LsrnrxS { dreg: u8, sreg: u8, s_dreg: u8, s_sreg: u8, dead_sr: bool },
    LslAsl { reg: u8, shift: u8, dead_sr: bool },
    Addax { dreg: u8, sreg: u8, dead_sr: bool },
    Mrr { dreg: u8, sreg: u8 },
    Lrri { dreg: u8, sreg: u8 },
    Generic { main: MainOp, ext: ExtOp, opc: u16, imm: u16, dead_sr: bool },
}

/// Compact 4-byte fused micro-op for pure DRAM/COEF straight-line loops.
/// Any cold IFX access (`addr >= 0xF000`) bails out cleanly before mutating
/// architectural state so `run_cycles` executes the IFX instruction normally.
#[derive(Clone, Copy)]
pub(crate) enum PureOp {
    MaddLdax { m_sreg: u8, x_sreg: u8, x_rreg: u8 },
    MaddLdaxN { packed: u8, count: u8 },
    MaddS { m_sreg: u8, s_dreg: u8, s_sreg: u8 },
    Madd { m_sreg: u8 },
    ClrpLdax { x_sreg: u8, x_rreg: u8 },
    Movpz { packed: u8 },
    Srri { dreg: u8, sreg: u8 },
    AddaxS { packed: u8, s_dreg: u8, s_sreg: u8 },
    MulmvzLdax { packed: u8, x_sreg: u8, x_rreg: u8 },
    AddaxLdax { packed: u8, x_sreg: u8, x_rreg: u8 },
    MulcacLdax { packed: u8, x_sreg: u8, x_rreg: u8 },
    MovrS { packed: u8, s_dreg: u8, s_sreg: u8 },
    MaddcS { packed: u8, s_dreg: u8, s_sreg: u8 },
    AsrnrxMv { packed: u8, mv_sreg: u8, mv_dreg: u8 },
    MulxacL { packed: u8, l_sreg: u8, l_dreg: u8 },
    AddrL { packed: u8, l_sreg: u8, l_dreg: u8 },
    MulmvzSl { packed: u8, sl_sreg: u8, sl_dreg: u8 },
    AndrL { packed: u8, l_sreg: u8, l_dreg: u8 },
    AndrLn { packed: u8, l_sreg: u8, l_dreg: u8 },
    Andr { packed: u8 },
    LsrnrxS { packed: u8, s_dreg: u8, s_sreg: u8 },
    LslAsl { packed: u8, shift: u8 },
    Addax { packed: u8 },
    Mrr { dreg: u8, sreg: u8 },
    Lrri { dreg: u8, sreg: u8 },
    AddrLMulmvzSl { bits: u16 },
    AndrLLsrnrxS { bits: u16 },
    AsrnrxMvMulxacL { bits: u16 },
    LslAslMaddcS { bits: u16 },
    LslAslMovrS { bits: u16 },
    MulcacLdaxMovrS { bits: u16 },
}

#[inline]
fn fuse_pure_pair(a: PureOp, b: PureOp) -> Option<(PureOp, bool)> {
    match (a, b) {
        (
            PureOp::AddrL { packed: p1, l_sreg, l_dreg },
            PureOp::MulmvzSl { packed: p2, sl_sreg, sl_dreg },
        ) => {
            let dreg = (p1 & 1) as u16;
            let sreg = ((p1 >> 1) & 3) as u16;
            let dsr1 = ((p1 >> 3) & 1) as u16;
            let rreg = (p2 & 1) as u16;
            let msreg = ((p2 >> 1) & 1) as u16;
            let dsr2 = ((p2 >> 2) & 1) as u16;
            let bits = dreg
                | (sreg << 1)
                | (u16::from(l_sreg & 3) << 3)
                | (u16::from(l_dreg & 7) << 5)
                | (dsr1 << 8)
                | (rreg << 9)
                | (msreg << 10)
                | (u16::from(sl_sreg & 1) << 11)
                | (u16::from(sl_dreg & 3) << 12)
                | (dsr2 << 14);
            Some((PureOp::AddrLMulmvzSl { bits }, true))
        }
        (
            PureOp::AndrL { packed: p1, l_sreg, l_dreg },
            PureOp::LsrnrxS { packed: p2, s_dreg, s_sreg },
        ) => {
            let d1 = (p1 & 1) as u16;
            let s1 = ((p1 >> 1) & 1) as u16;
            let dsr1 = ((p1 >> 2) & 1) as u16;
            let d2 = (p2 & 1) as u16;
            let s2 = ((p2 >> 1) & 1) as u16;
            let dsr2 = ((p2 >> 2) & 1) as u16;
            let bits = d1
                | (s1 << 1)
                | (u16::from(l_sreg & 3) << 2)
                | (u16::from(l_dreg & 7) << 4)
                | (dsr1 << 7)
                | (d2 << 8)
                | (s2 << 9)
                | (u16::from(s_dreg & 3) << 10)
                | (u16::from(s_sreg & 3) << 12)
                | (dsr2 << 14);
            Some((PureOp::AndrLLsrnrxS { bits }, false))
        }
        (
            PureOp::AsrnrxMv { packed: p1, mv_sreg, mv_dreg },
            PureOp::MulxacL { packed: p2, l_sreg, l_dreg },
        ) => {
            let d1 = (p1 & 1) as u16;
            let s1 = ((p1 >> 1) & 1) as u16;
            let dsr1 = ((p1 >> 2) & 1) as u16;
            let r2 = (p2 & 1) as u16;
            let t2 = ((p2 >> 1) & 1) as u16;
            let s2 = ((p2 >> 2) & 1) as u16;
            let dsr2 = ((p2 >> 3) & 1) as u16;
            let bits = d1
                | (s1 << 1)
                | (u16::from(mv_sreg & 3) << 2)
                | (u16::from(mv_dreg & 3) << 4)
                | (dsr1 << 6)
                | (r2 << 7)
                | (t2 << 8)
                | (s2 << 9)
                | (u16::from(l_sreg & 3) << 10)
                | (u16::from(l_dreg & 7) << 12)
                | (dsr2 << 15);
            Some((PureOp::AsrnrxMvMulxacL { bits }, true))
        }
        (PureOp::LslAsl { packed: p1, shift }, PureOp::MaddcS { packed: p2, s_dreg, s_sreg }) => {
            let r1 = (p1 & 1) as u16;
            let dsr1 = ((p1 >> 1) & 1) as u16;
            let t2 = (p2 & 1) as u16;
            let s2 = ((p2 >> 1) & 1) as u16;
            let bits = r1
                | (u16::from(shift & 0x3f) << 1)
                | (dsr1 << 7)
                | (t2 << 8)
                | (s2 << 9)
                | (u16::from(s_dreg & 3) << 10)
                | (u16::from(s_sreg & 3) << 12);
            Some((PureOp::LslAslMaddcS { bits }, true))
        }
        (PureOp::LslAsl { packed: p1, shift }, PureOp::MovrS { packed: p2, s_dreg, s_sreg }) => {
            let r1 = (p1 & 1) as u16;
            let dsr1 = ((p1 >> 1) & 1) as u16;
            let a2 = (p2 & 1) as u16;
            let s2 = ((p2 >> 1) & 3) as u16;
            let dsr2 = ((p2 >> 3) & 1) as u16;
            let bits = r1
                | (u16::from(shift & 0x3f) << 1)
                | (dsr1 << 7)
                | (a2 << 8)
                | (s2 << 9)
                | (u16::from(s_dreg & 3) << 11)
                | (u16::from(s_sreg & 3) << 13)
                | (dsr2 << 15);
            Some((PureOp::LslAslMovrS { bits }, false))
        }
        (
            PureOp::MulcacLdax { packed: p1, x_sreg, x_rreg },
            PureOp::MovrS { packed: p2, s_dreg, s_sreg },
        ) => {
            let r1 = (p1 & 1) as u16;
            let t1 = ((p1 >> 1) & 1) as u16;
            let s1 = ((p1 >> 2) & 1) as u16;
            let dsr1 = ((p1 >> 3) & 1) as u16;
            let a2 = (p2 & 1) as u16;
            let s2 = ((p2 >> 1) & 3) as u16;
            let dsr2 = ((p2 >> 3) & 1) as u16;
            let bits = r1
                | (t1 << 1)
                | (s1 << 2)
                | (u16::from(x_sreg & 1) << 3)
                | (u16::from(x_rreg & 1) << 4)
                | (dsr1 << 5)
                | (a2 << 6)
                | (s2 << 7)
                | (u16::from(s_dreg & 3) << 9)
                | (u16::from(s_sreg & 3) << 11)
                | (dsr2 << 13);
            Some((PureOp::MulcacLdaxMovrS { bits }, true))
        }
        _ => None,
    }
}

impl PureOp {
    pub(crate) const EMPTY: Self = Self::Andr { packed: 0 };
}

/// Entry stored in `CompiledLoop` for a straight-line hardware loop.
#[derive(Clone, Copy)]
pub(crate) struct LoopInst {
    op: FastOp,
    next_off: u16,
}

impl LoopInst {
    pub(crate) const EMPTY: Self = Self {
        op: FastOp::Generic {
            main: MainOp::Nop,
            ext: ExtOp::NopExt,
            opc: 0,
            imm: 0,
            dead_sr: false,
        },
        next_off: 0,
    };
}

/// Cached compiled straight-line hardware loop body (`<= 32` instructions).
#[derive(Clone, Copy)]
pub(crate) struct CompiledLoop {
    pub(crate) start_pc: u16,
    pub(crate) end_pc: u16,
    pub(crate) body_insts: u16,
    pub(crate) writes_wr: bool,
    pub(crate) pure_ok: bool,
    pub(crate) writes_prod: bool,
    pub(crate) ends_with_clrp: bool,
    pub(crate) pure_len: u8,
    pub(crate) pure_inst_off: [u8; 32],
    pub(crate) pure_pc_off: [u16; 32],
    pub(crate) pure_body: [PureOp; 32],
    pub(crate) body: [LoopInst; 32],
}

impl CompiledLoop {
    pub(crate) const EMPTY: Self = Self {
        start_pc: 0xffff,
        end_pc: 0xffff,
        body_insts: 0,
        writes_wr: false,
        pure_ok: false,
        writes_prod: false,
        ends_with_clrp: false,
        pure_len: 0,
        pure_inst_off: [0; 32],
        pure_pc_off: [0; 32],
        pure_body: [PureOp::EMPTY; 32],
        body: [LoopInst::EMPTY; 32],
    };
}

impl std::fmt::Debug for CompiledLoop {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CompiledLoop")
            .field("start_pc", &self.start_pc)
            .field("end_pc", &self.end_pc)
            .field("body_insts", &self.body_insts)
            .finish()
    }
}

#[inline]
const fn is_pure_read_reg(reg: u8) -> bool {
    matches!(reg, 0x00..=0x0b | 0x10..=0x11 | 0x18..=0x1f)
}

#[inline]
const fn is_pure_write_reg(reg: u8) -> bool {
    matches!(reg, 0x00..=0x07 | 0x10..=0x11 | 0x18..=0x1f)
}

#[inline]
const fn compile_pure_op(op: FastOp) -> Option<PureOp> {
    match op {
        FastOp::MaddLdax { m_sreg, x_sreg, x_rreg } => {
            Some(PureOp::MaddLdax { m_sreg, x_sreg, x_rreg })
        }
        FastOp::MaddS { m_sreg, s_dreg, s_sreg } => Some(PureOp::MaddS { m_sreg, s_dreg, s_sreg }),
        FastOp::Madd { m_sreg } => Some(PureOp::Madd { m_sreg }),
        FastOp::ClrpLdax { x_sreg, x_rreg } => Some(PureOp::ClrpLdax { x_sreg, x_rreg }),
        FastOp::Movpz { dreg, dead_sr } => {
            Some(PureOp::Movpz { packed: dreg | ((dead_sr as u8) << 1) })
        }
        FastOp::Srri { dreg, sreg } => {
            if is_pure_read_reg(sreg) {
                Some(PureOp::Srri { dreg, sreg })
            } else {
                None
            }
        }
        FastOp::AddaxS { dreg, sreg, s_dreg, s_sreg, dead_sr } => {
            let packed = dreg | (sreg << 1) | ((dead_sr as u8) << 2);
            Some(PureOp::AddaxS { packed, s_dreg, s_sreg })
        }
        FastOp::MulmvzLdax { rreg, sreg, x_sreg, x_rreg, dead_sr } => {
            let packed = rreg | (sreg << 1) | ((dead_sr as u8) << 2);
            Some(PureOp::MulmvzLdax { packed, x_sreg, x_rreg })
        }
        FastOp::AddaxLdax { dreg, sreg, x_sreg, x_rreg, dead_sr } => {
            let packed = dreg | (sreg << 1) | ((dead_sr as u8) << 2);
            Some(PureOp::AddaxLdax { packed, x_sreg, x_rreg })
        }
        FastOp::MulcacLdax { rreg, treg, sreg, x_sreg, x_rreg, dead_sr } => {
            let packed = rreg | (treg << 1) | (sreg << 2) | ((dead_sr as u8) << 3);
            Some(PureOp::MulcacLdax { packed, x_sreg, x_rreg })
        }
        FastOp::MovrS { areg, sreg, s_dreg, s_sreg, dead_sr } => {
            let packed = areg | (sreg << 1) | ((dead_sr as u8) << 3);
            Some(PureOp::MovrS { packed, s_dreg, s_sreg })
        }
        FastOp::MaddcS { treg, sreg, s_dreg, s_sreg } => {
            let packed = treg | (sreg << 1);
            Some(PureOp::MaddcS { packed, s_dreg, s_sreg })
        }
        FastOp::AsrnrxMv { dreg, sreg, mv_sreg, mv_dreg, dead_sr } => {
            let packed = dreg | (sreg << 1) | ((dead_sr as u8) << 2);
            Some(PureOp::AsrnrxMv { packed, mv_sreg, mv_dreg })
        }
        FastOp::MulxacL { rreg, treg, sreg, l_sreg, l_dreg, dead_sr } => {
            let packed = rreg | (treg << 1) | (sreg << 2) | ((dead_sr as u8) << 3);
            Some(PureOp::MulxacL { packed, l_sreg, l_dreg })
        }
        FastOp::AddrL { dreg, sreg, l_sreg, l_dreg, dead_sr } => {
            let packed = dreg | (sreg << 1) | ((dead_sr as u8) << 3);
            Some(PureOp::AddrL { packed, l_sreg, l_dreg })
        }
        FastOp::MulmvzSl { rreg, sreg, sl_sreg, sl_dreg, dead_sr } => {
            let packed = rreg | (sreg << 1) | ((dead_sr as u8) << 2);
            Some(PureOp::MulmvzSl { packed, sl_sreg, sl_dreg })
        }
        FastOp::AndrL { dreg, sreg, l_sreg, l_dreg, dead_sr } => {
            let packed = dreg | (sreg << 1) | ((dead_sr as u8) << 2);
            Some(PureOp::AndrL { packed, l_sreg, l_dreg })
        }
        FastOp::AndrLn { dreg, sreg, l_sreg, l_dreg, dead_sr } => {
            let packed = dreg | (sreg << 1) | ((dead_sr as u8) << 2);
            Some(PureOp::AndrLn { packed, l_sreg, l_dreg })
        }
        FastOp::Andr { dreg, sreg, dead_sr } => {
            let packed = dreg | (sreg << 1) | ((dead_sr as u8) << 2);
            Some(PureOp::Andr { packed })
        }
        FastOp::LsrnrxS { dreg, sreg, s_dreg, s_sreg, dead_sr } => {
            let packed = dreg | (sreg << 1) | ((dead_sr as u8) << 2);
            Some(PureOp::LsrnrxS { packed, s_dreg, s_sreg })
        }
        FastOp::LslAsl { reg, shift, dead_sr } => {
            let packed = reg | ((dead_sr as u8) << 1);
            Some(PureOp::LslAsl { packed, shift })
        }
        FastOp::Addax { dreg, sreg, dead_sr } => {
            let packed = dreg | (sreg << 1) | ((dead_sr as u8) << 2);
            Some(PureOp::Addax { packed })
        }
        FastOp::Mrr { dreg, sreg } => {
            if is_pure_write_reg(dreg) && is_pure_read_reg(sreg) {
                Some(PureOp::Mrr { dreg, sreg })
            } else {
                None
            }
        }
        FastOp::Lrri { dreg, sreg } => {
            if is_pure_write_reg(dreg) {
                Some(PureOp::Lrri { dreg, sreg })
            } else {
                None
            }
        }
        FastOp::Generic { .. } => None,
    }
}

#[inline]
const fn compile_fast_op(inst: DecodedInst, dead_sr: bool) -> FastOp {
    let opc = inst.opc;
    match (inst.main, inst.ext) {
        (MainOp::Madd, ExtOp::Ldax) => FastOp::MaddLdax {
            m_sreg: ((opc >> 8) & 0x1) as u8,
            x_sreg: ((opc >> 5) & 0x1) as u8,
            x_rreg: ((opc >> 4) & 0x1) as u8,
        },
        (MainOp::Madd, ExtOp::S) => FastOp::MaddS {
            m_sreg: ((opc >> 8) & 0x1) as u8,
            s_dreg: (opc & 0x3) as u8,
            s_sreg: ((opc >> 3) & 0x3) as u8,
        },
        (MainOp::Madd, ExtOp::NopExt) => FastOp::Madd { m_sreg: ((opc >> 8) & 0x1) as u8 },
        (MainOp::Clrp, ExtOp::Ldax) => {
            FastOp::ClrpLdax { x_sreg: ((opc >> 5) & 0x1) as u8, x_rreg: ((opc >> 4) & 0x1) as u8 }
        }
        (MainOp::Movpz, ExtOp::NopExt) => FastOp::Movpz { dreg: ((opc >> 8) & 0x1) as u8, dead_sr },
        (MainOp::Srri, ExtOp::NopExt) => {
            FastOp::Srri { dreg: ((opc >> 5) & 0x3) as u8, sreg: (opc & 0x1f) as u8 }
        }
        (MainOp::Addax, ExtOp::S) => FastOp::AddaxS {
            dreg: ((opc >> 8) & 0x1) as u8,
            sreg: ((opc >> 9) & 0x1) as u8,
            s_dreg: (opc & 0x3) as u8,
            s_sreg: ((opc >> 3) & 0x3) as u8,
            dead_sr,
        },
        (MainOp::Mulmvz, ExtOp::Ldax) => FastOp::MulmvzLdax {
            rreg: ((opc >> 8) & 0x1) as u8,
            sreg: ((opc >> 11) & 0x1) as u8,
            x_sreg: ((opc >> 5) & 0x1) as u8,
            x_rreg: ((opc >> 4) & 0x1) as u8,
            dead_sr,
        },
        (MainOp::Addax, ExtOp::Ldax) => FastOp::AddaxLdax {
            dreg: ((opc >> 8) & 0x1) as u8,
            sreg: ((opc >> 9) & 0x1) as u8,
            x_sreg: ((opc >> 5) & 0x1) as u8,
            x_rreg: ((opc >> 4) & 0x1) as u8,
            dead_sr,
        },
        (MainOp::Mulcac, ExtOp::Ldax) => FastOp::MulcacLdax {
            rreg: ((opc >> 8) & 0x1) as u8,
            treg: ((opc >> 11) & 0x1) as u8,
            sreg: ((opc >> 12) & 0x1) as u8,
            x_sreg: ((opc >> 5) & 0x1) as u8,
            x_rreg: ((opc >> 4) & 0x1) as u8,
            dead_sr,
        },
        (MainOp::Movr, ExtOp::S) => FastOp::MovrS {
            areg: ((opc >> 8) & 0x1) as u8,
            sreg: ((opc >> 9) & 0x3) as u8,
            s_dreg: (opc & 0x3) as u8,
            s_sreg: ((opc >> 3) & 0x3) as u8,
            dead_sr,
        },
        (MainOp::Maddc, ExtOp::S) => FastOp::MaddcS {
            treg: ((opc >> 8) & 0x1) as u8,
            sreg: ((opc >> 9) & 0x1) as u8,
            s_dreg: (opc & 0x3) as u8,
            s_sreg: ((opc >> 3) & 0x3) as u8,
        },
        (MainOp::Asrnrx, ExtOp::Mv) => FastOp::AsrnrxMv {
            dreg: ((opc >> 8) & 0x1) as u8,
            sreg: ((opc >> 9) & 0x1) as u8,
            mv_sreg: (opc & 0x3) as u8,
            mv_dreg: ((opc >> 2) & 0x3) as u8,
            dead_sr,
        },
        (MainOp::Mulxac, ExtOp::L) => FastOp::MulxacL {
            rreg: ((opc >> 8) & 0x1) as u8,
            treg: ((opc >> 11) & 0x1) as u8,
            sreg: ((opc >> 12) & 0x1) as u8,
            l_sreg: (opc & 0x3) as u8,
            l_dreg: ((opc >> 3) & 0x7) as u8,
            dead_sr,
        },
        (MainOp::Addr, ExtOp::L) => FastOp::AddrL {
            dreg: ((opc >> 8) & 0x1) as u8,
            sreg: ((opc >> 9) & 0x3) as u8,
            l_sreg: (opc & 0x3) as u8,
            l_dreg: ((opc >> 3) & 0x7) as u8,
            dead_sr,
        },
        (MainOp::Mulmvz, ExtOp::Sl) => FastOp::MulmvzSl {
            rreg: ((opc >> 8) & 0x1) as u8,
            sreg: ((opc >> 11) & 0x1) as u8,
            sl_sreg: (opc & 0x1) as u8,
            sl_dreg: ((opc >> 4) & 0x3) as u8,
            dead_sr,
        },
        (MainOp::Andr, ExtOp::L) => FastOp::AndrL {
            dreg: ((opc >> 8) & 0x1) as u8,
            sreg: ((opc >> 9) & 0x1) as u8,
            l_sreg: (opc & 0x3) as u8,
            l_dreg: ((opc >> 3) & 0x7) as u8,
            dead_sr,
        },
        (MainOp::Andr, ExtOp::Ln) => FastOp::AndrLn {
            dreg: ((opc >> 8) & 0x1) as u8,
            sreg: ((opc >> 9) & 0x1) as u8,
            l_sreg: (opc & 0x3) as u8,
            l_dreg: ((opc >> 3) & 0x7) as u8,
            dead_sr,
        },
        (MainOp::Andr, ExtOp::NopExt) => {
            FastOp::Andr { dreg: ((opc >> 8) & 0x1) as u8, sreg: ((opc >> 9) & 0x1) as u8, dead_sr }
        }
        (MainOp::Lsrnrx, ExtOp::S) => FastOp::LsrnrxS {
            dreg: ((opc >> 8) & 0x1) as u8,
            sreg: ((opc >> 9) & 0x1) as u8,
            s_dreg: (opc & 0x3) as u8,
            s_sreg: ((opc >> 3) & 0x3) as u8,
            dead_sr,
        },
        (MainOp::Lsl | MainOp::Asl, ExtOp::NopExt) => {
            FastOp::LslAsl { reg: ((opc >> 8) & 0x1) as u8, shift: (opc & 0x3f) as u8, dead_sr }
        }
        (MainOp::Addax, ExtOp::NopExt) => FastOp::Addax {
            dreg: ((opc >> 8) & 0x1) as u8,
            sreg: ((opc >> 9) & 0x1) as u8,
            dead_sr,
        },
        (MainOp::Mrr, ExtOp::NopExt) => {
            FastOp::Mrr { dreg: ((opc >> 5) & 0x1f) as u8, sreg: (opc & 0x1f) as u8 }
        }
        (MainOp::Lrri, ExtOp::NopExt) => {
            FastOp::Lrri { dreg: (opc & 0x1f) as u8, sreg: ((opc >> 5) & 0x3) as u8 }
        }
        _ => FastOp::Generic { main: inst.main, ext: inst.ext, opc, imm: inst.imm, dead_sr },
    }
}

#[cold]
#[inline(never)]
fn read_ifx_cold(dsp: &mut DspLle, addr: u16, dma: &dyn DmaMemory, slow_event: &mut bool) -> u16 {
    *slow_event = true;
    dsp.read_ifx(addr, dma)
}

#[cold]
#[inline(never)]
fn write_ifx_cold(
    dsp: &mut DspLle,
    addr: u16,
    val: u16,
    dma: &mut dyn DmaMemory,
    slow_event: &mut bool,
) {
    *slow_event = true;
    dsp.write_ifx(addr, val, dma);
}

#[inline(always)]
fn read_dmem_loop(dsp: &mut DspLle, addr: u16, dma: &dyn DmaMemory, slow_event: &mut bool) -> u16 {
    if addr < 0x1000 {
        dsp.dram[usize::from(addr)]
    } else if addr < 0x2000 {
        dsp.coef[usize::from(addr & 0x07ff)]
    } else if addr >= 0xf000 {
        read_ifx_cold(dsp, addr, dma, slow_event)
    } else {
        0
    }
}

#[inline(always)]
fn write_dmem_loop(
    dsp: &mut DspLle,
    addr: u16,
    val: u16,
    dma: &mut dyn DmaMemory,
    slow_event: &mut bool,
) {
    if addr < 0x1000 {
        dsp.dram[usize::from(addr)] = val;
    } else if addr >= 0xf000 {
        write_ifx_cold(dsp, addr, val, dma, slow_event);
    }
}

#[inline(always)]
fn write_ext_ax(dsp: &mut DspLle, idx: u8, val: u16) {
    match idx {
        0 => dsp.ax_l[0] = val,
        1 => dsp.ax_l[1] = val,
        2 => dsp.ax_h[0] = val,
        _ => dsp.ax_h[1] = val,
    }
}

#[inline(always)]
fn write_ext_l_dst(dsp: &mut DspLle, dreg: u8, val: u16, mode_40: bool) {
    match dreg {
        0 => dsp.ax_l[0] = val,
        1 => dsp.ax_l[1] = val,
        2 => dsp.ax_h[0] = val,
        3 => dsp.ax_h[1] = val,
        4 => dsp.set_ac_l(0, val),
        5 => dsp.set_ac_l(1, val),
        6 => {
            if mode_40 {
                dsp.ac[0] = i64::from(val as i16) << 16;
            } else {
                dsp.set_ac_m(0, val);
            }
        }
        _ => {
            if mode_40 {
                dsp.ac[1] = i64::from(val as i16) << 16;
            } else {
                dsp.set_ac_m(1, val);
            }
        }
    }
}

#[inline(always)]
fn read_ax_i16_shl16(dsp: &DspLle, sreg: u8) -> i64 {
    let raw = match sreg {
        0 => dsp.ax_l[0],
        1 => dsp.ax_l[1],
        2 => dsp.ax_h[0],
        _ => dsp.ax_h[1],
    };
    i64::from(raw as i16) << 16
}

const fn may_write_wr(main: MainOp, opc: u16) -> bool {
    let dst = match main {
        MainOp::Lri | MainOp::Lr | MainOp::Lrr | MainOp::Lrrd | MainOp::Lrri | MainOp::Lrrn => {
            (opc & 0x1f) as usize
        }
        MainOp::Mrr => ((opc >> 5) & 0x1f) as usize,
        _ => return false,
    };
    dst >= crate::lle::DSP_REG_WR0 && dst <= crate::lle::DSP_REG_WR3
}

#[inline(always)]
fn mul_signed_hoisted(a: u16, b: u16, mul_shift: u32) -> i64 {
    (i64::from(a as i16) * i64::from(b as i16)) << mul_shift
}

#[inline(always)]
fn mul_mulx_hoisted(
    axh0: u8,
    axh1: u8,
    val1: u16,
    val2: u16,
    mul_shift: u32,
    mul_unsigned: bool,
) -> i64 {
    let prod = match (axh0, axh1) {
        (0, 0) if mul_unsigned => i64::from(u32::from(val1).wrapping_mul(u32::from(val2))),
        (0, 1) if mul_unsigned => i64::from(val1) * i64::from(val2 as i16),
        (1, 0) if mul_unsigned => i64::from(val2) * i64::from(val1 as i16),
        _ => i64::from(val1 as i16) * i64::from(val2 as i16),
    };
    prod << mul_shift
}

#[inline(never)]
fn execute_main_fallback(
    dsp: &mut DspLle,
    op: MainOp,
    opc: u16,
    imm: u16,
    dma: &mut dyn DmaMemory,
    skip_sr: bool,
) {
    execute_main(dsp, op, opc, imm, dma, skip_sr);
}

/// Executes a single straight-line-safe DSP `MainOp` using hoisted `prod_val` and
/// hoisted `SR` mode bits (`mul_shift`, `mul_unsigned`), keeping only the hot
/// inner-loop ALU/MAC/shift/load opcodes inline and delegating cold ops out-of-line.
#[inline(always)]
#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn execute_main_straight(
    dsp: &mut DspLle,
    op: MainOp,
    opc: u16,
    imm: u16,
    dma: &mut dyn DmaMemory,
    skip_sr: bool,
    mul_shift: u32,
    mul_unsigned: bool,
    prod_val: &mut i64,
    prod_dirty: &mut bool,
    prod_clrp: &mut bool,
) {
    match op {
        MainOp::Nop | MainOp::Nx => {}
        MainOp::Madd => {
            let sreg = usize::from((opc >> 8) & 0x1);
            let p = mul_signed_hoisted(dsp.ax_l[sreg], dsp.ax_h[sreg], mul_shift);
            *prod_val = convert_long_acc(prod_val.wrapping_add(p));
            *prod_dirty = true;
            *prod_clrp = false;
        }
        MainOp::Msub => {
            let sreg = usize::from((opc >> 8) & 0x1);
            let p = mul_signed_hoisted(dsp.ax_l[sreg], dsp.ax_h[sreg], mul_shift);
            *prod_val = convert_long_acc(prod_val.wrapping_sub(p));
            *prod_dirty = true;
            *prod_clrp = false;
        }
        MainOp::Maddc => {
            let treg = usize::from((opc >> 8) & 0x1);
            let sreg = usize::from((opc >> 9) & 0x1);
            let p = mul_signed_hoisted(dsp.ac_m(sreg), dsp.ax_h[treg], mul_shift);
            *prod_val = convert_long_acc(prod_val.wrapping_add(p));
            *prod_dirty = true;
            *prod_clrp = false;
        }
        MainOp::Msubc => {
            let treg = usize::from((opc >> 8) & 0x1);
            let sreg = usize::from((opc >> 9) & 0x1);
            let p = mul_signed_hoisted(dsp.ac_m(sreg), dsp.ax_h[treg], mul_shift);
            *prod_val = convert_long_acc(prod_val.wrapping_sub(p));
            *prod_dirty = true;
            *prod_clrp = false;
        }
        MainOp::Maddx => {
            let treg = (opc >> 8) & 0x1;
            let sreg = (opc >> 9) & 0x1;
            let v1 = if sreg == 0 { dsp.ax_l[0] } else { dsp.ax_h[0] };
            let v2 = if treg == 0 { dsp.ax_l[1] } else { dsp.ax_h[1] };
            let p = mul_signed_hoisted(v1, v2, mul_shift);
            *prod_val = convert_long_acc(prod_val.wrapping_add(p));
            *prod_dirty = true;
            *prod_clrp = false;
        }
        MainOp::Msubx => {
            let treg = (opc >> 8) & 0x1;
            let sreg = (opc >> 9) & 0x1;
            let v1 = if sreg == 0 { dsp.ax_l[0] } else { dsp.ax_h[0] };
            let v2 = if treg == 0 { dsp.ax_l[1] } else { dsp.ax_h[1] };
            let p = mul_signed_hoisted(v1, v2, mul_shift);
            *prod_val = convert_long_acc(prod_val.wrapping_sub(p));
            *prod_dirty = true;
            *prod_clrp = false;
        }
        MainOp::Mulmvz => {
            let rreg = usize::from((opc >> 8) & 0x1);
            let sreg = usize::from((opc >> 11) & 0x1);
            let acc = round_long_acc(*prod_val);
            *prod_val =
                convert_long_acc(mul_signed_hoisted(dsp.ax_l[sreg], dsp.ax_h[sreg], mul_shift));
            *prod_dirty = true;
            *prod_clrp = false;
            dsp.set_long_acc(rreg, acc);
            if !skip_sr {
                let res = dsp.ac[rreg];
                dsp.update_sr64(res, false, false);
            }
        }
        MainOp::Mulcac => {
            let rreg = usize::from((opc >> 8) & 0x1);
            let treg = usize::from((opc >> 11) & 0x1);
            let sreg = usize::from((opc >> 12) & 0x1);
            let acc = dsp.ac[rreg].wrapping_add(*prod_val);
            *prod_val =
                convert_long_acc(mul_signed_hoisted(dsp.ac_m(sreg), dsp.ax_h[treg], mul_shift));
            *prod_dirty = true;
            *prod_clrp = false;
            dsp.set_long_acc(rreg, acc);
            if !skip_sr {
                let res = dsp.ac[rreg];
                dsp.update_sr64(res, false, false);
            }
        }
        MainOp::Mulxac => {
            let rreg = usize::from((opc >> 8) & 0x1);
            let treg = ((opc >> 11) & 0x1) as u8;
            let sreg = ((opc >> 12) & 0x1) as u8;
            let acc = dsp.ac[rreg].wrapping_add(*prod_val);
            let v1 = if sreg == 0 { dsp.ax_l[0] } else { dsp.ax_h[0] };
            let v2 = if treg == 0 { dsp.ax_l[1] } else { dsp.ax_h[1] };
            *prod_val =
                convert_long_acc(mul_mulx_hoisted(sreg, treg, v1, v2, mul_shift, mul_unsigned));
            *prod_dirty = true;
            *prod_clrp = false;
            dsp.set_long_acc(rreg, acc);
            if !skip_sr {
                let res = dsp.ac[rreg];
                dsp.update_sr64(res, false, false);
            }
        }
        MainOp::Mulac => {
            let rreg = usize::from((opc >> 8) & 0x1);
            let sreg = usize::from((opc >> 11) & 0x1);
            let acc = dsp.ac[rreg].wrapping_add(*prod_val);
            *prod_val =
                convert_long_acc(mul_signed_hoisted(dsp.ax_l[sreg], dsp.ax_h[sreg], mul_shift));
            *prod_dirty = true;
            *prod_clrp = false;
            dsp.set_long_acc(rreg, acc);
            if !skip_sr {
                let res = dsp.ac[rreg];
                dsp.update_sr64(res, false, false);
            }
        }
        MainOp::Mulmv => {
            let rreg = usize::from((opc >> 8) & 0x1);
            let sreg = usize::from((opc >> 11) & 0x1);
            let acc = *prod_val;
            *prod_val =
                convert_long_acc(mul_signed_hoisted(dsp.ax_l[sreg], dsp.ax_h[sreg], mul_shift));
            *prod_dirty = true;
            *prod_clrp = false;
            dsp.set_long_acc(rreg, acc);
            if !skip_sr {
                let res = dsp.ac[rreg];
                dsp.update_sr64(res, false, false);
            }
        }
        MainOp::Mulcmvz => {
            let rreg = usize::from((opc >> 8) & 0x1);
            let treg = usize::from((opc >> 11) & 0x1);
            let sreg = usize::from((opc >> 12) & 0x1);
            let acc = round_long_acc(*prod_val);
            *prod_val =
                convert_long_acc(mul_signed_hoisted(dsp.ac_m(sreg), dsp.ax_h[treg], mul_shift));
            *prod_dirty = true;
            *prod_clrp = false;
            dsp.set_long_acc(rreg, acc);
            if !skip_sr {
                let res = dsp.ac[rreg];
                dsp.update_sr64(res, false, false);
            }
        }
        MainOp::Mulcmv => {
            let rreg = usize::from((opc >> 8) & 0x1);
            let treg = usize::from((opc >> 11) & 0x1);
            let sreg = usize::from((opc >> 12) & 0x1);
            let acc = *prod_val;
            *prod_val =
                convert_long_acc(mul_signed_hoisted(dsp.ac_m(sreg), dsp.ax_h[treg], mul_shift));
            *prod_dirty = true;
            *prod_clrp = false;
            dsp.set_long_acc(rreg, acc);
            if !skip_sr {
                let res = dsp.ac[rreg];
                dsp.update_sr64(res, false, false);
            }
        }
        MainOp::Mulxmvz => {
            let rreg = usize::from((opc >> 8) & 0x1);
            let treg = ((opc >> 11) & 0x1) as u8;
            let sreg = ((opc >> 12) & 0x1) as u8;
            let acc = round_long_acc(*prod_val);
            let v1 = if sreg == 0 { dsp.ax_l[0] } else { dsp.ax_h[0] };
            let v2 = if treg == 0 { dsp.ax_l[1] } else { dsp.ax_h[1] };
            *prod_val =
                convert_long_acc(mul_mulx_hoisted(sreg, treg, v1, v2, mul_shift, mul_unsigned));
            *prod_dirty = true;
            *prod_clrp = false;
            dsp.set_long_acc(rreg, acc);
            if !skip_sr {
                let res = dsp.ac[rreg];
                dsp.update_sr64(res, false, false);
            }
        }
        MainOp::Mulxmv => {
            let rreg = usize::from((opc >> 8) & 0x1);
            let treg = ((opc >> 11) & 0x1) as u8;
            let sreg = ((opc >> 12) & 0x1) as u8;
            let acc = *prod_val;
            let v1 = if sreg == 0 { dsp.ax_l[0] } else { dsp.ax_h[0] };
            let v2 = if treg == 0 { dsp.ax_l[1] } else { dsp.ax_h[1] };
            *prod_val =
                convert_long_acc(mul_mulx_hoisted(sreg, treg, v1, v2, mul_shift, mul_unsigned));
            *prod_dirty = true;
            *prod_clrp = false;
            dsp.set_long_acc(rreg, acc);
            if !skip_sr {
                let res = dsp.ac[rreg];
                dsp.update_sr64(res, false, false);
            }
        }
        MainOp::Mul => {
            let sreg = usize::from((opc >> 11) & 0x1);
            *prod_val =
                convert_long_acc(mul_signed_hoisted(dsp.ax_h[sreg], dsp.ax_l[sreg], mul_shift));
            *prod_dirty = true;
            *prod_clrp = false;
        }
        MainOp::Mulc => {
            let treg = usize::from((opc >> 11) & 0x1);
            let sreg = usize::from((opc >> 12) & 0x1);
            *prod_val =
                convert_long_acc(mul_signed_hoisted(dsp.ac_m(sreg), dsp.ax_h[treg], mul_shift));
            *prod_dirty = true;
            *prod_clrp = false;
        }
        MainOp::Mulx => {
            let treg = ((opc >> 11) & 0x1) as u8;
            let sreg = ((opc >> 12) & 0x1) as u8;
            let v1 = if sreg == 0 { dsp.ax_l[0] } else { dsp.ax_h[0] };
            let v2 = if treg == 0 { dsp.ax_l[1] } else { dsp.ax_h[1] };
            *prod_val =
                convert_long_acc(mul_mulx_hoisted(sreg, treg, v1, v2, mul_shift, mul_unsigned));
            *prod_dirty = true;
            *prod_clrp = false;
        }
        MainOp::Mulaxh => {
            let val = dsp.ax_h[0];
            *prod_val = convert_long_acc(mul_signed_hoisted(val, val, mul_shift));
            *prod_dirty = true;
            *prod_clrp = false;
        }
        MainOp::Clrp => {
            *prod_val = 0;
            *prod_dirty = false;
            *prod_clrp = true;
        }
        MainOp::Addp => {
            let dreg = usize::from((opc >> 8) & 0x1);
            let acc = dsp.ac[dreg];
            let p = *prod_val;
            dsp.set_long_acc(dreg, acc.wrapping_add(p));
            let res = dsp.ac[dreg];
            dsp.update_sr64_add(acc, p, res);
        }
        MainOp::Subp => {
            let dreg = usize::from((opc >> 8) & 0x1);
            let acc = dsp.ac[dreg];
            let p = *prod_val;
            dsp.set_long_acc(dreg, acc.wrapping_sub(p));
            let res = dsp.ac[dreg];
            dsp.update_sr64_sub(acc, p, res);
        }
        MainOp::Movp => {
            let dreg = usize::from((opc >> 8) & 0x1);
            dsp.set_long_acc(dreg, *prod_val);
            if !skip_sr {
                let res = dsp.ac[dreg];
                dsp.update_sr64(res, false, false);
            }
        }
        MainOp::Movnp => {
            let dreg = usize::from((opc >> 8) & 0x1);
            dsp.set_long_acc(dreg, prod_val.wrapping_neg());
            if !skip_sr {
                let res = dsp.ac[dreg];
                dsp.update_sr64(res, false, false);
            }
        }
        MainOp::Movpz => {
            let dreg = usize::from((opc >> 8) & 0x1);
            let acc = round_long_acc(*prod_val);
            dsp.set_long_acc(dreg, acc);
            if !skip_sr {
                let res = dsp.ac[dreg];
                dsp.update_sr64(res, false, false);
            }
        }
        MainOp::Addpaxz => {
            let dreg = usize::from((opc >> 8) & 0x1);
            let sreg = usize::from((opc >> 9) & 0x1);
            let old_prod = *prod_val;
            let prod = round_long_acc(old_prod);
            let ax = i64::from(dsp.get_long_ax(sreg));
            let res = prod.wrapping_add(ax & !0xffff);
            dsp.set_long_acc(dreg, res);
            if !skip_sr {
                let final_res = dsp.ac[dreg];
                dsp.update_sr64(final_res, is_carry_add(old_prod, final_res), false);
            }
        }
        MainOp::Tstprod => {
            if !skip_sr {
                dsp.update_sr64(*prod_val, false, false);
            }
        }
        // Hot non-product inner-loop ALU / shift / load ops (inlined here so the loop stays compact).
        MainOp::Addax => {
            let dreg = usize::from((opc >> 8) & 0x1);
            let sreg = usize::from((opc >> 9) & 0x1);
            let acc = dsp.ac[dreg];
            let ax = i64::from(dsp.get_long_ax(sreg));
            dsp.set_long_acc(dreg, acc.wrapping_add(ax));
            let res = dsp.ac[dreg];
            dsp.update_sr64_add(acc, ax, res);
        }
        MainOp::Addr => {
            let dreg = usize::from((opc >> 8) & 0x1);
            let sreg = (opc >> 9) & 0x3;
            let acc = dsp.ac[dreg];
            let ax = match sreg {
                0 => i64::from(dsp.ax_l[0] as i16),
                1 => i64::from(dsp.ax_l[1] as i16),
                2 => i64::from(dsp.ax_h[0] as i16),
                _ => i64::from(dsp.ax_h[1] as i16),
            } << 16;
            dsp.set_long_acc(dreg, acc.wrapping_add(ax));
            let res = dsp.ac[dreg];
            dsp.update_sr64_add(acc, ax, res);
        }
        MainOp::Movr => {
            let areg = usize::from((opc >> 8) & 0x1);
            let sreg = (opc >> 9) & 0x3;
            let ax = match sreg {
                0 => i64::from(dsp.ax_l[0] as i16),
                1 => i64::from(dsp.ax_l[1] as i16),
                2 => i64::from(dsp.ax_h[0] as i16),
                _ => i64::from(dsp.ax_h[1] as i16),
            } << 16;
            dsp.set_long_acc(areg, ax);
            if !skip_sr {
                dsp.update_sr64(ax, false, false);
            }
        }
        MainOp::Andr => {
            let dreg = usize::from((opc >> 8) & 0x1);
            let sreg = usize::from((opc >> 9) & 0x1);
            let m = dsp.ac_m(dreg) & dsp.ax_h[sreg];
            dsp.set_ac_m(dreg, m);
            if !skip_sr {
                dsp.update_sr16(m as i16, false, false, is_over_s32(dsp.ac[dreg]));
            }
        }
        MainOp::Lsl | MainOp::Asl => {
            let reg = usize::from((opc >> 8) & 0x1);
            let shift = u32::from(opc & 0x3f);
            let acc = (dsp.ac[reg] as u64).wrapping_shl(shift) as i64;
            dsp.set_long_acc(reg, acc);
            if !skip_sr {
                let res = dsp.ac[reg];
                dsp.update_sr64(res, false, false);
            }
        }
        MainOp::Asrnrx => {
            let dreg = usize::from((opc >> 8) & 0x1);
            let sreg = usize::from((opc >> 9) & 0x1);
            let shift = decode_7bit_shift(dsp.ax_h[sreg]);
            let mut acc = dsp.ac[dreg];
            if shift > 0 {
                acc = acc.wrapping_shl(shift as u32);
            } else if shift < 0 {
                acc = acc.wrapping_shr((-shift) as u32);
            }
            dsp.set_long_acc(dreg, acc);
            if !skip_sr {
                let res = dsp.ac[dreg];
                dsp.update_sr64(res, false, false);
            }
        }
        MainOp::Lsrnrx => {
            let dreg = usize::from((opc >> 8) & 0x1);
            let sreg = usize::from((opc >> 9) & 0x1);
            let shift = decode_7bit_shift(dsp.ax_h[sreg]);
            let mut acc = (dsp.ac[dreg] as u64) & 0x0000_00ff_ffff_ffff;
            if shift > 0 {
                acc = acc.wrapping_shl(shift as u32);
            } else if shift < 0 {
                acc = acc.wrapping_shr((-shift) as u32);
            }
            dsp.set_long_acc(dreg, acc as i64);
            if !skip_sr {
                let res = dsp.ac[dreg];
                dsp.update_sr64(res, false, false);
            }
        }
        MainOp::Mrr => {
            let sreg = usize::from(opc & 0x1f);
            let dreg = usize::from((opc >> 5) & 0x1f);
            let val = dsp.op_read_reg(sreg);
            dsp.op_write_reg(dreg, val);
            dsp.conditional_extend_accum(dreg);
        }
        MainOp::Lrri => {
            let sreg = usize::from((opc >> 5) & 0x3);
            let dreg = usize::from(opc & 0x1f);
            let val = dsp.read_dmem(dsp.ar[sreg], dma);
            dsp.op_write_reg(dreg, val);
            dsp.conditional_extend_accum(dreg);
            dsp.ar[sreg] = dsp.inc_ar(sreg);
        }
        _ => execute_main_fallback(dsp, op, opc, imm, dma, skip_sr),
    }
}

#[inline(always)]
fn flush_hoisted_prod(dsp: &mut DspLle, prod_val: i64, prod_dirty: bool, prod_clrp: bool) {
    if prod_clrp {
        dsp.prod_l = 0x0000;
        dsp.prod_m = 0xfff0;
        dsp.prod_h = 0x00ff;
        dsp.prod_m2 = 0x0010;
    } else if prod_dirty {
        dsp.set_long_product(prod_val);
    }
}

#[inline(always)]
fn inc_ar_val<const NO_WRAP: bool>(ar: u16, wr: u16) -> u16 {
    if NO_WRAP || wr == 0xffff {
        return ar.wrapping_add(1);
    }
    let ar32 = u32::from(ar);
    let wr32 = u32::from(wr);
    let mut nar = ar32.wrapping_add(1);
    if (nar ^ ar32) > ((wr32 | 1) << 1) {
        nar = nar.wrapping_sub(wr32 + 1);
    }
    nar as u16
}

#[inline(always)]
fn increase_ar_val<const NO_WRAP: bool>(ar: u16, ix: u16, wr: u16) -> u16 {
    if NO_WRAP || wr == 0xffff {
        return ar.wrapping_add(ix);
    }
    let ar32 = u32::from(ar);
    let wr32 = u32::from(wr);
    let ix32 = i32::from(ix as i16);
    let mx = (wr32 | 1) << 1;
    let mut nar = ar32.wrapping_add(ix32 as u32);
    let dar = (nar ^ ar32 ^ (ix32 as u32)) & mx;
    if ix32 >= 0 {
        if dar > wr32 {
            nar = nar.wrapping_sub(wr32 + 1);
        }
    } else if (((nar.wrapping_add(wr32 + 1)) ^ nar) & dar) <= wr32 {
        nar = nar.wrapping_add(wr32 + 1);
    }
    nar as u16
}

#[inline(always)]
fn read_dmem_pure(dram: &[u16; 4096], coef: &[u16; 2048], addr: u16) -> u16 {
    if addr < 0x1000 {
        dram[usize::from(addr)]
    } else if addr < 0x2000 {
        coef[usize::from(addr & 0x07ff)]
    } else {
        0
    }
}

#[inline(always)]
fn write_dmem_pure(dram: &mut [u16; 4096], addr: u16, val: u16) {
    if addr < 0x1000 {
        dram[usize::from(addr)] = val;
    }
}

#[inline(always)]
const fn ac_m_local(ac: &[i64; 2], idx: usize) -> u16 {
    ((ac[idx] as u64 >> 16) & 0xffff) as u16
}

#[inline(always)]
const fn ac_m_sat_local(ac: &[i64; 2], idx: usize, mode_40: bool) -> u16 {
    let acc = ac[idx];
    if mode_40 && acc != (acc as i32) as i64 {
        if acc > 0 { 0x7fff } else { 0x8000 }
    } else {
        ((acc as u64 >> 16) & 0xffff) as u16
    }
}

#[inline(always)]
const fn read_ext_acc_local(ac: &[i64; 2], reg_off: u8, mode_40: bool) -> u16 {
    match reg_off & 0x3 {
        0 => (ac[0] as u64 & 0xffff) as u16,
        1 => (ac[1] as u64 & 0xffff) as u16,
        2 => ac_m_sat_local(ac, 0, mode_40),
        _ => ac_m_sat_local(ac, 1, mode_40),
    }
}

#[inline(always)]
fn write_ext_ax_local(ax_l: &mut [u16; 2], ax_h: &mut [u16; 2], idx: u8, val: u16) {
    match idx {
        0 => ax_l[0] = val,
        1 => ax_l[1] = val,
        2 => ax_h[0] = val,
        _ => ax_h[1] = val,
    }
}

#[inline(always)]
fn write_ext_l_dst_local(
    ax_l: &mut [u16; 2],
    ax_h: &mut [u16; 2],
    ac: &mut [i64; 2],
    dreg: u8,
    val: u16,
    mode_40: bool,
) {
    match dreg {
        0 => ax_l[0] = val,
        1 => ax_l[1] = val,
        2 => ax_h[0] = val,
        3 => ax_h[1] = val,
        4 => ac[0] = ((ac[0] as u64 & !0xffff) | u64::from(val)) as i64,
        5 => ac[1] = ((ac[1] as u64 & !0xffff) | u64::from(val)) as i64,
        6 => {
            if mode_40 {
                ac[0] = i64::from(val as i16) << 16;
            } else {
                ac[0] = ((ac[0] as u64 & !0xffff_0000) | (u64::from(val) << 16)) as i64;
            }
        }
        _ => {
            if mode_40 {
                ac[1] = i64::from(val as i16) << 16;
            } else {
                ac[1] = ((ac[1] as u64 & !0xffff_0000) | (u64::from(val) << 16)) as i64;
            }
        }
    }
}

#[inline(always)]
fn read_ax_i16_shl16_local(ax_l: &[u16; 2], ax_h: &[u16; 2], sreg: u8) -> i64 {
    let raw = match sreg {
        0 => ax_l[0],
        1 => ax_l[1],
        2 => ax_h[0],
        _ => ax_h[1],
    };
    i64::from(raw as i16) << 16
}

#[inline(always)]
const fn get_long_ax_local(ax_l: &[u16; 2], ax_h: &[u16; 2], idx: usize) -> i32 {
    (((ax_h[idx] as u32) << 16) | (ax_l[idx] as u32)) as i32
}

#[inline(always)]
fn update_sr64_local(sr: &mut u16, value: i64, carry: bool, overflow: bool) {
    let mut s = *sr & !SR_CMP_MASK;
    if carry {
        s |= SR_CARRY;
    }
    if overflow {
        s |= SR_OVERFLOW | SR_OVERFLOW_STICKY;
    }
    if value == 0 {
        s |= SR_ARITH_ZERO;
    }
    if value < 0 {
        s |= SR_SIGN;
    }
    if is_over_s32(value) {
        s |= SR_OVER_S32;
    }
    let top2 = (value as u64) & 0xc000_0000;
    if top2 == 0 || top2 == 0xc000_0000 {
        s |= SR_TOP2BITS;
    }
    *sr = s;
}

#[inline(always)]
fn update_sr16_local(sr: &mut u16, value: i16, over_s32: bool) {
    let mut s = *sr & !SR_CMP_MASK;
    if value == 0 {
        s |= SR_ARITH_ZERO;
    }
    if value < 0 {
        s |= SR_SIGN;
    }
    if over_s32 {
        s |= SR_OVER_S32;
    }
    let top2 = (value as u16) >> 14;
    if top2 == 0 || top2 == 3 {
        s |= SR_TOP2BITS;
    }
    *sr = s;
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn read_pure_reg(
    reg: u8,
    ar: &[u16; 4],
    ix: &[u16; 4],
    wr: &[u16; 4],
    ax_l: &[u16; 2],
    ax_h: &[u16; 2],
    ac: &[i64; 2],
    mode_40: bool,
) -> u16 {
    match reg {
        0x00..=0x03 => ar[usize::from(reg)],
        0x04..=0x07 => ix[usize::from(reg - 4)],
        0x08..=0x0b => wr[usize::from(reg - 8)],
        0x10 => ((ac[0] as u64 >> 32) & 0xffff) as u16,
        0x11 => ((ac[1] as u64 >> 32) & 0xffff) as u16,
        0x18 => ax_l[0],
        0x19 => ax_l[1],
        0x1a => ax_h[0],
        0x1b => ax_h[1],
        0x1c => (ac[0] as u64 & 0xffff) as u16,
        0x1d => (ac[1] as u64 & 0xffff) as u16,
        0x1e => ac_m_sat_local(ac, 0, mode_40),
        0x1f => ac_m_sat_local(ac, 1, mode_40),
        _ => 0,
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn write_pure_reg(
    reg: u8,
    val: u16,
    ar: &mut [u16; 4],
    ix: &mut [u16; 4],
    ax_l: &mut [u16; 2],
    ax_h: &mut [u16; 2],
    ac: &mut [i64; 2],
    mode_40: bool,
) {
    match reg {
        0x00..=0x03 => ar[usize::from(reg & 3)] = val,
        0x04..=0x07 => ix[usize::from(reg & 3)] = val,
        0x10 => {
            let h = i64::from((val as u8) as i8);
            ac[0] = ((ac[0] as u64 & 0xffff_ffff) | ((h as u64) << 32)) as i64;
        }
        0x11 => {
            let h = i64::from((val as u8) as i8);
            ac[1] = ((ac[1] as u64 & 0xffff_ffff) | ((h as u64) << 32)) as i64;
        }
        0x18 => ax_l[0] = val,
        0x19 => ax_l[1] = val,
        0x1a => ax_h[0] = val,
        0x1b => ax_h[1] = val,
        0x1c => ac[0] = ((ac[0] as u64 & !0xffff) | u64::from(val)) as i64,
        0x1d => ac[1] = ((ac[1] as u64 & !0xffff) | u64::from(val)) as i64,
        0x1e => {
            if mode_40 {
                ac[0] = i64::from(val as i16) << 16;
            } else {
                ac[0] = ((ac[0] as u64 & !0xffff_0000) | (u64::from(val) << 16)) as i64;
            }
        }
        0x1f => {
            if mode_40 {
                ac[1] = i64::from(val as i16) << 16;
            } else {
                ac[1] = ((ac[1] as u64 & !0xffff_0000) | (u64::from(val) << 16)) as i64;
            }
        }
        _ => {}
    }
}

#[inline(always)]
fn read_dmem_pure_checked(dram: &[u16; 4096], coef: &[u16; 2048], addr: u16) -> Option<u16> {
    if addr < 0x1000 {
        Some(dram[usize::from(addr)])
    } else if addr < 0x2000 {
        Some(coef[usize::from(addr & 0x07ff)])
    } else if addr >= 0xf000 {
        None
    } else {
        Some(0)
    }
}

/// Pure-memory, register-hoisted inner loop runner for straight-line hardware
/// loops (`<= 32` compact 4-byte `PureOp`s).
///
/// Borrows `dram` and `coef` directly without aliasing `&mut DspLle`, keeping
/// `ar`, `ix`, `ax_l`, `ax_h`, `ac`, `sr`, and `prod_val` in local registers.
/// Any cold IFX access (`addr >= 0xF000`) bails out cleanly before mutating
/// architectural state so `run_cycles` executes the IFX instruction normally.
#[inline(never)]
#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn run_compiled_pure<const NO_WRAP: bool>(
    dsp: &mut DspLle,
    mut cycles: u64,
    start_pc: u16,
    end_pc: u16,
    body_insts: u64,
    writes_prod: bool,
    ends_with_clrp: bool,
    body_slice: &[PureOp],
    cache_slot: usize,
    iters: u64,
) -> u64 {
    let mut prod_val = dsp.get_long_product();
    let mut ix = dsp.ix;
    let wr = dsp.wr;
    let mut ar = dsp.ar;
    let mut ax_l = dsp.ax_l;
    let mut ax_h = dsp.ax_h;
    let mut ac = dsp.ac;
    let mut sr = dsp.sr;

    let mul_shift = u32::from((sr & SR_MUL_MODIFY) == 0);
    let mul_unsigned = (sr & SR_MUL_UNSIGNED) != 0;
    let mode_40 = (sr & SR_40_MODE_BIT) != 0;
    let dram: &mut [u16; 4096] = &mut dsp.dram;
    let coef: &[u16; 2048] = &dsp.coef;

    let mut bail: Option<(u64, usize, usize)> = None;

    'outer: for iter in 0..iters {
        for (op_idx, &op) in body_slice.iter().enumerate() {
            match op {
                PureOp::MaddLdax { m_sreg, x_sreg, x_rreg } => {
                    let xs = usize::from(x_sreg & 1);
                    let xr = usize::from(x_rreg & 1);
                    let ms = usize::from(m_sreg & 1);
                    let ar_s = ar[xs];
                    let ar_3 = ar[3];
                    let Some(v0) = read_dmem_pure_checked(dram, coef, ar_s) else {
                        bail = Some((iter, op_idx, 0));
                        break 'outer;
                    };
                    let v1 = if is_same_mem_area(ar_s, ar_3) {
                        v0
                    } else {
                        let Some(v) = read_dmem_pure_checked(dram, coef, ar_3) else {
                            bail = Some((iter, op_idx, 0));
                            break 'outer;
                        };
                        v
                    };
                    ar[xs] = inc_ar_val::<NO_WRAP>(ar_s, wr[xs]);
                    ar[3] = inc_ar_val::<NO_WRAP>(ar_3, wr[3]);
                    let p = mul_signed_hoisted(ax_l[ms], ax_h[ms], mul_shift);
                    prod_val = convert_long_acc(prod_val.wrapping_add(p));
                    ax_h[xr] = v0;
                    ax_l[xr] = v1;
                }
                PureOp::MaddLdaxN { packed, count } => {
                    let ms = usize::from(packed & 1);
                    let xs = usize::from((packed >> 1) & 1);
                    let xr = usize::from((packed >> 2) & 1);
                    let mut ar_s = ar[xs];
                    let mut ar_3 = ar[3];
                    let wr_s = wr[xs];
                    let wr_3 = wr[3];
                    for tap in 0..usize::from(count) {
                        let Some(v0) = read_dmem_pure_checked(dram, coef, ar_s) else {
                            ar[xs] = ar_s;
                            ar[3] = ar_3;
                            bail = Some((iter, op_idx, tap));
                            break 'outer;
                        };
                        let v1 = if is_same_mem_area(ar_s, ar_3) {
                            v0
                        } else {
                            let Some(v) = read_dmem_pure_checked(dram, coef, ar_3) else {
                                ar[xs] = ar_s;
                                ar[3] = ar_3;
                                bail = Some((iter, op_idx, tap));
                                break 'outer;
                            };
                            v
                        };
                        ar_s = inc_ar_val::<NO_WRAP>(ar_s, wr_s);
                        ar_3 = inc_ar_val::<NO_WRAP>(ar_3, wr_3);
                        let p = mul_signed_hoisted(ax_l[ms], ax_h[ms], mul_shift);
                        prod_val = convert_long_acc(prod_val.wrapping_add(p));
                        ax_h[xr] = v0;
                        ax_l[xr] = v1;
                    }
                    ar[xs] = ar_s;
                    ar[3] = ar_3;
                }
                PureOp::MaddS { m_sreg, s_dreg, s_sreg } => {
                    let sd = usize::from(s_dreg & 3);
                    let ms = usize::from(m_sreg & 1);
                    let ar_d = ar[sd];
                    if ar_d >= 0xf000 {
                        bail = Some((iter, op_idx, 0));
                        break 'outer;
                    }
                    let sval = read_ext_acc_local(&ac, s_sreg, mode_40);
                    write_dmem_pure(dram, ar_d, sval);
                    ar[sd] = inc_ar_val::<NO_WRAP>(ar_d, wr[sd]);
                    let p = mul_signed_hoisted(ax_l[ms], ax_h[ms], mul_shift);
                    prod_val = convert_long_acc(prod_val.wrapping_add(p));
                }
                PureOp::Madd { m_sreg } => {
                    let ms = usize::from(m_sreg & 1);
                    let p = mul_signed_hoisted(ax_l[ms], ax_h[ms], mul_shift);
                    prod_val = convert_long_acc(prod_val.wrapping_add(p));
                }
                PureOp::ClrpLdax { x_sreg, x_rreg } => {
                    let xs = usize::from(x_sreg & 1);
                    let xr = usize::from(x_rreg & 1);
                    let ar_s = ar[xs];
                    let ar_3 = ar[3];
                    let Some(v0) = read_dmem_pure_checked(dram, coef, ar_s) else {
                        bail = Some((iter, op_idx, 0));
                        break 'outer;
                    };
                    let v1 = if is_same_mem_area(ar_s, ar_3) {
                        v0
                    } else {
                        let Some(v) = read_dmem_pure_checked(dram, coef, ar_3) else {
                            bail = Some((iter, op_idx, 0));
                            break 'outer;
                        };
                        v
                    };
                    ar[xs] = inc_ar_val::<NO_WRAP>(ar_s, wr[xs]);
                    ar[3] = inc_ar_val::<NO_WRAP>(ar_3, wr[3]);
                    prod_val = 0;
                    ax_h[xr] = v0;
                    ax_l[xr] = v1;
                }
                PureOp::Movpz { packed } => {
                    let dr = usize::from(packed & 1);
                    let dead_sr = (packed & 2) != 0;
                    let res = convert_long_acc(round_long_acc(prod_val));
                    ac[dr] = res;
                    if !dead_sr {
                        update_sr64_local(&mut sr, res, false, false);
                    }
                }
                PureOp::Srri { dreg, sreg } => {
                    let dr = usize::from(dreg & 3);
                    let ar_d = ar[dr];
                    if ar_d >= 0xf000 {
                        bail = Some((iter, op_idx, 0));
                        break 'outer;
                    }
                    let val = read_pure_reg(sreg, &ar, &ix, &wr, &ax_l, &ax_h, &ac, mode_40);
                    write_dmem_pure(dram, ar_d, val);
                    ar[dr] = inc_ar_val::<NO_WRAP>(ar_d, wr[dr]);
                }
                PureOp::AddaxS { packed, s_dreg, s_sreg } => {
                    let sd = usize::from(s_dreg & 3);
                    let dr = usize::from(packed & 1);
                    let sreg = usize::from((packed >> 1) & 1);
                    let dead_sr = (packed & 4) != 0;
                    let ar_d = ar[sd];
                    if ar_d >= 0xf000 {
                        bail = Some((iter, op_idx, 0));
                        break 'outer;
                    }
                    let sval = read_ext_acc_local(&ac, s_sreg, mode_40);
                    write_dmem_pure(dram, ar_d, sval);
                    ar[sd] = inc_ar_val::<NO_WRAP>(ar_d, wr[sd]);
                    let acc = ac[dr];
                    let ax = i64::from(get_long_ax_local(&ax_l, &ax_h, sreg));
                    let res = convert_long_acc(acc.wrapping_add(ax));
                    ac[dr] = res;
                    if dead_sr {
                        if is_overflow(acc, ax, res) {
                            sr |= SR_OVERFLOW_STICKY;
                        }
                    } else {
                        update_sr64_local(
                            &mut sr,
                            res,
                            is_carry_add(acc, res),
                            is_overflow(acc, ax, res),
                        );
                    }
                }
                PureOp::MulmvzLdax { packed, x_sreg, x_rreg } => {
                    let xs = usize::from(x_sreg & 1);
                    let xr = usize::from(x_rreg & 1);
                    let rr = usize::from(packed & 1);
                    let sreg = usize::from((packed >> 1) & 1);
                    let dead_sr = (packed & 4) != 0;
                    let ar_s = ar[xs];
                    let ar_3 = ar[3];
                    let Some(v0) = read_dmem_pure_checked(dram, coef, ar_s) else {
                        bail = Some((iter, op_idx, 0));
                        break 'outer;
                    };
                    let v1 = if is_same_mem_area(ar_s, ar_3) {
                        v0
                    } else {
                        let Some(v) = read_dmem_pure_checked(dram, coef, ar_3) else {
                            bail = Some((iter, op_idx, 0));
                            break 'outer;
                        };
                        v
                    };
                    ar[xs] = inc_ar_val::<NO_WRAP>(ar_s, wr[xs]);
                    ar[3] = inc_ar_val::<NO_WRAP>(ar_3, wr[3]);
                    let res = convert_long_acc(round_long_acc(prod_val));
                    prod_val =
                        convert_long_acc(mul_signed_hoisted(ax_l[sreg], ax_h[sreg], mul_shift));
                    ac[rr] = res;
                    if !dead_sr {
                        update_sr64_local(&mut sr, res, false, false);
                    }
                    ax_h[xr] = v0;
                    ax_l[xr] = v1;
                }
                PureOp::AddaxLdax { packed, x_sreg, x_rreg } => {
                    let xs = usize::from(x_sreg & 1);
                    let xr = usize::from(x_rreg & 1);
                    let dr = usize::from(packed & 1);
                    let sreg = usize::from((packed >> 1) & 1);
                    let dead_sr = (packed & 4) != 0;
                    let ar_s = ar[xs];
                    let ar_3 = ar[3];
                    let Some(v0) = read_dmem_pure_checked(dram, coef, ar_s) else {
                        bail = Some((iter, op_idx, 0));
                        break 'outer;
                    };
                    let v1 = if is_same_mem_area(ar_s, ar_3) {
                        v0
                    } else {
                        let Some(v) = read_dmem_pure_checked(dram, coef, ar_3) else {
                            bail = Some((iter, op_idx, 0));
                            break 'outer;
                        };
                        v
                    };
                    ar[xs] = inc_ar_val::<NO_WRAP>(ar_s, wr[xs]);
                    ar[3] = inc_ar_val::<NO_WRAP>(ar_3, wr[3]);
                    let acc = ac[dr];
                    let ax = i64::from(get_long_ax_local(&ax_l, &ax_h, sreg));
                    let res = convert_long_acc(acc.wrapping_add(ax));
                    ac[dr] = res;
                    if dead_sr {
                        if is_overflow(acc, ax, res) {
                            sr |= SR_OVERFLOW_STICKY;
                        }
                    } else {
                        update_sr64_local(
                            &mut sr,
                            res,
                            is_carry_add(acc, res),
                            is_overflow(acc, ax, res),
                        );
                    }
                    ax_h[xr] = v0;
                    ax_l[xr] = v1;
                }
                PureOp::MulcacLdax { packed, x_sreg, x_rreg } => {
                    let xs = usize::from(x_sreg & 1);
                    let xr = usize::from(x_rreg & 1);
                    let rr = usize::from(packed & 1);
                    let tr = usize::from((packed >> 1) & 1);
                    let sreg = usize::from((packed >> 2) & 1);
                    let dead_sr = (packed & 8) != 0;
                    let ar_s = ar[xs];
                    let ar_3 = ar[3];
                    let Some(v0) = read_dmem_pure_checked(dram, coef, ar_s) else {
                        bail = Some((iter, op_idx, 0));
                        break 'outer;
                    };
                    let v1 = if is_same_mem_area(ar_s, ar_3) {
                        v0
                    } else {
                        let Some(v) = read_dmem_pure_checked(dram, coef, ar_3) else {
                            bail = Some((iter, op_idx, 0));
                            break 'outer;
                        };
                        v
                    };
                    ar[xs] = inc_ar_val::<NO_WRAP>(ar_s, wr[xs]);
                    ar[3] = inc_ar_val::<NO_WRAP>(ar_3, wr[3]);
                    let res = convert_long_acc(ac[rr].wrapping_add(prod_val));
                    prod_val = convert_long_acc(mul_signed_hoisted(
                        ac_m_local(&ac, sreg),
                        ax_h[tr],
                        mul_shift,
                    ));
                    ac[rr] = res;
                    if !dead_sr {
                        update_sr64_local(&mut sr, res, false, false);
                    }
                    ax_h[xr] = v0;
                    ax_l[xr] = v1;
                }
                PureOp::MovrS { packed, s_dreg, s_sreg } => {
                    let sd = usize::from(s_dreg & 3);
                    let areg = usize::from(packed & 1);
                    let sreg = (packed >> 1) & 3;
                    let dead_sr = (packed & 8) != 0;
                    let ar_d = ar[sd];
                    if ar_d >= 0xf000 {
                        bail = Some((iter, op_idx, 0));
                        break 'outer;
                    }
                    let sval = read_ext_acc_local(&ac, s_sreg, mode_40);
                    write_dmem_pure(dram, ar_d, sval);
                    ar[sd] = inc_ar_val::<NO_WRAP>(ar_d, wr[sd]);
                    let ax = read_ax_i16_shl16_local(&ax_l, &ax_h, sreg);
                    ac[areg] = ax;
                    if !dead_sr {
                        update_sr64_local(&mut sr, ax, false, false);
                    }
                }
                PureOp::MaddcS { packed, s_dreg, s_sreg } => {
                    let sd = usize::from(s_dreg & 3);
                    let tr = usize::from(packed & 1);
                    let sreg = usize::from((packed >> 1) & 1);
                    let ar_d = ar[sd];
                    if ar_d >= 0xf000 {
                        bail = Some((iter, op_idx, 0));
                        break 'outer;
                    }
                    let sval = read_ext_acc_local(&ac, s_sreg, mode_40);
                    write_dmem_pure(dram, ar_d, sval);
                    ar[sd] = inc_ar_val::<NO_WRAP>(ar_d, wr[sd]);
                    let p = mul_signed_hoisted(ac_m_local(&ac, sreg), ax_h[tr], mul_shift);
                    prod_val = convert_long_acc(prod_val.wrapping_add(p));
                }
                PureOp::AsrnrxMv { packed, mv_sreg, mv_dreg } => {
                    let dr = usize::from(packed & 1);
                    let sreg = usize::from((packed >> 1) & 1);
                    let dead_sr = (packed & 4) != 0;
                    let mv_val = read_ext_acc_local(&ac, mv_sreg, mode_40);
                    let shift = decode_7bit_shift(ax_h[sreg]);
                    let mut acc = ac[dr];
                    if shift > 0 {
                        acc = acc.wrapping_shl(shift as u32);
                    } else if shift < 0 {
                        acc = acc.wrapping_shr((-shift) as u32);
                    }
                    let res = convert_long_acc(acc);
                    ac[dr] = res;
                    if !dead_sr {
                        update_sr64_local(&mut sr, res, false, false);
                    }
                    write_ext_ax_local(&mut ax_l, &mut ax_h, mv_dreg, mv_val);
                }
                PureOp::MulxacL { packed, l_sreg, l_dreg } => {
                    let ls = usize::from(l_sreg & 3);
                    let rr = usize::from(packed & 1);
                    let treg = (packed >> 1) & 1;
                    let sreg = (packed >> 2) & 1;
                    let dead_sr = (packed & 8) != 0;
                    let ar_l = ar[ls];
                    let Some(lval) = read_dmem_pure_checked(dram, coef, ar_l) else {
                        bail = Some((iter, op_idx, 0));
                        break 'outer;
                    };
                    ar[ls] = inc_ar_val::<NO_WRAP>(ar_l, wr[ls]);
                    let res = convert_long_acc(ac[rr].wrapping_add(prod_val));
                    let v1 = if sreg == 0 { ax_l[0] } else { ax_h[0] };
                    let v2 = if treg == 0 { ax_l[1] } else { ax_h[1] };
                    prod_val = convert_long_acc(mul_mulx_hoisted(
                        sreg,
                        treg,
                        v1,
                        v2,
                        mul_shift,
                        mul_unsigned,
                    ));
                    ac[rr] = res;
                    if !dead_sr {
                        update_sr64_local(&mut sr, res, false, false);
                    }
                    write_ext_l_dst_local(&mut ax_l, &mut ax_h, &mut ac, l_dreg, lval, mode_40);
                }
                PureOp::AddrL { packed, l_sreg, l_dreg } => {
                    let ls = usize::from(l_sreg & 3);
                    let dr = usize::from(packed & 1);
                    let sreg = (packed >> 1) & 3;
                    let dead_sr = (packed & 8) != 0;
                    let ar_l = ar[ls];
                    let Some(lval) = read_dmem_pure_checked(dram, coef, ar_l) else {
                        bail = Some((iter, op_idx, 0));
                        break 'outer;
                    };
                    ar[ls] = inc_ar_val::<NO_WRAP>(ar_l, wr[ls]);
                    let acc = ac[dr];
                    let ax = read_ax_i16_shl16_local(&ax_l, &ax_h, sreg);
                    let res = convert_long_acc(acc.wrapping_add(ax));
                    ac[dr] = res;
                    if dead_sr {
                        if is_overflow(acc, ax, res) {
                            sr |= SR_OVERFLOW_STICKY;
                        }
                    } else {
                        update_sr64_local(
                            &mut sr,
                            res,
                            is_carry_add(acc, res),
                            is_overflow(acc, ax, res),
                        );
                    }
                    write_ext_l_dst_local(&mut ax_l, &mut ax_h, &mut ac, l_dreg, lval, mode_40);
                }
                PureOp::MulmvzSl { packed, sl_sreg, sl_dreg } => {
                    let rr = usize::from(packed & 1);
                    let sreg = usize::from((packed >> 1) & 1);
                    let dead_sr = (packed & 4) != 0;
                    let ar_0 = ar[0];
                    let ar_3 = ar[3];
                    if ar_0 >= 0xf000 || ar_3 >= 0xf000 {
                        bail = Some((iter, op_idx, 0));
                        break 'outer;
                    }
                    let sval = ac_m_sat_local(&ac, usize::from(sl_sreg & 1), mode_40);
                    write_dmem_pure(dram, ar_0, sval);
                    let lval = read_dmem_pure(dram, coef, ar_3);
                    ar[3] = inc_ar_val::<NO_WRAP>(ar_3, wr[3]);
                    ar[0] = inc_ar_val::<NO_WRAP>(ar_0, wr[0]);
                    let res = convert_long_acc(round_long_acc(prod_val));
                    prod_val =
                        convert_long_acc(mul_signed_hoisted(ax_l[sreg], ax_h[sreg], mul_shift));
                    ac[rr] = res;
                    if !dead_sr {
                        update_sr64_local(&mut sr, res, false, false);
                    }
                    write_ext_ax_local(&mut ax_l, &mut ax_h, sl_dreg, lval);
                }
                PureOp::AndrL { packed, l_sreg, l_dreg } => {
                    let ls = usize::from(l_sreg & 3);
                    let dr = usize::from(packed & 1);
                    let sreg = usize::from((packed >> 1) & 1);
                    let dead_sr = (packed & 4) != 0;
                    let ar_l = ar[ls];
                    let Some(lval) = read_dmem_pure_checked(dram, coef, ar_l) else {
                        bail = Some((iter, op_idx, 0));
                        break 'outer;
                    };
                    ar[ls] = inc_ar_val::<NO_WRAP>(ar_l, wr[ls]);
                    let m = ac_m_local(&ac, dr) & ax_h[sreg];
                    ac[dr] = ((ac[dr] as u64 & !0xffff_0000) | (u64::from(m) << 16)) as i64;
                    if !dead_sr {
                        update_sr16_local(&mut sr, m as i16, is_over_s32(ac[dr]));
                    }
                    write_ext_l_dst_local(&mut ax_l, &mut ax_h, &mut ac, l_dreg, lval, mode_40);
                }
                PureOp::AndrLn { packed, l_sreg, l_dreg } => {
                    let ls = usize::from(l_sreg & 3);
                    let dr = usize::from(packed & 1);
                    let sreg = usize::from((packed >> 1) & 1);
                    let dead_sr = (packed & 4) != 0;
                    let ar_l = ar[ls];
                    let Some(lval) = read_dmem_pure_checked(dram, coef, ar_l) else {
                        bail = Some((iter, op_idx, 0));
                        break 'outer;
                    };
                    ar[ls] = increase_ar_val::<NO_WRAP>(ar_l, ix[ls], wr[ls]);
                    let m = ac_m_local(&ac, dr) & ax_h[sreg];
                    ac[dr] = ((ac[dr] as u64 & !0xffff_0000) | (u64::from(m) << 16)) as i64;
                    if !dead_sr {
                        update_sr16_local(&mut sr, m as i16, is_over_s32(ac[dr]));
                    }
                    write_ext_l_dst_local(&mut ax_l, &mut ax_h, &mut ac, l_dreg, lval, mode_40);
                }
                PureOp::Andr { packed } => {
                    let dr = usize::from(packed & 1);
                    let sreg = usize::from((packed >> 1) & 1);
                    let dead_sr = (packed & 4) != 0;
                    let m = ac_m_local(&ac, dr) & ax_h[sreg];
                    ac[dr] = ((ac[dr] as u64 & !0xffff_0000) | (u64::from(m) << 16)) as i64;
                    if !dead_sr {
                        update_sr16_local(&mut sr, m as i16, is_over_s32(ac[dr]));
                    }
                }
                PureOp::LsrnrxS { packed, s_dreg, s_sreg } => {
                    let sd = usize::from(s_dreg & 3);
                    let dr = usize::from(packed & 1);
                    let sreg = usize::from((packed >> 1) & 1);
                    let dead_sr = (packed & 4) != 0;
                    let ar_d = ar[sd];
                    if ar_d >= 0xf000 {
                        bail = Some((iter, op_idx, 0));
                        break 'outer;
                    }
                    let sval = read_ext_acc_local(&ac, s_sreg, mode_40);
                    write_dmem_pure(dram, ar_d, sval);
                    ar[sd] = inc_ar_val::<NO_WRAP>(ar_d, wr[sd]);
                    let shift = decode_7bit_shift(ax_h[sreg]);
                    let mut acc = (ac[dr] as u64) & 0x0000_00ff_ffff_ffff;
                    if shift > 0 {
                        acc = acc.wrapping_shl(shift as u32);
                    } else if shift < 0 {
                        acc = acc.wrapping_shr((-shift) as u32);
                    }
                    let res = convert_long_acc(acc as i64);
                    ac[dr] = res;
                    if !dead_sr {
                        update_sr64_local(&mut sr, res, false, false);
                    }
                }
                PureOp::LslAsl { packed, shift } => {
                    let r = usize::from(packed & 1);
                    let dead_sr = (packed & 2) != 0;
                    let acc = (ac[r] as u64).wrapping_shl(u32::from(shift)) as i64;
                    let res = convert_long_acc(acc);
                    ac[r] = res;
                    if !dead_sr {
                        update_sr64_local(&mut sr, res, false, false);
                    }
                }
                PureOp::Addax { packed } => {
                    let dr = usize::from(packed & 1);
                    let sreg = usize::from((packed >> 1) & 1);
                    let dead_sr = (packed & 4) != 0;
                    let acc = ac[dr];
                    let ax = i64::from(get_long_ax_local(&ax_l, &ax_h, sreg));
                    let res = convert_long_acc(acc.wrapping_add(ax));
                    ac[dr] = res;
                    if dead_sr {
                        if is_overflow(acc, ax, res) {
                            sr |= SR_OVERFLOW_STICKY;
                        }
                    } else {
                        update_sr64_local(
                            &mut sr,
                            res,
                            is_carry_add(acc, res),
                            is_overflow(acc, ax, res),
                        );
                    }
                }
                PureOp::Mrr { dreg, sreg } => {
                    let val = read_pure_reg(sreg, &ar, &ix, &wr, &ax_l, &ax_h, &ac, mode_40);
                    write_pure_reg(
                        dreg, val, &mut ar, &mut ix, &mut ax_l, &mut ax_h, &mut ac, mode_40,
                    );
                }
                PureOp::Lrri { dreg, sreg } => {
                    let sr_idx = usize::from(sreg & 3);
                    let ar_s = ar[sr_idx];
                    let Some(val) = read_dmem_pure_checked(dram, coef, ar_s) else {
                        bail = Some((iter, op_idx, 0));
                        break 'outer;
                    };
                    write_pure_reg(
                        dreg, val, &mut ar, &mut ix, &mut ax_l, &mut ax_h, &mut ac, mode_40,
                    );
                    ar[sr_idx] = inc_ar_val::<NO_WRAP>(ar_s, wr[sr_idx]);
                }
                PureOp::AddrLMulmvzSl { bits } => {
                    // Op 1: AddrL
                    let dr = usize::from(bits & 1);
                    let sreg = ((bits >> 1) & 3) as u8;
                    let ls = usize::from((bits >> 3) & 3);
                    let l_dreg = ((bits >> 5) & 7) as u8;
                    let dead_sr1 = (bits & (1 << 8)) != 0;
                    let ar_l = ar[ls];
                    let Some(lval1) = read_dmem_pure_checked(dram, coef, ar_l) else {
                        bail = Some((iter, op_idx, 0));
                        break 'outer;
                    };
                    ar[ls] = inc_ar_val::<NO_WRAP>(ar_l, wr[ls]);
                    let acc = ac[dr];
                    let ax = read_ax_i16_shl16_local(&ax_l, &ax_h, sreg);
                    let res1 = convert_long_acc(acc.wrapping_add(ax));
                    ac[dr] = res1;
                    if dead_sr1 {
                        if is_overflow(acc, ax, res1) {
                            sr |= SR_OVERFLOW_STICKY;
                        }
                    } else {
                        update_sr64_local(
                            &mut sr,
                            res1,
                            is_carry_add(acc, res1),
                            is_overflow(acc, ax, res1),
                        );
                    }
                    write_ext_l_dst_local(&mut ax_l, &mut ax_h, &mut ac, l_dreg, lval1, mode_40);

                    // Op 2: MulmvzSl
                    let rr = usize::from((bits >> 9) & 1);
                    let msreg = usize::from((bits >> 10) & 1);
                    let sl_sreg = usize::from((bits >> 11) & 1);
                    let sl_dreg = ((bits >> 12) & 3) as u8;
                    let dead_sr2 = (bits & (1 << 14)) != 0;
                    let ar_0 = ar[0];
                    let ar_3 = ar[3];
                    if ar_0 >= 0xf000 || ar_3 >= 0xf000 {
                        bail = Some((iter, op_idx, 1));
                        break 'outer;
                    }
                    let sval = ac_m_sat_local(&ac, sl_sreg, mode_40);
                    write_dmem_pure(dram, ar_0, sval);
                    let lval2 = read_dmem_pure(dram, coef, ar_3);
                    ar[3] = inc_ar_val::<NO_WRAP>(ar_3, wr[3]);
                    ar[0] = inc_ar_val::<NO_WRAP>(ar_0, wr[0]);
                    let res2 = convert_long_acc(round_long_acc(prod_val));
                    prod_val =
                        convert_long_acc(mul_signed_hoisted(ax_l[msreg], ax_h[msreg], mul_shift));
                    ac[rr] = res2;
                    if !dead_sr2 {
                        update_sr64_local(&mut sr, res2, false, false);
                    }
                    write_ext_ax_local(&mut ax_l, &mut ax_h, sl_dreg, lval2);
                }
                PureOp::AndrLLsrnrxS { bits } => {
                    // Op 1: AndrL
                    let dr1 = usize::from(bits & 1);
                    let sr1 = usize::from((bits >> 1) & 1);
                    let ls = usize::from((bits >> 2) & 3);
                    let l_dreg = ((bits >> 4) & 7) as u8;
                    let dead_sr1 = (bits & (1 << 7)) != 0;
                    let ar_l = ar[ls];
                    let Some(lval) = read_dmem_pure_checked(dram, coef, ar_l) else {
                        bail = Some((iter, op_idx, 0));
                        break 'outer;
                    };
                    ar[ls] = inc_ar_val::<NO_WRAP>(ar_l, wr[ls]);
                    let m = ac_m_local(&ac, dr1) & ax_h[sr1];
                    ac[dr1] = ((ac[dr1] as u64 & !0xffff_0000) | (u64::from(m) << 16)) as i64;
                    if !dead_sr1 {
                        update_sr16_local(&mut sr, m as i16, is_over_s32(ac[dr1]));
                    }
                    write_ext_l_dst_local(&mut ax_l, &mut ax_h, &mut ac, l_dreg, lval, mode_40);

                    // Op 2: LsrnrxS
                    let dr2 = usize::from((bits >> 8) & 1);
                    let sr2 = usize::from((bits >> 9) & 1);
                    let sd = usize::from((bits >> 10) & 3);
                    let s_sreg = ((bits >> 12) & 3) as u8;
                    let dead_sr2 = (bits & (1 << 14)) != 0;
                    let ar_d = ar[sd];
                    if ar_d >= 0xf000 {
                        bail = Some((iter, op_idx, 1));
                        break 'outer;
                    }
                    let sval = read_ext_acc_local(&ac, s_sreg, mode_40);
                    write_dmem_pure(dram, ar_d, sval);
                    ar[sd] = inc_ar_val::<NO_WRAP>(ar_d, wr[sd]);
                    let shift = decode_7bit_shift(ax_h[sr2]);
                    let mut acc = (ac[dr2] as u64) & 0x0000_00ff_ffff_ffff;
                    if shift > 0 {
                        acc = acc.wrapping_shl(shift as u32);
                    } else if shift < 0 {
                        acc = acc.wrapping_shr((-shift) as u32);
                    }
                    let res2 = convert_long_acc(acc as i64);
                    ac[dr2] = res2;
                    if !dead_sr2 {
                        update_sr64_local(&mut sr, res2, false, false);
                    }
                }
                PureOp::AsrnrxMvMulxacL { bits } => {
                    // Op 1: AsrnrxMv
                    let dr1 = usize::from(bits & 1);
                    let sr1 = usize::from((bits >> 1) & 1);
                    let mv_sreg = ((bits >> 2) & 3) as u8;
                    let mv_dreg = ((bits >> 4) & 3) as u8;
                    let dead_sr1 = (bits & (1 << 6)) != 0;
                    let mv_val = read_ext_acc_local(&ac, mv_sreg, mode_40);
                    let shift = decode_7bit_shift(ax_h[sr1]);
                    let mut acc = ac[dr1];
                    if shift > 0 {
                        acc = acc.wrapping_shl(shift as u32);
                    } else if shift < 0 {
                        acc = acc.wrapping_shr((-shift) as u32);
                    }
                    let res1 = convert_long_acc(acc);
                    ac[dr1] = res1;
                    if !dead_sr1 {
                        update_sr64_local(&mut sr, res1, false, false);
                    }
                    write_ext_ax_local(&mut ax_l, &mut ax_h, mv_dreg, mv_val);

                    // Op 2: MulxacL
                    let rr = usize::from((bits >> 7) & 1);
                    let treg = ((bits >> 8) & 1) as u8;
                    let sreg = ((bits >> 9) & 1) as u8;
                    let ls = usize::from((bits >> 10) & 3);
                    let l_dreg = ((bits >> 12) & 7) as u8;
                    let dead_sr2 = (bits & (1 << 15)) != 0;
                    let ar_l = ar[ls];
                    let Some(lval) = read_dmem_pure_checked(dram, coef, ar_l) else {
                        bail = Some((iter, op_idx, 1));
                        break 'outer;
                    };
                    ar[ls] = inc_ar_val::<NO_WRAP>(ar_l, wr[ls]);
                    let res2 = convert_long_acc(ac[rr].wrapping_add(prod_val));
                    let v1 = if sreg == 0 { ax_l[0] } else { ax_h[0] };
                    let v2 = if treg == 0 { ax_l[1] } else { ax_h[1] };
                    prod_val = convert_long_acc(mul_mulx_hoisted(
                        sreg,
                        treg,
                        v1,
                        v2,
                        mul_shift,
                        mul_unsigned,
                    ));
                    ac[rr] = res2;
                    if !dead_sr2 {
                        update_sr64_local(&mut sr, res2, false, false);
                    }
                    write_ext_l_dst_local(&mut ax_l, &mut ax_h, &mut ac, l_dreg, lval, mode_40);
                }
                PureOp::LslAslMaddcS { bits } => {
                    // Op 1: LslAsl
                    let r1 = usize::from(bits & 1);
                    let shift = u32::from((bits >> 1) & 0x3f);
                    let dead_sr1 = (bits & (1 << 7)) != 0;
                    let res1 = convert_long_acc((ac[r1] as u64).wrapping_shl(shift) as i64);
                    ac[r1] = res1;
                    if !dead_sr1 {
                        update_sr64_local(&mut sr, res1, false, false);
                    }

                    // Op 2: MaddcS
                    let tr = usize::from((bits >> 8) & 1);
                    let sreg = usize::from((bits >> 9) & 1);
                    let sd = usize::from((bits >> 10) & 3);
                    let s_sreg = ((bits >> 12) & 3) as u8;
                    let ar_d = ar[sd];
                    if ar_d >= 0xf000 {
                        bail = Some((iter, op_idx, 1));
                        break 'outer;
                    }
                    let sval = read_ext_acc_local(&ac, s_sreg, mode_40);
                    write_dmem_pure(dram, ar_d, sval);
                    ar[sd] = inc_ar_val::<NO_WRAP>(ar_d, wr[sd]);
                    let p = mul_signed_hoisted(ac_m_local(&ac, sreg), ax_h[tr], mul_shift);
                    prod_val = convert_long_acc(prod_val.wrapping_add(p));
                }
                PureOp::LslAslMovrS { bits } => {
                    // Op 1: LslAsl
                    let r1 = usize::from(bits & 1);
                    let shift = u32::from((bits >> 1) & 0x3f);
                    let dead_sr1 = (bits & (1 << 7)) != 0;
                    let res1 = convert_long_acc((ac[r1] as u64).wrapping_shl(shift) as i64);
                    ac[r1] = res1;
                    if !dead_sr1 {
                        update_sr64_local(&mut sr, res1, false, false);
                    }

                    // Op 2: MovrS
                    let areg = usize::from((bits >> 8) & 1);
                    let sreg = ((bits >> 9) & 3) as u8;
                    let sd = usize::from((bits >> 11) & 3);
                    let s_sreg = ((bits >> 13) & 3) as u8;
                    let dead_sr2 = (bits & (1 << 15)) != 0;
                    let ar_d = ar[sd];
                    if ar_d >= 0xf000 {
                        bail = Some((iter, op_idx, 1));
                        break 'outer;
                    }
                    let sval = read_ext_acc_local(&ac, s_sreg, mode_40);
                    write_dmem_pure(dram, ar_d, sval);
                    ar[sd] = inc_ar_val::<NO_WRAP>(ar_d, wr[sd]);
                    let ax = read_ax_i16_shl16_local(&ax_l, &ax_h, sreg);
                    ac[areg] = ax;
                    if !dead_sr2 {
                        update_sr64_local(&mut sr, ax, false, false);
                    }
                }
                PureOp::MulcacLdaxMovrS { bits } => {
                    // Op 1: MulcacLdax
                    let rr = usize::from(bits & 1);
                    let tr = usize::from((bits >> 1) & 1);
                    let sr1 = usize::from((bits >> 2) & 1);
                    let xs = usize::from((bits >> 3) & 1);
                    let xr = usize::from((bits >> 4) & 1);
                    let dead_sr1 = (bits & (1 << 5)) != 0;
                    let ar_s = ar[xs];
                    let ar_3 = ar[3];
                    let Some(v0) = read_dmem_pure_checked(dram, coef, ar_s) else {
                        bail = Some((iter, op_idx, 0));
                        break 'outer;
                    };
                    let v1 = if is_same_mem_area(ar_s, ar_3) {
                        v0
                    } else {
                        let Some(v) = read_dmem_pure_checked(dram, coef, ar_3) else {
                            bail = Some((iter, op_idx, 0));
                            break 'outer;
                        };
                        v
                    };
                    ar[xs] = inc_ar_val::<NO_WRAP>(ar_s, wr[xs]);
                    ar[3] = inc_ar_val::<NO_WRAP>(ar_3, wr[3]);
                    let res1 = convert_long_acc(ac[rr].wrapping_add(prod_val));
                    prod_val = convert_long_acc(mul_signed_hoisted(
                        ac_m_local(&ac, sr1),
                        ax_h[tr],
                        mul_shift,
                    ));
                    ac[rr] = res1;
                    if !dead_sr1 {
                        update_sr64_local(&mut sr, res1, false, false);
                    }
                    ax_h[xr] = v0;
                    ax_l[xr] = v1;

                    // Op 2: MovrS
                    let areg = usize::from((bits >> 6) & 1);
                    let sr2 = ((bits >> 7) & 3) as u8;
                    let sd = usize::from((bits >> 9) & 3);
                    let s_sreg = ((bits >> 11) & 3) as u8;
                    let dead_sr2 = (bits & (1 << 13)) != 0;
                    let ar_d = ar[sd];
                    if ar_d >= 0xf000 {
                        bail = Some((iter, op_idx, 1));
                        break 'outer;
                    }
                    let sval = read_ext_acc_local(&ac, s_sreg, mode_40);
                    write_dmem_pure(dram, ar_d, sval);
                    ar[sd] = inc_ar_val::<NO_WRAP>(ar_d, wr[sd]);
                    let ax = read_ax_i16_shl16_local(&ax_l, &ax_h, sr2);
                    ac[areg] = ax;
                    if !dead_sr2 {
                        update_sr64_local(&mut sr, ax, false, false);
                    }
                }
            }
        }
    }

    dsp.ar = ar;
    dsp.ix = ix;
    dsp.ax_l = ax_l;
    dsp.ax_h = ax_h;
    dsp.ac = ac;
    dsp.sr = sr;

    if let Some((iter, op_idx, tap)) = bail {
        // Cold IFX bailout: reconstruct exact product dirty/clrp state up to `(iter, op_idx, tap)`.
        let mut p_dirty = iter > 0 && writes_prod && !ends_with_clrp;
        let mut p_clrp = iter > 0 && ends_with_clrp;
        for &prev in &body_slice[..op_idx] {
            match prev {
                PureOp::ClrpLdax { .. } => {
                    p_dirty = false;
                    p_clrp = true;
                }
                PureOp::MaddLdax { .. }
                | PureOp::MaddLdaxN { .. }
                | PureOp::MaddS { .. }
                | PureOp::Madd { .. }
                | PureOp::MulmvzLdax { .. }
                | PureOp::MulcacLdax { .. }
                | PureOp::MaddcS { .. }
                | PureOp::MulxacL { .. }
                | PureOp::MulmvzSl { .. }
                | PureOp::AddrLMulmvzSl { .. }
                | PureOp::AsrnrxMvMulxacL { .. }
                | PureOp::LslAslMaddcS { .. }
                | PureOp::MulcacLdaxMovrS { .. } => {
                    p_dirty = true;
                    p_clrp = false;
                }
                _ => {}
            }
        }
        if tap > 0
            && matches!(
                body_slice[op_idx],
                PureOp::MaddLdaxN { .. } | PureOp::MulcacLdaxMovrS { .. }
            )
        {
            p_dirty = true;
            p_clrp = false;
        }
        flush_hoisted_prod(dsp, prod_val, p_dirty, p_clrp);

        let inst_off = u64::from(dsp.hw_loop_cache[cache_slot].pure_inst_off[op_idx]);
        let pc_off = dsp.hw_loop_cache[cache_slot].pure_pc_off[op_idx];
        let ran = iter * body_insts + inst_off + (tap as u64);
        dsp.step_counter = dsp.step_counter.wrapping_add(ran);
        cycles -= ran;
        dsp.st[3] -= iter as u16;
        dsp.pc = (start_pc & 0xf000) | pc_off.wrapping_add(tap as u16);
        return cycles;
    }

    flush_hoisted_prod(dsp, prod_val, writes_prod && !ends_with_clrp, ends_with_clrp);

    let ran = iters * body_insts;
    dsp.step_counter = dsp.step_counter.wrapping_add(ran);
    cycles -= ran;
    dsp.st[3] -= iters as u16;
    if dsp.st[3] > 0 {
        dsp.pc = start_pc;
    } else {
        dsp.pc = end_pc.wrapping_add(1);
        let _ = dsp.pop_stack(StackReg::Call);
        let _ = dsp.pop_stack(StackReg::LoopAddress);
        let _ = dsp.pop_stack(StackReg::LoopCounter);
    }
    cycles
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn execute_generic_straight(
    dsp: &mut DspLle,
    main: MainOp,
    ext: ExtOp,
    opc: u16,
    imm: u16,
    dead_sr: bool,
    pre_exc: u8,
    pre_gen: u32,
    mul_shift: u32,
    mul_unsigned: bool,
    prod_val: &mut i64,
    prod_dirty: &mut bool,
    prod_clrp: &mut bool,
    dma: &mut dyn DmaMemory,
    slow_event: &mut bool,
) {
    let wb = if ext != ExtOp::NopExt { execute_ext(dsp, ext, opc, dma) } else { ExtWb::None };
    let skip_sr = dead_sr
        && writes_sr_cmp_no_overflow(main)
        && (dsp.exceptions == pre_exc || !dsp.has_enabled_exception());
    execute_main_straight(
        dsp,
        main,
        opc,
        imm,
        dma,
        skip_sr,
        mul_shift,
        mul_unsigned,
        prod_val,
        prod_dirty,
        prod_clrp,
    );
    apply_ext_wb(dsp, wb);
    if dsp.exceptions != pre_exc || dsp.iram_gen != pre_gen {
        *slow_event = true;
    }
}

#[inline(always)]
fn inc_ar_const<const NO_WRAP: bool>(dsp: &DspLle, reg: usize) -> u16 {
    if NO_WRAP { dsp.ar[reg].wrapping_add(1) } else { dsp.inc_ar(reg) }
}

#[inline(always)]
fn increase_ar_const<const NO_WRAP: bool>(dsp: &DspLle, reg: usize) -> u16 {
    if NO_WRAP {
        dsp.ar[reg].wrapping_add(dsp.ix[reg])
    } else {
        dsp.increase_ar(reg, dsp.ix[reg] as i16)
    }
}

/// Const-specialized inner loop runner (`NO_WRAP == true` compiles every
/// `inc_ar` to a single branchless `wrapping_add(1)`).
#[inline(never)]
#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn run_compiled_body<const NO_WRAP: bool>(
    dsp: &mut DspLle,
    mut cycles: u64,
    start_pc: u16,
    end_pc: u16,
    body_slice: &[LoopInst],
    iters: u64,
    dma: &mut dyn DmaMemory,
) -> u64 {
    let body_u64 = body_slice.len() as u64;
    let base = start_pc & 0xf000;
    let end_idx = usize::from(end_pc & 0x0fff);
    let pre_gen = dsp.iram_gen;
    let pre_exc = dsp.exceptions;

    // Hoist loop-invariant SR mode bits and 40-bit product register into locals.
    let mul_shift = u32::from((dsp.sr & SR_MUL_MODIFY) == 0);
    let mul_unsigned = (dsp.sr & SR_MUL_UNSIGNED) != 0;
    let mode_40 = (dsp.sr & SR_40_MODE_BIT) != 0;
    let mut prod_val = dsp.get_long_product();
    let mut prod_dirty = false;
    let mut prod_clrp = false;

    for iter in 0..iters {
        for (step_in_iter, slot) in body_slice.iter().enumerate() {
            let mut slow_event = false;
            match slot.op {
                FastOp::MaddLdax { m_sreg, x_sreg, x_rreg } => {
                    let xs = usize::from(x_sreg);
                    let xr = usize::from(x_rreg);
                    let ms = usize::from(m_sreg);
                    let ar_s = dsp.ar[xs];
                    let ar_3 = dsp.ar[3];
                    let v0 = read_dmem_loop(dsp, ar_s, dma, &mut slow_event);
                    let v1 = if is_same_mem_area(ar_s, ar_3) {
                        read_dmem_loop(dsp, ar_s, dma, &mut slow_event)
                    } else {
                        read_dmem_loop(dsp, ar_3, dma, &mut slow_event)
                    };
                    dsp.ar[xs] = inc_ar_const::<NO_WRAP>(dsp, xs);
                    dsp.ar[3] = inc_ar_const::<NO_WRAP>(dsp, 3);
                    let p = mul_signed_hoisted(dsp.ax_l[ms], dsp.ax_h[ms], mul_shift);
                    prod_val = convert_long_acc(prod_val.wrapping_add(p));
                    prod_dirty = true;
                    prod_clrp = false;
                    dsp.ax_h[xr] = v0;
                    dsp.ax_l[xr] = v1;
                }
                FastOp::MaddS { m_sreg, s_dreg, s_sreg } => {
                    let sd = usize::from(s_dreg);
                    let ms = usize::from(m_sreg);
                    let sval = read_ext_acc(dsp, u16::from(s_sreg));
                    write_dmem_loop(dsp, dsp.ar[sd], sval, dma, &mut slow_event);
                    dsp.ar[sd] = inc_ar_const::<NO_WRAP>(dsp, sd);
                    let p = mul_signed_hoisted(dsp.ax_l[ms], dsp.ax_h[ms], mul_shift);
                    prod_val = convert_long_acc(prod_val.wrapping_add(p));
                    prod_dirty = true;
                    prod_clrp = false;
                }
                FastOp::Madd { m_sreg } => {
                    let ms = usize::from(m_sreg);
                    let p = mul_signed_hoisted(dsp.ax_l[ms], dsp.ax_h[ms], mul_shift);
                    prod_val = convert_long_acc(prod_val.wrapping_add(p));
                    prod_dirty = true;
                    prod_clrp = false;
                }
                FastOp::ClrpLdax { x_sreg, x_rreg } => {
                    let xs = usize::from(x_sreg);
                    let xr = usize::from(x_rreg);
                    let ar_s = dsp.ar[xs];
                    let ar_3 = dsp.ar[3];
                    let v0 = read_dmem_loop(dsp, ar_s, dma, &mut slow_event);
                    let v1 = if is_same_mem_area(ar_s, ar_3) {
                        read_dmem_loop(dsp, ar_s, dma, &mut slow_event)
                    } else {
                        read_dmem_loop(dsp, ar_3, dma, &mut slow_event)
                    };
                    dsp.ar[xs] = inc_ar_const::<NO_WRAP>(dsp, xs);
                    dsp.ar[3] = inc_ar_const::<NO_WRAP>(dsp, 3);
                    prod_val = 0;
                    prod_dirty = false;
                    prod_clrp = true;
                    dsp.ax_h[xr] = v0;
                    dsp.ax_l[xr] = v1;
                }
                FastOp::Movpz { dreg, dead_sr } => {
                    let dr = usize::from(dreg);
                    let acc = round_long_acc(prod_val);
                    dsp.set_long_acc(dr, acc);
                    if !dead_sr {
                        let res = dsp.ac[dr];
                        dsp.update_sr64(res, false, false);
                    }
                }
                FastOp::Srri { dreg, sreg } => {
                    let dr = usize::from(dreg);
                    let val = dsp.op_read_reg(usize::from(sreg));
                    write_dmem_loop(dsp, dsp.ar[dr], val, dma, &mut slow_event);
                    dsp.ar[dr] = inc_ar_const::<NO_WRAP>(dsp, dr);
                }
                FastOp::AddaxS { dreg, sreg, s_dreg, s_sreg, dead_sr } => {
                    let sd = usize::from(s_dreg);
                    let dr = usize::from(dreg);
                    let sr = usize::from(sreg);
                    let sval = read_ext_acc(dsp, u16::from(s_sreg));
                    write_dmem_loop(dsp, dsp.ar[sd], sval, dma, &mut slow_event);
                    dsp.ar[sd] = inc_ar_const::<NO_WRAP>(dsp, sd);
                    let acc = dsp.ac[dr];
                    let ax = i64::from(dsp.get_long_ax(sr));
                    dsp.set_long_acc(dr, acc.wrapping_add(ax));
                    let res = dsp.ac[dr];
                    if dead_sr && !slow_event {
                        if is_overflow(acc, ax, res) {
                            dsp.sr |= SR_OVERFLOW_STICKY;
                        }
                    } else {
                        dsp.update_sr64_add(acc, ax, res);
                    }
                }
                FastOp::MulmvzLdax { rreg, sreg, x_sreg, x_rreg, dead_sr } => {
                    let xs = usize::from(x_sreg);
                    let xr = usize::from(x_rreg);
                    let rr = usize::from(rreg);
                    let sr = usize::from(sreg);
                    let ar_s = dsp.ar[xs];
                    let ar_3 = dsp.ar[3];
                    let v0 = read_dmem_loop(dsp, ar_s, dma, &mut slow_event);
                    let v1 = if is_same_mem_area(ar_s, ar_3) {
                        read_dmem_loop(dsp, ar_s, dma, &mut slow_event)
                    } else {
                        read_dmem_loop(dsp, ar_3, dma, &mut slow_event)
                    };
                    dsp.ar[xs] = inc_ar_const::<NO_WRAP>(dsp, xs);
                    dsp.ar[3] = inc_ar_const::<NO_WRAP>(dsp, 3);
                    let acc = round_long_acc(prod_val);
                    prod_val =
                        convert_long_acc(mul_signed_hoisted(dsp.ax_l[sr], dsp.ax_h[sr], mul_shift));
                    prod_dirty = true;
                    prod_clrp = false;
                    dsp.set_long_acc(rr, acc);
                    if !(dead_sr && !slow_event) {
                        let res = dsp.ac[rr];
                        dsp.update_sr64(res, false, false);
                    }
                    dsp.ax_h[xr] = v0;
                    dsp.ax_l[xr] = v1;
                }
                FastOp::AddaxLdax { dreg, sreg, x_sreg, x_rreg, dead_sr } => {
                    let xs = usize::from(x_sreg);
                    let xr = usize::from(x_rreg);
                    let dr = usize::from(dreg);
                    let sr = usize::from(sreg);
                    let ar_s = dsp.ar[xs];
                    let ar_3 = dsp.ar[3];
                    let v0 = read_dmem_loop(dsp, ar_s, dma, &mut slow_event);
                    let v1 = if is_same_mem_area(ar_s, ar_3) {
                        read_dmem_loop(dsp, ar_s, dma, &mut slow_event)
                    } else {
                        read_dmem_loop(dsp, ar_3, dma, &mut slow_event)
                    };
                    dsp.ar[xs] = inc_ar_const::<NO_WRAP>(dsp, xs);
                    dsp.ar[3] = inc_ar_const::<NO_WRAP>(dsp, 3);
                    let acc = dsp.ac[dr];
                    let ax = i64::from(dsp.get_long_ax(sr));
                    dsp.set_long_acc(dr, acc.wrapping_add(ax));
                    let res = dsp.ac[dr];
                    if dead_sr && !slow_event {
                        if is_overflow(acc, ax, res) {
                            dsp.sr |= SR_OVERFLOW_STICKY;
                        }
                    } else {
                        dsp.update_sr64_add(acc, ax, res);
                    }
                    dsp.ax_h[xr] = v0;
                    dsp.ax_l[xr] = v1;
                }
                FastOp::MulcacLdax { rreg, treg, sreg, x_sreg, x_rreg, dead_sr } => {
                    let xs = usize::from(x_sreg);
                    let xr = usize::from(x_rreg);
                    let rr = usize::from(rreg);
                    let tr = usize::from(treg);
                    let sr = usize::from(sreg);
                    let ar_s = dsp.ar[xs];
                    let ar_3 = dsp.ar[3];
                    let v0 = read_dmem_loop(dsp, ar_s, dma, &mut slow_event);
                    let v1 = if is_same_mem_area(ar_s, ar_3) {
                        read_dmem_loop(dsp, ar_s, dma, &mut slow_event)
                    } else {
                        read_dmem_loop(dsp, ar_3, dma, &mut slow_event)
                    };
                    dsp.ar[xs] = inc_ar_const::<NO_WRAP>(dsp, xs);
                    dsp.ar[3] = inc_ar_const::<NO_WRAP>(dsp, 3);
                    let acc = dsp.ac[rr].wrapping_add(prod_val);
                    prod_val =
                        convert_long_acc(mul_signed_hoisted(dsp.ac_m(sr), dsp.ax_h[tr], mul_shift));
                    prod_dirty = true;
                    prod_clrp = false;
                    dsp.set_long_acc(rr, acc);
                    if !(dead_sr && !slow_event) {
                        let res = dsp.ac[rr];
                        dsp.update_sr64(res, false, false);
                    }
                    dsp.ax_h[xr] = v0;
                    dsp.ax_l[xr] = v1;
                }
                FastOp::MovrS { areg, sreg, s_dreg, s_sreg, dead_sr } => {
                    let sd = usize::from(s_dreg);
                    let ar = usize::from(areg);
                    let sval = read_ext_acc(dsp, u16::from(s_sreg));
                    write_dmem_loop(dsp, dsp.ar[sd], sval, dma, &mut slow_event);
                    dsp.ar[sd] = inc_ar_const::<NO_WRAP>(dsp, sd);
                    let ax = read_ax_i16_shl16(dsp, sreg);
                    dsp.set_long_acc(ar, ax);
                    if !(dead_sr && !slow_event) {
                        dsp.update_sr64(ax, false, false);
                    }
                }
                FastOp::MaddcS { treg, sreg, s_dreg, s_sreg } => {
                    let sd = usize::from(s_dreg);
                    let tr = usize::from(treg);
                    let sr = usize::from(sreg);
                    let sval = read_ext_acc(dsp, u16::from(s_sreg));
                    write_dmem_loop(dsp, dsp.ar[sd], sval, dma, &mut slow_event);
                    dsp.ar[sd] = inc_ar_const::<NO_WRAP>(dsp, sd);
                    let p = mul_signed_hoisted(dsp.ac_m(sr), dsp.ax_h[tr], mul_shift);
                    prod_val = convert_long_acc(prod_val.wrapping_add(p));
                    prod_dirty = true;
                    prod_clrp = false;
                }
                FastOp::AsrnrxMv { dreg, sreg, mv_sreg, mv_dreg, dead_sr } => {
                    let dr = usize::from(dreg);
                    let sr = usize::from(sreg);
                    let mv_val = read_ext_acc(dsp, u16::from(mv_sreg));
                    let shift = decode_7bit_shift(dsp.ax_h[sr]);
                    let mut acc = dsp.ac[dr];
                    if shift > 0 {
                        acc = acc.wrapping_shl(shift as u32);
                    } else if shift < 0 {
                        acc = acc.wrapping_shr((-shift) as u32);
                    }
                    dsp.set_long_acc(dr, acc);
                    if !dead_sr {
                        let res = dsp.ac[dr];
                        dsp.update_sr64(res, false, false);
                    }
                    write_ext_ax(dsp, mv_dreg, mv_val);
                }
                FastOp::MulxacL { rreg, treg, sreg, l_sreg, l_dreg, dead_sr } => {
                    let ls = usize::from(l_sreg);
                    let rr = usize::from(rreg);
                    let lval = read_dmem_loop(dsp, dsp.ar[ls], dma, &mut slow_event);
                    dsp.ar[ls] = inc_ar_const::<NO_WRAP>(dsp, ls);
                    let acc = dsp.ac[rr].wrapping_add(prod_val);
                    let v1 = if sreg == 0 { dsp.ax_l[0] } else { dsp.ax_h[0] };
                    let v2 = if treg == 0 { dsp.ax_l[1] } else { dsp.ax_h[1] };
                    prod_val = convert_long_acc(mul_mulx_hoisted(
                        sreg,
                        treg,
                        v1,
                        v2,
                        mul_shift,
                        mul_unsigned,
                    ));
                    prod_dirty = true;
                    prod_clrp = false;
                    dsp.set_long_acc(rr, acc);
                    if !(dead_sr && !slow_event) {
                        let res = dsp.ac[rr];
                        dsp.update_sr64(res, false, false);
                    }
                    write_ext_l_dst(dsp, l_dreg, lval, mode_40);
                }
                FastOp::AddrL { dreg, sreg, l_sreg, l_dreg, dead_sr } => {
                    let ls = usize::from(l_sreg);
                    let dr = usize::from(dreg);
                    let lval = read_dmem_loop(dsp, dsp.ar[ls], dma, &mut slow_event);
                    dsp.ar[ls] = inc_ar_const::<NO_WRAP>(dsp, ls);
                    let acc = dsp.ac[dr];
                    let ax = read_ax_i16_shl16(dsp, sreg);
                    dsp.set_long_acc(dr, acc.wrapping_add(ax));
                    let res = dsp.ac[dr];
                    if dead_sr && !slow_event {
                        if is_overflow(acc, ax, res) {
                            dsp.sr |= SR_OVERFLOW_STICKY;
                        }
                    } else {
                        dsp.update_sr64_add(acc, ax, res);
                    }
                    write_ext_l_dst(dsp, l_dreg, lval, mode_40);
                }
                FastOp::MulmvzSl { rreg, sreg, sl_sreg, sl_dreg, dead_sr } => {
                    let rr = usize::from(rreg);
                    let sr = usize::from(sreg);
                    let sval = ac_m_sat(dsp, usize::from(sl_sreg));
                    write_dmem_loop(dsp, dsp.ar[0], sval, dma, &mut slow_event);
                    let lval = read_dmem_loop(dsp, dsp.ar[3], dma, &mut slow_event);
                    dsp.ar[3] = inc_ar_const::<NO_WRAP>(dsp, 3);
                    dsp.ar[0] = inc_ar_const::<NO_WRAP>(dsp, 0);
                    let acc = round_long_acc(prod_val);
                    prod_val =
                        convert_long_acc(mul_signed_hoisted(dsp.ax_l[sr], dsp.ax_h[sr], mul_shift));
                    prod_dirty = true;
                    prod_clrp = false;
                    dsp.set_long_acc(rr, acc);
                    if !(dead_sr && !slow_event) {
                        let res = dsp.ac[rr];
                        dsp.update_sr64(res, false, false);
                    }
                    write_ext_ax(dsp, sl_dreg, lval);
                }
                FastOp::AndrL { dreg, sreg, l_sreg, l_dreg, dead_sr } => {
                    let ls = usize::from(l_sreg);
                    let dr = usize::from(dreg);
                    let sr = usize::from(sreg);
                    let lval = read_dmem_loop(dsp, dsp.ar[ls], dma, &mut slow_event);
                    dsp.ar[ls] = inc_ar_const::<NO_WRAP>(dsp, ls);
                    let m = dsp.ac_m(dr) & dsp.ax_h[sr];
                    dsp.set_ac_m(dr, m);
                    if !(dead_sr && !slow_event) {
                        dsp.update_sr16(m as i16, false, false, is_over_s32(dsp.ac[dr]));
                    }
                    write_ext_l_dst(dsp, l_dreg, lval, mode_40);
                }
                FastOp::AndrLn { dreg, sreg, l_sreg, l_dreg, dead_sr } => {
                    let ls = usize::from(l_sreg);
                    let dr = usize::from(dreg);
                    let sr = usize::from(sreg);
                    let lval = read_dmem_loop(dsp, dsp.ar[ls], dma, &mut slow_event);
                    dsp.ar[ls] = increase_ar_const::<NO_WRAP>(dsp, ls);
                    let m = dsp.ac_m(dr) & dsp.ax_h[sr];
                    dsp.set_ac_m(dr, m);
                    if !(dead_sr && !slow_event) {
                        dsp.update_sr16(m as i16, false, false, is_over_s32(dsp.ac[dr]));
                    }
                    write_ext_l_dst(dsp, l_dreg, lval, mode_40);
                }
                FastOp::Andr { dreg, sreg, dead_sr } => {
                    let dr = usize::from(dreg);
                    let sr = usize::from(sreg);
                    let m = dsp.ac_m(dr) & dsp.ax_h[sr];
                    dsp.set_ac_m(dr, m);
                    if !dead_sr {
                        dsp.update_sr16(m as i16, false, false, is_over_s32(dsp.ac[dr]));
                    }
                }
                FastOp::LsrnrxS { dreg, sreg, s_dreg, s_sreg, dead_sr } => {
                    let sd = usize::from(s_dreg);
                    let dr = usize::from(dreg);
                    let sr = usize::from(sreg);
                    let sval = read_ext_acc(dsp, u16::from(s_sreg));
                    write_dmem_loop(dsp, dsp.ar[sd], sval, dma, &mut slow_event);
                    dsp.ar[sd] = inc_ar_const::<NO_WRAP>(dsp, sd);
                    let shift = decode_7bit_shift(dsp.ax_h[sr]);
                    let mut acc = (dsp.ac[dr] as u64) & 0x0000_00ff_ffff_ffff;
                    if shift > 0 {
                        acc = acc.wrapping_shl(shift as u32);
                    } else if shift < 0 {
                        acc = acc.wrapping_shr((-shift) as u32);
                    }
                    dsp.set_long_acc(dr, acc as i64);
                    if !(dead_sr && !slow_event) {
                        let res = dsp.ac[dr];
                        dsp.update_sr64(res, false, false);
                    }
                }
                FastOp::LslAsl { reg, shift, dead_sr } => {
                    let r = usize::from(reg);
                    let acc = (dsp.ac[r] as u64).wrapping_shl(u32::from(shift)) as i64;
                    dsp.set_long_acc(r, acc);
                    if !dead_sr {
                        let res = dsp.ac[r];
                        dsp.update_sr64(res, false, false);
                    }
                }
                FastOp::Addax { dreg, sreg, dead_sr } => {
                    let dr = usize::from(dreg);
                    let sr = usize::from(sreg);
                    let acc = dsp.ac[dr];
                    let ax = i64::from(dsp.get_long_ax(sr));
                    dsp.set_long_acc(dr, acc.wrapping_add(ax));
                    let res = dsp.ac[dr];
                    if dead_sr {
                        if is_overflow(acc, ax, res) {
                            dsp.sr |= SR_OVERFLOW_STICKY;
                        }
                    } else {
                        dsp.update_sr64_add(acc, ax, res);
                    }
                }
                FastOp::Mrr { dreg, sreg } => {
                    let val = dsp.op_read_reg(usize::from(sreg));
                    let dr = usize::from(dreg);
                    dsp.op_write_reg(dr, val);
                    dsp.conditional_extend_accum(dr);
                }
                FastOp::Lrri { dreg, sreg } => {
                    let sr = usize::from(sreg);
                    let dr = usize::from(dreg);
                    let val = read_dmem_loop(dsp, dsp.ar[sr], dma, &mut slow_event);
                    dsp.op_write_reg(dr, val);
                    dsp.conditional_extend_accum(dr);
                    dsp.ar[sr] = inc_ar_const::<NO_WRAP>(dsp, sr);
                }
                FastOp::Generic { main, ext, opc, imm, dead_sr } => {
                    execute_generic_straight(
                        dsp,
                        main,
                        ext,
                        opc,
                        imm,
                        dead_sr,
                        pre_exc,
                        pre_gen,
                        mul_shift,
                        mul_unsigned,
                        &mut prod_val,
                        &mut prod_dirty,
                        &mut prod_clrp,
                        dma,
                        &mut slow_event,
                    );
                }
            }

            if slow_event
                && ((dsp.exceptions != pre_exc && dsp.has_enabled_exception())
                    || dsp.iram_gen != pre_gen)
            {
                flush_hoisted_prod(dsp, prod_val, prod_dirty, prod_clrp);
                let ran = iter * body_u64 + (step_in_iter as u64) + 1;
                dsp.step_counter = dsp.step_counter.wrapping_add(ran);
                cycles -= ran;
                dsp.st[3] -= iter as u16;
                dsp.pc = base | slot.next_off;
                if usize::from(slot.next_off) > end_idx {
                    dsp.handle_loop();
                }
                return cycles;
            }
        }
    }

    flush_hoisted_prod(dsp, prod_val, prod_dirty, prod_clrp);
    let ran = iters * body_u64;
    dsp.step_counter = dsp.step_counter.wrapping_add(ran);
    cycles -= ran;
    dsp.st[3] -= iters as u16;
    if dsp.st[3] > 0 {
        dsp.pc = start_pc;
    } else {
        dsp.pc = end_pc.wrapping_add(1);
        let _ = dsp.pop_stack(StackReg::Call);
        let _ = dsp.pop_stack(StackReg::LoopAddress);
        let _ = dsp.pop_stack(StackReg::LoopCounter);
    }
    cycles
}

/// Executes up to `iters` complete iterations of a cached compiled straight-line
/// hardware loop (`<= 32` instructions), dispatching into the register-hoisted
/// pure DRAM/COEF runner with cold IFX bailout and specializing for branchless
/// `NO_WRAP` (`WR0..3 == 0xFFFF`).
#[inline(never)]
fn run_straight_hw_loop(
    dsp: &mut DspLle,
    cycles: u64,
    cache_slot: usize,
    dma: &mut dyn DmaMemory,
) -> u64 {
    let (start_pc, end_pc, body_insts, writes_wr, pure_ok, writes_prod, ends_with_clrp, pure_len) = {
        let c = &dsp.hw_loop_cache[cache_slot];
        (
            c.start_pc,
            c.end_pc,
            c.body_insts,
            c.writes_wr,
            c.pure_ok,
            c.writes_prod,
            c.ends_with_clrp,
            usize::from(c.pure_len),
        )
    };
    let iters = u64::from(dsp.st[3]).min(cycles / u64::from(body_insts));
    if iters == 0 {
        return cycles;
    }

    let no_wrap = !writes_wr && dsp.wr == [0xffff; 4];

    if pure_ok {
        let mut pure_body = [PureOp::EMPTY; 32];
        pure_body[..pure_len].copy_from_slice(&dsp.hw_loop_cache[cache_slot].pure_body[..pure_len]);
        return if no_wrap {
            run_compiled_pure::<true>(
                dsp,
                cycles,
                start_pc,
                end_pc,
                u64::from(body_insts),
                writes_prod,
                ends_with_clrp,
                &pure_body[..pure_len],
                cache_slot,
                iters,
            )
        } else {
            run_compiled_pure::<false>(
                dsp,
                cycles,
                start_pc,
                end_pc,
                u64::from(body_insts),
                writes_prod,
                ends_with_clrp,
                &pure_body[..pure_len],
                cache_slot,
                iters,
            )
        };
    }

    let count = usize::from(body_insts);
    let mut body = [LoopInst::EMPTY; 32];
    body[..count].copy_from_slice(&dsp.hw_loop_cache[cache_slot].body[..count]);

    if no_wrap {
        run_compiled_body::<true>(dsp, cycles, start_pc, end_pc, &body[..count], iters, dma)
    } else {
        run_compiled_body::<false>(dsp, cycles, start_pc, end_pc, &body[..count], iters, dma)
    }
}

/// Executes a single DSP instruction using the pre-decoded cache.
#[inline]
pub fn step_one(dsp: &mut DspLle, dma: &mut dyn DmaMemory) {
    if (dsp.control_reg & crate::lle::CR_EXTERNAL_INT) != 0
        && (dsp.sr & crate::lle::SR_EXT_INT_ENABLE) != 0
    {
        dsp.check_external_interrupt();
    }
    if dsp.has_enabled_exception() {
        dsp.check_exceptions();
    }
    dsp.step_counter = dsp.step_counter.wrapping_add(1);

    let pc = dsp.pc;
    let inst = fetch_decoded(dsp, pc);
    dsp.pc = pc.wrapping_add(u16::from(inst.size));

    if inst.ext != ExtOp::NopExt {
        let wb = execute_ext(dsp, inst.ext, inst.opc, dma);
        execute_main_fallback(dsp, inst.main, inst.opc, inst.imm, dma, false);
        apply_ext_wb(dsp, wb);
    } else {
        execute_main_fallback(dsp, inst.main, inst.opc, inst.imm, dma, false);
    }

    if dsp.st[3] != 0 && dsp.st[2] != 0 && dsp.pc.wrapping_sub(1) == dsp.st[2] {
        dsp.handle_loop();
    }
}

#[cold]
#[inline(never)]
pub(crate) fn try_verify_idle_loop(
    dsp: &mut DspLle,
    pc: u16,
    max_len: u8,
    mut cycles: u64,
    dma: &mut dyn DmaMemory,
) -> u64 {
    let snap = RegSnap::capture(dsp);
    let limit = cycles.min(u64::from(max_len));
    let mut ran = 0u64;
    let mut matched_len = 0u8;
    while ran < limit && !dsp.is_halted() {
        let cur_pc = dsp.pc;
        let cur_inst = fetch_decoded(dsp, cur_pc);
        if !cur_inst.is_pure(dsp.cr) {
            break;
        }
        if dsp.st[3] != 0
            && dsp.st[2] != 0
            && cur_pc.wrapping_add(u16::from(cur_inst.size)).wrapping_sub(1) == dsp.st[2]
        {
            break;
        }
        step_one(dsp, dma);
        ran += 1;
        if dsp.has_enabled_exception() {
            break;
        }
        if dsp.pc == pc && RegSnap::capture(dsp) == snap {
            matched_len = ran as u8;
            break;
        }
    }
    cycles -= ran;
    if matched_len != 0 {
        dsp.verified_idle = Some((pc, matched_len));
        let len_u64 = u64::from(matched_len);
        if cycles >= len_u64 {
            let skip = (cycles / len_u64) * len_u64;
            dsp.step_counter = dsp.step_counter.wrapping_add(skip);
            cycles -= skip;
        }
    }
    cycles
}

/// Runs `cycles` DSP cycles in a tight hoisted loop with straight-line hardware
/// loop bursting and exact-iteration O(1) fast-forwarding for fixed-point-verified
/// pure polling loops.
pub fn run_cycles(dsp: &mut DspLle, mut cycles: u64, dma: &mut dyn DmaMemory) {
    while cycles > 0 && !dsp.is_halted() {
        // Fast path 1: already parked in a fixed-point-verified pure idle wait loop.
        if let Some((loop_pc, loop_len)) = dsp.verified_idle
            && !dsp.has_enabled_exception()
            && dsp.pc == loop_pc
        {
            let len = u64::from(loop_len);
            if cycles >= len {
                let skip = (cycles / len) * len;
                dsp.step_counter = dsp.step_counter.wrapping_add(skip);
                cycles -= skip;
                if cycles == 0 {
                    break;
                }
            }
        }

        if (dsp.control_reg & crate::lle::CR_EXTERNAL_INT) != 0
            && (dsp.sr & crate::lle::SR_EXT_INT_ENABLE) != 0
        {
            dsp.check_external_interrupt();
        }
        if dsp.exceptions != 0 && dsp.has_enabled_exception() {
            dsp.check_exceptions();
        }

        // Fast path 2: straight-line hardware loop burst (covers ~70% of active DSP mixing).
        if dsp.st[3] > 0 && dsp.st[2] > 0 && dsp.pc == dsp.st[0] {
            let start_pc = dsp.st[0];
            let end_pc = dsp.st[2];
            if let Some(slot) = lookup_straight_hw_loop(dsp, start_pc, end_pc) {
                let body_insts = dsp.hw_loop_cache[slot].body_insts;
                if cycles >= u64::from(body_insts) {
                    let before = cycles;
                    cycles = run_straight_hw_loop(dsp, cycles, slot, dma);
                    if cycles < before {
                        continue;
                    }
                }
            }
        }

        let pc = dsp.pc;
        let inst = fetch_decoded(dsp, pc);

        // Fast path 3: entering a statically-tagged pure cycle with enough cycles to verify.
        let max_len = inst.wait_meta & WAIT_LEN_MASK;
        if max_len != 0
            && dsp.verified_idle.is_none()
            && !dsp.has_enabled_exception()
            && cycles >= 2
        {
            cycles = try_verify_idle_loop(dsp, pc, max_len, cycles, dma);
            continue;
        }

        // Normal hot execution path (compact scalar interpreter).
        dsp.step_counter = dsp.step_counter.wrapping_add(1);
        dsp.pc = pc.wrapping_add(u16::from(inst.size));

        let wb = if inst.ext != ExtOp::NopExt {
            execute_ext_step(dsp, inst.ext, inst.opc, dma)
        } else {
            ExtWb::None
        };
        execute_main_fallback(dsp, inst.main, inst.opc, inst.imm, dma, false);
        if !matches!(wb, ExtWb::None) {
            apply_ext_wb(dsp, wb);
        }

        if dsp.st[3] != 0 && dsp.st[2] != 0 && dsp.pc.wrapping_sub(1) == dsp.st[2] {
            dsp.handle_loop();
        }

        cycles -= 1;
    }
}

#[inline(always)]
const fn convert_long_acc(val: i64) -> i64 {
    (val << 24) >> 24
}

#[inline(always)]
const fn round_long_acc(val: i64) -> i64 {
    if (val & 0x1_0000) != 0 {
        val.wrapping_add(0x8000) & !0xffff
    } else {
        val.wrapping_add(0x7fff) & !0xffff
    }
}

#[inline(always)]
const fn is_carry_add(val: i64, result: i64) -> bool {
    (val as u64) > (result as u64)
}

#[inline(always)]
const fn is_carry_sub(val: i64, result: i64) -> bool {
    (val as u64) >= (result as u64)
}

#[inline(always)]
const fn is_overflow(val1: i64, val2: i64, res: i64) -> bool {
    ((val1 ^ res) & (val2 ^ res)) < 0
}

#[inline(always)]
const fn is_over_s32(acc: i64) -> bool {
    acc != (acc as i32) as i64
}

#[inline(always)]
const fn is_same_mem_area(a: u16, b: u16) -> bool {
    (a >> 10) == (b >> 10)
}

#[inline(always)]
const fn decode_7bit_shift(val: u16) -> i16 {
    if (val & 0x3f) == 0 {
        0
    } else if (val & 0x40) != 0 {
        -0x40 + (val & 0x3f) as i16
    } else {
        (val & 0x3f) as i16
    }
}

impl DspLle {
    #[inline(always)]
    pub(crate) fn handle_loop(&mut self) {
        let call_addr = self.st[0];
        let loop_addr = self.st[2];
        if loop_addr > 0 && self.st[3] > 0 && self.pc.wrapping_sub(1) == loop_addr {
            self.st[3] -= 1;
            if self.st[3] > 0 {
                self.pc = call_addr;
            } else {
                let _ = self.pop_stack(StackReg::Call);
                let _ = self.pop_stack(StackReg::LoopAddress);
                let _ = self.pop_stack(StackReg::LoopCounter);
            }
        }
    }

    #[inline(always)]
    fn check_condition(&self, cond: u16) -> bool {
        let carry = (self.sr & SR_CARRY) != 0;
        let overflow = (self.sr & SR_OVERFLOW) != 0;
        let over_s32 = (self.sr & SR_OVER_S32) != 0;
        let sign = (self.sr & SR_SIGN) != 0;
        let less = overflow != sign;
        let zero = (self.sr & SR_ARITH_ZERO) != 0;
        let logic_zero = (self.sr & SR_LOGIC_ZERO) != 0;
        let top2 = (self.sr & SR_TOP2BITS) != 0;
        let cond_b = !(over_s32 || top2) || zero;

        match cond & 0x0f {
            0x0 => !less,
            0x1 => less,
            0x2 => !less && !zero,
            0x3 => less || zero,
            0x4 => !zero,
            0x5 => zero,
            0x6 => !carry,
            0x7 => carry,
            0x8 => !over_s32,
            0x9 => over_s32,
            0xa => !cond_b,
            0xb => cond_b,
            0xc => !logic_zero,
            0xd => logic_zero,
            0xe => overflow,
            _ => true,
        }
    }

    #[inline(always)]
    fn inc_ar(&self, reg: usize) -> u16 {
        let ar = self.ar[reg];
        let wr = self.wr[reg];
        if wr == 0xffff {
            return ar.wrapping_add(1);
        }
        let ar32 = u32::from(ar);
        let wr32 = u32::from(wr);
        let mut nar = ar32.wrapping_add(1);
        if (nar ^ ar32) > ((wr32 | 1) << 1) {
            nar = nar.wrapping_sub(wr32 + 1);
        }
        nar as u16
    }

    #[inline(always)]
    fn dec_ar(&self, reg: usize) -> u16 {
        let ar = self.ar[reg];
        let wr = self.wr[reg];
        if wr == 0xffff {
            return ar.wrapping_sub(1);
        }
        let ar32 = u32::from(ar);
        let wr32 = u32::from(wr);
        let mut nar = ar32.wrapping_add(wr32);
        if ((nar ^ ar32) & ((wr32 | 1) << 1)) > wr32 {
            nar = nar.wrapping_sub(wr32 + 1);
        }
        nar as u16
    }

    #[inline(always)]
    fn increase_ar(&self, reg: usize, ix: i16) -> u16 {
        let ar = self.ar[reg];
        let wr = self.wr[reg];
        if wr == 0xffff {
            return ar.wrapping_add(ix as u16);
        }
        let ar32 = u32::from(ar);
        let wr32 = u32::from(wr);
        let ix32 = i32::from(ix);
        let mx = (wr32 | 1) << 1;
        let mut nar = ar32.wrapping_add(ix32 as u32);
        let dar = (nar ^ ar32 ^ (ix32 as u32)) & mx;
        if ix32 >= 0 {
            if dar > wr32 {
                nar = nar.wrapping_sub(wr32 + 1);
            }
        } else if (((nar.wrapping_add(wr32 + 1)) ^ nar) & dar) <= wr32 {
            nar = nar.wrapping_add(wr32 + 1);
        }
        nar as u16
    }

    #[inline(always)]
    fn decrease_ar(&self, reg: usize, ix: i16) -> u16 {
        let ar = self.ar[reg];
        let wr = self.wr[reg];
        if wr == 0xffff {
            return ar.wrapping_sub(ix as u16);
        }
        let ar32 = u32::from(ar);
        let wr32 = u32::from(wr);
        let ix32 = i32::from(ix);
        let mx = (wr32 | 1) << 1;
        let mut nar = ar32.wrapping_sub(ix32 as u32);
        let dar = (nar ^ ar32 ^ !(ix32 as u32)) & mx;
        if (ix32 as u32) > 0xffff_8000 {
            if dar > wr32 {
                nar = nar.wrapping_sub(wr32 + 1);
            }
        } else if (((nar.wrapping_add(wr32 + 1)) ^ nar) & dar) <= wr32 {
            nar = nar.wrapping_add(wr32 + 1);
        }
        nar as u16
    }

    #[inline(always)]
    fn update_sr16(&mut self, value: i16, carry: bool, overflow: bool, over_s32: bool) {
        let mut sr = self.sr & !SR_CMP_MASK;
        if carry {
            sr |= SR_CARRY;
        }
        if overflow {
            sr |= SR_OVERFLOW | SR_OVERFLOW_STICKY;
        }
        if value == 0 {
            sr |= SR_ARITH_ZERO;
        }
        if value < 0 {
            sr |= SR_SIGN;
        }
        if over_s32 {
            sr |= SR_OVER_S32;
        }
        let top2 = (value as u16) >> 14;
        if top2 == 0 || top2 == 3 {
            sr |= SR_TOP2BITS;
        }
        self.sr = sr;
    }

    #[inline(always)]
    fn update_sr64(&mut self, value: i64, carry: bool, overflow: bool) {
        let mut sr = self.sr & !SR_CMP_MASK;
        if carry {
            sr |= SR_CARRY;
        }
        if overflow {
            sr |= SR_OVERFLOW | SR_OVERFLOW_STICKY;
        }
        if value == 0 {
            sr |= SR_ARITH_ZERO;
        }
        if value < 0 {
            sr |= SR_SIGN;
        }
        if is_over_s32(value) {
            sr |= SR_OVER_S32;
        }
        let top2 = (value as u64) & 0xc000_0000;
        if top2 == 0 || top2 == 0xc000_0000 {
            sr |= SR_TOP2BITS;
        }
        self.sr = sr;
    }

    #[inline(always)]
    fn update_sr64_add(&mut self, val1: i64, val2: i64, result: i64) {
        self.update_sr64(result, is_carry_add(val1, result), is_overflow(val1, val2, result));
    }

    #[inline(always)]
    fn update_sr64_sub(&mut self, val1: i64, val2: i64, result: i64) {
        self.update_sr64(
            result,
            is_carry_sub(val1, result),
            is_overflow(val1, val2.wrapping_neg(), result),
        );
    }

    #[inline(always)]
    fn update_sr_logic_zero(&mut self, value: bool) {
        if value {
            self.sr |= SR_LOGIC_ZERO;
        } else {
            self.sr &= !SR_LOGIC_ZERO;
        }
    }

    #[inline(always)]
    fn multiply(&self, a: u16, b: u16, sign: u8) -> i64 {
        let mut prod: i64 = if sign == 1 && (self.sr & SR_MUL_UNSIGNED) != 0 {
            i64::from(u32::from(a).wrapping_mul(u32::from(b)))
        } else if sign == 2 && (self.sr & SR_MUL_UNSIGNED) != 0 {
            i64::from(a) * i64::from(b as i16)
        } else {
            i64::from(a as i16) * i64::from(b as i16)
        };
        if (self.sr & SR_MUL_MODIFY) == 0 {
            prod <<= 1;
        }
        prod
    }

    #[inline(always)]
    fn multiply_mulx(&self, axh0: u8, axh1: u8, val1: u16, val2: u16) -> i64 {
        match (axh0, axh1) {
            (0, 0) => self.multiply(val1, val2, 1),
            (0, 1) => self.multiply(val1, val2, 2),
            (1, 0) => self.multiply(val2, val1, 2),
            _ => self.multiply(val1, val2, 0),
        }
    }
}

#[inline(never)]
fn execute_ext_step(dsp: &mut DspLle, op: ExtOp, opc: u16, dma: &mut dyn DmaMemory) -> ExtWb {
    execute_ext(dsp, op, opc, dma)
}

#[inline(always)]
fn execute_ext(dsp: &mut DspLle, op: ExtOp, opc: u16, dma: &mut dyn DmaMemory) -> ExtWb {
    match op {
        ExtOp::NopExt => ExtWb::None,
        ExtOp::Dr => {
            let r = usize::from(opc & 0x3);
            dsp.ar[r] = dsp.dec_ar(r);
            ExtWb::None
        }
        ExtOp::Ir => {
            let r = usize::from(opc & 0x3);
            dsp.ar[r] = dsp.inc_ar(r);
            ExtWb::None
        }
        ExtOp::Nr => {
            let r = usize::from(opc & 0x3);
            dsp.ar[r] = dsp.increase_ar(r, dsp.ix[r] as i16);
            ExtWb::None
        }
        ExtOp::Mv => {
            let val = read_ext_acc(dsp, opc);
            let idx = ((opc >> 2) & 0x3) as u8;
            ExtWb::Ax { idx, val }
        }
        ExtOp::S => {
            let dreg = usize::from(opc & 0x3);
            let val = read_ext_acc(dsp, opc >> 3);
            dsp.write_dmem(dsp.ar[dreg], val, dma);
            dsp.ar[dreg] = dsp.inc_ar(dreg);
            ExtWb::None
        }
        ExtOp::Sn => {
            let dreg = usize::from(opc & 0x3);
            let val = read_ext_acc(dsp, opc >> 3);
            dsp.write_dmem(dsp.ar[dreg], val, dma);
            dsp.ar[dreg] = dsp.increase_ar(dreg, dsp.ix[dreg] as i16);
            ExtWb::None
        }
        ExtOp::L | ExtOp::Ln => {
            let sreg = usize::from(opc & 0x3);
            let dreg_off = ((opc >> 3) & 0x7) as u8;
            let val = dsp.read_dmem(dsp.ar[sreg], dma);
            dsp.ar[sreg] = if op == ExtOp::Ln {
                dsp.increase_ar(sreg, dsp.ix[sreg] as i16)
            } else {
                dsp.inc_ar(sreg)
            };
            if dreg_off < 4 {
                ExtWb::Ax { idx: dreg_off, val }
            } else {
                ExtWb::Acc { idx: dreg_off - 4, val, extend_40: (dsp.sr & SR_40_MODE_BIT) != 0 }
            }
        }
        ExtOp::Ls | ExtOp::Lsn | ExtOp::Lsm | ExtOp::Lsnm => {
            let sval = ac_m_sat(dsp, usize::from(opc & 0x1));
            let idx = ((opc >> 4) & 0x3) as u8;
            dsp.write_dmem(dsp.ar[3], sval, dma);
            let lval = dsp.read_dmem(dsp.ar[0], dma);
            dsp.ar[3] = if matches!(op, ExtOp::Lsm | ExtOp::Lsnm) {
                dsp.increase_ar(DSP_REG_AR3, dsp.ix[3] as i16)
            } else {
                dsp.inc_ar(DSP_REG_AR3)
            };
            dsp.ar[0] = if matches!(op, ExtOp::Lsn | ExtOp::Lsnm) {
                dsp.increase_ar(DSP_REG_AR0, dsp.ix[0] as i16)
            } else {
                dsp.inc_ar(DSP_REG_AR0)
            };
            ExtWb::Ax { idx, val: lval }
        }
        ExtOp::Sl | ExtOp::Sln | ExtOp::Slm | ExtOp::Slnm => {
            let sval = ac_m_sat(dsp, usize::from(opc & 0x1));
            let idx = ((opc >> 4) & 0x3) as u8;
            dsp.write_dmem(dsp.ar[0], sval, dma);
            let lval = dsp.read_dmem(dsp.ar[3], dma);
            dsp.ar[3] = if matches!(op, ExtOp::Slm | ExtOp::Slnm) {
                dsp.increase_ar(DSP_REG_AR3, dsp.ix[3] as i16)
            } else {
                dsp.inc_ar(DSP_REG_AR3)
            };
            dsp.ar[0] = if matches!(op, ExtOp::Sln | ExtOp::Slnm) {
                dsp.increase_ar(DSP_REG_AR0, dsp.ix[0] as i16)
            } else {
                dsp.inc_ar(DSP_REG_AR0)
            };
            ExtWb::Ax { idx, val: lval }
        }
        ExtOp::Ld | ExtOp::Ldn | ExtOp::Ldm | ExtOp::Ldnm => {
            let d0 = ((opc >> 5) & 0x1) as u8;
            let d1 = ((opc >> 4) & 0x1) as u8;
            let sreg = usize::from(opc & 0x3);
            let ar_s = dsp.ar[sreg];
            let ar_3 = dsp.ar[3];
            let v0 = dsp.read_dmem(ar_s, dma);
            let v1 = if is_same_mem_area(ar_s, ar_3) {
                dsp.read_dmem(ar_s, dma)
            } else {
                dsp.read_dmem(ar_3, dma)
            };
            dsp.ar[sreg] = if matches!(op, ExtOp::Ldn | ExtOp::Ldnm) {
                dsp.increase_ar(sreg, dsp.ix[sreg] as i16)
            } else {
                dsp.inc_ar(sreg)
            };
            dsp.ar[3] = if matches!(op, ExtOp::Ldm | ExtOp::Ldnm) {
                dsp.increase_ar(DSP_REG_AR3, dsp.ix[3] as i16)
            } else {
                dsp.inc_ar(DSP_REG_AR3)
            };
            ExtWb::LdPair { d0, v0, d1, v1 }
        }
        ExtOp::Ldax | ExtOp::Ldaxn | ExtOp::Ldaxm | ExtOp::Ldaxnm => {
            let sreg = usize::from((opc >> 5) & 0x1);
            let rreg = ((opc >> 4) & 0x1) as u8;
            let ar_s = dsp.ar[sreg];
            let ar_3 = dsp.ar[3];
            let v0 = dsp.read_dmem(ar_s, dma);
            let v1 = if is_same_mem_area(ar_s, ar_3) {
                dsp.read_dmem(ar_s, dma)
            } else {
                dsp.read_dmem(ar_3, dma)
            };
            dsp.ar[sreg] = if matches!(op, ExtOp::Ldaxn | ExtOp::Ldaxnm) {
                dsp.increase_ar(sreg, dsp.ix[sreg] as i16)
            } else {
                dsp.inc_ar(sreg)
            };
            dsp.ar[3] = if matches!(op, ExtOp::Ldaxm | ExtOp::Ldaxnm) {
                dsp.increase_ar(DSP_REG_AR3, dsp.ix[3] as i16)
            } else {
                dsp.inc_ar(DSP_REG_AR3)
            };
            ExtWb::AxPair { rreg, hi: v0, lo: v1 }
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_lines)]
fn execute_main(
    dsp: &mut DspLle,
    op: MainOp,
    opc: u16,
    imm: u16,
    dma: &mut dyn DmaMemory,
    skip_sr: bool,
) {
    match op {
        MainOp::Nop | MainOp::Nx => {}
        MainOp::Dar => {
            let idx = usize::from(opc & 0x3);
            dsp.ar[idx] = dsp.dec_ar(idx);
        }
        MainOp::Iar => {
            let idx = usize::from(opc & 0x3);
            dsp.ar[idx] = dsp.inc_ar(idx);
        }
        MainOp::Subarn => {
            let dreg = usize::from(opc & 0x3);
            let ix = dsp.ix[dreg] as i16;
            dsp.ar[dreg] = dsp.decrease_ar(dreg, ix);
        }
        MainOp::Addarn => {
            let dreg = usize::from(opc & 0x3);
            let sreg = usize::from((opc >> 2) & 0x3);
            let ix = dsp.ix[sreg] as i16;
            dsp.ar[dreg] = dsp.increase_ar(dreg, ix);
        }
        MainOp::Halt => {
            dsp.control_reg |= CR_HALT;
            dsp.pc = dsp.pc.wrapping_sub(1);
        }
        MainOp::Ret => {
            if dsp.check_condition(opc) {
                dsp.pc = dsp.pop_stack(StackReg::Call);
            }
        }
        MainOp::Rti => {
            if dsp.check_condition(opc) {
                dsp.sr = dsp.pop_stack(StackReg::Data);
                dsp.pc = dsp.pop_stack(StackReg::Call);
                if (dsp.control_reg & crate::lle::CR_EXTERNAL_INT) != 0 {
                    dsp.check_external_interrupt();
                }
            }
        }
        MainOp::Call => {
            if dsp.check_condition(opc) {
                dsp.store_stack(StackReg::Call, dsp.pc);
                dsp.pc = imm;
            }
        }
        MainOp::Ifcc => {
            if !dsp.check_condition(opc) {
                dsp.skip_instruction();
            }
        }
        MainOp::Jcc => {
            if dsp.check_condition(opc) {
                dsp.pc = imm;
            }
        }
        MainOp::Jmprcc => {
            if dsp.check_condition(opc) {
                let reg = usize::from((opc >> 5) & 0x7);
                dsp.pc = dsp.op_read_reg(reg);
            }
        }
        MainOp::Callr => {
            if dsp.check_condition(opc) {
                let reg = usize::from((opc >> 5) & 0x7);
                let addr = dsp.op_read_reg(reg);
                dsp.store_stack(StackReg::Call, dsp.pc);
                dsp.pc = addr;
            }
        }
        MainOp::Sbclr => {
            let bit = (opc & 0x7) + 6;
            dsp.sr &= !(1u16 << bit);
        }
        MainOp::Sbset => {
            let bit = (opc & 0x7) + 6;
            dsp.sr |= 1u16 << bit;
            if (dsp.control_reg & crate::lle::CR_EXTERNAL_INT) != 0 {
                dsp.check_external_interrupt();
            }
        }
        MainOp::Srbith => match (opc >> 8) & 0x7 {
            2 => dsp.sr &= !SR_MUL_MODIFY,
            3 => dsp.sr |= SR_MUL_MODIFY,
            4 => dsp.sr &= !SR_MUL_UNSIGNED,
            5 => dsp.sr |= SR_MUL_UNSIGNED,
            6 => dsp.sr &= !SR_40_MODE_BIT,
            7 => dsp.sr |= SR_40_MODE_BIT,
            _ => {}
        },
        MainOp::Lsl | MainOp::Asl => {
            let reg = usize::from((opc >> 8) & 0x1);
            let shift = u32::from(opc & 0x3f);
            let acc = (dsp.ac[reg] as u64).wrapping_shl(shift) as i64;
            dsp.set_long_acc(reg, acc);
            if !skip_sr {
                let res = dsp.ac[reg];
                dsp.update_sr64(res, false, false);
            }
        }
        MainOp::Lsr => {
            let reg = usize::from((opc >> 8) & 0x1);
            let shift = if (opc & 0x3f) == 0 { 0 } else { u32::from(0x40 - (opc & 0x3f)) };
            let acc = ((dsp.ac[reg] as u64) & 0x0000_00ff_ffff_ffff).wrapping_shr(shift) as i64;
            dsp.set_long_acc(reg, acc);
            if !skip_sr {
                let res = dsp.ac[reg];
                dsp.update_sr64(res, false, false);
            }
        }
        MainOp::Asr => {
            let reg = usize::from((opc >> 8) & 0x1);
            let shift = if (opc & 0x3f) == 0 { 0 } else { u32::from(0x40 - (opc & 0x3f)) };
            let acc = dsp.ac[reg].wrapping_shr(shift);
            dsp.set_long_acc(reg, acc);
            if !skip_sr {
                let res = dsp.ac[reg];
                dsp.update_sr64(res, false, false);
            }
        }
        MainOp::Lsrn => {
            let shift = decode_7bit_shift(dsp.ac_m(1));
            let mut acc = (dsp.ac[0] as u64) & 0x0000_00ff_ffff_ffff;
            if shift > 0 {
                acc = acc.wrapping_shr(shift as u32);
            } else if shift < 0 {
                acc = acc.wrapping_shl((-shift) as u32);
            }
            dsp.set_long_acc(0, acc as i64);
            let res = dsp.ac[0];
            dsp.update_sr64(res, false, false);
        }
        MainOp::Asrn => {
            let shift = decode_7bit_shift(dsp.ac_m(1));
            let mut acc = dsp.ac[0];
            if shift > 0 {
                acc = acc.wrapping_shr(shift as u32);
            } else if shift < 0 {
                acc = acc.wrapping_shl((-shift) as u32);
            }
            dsp.set_long_acc(0, acc);
            let res = dsp.ac[0];
            dsp.update_sr64(res, false, false);
        }
        MainOp::Lri => {
            let reg = usize::from(opc & 0x1f);
            dsp.op_write_reg(reg, imm);
            dsp.conditional_extend_accum(reg);
        }
        MainOp::Lr => {
            let reg = usize::from(opc & 0x1f);
            let val = dsp.read_dmem(imm, dma);
            dsp.op_write_reg(reg, val);
            dsp.conditional_extend_accum(reg);
        }
        MainOp::Sr => {
            let reg = usize::from(opc & 0x1f);
            let val = dsp.op_read_reg(reg);
            dsp.write_dmem(imm, val, dma);
        }
        MainOp::Mrr => {
            let sreg = usize::from(opc & 0x1f);
            let dreg = usize::from((opc >> 5) & 0x1f);
            let val = dsp.op_read_reg(sreg);
            dsp.op_write_reg(dreg, val);
            dsp.conditional_extend_accum(dreg);
        }
        MainOp::Si => {
            let addr = ((opc as u8) as i8) as u16;
            dsp.write_dmem(addr, imm, dma);
        }
        MainOp::Addis => {
            let dreg = usize::from((opc >> 8) & 0x1);
            let acc = dsp.ac[dreg];
            let s = i64::from((opc as u8) as i8) << 16;
            dsp.set_long_acc(dreg, acc.wrapping_add(s));
            let res = dsp.ac[dreg];
            dsp.update_sr64_add(acc, s, res);
        }
        MainOp::Cmpis => {
            let areg = usize::from((opc >> 8) & 0x1);
            let acc = dsp.ac[areg];
            let s = i64::from((opc as u8) as i8) << 16;
            let res = convert_long_acc(acc.wrapping_sub(s));
            dsp.update_sr64_sub(acc, s, res);
        }
        MainOp::Lris => {
            let reg = usize::from((opc >> 8) & 0x7) + DSP_REG_AXL0;
            let val = ((opc as u8) as i8) as u16;
            dsp.op_write_reg(reg, val);
            dsp.conditional_extend_accum(reg);
        }
        MainOp::Addi => {
            let areg = usize::from((opc >> 8) & 0x1);
            let acc = dsp.ac[areg];
            let s = i64::from(imm as i16) << 16;
            dsp.set_long_acc(areg, acc.wrapping_add(s));
            let res = dsp.ac[areg];
            dsp.update_sr64_add(acc, s, res);
        }
        MainOp::Xori => {
            let reg = usize::from((opc >> 8) & 0x1);
            let m = dsp.ac_m(reg) ^ imm;
            dsp.set_ac_m(reg, m);
            dsp.update_sr16(m as i16, false, false, is_over_s32(dsp.ac[reg]));
        }
        MainOp::Andi => {
            let reg = usize::from((opc >> 8) & 0x1);
            let m = dsp.ac_m(reg) & imm;
            dsp.set_ac_m(reg, m);
            dsp.update_sr16(m as i16, false, false, is_over_s32(dsp.ac[reg]));
        }
        MainOp::Ori => {
            let reg = usize::from((opc >> 8) & 0x1);
            let m = dsp.ac_m(reg) | imm;
            dsp.set_ac_m(reg, m);
            dsp.update_sr16(m as i16, false, false, is_over_s32(dsp.ac[reg]));
        }
        MainOp::Cmpi => {
            let reg = usize::from((opc >> 8) & 0x1);
            let val = dsp.ac[reg];
            let s = i64::from(imm as i16) << 16;
            let res = convert_long_acc(val.wrapping_sub(s));
            dsp.update_sr64_sub(val, s, res);
        }
        MainOp::Andf => {
            let reg = usize::from((opc >> 8) & 0x1);
            dsp.update_sr_logic_zero((dsp.ac_m(reg) & imm) == 0);
        }
        MainOp::Andcf => {
            let reg = usize::from((opc >> 8) & 0x1);
            dsp.update_sr_logic_zero((dsp.ac_m(reg) & imm) == imm);
        }
        MainOp::Ilrr | MainOp::Ilrrd | MainOp::Ilrri | MainOp::Ilrrn => {
            let sreg = usize::from(opc & 0x3);
            let acc_idx = usize::from((opc >> 8) & 0x1);
            let dreg = DSP_REG_ACM0 + acc_idx;
            let val = dsp.read_imem(dsp.ar[sreg]);
            dsp.set_ac_m(acc_idx, val);
            dsp.conditional_extend_accum(dreg);
            match op {
                MainOp::Ilrrd => dsp.ar[sreg] = dsp.dec_ar(sreg),
                MainOp::Ilrri => dsp.ar[sreg] = dsp.inc_ar(sreg),
                MainOp::Ilrrn => dsp.ar[sreg] = dsp.increase_ar(sreg, dsp.ix[sreg] as i16),
                _ => {}
            }
        }
        MainOp::Loop => {
            let reg = usize::from(opc & 0x1f);
            let cnt = dsp.op_read_reg(reg);
            let loop_pc = dsp.pc;
            if cnt != 0 {
                dsp.store_stack(StackReg::Call, loop_pc);
                dsp.store_stack(StackReg::LoopAddress, loop_pc);
                dsp.store_stack(StackReg::LoopCounter, cnt);
            } else {
                dsp.skip_instruction();
            }
        }
        MainOp::Loopi => {
            let cnt = opc & 0xff;
            let loop_pc = dsp.pc;
            if cnt != 0 {
                dsp.store_stack(StackReg::Call, loop_pc);
                dsp.store_stack(StackReg::LoopAddress, loop_pc);
                dsp.store_stack(StackReg::LoopCounter, cnt);
            } else {
                dsp.skip_instruction();
            }
        }
        MainOp::Bloop => {
            let reg = usize::from(opc & 0x1f);
            let cnt = dsp.op_read_reg(reg);
            if cnt != 0 {
                dsp.store_stack(StackReg::Call, dsp.pc);
                dsp.store_stack(StackReg::LoopAddress, imm);
                dsp.store_stack(StackReg::LoopCounter, cnt);
            } else {
                dsp.pc = imm;
                dsp.skip_instruction();
            }
        }
        MainOp::Bloopi => {
            let cnt = opc & 0xff;
            if cnt != 0 {
                dsp.store_stack(StackReg::Call, dsp.pc);
                dsp.store_stack(StackReg::LoopAddress, imm);
                dsp.store_stack(StackReg::LoopCounter, cnt);
            } else {
                dsp.pc = imm;
                dsp.skip_instruction();
            }
        }
        MainOp::Lrr | MainOp::Lrrd | MainOp::Lrri | MainOp::Lrrn => {
            let sreg = usize::from((opc >> 5) & 0x3);
            let dreg = usize::from(opc & 0x1f);
            let addr = dsp.ar[sreg];
            let val = dsp.read_dmem(addr, dma);
            dsp.op_write_reg(dreg, val);
            dsp.conditional_extend_accum(dreg);
            match op {
                MainOp::Lrrd => dsp.ar[sreg] = dsp.dec_ar(sreg),
                MainOp::Lrri => dsp.ar[sreg] = dsp.inc_ar(sreg),
                MainOp::Lrrn => dsp.ar[sreg] = dsp.increase_ar(sreg, dsp.ix[sreg] as i16),
                _ => {}
            }
        }
        MainOp::Srr | MainOp::Srrd | MainOp::Srri | MainOp::Srrn => {
            let dreg = usize::from((opc >> 5) & 0x3);
            let sreg = usize::from(opc & 0x1f);
            let val = dsp.op_read_reg(sreg);
            dsp.write_dmem(dsp.ar[dreg], val, dma);
            match op {
                MainOp::Srrd => dsp.ar[dreg] = dsp.dec_ar(dreg),
                MainOp::Srri => dsp.ar[dreg] = dsp.inc_ar(dreg),
                MainOp::Srrn => dsp.ar[dreg] = dsp.increase_ar(dreg, dsp.ix[dreg] as i16),
                _ => {}
            }
        }
        MainOp::Lrs => {
            let reg = usize::from((opc >> 8) & 0x7) + 0x18;
            let addr = (dsp.cr << 8) | (opc & 0xff);
            let val = dsp.read_dmem(addr, dma);
            dsp.op_write_reg(reg, val);
            dsp.conditional_extend_accum(reg);
        }
        MainOp::Srsh => {
            let reg = usize::from((opc >> 8) & 0x1) + DSP_REG_ACH0;
            let addr = (dsp.cr << 8) | (opc & 0xff);
            let val = dsp.op_read_reg(reg);
            dsp.write_dmem(addr, val, dma);
        }
        MainOp::Srs => {
            let reg = usize::from((opc >> 8) & 0x3) + DSP_REG_ACL0;
            let addr = (dsp.cr << 8) | (opc & 0xff);
            let val = dsp.op_read_reg(reg);
            dsp.write_dmem(addr, val, dma);
        }
        MainOp::Xorr => {
            let dreg = usize::from((opc >> 8) & 0x1);
            let sreg = usize::from((opc >> 9) & 0x1);
            let m = dsp.ac_m(dreg) ^ dsp.ax_h[sreg];
            dsp.set_ac_m(dreg, m);
            if !skip_sr {
                dsp.update_sr16(m as i16, false, false, is_over_s32(dsp.ac[dreg]));
            }
        }
        MainOp::Andr => {
            let dreg = usize::from((opc >> 8) & 0x1);
            let sreg = usize::from((opc >> 9) & 0x1);
            let m = dsp.ac_m(dreg) & dsp.ax_h[sreg];
            dsp.set_ac_m(dreg, m);
            if !skip_sr {
                dsp.update_sr16(m as i16, false, false, is_over_s32(dsp.ac[dreg]));
            }
        }
        MainOp::Orr => {
            let dreg = usize::from((opc >> 8) & 0x1);
            let sreg = usize::from((opc >> 9) & 0x1);
            let m = dsp.ac_m(dreg) | dsp.ax_h[sreg];
            dsp.set_ac_m(dreg, m);
            if !skip_sr {
                dsp.update_sr16(m as i16, false, false, is_over_s32(dsp.ac[dreg]));
            }
        }
        MainOp::Andc => {
            let dreg = usize::from((opc >> 8) & 0x1);
            let m = dsp.ac_m(dreg) & dsp.ac_m(1 - dreg);
            dsp.set_ac_m(dreg, m);
            if !skip_sr {
                dsp.update_sr16(m as i16, false, false, is_over_s32(dsp.ac[dreg]));
            }
        }
        MainOp::Orc => {
            let dreg = usize::from((opc >> 8) & 0x1);
            let m = dsp.ac_m(dreg) | dsp.ac_m(1 - dreg);
            dsp.set_ac_m(dreg, m);
            if !skip_sr {
                dsp.update_sr16(m as i16, false, false, is_over_s32(dsp.ac[dreg]));
            }
        }
        MainOp::Xorc => {
            let dreg = usize::from((opc >> 8) & 0x1);
            let m = dsp.ac_m(dreg) ^ dsp.ac_m(1 - dreg);
            dsp.set_ac_m(dreg, m);
            if !skip_sr {
                dsp.update_sr16(m as i16, false, false, is_over_s32(dsp.ac[dreg]));
            }
        }
        MainOp::Notc => {
            let dreg = usize::from((opc >> 8) & 0x1);
            let m = dsp.ac_m(dreg) ^ 0xffff;
            dsp.set_ac_m(dreg, m);
            if !skip_sr {
                dsp.update_sr16(m as i16, false, false, is_over_s32(dsp.ac[dreg]));
            }
        }
        MainOp::Lsrnrx => {
            let dreg = usize::from((opc >> 8) & 0x1);
            let sreg = usize::from((opc >> 9) & 0x1);
            let shift = decode_7bit_shift(dsp.ax_h[sreg]);
            let mut acc = (dsp.ac[dreg] as u64) & 0x0000_00ff_ffff_ffff;
            if shift > 0 {
                acc = acc.wrapping_shl(shift as u32);
            } else if shift < 0 {
                acc = acc.wrapping_shr((-shift) as u32);
            }
            dsp.set_long_acc(dreg, acc as i64);
            if !skip_sr {
                let res = dsp.ac[dreg];
                dsp.update_sr64(res, false, false);
            }
        }
        MainOp::Asrnrx => {
            let dreg = usize::from((opc >> 8) & 0x1);
            let sreg = usize::from((opc >> 9) & 0x1);
            let shift = decode_7bit_shift(dsp.ax_h[sreg]);
            let mut acc = dsp.ac[dreg];
            if shift > 0 {
                acc = acc.wrapping_shl(shift as u32);
            } else if shift < 0 {
                acc = acc.wrapping_shr((-shift) as u32);
            }
            dsp.set_long_acc(dreg, acc);
            if !skip_sr {
                let res = dsp.ac[dreg];
                dsp.update_sr64(res, false, false);
            }
        }
        MainOp::Lsrnr => {
            let dreg = usize::from((opc >> 8) & 0x1);
            let shift = decode_7bit_shift(dsp.ac_m(1 - dreg));
            let mut acc = (dsp.ac[dreg] as u64) & 0x0000_00ff_ffff_ffff;
            if shift > 0 {
                acc = acc.wrapping_shl(shift as u32);
            } else if shift < 0 {
                acc = acc.wrapping_shr((-shift) as u32);
            }
            dsp.set_long_acc(dreg, acc as i64);
            if !skip_sr {
                let res = dsp.ac[dreg];
                dsp.update_sr64(res, false, false);
            }
        }
        MainOp::Asrnr => {
            let dreg = usize::from((opc >> 8) & 0x1);
            let shift = decode_7bit_shift(dsp.ac_m(1 - dreg));
            let mut acc = dsp.ac[dreg];
            if shift > 0 {
                acc = acc.wrapping_shl(shift as u32);
            } else if shift < 0 {
                acc = acc.wrapping_shr((-shift) as u32);
            }
            dsp.set_long_acc(dreg, acc);
            if !skip_sr {
                let res = dsp.ac[dreg];
                dsp.update_sr64(res, false, false);
            }
        }
        MainOp::Addr => {
            let dreg = usize::from((opc >> 8) & 0x1);
            let sreg = usize::from((opc >> 9) & 0x3) + DSP_REG_AXL0;
            let acc = dsp.ac[dreg];
            let ax = match sreg {
                0x18 => i64::from(dsp.ax_l[0] as i16),
                0x19 => i64::from(dsp.ax_l[1] as i16),
                0x1a => i64::from(dsp.ax_h[0] as i16),
                0x1b => i64::from(dsp.ax_h[1] as i16),
                _ => 0,
            } << 16;
            dsp.set_long_acc(dreg, acc.wrapping_add(ax));
            let res = dsp.ac[dreg];
            dsp.update_sr64_add(acc, ax, res);
        }
        MainOp::Addax => {
            let dreg = usize::from((opc >> 8) & 0x1);
            let sreg = usize::from((opc >> 9) & 0x1);
            let acc = dsp.ac[dreg];
            let ax = i64::from(dsp.get_long_ax(sreg));
            dsp.set_long_acc(dreg, acc.wrapping_add(ax));
            let res = dsp.ac[dreg];
            dsp.update_sr64_add(acc, ax, res);
        }
        MainOp::Add => {
            let dreg = usize::from((opc >> 8) & 0x1);
            let a0 = dsp.ac[dreg];
            let a1 = dsp.ac[1 - dreg];
            dsp.set_long_acc(dreg, a0.wrapping_add(a1));
            let res = dsp.ac[dreg];
            dsp.update_sr64_add(a0, a1, res);
        }
        MainOp::Addp => {
            let dreg = usize::from((opc >> 8) & 0x1);
            let acc = dsp.ac[dreg];
            let prod = dsp.get_long_product();
            dsp.set_long_acc(dreg, acc.wrapping_add(prod));
            let res = dsp.ac[dreg];
            dsp.update_sr64_add(acc, prod, res);
        }
        MainOp::Subr => {
            let dreg = usize::from((opc >> 8) & 0x1);
            let sreg = usize::from((opc >> 9) & 0x3) + DSP_REG_AXL0;
            let acc = dsp.ac[dreg];
            let ax = match sreg {
                0x18 => i64::from(dsp.ax_l[0] as i16),
                0x19 => i64::from(dsp.ax_l[1] as i16),
                0x1a => i64::from(dsp.ax_h[0] as i16),
                0x1b => i64::from(dsp.ax_h[1] as i16),
                _ => 0,
            } << 16;
            dsp.set_long_acc(dreg, acc.wrapping_sub(ax));
            let res = dsp.ac[dreg];
            dsp.update_sr64_sub(acc, ax, res);
        }
        MainOp::Subax => {
            let dreg = usize::from((opc >> 8) & 0x1);
            let sreg = usize::from((opc >> 9) & 0x1);
            let acc = dsp.ac[dreg];
            let ax = i64::from(dsp.get_long_ax(sreg));
            dsp.set_long_acc(dreg, acc.wrapping_sub(ax));
            let res = dsp.ac[dreg];
            dsp.update_sr64_sub(acc, ax, res);
        }
        MainOp::Sub => {
            let dreg = usize::from((opc >> 8) & 0x1);
            let a0 = dsp.ac[dreg];
            let a1 = dsp.ac[1 - dreg];
            dsp.set_long_acc(dreg, a0.wrapping_sub(a1));
            let res = dsp.ac[dreg];
            dsp.update_sr64_sub(a0, a1, res);
        }
        MainOp::Subp => {
            let dreg = usize::from((opc >> 8) & 0x1);
            let acc = dsp.ac[dreg];
            let prod = dsp.get_long_product();
            dsp.set_long_acc(dreg, acc.wrapping_sub(prod));
            let res = dsp.ac[dreg];
            dsp.update_sr64_sub(acc, prod, res);
        }
        MainOp::Movr => {
            let areg = usize::from((opc >> 8) & 0x1);
            let sreg = usize::from((opc >> 9) & 0x3) + DSP_REG_AXL0;
            let ax = match sreg {
                0x18 => i64::from(dsp.ax_l[0] as i16),
                0x19 => i64::from(dsp.ax_l[1] as i16),
                0x1a => i64::from(dsp.ax_h[0] as i16),
                0x1b => i64::from(dsp.ax_h[1] as i16),
                _ => 0,
            } << 16;
            dsp.set_long_acc(areg, ax);
            if !skip_sr {
                dsp.update_sr64(ax, false, false);
            }
        }
        MainOp::Movax => {
            let dreg = usize::from((opc >> 8) & 0x1);
            let sreg = usize::from((opc >> 9) & 0x1);
            let ax = i64::from(dsp.get_long_ax(sreg));
            dsp.set_long_acc(dreg, ax);
            if !skip_sr {
                dsp.update_sr64(ax, false, false);
            }
        }
        MainOp::Mov => {
            let dreg = usize::from((opc >> 8) & 0x1);
            let acc = dsp.ac[1 - dreg];
            dsp.set_long_acc(dreg, acc);
            dsp.update_sr64(acc, false, false);
        }
        MainOp::Movp => {
            let dreg = usize::from((opc >> 8) & 0x1);
            let acc = dsp.get_long_product();
            dsp.set_long_acc(dreg, acc);
            if !skip_sr {
                let res = dsp.ac[dreg];
                dsp.update_sr64(res, false, false);
            }
        }
        MainOp::Addaxl => {
            let sreg = usize::from((opc >> 9) & 0x1);
            let dreg = usize::from((opc >> 8) & 0x1);
            let acc = dsp.ac[dreg];
            let acx = i64::from(dsp.ax_l[sreg]);
            dsp.set_long_acc(dreg, acc.wrapping_add(acx));
            let res = dsp.ac[dreg];
            dsp.update_sr64_add(acc, acx, res);
        }
        MainOp::Incm => {
            let dreg = usize::from((opc >> 8) & 0x1);
            let acc = dsp.ac[dreg];
            dsp.set_long_acc(dreg, acc.wrapping_add(0x1_0000));
            let res = dsp.ac[dreg];
            dsp.update_sr64_add(acc, 0x1_0000, res);
        }
        MainOp::Inc => {
            let dreg = usize::from((opc >> 8) & 0x1);
            let acc = dsp.ac[dreg];
            dsp.set_long_acc(dreg, acc.wrapping_add(1));
            let res = dsp.ac[dreg];
            dsp.update_sr64_add(acc, 1, res);
        }
        MainOp::Decm => {
            let dreg = usize::from((opc >> 8) & 0x1);
            let acc = dsp.ac[dreg];
            dsp.set_long_acc(dreg, acc.wrapping_sub(0x1_0000));
            let res = dsp.ac[dreg];
            dsp.update_sr64_sub(acc, 0x1_0000, res);
        }
        MainOp::Dec => {
            let dreg = usize::from((opc >> 8) & 0x1);
            let acc = dsp.ac[dreg];
            dsp.set_long_acc(dreg, acc.wrapping_sub(1));
            let res = dsp.ac[dreg];
            dsp.update_sr64_sub(acc, 1, res);
        }
        MainOp::Neg => {
            let dreg = usize::from((opc >> 8) & 0x1);
            let acc = dsp.ac[dreg];
            dsp.set_long_acc(dreg, 0i64.wrapping_sub(acc));
            let res = dsp.ac[dreg];
            dsp.update_sr64_sub(0, acc, res);
        }
        MainOp::Movnp => {
            let dreg = usize::from((opc >> 8) & 0x1);
            let acc = dsp.get_long_product().wrapping_neg();
            dsp.set_long_acc(dreg, acc);
            if !skip_sr {
                let res = dsp.ac[dreg];
                dsp.update_sr64(res, false, false);
            }
        }
        MainOp::Clr => {
            let reg = usize::from((opc >> 11) & 0x1);
            dsp.set_long_acc(reg, 0);
            dsp.update_sr64(0, false, false);
        }
        MainOp::Cmp => {
            let a0 = dsp.ac[0];
            let a1 = dsp.ac[1];
            let res = convert_long_acc(a0.wrapping_sub(a1));
            dsp.update_sr64_sub(a0, a1, res);
        }
        MainOp::Mulaxh => {
            let val = dsp.ax_h[0];
            let prod = dsp.multiply(val, val, 0);
            dsp.set_long_product(prod);
        }
        MainOp::Clrp => {
            dsp.prod_l = 0x0000;
            dsp.prod_m = 0xfff0;
            dsp.prod_h = 0x00ff;
            dsp.prod_m2 = 0x0010;
        }
        MainOp::Tstprod => {
            let prod = dsp.get_long_product();
            dsp.update_sr64(prod, false, false);
        }
        MainOp::Tstaxh => {
            let reg = usize::from((opc >> 8) & 0x1);
            dsp.update_sr16(dsp.ax_h[reg] as i16, false, false, false);
        }
        MainOp::Mul => {
            let sreg = usize::from((opc >> 11) & 0x1);
            let prod = dsp.multiply(dsp.ax_h[sreg], dsp.ax_l[sreg], 0);
            dsp.set_long_product(prod);
        }
        MainOp::Asr16 => {
            let reg = usize::from((opc >> 11) & 0x1);
            let acc = dsp.ac[reg] >> 16;
            dsp.set_long_acc(reg, acc);
            if !skip_sr {
                let res = dsp.ac[reg];
                dsp.update_sr64(res, false, false);
            }
        }
        MainOp::Mulmvz => {
            let rreg = usize::from((opc >> 8) & 0x1);
            let sreg = usize::from((opc >> 11) & 0x1);
            let acc = dsp.get_long_product_rounded();
            let prod = dsp.multiply(dsp.ax_l[sreg], dsp.ax_h[sreg], 0);
            dsp.set_long_product(prod);
            dsp.set_long_acc(rreg, acc);
            if !skip_sr {
                let res = dsp.ac[rreg];
                dsp.update_sr64(res, false, false);
            }
        }
        MainOp::Mulac => {
            let rreg = usize::from((opc >> 8) & 0x1);
            let sreg = usize::from((opc >> 11) & 0x1);
            let acc = dsp.ac[rreg].wrapping_add(dsp.get_long_product());
            let prod = dsp.multiply(dsp.ax_l[sreg], dsp.ax_h[sreg], 0);
            dsp.set_long_product(prod);
            dsp.set_long_acc(rreg, acc);
            if !skip_sr {
                let res = dsp.ac[rreg];
                dsp.update_sr64(res, false, false);
            }
        }
        MainOp::Mulmv => {
            let rreg = usize::from((opc >> 8) & 0x1);
            let sreg = usize::from((opc >> 11) & 0x1);
            let acc = dsp.get_long_product();
            let prod = dsp.multiply(dsp.ax_l[sreg], dsp.ax_h[sreg], 0);
            dsp.set_long_product(prod);
            dsp.set_long_acc(rreg, acc);
            if !skip_sr {
                let res = dsp.ac[rreg];
                dsp.update_sr64(res, false, false);
            }
        }
        MainOp::Mulx => {
            let treg = ((opc >> 11) & 0x1) as u8;
            let sreg = ((opc >> 12) & 0x1) as u8;
            let v1 = if sreg == 0 { dsp.ax_l[0] } else { dsp.ax_h[0] };
            let v2 = if treg == 0 { dsp.ax_l[1] } else { dsp.ax_h[1] };
            let prod = dsp.multiply_mulx(sreg, treg, v1, v2);
            dsp.set_long_product(prod);
        }
        MainOp::Abs => {
            let dreg = usize::from((opc >> 11) & 0x1);
            let mut acc = dsp.ac[dreg];
            if acc < 0 {
                acc = 0i64.wrapping_sub(acc);
            }
            dsp.set_long_acc(dreg, acc);
            if !skip_sr {
                let res = dsp.ac[dreg];
                dsp.update_sr64(res, false, false);
            }
        }
        MainOp::Mulxmvz => {
            let rreg = usize::from((opc >> 8) & 0x1);
            let treg = ((opc >> 11) & 0x1) as u8;
            let sreg = ((opc >> 12) & 0x1) as u8;
            let acc = dsp.get_long_product_rounded();
            let v1 = if sreg == 0 { dsp.ax_l[0] } else { dsp.ax_h[0] };
            let v2 = if treg == 0 { dsp.ax_l[1] } else { dsp.ax_h[1] };
            let prod = dsp.multiply_mulx(sreg, treg, v1, v2);
            dsp.set_long_product(prod);
            dsp.set_long_acc(rreg, acc);
            if !skip_sr {
                let res = dsp.ac[rreg];
                dsp.update_sr64(res, false, false);
            }
        }
        MainOp::Mulxac => {
            let rreg = usize::from((opc >> 8) & 0x1);
            let treg = ((opc >> 11) & 0x1) as u8;
            let sreg = ((opc >> 12) & 0x1) as u8;
            let acc = dsp.ac[rreg].wrapping_add(dsp.get_long_product());
            let v1 = if sreg == 0 { dsp.ax_l[0] } else { dsp.ax_h[0] };
            let v2 = if treg == 0 { dsp.ax_l[1] } else { dsp.ax_h[1] };
            let prod = dsp.multiply_mulx(sreg, treg, v1, v2);
            dsp.set_long_product(prod);
            dsp.set_long_acc(rreg, acc);
            if !skip_sr {
                let res = dsp.ac[rreg];
                dsp.update_sr64(res, false, false);
            }
        }
        MainOp::Mulxmv => {
            let rreg = usize::from((opc >> 8) & 0x1);
            let treg = ((opc >> 11) & 0x1) as u8;
            let sreg = ((opc >> 12) & 0x1) as u8;
            let acc = dsp.get_long_product();
            let v1 = if sreg == 0 { dsp.ax_l[0] } else { dsp.ax_h[0] };
            let v2 = if treg == 0 { dsp.ax_l[1] } else { dsp.ax_h[1] };
            let prod = dsp.multiply_mulx(sreg, treg, v1, v2);
            dsp.set_long_product(prod);
            dsp.set_long_acc(rreg, acc);
            if !skip_sr {
                let res = dsp.ac[rreg];
                dsp.update_sr64(res, false, false);
            }
        }
        MainOp::Tst => {
            let reg = usize::from((opc >> 11) & 0x1);
            let acc = dsp.ac[reg];
            dsp.update_sr64(acc, false, false);
        }
        MainOp::Mulc => {
            let treg = usize::from((opc >> 11) & 0x1);
            let sreg = usize::from((opc >> 12) & 0x1);
            let prod = dsp.multiply(dsp.ac_m(sreg), dsp.ax_h[treg], 0);
            dsp.set_long_product(prod);
        }
        MainOp::Cmpaxh => {
            let rreg = usize::from((opc >> 12) & 0x1);
            let sreg = usize::from((opc >> 11) & 0x1);
            let acc = dsp.ac[sreg];
            let ax = i64::from(dsp.ax_h[rreg] as i16) << 16;
            let res = convert_long_acc(acc.wrapping_sub(ax));
            dsp.update_sr64_sub(acc, ax, res);
        }
        MainOp::Mulcmvz => {
            let rreg = usize::from((opc >> 8) & 0x1);
            let treg = usize::from((opc >> 11) & 0x1);
            let sreg = usize::from((opc >> 12) & 0x1);
            let acc = dsp.get_long_product_rounded();
            let prod = dsp.multiply(dsp.ac_m(sreg), dsp.ax_h[treg], 0);
            dsp.set_long_product(prod);
            dsp.set_long_acc(rreg, acc);
            if !skip_sr {
                let res = dsp.ac[rreg];
                dsp.update_sr64(res, false, false);
            }
        }
        MainOp::Mulcac => {
            let rreg = usize::from((opc >> 8) & 0x1);
            let treg = usize::from((opc >> 11) & 0x1);
            let sreg = usize::from((opc >> 12) & 0x1);
            let acc = dsp.ac[rreg].wrapping_add(dsp.get_long_product());
            let prod = dsp.multiply(dsp.ac_m(sreg), dsp.ax_h[treg], 0);
            dsp.set_long_product(prod);
            dsp.set_long_acc(rreg, acc);
            if !skip_sr {
                let res = dsp.ac[rreg];
                dsp.update_sr64(res, false, false);
            }
        }
        MainOp::Mulcmv => {
            let rreg = usize::from((opc >> 8) & 0x1);
            let treg = usize::from((opc >> 11) & 0x1);
            let sreg = usize::from((opc >> 12) & 0x1);
            let acc = dsp.get_long_product();
            let prod = dsp.multiply(dsp.ac_m(sreg), dsp.ax_h[treg], 0);
            dsp.set_long_product(prod);
            dsp.set_long_acc(rreg, acc);
            if !skip_sr {
                let res = dsp.ac[rreg];
                dsp.update_sr64(res, false, false);
            }
        }
        MainOp::Maddx => {
            let treg = (opc >> 8) & 0x1;
            let sreg = (opc >> 9) & 0x1;
            let v1 = if sreg == 0 { dsp.ax_l[0] } else { dsp.ax_h[0] };
            let v2 = if treg == 0 { dsp.ax_l[1] } else { dsp.ax_h[1] };
            let prod = dsp.get_long_product().wrapping_add(dsp.multiply(v1, v2, 0));
            dsp.set_long_product(prod);
        }
        MainOp::Msubx => {
            let treg = (opc >> 8) & 0x1;
            let sreg = (opc >> 9) & 0x1;
            let v1 = if sreg == 0 { dsp.ax_l[0] } else { dsp.ax_h[0] };
            let v2 = if treg == 0 { dsp.ax_l[1] } else { dsp.ax_h[1] };
            let prod = dsp.get_long_product().wrapping_sub(dsp.multiply(v1, v2, 0));
            dsp.set_long_product(prod);
        }
        MainOp::Maddc => {
            let treg = usize::from((opc >> 8) & 0x1);
            let sreg = usize::from((opc >> 9) & 0x1);
            let prod = dsp.get_long_product().wrapping_add(dsp.multiply(
                dsp.ac_m(sreg),
                dsp.ax_h[treg],
                0,
            ));
            dsp.set_long_product(prod);
        }
        MainOp::Msubc => {
            let treg = usize::from((opc >> 8) & 0x1);
            let sreg = usize::from((opc >> 9) & 0x1);
            let prod = dsp.get_long_product().wrapping_sub(dsp.multiply(
                dsp.ac_m(sreg),
                dsp.ax_h[treg],
                0,
            ));
            dsp.set_long_product(prod);
        }
        MainOp::Lsl16 => {
            let reg = usize::from((opc >> 8) & 0x1);
            let acc = dsp.ac[reg] << 16;
            dsp.set_long_acc(reg, acc);
            if !skip_sr {
                let res = dsp.ac[reg];
                dsp.update_sr64(res, false, false);
            }
        }
        MainOp::Madd => {
            let sreg = usize::from((opc >> 8) & 0x1);
            let prod = dsp.get_long_product().wrapping_add(dsp.multiply(
                dsp.ax_l[sreg],
                dsp.ax_h[sreg],
                0,
            ));
            dsp.set_long_product(prod);
        }
        MainOp::Lsr16 => {
            let reg = usize::from((opc >> 8) & 0x1);
            let acc = (((dsp.ac[reg] as u64) & 0x0000_00ff_ffff_ffff) >> 16) as i64;
            dsp.set_long_acc(reg, acc);
            if !skip_sr {
                let res = dsp.ac[reg];
                dsp.update_sr64(res, false, false);
            }
        }
        MainOp::Msub => {
            let sreg = usize::from((opc >> 8) & 0x1);
            let prod = dsp.get_long_product().wrapping_sub(dsp.multiply(
                dsp.ax_l[sreg],
                dsp.ax_h[sreg],
                0,
            ));
            dsp.set_long_product(prod);
        }
        MainOp::Addpaxz => {
            let dreg = usize::from((opc >> 8) & 0x1);
            let sreg = usize::from((opc >> 9) & 0x1);
            let old_prod = dsp.get_long_product();
            let prod = dsp.get_long_product_rounded();
            let ax = i64::from(dsp.get_long_ax(sreg));
            let res = prod.wrapping_add(ax & !0xffff);
            dsp.set_long_acc(dreg, res);
            let final_res = dsp.ac[dreg];
            dsp.update_sr64(final_res, is_carry_add(old_prod, final_res), false);
        }
        MainOp::Clrl => {
            let reg = usize::from((opc >> 8) & 0x1);
            let acc = round_long_acc(dsp.ac[reg]);
            dsp.set_long_acc(reg, acc);
            if !skip_sr {
                let res = dsp.ac[reg];
                dsp.update_sr64(res, false, false);
            }
        }
        MainOp::Movpz => {
            let dreg = usize::from((opc >> 8) & 0x1);
            let acc = dsp.get_long_product_rounded();
            dsp.set_long_acc(dreg, acc);
            if !skip_sr {
                let res = dsp.ac[dreg];
                dsp.update_sr64(res, false, false);
            }
        }
    }
}
