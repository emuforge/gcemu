//! Full Macronix 16-bit DSP instruction decoder and interpreter (125 main + 25 extended opcodes).
//!
//! Reference: Dolphin `Core/DSP/Interpreter/DSPInt{Tables,Arithmetic,Branch,ExtOps,LoadStore,Misc,Multiplier}.cpp`
//! (GPL-2.0-or-later, additional copyrights by Duddie & Tratax).

use std::sync::LazyLock;

use gc_types::DmaMemory;

use crate::lle::{
    CR_HALT, DSP_REG_ACH0, DSP_REG_ACL0, DSP_REG_ACM0, DSP_REG_AR0, DSP_REG_AR3, DSP_REG_AXH0,
    DSP_REG_AXL0, DSP_REG_AXL1, DspLle, SR_40_MODE_BIT, SR_ARITH_ZERO, SR_CARRY, SR_CMP_MASK,
    SR_LOGIC_ZERO, SR_MUL_MODIFY, SR_MUL_UNSIGNED, SR_OVER_S32, SR_OVERFLOW, SR_OVERFLOW_STICKY,
    SR_SIGN, SR_TOP2BITS, StackReg,
};

/// Main opcode tag (125 entries + `Unknown`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum MainOp {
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
enum ExtOp {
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

/// Executes one decoded instruction (plus its extended parallel op when `opc >= 0x3000`).
pub fn execute(dsp: &mut DspLle, opc: u16, dma: &mut dyn DmaMemory) {
    let tables = &*OP_TABLES;
    let is_extended = opc >= 0x3000;

    if is_extended {
        let ext_idx =
            if (opc >> 12) == 0x3 { usize::from(opc & 0x7f) } else { usize::from(opc & 0xff) };
        execute_ext(dsp, tables.ext[ext_idx], opc, dma);
    }

    execute_main(dsp, tables.main[usize::from(opc)], opc, dma);

    if is_extended {
        dsp.apply_writeback_log();
    }
}

#[inline]
const fn convert_long_acc(val: i64) -> i64 {
    (val << 24) >> 24
}

#[inline]
const fn round_long_acc(val: i64) -> i64 {
    if (val & 0x1_0000) != 0 {
        val.wrapping_add(0x8000) & !0xffff
    } else {
        val.wrapping_add(0x7fff) & !0xffff
    }
}

#[inline]
const fn is_carry_add(val: i64, result: i64) -> bool {
    (val as u64) > (result as u64)
}

#[inline]
const fn is_carry_sub(val: i64, result: i64) -> bool {
    (val as u64) >= (result as u64)
}

#[inline]
const fn is_overflow(val1: i64, val2: i64, res: i64) -> bool {
    ((val1 ^ res) & (val2 ^ res)) < 0
}

#[inline]
const fn is_over_s32(acc: i64) -> bool {
    acc != (acc as i32) as i64
}

#[inline]
const fn is_same_mem_area(a: u16, b: u16) -> bool {
    (a >> 10) == (b >> 10)
}

#[inline]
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
    #[inline]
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

    #[inline]
    fn write_to_backlog(&mut self, slot: usize, reg: usize, value: u16) {
        self.wb_val[slot] = value;
        self.wb_idx[slot] = reg as i8;
    }

    #[inline]
    fn apply_writeback_log(&mut self) {
        for i in 0..4 {
            let reg = self.wb_idx[i];
            if reg < 0 {
                break;
            }
            self.op_write_reg(reg as usize, self.wb_val[i]);
            self.wb_idx[i] = -1;
        }
    }

    #[inline]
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

    #[inline]
    fn inc_ar(&self, reg: usize) -> u16 {
        let ar = u32::from(self.ar[reg]);
        let wr = u32::from(self.wr[reg]);
        let mut nar = ar.wrapping_add(1);
        if (nar ^ ar) > ((wr | 1) << 1) {
            nar = nar.wrapping_sub(wr + 1);
        }
        nar as u16
    }

    #[inline]
    fn dec_ar(&self, reg: usize) -> u16 {
        let ar = u32::from(self.ar[reg]);
        let wr = u32::from(self.wr[reg]);
        let mut nar = ar.wrapping_add(wr);
        if ((nar ^ ar) & ((wr | 1) << 1)) > wr {
            nar = nar.wrapping_sub(wr + 1);
        }
        nar as u16
    }

    #[inline]
    fn increase_ar(&self, reg: usize, ix: i16) -> u16 {
        let ar = u32::from(self.ar[reg]);
        let wr = u32::from(self.wr[reg]);
        let ix32 = i32::from(ix);
        let mx = (wr | 1) << 1;
        let mut nar = ar.wrapping_add(ix32 as u32);
        let dar = (nar ^ ar ^ (ix32 as u32)) & mx;
        if ix32 >= 0 {
            if dar > wr {
                nar = nar.wrapping_sub(wr + 1);
            }
        } else if (((nar.wrapping_add(wr + 1)) ^ nar) & dar) <= wr {
            nar = nar.wrapping_add(wr + 1);
        }
        nar as u16
    }

    #[inline]
    fn decrease_ar(&self, reg: usize, ix: i16) -> u16 {
        let ar = u32::from(self.ar[reg]);
        let wr = u32::from(self.wr[reg]);
        let ix32 = i32::from(ix);
        let mx = (wr | 1) << 1;
        let mut nar = ar.wrapping_sub(ix32 as u32);
        let dar = (nar ^ ar ^ !(ix32 as u32)) & mx;
        if (ix32 as u32) > 0xffff_8000 {
            if dar > wr {
                nar = nar.wrapping_sub(wr + 1);
            }
        } else if (((nar.wrapping_add(wr + 1)) ^ nar) & dar) <= wr {
            nar = nar.wrapping_add(wr + 1);
        }
        nar as u16
    }

    #[inline]
    fn update_sr16(&mut self, value: i16, carry: bool, overflow: bool, over_s32: bool) {
        self.sr &= !SR_CMP_MASK;
        if carry {
            self.sr |= SR_CARRY;
        }
        if overflow {
            self.sr |= SR_OVERFLOW | SR_OVERFLOW_STICKY;
        }
        if value == 0 {
            self.sr |= SR_ARITH_ZERO;
        }
        if value < 0 {
            self.sr |= SR_SIGN;
        }
        if over_s32 {
            self.sr |= SR_OVER_S32;
        }
        let top2 = (value as u16) >> 14;
        if top2 == 0 || top2 == 3 {
            self.sr |= SR_TOP2BITS;
        }
    }

    #[inline]
    fn update_sr64(&mut self, value: i64, carry: bool, overflow: bool) {
        self.sr &= !SR_CMP_MASK;
        if carry {
            self.sr |= SR_CARRY;
        }
        if overflow {
            self.sr |= SR_OVERFLOW | SR_OVERFLOW_STICKY;
        }
        if value == 0 {
            self.sr |= SR_ARITH_ZERO;
        }
        if value < 0 {
            self.sr |= SR_SIGN;
        }
        if is_over_s32(value) {
            self.sr |= SR_OVER_S32;
        }
        let top2 = (value as u64) & 0xc000_0000;
        if top2 == 0 || top2 == 0xc000_0000 {
            self.sr |= SR_TOP2BITS;
        }
    }

    #[inline]
    fn update_sr64_add(&mut self, val1: i64, val2: i64, result: i64) {
        self.update_sr64(result, is_carry_add(val1, result), is_overflow(val1, val2, result));
    }

    #[inline]
    fn update_sr64_sub(&mut self, val1: i64, val2: i64, result: i64) {
        self.update_sr64(
            result,
            is_carry_sub(val1, result),
            is_overflow(val1, val2.wrapping_neg(), result),
        );
    }

    #[inline]
    fn update_sr_logic_zero(&mut self, value: bool) {
        if value {
            self.sr |= SR_LOGIC_ZERO;
        } else {
            self.sr &= !SR_LOGIC_ZERO;
        }
    }

    #[inline]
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

    #[inline]
    fn multiply_mulx(&self, axh0: u8, axh1: u8, val1: u16, val2: u16) -> i64 {
        match (axh0, axh1) {
            (0, 0) => self.multiply(val1, val2, 1),
            (0, 1) => self.multiply(val1, val2, 2),
            (1, 0) => self.multiply(val2, val1, 2),
            _ => self.multiply(val1, val2, 0),
        }
    }
}

fn execute_ext(dsp: &mut DspLle, op: ExtOp, opc: u16, dma: &mut dyn DmaMemory) {
    match op {
        ExtOp::NopExt => {}
        ExtOp::Dr => {
            let r = usize::from(opc & 0x3);
            dsp.write_to_backlog(0, r, dsp.dec_ar(r));
        }
        ExtOp::Ir => {
            let r = usize::from(opc & 0x3);
            dsp.write_to_backlog(0, r, dsp.inc_ar(r));
        }
        ExtOp::Nr => {
            let r = usize::from(opc & 0x3);
            let ix = dsp.ix[r] as i16;
            dsp.write_to_backlog(0, r, dsp.increase_ar(r, ix));
        }
        ExtOp::Mv => {
            let sreg = usize::from(opc & 0x3) + DSP_REG_ACL0;
            let dreg = usize::from((opc >> 2) & 0x3) + DSP_REG_AXL0;
            let val = dsp.op_read_reg(sreg);
            dsp.write_to_backlog(0, dreg, val);
        }
        ExtOp::S => {
            let dreg = usize::from(opc & 0x3);
            let sreg = usize::from((opc >> 3) & 0x3) + DSP_REG_ACL0;
            let val = dsp.op_read_reg(sreg);
            dsp.write_dmem(dsp.ar[dreg], val, dma);
            dsp.write_to_backlog(0, dreg, dsp.inc_ar(dreg));
        }
        ExtOp::Sn => {
            let dreg = usize::from(opc & 0x3);
            let sreg = usize::from((opc >> 3) & 0x3) + DSP_REG_ACL0;
            let val = dsp.op_read_reg(sreg);
            dsp.write_dmem(dsp.ar[dreg], val, dma);
            let ix = dsp.ix[dreg] as i16;
            dsp.write_to_backlog(0, dreg, dsp.increase_ar(dreg, ix));
        }
        ExtOp::L => {
            let sreg = usize::from(opc & 0x3);
            let dreg = usize::from((opc >> 3) & 0x7) + DSP_REG_AXL0;
            let val = dsp.read_dmem(dsp.ar[sreg], dma);
            if dreg >= DSP_REG_ACM0 && (dsp.sr & SR_40_MODE_BIT) != 0 {
                let acc = dreg - DSP_REG_ACM0;
                dsp.write_to_backlog(
                    0,
                    acc + DSP_REG_ACH0,
                    if (val & 0x8000) != 0 { 0xffff } else { 0 },
                );
                dsp.write_to_backlog(1, dreg, val);
                dsp.write_to_backlog(2, acc + DSP_REG_ACL0, 0);
                dsp.write_to_backlog(3, sreg, dsp.inc_ar(sreg));
            } else {
                dsp.write_to_backlog(0, dreg, val);
                dsp.write_to_backlog(1, sreg, dsp.inc_ar(sreg));
            }
        }
        ExtOp::Ln => {
            let sreg = usize::from(opc & 0x3);
            let dreg = usize::from((opc >> 3) & 0x7) + DSP_REG_AXL0;
            let val = dsp.read_dmem(dsp.ar[sreg], dma);
            let ix = dsp.ix[sreg] as i16;
            if dreg >= DSP_REG_ACM0 && (dsp.sr & SR_40_MODE_BIT) != 0 {
                let acc = dreg - DSP_REG_ACM0;
                dsp.write_to_backlog(
                    0,
                    acc + DSP_REG_ACH0,
                    if (val & 0x8000) != 0 { 0xffff } else { 0 },
                );
                dsp.write_to_backlog(1, dreg, val);
                dsp.write_to_backlog(2, acc + DSP_REG_ACL0, 0);
                dsp.write_to_backlog(3, sreg, dsp.increase_ar(sreg, ix));
            } else {
                dsp.write_to_backlog(0, dreg, val);
                dsp.write_to_backlog(1, sreg, dsp.increase_ar(sreg, ix));
            }
        }
        ExtOp::Ls | ExtOp::Lsn | ExtOp::Lsm | ExtOp::Lsnm => {
            let sreg = usize::from(opc & 0x1) + DSP_REG_ACM0;
            let dreg = usize::from((opc >> 4) & 0x3) + DSP_REG_AXL0;
            let sval = dsp.op_read_reg(sreg);
            dsp.write_dmem(dsp.ar[3], sval, dma);
            let lval = dsp.read_dmem(dsp.ar[0], dma);
            dsp.write_to_backlog(0, dreg, lval);
            let next_ar3 = if matches!(op, ExtOp::Lsm | ExtOp::Lsnm) {
                dsp.increase_ar(DSP_REG_AR3, dsp.ix[3] as i16)
            } else {
                dsp.inc_ar(DSP_REG_AR3)
            };
            let next_ar0 = if matches!(op, ExtOp::Lsn | ExtOp::Lsnm) {
                dsp.increase_ar(DSP_REG_AR0, dsp.ix[0] as i16)
            } else {
                dsp.inc_ar(DSP_REG_AR0)
            };
            dsp.write_to_backlog(1, DSP_REG_AR3, next_ar3);
            dsp.write_to_backlog(2, DSP_REG_AR0, next_ar0);
        }
        ExtOp::Sl | ExtOp::Sln | ExtOp::Slm | ExtOp::Slnm => {
            let sreg = usize::from(opc & 0x1) + DSP_REG_ACM0;
            let dreg = usize::from((opc >> 4) & 0x3) + DSP_REG_AXL0;
            let sval = dsp.op_read_reg(sreg);
            dsp.write_dmem(dsp.ar[0], sval, dma);
            let lval = dsp.read_dmem(dsp.ar[3], dma);
            dsp.write_to_backlog(0, dreg, lval);
            let next_ar3 = if matches!(op, ExtOp::Slm | ExtOp::Slnm) {
                dsp.increase_ar(DSP_REG_AR3, dsp.ix[3] as i16)
            } else {
                dsp.inc_ar(DSP_REG_AR3)
            };
            let next_ar0 = if matches!(op, ExtOp::Sln | ExtOp::Slnm) {
                dsp.increase_ar(DSP_REG_AR0, dsp.ix[0] as i16)
            } else {
                dsp.inc_ar(DSP_REG_AR0)
            };
            dsp.write_to_backlog(1, DSP_REG_AR3, next_ar3);
            dsp.write_to_backlog(2, DSP_REG_AR0, next_ar0);
        }
        ExtOp::Ld | ExtOp::Ldn | ExtOp::Ldm | ExtOp::Ldnm => {
            let dreg = usize::from((opc >> 5) & 0x1);
            let rreg = usize::from((opc >> 4) & 0x1);
            let sreg = usize::from(opc & 0x3);
            let v0 = dsp.read_dmem(dsp.ar[sreg], dma);
            let v1 = if is_same_mem_area(dsp.ar[sreg], dsp.ar[3]) {
                dsp.read_dmem(dsp.ar[sreg], dma)
            } else {
                dsp.read_dmem(dsp.ar[3], dma)
            };
            dsp.write_to_backlog(0, (dreg << 1) + DSP_REG_AXL0, v0);
            dsp.write_to_backlog(1, (rreg << 1) + DSP_REG_AXL1, v1);
            let next_s = if matches!(op, ExtOp::Ldn | ExtOp::Ldnm) {
                dsp.increase_ar(sreg, dsp.ix[sreg] as i16)
            } else {
                dsp.inc_ar(sreg)
            };
            let next_3 = if matches!(op, ExtOp::Ldm | ExtOp::Ldnm) {
                dsp.increase_ar(DSP_REG_AR3, dsp.ix[3] as i16)
            } else {
                dsp.inc_ar(DSP_REG_AR3)
            };
            dsp.write_to_backlog(2, sreg, next_s);
            dsp.write_to_backlog(3, DSP_REG_AR3, next_3);
        }
        ExtOp::Ldax | ExtOp::Ldaxn | ExtOp::Ldaxm | ExtOp::Ldaxnm => {
            let sreg = usize::from((opc >> 5) & 0x1);
            let rreg = usize::from((opc >> 4) & 0x1);
            let v0 = dsp.read_dmem(dsp.ar[sreg], dma);
            let v1 = if is_same_mem_area(dsp.ar[sreg], dsp.ar[3]) {
                dsp.read_dmem(dsp.ar[sreg], dma)
            } else {
                dsp.read_dmem(dsp.ar[3], dma)
            };
            dsp.write_to_backlog(0, rreg + DSP_REG_AXH0, v0);
            dsp.write_to_backlog(1, rreg + DSP_REG_AXL0, v1);
            let next_s = if matches!(op, ExtOp::Ldaxn | ExtOp::Ldaxnm) {
                dsp.increase_ar(sreg, dsp.ix[sreg] as i16)
            } else {
                dsp.inc_ar(sreg)
            };
            let next_3 = if matches!(op, ExtOp::Ldaxm | ExtOp::Ldaxnm) {
                dsp.increase_ar(DSP_REG_AR3, dsp.ix[3] as i16)
            } else {
                dsp.inc_ar(DSP_REG_AR3)
            };
            dsp.write_to_backlog(2, sreg, next_s);
            dsp.write_to_backlog(3, DSP_REG_AR3, next_3);
        }
    }
}

#[allow(clippy::too_many_lines)]
fn execute_main(dsp: &mut DspLle, op: MainOp, opc: u16, dma: &mut dyn DmaMemory) {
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
            }
        }
        MainOp::Call => {
            let dest = dsp.fetch_instruction();
            if dsp.check_condition(opc) {
                dsp.store_stack(StackReg::Call, dsp.pc);
                dsp.pc = dest;
            }
        }
        MainOp::Ifcc => {
            if !dsp.check_condition(opc) {
                dsp.skip_instruction();
            }
        }
        MainOp::Jcc => {
            let dest = dsp.fetch_instruction();
            if dsp.check_condition(opc) {
                dsp.pc = dest;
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
            let res = dsp.ac[reg];
            dsp.update_sr64(res, false, false);
        }
        MainOp::Lsr => {
            let reg = usize::from((opc >> 8) & 0x1);
            let shift = if (opc & 0x3f) == 0 { 0 } else { u32::from(0x40 - (opc & 0x3f)) };
            let acc = ((dsp.ac[reg] as u64) & 0x0000_00ff_ffff_ffff).wrapping_shr(shift) as i64;
            dsp.set_long_acc(reg, acc);
            let res = dsp.ac[reg];
            dsp.update_sr64(res, false, false);
        }
        MainOp::Asr => {
            let reg = usize::from((opc >> 8) & 0x1);
            let shift = if (opc & 0x3f) == 0 { 0 } else { u32::from(0x40 - (opc & 0x3f)) };
            let acc = dsp.ac[reg].wrapping_shr(shift);
            dsp.set_long_acc(reg, acc);
            let res = dsp.ac[reg];
            dsp.update_sr64(res, false, false);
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
            let imm = dsp.fetch_instruction();
            dsp.op_write_reg(reg, imm);
            dsp.conditional_extend_accum(reg);
        }
        MainOp::Lr => {
            let reg = usize::from(opc & 0x1f);
            let addr = dsp.fetch_instruction();
            let val = dsp.read_dmem(addr, dma);
            dsp.op_write_reg(reg, val);
            dsp.conditional_extend_accum(reg);
        }
        MainOp::Sr => {
            let reg = usize::from(opc & 0x1f);
            let addr = dsp.fetch_instruction();
            let val = dsp.op_read_reg(reg);
            dsp.write_dmem(addr, val, dma);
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
            let imm = dsp.fetch_instruction();
            dsp.write_dmem(addr, imm, dma);
        }
        MainOp::Addis => {
            let dreg = usize::from((opc >> 8) & 0x1);
            let acc = dsp.ac[dreg];
            let imm = i64::from((opc as u8) as i8) << 16;
            dsp.set_long_acc(dreg, acc.wrapping_add(imm));
            let res = dsp.ac[dreg];
            dsp.update_sr64_add(acc, imm, res);
        }
        MainOp::Cmpis => {
            let areg = usize::from((opc >> 8) & 0x1);
            let acc = dsp.ac[areg];
            let imm = i64::from((opc as u8) as i8) << 16;
            let res = convert_long_acc(acc.wrapping_sub(imm));
            dsp.update_sr64_sub(acc, imm, res);
        }
        MainOp::Lris => {
            let reg = usize::from((opc >> 8) & 0x7) + DSP_REG_AXL0;
            let imm = ((opc as u8) as i8) as u16;
            dsp.op_write_reg(reg, imm);
            dsp.conditional_extend_accum(reg);
        }
        MainOp::Addi => {
            let areg = usize::from((opc >> 8) & 0x1);
            let acc = dsp.ac[areg];
            let imm = i64::from(dsp.fetch_instruction() as i16) << 16;
            dsp.set_long_acc(areg, acc.wrapping_add(imm));
            let res = dsp.ac[areg];
            dsp.update_sr64_add(acc, imm, res);
        }
        MainOp::Xori => {
            let reg = usize::from((opc >> 8) & 0x1);
            let imm = dsp.fetch_instruction();
            let m = dsp.ac_m(reg) ^ imm;
            dsp.set_ac_m(reg, m);
            dsp.update_sr16(m as i16, false, false, is_over_s32(dsp.ac[reg]));
        }
        MainOp::Andi => {
            let reg = usize::from((opc >> 8) & 0x1);
            let imm = dsp.fetch_instruction();
            let m = dsp.ac_m(reg) & imm;
            dsp.set_ac_m(reg, m);
            dsp.update_sr16(m as i16, false, false, is_over_s32(dsp.ac[reg]));
        }
        MainOp::Ori => {
            let reg = usize::from((opc >> 8) & 0x1);
            let imm = dsp.fetch_instruction();
            let m = dsp.ac_m(reg) | imm;
            dsp.set_ac_m(reg, m);
            dsp.update_sr16(m as i16, false, false, is_over_s32(dsp.ac[reg]));
        }
        MainOp::Cmpi => {
            let reg = usize::from((opc >> 8) & 0x1);
            let val = dsp.ac[reg];
            let imm = i64::from(dsp.fetch_instruction() as i16) << 16;
            let res = convert_long_acc(val.wrapping_sub(imm));
            dsp.update_sr64_sub(val, imm, res);
        }
        MainOp::Andf => {
            let reg = usize::from((opc >> 8) & 0x1);
            let imm = dsp.fetch_instruction();
            dsp.update_sr_logic_zero((dsp.ac_m(reg) & imm) == 0);
        }
        MainOp::Andcf => {
            let reg = usize::from((opc >> 8) & 0x1);
            let imm = dsp.fetch_instruction();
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
            let loop_pc = dsp.fetch_instruction();
            if cnt != 0 {
                dsp.store_stack(StackReg::Call, dsp.pc);
                dsp.store_stack(StackReg::LoopAddress, loop_pc);
                dsp.store_stack(StackReg::LoopCounter, cnt);
            } else {
                dsp.pc = loop_pc;
                dsp.skip_instruction();
            }
        }
        MainOp::Bloopi => {
            let cnt = opc & 0xff;
            let loop_pc = dsp.fetch_instruction();
            if cnt != 0 {
                dsp.store_stack(StackReg::Call, dsp.pc);
                dsp.store_stack(StackReg::LoopAddress, loop_pc);
                dsp.store_stack(StackReg::LoopCounter, cnt);
            } else {
                dsp.pc = loop_pc;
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
            dsp.update_sr16(m as i16, false, false, is_over_s32(dsp.ac[dreg]));
        }
        MainOp::Andr => {
            let dreg = usize::from((opc >> 8) & 0x1);
            let sreg = usize::from((opc >> 9) & 0x1);
            let m = dsp.ac_m(dreg) & dsp.ax_h[sreg];
            dsp.set_ac_m(dreg, m);
            dsp.update_sr16(m as i16, false, false, is_over_s32(dsp.ac[dreg]));
        }
        MainOp::Orr => {
            let dreg = usize::from((opc >> 8) & 0x1);
            let sreg = usize::from((opc >> 9) & 0x1);
            let m = dsp.ac_m(dreg) | dsp.ax_h[sreg];
            dsp.set_ac_m(dreg, m);
            dsp.update_sr16(m as i16, false, false, is_over_s32(dsp.ac[dreg]));
        }
        MainOp::Andc => {
            let dreg = usize::from((opc >> 8) & 0x1);
            let m = dsp.ac_m(dreg) & dsp.ac_m(1 - dreg);
            dsp.set_ac_m(dreg, m);
            dsp.update_sr16(m as i16, false, false, is_over_s32(dsp.ac[dreg]));
        }
        MainOp::Orc => {
            let dreg = usize::from((opc >> 8) & 0x1);
            let m = dsp.ac_m(dreg) | dsp.ac_m(1 - dreg);
            dsp.set_ac_m(dreg, m);
            dsp.update_sr16(m as i16, false, false, is_over_s32(dsp.ac[dreg]));
        }
        MainOp::Xorc => {
            let dreg = usize::from((opc >> 8) & 0x1);
            let m = dsp.ac_m(dreg) ^ dsp.ac_m(1 - dreg);
            dsp.set_ac_m(dreg, m);
            dsp.update_sr16(m as i16, false, false, is_over_s32(dsp.ac[dreg]));
        }
        MainOp::Notc => {
            let dreg = usize::from((opc >> 8) & 0x1);
            let m = dsp.ac_m(dreg) ^ 0xffff;
            dsp.set_ac_m(dreg, m);
            dsp.update_sr16(m as i16, false, false, is_over_s32(dsp.ac[dreg]));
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
            let res = dsp.ac[dreg];
            dsp.update_sr64(res, false, false);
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
            let res = dsp.ac[dreg];
            dsp.update_sr64(res, false, false);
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
            let res = dsp.ac[dreg];
            dsp.update_sr64(res, false, false);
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
            let res = dsp.ac[dreg];
            dsp.update_sr64(res, false, false);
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
            dsp.update_sr64(ax, false, false);
        }
        MainOp::Movax => {
            let dreg = usize::from((opc >> 8) & 0x1);
            let sreg = usize::from((opc >> 9) & 0x1);
            let ax = i64::from(dsp.get_long_ax(sreg));
            dsp.set_long_acc(dreg, ax);
            dsp.update_sr64(ax, false, false);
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
            let res = dsp.ac[dreg];
            dsp.update_sr64(res, false, false);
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
            let res = dsp.ac[dreg];
            dsp.update_sr64(res, false, false);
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
            let res = dsp.ac[reg];
            dsp.update_sr64(res, false, false);
        }
        MainOp::Mulmvz => {
            let rreg = usize::from((opc >> 8) & 0x1);
            let sreg = usize::from((opc >> 11) & 0x1);
            let acc = dsp.get_long_product_rounded();
            let prod = dsp.multiply(dsp.ax_l[sreg], dsp.ax_h[sreg], 0);
            dsp.set_long_product(prod);
            dsp.set_long_acc(rreg, acc);
            let res = dsp.ac[rreg];
            dsp.update_sr64(res, false, false);
        }
        MainOp::Mulac => {
            let rreg = usize::from((opc >> 8) & 0x1);
            let sreg = usize::from((opc >> 11) & 0x1);
            let acc = dsp.ac[rreg].wrapping_add(dsp.get_long_product());
            let prod = dsp.multiply(dsp.ax_l[sreg], dsp.ax_h[sreg], 0);
            dsp.set_long_product(prod);
            dsp.set_long_acc(rreg, acc);
            let res = dsp.ac[rreg];
            dsp.update_sr64(res, false, false);
        }
        MainOp::Mulmv => {
            let rreg = usize::from((opc >> 8) & 0x1);
            let sreg = usize::from((opc >> 11) & 0x1);
            let acc = dsp.get_long_product();
            let prod = dsp.multiply(dsp.ax_l[sreg], dsp.ax_h[sreg], 0);
            dsp.set_long_product(prod);
            dsp.set_long_acc(rreg, acc);
            let res = dsp.ac[rreg];
            dsp.update_sr64(res, false, false);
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
            let res = dsp.ac[dreg];
            dsp.update_sr64(res, false, false);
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
            let res = dsp.ac[rreg];
            dsp.update_sr64(res, false, false);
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
            let res = dsp.ac[rreg];
            dsp.update_sr64(res, false, false);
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
            let res = dsp.ac[rreg];
            dsp.update_sr64(res, false, false);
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
            let res = dsp.ac[rreg];
            dsp.update_sr64(res, false, false);
        }
        MainOp::Mulcac => {
            let rreg = usize::from((opc >> 8) & 0x1);
            let treg = usize::from((opc >> 11) & 0x1);
            let sreg = usize::from((opc >> 12) & 0x1);
            let acc = dsp.ac[rreg].wrapping_add(dsp.get_long_product());
            let prod = dsp.multiply(dsp.ac_m(sreg), dsp.ax_h[treg], 0);
            dsp.set_long_product(prod);
            dsp.set_long_acc(rreg, acc);
            let res = dsp.ac[rreg];
            dsp.update_sr64(res, false, false);
        }
        MainOp::Mulcmv => {
            let rreg = usize::from((opc >> 8) & 0x1);
            let treg = usize::from((opc >> 11) & 0x1);
            let sreg = usize::from((opc >> 12) & 0x1);
            let acc = dsp.get_long_product();
            let prod = dsp.multiply(dsp.ac_m(sreg), dsp.ax_h[treg], 0);
            dsp.set_long_product(prod);
            dsp.set_long_acc(rreg, acc);
            let res = dsp.ac[rreg];
            dsp.update_sr64(res, false, false);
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
            let res = dsp.ac[reg];
            dsp.update_sr64(res, false, false);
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
            let res = dsp.ac[reg];
            dsp.update_sr64(res, false, false);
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
            let res = dsp.ac[reg];
            dsp.update_sr64(res, false, false);
        }
        MainOp::Movpz => {
            let dreg = usize::from((opc >> 8) & 0x1);
            let acc = dsp.get_long_product_rounded();
            dsp.set_long_acc(dreg, acc);
            let res = dsp.ac[dreg];
            dsp.update_sr64(res, false, false);
        }
    }
}
