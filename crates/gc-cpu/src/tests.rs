//! Comprehensive unit tests for `gc-cpu` (Gekko PowerPC 750CXe interpreter,
//! Paired Singles, BAT/SR/Page Table MMU, Locked L1 + DMA, Write Gather Pipe,
//! Timebase/DEC/External/SC exceptions, wait-loop fast-forward, and `forge_state`).

use forge_state::{StateIo, Stateful};
use gc_types::map::{GX_FIFO_PHYSICAL_BASE, LOCKED_L1_BASE};
use gc_types::{Bus, Cost, Cycle, TIMER_RATIO};

use crate::Gekko;
use crate::regs::{
    GEKKO_PVR, cr_bits, fpscr_bits, hid0_bits, hid2_bits, hid4_bits, msr_bits, prog_cause, spr,
    xer_bits,
};

/// Compact physical bus mock for unit testing `gc-cpu`.
struct TestBus {
    mem: Vec<u8>,
    mmio: Vec<(u32, u32)>,
    wgp_bursts: Vec<[u8; 32]>,
    ext_irq: bool,
}

impl TestBus {
    fn new(size: usize) -> Self {
        Self { mem: vec![0; size], mmio: Vec::new(), wgp_bursts: Vec::new(), ext_irq: false }
    }

    fn write_code(&mut self, phys: u32, code: &[u32]) {
        for (i, &inst) in code.iter().enumerate() {
            let off = phys as usize + i * 4;
            self.mem[off..off + 4].copy_from_slice(&inst.to_be_bytes());
        }
    }

    fn put_u32(&mut self, phys: u32, val: u32) {
        let off = phys as usize;
        self.mem[off..off + 4].copy_from_slice(&val.to_be_bytes());
    }

    fn get_u32(&self, phys: u32) -> u32 {
        let off = phys as usize;
        u32::from_be_bytes(self.mem[off..off + 4].try_into().unwrap())
    }
}

impl Bus for TestBus {
    fn read8(&mut self, addr: u32, _now: Cycle) -> (u8, Cost) {
        let idx = addr as usize;
        if idx < self.mem.len() { (self.mem[idx], 0) } else { (0, 0) }
    }

    fn read16(&mut self, addr: u32, _now: Cycle) -> (u16, Cost) {
        let idx = addr as usize;
        if idx + 2 <= self.mem.len() {
            (u16::from_be_bytes([self.mem[idx], self.mem[idx + 1]]), 0)
        } else {
            (0, 0)
        }
    }

    fn read32(&mut self, addr: u32, _now: Cycle) -> (u32, Cost) {
        if let Some(&(_, v)) = self.mmio.iter().find(|&&(a, _)| a == addr) {
            return (v, 0);
        }
        let idx = addr as usize;
        if idx + 4 <= self.mem.len() {
            (u32::from_be_bytes(self.mem[idx..idx + 4].try_into().unwrap()), 0)
        } else {
            (0, 0)
        }
    }

    fn read64(&mut self, addr: u32, _now: Cycle) -> (u64, Cost) {
        let idx = addr as usize;
        if idx + 8 <= self.mem.len() {
            (u64::from_be_bytes(self.mem[idx..idx + 8].try_into().unwrap()), 0)
        } else {
            (0, 0)
        }
    }

    fn write8(&mut self, addr: u32, value: u8, _now: Cycle) -> Cost {
        let idx = addr as usize;
        if idx < self.mem.len() {
            self.mem[idx] = value;
        }
        0
    }

    fn write16(&mut self, addr: u32, value: u16, _now: Cycle) -> Cost {
        let idx = addr as usize;
        if idx + 2 <= self.mem.len() {
            self.mem[idx..idx + 2].copy_from_slice(&value.to_be_bytes());
        }
        0
    }

    fn write32(&mut self, addr: u32, value: u32, _now: Cycle) -> Cost {
        if addr >= 0x0C00_0000 {
            if let Some(slot) = self.mmio.iter_mut().find(|(a, _)| *a == addr) {
                slot.1 = value;
            } else {
                self.mmio.push((addr, value));
            }
            return 0;
        }
        let idx = addr as usize;
        if idx + 4 <= self.mem.len() {
            self.mem[idx..idx + 4].copy_from_slice(&value.to_be_bytes());
        }
        0
    }

    fn write64(&mut self, addr: u32, value: u64, _now: Cycle) -> Cost {
        let idx = addr as usize;
        if idx + 8 <= self.mem.len() {
            self.mem[idx..idx + 8].copy_from_slice(&value.to_be_bytes());
        }
        0
    }

    fn write_gather_pipe(&mut self, burst: &[u8; 32], _now: Cycle) {
        self.wgp_bursts.push(*burst);
    }

    fn mem1(&self) -> &[u8] {
        &self.mem
    }

    fn mem1_mut(&mut self) -> &mut [u8] {
        &mut self.mem
    }

    fn external_irq_pending(&self) -> bool {
        self.ext_irq
    }
}

// --- Instruction encoding helpers ---

const fn d_form(opcd: u32, rd: u32, ra: u32, imm: u16) -> u32 {
    (opcd << 26) | (rd << 21) | (ra << 16) | (imm as u32)
}

const fn x_form(opcd: u32, rd_or_rs: u32, ra: u32, rb: u32, xo: u32, rc: bool) -> u32 {
    (opcd << 26) | (rd_or_rs << 21) | (ra << 16) | (rb << 11) | (xo << 1) | (rc as u32)
}

const fn a_form(opcd: u32, fd: u32, fa: u32, fb: u32, fc: u32, xo: u32, rc: bool) -> u32 {
    (opcd << 26) | (fd << 21) | (fa << 16) | (fb << 11) | (fc << 6) | (xo << 1) | (rc as u32)
}

const fn m_form(opcd: u32, rs: u32, ra: u32, sh: u32, mb: u32, me: u32, rc: bool) -> u32 {
    (opcd << 26) | (rs << 21) | (ra << 16) | (sh << 11) | (mb << 6) | (me << 1) | (rc as u32)
}

const fn i_form(disp: i32, aa: bool, lk: bool) -> u32 {
    (18 << 26) | ((disp as u32) & 0x03FF_FFFC) | ((aa as u32) << 1) | (lk as u32)
}

const fn b_form(bo: u32, bi: u32, bd: i16, aa: bool, lk: bool) -> u32 {
    (16 << 26) | (bo << 21) | (bi << 16) | ((bd as u32) & 0xFFFC) | ((aa as u32) << 1) | (lk as u32)
}

const fn spr_field(spr_num: usize) -> u32 {
    let n = spr_num as u32;
    ((n & 0x1F) << 5) | ((n >> 5) & 0x1F)
}

const fn mtspr(spr_num: usize, rs: u32) -> u32 {
    (31 << 26) | (rs << 21) | (spr_field(spr_num) << 11) | (467 << 1)
}

const fn mfspr(rd: u32, spr_num: usize) -> u32 {
    (31 << 26) | (rd << 21) | (spr_field(spr_num) << 11) | (339 << 1)
}

const fn mftb(rd: u32, tbr_num: usize) -> u32 {
    (31 << 26) | (rd << 21) | (spr_field(tbr_num) << 11) | (371 << 1)
}

const fn psq_form(opcd: u32, reg: u32, ra: u32, w: bool, i: u32, disp: i16) -> u32 {
    (opcd << 26)
        | (reg << 21)
        | (ra << 16)
        | ((w as u32) << 15)
        | ((i & 7) << 12)
        | ((disp as u32) & 0xFFF)
}

const fn psq_x_form(reg: u32, ra: u32, rb: u32, w: bool, i: u32, subop6: u32) -> u32 {
    (4 << 26)
        | (reg << 21)
        | (ra << 16)
        | (rb << 11)
        | ((w as u32) << 10)
        | ((i & 7) << 7)
        | (subop6 << 1)
}

fn cpu_at(pc: u32) -> Gekko {
    let mut cpu = Gekko::new();
    cpu.pc = pc;
    cpu.npc = pc;
    cpu
}

#[test]
fn integer_alu_carry_overflow_mul_div_and_shifts() {
    let mut bus = TestBus::new(0x10000);
    let mut cpu = cpu_at(0x1000);

    let code = [
        d_form(14, 1, 0, 0x7FFF),           // addi r1, 0, 0x7FFF
        d_form(15, 2, 0, 0x7FFF),           // addis r2, 0, 0x7FFF (0x7FFF_0000)
        d_form(24, 2, 2, 0xFFFF),           // ori r2, r2, 0xFFFF (0x7FFF_FFFF = i32::MAX)
        x_form(31, 3, 2, 1, 778, true),     // addo. r3, r2, r1 -> overflow + negative CR0
        x_form(31, 4, 2, 2, 10, false),     // addc r4, r2, r2 -> CA=0 (0xFFFF_FFFE)
        d_form(12, 5, 4, 2),                // addic r5, r4, 2 -> 0, CA=1
        x_form(31, 6, 0, 0, 202, false),    // addze r6, r0 -> 0 + CA = 1
        d_form(14, 7, 0, (-10i16) as u16),  // addi r7, 0, -10
        d_form(14, 8, 0, 3),                // addi r8, 0, 3
        x_form(31, 9, 7, 8, 491, false),    // divw r9, r7, r8 -> -3
        d_form(15, 10, 0, 0x8000),          // addis r10, 0, 0x8000 (i32::MIN)
        d_form(14, 11, 0, (-1i16) as u16),  // addi r11, 0, -1
        x_form(31, 12, 10, 11, 1003, true), // divwo. r12, r10, r11 -> overflow -> 0xFFFF_FFFF
        x_form(31, 10, 13, 8, 824, false),  // srawi r13, r10, 8 -> 0xFF80_0000, CA=0
        x_form(31, 11, 14, 1, 824, false),  // srawi r14, r11, 1 -> -1, CA=1
        x_form(31, 2, 15, 0, 26, false),    // cntlzw r15, r2 -> 1
        x_form(31, 7, 16, 0, 954, false),   // extsb r16, r7 -> -10
        x_form(31, 17, 2, 8, 75, false),    // mulhw r17, r2, r8 -> 1
        x_form(31, 18, 2, 8, 235, false),   // mullw r18, r2, r8 -> 0x7FFF_FFFD
        x_form(31, 19, 10, 11, 459, false), // divwu r19, r10, r11 -> 0
        x_form(31, 10, 20, 8, 536, false),  // srw r20, r10, r8 -> 0x1000_0000
        x_form(31, 1, 21, 8, 24, false),    // slw r21, r1, r8 -> 0x0003_FFF8
    ];
    bus.write_code(0x1000, &code);

    for _ in 0..code.len() {
        cpu.step(&mut bus);
    }

    assert_eq!(cpu.gpr[3], 0x8000_7FFE);
    assert!(cpu.xer_so());
    assert!(cpu.xer_ov());
    assert_eq!(cpu.gpr[5], 0);
    assert_eq!(cpu.gpr[6], 1);
    assert_eq!(cpu.gpr[9] as i32, -3);
    assert_eq!(cpu.gpr[12], 0xFFFF_FFFF);
    assert_eq!(cpu.gpr[13], 0xFF80_0000);
    assert_eq!(cpu.gpr[14], 0xFFFF_FFFF);
    assert!(cpu.xer_ca());
    assert_eq!(cpu.gpr[15], 1);
    assert_eq!(cpu.gpr[16] as i32, -10);
    assert_eq!(cpu.gpr[17], 1);
    assert_eq!(cpu.gpr[18], 0x7FFF_FFFD);
    assert_eq!(cpu.gpr[19], 0);
    assert_eq!(cpu.gpr[20], 0x1000_0000);
    assert_eq!(cpu.gpr[21], 0x0003_FFF8);
}

#[test]
fn rotates_masks_cr_logic_branches_and_ctr_loop() {
    let mut bus = TestBus::new(0x10000);
    let mut cpu = cpu_at(0x2000);
    cpu.gpr[1] = 0x1234_5678;
    cpu.gpr[2] = 0xAAAA_AAAA;
    cpu.gpr[3] = 8;
    cpu.spr[spr::CTR] = 4;

    let code = [
        m_form(21, 1, 4, 8, 0, 23, true), // rlwinm. r4, r1, 8, 0, 23 -> 0x3456_7800
        m_form(20, 1, 2, 4, 28, 3, false), // rlwimi r2, r1, 4, 28, 3 (wrapping mask 0xF000_000F)
        m_form(23, 1, 5, 3, 24, 31, false), // rlwnm r5, r1, r3, 24, 31 -> 0x0000_0012
        d_form(11, 0, 5, 0x12),           // cmpi cr0, r5, 0x12 -> EQ
        x_form(19, 0, 2, 2, 289, false),  // creqv cr0.LT, cr0.EQ, cr0.EQ -> sets cr0.LT=1
        b_form(12, 0, 8, false, true),    // blt+ cr0, +8 with LK -> skips next inst
        d_form(14, 10, 0, 99),            // skipped: addi r10, 0, 99
        d_form(14, 10, 0, 42),            // target: addi r10, 0, 42
        d_form(14, 12, 12, 1),            // 0x2020: addi r12, r12, 1 (CTR loop)
        b_form(16, 0, -4, false, false),  // 0x2024: bdnz 0x2020 (4 iterations)
        i_form(8, false, true),           // 0x2028: bl +8 -> LR = 0x202C
        d_form(14, 11, 0, 77),            // 0x202C: return target
        x_form(19, 20, 0, 0, 16, false),  // 0x2030: blr -> returns to 0x202C
    ];
    bus.write_code(0x2000, &code);

    for _ in 0..17 {
        cpu.step(&mut bus);
    }
    assert_eq!(cpu.gpr[4], 0x3456_7800);
    assert_eq!(cpu.gpr[2], 0x2AAA_AAA1);
    assert_eq!(cpu.gpr[5], 0x0000_0012);
    assert_eq!(cpu.gpr[10], 42);
    assert_eq!(cpu.gpr[12], 4);
    assert_eq!(cpu.spr[spr::CTR], 0);
    assert_eq!(cpu.pc, 0x202C);
}

#[test]
fn load_store_byte_reverse_multiple_string_atomic_and_fp() {
    let mut bus = TestBus::new(0x10000);
    let mut cpu = cpu_at(0x1000);
    cpu.msr = msr_bits::FP;
    cpu.gpr[1] = 0x4000;
    cpu.gpr[2] = 0x1122_3344;
    cpu.gpr[3] = 0x5566_7788;
    cpu.gpr[4] = 4;
    cpu.gpr[29] = 0xDEAD_BEEF;
    cpu.gpr[30] = 0xCAFE_BABE;
    cpu.gpr[31] = 0x0123_4567;
    cpu.xer = 6; // byte count for lswx/stswx
    cpu.fpr[2].set_ps0_f64(12.5);

    let code = [
        x_form(31, 2, 1, 0, 662, false), // stwbrx r2, 0, r1 -> stores 0x4433_2211 at 0x4000
        x_form(31, 5, 1, 0, 534, false), // lwbrx r5, 0, r1 -> 0x1122_3344
        d_form(47, 29, 1, 0x10),         // stmw r29, 0x10(r1)
        d_form(46, 26, 1, 0x10),         // lmw r26, 0x10(r1) -> r26..r28 get r29..r31
        x_form(31, 2, 1, 4, 661, false), // stswx r2, r1, r4 (6 bytes at 0x4004)
        x_form(31, 6, 1, 4, 533, false), // lswx r6, r1, r4 -> r6=0x11223344, r7=0x55660000
        x_form(31, 8, 1, 0, 20, false),  // lwarx r8, 0, r1
        x_form(31, 3, 1, 0, 150, false), // stwcx. r3, 0, r1 -> succeeds (CR0.EQ=1)
        x_form(31, 2, 1, 0, 150, false), // stwcx. r2, 0, r1 -> fails (reservation cleared)
        d_form(52, 2, 1, 0x20),          // stfs f2, 0x20(r1) -> stores 12.5f32
        d_form(48, 3, 1, 0x20),          // lfs f3, 0x20(r1) -> fills ps0=ps1=12.5
        d_form(54, 2, 1, 0x28),          // stfd f2, 0x28(r1)
        d_form(50, 4, 1, 0x28),          // lfd f4, 0x28(r1)
    ];
    bus.write_code(0x1000, &code);

    for _ in 0..8 {
        cpu.step(&mut bus);
    }
    assert_eq!(cpu.gpr[5], 0x1122_3344);
    assert_eq!(cpu.gpr[26], 0xDEAD_BEEF);
    assert_eq!(cpu.gpr[27], 0xCAFE_BABE);
    assert_eq!(cpu.gpr[28], 0x0123_4567);
    assert_eq!(cpu.gpr[6], 0x1122_3344);
    assert_eq!(cpu.gpr[7], 0x5566_0000);
    assert_eq!(cpu.gpr[8], 0x4433_2211);
    assert_eq!(cpu.cr_field(0) & cr_bits::EQ, cr_bits::EQ);
    assert_eq!(bus.get_u32(0x4000), 0x5566_7788);

    // Second stwcx. fails, then FP load/stores execute.
    for _ in 0..5 {
        cpu.step(&mut bus);
    }
    assert_eq!(cpu.cr_field(0) & cr_bits::EQ, 0);
    assert_eq!(bus.get_u32(0x4000), 0x5566_7788);
    assert_eq!(cpu.fpr[3].ps0_f64(), 12.5);
    assert_eq!(cpu.fpr[3].ps1_f64(), 12.5);
    assert_eq!(cpu.fpr[4].ps0_f64(), 12.5);
}

#[test]
fn fpu_arithmetic_fprf_fctiwz_rounding_ni_and_single_fma_tie() {
    let mut bus = TestBus::new(0x10000);
    let mut cpu = cpu_at(0x1000);
    cpu.msr = msr_bits::FP;

    cpu.fpr[1].set_ps0_f64(3.75);
    cpu.fpr[2].set_ps0_f64(-2.5);
    cpu.fpr[3].set_ps0_f64(0.5);
    // Mario Strikers Charged single-precision FMA single-rounding case:
    cpu.fpr[10].fill_f32(f32::from_bits(0x4248_0000)); // 50.0
    cpu.fpr[11].fill_f32(f32::from_bits(0x1b1c_72a0)); // 1.2941055e-22
    cpu.fpr[12].fill_f32(f32::from_bits(0xbc88_cc38)); // -0.016698942

    let code = [
        a_form(63, 4, 1, 2, 0, 21, false), // fadd f4, f1, f2 -> 1.25 (PN)
        x_form(63, 5, 0, 2, 15, false),    // fctiwz f5, f2 -> -2 (trunc)
        x_form(63, 6, 0, 2, 14, false),    // fctiw f6, f2 -> -2 (ties-to-even)
        a_form(63, 7, 2, 1, 3, 23, false), // fsel f7, f2, f3, f1 -> f2 < 0 -> f1 (3.75)
        a_form(59, 8, 10, 11, 12, 29, false), // fmadds f8, f10, f12, f11 -> 0xbf55bf17
        a_form(59, 9, 0, 1, 0, 24, false), // fres f9, f1 -> ~1/3.75
        a_form(63, 13, 0, 1, 0, 26, false), // frsqrte f13, f1 -> ~1/sqrt(3.75)
    ];
    bus.write_code(0x1000, &code);

    cpu.step(&mut bus);
    assert_eq!(cpu.fpr[4].ps0_f64(), 1.25);
    assert_eq!((cpu.fpscr & fpscr_bits::FPRF_MASK) >> fpscr_bits::FPRF_SHIFT, 0x04); // +Normal

    cpu.step(&mut bus);
    assert_eq!(cpu.fpr[5].ps0, 0xFFF8_0000_FFFF_FFFE);

    cpu.step(&mut bus);
    assert_eq!(cpu.fpr[6].ps0, 0xFFF8_0000_FFFF_FFFE);

    cpu.step(&mut bus);
    assert_eq!(cpu.fpr[7].ps0_f64(), 3.75);

    cpu.step(&mut bus);
    assert_eq!((cpu.fpr[8].ps0_f64() as f32).to_bits(), 0xBF55_BF17);

    cpu.step(&mut bus);
    assert!((cpu.fpr[9].ps0_f64() - (1.0 / 3.75)).abs() < 1e-3);

    cpu.step(&mut bus);
    assert!((cpu.fpr[13].ps0_f64() - (1.0 / 3.75_f64.sqrt())).abs() < 1e-3);

    // Directed rounding (RN = 2 -> +Inf vs RN = 3 -> -Inf) on 1.0 / 3.0.
    cpu.fpr[16].set_ps0_f64(1.0);
    cpu.fpr[17].set_ps0_f64(3.0);
    cpu.fpscr = 2; // Towards +Inf
    bus.write_code(cpu.pc, &[a_form(63, 18, 16, 17, 0, 18, false)]); // fdiv f18, f16, f17
    cpu.step(&mut bus);
    let div_up = cpu.fpr[18].ps0;

    cpu.fpscr = 3; // Towards -Inf
    bus.write_code(cpu.pc, &[a_form(63, 19, 16, 17, 0, 18, false)]); // fdiv f19, f16, f17
    cpu.step(&mut bus);
    let div_down = cpu.fpr[19].ps0;
    assert_eq!(div_up, div_down + 1);

    // Non-IEEE (NI) mode flushes subnormal single results to signed zero.
    cpu.fpscr = fpscr_bits::NI;
    cpu.fpr[14].set_ps0_f64(-1e-40);
    bus.write_code(cpu.pc, &[x_form(63, 15, 0, 14, 12, false)]); // frsp f15, f14
    cpu.step(&mut bus);
    assert_eq!(cpu.fpr[15].ps0, 0x8000_0000_0000_0000); // -0.0
    assert_eq!((cpu.fpscr & fpscr_bits::FPRF_MASK) >> fpscr_bits::FPRF_SHIFT, 0x12); // -Zero
}

#[test]
fn fpu_unavailable_and_fpscr_ops() {
    let mut bus = TestBus::new(0x10000);
    let mut cpu = cpu_at(0x1000);
    cpu.msr = 0; // MSR.FP = 0

    bus.write_code(0x1000, &[a_form(63, 1, 2, 3, 0, 21, false)]); // fadd
    cpu.step(&mut bus);
    assert_eq!(cpu.pc, 0x0800); // FP Unavailable vector
    assert_eq!(cpu.spr[spr::SRR0], 0x1000);

    // Enable FP and test mtfsfi / mffs / fcmpo on QNaN setting VXVC.
    cpu.pc = 0x1100;
    cpu.msr = msr_bits::FP;
    cpu.fpr[1].ps0 = 0x7FF8_0000_0000_0000; // QNaN
    cpu.fpr[2].set_ps0_f64(1.0);
    bus.write_code(
        0x1100,
        &[
            x_form(63, 0, 1, 2, 32, false),  // fcmpo cr0, f1, f2 -> FU + VXVC
            x_form(63, 5, 0, 0, 583, false), // mffs f5
            x_form(63, 7 << 2, 0, 3 << 1, 134, false), // mtfsfi 7, 3 (sets RN=3)
        ],
    );
    cpu.step(&mut bus);
    assert_eq!(cpu.cr_field(0), 1); // FU
    assert_ne!(cpu.fpscr & fpscr_bits::VXVC, 0);
    assert_ne!(cpu.fpscr & fpscr_bits::FX, 0);
    cpu.step(&mut bus);
    assert_eq!(cpu.fpr[5].ps0_u32(), cpu.fpscr);
    cpu.step(&mut bus);
    assert_eq!(cpu.fpscr & fpscr_bits::RN_MASK, 3);
}

#[test]
fn paired_singles_and_gqr_quantized_load_store() {
    let mut bus = TestBus::new(0x10000);
    let mut cpu = cpu_at(0x1000);
    cpu.msr = msr_bits::FP;
    cpu.spr[spr::HID2] = hid2_bits::PSE | hid2_bits::LSQE;

    // GQR1: load/store i16 with scale = 4 (divide by 16 on load, multiply by 16 on store).
    cpu.spr[spr::GQR0 + 1] = (4 << 24) | (7 << 16) | (4 << 8) | 7;
    // GQR2: load/store u8 with scale = 2 (divide by 4 on load, multiply by 4 on store).
    cpu.spr[spr::GQR0 + 2] = (2 << 24) | (4 << 16) | (2 << 8) | 4;
    // GQR3: load/store i8 with negative scale = 62 (-2: multiply by 4 on load, divide by 4 on store).
    cpu.spr[spr::GQR0 + 3] = (62 << 24) | (6 << 16) | (62 << 8) | 6;

    cpu.gpr[1] = 0x3000;
    bus.put_u32(0x3000, ((32i16 as u16 as u32) << 16) | ((-48i16 as u16) as u32));
    bus.mem[0x3010] = (-3i8) as u8;
    bus.mem[0x3011] = 5u8;

    let code = [
        psq_form(56, 1, 1, false, 1, 0), // psq_l f1, 0(r1), W=0, I=1 -> [2.0, -3.0]
        psq_form(56, 2, 1, true, 1, 0),  // psq_l f2, 0(r1), W=1, I=1 -> [2.0, 1.0]
        a_form(4, 3, 1, 2, 0, 21, false), // ps_add f3, f1, f2 -> [4.0, -2.0]
        a_form(4, 4, 3, 2, 1, 10, false), // ps_sum0 f4, f3, f1, f2 -> [5.0, -3.0]
        x_form(4, 5, 3, 4, 560, false),  // ps_merge01 f5, f3, f4 -> [4.0, -3.0]
        psq_form(60, 5, 1, false, 1, 4), // psq_st f5, 4(r1), W=0, I=1 -> [64, -48]
        psq_form(60, 3, 1, false, 2, 8), // psq_st f3, 8(r1), W=0, I=2 (u8 clamp) -> [16, 0]
        psq_x_form(6, 1, 10, false, 2, 6), // psq_lx f6, r1, r10 (r10=8) -> [4.0, 0.0]
        psq_form(56, 7, 1, false, 3, 0x10), // psq_l f7, 0x10(r1), W=0, I=3 (i8 scale -2) -> [-12.0, 20.0]
        a_form(4, 8, 1, 0, 2, 13, false),   // ps_muls1 f8, f1, f2 -> [2*1, -3*1] = [2.0, -3.0]
        a_form(4, 9, 1, 3, 2, 11, false), // ps_sum1 f9, f1, f2, f3 -> [2.0, 2.0 + -2.0 = 0.0] (FPRF=PZ)
    ];
    cpu.gpr[10] = 8;
    bus.write_code(0x1000, &code);

    for _ in 0..code.len() {
        cpu.step(&mut bus);
    }

    assert_eq!(cpu.fpr[1].ps0_f64(), 2.0);
    assert_eq!(cpu.fpr[1].ps1_f64(), -3.0);
    assert_eq!(cpu.fpr[2].ps0_f64(), 2.0);
    assert_eq!(cpu.fpr[2].ps1_f64(), 1.0);
    assert_eq!(cpu.fpr[3].ps0_f64(), 4.0);
    assert_eq!(cpu.fpr[3].ps1_f64(), -2.0);
    assert_eq!(cpu.fpr[4].ps0_f64(), 5.0);
    assert_eq!(cpu.fpr[4].ps1_f64(), -3.0);
    assert_eq!(cpu.fpr[5].ps0_f64(), 4.0);
    assert_eq!(cpu.fpr[5].ps1_f64(), -3.0);
    assert_eq!(cpu.fpr[7].ps0_f64(), -12.0);
    assert_eq!(cpu.fpr[7].ps1_f64(), 20.0);
    assert_eq!(cpu.fpr[8].ps0_f64(), 2.0);
    assert_eq!(cpu.fpr[8].ps1_f64(), -3.0);
    assert_eq!(cpu.fpr[9].ps0_f64(), 2.0);
    assert_eq!(cpu.fpr[9].ps1_f64(), 0.0);
    assert_eq!((cpu.fpscr & fpscr_bits::FPRF_MASK) >> fpscr_bits::FPRF_SHIFT, 0x02); // +Zero from ps1

    let stored_i16 = bus.get_u32(0x3004);
    assert_eq!((stored_i16 >> 16) as i16, 64);
    assert_eq!(stored_i16 as i16, -48);
    assert_eq!(bus.mem[0x3008], 16);
    assert_eq!(bus.mem[0x3009], 0);
    assert_eq!(cpu.fpr[6].ps0_f64(), 4.0);
    assert_eq!(cpu.fpr[6].ps1_f64(), 0.0);

    // Clearing HID2.LSQE must make psq_l raise Illegal Instruction Program exception.
    cpu.spr[spr::HID2] = hid2_bits::PSE;
    bus.write_code(cpu.pc, &[psq_form(56, 1, 1, false, 1, 0)]);
    cpu.step(&mut bus);
    assert_eq!(cpu.pc, 0x0700);
    assert_ne!(cpu.spr[spr::SRR1] & prog_cause::ILLEGAL, 0);
}

#[test]
fn bat_and_segment_page_table_mmu() {
    let mut bus = TestBus::new(0x40000);
    let mut cpu = cpu_at(0x8000_1000);
    cpu.msr = msr_bits::IR | msr_bits::DR;

    // Standard GameCube BAT0: 0x8000_0000 -> 0x0000_0000 (256 MiB, BL=0x7FF, VS=1, PP=2).
    cpu.spr[spr::IBAT0U] = 0x8000_1FFE;
    cpu.spr[spr::IBAT0L] = 0x0000_0002;
    cpu.spr[spr::DBAT0U] = 0x8000_1FFE;
    cpu.spr[spr::DBAT0L] = 0x0000_0002;
    // Uncached MMIO DBAT1: 0xCC00_0000 -> 0x0C00_0000 (128 KiB, BL=0, VS=1, I=1, PP=2).
    cpu.spr[spr::DBAT1U] = 0xCC00_0002;
    cpu.spr[spr::DBAT1L] = 0x0C00_002A;
    // High DBAT4 enabled by HID4.SBE: 0x9000_0000 -> 0x0002_0000 (128 KiB, read-write).
    cpu.spr[spr::HID4] = hid4_bits::SBE;
    cpu.spr[spr::DBAT4U] = 0x9000_0002;
    cpu.spr[spr::DBAT4L] = 0x0002_0002;
    cpu.rebuild_bats();

    // Set up SDR1 page table at physical 0x0001_0000 (64 KiB, htabmask = 0).
    // Map virtual 0x7000_2000 (SR 7, VSID=0x123, page_index=0x0002) -> physical 0x0000_5000.
    // Also map virtual 0x7000_3000 via secondary hash (H=1) -> physical 0x0000_6000.
    cpu.sr[7] = 0x0000_0123;
    cpu.spr[spr::SDR1] = 0x0001_0000;
    cpu.update_sdr1();

    let vsid = 0x123u32;
    let pteg_primary = 0x0001_0000 | (((vsid ^ 0x0002) << 6) & 0xFFC0);
    bus.put_u32(pteg_primary, (1u32 << 31) | (vsid << 7)); // V=1, H=0, API=0
    bus.put_u32(pteg_primary + 4, 0x0000_5002); // RPN=5, PP=2

    let pteg_secondary = 0x0001_0000 | (((!(vsid ^ 0x0003)) << 6) & 0xFFC0);
    bus.put_u32(pteg_secondary + 16, (1u32 << 31) | (vsid << 7) | (1 << 6)); // V=1, H=1
    bus.put_u32(pteg_secondary + 20, 0x0000_6002); // RPN=6, PP=2

    bus.put_u32(0x0000_5000, 0xCAFE_1234);
    bus.put_u32(0x0000_6000, 0x1357_9BDF);
    bus.put_u32(0x0002_0000, 0xBEEF_5678);

    cpu.gpr[1] = 0x7000_2000;
    cpu.gpr[2] = 0x9000_0000;
    cpu.gpr[3] = 0xCC00_3004;
    cpu.gpr[4] = 0xABCD_EF01;
    cpu.gpr[9] = 0x7000_3000;

    let code = [
        d_form(32, 5, 1, 0),  // lwz r5, 0(r1) -> primary PTEG -> 0xCAFE_1234
        d_form(36, 4, 1, 4),  // stw r4, 4(r1) -> sets PTE C bit + writes 0x5004
        d_form(32, 6, 2, 0),  // lwz r6, 0(r2) -> High DBAT4 -> 0xBEEF_5678
        d_form(36, 4, 3, 0),  // stw r4, 0(r3) -> DBAT1 -> MMIO 0x0C00_3004
        d_form(32, 10, 9, 0), // lwz r10, 0(r9) -> secondary PTEG (H=1) -> 0x1357_9BDF
    ];
    bus.write_code(0x0000_1000, &code);

    for _ in 0..code.len() {
        cpu.step(&mut bus);
    }

    assert_eq!(cpu.gpr[5], 0xCAFE_1234);
    assert_eq!(bus.get_u32(0x0000_5004), 0xABCD_EF01);
    assert_eq!(bus.get_u32(pteg_primary + 4) & (3 << 7), 3 << 7); // R and C set
    assert_eq!(cpu.gpr[6], 0xBEEF_5678);
    assert_eq!(bus.read32(0x0C00_3004, 0).0, 0xABCD_EF01);
    assert_eq!(cpu.gpr[10], 0x1357_9BDF);

    // Unmapped read must raise DSI (0x0300) with DAR & DSISR set.
    cpu.gpr[7] = 0x5000_0000;
    bus.write_code(cpu.pc & 0xFFFF, &[d_form(32, 8, 7, 0)]);
    cpu.step(&mut bus);
    assert_eq!(cpu.pc, 0x0000_0300);
    assert_eq!(cpu.spr[spr::DAR], 0x5000_0000);
    assert_eq!(cpu.spr[spr::DSISR], 1 << 30);
}

#[test]
fn locked_l1_cache_dcbz_l_and_dma() {
    let mut bus = TestBus::new(0x10000);
    let mut cpu = cpu_at(0x1000);
    cpu.spr[spr::HID0] = hid0_bits::DCE;
    cpu.spr[spr::HID2] = hid2_bits::LCE;

    cpu.locked_l1[0..64].fill(0xAA);
    for i in 0..16u32 {
        bus.put_u32(0x4000 + i * 4, 0x1000_0000 + i);
    }

    cpu.gpr[1] = LOCKED_L1_BASE;
    // DMA Load: MEM1 0x4000 -> Locked L1 0xE000_0040, 2 blocks (64 bytes).
    cpu.gpr[2] = 0x4000;
    cpu.gpr[3] = (LOCKED_L1_BASE + 0x40) | (1 << 4) | (2 << 2) | (1 << 1);
    // DMA Store: Locked L1 0xE000_0040 -> MEM1 0x5000, 2 blocks.
    cpu.gpr[4] = 0x5000;
    cpu.gpr[5] = (LOCKED_L1_BASE + 0x40) | (2 << 2) | (1 << 1);

    let code = [
        x_form(4, 0, 1, 0, 1014, false), // dcbz_l 0, r1 -> zeroes Locked L1 [0..32]
        mtspr(spr::DMAU, 2),
        mtspr(spr::DMAL, 3),
        mtspr(spr::DMAU, 4),
        mtspr(spr::DMAL, 5),
        mfspr(6, spr::PVR),
    ];
    bus.write_code(0x1000, &code);

    for _ in 0..code.len() {
        cpu.step(&mut bus);
    }

    assert!(cpu.locked_l1[0..32].iter().all(|&b| b == 0));
    assert!(cpu.locked_l1[32..64].iter().all(|&b| b == 0xAA));
    for i in 0..16u32 {
        assert_eq!(bus.get_u32(0x5000 + i * 4), 0x1000_0000 + i);
    }
    assert_eq!(cpu.gpr[6], GEKKO_PVR);
}

#[test]
fn write_gather_pipe_flushes_32_byte_bursts() {
    let mut bus = TestBus::new(0x10000);
    let mut cpu = cpu_at(0x1000);
    cpu.spr[spr::HID2] = hid2_bits::WPE;
    cpu.spr[spr::WPAR] = GX_FIFO_PHYSICAL_BASE;
    cpu.gpr[1] = GX_FIFO_PHYSICAL_BASE;
    cpu.gpr[2] = 0x1122_3344;
    cpu.gpr[3] = 0x5566_7788;

    let mut code = Vec::new();
    for i in 0..10 {
        let reg = if i % 2 == 0 { 2 } else { 3 };
        code.push(d_form(36, reg, 1, 0)); // stw reg, 0(r1)
    }
    bus.write_code(0x1000, &code);

    for _ in 0..code.len() {
        cpu.step(&mut bus);
    }

    assert_eq!(bus.wgp_bursts.len(), 1);
    assert_eq!(&bus.wgp_bursts[0][0..4], &0x1122_3344u32.to_be_bytes());
    assert_eq!(&bus.wgp_bursts[0][4..8], &0x5566_7788u32.to_be_bytes());
    assert_eq!(cpu.wgp_buffered_bytes(), 8);

    // mtspr WPAR resets the staging buffer.
    cpu.gpr[4] = GX_FIFO_PHYSICAL_BASE;
    bus.write_code(cpu.pc, &[mtspr(spr::WPAR, 4)]);
    cpu.step(&mut bus);
    assert_eq!(cpu.wgp_buffered_bytes(), 0);
}

#[test]
fn timebase_decrementer_external_irq_syscall_and_rfi() {
    let mut bus = TestBus::new(0x10000);
    let mut cpu = cpu_at(0x1000);
    cpu.msr = msr_bits::EE;
    cpu.set_decrementer(2); // fires after 2 * 12 = 24 cycles

    let mut code = vec![(17 << 26) | 2]; // sc
    code.resize(50, d_form(24, 0, 0, 0)); // nops
    bus.write_code(0x1000, &code);

    // Syscall handler at 0x0C00: addi r20, r20, 1; rfi
    bus.write_code(0x0C00, &[d_form(14, 20, 20, 1), x_form(19, 0, 0, 0, 50, false)]);
    // Decrementer handler at 0x0900: addi r21, r21, 1; rfi
    bus.write_code(0x0900, &[d_form(14, 21, 21, 1), x_form(19, 0, 0, 0, 50, false)]);
    // External IRQ handler at 0x0500: addi r22, r22, 1; rfi
    bus.write_code(0x0500, &[d_form(14, 22, 22, 1), x_form(19, 0, 0, 0, 50, false)]);

    cpu.step(&mut bus);
    assert_eq!(cpu.pc, 0x0C00);
    assert_eq!(cpu.spr[spr::SRR0], 0x1004);
    assert_eq!(cpu.msr & msr_bits::EE, 0);

    cpu.step(&mut bus);
    cpu.step(&mut bus);
    assert_eq!(cpu.pc, 0x1004);
    assert_eq!(cpu.gpr[20], 1);
    assert_eq!(cpu.msr & msr_bits::EE, msr_bits::EE);

    cpu.run_slice(&mut bus, 45);
    assert_eq!(cpu.gpr[21], 1);
    assert_eq!(cpu.timebase(), cpu.cycles / TIMER_RATIO);
    assert_eq!(cpu.next_event(), u64::MAX);

    bus.ext_irq = true;
    cpu.step(&mut bus);
    assert_eq!(cpu.pc, 0x0500);
    bus.ext_irq = false;
    cpu.step(&mut bus);
    cpu.step(&mut bus);
    assert_eq!(cpu.gpr[22], 1);

    // User-mode privilege trap on mfmsr (MSR.PR = 1).
    cpu.msr = msr_bits::PR;
    bus.write_code(cpu.pc, &[x_form(31, 3, 0, 0, 83, false)]); // mfmsr r3
    cpu.step(&mut bus);
    assert_eq!(cpu.pc, 0x0700);
    assert_ne!(cpu.spr[spr::SRR1] & prog_cause::PRIVILEGED, 0);
}

#[test]
fn decrementer_negative_disables_event_and_non_negative_schedules_exact_ticks() {
    let mut bus = TestBus::new(0x10000);
    let mut cpu = cpu_at(0x1000);
    cpu.msr = msr_bits::EE;

    // Power-on default DEC = 0xFFFF_FFFF must not schedule a spurious 106 s event.
    assert_eq!(cpu.next_event(), u64::MAX);

    // Non-negative value schedules at exact `cycles + value * TIMER_RATIO`.
    cpu.set_decrementer(10);
    assert_eq!(cpu.next_event(), 10 * TIMER_RATIO);

    // Negative value (bit 31 == 1) clears/disables pending DEC event instead of wrapping.
    cpu.set_decrementer(0xFFFF_FFFF);
    assert_eq!(cpu.next_event(), u64::MAX);
    cpu.set_decrementer(0x8000_0000);
    assert_eq!(cpu.next_event(), u64::MAX);

    // Advancing past a full 2^32-tick period with negative DEC must never fire a spurious 0x0900.
    cpu.cycles = (1u64 << 32) * TIMER_RATIO + 1000;
    bus.write_code(0x1000, &[d_form(24, 0, 0, 0)]); // nop
    cpu.step(&mut bus);
    assert_eq!(cpu.pc, 0x1004);
    assert_eq!(cpu.exceptions & crate::exc_bits::DECREMENTER, 0);

    // Exact timing check: DEC = 5 fires after exactly 5 * 12 = 60 cycles, and disables afterward.
    let mut cpu2 = cpu_at(0x1000);
    cpu2.msr = msr_bits::EE;
    let mut nops = vec![d_form(24, 0, 0, 0); 80];
    nops[0] = d_form(24, 0, 0, 0);
    bus.write_code(0x1000, &nops);
    // DEC handler at 0x0900: addi r21, r21, 1; rfi
    bus.write_code(0x0900, &[d_form(14, 21, 21, 1), x_form(19, 0, 0, 0, 50, false)]);
    cpu2.set_decrementer(5);
    assert_eq!(cpu2.next_event(), 60);
    cpu2.run_slice(&mut bus, 59);
    assert_eq!(cpu2.gpr[21], 0);
    cpu2.run_slice(&mut bus, 65);
    assert_eq!(cpu2.gpr[21], 1);
    assert_eq!(cpu2.next_event(), u64::MAX);
}

#[test]
fn wait_loop_fast_forward_matches_exact_stepping() {
    let mut bus_fast = TestBus::new(0x10000);
    let mut bus_slow = TestBus::new(0x10000);

    // Standard GameCube mftb delay loop: wait 500 TB ticks (6,000 Gekko cycles), then r9 = 1, then b .
    let code = [
        mftb(3, spr::TL),                 // 0x1000: mftb r3 (start)
        d_form(14, 4, 0, 500),            // 0x1004: addi r4, 0, 500
        mftb(5, spr::TL),                 // 0x1008: loop: mftb r5
        x_form(31, 6, 3, 5, 40, false),   // 0x100C: subf r6, r3, r5 (r5 - r3)
        x_form(31, 0, 6, 4, 32, false),   // 0x1010: cmplw cr0, r6, r4
        b_form(12, 0, -12, false, false), // 0x1014: blt loop
        d_form(14, 9, 0, 1),              // 0x1018: addi r9, 0, 1
        i_form(0, false, false),          // 0x101C: b .
    ];
    bus_fast.write_code(0x1000, &code);
    bus_slow.write_code(0x1000, &code);

    let mut fast = cpu_at(0x1000);
    let mut slow = cpu_at(0x1000);
    slow.set_wait_loop_fast_forward(false);

    let deadline = 10_000;
    fast.run_slice(&mut bus_fast, deadline);
    slow.run_slice(&mut bus_slow, deadline);

    assert_eq!(fast.gpr[9], 1);
    assert_eq!(fast.gpr, slow.gpr);
    assert_eq!(fast.cr, slow.cr);
    assert_eq!(fast.pc, slow.pc);
    assert_eq!(fast.cycles, slow.cycles);
    assert!(fast.wait_stats().skips >= 2);
    assert!(fast.wait_stats().cycles_skipped > 5_000);
}

#[test]
fn ram_poll_loop_fast_forward_matches_exact_stepping() {
    let mut bus_fast = TestBus::new(0x10000);
    let mut bus_slow = TestBus::new(0x10000);

    // Poll MEM1 address 0x4000 until bit 0 is set (remains 0 until DEC fires).
    let code = [
        d_form(32, 3, 1, 0),             // 0x1000: lwz r3, 0(r1)
        d_form(28, 3, 0, 1),             // 0x1004: andi. r0, r3, 1
        b_form(12, 2, -8, false, false), // 0x1008: beq 0x1000
    ];
    bus_fast.write_code(0x1000, &code);
    bus_slow.write_code(0x1000, &code);

    let mut fast = cpu_at(0x1000);
    let mut slow = cpu_at(0x1000);
    fast.gpr[1] = 0x4000;
    slow.gpr[1] = 0x4000;
    slow.set_wait_loop_fast_forward(false);

    fast.run_slice(&mut bus_fast, 5_000);
    slow.run_slice(&mut bus_slow, 5_000);

    assert_eq!(fast.gpr, slow.gpr);
    assert_eq!(fast.cr, slow.cr);
    assert_eq!(fast.pc, slow.pc);
    assert_eq!(fast.cycles, slow.cycles);
    assert!(fast.wait_stats().skips >= 1);
    assert!(fast.wait_stats().cycles_skipped > 4_000);
}

#[test]
fn forge_state_round_trip_and_pinned_shape_hash() {
    let mut orig = Gekko::new();
    orig.pc = 0x8000_3100;
    orig.npc = 0x8000_3104;
    orig.gpr[3] = 0xDEAD_BEEF;
    orig.fpr[5].set_both_f64(1.5, -2.25);
    orig.cr = 0x8421_8421;
    orig.xer = xer_bits::SO | xer_bits::CA | 12;
    orig.msr = msr_bits::EE | msr_bits::FP | msr_bits::IR | msr_bits::DR;
    orig.fpscr = fpscr_bits::NI | 2;
    orig.sr[7] = 0x0000_0777;
    orig.spr[spr::DBAT0U] = 0x8000_1FFE;
    orig.spr[spr::DBAT0L] = 0x0000_0002;
    orig.spr[spr::GQR0 + 3] = 0x0407_0407;
    orig.cycles = 123_456;
    orig.set_timebase(9_876_543);
    orig.set_decrementer(4_096);
    orig.locked_l1[42] = 0x7E;
    orig.wgp_buf[0] = 0x99;
    orig.wgp_len = 1;
    orig.rebuild_bats();

    let mut save_io = StateIo::save();
    orig.state(&mut save_io);
    let bytes = save_io.into_bytes();

    let mut loaded = Gekko::new();
    let mut load_io = StateIo::load(bytes);
    loaded.state(&mut load_io);
    assert_eq!(load_io.failed(), None);

    assert_eq!(loaded.pc, orig.pc);
    assert_eq!(loaded.npc, orig.npc);
    assert_eq!(loaded.gpr, orig.gpr);
    assert_eq!(loaded.fpr, orig.fpr);
    assert_eq!(loaded.cr, orig.cr);
    assert_eq!(loaded.xer, orig.xer);
    assert_eq!(loaded.msr, orig.msr);
    assert_eq!(loaded.fpscr, orig.fpscr);
    assert_eq!(loaded.sr, orig.sr);
    assert_eq!(loaded.spr, orig.spr);
    assert_eq!(loaded.cycles, orig.cycles);
    assert_eq!(loaded.timebase(), orig.timebase());
    assert_eq!(loaded.decrementer(), orig.decrementer());
    assert_eq!(loaded.locked_l1[42], 0x7E);
    assert_eq!(loaded.wgp_buffered_bytes(), 1);
    assert_eq!(loaded.dbat_table, orig.dbat_table);

    let mut probe = StateIo::probe();
    Gekko::new().state(&mut probe);
    assert_eq!(probe.shape_hash(), 0xF8B5_FF24_23E3_1DFB);
}

#[test]
fn fp_compares_preserve_fpscr_c_bit() {
    let mut bus = TestBus::new(0x10000);
    let mut cpu = cpu_at(0x1000);
    cpu.msr = msr_bits::FP;
    cpu.spr[spr::HID2] = hid2_bits::PSE;

    // Pairs covering FL (<), FG (>), FE (=), and FU (unordered NaN).
    let pairs: [(u64, u64, u32); 4] = [
        ((-1.5f64).to_bits(), 0.0f64.to_bits(), 0x8),   // FL
        (2.0f64.to_bits(), 0.0f64.to_bits(), 0x4),      // FG
        ((-0.0f64).to_bits(), 0.0f64.to_bits(), 0x2),   // FE
        (0x7FF8_0000_0000_0000, 0.0f64.to_bits(), 0x1), // FU
    ];
    let ops = [
        x_form(63, 0, 1, 2, 32, false), // fcmpo cr0, f1, f2
        x_form(63, 0, 1, 2, 0, false),  // fcmpu cr0, f1, f2
        x_form(4, 0, 1, 2, 32, false),  // ps_cmpo0 cr0, f1, f2
        x_form(4, 0, 1, 2, 0, false),   // ps_cmpu0 cr0, f1, f2
    ];

    for c_bit in [0u32, 0x10u32] {
        for &(a_bits, b_bits, exp_fpcc) in &pairs {
            for &op in &ops {
                cpu.pc = 0x1000;
                cpu.npc = 0x1000;
                cpu.fpscr = c_bit << fpscr_bits::FPRF_SHIFT;
                cpu.fpr[1].ps0 = a_bits;
                cpu.fpr[2].ps0 = b_bits;
                bus.write_code(0x1000, &[op]);
                cpu.step(&mut bus);

                assert_eq!(cpu.cr_field(0), exp_fpcc);
                let got_fprf = (cpu.fpscr & fpscr_bits::FPRF_MASK) >> fpscr_bits::FPRF_SHIFT;
                assert_eq!(got_fprf, c_bit | exp_fpcc);
            }
        }
    }
}
