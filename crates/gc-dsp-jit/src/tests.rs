//! Bit-exact differential tests comparing [`DspJit`] against `DspLle::step`
//! across Macronix DSP ALU, multiplier, extended parallel ops, circular wrap,
//! hardware loops, branches, IFX accelerator bailout, IRAM invalidation, and
//! embedded `free_dsp_rom` v0.4 boot.

use gc_dsp::lle::{
    CR_EXTERNAL_INT, CR_INIT, DspLle, Mailbox, SR_40_MODE_BIT, SR_EXT_INT_ENABLE, SR_INT_ENABLE,
};
use gc_types::DmaMemory;

use crate::DspJit;

struct TestMem {
    mem1: Vec<u8>,
    aram: Vec<u8>,
}

impl TestMem {
    fn new() -> Self {
        let mut aram = vec![0u8; 64 * 1024];
        for (i, b) in aram.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(37).wrapping_add(11);
        }
        Self { mem1: vec![0u8; 64 * 1024], aram }
    }
}

impl DmaMemory for TestMem {
    fn read_mem1(&self, addr: u32, dst: &mut [u8]) {
        let off = (addr as usize) % self.mem1.len();
        for (i, b) in dst.iter_mut().enumerate() {
            *b = self.mem1[(off + i) % self.mem1.len()];
        }
    }

    fn write_mem1(&mut self, addr: u32, src: &[u8]) {
        let off = (addr as usize) % self.mem1.len();
        let len = self.mem1.len();
        for (i, &b) in src.iter().enumerate() {
            self.mem1[(off + i) % len] = b;
        }
    }

    fn read_aram(&self, addr: u32, dst: &mut [u8]) {
        let off = (addr as usize) % self.aram.len();
        for (i, b) in dst.iter_mut().enumerate() {
            *b = self.aram[(off + i) % self.aram.len()];
        }
    }

    fn write_aram(&mut self, addr: u32, src: &[u8]) {
        let off = (addr as usize) % self.aram.len();
        let len = self.aram.len();
        for (i, &b) in src.iter().enumerate() {
            self.aram[(off + i) % len] = b;
        }
    }
}

fn run_lockstep(lle: &mut DspLle, slices: &[u64], mem: &mut TestMem) -> DspJit {
    let mut ref_lle = lle.clone();
    let mut ref_mem = TestMem { mem1: mem.mem1.clone(), aram: mem.aram.clone() };
    let mut jit = DspJit::new();
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    assert!(jit.is_native(), "x86_64/aarch64 host should activate native DspJit");

    for &slice in slices {
        for _ in 0..slice {
            if ref_lle.is_halted() {
                break;
            }
            ref_lle.step(&mut ref_mem);
        }
        jit.run_cycles(lle, slice, mem);
        assert_eq!(*lle, ref_lle, "DspJit != DspLle after slice={slice} (pc=0x{:04x})", lle.pc);
        assert_eq!(mem.mem1, ref_mem.mem1, "MEM1 mismatch after slice={slice}");
        assert_eq!(mem.aram, ref_mem.aram, "ARAM mismatch after slice={slice}");
    }
    jit
}

fn setup_base_lle() -> DspLle {
    let mut lle = DspLle::new();
    lle.control_reg = CR_INIT; // unhalted
    lle.pc = 0x0100;
    lle.sr = SR_40_MODE_BIT | SR_INT_ENABLE | SR_EXT_INT_ENABLE;
    lle.ar = [0x0010, 0x0040, 0x0080, 0x1000];
    lle.ix = [1, 2, 0xffff, 3];
    lle.wr = [0xffff, 0x000f, 0x001f, 0xffff];
    lle.ax_l = [0x1234, 0x8765];
    lle.ax_h = [0x0105, 0xfed3];
    lle.ac = [0x0000_7fff_8001, -0x0000_0045_6789];
    for i in 0..0x400usize {
        lle.dram[i] = ((i as u16).wrapping_mul(0x1357)).wrapping_add(0x0246);
    }
    lle
}

#[test]
fn alu_40bit_saturation_flags_and_shifts_match_interpreter() {
    let mut mem = TestMem::new();
    for mode_sr in [
        SR_40_MODE_BIT | SR_INT_ENABLE,
        SR_INT_ENABLE,                                    // 16-bit mode
        SR_40_MODE_BIT | 0x2000 | 0x8000 | SR_INT_ENABLE, // M0 + SET15
    ] {
        let mut lle = setup_base_lle();
        lle.sr = mode_sr;
        let prog: &[u16] = &[
            0x4000, // ADD $AC0, $AC1
            0x4200, // ADDR $AC0, $AX0.L
            0x4a00, // ADDAX $AC0, $AX0
            0x7000, // ADDAXL $AC0, $AX0.L
            0x0200, 0x1234, // ADDI $AC0, #0x1234
            0x0480, // ADDIS $AC0, #-128
            0x4c00, // ADDP $AC0
            0x5000, // SUB $AC0, $AC1
            0x5200, // SUBR $AC0, $AX0.L
            0x5a00, // SUBAX $AC0, $AX0
            0x5c00, // SUBP $AC0
            0x7400, // INCM $AC0
            0x7600, // INC $AC0
            0x7800, // DECM $AC0
            0x7a00, // DEC $AC0
            0x7c00, // NEG $AC0
            0xa100, // ABS $AC0
            0x3400, // ANDR $AC0.M, $AX0.H
            0x3800, // ORR $AC0.M, $AX0.H
            0x3000, // XORR $AC0.M, $AX0.H
            0x3c00, // ANDC $AC0.M, $AC1.M
            0x3e00, // ORC $AC0.M, $AC1.M
            0x3d00, // XORC $AC0.M, $AC1.M
            0x3f00, // NOTC $AC0.M
            0x0240, 0x0ff0, // ANDI $AC0.M, #0x0ff0
            0x0260, 0x00a5, // ORI $AC0.M, #0x00a5
            0x0220, 0xf00f, // XORI $AC0.M, #0xf00f
            0x02a0, 0x00a5, // ANDF $AC0.M, #0x00a5
            0x02c0, 0x00a5, // ANDCF $AC0.M, #0x00a5
            0x1403, // LSL $AC0, #3
            0x1445, // LSR $AC0, #-5 (shift 59)
            0x1482, // ASL $AC0, #2
            0x14fd, // ASR $AC0, #-3
            0xf000, // LSL16 $AC0
            0xf400, // LSR16 $AC0
            0x9100, // ASR16 $AC0
            0x02ca, // LSRN
            0x02cb, // ASRN
            0x3480, // LSRNRX $AC0, $AX0.H
            0x3880, // ASRNRX $AC0, $AX0.H
            0x3c80, // LSRNR $AC0
            0x3e80, // ASRNR $AC0
            0x8200, // CMP
            0x0280, 0x1000, // CMPI $AC0, #0x1000
            0x067f, // CMPIS $AC0, #127
            0xd100, // CMPAXH $AC0, $AX0.H
            0xb100, // TST $AC0
            0x8500, // TSTPROD
            0x8600, // TSTAXH $AX0.H
            0xfc00, // CLRL $AC0
            0xfe00, // MOVPZ $AC0
            0xee00, // ADDPAXZ $AC0, $AX0
            0x8100, // CLR $AC0
            0x6c00, // MOV $AC0, $AC1
            0x6000, // MOVR $AC0, $AX0.L
            0x6800, // MOVAX $AC0, $AX0
            0x6e00, // MOVP $AC0
            0x7e00, // MOVNP $AC0
            0x0021, // HALT
        ];
        for (i, &w) in prog.iter().enumerate() {
            lle.iram[0x0100 + i] = w;
        }
        lle.invalidate_iram_cache();

        run_lockstep(&mut lle, &[1, 2, 5, 11, 200], &mut mem);
        assert!(lle.is_halted());
    }
}

#[test]
fn multiplier_mac_circular_wrap_and_ext_ops_match_interpreter() {
    let mut mem = TestMem::new();
    for mode_sr in [SR_40_MODE_BIT | SR_INT_ENABLE, SR_40_MODE_BIT | 0x8000 | 0x2000] {
        let mut lle = setup_base_lle();
        lle.sr = mode_sr;
        // Exercise MUL*, MADD*, MSUB*, CLRP, and parallel ExtOps (LDAX, LD, L, LN, S, SN, SL, LS, MV, DR, IR, NR)
        // including circular wrap on AR1 (`wr=0x000f`) and AR2 (`wr=0x001f`) and same-mem-area LDAX.
        let prog: &[u16] = &[
            0x84c3, // CLRP'LDAX $AX0, $AR1 (DRAM + COEF)
            0xf2c3, // MADD'LDAX $AX0, $AR1
            0xf2c3, // MADD'LDAX $AX0, $AR1
            0xf231, // MADD'S $AR1, $ACM0
            0xf629, // MSUB'S $AR1, $ACL1
            0xe232, // MADDC'S $AR2, $ACM0
            0xe636, // MSUBC'SN $AR2, $ACM0
            0xea41, // MADDX'L $AX0.L, $AR1
            0xee45, // MSUBX'LN $AX0.L, $AR1
            0x9000, // MUL $AX0
            0xa000, // MULX $AX0.L, $AX1.L
            0xa800, // MULX $AX0.L, $AX1.H
            0xb000, // MULX $AX0.H, $AX1.L
            0xb800, // MULX $AX0.H, $AX1.H
            0x8300, // MULAXH
            0xc000, // MULC $ACM0, $AX0.H
            0x92c3, // MULMVZ'LDAX
            0x9480, // MULAC'SL
            0x9684, // MULMV'LS
            0xa242, // MULXMVZ'L
            0xa410, // MULXAC'MV
            0xa605, // MULXMV'IR
            0xc2c3, // MULCMVZ'LDAX
            0xc409, // MULCAC'NR
            0xc601, // MULCMV'DR
            0x4bc3, // ADDAX'LDAX
            0x6232, // MOVR'S
            0x0083, 0x0050, // LRI $AR3, #0x0050 (same mem area as AR1=0x004x!)
            0xf2c3, // MADD'LDAX (same-memory-area quirk!)
            0x92e3, // MULMVZ'LD
            0x0021, // HALT
        ];
        for (i, &w) in prog.iter().enumerate() {
            lle.iram[0x0100 + i] = w;
        }
        lle.invalidate_iram_cache();

        let jit = run_lockstep(&mut lle, &[1, 3, 7, 100], &mut mem);
        assert!(lle.is_halted());
        assert!(jit.stats().compiled_blocks > 0);
    }
}

#[test]
fn zelda_fir_loops_branches_calls_ifcc_and_srbith_match_interpreter() {
    let mut mem = TestMem::new();
    let mut lle = setup_base_lle();
    lle.wr = [0xffff; 4];
    for i in 0..16usize {
        lle.dram[0x0080 + i] = 0x1000 + (i as u16) * 4;
    }

    // Combined Zelda-style inner FIR + outer branchy voice loop (IFcc, Jcc, CALL, RET,
    // SBCLR, SBSET, SRBITH, BLOOPI, LOOPI, MRR, LRRI, SRRI, LRS, SRS).
    let prog: &[u16] = &[
        0x1105, 0x010d, // 0x0100: BLOOPI #5, 0x010d
        0x1c61, // 0x0102: MRR $AR3, $AR1
        0x84c3, // 0x0103: CLRP'LDAX
        0xf2c3, // 0x0104: MADD'LDAX x7
        0xf2c3, // 0x0105
        0xf2c3, // 0x0106
        0xf2c3, // 0x0107
        0xf2c3, // 0x0108
        0xf2c3, // 0x0109
        0xf2c3, // 0x010a
        0xf200, // 0x010b: MADD
        0xfe00, // 0x010c: MOVPZ $AC0
        0x1b3e, // 0x010d: SRRI @$AR1, $ACM0
        // Outer loop with IFcc, SBCLR/SBSET, Jcc, CALL, RET, LOOPI:
        0x1104, 0x011d, // 0x010e: BLOOPI #4, 0x011d
        0x1200, // 0x0110: SBCLR #6
        0xb100, // 0x0111: TST $AC0
        0x0275, // 0x0112: IFZ
        0x1300, // 0x0113: SBSET #6
        0x0274, // 0x0114: IFNZ
        0x7400, // 0x0115: INCM $AC0
        0x1943, // 0x0116: LRRI $AR3, @$AR2
        0x02bf, 0x0130, // 0x0117: CALL 0x0130
        0x1003, // 0x0119: LOOPI #3
        0x4b2a, // 0x011a: ADDAX'S (looped 3x)
        0x0294, 0x011d, // 0x011b: JNZ 0x011d
        0x0008, // 0x011d: IAR $AR0
        // Zero-count BLOOPI must skip the loop body cleanly!
        0x1100, 0x0121, // 0x011e: BLOOPI #0, 0x0121
        0x0080, 0xdead, // 0x0120: LRI $AR0, #0xdead (MUST BE SKIPPED!)
        0x0021, // 0x0122: HALT
    ];
    for (i, &w) in prog.iter().enumerate() {
        lle.iram[0x0100 + i] = w;
    }
    // Subroutine at 0x0130:
    let sub: &[u16] = &[
        0x0080, 0x0020, // 0x0130: LRI $AR0, #0x0020
        0x8b00, // 0x0132: SRBITH (M0)
        0xf200, // 0x0133: MADD
        0x8a00, // 0x0134: SRBITH (M2)
        0x02df, // 0x0135: RET
    ];
    for (i, &w) in sub.iter().enumerate() {
        lle.iram[0x0130 + i] = w;
    }
    lle.invalidate_iram_cache();

    let jit = run_lockstep(&mut lle, &[1, 2, 3, 7, 13, 29, 500], &mut mem);
    assert!(lle.is_halted());
    assert_ne!(lle.ar[0], 0xdead, "zero-count BLOOPI must skip body");
    assert!(jit.stats().compiled_blocks >= 4);
}

#[test]
fn ifx_accelerator_overflow_bailout_and_iram_invalidation_match_interpreter() {
    let mut mem = TestMem::new();
    let mut lle = setup_base_lle();
    lle.pc = 0x0200;
    lle.sr = SR_40_MODE_BIT | SR_INT_ENABLE;
    lle.ar = [0x0010, 0x0020, 0x0030, 0xffdb];
    lle.wr = [0xffff; 4];
    lle.accelerator.sample_format = 0x000a; // PCM16
    lle.accelerator.start_address = 0x0000_0000;
    lle.accelerator.end_address = 0x0000_0002;
    lle.accelerator.current_address = 0x0000_0002;
    // Exception vector 0x000a (`AccelSampleReadOverflow`): LRI $AR2, #0x4242; HALT
    lle.iram[0x000a] = 0x0082;
    lle.iram[0x000b] = 0x4242;
    lle.iram[0x000c] = 0x0021;
    let bail_prog: &[u16] = &[
        0x1104, 0x0206, // BLOOPI #4, 0x0206
        0x84c3, // 0x0202: CLRP'LDAX (ar3=0xffdb -> bail!)
        0xf2c3, // 0x0203: MADD'LDAX (ar3=0xffdc)
        0xf2c3, // 0x0204: MADD'LDAX (ar3=0xffdd -> ACCOV!)
        0xf2c3, // 0x0205: MADD'LDAX
        0xfe00, // 0x0206: MOVPZ $AC0
        0x0021, // 0x0207: HALT
    ];
    for (i, &w) in bail_prog.iter().enumerate() {
        lle.iram[0x0200 + i] = w;
    }
    lle.invalidate_iram_cache();

    let mut jit = run_lockstep(&mut lle, &[40], &mut mem);
    assert!(lle.is_halted());
    assert_eq!(lle.ar[2], 0x4242);

    // Now overwrite IRAM at 0x0200 and invalidate cache: DspJit must recompile automatically!
    lle.control_reg = CR_INIT;
    lle.pc = 0x0200;
    lle.exceptions = 0;
    lle.iram[0x0200] = 0x0082; // LRI $AR2, #0x9876
    lle.iram[0x0201] = 0x9876;
    lle.iram[0x0202] = 0x0021; // HALT
    lle.invalidate_iram_cache();

    let mut ref_lle = lle.clone();
    for _ in 0..10 {
        if ref_lle.is_halted() {
            break;
        }
        ref_lle.step(&mut mem);
    }
    jit.run_cycles(&mut lle, 10, &mut mem);
    assert_eq!(lle, ref_lle);
    assert_eq!(lle.ar[2], 0x9876);
}

#[test]
fn free_dsp_rom_boot_and_idle_fast_forward_match_interpreter() {
    let mut mem = TestMem::new();
    let mut lle = DspLle::new();
    lle.control_reg = CR_INIT; // unhalted at PC = 0x8000 (free_dsp_rom v0.4)

    // Boot IROM through mailbox 0x8071_FEED handshake into idle wait loop.
    let mut ref_lle = lle.clone();
    let mut jit = DspJit::new();
    for slice in [10u64, 50, 200, 1000, 5000] {
        for _ in 0..slice {
            if ref_lle.is_halted() {
                break;
            }
            ref_lle.step(&mut mem);
        }
        jit.run_cycles(&mut lle, slice, &mut mem);
        assert_eq!(lle, ref_lle, "free_dsp_rom boot mismatch after slice={slice}");
    }

    // Verify idle wait-loop detection BEFORE reading the mailbox (reading the mailbox clears `verified_idle`).
    assert!(lle.is_in_verified_idle_loop());
    // Verify 0x8071_FEED boot signature appeared in DSP -> CPU mailbox!
    let hi = lle.read_mailbox_high(Mailbox::Dsp);
    let lo = lle.read_mailbox_low(Mailbox::Dsp);
    assert_eq!((u32::from(hi) << 16) | u32::from(lo), 0x8071_feed);

    // Wake via external interrupt and verify bit-exact parity.
    lle.write_control_register(CR_INIT | CR_EXTERNAL_INT, &mut mem);
    let _ = ref_lle.read_mailbox_high(Mailbox::Dsp);
    let _ = ref_lle.read_mailbox_low(Mailbox::Dsp);
    ref_lle.write_control_register(CR_INIT | CR_EXTERNAL_INT, &mut mem);
    for _ in 0..64 {
        ref_lle.step(&mut mem);
    }
    jit.run_cycles(&mut lle, 64, &mut mem);
    assert_eq!(lle, ref_lle);
}

#[test]
fn zelda_fir_workload_bit_exact_and_bench() {
    let mut mem = TestMem::new();
    let mut lle_jit = setup_base_lle();
    lle_jit.wr = [0xffff; 4];
    for i in 0..0x800usize {
        lle_jit.dram[i] = ((i as u16).wrapping_mul(0x1357)).wrapping_add(0x0246);
    }
    // Realistic Zelda-style inner FIR + mixing loop resetting AR0..3 every 255 iterations.
    let prog: &[u16] = &[
        0x0080, 0x0010, // LRI $AR0, #0x0010
        0x0081, 0x0200, // LRI $AR1, #0x0200
        0x0082, 0x0400, // LRI $AR2, #0x0400
        0x0083, 0x1000, // LRI $AR3, #0x1000 (COEF)
        0x11ff, 0x0111, // BLOOPI #255, 0x0111
        0xf2c3, // MADD'LDAX
        0xf2c3, // MADD'LDAX
        0xf231, // MADD'S
        0x4bc3, // ADDAX'LDAX
        0x92c3, // MULMVZ'LDAX
        0xdcd3, // MULCAC'LDAX
        0x6232, // MOVR'S
        0x4b00, // ADDAX
        0x029f, 0x0100, // JMP 0x0100
    ];
    for (i, &w) in prog.iter().enumerate() {
        lle_jit.iram[0x0100 + i] = w;
    }
    lle_jit.invalidate_iram_cache();

    let mut lle_int = lle_jit.clone();
    let mut jit = DspJit::new();

    // First verify 100% bit-exact parity over 50,000 cycles!
    lle_int.run_cycles(50_000, &mut mem);
    jit.run_cycles(&mut lle_jit, 50_000, &mut mem);
    assert_eq!(lle_jit, lle_int, "DspJit != DspLle on 50k Zelda FIR loop");

    if std::env::var_os("GC_DSP_JIT_BENCH").is_some() {
        let mut bench_int = lle_int.clone();
        let mut bench_jit = lle_jit.clone();
        let t_int = std::time::Instant::now();
        for _ in 0..120 {
            bench_int.run_cycles(500_000, &mut mem);
        }
        let int_ms = t_int.elapsed().as_secs_f64() * 1000.0 / 120.0;

        let t_jit = std::time::Instant::now();
        for _ in 0..120 {
            jit.run_cycles(&mut bench_jit, 500_000, &mut mem);
        }
        let jit_ms = t_jit.elapsed().as_secs_f64() * 1000.0 / 120.0;

        assert_eq!(bench_jit, bench_int, "120f benchmark state must stay 100% bit-exact");
        eprintln!(
            "[dsp-jit-bench-fir 120f x 500k insts] DspLle={int_ms:.3} ms/f ({:.1} MOPS) vs DspJit={jit_ms:.3} ms/f ({:.1} MOPS) -> {:.2}x speedup! compiled={} fallbacks={}",
            0.5 / (int_ms / 1000.0),
            0.5 / (jit_ms / 1000.0),
            int_ms / jit_ms,
            jit.stats().compiled_blocks,
            jit.stats().fallback_steps,
        );
    }
}

#[test]
fn dynamic_st2_guard_non_core_regs_and_cache_clear_match_interpreter() {
    let mut mem = TestMem::new();
    let mut lle = setup_base_lle();
    // Write ST0/ST2/ST3 dynamically (so no static BLOOP marks `0x0109` as a loop end!),
    // plus access PROD* and SR via MRR/LRI, plus SI and ILRRI (all clean fallbacks).
    let prog: &[u16] = &[
        0x008c, 0x0107, // 0100..0101: LRI $ST0, #0x0107 (loop start)
        0x008e, 0x0109, // 0102..0103: LRI $ST2, #0x0109 (dynamic mid-block loop end!)
        0x008f, 0x0004, // 0104..0105: LRI $ST3, #4 (4 iterations)
        0x4000, // 0106: ADD $AC0, $AC1
        0x7600, // 0107: INC $AC0 (loop start!)
        0x4000, // 0108: ADD $AC0, $AC1
        0x7500, // 0109: INCM $AC1 (dynamic mid-block loop end!)
        0x5000, // 010a: SUB $AC0, $AC1 (runs once ST3 hits 0)
        0x1620, 0xabcd, // SI @0x0020, #0xabcd
        0x0080, 0x8000, // LRI $AR0, #0x8000 (IROM)
        0x0218, // ILRRI $AC0.M, @$AR0
        0x1c14, // MRR $AR0, $PRODL
        0x1c15, // MRR $AR0, $PRODM
        0x1c13, // MRR $AR0, $SR
        0x0021, // HALT
    ];
    for (i, &w) in prog.iter().enumerate() {
        lle.iram[0x0100 + i] = w;
    }
    lle.invalidate_iram_cache();

    let mut ref_lle = lle.clone();
    let mut jit = DspJit::new();
    for (idx, &slice) in [3u64, 5, 7, 13, 64].iter().enumerate() {
        for _ in 0..slice {
            if ref_lle.is_halted() {
                break;
            }
            ref_lle.step(&mut mem);
        }
        jit.run_cycles(&mut lle, slice, &mut mem);
        assert_eq!(lle, ref_lle, "dynamic ST2 / fallback mismatch at slice #{idx}");
        if idx == 1 {
            jit.clear();
        } else if idx == 2 {
            jit.invalidate_iram();
        }
    }
    assert!(lle.is_halted());
}

#[test]
fn fast_loop_boundary_crossings_and_mode_transitions_match_interpreter() {
    let mut mem = TestMem::new();
    // Test 4 edge cases inside the exact same BLOOPI kernel:
    // (a) AR1 starts near 0x0FF8 and crosses into 0x1000 (COEF) mid-loop!
    // (b) AR3 starts near 0x17F8 and crosses into 0x1800 (mirrored COEF) mid-loop!
    // (c) WR1 = 0x0007 (circular wrap, must bypass fast loop into general loop!)
    // (d) M0 + 16-bit mode (non-default SR mode bits, must bypass fast loop!)
    let cases: [(u16, u16, u16, u16); 4] = [
        (0x0ff4, 0x1000, 0xffff, SR_40_MODE_BIT | SR_INT_ENABLE),
        (0x0100, 0x17f4, 0xffff, SR_40_MODE_BIT | SR_INT_ENABLE),
        (0x0100, 0x1000, 0x0007, SR_40_MODE_BIT | SR_INT_ENABLE),
        (0x0100, 0x1000, 0xffff, SR_INT_ENABLE | 0x2000),
    ];

    for (case_idx, (ar1_init, ar3_init, wr1_init, sr_init)) in cases.into_iter().enumerate() {
        let mut lle = setup_base_lle();
        lle.ar[1] = ar1_init;
        lle.ar[3] = ar3_init;
        lle.wr = [0xffff, wr1_init, 0xffff, 0xffff];
        lle.sr = sr_init;

        let prog: &[u16] = &[
            0x1110, 0x0109, // BLOOPI #16, 0x0109
            0xf2c3, // MADD'LDAX
            0xf2c3, // MADD'LDAX
            0xf231, // MADD'S
            0x4bc3, // ADDAX'LDAX
            0x92c3, // MULMVZ'LDAX
            0xdcd3, // MULCAC'LDAX
            0x6232, // MOVR'S
            0x4b00, // ADDAX
            0x0021, // HALT
        ];
        for (i, &w) in prog.iter().enumerate() {
            lle.iram[0x0100 + i] = w;
        }
        lle.invalidate_iram_cache();

        run_lockstep(&mut lle, &[1, 5, 11, 23, 300], &mut mem);
        assert!(lle.is_halted(), "case {case_idx} did not halt");
    }
}

#[test]
fn mixed_branchy_and_fir_workload_bit_exact_and_bench() {
    let mut mem = TestMem::new();
    let mut lle_jit = setup_base_lle();
    lle_jit.wr = [0xffff; 4];
    for i in 0..0x800usize {
        lle_jit.dram[i] = ((i as u16).wrapping_mul(0x1357)).wrapping_add(0x0246);
    }

    // Realistic GameCube audio frame mix (~65% inner FIR/mixing BLOOPI, ~35% branchy outer
    // voice setup with LRI/LRRI/SRRI/MRR/CMP/Jcc/CALL/RET/IFcc/ASR/ADDI/SUBR).
    let mut pc = 0x0100usize;
    let mut emit = |words: &[u16]| {
        for &w in words {
            lle_jit.iram[pc] = w;
            pc += 1;
        }
    };
    emit(&[
        0x0080, 0x0010, // 0100: LRI $AR0, #0x0010
        0x0081, 0x0200, // 0102: LRI $AR1, #0x0200
        0x0082, 0x0400, // 0104: LRI $AR2, #0x0400
        0x0083, 0x1000, // 0106: LRI $AR3, #0x1000
        0x1918, // 0108: LRRI $AX0.L, @$AR0
        0x191a, // 0109: LRRI $AX0.H, @$AR0
        0x1939, // 010a: LRRI $AX1.L, @$AR1
        0x193b, // 010b: LRRI $AX1.H, @$AR1
        0x6800, // 010c: MOVAX $AC0, $AX0
        0x6b00, // 010d: MOVAX $AC1, $AX1
        0x0200, 0x0123, // 010e: ADDI $AC0, #0x0123
        0x5200, // 0110: SUBR $AC0, $AX0.L
        0x14fd, // 0111: ASR $AC0, #-3
        0x8200, // 0112: CMP
        0x0270, // 0113: IFGE
        0x4000, // 0114: ADD $AC0, $AC1
        0x02bf, 0x0130, // 0115: CALL 0x0130
        0x1b5e, // 0117: SRRI @$AR2, $AC0.M
        0x1b5f, // 0118: SRRI @$AR2, $AC1.M
        0x1f19, // 0119: MRR $AX0.L, $AX1.L (dreg=0x18, sreg=0x19 -> 0x1c00 | (0x18<<5) | 0x19 = 0x1f19)
        0x0294, 0x011d, // 011a: JNZ 0x011d
        0x0000, // 011c: NOP
        0x1108, 0x0126, // 011d: BLOOPI #8, 0x0126 (8 x 8 = 64 insts)
        0xf2c3, // 011f: MADD'LDAX
        0xf2c3, // 0120: MADD'LDAX
        0xf231, // 0121: MADD'S
        0x4bc3, // 0122: ADDAX'LDAX
        0x92c3, // 0123: MULMVZ'LDAX
        0xdcd3, // 0124: MULCAC'LDAX
        0x6232, // 0125: MOVR'S
        0x4b00, // 0126: ADDAX
        0x029f, 0x0100, // 0127: JMP 0x0100
    ]);
    // Voice helper subroutine at 0x0130:
    pc = 0x0130;
    for &w in &[
        0x1918u16, // LRRI $AX0.L, @$AR0
        0x191a,    // LRRI $AX0.H, @$AR0
        0x4a00,    // ADDAX $AC0, $AX0
        0x7400,    // INCM $AC0
        0x9000,    // MUL $AX0
        0x4c00,    // ADDP $AC0
        0x02df,    // RET
    ] {
        lle_jit.iram[pc] = w;
        pc += 1;
    }
    lle_jit.invalidate_iram_cache();

    let mut lle_int = lle_jit.clone();
    let mut jit = DspJit::new();

    // Verify 100% bit-exact parity over 50,000 cycles!
    lle_int.run_cycles(50_000, &mut mem);
    jit.run_cycles(&mut lle_jit, 50_000, &mut mem);
    assert_eq!(lle_jit, lle_int, "DspJit != DspLle on mixed branchy+FIR workload");

    if std::env::var_os("GC_DSP_JIT_BENCH").is_some() {
        let mut bench_int = lle_int.clone();
        let mut bench_jit = lle_jit.clone();
        let t_int = std::time::Instant::now();
        for _ in 0..120 {
            bench_int.run_cycles(500_000, &mut mem);
        }
        let int_ms = t_int.elapsed().as_secs_f64() * 1000.0 / 120.0;

        let t_jit = std::time::Instant::now();
        for _ in 0..120 {
            jit.run_cycles(&mut bench_jit, 500_000, &mut mem);
        }
        let jit_ms = t_jit.elapsed().as_secs_f64() * 1000.0 / 120.0;

        assert_eq!(bench_jit, bench_int, "120f mixed benchmark state must stay 100% bit-exact");
        eprintln!(
            "[dsp-jit-bench-mixed 120f x 500k insts] DspLle={int_ms:.3} ms/f ({:.1} MOPS) vs DspJit={jit_ms:.3} ms/f ({:.1} MOPS) -> {:.2}x speedup! compiled={} fallbacks={}",
            0.5 / (int_ms / 1000.0),
            0.5 / (jit_ms / 1000.0),
            int_ms / jit_ms,
            jit.stats().compiled_blocks,
            jit.stats().fallback_steps,
        );
    }
}

#[test]
fn round3_inline_ifx_chaining_sr_st_si_and_dram_ar3_burst_match_interpreter() {
    let mut mem = TestMem::new();
    for (i, b) in mem.aram.iter_mut().enumerate().take(512) {
        *b = ((i.wrapping_mul(37)) ^ (i >> 2) ^ 0x5a) as u8;
    }

    // 1. Inline `SI` (DRAM + IFX), `$ST1` push/pop, `$SR` read/write (clearing `SR_100`),
    //    inline `IFX_ACDRAW` (fmt 0, 1, 2) + `IFX_ACDSAMP` ADPCM + direct `JMP`/`Jcc`/`CALL` chaining.
    let mut lle = setup_base_lle();
    lle.pc = 0x0100;
    lle.sr = SR_40_MODE_BIT | SR_INT_ENABLE;
    lle.wr = [0xffff; 4];
    lle.accelerator.start_address = 0x0000_0000;
    lle.accelerator.end_address = 0x0000_0040;
    lle.accelerator.current_address = 0x0000_0002;
    lle.accelerator.pred_scale = 0x13;
    lle.accelerator.yn1 = 0x0123;
    lle.accelerator.yn2 = -0x0045;
    for i in 0..16 {
        lle.ifx_regs[0xa0 + i] = ((i as u16).wrapping_mul(0x0111)) ^ 0x0240;
    }
    let prog: &[u16] = &[
        0x1620, 0x1357, // 0100: SI @0x0020, #0x1357 (DRAM)
        0x16d1, 0x0001, // 0102: SI @0xFFD1 (IFX_FORMAT), #0x0001 (8-bit raw)
        0x0080, 0xffd3, // 0104: LRI $AR0, #0xFFD3 (IFX_ACDRAW)
        0x0084, 0x0000, // 0106: LRI $IX0, #0x0000
        0x199e, // 0108: LRRN $ACM0, @$AR0 (8-bit IFX_ACDRAW inline)
        0x16d1, 0x0002, // 0109: SI @0xFFD1, #0x0002 (16-bit big-endian raw)
        0x199f, // 010b: LRRN $ACM1, @$AR0 (16-bit IFX_ACDRAW inline)
        0x16d1, 0x0000, // 010c: SI @0xFFD1, #0x0000 (4-bit ADPCM)
        0x0080, 0xffdd, // 010e: LRI $AR0, #0xFFDD (IFX_ACDSAMP)
        0x199e, // 0110: LRRN $ACM0, @$AR0 (inline ADPCM sample 1)
        0x199f, // 0111: LRRN $ACM1, @$AR0 (inline ADPCM sample 2)
        0x008d, 0xabcd, // 0112: LRI $ST1, #0xABCD (push data stack)
        0x008d, 0x4321, // 0114: LRI $ST1, #0x4321 (push data stack)
        0x1c2d, // 0116: MRR $AR1, $ST1 (pop 0x4321)
        0x1c4d, // 0117: MRR $AR2, $ST1 (pop 0xABCD)
        0x1c73, // 0118: MRR $AR3, $SR (read SR)
        0x0093, 0x5900, // 0119: LRI $SR, #0x5900 (SR_100 bit 8 must be masked out!)
        0x02bf, 0x0130, // 011b: CALL 0x0130 (direct-chained CALL)
        0x8200, // 011d: CMP
        0x0290, 0x0122, // 011e: JGE 0x0122 (direct-chained Jcc)
        0x0085, 0x1111, // 0120: LRI $IX1, #0x1111
        0x029f, 0x0126, // 0122: JMP 0x0126 (direct-chained JMP)
        0x0000, // 0124: NOP
        0x0000, // 0125: NOP
        0x0021, // 0126: HALT
    ];
    for (i, &w) in prog.iter().enumerate() {
        lle.iram[0x0100 + i] = w;
    }
    let sub: &[u16] = &[
        0x00c0, 0x0020, // 0130: LR $AR0, @0x0020 (reads 0x1357 written by SI)
        0x02df, // 0132: RET
    ];
    for (i, &w) in sub.iter().enumerate() {
        lle.iram[0x0130 + i] = w;
    }
    lle.invalidate_iram_cache();

    let jit = run_lockstep(&mut lle, &[1, 2, 3, 5, 17, 100], &mut mem);
    assert!(lle.is_halted());
    assert_eq!(lle.ar[0], 0x1357);
    assert_eq!(lle.ar[1], 0x4321);
    assert_eq!(lle.ar[2], 0xabcd);
    assert_eq!(lle.sr & 0x0100, 0, "SR_100 must remain cleared on native $SR write");
    assert!(jit.stats().compiled_blocks >= 4);

    // 2. DRAM AR3 burst loops across ALL 8 `(SR_40_MODE_BIT, SR_MUL_MODIFY, SR_MUL_UNSIGNED)` modes,
    //    both disjoint 1K DRAM banks (`AR0=0x0100, AR3=0x0500` -> burst!) and same 1K DRAM bank
    //    (`AR0=0x0100, AR3=0x0140` -> must preserve `is_same_mem_area` hardware quirk!).
    for mode_bits in 0u16..8 {
        let sr_mode = (mode_bits << 13) | 0x0800;
        for &(ar0_init, ar3_init) in &[(0x0100u16, 0x0500u16), (0x0100, 0x0140)] {
            let mut lle = setup_base_lle();
            lle.pc = 0x0200;
            lle.sr = sr_mode;
            lle.wr = [0xffff; 4];
            lle.ar = [ar0_init, 0x0900, 0x0200, ar3_init];
            lle.ax_l = [0x8001, 0xfffe];
            lle.ax_h = [0x0003, 0x7fff];
            lle.ac = [0x0001_2345_6789, -0x0000_7654_3210];
            for i in 0..0x1000usize {
                lle.dram[i] = ((i as u16).wrapping_mul(0x2713)).wrapping_add(0x0105);
            }
            let loop_prog: &[u16] = &[
                // Loop 1: Mulcac'Ldax + Movr'S + Addax (Zelda 0x0CB5 pattern with DRAM AR3)
                0x1108, 0x0206, // 0200: BLOOPI #8, 0x0206
                0xdcd3, // 0202: MULCAC'LDAX
                0x6231, // 0203: MOVR'S
                0xdcd3, // 0204: MULCAC'LDAX
                0x6231, // 0205: MOVR'S
                0x4900, // 0206: ADDAX
                // Loop 2: Asrnrx'L + Mulxmv'S writing DRAM AR3 (Zelda 0x0CCC pattern)
                0x0080, 0x0d00, // 0207: LRI $AR0, #0x0D00
                0x0083, 0x0d20, // 0209: LRI $AR3, #0x0D20
                0x1106, 0x020e, // 020b: BLOOPI #6, 0x020e
                0x3ad3, // 020d: ASRNRX'L
                0xb633, // 020e: MULXMV'S (writes AR3!)
                0x0021, // 020f: HALT
            ];
            for (i, &w) in loop_prog.iter().enumerate() {
                lle.iram[0x0200 + i] = w;
            }
            lle.invalidate_iram_cache();

            run_lockstep(&mut lle, &[1, 3, 7, 19, 400], &mut mem);
            assert!(
                lle.is_halted(),
                "DRAM AR3 burst test failed to halt for mode={mode_bits} ar0=0x{ar0_init:04X} ar3=0x{ar3_init:04X}"
            );
        }
    }
}

#[test]
fn variant_chain_overflow_to_generic_and_iram_invalidation_match_interpreter() {
    let mut mem = TestMem::new();
    let mut lle = setup_base_lle();
    lle.pc = 0x0180;
    let prog: &[u16] = &[
        0xf2c3, // 0180: MADD'LDAX (sensitive to M2/M0, WR, 40-bit mode)
        0xae00, // 0181: MULXMVZ $AC0, $AX0.L, $AX1.H (sensitive to MUL_UNSIGNED + M2 + 40-bit)
        0x1b3e, // 0182: SRRI @$AR1, $ACM0 (sensitive to 40-bit saturation + WR1)
        0x0021, // 0183: HALT
    ];
    for (i, &w) in prog.iter().enumerate() {
        lle.iram[0x0180 + i] = w;
    }
    lle.invalidate_iram_cache();

    let mut ref_lle = lle.clone();
    let mut jit = DspJit::new();
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    assert!(jit.is_native());

    // Execute the SAME block PC across 6 distinct `(SR & 0xE000, WR)` combinations to
    // overflow `MAX_VARIANTS = 4` into the generic tail variant, then re-execute earlier
    // modes and confirm every variant in the chain stays 100% bit-exact.
    let configs: [(u16, [u16; 4]); 8] = [
        (SR_40_MODE_BIT | SR_INT_ENABLE, [0xffff; 4]),
        (SR_INT_ENABLE, [0xffff; 4]),
        (SR_40_MODE_BIT | 0x2000 | SR_INT_ENABLE, [0xffff; 4]),
        (SR_40_MODE_BIT | 0x8000 | SR_INT_ENABLE, [0xffff; 4]),
        (SR_40_MODE_BIT | 0xa000 | SR_INT_ENABLE, [0x000f, 0x000f, 0xffff, 0xffff]),
        (0xa000 | SR_INT_ENABLE, [0x0007, 0x0007, 0xffff, 0xffff]),
        (SR_40_MODE_BIT | SR_INT_ENABLE, [0xffff; 4]),
        (SR_INT_ENABLE, [0x001f, 0x001f, 0xffff, 0xffff]),
    ];

    for (idx, &(sr, wr)) in configs.iter().enumerate() {
        for state in [&mut lle, &mut ref_lle] {
            state.control_reg = CR_INIT;
            state.pc = 0x0180;
            state.sr = sr;
            state.wr = wr;
            state.ar = [0x0010, 0x0020, 0x0030, 0x1004];
            state.ax_l = [0x8123, 0xfedc];
            state.ax_h = [0x7654, 0x0123];
            state.ac = [0x0001_8000_1234, -0x0001_0000_5678];
        }
        for _ in 0..16 {
            if ref_lle.is_halted() {
                break;
            }
            ref_lle.step(&mut mem);
        }
        jit.run_cycles(&mut lle, 16, &mut mem);
        assert_eq!(lle, ref_lle, "variant chain mismatch at config #{idx} sr=0x{sr:04x}");
        assert!(lle.is_halted());
    }

    // Invalidate IRAM and confirm recompiled variant chain remains exact.
    lle.control_reg = CR_INIT;
    ref_lle.control_reg = CR_INIT;
    lle.pc = 0x0180;
    ref_lle.pc = 0x0180;
    lle.iram[0x0181] = 0x7400; // INCM $AC0
    ref_lle.iram[0x0181] = 0x7400;
    lle.invalidate_iram_cache();
    ref_lle.invalidate_iram_cache();
    for _ in 0..16 {
        if ref_lle.is_halted() {
            break;
        }
        ref_lle.step(&mut mem);
    }
    jit.run_cycles(&mut lle, 16, &mut mem);
    assert_eq!(lle, ref_lle, "post-invalidation variant mismatch");
}

#[test]
fn dsp_jit_fires_latched_external_int_after_sbset_matching_interpreter() {
    let mut mem = TestMem::new();
    let mut lle = setup_base_lle();
    lle.pc = 0x0100;
    lle.sr = SR_40_MODE_BIT | SR_INT_ENABLE; // SR_EXT_INT_ENABLE initially masked off
    lle.control_reg = CR_INIT | CR_EXTERNAL_INT;

    // 0x0100: NOP; 0x0101: SBSET #0x05 (SR_EXT_INT_ENABLE); 0x0102: NOP; 0x0103: HALT
    lle.iram[0x0100] = 0x0000;
    lle.iram[0x0101] = 0x1305;
    lle.iram[0x0102] = 0x0000;
    lle.iram[0x0103] = 0x0021;
    // External interrupt vector 0x000e: LRI $AR2, #0xbeef; HALT
    lle.iram[0x000e] = 0x0082;
    lle.iram[0x000f] = 0xbeef;
    lle.iram[0x0010] = 0x0021;
    lle.invalidate_iram_cache();

    run_lockstep(&mut lle, &[20], &mut mem);
    assert!(lle.is_halted());
    assert_eq!(lle.ar[2], 0xbeef);
    assert_eq!(lle.control_reg & CR_EXTERNAL_INT, 0);
}
