//! Native host execution & differential equivalence tests for `gc-jit` vs `gc-cpu`.

use gc_cpu::Gekko;
use gc_cpu::regs::{hid2_bits, msr_bits, spr};
use gc_types::{Bus, Cost, Cycle};

use crate::GekkoJit;
use crate::a64::Asm64;
use crate::backend_a64::{A64Config, compile_block_a64, emit_a64_trampolines};

#[derive(Clone)]
struct JitTestBus {
    mem: Vec<u8>,
    mmio_writes: Vec<(u32, u32)>,
    wgp_bursts: Vec<[u8; 32]>,
}

impl JitTestBus {
    fn new(size: usize) -> Self {
        Self { mem: vec![0; size], mmio_writes: Vec::new(), wgp_bursts: Vec::new() }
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

impl Bus for JitTestBus {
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
            self.mmio_writes.push((addr, value));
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
        false
    }
}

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

fn cpu_at(pc: u32) -> Gekko {
    let mut cpu = Gekko::new();
    cpu.pc = pc;
    cpu.npc = pc;
    cpu
}

#[test]
fn differential_alu_rotates_shifts_and_cr_match_interpreter() {
    let mut jit = GekkoJit::new();
    assert!(jit.is_active(), "expected native JIT active on x86_64/AArch64 host");

    let mut bus = JitTestBus::new(0x10000);
    let mut cpu = cpu_at(0x1000);
    cpu.gpr[1] = 0x1234_5678;
    cpu.gpr[2] = 0x8000_0005;
    cpu.gpr[3] = 7;

    let code = [
        d_form(14, 4, 1, 0x0100),            // addi r4, r1, 0x100
        d_form(15, 5, 4, 0x0002),            // addis r5, r4, 2
        d_form(12, 6, 2, (-10i16) as u16),   // addic r6, r2, -10 (sets CA)
        x_form(31, 7, 6, 3, 138, true),      // adde. r7, r6, r3
        x_form(31, 8, 1, 2, 40, true),       // subf. r8, r1, r2
        x_form(31, 9, 1, 3, 235, false),     // mullw r9, r1, r3
        x_form(31, 10, 1, 2, 75, true),      // mulhw. r10, r1, r2
        x_form(31, 11, 1, 2, 11, false),     // mulhwu r11, r1, r2
        m_form(21, 1, 12, 8, 4, 27, true),   // rlwinm. r12, r1, 8, 4, 27
        m_form(20, 1, 12, 4, 28, 3, false),  // rlwimi r12, r1, 4, 28, 3
        m_form(23, 1, 13, 3, 0, 15, true),   // rlwnm. r13, r1, r3, 0, 15
        x_form(31, 2, 14, 4, 824, true),     // srawi. r14, r2, 4
        x_form(31, 1, 15, 0, 26, true),      // cntlzw. r15, r1
        x_form(31, 2, 16, 0, 954, false),    // extsb r16, r2
        x_form(31, 2, 17, 0, 922, false),    // extsh r17, r2
        x_form(31, 0, 1, 2, 0, false),       // cmp cr0, r1, r2
        x_form(31, 1 << 2, 1, 2, 32, false), // cmpl cr1, r1, r2
        x_form(19, 18, 0, 0, 0, false),      // mcrf cr4, cr0
        i_form(0, false, false),             // b .
    ];
    bus.write_code(0x1000, &code);

    jit.run_checked(&mut cpu, &mut bus, 200).expect("JIT must match interpreter bit-for-bit");
    assert!(jit.stats().blocks_compiled >= 1);
    assert!(jit.stats().wait_skips >= 1);
}

#[test]
fn differential_branches_chaining_subroutine_and_loop() {
    let mut jit = GekkoJit::new();
    let mut bus = JitTestBus::new(0x10000);
    let mut cpu = cpu_at(0x1000);
    cpu.spr[spr::CTR] = 20;

    // 0x1000: loop calling subroutine at 0x1040 via bl / blr, accumulating sum into r3.
    let main = [
        d_form(14, 3, 0, 0),             // 0x1000: addi r3, 0, 0
        d_form(14, 4, 0, 1),             // 0x1004: addi r4, 0, 1
        i_form(0x38, false, true),       // 0x1008: bl 0x1040 (block boundary + link)
        d_form(14, 4, 4, 1),             // 0x100C: addi r4, r4, 1
        b_form(16, 0, -8, false, false), // 0x1010: bdnz 0x1008 (20 iterations!)
        i_form(0, false, false),         // 0x1014: b .
    ];
    let sub = [
        x_form(31, 3, 3, 4, 266, false), // 0x1040: add r3, r3, r4
        x_form(19, 20, 0, 0, 16, false), // 0x1044: blr
    ];
    bus.write_code(0x1000, &main);
    bus.write_code(0x1040, &sub);

    jit.run_checked(&mut cpu, &mut bus, 500).expect("branch chaining + blr must match");
    assert_eq!(cpu.gpr[3], 210); // sum(1..=20)
    assert!(jit.stats().direct_links >= 1);
}

#[test]
fn differential_big_endian_mem1_load_store_with_bat_and_mmio_fallback() {
    let mut jit = GekkoJit::new();
    let mut bus = JitTestBus::new(0x40000);
    let mut cpu = cpu_at(0x8000_1000);
    cpu.msr = msr_bits::IR | msr_bits::DR;
    // Standard GC BAT0 (0x8000_0000) & BAT2 (0xC000_0000) -> 0x0000_0000, DBAT1 MMIO 0xCC00_0000.
    cpu.spr[spr::IBAT0U] = 0x8000_1FFE;
    cpu.spr[spr::IBAT0L] = 0x0000_0002;
    cpu.spr[spr::DBAT0U] = 0x8000_1FFE;
    cpu.spr[spr::DBAT0L] = 0x0000_0002;
    cpu.spr[spr::DBAT2U] = 0xC000_1FFE;
    cpu.spr[spr::DBAT2L] = 0x0000_002A;
    cpu.spr[spr::DBAT1U] = 0xCC00_0002;
    cpu.spr[spr::DBAT1L] = 0x0C00_002A;
    cpu.rebuild_bats();

    cpu.gpr[1] = 0x8000_4000;
    cpu.gpr[2] = 0x1234_5678;
    cpu.gpr[3] = 0xC000_4000;
    cpu.gpr[4] = 0xCC00_3004;
    cpu.gpr[5] = 4;

    let code = [
        d_form(36, 2, 1, 0),              // stw r2, 0(r1) -> big-endian MEM1
        d_form(32, 6, 3, 0),              // lwz r6, 0(r3) -> uncached alias read -> 0x1234_5678
        d_form(40, 7, 1, 2),              // lhz r7, 2(r1) -> 0x5678
        d_form(42, 8, 1, 0),              // lha r8, 0(r1) -> 0x1234
        d_form(34, 9, 1, 1),              // lbz r9, 1(r1) -> 0x34
        x_form(31, 2, 1, 5, 662, false),  // stwbrx r2, r1, r5 -> little-endian at +4
        x_form(31, 10, 1, 5, 534, false), // lwbrx r10, r1, r5 -> 0x1234_5678
        d_form(37, 2, 1, 8),              // stwu r2, 8(r1) -> r1 += 8
        d_form(36, 2, 4, 0),              // stw r2, 0(r4) -> MMIO fallback!
        i_form(0, false, false),          // b .
    ];
    bus.write_code(0x1000, &code);

    jit.run_checked(&mut cpu, &mut bus, 100).expect("MEM1 BAT + MMIO fallback must match");
    assert_eq!(cpu.gpr[6], 0x1234_5678);
    assert_eq!(cpu.gpr[7], 0x5678);
    assert_eq!(cpu.gpr[9], 0x34);
    assert_eq!(cpu.gpr[10], 0x1234_5678);
    assert_eq!(cpu.gpr[1], 0x8000_4008);
    assert_eq!(bus.mmio_writes, vec![(0x0C00_3004, 0x1234_5678)]);
}

#[test]
fn differential_fpu_and_paired_singles_match_interpreter() {
    let mut jit = GekkoJit::new();
    let mut bus = JitTestBus::new(0x10000);
    let mut cpu = cpu_at(0x1000);
    cpu.msr = msr_bits::FP;
    cpu.spr[spr::HID2] = hid2_bits::PSE | hid2_bits::LSQE;

    cpu.fpr[1].set_both_f32(3.5, -2.0);
    cpu.fpr[2].set_both_f32(1.25, 4.0);
    cpu.fpr[3].set_both_f32(-0.5, 0.5);

    let code = [
        a_form(4, 4, 1, 2, 0, 21, false), // ps_add f4, f1, f2 -> [4.75, 2.0]
        a_form(4, 5, 4, 2, 0, 20, false), // ps_sub f5, f4, f2 -> [3.5, -2.0]
        a_form(4, 6, 1, 0, 2, 25, false), // ps_mul f6, f1, f2 -> [4.375, -8.0]
        a_form(4, 7, 1, 0, 2, 12, false), // ps_muls0 f7, f1, f2 -> [4.375, -2.5]
        a_form(4, 8, 1, 0, 2, 13, false), // ps_muls1 f8, f1, f2 -> [14.0, -8.0]
        x_form(4, 9, 1, 2, 528, false),   // ps_merge00 f9, f1, f2 -> [3.5, 1.25]
        x_form(4, 10, 1, 2, 560, false),  // ps_merge01 f10, f1, f2 -> [3.5, 4.0]
        x_form(4, 11, 1, 2, 592, false),  // ps_merge10 f11, f1, f2 -> [-2.0, 1.25]
        x_form(4, 12, 1, 2, 624, false),  // ps_merge11 f12, f1, f2 -> [-2.0, 4.0]
        x_form(4, 13, 0, 1, 40, false),   // ps_neg f13, f1
        x_form(4, 14, 0, 1, 264, false),  // ps_abs f14, f1
        x_form(4, 15, 0, 1, 136, false),  // ps_nabs f15, f1
        a_form(4, 16, 3, 2, 1, 23, false), // ps_sel f16, f3, f1, f2 -> [1.25, -2.0]
        a_form(63, 17, 1, 2, 0, 21, false), // fadd f17, f1, f2
        a_form(63, 18, 17, 2, 0, 20, false), // fsub f18, f17, f2
        a_form(63, 19, 18, 0, 2, 25, false), // fmul f19, f18, f2
        a_form(63, 20, 3, 2, 1, 23, false), // fsel f20, f3, f1, f2
        i_form(0, false, false),          // b .
    ];
    bus.write_code(0x1000, &code);

    jit.run_checked(&mut cpu, &mut bus, 100).expect("FPU + Paired Singles must match");
    assert_eq!(cpu.fpr[4].ps0_f64(), 4.75);
    assert_eq!(cpu.fpr[4].ps1_f64(), 2.0);
    assert_eq!(cpu.fpr[16].ps0_f64(), 1.25);
    assert_eq!(cpu.fpr[16].ps1_f64(), -2.0);
}

#[test]
fn self_modifying_code_invalidates_compiled_block() {
    let mut jit = GekkoJit::new();
    let mut bus = JitTestBus::new(0x10000);
    let mut cpu = cpu_at(0x1000);
    cpu.gpr[1] = 0x1040;
    // Replacement instruction: `addi r3, r3, 10` instead of `addi r3, r3, 1`.
    cpu.gpr[2] = d_form(14, 3, 3, 10);

    // 0x1000: call 0x1040 (r3 += 1), overwrite 0x1040 with `addi r3, r3, 10`, call 0x1040 again!
    let main = [
        i_form(0x40, false, true), // 0x1000: bl 0x1040 -> r3 = 1
        d_form(36, 2, 1, 0),       // 0x1004: stw r2, 0(r1) -> SMC on 0x1040!
        i_form(0x38, false, true), // 0x1008: bl 0x1040 -> must recompile -> r3 = 11!
        i_form(0, false, false),   // 0x100C: b .
    ];
    let target = [
        d_form(14, 3, 3, 1),             // 0x1040: addi r3, r3, 1
        x_form(19, 20, 0, 0, 16, false), // 0x1044: blr
    ];
    bus.write_code(0x1000, &main);
    bus.write_code(0x1040, &target);

    jit.run_checked(&mut cpu, &mut bus, 100).expect("SMC must recompile and match interpreter");
    assert_eq!(cpu.gpr[3], 11);
    assert!(jit.stats().smc_hits >= 1);
    assert_eq!(bus.get_u32(0x1040), d_form(14, 3, 3, 10));
}

#[test]
fn ring_partition_eviction_unlinks_cleanly_and_continues() {
    // Tiny 2 x 64 KiB ring cache so compiling 500 blocks forces multiple partition evictions
    // even with compact RegCache codegen.
    let mut jit = GekkoJit::with_partitions(2, 64 * 1024);
    let mut bus = JitTestBus::new(0x40000);
    let mut cpu = cpu_at(0x1000);

    // Emit 500 distinct 32-instruction blocks chained sequentially, then loop back to block 0 once.
    const NUM_BLOCKS: u32 = 500;
    const STRIDE: u32 = 128; // 32 instructions per block
    for b in 0..NUM_BLOCKS {
        let base = 0x1000 + b * STRIDE;
        let mut block = Vec::with_capacity(32);
        for _ in 0..31 {
            block.push(d_form(14, 3, 3, 1)); // addi r3, r3, 1
        }
        if b + 1 < NUM_BLOCKS {
            block.push(i_form(4, false, false)); // b next_block
        } else {
            block.push(i_form(0, false, false)); // b .
        }
        bus.write_code(base, &block);
    }

    jit.run_checked(&mut cpu, &mut bus, 25_000)
        .expect("ring partition eviction must stay 100% bit-exact");
    assert_eq!(cpu.gpr[3], NUM_BLOCKS * 31);
    assert!(jit.stats().parts_evicted >= 1, "expected at least one ring partition eviction");
    assert!(jit.stats().blocks_evicted >= 1);
}

#[test]
fn aarch64_neon_emitter_encodes_alu_paired_singles_and_branch_links() {
    let (tramp, offs) = emit_a64_trampolines();
    assert!(!tramp.is_empty());
    assert_eq!(tramp.len() & 3, 0);
    assert!(offs.exit > 0 && offs.exit < offs.dispatch);
    assert!(offs.dispatch < offs.uncompiled && offs.uncompiled < offs.mmio_read);
    assert!(offs.mmio_read < offs.mmio_write && offs.mmio_write < offs.l2_smc);
    assert!(offs.l2_smc < tramp.len());
    // Exit trampoline ends right before `dispatch` with `ret` (0xD65F_03C0).
    let ret_word = u32::from_le_bytes(tramp[offs.dispatch - 4..offs.dispatch].try_into().unwrap());
    assert_eq!(ret_word, 0xD65F_03C0);

    // Verify block compilation for both 16-bit and 32-bit branch targets, 64-bit `lslv`/`lsrv`
    // for `slw`/`srw` (zeroing naturally for shift >= 32), NEON `trn1.2d`/`fneg.2d`, and
    // patchable `b rel26` direct block links.
    let cfg = A64Config::basic(true, true, true);
    for start_pc in [0x0000_1000u32, 0x8000_1000u32] {
        let insts = [
            d_form(14, 1, 0, 42),            // addi r1, 0, 42
            x_form(31, 1, 2, 3, 24, false),  // slw r2, r1, r3
            x_form(31, 1, 4, 3, 536, false), // srw r4, r1, r3
            x_form(4, 2, 1, 3, 528, false),  // ps_merge00 f2, f1, f3 (NEON trn1.2d)
            x_form(4, 4, 0, 2, 40, false),   // ps_neg f4, f2 (NEON fneg.2d)
            i_form(0x20, false, false),      // b +0x20 (patchable b rel26)
        ];
        let compiled = compile_block_a64(start_pc, &insts, cfg).expect("a64 block");
        assert_eq!(compiled.insn_count, 6);
        assert_eq!(compiled.code.len(), compiled.words.len() * 4);
        assert_eq!(compiled.branch_patches.len(), 1);
        let (patch_byte_off, fallback_byte_off, target_pc, is_call) = compiled.branch_patches[0];
        assert_eq!(target_pc, start_pc + 0x34);
        assert!(!is_call);
        assert!(fallback_byte_off > patch_byte_off);

        let patch_word = patch_byte_off / 4;
        // Patch slot must be `b fallback` targeting `fallback_byte_off`.
        let expected_b = Asm64::encode_b_rel26(patch_byte_off, fallback_byte_off).unwrap();
        assert_eq!(compiled.words[patch_word], expected_b);

        // Verify 64-bit `lslv` (0x9AC0_2000) and `lsrv` (0x9AC0_2400) for `slw`/`srw`,
        // plus NEON `trn1.2d` (0x4EC0_2800) and `fneg.2d` (0x6EE0_F800).
        assert!(compiled.words.iter().any(|&w| (w & 0xFFE0_FC00) == 0x9AC0_2000));
        assert!(compiled.words.iter().any(|&w| (w & 0xFFE0_FC00) == 0x9AC0_2400));
        assert!(compiled.words.iter().any(|&w| (w & 0xFFE0_FC00) == 0x4EC0_2800));
        assert!(compiled.words.iter().any(|&w| (w & 0xFFFF_FC00) == 0x6EE0_F800));
    }

    // Verify `b rel26` and `bl rel26` patch encodings round-trip exact +/- offsets.
    assert_eq!(Asm64::encode_b_rel26(0x1000, 0x1020), Some(0x1400_0008));
    assert_eq!(Asm64::encode_bl_rel26(0x1000, 0x1020), Some(0x9400_0008));
}

#[test]
fn differential_checker_catches_forced_divergence() {
    let mut cpu_a = cpu_at(0x1000);
    let mut cpu_b = cpu_at(0x1000);
    let bus_a = JitTestBus::new(0x1000);
    let bus_b = JitTestBus::new(0x1000);
    cpu_a.gpr[7] = 1;
    cpu_b.gpr[7] = 2;
    let err = crate::compare_cpu_state(&cpu_a, &cpu_b, &bus_a, &bus_b).unwrap_err();
    assert!(err.detail.contains("r7"));
}

#[test]
fn dma_range_invalidation_forces_recompilation() {
    let mut jit = GekkoJit::new();
    let mut bus = JitTestBus::new(0x10000);
    let mut cpu = cpu_at(0x1000);
    bus.write_code(0x1000, &[d_form(14, 3, 3, 5), i_form(0, false, false)]);

    jit.run_slice(&mut cpu, &mut bus, 10);
    assert_eq!(cpu.gpr[3], 5);

    // Simulate DVD/EXI DMA overwriting code at 0x1000 and notifying JIT.
    bus.put_u32(0x1000, d_form(14, 3, 3, 99));
    jit.invalidate_range(0x1000, 4);
    assert!(jit.stats().range_invalidations >= 1);

    cpu.pc = 0x1000;
    jit.run_slice(&mut cpu, &mut bus, 20);
    assert_eq!(cpu.gpr[3], 104);
}

#[test]
fn multi_instruction_ram_poll_loop_fast_forwards_cycle_exact() {
    let mut jit = GekkoJit::new();
    let mut bus = JitTestBus::new(0x10000);
    let mut cpu = cpu_at(0x1000);
    cpu.gpr[13] = 0x4000;
    bus.put_u32(0x4010, 0); // poll flag == 0

    // Classic 3-instruction OS idle poll loop:
    //   0x1000: lwz   r0, 0x10(r13)
    //   0x1004: cmpwi r0, 0
    //   0x1008: beq   0x1000 (-8)
    let code = [
        d_form(32, 0, 13, 0x10),         // lwz r0, 0x10(r13)
        d_form(11, 0, 0, 0),             // cmpwi cr0, r0, 0
        b_form(12, 2, -8, false, false), // beq -8 -> 0x1000
    ];
    bus.write_code(0x1000, &code);

    // Run 99,999 cycles (exact multiple of 3-cycle poll body): must fast-forward in O(1)
    // and match interpreter cycle-for-cycle at PC 0x1000!
    jit.run_checked(&mut cpu, &mut bus, 99_999).expect("poll loop must match cycle-exact");
    assert_eq!(cpu.pc, 0x1000);
    assert_eq!(cpu.cycles, 99_999);
    assert!(jit.stats().wait_skips >= 1, "expected O(1) wait skip on 3-inst RAM poll loop");
    assert!(jit.stats().entries <= 4, "expected O(1) entries, got {}", jit.stats().entries);
}

#[test]
fn split_16mb_8mb_dbat_and_mixed_page_l2_smc_match_interpreter() {
    let mut jit = GekkoJit::new();
    let mut bus = JitTestBus::new(0x10000);
    let mut cpu = cpu_at(0x8000_1000);
    cpu.msr = msr_bits::IR | msr_bits::DR | msr_bits::FP;
    cpu.spr[spr::IBAT0U] = 0x8000_1FFF;
    cpu.spr[spr::IBAT0L] = 0x0000_0002;
    // Retail GameCube OS split DBATs: 16 MiB (DBAT0/1) + 8 MiB (DBAT2/3).
    cpu.spr[spr::DBAT0U] = 0x8000_01FE; // 0x8000_0000..0x80FF_FFFF (16 MiB, VS=1)
    cpu.spr[spr::DBAT0L] = 0x0000_0002;
    cpu.spr[spr::DBAT1U] = 0xC000_01FE; // 0xC000_0000..0xC0FF_FFFF (16 MiB, VS=1)
    cpu.spr[spr::DBAT1L] = 0x0000_002A;
    cpu.spr[spr::DBAT2U] = 0x8100_00FE; // 0x8100_0000..0x817F_FFFF (8 MiB, VS=1)
    cpu.spr[spr::DBAT2L] = 0x0100_0002;
    cpu.spr[spr::DBAT3U] = 0xC100_00FE; // 0xC100_0000..0xC17F_FFFF (8 MiB, VS=1)
    cpu.spr[spr::DBAT3L] = 0x0100_002A;
    cpu.rebuild_bats();

    // Write to DATA at 0x8000_1800 (SAME 4 KiB page as code at 0x8000_1000!):
    // L2 word_bitmap must suppress false SMC exit so smc_hits == 0!
    cpu.gpr[1] = 0x8000_1800;
    cpu.gpr[2] = 0xCAFE_BABE;
    let code = [
        d_form(36, 2, 1, 0),     // stw r2, 0(r1) -> data in same 4 KiB code page!
        d_form(32, 3, 1, 0),     // lwz r3, 0(r1)
        i_form(0, false, false), // b .
    ];
    bus.write_code(0x1000, &code);

    jit.run_checked(&mut cpu, &mut bus, 50).expect("split DBAT + L2 SMC must match");
    assert_eq!(cpu.gpr[3], 0xCAFE_BABE);
    assert_eq!(jit.stats().smc_hits, 0, "data store on code page must not trigger SMC exit");
}

#[test]
fn differential_fp_mem_psq_ni_lmw_stmw_msr_cache_match_interpreter() {
    let mut jit = GekkoJit::new();
    let mut bus = JitTestBus::new(0x10000);
    let mut cpu = cpu_at(0x1000);
    cpu.msr = msr_bits::FP | msr_bits::EE | msr_bits::RI;
    // Enable FPSCR.NI = 1 (standard retail GameCube OS Non-IEEE mode!).
    cpu.fpscr = gc_cpu::regs::fpscr_bits::NI;
    cpu.spr[spr::HID2] = hid2_bits::PSE | hid2_bits::LSQE;
    cpu.spr[spr::GQR0] = 0; // type 0 = raw float32
    cpu.gpr[1] = 0x4000;
    cpu.gpr[28] = 0x1111_2222;
    cpu.gpr[29] = 0x3333_4444;
    cpu.gpr[30] = 0x5555_6666;
    cpu.gpr[31] = 0x7777_8888;
    cpu.fpr[1].fill_f32(3.5);
    cpu.fpr[2].fill_f32(-1.25);
    cpu.fpr[3].set_both_f32(2.5, -4.5);

    let psq_form = |op: u32, fr: u32, ra: u32, w: u32, i: u32, d: i16| -> u32 {
        (op << 26) | (fr << 21) | (ra << 16) | (w << 15) | (i << 12) | ((d as u32) & 0xFFF)
    };

    let code = [
        // stmw r28, 0(r1) / lmw r24, 0(r1) -> tests multi-word load/store
        d_form(47, 28, 1, 0),
        d_form(46, 28, 1, 0),
        // stfs f1, 0x20(r1) / lfs f4, 0x20(r1) / stfd f2, 0x28(r1) / lfd f5, 0x28(r1)
        d_form(52, 1, 1, 0x20),
        d_form(48, 4, 1, 0x20),
        d_form(54, 2, 1, 0x28),
        d_form(50, 5, 1, 0x28),
        // Single-precision FPU + fdiv + fcmpu with FPSCR.NI = 1!
        a_form(59, 6, 4, 5, 0, 21, false), // fadds f6, f4, f5
        a_form(59, 7, 6, 5, 0, 20, false), // fsubs f7, f6, f5
        a_form(59, 8, 7, 0, 5, 25, false), // fmuls f8, f7, f5
        a_form(59, 9, 8, 5, 0, 18, false), // fdivs f9, f8, f5
        x_form(63, 0, 4, 5, 0, false),     // fcmpu cr0, f4, f5
        // psq_st f3, 0x40(r1), 0, 0 / psq_l f10, 0x40(r1), 0, 0 (paired float32)
        psq_form(60, 3, 1, 0, 0, 0x40),
        psq_form(56, 10, 1, 0, 0, 0x40),
        // mfmsr / disable EE via mtmsr / restore EE via mtmsr
        x_form(31, 10, 0, 0, 83, false), // mfmsr r10
        d_form(24, 10, 11, 0),           // ori r11, r10, 0
        (21 << 26) | (10 << 21) | (12 << 16) | (17 << 6) | (15 << 1), // rlwinm r12, r10, 0, 17, 15 (clear EE)
        x_form(31, 12, 0, 0, 146, false),                             // mtmsr r12 (EE=0 inline!)
        x_form(31, 11, 0, 0, 146, false), // mtmsr r11 (EE=1 inline, no IRQ pending!)
        // Cache maintenance no-ops (`dcbst`, `dcbf`, `dcbi`)
        x_form(31, 0, 0, 1, 54, false),
        x_form(31, 0, 0, 1, 86, false),
        x_form(31, 0, 0, 1, 470, false),
        i_form(0, false, false), // b .
    ];
    bus.write_code(0x1000, &code);

    jit.run_checked(&mut cpu, &mut bus, 100)
        .expect("FP mem, PSQ, NI=1 FPU, lmw/stmw, MSR, and cache ops must match bit-for-bit");
    assert_eq!(jit.stats().interp_steps, 0, "all instructions in test must execute natively");
    assert_eq!(cpu.fpr[10].ps0_f64(), 2.5);
    assert_eq!(cpu.fpr[10].ps1_f64(), -4.5);
}

#[test]
fn differential_fma3_div_sraw_fctiwz_frsp_dcbz_match_interpreter() {
    let mut jit = GekkoJit::new();
    let mut bus = JitTestBus::new(0x10000);
    let mut cpu = cpu_at(0x1000);
    cpu.msr = msr_bits::FP | msr_bits::RI;
    cpu.fpscr = gc_cpu::regs::fpscr_bits::NI;
    cpu.spr[spr::HID0] = gc_cpu::regs::hid0_bits::DCE;
    cpu.spr[spr::HID2] = hid2_bits::PSE | hid2_bits::LSQE;
    cpu.gpr[1] = 0x4000;
    bus.put_u32(0x4000, 0xDEAD_BEEF);
    bus.put_u32(0x401C, 0xCAFE_BABE);
    cpu.gpr[2] = (-100i32) as u32;
    cpu.gpr[3] = 7;
    cpu.gpr[4] = 2; // shift by 2
    cpu.gpr[5] = 32; // shift >= 32
    cpu.gpr[6] = 0; // div by 0 (fallback)
    cpu.fpr[1].set_both_f32(2.5, -1.5);
    cpu.fpr[2].set_both_f32(3.0, 4.0);
    cpu.fpr[3].set_both_f32(-0.5, 1.25);
    cpu.fpr[4].set_ps0_f64(42.75);
    cpu.fpr[5].set_ps0_f64(-17.0);
    cpu.fpr[6].set_ps0_f64(-0.0);

    let code = [
        // dcbz 0, r1 -> clears 32 bytes at 0x4000..0x4020
        x_form(31, 0, 0, 1, 1014, false),
        // divw / divwu (normal + div-by-0 fallback)
        x_form(31, 10, 2, 3, 491, true),  // divw. r10, r2, r3 -> -14
        x_form(31, 11, 2, 3, 459, true),  // divwu. r11, r2, r3
        x_form(31, 12, 2, 6, 491, false), // divw r12, r2, r6 -> fallback (-1)
        // sraw (small shift with carry + >=32 shift)
        x_form(31, 2, 13, 4, 792, true), // sraw. r13, r2, r4
        x_form(31, 2, 14, 5, 792, true), // sraw. r14, r2, r5
        // Paired Singles FMAs (`ps_madds0`, `ps_madds1`, `ps_madd`, `ps_msub`, `ps_nmadd`, `ps_nmsub`)
        a_form(4, 10, 1, 2, 3, 14, false), // ps_madds0
        a_form(4, 11, 1, 2, 3, 15, false), // ps_madds1
        a_form(4, 12, 1, 2, 3, 29, false), // ps_madd
        a_form(4, 13, 1, 2, 3, 28, false), // ps_msub
        a_form(4, 14, 1, 2, 3, 31, false), // ps_nmadd
        a_form(4, 15, 1, 2, 3, 30, false), // ps_nmsub
        // Scalar double & single FMAs
        a_form(63, 16, 1, 2, 3, 29, false), // fmadd
        a_form(63, 17, 1, 2, 3, 28, false), // fmsub
        a_form(63, 18, 1, 2, 3, 31, false), // fnmadd
        a_form(63, 19, 1, 2, 3, 30, false), // fnmsub
        a_form(59, 20, 1, 2, 3, 28, false), // fmsubs
        a_form(59, 21, 1, 2, 3, 31, false), // fnmadds
        // fctiwz (fractional, exact negative, -0.0 fallback) & frsp
        x_form(63, 22, 0, 4, 15, false), // fctiwz f22, f4 (42.75 -> 42, sets FI|XX|FX)
        x_form(63, 23, 0, 5, 15, false), // fctiwz f23, f5 (-17.0 -> -17, exact)
        x_form(63, 24, 0, 6, 15, false), // fctiwz f24, f6 (-0.0 -> fallback)
        x_form(63, 25, 0, 4, 12, false), // frsp f25, f4 (exact f32)
        i_form(0, false, false),         // b .
    ];
    bus.write_code(0x1000, &code);

    jit.run_checked(&mut cpu, &mut bus, 200)
        .expect("FMA3, divw/divwu, sraw, fctiwz, frsp, and dcbz must match bit-for-bit");
    assert_eq!(bus.get_u32(0x4000), 0);
    assert_eq!(bus.get_u32(0x401C), 0);
    assert_eq!(cpu.gpr[10] as i32, -14);
    assert_eq!(cpu.fpr[22].ps0_u32() as i32, 42);
    assert_eq!(cpu.fpr[23].ps0_u32() as i32, -17);
}

#[test]
fn multi_word_stfd_overlapping_data_then_code_invalidates_compiled_block() {
    let mut jit = GekkoJit::new();
    let mut bus = JitTestBus::new(0x10000);
    let mut cpu = cpu_at(0x1000);
    cpu.msr = msr_bits::FP;
    // Write 8 bytes starting at 0x103C (data word) so the second 4-byte word overwrites
    // the compiled instruction at 0x1040 (`addi r3, r3, 1` -> `addi r3, r3, 10`).
    cpu.gpr[1] = 0x103C;
    let replacement_inst = d_form(14, 3, 3, 10);
    let payload: u64 = (0xDEAD_BEEFu64 << 32) | u64::from(replacement_inst);
    cpu.fpr[1].ps0 = payload;

    let main = [
        i_form(0x40, false, true), // 0x1000: bl 0x1040 -> r3 = 1
        d_form(54, 1, 1, 0),       // 0x1004: stfd f1, 0(r1) -> writes data 0x103C + code 0x1040!
        i_form(0x38, false, true), // 0x1008: bl 0x1040 -> must recompile -> r3 = 11!
        i_form(0, false, false),   // 0x100C: b .
    ];
    let target = [
        d_form(14, 3, 3, 1),             // 0x1040: addi r3, r3, 1
        x_form(19, 20, 0, 0, 16, false), // 0x1044: blr
    ];
    bus.write_code(0x1000, &main);
    bus.write_code(0x1040, &target);

    jit.run_checked(&mut cpu, &mut bus, 100)
        .expect("multi-word stfd hitting data then code must invalidate and match bit-for-bit");
    assert_eq!(cpu.gpr[3], 11);
    assert!(jit.stats().smc_hits >= 1, "expected SMC hit on second word of stfd");
    assert_eq!(bus.get_u32(0x103C), 0xDEAD_BEEF);
    assert_eq!(bus.get_u32(0x1040), replacement_inst);
}

#[test]
fn clear_reuses_code_memory_and_crosses_high_water_mark_cleanly() {
    let mut jit = GekkoJit::new();
    let mut bus = JitTestBus::new(0x10000);

    // Phase 1: compile and run a small block so `CodeMemory::used()` advances past `kept`.
    let code_a = [
        d_form(14, 3, 3, 7),     // addi r3, r3, 7
        i_form(0, false, false), // b .
    ];
    bus.write_code(0x1000, &code_a);
    let mut cpu = cpu_at(0x1000);
    jit.run_checked(&mut cpu, &mut bus, 30).expect("phase 1");
    assert_eq!(cpu.gpr[3], 7);

    // Clear the code cache (as `load_state_bytes` / `reset` does).
    jit.clear();

    // Phase 2: compile a LARGER block at a new PC so `CodeParts::push` overwrites
    // previously committed memory AND crosses the old `CodeMemory::used()` high-water mark.
    let mut code_b = Vec::new();
    for _ in 0..24 {
        code_b.push(d_form(14, 4, 4, 3)); // addi r4, r4, 3
    }
    code_b.push(i_form(0, false, false)); // b .
    bus.write_code(0x2000, &code_b);

    let mut cpu2 = cpu_at(0x2000);
    jit.run_checked(&mut cpu2, &mut bus, 100)
        .expect("phase 2 after jit.clear() must write at target and match interpreter");
    assert_eq!(cpu2.gpr[4], 24 * 3);
}

#[test]
fn differential_quantized_psq_all_types_indexed_and_scaled_match_interpreter() {
    let mut jit = GekkoJit::new();
    let mut bus = JitTestBus::new(0x10000);
    let mut cpu = cpu_at(0x1000);
    cpu.msr = msr_bits::FP;
    cpu.spr[spr::HID2] = hid2_bits::PSE | hid2_bits::LSQE;

    // Configure GQR0..4 with all 5 valid types + positive & negative 6-bit scales:
    // GQR[31:16] = (ld_scale << 8) | ld_type; GQR[15:0] = (st_scale << 8) | st_type.
    let gqr = |ld_scale: u32, ld_type: u32, st_scale: u32, st_type: u32| -> u32 {
        ((ld_scale & 63) << 24) | ((ld_type & 7) << 16) | ((st_scale & 63) << 8) | (st_type & 7)
    };
    cpu.spr[spr::GQR0] = gqr(0, 0, 0, 0); // f32
    cpu.spr[spr::GQR0 + 1] = gqr(2, 4, 2, 4); // u8, scale = +2 (ld * 0.25, st * 4.0)
    cpu.spr[spr::GQR0 + 2] = gqr(62, 5, 62, 5); // u16, scale = -2 (ld * 4.0, st * 0.25)
    cpu.spr[spr::GQR0 + 3] = gqr(3, 6, 3, 6); // i8, scale = +3 (ld * 0.125, st * 8.0)
    cpu.spr[spr::GQR0 + 4] = gqr(4, 7, 4, 7); // i16, scale = +4 (ld * 1/16, st * 16.0)

    cpu.gpr[1] = 0x4000;
    cpu.gpr[2] = 0x0040; // index offset for psq_lx / psq_stx
    cpu.fpr[1].set_both_f32(12.75, 500.0); // u8 clamp test (500*4 -> 255)
    cpu.fpr[2].set_both_f32(1000.0, -5.0); // u16 clamp test (-5 -> 0)
    cpu.fpr[3].set_both_f32(-10.5, 40.0); // i8 clamp test (40*8 -> 127)
    cpu.fpr[4].set_both_f32(-3000.0, 123.5); // i16 clamp test (-3000*16 -> -32768)

    let psq_d = |op: u32, fr: u32, ra: u32, w: u32, i: u32, d: i16| -> u32 {
        (op << 26) | (fr << 21) | (ra << 16) | (w << 15) | (i << 12) | ((d as u32) & 0xFFF)
    };
    let psq_x = |fr: u32, ra: u32, rb: u32, w: u32, i: u32, sub6: u32| -> u32 {
        (4 << 26) | (fr << 21) | (ra << 16) | (rb << 11) | (w << 10) | (i << 7) | (sub6 << 1)
    };

    let code = [
        // Paired quantized stores & loads (u8, u16, i8, i16)
        psq_d(60, 1, 1, 0, 1, 0x00), // psq_st  f1, 0x00(r1), 0, gqr1 (u8 paired)
        psq_d(56, 10, 1, 0, 1, 0x00), // psq_l   f10, 0x00(r1), 0, gqr1
        psq_d(60, 2, 1, 0, 2, 0x08), // psq_st  f2, 0x08(r1), 0, gqr2 (u16 paired)
        psq_d(56, 11, 1, 0, 2, 0x08), // psq_l   f11, 0x08(r1), 0, gqr2
        psq_d(60, 3, 1, 0, 3, 0x10), // psq_st  f3, 0x10(r1), 0, gqr3 (i8 paired)
        psq_d(56, 12, 1, 0, 3, 0x10), // psq_l   f12, 0x10(r1), 0, gqr3
        psq_d(61, 4, 1, 0, 4, 0x18), // psq_stu f4, 0x18(r1), 0, gqr4 (i16 paired + update)
        psq_d(56, 13, 1, 0, 4, 0x00), // psq_l   f13, 0x00(r1), 0, gqr4
        // Scalar (W=1) quantized stores & loads + indexed forms (`psq_stx`, `psq_lx`, `psq_stux`, `psq_lux`)
        psq_d(60, 1, 1, 1, 1, 0x08), // psq_st  f1, 0x08(r1), 1, gqr1 (u8 scalar)
        psq_d(56, 14, 1, 1, 1, 0x08), // psq_l   f14, 0x08(r1), 1, gqr1 (ps1 = 1.0)
        psq_x(3, 1, 2, 0, 3, 7),     // psq_stx f3, r1, r2, 0, gqr3
        psq_x(15, 1, 2, 0, 3, 6),    // psq_lx  f15, r1, r2, 0, gqr3
        psq_x(4, 1, 2, 1, 4, 39),    // psq_stux f4, r1, r2, 1, gqr4
        psq_x(16, 1, 0, 1, 4, 6),    // psq_lx  f16, r1, r0, 1, gqr4
        i_form(0, false, false),     // b .
    ];
    bus.write_code(0x1000, &code);

    jit.run_checked(&mut cpu, &mut bus, 200)
        .expect("all quantized psq_l*/psq_st* types and scales must match bit-for-bit");
    assert_eq!(jit.stats().interp_steps, 0, "all quantized psq ops must execute natively");
    assert_eq!(cpu.fpr[14].ps1_f64(), 1.0);
    assert_eq!(cpu.fpr[16].ps1_f64(), 1.0);
}

#[test]
fn differential_inline_wgp_32_byte_burst_staging_matches_interpreter() {
    let mut jit = GekkoJit::new();
    let mut bus = JitTestBus::new(0x10000);
    let mut cpu = cpu_at(0x8000_1000);
    cpu.msr = msr_bits::IR | msr_bits::DR | msr_bits::FP;
    cpu.spr[spr::HID2] = hid2_bits::PSE | hid2_bits::LSQE | hid2_bits::WPE;
    cpu.spr[spr::WPAR] = 0x0C00_8000;
    cpu.spr[spr::IBAT0U] = 0x8000_1FFF;
    cpu.spr[spr::IBAT0L] = 0x0000_0002;
    cpu.spr[spr::DBAT0U] = 0x8000_1FFF;
    cpu.spr[spr::DBAT0L] = 0x0000_0002;
    cpu.spr[spr::DBAT1U] = 0xC000_1FFF; // covers 0xC000_0000..0xCFFF_FFFF (incl. 0xCC00_8000!)
    cpu.spr[spr::DBAT1L] = 0x0000_002A;
    cpu.rebuild_bats();

    cpu.gpr[5] = 0xCC00_8000;
    cpu.gpr[1] = 0x1122_3344;
    cpu.gpr[2] = 0x5566;
    cpu.gpr[3] = 0x77;
    cpu.fpr[1].fill_f32(1.5);
    cpu.fpr[2].set_ps0_f64(42.25);
    cpu.fpr[3].set_both_f32(-3.5, 8.25);

    let psq_d = |op: u32, fr: u32, ra: u32, w: u32, i: u32, d: i16| -> u32 {
        (op << 26) | (fr << 21) | (ra << 16) | (w << 15) | (i << 12) | ((d as u32) & 0xFFF)
    };

    // Total bytes written to WGP:
    // 1 + 1 + 2 + 4 + 4 + 8 + 8 + 8 + 4 + 8 + 4 + 4 + 8 + 4 = 68 bytes (2 bursts + 4 byte tail).
    let code = [
        d_form(38, 3, 5, 0),      // stb r3, 0(r5)        (1)
        d_form(38, 3, 5, 0),      // stb r3, 0(r5)        (2)
        d_form(44, 2, 5, 0),      // sth r2, 0(r5)        (4)
        d_form(36, 1, 5, 0),      // stw r1, 0(r5)        (8)
        d_form(52, 1, 5, 0),      // stfs f1, 0(r5)       (12)
        d_form(54, 2, 5, 0),      // stfd f2, 0(r5)       (20)
        psq_d(60, 3, 5, 0, 0, 0), // psq_st f3, 0(r5),0,0 (28)
        psq_d(60, 3, 5, 0, 0, 0), // psq_st f3, 0(r5),0,0 (36 -> flush burst 1, 4 rem!)
        d_form(36, 1, 5, 0),      // stw r1, 0(r5)        (8)
        d_form(54, 2, 5, 0),      // stfd f2, 0(r5)       (16)
        d_form(52, 1, 5, 0),      // stfs f1, 0(r5)       (20)
        d_form(36, 1, 5, 0),      // stw r1, 0(r5)        (24)
        psq_d(60, 3, 5, 0, 0, 0), // psq_st f3, 0(r5),0,0 (32 -> flush burst 2, 0 rem!)
        psq_d(60, 3, 5, 1, 0, 0), // psq_st f3, 0(r5),1,0 (4 -> tail in cpu.wgp_buf)
        i_form(0, false, false),  // b .
    ];
    bus.write_code(0x1000, &code);

    let mut ref_cpu = cpu.clone();
    let mut ref_bus = bus.clone();
    jit.run_checked(&mut cpu, &mut bus, 100)
        .expect("inline WGP 32-byte staging must match interpreter bit-for-bit");
    ref_cpu.run_slice(&mut ref_bus, 100);

    assert_eq!(bus.wgp_bursts, ref_bus.wgp_bursts);
    assert_eq!(bus.wgp_bursts.len(), 2);
    assert_eq!(cpu.wgp_buffered_bytes(), 4);
    assert_eq!(cpu.wgp_buffered_bytes(), ref_cpu.wgp_buffered_bytes());
    assert_eq!(jit.stats().interp_steps, 0, "all WGP vertex stores must execute natively");
}

#[test]
fn differential_ps_sum_div_cmp_res_rsqrte_fres_frsqrte_frsp_fctiwz_zero_match_interpreter() {
    let mut jit = GekkoJit::new();
    let mut bus = JitTestBus::new(0x10000);
    let mut cpu = cpu_at(0x1000);
    cpu.msr = msr_bits::FP;
    cpu.fpscr = gc_cpu::regs::fpscr_bits::NI;
    cpu.spr[spr::HID2] = hid2_bits::PSE | hid2_bits::LSQE;

    cpu.fpr[1].set_both_f32(3.75, 0.5);
    cpu.fpr[2].set_both_f32(2.0, 0.25);
    cpu.fpr[3].set_both_f32(100.5, 1.0);
    // Double with non-zero low mantissa bits so `frsp` actually rounds (both up and down!).
    cpu.fpr[4].set_ps0_f64(1.000_000_06); // rounds up (FR=1, FI=1)
    cpu.fpr[5].set_ps0_f64(1.000_000_01); // rounds down (FR=0, FI=1)
    cpu.fpr[6].set_ps0_f64(0.0);
    cpu.fpr[7].set_ps0_f64(-0.0);
    cpu.fpr[8].set_ps0_f64(-0.5); // fctiwz -> 0 with negative sign bit (0xFFF8_0001_0000_0000)
    cpu.fpr[9].set_ps0_f64(0.5); // fctiwz -> 0 with positive sign bit (0xFFF8_0000_0000_0000)

    let code = [
        a_form(4, 10, 1, 2, 3, 10, false),  // ps_sum0
        a_form(4, 11, 1, 2, 3, 11, false),  // ps_sum1
        a_form(4, 12, 1, 2, 0, 18, false),  // ps_div
        a_form(4, 13, 0, 1, 0, 24, false),  // ps_res
        a_form(4, 14, 0, 1, 0, 26, false),  // ps_rsqrte (odd & even exponents!)
        a_form(4, 15, 0, 2, 0, 26, false),  // ps_rsqrte
        a_form(59, 16, 0, 3, 0, 24, false), // fres
        a_form(63, 17, 0, 3, 0, 26, false), // frsqrte
        a_form(63, 18, 0, 2, 0, 26, false), // frsqrte (exp 0x400)
        x_form(4, 0, 1, 2, 0, false),       // ps_cmpu0 cr0, f1, f2
        x_form(4, 4, 1, 2, 32, false),      // ps_cmpo0 cr1, f1, f2
        x_form(4, 8, 1, 2, 64, false),      // ps_cmpu1 cr2, f1, f2
        x_form(4, 12, 1, 2, 96, false),     // ps_cmpo1 cr3, f1, f2
        x_form(63, 19, 0, 4, 12, false),    // frsp f19, f4 (rounding up -> FR=1)
        x_form(63, 20, 0, 5, 12, false),    // frsp f20, f5 (rounding down -> FR=0)
        x_form(63, 21, 0, 6, 15, false),    // fctiwz f21, +0.0
        x_form(63, 22, 0, 7, 15, false),    // fctiwz f22, -0.0
        x_form(63, 23, 0, 8, 15, false),    // fctiwz f23, -0.5
        x_form(63, 24, 0, 9, 15, false),    // fctiwz f24, +0.5
        i_form(0, false, false),            // b .
    ];
    bus.write_code(0x1000, &code);

    jit.run_checked(&mut cpu, &mut bus, 200)
        .expect("ps_sum/div/cmp/res/rsqrte, fres/frsqrte, rounding frsp, and fctiwz 0 must match");
    assert_eq!(jit.stats().interp_steps, 0, "all ops in test must execute natively");
    assert_eq!(cpu.fpr[21].ps0, 0xFFF8_0000_0000_0000);
    assert_eq!(cpu.fpr[22].ps0, 0xFFF8_0001_0000_0000);
    assert_eq!(cpu.fpr[23].ps0, 0xFFF8_0001_0000_0000);
    assert_eq!(cpu.fpr[24].ps0, 0xFFF8_0000_0000_0000);
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn hardware_fastmem_arena_loads_stores_mmio_wgp_mixed_page_and_smc_match_interpreter() {
    use forge_jit_memory::{AliasProt, ArenaAlias, FastmemArena, FastmemControl, FastmemRegion};

    struct FastmemTestBus {
        mem1: FastmemRegion,
        ctrl: FastmemControl,
        mmio_reg: u32,
        wgp_bursts: Vec<[u8; 32]>,
    }

    impl FastmemTestBus {
        fn new() -> Option<Self> {
            let aliases = [
                ArenaAlias { guest_offset: 0x0000_0000, region_index: 0 },
                ArenaAlias { guest_offset: 0x8000_0000, region_index: 0 },
                ArenaAlias { guest_offset: 0xC000_0000, region_index: 0 },
            ];
            let arena = FastmemArena::new(&[gc_types::map::MEM1_SIZE], &aliases).ok()?;
            let (ctrl, mut regions) = arena.into_parts();
            let mem1 = regions.pop()?;
            Some(Self { mem1, ctrl, mmio_reg: 0xCAFE_BABE, wgp_bursts: Vec::new() })
        }

        fn write_code(&mut self, phys: usize, words: &[u32]) {
            for (i, &w) in words.iter().enumerate() {
                let off = phys + i * 4;
                self.mem1[off..off + 4].copy_from_slice(&w.to_be_bytes());
            }
        }
    }

    impl Clone for FastmemTestBus {
        fn clone(&self) -> Self {
            let mut copy = Self::new().expect("FastmemArena clone");
            copy.mem1.copy_from_slice(&self.mem1);
            copy.mmio_reg = self.mmio_reg;
            copy.wgp_bursts = self.wgp_bursts.clone();
            copy
        }
    }

    impl Bus for FastmemTestBus {
        fn read8(&mut self, addr: u32, _now: Cycle) -> (u8, Cost) {
            if (addr as usize) < self.mem1.len() { (self.mem1[addr as usize], 0) } else { (0, 0) }
        }
        fn read16(&mut self, addr: u32, _now: Cycle) -> (u16, Cost) {
            let a = addr as usize;
            if a + 2 <= self.mem1.len() {
                (u16::from_be_bytes([self.mem1[a], self.mem1[a + 1]]), 0)
            } else {
                (0, 0)
            }
        }
        fn read32(&mut self, addr: u32, _now: Cycle) -> (u32, Cost) {
            if addr == 0x0C00_3000 {
                return (self.mmio_reg, 0);
            }
            let a = addr as usize;
            if a + 4 <= self.mem1.len() {
                (
                    u32::from_be_bytes([
                        self.mem1[a],
                        self.mem1[a + 1],
                        self.mem1[a + 2],
                        self.mem1[a + 3],
                    ]),
                    0,
                )
            } else {
                (0, 0)
            }
        }
        fn write8(&mut self, addr: u32, value: u8, _now: Cycle) -> Cost {
            if (addr as usize) < self.mem1.len() {
                self.mem1[addr as usize] = value;
            }
            0
        }
        fn write16(&mut self, addr: u32, value: u16, _now: Cycle) -> Cost {
            let a = addr as usize;
            if a + 2 <= self.mem1.len() {
                self.mem1[a..a + 2].copy_from_slice(&value.to_be_bytes());
            }
            0
        }
        fn write32(&mut self, addr: u32, value: u32, _now: Cycle) -> Cost {
            if addr == 0x0C00_3000 {
                self.mmio_reg = value;
                return 0;
            }
            let a = addr as usize;
            if a + 4 <= self.mem1.len() {
                self.mem1[a..a + 4].copy_from_slice(&value.to_be_bytes());
            }
            0
        }
        fn read64(&mut self, addr: u32, now: Cycle) -> (u64, Cost) {
            let (hi, c0) = self.read32(addr, now);
            let (lo, c1) = self.read32(addr.wrapping_add(4), now);
            ((u64::from(hi) << 32) | u64::from(lo), c0 + c1)
        }
        fn write64(&mut self, addr: u32, value: u64, now: Cycle) -> Cost {
            self.write32(addr, (value >> 32) as u32, now)
                + self.write32(addr.wrapping_add(4), value as u32, now)
        }
        fn external_irq_pending(&self) -> bool {
            false
        }
        fn write_gather_pipe(&mut self, burst: &[u8; 32], _now: Cycle) {
            self.wgp_bursts.push(*burst);
        }
        fn mem1(&self) -> &[u8] {
            &self.mem1
        }
        fn mem1_mut(&mut self) -> &mut [u8] {
            &mut self.mem1
        }
        fn fastmem_arena_base(&mut self) -> Option<*mut u8> {
            Some(self.ctrl.arena_base())
        }
        fn fastmem_page_size(&self) -> usize {
            self.ctrl.page_size()
        }
        fn fastmem_protect_mem1_page(&self, phys_page_4k: usize, read_only: bool) {
            let prot = if read_only { AliasProt::ReadOnly } else { AliasProt::ReadWrite };
            let _ = self.ctrl.protect_region_aliases(0, phys_page_4k * 4096, 4096, prot);
        }
    }

    let Some(mut bus) = FastmemTestBus::new() else {
        return; // Host does not support FastmemArena (e.g. Windows).
    };
    let mut jit = GekkoJit::new();
    let mut cpu = cpu_at(0x8000_1000);
    cpu.msr = msr_bits::IR | msr_bits::DR | msr_bits::FP;
    cpu.spr[spr::HID2] = hid2_bits::WPE | hid2_bits::PSE | hid2_bits::LSQE;
    cpu.spr[spr::WPAR] = 0x0C00_8000;
    // Standard 24 MiB split DBATs (16 MiB + 8 MiB) + 0xCC00_0000 MMIO/WGP BAT.
    cpu.spr[spr::IBAT0U] = 0x8000_01FE;
    cpu.spr[spr::IBAT0L] = 0x0000_0002;
    cpu.spr[spr::DBAT0U] = 0x8000_01FE;
    cpu.spr[spr::DBAT0L] = 0x0000_0002;
    cpu.spr[spr::DBAT2U] = 0x8100_00FE;
    cpu.spr[spr::DBAT2L] = 0x0100_0002;
    cpu.spr[spr::DBAT1U] = 0xC000_01FE;
    cpu.spr[spr::DBAT1L] = 0x0000_002A;
    cpu.spr[spr::DBAT3U] = 0xC100_00FE;
    cpu.spr[spr::DBAT3L] = 0x0100_002A;
    cpu.spr[spr::HID4] = gc_cpu::regs::hid4_bits::SBE;
    cpu.spr[spr::DBAT4U] = 0xCC00_001E;
    cpu.spr[spr::DBAT4L] = 0x0C00_002A;
    cpu.rebuild_bats();

    // Pre-populate MEM1 data at 0x0000_4000 and uncached alias 0xC000_4000.
    bus.mem1[0x4000..0x4004].copy_from_slice(&0x1234_5678u32.to_be_bytes());
    bus.mem1[0x4004..0x4008].copy_from_slice(&3.5_f32.to_bits().to_be_bytes());
    bus.mem1[0x4008..0x4010].copy_from_slice(&(-9.25_f64).to_bits().to_be_bytes());

    cpu.gpr[3] = 0x8000_4000; // MEM1 cached base
    cpu.gpr[4] = 0xC000_4000; // MEM1 uncached base
    cpu.gpr[5] = 0xCC00_3000; // MMIO register (SIGSEGV -> slow + backpatch)
    cpu.gpr[6] = 0xCC00_8000; // WGP (SIGSEGV -> inline WGP stub + backpatch)
    cpu.gpr[7] = 0x8000_1800; // data word on SAME 4 KiB page as compiled code (mixed-page!)
    cpu.gpr[8] = 0x8000_2000; // target block to overwrite via SMC!
    cpu.gpr[9] = d_form(14, 20, 0, 77); // new instruction: `li r20, 77`

    // Subroutine at 0x8000_2000 (initially `li r20, 11; blr`).
    bus.write_code(0x2000, &[d_form(14, 20, 0, 11), x_form(19, 20, 0, 0, 16, false)]);

    let code = [
        // 1. Fastmem zero-check loads (including repeated base single-insn loads!)
        d_form(32, 10, 3, 0), // lwz r10, 0(r3)
        d_form(32, 11, 4, 0), // lwz r11, 0(r4)
        d_form(48, 1, 3, 4),  // lfs f1, 4(r3)
        d_form(50, 2, 3, 8),  // lfd f2, 8(r3)
        // 2. Fastmem stores to MEM1
        d_form(36, 10, 3, 0x10), // stw r10, 0x10(r3)
        d_form(52, 1, 3, 0x14),  // stfs f1, 0x14(r3)
        d_form(54, 2, 3, 0x18),  // stfd f2, 0x18(r3)
        // 3. MMIO read + write (SIGSEGV -> slow fallback + backpatch!)
        d_form(32, 12, 5, 0), // lwz r12, 0(r5)
        d_form(36, 10, 5, 0), // stw r10, 0(r5)
        // 4. Write Gather Pipe 32-byte burst (8 x stw -> SIGSEGV -> WGP stub + backpatch!)
        d_form(36, 10, 6, 0),
        d_form(36, 11, 6, 0),
        d_form(36, 12, 6, 0),
        d_form(36, 10, 6, 0),
        d_form(36, 11, 6, 0),
        d_form(36, 12, 6, 0),
        d_form(36, 10, 6, 0),
        d_form(36, 11, 6, 0),
        // 5. Mixed-page store to data word on compiled code page 0x1000 (mprotect fault -> L2 miss -> RW mem1_ptr!)
        d_form(36, 10, 7, 0), // stw r10, 0(r7)
        d_form(32, 13, 7, 0), // lwz r13, 0(r7)
        // 6. Call 0x8000_2000 (compiles and write-protects page 0x2000 -> r20 = 11),
        //    then overwrite 0x8000_2000 with `li r20, 77` (true SMC!) and call again!
        i_form(0x1000 - 19 * 4, false, true), // bl 0x8000_2000
        d_form(14, 21, 20, 0),                // mr r21, r20 (captures 11)
        d_form(36, 9, 8, 0),                  // stw r9, 0(r8) -> true SMC on page 0x2000!
        i_form(0x1000 - 22 * 4, false, true), // bl 0x8000_2000 -> must execute `li r20, 77`!
        i_form(0, false, false),              // b .
    ];
    bus.write_code(0x1000, &code);

    let mut ref_cpu = cpu.clone();
    let mut ref_bus = bus.clone();
    jit.run_checked(&mut cpu, &mut bus, 300).expect(
        "hardware FastmemArena loads/stores/MMIO/WGP/mixed-page/SMC must match bit-for-bit",
    );
    ref_cpu.run_slice(&mut ref_bus, 300);

    assert_eq!(cpu.gpr[10], 0x1234_5678);
    assert_eq!(cpu.gpr[11], 0x1234_5678);
    assert_eq!(cpu.gpr[12], 0xCAFE_BABE);
    assert_eq!(cpu.gpr[13], 0x1234_5678);
    assert_eq!(cpu.gpr[21], 11);
    assert_eq!(cpu.gpr[20], 77);
    assert_eq!(bus.mmio_reg, ref_bus.mmio_reg);
    assert_eq!(bus.wgp_bursts, ref_bus.wgp_bursts);
    assert_eq!(bus.wgp_bursts.len(), 1);
    assert_eq!(jit.stats().smc_hits, 1, "only true instruction overwrite should trigger SMC");
}

#[test]
fn regcache_pressure_cr_fusion_dead_fprf_mfspr_and_ni_ftz_match_interpreter() {
    let mut jit = GekkoJit::new();
    let mut bus = JitTestBus::new(0x10000);
    let mut cpu = cpu_at(0x1000);
    cpu.msr = msr_bits::FP;
    cpu.fpscr = gc_cpu::regs::fpscr_bits::NI | (1 << 16); // NI=1 and FPSCR.C=1!
    cpu.xer = gc_cpu::regs::xer_bits::SO; // Verify fused cmp/andi. preserves XER.SO in CR!
    cpu.spr[spr::HID2] = hid2_bits::PSE | hid2_bits::LSQE;
    cpu.spr[spr::IBAT0U] = 0x8000_01FE;
    cpu.spr[spr::DBAT0U] = 0x8000_01FE;
    cpu.spr[spr::WPAR] = 0x0C00_8001; // bit 0 must mask to 0 on mfspr WPAR!

    // Seed 14 live GPRs (>8 host GPRs -> forces Belady spill/eviction across all 8 incl. R15)
    // and 15 live FPRs (>12 host XMMs -> forces XMM spill/eviction across Xmm4..=Xmm15).
    for (i, slot) in cpu.gpr.iter_mut().enumerate().take(15).skip(1) {
        *slot = (i as u32) * 17 + 3;
    }
    for (i, slot) in cpu.fpr.iter_mut().enumerate().take(16).skip(1) {
        slot.set_both_f32((i as f32) * 0.5, (i as f32) * -0.25);
    }
    // Single subnormal underflow test under FPSCR.NI=1: `-2^-126 - (-2^-127) = -2^-127` -> FTZ to -0.0 (sets FPSCR.C=1 via NZ=0x12)!
    cpu.fpr[16].set_both_f32(-f32::MIN_POSITIVE, f32::MIN_POSITIVE);
    cpu.fpr[17].set_both_f32(-f32::MIN_POSITIVE * 0.5, f32::MIN_POSITIVE * 0.5);

    let mfspr = |rd: u32, spr_num: usize| -> u32 {
        let lo = (spr_num as u32) & 0x1F;
        let hi = ((spr_num as u32) >> 5) & 0x1F;
        (31 << 26) | (rd << 21) | (lo << 16) | (hi << 11) | (339 << 1)
    };

    let code = [
        // Heavy GPR pressure across 14 live regs + constant propagation + dead CR0
        d_form(14, 15, 0, 100),             // li r15, 100
        d_form(14, 16, 15, 23),             // addi r16, r15, 23 (=123 const)
        x_form(31, 17, 1, 2, 266, true),    // add. r17, r1, r2 (dead CR0!)
        x_form(31, 18, 3, 4, 266, false),   // add r18, r3, r4
        x_form(31, 19, 5, 6, 266, false),   // add r19, r5, r6
        x_form(31, 20, 7, 8, 266, false),   // add r20, r7, r8
        x_form(31, 21, 9, 10, 266, false),  // add r21, r9, r10
        x_form(31, 22, 11, 12, 266, false), // add r22, r11, r12
        x_form(31, 23, 13, 14, 266, false), // add r23, r13, r14
        x_form(31, 24, 17, 18, 266, false), // add r24, r17, r18
        x_form(31, 25, 19, 20, 266, false), // add r25, r19, r20
        x_form(31, 26, 21, 22, 266, false), // add r26, r21, r22
        x_form(31, 27, 23, 16, 266, false), // add r27, r23, r16
        // Static supervisor mfspr (IBAT0U, DBAT0U, WPAR)
        mfspr(28, spr::IBAT0U),
        mfspr(29, spr::DBAT0U),
        mfspr(30, spr::WPAR),
        // Heavy FPR pressure (>12 XMMs) + deferred FPRF + NI=1 branchless FTZ
        a_form(4, 18, 1, 2, 0, 21, false), // ps_add f18, f1, f2 (FPRF deferred!)
        a_form(4, 19, 3, 4, 0, 21, false), // ps_add f19, f3, f4
        a_form(4, 20, 5, 6, 0, 21, false), // ps_add f20, f5, f6
        a_form(4, 21, 7, 8, 0, 21, false), // ps_add f21, f7, f8
        a_form(4, 22, 9, 10, 0, 21, false), // ps_add f22, f9, f10
        a_form(4, 23, 11, 12, 0, 21, false), // ps_add f23, f11, f12
        a_form(4, 24, 13, 14, 0, 21, false), // ps_add f24, f13, f14
        a_form(4, 25, 15, 18, 0, 21, false), // ps_add f25, f15, f18
        a_form(4, 26, 16, 17, 0, 20, false), // ps_sub f26, f16, f17 -> subnormal -> FTZ +/-0.0!
        // FP compare must preserve FPSCR.C (bit 16) set above!
        x_form(63, 12, 1, 2, 0, false), // fcmpu cr3, f1, f2
        // Fused cmpw + blt (with XER.SO = 1 preserved in CR0!)
        x_form(31, 0, 1, 2, 0, false), // cmpw cr0, r1, r2 (r1=20 < r2=37)
        b_form(12, 0, 8, false, false), // blt +8 -> skips next insn!
        d_form(14, 31, 0, 999),        // skipped
        // Second block: fused andi. + bne
        d_form(28, 15, 31, 0xFF),      // andi. r31, r15, 0xFF (100 != 0)
        b_form(4, 2, 8, false, false), // bne +8 -> skips next insn!
        d_form(14, 31, 0, 555),        // skipped
        i_form(0, false, false),       // b .
    ];
    bus.write_code(0x1000, &code);

    jit.run_checked(&mut cpu, &mut bus, 200)
        .expect("regcache pressure, CR fusion, dead FPRF, mfspr, and NI=1 FTZ must match");
    assert_eq!(
        jit.stats().interp_steps,
        0,
        "all ops including NI=1 subnormal ps_sub and mfspr must run natively"
    );
    assert_eq!(cpu.gpr[28], 0x8000_01FE);
    assert_eq!(cpu.gpr[30], 0x0C00_8000);
    assert_eq!(cpu.gpr[31], 100);
    assert_ne!(cpu.fpscr & (1 << 16), 0, "fcmpu must preserve FPSCR.C bit 16 set by NZ");
    assert_eq!(cpu.fpr[26].ps0, 0x8000_0000_0000_0000, "NI=1 subnormal -2^-127 must FTZ to -0.0");
    assert_eq!(cpu.fpr[26].ps1, 0x0000_0000_0000_0000, "NI=1 subnormal +2^-127 must FTZ to +0.0");
}

#[test]
fn bulk_4kib_wgp_staging_and_sync_flush_match_interpreter() {
    #[derive(Clone)]
    struct BulkWgpBus {
        mem1: Vec<u8>,
        wgp_bytes: Vec<u8>,
        bulk_calls: u32,
        single_calls: u32,
    }
    impl BulkWgpBus {
        fn new() -> Self {
            Self { mem1: vec![0; 0x10000], wgp_bytes: Vec::new(), bulk_calls: 0, single_calls: 0 }
        }
        fn write_code(&mut self, addr: u32, words: &[u32]) {
            for (i, &w) in words.iter().enumerate() {
                let off = (addr as usize) + i * 4;
                self.mem1[off..off + 4].copy_from_slice(&w.to_be_bytes());
            }
        }
    }
    impl Bus for BulkWgpBus {
        fn read8(&mut self, addr: u32, _: Cycle) -> (u8, Cost) {
            (self.mem1.get(addr as usize).copied().unwrap_or(0), 0)
        }
        fn read16(&mut self, addr: u32, _: Cycle) -> (u16, Cost) {
            let a = addr as usize;
            let v = if a + 2 <= self.mem1.len() {
                u16::from_be_bytes([self.mem1[a], self.mem1[a + 1]])
            } else {
                0
            };
            (v, 0)
        }
        fn read32(&mut self, addr: u32, _: Cycle) -> (u32, Cost) {
            let a = addr as usize;
            let v = if a + 4 <= self.mem1.len() {
                u32::from_be_bytes([
                    self.mem1[a],
                    self.mem1[a + 1],
                    self.mem1[a + 2],
                    self.mem1[a + 3],
                ])
            } else {
                0
            };
            (v, 0)
        }
        fn read64(&mut self, addr: u32, now: Cycle) -> (u64, Cost) {
            let (hi, c0) = self.read32(addr, now);
            let (lo, c1) = self.read32(addr.wrapping_add(4), now);
            ((u64::from(hi) << 32) | u64::from(lo), c0 + c1)
        }
        fn write8(&mut self, addr: u32, value: u8, _: Cycle) -> Cost {
            if let Some(slot) = self.mem1.get_mut(addr as usize) {
                *slot = value;
            }
            0
        }
        fn write16(&mut self, addr: u32, value: u16, _: Cycle) -> Cost {
            let a = addr as usize;
            if a + 2 <= self.mem1.len() {
                self.mem1[a..a + 2].copy_from_slice(&value.to_be_bytes());
            }
            0
        }
        fn write32(&mut self, addr: u32, value: u32, _: Cycle) -> Cost {
            let a = addr as usize;
            if a + 4 <= self.mem1.len() {
                self.mem1[a..a + 4].copy_from_slice(&value.to_be_bytes());
            }
            0
        }
        fn write64(&mut self, addr: u32, value: u64, now: Cycle) -> Cost {
            self.write32(addr, (value >> 32) as u32, now)
                + self.write32(addr.wrapping_add(4), value as u32, now)
        }
        fn external_irq_pending(&self) -> bool {
            false
        }
        fn write_gather_pipe(&mut self, burst: &[u8; 32], _: Cycle) {
            self.single_calls += 1;
            self.wgp_bytes.extend_from_slice(burst);
        }
        fn write_gather_pipe_bulk(&mut self, bytes: &[u8], _: Cycle) {
            let aligned = bytes.len() & !31;
            if aligned > 0 {
                self.bulk_calls += 1;
                self.wgp_bytes.extend_from_slice(&bytes[..aligned]);
            }
        }
        fn mem1(&self) -> &[u8] {
            &self.mem1
        }
        fn mem1_mut(&mut self) -> &mut [u8] {
            &mut self.mem1
        }
    }

    let mut jit = GekkoJit::new();
    let mut bus = BulkWgpBus::new();
    let mut cpu = cpu_at(0x1000);
    cpu.msr = msr_bits::FP;
    cpu.spr[spr::HID2] = hid2_bits::WPE | hid2_bits::PSE | hid2_bits::LSQE;
    cpu.spr[spr::WPAR] = 0x0C00_8000;
    cpu.gpr[3] = 0x0C00_8000; // WGP real-mode address
    cpu.gpr[4] = 0x1122_3344;
    cpu.gpr[5] = 0x5566;
    cpu.gpr[6] = 0x77;
    cpu.gpr[7] = 16; // loop 16 times -> 16 * 11 = 176 bytes (5 bursts + 16B tail)
    cpu.fpr[1].set_both_f32(2.5, -1.25);

    // Pre-seed 5 partial bytes in Gekko's WGP buffer so head-alignment + bulk + tail
    // paths are ALL exercised together (`5 + 176 = 181` bytes = 5 bursts + 21B tail).
    cpu.wgp_write(&mut bus, &[0xAA, 0xBB, 0xCC, 0xDD, 0xEE]);

    let code = [
        // loop (0x1000): write 1 + 2 + 4 + 4 = 11 bytes per iteration
        d_form(38, 6, 3, 0),             // stb r6, 0(r3)
        d_form(44, 5, 3, 0),             // sth r5, 0(r3)
        d_form(36, 4, 3, 0),             // stw r4, 0(r3)
        d_form(52, 1, 3, 0),             // stfs f1, 0(r3)
        d_form(14, 4, 4, 1),             // addi r4, r4, 1
        d_form(14, 7, 7, u16::MAX),      // addi r7, r7, -1
        d_form(11, 0, 7, 0),             // cmpwi r7, 0
        b_form(4, 2, -28, false, false), // bne loop
        // `sync` MUST flush all 5 staged bursts out of the 4 KiB buffer immediately!
        x_form(31, 0, 0, 0, 598, false), // sync
        i_form(0, false, false),         // b .
    ];
    bus.write_code(0x1000, &code);

    let mut ref_cpu = cpu.clone();
    let mut ref_bus = bus.clone();
    jit.run_checked(&mut cpu, &mut bus, 300)
        .expect("4 KiB bulk WGP staging + sync flush must match interpreter bit-for-bit");
    ref_cpu.run_slice(&mut ref_bus, 300);

    assert_eq!(bus.wgp_bytes, ref_bus.wgp_bytes);
    assert_eq!(bus.wgp_bytes.len(), 5 * 32);
    assert_eq!(cpu.wgp_buffered_bytes(), 21);
    assert_eq!(ref_cpu.wgp_buffered_bytes(), 21);
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    {
        assert!(bus.bulk_calls >= 1, "expected multi-burst write_gather_pipe_bulk call");
        assert_eq!(bus.single_calls, 1, "only the 1 partial head burst should use single write");
        assert_eq!(jit.stats().interp_steps, 0);
    }
}

#[test]
fn quantized_psq_st_wgp_matches_interpreter() {
    #[derive(Clone)]
    struct QuantWgpBus {
        mem1: Vec<u8>,
        wgp_bytes: Vec<u8>,
    }
    impl QuantWgpBus {
        fn new() -> Self {
            Self { mem1: vec![0; 0x10000], wgp_bytes: Vec::new() }
        }
        fn write_code(&mut self, addr: u32, words: &[u32]) {
            for (i, &w) in words.iter().enumerate() {
                let off = (addr as usize) + i * 4;
                self.mem1[off..off + 4].copy_from_slice(&w.to_be_bytes());
            }
        }
    }
    impl Bus for QuantWgpBus {
        fn read8(&mut self, addr: u32, _: Cycle) -> (u8, Cost) {
            (self.mem1.get(addr as usize).copied().unwrap_or(0), 0)
        }
        fn read16(&mut self, addr: u32, _: Cycle) -> (u16, Cost) {
            let a = addr as usize;
            let v = if a + 2 <= self.mem1.len() {
                u16::from_be_bytes([self.mem1[a], self.mem1[a + 1]])
            } else {
                0
            };
            (v, 0)
        }
        fn read32(&mut self, addr: u32, _: Cycle) -> (u32, Cost) {
            let a = addr as usize;
            let v = if a + 4 <= self.mem1.len() {
                u32::from_be_bytes([
                    self.mem1[a],
                    self.mem1[a + 1],
                    self.mem1[a + 2],
                    self.mem1[a + 3],
                ])
            } else {
                0
            };
            (v, 0)
        }
        fn read64(&mut self, addr: u32, now: Cycle) -> (u64, Cost) {
            let (hi, c0) = self.read32(addr, now);
            let (lo, c1) = self.read32(addr.wrapping_add(4), now);
            ((u64::from(hi) << 32) | u64::from(lo), c0 + c1)
        }
        fn write8(&mut self, addr: u32, value: u8, _: Cycle) -> Cost {
            if let Some(slot) = self.mem1.get_mut(addr as usize) {
                *slot = value;
            }
            0
        }
        fn write16(&mut self, addr: u32, value: u16, _: Cycle) -> Cost {
            let a = addr as usize;
            if a + 2 <= self.mem1.len() {
                self.mem1[a..a + 2].copy_from_slice(&value.to_be_bytes());
            }
            0
        }
        fn write32(&mut self, addr: u32, value: u32, _: Cycle) -> Cost {
            let a = addr as usize;
            if a + 4 <= self.mem1.len() {
                self.mem1[a..a + 4].copy_from_slice(&value.to_be_bytes());
            }
            0
        }
        fn write64(&mut self, addr: u32, value: u64, now: Cycle) -> Cost {
            self.write32(addr, (value >> 32) as u32, now)
                + self.write32(addr.wrapping_add(4), value as u32, now)
        }
        fn write_gather_pipe(&mut self, burst: &[u8; 32], _: Cycle) {
            self.wgp_bytes.extend_from_slice(burst);
        }
        fn write_gather_pipe_bulk(&mut self, bytes: &[u8], _: Cycle) {
            self.wgp_bytes.extend_from_slice(bytes);
        }
        fn mem1(&self) -> &[u8] {
            &self.mem1
        }
        fn mem1_mut(&mut self) -> &mut [u8] {
            &mut self.mem1
        }
        fn external_irq_pending(&self) -> bool {
            false
        }
    }

    let mut jit = GekkoJit::new();
    let mut bus = QuantWgpBus::new();
    let mut cpu = cpu_at(0x1000);
    cpu.msr = msr_bits::FP;
    cpu.spr[spr::HID2] = hid2_bits::WPE | hid2_bits::PSE | hid2_bits::LSQE;
    cpu.spr[spr::WPAR] = 0x0C00_8000;
    cpu.gpr[3] = 0x0C00_8000;
    cpu.gpr[7] = 16; // 16 * 18 = 288 bytes (9 exact 32-byte WGP bursts!)

    // Configure GQR4..GQR7 for all 4 quantized store types with non-zero scales:
    // GQR4: u8 (4), scale +2; GQR5: u16 (5), scale +4; GQR6: i8 (6), scale +1; GQR7: i16 (7), scale +6
    cpu.spr[spr::GQR0 + 4] = (2 << 8) | 4;
    cpu.spr[spr::GQR0 + 5] = (4 << 8) | 5;
    cpu.spr[spr::GQR0 + 6] = (1 << 8) | 6;
    cpu.spr[spr::GQR0 + 7] = (6 << 8) | 7;

    cpu.fpr[1].set_both_f32(31.75, -5.0);
    cpu.fpr[2].set_both_f32(123.5, 5000.0);
    cpu.fpr[3].set_both_f32(-42.25, 200.0);
    cpu.fpr[4].set_both_f32(-300.5, 412.25);

    let psq_st = |fs: u32, ra: u32, w: u32, i: u32, disp: u32| -> u32 {
        (60 << 26) | (fs << 21) | (ra << 16) | (w << 15) | (i << 12) | (disp & 0xFFF)
    };
    let code = [
        // 2 + 1 + 4 + 2 + 2 + 1 + 4 + 2 = 18 bytes per iteration
        psq_st(1, 3, 0, 4, 0),           // u8 paired (2B)
        psq_st(1, 3, 1, 4, 0),           // u8 scalar (1B)
        psq_st(2, 3, 0, 5, 0),           // u16 paired (4B)
        psq_st(2, 3, 1, 5, 0),           // u16 scalar (2B)
        psq_st(3, 3, 0, 6, 0),           // i8 paired (2B)
        psq_st(3, 3, 1, 6, 0),           // i8 scalar (1B)
        psq_st(4, 3, 0, 7, 0),           // i16 paired (4B)
        psq_st(4, 3, 1, 7, 0),           // i16 scalar (2B)
        d_form(14, 7, 7, u16::MAX),      // addi r7, r7, -1
        d_form(11, 0, 7, 0),             // cmpwi r7, 0
        b_form(4, 2, -40, false, false), // bne loop
        x_form(31, 0, 0, 0, 598, false), // sync
        i_form(0, false, false),         // b .
    ];
    bus.write_code(0x1000, &code);

    let mut ref_cpu = cpu.clone();
    let mut ref_bus = bus.clone();
    jit.run_checked(&mut cpu, &mut bus, 400)
        .expect("quantized psq_st WGP fast path must match interpreter bit-for-bit");
    ref_cpu.run_slice(&mut ref_bus, 400);

    assert_eq!(bus.wgp_bytes, ref_bus.wgp_bytes);
    assert_eq!(bus.wgp_bytes.len(), 9 * 32);
    assert_eq!(cpu.wgp_buffered_bytes(), 0);
    #[cfg(target_arch = "x86_64")]
    assert_eq!(jit.stats().interp_steps, 0);
}

#[test]
fn blr_hardware_rsb_deep_recursion_and_extended_rc_fusion_match_interpreter() {
    let mut jit = GekkoJit::new();
    let mut bus = JitTestBus::new(0x10000);
    let mut cpu = cpu_at(0x1000);
    cpu.gpr[1] = 0x0000_F000; // stack pointer in MEM1
    cpu.gpr[3] = 75; // > 64 recursion depth to exercise `min_rsp` plain-jmp cap!
    cpu.gpr[10] = 0x7FFF_FFFF; // signed overflow edge case for `add.` + `blt` fusion!
    cpu.gpr[11] = 1;
    cpu.gpr[12] = 0x0000_00F0;

    let mflr = |rd: u32| -> u32 { (31 << 26) | (rd << 21) | (8 << 16) | (339 << 1) };
    let mtlr = |rs: u32| -> u32 { (31 << 26) | (rs << 21) | (8 << 16) | (467 << 1) };
    let mtctr = |rs: u32| -> u32 { (31 << 26) | (rs << 21) | (9 << 16) | (467 << 1) };
    let blr = x_form(19, 20, 0, 0, 16, false);
    let bctr = x_form(19, 20, 0, 0, 528, false);

    // Main block at 0x1000:
    // 1. Call deep recursive sum `rec(75)` at 0x1200 (tests nested RSB + >64 cap!)
    // 2. Execute `bl +4` PIC trick (must not pollute RSB)
    // 3. Test extended `Rc=1` fusions: `add.` overflow (`0x7FFF_FFFF + 1 = 0x8000_0000 < 0`),
    //    `mr.` (`or.`), `and.`, `xor.`, `rlwinm.`, `subf.` + `bc`/`bclr`
    // 4. Test `mtctr` + `bctr` indirect dispatch and mismatched `mtlr` + `blr`!
    let main_code = [
        i_form(0x200, false, true), // 0x1000: bl 0x1200 -> r4 = sum(1..=75) = 2850
        i_form(4, false, true),     // 0x1004: bl +4 (PIC trick!)
        mflr(20),                   // 0x1008: r20 = 0x1008
        // Signed overflow fusion check: 0x7FFF_FFFF + 1 = 0x8000_0000 (< 0, NOT > 0!)
        x_form(31, 13, 10, 11, 266, true), // 0x100C: add. r13, r10, r11
        b_form(12, 0, 8, false, false),    // 0x1010: blt +8 (MUST be taken!)
        d_form(14, 21, 0, 999),            // 0x1014: skipped
        // `mr.` (`or.` r14, r12, r12) + `bgt`
        x_form(31, 12, 14, 12, 444, true), // 0x1018: mr. r14, r12 (0xF0 > 0)
        b_form(12, 1, 8, false, false),    // 0x101C: bgt +8 (taken!)
        d_form(14, 21, 0, 888),            // 0x1020: skipped
        // `and.` + `beq` (0xF0 & 1 == 0)
        x_form(31, 12, 15, 11, 28, true), // 0x1024: and. r15, r12, r11 (0 == 0)
        b_form(12, 2, 8, false, false),   // 0x1028: beq +8 (taken!)
        d_form(14, 21, 0, 777),           // 0x102C: skipped
        // `subf.` (1 - 0xF0 = -239 < 0) + `blt`
        x_form(31, 16, 12, 11, 40, true), // 0x1030: subf. r16, r12, r11
        b_form(12, 0, 8, false, false),   // 0x1034: blt +8 (taken!)
        d_form(14, 21, 0, 666),           // 0x1038: skipped
        // `xor.` + `bne`, then call via `bctr` to 0x1300 (which overrides LR to 0x1054!)
        x_form(31, 12, 17, 11, 316, true), // 0x103C: xor. r17, r12, r11 (0xF1 != 0)
        b_form(4, 2, 8, false, false),     // 0x1040: bne +8 (taken!)
        d_form(14, 21, 0, 555),            // 0x1044: skipped
        d_form(14, 18, 0, 0x1300),         // 0x1048: li r18, 0x1300
        mtctr(18),                         // 0x104C: mtctr r18
        bctr,                              // 0x1050: bctr -> 0x1300
        d_form(14, 22, 0, 42),             // 0x1054: landed via mismatched LR `blr`!
        i_form(0, false, false),           // 0x1058: b .
    ];
    bus.write_code(0x1000, &main_code);

    // Recursive `rec(r3)` at 0x1200: returns `r4 = sum(1..=r3)` preserving LR on stack.
    let rec_code = [
        d_form(11, 0, 3, 0),               // 0x1200: cmpwi r3, 0
        b_form(4, 2, 12, false, false),    // 0x1204: bne +12 (0x1210)
        d_form(14, 4, 0, 0),               // 0x1208: li r4, 0
        blr,                               // 0x120C: blr
        d_form(37, 1, 1, (-16i16) as u16), // 0x1210: stwu r1, -16(r1)
        mflr(0),                           // 0x1214: mflr r0
        d_form(36, 0, 1, 8),               // 0x1218: stw r0, 8(r1)
        d_form(36, 3, 1, 12),              // 0x121C: stw r3, 12(r1)
        d_form(14, 3, 3, u16::MAX),        // 0x1220: addi r3, r3, -1
        i_form(-0x24, false, true),        // 0x1224: bl 0x1200
        d_form(32, 3, 1, 12),              // 0x1228: lwz r3, 12(r1)
        x_form(31, 4, 4, 3, 266, false),   // 0x122C: add r4, r4, r3
        d_form(32, 0, 1, 8),               // 0x1230: lwz r0, 8(r1)
        mtlr(0),                           // 0x1234: mtlr r0
        d_form(14, 1, 1, 16),              // 0x1238: addi r1, r1, 16
        blr,                               // 0x123C: blr
    ];
    bus.write_code(0x1200, &rec_code);

    // Mismatched-LR target at 0x1300: sets `LR = 0x1054` and executes `blr`.
    let mismatch_code = [d_form(14, 19, 0, 0x1054), mtlr(19), blr];
    bus.write_code(0x1300, &mismatch_code);

    jit.run_checked(&mut cpu, &mut bus, 3000)
        .expect("BLR RSB, >64 recursion cap, mismatched LR, and extended Rc=1 fusion must match");
    assert_eq!(cpu.gpr[4], 75 * 76 / 2);
    assert_eq!(cpu.gpr[20], 0x1008);
    assert_eq!(cpu.gpr[21], 0);
    assert_eq!(cpu.gpr[22], 42);
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    assert_eq!(jit.stats().interp_steps, 0);
}

#[test]
fn inline_mftb_rfi_hid0_mmio_trampoline_and_locked_l1_match_interpreter() {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    use forge_jit_memory::{AliasProt, ArenaAlias, FastmemArena, FastmemControl, FastmemRegion};
    use gc_types::map::MEM1_SIZE;

    struct R2HwBus {
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        fastmem: Option<(FastmemRegion, FastmemControl)>,
        mem1_fallback: Vec<u8>,
        dsp_reg: u16,
        vi_reg: u32,
        di_reg: u32,
        irq_asserted: bool,
    }
    impl R2HwBus {
        fn new() -> Self {
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            {
                let aliases = [
                    ArenaAlias { guest_offset: 0x0000_0000, region_index: 0 },
                    ArenaAlias { guest_offset: 0x8000_0000, region_index: 0 },
                    ArenaAlias { guest_offset: 0xC000_0000, region_index: 0 },
                ];
                if let Ok(arena) = FastmemArena::new(&[MEM1_SIZE], &aliases) {
                    let (ctrl, mut regions) = arena.into_parts();
                    if ctrl.page_size() == 4096
                        && let Some(region) = regions.pop()
                    {
                        return Self {
                            fastmem: Some((region, ctrl)),
                            mem1_fallback: Vec::new(),
                            dsp_reg: 0x8001,
                            vi_reg: 0x1234_5678,
                            di_reg: 0xDEAD_BEEF,
                            irq_asserted: false,
                        };
                    }
                }
            }
            Self {
                #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
                fastmem: None,
                mem1_fallback: vec![0; MEM1_SIZE],
                dsp_reg: 0x8001,
                vi_reg: 0x1234_5678,
                di_reg: 0xDEAD_BEEF,
                irq_asserted: false,
            }
        }
        fn write_code(&mut self, phys: u32, words: &[u32]) {
            let mem = self.mem1_mut();
            for (i, &w) in words.iter().enumerate() {
                let off = (phys as usize) + i * 4;
                mem[off..off + 4].copy_from_slice(&w.to_be_bytes());
            }
        }
    }
    impl Clone for R2HwBus {
        fn clone(&self) -> Self {
            let mut copy = Self::new();
            copy.mem1_mut().copy_from_slice(self.mem1());
            copy.dsp_reg = self.dsp_reg;
            copy.vi_reg = self.vi_reg;
            copy.di_reg = self.di_reg;
            copy.irq_asserted = self.irq_asserted;
            copy
        }
    }
    impl Bus for R2HwBus {
        fn read8(&mut self, addr: u32, _: Cycle) -> (u8, Cost) {
            if addr == 0x0C00_2000 {
                return (((self.vi_reg >> 24) & 0xFF) as u8, 2);
            }
            (self.mem1().get(addr as usize).copied().unwrap_or(0), 0)
        }
        fn read16(&mut self, addr: u32, _: Cycle) -> (u16, Cost) {
            if addr == 0x0C00_5000 {
                // Non-zero bus cost + mutating state to verify cycle & value parity!
                self.dsp_reg = self.dsp_reg.wrapping_add(1);
                return (self.dsp_reg, 3);
            }
            if addr == 0x0C00_5002 {
                // Triggers immediate external IRQ on read!
                self.irq_asserted = true;
                return (0xCAFE, 1);
            }
            let m = self.mem1();
            let a = addr as usize;
            let v = if a + 2 <= m.len() { u16::from_be_bytes([m[a], m[a + 1]]) } else { 0 };
            (v, 0)
        }
        fn read32(&mut self, addr: u32, _: Cycle) -> (u32, Cost) {
            if addr == 0x0C00_2000 {
                return (self.vi_reg, 2);
            }
            if addr == 0x0C00_6000 {
                return (self.di_reg, 0);
            }
            let m = self.mem1();
            let a = addr as usize;
            let v = if a + 4 <= m.len() {
                u32::from_be_bytes([m[a], m[a + 1], m[a + 2], m[a + 3]])
            } else {
                0
            };
            (v, 0)
        }
        fn read64(&mut self, addr: u32, now: Cycle) -> (u64, Cost) {
            let (hi, c0) = self.read32(addr, now);
            let (lo, c1) = self.read32(addr.wrapping_add(4), now);
            ((u64::from(hi) << 32) | u64::from(lo), c0 + c1)
        }
        fn write8(&mut self, addr: u32, val: u8, _: Cycle) -> Cost {
            if let Some(slot) = self.mem1_mut().get_mut(addr as usize) {
                *slot = val;
            }
            0
        }
        fn write16(&mut self, addr: u32, val: u16, _: Cycle) -> Cost {
            if addr == 0x0C00_5000 {
                self.dsp_reg = val;
                return 2;
            }
            let m = self.mem1_mut();
            let a = addr as usize;
            if a + 2 <= m.len() {
                m[a..a + 2].copy_from_slice(&val.to_be_bytes());
            }
            0
        }
        fn write32(&mut self, addr: u32, val: u32, _: Cycle) -> Cost {
            if addr == 0x0C00_2000 {
                self.vi_reg = val;
                return 2;
            }
            if addr == 0x0C00_6000 {
                // Unsafe DMA bank (must fall back cleanly to interpreter!).
                self.di_reg = val;
                return 0;
            }
            if addr == 0x0C00_3000 {
                // PI_INTSR ack clears external IRQ.
                self.irq_asserted = false;
                return 0;
            }
            let m = self.mem1_mut();
            let a = addr as usize;
            if a + 4 <= m.len() {
                m[a..a + 4].copy_from_slice(&val.to_be_bytes());
            }
            0
        }
        fn write64(&mut self, addr: u32, value: u64, now: Cycle) -> Cost {
            self.write32(addr, (value >> 32) as u32, now)
                + self.write32(addr.wrapping_add(4), value as u32, now)
        }
        fn external_irq_pending(&self) -> bool {
            self.irq_asserted
        }
        fn write_gather_pipe(&mut self, _burst: &[u8; 32], _: Cycle) {}
        fn mem1(&self) -> &[u8] {
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            if let Some((region, _)) = &self.fastmem {
                return region;
            }
            &self.mem1_fallback
        }
        fn mem1_mut(&mut self) -> &mut [u8] {
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            if let Some((region, _)) = &mut self.fastmem {
                return region;
            }
            &mut self.mem1_fallback
        }
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        fn fastmem_arena_base(&mut self) -> Option<*mut u8> {
            self.fastmem.as_ref().map(|(_, ctrl)| ctrl.arena_base())
        }
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        fn fastmem_page_size(&self) -> usize {
            self.fastmem.as_ref().map_or(0, |(_, ctrl)| ctrl.page_size())
        }
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        fn fastmem_protect_mem1_page(&self, phys_page_4k: usize, read_only: bool) {
            if let Some((_, ctrl)) = &self.fastmem {
                let prot = if read_only { AliasProt::ReadOnly } else { AliasProt::ReadWrite };
                let _ = ctrl.protect_region_aliases(0, phys_page_4k * 4096, 4096, prot);
            }
        }
    }

    let mut jit = GekkoJit::new();
    let mut bus = R2HwBus::new();
    let mut cpu = cpu_at(0x8000_1000);
    cpu.cycles = 7; // non-zero cycle phase (`7 % 12 != 0`)!
    cpu.set_timebase(0x0000_0002_0000_0100);
    cpu.cycles = 23; // elapsed = 16 cycles -> `tb_rem = 4`!
    cpu.msr = msr_bits::IR | msr_bits::DR | msr_bits::FP | msr_bits::EE;
    cpu.spr[spr::HID2] = hid2_bits::LCE | hid2_bits::PSE;
    // Standard 24 MiB DBATs + 0xCC00_0000 MMIO + 0xE000_0000 Locked L1!
    cpu.spr[spr::IBAT0U] = 0x8000_01FE;
    cpu.spr[spr::IBAT0L] = 0x0000_0002;
    cpu.spr[spr::DBAT0U] = 0x8000_01FE;
    cpu.spr[spr::DBAT0L] = 0x0000_0002;
    cpu.spr[spr::DBAT2U] = 0x8100_00FE;
    cpu.spr[spr::DBAT2L] = 0x0100_0002;
    cpu.spr[spr::DBAT1U] = 0xC000_01FE;
    cpu.spr[spr::DBAT1L] = 0x0000_002A;
    cpu.spr[spr::DBAT3U] = 0xC100_00FE;
    cpu.spr[spr::DBAT3L] = 0x0100_002A;
    cpu.spr[spr::HID4] = gc_cpu::regs::hid4_bits::SBE;
    cpu.spr[spr::DBAT4U] = 0xCC00_001E;
    cpu.spr[spr::DBAT4L] = 0x0C00_002A;
    cpu.spr[spr::DBAT5U] = 0xE000_0002;
    cpu.spr[spr::DBAT5L] = 0xE000_0002;
    cpu.rebuild_bats();

    bus.mem1_mut()[0x4000..0x4004].copy_from_slice(&0xABCD_1234u32.to_be_bytes());
    cpu.gpr[3] = 0xCC00_5000; // DSP MMIO
    cpu.gpr[4] = 0xCC00_2000; // VI MMIO
    cpu.gpr[5] = 0xCC00_6000; // DI MMIO (unsafe DMA bank -> interp fallback)
    cpu.gpr[6] = 0xE000_0100; // Locked L1 cache!
    cpu.gpr[7] = 0x8000_4000; // MEM1 for polymorphic load test!
    cpu.gpr[8] = gc_cpu::regs::hid0_bits::DCE
        | gc_cpu::regs::hid0_bits::ICE
        | gc_cpu::regs::hid0_bits::ICFI
        | gc_cpu::regs::hid0_bits::DCFI;

    let mftb = |rd: u32, tb_spr: usize| -> u32 {
        let lo = (tb_spr as u32) & 0x1F;
        let hi = ((tb_spr as u32) >> 5) & 0x1F;
        (31 << 26) | (rd << 21) | (lo << 16) | (hi << 11) | (371 << 1)
    };
    let mtspr = |rs: u32, spr_num: usize| -> u32 {
        let lo = (spr_num as u32) & 0x1F;
        let hi = ((spr_num as u32) >> 5) & 0x1F;
        (31 << 26) | (rs << 21) | (lo << 16) | (hi << 11) | (467 << 1)
    };
    let rfi = x_form(19, 0, 0, 0, 50, false);

    // External IRQ vector at 0x0500 (runs in real mode `DR=0, IR=0`!):
    // Acknowledge PI_INTSR at physical 0x0C00_3000, increment r29, and `rfi` back!
    let irq_handler = [
        d_form(15, 28, 0, 0x0C00),  // lis r28, 0x0C00
        d_form(36, 28, 28, 0x3000), // stw r28, 0x3000(r28) -> clears irq_asserted!
        d_form(14, 29, 29, 1),      // addi r29, r29, 1
        rfi,                        // rfi back to virtual `DR=1, IR=1, EE=1`!
    ];
    bus.write_code(0x0500, &irq_handler);

    // Helper subroutine at 0x8000_2000: `lwz r25, 0(r9); blr` (polymorphic MMIO + MEM1!)
    let poly_fn = [d_form(32, 25, 9, 0), x_form(19, 20, 0, 0, 16, false)];
    bus.write_code(0x2000, &poly_fn);

    let main_code = [
        // 1. Inline `mftb` TBL & TBU across cycle ticks + `mtspr HID0` (self-clearing ICFI/DCFI)
        mftb(10, spr::TL),
        mftb(11, spr::TU),
        mtspr(8, spr::HID0),
        // 2. Direct C-ABI MMIO reads & writes (DSP 16-bit, VI 32-bit, DI fallback)
        d_form(40, 12, 3, 0), // lhz r12, 0(r3) -> DSP (0x8002, cost=3)
        d_form(42, 13, 3, 0), // lha r13, 0(r3) -> DSP sign-extended (0xFFFF8003, cost=3)
        d_form(44, 10, 3, 0), // sth r10, 0(r3) -> DSP write
        d_form(32, 14, 4, 0), // lwz r14, 0(r4) -> VI read (0x12345678, cost=2)
        d_form(36, 10, 4, 0), // stw r10, 0(r4) -> VI write
        d_form(36, 14, 5, 0), // stw r14, 0(r5) -> DI write (unsafe bank -> interp fallback)
        // 3. Locked L1 Data Cache (`0xE000_0100`) 32-bit + 16-bit + 8-bit roundtrip
        d_form(36, 14, 6, 0), // stw r14, 0(r6)
        d_form(32, 15, 6, 0), // lwz r15, 0(r6) -> 0x12345678
        d_form(40, 16, 6, 2), // lhz r16, 2(r6) -> 0x5678
        d_form(34, 17, 6, 1), // lbz r17, 1(r6) -> 0x34
        // 4. Polymorphic backpatched load: call 0x8000_2000 with MMIO (r4), then MEM1 (r7)!
        d_form(14, 9, 4, 0),                  // mr r9, r4 (VI MMIO)
        i_form(0x1000 - 14 * 4, false, true), // bl 0x8000_2000 -> r25 = vi_reg
        d_form(14, 26, 25, 0),                // mr r26, r25
        d_form(14, 9, 7, 0),                  // mr r9, r7 (MEM1!)
        i_form(0x1000 - 17 * 4, false, true), // bl 0x8000_2000 -> r25 = 0xABCD_1234
        // 5. MMIO read that asserts immediate External IRQ (`0xCC00_5002`) -> jumps to 0x0500 -> `rfi`!
        d_form(40, 18, 3, 2), // lhz r18, 2(r3) -> 0xCAFE + asserts IRQ -> 0x0500 -> rfi!
        // 6. Verify `mftb` after `rfi` and loop forever.
        mftb(19, spr::TL),
        i_form(0, false, false), // b .
    ];
    bus.write_code(0x1000, &main_code);

    let mut ref_cpu = cpu.clone();
    let mut ref_bus = bus.clone();
    jit.run_checked(&mut cpu, &mut bus, 350)
        .expect("mftb, rfi, HID0, direct MMIO trampoline, IRQ exit, and Locked L1 must match");
    ref_cpu.run_slice(&mut ref_bus, 350);

    assert_eq!(cpu.spr[spr::HID0], gc_cpu::regs::hid0_bits::DCE | gc_cpu::regs::hid0_bits::ICE);
    assert_eq!(cpu.gpr[12], 0x8002);
    assert_eq!(cpu.gpr[13], 0xFFFF_8003);
    assert_eq!(cpu.gpr[14], 0x1234_5678);
    assert_eq!(cpu.gpr[15], 0x1234_5678);
    assert_eq!(cpu.gpr[16], 0x5678);
    assert_eq!(cpu.gpr[17], 0x34);
    assert_eq!(cpu.gpr[25], 0xABCD_1234);
    assert_eq!(cpu.gpr[18], 0xCAFE);
    assert_eq!(cpu.gpr[29], 1, "external IRQ triggered by MMIO read must run handler and rfi");
    assert_eq!(bus.di_reg, 0x1234_5678);
}

#[test]
fn round3_masked_async_exc_inline_sc_mtmsr_force25bit_and_fast_stores_match_interpreter() {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    use forge_jit_memory::{AliasProt, ArenaAlias, FastmemArena, FastmemControl, FastmemRegion};
    const MEM1_SIZE: usize = 24 * 1024 * 1024;

    struct R3Bus {
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        fastmem: Option<(FastmemRegion, FastmemControl)>,
        mem1_fallback: Vec<u8>,
        wgp_bursts: Vec<[u8; 32]>,
    }
    impl R3Bus {
        fn new() -> Self {
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            {
                let aliases = [
                    ArenaAlias { guest_offset: 0x0000_0000, region_index: 0 },
                    ArenaAlias { guest_offset: 0x8000_0000, region_index: 0 },
                    ArenaAlias { guest_offset: 0xC000_0000, region_index: 0 },
                ];
                if let Ok(arena) = FastmemArena::new(&[MEM1_SIZE], &aliases) {
                    let (ctrl, mut regions) = arena.into_parts();
                    if ctrl.page_size() == 4096
                        && let Some(region) = regions.pop()
                    {
                        return Self {
                            fastmem: Some((region, ctrl)),
                            mem1_fallback: Vec::new(),
                            wgp_bursts: Vec::new(),
                        };
                    }
                }
            }
            Self {
                #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
                fastmem: None,
                mem1_fallback: vec![0u8; MEM1_SIZE],
                wgp_bursts: Vec::new(),
            }
        }
        fn write_code(&mut self, phys: u32, words: &[u32]) {
            let mem = self.mem1_mut();
            for (i, &w) in words.iter().enumerate() {
                let off = (phys as usize) + i * 4;
                mem[off..off + 4].copy_from_slice(&w.to_be_bytes());
            }
        }
    }
    impl Clone for R3Bus {
        fn clone(&self) -> Self {
            let mut copy = Self::new();
            copy.mem1_mut().copy_from_slice(self.mem1());
            copy.wgp_bursts = self.wgp_bursts.clone();
            copy
        }
    }
    impl Bus for R3Bus {
        fn read8(&mut self, addr: u32, _: Cycle) -> (u8, Cost) {
            (self.mem1().get(addr as usize).copied().unwrap_or(0), 0)
        }
        fn read16(&mut self, addr: u32, _: Cycle) -> (u16, Cost) {
            let m = self.mem1();
            let a = addr as usize;
            let v = if a + 2 <= m.len() { u16::from_be_bytes([m[a], m[a + 1]]) } else { 0 };
            (v, 0)
        }
        fn read32(&mut self, addr: u32, _: Cycle) -> (u32, Cost) {
            let m = self.mem1();
            let a = addr as usize;
            let v = if a + 4 <= m.len() {
                u32::from_be_bytes([m[a], m[a + 1], m[a + 2], m[a + 3]])
            } else {
                0
            };
            (v, 0)
        }
        fn read64(&mut self, addr: u32, now: Cycle) -> (u64, Cost) {
            let (hi, c0) = self.read32(addr, now);
            let (lo, c1) = self.read32(addr.wrapping_add(4), now);
            ((u64::from(hi) << 32) | u64::from(lo), c0 + c1)
        }
        fn write8(&mut self, addr: u32, val: u8, _: Cycle) -> Cost {
            if let Some(slot) = self.mem1_mut().get_mut(addr as usize) {
                *slot = val;
            }
            0
        }
        fn write16(&mut self, addr: u32, val: u16, _: Cycle) -> Cost {
            let m = self.mem1_mut();
            let a = addr as usize;
            if a + 2 <= m.len() {
                m[a..a + 2].copy_from_slice(&val.to_be_bytes());
            }
            0
        }
        fn write32(&mut self, addr: u32, val: u32, _: Cycle) -> Cost {
            let m = self.mem1_mut();
            let a = addr as usize;
            if a + 4 <= m.len() {
                m[a..a + 4].copy_from_slice(&val.to_be_bytes());
            }
            0
        }
        fn write64(&mut self, addr: u32, value: u64, now: Cycle) -> Cost {
            self.write32(addr, (value >> 32) as u32, now)
                + self.write32(addr.wrapping_add(4), value as u32, now)
        }
        fn external_irq_pending(&self) -> bool {
            false
        }
        fn write_gather_pipe(&mut self, burst: &[u8; 32], _: Cycle) {
            self.wgp_bursts.push(*burst);
        }
        fn mem1(&self) -> &[u8] {
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            if let Some((region, _)) = &self.fastmem {
                return region;
            }
            &self.mem1_fallback
        }
        fn mem1_mut(&mut self) -> &mut [u8] {
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            if let Some((region, _)) = &mut self.fastmem {
                return region;
            }
            &mut self.mem1_fallback
        }
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        fn fastmem_arena_base(&mut self) -> Option<*mut u8> {
            self.fastmem.as_ref().map(|(_, ctrl)| ctrl.arena_base())
        }
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        fn fastmem_page_size(&self) -> usize {
            self.fastmem.as_ref().map_or(0, |(_, ctrl)| ctrl.page_size())
        }
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        fn fastmem_protect_mem1_page(&self, phys_page_4k: usize, read_only: bool) {
            if let Some((_, ctrl)) = &self.fastmem {
                let prot = if read_only { AliasProt::ReadOnly } else { AliasProt::ReadWrite };
                let _ = ctrl.protect_region_aliases(0, phys_page_4k * 4096, 4096, prot);
            }
        }
    }

    let mut jit = GekkoJit::new();
    let mut bus = R3Bus::new();
    let mut cpu = cpu_at(0x8000_1000);
    // Start with `EE = 0` AND a latched `DECREMENTER` exception so we verify that
    // masked async exceptions execute 100% natively (0 interp steps!) until `mtmsr(EE=1)`!
    cpu.msr = msr_bits::IR | msr_bits::DR | msr_bits::FP;
    cpu.exceptions = gc_cpu::regs::exc_bits::DECREMENTER;
    cpu.fpscr = gc_cpu::regs::fpscr_bits::NI;
    cpu.spr[spr::HID2] = hid2_bits::PSE | hid2_bits::LSQE | hid2_bits::WPE;
    cpu.spr[spr::WPAR] = 0x0C00_8000;
    cpu.spr[spr::IBAT0U] = 0x8000_01FE;
    cpu.spr[spr::IBAT0L] = 0x0000_0002;
    cpu.spr[spr::DBAT0U] = 0x8000_01FE;
    cpu.spr[spr::DBAT0L] = 0x0000_0002;
    cpu.spr[spr::DBAT2U] = 0x8100_00FE;
    cpu.spr[spr::DBAT2L] = 0x0100_0002;
    cpu.spr[spr::DBAT1U] = 0xC000_01FE;
    cpu.spr[spr::DBAT1L] = 0x0000_002A;
    cpu.spr[spr::DBAT3U] = 0xC100_00FE;
    cpu.spr[spr::DBAT3L] = 0x0100_002A;
    cpu.spr[spr::HID4] = gc_cpu::regs::hid4_bits::SBE;
    cpu.spr[spr::DBAT4U] = 0xCC00_001E;
    cpu.spr[spr::DBAT4L] = 0x0C00_002A;
    cpu.rebuild_bats();

    // Seed MEM1 with non-single `f64` values (including exact `force_25bit` rounding
    // boundary `0x0800_0000` and tiny values that produce `f32` subnormals under `NI=1`!).
    let m = bus.mem1_mut();
    // 0x4000: f64 with bit 27 set (`force_25bit` rounds up!)
    let d_round_up = f64::from_bits(0x3FF8_0000_0800_0001);
    let d_round_dn = f64::from_bits(0x4004_0000_07FF_FFFF);
    let d_tiny_a = 1.0e-22_f64; // tiny * tiny -> f32 subnormal -> FTZ under NI=1!
    let d_tiny_b = 1.0e-22_f64;
    let d_zero = 0.0_f64;
    // Exact 29-bit FMA halfway ties (testing 2Sum with error == 0 and error != 0!).
    let d_tie_a = f64::from_bits(0xBF65_D1DC_C000_0000);
    let d_tie_c = f64::from_bits(0xC024_0000_0000_0000); // -10.0 -> tie with error == 0
    let d_tie_eps_pos = f64::from_bits(0x3CA0_0000_0000_0000); // +2^-53 -> error > 0 tie break!
    let d_tie_eps_neg = f64::from_bits(0xBCA0_0000_0000_0000); // -2^-53 -> error < 0 tie break!
    let d_one = 1.0_f64;
    let d_half_tie = f64::from_bits(0x3FF0_0000_1000_0000); // 1.0 + 2^-24 (exact 29-bit tie!)
    m[0x4000..0x4008].copy_from_slice(&d_round_up.to_bits().to_be_bytes());
    m[0x4008..0x4010].copy_from_slice(&d_round_dn.to_bits().to_be_bytes());
    m[0x4010..0x4018].copy_from_slice(&d_tiny_a.to_bits().to_be_bytes());
    m[0x4018..0x4020].copy_from_slice(&d_tiny_b.to_bits().to_be_bytes());
    m[0x4020..0x4028].copy_from_slice(&d_zero.to_bits().to_be_bytes());
    m[0x4028..0x4030].copy_from_slice(&d_tie_a.to_bits().to_be_bytes());
    m[0x4030..0x4038].copy_from_slice(&d_tie_c.to_bits().to_be_bytes());
    m[0x4050..0x4058].copy_from_slice(&d_one.to_bits().to_be_bytes());
    m[0x4058..0x4060].copy_from_slice(&d_half_tie.to_bits().to_be_bytes());
    m[0x4060..0x4068].copy_from_slice(&d_tie_eps_pos.to_bits().to_be_bytes());
    m[0x4068..0x4070].copy_from_slice(&d_tie_eps_neg.to_bits().to_be_bytes());
    // 0x4040: paired f32s for `psq_l` fast SWAR + `cvtps2pd`
    m[0x4040..0x4044].copy_from_slice(&1.5_f32.to_bits().to_be_bytes());
    m[0x4044..0x4048].copy_from_slice(&(-2.25_f32).to_bits().to_be_bytes());
    m[0x4048..0x404C].copy_from_slice(&(1.0e-40_f32).to_bits().to_be_bytes()); // f32 subnormal!
    m[0x404C..0x4050].copy_from_slice(&3.5_f32.to_bits().to_be_bytes());

    cpu.gpr[1] = 0x8000_6000; // stack base for Path A prologue stores
    cpu.gpr[3] = 0x8000_4000; // FP test data base
    cpu.gpr[4] = 0xCC00_8000; // WGP base
    cpu.gpr[5] = msr_bits::IR | msr_bits::DR | msr_bits::FP | msr_bits::EE; // EE=1 target MSR

    let a_form = |op: u32, fd: u32, fa: u32, fb: u32, fc: u32, sub: u32, rc: bool| -> u32 {
        (op << 26) | (fd << 21) | (fa << 16) | (fb << 11) | (fc << 6) | (sub << 1) | u32::from(rc)
    };
    let psq_op = |op: u32, fr: u32, ra: u32, w: u32, i: u32, disp: i16| -> u32 {
        (op << 26)
            | (fr << 21)
            | (ra << 16)
            | (w << 15)
            | (i << 12)
            | ((disp as u16) as u32 & 0xFFF)
    };
    let sc_inst: u32 = (17 << 26) | 2;
    let rfi_inst = x_form(19, 0, 0, 0, 50, false);
    let mtmsr_r5 = x_form(31, 5, 0, 0, 146, false);

    // 0x0C00 syscall vector (runs in real mode, increments r27, returns via `rfi`!)
    bus.write_code(0x0C00, &[d_form(14, 27, 27, 1), rfi_inst]);
    // 0x0900 decrementer vector (runs when `mtmsr(EE=1)` unmasks latched DEC, increments r28, `rfi`!)
    bus.write_code(0x0900, &[d_form(14, 28, 28, 1), rfi_inst]);

    let main_code = [
        // 1. Path A stack prologue stores (`stwu` marks r1 high, subsequent `stw`/`stfd` use `[r13 + r1 + disp]`!)
        d_form(37, 1, 1, (-32i16) as u16), // stwu r1, -32(r1)
        d_form(36, 3, 1, 8),               // stw r3, 8(r1)
        d_form(36, 4, 1, 12),              // stw r4, 12(r1)
        // 2. Non-single `lfd` -> inline `force_25bit` on `fmuls`, `fmadds` (incl. NI=1 subnormal FTZ!),
        //    and paired-singles `ps_mul` / `ps_madd` / `ps_madds0` / `ps_madds1`!
        d_form(50, 1, 3, 0),                // lfd f1, 0(r3)  (d_round_up)
        d_form(50, 2, 3, 8),                // lfd f2, 8(r3)  (d_round_dn)
        d_form(50, 3, 3, 16),               // lfd f3, 16(r3) (d_tiny_a)
        d_form(50, 4, 3, 24),               // lfd f4, 24(r3) (d_tiny_b)
        d_form(50, 5, 3, 32),               // lfd f5, 32(r3) (0.0)
        a_form(59, 6, 1, 0, 2, 25, false), // fmuls f6, f1, f2 (non-single f2 -> inline force_25bit!)
        a_form(59, 7, 1, 2, 1, 29, false), // fmadds f7, f1, f1, f2 (non-single f1 -> force_25bit!)
        a_form(59, 8, 3, 5, 4, 29, false), // fmadds f8, f3, f4, f5 (subnormal prod -> FTZ under NI=1!)
        psq_op(56, 9, 3, 0, 0, 0x40),      // psq_l f9, 0x40(r3), 0, 0 (SWAR + cvtps2pd)
        psq_op(56, 10, 3, 0, 0, 0x48),     // psq_l f10, 0x48(r3), 0, 0 (contains f32 subnormal!)
        a_form(4, 11, 9, 0, 1, 25, false), // ps_mul f11, f9, f1 (non-single f1 -> inline force_25bit!)
        a_form(4, 12, 9, 10, 2, 29, false), // ps_madd f12, f9, f2, f10
        a_form(4, 13, 9, 10, 1, 14, false), // ps_madds0 f13, f9, f1, f10
        a_form(4, 14, 9, 10, 2, 15, false), // ps_madds1 f14, f9, f2, f10
        // 2b. Exact 29-bit halfway-tie FMA cases (inline 2Sum stubs: error == 0, > 0, < 0, scalar & PS!)
        d_form(50, 15, 3, 0x28),               // lfd f15, 0x28(r3) (d_tie_a)
        d_form(50, 16, 3, 0x30),               // lfd f16, 0x30(r3) (d_tie_c = -10.0)
        d_form(50, 17, 3, 0x50),               // lfd f17, 0x50(r3) (1.0)
        d_form(50, 18, 3, 0x58),               // lfd f18, 0x58(r3) (1.0 + 2^-24)
        d_form(50, 19, 3, 0x60),               // lfd f19, 0x60(r3) (+2^-53)
        d_form(50, 20, 3, 0x68),               // lfd f20, 0x68(r3) (-2^-53)
        a_form(59, 21, 15, 5, 16, 29, false),  // fmadds f21, f15, f16, 0.0 (exact tie, error=0!)
        a_form(59, 22, 18, 19, 17, 29, false), // fmadds f22, f18, 1.0, +2^-53 (error > 0 tie!)
        a_form(59, 23, 18, 20, 17, 29, false), // fmadds f23, f18, 1.0, -2^-53 (error < 0 tie!)
        a_form(59, 24, 18, 19, 17, 28, false), // fmsubs f24, f18, 1.0, +2^-53 (SUB tie!)
        x_form(4, 26, 17, 17, 528, false),     // ps_merge00 f26, f17, f17 ({1.0, 1.0})
        x_form(4, 27, 19, 20, 528, false),     // ps_merge00 f27, f19, f20 ({+eps, -eps})
        x_form(4, 28, 18, 18, 528, false),     // ps_merge00 f28, f18, f18 ({tie, tie})
        a_form(4, 29, 28, 27, 26, 29, false), // ps_madd f29, f28, f26, f27 (both lanes tie, +eps/-eps!)
        a_form(4, 30, 28, 27, 26, 28, false), // ps_msub f30, f28, f26, f27 (SUB both lanes tie!)
        // 3. Path A `stfd` / `stfs` + zero-reconversion WGP `stfs` & `psq_st` (incl. f32 subnormal!)
        d_form(54, 6, 1, 16),       // stfd f6, 16(r1)
        d_form(54, 7, 1, 24),       // stfd f7, 24(r1) (Path A!)
        d_form(52, 10, 4, 0),       // stfs f10, 0(r4) -> WGP (preserves f32 subnormal!)
        d_form(52, 6, 4, 0),        // stfs f6, 0(r4)  -> WGP (Path A + preconverted Rdx!)
        d_form(52, 7, 4, 0),        // stfs f7, 0(r4)  -> WGP
        d_form(52, 8, 4, 0),        // stfs f8, 0(r4)  -> WGP
        psq_op(60, 10, 4, 0, 0, 0), // psq_st f10, 0(r4), 0, 0 -> WGP (FTZ f32 subnormal -> 0.0!)
        psq_op(60, 11, 4, 0, 0, 0), // psq_st f11, 0(r4), 0, 0 -> WGP (32 bytes total -> 1 burst!)
        // 4. Inline `sc` -> 0x0C00 -> `rfi` (0 interp steps!)
        sc_inst,
        // 5. `mtmsr r5` enables `EE=1` -> immediately delivers latched `DECREMENTER` (0x0900)!
        mtmsr_r5,
        d_form(14, 26, 26, 1), // addi r26, r26, 1 (runs after DEC handler `rfi`!)
        i_form(0, false, false), // b .
    ];
    bus.write_code(0x1000, &main_code);

    let mut ref_cpu = cpu.clone();
    let mut ref_bus = bus.clone();
    jit.run_checked(&mut cpu, &mut bus, 300).expect(
        "Round 3 masked async exc, inline sc/mtmsr, force_25bit, and fast stores must match",
    );
    ref_cpu.run_slice(&mut ref_bus, 300);

    assert_eq!(cpu.gpr[27], 1, "inline sc must invoke 0x0C00 and return via rfi");
    assert_eq!(cpu.gpr[28], 1, "mtmsr(EE=1) must unmask latched DECREMENTER and invoke 0x0900");
    assert_eq!(cpu.gpr[26], 1, "execution must resume after DECREMENTER rfi");
    assert_eq!(
        bus.wgp_bursts, ref_bus.wgp_bursts,
        "WGP bursts from stfs/psq_st must match bit-for-bit"
    );
    assert_eq!(bus.wgp_bursts.len(), 1, "32 bytes of WGP writes must emit 1 exact burst");
    // Only the single latched DECREMENTER delivery at `mtmsr(EE=1)` should step in interpreter!
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    assert!(
        jit.stats().interp_steps <= 2,
        "expected <= 2 interp_steps (latched DEC delivery only), got {}",
        jit.stats().interp_steps
    );
}

#[test]
fn locked_l1_fp_ps_fastmem_and_quantized_stubs_match_interpreter_without_poisoning() {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    use forge_jit_memory::{AliasProt, ArenaAlias, FastmemArena, FastmemControl, FastmemRegion};
    use gc_types::map::{LOCKED_L1_BASE, LOCKED_L1_SIZE, MEM1_SIZE};

    struct L1TestBus {
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        fastmem: Option<(FastmemRegion, FastmemRegion, FastmemControl)>,
        mem1_fallback: Vec<u8>,
        l1_fallback: Box<[u8; LOCKED_L1_SIZE]>,
        use_arena: bool,
    }
    impl L1TestBus {
        fn new(use_arena: bool) -> Self {
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            if use_arena {
                let aliases = [
                    ArenaAlias { guest_offset: 0x0000_0000, region_index: 0 },
                    ArenaAlias { guest_offset: 0x8000_0000, region_index: 0 },
                    ArenaAlias { guest_offset: 0xC000_0000, region_index: 0 },
                    ArenaAlias { guest_offset: LOCKED_L1_BASE, region_index: 1 },
                ];
                if let Ok(arena) = FastmemArena::new(&[MEM1_SIZE, LOCKED_L1_SIZE], &aliases) {
                    let (ctrl, mut regions) = arena.into_parts();
                    if let (Some(l1), Some(mem1)) = (regions.pop(), regions.pop()) {
                        let _ = ctrl.protect_region_aliases(1, 0, LOCKED_L1_SIZE, AliasProt::None);
                        return Self {
                            fastmem: Some((mem1, l1, ctrl)),
                            mem1_fallback: Vec::new(),
                            l1_fallback: Box::new([0; LOCKED_L1_SIZE]),
                            use_arena,
                        };
                    }
                }
            }
            Self {
                #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
                fastmem: None,
                mem1_fallback: vec![0; MEM1_SIZE],
                l1_fallback: Box::new([0; LOCKED_L1_SIZE]),
                use_arena,
            }
        }
        fn write_code(&mut self, phys: u32, words: &[u32]) {
            let mem = self.mem1_mut();
            for (i, &w) in words.iter().enumerate() {
                let off = (phys as usize) + i * 4;
                mem[off..off + 4].copy_from_slice(&w.to_be_bytes());
            }
        }
    }
    impl Clone for L1TestBus {
        fn clone(&self) -> Self {
            let mut copy = Self::new(self.use_arena);
            copy.mem1_mut().copy_from_slice(self.mem1());
            if let Some(src) = self.fastmem_locked_l1() {
                copy.fastmem_locked_l1_mut().expect("l1").copy_from_slice(src);
            } else {
                copy.l1_fallback.copy_from_slice(&*self.l1_fallback);
            }
            copy
        }
    }
    impl Bus for L1TestBus {
        fn read8(&mut self, addr: u32, _: Cycle) -> (u8, Cost) {
            (self.mem1().get(addr as usize).copied().unwrap_or(0), 0)
        }
        fn read16(&mut self, addr: u32, _: Cycle) -> (u16, Cost) {
            let m = self.mem1();
            let a = addr as usize;
            let v = if a + 2 <= m.len() { u16::from_be_bytes([m[a], m[a + 1]]) } else { 0 };
            (v, 0)
        }
        fn read32(&mut self, addr: u32, _: Cycle) -> (u32, Cost) {
            let m = self.mem1();
            let a = addr as usize;
            let v = if a + 4 <= m.len() {
                u32::from_be_bytes([m[a], m[a + 1], m[a + 2], m[a + 3]])
            } else {
                0
            };
            (v, 0)
        }
        fn read64(&mut self, addr: u32, now: Cycle) -> (u64, Cost) {
            let (hi, c0) = self.read32(addr, now);
            let (lo, c1) = self.read32(addr.wrapping_add(4), now);
            ((u64::from(hi) << 32) | u64::from(lo), c0 + c1)
        }
        fn write8(&mut self, addr: u32, val: u8, _: Cycle) -> Cost {
            if let Some(slot) = self.mem1_mut().get_mut(addr as usize) {
                *slot = val;
            }
            0
        }
        fn write16(&mut self, addr: u32, val: u16, _: Cycle) -> Cost {
            let m = self.mem1_mut();
            let a = addr as usize;
            if a + 2 <= m.len() {
                m[a..a + 2].copy_from_slice(&val.to_be_bytes());
            }
            0
        }
        fn write32(&mut self, addr: u32, val: u32, _: Cycle) -> Cost {
            let m = self.mem1_mut();
            let a = addr as usize;
            if a + 4 <= m.len() {
                m[a..a + 4].copy_from_slice(&val.to_be_bytes());
            }
            0
        }
        fn write64(&mut self, addr: u32, value: u64, now: Cycle) -> Cost {
            self.write32(addr, (value >> 32) as u32, now)
                + self.write32(addr.wrapping_add(4), value as u32, now)
        }
        fn mem1(&self) -> &[u8] {
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            if let Some((ref m, _, _)) = self.fastmem {
                return m;
            }
            &self.mem1_fallback
        }
        fn mem1_mut(&mut self) -> &mut [u8] {
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            if let Some((ref mut m, _, _)) = self.fastmem {
                return m;
            }
            &mut self.mem1_fallback
        }
        fn write_gather_pipe(&mut self, _: &[u8; 32], _: Cycle) {}
        fn external_irq_pending(&self) -> bool {
            false
        }
        fn fastmem_arena_base(&mut self) -> Option<*mut u8> {
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            if let Some((_, _, ref ctrl)) = self.fastmem {
                return Some(ctrl.arena_base());
            }
            None
        }
        fn fastmem_page_size(&self) -> usize {
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            if let Some((_, _, ref ctrl)) = self.fastmem {
                return ctrl.page_size();
            }
            4096
        }
        fn fastmem_protect_mem1_page(&self, phys_page_4k: usize, read_only: bool) {
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            if let Some((_, _, ref ctrl)) = self.fastmem {
                let prot = if read_only { AliasProt::ReadOnly } else { AliasProt::ReadWrite };
                let _ = ctrl.protect_region_aliases(0, phys_page_4k * 4096, 4096, prot);
            }
        }
        fn fastmem_locked_l1(&self) -> Option<&[u8]> {
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            if let Some((_, ref l1, _)) = self.fastmem {
                return Some(l1);
            }
            None
        }
        fn fastmem_locked_l1_mut(&mut self) -> Option<&mut [u8]> {
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            if let Some((_, ref mut l1, _)) = self.fastmem {
                return Some(l1);
            }
            None
        }
        fn fastmem_protect_locked_l1(&self, read_write: bool) {
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            if let Some((_, _, ref ctrl)) = self.fastmem {
                let prot = if read_write { AliasProt::ReadWrite } else { AliasProt::None };
                let _ = ctrl.protect_region_aliases(1, 0, LOCKED_L1_SIZE, prot);
            }
        }
    }

    let psq_op = |op: u32, fr: u32, ra: u32, w: u32, i: u32, disp: i16| -> u32 {
        (op << 26)
            | (fr << 21)
            | (ra << 16)
            | (w << 15)
            | (i << 12)
            | ((disp as u16) as u32 & 0xFFF)
    };
    let blr = x_form(19, 20, 0, 0, 16, false);

    // 1. Hardware fastmem + software fastmem: FP/PS + quantized u8/u16/i8/i16 on 0xE000_0000
    //    AND shared helper called with 0xE000_0000 first then MEM1 (no backpatch poisoning!).
    for use_arena in [true, false] {
        let mut bus = L1TestBus::new(use_arena);
        let mut cpu = Gekko::new();
        cpu.pc = 0x8000_1000;
        cpu.msr = msr_bits::IR | msr_bits::DR | msr_bits::FP;
        cpu.spr[spr::IBAT0U] = 0x8000_01FE;
        cpu.spr[spr::IBAT0L] = 0x0000_0002;
        cpu.spr[spr::DBAT0U] = 0x8000_01FE; // 16 MiB MEM1 cached at 0x8000_0000
        cpu.spr[spr::DBAT0L] = 0x0000_0002;
        cpu.spr[spr::DBAT2U] = 0x8100_00FE; // upper 8 MiB MEM1 cached at 0x8100_0000
        cpu.spr[spr::DBAT2L] = 0x0100_0002;
        cpu.spr[spr::DBAT1U] = 0xC000_01FE; // 16 MiB MEM1 uncached at 0xC000_0000
        cpu.spr[spr::DBAT1L] = 0x0000_002A;
        cpu.spr[spr::DBAT3U] = 0xC100_00FE; // upper 8 MiB MEM1 uncached at 0xC100_0000
        cpu.spr[spr::DBAT3L] = 0x0100_002A;
        cpu.spr[spr::HID4] = gc_cpu::regs::hid4_bits::SBE;
        cpu.spr[spr::DBAT5U] = 0xE000_0002; // 128 KiB Locked L1 at 0xE000_0000
        cpu.spr[spr::DBAT5L] = 0xE000_0002;
        cpu.rebuild_bats();
        cpu.spr[spr::HID2] = hid2_bits::LCE | hid2_bits::PSE | hid2_bits::LSQE;
        // GQR1: ld=u8 (type 4, scale 0), st=u8 (type 4, scale 0)
        cpu.spr[spr::GQR0 + 1] = (4 << 16) | 4;
        // GQR2: ld=u16 (type 5, scale 0), st=u16 (type 5, scale 0)
        cpu.spr[spr::GQR0 + 2] = (5 << 16) | 5;
        // GQR3: ld=i8 (type 6, scale 0), st=i8 (type 6, scale 0)
        cpu.spr[spr::GQR0 + 3] = (6 << 16) | 6;
        // GQR4: ld=i16 (type 7, scale 0), st=i16 (type 7, scale 0)
        cpu.spr[spr::GQR0 + 4] = (7 << 16) | 7;

        let l1_init = |buf: &mut [u8]| {
            buf[0x00..0x04].copy_from_slice(&1.5_f32.to_bits().to_be_bytes());
            buf[0x04..0x08].copy_from_slice(&(-2.25_f32).to_bits().to_be_bytes());
            buf[0x08..0x10].copy_from_slice(&std::f64::consts::PI.to_bits().to_be_bytes());
            buf[0x20..0x22].copy_from_slice(&[12, 200]); // u8 pair
            buf[0x24..0x26].copy_from_slice(&1000_u16.to_be_bytes());
            buf[0x26..0x28].copy_from_slice(&50000_u16.to_be_bytes());
            buf[0x28..0x2A].copy_from_slice(&[(-15_i8) as u8, 42]); // i8 pair
            buf[0x2C..0x2E].copy_from_slice(&(-1234_i16).to_be_bytes());
            buf[0x2E..0x30].copy_from_slice(&5678_i16.to_be_bytes());
        };
        if let Some(l1) = bus.fastmem_locked_l1_mut() {
            l1_init(l1);
        } else {
            l1_init(&mut *bus.l1_fallback);
        }
        l1_init(&mut *cpu.locked_l1);
        // Mirror test float pair in MEM1 at 0x8000_4000 for polymorphic shared-helper call.
        {
            let m = bus.mem1_mut();
            m[0x4000..0x4004].copy_from_slice(&7.5_f32.to_bits().to_be_bytes());
            m[0x4004..0x4008].copy_from_slice(&(-8.25_f32).to_bits().to_be_bytes());
        }

        // Helper at 0x8000_2000: `psq_l f10, 0(r3), 0, 0; psq_st f10, 0(r4), 0, 0; blr`
        bus.write_code(0x2000, &[psq_op(56, 10, 3, 0, 0, 0), psq_op(60, 10, 4, 0, 0, 0), blr]);
        let main_code = [
            // Shared helper called on Locked L1 first, then MEM1!
            i_form(0x1000, false, true), // bl 0x8000_2000 (r3=0xE000_0000, r4=0xE000_0040)
            d_form(52, 10, 4, 8),        // stfs f10, 8(r4)
            d_form(48, 11, 3, 0),        // lfs f11, 0(r3)
            d_form(50, 12, 3, 8),        // lfd f12, 8(r3)
            d_form(54, 12, 4, 16),       // stfd f12, 16(r4)
            // Quantized u8/u16/i8/i16 load + store on Locked L1!
            psq_op(56, 13, 3, 0, 1, 0x20), // psq_l u8 pair
            psq_op(60, 13, 4, 0, 1, 0x20), // psq_st u8 pair
            psq_op(56, 14, 3, 0, 2, 0x24), // psq_l u16 pair
            psq_op(60, 14, 4, 0, 2, 0x24), // psq_st u16 pair
            psq_op(56, 15, 3, 0, 3, 0x28), // psq_l i8 pair
            psq_op(60, 15, 4, 0, 3, 0x28), // psq_st i8 pair
            psq_op(56, 16, 3, 0, 4, 0x2C), // psq_l i16 pair
            psq_op(60, 16, 4, 0, 4, 0x2C), // psq_st i16 pair
            // Now call the exact same helper on MEM1 (r3=r5, r4=r6)!
            x_form(31, 5, 3, 5, 444, false), // mr r3, r5
            x_form(31, 6, 4, 6, 444, false), // mr r4, r6
            i_form(0x0FC4, false, true),     // bl 0x8000_2000
            i_form(0, false, false),         // b .
        ];
        bus.write_code(0x1000, &main_code);
        cpu.gpr[3] = 0xE000_0000;
        cpu.gpr[4] = 0xE000_0040;
        cpu.gpr[5] = 0x8000_4000;
        cpu.gpr[6] = 0x8000_4040;

        let mut ref_cpu = cpu.clone();
        let mut ref_bus = bus.clone();
        let mut jit = GekkoJit::new();
        jit.run_checked(&mut cpu, &mut bus, 200)
            .expect("Locked L1 FP/PS and quantized accesses must match interpreter");
        ref_cpu.run_slice(&mut ref_bus, 200);

        if let (Some(j_l1), Some(r_l1)) = (bus.fastmem_locked_l1(), ref_bus.fastmem_locked_l1()) {
            assert_eq!(j_l1, r_l1, "Locked L1 bytes diverged (use_arena={use_arena})");
        }
        assert_eq!(
            &bus.mem1()[0x4040..0x4048],
            &ref_bus.mem1()[0x4040..0x4048],
            "MEM1 bytes diverged after Locked L1 call (use_arena={use_arena})"
        );
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        assert_eq!(
            jit.stats().interp_steps,
            0,
            "expected 0 interp_steps for Locked L1 FP/PS + quantized (use_arena={use_arena}), got {}",
            jit.stats().interp_steps
        );
    }

    // 2. With HID2.LCE == 0, Region 1 stays AliasProt::None and 0xE000_0000 faults cleanly.
    let mut bus = L1TestBus::new(true);
    let mut cpu = Gekko::new();
    cpu.pc = 0x8000_1000;
    cpu.msr = msr_bits::IR | msr_bits::DR | msr_bits::FP;
    cpu.spr[spr::IBAT0U] = 0x8000_01FE;
    cpu.spr[spr::IBAT0L] = 0x0000_0002;
    cpu.spr[spr::DBAT0U] = 0x8000_01FE;
    cpu.spr[spr::DBAT0L] = 0x0000_0002;
    cpu.spr[spr::DBAT2U] = 0x8100_00FE;
    cpu.spr[spr::DBAT2L] = 0x0100_0002;
    cpu.spr[spr::DBAT1U] = 0xC000_01FE;
    cpu.spr[spr::DBAT1L] = 0x0000_002A;
    cpu.spr[spr::DBAT3U] = 0xC100_00FE;
    cpu.spr[spr::DBAT3L] = 0x0100_002A;
    cpu.spr[spr::HID4] = gc_cpu::regs::hid4_bits::SBE;
    cpu.spr[spr::DBAT5U] = 0xE000_0002;
    cpu.spr[spr::DBAT5L] = 0xE000_0002;
    cpu.rebuild_bats();
    cpu.spr[spr::HID2] = hid2_bits::PSE | hid2_bits::LSQE; // LCE == 0!
    cpu.gpr[3] = 0xE000_0000;
    bus.write_code(0x1000, &[psq_op(56, 1, 3, 0, 0, 0), i_form(0, false, false)]);
    let mut jit = GekkoJit::new();
    let _ = jit.run_slice(&mut cpu, &mut bus, 20);
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    assert!(
        jit.stats().interp_steps > 0,
        "HID2.LCE == 0 must not serve Locked L1 directly from fastmem"
    );
}

#[test]
fn paged_mmu_dtlb_and_targeted_tlbie_match_interpreter() {
    // Map virtual 0x7FC0_0000 -> physical 0x0010_0000 via SR7 + hashed PTE in MEM1,
    // run integer + FP loads/stores and `tlbie` remapping to physical 0x0010_1000,
    // and verify the JIT matches the interpreter bit-for-bit without wiping IBAT blocks.
    let mut bus = JitTestBus::new(0x0020_0000);
    let mut cpu = cpu_at(0x8000_1000);
    cpu.msr = msr_bits::IR | msr_bits::DR | msr_bits::FP;
    // Standard 24 MiB GameCube IBAT0/DBAT0 + 0xC000_0000 DBAT1.
    cpu.spr[spr::IBAT0U] = 0x8000_01FE;
    cpu.spr[spr::IBAT0L] = 0x0000_0002;
    cpu.spr[spr::DBAT0U] = 0x8000_01FE;
    cpu.spr[spr::DBAT0L] = 0x0000_0002;
    cpu.spr[spr::DBAT1U] = 0xC000_01FE;
    cpu.spr[spr::DBAT1L] = 0x0000_002A;
    cpu.rebuild_bats();

    // Configure SR7 (VSID = 7) and 64 KiB page table at physical 0x0002_0000 (`SDR1 = 0x0002_0000`).
    let vsid = 7u32;
    cpu.sr[7] = vsid;
    cpu.spr[spr::SDR1] = 0x0002_0000;
    cpu.update_sdr1();

    let ea = 0x7FC0_0000u32;
    let page_idx = (ea >> 12) & 0xFFFF;
    let api = (ea >> 22) & 0x3F;
    let hash = (vsid ^ page_idx) & 0x3FF; // 64 KiB HTAB -> 1024 PTEGs
    let pte_addr = 0x0002_0000 + (hash << 6);
    let pte0 = 0x8000_0000 | (vsid << 7) | api;
    let pte1_page_a = 0x0010_0000 | 0x182; // R=1, C=1, PP=10 (R/W)
    let pte1_page_b = 0x0010_1000 | 0x182;

    bus.write32(pte_addr, pte0, 0);
    bus.write32(pte_addr + 4, pte1_page_a, 0);
    bus.write32(0x0010_0000, 0xDEAD_BEEF, 0);
    bus.write32(0x0010_0004, 0x3F80_0000, 0); // 1.0f
    bus.write32(0x0010_1000, 0xCAFE_BABE, 0);
    bus.write32(0x0010_1004, 0x4000_0000, 0); // 2.0f

    // Program at 0x8000_1000:
    //   lwz r4, 0(r3)         # load from page A (populates dtlb_r)
    //   lwz r5, 0(r3)         # dtlb_r hit!
    //   lfs f1, 4(r3)         # FP dtlb_r hit!
    //   stw r4, 8(r3)         # store to page A (populates dtlb_w)
    //   stw r5, 12(r3)        # dtlb_w hit!
    //   stw r7, 4(r6)         # update PTE1 -> page B
    //   tlbie r3              # invalidate TLB set for 0x7FC0_0000 (must NOT clear IBAT blocks!)
    //   lwz r8, 0(r3)         # must now read 0xCAFE_BABE from page B!
    //   stw r8, 16(r3)        # must now write 0xCAFE_BABE to page B!
    //   b .
    cpu.gpr[3] = ea;
    cpu.gpr[6] = 0x8000_0000 | pte_addr;
    cpu.gpr[7] = pte1_page_b;
    let prog = [
        d_form(32, 4, 3, 0),
        d_form(32, 5, 3, 0),
        d_form(48, 1, 3, 4),
        d_form(36, 4, 3, 8),
        d_form(36, 5, 3, 12),
        d_form(36, 7, 6, 4),
        x_form(31, 0, 0, 3, 306, false), // tlbie r3
        d_form(32, 8, 3, 0),
        d_form(36, 8, 3, 16),
        i_form(0, false, false),
    ];
    bus.write_code(0x1000, &prog);

    let mut ref_cpu = cpu.clone();
    let mut ref_bus = bus.clone();
    ref_cpu.run_until(&mut ref_bus, 60);

    let mut jit = GekkoJit::new();
    let _ = jit.run_slice(&mut cpu, &mut bus, 60);

    assert_eq!(cpu.gpr[4], 0xDEAD_BEEF);
    assert_eq!(cpu.gpr[5], 0xDEAD_BEEF);
    assert_eq!(cpu.gpr[8], 0xCAFE_BABE);
    assert_eq!(cpu.gpr, ref_cpu.gpr, "GPR divergence on paged DTLB + tlbie");
    assert_eq!(cpu.fpr[1].ps0, ref_cpu.fpr[1].ps0);
    assert_eq!(bus.read32(0x0010_0008, 0).0, 0xDEAD_BEEF);
    assert_eq!(bus.read32(0x0010_000C, 0).0, 0xDEAD_BEEF);
    assert_eq!(bus.read32(0x0010_1010, 0).0, 0xCAFE_BABE);
    assert_eq!(bus.read32(0x0010_0010, 0).0, 0);
    // `tlbie` must NOT wipe the IBAT block at 0x8000_1000!
    #[cfg(target_arch = "x86_64")]
    assert!(
        jit.compiled_blocks() >= 1,
        "tlbie must preserve IBAT blocks instead of wiping entire JIT cache"
    );
}

#[test]
fn fctiw_mffs_mtfsfi_and_paged_psq_match_interpreter() {
    let mut bus = JitTestBus::new(0x0020_0000);
    let mut cpu = cpu_at(0x8000_1000);
    cpu.msr = msr_bits::FP | msr_bits::IR | msr_bits::DR;
    cpu.spr[spr::HID2] = hid2_bits::PSE | hid2_bits::LSQE;
    cpu.spr[spr::IBAT0U] = 0x8000_01FE;
    cpu.spr[spr::IBAT0L] = 0x0000_0002;
    cpu.spr[spr::DBAT0U] = 0x8000_01FE;
    cpu.spr[spr::DBAT0L] = 0x0000_0002;
    cpu.spr[spr::DBAT1U] = 0xC000_01FE;
    cpu.spr[spr::DBAT1L] = 0x0000_002A;
    cpu.rebuild_bats();

    // Paged SR7 mapping: 0x7FC0_0000 -> phys 0x0010_0000 (R/W)
    let vsid = 7u32;
    cpu.sr[7] = vsid;
    cpu.spr[spr::SDR1] = 0x0002_0000;
    cpu.update_sdr1();
    let ea = 0x7FC0_0000u32;
    let page_idx = (ea >> 12) & 0xFFFF;
    let api = (ea >> 22) & 0x3F;
    let hash = (vsid ^ page_idx) & 0x3FF;
    let pte_addr = 0x0002_0000 + (hash << 6);
    bus.write32(pte_addr, 0x8000_0000 | (vsid << 7) | api, 0);
    bus.write32(pte_addr + 4, 0x0010_0000 | 0x182, 0);

    // GQR0 = float32, GQR1 = i16 load/store (scale 0)
    cpu.spr[spr::GQR0] = 0;
    cpu.spr[spr::GQR0 + 1] = (7 << 16) | 7;
    cpu.gpr[3] = ea;
    cpu.fpr[1].ps0 = 3.75_f64.to_bits();
    cpu.fpr[1].ps1 = (-2.5_f64).to_bits();
    cpu.fpr[2].ps0 = 3.25_f64.to_bits();
    cpu.fpr[2].ps1 = 1.0_f64.to_bits();
    cpu.fpr[3].ps0 = (-0.25_f64).to_bits();
    cpu.fpr[3].ps1 = 5.0_f64.to_bits();
    cpu.fpr[4].ps0 = 42.0_f64.to_bits();
    cpu.fpr[4].ps1 = 9.0_f64.to_bits();
    cpu.fpr[5].ps0 = 12.5_f64.to_bits();
    cpu.fpr[5].ps1 = (-6.25_f64).to_bits();

    let mtfsfi =
        |crfd: u32, imm: u32| -> u32 { (63 << 26) | (crfd << 23) | (imm << 12) | (134 << 1) };
    let psq_d = |op: u32, fr: u32, ra: u32, w: u32, gqr: u32, disp: i16| -> u32 {
        (op << 26) | (fr << 21) | (ra << 16) | (w << 15) | (gqr << 12) | ((disp as u32) & 0xFFF)
    };

    let prog = [
        // fctiw cases + mffs readback + mtfsfi field 4 & field 7 (no-op RN=0)
        x_form(63, 10, 0, 1, 14, false), // fctiw f10, f1 (+3.75 -> 4, FR=1, FI=1)
        x_form(63, 11, 0, 0, 583, false), // mffs f11
        x_form(63, 12, 0, 2, 14, false), // fctiw f12, f2 (+3.25 -> 3, FR=0, FI=1)
        x_form(63, 13, 0, 0, 583, false), // mffs f13
        x_form(63, 14, 0, 3, 14, false), // fctiw f14, f3 (-0.25 -> -0 -> 0xFFF8_0001_0000_0000)
        x_form(63, 15, 0, 4, 14, false), // fctiw f15, f4 (42.0 -> 42, exact)
        mtfsfi(4, 0xA),                  // mtfsfi 4, 0xA (FPRF nibble)
        mtfsfi(7, 0x0),                  // mtfsfi 7, 0x0 (unchanged RN/NI/XE fast path)
        x_form(63, 16, 0, 0, 583, false), // mffs f16
        // Paged 0x7FC0_0000 psq_st / psq_l (Type 0 f32 + Type 7 i16)
        psq_d(60, 5, 3, 0, 0, 0x00), // psq_st f5, 0x00(r3), 0, gqr0 (f32)
        psq_d(56, 17, 3, 0, 0, 0x00), // psq_l  f17, 0x00(r3), 0, gqr0 (f32)
        psq_d(60, 4, 3, 0, 1, 0x10), // psq_st f4, 0x10(r3), 0, gqr1 (i16)
        psq_d(56, 18, 3, 0, 1, 0x10), // psq_l  f18, 0x10(r3), 0, gqr1 (i16)
        i_form(0, false, false),
    ];
    bus.write_code(0x1000, &prog);
    cpu.pc = 0x8000_1000;

    let mut jit = GekkoJit::new();
    jit.run_checked(&mut cpu, &mut bus, 120)
        .expect("fctiw, mffs, mtfsfi, and paged psq_l/psq_st must match interpreter bit-for-bit");
    assert_eq!(cpu.fpr[10].ps0, 0xFFF8_0000_0000_0004);
    assert_eq!(cpu.fpr[12].ps0, 0xFFF8_0000_0000_0003);
    assert_eq!(cpu.fpr[14].ps0, 0xFFF8_0001_0000_0000);
    assert_eq!(cpu.fpr[15].ps0, 0xFFF8_0000_0000_002A);
    assert_eq!(cpu.fpr[17].ps0_f64(), 12.5);
    assert_eq!(cpu.fpr[17].ps1_f64(), -6.25);
    assert_eq!(cpu.fpr[18].ps0_f64(), 42.0);
    assert_eq!(cpu.fpr[18].ps1_f64(), 9.0);
}

#[test]
fn differential_mtfsfi_fctiw_all_rn_and_mtfsf_match_interpreter() {
    let mut cpu = Gekko::new();
    let mut bus = JitTestBus::new(0x0040_0000);
    cpu.msr = msr_bits::FP | msr_bits::IR | msr_bits::DR;
    cpu.spr[spr::IBAT0U] = 0x8000_01FE;
    cpu.spr[spr::IBAT0L] = 0x0000_0002;
    cpu.spr[spr::DBAT0U] = 0x8000_01FE;
    cpu.spr[spr::DBAT0L] = 0x0000_0002;
    cpu.spr[spr::DBAT1U] = 0xC000_01FE;
    cpu.spr[spr::DBAT1L] = 0x0000_002A;
    cpu.rebuild_bats();

    cpu.fpr[1].ps0 = 3.25_f64.to_bits();
    cpu.fpr[2].ps0 = (-3.25_f64).to_bits();
    cpu.fpr[3].ps0 = (-0.25_f64).to_bits();
    cpu.fpr[4].ps0 = (-0.0_f64).to_bits();
    cpu.fpr[5].ps0 = 7.0_f64.to_bits();

    let mtfsfi =
        |crfd: u32, imm: u32| -> u32 { (63 << 26) | (crfd << 23) | (imm << 12) | (134 << 1) };
    let mtfsf = |fm: u32, fb: u32| -> u32 { (63 << 26) | (fm << 17) | (fb << 11) | (711 << 1) };

    let prog = [
        // Save FPSCR in f20, switch to floor (RN=3), test positive/negative/exact/-0.0
        x_form(63, 20, 0, 0, 583, false), // mffs f20
        mtfsfi(7, 3),                     // mtfsfi 7, 3 (floor / -Inf)
        x_form(63, 10, 0, 1, 14, false),  // fctiw f10, f1 (floor(3.25) = 3)
        x_form(63, 11, 0, 2, 14, false),  // fctiw f11, f2 (floor(-3.25) = -4, FR=1)
        x_form(63, 12, 0, 4, 14, false),  // fctiw f12, f4 (floor(-0.0) = -0, exact)
        x_form(63, 13, 0, 5, 14, false),  // fctiw f13, f5 (floor(7.0) = 7, exact)
        // Switch to ceil (RN=2)
        mtfsfi(7, 2),                    // mtfsfi 7, 2 (ceil / +Inf)
        x_form(63, 14, 0, 1, 14, false), // fctiw f14, f1 (ceil(3.25) = 4, FR=1)
        x_form(63, 15, 0, 3, 14, false), // fctiw f15, f3 (ceil(-0.25) = -0, FR=0)
        // Switch to trunc (RN=1)
        mtfsfi(7, 1),                    // mtfsfi 7, 1 (trunc)
        x_form(63, 16, 0, 2, 14, false), // fctiw f16, f2 (trunc(-3.25) = -3, FR=0)
        // Restore FPSCR via mtfsf 0xFF, f20 -> back to RN=0!
        mtfsf(0xFF, 20),
        // Subsequent fadd should run in fast RN=0 mode seamlessly
        (63 << 26) | (17 << 21) | (1 << 16) | (5 << 11) | (21 << 1), // fadd f17, f1, f5
        i_form(0, false, false),
    ];
    bus.write_code(0x1000, &prog);
    cpu.pc = 0x8000_1000;

    let mut jit = GekkoJit::new();
    jit.run_checked(&mut cpu, &mut bus, 120)
        .expect("mtfsfi, all-RN fctiw, and mtfsf must match interpreter bit-for-bit");
    assert_eq!(cpu.fpr[10].ps0, 0xFFF8_0000_0000_0003);
    assert_eq!(cpu.fpr[11].ps0, 0xFFF8_0000_FFFF_FFFC);
    assert_eq!(cpu.fpr[12].ps0, 0xFFF8_0001_0000_0000);
    assert_eq!(cpu.fpr[13].ps0, 0xFFF8_0000_0000_0007);
    assert_eq!(cpu.fpr[14].ps0, 0xFFF8_0000_0000_0004);
    assert_eq!(cpu.fpr[15].ps0, 0xFFF8_0001_0000_0000);
    assert_eq!(cpu.fpr[16].ps0, 0xFFF8_0000_FFFF_FFFD);
    assert_eq!(cpu.fpr[17].ps0_f64(), 10.25);

    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("sse4.1") {
        assert_eq!(
            jit.stats().interp_steps,
            0,
            "mffs/mtfsfi/fctiw/mtfsf sequence must execute with zero interpreter fallbacks"
        );
    }
}

#[test]
fn differential_paged_stmw_lmw_l1_dma_and_frsqrte_specials_match_interpreter() {
    let mut cpu = Gekko::new();
    let mut bus = JitTestBus::new(0x0040_0000);
    cpu.msr = msr_bits::FP | msr_bits::IR | msr_bits::DR;
    cpu.spr[spr::HID2] = gc_cpu::regs::hid2_bits::LCE;
    cpu.spr[spr::IBAT0U] = 0x8000_01FE;
    cpu.spr[spr::IBAT0L] = 0x0000_0002;
    cpu.spr[spr::DBAT0U] = 0x8000_01FE;
    cpu.spr[spr::DBAT0L] = 0x0000_0002;
    cpu.spr[spr::DBAT2U] = 0xE000_0002;
    cpu.spr[spr::DBAT2L] = 0xE000_0002;
    cpu.rebuild_bats();

    // Map 0x7FC0_0000 -> phys 0x0010_0000 (R/W) via SR7 + SDR1 page table.
    let vsid = 7u32;
    cpu.sr[7] = vsid;
    cpu.spr[spr::SDR1] = 0x0002_0000;
    cpu.update_sdr1();
    let ea = 0x7FC0_0000u32;
    let page_idx = (ea >> 12) & 0xFFFF;
    let api = (ea >> 22) & 0x3F;
    let hash = (vsid ^ page_idx) & 0x3FF;
    let pte_addr = 0x0002_0000 + (hash << 6);
    bus.write32(pte_addr, 0x8000_0000 | (vsid << 7) | api, 0);
    bus.write32(pte_addr + 4, 0x0010_0000 | 0x182, 0);

    // Seed MEM1 source block at 0x0012_0000 for L1 DMA round-trip.
    for i in 0..8u32 {
        bus.write32(0x0012_0000 + i * 4, 0x1122_3300 + i, 0);
    }

    cpu.gpr[3] = ea;
    cpu.gpr[4] = 0x0012_0000; // DMA_U: mem_addr=0x0012_0000, len_u=0
    cpu.gpr[5] = 0xE000_0000 | (1 << 4) | (1 << 2) | (1 << 1); // DMA_L: lc=0, load_to_lc=1, 1 block (32B), trigger=1
    cpu.gpr[6] = 0x0012_0100; // DMA_U dest=0x0012_0100
    cpu.gpr[7] = 0xE000_0000 | (1 << 2) | (1 << 1); // DMA_L: lc=0, store_to_mem, 1 block, trigger=1
    cpu.gpr[28] = 0xDEAD_0028;
    cpu.gpr[29] = 0xDEAD_0029;
    cpu.gpr[30] = 0xDEAD_0030;
    cpu.gpr[31] = 0xDEAD_0031;
    cpu.fpr[1].ps0 = 0.0_f64.to_bits();
    cpu.fpr[2].ps0 = (-0.0_f64).to_bits();
    cpu.fpr[3].ps0 = f64::INFINITY.to_bits();
    cpu.fpr[4].ps0 = 4.0_f64.to_bits();

    let mtspr = |spr_idx: u32, rs: u32| -> u32 {
        let enc = ((spr_idx & 0x1F) << 5) | ((spr_idx >> 5) & 0x1F);
        (31 << 26) | (rs << 21) | (enc << 11) | (467 << 1)
    };
    let frsqrte = |fd: u32, fb: u32| -> u32 { (63 << 26) | (fd << 21) | (fb << 11) | (26 << 1) };

    let prog = [
        // Warm dtlb_r & dtlb_w on 0x7FC0_0000 then exercise paged stmw/lmw!
        d_form(36, 28, 3, 0),    // stw r28, 0(r3)
        d_form(47, 28, 3, 0x40), // stmw r28, 0x40(r3)
        d_form(14, 28, 0, 0),    // li r28, 0
        d_form(14, 29, 0, 0),    // li r29, 0
        d_form(14, 30, 0, 0),    // li r30, 0
        d_form(14, 31, 0, 0),    // li r31, 0
        d_form(46, 28, 3, 0x40), // lmw r28, 0x40(r3)
        // Inline mtspr DMA_L: MEM1 -> L1, then L1 -> MEM1!
        mtspr(spr::DMAU as u32, 4),
        mtspr(spr::DMAL as u32, 5),
        mtspr(spr::DMAU as u32, 6),
        mtspr(spr::DMAL as u32, 7),
        // Inline frsqrte on +0.0, -0.0, +Inf, and normal 4.0
        frsqrte(10, 1),
        frsqrte(11, 2),
        frsqrte(12, 3),
        frsqrte(13, 4),
        i_form(0, false, false),
    ];
    bus.write_code(0x1000, &prog);
    cpu.pc = 0x8000_1000;

    let mut jit = GekkoJit::new();
    jit.run_checked(&mut cpu, &mut bus, 120)
        .expect("paged stmw/lmw, inline DMA_L, and frsqrte specials must match interpreter");
    assert_eq!(cpu.gpr[28], 0xDEAD_0028);
    assert_eq!(cpu.gpr[31], 0xDEAD_0031);
    assert_eq!(bus.read32(0x0012_0100, 0).0, 0x1122_3300);
    assert_eq!(bus.read32(0x0012_011C, 0).0, 0x1122_3307);
    assert!(cpu.fpr[10].ps0_f64().is_infinite() && cpu.fpr[10].ps0_f64().is_sign_positive());
    assert!(cpu.fpr[11].ps0_f64().is_infinite() && cpu.fpr[11].ps0_f64().is_sign_negative());
    assert_eq!(cpu.fpr[12].ps0, 0);
}

#[test]
fn differential_cross_page_and_mixed_page_bat_stmw_match_interpreter() {
    let mut bus = JitTestBus::new(0x0040_0000);
    let mut cpu = Gekko::new();
    cpu.msr = msr_bits::IR | msr_bits::DR | msr_bits::FP;
    cpu.spr[spr::IBAT0U] = 0x8000_01FE;
    cpu.spr[spr::IBAT0L] = 0x0000_0002;
    cpu.spr[spr::DBAT0U] = 0x8000_01FE;
    cpu.spr[spr::DBAT0L] = 0x0000_0002;
    cpu.spr[spr::DBAT1U] = 0xC000_01FE;
    cpu.spr[spr::DBAT1L] = 0x0000_002A;
    cpu.rebuild_bats();

    // r3 = 0x8010_1000 (cross-page boundary at -8(r3) = 0x8010_0FF8..0x8010_1008)
    // r4 = 0x8000_1800 (same 4 KiB page as compiled code at 0x8000_1000, clean word_bitmap!)
    cpu.gpr[3] = 0x8010_1000;
    cpu.gpr[4] = 0x8000_1800;
    cpu.gpr[28] = 0xCAFE_0028;
    cpu.gpr[29] = 0xCAFE_0029;
    cpu.gpr[30] = 0xCAFE_0030;
    cpu.gpr[31] = 0xCAFE_0031;

    let prog = [
        d_form(47, 28, 3, (-8i16) as u16), // stmw r28, -8(r3) across 4 KiB boundary
        d_form(47, 28, 4, 0),              // stmw r28, 0(r4) on mixed code+data 4 KiB page
        d_form(14, 28, 0, 0),
        d_form(14, 29, 0, 0),
        d_form(14, 30, 0, 0),
        d_form(14, 31, 0, 0),
        d_form(46, 28, 3, (-8i16) as u16), // lmw r28, -8(r3)
        i_form(0, false, false),
    ];
    bus.write_code(0x1000, &prog);
    cpu.pc = 0x8000_1000;

    let mut jit = GekkoJit::new();
    jit.run_checked(&mut cpu, &mut bus, 80)
        .expect("cross-page and mixed-page BAT stmw must match interpreter");
    assert_eq!(cpu.gpr[28], 0xCAFE_0028);
    assert_eq!(cpu.gpr[29], 0xCAFE_0029);
    assert_eq!(cpu.gpr[30], 0xCAFE_0030);
    assert_eq!(cpu.gpr[31], 0xCAFE_0031);
    assert_eq!(bus.read32(0x0010_0FF8, 0).0, 0xCAFE_0028);
    assert_eq!(bus.read32(0x0010_1004, 0).0, 0xCAFE_0031);
    assert_eq!(bus.read32(0x0000_1800, 0).0, 0xCAFE_0028);
    assert_eq!(bus.read32(0x0000_180C, 0).0, 0xCAFE_0031);
    assert_eq!(jit.stats().interp_steps, 0, "cross-page and mixed-page BAT stmw must stay native");
}
