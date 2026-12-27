//! Native host execution & differential equivalence tests for `gc-jit` vs `gc-cpu`.

use gc_cpu::Gekko;
use gc_cpu::regs::{hid2_bits, msr_bits, spr};
use gc_types::{Bus, Cost, Cycle};

use crate::GekkoJit;
use crate::a64::Asm64;
use crate::backend_a64::{compile_block_a64, emit_a64_trampolines};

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
    // Tiny 2 x 64 KiB ring cache so compiling ~120 blocks forces multiple partition evictions.
    let mut jit = GekkoJit::with_partitions(2, 64 * 1024);
    let mut bus = JitTestBus::new(0x40000);
    let mut cpu = cpu_at(0x1000);

    // Emit 200 distinct 32-instruction blocks chained sequentially, then loop back to block 0 once.
    const NUM_BLOCKS: u32 = 200;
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

    jit.run_checked(&mut cpu, &mut bus, 10_000)
        .expect("ring partition eviction must stay 100% bit-exact");
    assert_eq!(cpu.gpr[3], NUM_BLOCKS * 31);
    assert!(jit.stats().parts_evicted >= 1, "expected at least one ring partition eviction");
    assert!(jit.stats().blocks_evicted >= 1);
}

#[test]
fn aarch64_neon_emitter_encodes_alu_paired_singles_and_branch_links() {
    let (tramp, exit_off, dispatch_off, uncomp_off) = emit_a64_trampolines();
    assert!(!tramp.is_empty());
    assert_eq!(tramp.len() & 3, 0);
    assert!(exit_off > 0 && exit_off < dispatch_off);
    assert!(dispatch_off < uncomp_off && uncomp_off < tramp.len());
    // Exit trampoline ends right before `dispatch_off` with `ret` (0xD65F_03C0).
    let ret_word = u32::from_le_bytes(tramp[dispatch_off - 4..dispatch_off].try_into().unwrap());
    assert_eq!(ret_word, 0xD65F_03C0);

    // Verify dynamic `b.cc` patching for both 16-bit (`movz` only) and 32-bit (`movz` + `movk`)
    // branch targets, plus `slw`/`srw` bit-5 zero masking (`tst w1, #0x20` + `csel w0, wzr, w0, ne`).
    for start_pc in [0x0000_1000u32, 0x8000_1000u32] {
        let insts = [
            d_form(14, 1, 0, 42),            // addi r1, 0, 42
            x_form(31, 1, 2, 3, 24, false),  // slw r2, r1, r3
            x_form(31, 1, 4, 3, 536, false), // srw r4, r1, r3
            x_form(4, 2, 1, 3, 528, false),  // ps_merge00 f2, f1, f3 (NEON trn1.2d)
            x_form(4, 4, 0, 2, 40, false),   // ps_neg f4, f2 (NEON fneg.2d)
            i_form(0x20, false, false),      // b +0x20 (patchable b rel26)
        ];
        let compiled = compile_block_a64(start_pc, &insts, true, true, true).expect("a64 block");
        assert_eq!(compiled.insn_count, 6);
        assert_eq!(compiled.code.len(), compiled.words.len() * 4);
        assert_eq!(compiled.branch_patches.len(), 1);
        let (patch_byte_off, fallback_byte_off, target_pc) = compiled.branch_patches[0];
        assert_eq!(target_pc, start_pc + 0x34);
        assert_eq!(fallback_byte_off, patch_byte_off + 4);

        let patch_word = patch_byte_off / 4;
        // Patch slot must initially be `b +1` (`0x1400_0001`) into the uncompiled exit right after.
        assert_eq!(compiled.words[patch_word], 0x1400_0001);

        // Locate the `b.cc` before `patch_word` and verify its signed 19-bit displacement lands
        // directly on `patch_word` for both 16-bit and 32-bit targets.
        let b_cc_idx = compiled
            .words
            .iter()
            .position(|&w| (w & 0xFF00_001F) == 0x5400_0003)
            .expect("expected b.cc limit guard");
        let raw_imm19 = ((compiled.words[b_cc_idx] >> 5) & 0x7FFFF) as i32;
        let imm19 = (raw_imm19 << 13) >> 13;
        assert_eq!((b_cc_idx as i32 + imm19) as usize, patch_word);

        // Verify both `slw` and `srw` emit `tst w1, #0x20` (`0x721B_003F`) followed by
        // `csel w0, wzr, w0, ne` (`0x1A80_13E0`) so shifts with `(rB & 0x20) != 0` yield 0.
        let tst_count = compiled.words.iter().filter(|&&w| w == 0x721B_003F).count();
        let csel_count = compiled.words.iter().filter(|&&w| w == 0x1A80_13E0).count();
        assert_eq!(tst_count, 2);
        assert_eq!(csel_count, 2);
    }

    // Verify `b rel26` patch encoding round-trips exact +/- offset.
    let encoded = Asm64::encode_b_rel26(0x1000, 0x1020).expect("valid rel26");
    assert_eq!(encoded, 0x1400_0008); // +8 words = +32 bytes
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

    // Run 100,000 cycles: must fast-forward in O(1) and match interpreter cycle-for-cycle!
    jit.run_checked(&mut cpu, &mut bus, 100_000).expect("poll loop must match cycle-exact");
    assert_eq!(cpu.pc, 0x1000);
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
