//! Comprehensive unit tests for `gc-dsp`: ROM checksums, Macronix DSP LLE,
//! GameCube DSP HLE (ROM/INIT/Zelda/AX/CARD/GBA), ARAM DMA, Audio DMA, AI,
//! StreamADPCM, `Timed` lazy catch-up equivalence, and `forge_state` round-trip.

use forge_state::StateIo;
use gc_types::{
    AUDIO_32KHZ, AUDIO_48KHZ, DmaMemory, DspInterface, DspMode, NEVER, lazy_matches_stepped,
};

use crate::adpcm::{ONE_BLOCK_SIZE, SAMPLES_PER_BLOCK, StreamAdpcmDecoder};
use crate::ai::{
    AI_CONTROL, AI_INTERRUPT_TIMING, AI_SAMPLE_COUNTER, AI_VOLUME, AICR_AIDFR, AICR_AIINT,
    AICR_AIINTMSK, AICR_AISFR, AICR_PSTAT, AudioInterface,
};
use crate::hle::{
    DSP_DONE, DSP_FRAME_END, DSP_INIT, DSP_RESUME, DSP_SYNC, DSP_YIELD, MAIL_CONTINUE,
    MAIL_NEW_UCODE, UCodeKind,
};
use crate::lle::{
    CR_EXTERNAL_INT, CR_HALT, CR_INIT, CR_INIT_CODE, DSP_RESET_VECTOR, DspLle, IFX_ACCAH,
    IFX_ACCAL, IFX_ACDRAW, IFX_ACDSAMP, IFX_ACEAH, IFX_ACEAL, IFX_ACSAH, IFX_ACSAL, IFX_COEF_A1_0,
    IFX_FORMAT, IFX_PRED_SCALE, IFX_YN1, IFX_YN2, SR_40_MODE_BIT, SR_ARITH_ZERO, SR_CARRY,
    SR_EXT_INT_ENABLE, SR_INT_ENABLE, SR_MUL_MODIFY, SR_MUL_UNSIGNED, SR_OVER_S32, SR_SIGN,
};
use crate::roms::{
    DSP_COEF_BYTES, DSP_IROM_BYTES, FREE_DSP_COEF_V04_ADLER32, FREE_DSP_IROM_V04_ADLER32,
    adler32_swapped_u16, adler32_u16_le, hash_ector, load_coef, load_irom,
};
use crate::{
    AR_DMA_ARADDR_H, AR_DMA_ARADDR_L, AR_DMA_CNT_H, AR_DMA_CNT_L, AR_DMA_MMADDR_H, AR_DMA_MMADDR_L,
    AR_INFO, AR_MODE, AR_REFRESH, AUDIO_DMA_BLOCKS_LEFT, AUDIO_DMA_CONTROL_LEN, AUDIO_DMA_START_HI,
    AUDIO_DMA_START_LO, DSP_CONTROL, DSP_CTRL_DMA_STATE, DSP_MAIL_FROM_DSP_HI,
    DSP_MAIL_FROM_DSP_LO, DSP_MAIL_TO_DSP_HI, DSP_MAIL_TO_DSP_LO, Dsp, INT_AID, INT_AID_MASK,
    INT_ARAM, INT_ARAM_MASK, INT_DSP, INT_DSP_MASK,
};

/// Simple backed MEM1 + ARAM test fixture implementing [`DmaMemory`].
struct TestMem {
    mem1: Vec<u8>,
    aram: Vec<u8>,
}

impl TestMem {
    fn new() -> Self {
        Self { mem1: vec![0u8; 256 * 1024], aram: vec![0u8; 256 * 1024] }
    }

    fn write_be_u16(&mut self, addr: usize, val: u16) {
        self.mem1[addr..addr + 2].copy_from_slice(&val.to_be_bytes());
    }

    fn write_be_u32(&mut self, addr: usize, val: u32) {
        self.mem1[addr..addr + 4].copy_from_slice(&val.to_be_bytes());
    }

    fn read_be_u16(&self, addr: usize) -> u16 {
        u16::from_be_bytes([self.mem1[addr], self.mem1[addr + 1]])
    }

    fn read_be_u32(&self, addr: usize) -> u32 {
        u32::from_be_bytes([
            self.mem1[addr],
            self.mem1[addr + 1],
            self.mem1[addr + 2],
            self.mem1[addr + 3],
        ])
    }

    fn write_aram_be_u16(&mut self, addr: usize, val: u16) {
        self.aram[addr..addr + 2].copy_from_slice(&val.to_be_bytes());
    }
}

impl DmaMemory for TestMem {
    fn read_mem1(&self, addr: u32, dst: &mut [u8]) {
        let base = (addr as usize) % self.mem1.len();
        for (i, b) in dst.iter_mut().enumerate() {
            *b = self.mem1[(base + i) % self.mem1.len()];
        }
    }

    fn write_mem1(&mut self, addr: u32, src: &[u8]) {
        let base = (addr as usize) % self.mem1.len();
        for (i, &b) in src.iter().enumerate() {
            let idx = (base + i) % self.mem1.len();
            self.mem1[idx] = b;
        }
    }

    fn read_aram(&self, addr: u32, dst: &mut [u8]) {
        let base = (addr as usize) % self.aram.len();
        for (i, b) in dst.iter_mut().enumerate() {
            *b = self.aram[(base + i) % self.aram.len()];
        }
    }

    fn write_aram(&mut self, addr: u32, src: &[u8]) {
        let base = (addr as usize) % self.aram.len();
        for (i, &b) in src.iter().enumerate() {
            let idx = (base + i) % self.aram.len();
            self.aram[idx] = b;
        }
    }
}

/// Constructs a 32-byte payload whose `HashEctor` equals `target_crc`.
fn make_ucode_with_ector_crc(target_crc: u32) -> [u8; 32] {
    // In a 32-byte buffer, byte at index `idx` (0..32) is rotated left by `3 * (32 - idx) mod 32`:
    //   idx =  0 => 3*32 % 32 =  0
    //   idx =  8 => 3*24 % 32 =  8
    //   idx = 16 => 3*16 % 32 = 16
    //   idx = 24 => 3*8  % 32 = 24
    let mut buf = [0u8; 32];
    buf[0] = (target_crc & 0xff) as u8;
    buf[8] = ((target_crc >> 8) & 0xff) as u8;
    buf[16] = ((target_crc >> 16) & 0xff) as u8;
    buf[24] = ((target_crc >> 24) & 0xff) as u8;
    debug_assert_eq!(hash_ector(&buf), target_crc);
    buf
}

fn send_mail(dsp: &mut Dsp, mail: u32, now: u64, mem: &mut TestMem) {
    dsp.write_mmio16(DSP_MAIL_TO_DSP_HI, (mail >> 16) as u16, now, mem);
    dsp.write_mmio16(DSP_MAIL_TO_DSP_LO, (mail & 0xffff) as u16, now, mem);
}

fn recv_mail(dsp: &mut Dsp, now: u64) -> u32 {
    let hi = dsp.read_mmio16(DSP_MAIL_FROM_DSP_HI, now);
    let lo = dsp.read_mmio16(DSP_MAIL_FROM_DSP_LO, now);
    (u32::from(hi) << 16) | u32::from(lo)
}

#[test]
fn embedded_free_dsp_roms_match_v04_adler32_checksums() {
    assert_eq!(DSP_IROM_BYTES.len(), 8_192);
    assert_eq!(DSP_COEF_BYTES.len(), 4_096);
    assert_eq!(adler32_swapped_u16(DSP_IROM_BYTES), FREE_DSP_IROM_V04_ADLER32);
    assert_eq!(adler32_swapped_u16(DSP_COEF_BYTES), FREE_DSP_COEF_V04_ADLER32);

    let irom = load_irom();
    let coef = load_coef();
    assert_eq!(adler32_u16_le(&*irom), FREE_DSP_IROM_V04_ADLER32);
    assert_eq!(adler32_u16_le(&*coef), FREE_DSP_COEF_V04_ADLER32);
}

#[test]
fn default_mode_is_lle_and_idle_returns_never() {
    let dsp = Dsp::default();
    assert_eq!(dsp.mode, DspMode::Lle);
    assert_eq!(dsp.next_event(), NEVER);
    assert!(!dsp.irq_pending());
    assert!(!dsp.ai_irq_pending());
}

#[test]
fn lle_free_dsp_rom_boots_uploads_iram_via_mail_and_triggers_dirq() {
    let mut mem = TestMem::new();
    let mut dsp = Dsp::new(DspMode::Lle);

    // Place a small custom DSP program at physical MEM1 `0x0000_2000` (10 words = 20 bytes):
    //   0x0000: LRI $AC0.M, #0x1234    (0x009e, 0x1234)
    //   0x0002: ADDI $AC0, #0x0010     (0x0200, 0x0010) -> AC0.M = 0x1244
    //   0x0004: SR @DMBH, $AC0.M       (0x00fe, 0xfffc)
    //   0x0006: SI @DMBL, #0x5678      (0x16fd, 0x5678)
    //   0x0008: SI @DIRQ, #0x0001      (0x16fb, 0x0001)
    //   0x000a: HALT                   (0x0021)
    let prog: [u16; 11] = [
        0x009e, 0x1234, // LRI $ACM0, #0x1234
        0x0200, 0x0010, // ADDI $AC0, #0x0010
        0x00fe, 0xfffc, // SR @0xFFFC (DMBH), $ACM0
        0x16fd, 0x5678, // SI @0xFFFD (DMBL), #0x5678
        0x16fb, 0x0001, // SI @0xFFFB (DIRQ), #0x0001
        0x0021, // HALT
    ];
    for (i, &w) in prog.iter().enumerate() {
        mem.write_be_u16(0x2000 + i * 2, w);
    }

    // Unhalt DSP and enable DSP_INT mask (keep CR_INIT=1 so reset vector 0x8000 runs free_dsp_rom).
    dsp.write_mmio16(DSP_CONTROL, CR_INIT | INT_DSP_MASK, 0, &mut mem);
    assert_eq!(dsp.lle.pc, DSP_RESET_VECTOR);

    // Step enough cycles for free_dsp_rom to initialize and send `0x8071_FEED`.
    dsp.catch_up(600, &mut mem);
    let boot_mail = recv_mail(&mut dsp, 600);
    assert_eq!(boot_mail, 0x8071_feed);
    // Bit 31 cleared after low word read.
    assert_eq!(dsp.read_mmio16(DSP_MAIL_FROM_DSP_HI, 600) & 0x8000, 0);

    // Send the 5-parameter `free_dsp_rom` IRAM boot sequence.
    let mut now = 1_000u64;
    let boot_mails: [u32; 10] = [
        0x80f3_a001,
        0x8000_2000, // MMEM address (virtual 0x8000_2000 -> phys 0x2000)
        0x80f3_c002,
        0x0000_0000, // IRAM dest word addr 0x0000
        0x80f3_a002,
        (prog.len() * 2) as u32, // IRAM byte length (22 bytes)
        0x80f3_b002,
        0x0000_0000, // DRAM length 0
        0x80f3_d001,
        0x0000_0000, // Start PC = 0x0000
    ];
    for mail in boot_mails {
        send_mail(&mut dsp, mail, now, &mut mem);
        now += 600;
        dsp.catch_up(now, &mut mem);
    }

    // Uploaded program should have executed, sent `0x9244_5678` (bit 31 set by DMBL write),
    // raised INT_DSP, and halted!
    assert!(dsp.lle.is_halted());
    assert!(dsp.irq_pending());
    assert_ne!(dsp.read_mmio16(DSP_CONTROL, now) & INT_DSP, 0);
    let reply = recv_mail(&mut dsp, now);
    assert_eq!(reply, 0x9244_5678);
    assert_eq!(dsp.lle.iram[0], 0x009e);
}

#[test]
fn lle_alu_40bit_saturation_multiply_and_flags() {
    let mut mem = TestMem::new();
    let mut lle = DspLle::new();
    lle.control_reg &= !CR_HALT;
    lle.pc = 0x0000;

    // Test:
    //  0: SET40 (0x8f00)
    //  1: LRI $ACM0, #0x7fff (0x009e, 0x7fff) -> sign-extended 40-bit: 0x00_7fff_0000
    //  3: ADDI $AC0, #0x0002 (0x0200, 0x0002) -> 0x00_8001_0000 (over_s32 = 1!)
    //  5: SR @0x0000, $ACM0 (0x00fe, 0x0000) -> saturates read to 0x7fff in 40-bit mode!
    //  7: SET16 (0x8e00)
    //  8: SR @0x0001, $ACM0 (0x00fe, 0x0001) -> raw unsat 0x8001 in 16-bit mode!
    // 10: M0 (0x8b00) -> normal multiply (no x2)
    // 11: SET15 (0x8d00) -> unsigned MULX
    // 12: LRI $AXL0, #0x0003 (0x0098, 0x0003)
    // 14: LRI $AXL1, #0x0004 (0x0099, 0x0004)
    // 16: MULX $AXL0, $AXL1 (0xa000) -> prod = 12
    // 17: MOVP $AC1 (0x6f00) -> AC1 = 12
    // 18: NEG $AC1 (0x7d00) -> AC1 = -12, SR_SIGN set
    // 19: ABS $AC1 (0xa900) -> AC1 = +12
    // 20: HALT (0x0021)
    let code: [u16; 27] = [
        0x8f00, // SET40
        0x009e, 0x7fff, // LRI $ACM0, #0x7fff
        0x0200, 0x0002, // ADDI $AC0, #2
        0x00fe, 0x0000, // SR @0, $ACM0
        0x8e00, // SET16
        0x00fe, 0x0001, // SR @1, $ACM0
        0x8b00, // M0 (SR_MUL_MODIFY = 1)
        0x8d00, // SET15 (SR_MUL_UNSIGNED = 1)
        0x0098, 0x0003, // LRI $AXL0, #3
        0x0099, 0x0004, // LRI $AXL1, #4
        0xa000, // MULX $AX0.L, $AX1.L
        0x6f00, // MOVP $AC1
        0x7d00, // NEG $AC1
        0xa900, // ABS $AC1
        0x0021, // HALT
        0, 0, 0, 0, 0, 0,
    ];
    lle.iram[..code.len()].copy_from_slice(&code);
    lle.invalidate_iram_cache();
    lle.run_cycles(100, &mut mem);

    assert!(lle.is_halted());
    assert_eq!(lle.dram[0], 0x7fff, "40-bit mode saturates positive overflow to 0x7fff");
    assert_eq!(lle.dram[1], 0x8001, "16-bit mode reads raw mid word 0x8001");
    assert_eq!(lle.ac[1], 12);
    assert_ne!(lle.sr & SR_MUL_MODIFY, 0);
    assert_ne!(lle.sr & SR_MUL_UNSIGNED, 0);
    assert_eq!(lle.sr & SR_40_MODE_BIT, 0);
    assert_eq!(lle.sr & SR_SIGN, 0);
    assert_eq!(lle.sr & SR_ARITH_ZERO, 0);
    assert_eq!(lle.sr & SR_OVER_S32, 0);

    // Also verify CLRP and carry/zero on NEG(0).
    lle.control_reg &= !CR_HALT;
    lle.pc = 0x0100;
    lle.iram[0x0100] = 0x8400; // CLRP
    lle.iram[0x0101] = 0x8100; // CLR $AC0
    lle.iram[0x0102] = 0x7c00; // NEG $AC0 (0 - 0 => carry=1, zero=1)
    lle.iram[0x0103] = 0x0021; // HALT
    lle.invalidate_iram_cache();
    lle.run_cycles(10, &mut mem);
    assert_eq!(lle.get_long_product(), 0);
    assert_eq!(lle.prod_m, 0xfff0);
    assert_eq!(lle.prod_m2, 0x0010);
    assert_ne!(lle.sr & SR_CARRY, 0);
    assert_ne!(lle.sr & SR_ARITH_ZERO, 0);
}

#[test]
fn lle_hardware_bloopi_circular_wrap_and_extended_parallel_ops() {
    let mut mem = TestMem::new();
    let mut lle = DspLle::new();
    lle.control_reg &= !CR_HALT;
    lle.pc = 0x0000;

    // Fill 4-word circular buffer at DRAM[0x0010..0x0014] = [10, 20, 30, 40].
    lle.dram[0x0010] = 10;
    lle.dram[0x0011] = 20;
    lle.dram[0x0012] = 30;
    lle.dram[0x0013] = 40;

    // Setup AR0 = 0x0010, WR0 = 3 (wraps every 4 words: 10->11->12->13->10).
    // Loop 8 times summing DRAM[@AR0++] into AC0.M using extended parallel `ADDR'L`!
    // Wait: let's preload AX0.L = DRAM[0x10], then in BLOOPI #8:
    //   ADDR $AC0.M, $AX0.L ' L $AX0.L, @$AR0  (main=0x4000, ext=0x0040 -> 0x4040)
    // Wait: first iteration adds initial AX0.L (0), loads DRAM[0x10]=10 into AX0.L;
    // so run 9 iterations to sum all 8 wrapped loads = 2 * (10 + 20 + 30 + 40) = 200!
    let code: [u16; 10] = [
        0x0080, 0x0010, // LRI $AR0, #0x0010
        0x0088, 0x0003, // LRI $WR0, #0x0003
        0x8100, // CLR $AC0
        0x0098, 0x0000, // LRI $AXL0, #0
        0x1109, 0x0009, // BLOOPI #9, end=0x0009
        0x4040, // ADDR $AC0.M, $AX0.L ' L $AX0.L, @$AR0 (at 0x0009)
    ];
    lle.iram[..code.len()].copy_from_slice(&code);
    lle.iram[code.len()] = 0x0021; // HALT at 0x000a
    lle.invalidate_iram_cache();

    lle.run_cycles(100, &mut mem);
    assert!(lle.is_halted());
    assert_eq!(lle.ac_m(0), 200);
    assert_eq!(lle.ar[0], 0x0011, "AR0 wrapped 9 increments mod 4 from 0x10 -> 0x11");
    assert_eq!(lle.st[3], 0, "loop counter stack popped cleanly");
}

#[test]
fn lle_accelerator_raw_and_adpcm_overflow_exceptions() {
    let mut mem = TestMem::new();
    let mut lle = DspLle::new();

    // Test raw write (bit 31 set) and raw read with end wrap.
    lle.write_ifx(0xff00 | IFX_FORMAT as u16, 0x0002, &mut mem); // 16-bit raw
    lle.write_ifx(0xff00 | IFX_ACSAH as u16, 0x0000, &mut mem);
    lle.write_ifx(0xff00 | IFX_ACSAL as u16, 0x0010, &mut mem);
    lle.write_ifx(0xff00 | IFX_ACEAH as u16, 0x0000, &mut mem);
    lle.write_ifx(0xff00 | IFX_ACEAL as u16, 0x0011, &mut mem);
    lle.write_ifx(0xff00 | IFX_ACCAH as u16, 0x8000, &mut mem);
    lle.write_ifx(0xff00 | IFX_ACCAL as u16, 0x0010, &mut mem);

    lle.write_ifx(0xff00 | IFX_ACDRAW as u16, 0xabcd, &mut mem);
    assert_ne!(lle.exceptions & (1 << 4), 0, "raw write triggers exception 4");
    lle.write_ifx(0xff00 | IFX_ACDRAW as u16, 0x1234, &mut mem);
    lle.exceptions = 0;

    // Now read back raw from 0x0010..=0x0011 and verify wrap to start + exception 3.
    lle.write_ifx(0xff00 | IFX_ACCAH as u16, 0x0000, &mut mem);
    lle.write_ifx(0xff00 | IFX_ACCAL as u16, 0x0010, &mut mem);
    assert_eq!(lle.read_ifx(0xff00 | IFX_ACDRAW as u16, &mem), 0xabcd);
    assert_eq!(lle.exceptions & (1 << 3), 0);
    assert_eq!(lle.read_ifx(0xff00 | IFX_ACDRAW as u16, &mem), 0x1234);
    assert_ne!(lle.exceptions & (1 << 3), 0, "raw read at end triggers exception 3");
    assert_eq!(lle.accelerator.current_address, 0x0010);

    // Test ADPCM sample read + ACCOV stop latch cleared by YN2 write.
    lle.exceptions = 0;
    mem.aram[0x100] = 0x02; // pred=0, scale=1<<2=4
    mem.aram[0x101] = 0x3f; // nibbles: +3, -1
    lle.write_ifx(0xff00 | IFX_COEF_A1_0 as u16, 0, &mut mem);
    lle.write_ifx(0xff00 | (IFX_COEF_A1_0 + 1) as u16, 0, &mut mem);
    lle.write_ifx(0xff00 | IFX_FORMAT as u16, 0x0000, &mut mem); // 4-bit ADPCM
    lle.write_ifx(0xff00 | IFX_PRED_SCALE as u16, 0x02, &mut mem);
    lle.write_ifx(0xff00 | IFX_YN1 as u16, 0, &mut mem);
    lle.write_ifx(0xff00 | IFX_YN2 as u16, 0, &mut mem);
    // Start at nibble 0x202 (byte 0x101 high nibble), end at 0x202 -> after 1 read curr=0x203 == end+1 -> ACCOV!
    lle.write_ifx(0xff00 | IFX_ACSAH as u16, 0x0000, &mut mem);
    lle.write_ifx(0xff00 | IFX_ACSAL as u16, 0x0202, &mut mem);
    lle.write_ifx(0xff00 | IFX_ACEAH as u16, 0x0000, &mut mem);
    lle.write_ifx(0xff00 | IFX_ACEAL as u16, 0x0202, &mut mem);
    lle.write_ifx(0xff00 | IFX_ACCAH as u16, 0x0000, &mut mem);
    lle.write_ifx(0xff00 | IFX_ACCAL as u16, 0x0202, &mut mem);

    let s0 = lle.read_ifx(0xff00 | IFX_ACDSAMP as u16, &mem) as i16;
    assert_eq!(s0, 3 * 4);
    assert_ne!(lle.exceptions & (1 << 5), 0, "ACCOV exception 5 raised");
    assert!(lle.accelerator.reads_stopped);
    assert_eq!(lle.read_ifx(0xff00 | IFX_ACDSAMP as u16, &mem), 0, "stopped reads return 0");

    // Writing YN2 clears `reads_stopped`.
    lle.write_ifx(0xff00 | IFX_YN2 as u16, 0, &mut mem);
    assert!(!lle.accelerator.reads_stopped);
}

#[test]
fn lle_external_interrupt_vectors_to_000e_and_returns_via_rti() {
    let mut mem = TestMem::new();
    let mut lle = DspLle::new();
    lle.control_reg &= !CR_HALT;
    lle.pc = 0x0020;
    lle.sr = SR_INT_ENABLE | SR_EXT_INT_ENABLE;

    // Main code at 0x0020: NOP; HALT
    lle.iram[0x0020] = 0x0000;
    lle.iram[0x0021] = 0x0021;
    // External IRQ vector at 0x000E: LRI $AC0.M, #0xBEEF; RTI
    lle.iram[0x000e] = 0x009e;
    lle.iram[0x000f] = 0xbeef;
    lle.iram[0x0010] = 0x02ff; // RTI (cond=always)
    lle.invalidate_iram_cache();

    lle.write_control_register(CR_INIT | CR_EXTERNAL_INT, &mut mem);
    assert_eq!(lle.pc, 0x000e);
    assert_eq!(lle.sr & SR_EXT_INT_ENABLE, 0);

    lle.run_cycles(10, &mut mem);
    assert!(lle.is_halted());
    assert_eq!(lle.ac_m(0), 0xbeef);
    assert_ne!(lle.sr & SR_EXT_INT_ENABLE, 0, "RTI restored SR_EXT_INT_ENABLE");
}

#[test]
fn lle_subroutine_call_ret_ifcc_shifts_and_loopi() {
    let mut mem = TestMem::new();
    let mut lle = DspLle::new();
    lle.control_reg &= !CR_HALT;
    lle.pc = 0x0000;

    // 0x0000: CLR $AC0 (0x8100)
    // 0x0001: LOOPI #5 (0x1005)
    // 0x0002: INC $AC0 (0x7600)  -> AC0 = 5
    // 0x0003: LSL $AC0, #2 (0x1402) -> AC0 = 20
    // 0x0004: CALL always 0x0010 (0x02bf, 0x0010)
    // 0x0006: HALT (0x0021)
    // 0x0010: INC $AC0 (0x7600) -> AC0 = 21
    // 0x0011: RET always (0x02df)
    lle.iram[0x0000] = 0x8100;
    lle.iram[0x0001] = 0x1005;
    lle.iram[0x0002] = 0x7600;
    lle.iram[0x0003] = 0x1402;
    lle.iram[0x0004] = 0x02bf;
    lle.iram[0x0005] = 0x0010;
    lle.iram[0x0006] = 0x0021;
    lle.iram[0x0010] = 0x7600;
    lle.iram[0x0011] = 0x02df;
    lle.invalidate_iram_cache();

    lle.run_cycles(50, &mut mem);
    assert!(lle.is_halted());
    assert_eq!(lle.ac[0], 21);
}

#[test]
fn hle_zelda_afc_hq_aram_decode_and_dolby_mixing() {
    let mut mem = TestMem::new();
    let mut dsp = Dsp::new(DspMode::Hle);
    dsp.write_mmio16(DSP_CONTROL, CR_INIT | INT_DSP_MASK, 0, &mut mem);
    let _ = recv_mail(&mut dsp, 0);

    // Boot Double Dash Zelda ucode (`0x2FCDF1EC`).
    let zelda_img = make_ucode_with_ector_crc(0x2fcd_f1ec);
    mem.write_mem1(0x1000, &zelda_img);
    for mail in [0x80f3_a001, 0x8000_1000, 0x80f3_a002, zelda_img.len() as u32, 0x80f3_d001, 0] {
        send_mail(&mut dsp, mail, 100, &mut mem);
    }
    let _ = recv_mail(&mut dsp, 100);
    let _ = recv_mail(&mut dsp, 100);

    // Populate resampling coeffs (identity impulse: coef[0]=0x7fff at frac 0), sine table, and AFC coeffs.
    for f in 0..0x40usize {
        mem.write_be_u16(0x5000 + f * 8, 0x7fff);
    }
    for i in 0..0x80usize {
        // Fill sine table with 0x6000 for symmetric positive Dolby gain.
        mem.write_be_u16(0x5400 + i * 2, 0x6000);
    }
    // AFC block (9 bytes per 16 samples) in ARAM at 0x0100: scale=1<<4, coef=0, nibbles=+2.
    for blk in 0..8usize {
        let base = 0x0100 + blk * 9;
        mem.aram[base] = 0x40;
        for b in 0..8usize {
            mem.aram[base + 1 + b] = 0x22;
        }
    }

    // VPB 0 at 0x4000: AFC HQ from ARAM (type 9), Dolby positional volume enabled.
    let vpb = 0x4000usize;
    mem.write_be_u16(vpb, 1); // enabled
    mem.write_be_u16(vpb + 2 * 2, 0x1000); // ratio = 1.0
    mem.write_be_u16(vpb + 4 * 2, 1); // reset_vpb = 1
    mem.write_be_u16(vpb + 0x28 * 2, 0x4040); // dolby pos center (x=64, y=64)
    mem.write_be_u16(vpb + 0x2a * 2, 0x7000); // dolby_volume_current
    mem.write_be_u16(vpb + 0x2b * 2, 0x7000); // dolby_volume_target
    mem.write_be_u16(vpb + 0x2c * 2, 1); // use_dolby_volume = 1
    mem.write_be_u16(vpb + 0x80 * 2, 9); // SRC_AFC_HQ_FROM_ARAM
    mem.write_be_u16(vpb + 0x8b * 2, 128); // loop_start_position = 128 samples
    mem.write_be_u16(vpb + 0x8d * 2, 0x0100); // base_address = ARAM 0x0100

    send_mail(&mut dsp, 5, 200, &mut mem);
    send_mail(&mut dsp, 0x8100_0001, 200, &mut mem);
    send_mail(&mut dsp, 0x8000_4000, 200, &mut mem);
    send_mail(&mut dsp, 0x8000_5000, 200, &mut mem);
    send_mail(&mut dsp, 0x8000_6000, 200, &mut mem);
    send_mail(&mut dsp, 0, 200, &mut mem);
    let _ = recv_mail(&mut dsp, 200);
    let _ = recv_mail(&mut dsp, 200);

    send_mail(&mut dsp, 3, 300, &mut mem);
    send_mail(&mut dsp, 0x8201_1000, 300, &mut mem);
    send_mail(&mut dsp, 0x8000_7200, 300, &mut mem);
    send_mail(&mut dsp, 0x8000_7300, 300, &mut mem);
    send_mail(&mut dsp, 0, 300, &mut mem);
    send_mail(&mut dsp, 0x0000_8000, 300, &mut mem);

    let l = mem.read_be_u16(0x7210) as i16;
    let r = mem.read_be_u16(0x7310) as i16;
    assert!(l > 0, "AFC HQ + Dolby rendered positive left sample, got {l}");
    assert!(r > 0, "AFC HQ + Dolby rendered positive right sample, got {r}");
}

#[test]
fn hle_ax_polyphase_resampling_and_early_crc_no_lpf_layout() {
    let mut mem = TestMem::new();
    let mut dsp = Dsp::new(DspMode::Hle);
    dsp.write_mmio16(DSP_CONTROL, CR_INIT | INT_DSP_MASK, 0, &mut mem);
    let _ = recv_mail(&mut dsp, 0);

    // Boot early GameCube AX ucode (`0x4e8a8b21`, omits LPF words from AXPB layout).
    let ax_img = make_ucode_with_ector_crc(0x4e8a_8b21);
    mem.write_mem1(0x1000, &ax_img);
    for mail in [0x80f3_a001, 0x8000_1000, 0x80f3_a002, ax_img.len() as u32, 0x80f3_d001, 0] {
        send_mail(&mut dsp, mail, 100, &mut mem);
    }
    assert_eq!(dsp.hle.active_ucode, UCodeKind::Ax);
    assert_eq!(recv_mail(&mut dsp, 100), DSP_INIT);

    for i in 0..256usize {
        mem.write_aram_be_u16(0x400 + i * 2, 3000u16);
    }

    let pb = 0x4000usize;
    mem.write_be_u16(pb + 4 * 2, 0); // SRCTYPE_POLYPHASE using embedded dsp_coef.bin
    mem.write_be_u16(pb + 5 * 2, 0); // coef_select = 0
    mem.write_be_u16(pb + 6 * 2, 0x0000); // early AX: non-DPL2 always enables MAIN_L | MAIN_R
    mem.write_be_u16(pb + 7 * 2, 1); // running = 1
    mem.write_be_u16(pb + 9 * 2, 0x8000); // main_left = 1.0
    mem.write_be_u16(pb + 11 * 2, 0x8000); // main_right = 1.0
    mem.write_be_u16(pb + 50 * 2, 0x7fff); // vol_env = 1.0
    mem.write_be_u16(pb + 55 * 2, 1); // looping
    mem.write_be_u16(pb + 56 * 2, 0x000a); // PCM16
    mem.write_be_u16(pb + 58 * 2, 0x0200); // loop_addr
    mem.write_be_u16(pb + 60 * 2, 0x02f0); // end_addr
    mem.write_be_u16(pb + 62 * 2, 0x0200); // cur_addr
    mem.write_be_u16(pb + 79 * 2, 0x0800); // gain = 2048
    mem.write_be_u16(pb + 83 * 2, 0x0001); // ratio_hi = 1.0
    for j in 0..4usize {
        mem.write_be_u16(pb + (86 + j) * 2, 3000u16); // seed last_samples
    }

    let cmdlist: [u16; 13] = [
        0x0000, 0x8000, 0x3000, 0x0002, 0x8000, 0x4000, 0x0003, 0x000e, 0x8000, 0x6000, 0x8000,
        0x5000, 0x000f,
    ];
    for (i, &w) in cmdlist.iter().enumerate() {
        mem.write_be_u16(0x3800 + i * 2, w);
    }

    send_mail(&mut dsp, 0xbabe_0000 | (cmdlist.len() as u32), 200, &mut mem);
    send_mail(&mut dsp, 0x8000_3800, 200, &mut mem);

    let out_right = mem.read_be_u16(0x5020) as i16;
    let out_left = mem.read_be_u16(0x5022) as i16;
    assert!(out_left > 2500, "polyphase resampled left ~3000, got {out_left}");
    assert!(out_right > 2500, "polyphase resampled right ~3000, got {out_right}");
}

#[test]
fn hle_rom_init_card_and_gba_mail_sequences() {
    let mut mem = TestMem::new();
    let mut dsp = Dsp::new(DspMode::Hle);

    // Unhalt DSP so mail handler serves ROM handshake.
    dsp.write_mmio16(DSP_CONTROL, CR_INIT | INT_DSP_MASK, 0, &mut mem);
    assert_eq!(recv_mail(&mut dsp, 0), 0x8071_feed);

    // Clear CR_INIT (1 -> 0): transitions to INIT ucode (`0x8054_4348`) and sets CR_INIT_CODE.
    dsp.write_mmio16(DSP_CONTROL, INT_DSP_MASK, 100, &mut mem);
    assert_eq!(dsp.hle.active_ucode, UCodeKind::Init);
    assert_ne!(dsp.read_mmio16(DSP_CONTROL, 100) & CR_INIT_CODE, 0);
    assert_eq!(recv_mail(&mut dsp, 100), 0x8054_4348);

    // CR_INIT_CODE clears after 1560 cycles.
    dsp.catch_up(1_700, &mut mem);
    assert_eq!(dsp.read_mmio16(DSP_CONTROL, 1_700) & CR_INIT_CODE, 0);

    // Reset back to ROM ucode (`CR_RESET`).
    dsp.write_mmio16(DSP_CONTROL, 0x0001 | INT_DSP_MASK, 1_800, &mut mem);
    assert_eq!(dsp.hle.active_ucode, UCodeKind::Rom);
    assert_eq!(recv_mail(&mut dsp, 1_800), 0x8071_feed);

    // Boot CARD ucode (`0x65d6cc6f`) via ROM mail sequence.
    let card_img = make_ucode_with_ector_crc(0x65d6_cc6f);
    mem.write_mem1(0x1000, &card_img);
    for mail in [
        0x80f3_a001,
        0x8000_1000,
        0x80f3_a002,
        card_img.len() as u32,
        0x80f3_c002,
        0,
        0x80f3_b002,
        0,
        0x80f3_d001,
        0,
    ] {
        send_mail(&mut dsp, mail, 2_000, &mut mem);
    }
    assert_eq!(dsp.hle.active_ucode, UCodeKind::Card);
    assert_eq!(recv_mail(&mut dsp, 2_000), DSP_INIT);

    // Send CARD unlock mail -> pushes DSP_DONE and returns to ROM (which resets pending mail to 0x8071_FEED).
    send_mail(&mut dsp, 0xff00_0000, 2_100, &mut mem);
    assert_eq!(dsp.hle.active_ucode, UCodeKind::Rom);
    assert_eq!(recv_mail(&mut dsp, 2_100), 0x8071_feed);

    // Boot GBA ucode (`0xdd7e72d5`) and verify JoyBoot crypto output in MEM1.
    let gba_img = make_ucode_with_ector_crc(0xdd7e_72d5);
    mem.write_mem1(0x1100, &gba_img);
    for mail in [0x80f3_a001, 0x8000_1100, 0x80f3_a002, gba_img.len() as u32, 0x80f3_d001, 0] {
        send_mail(&mut dsp, mail, 2_200, &mut mem);
    }
    assert_eq!(dsp.hle.active_ucode, UCodeKind::Gba);
    assert_eq!(recv_mail(&mut dsp, 2_200), DSP_INIT);

    // Prepare GBA crypto parameter block at 0x3000 -> writes results to 0x3100.
    // Challenge (LE) = 0x11223344 -> key = 0x11223344 ^ 0x6f646573 = 0x7e465637.
    mem.write_be_u32(0x3000, 0x1122_3344u32.swap_bytes());
    mem.write_be_u32(0x3004, 2); // palette
    mem.write_be_u32(0x3008, 1); // speed
    mem.write_be_u32(0x300c, 0x400); // length
    mem.write_be_u32(0x3010, 0x8000_3100); // dest addr
    send_mail(&mut dsp, 0xabba_0000, 2_300, &mut mem);
    send_mail(&mut dsp, 0x8000_3000, 2_300, &mut mem);
    assert_eq!(recv_mail(&mut dsp, 2_300), DSP_DONE);
    assert_eq!(mem.read_be_u32(0x3100), 0x1122_3344 ^ 0x6f64_6573);
    assert_ne!(mem.read_be_u32(0x3104), 0);
}

#[test]
fn hle_zelda_double_dash_renders_voice_audio_and_swaps_ucode() {
    let mut mem = TestMem::new();
    let mut dsp = Dsp::new(DspMode::Hle);
    dsp.write_mmio16(DSP_CONTROL, CR_INIT | INT_DSP_MASK, 0, &mut mem);
    let _ = recv_mail(&mut dsp, 0);

    // Boot Double Dash Zelda ucode (`0x2FCDF1EC`).
    let zelda_img = make_ucode_with_ector_crc(0x2fcd_f1ec);
    mem.write_mem1(0x1000, &zelda_img);
    for mail in [0x80f3_a001, 0x8000_1000, 0x80f3_a002, zelda_img.len() as u32, 0x80f3_d001, 0] {
        send_mail(&mut dsp, mail, 100, &mut mem);
    }
    assert_eq!(dsp.hle.active_ucode, UCodeKind::Zelda);
    assert!(dsp.irq_pending());
    assert_eq!(recv_mail(&mut dsp, 100), DSP_INIT);
    assert_eq!(recv_mail(&mut dsp, 100), 0xf355_1111);

    // Setup VPB 0 at MEM1 `0x4000` (standard 0xC0 words = 384 bytes):
    // Square wave source (type 0), ratio 0x1000 (1.0), mixing into front left (0x0D00) & right (0x0D60).
    let vpb_addr = 0x4000usize;
    mem.write_be_u16(vpb_addr, 1); // enabled = 1
    mem.write_be_u16(vpb_addr + 2 * 2, 0x1000); // resampling_ratio = 1.0
    // Channel 0: front left (0x0D00), target = 0x4000, current = 0x4000
    mem.write_be_u16(vpb_addr + 0x08 * 2, 0x0d00);
    mem.write_be_u16(vpb_addr + 0x09 * 2, 0x4000);
    mem.write_be_u16(vpb_addr + 0x0a * 2, 0x4000);
    // Channel 1: front right (0x0D60), target = 0x2000, current = 0x2000
    mem.write_be_u16(vpb_addr + 0x0c * 2, 0x0d60);
    mem.write_be_u16(vpb_addr + 0x0d * 2, 0x2000);
    mem.write_be_u16(vpb_addr + 0x0e * 2, 0x2000);
    // Source type = 0 (square wave) at word 0x80 (already 0).

    // Command 0x01 (5 words): header + vpb_base + tables_base + afc_base + reverb_base (0 = none).
    send_mail(&mut dsp, 5, 200, &mut mem); // expect 5 cmd words
    send_mail(&mut dsp, 0x8100_0001, 200, &mut mem); // cmd 0x01, 1 voice per frame
    send_mail(&mut dsp, 0x8000_4000, 200, &mut mem); // VPB base
    send_mail(&mut dsp, 0x8000_5000, 200, &mut mem); // coeffs/patterns/sine base
    send_mail(&mut dsp, 0x8000_6000, 200, &mut mem); // AFC coeffs base
    send_mail(&mut dsp, 0x0000_0000, 200, &mut mem); // Reverb PB base (disabled)
    assert_eq!(recv_mail(&mut dsp, 200), DSP_SYNC);
    assert_eq!(recv_mail(&mut dsp, 200), 0xf355_8100);

    // Command 0x02 (3 words): render 1 frame with output volume 0x1000 (1.0 in 4.12) to L=0x7000, R=0x7100.
    send_mail(&mut dsp, 3, 300, &mut mem);
    send_mail(&mut dsp, 0x8201_1000, 300, &mut mem); // cmd 0x02, 1 frame, vol=0x1000
    send_mail(&mut dsp, 0x8000_7000, 300, &mut mem); // left buf
    send_mail(&mut dsp, 0x8000_7100, 300, &mut mem); // right buf

    // Send voice sync mail for voices 0..15 with bit 15 (voice 0) enabled.
    send_mail(&mut dsp, 0x0000_0000, 400, &mut mem); // enter RENDERING sync state
    send_mail(&mut dsp, 0x0000_8000, 400, &mut mem); // max_voice=16, voice 0 active

    assert_eq!(recv_mail(&mut dsp, 400), DSP_SYNC);
    assert_eq!(recv_mail(&mut dsp, 400), 0xf355_ff00);
    assert_eq!(recv_mail(&mut dsp, 400), DSP_FRAME_END);

    // Output left/right buffers must contain non-zero rendered square-wave samples!
    let l0 = mem.read_be_u16(0x7000) as i16;
    let r0 = mem.read_be_u16(0x7100) as i16;
    assert_ne!(l0, 0, "Zelda HLE left buffer rendered audio");
    assert_ne!(r0, 0, "Zelda HLE right buffer rendered audio");
    assert_eq!(l0.abs(), r0.abs() * 2, "left channel volume is 2x right channel volume");

    // Verify MAIL_CONTINUE + MAIL_NEW_UCODE -> CARD -> swap back to Zelda with DSP_RESUME!
    send_mail(&mut dsp, MAIL_CONTINUE, 500, &mut mem);
    send_mail(&mut dsp, MAIL_NEW_UCODE, 500, &mut mem);
    let card_img = make_ucode_with_ector_crc(0x65d6_cc6f);
    mem.write_mem1(0x1200, &card_img);
    for mail in [0, 0, 0, 0x8000_1200, card_img.len() as u32, 0, 0, 0, 0, 0] {
        send_mail(&mut dsp, mail, 500, &mut mem);
    }
    assert_eq!(dsp.hle.active_ucode, UCodeKind::Card);
    assert_eq!(recv_mail(&mut dsp, 500), DSP_INIT);

    // Swap back to Zelda via `swap_ucode` (simulated persistent ucode restore).
    dsp.hle.swap_ucode(0x2fcd_f1ec);
    assert_eq!(dsp.hle.active_ucode, UCodeKind::Zelda);
    assert_eq!(recv_mail(&mut dsp, 500), DSP_RESUME);
}

#[test]
fn hle_ax_processes_pcm16_voice_and_outputs_big_endian_rl_stereo() {
    let mut mem = TestMem::new();
    let mut dsp = Dsp::new(DspMode::Hle);
    dsp.write_mmio16(DSP_CONTROL, CR_INIT | INT_DSP_MASK, 0, &mut mem);
    let _ = recv_mail(&mut dsp, 0);

    // Boot GameCube AX ucode (`0x07f88145`).
    let ax_img = make_ucode_with_ector_crc(0x07f8_8145);
    mem.write_mem1(0x1000, &ax_img);
    for mail in [0x80f3_a001, 0x8000_1000, 0x80f3_a002, ax_img.len() as u32, 0x80f3_d001, 0] {
        send_mail(&mut dsp, mail, 100, &mut mem);
    }
    assert_eq!(dsp.hle.active_ucode, UCodeKind::Ax);
    assert_eq!(recv_mail(&mut dsp, 100), DSP_INIT);

    // Populate 200 PCM16 samples in ARAM at sample index 0x100 (byte 0x200) with constant +4000.
    for i in 0..200usize {
        mem.write_aram_be_u16(0x200 + i * 2, 4000u16);
    }

    // Build AXPB at MEM1 `0x4000`:
    let pb = 0x4000usize;
    mem.write_be_u16(pb + 4 * 2, 2); // src_type = SRCTYPE_NEAREST
    mem.write_be_u16(pb + 6 * 2, 0x0003); // mixer_control = MAIN_L | MAIN_R
    mem.write_be_u16(pb + 7 * 2, 1); // running = 1
    // mixer main_left (word 9) = 0x8000 (1.0), main_right (word 11) = 0x4000 (0.5)
    mem.write_be_u16(pb + 9 * 2, 0x8000);
    mem.write_be_u16(pb + 11 * 2, 0x4000);
    // vol_env cur_volume (word 50) = 0x7fff (~1.0)
    mem.write_be_u16(pb + 50 * 2, 0x7fff);
    // audio_addr: looping=1 (55), format=0x000A (PCM16: size=2, decode=2, gain_scale=0 -> /2048)
    mem.write_be_u16(pb + 55 * 2, 1);
    mem.write_be_u16(pb + 56 * 2, 0x000a);
    mem.write_be_u16(pb + 58 * 2, 0x0100); // loop_addr = 0x100
    mem.write_be_u16(pb + 60 * 2, 0x01c0); // end_addr = 0x1c0
    mem.write_be_u16(pb + 62 * 2, 0x0100); // cur_addr = 0x100
    // adpcm.gain (word 79) = 0x0800 (2048 -> unity gain with GainScale2048)
    mem.write_be_u16(pb + 79 * 2, 0x0800);

    // Setup buffer init block at `0x3000` (all zeros -> zeroed mixing buffers).
    // Command list at `0x3800`:
    //   CMD_SETUP(0x00), 0x8000, 0x3000
    //   CMD_PB_ADDR(0x02), 0x8000, 0x4000
    //   CMD_PROCESS(0x03)
    //   CMD_OUTPUT(0x0E), surround=0x8000_6000, lr=0x8000_5000
    //   CMD_END(0x0F)
    let cmdlist: [u16; 13] = [
        0x0000, 0x8000, 0x3000, 0x0002, 0x8000, 0x4000, 0x0003, 0x000e, 0x8000, 0x6000, 0x8000,
        0x5000, 0x000f,
    ];
    for (i, &w) in cmdlist.iter().enumerate() {
        mem.write_be_u16(0x3800 + i * 2, w);
    }

    // Clear INT_DSP before submitting command list.
    dsp.write_mmio16(DSP_CONTROL, CR_INIT | INT_DSP_MASK | INT_DSP, 200, &mut mem);
    assert!(!dsp.irq_pending());

    send_mail(&mut dsp, 0xbabe_0000 | (cmdlist.len() as u32), 200, &mut mem);
    send_mail(&mut dsp, 0x8000_3800, 200, &mut mem);

    // AX delays DSP_YIELD interrupt by 2,500 Gekko cycles.
    assert!(!dsp.irq_pending());
    dsp.catch_up(2_700, &mut mem);
    assert!(dsp.irq_pending());
    assert_eq!(recv_mail(&mut dsp, 2_700), DSP_YIELD);

    // Output at `0x5000` is big-endian interleaved [Right, Left]:
    let out_right = mem.read_be_u16(0x5000) as i16;
    let out_left = mem.read_be_u16(0x5002) as i16;
    assert!((out_left - 4000).abs() <= 2, "expected left ~4000, got {out_left}");
    assert!((out_right - 2000).abs() <= 2, "expected right ~2000, got {out_right}");
}

#[test]
fn aram_dma_round_trip_timing_and_mirror_mode() {
    let mut mem = TestMem::new();
    let mut dsp = Dsp::new(DspMode::Lle);
    assert_eq!(dsp.read_mmio16(AR_MODE, 0), 1);
    assert_eq!(dsp.read_mmio16(AR_REFRESH, 0), 156);

    // Fill 64 bytes in MEM1 at 0x0000_1000.
    let pattern: Vec<u8> = (0u8..64u8).map(|i| i.wrapping_mul(3).wrapping_add(7)).collect();
    mem.write_mem1(0x1000, &pattern);

    // Enable ARAM interrupt mask and configure AR_INFO = 0.
    dsp.write_mmio16(DSP_CONTROL, CR_HALT | CR_INIT | INT_ARAM_MASK, 0, &mut mem);
    dsp.write_mmio16(AR_INFO, 0, 0, &mut mem);

    // DMA 64 bytes from MEM1 0x1000 -> ARAM 0x2000 (dir=0).
    dsp.write_mmio16(AR_DMA_MMADDR_H, 0x0000, 100, &mut mem);
    dsp.write_mmio16(AR_DMA_MMADDR_L, 0x1000, 100, &mut mem);
    dsp.write_mmio16(AR_DMA_ARADDR_H, 0x0000, 100, &mut mem);
    dsp.write_mmio16(AR_DMA_ARADDR_L, 0x2000, 100, &mut mem);
    dsp.write_mmio16(AR_DMA_CNT_H, 0x0000, 100, &mut mem);
    dsp.write_mmio16(AR_DMA_CNT_L, 64, 100, &mut mem);

    // 64 bytes = 2 * 32B -> 2 * 246 = 492 cycles -> completes at cycle 592.
    assert_ne!(dsp.read_mmio16(DSP_CONTROL, 100) & DSP_CTRL_DMA_STATE, 0);
    assert!(!dsp.irq_pending());
    assert_eq!(dsp.next_event(), 592);

    dsp.catch_up(591, &mut mem);
    assert!(!dsp.irq_pending());
    dsp.catch_up(592, &mut mem);
    assert_eq!(dsp.read_mmio16(DSP_CONTROL, 592) & DSP_CTRL_DMA_STATE, 0);
    assert_ne!(dsp.read_mmio16(DSP_CONTROL, 592) & INT_ARAM, 0);
    assert!(dsp.irq_pending());

    // Acknowledge INT_ARAM and DMA back from ARAM 0x2000 -> MEM1 0x3000 (dir=1).
    dsp.write_mmio16(DSP_CONTROL, CR_HALT | CR_INIT | INT_ARAM_MASK | INT_ARAM, 600, &mut mem);
    assert!(!dsp.irq_pending());

    dsp.write_mmio16(AR_DMA_MMADDR_H, 0x0000, 600, &mut mem);
    dsp.write_mmio16(AR_DMA_MMADDR_L, 0x3000, 600, &mut mem);
    dsp.write_mmio16(AR_DMA_ARADDR_H, 0x0000, 600, &mut mem);
    dsp.write_mmio16(AR_DMA_ARADDR_L, 0x2000, 600, &mut mem);
    dsp.write_mmio16(AR_DMA_CNT_H, 0x8000, 600, &mut mem);
    dsp.write_mmio16(AR_DMA_CNT_L, 64, 600, &mut mem);

    dsp.catch_up(1_200, &mut mem);
    assert!(dsp.irq_pending());
    let mut readback = [0u8; 64];
    mem.read_mem1(0x3000, &mut readback);
    assert_eq!(&readback[..], &pattern[..]);

    // Expansion / HSP space (>= 16 MiB): ARAM -> MRAM zero-fills MEM1 and advances both addresses.
    dsp.write_mmio16(DSP_CONTROL, CR_HALT | CR_INIT | INT_ARAM_MASK | INT_ARAM, 1_200, &mut mem);
    mem.write_mem1(0x5000, &[0xaa; 64]);
    dsp.write_mmio16(AR_DMA_MMADDR_H, 0x0000, 1_200, &mut mem);
    dsp.write_mmio16(AR_DMA_MMADDR_L, 0x5000, 1_200, &mut mem);
    dsp.write_mmio16(AR_DMA_ARADDR_H, 0x0100, 1_200, &mut mem); // 16 MiB
    dsp.write_mmio16(AR_DMA_ARADDR_L, 0x0000, 1_200, &mut mem);
    dsp.write_mmio16(AR_DMA_CNT_H, 0x8000, 1_200, &mut mem);
    dsp.write_mmio16(AR_DMA_CNT_L, 64, 1_200, &mut mem);
    mem.read_mem1(0x5000, &mut readback);
    assert_eq!(readback, [0u8; 64], "ARAM >= 16 MiB reads must zero-fill MEM1");
    assert_eq!(dsp.aram_dma.mm_addr, 0x0000_5040);
    assert_eq!(dsp.aram_dma.ar_addr, 0x0100_0040);

    // Expansion / HSP space (>= 16 MiB): MRAM -> ARAM is a no-op that still advances addresses.
    dsp.catch_up(1_800, &mut mem);
    dsp.write_mmio16(DSP_CONTROL, CR_HALT | CR_INIT | INT_ARAM_MASK | INT_ARAM, 1_800, &mut mem);
    dsp.write_mmio16(AR_DMA_MMADDR_H, 0x0000, 1_800, &mut mem);
    dsp.write_mmio16(AR_DMA_MMADDR_L, 0x1000, 1_800, &mut mem);
    dsp.write_mmio16(AR_DMA_ARADDR_H, 0x0100, 1_800, &mut mem);
    dsp.write_mmio16(AR_DMA_ARADDR_L, 0x2000, 1_800, &mut mem);
    dsp.write_mmio16(AR_DMA_CNT_H, 0x0000, 1_800, &mut mem);
    dsp.write_mmio16(AR_DMA_CNT_L, 32, 1_800, &mut mem);
    assert_eq!(dsp.aram_dma.mm_addr, 0x0000_1020);
    assert_eq!(dsp.aram_dma.ar_addr, 0x0100_2020);
}

#[test]
fn dsp_control_masks_core_bits_zelda_update_resume_and_accel_write_raw_increment() {
    use crate::accelerator::AccelEvent;

    let mut mem = TestMem::new();

    // 1. Non-core IRQ/mask bits must never leak into `lle.control_reg` or `hle.control_reg`.
    let mut lle_dsp = Dsp::new(DspMode::Lle);
    lle_dsp.write_mmio16(
        DSP_CONTROL,
        CR_HALT | CR_INIT | INT_DSP_MASK | INT_ARAM_MASK | INT_AID_MASK | INT_DSP | INT_AID,
        0,
        &mut mem,
    );
    assert_eq!(lle_dsp.lle.read_control_register() & !crate::DSP_CONTROL_MASK, 0);

    let mut hle_dsp = Dsp::new(DspMode::Hle);
    hle_dsp.write_mmio16(
        DSP_CONTROL,
        CR_HALT | CR_INIT | INT_DSP_MASK | INT_ARAM_MASK | INT_AID_MASK | INT_ARAM,
        0,
        &mut mem,
    );
    assert_eq!(hle_dsp.hle.read_control_register() & !crate::DSP_CONTROL_MASK, 0);

    // 2. Zelda HLE `update()` delivers deferred `DSP_RESUME` when `saved_needs_resume` is set.
    hle_dsp.write_mmio16(DSP_CONTROL, CR_INIT | INT_DSP_MASK, 0, &mut mem);
    hle_dsp.hle.set_ucode(0x2fcd_f1ec);
    hle_dsp.hle.mail_handler.clear_pending();
    hle_dsp.hle.saved_needs_resume = true;
    hle_dsp.hle.has_saved_ucode = false;
    hle_dsp.hle.update();
    assert!(!hle_dsp.hle.saved_needs_resume);
    assert_eq!(recv_mail(&mut hle_dsp, 100), DSP_RESUME);

    // 3. `Accelerator::write_raw` performs raw increment without re-masking `current_address`.
    let mut accel = crate::accelerator::Accelerator::new();
    accel.set_current_address(0xbfff_ffff);
    assert_eq!(accel.current_address, 0xbfff_ffff);
    assert_eq!(accel.write_raw(0x1234, &mut mem), Some(AccelEvent::RawWriteEnd));
    assert_eq!(accel.current_address, 0xc000_0000);
}

#[test]
fn audio_dma_32khz_48khz_and_dtk_adpcm_mixing_with_ai_irq() {
    let mut mem = TestMem::new();
    let mut dsp = Dsp::new(DspMode::Lle);

    // Default AID rate is 32 kHz.
    assert_eq!(dsp.sample_rate(), AUDIO_32KHZ);

    // Write 2 blocks (64 bytes = 16 stereo frames) in big-endian RL order at MEM1 0x4000.
    for i in 0..16usize {
        let right = ((i as i16) + 1) * 100;
        let left = -(((i as i16) + 1) * 200);
        mem.write_be_u16(0x4000 + i * 4, right as u16);
        mem.write_be_u16(0x4000 + i * 4 + 2, left as u16);
    }

    // Enable AID interrupt mask and start 2-block Audio DMA.
    dsp.write_mmio16(DSP_CONTROL, CR_HALT | CR_INIT | INT_AID_MASK, 0, &mut mem);
    dsp.write_mmio16(AUDIO_DMA_START_HI, 0x0000, 0, &mut mem);
    dsp.write_mmio16(AUDIO_DMA_START_LO, 0x4000, 0, &mut mem);
    dsp.write_mmio16(AUDIO_DMA_CONTROL_LEN, 0x8002, 0, &mut mem); // Enable=1, NumBlocks=2
    assert_eq!(dsp.read_mmio16(AUDIO_DMA_BLOCKS_LEFT, 0), 1);

    // Initial AID start interrupt fires at cycle 200.
    dsp.catch_up(200, &mut mem);
    assert!(dsp.irq_pending());
    dsp.write_mmio16(DSP_CONTROL, CR_HALT | CR_INIT | INT_AID_MASK | INT_AID, 200, &mut mem);
    assert!(!dsp.irq_pending());

    // Advance 2 blocks at 32 kHz (2 * 121_500 = 243_000 cycles) -> 16 stereo frames + reload INT_AID!
    dsp.catch_up(243_000, &mut mem);
    assert!(dsp.irq_pending(), "INT_AID fires on block reload");
    let mut out = Vec::new();
    dsp.drain_audio(&mut out);
    assert_eq!(out.len(), 32); // 16 stereo frames = 32 i16 samples
    for i in 0..16usize {
        let want_l = -(((i as i16) + 1) * 200);
        let want_r = ((i as i16) + 1) * 100;
        assert_eq!(out[i * 2], want_l, "frame {i} left");
        assert_eq!(out[i * 2 + 1], want_r, "frame {i} right");
    }

    // Switch AIDFR = 0 (48 kHz) and enable AIS streaming counter + DTK ADPCM mixing.
    dsp.write_ai_mmio32(AI_VOLUME, 0x0000_ffff, 243_000); // L=255, R=255
    dsp.write_ai_mmio32(AI_INTERRUPT_TIMING, 10, 243_000);
    dsp.write_ai_mmio32(AI_CONTROL, AICR_PSTAT | AICR_AISFR | AICR_AIINTMSK, 243_000);
    assert_eq!(dsp.sample_rate(), AUDIO_48KHZ);

    // Decode a non-zero DTK ADPCM block and push into DTK FIFO.
    let mut adpcm_block = [0u8; ONE_BLOCK_SIZE];
    adpcm_block[0] = 0x00; // coef 0, shift 0
    adpcm_block[1] = 0x00;
    for b in &mut adpcm_block[4..] {
        *b = 0x12; // L nibble=2, R nibble=1
    }
    let mut dec = StreamAdpcmDecoder::new();
    let mut decoded = [0i16; SAMPLES_PER_BLOCK * 2];
    dec.decode_block(&adpcm_block, &mut decoded);
    assert_ne!(decoded[0], 0);
    assert_ne!(decoded[1], 0);

    dsp.push_dtk_adpcm_block(&adpcm_block);

    // Advance 10 samples at 48 kHz (10 * 10_125 = 101_250 cycles) -> AI IRQ fires!
    dsp.catch_up(243_000 + 101_250, &mut mem);
    assert!(dsp.ai_irq_pending());
    assert_eq!(dsp.read_ai_mmio32(AI_SAMPLE_COUNTER, 243_000 + 101_250), 10);

    // Clear AIINT.
    dsp.write_ai_mmio32(AI_CONTROL, AICR_PSTAT | AICR_AISFR | AICR_AIINTMSK | AICR_AIINT, 344_250);
    assert!(!dsp.ai_irq_pending());
}

#[test]
fn lle_straight_line_hw_loop_burst_and_dead_sr_match_single_step_bit_for_bit() {
    let mut mem = TestMem::new();
    let mut dsp = Dsp::new(DspMode::Lle);
    dsp.lle.control_reg = CR_INIT; // unhalted
    dsp.lle.pc = 0x0100;
    dsp.lle.sr = 0x4800; // SR_40_MODE_BIT | SR_INT_ENABLE
    dsp.lle.ar = [0x0010, 0x0040, 0x0080, 0x0100];
    dsp.lle.ix = [1, 2, 1, 1];
    dsp.lle.wr = [0xffff, 0x000f, 0xffff, 0xffff]; // mix of non-wrapping and circular wrap
    dsp.lle.ax_l = [0x1234, 0x5678];
    dsp.lle.ax_h = [0x0100, 0xfedc];
    dsp.lle.ac = [0x0000_1234_5678, -0x0000_0045_6789];
    for i in 0..0x200usize {
        dsp.lle.dram[i] = ((i as u16).wrapping_mul(0x1357)).wrapping_add(0x0246);
    }

    // Exercise Zelda-style hot BLOOPI FIR/mixing loop:
    //   0x0100: BLOOPI #20, 0x0109
    //   0x0102: MADD $AX0 + LDAX $AX0, $AR0
    //   0x0103: MADD $AX0 + LDAX $AX0, $AR0
    //   0x0104: MADD $AX0 + S $AR1, $ACM0
    //   0x0105: ADDAX $AC0, $AX0 + LDAX $AX0, $AR0
    //   0x0106: MULMVZ $AC0, $AX0 + LDAX $AX0, $AR0
    //   0x0107: MULCAC $AC1, $ACM0, $AX1.H + LDAX $AX1, $AR1
    //   0x0108: MOVR $AC0, $AX0.H + S $AR2, $ACM1
    //   0x0109: ADDAX $AC0, $AX1
    //   0x010a: HALT
    let prog: [u16; 11] = [
        0x1114, 0x0109, // BLOOPI #20, 0x0109
        0xf2c3, // Madd + Ldax
        0xf2c3, // Madd + Ldax
        0xf231, // Madd + S
        0x4bc3, // Addax + Ldax
        0x92c3, // Mulmvz + Ldax
        0xdcd3, // Mulcac + Ldax
        0x6232, // Movr + S
        0x4b00, // Addax
        0x0021, // HALT
    ];
    for (i, &w) in prog.iter().enumerate() {
        dsp.lle.iram[0x0100 + i] = w;
    }
    dsp.lle.invalidate_iram_cache();

    // Test partial-slice, mid-loop, and full-completion execution against single-step reference.
    let mut ref_lle = dsp.lle.clone();
    for slice in [1u64, 3, 19, 41, 200] {
        for _ in 0..slice {
            if ref_lle.is_halted() {
                break;
            }
            ref_lle.step(&mut mem);
        }
        dsp.lle.run_cycles(slice, &mut mem);
        assert_eq!(dsp.lle, ref_lle, "mismatch after slice={slice}");
    }
    assert!(dsp.lle.is_halted());
}

#[test]
fn lle_pure_loop_fir_madd_ldax_run_and_ifx_bailout_match_single_step() {
    let mut mem = TestMem::new();
    for (i, b) in mem.aram.iter_mut().take(0x200).enumerate() {
        *b = (i as u8).wrapping_mul(37).wrapping_add(11);
    }

    // 1. 8-tap FIR loop with `Mrr` writing AR3, `Clrp'Ldax`, 7x fused `Madd'Ldax`,
    //    `Madd`, `Movpz`, `Srri`, followed by `Addax'S` 1-inst loop, and `Lrri` writing AR3.
    let mut dsp = Dsp::new(DspMode::Lle);
    dsp.lle.control_reg = CR_INIT;
    dsp.lle.pc = 0x0100;
    dsp.lle.sr = 0x4800; // SR_40_MODE_BIT | SR_INT_ENABLE
    dsp.lle.ar = [0x0010, 0x0020, 0x0040, 0x1000];
    dsp.lle.ix = [1, 1, 1, 1];
    dsp.lle.wr = [0xffff; 4];
    dsp.lle.ax_l = [0x1111, 0x2222];
    dsp.lle.ax_h = [0x0333, 0xfccc];
    dsp.lle.ac = [0x0000_0555_1234, -0x0000_0222_5678];
    for i in 0..0x300usize {
        dsp.lle.dram[i] = ((i as u16).wrapping_mul(0x0913)).wrapping_add(0x0041);
    }
    // Table of AR3 pointers for `Lrri $AR3, @$AR2` (staying in COEF `0x1000..0x1040`).
    for i in 0..16usize {
        dsp.lle.dram[0x0040 + i] = 0x1000 + (i as u16) * 4;
    }

    let prog: [u16; 27] = [
        0x1106, 0x010d, // 0x0100: BLOOPI #6, 0x010d
        0x1c61, // 0x0102: MRR $AR3, $AR1
        0x84c3, // 0x0103: CLRP'LDAX $AX0, $AR1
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
        0x1105, 0x0110, // 0x010e: BLOOPI #5, 0x0110
        0x4b2a, // 0x0110: ADDAX'S
        0x1104, 0x0119, // 0x0111: BLOOPI #4, 0x0119
        0xf2c3, // 0x0113: MADD'LDAX x2
        0xf2c3, // 0x0114
        0xf231, // 0x0115: MADD'S
        0x1c1f, // 0x0116: MRR $AR0, $ACM1
        0x1943, // 0x0117: LRRI $AR3, @$AR2
        0x4bc3, // 0x0118: ADDAX'LDAX
        0x92c3, // 0x0119: MULMVZ'LDAX
        0x0021, // 0x011a: HALT
    ];
    for (i, &w) in prog.iter().enumerate() {
        dsp.lle.iram[0x0100 + i] = w;
    }
    dsp.lle.invalidate_iram_cache();

    let mut ref_lle = dsp.lle.clone();
    for slice in [1u64, 5, 13, 37, 200] {
        for _ in 0..slice {
            if ref_lle.is_halted() {
                break;
            }
            ref_lle.step(&mut mem);
        }
        dsp.lle.run_cycles(slice, &mut mem);
        assert_eq!(dsp.lle, ref_lle, "FIR/MaddLdaxN mismatch after slice={slice}");
    }
    assert!(dsp.lle.is_halted());

    // 2. Cold IFX bailout at `op_idx == 0` AND mid-tap inside `MaddLdaxN` when `AR3`
    //    hits `0xFFDD` (accelerator sample read) and triggers `AccelSampleReadOverflow`!
    let mut dsp2 = Dsp::new(DspMode::Lle);
    dsp2.lle.control_reg = CR_INIT;
    dsp2.lle.pc = 0x0200;
    dsp2.lle.sr = crate::lle::SR_40_MODE_BIT | crate::lle::SR_INT_ENABLE;
    dsp2.lle.ar = [0x0010, 0x0020, 0x0030, 0xffdb]; // op_idx=0 bails at 0xffdb, then hits 0xffdd -> ACCOV!
    dsp2.lle.wr = [0xffff; 4];
    dsp2.lle.accelerator.sample_format = 0x000a; // PCM16
    dsp2.lle.accelerator.start_address = 0x0000_0000;
    dsp2.lle.accelerator.end_address = 0x0000_0002;
    dsp2.lle.accelerator.current_address = 0x0000_0002;
    // Exception vector 0x000a (`AccelSampleReadOverflow`): LRI $AR2, #0x4242; HALT
    dsp2.lle.iram[0x000a] = 0x0082;
    dsp2.lle.iram[0x000b] = 0x4242;
    dsp2.lle.iram[0x000c] = 0x0021;
    let bail_prog: [u16; 8] = [
        0x1104, 0x0206, // BLOOPI #4, 0x0206
        0x84c3, // 0x0202: CLRP'LDAX
        0xf2c3, // 0x0203: MADD'LDAX (tap 0: ar3=0xffdc)
        0xf2c3, // 0x0204: MADD'LDAX (tap 1: ar3=0xffdd -> accelerator overflow!)
        0xf2c3, // 0x0205: MADD'LDAX
        0xfe00, // 0x0206: MOVPZ $AC0
        0x0021, // 0x0207: HALT
    ];
    for (i, &w) in bail_prog.iter().enumerate() {
        dsp2.lle.iram[0x0200 + i] = w;
    }
    dsp2.lle.invalidate_iram_cache();

    let mut ref2 = dsp2.lle.clone();
    for _ in 0..30 {
        if ref2.is_halted() {
            break;
        }
        ref2.step(&mut mem);
    }
    dsp2.lle.run_cycles(30, &mut mem);
    assert_eq!(dsp2.lle, ref2, "cold IFX bailout with ACCOV must match single-step bit-for-bit");
    assert!(dsp2.lle.is_halted());
    assert_eq!(dsp2.lle.ar[2], 0x4242);

    // 3. Mid-tap bailout inside `MaddLdaxN` (`ar3` crosses `0xefff -> 0xf000` at tap 1).
    let mut dsp3 = Dsp::new(DspMode::Lle);
    dsp3.lle.control_reg = CR_INIT;
    dsp3.lle.pc = 0x0200;
    dsp3.lle.sr = crate::lle::SR_40_MODE_BIT | crate::lle::SR_INT_ENABLE;
    dsp3.lle.ar = [0x0010, 0x0020, 0x0030, 0xeffe];
    dsp3.lle.wr = [0xffff; 4];
    for (i, &w) in bail_prog.iter().enumerate() {
        dsp3.lle.iram[0x0200 + i] = w;
    }
    dsp3.lle.invalidate_iram_cache();

    let mut ref3 = dsp3.lle.clone();
    for _ in 0..30 {
        if ref3.is_halted() {
            break;
        }
        ref3.step(&mut mem);
    }
    dsp3.lle.run_cycles(30, &mut mem);
    assert_eq!(dsp3.lle, ref3, "mid-tap MaddLdaxN bailout must match single-step bit-for-bit");
    assert!(dsp3.lle.is_halted());
}

#[test]
fn lle_multiblock_pure_wait_loop_fast_forward_is_bit_exact_and_wakes_on_irq() {
    use crate::lle::{CR_EXTERNAL_INT, ExceptionType, SR_EXT_INT_ENABLE};

    let mut mem = TestMem::new();
    let mut dsp = Dsp::new(DspMode::Lle);
    dsp.lle.control_reg = CR_INIT; // unhalted
    dsp.lle.pc = 0x002d;
    dsp.lle.sr = SR_EXT_INT_ENABLE; // SR_INT_ENABLE = 0, SR_EXT_INT_ENABLE = 1
    // Also set a masked non-external pending exception (bit 4) to verify
    // `has_enabled_exception()` does not defeat idle fast-forwarding.
    dsp.lle.set_exception(ExceptionType::AccelRawWriteOverflow);

    // 3-block, 8-instruction pure polling cycle linked by JMP / JZ:
    //   0x002d: JMP 0x06c5
    //   0x06c5: LR $AR0, @0x0351
    //   0x06c7: LRI $WR0, #0x002f
    //   0x06c9: LR $AX0.H, @0x0352
    //   0x06cb: TSTAXH $AX0.H
    //   0x06cc: JZ 0x06ed
    //   0x06ed: LRI $WR0, #0xffff
    //   0x06ef: JMP 0x002d
    dsp.lle.dram[0x0351] = 0x0123;
    dsp.lle.dram[0x0352] = 0x0000;
    dsp.lle.iram[0x002d] = 0x029f; // JMP
    dsp.lle.iram[0x002e] = 0x06c5;
    dsp.lle.iram[0x06c5] = 0x00c0; // LR $AR0, @0x0351
    dsp.lle.iram[0x06c6] = 0x0351;
    dsp.lle.iram[0x06c7] = 0x0088; // LRI $WR0, #0x002f
    dsp.lle.iram[0x06c8] = 0x002f;
    dsp.lle.iram[0x06c9] = 0x00da; // LR $AX0.H, @0x0352
    dsp.lle.iram[0x06ca] = 0x0352;
    dsp.lle.iram[0x06cb] = 0x8600; // TSTAXH $AX0.H
    dsp.lle.iram[0x06cc] = 0x0295; // JZ 0x06ed
    dsp.lle.iram[0x06cd] = 0x06ed;
    dsp.lle.iram[0x06ed] = 0x0088; // LRI $WR0, #0xffff
    dsp.lle.iram[0x06ee] = 0xffff;
    dsp.lle.iram[0x06ef] = 0x029f; // JMP 0x002d
    dsp.lle.iram[0x06f0] = 0x002d;
    // External interrupt handler at 0x000e: LRI $AR1, #0xbeef; HALT
    dsp.lle.iram[0x000e] = 0x0081;
    dsp.lle.iram[0x000f] = 0xbeef;
    dsp.lle.iram[0x0010] = 0x0021;
    dsp.lle.invalidate_iram_cache();

    // Clone for single-cycle reference stepping.
    let mut ref_lle = dsp.lle.clone();
    let cycles = 50_003u64; // non-multiple of 8 to check partial-iteration remainder
    for _ in 0..cycles {
        ref_lle.step(&mut mem);
    }

    // Batched run_cycles must be 100% bit-exact with single-cycle stepping.
    dsp.lle.run_cycles(cycles, &mut mem);
    assert_eq!(dsp.lle, ref_lle);
    assert_eq!(dsp.lle.step_counter, cycles);
    assert!(dsp.lle.is_in_verified_idle_loop());
    assert_eq!(dsp.next_event(), NEVER);

    // Lazy catch-up must also match single-cycle stepping on this loop.
    assert!(lazy_matches_stepped(&dsp, 0, 20_000));

    // Asserting CR_EXTERNAL_INT must immediately wake the DSP and vector to 0x000e.
    dsp.write_mmio16(DSP_CONTROL, CR_INIT | CR_EXTERNAL_INT, 20_000, &mut mem);
    assert!(!dsp.lle.is_in_verified_idle_loop());
    assert_eq!(dsp.lle.pc, 0x000e);
    assert_ne!(dsp.next_event(), NEVER);
    dsp.catch_up(20_060, &mut mem);
    assert_eq!(dsp.lle.ar[1], 0xbeef);
    assert!(dsp.lle.is_halted());
}

#[test]
fn timed_lazy_catch_up_matches_single_cycle_stepping() {
    // 1. AudioInterface at 48 kHz and 32 kHz.
    let mut ai48 = AudioInterface::new();
    ai48.write32(AI_INTERRUPT_TIMING, 5, 0);
    ai48.write32(AI_CONTROL, AICR_PSTAT | AICR_AISFR | AICR_AIINTMSK, 0);
    assert!(lazy_matches_stepped(&ai48, 0, 60_000));

    let mut ai32 = AudioInterface::new();
    ai32.write32(AI_INTERRUPT_TIMING, 4, 0);
    ai32.write32(AI_CONTROL, AICR_PSTAT | AICR_AIINTMSK | AICR_AIDFR, 0);
    assert!(lazy_matches_stepped(&ai32, 0, 70_000));

    // 2. Full Dsp in LLE mode (free_dsp_rom boot + idle-loop fast-forward + AI timer).
    let mut dsp = Dsp::new(DspMode::Lle);
    let mut mem = TestMem::new();
    dsp.write_mmio16(DSP_CONTROL, CR_INIT | INT_DSP_MASK, 0, &mut mem);
    dsp.write_ai_mmio32(AI_INTERRUPT_TIMING, 2, 0);
    dsp.write_ai_mmio32(AI_CONTROL, AICR_PSTAT | AICR_AISFR | AICR_AIINTMSK, 0);
    assert!(lazy_matches_stepped(&dsp, 0, 25_000));
}

#[test]
fn dsp_state_round_trip_and_pinned_shape_hash() {
    let mut mem = TestMem::new();
    let mut orig = Dsp::new(DspMode::Lle);
    orig.write_mmio16(DSP_CONTROL, CR_INIT | INT_DSP_MASK, 0, &mut mem);
    orig.catch_up(600, &mut mem);
    orig.write_ai_mmio32(AI_VOLUME, 0x0000_8040, 600);
    orig.write_mmio16(AR_INFO, 0x0023, 600, &mut mem);
    orig.lle.dram[0x42] = 0x1337;
    orig.lle.iram[0x10] = 0x4c00;

    let mut save_io = StateIo::save();
    let mut to_save = orig.clone();
    to_save.state_section(&mut save_io);
    let bytes = save_io.into_bytes();

    let mut loaded = Dsp::new(DspMode::Hle);
    let mut load_io = StateIo::load(bytes);
    loaded.state_section(&mut load_io);
    assert_eq!(load_io.failed(), None);
    assert_eq!(loaded, orig);

    // Pin the exact DSP0 v1 savestate layout shape hash.
    let mut probe = StateIo::probe();
    Dsp::default().state_section(&mut probe);
    assert_eq!(probe.failed(), None);
    assert_eq!(probe.shape_hash(), 0xea63_86ff_2085_cdc1);
}

#[test]
fn lle_latched_external_int_survives_control_writes_and_fires_on_sbset() {
    use crate::lle::{CR_EXTERNAL_INT, SR_EXT_INT_ENABLE, SR_INT_ENABLE};

    let mut mem = TestMem::new();
    let mut dsp = Dsp::new(DspMode::Lle);
    dsp.lle.control_reg = CR_INIT;
    dsp.lle.pc = 0x0100;
    dsp.lle.sr = SR_INT_ENABLE; // SR_EXT_INT_ENABLE initially masked off

    // 0x0100: NOP; 0x0101: SBSET #0x05 (sets SR bit 11 = SR_EXT_INT_ENABLE); 0x0102: NOP; 0x0103: HALT
    dsp.lle.iram[0x0100] = 0x0000;
    dsp.lle.iram[0x0101] = 0x1305;
    dsp.lle.iram[0x0102] = 0x0000;
    dsp.lle.iram[0x0103] = 0x0021;
    // External interrupt vector 0x000e: LRI $AR2, #0xcafe; HALT
    dsp.lle.iram[0x000e] = 0x0082;
    dsp.lle.iram[0x000f] = 0xcafe;
    dsp.lle.iram[0x0010] = 0x0021;
    dsp.lle.invalidate_iram_cache();

    // CPU asserts CR_EXTERNAL_INT while masked, then writes DSP_CONTROL again without bit 1.
    dsp.write_mmio16(DSP_CONTROL, CR_INIT | CR_EXTERNAL_INT, 0, &mut mem);
    assert_ne!(dsp.lle.control_reg & CR_EXTERNAL_INT, 0);
    assert_eq!(dsp.lle.pc, 0x0100, "masked external int must not vector yet");
    dsp.write_mmio16(DSP_CONTROL, CR_INIT | INT_DSP_MASK, 0, &mut mem);
    assert_ne!(
        dsp.lle.control_reg & CR_EXTERNAL_INT,
        0,
        "subsequent non-reset control write must preserve latched CR_EXTERNAL_INT"
    );

    // Run until SBSET re-enables SR_EXT_INT_ENABLE; vector 0x000e must fire immediately.
    dsp.lle.run_cycles(20, &mut mem);
    assert!(dsp.lle.is_halted());
    assert_eq!(dsp.lle.ar[2], 0xcafe);
    assert_eq!(dsp.lle.control_reg & CR_EXTERNAL_INT, 0);
    assert_eq!(dsp.lle.sr & SR_EXT_INT_ENABLE, 0);
}

#[test]
fn dtk_adpcm_resamples_between_48khz_and_32khz_and_outputs_directly_without_aid() {
    let mut dsp = Dsp::new(DspMode::Lle);
    // Power-on defaults: AIS = 48 kHz (AISFR=1), AID = 32 kHz (AIDFR=1).
    assert_eq!(dsp.ai.ais_sample_rate(), AUDIO_48KHZ);
    assert_eq!(dsp.ai.aid_sample_rate(), AUDIO_32KHZ);

    let mut adpcm_block = [0u8; ONE_BLOCK_SIZE];
    for b in &mut adpcm_block[4..] {
        *b = 0x24;
    }

    // 3 blocks * 28 frames = 84 input frames @ 48 kHz -> exactly 56 output frames @ 32 kHz (112 i16).
    for _ in 0..3 {
        dsp.push_dtk_adpcm_block(&adpcm_block);
    }
    assert_eq!(dsp.dtk_fifo.len(), 56 * 2);

    // When PSTAT=1 and Audio DMA is disabled, DTK emits directly to audio_out scaled by AI_VOLUME.
    dsp.write_ai_mmio32(AI_VOLUME, 0x0000_ffff, 0);
    dsp.write_ai_mmio32(AI_CONTROL, AICR_PSTAT | AICR_AISFR | AICR_AIDFR, 0);
    dsp.audio_out.clear();
    for _ in 0..3 {
        dsp.push_dtk_adpcm_block(&adpcm_block);
    }
    assert_eq!(dsp.audio_out.len(), 56 * 2);
    assert!(dsp.audio_out.iter().any(|&s| s != 0));

    // Also verify 32 kHz AIS -> 48 kHz AID (2:3 upsampling): 28 input frames -> 42 output frames (84 i16).
    dsp.write_ai_mmio32(AI_CONTROL, AICR_PSTAT, 0); // AISFR=0 (32 kHz), AIDFR=0 (48 kHz)
    dsp.audio_out.clear();
    dsp.push_dtk_adpcm_block(&adpcm_block);
    assert_eq!(dsp.audio_out.len(), 42 * 2);
}
