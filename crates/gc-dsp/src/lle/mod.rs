//! Low-level emulation (LLE) of the Nintendo GameCube Macronix 16-bit DSP.
//!
//! Reference: Dolphin `Core/DSP/*` and `Core/HW/DSPLLE/*` (GPL-2.0-or-later,
//! with additional copyrights by Duddie & Tratax).
//!
//! Boots directly from Dolphin's embedded legal `free_dsp_rom` v0.4 (8 KiB
//! IROM + 4 KiB coefficient DROM). Uses a pre-decoded IRAM/IROM instruction
//! cache and statically analyzed, fixed-point-verified pure wait-loop O(1)
//! fast-forwarding (100% bit-identical to single-cycle stepping).

pub mod memory;
pub mod ops;

use forge_state::{StateIo, Stateful};
use gc_types::DmaMemory;

use crate::accelerator::Accelerator;
use crate::lle::ops::{CompiledLoop, DecodedInst};
use crate::roms::{
    DSP_COEF_WORDS, DSP_DRAM_WORDS, DSP_IRAM_WORDS, DSP_IROM_WORDS, load_coef, load_irom,
};

/// Reset vector address in DSP instruction space (start of 8 KiB IROM).
pub const DSP_RESET_VECTOR: u16 = 0x8000;

/// Hardware stack depth for each of the 4 DSP stacks (`ST0..ST3`).
pub const DSP_STACK_DEPTH: usize = 32;

/// Mask for hardware stack pointers.
pub const DSP_STACK_MASK: u8 = 0x1f;

/// `HALT` opcode used to fill IRAM on power-on.
pub const OPCODE_HALT: u16 = 0x0021;

// DSP control register bits shared with `0xCC00_500A` (mask `0x0C07`).
/// DSP reset bit (`bit 0`).
pub const CR_RESET: u16 = 0x0001;
/// External interrupt from CPU (`bit 1`).
pub const CR_EXTERNAL_INT: u16 = 0x0002;
/// DSP halt bit (`bit 2`).
pub const CR_HALT: u16 = 0x0004;
/// Init ucode busy bit (`bit 10`).
pub const CR_INIT_CODE: u16 = 0x0400;
/// DSP init trigger bit (`bit 11`).
pub const CR_INIT: u16 = 0x0800;

// DSP status register (`SR`) flag bits.
/// Carry flag (`0x0001`).
pub const SR_CARRY: u16 = 0x0001;
/// Arithmetic overflow flag (`0x0002`).
pub const SR_OVERFLOW: u16 = 0x0002;
/// Arithmetic zero flag (`0x0004`).
pub const SR_ARITH_ZERO: u16 = 0x0004;
/// Sign / negative flag (`0x0008`).
pub const SR_SIGN: u16 = 0x0008;
/// Result exceeds signed 32-bit range (`0x0010`).
pub const SR_OVER_S32: u16 = 0x0010;
/// Top two bits of mid accumulator / AXH are equal (`0x0020`).
pub const SR_TOP2BITS: u16 = 0x0020;
/// Logic zero flag (`0x0040`).
pub const SR_LOGIC_ZERO: u16 = 0x0040;
/// Sticky arithmetic overflow flag (`0x0080`).
pub const SR_OVERFLOW_STICKY: u16 = 0x0080;
/// Reserved bit (always reads as 0) (`0x0100`).
pub const SR_100: u16 = 0x0100;
/// Internal interrupt enable (`0x0200`).
pub const SR_INT_ENABLE: u16 = 0x0200;
/// External interrupt enable (`0x0800`).
pub const SR_EXT_INT_ENABLE: u16 = 0x0800;
/// Multiply mode: `0` = shift left by 1 (x2), `1` = normal (`0x2000`).
pub const SR_MUL_MODIFY: u16 = 0x2000;
/// 40-bit saturation / sign-extension mode (`0` = 16-bit, `1` = 40-bit) (`0x4000`).
pub const SR_40_MODE_BIT: u16 = 0x4000;
/// Unsigned multiply mode for `MULX` family (`0x8000`).
pub const SR_MUL_UNSIGNED: u16 = 0x8000;
/// Bits cleared and recomputed by arithmetic / comparison instructions (`0x003F`).
pub const SR_CMP_MASK: u16 = 0x003f;

// DSP register numbers (0x00..=0x1F).
/// Address register 0 (`AR0`).
pub const DSP_REG_AR0: usize = 0x00;
/// Address register 3 (`AR3`).
pub const DSP_REG_AR3: usize = 0x03;
/// Index register 0 (`IX0`).
pub const DSP_REG_IX0: usize = 0x04;
/// Index register 3 (`IX3`).
pub const DSP_REG_IX3: usize = 0x07;
/// Wrap register 0 (`WR0`).
pub const DSP_REG_WR0: usize = 0x08;
/// Wrap register 3 (`WR3`).
pub const DSP_REG_WR3: usize = 0x0b;
/// Stack register 0 (`ST0`, call stack).
pub const DSP_REG_ST0: usize = 0x0c;
/// Stack register 3 (`ST3`, loop counter stack).
pub const DSP_REG_ST3: usize = 0x0f;
/// Accumulator 0 high 8-bit sign-extended (`ACH0`).
pub const DSP_REG_ACH0: usize = 0x10;
/// Accumulator 1 high 8-bit sign-extended (`ACH1`).
pub const DSP_REG_ACH1: usize = 0x11;
/// Configuration / page register (`CR`, top 8 bits for `LRS`/`SRS`).
pub const DSP_REG_CR: usize = 0x12;
/// Status register (`SR`).
pub const DSP_REG_SR: usize = 0x13;
/// Product register low (`PRODL`).
pub const DSP_REG_PRODL: usize = 0x14;
/// Product register mid (`PRODM`).
pub const DSP_REG_PRODM: usize = 0x15;
/// Product register high (`PRODH`).
pub const DSP_REG_PRODH: usize = 0x16;
/// Product register mid2 (`PRODM2`).
pub const DSP_REG_PRODM2: usize = 0x17;
/// Secondary accumulator 0 low (`AXL0`).
pub const DSP_REG_AXL0: usize = 0x18;
/// Secondary accumulator 1 low (`AXL1`).
pub const DSP_REG_AXL1: usize = 0x19;
/// Secondary accumulator 0 high (`AXH0`).
pub const DSP_REG_AXH0: usize = 0x1a;
/// Secondary accumulator 1 high (`AXH1`).
pub const DSP_REG_AXH1: usize = 0x1b;
/// Accumulator 0 low (`ACL0`).
pub const DSP_REG_ACL0: usize = 0x1c;
/// Accumulator 1 low (`ACL1`).
pub const DSP_REG_ACL1: usize = 0x1d;
/// Accumulator 0 mid (`ACM0`).
pub const DSP_REG_ACM0: usize = 0x1e;
/// Accumulator 1 mid (`ACM1`).
pub const DSP_REG_ACM1: usize = 0x1f;

// DSP IFX internal register addresses (low 8 bits of `0xFF00..=0xFFFF`).
/// First ADPCM predictor coefficient register (`0xFFA0..=0xFFAF`).
pub const IFX_COEF_A1_0: usize = 0xa0;
/// DSP DMA control register (`0xFFC9`).
pub const IFX_DSCR: usize = 0xc9;
/// DSP DMA block length in bytes (`0xFFCB`; writing triggers DMA).
pub const IFX_DSBL: usize = 0xcb;
/// DSP DMA internal address (`0xFFCD`, in 16-bit words).
pub const IFX_DSPA: usize = 0xcd;
/// DSP DMA external MEM1 address high (`0xFFCE`).
pub const IFX_DSMAH: usize = 0xce;
/// DSP DMA external MEM1 address low (`0xFFCF`).
pub const IFX_DSMAL: usize = 0xcf;
/// Accelerator sample format (`0xFFD1`).
pub const IFX_FORMAT: usize = 0xd1;
/// Accelerator raw ARAM access (`0xFFD3`).
pub const IFX_ACDRAW: usize = 0xd3;
/// Accelerator loop start address high (`0xFFD4`).
pub const IFX_ACSAH: usize = 0xd4;
/// Accelerator loop start address low (`0xFFD5`).
pub const IFX_ACSAL: usize = 0xd5;
/// Accelerator loop end address high (`0xFFD6`).
pub const IFX_ACEAH: usize = 0xd6;
/// Accelerator loop end address low (`0xFFD7`).
pub const IFX_ACEAL: usize = 0xd7;
/// Accelerator current address high (`0xFFD8`).
pub const IFX_ACCAH: usize = 0xd8;
/// Accelerator current address low (`0xFFD9`).
pub const IFX_ACCAL: usize = 0xd9;
/// Accelerator ADPCM predictor/scale (`0xFFDA`).
pub const IFX_PRED_SCALE: usize = 0xda;
/// Accelerator ADPCM history `y[n-1]` (`0xFFDB`).
pub const IFX_YN1: usize = 0xdb;
/// Accelerator ADPCM history `y[n-2]` (`0xFFDC`).
pub const IFX_YN2: usize = 0xdc;
/// Accelerator decoded sample read (`0xFFDD`).
pub const IFX_ACDSAMP: usize = 0xdd;
/// Accelerator PCM gain (`0xFFDE`).
pub const IFX_GAIN: usize = 0xde;
/// Accelerator MMIO PCM input (`0xFFDF`).
pub const IFX_ACIN: usize = 0xdf;
/// ARAM DMA request mask (`0xFFEF`).
pub const IFX_AMDM: usize = 0xef;
/// DSP interrupt request to CPU (`0xFFFB`, bit 0 triggers `INT_DSP`).
pub const IFX_DIRQ: usize = 0xfb;
/// DSP-to-CPU mailbox high (`0xFFFC`).
pub const IFX_DMBH: usize = 0xfc;
/// DSP-to-CPU mailbox low (`0xFFFD`).
pub const IFX_DMBL: usize = 0xfd;
/// CPU-to-DSP mailbox high (`0xFFFE`).
pub const IFX_CMBH: usize = 0xfe;
/// CPU-to-DSP mailbox low (`0xFFFF`).
pub const IFX_CMBL: usize = 0xff;

/// Hardware stack selectors corresponding to `ST0..ST3`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum StackReg {
    /// Call / return address stack (`ST0`).
    Call = 0,
    /// Data / saved SR stack (`ST1`).
    Data = 1,
    /// Loop end address stack (`ST2`).
    LoopAddress = 2,
    /// Loop iteration counter stack (`ST3`).
    LoopCounter = 3,
}

/// DSP hardware exception vector indices (`vector PC = index * 2`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ExceptionType {
    /// Stack overflow/underflow (`0x0002`).
    StackOverflow = 1,
    /// Accelerator raw read overflow (`0x0006`).
    AccelRawReadOverflow = 3,
    /// Accelerator raw write overflow (`0x0008`).
    AccelRawWriteOverflow = 4,
    /// Accelerator sample read loop overflow (`0x000A`).
    AccelSampleReadOverflow = 5,
    /// External interrupt from Gekko CPU (`0x000E`).
    ExternalInterrupt = 7,
}

/// Mailbox channel selector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mailbox {
    /// CPU -> DSP mailbox (`CMBH`/`CMBL`).
    Cpu,
    /// DSP -> CPU mailbox (`DMBH`/`DMBL`).
    Dsp,
}

/// Full Macronix 16-bit DSP LLE processor state.
#[derive(Clone, Debug)]
pub struct DspLle {
    /// Address registers `AR0..AR3`.
    pub ar: [u16; 4],
    /// Indexing / increment registers `IX0..IX3`.
    pub ix: [u16; 4],
    /// Address wrapping registers `WR0..WR3` (initialized to `0xFFFF`).
    pub wr: [u16; 4],
    /// Stack top registers `ST0..ST3`.
    pub st: [u16; 4],
    /// Configuration / short-addressing page register (`CR`, low 8 bits).
    pub cr: u16,
    /// Status register (`SR`).
    pub sr: u16,
    /// Product register low part (`PRODL`).
    pub prod_l: u16,
    /// Product register mid part (`PRODM`).
    pub prod_m: u16,
    /// Product register high 8-bit part (`PRODH`).
    pub prod_h: u16,
    /// Product register mid2 carry part (`PRODM2`).
    pub prod_m2: u16,
    /// Secondary accumulator low parts `AX0.L`, `AX1.L`.
    pub ax_l: [u16; 2],
    /// Secondary accumulator high parts `AX0.H`, `AX1.H`.
    pub ax_h: [u16; 2],
    /// Primary 40-bit accumulators `AC0`, `AC1`, stored sign-extended in `i64`.
    pub ac: [i64; 2],
    /// Program counter (`0x0000..=0x0FFF` IRAM, `0x8000..=0x8FFF` IROM).
    pub pc: u16,
    /// Shared DSP control register bits (`CR_RESET`, `CR_EXTERNAL_INT`, `CR_HALT`, `CR_INIT_CODE`, `CR_INIT`).
    pub control_reg: u16,
    /// Hardware stack pointers for `ST0..ST3`.
    pub reg_stack_ptrs: [u8; 4],
    /// Hardware stacks (`4 x 32` words).
    pub reg_stacks: [[u16; DSP_STACK_DEPTH]; 4],
    /// Pending exception bitmask (bits 1..=7).
    pub exceptions: u8,
    /// Internal IFX hardware registers (`0xFF00..=0xFFFF`).
    pub ifx_regs: [u16; 256],
    /// Hardware ARAM / ADPCM accelerator.
    pub accelerator: Accelerator,
    /// CPU -> DSP 32-bit mailbox (bit 31 = unread flag).
    pub mailbox_cpu: u32,
    /// DSP -> CPU 32-bit mailbox (bit 31 = unread flag).
    pub mailbox_dsp: u32,
    /// Instruction RAM (4,096 words = 8 KiB).
    pub iram: Box<[u16; DSP_IRAM_WORDS]>,
    /// Data RAM (4,096 words = 8 KiB).
    pub dram: Box<[u16; DSP_DRAM_WORDS]>,
    /// Embedded legal free DSP IROM v0.4 (4,096 words = 8 KiB, immutable).
    pub irom: Box<[u16; DSP_IROM_WORDS]>,
    /// Embedded legal free DSP DROM v0.4 (2,048 words = 4 KiB, immutable).
    pub coef: Box<[u16; DSP_COEF_WORDS]>,
    /// Latch set when the DSP writes `1` to `IFX_DIRQ` (`0xFFFB`), polled by `Dsp`.
    pub irq_requested: bool,
    /// Total executed DSP instructions (diagnostic counter).
    pub step_counter: u64,
    /// Pre-decoded IRAM instruction cache (derived from `iram`, excluded from savestates/eq).
    pub(crate) iram_decoded: Box<[DecodedInst; DSP_IRAM_WORDS]>,
    /// Pre-decoded IROM instruction cache (derived from `irom`, excluded from savestates/eq).
    pub(crate) irom_decoded: Box<[DecodedInst; DSP_IROM_WORDS]>,
    /// Per-word straight-line loop and dead-SR metadata for IRAM (derived, excluded from savestates/eq).
    pub(crate) iram_flags: Box<[u8; DSP_IRAM_WORDS]>,
    /// Per-word straight-line loop and dead-SR metadata for IROM (derived, excluded from savestates/eq).
    pub(crate) irom_flags: Box<[u8; DSP_IROM_WORDS]>,
    /// Direct-mapped cache of compiled straight-line hardware loop bodies (`<= 32` instructions).
    pub(crate) hw_loop_cache: Box<[CompiledLoop; 64]>,
    /// Monotonic counter incremented on every IRAM invalidation (derived, excluded from savestates/eq).
    pub(crate) iram_gen: u32,
    /// Fixed-point-verified pure idle wait loop `(entry_pc, loop_cycles)`, cleared on any external event.
    pub(crate) verified_idle: Option<(u16, u8)>,
}

impl PartialEq for DspLle {
    fn eq(&self, other: &Self) -> bool {
        self.ar == other.ar
            && self.ix == other.ix
            && self.wr == other.wr
            && self.st == other.st
            && self.cr == other.cr
            && self.sr == other.sr
            && self.prod_l == other.prod_l
            && self.prod_m == other.prod_m
            && self.prod_h == other.prod_h
            && self.prod_m2 == other.prod_m2
            && self.ax_l == other.ax_l
            && self.ax_h == other.ax_h
            && self.ac == other.ac
            && self.pc == other.pc
            && self.control_reg == other.control_reg
            && self.reg_stack_ptrs == other.reg_stack_ptrs
            && self.reg_stacks == other.reg_stacks
            && self.exceptions == other.exceptions
            && self.ifx_regs == other.ifx_regs
            && self.accelerator == other.accelerator
            && self.mailbox_cpu == other.mailbox_cpu
            && self.mailbox_dsp == other.mailbox_dsp
            && self.iram == other.iram
            && self.dram == other.dram
            && self.irom == other.irom
            && self.coef == other.coef
            && self.irq_requested == other.irq_requested
            && self.step_counter == other.step_counter
    }
}

impl Eq for DspLle {}

impl Default for DspLle {
    fn default() -> Self {
        Self::new()
    }
}

impl Stateful for DspLle {
    fn state(&mut self, io: &mut StateIo) {
        self.ar.state(io);
        self.ix.state(io);
        self.wr.state(io);
        self.st.state(io);
        self.cr.state(io);
        self.sr.state(io);
        self.prod_l.state(io);
        self.prod_m.state(io);
        self.prod_h.state(io);
        self.prod_m2.state(io);
        self.ax_l.state(io);
        self.ax_h.state(io);
        self.ac.state(io);
        self.pc.state(io);
        self.control_reg.state(io);
        self.reg_stack_ptrs.state(io);
        self.reg_stacks.state(io);
        self.exceptions.state(io);
        self.ifx_regs.state(io);
        self.accelerator.state(io);
        self.mailbox_cpu.state(io);
        self.mailbox_dsp.state(io);
        self.iram.state(io);
        self.dram.state(io);
        self.irq_requested.state(io);
        self.step_counter.state(io);
        // `irom`, `coef` are immutable embedded ROMs; decoded caches & `verified_idle` are derived.
        if io.loading() {
            self.invalidate_iram_cache();
        }
    }
}

impl DspLle {
    /// Creates a new Macronix DSP LLE instance preloaded with Dolphin's legal
    /// `free_dsp_rom` v0.4.
    #[must_use]
    pub fn new() -> Self {
        let iram = Box::new([OPCODE_HALT; DSP_IRAM_WORDS]);
        let irom = load_irom();
        let mut iram_decoded = Box::new([DecodedInst::NOP; DSP_IRAM_WORDS]);
        let mut irom_decoded = Box::new([DecodedInst::NOP; DSP_IROM_WORDS]);
        let mut iram_flags = Box::new([0u8; DSP_IRAM_WORDS]);
        let mut irom_flags = Box::new([0u8; DSP_IROM_WORDS]);
        ops::decode_imem_bank(&iram, &mut iram_decoded, &mut iram_flags, 0x0000);
        ops::decode_imem_bank(&irom, &mut irom_decoded, &mut irom_flags, 0x8000);

        let mut dsp = Self {
            ar: [0; 4],
            ix: [0; 4],
            wr: [0xffff; 4],
            st: [0; 4],
            cr: 0,
            sr: SR_INT_ENABLE | SR_EXT_INT_ENABLE,
            prod_l: 0,
            prod_m: 0,
            prod_h: 0,
            prod_m2: 0,
            ax_l: [0; 2],
            ax_h: [0; 2],
            ac: [0; 2],
            pc: DSP_RESET_VECTOR,
            control_reg: CR_INIT | CR_HALT,
            reg_stack_ptrs: [0; 4],
            reg_stacks: [[0; DSP_STACK_DEPTH]; 4],
            exceptions: 0,
            ifx_regs: [0; 256],
            accelerator: Accelerator::new(),
            mailbox_cpu: 0,
            mailbox_dsp: 0,
            iram,
            dram: Box::new([0; DSP_DRAM_WORDS]),
            irom,
            coef: load_coef(),
            irq_requested: false,
            step_counter: 0,
            iram_decoded,
            irom_decoded,
            iram_flags,
            irom_flags,
            hw_loop_cache: Box::new([CompiledLoop::EMPTY; 64]),
            iram_gen: 0,
            verified_idle: None,
        };
        dsp.reset_vector();
        dsp
    }

    /// Rebuilds the pre-decoded IRAM instruction cache and pure wait-loop metadata.
    ///
    /// Called automatically on IRAM DMA, reset, and savestate load. Call after any
    /// direct write to `self.iram` in tests.
    pub fn invalidate_iram_cache(&mut self) {
        ops::decode_imem_bank(&self.iram, &mut self.iram_decoded, &mut self.iram_flags, 0x0000);
        self.hw_loop_cache.fill(CompiledLoop::EMPTY);
        self.iram_gen = self.iram_gen.wrapping_add(1);
        self.verified_idle = None;
    }

    /// Performs a full power-on reset of DSP LLE state (preserving embedded ROMs).
    pub fn hard_reset(&mut self) {
        self.ar = [0; 4];
        self.ix = [0; 4];
        self.wr = [0xffff; 4];
        self.st = [0; 4];
        self.cr = 0;
        self.sr = SR_INT_ENABLE | SR_EXT_INT_ENABLE;
        self.prod_l = 0;
        self.prod_m = 0;
        self.prod_h = 0;
        self.prod_m2 = 0;
        self.ax_l = [0; 2];
        self.ax_h = [0; 2];
        self.ac = [0; 2];
        self.pc = DSP_RESET_VECTOR;
        self.control_reg = CR_INIT | CR_HALT;
        self.reg_stack_ptrs = [0; 4];
        self.reg_stacks = [[0; DSP_STACK_DEPTH]; 4];
        self.exceptions = 0;
        self.ifx_regs.fill(0);
        self.accelerator.reset();
        self.mailbox_cpu = 0;
        self.mailbox_dsp = 0;
        self.iram.fill(OPCODE_HALT);
        self.dram.fill(0);
        self.irq_requested = false;
        self.step_counter = 0;
        self.invalidate_iram_cache();
    }

    /// Takes the DSP reset vector (`PC = 0x8000`, `WR0..3 = 0xFFFF`), matching
    /// Dolphin's `SDSP::Reset()`.
    pub fn reset_vector(&mut self) {
        self.pc = DSP_RESET_VECTOR;
        self.wr = [0xffff; 4];
        self.verified_idle = None;
    }

    /// Returns true if the DSP is currently halted (`CR_HALT` set).
    #[inline]
    #[must_use]
    pub const fn is_halted(&self) -> bool {
        (self.control_reg & CR_HALT) != 0
    }

    /// Returns true if any pending exception is currently enabled to fire
    /// (bit 7 external interrupt is always unmasked by `SR_INT_ENABLE`; bits 1..=6
    /// require `SR_INT_ENABLE`, and a pending `CR_EXTERNAL_INT` fires once
    /// `SR_EXT_INT_ENABLE` is set).
    #[inline(always)]
    #[must_use]
    pub const fn has_enabled_exception(&self) -> bool {
        let mask = if (self.sr & SR_INT_ENABLE) != 0 { 0xfe } else { 0x80 };
        (self.exceptions & mask) != 0
            || ((self.control_reg & CR_EXTERNAL_INT) != 0 && (self.sr & SR_EXT_INT_ENABLE) != 0)
    }

    /// Returns true if the DSP is currently parked in a fixed-point-verified pure
    /// idle wait loop that cannot exit until an external mailbox, control, or
    /// interrupt event arrives.
    #[inline]
    #[must_use]
    pub const fn is_in_verified_idle_loop(&self) -> bool {
        self.verified_idle.is_some() && !self.has_enabled_exception()
    }

    /// Returns the monotonic IRAM invalidation generation counter (for external JIT caches).
    #[inline(always)]
    #[must_use]
    pub const fn iram_gen(&self) -> u32 {
        self.iram_gen
    }

    /// Returns the currently verified pure idle loop `(entry_pc, loop_cycles)`, if any.
    #[inline(always)]
    #[must_use]
    pub const fn verified_idle(&self) -> Option<(u16, u8)> {
        self.verified_idle
    }

    /// Returns the pre-decoded instruction at `pc` from the IRAM/IROM decode cache.
    #[inline(always)]
    #[must_use]
    pub fn decoded_inst(&self, pc: u16) -> DecodedInst {
        ops::fetch_decoded(self, pc)
    }

    /// If `self.pc` is a statically-tagged pure wait-loop entry and `cycles >= 2`,
    /// verifies fixed-point idempotence and fast-forwards exact iterations, returning
    /// `Some(remaining_cycles)`. Returns `None` if `self.pc` is not a wait-loop entry.
    #[inline]
    pub fn try_verify_idle_at_pc(&mut self, cycles: u64, dma: &mut dyn DmaMemory) -> Option<u64> {
        if self.has_enabled_exception() || cycles < 2 {
            return None;
        }
        let pc = self.pc;
        if let Some((loop_pc, loop_len)) = self.verified_idle {
            if loop_pc == pc {
                let len = u64::from(loop_len);
                if cycles >= len {
                    let skip = (cycles / len) * len;
                    self.step_counter = self.step_counter.wrapping_add(skip);
                    return Some(cycles - skip);
                }
                return Some(cycles);
            }
            self.verified_idle = None;
        }
        let inst = ops::fetch_decoded(self, pc);
        let max_len = inst.wait_meta & 0x1f;
        if max_len == 0 {
            return None;
        }
        Some(ops::try_verify_idle_loop(self, pc, max_len, cycles, dma))
    }

    /// Executes a single DSP instruction (1 DSP cycle at 81 MHz).
    #[inline]
    pub fn step(&mut self, dma: &mut dyn DmaMemory) {
        ops::step_one(self, dma);
    }

    /// Runs `cycles` DSP cycles (at 81 MHz), returning early if halted.
    ///
    /// Uses pre-decoded IRAM/IROM instructions and exact-iteration O(1)
    /// fast-forwarding for fixed-point-verified pure wait loops so the final
    /// architectural state (including `pc` and `step_counter`) is 100%
    /// bit-identical to stepping one cycle at a time.
    #[inline]
    pub fn run_cycles(&mut self, cycles: u64, dma: &mut dyn DmaMemory) {
        ops::run_cycles(self, cycles, dma);
    }

    /// Handles a write to the DSP-owned bits (`0x0C07`) of `DSP_CONTROL` (`0xCC00_500A`).
    /// Returns true if `CR_INIT_CODE` was freshly asserted (caller should schedule clear timer).
    pub fn write_control_register(&mut self, mut val: u16, dma: &mut dyn DmaMemory) -> bool {
        val &= crate::DSP_CONTROL_MASK;
        self.verified_idle = None;
        let mut started_init = false;

        let prev_ext_int = self.control_reg & CR_EXTERNAL_INT;
        if (val & CR_RESET) != 0 {
            self.reset_vector();
            val &= !CR_RESET;
        } else {
            // Preserve a latched pending external interrupt until the DSP accepts it
            // with `SR_EXT_INT_ENABLE == 1` (Zelda ucode masks ext ints in critical sections).
            val |= prev_ext_int;
        }

        // Clearing `CR_INIT` triggers the hardware boot DMA of init ucode from `0x0100_0000`.
        if (self.control_reg & CR_INIT) != 0 && (val & CR_INIT) == 0 {
            self.pc = 0;
            self.dma_to_iram(0, 0x0100_0000, 0x1000, dma);
            val &= !CR_INIT;
            val |= CR_INIT_CODE;
            started_init = true;
        }

        self.control_reg = val;

        if (val & CR_EXTERNAL_INT) != 0 {
            self.check_external_interrupt();
            self.check_exceptions();
        }

        started_init
    }

    /// Returns the DSP-owned control register value.
    #[must_use]
    pub const fn read_control_register(&self) -> u16 {
        self.control_reg
    }

    /// Clears `CR_INIT_CODE` once the hardware init timer expires.
    pub fn clear_init_code(&mut self) {
        self.control_reg &= !CR_INIT_CODE;
    }

    /// Consumes and clears the `DSP_DIRQ` interrupt request latch.
    #[inline]
    pub fn take_irq_request(&mut self) -> bool {
        let req = self.irq_requested;
        self.irq_requested = false;
        req
    }
}
