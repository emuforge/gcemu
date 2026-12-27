//! Gekko PowerPC 750CXe register definitions, SPR indices, and bitfield masks.
//!
//! Bit positions use standard Rust LSB-0 numbering (bit 0 = LSB, bit 31 = MSB),
//! with PowerPC MSB-0 equivalents noted in doc comments where helpful.

use forge_state::{StateIo, Stateful, state_struct};

/// Retail Nintendo GameCube Gekko 2.4e (HW2) Processor Version Register value.
pub const GEKKO_PVR: u32 = 0x0008_3214;

/// Default `HID1` value indicating 3x bus-to-core clock multiplier (162 -> 486 MHz).
pub const GEKKO_HID1_DEFAULT: u32 = 0x8000_0000;

/// Default retail Gekko Electronic Chip ID values (`ECID_U`, `ECID_M`, `ECID_L`).
pub const GEKKO_ECID_U: u32 = 0x0D96_E200;
/// Middle 32 bits of retail Gekko Electronic Chip ID.
pub const GEKKO_ECID_M: u32 = 0x1840_C00D;
/// Lower 32 bits of retail Gekko Electronic Chip ID.
pub const GEKKO_ECID_L: u32 = 0x82BB_08E8;

/// Special Purpose Register (SPR) numbers for the IBM Gekko PowerPC 750CXe.
pub mod spr {
    /// Fixed-point exception register (`XER`).
    pub const XER: usize = 1;
    /// Link register (`LR`).
    pub const LR: usize = 8;
    /// Count register (`CTR`).
    pub const CTR: usize = 9;
    /// Data Storage Interrupt Status Register (`DSISR`).
    pub const DSISR: usize = 18;
    /// Data Address Register (`DAR`).
    pub const DAR: usize = 19;
    /// Decrementer (`DEC`).
    pub const DEC: usize = 22;
    /// Storage Description Register 1 (`SDR1`, page table base and mask).
    pub const SDR1: usize = 25;
    /// Machine Status Save/Restore Register 0 (`SRR0`).
    pub const SRR0: usize = 26;
    /// Machine Status Save/Restore Register 1 (`SRR1`).
    pub const SRR1: usize = 27;
    /// Time Base Lower, read-only via `mftb` (`TBL`).
    pub const TL: usize = 268;
    /// Time Base Upper, read-only via `mftb` (`TBU`).
    pub const TU: usize = 269;
    /// OS General Purpose SPR 0 (`SPRG0`).
    pub const SPRG0: usize = 272;
    /// OS General Purpose SPR 1 (`SPRG1`).
    pub const SPRG1: usize = 273;
    /// OS General Purpose SPR 2 (`SPRG2`).
    pub const SPRG2: usize = 274;
    /// OS General Purpose SPR 3 (`SPRG3`).
    pub const SPRG3: usize = 275;
    /// Address Space Register (`ASR`).
    pub const ASR: usize = 280;
    /// External Access Register (`EAR`).
    pub const EAR: usize = 282;
    /// Time Base Lower, supervisor write (`TBL_W`).
    pub const TL_W: usize = 284;
    /// Time Base Upper, supervisor write (`TBU_W`).
    pub const TU_W: usize = 285;
    /// Processor Version Register (`PVR`, read-only).
    pub const PVR: usize = 287;

    /// Instruction BAT 0 Upper (`IBAT0U`).
    pub const IBAT0U: usize = 528;
    /// Instruction BAT 0 Lower (`IBAT0L`).
    pub const IBAT0L: usize = 529;
    /// Instruction BAT 1 Upper (`IBAT1U`).
    pub const IBAT1U: usize = 530;
    /// Instruction BAT 1 Lower (`IBAT1L`).
    pub const IBAT1L: usize = 531;
    /// Instruction BAT 2 Upper (`IBAT2U`).
    pub const IBAT2U: usize = 532;
    /// Instruction BAT 2 Lower (`IBAT2L`).
    pub const IBAT2L: usize = 533;
    /// Instruction BAT 3 Upper (`IBAT3U`).
    pub const IBAT3U: usize = 534;
    /// Instruction BAT 3 Lower (`IBAT3L`).
    pub const IBAT3L: usize = 535;

    /// Data BAT 0 Upper (`DBAT0U`).
    pub const DBAT0U: usize = 536;
    /// Data BAT 0 Lower (`DBAT0L`).
    pub const DBAT0L: usize = 537;
    /// Data BAT 1 Upper (`DBAT1U`).
    pub const DBAT1U: usize = 538;
    /// Data BAT 1 Lower (`DBAT1L`).
    pub const DBAT1L: usize = 539;
    /// Data BAT 2 Upper (`DBAT2U`).
    pub const DBAT2U: usize = 540;
    /// Data BAT 2 Lower (`DBAT2L`).
    pub const DBAT2L: usize = 541;
    /// Data BAT 3 Upper (`DBAT3U`).
    pub const DBAT3U: usize = 542;
    /// Data BAT 3 Lower (`DBAT3L`).
    pub const DBAT3L: usize = 543;

    /// High Instruction BAT 4 Upper (`IBAT4U`, enabled by `HID4.SBE`).
    pub const IBAT4U: usize = 560;
    /// High Instruction BAT 4 Lower (`IBAT4L`).
    pub const IBAT4L: usize = 561;
    /// High Instruction BAT 5 Upper (`IBAT5U`).
    pub const IBAT5U: usize = 562;
    /// High Instruction BAT 5 Lower (`IBAT5L`).
    pub const IBAT5L: usize = 563;
    /// High Instruction BAT 6 Upper (`IBAT6U`).
    pub const IBAT6U: usize = 564;
    /// High Instruction BAT 6 Lower (`IBAT6L`).
    pub const IBAT6L: usize = 565;
    /// High Instruction BAT 7 Upper (`IBAT7U`).
    pub const IBAT7U: usize = 566;
    /// High Instruction BAT 7 Lower (`IBAT7L`).
    pub const IBAT7L: usize = 567;

    /// High Data BAT 4 Upper (`DBAT4U`, enabled by `HID4.SBE`).
    pub const DBAT4U: usize = 568;
    /// High Data BAT 4 Lower (`DBAT4L`).
    pub const DBAT4L: usize = 569;
    /// High Data BAT 5 Upper (`DBAT5U`).
    pub const DBAT5U: usize = 570;
    /// High Data BAT 5 Lower (`DBAT5L`).
    pub const DBAT5L: usize = 571;
    /// High Data BAT 6 Upper (`DBAT6U`).
    pub const DBAT6U: usize = 572;
    /// High Data BAT 6 Lower (`DBAT6L`).
    pub const DBAT6L: usize = 573;
    /// High Data BAT 7 Upper (`DBAT7U`).
    pub const DBAT7U: usize = 574;
    /// High Data BAT 7 Lower (`DBAT7L`).
    pub const DBAT7L: usize = 575;

    /// Graphics Quantization Register 0 (`GQR0`..`GQR7` are 912..=919).
    pub const GQR0: usize = 912;
    /// Graphics Quantization Register 7 (`GQR7`).
    pub const GQR7: usize = 919;

    /// Hardware Implementation-Dependent Register 2 (`HID2`, Gekko extensions).
    pub const HID2: usize = 920;
    /// Write Pipe Address Register (`WPAR`).
    pub const WPAR: usize = 921;
    /// Locked L1 Cache DMA Upper Register (`DMA_U`).
    pub const DMAU: usize = 922;
    /// Locked L1 Cache DMA Lower Register (`DMA_L`).
    pub const DMAL: usize = 923;
    /// Electronic Chip ID Upper (`ECID_U`).
    pub const ECID_U: usize = 924;
    /// Electronic Chip ID Middle (`ECID_M`).
    pub const ECID_M: usize = 925;
    /// Electronic Chip ID Lower (`ECID_L`).
    pub const ECID_L: usize = 926;

    /// User Monitor Mode Control Register 0 (`UMMCR0`).
    pub const UMMCR0: usize = 936;
    /// User Performance Monitor Counter 1 (`UPMC1`).
    pub const UPMC1: usize = 937;
    /// User Performance Monitor Counter 2 (`UPMC2`).
    pub const UPMC2: usize = 938;
    /// User Sampled Instruction Address (`USIA`).
    pub const USIA: usize = 939;
    /// User Monitor Mode Control Register 1 (`UMMCR1`).
    pub const UMMCR1: usize = 940;
    /// User Performance Monitor Counter 3 (`UPMC3`).
    pub const UPMC3: usize = 941;
    /// User Performance Monitor Counter 4 (`UPMC4`).
    pub const UPMC4: usize = 942;

    /// Monitor Mode Control Register 0 (`MMCR0`).
    pub const MMCR0: usize = 952;
    /// Performance Monitor Counter 1 (`PMC1`).
    pub const PMC1: usize = 953;
    /// Performance Monitor Counter 2 (`PMC2`).
    pub const PMC2: usize = 954;
    /// Sampled Instruction Address (`SIA`).
    pub const SIA: usize = 955;
    /// Monitor Mode Control Register 1 (`MMCR1`).
    pub const MMCR1: usize = 956;
    /// Performance Monitor Counter 3 (`PMC3`).
    pub const PMC3: usize = 957;
    /// Performance Monitor Counter 4 (`PMC4`).
    pub const PMC4: usize = 958;

    /// Hardware Implementation-Dependent Register 0 (`HID0`).
    pub const HID0: usize = 1008;
    /// Hardware Implementation-Dependent Register 1 (`HID1`).
    pub const HID1: usize = 1009;
    /// Instruction Address Breakpoint Register (`IABR`).
    pub const IABR: usize = 1010;
    /// Hardware Implementation-Dependent Register 4 (`HID4`).
    pub const HID4: usize = 1011;
    /// Data Address Breakpoint Register (`DABR`).
    pub const DABR: usize = 1013;
    /// L2 Cache Control Register (`L2CR`).
    pub const L2CR: usize = 1017;
    /// Instruction Cache Throttling Control (`ICTC`).
    pub const ICTC: usize = 1019;
    /// Thermal Management Register 1 (`THRM1`).
    pub const THRM1: usize = 1020;
    /// Thermal Management Register 2 (`THRM2`).
    pub const THRM2: usize = 1021;
    /// Thermal Management Register 3 (`THRM3`).
    pub const THRM3: usize = 1022;
}

/// Condition Register 4-bit field flags (LT, GT, EQ, SO).
pub mod cr_bits {
    /// Less Than (field bit 3).
    pub const LT: u32 = 8;
    /// Greater Than (field bit 2).
    pub const GT: u32 = 4;
    /// Equal (field bit 1).
    pub const EQ: u32 = 2;
    /// Summary Overflow (field bit 0).
    pub const SO: u32 = 1;
}

/// XER register bit masks.
pub mod xer_bits {
    /// Summary Overflow (`XER[0]` in PPC MSB-0).
    pub const SO: u32 = 1 << 31;
    /// Overflow (`XER[1]`).
    pub const OV: u32 = 1 << 30;
    /// Carry (`XER[2]`).
    pub const CA: u32 = 1 << 29;
    /// Byte compare field used by string ops (`XER[16..23]`).
    pub const BYTE_CMP_MASK: u32 = 0x0000_FF00;
    /// Byte count field used by `lswx`/`stswx` (`XER[25..31]`).
    pub const BYTE_COUNT_MASK: u32 = 0x0000_007F;
    /// Implemented writable bits of `XER`.
    pub const MASK: u32 = SO | OV | CA | BYTE_CMP_MASK | BYTE_COUNT_MASK;
}

/// Machine State Register (`MSR`) bit masks.
pub mod msr_bits {
    /// Power management enable (`MSR[13]` in PPC MSB-0).
    pub const POW: u32 = 1 << 18;
    /// Exception little-endian mode (`MSR[15]`).
    pub const ILE: u32 = 1 << 16;
    /// External interrupt enable (`MSR[16]`).
    pub const EE: u32 = 1 << 15;
    /// Privilege level: `0` = supervisor, `1` = user (`MSR[17]`).
    pub const PR: u32 = 1 << 14;
    /// Floating-point available (`MSR[18]`).
    pub const FP: u32 = 1 << 13;
    /// Machine check enable (`MSR[19]`).
    pub const ME: u32 = 1 << 12;
    /// Floating-point exception mode 0 (`MSR[20]`).
    pub const FE0: u32 = 1 << 11;
    /// Single-step trace enable (`MSR[21]`).
    pub const SE: u32 = 1 << 10;
    /// Branch trace enable (`MSR[22]`).
    pub const BE: u32 = 1 << 9;
    /// Floating-point exception mode 1 (`MSR[23]`).
    pub const FE1: u32 = 1 << 8;
    /// Exception prefix: `0` = `0x0000_0000`, `1` = `0xFFF0_0000` (`MSR[25]`).
    pub const IP: u32 = 1 << 6;
    /// Instruction address translation enable (`MSR[26]`).
    pub const IR: u32 = 1 << 5;
    /// Data address translation enable (`MSR[27]`).
    pub const DR: u32 = 1 << 4;
    /// Performance monitor marked mode (`MSR[29]`).
    pub const PM: u32 = 1 << 2;
    /// Recoverable exception (`MSR[30]`).
    pub const RI: u32 = 1 << 1;
    /// Little-endian mode (`MSR[31]`).
    pub const LE: u32 = 1 << 0;

    /// Bits of `MSR` saved into `SRR1` on exception entry and restored by `rfi`.
    pub const SRR1_MASK: u32 = 0x87C0_FFFF;
    /// Bits cleared in `MSR` on standard exception entry (preserves `IP`, `ME`, `ILE`).
    pub const EXCEPTION_CLEAR_MASK: u32 = 0x0004_EF36;
    /// Bits cleared in `MSR` on Machine Check exception (also clears `ME`).
    pub const MCHECK_CLEAR_MASK: u32 = 0x0004_FF36;
}

/// Floating-Point Status and Control Register (`FPSCR`) bit masks.
pub mod fpscr_bits {
    /// Exception summary (sticky, bit 31).
    pub const FX: u32 = 1 << 31;
    /// Enabled exception summary (bit 30).
    pub const FEX: u32 = 1 << 30;
    /// Invalid operation summary (bit 29).
    pub const VX: u32 = 1 << 29;
    /// Overflow exception (sticky, bit 28).
    pub const OX: u32 = 1 << 28;
    /// Underflow exception (sticky, bit 27).
    pub const UX: u32 = 1 << 27;
    /// Zero divide exception (sticky, bit 26).
    pub const ZX: u32 = 1 << 26;
    /// Inexact exception (sticky, bit 25).
    pub const XX: u32 = 1 << 25;
    /// Invalid operation: SNaN (sticky, bit 24).
    pub const VXSNAN: u32 = 1 << 24;
    /// Invalid operation: inf - inf (sticky, bit 23).
    pub const VXISI: u32 = 1 << 23;
    /// Invalid operation: inf / inf (sticky, bit 22).
    pub const VXIDI: u32 = 1 << 22;
    /// Invalid operation: 0 / 0 (sticky, bit 21).
    pub const VXZDZ: u32 = 1 << 21;
    /// Invalid operation: inf * 0 (sticky, bit 20).
    pub const VXIMZ: u32 = 1 << 20;
    /// Invalid operation: invalid compare (sticky, bit 19).
    pub const VXVC: u32 = 1 << 19;
    /// Fraction rounded (bit 18).
    pub const FR: u32 = 1 << 18;
    /// Fraction inexact (bit 17).
    pub const FI: u32 = 1 << 17;
    /// Shift of the 5-bit `FPRF` field.
    pub const FPRF_SHIFT: u32 = 12;
    /// Mask of the 5-bit `FPRF` field (class + `<`, `>`, `=`, `?`).
    pub const FPRF_MASK: u32 = 0x1F << FPRF_SHIFT;
    /// Mask of the 4-bit `FPCC` field (`<`, `>`, `=`, `?`).
    pub const FPCC_MASK: u32 = 0x0F << FPRF_SHIFT;
    /// Invalid operation: software request (sticky, bit 10).
    pub const VXSOFT: u32 = 1 << 10;
    /// Invalid operation: square root of negative (sticky, bit 9).
    pub const VXSQRT: u32 = 1 << 9;
    /// Invalid operation: invalid integer convert (sticky, bit 8).
    pub const VXCVI: u32 = 1 << 8;
    /// Invalid operation exception enable (bit 7).
    pub const VE: u32 = 1 << 7;
    /// Overflow exception enable (bit 6).
    pub const OE: u32 = 1 << 6;
    /// Underflow exception enable (bit 5).
    pub const UE: u32 = 1 << 5;
    /// Zero divide exception enable (bit 4).
    pub const ZE: u32 = 1 << 4;
    /// Inexact exception enable (bit 3).
    pub const XE: u32 = 1 << 3;
    /// Non-IEEE mode (flush subnormals to zero, bit 2).
    pub const NI: u32 = 1 << 2;
    /// Rounding control mask (`0` = Nearest, `1` = Zero, `2` = +Inf, `3` = -Inf).
    pub const RN_MASK: u32 = 0x3;

    /// Writable mask (bit 11 is reserved hardwired to 0 on Gekko).
    pub const WRITE_MASK: u32 = 0xFFFF_F7FF;

    /// Union of all invalid-operation sticky exception bits.
    pub const VX_ANY: u32 = VXSNAN | VXISI | VXIDI | VXZDZ | VXIMZ | VXVC | VXSOFT | VXSQRT | VXCVI;

    /// Union of all sticky exception bits that trigger `FX`.
    pub const ANY_X: u32 = OX | UX | ZX | XX | VX_ANY;

    /// Union of all exception enable bits.
    pub const ANY_E: u32 = VE | OE | UE | ZE | XE;
}

/// `HID0` bit masks.
pub mod hid0_bits {
    /// Instruction cache enable (bit 15).
    pub const ICE: u32 = 1 << 15;
    /// Data cache enable (bit 14).
    pub const DCE: u32 = 1 << 14;
    /// Instruction cache lock (bit 13).
    pub const ILOCK: u32 = 1 << 13;
    /// Data cache lock (bit 12).
    pub const DLOCK: u32 = 1 << 12;
    /// Instruction cache flash invalidate (bit 11).
    pub const ICFI: u32 = 1 << 11;
    /// Data cache flash invalidate (bit 10).
    pub const DCFI: u32 = 1 << 10;
}

/// `HID2` bit masks (Gekko extensions).
pub mod hid2_bits {
    /// Load/store quantized non-indexed enable (`psq_l`/`psq_lu`/`psq_st`/`psq_stu`, bit 31).
    pub const LSQE: u32 = 1 << 31;
    /// Write Gather Pipe enable (bit 30).
    pub const WPE: u32 = 1 << 30;
    /// Paired Single mode enable (bit 29).
    pub const PSE: u32 = 1 << 29;
    /// Locked L1 data cache enable (bit 28).
    pub const LCE: u32 = 1 << 28;
    /// DMA queue length read-only field (bits 27..24).
    pub const DMAQL_MASK: u32 = 0x0F00_0000;
    /// Writable bits of `HID2` on Gekko.
    pub const WRITE_MASK: u32 = 0xF0FF_0000;
}

/// `HID4` bit masks.
pub mod hid4_bits {
    /// Secondary BAT enable (`IBAT4..7`, `DBAT4..7`, bit 25).
    pub const SBE: u32 = 1 << 25;
}

/// Pending exception bitflags stored in [`crate::Gekko::exceptions`].
pub mod exc_bits {
    /// Decrementer exception (`0x0900`, masked by `MSR.EE`).
    pub const DECREMENTER: u32 = 1 << 0;
    /// System Call exception (`0x0C00`).
    pub const SYSCALL: u32 = 1 << 1;
    /// External Interrupt (`0x0500`, masked by `MSR.EE`).
    pub const EXTERNAL_INT: u32 = 1 << 2;
    /// Data Storage Interrupt (`0x0300`).
    pub const DSI: u32 = 1 << 3;
    /// Instruction Storage Interrupt (`0x0400`).
    pub const ISI: u32 = 1 << 4;
    /// Alignment exception (`0x0600`).
    pub const ALIGNMENT: u32 = 1 << 5;
    /// Floating-Point Unavailable exception (`0x0800`).
    pub const FPU_UNAVAILABLE: u32 = 1 << 6;
    /// Program exception (`0x0700`).
    pub const PROGRAM: u32 = 1 << 7;
    /// Performance Monitor exception (`0x0F00`, masked by `MSR.EE`).
    pub const PERF_MON: u32 = 1 << 8;
    /// Machine Check exception (`0x0200`).
    pub const MACHINE_CHECK: u32 = 1 << 9;
    /// System Reset exception (`0x0100`).
    pub const RESET: u32 = 1 << 10;
}

/// Program exception cause bits placed into `SRR1` on vector `0x0700`.
pub mod prog_cause {
    /// Enabled floating-point exception (`SRR1[11]` in PPC MSB-0).
    pub const FLOATING_POINT: u32 = 1 << 20;
    /// Illegal instruction (`SRR1[12]`).
    pub const ILLEGAL: u32 = 1 << 19;
    /// Privileged instruction in user mode (`SRR1[13]`).
    pub const PRIVILEGED: u32 = 1 << 18;
    /// Trap (`tw`/`twi`, `SRR1[14]`).
    pub const TRAP: u32 = 1 << 17;
}

/// One Gekko Floating-Point / Paired Single register (`f0`..`f31`).
///
/// Stores both 64-bit lanes `ps0` (also the scalar IEEE-754 double slot) and
/// `ps1` (the upper Paired Single slot) as raw IEEE-754 `u64` bit patterns so
/// signaling/quiet NaN payloads and negative zero survive bit-exact moves.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Fpr {
    /// Lower / scalar double lane (`ps0`).
    pub ps0: u64,
    /// Upper Paired Single lane (`ps1`).
    pub ps1: u64,
}

state_struct!(Fpr { ps0, ps1 });

impl Fpr {
    /// Returns `ps0` interpreted as an IEEE-754 `f64`.
    #[inline(always)]
    #[must_use]
    pub const fn ps0_f64(self) -> f64 {
        f64::from_bits(self.ps0)
    }

    /// Returns `ps1` interpreted as an IEEE-754 `f64`.
    #[inline(always)]
    #[must_use]
    pub const fn ps1_f64(self) -> f64 {
        f64::from_bits(self.ps1)
    }

    /// Returns the low 32 bits of `ps0` (used by `stfiwx`).
    #[inline(always)]
    #[must_use]
    pub const fn ps0_u32(self) -> u32 {
        self.ps0 as u32
    }

    /// Sets `ps0` from an IEEE-754 `f64`, leaving `ps1` unchanged.
    #[inline(always)]
    pub const fn set_ps0_f64(&mut self, value: f64) {
        self.ps0 = value.to_bits();
    }

    /// Sets both `ps0` and `ps1` from raw `u64` bit patterns.
    #[inline(always)]
    pub const fn set_both_u64(&mut self, ps0: u64, ps1: u64) {
        self.ps0 = ps0;
        self.ps1 = ps1;
    }

    /// Sets both `ps0` and `ps1` from IEEE-754 `f64` values.
    #[inline(always)]
    pub const fn set_both_f64(&mut self, ps0: f64, ps1: f64) {
        self.ps0 = ps0.to_bits();
        self.ps1 = ps1.to_bits();
    }

    /// Sets both `ps0` and `ps1` from `f32` values widened to `f64`.
    #[inline(always)]
    pub const fn set_both_f32(&mut self, ps0: f32, ps1: f32) {
        self.ps0 = (ps0 as f64).to_bits();
        self.ps1 = (ps1 as f64).to_bits();
    }

    /// Duplicates a raw `u64` bit pattern into both `ps0` and `ps1`.
    #[inline(always)]
    pub const fn fill_u64(&mut self, value: u64) {
        self.ps0 = value;
        self.ps1 = value;
    }

    /// Duplicates a single-precision float (widened to `f64`) into both lanes.
    #[inline(always)]
    pub const fn fill_f32(&mut self, value: f32) {
        let bits = (value as f64).to_bits();
        self.ps0 = bits;
        self.ps1 = bits;
    }

    /// Duplicates an `f64` into both lanes.
    #[inline(always)]
    pub const fn fill_f64(&mut self, value: f64) {
        let bits = value.to_bits();
        self.ps0 = bits;
        self.ps1 = bits;
    }
}

/// Decoded Graphics Quantization Register (`GQR0`..`GQR7`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gqr(pub u32);

impl Gqr {
    /// Store quantization type (`0`=f32, `4`=u8, `5`=u16, `6`=i8, `7`=i16).
    #[inline(always)]
    #[must_use]
    pub const fn st_type(self) -> u32 {
        self.0 & 0x7
    }

    /// Store 6-bit signed power-of-two scale index (`0..=63`).
    #[inline(always)]
    #[must_use]
    pub const fn st_scale(self) -> usize {
        ((self.0 >> 8) & 0x3F) as usize
    }

    /// Load dequantization type (`0`=f32, `4`=u8, `5`=u16, `6`=i8, `7`=i16).
    #[inline(always)]
    #[must_use]
    pub const fn ld_type(self) -> u32 {
        (self.0 >> 16) & 0x7
    }

    /// Load 6-bit signed power-of-two scale index (`0..=63`).
    #[inline(always)]
    #[must_use]
    pub const fn ld_scale(self) -> usize {
        ((self.0 >> 24) & 0x3F) as usize
    }
}

/// Decoded Write Pipe Address Register (`WPAR`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Wpar(pub u32);

impl Wpar {
    /// Buffer Not Empty status bit (bit 0, read-only).
    #[inline(always)]
    #[must_use]
    pub const fn bne(self) -> bool {
        (self.0 & 1) != 0
    }

    /// 32-byte aligned gather-pipe physical target address (`GB_ADDR << 5`).
    #[inline(always)]
    #[must_use]
    pub const fn gb_addr(self) -> u32 {
        self.0 & 0xFFFF_FFE0
    }
}

/// Decoded Locked L1 DMA Upper (`DMA_U`) and Lower (`DMA_L`) transfer descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct L1DmaRequest {
    /// External 32-byte aligned physical memory address (`MEM_ADDR << 5`).
    pub mem_addr: u32,
    /// Locked L1 cache 32-byte aligned address (`LC_ADDR << 5`).
    pub lc_addr: u32,
    /// Number of 32-byte cache blocks to transfer (`1..=128`; raw 0 means 128).
    pub num_blocks: u32,
    /// Direction: `true` = Memory -> Locked L1 (load), `false` = Locked L1 -> Memory (store).
    pub load_to_lc: bool,
    /// Trigger bit (`DMA_T`).
    pub trigger: bool,
    /// Flush pending DMA queue bit (`DMA_F`).
    pub flush: bool,
}

impl L1DmaRequest {
    /// Decodes a DMA request from `DMA_U` and `DMA_L` SPR values.
    #[inline(always)]
    #[must_use]
    pub const fn from_regs(dmau: u32, dmal: u32) -> Self {
        let len_u = dmau & 0x1F;
        let len_l = (dmal >> 2) & 0x3;
        let raw_len = (len_u << 2) | len_l;
        let num_blocks = if raw_len == 0 { 128 } else { raw_len };
        Self {
            mem_addr: dmau & 0xFFFF_FFE0,
            lc_addr: dmal & 0xFFFF_FFE0,
            num_blocks,
            load_to_lc: ((dmal >> 4) & 1) != 0,
            trigger: ((dmal >> 1) & 1) != 0,
            flush: (dmal & 1) != 0,
        }
    }
}

/// One 2-way set-associative software TLB set (64 sets = 128 entries per TLB).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TlbSet {
    /// Virtual page tag (`ea >> 12`), or `u32::MAX` when invalid.
    pub tag: [u32; 2],
    /// Physical page base (`rpn << 12`).
    pub paddr: [u32; 2],
    /// 24-bit Virtual Segment ID (`SR.VSID`).
    pub vsid: [u32; 2],
    /// Cached second word of PTE (`RPN`, `R`, `C`, `WIMG`, `PP`).
    pub pte_hi: [u32; 2],
    /// Most recently used way (`0` or `1`).
    pub recent: u32,
}

impl Default for TlbSet {
    fn default() -> Self {
        Self::INVALID
    }
}

impl TlbSet {
    /// Sentinel tag marking an unused TLB way.
    pub const INVALID_TAG: u32 = u32::MAX;

    /// Empty invalid TLB set.
    pub const INVALID: Self = Self {
        tag: [Self::INVALID_TAG; 2],
        paddr: [0; 2],
        vsid: [0; 2],
        pte_hi: [0; 2],
        recent: 0,
    };

    /// Invalidates both ways in this set.
    #[inline(always)]
    pub const fn invalidate(&mut self) {
        self.tag = [Self::INVALID_TAG; 2];
    }
}

impl Stateful for TlbSet {
    fn state(&mut self, io: &mut StateIo) {
        self.tag.state(io);
        self.paddr.state(io);
        self.vsid.state(io);
        self.pte_hi.state(io);
        self.recent.state(io);
    }
}
