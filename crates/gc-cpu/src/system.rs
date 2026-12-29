//! System, SPR, MSR, Segment Register, Timebase, Decrementer, `rfi`, and `sc` ops.

use gc_types::{Bus, Cycle, TIMER_RATIO};

use crate::Gekko;
use crate::decode;
use crate::regs::{exc_bits, hid0_bits, hid2_bits, msr_bits, prog_cause, spr, xer_bits};

/// Simulated Gekko die temperature in degrees Celsius for `THRM1`/`THRM2`.
const SIMULATED_TEMP_C: u32 = 42;

impl Gekko {
    /// Returns the current 64-bit PowerPC Timebase (`TBU:TBL`) at 40.5 MHz (`cycles / 12`).
    #[inline(always)]
    #[must_use]
    pub const fn timebase(&self) -> u64 {
        let elapsed = self.cycles.saturating_sub(self.tb_base_cycle) / TIMER_RATIO;
        self.tb_base_value.wrapping_add(elapsed)
    }

    /// Sets the 64-bit PowerPC Timebase (`TBU:TBL`) anchored at `self.cycles`.
    #[inline(always)]
    pub const fn set_timebase(&mut self, value: u64) {
        self.tb_base_value = value;
        self.tb_base_cycle = self.cycles;
        self.spr[spr::TL] = value as u32;
        self.spr[spr::TU] = (value >> 32) as u32;
    }

    /// Returns the current 32-bit Decrementer (`DEC`) value at `self.cycles`.
    #[inline(always)]
    #[must_use]
    pub const fn decrementer(&self) -> u32 {
        let elapsed = self.cycles.saturating_sub(self.dec_base_cycle) / TIMER_RATIO;
        self.dec_value.wrapping_sub(elapsed as u32)
    }

    /// Loads `DEC` with `value`, scheduling the Decrementer exception cycle when
    /// `value` is non-negative (`bit 31 == 0`), or disabling pending `DEC` firing
    /// when `value` is negative (`bit 31 == 1`, matching Dolphin `SystemTimers.cpp`).
    ///
    /// Does not itself trigger the software 0 -> 1 MSB exception; callers of `mtspr DEC`
    /// check that transition explicitly.
    #[inline(always)]
    pub const fn set_decrementer(&mut self, value: u32) {
        self.dec_value = value;
        self.dec_base_cycle = self.cycles;
        self.spr[spr::DEC] = value;
        if (value & 0x8000_0000) == 0 {
            self.dec_fire_cycle =
                self.cycles.saturating_add((value as u64).saturating_mul(TIMER_RATIO));
        } else {
            self.dec_fire_cycle = u64::MAX;
        }
    }

    /// Checks whether a scheduled `DEC` countdown has expired by `self.cycles` and latches
    /// [`exc_bits::DECREMENTER`] (one-shot until `DEC` is reloaded with a non-negative value).
    #[inline(always)]
    pub(crate) fn sync_decrementer(&mut self) {
        if self.dec_fire_cycle != u64::MAX && self.cycles >= self.dec_fire_cycle {
            self.exceptions |= exc_bits::DECREMENTER;
            let current = self.decrementer();
            self.dec_value = current;
            self.dec_base_cycle = self.cycles;
            self.spr[spr::DEC] = current;
            self.dec_fire_cycle = u64::MAX;
        }
    }

    /// Earliest Gekko cycle at which an internal CPU timer (`DEC`) needs service.
    #[inline(always)]
    #[must_use]
    pub const fn next_event(&self) -> Cycle {
        self.dec_fire_cycle
    }

    // --- CR / XER system register ops ---

    pub(crate) fn op_mfcr(&mut self, inst: u32) {
        self.gpr[decode::rd(inst)] = self.cr;
    }

    pub(crate) fn op_mtcrf(&mut self, inst: u32) {
        let crm = decode::crm(inst);
        let rs_val = self.gpr[decode::rs(inst)];
        if crm == 0xFF {
            self.cr = rs_val;
        } else {
            let mut mask = 0u32;
            for i in 0..8 {
                if (crm & (1 << i)) != 0 {
                    mask |= 0xFu32 << (i * 4);
                }
            }
            self.cr = (self.cr & !mask) | (rs_val & mask);
        }
    }

    pub(crate) fn op_mcrxr(&mut self, inst: u32) {
        self.set_cr_field(decode::crfd(inst), self.xer >> 28);
        self.xer &= !(xer_bits::SO | xer_bits::OV | xer_bits::CA);
    }

    // --- MSR & Segment Register ops ---

    pub(crate) fn op_mfmsr(&mut self, inst: u32) {
        if (self.msr & msr_bits::PR) != 0 {
            self.raise_program(prog_cause::PRIVILEGED);
            return;
        }
        self.gpr[decode::rd(inst)] = self.msr;
    }

    pub(crate) fn op_mtmsr(&mut self, inst: u32) {
        self.wait_watch.mark_dirty();
        if (self.msr & msr_bits::PR) != 0 {
            self.raise_program(prog_cause::PRIVILEGED);
            return;
        }
        self.msr = self.gpr[decode::rs(inst)];
        self.check_fp_exceptions();
    }

    pub(crate) fn op_mfsr(&mut self, inst: u32) {
        if (self.msr & msr_bits::PR) != 0 {
            self.raise_program(prog_cause::PRIVILEGED);
            return;
        }
        self.gpr[decode::rd(inst)] = self.sr[decode::sr_index(inst)];
    }

    pub(crate) fn op_mfsrin(&mut self, inst: u32) {
        if (self.msr & msr_bits::PR) != 0 {
            self.raise_program(prog_cause::PRIVILEGED);
            return;
        }
        let idx = ((self.gpr[decode::rb(inst)] >> 28) & 0xF) as usize;
        self.gpr[decode::rd(inst)] = self.sr[idx];
    }

    pub(crate) fn op_mtsr(&mut self, inst: u32) {
        self.wait_watch.mark_dirty();
        if (self.msr & msr_bits::PR) != 0 {
            self.raise_program(prog_cause::PRIVILEGED);
            return;
        }
        self.sr[decode::sr_index(inst)] = self.gpr[decode::rs(inst)];
        self.invalidate_all_tlbs();
        self.jit_inval_paged_all = true;
        self.jit_inval_dtlb = true;
    }

    pub(crate) fn op_mtsrin(&mut self, inst: u32) {
        self.wait_watch.mark_dirty();
        if (self.msr & msr_bits::PR) != 0 {
            self.raise_program(prog_cause::PRIVILEGED);
            return;
        }
        let idx = ((self.gpr[decode::rb(inst)] >> 28) & 0xF) as usize;
        self.sr[idx] = self.gpr[decode::rs(inst)];
        self.invalidate_all_tlbs();
        self.jit_inval_paged_all = true;
        self.jit_inval_dtlb = true;
    }

    // --- mftb / mfspr / mtspr ---

    pub(crate) fn op_mftb(&mut self, inst: u32) {
        self.wait_watch.mark_timer_read();
        let idx = decode::spr_index(inst);
        let tb = self.timebase();
        self.spr[spr::TL] = tb as u32;
        self.spr[spr::TU] = (tb >> 32) as u32;
        match idx {
            spr::TL => self.gpr[decode::rd(inst)] = tb as u32,
            spr::TU => self.gpr[decode::rd(inst)] = (tb >> 32) as u32,
            _ => self.raise_program(prog_cause::ILLEGAL),
        }
    }

    pub(crate) fn op_mfspr(&mut self, inst: u32) {
        let idx = decode::spr_index(inst);
        let user_allowed = matches!(
            idx,
            spr::XER
                | spr::LR
                | spr::CTR
                | spr::TL
                | spr::TU
                | spr::UMMCR0
                | spr::UMMCR1
                | spr::UPMC1
                | spr::UPMC2
                | spr::UPMC3
                | spr::UPMC4
                | spr::USIA
        );
        if (self.msr & msr_bits::PR) != 0 && !user_allowed {
            self.raise_program(prog_cause::PRIVILEGED);
            return;
        }

        let val = match idx {
            spr::XER => self.xer,
            spr::DEC => {
                self.wait_watch.mark_timer_read();
                let cur = self.decrementer();
                self.spr[spr::DEC] = cur;
                cur
            }
            spr::TL => {
                self.wait_watch.mark_timer_read();
                let tb = self.timebase();
                self.spr[spr::TL] = tb as u32;
                self.spr[spr::TU] = (tb >> 32) as u32;
                tb as u32
            }
            spr::TU => {
                self.wait_watch.mark_timer_read();
                let tb = self.timebase();
                self.spr[spr::TL] = tb as u32;
                self.spr[spr::TU] = (tb >> 32) as u32;
                (tb >> 32) as u32
            }
            spr::WPAR => {
                // Bit 0 (BNE) is 0 when no full 32-byte burst is waiting in the pipe.
                self.spr[spr::WPAR] & !1
            }
            spr::UMMCR0 => self.spr[spr::MMCR0],
            spr::UMMCR1 => self.spr[spr::MMCR1],
            spr::UPMC1 => self.spr[spr::PMC1],
            spr::UPMC2 => self.spr[spr::PMC2],
            spr::UPMC3 => self.spr[spr::PMC3],
            spr::UPMC4 => self.spr[spr::PMC4],
            spr::USIA => self.spr[spr::SIA],
            spr::IABR => self.spr[spr::IABR] & !1,
            _ => self.spr[idx],
        };
        self.gpr[decode::rd(inst)] = val;
    }

    pub(crate) fn op_mtspr<B: Bus>(&mut self, bus: &mut B, inst: u32) {
        self.wait_watch.mark_dirty();
        let idx = decode::spr_index(inst);
        if (self.msr & msr_bits::PR) != 0 && !matches!(idx, spr::XER | spr::LR | spr::CTR) {
            self.raise_program(prog_cause::PRIVILEGED);
            return;
        }

        let val = self.gpr[decode::rs(inst)];
        let old = self.spr[idx];
        self.spr[idx] = val;

        match idx {
            spr::XER => {
                self.xer = val & xer_bits::MASK;
                self.spr[spr::XER] = self.xer;
            }
            spr::PVR => {
                // PVR is read-only.
                self.spr[spr::PVR] = old;
            }
            spr::TL_W => {
                let tb = (self.timebase() & 0xFFFF_FFFF_0000_0000) | u64::from(val);
                self.set_timebase(tb);
            }
            spr::TU_W => {
                let tb = (self.timebase() & 0x0000_0000_FFFF_FFFF) | (u64::from(val) << 32);
                self.set_timebase(tb);
            }
            spr::DEC => {
                let prev = self.decrementer();
                if (prev >> 31) == 0 && (val >> 31) != 0 {
                    self.exceptions |= exc_bits::DECREMENTER;
                }
                self.set_decrementer(val);
            }
            spr::SDR1 => {
                self.update_sdr1();
                self.jit_inval_paged_all = true;
                self.jit_inval_dtlb = true;
            }
            spr::HID0 => {
                if (val & hid0_bits::ICFI) != 0 {
                    self.icache.clear();
                    self.jit_inval_all = true;
                }
                // Flash invalidate bits self-clear immediately on Gekko.
                self.spr[spr::HID0] &= !(hid0_bits::ICFI | hid0_bits::DCFI);
            }
            spr::HID1 => {
                // Only bits 31..27 are writable.
                self.spr[spr::HID1] = val & 0xF800_0000;
            }
            spr::HID2 => {
                // Preserve read-only DMAQL bits (27..24); mask writable upper half.
                self.spr[spr::HID2] = (val & hid2_bits::WRITE_MASK) | (old & hid2_bits::DMAQL_MASK);
            }
            spr::HID4 => {
                if old != val {
                    self.rebuild_bats();
                    self.jit_inval_all = true;
                }
            }
            spr::WPAR => {
                self.spr[spr::WPAR] = val & 0xFFFF_FFE0;
                self.wgp_reset();
            }
            spr::DMAL => {
                self.execute_l1_dma(bus);
            }
            spr::IBAT0U..=spr::IBAT3L | spr::IBAT4U..=spr::IBAT7L => {
                if old != val {
                    self.rebuild_ibat();
                    self.jit_inval_all = true;
                }
            }
            spr::DBAT0U..=spr::DBAT3L | spr::DBAT4U..=spr::DBAT7L => {
                if old != val {
                    self.rebuild_dbat();
                    self.jit_inval_dtlb = true;
                }
            }
            spr::THRM1 | spr::THRM2 | spr::THRM3 => {
                self.update_thermal_regs();
            }
            _ => {}
        }
    }

    /// Updates `THRM1` and `THRM2` status bits against simulated die temperature.
    fn update_thermal_regs(&mut self) {
        let enabled = (self.spr[spr::THRM3] & 1) != 0;
        for reg_idx in [spr::THRM1, spr::THRM2] {
            let mut reg = self.spr[reg_idx];
            let valid = (reg & 1) != 0;
            if !enabled || !valid {
                reg &= !(1 << 30); // clear TIV
            } else {
                reg |= 1 << 30; // set TIV
                let tid = ((reg >> 2) & 1) != 0;
                let threshold = (reg >> 23) & 0x7F;
                let tin =
                    if tid { SIMULATED_TEMP_C < threshold } else { SIMULATED_TEMP_C > threshold };
                if tin {
                    reg |= 1 << 31;
                } else {
                    reg &= !(1 << 31);
                }
            }
            self.spr[reg_idx] = reg;
        }
    }

    // --- Exception return & System Call ---

    pub(crate) fn op_rfi(&mut self) {
        self.wait_watch.mark_dirty();
        if (self.msr & msr_bits::PR) != 0 {
            self.raise_program(prog_cause::PRIVILEGED);
            return;
        }
        let srr1 = self.spr[spr::SRR1];
        self.msr = (self.msr & !msr_bits::SRR1_MASK) | (srr1 & msr_bits::SRR1_MASK);
        // MSR.POW (bit 18) is cleared by rfi.
        self.msr &= !msr_bits::POW;
        self.npc = self.spr[spr::SRR0] & !3;
        self.check_fp_exceptions();
    }

    pub(crate) fn op_sc(&mut self) {
        self.wait_watch.mark_dirty();
        self.exceptions |= exc_bits::SYSCALL;
    }
}
