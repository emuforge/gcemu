//! DSP LLE memory map, IFX registers, DMA, mailboxes, stacks, registers, and exceptions.
//!
//! Reference: Dolphin `Core/DSP/{DSPCore,DSPHWInterface,DSPMemoryMap,DSPStacks}.cpp`.

use gc_types::DmaMemory;

use crate::accelerator::AccelEvent;
use crate::lle::ops::op_size;
use crate::lle::{
    CR_EXTERNAL_INT, DSP_REG_ACH0, DSP_REG_ACH1, DSP_REG_ACL0, DSP_REG_ACL1, DSP_REG_ACM0,
    DSP_REG_ACM1, DSP_REG_AR0, DSP_REG_AR3, DSP_REG_AXH0, DSP_REG_AXH1, DSP_REG_AXL0, DSP_REG_AXL1,
    DSP_REG_CR, DSP_REG_IX0, DSP_REG_IX3, DSP_REG_PRODH, DSP_REG_PRODL, DSP_REG_PRODM,
    DSP_REG_PRODM2, DSP_REG_SR, DSP_REG_ST0, DSP_REG_ST3, DSP_REG_WR0, DSP_REG_WR3, DSP_STACK_MASK,
    DspLle, ExceptionType, IFX_ACCAH, IFX_ACCAL, IFX_ACDRAW, IFX_ACDSAMP, IFX_ACEAH, IFX_ACEAL,
    IFX_ACIN, IFX_ACSAH, IFX_ACSAL, IFX_AMDM, IFX_CMBH, IFX_CMBL, IFX_COEF_A1_0, IFX_DIRQ,
    IFX_DMBH, IFX_DMBL, IFX_DSBL, IFX_DSCR, IFX_DSMAH, IFX_DSMAL, IFX_DSPA, IFX_FORMAT, IFX_GAIN,
    IFX_PRED_SCALE, IFX_YN1, IFX_YN2, Mailbox, SR_40_MODE_BIT, SR_100, SR_EXT_INT_ENABLE,
    SR_INT_ENABLE, StackReg,
};
use crate::mem1_phys;

const DSP_CR_IMEM: u16 = 2;
const DSP_CR_TO_CPU: u16 = 1;

impl DspLle {
    /// Reads a 16-bit word from DSP instruction space (`0x0000..=0x0FFF` IRAM,
    /// `0x8000..=0x8FFF` IROM).
    #[inline(always)]
    #[must_use]
    pub fn read_imem(&self, addr: u16) -> u16 {
        if addr < 0x1000 {
            self.iram[usize::from(addr)]
        } else if (addr & 0xf000) == 0x8000 {
            self.irom[usize::from(addr & 0x0fff)]
        } else {
            0
        }
    }

    /// Fetches the instruction word at `PC` and increments `PC`.
    #[inline(always)]
    pub fn fetch_instruction(&mut self) -> u16 {
        let opc = self.read_imem(self.pc);
        self.pc = self.pc.wrapping_add(1);
        opc
    }

    /// Skips the instruction at `PC` (advancing by 1 or 2 words).
    #[inline(always)]
    pub fn skip_instruction(&mut self) {
        let sz = if self.pc < 0x1000 {
            u16::from(self.iram_decoded[usize::from(self.pc)].size)
        } else if (self.pc & 0xf000) == 0x8000 {
            u16::from(self.irom_decoded[usize::from(self.pc & 0x0fff)].size)
        } else {
            op_size(self.read_imem(self.pc))
        };
        self.pc = self.pc.wrapping_add(sz);
    }

    /// Reads a 16-bit word from DSP data space (`0x0000..=0x0FFF` DRAM,
    /// `0x1000..=0x17FF` COEF DROM, `0xFF00..=0xFFFF` IFX hardware registers).
    #[inline(always)]
    pub fn read_dmem(&mut self, addr: u16, dma: &dyn DmaMemory) -> u16 {
        if addr < 0x1000 {
            self.dram[usize::from(addr)]
        } else if addr < 0x2000 {
            self.coef[usize::from(addr & 0x07ff)]
        } else if addr >= 0xf000 {
            self.read_ifx(addr, dma)
        } else {
            0
        }
    }

    /// Writes a 16-bit word to DSP data space (`0x0000..=0x0FFF` DRAM,
    /// `0xFF00..=0xFFFF` IFX hardware registers).
    #[inline(always)]
    pub fn write_dmem(&mut self, addr: u16, value: u16, dma: &mut dyn DmaMemory) {
        if addr < 0x1000 {
            self.dram[usize::from(addr)] = value;
        } else if addr >= 0xf000 {
            self.write_ifx(addr, value, dma);
        }
    }

    /// Returns the raw 32-bit contents of a mailbox without clearing the unread bit.
    #[inline(always)]
    #[must_use]
    pub const fn peek_mailbox(&self, mailbox: Mailbox) -> u32 {
        match mailbox {
            Mailbox::Cpu => self.mailbox_cpu,
            Mailbox::Dsp => self.mailbox_dsp,
        }
    }

    /// Reads the upper 16 bits of a mailbox (does not clear bit 31).
    #[inline(always)]
    #[must_use]
    pub const fn read_mailbox_high(&self, mailbox: Mailbox) -> u16 {
        (self.peek_mailbox(mailbox) >> 16) as u16
    }

    /// Reads the lower 16 bits of a mailbox and clears the unread flag (bit 31).
    #[inline]
    pub fn read_mailbox_low(&mut self, mailbox: Mailbox) -> u16 {
        self.verified_idle = None;
        let slot = match mailbox {
            Mailbox::Cpu => &mut self.mailbox_cpu,
            Mailbox::Dsp => &mut self.mailbox_dsp,
        };
        let value = *slot;
        *slot = value & !0x8000_0000;
        value as u16
    }

    /// Writes the upper 16 bits of a mailbox (clears bit 31 until low word is written).
    #[inline]
    pub fn write_mailbox_high(&mut self, mailbox: Mailbox, value: u16) {
        self.verified_idle = None;
        let slot = match mailbox {
            Mailbox::Cpu => &mut self.mailbox_cpu,
            Mailbox::Dsp => &mut self.mailbox_dsp,
        };
        let next = (*slot & 0x0000_ffff) | (u32::from(value) << 16);
        *slot = next & !0x8000_0000;
    }

    /// Writes the lower 16 bits of a mailbox and sets bit 31 (mail ready).
    #[inline]
    pub fn write_mailbox_low(&mut self, mailbox: Mailbox, value: u16) {
        self.verified_idle = None;
        let slot = match mailbox {
            Mailbox::Cpu => &mut self.mailbox_cpu,
            Mailbox::Dsp => &mut self.mailbox_dsp,
        };
        let next = (*slot & 0xffff_0000) | u32::from(value);
        *slot = next | 0x8000_0000;
    }

    /// Pushes `val` onto hardware stack `stack_reg` (`ST0..ST3`).
    #[inline]
    pub fn store_stack(&mut self, stack_reg: StackReg, val: u16) {
        let idx = stack_reg as usize;
        let ptr = self.reg_stack_ptrs[idx].wrapping_add(1) & DSP_STACK_MASK;
        self.reg_stack_ptrs[idx] = ptr;
        self.reg_stacks[idx][usize::from(ptr)] = self.st[idx];
        self.st[idx] = val;
    }

    /// Pops and returns the top of hardware stack `stack_reg` (`ST0..ST3`).
    #[inline]
    pub fn pop_stack(&mut self, stack_reg: StackReg) -> u16 {
        let idx = stack_reg as usize;
        let val = self.st[idx];
        let ptr = self.reg_stack_ptrs[idx];
        self.st[idx] = self.reg_stacks[idx][usize::from(ptr)];
        self.reg_stack_ptrs[idx] = ptr.wrapping_sub(1) & DSP_STACK_MASK;
        val
    }

    /// Marks exception `exc` as pending.
    #[inline]
    pub fn set_exception(&mut self, exc: ExceptionType) {
        self.exceptions |= 1u8 << (exc as u8);
        self.verified_idle = None;
    }

    /// Raises the external interrupt exception if `SR_EXT_INT_ENABLE` is set.
    pub fn check_external_interrupt(&mut self) {
        if (self.sr & SR_EXT_INT_ENABLE) == 0 {
            return;
        }
        self.set_exception(ExceptionType::ExternalInterrupt);
        self.control_reg &= !CR_EXTERNAL_INT;
    }

    /// Dispatches the highest-priority pending exception (7 down to 1), if enabled.
    #[cold]
    #[inline(never)]
    pub fn check_exceptions(&mut self) -> bool {
        if self.exceptions == 0 {
            return false;
        }
        for i in (1u8..=7u8).rev() {
            if (self.exceptions & (1u8 << i)) != 0 {
                let is_ext = i == (ExceptionType::ExternalInterrupt as u8);
                if (self.sr & SR_INT_ENABLE) != 0 || is_ext {
                    self.store_stack(StackReg::Call, self.pc);
                    self.store_stack(StackReg::Data, self.sr);
                    self.pc = u16::from(i) * 2;
                    self.exceptions &= !(1u8 << i);
                    self.verified_idle = None;
                    if is_ext {
                        self.sr &= !SR_EXT_INT_ENABLE;
                    } else {
                        self.sr &= !SR_INT_ENABLE;
                    }
                    return true;
                }
            }
        }
        false
    }

    /// Fast path for hot IFX reads (`IFX_ACDRAW` `0xFFD3` raw ARAM streaming and
    /// `IFX_ACDSAMP` `0xFFDD` 4-bit ADPCM streaming) that avoids `#[inline(never)]`
    /// dispatch overhead and avoids copying all 16 predictor coefficients per sample.
    #[inline]
    pub fn read_ifx_hot(&mut self, addr: u16, dma: &dyn DmaMemory) -> u16 {
        self.read_ifx_hot_aram(addr, dma.aram_slice(), dma)
    }

    /// Hot-path IFX read with a pre-fetched ARAM slice (`Some(&[u8; 16 MiB])`) cached across
    /// an entire DSP JIT slice so ADPCM/raw accelerator reads incur zero virtual dispatch.
    #[inline]
    pub fn read_ifx_hot_aram(
        &mut self,
        addr: u16,
        aram: Option<&[u8]>,
        dma: &dyn DmaMemory,
    ) -> u16 {
        let reg = usize::from(addr & 0xff);
        let aram_len = aram.map_or(0, <[u8]>::len);
        if reg == IFX_ACDSAMP
            && !self.accelerator.reads_stopped
            && (self.accelerator.sample_format & 0x0f) == 0
        {
            let acc = &mut self.accelerator;
            let byte_off = ((acc.current_address >> 1) & 0x00ff_ffff) as usize;
            let byte = if let Some(buf) = aram
                && byte_off < aram_len
            {
                buf[byte_off]
            } else {
                let mut b = [0u8; 1];
                dma.read_aram(byte_off as u32, &mut b);
                b[0]
            };
            let raw_nibble = if (acc.current_address & 1) != 0 { byte & 0x0f } else { byte >> 4 };
            let mut nibble = i32::from(raw_nibble);
            if nibble >= 8 {
                nibble -= 16;
            }
            let coef_idx = usize::from((acc.pred_scale >> 4) & 0x7);
            let coef1 = i32::from(self.ifx_regs[IFX_COEF_A1_0 + coef_idx * 2] as i16);
            let coef2 = i32::from(self.ifx_regs[IFX_COEF_A1_0 + coef_idx * 2 + 1] as i16);
            let scale = 1i32 << (acc.pred_scale & 0x0f);
            let pred = (0x400 + coef1 * i32::from(acc.yn1) + coef2 * i32::from(acc.yn2)) >> 11;
            let sample = (scale * nibble + pred).clamp(-0x8000, 0x7fff) as i16;

            acc.yn2 = acc.yn1;
            acc.yn1 = sample;
            acc.current_address = acc.current_address.wrapping_add(1);

            let mut step_size: u32 = 2;
            if (acc.end_address & 0x0f) == 0 && acc.current_address == acc.end_address {
                acc.current_address = acc.start_address.wrapping_add(1);
            } else if (acc.end_address & 0x0f) == 1
                && acc.current_address == acc.end_address.wrapping_sub(1)
            {
                acc.current_address = acc.start_address;
            } else if (acc.current_address & 15) == 0 {
                let hdr_off = (((acc.current_address & !15) >> 1) & 0x00ff_ffff) as usize;
                let hdr_byte = if let Some(buf) = aram
                    && hdr_off < aram_len
                {
                    buf[hdr_off]
                } else {
                    let mut b = [0u8; 1];
                    dma.read_aram(hdr_off as u32, &mut b);
                    b[0]
                };
                acc.pred_scale = u16::from(hdr_byte);
                acc.current_address = acc.current_address.wrapping_add(2);
                step_size += 2;
            }

            let mut overflow = false;
            if acc.current_address == acc.end_address.wrapping_add(step_size).wrapping_sub(1) {
                acc.current_address = acc.start_address;
                acc.reads_stopped = true;
                overflow = true;
            }
            acc.set_current_address(acc.current_address);
            if overflow {
                self.set_exception(ExceptionType::AccelSampleReadOverflow);
            }
            return sample as u16;
        }
        if reg == IFX_ACDRAW {
            let acc = &mut self.accelerator;
            let fmt = acc.sample_format & 0x3;
            let val = match fmt {
                0 => {
                    let byte_off = ((acc.current_address >> 1) & 0x00ff_ffff) as usize;
                    let byte = if let Some(buf) = aram
                        && byte_off < aram_len
                    {
                        buf[byte_off]
                    } else {
                        let mut b = [0u8; 1];
                        dma.read_aram(byte_off as u32, &mut b);
                        b[0]
                    };
                    if (acc.current_address & 1) != 0 {
                        u16::from(byte & 0x0f)
                    } else {
                        u16::from(byte >> 4)
                    }
                }
                1 => {
                    let byte_off = (acc.current_address & 0x00ff_ffff) as usize;
                    let byte = if let Some(buf) = aram
                        && byte_off < aram_len
                    {
                        buf[byte_off]
                    } else {
                        let mut b = [0u8; 1];
                        dma.read_aram(byte_off as u32, &mut b);
                        b[0]
                    };
                    u16::from(byte)
                }
                2 => {
                    let base = (acc.current_address.wrapping_mul(2) & 0x00ff_ffff) as usize;
                    if let Some(buf) = aram
                        && base + 1 < aram_len
                    {
                        u16::from_be_bytes([buf[base], buf[base + 1]])
                    } else if base < 0x00ff_ffff {
                        let mut b = [0u8; 2];
                        dma.read_aram(base as u32, &mut b);
                        u16::from_be_bytes(b)
                    } else {
                        let mut hi = [0u8; 1];
                        let mut lo = [0u8; 1];
                        dma.read_aram(base as u32, &mut hi);
                        dma.read_aram(0, &mut lo);
                        u16::from_be_bytes([hi[0], lo[0]])
                    }
                }
                _ => 0,
            };
            if fmt != 3 {
                acc.current_address = acc.current_address.wrapping_add(1);
            } else {
                acc.current_address =
                    (acc.current_address & !3) | (acc.current_address.wrapping_add(1) & 3);
            }
            let wrapped = acc.current_address.wrapping_sub(1) == acc.end_address;
            if wrapped {
                acc.current_address = acc.start_address;
            }
            acc.set_current_address(acc.current_address);
            if wrapped {
                self.set_exception(ExceptionType::AccelRawReadOverflow);
            }
            return val;
        }
        self.read_ifx(addr, dma)
    }

    /// Reads an internal IFX hardware register (`0xFF00..=0xFFFF`).
    #[inline(never)]
    pub fn read_ifx(&mut self, addr: u16, dma: &dyn DmaMemory) -> u16 {
        let reg = usize::from(addr & 0xff);
        match reg {
            IFX_DMBH => self.read_mailbox_high(Mailbox::Dsp),
            IFX_DMBL => self.read_mailbox_low(Mailbox::Dsp),
            IFX_CMBH => self.read_mailbox_high(Mailbox::Cpu),
            IFX_CMBL => self.read_mailbox_low(Mailbox::Cpu),
            IFX_DSCR => self.ifx_regs[IFX_DSCR],
            IFX_ACSAH => (self.accelerator.start_address >> 16) as u16,
            IFX_ACSAL => self.accelerator.start_address as u16,
            IFX_ACEAH => (self.accelerator.end_address >> 16) as u16,
            IFX_ACEAL => self.accelerator.end_address as u16,
            IFX_ACCAH => (self.accelerator.current_address >> 16) as u16,
            IFX_ACCAL => self.accelerator.current_address as u16,
            IFX_FORMAT => self.accelerator.sample_format,
            IFX_GAIN => self.accelerator.gain as u16,
            IFX_YN1 => self.accelerator.yn1 as u16,
            IFX_YN2 => self.accelerator.yn2 as u16,
            IFX_PRED_SCALE => self.accelerator.pred_scale,
            IFX_ACDSAMP => {
                let mut coefs = [0i16; 16];
                for (i, dst) in coefs.iter_mut().enumerate() {
                    *dst = self.ifx_regs[IFX_COEF_A1_0 + i] as i16;
                }
                let (val, ev) = self.accelerator.read_sample(&coefs, dma);
                if let Some(ev) = ev {
                    self.handle_accel_event(ev);
                }
                val
            }
            IFX_ACDRAW => {
                let (val, ev) = self.accelerator.read_raw(dma);
                if let Some(ev) = ev {
                    self.handle_accel_event(ev);
                }
                val
            }
            IFX_ACIN => self.accelerator.input,
            _ => self.ifx_regs[reg],
        }
    }

    /// Writes an internal IFX hardware register (`0xFF00..=0xFFFF`).
    #[inline(never)]
    pub fn write_ifx(&mut self, addr: u16, value: u16, dma: &mut dyn DmaMemory) {
        let reg = usize::from(addr & 0xff);
        match reg {
            IFX_DIRQ => {
                if (value & 1) != 0 {
                    self.irq_requested = true;
                }
            }
            IFX_DMBH => self.write_mailbox_high(Mailbox::Dsp, value),
            IFX_DMBL => self.write_mailbox_low(Mailbox::Dsp, value),
            IFX_CMBH => self.write_mailbox_high(Mailbox::Cpu, value),
            IFX_CMBL => self.write_mailbox_low(Mailbox::Cpu, value),
            IFX_DSBL => {
                self.ifx_regs[IFX_DSBL] = value;
                self.ifx_regs[IFX_DSCR] |= 4;
                if self.ifx_regs[IFX_AMDM] == 0 {
                    self.do_dma(dma);
                }
                self.ifx_regs[IFX_DSCR] &= !4;
                self.ifx_regs[IFX_DSBL] = 0;
            }
            IFX_DSPA | IFX_DSMAH | IFX_DSMAL | IFX_DSCR => {
                self.ifx_regs[reg] = value;
            }
            IFX_ACSAH => {
                let lo = self.accelerator.start_address & 0xffff;
                self.accelerator.set_start_address((u32::from(value) << 16) | lo);
            }
            IFX_ACSAL => {
                let hi = self.accelerator.start_address & 0xffff_0000;
                self.accelerator.set_start_address(hi | u32::from(value));
            }
            IFX_ACEAH => {
                let lo = self.accelerator.end_address & 0xffff;
                self.accelerator.set_end_address((u32::from(value) << 16) | lo);
            }
            IFX_ACEAL => {
                let hi = self.accelerator.end_address & 0xffff_0000;
                self.accelerator.set_end_address(hi | u32::from(value));
            }
            IFX_ACCAH => {
                let lo = self.accelerator.current_address & 0xffff;
                self.accelerator.set_current_address((u32::from(value) << 16) | lo);
            }
            IFX_ACCAL => {
                let hi = self.accelerator.current_address & 0xffff_0000;
                self.accelerator.set_current_address(hi | u32::from(value));
            }
            IFX_FORMAT => self.accelerator.sample_format = value,
            IFX_GAIN => self.accelerator.gain = value as i16,
            IFX_YN1 => self.accelerator.yn1 = value as i16,
            IFX_YN2 => self.accelerator.set_yn2(value as i16),
            IFX_PRED_SCALE => self.accelerator.set_pred_scale(value),
            IFX_ACDRAW => {
                if let Some(ev) = self.accelerator.write_raw(value, dma) {
                    self.handle_accel_event(ev);
                }
            }
            IFX_ACIN => self.accelerator.input = value,
            _ => {
                self.ifx_regs[reg] = value;
            }
        }
    }

    fn handle_accel_event(&mut self, ev: AccelEvent) {
        match ev {
            AccelEvent::RawReadEnd => self.set_exception(ExceptionType::AccelRawReadOverflow),
            AccelEvent::RawWriteEnd => self.set_exception(ExceptionType::AccelRawWriteOverflow),
            AccelEvent::SampleReadEnd => {
                self.set_exception(ExceptionType::AccelSampleReadOverflow);
            }
        }
    }

    /// Executes an internal DSP DMA transfer between MEM1 and IRAM/DRAM.
    fn do_dma(&mut self, dma: &mut dyn DmaMemory) {
        let ext_addr =
            (u32::from(self.ifx_regs[IFX_DSMAH]) << 16) | u32::from(self.ifx_regs[IFX_DSMAL]);
        let ctl = self.ifx_regs[IFX_DSCR];
        let dsp_word_addr = usize::from(self.ifx_regs[IFX_DSPA]);
        let len_bytes = usize::from(self.ifx_regs[IFX_DSBL]);

        if len_bytes == 0 || len_bytes > 0x4000 {
            return;
        }

        let phys = mem1_phys(ext_addr);
        match ctl & 0x3 {
            // DMEM -> MEM1
            x if x == DSP_CR_TO_CPU => self.dma_from_dram(dsp_word_addr, phys, len_bytes, dma),
            // MEM1 -> DMEM
            0 => self.dma_to_dram(dsp_word_addr, phys, len_bytes, dma),
            // IMEM -> MEM1 (unsupported on hardware; ignore)
            x if x == (DSP_CR_IMEM | DSP_CR_TO_CPU) => {}
            // MEM1 -> IMEM
            x if x == DSP_CR_IMEM => self.dma_to_iram(dsp_word_addr, phys, len_bytes, dma),
            _ => {}
        }
    }

    /// DMAs `len_bytes` big-endian 16-bit words from physical MEM1 `phys_addr` into IRAM
    /// and rebuilds the pre-decoded IRAM instruction cache.
    pub fn dma_to_iram(
        &mut self,
        dsp_word_addr: usize,
        phys_addr: u32,
        len_bytes: usize,
        dma: &dyn DmaMemory,
    ) {
        let words = len_bytes / 2;
        let mut buf = [0u8; 64];
        let mut done_words = 0usize;
        while done_words < words {
            let chunk_words = (words - done_words).min(32);
            let chunk_bytes = chunk_words * 2;
            dma.read_mem1(phys_addr.wrapping_add((done_words * 2) as u32), &mut buf[..chunk_bytes]);
            for i in 0..chunk_words {
                let idx = (dsp_word_addr + done_words + i) & 0x0fff;
                self.iram[idx] = u16::from_be_bytes([buf[i * 2], buf[i * 2 + 1]]);
            }
            done_words += chunk_words;
        }
        self.invalidate_iram_cache();
    }

    fn dma_to_dram(
        &mut self,
        dsp_word_addr: usize,
        phys_addr: u32,
        len_bytes: usize,
        dma: &dyn DmaMemory,
    ) {
        let words = len_bytes / 2;
        let mut buf = [0u8; 64];
        let mut done_words = 0usize;
        while done_words < words {
            let chunk_words = (words - done_words).min(32);
            let chunk_bytes = chunk_words * 2;
            dma.read_mem1(phys_addr.wrapping_add((done_words * 2) as u32), &mut buf[..chunk_bytes]);
            for i in 0..chunk_words {
                let idx = (dsp_word_addr + done_words + i) & 0x0fff;
                self.dram[idx] = u16::from_be_bytes([buf[i * 2], buf[i * 2 + 1]]);
            }
            done_words += chunk_words;
        }
    }

    fn dma_from_dram(
        &self,
        dsp_word_addr: usize,
        phys_addr: u32,
        len_bytes: usize,
        dma: &mut dyn DmaMemory,
    ) {
        let words = len_bytes / 2;
        let mut buf = [0u8; 64];
        let mut done_words = 0usize;
        while done_words < words {
            let chunk_words = (words - done_words).min(32);
            let chunk_bytes = chunk_words * 2;
            for i in 0..chunk_words {
                let idx = (dsp_word_addr + done_words + i) & 0x0fff;
                let [hi, lo] = self.dram[idx].to_be_bytes();
                buf[i * 2] = hi;
                buf[i * 2 + 1] = lo;
            }
            dma.write_mem1(phys_addr.wrapping_add((done_words * 2) as u32), &buf[..chunk_bytes]);
            done_words += chunk_words;
        }
    }

    /// Reads a DSP register (`0x00..=0x1F`) with opcode side effects:
    /// reading `ST0..ST3` pops the corresponding stack, and reading `ACM0..1`
    /// saturates to `i16` when `SR_40_MODE_BIT` is set.
    #[inline]
    pub fn op_read_reg(&mut self, reg: usize) -> u16 {
        let reg = reg & 0x1f;
        match reg {
            DSP_REG_AR0..=DSP_REG_AR3 => self.ar[reg - DSP_REG_AR0],
            DSP_REG_IX0..=DSP_REG_IX3 => self.ix[reg - DSP_REG_IX0],
            DSP_REG_WR0..=DSP_REG_WR3 => self.wr[reg - DSP_REG_WR0],
            DSP_REG_ST0..=DSP_REG_ST3 => {
                let stack = match reg - DSP_REG_ST0 {
                    0 => StackReg::Call,
                    1 => StackReg::Data,
                    2 => StackReg::LoopAddress,
                    _ => StackReg::LoopCounter,
                };
                self.pop_stack(stack)
            }
            DSP_REG_ACH0 | DSP_REG_ACH1 => self.ac_h(reg - DSP_REG_ACH0),
            DSP_REG_CR => self.cr,
            DSP_REG_SR => self.sr,
            DSP_REG_PRODL => self.prod_l,
            DSP_REG_PRODM => self.prod_m,
            DSP_REG_PRODH => self.prod_h,
            DSP_REG_PRODM2 => self.prod_m2,
            DSP_REG_AXL0 | DSP_REG_AXL1 => self.ax_l[reg - DSP_REG_AXL0],
            DSP_REG_AXH0 | DSP_REG_AXH1 => self.ax_h[reg - DSP_REG_AXH0],
            DSP_REG_ACL0 | DSP_REG_ACL1 => self.ac_l(reg - DSP_REG_ACL0),
            DSP_REG_ACM0 | DSP_REG_ACM1 => {
                let idx = reg - DSP_REG_ACM0;
                if (self.sr & SR_40_MODE_BIT) != 0 {
                    let acc = self.ac[idx];
                    if acc != i64::from(acc as i32) {
                        return if acc > 0 { 0x7fff } else { 0x8000 };
                    }
                }
                self.ac_m(idx)
            }
            _ => 0,
        }
    }

    /// Writes a DSP register (`0x00..=0x1F`) with opcode side effects:
    /// writing `ST0..ST3` pushes the corresponding stack, `ACH` sign-extends
    /// its low 8 bits, `CR` masks to 8 bits, `SR` clears `SR_100`, and `PRODH`
    /// masks to 8 bits.
    #[inline]
    pub fn op_write_reg(&mut self, reg: usize, val: u16) {
        let reg = reg & 0x1f;
        match reg {
            DSP_REG_AR0..=DSP_REG_AR3 => self.ar[reg - DSP_REG_AR0] = val,
            DSP_REG_IX0..=DSP_REG_IX3 => self.ix[reg - DSP_REG_IX0] = val,
            DSP_REG_WR0..=DSP_REG_WR3 => self.wr[reg - DSP_REG_WR0] = val,
            DSP_REG_ST0..=DSP_REG_ST3 => {
                let stack = match reg - DSP_REG_ST0 {
                    0 => StackReg::Call,
                    1 => StackReg::Data,
                    2 => StackReg::LoopAddress,
                    _ => StackReg::LoopCounter,
                };
                self.store_stack(stack, val);
            }
            DSP_REG_ACH0 | DSP_REG_ACH1 => self.set_ac_h_sext8(reg - DSP_REG_ACH0, val),
            DSP_REG_CR => self.cr = val & 0x00ff,
            DSP_REG_SR => self.sr = val & !SR_100,
            DSP_REG_PRODL => self.prod_l = val,
            DSP_REG_PRODM => self.prod_m = val,
            DSP_REG_PRODH => self.prod_h = val & 0x00ff,
            DSP_REG_PRODM2 => self.prod_m2 = val,
            DSP_REG_AXL0 | DSP_REG_AXL1 => self.ax_l[reg - DSP_REG_AXL0] = val,
            DSP_REG_AXH0 | DSP_REG_AXH1 => self.ax_h[reg - DSP_REG_AXH0] = val,
            DSP_REG_ACL0 | DSP_REG_ACL1 => self.set_ac_l(reg - DSP_REG_ACL0, val),
            DSP_REG_ACM0 | DSP_REG_ACM1 => self.set_ac_m(reg - DSP_REG_ACM0, val),
            _ => {}
        }
    }

    /// Sign-extends `ACM0`/`ACM1` into the full 40-bit accumulator and clears
    /// `ACL` when `SR_40_MODE_BIT` is active.
    #[inline(always)]
    pub fn conditional_extend_accum(&mut self, reg: usize) {
        if (reg == DSP_REG_ACM0 || reg == DSP_REG_ACM1) && (self.sr & SR_40_MODE_BIT) != 0 {
            let idx = reg - DSP_REG_ACM0;
            let m = self.ac_m(idx) as i16;
            self.ac[idx] = i64::from(m) << 16;
        }
    }

    /// Returns the low 16 bits (`ACL`) of accumulator `idx`.
    #[inline(always)]
    #[must_use]
    pub const fn ac_l(&self, idx: usize) -> u16 {
        (self.ac[idx] as u64 & 0xffff) as u16
    }

    /// Returns the mid 16 bits (`ACM`) of accumulator `idx`.
    #[inline(always)]
    #[must_use]
    pub const fn ac_m(&self, idx: usize) -> u16 {
        ((self.ac[idx] as u64 >> 16) & 0xffff) as u16
    }

    /// Returns the high 16 bits (`ACH`, sign-extended from 8 bits) of accumulator `idx`.
    #[inline(always)]
    #[must_use]
    pub const fn ac_h(&self, idx: usize) -> u16 {
        ((self.ac[idx] as u64 >> 32) & 0xffff) as u16
    }

    /// Sets the low 16 bits (`ACL`) of accumulator `idx`.
    #[inline(always)]
    pub fn set_ac_l(&mut self, idx: usize, val: u16) {
        self.ac[idx] = ((self.ac[idx] as u64 & !0xffff) | u64::from(val)) as i64;
    }

    /// Sets the mid 16 bits (`ACM`) of accumulator `idx`.
    #[inline(always)]
    pub fn set_ac_m(&mut self, idx: usize, val: u16) {
        self.ac[idx] = ((self.ac[idx] as u64 & !0xffff_0000) | (u64::from(val) << 16)) as i64;
    }

    /// Sets the high 8 bits (`ACH`) of accumulator `idx`, sign-extended through bits 32..63.
    #[inline(always)]
    pub fn set_ac_h_sext8(&mut self, idx: usize, val: u16) {
        let h = i64::from((val as u8) as i8);
        self.ac[idx] = ((self.ac[idx] as u64 & 0xffff_ffff) | ((h as u64) << 32)) as i64;
    }

    /// Sets a full 40-bit accumulator, sign-extending bit 39 into bits 40..63.
    #[inline(always)]
    pub fn set_long_acc(&mut self, idx: usize, value: i64) {
        self.ac[idx] = (value << 24) >> 24;
    }

    /// Returns the signed 32-bit combined secondary accumulator `AX[idx]`.
    #[inline(always)]
    #[must_use]
    pub const fn get_long_ax(&self, idx: usize) -> i32 {
        (((self.ax_h[idx] as u32) << 16) | (self.ax_l[idx] as u32)) as i32
    }

    /// Computes the combined 40-bit signed product register value.
    #[inline(always)]
    #[must_use]
    pub const fn get_long_product(&self) -> i64 {
        let val = (((self.prod_h as u8) as i8) as i64) << 32;
        let low_prod =
            (((self.prod_m as i64) + (self.prod_m2 as i64)) << 16) | (self.prod_l as i64);
        val.wrapping_add(low_prod)
    }

    /// Computes the rounded 40-bit product register value (convergent round to mid/high).
    #[inline(always)]
    #[must_use]
    pub const fn get_long_product_rounded(&self) -> i64 {
        let prod = self.get_long_product();
        if (prod & 0x1_0000) != 0 {
            prod.wrapping_add(0x8000) & !0xffff
        } else {
            prod.wrapping_add(0x7fff) & !0xffff
        }
    }

    /// Stores a 40-bit signed product into `prod_l`/`prod_m`/`prod_h` (clearing `prod_m2`).
    #[inline(always)]
    pub fn set_long_product(&mut self, value: i64) {
        let v = (value as u64) & 0x0000_00ff_ffff_ffff;
        self.prod_l = v as u16;
        self.prod_m = (v >> 16) as u16;
        self.prod_h = (v >> 32) as u16;
        self.prod_m2 = 0;
    }
}
