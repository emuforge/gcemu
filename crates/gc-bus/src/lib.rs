//! Nintendo GameCube unified single-clock bus, memory map, and peripherals (M4).
#![forbid(unsafe_code)]

use gc_dsp::Dsp;
use gc_dvd::DvdInterface;
use gc_gx::SoftwareGx;
use gc_ipl::HleIpl;
use gc_types::map::{ARAM_SIZE, MEM1_SIZE};
use gc_types::{
    Bus, Cost, Cycle, Deadline, DiscSpeed, DmaMemory, DspMode, GxBackend, GxRenderConfig, IrqLine,
    PadInput, PiIrq, PowerOn, Timed,
};

/// Unified GameCube system bus owning 24 MiB MEM1, 16 MiB ARAM, PI/MI/VI/SI/EXI/AI,
/// and subordinate hardware subsystems.
pub struct SystemBus {
    /// 24 MiB 1T-SRAM main memory (`MEM1`).
    mem1: Vec<u8>,
    /// 16 MiB Auxiliary RAM (`ARAM`).
    aram: Vec<u8>,
    /// Processor Interface interrupt cause register (`0x0C00_3000`).
    pi_cause: u32,
    /// Processor Interface interrupt mask register (`0x0C00_3004`).
    pi_mask: u32,
    /// Next scheduled subsystem event deadline.
    pub deadline: Deadline,
    /// Four GameCube controller ports.
    pub pads: [PadInput; 4],
    /// DVD Drive Interface (DI).
    pub di: DvdInterface,
    /// Macronix DSP subsystem.
    pub dsp: Dsp,
    /// Built-in HLE IPL state.
    pub ipl: HleIpl,
    /// Active Flipper GX rendering backend (1x software by default).
    pub gx: Box<dyn GxBackend>,
}

impl SystemBus {
    /// Allocates and initializes a retail GameCube bus (24 MiB MEM1 + 16 MiB ARAM).
    #[must_use]
    pub fn new(power_on: PowerOn, dsp_mode: DspMode) -> Self {
        Self {
            mem1: vec![0; MEM1_SIZE],
            aram: vec![0; ARAM_SIZE],
            pi_cause: PiIrq::RST_BUTTON,
            pi_mask: 0,
            deadline: Deadline::default(),
            pads: [PadInput::default(); 4],
            di: DvdInterface::new(DiscSpeed::Console),
            dsp: Dsp::new(dsp_mode),
            ipl: HleIpl::new(power_on),
            gx: Box::new(SoftwareGx::new(GxRenderConfig::default())),
        }
    }

    /// Resets RAM, interrupt state, and attached subsystems.
    pub fn reset(&mut self, power_on: PowerOn) {
        self.mem1.fill(0);
        self.aram.fill(0);
        self.pi_cause = PiIrq::RST_BUTTON;
        self.pi_mask = 0;
        self.deadline.clear();
        self.di.reset();
        self.dsp.reset();
        self.ipl = HleIpl::new(power_on);
        self.gx.reset();
    }

    /// Replaces the active Flipper GX backend (for example switching to Vulkan).
    pub fn set_gx_backend(&mut self, backend: Box<dyn GxBackend>) {
        self.gx = backend;
    }

    /// Recomputes [`SystemBus::deadline`] from all active timed subsystems.
    pub fn refresh_deadline(&mut self) {
        self.deadline.clear();
        self.deadline.earlier(self.di.next_event());
    }

    /// Immutable view of 16 MiB ARAM.
    #[must_use]
    pub fn aram(&self) -> &[u8] {
        &self.aram
    }

    /// Mutable view of 16 MiB ARAM.
    pub fn aram_mut(&mut self) -> &mut [u8] {
        &mut self.aram
    }
}

impl IrqLine for SystemBus {
    fn set_irq(&mut self, mask: u32, asserted: bool) {
        let bits = mask & PiIrq::MASKABLE_BITS;
        if asserted {
            self.pi_cause |= bits;
        } else {
            self.pi_cause &= !bits;
        }
    }

    fn irq_pending(&self) -> bool {
        (self.pi_cause & self.pi_mask & PiIrq::MASKABLE_BITS) != 0
    }
}

impl DmaMemory for SystemBus {
    fn read_mem1(&self, addr: u32, dst: &mut [u8]) {
        let start = (addr as usize) % MEM1_SIZE;
        let len = dst.len().min(MEM1_SIZE - start);
        dst[..len].copy_from_slice(&self.mem1[start..start + len]);
    }

    fn write_mem1(&mut self, addr: u32, src: &[u8]) {
        let start = (addr as usize) % MEM1_SIZE;
        let len = src.len().min(MEM1_SIZE - start);
        self.mem1[start..start + len].copy_from_slice(&src[..len]);
    }

    fn read_aram(&self, addr: u32, dst: &mut [u8]) {
        let start = (addr as usize) % ARAM_SIZE;
        let len = dst.len().min(ARAM_SIZE - start);
        dst[..len].copy_from_slice(&self.aram[start..start + len]);
    }

    fn write_aram(&mut self, addr: u32, src: &[u8]) {
        let start = (addr as usize) % ARAM_SIZE;
        let len = src.len().min(ARAM_SIZE - start);
        self.aram[start..start + len].copy_from_slice(&src[..len]);
    }
}

impl Bus for SystemBus {
    fn read8(&mut self, addr: u32, _now: Cycle) -> (u8, Cost) {
        let idx = addr as usize;
        if idx < MEM1_SIZE { (self.mem1[idx], 0) } else { (0, 0) }
    }

    fn read16(&mut self, addr: u32, _now: Cycle) -> (u16, Cost) {
        let idx = addr as usize;
        if idx + 2 <= MEM1_SIZE {
            let val = u16::from_be_bytes([self.mem1[idx], self.mem1[idx + 1]]);
            (val, 0)
        } else {
            (0, 0)
        }
    }

    fn read32(&mut self, addr: u32, _now: Cycle) -> (u32, Cost) {
        let idx = addr as usize;
        if idx + 4 <= MEM1_SIZE {
            let val = u32::from_be_bytes([
                self.mem1[idx],
                self.mem1[idx + 1],
                self.mem1[idx + 2],
                self.mem1[idx + 3],
            ]);
            (val, 0)
        } else {
            (0, 0)
        }
    }

    fn read64(&mut self, addr: u32, _now: Cycle) -> (u64, Cost) {
        let idx = addr as usize;
        if idx + 8 <= MEM1_SIZE {
            let mut bytes = [0u8; 8];
            bytes.copy_from_slice(&self.mem1[idx..idx + 8]);
            (u64::from_be_bytes(bytes), 0)
        } else {
            (0, 0)
        }
    }

    fn write8(&mut self, addr: u32, value: u8, _now: Cycle) -> Cost {
        let idx = addr as usize;
        if idx < MEM1_SIZE {
            self.mem1[idx] = value;
        }
        0
    }

    fn write16(&mut self, addr: u32, value: u16, _now: Cycle) -> Cost {
        let idx = addr as usize;
        if idx + 2 <= MEM1_SIZE {
            self.mem1[idx..idx + 2].copy_from_slice(&value.to_be_bytes());
        }
        0
    }

    fn write32(&mut self, addr: u32, value: u32, _now: Cycle) -> Cost {
        let idx = addr as usize;
        if idx + 4 <= MEM1_SIZE {
            self.mem1[idx..idx + 4].copy_from_slice(&value.to_be_bytes());
        }
        0
    }

    fn write64(&mut self, addr: u32, value: u64, _now: Cycle) -> Cost {
        let idx = addr as usize;
        if idx + 8 <= MEM1_SIZE {
            self.mem1[idx..idx + 8].copy_from_slice(&value.to_be_bytes());
        }
        0
    }

    fn write_gather_pipe(&mut self, burst: &[u8; 32], _now: Cycle) {
        self.gx.submit_fifo(burst);
    }

    fn mem1(&self) -> &[u8] {
        &self.mem1
    }

    fn mem1_mut(&mut self) -> &mut [u8] {
        &mut self.mem1
    }

    fn external_irq_pending(&self) -> bool {
        self.irq_pending()
    }
}
