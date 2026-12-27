//! Monomorphized [`gc_types::Bus`] bridge connecting the Gekko CPU to all
//! Flipper hardware subsystems with zero dynamic dispatch on hot paths.

use forge_state::{StateIo, Stateful};
use gc_bus::{
    AudioInterface, EventKind, EventScheduler, ExiDevice, ExpansionInterface, MemoryBacking,
    MemoryInterface, PiAction, ProcessorInterface, SerialInterface, VideoInterface,
};
use gc_dsp::Dsp;
use gc_dvd::{DiscImage, DvdInterface};
use gc_gx::cp::{ctrl_bits as cp_ctrl, reg as cp_reg};
use gc_gx::{BpState, CpState, DrawPacket, EfbCopyRequest, GxEventSink, PeState, XfState};
use gc_ipl::ExiIplDevice;
use gc_types::map::{
    AI_BASE, ARAM_SIZE, CP_BASE, DI_BASE, DSP_BASE, EFB_PHYSICAL_BASE, EFB_UNCACHED_BASE, EXI_BASE,
    GX_FIFO_PHYSICAL_BASE, MEM1_CACHED_BASE, MEM1_SIZE, MEM1_UNCACHED_BASE, MI_BASE,
    MMIO_UNCACHED_BASE, PE_BASE, PI_BASE, SI_BASE, VI_BASE,
};
use gc_types::{
    Bus, Cost, Cycle, DmaMemory, DspInterface, IrqLine, NEVER, PadInput, PiIrq, PowerOn,
    RumbleCommand, Timed, VideoStandard,
};

use crate::gx::ActiveGx;

/// Send-safe Flipper bus state owned by [`crate::Machine`].
///
/// Mirrors `gc_bus::SystemBus` with all concrete `Send` hardware subsystems
/// (without unused non-`Send` boxed trait slots) so [`crate::Machine`] is
/// strictly `Send` under `#![forbid(unsafe_code)]`.
pub struct BusState {
    /// Pre-allocated 24 MiB MEM1 and 16 MiB ARAM backing store.
    pub mem: MemoryBacking,
    /// Single-clock 486 MHz zero-allocation event scheduler.
    pub scheduler: EventScheduler,
    /// Processor Interface (`0x0C00_3000`).
    pub pi: ProcessorInterface,
    /// Memory Interface (`0x0C00_4000`).
    pub mi: MemoryInterface,
    /// Video Interface (`0x0C00_2000`).
    pub vi: VideoInterface,
    /// Serial Interface (`0x0C00_6400`) and 4-port GameCube controllers.
    pub si: SerialInterface,
    /// Expansion Interface (`0x0C00_6800`) and Slot A/B 16 MiB Memory Cards.
    pub exi: ExpansionInterface,
    /// Audio Interface (`0x0C00_6C00`) placeholder preserved for `BUS0` v1 layout.
    pub ai: AudioInterface,
    /// Active controller input state for ports 0..3.
    pub pads: [PadInput; 4],
    /// Active video standard (`Ntsc`, `Pal`, or `Pal60`).
    pub video_standard: VideoStandard,
    /// Last cycle timestamp reached by `CoreBus::catch_up`.
    pub cycle: Cycle,
    field_ready: bool,
    last_field_even: bool,
}

impl BusState {
    /// Allocates and initializes a retail GameCube bus state.
    #[must_use]
    pub fn new(power_on: PowerOn, video_standard: VideoStandard) -> Self {
        let mut s = Self {
            mem: MemoryBacking::new(),
            scheduler: EventScheduler::new(),
            pi: ProcessorInterface::new(),
            mi: MemoryInterface::new(),
            vi: VideoInterface::new(video_standard, power_on),
            si: SerialInterface::new(),
            exi: ExpansionInterface::new(),
            ai: AudioInterface::new(),
            pads: [PadInput::default(); 4],
            video_standard,
            cycle: 0,
            field_ready: false,
            last_field_even: false,
        };
        s.vi.si_poll_x_lines = s.si.poll_x_lines();
        s
    }

    /// Resets RAM, scheduler, and Flipper peripherals while preserving attached
    /// Memory Card flash images.
    pub fn reset(&mut self, power_on: PowerOn) {
        self.mem.clear();
        self.scheduler.reset();
        self.pi.reset();
        self.mi.reset();
        self.vi.apply_preset(self.video_standard, power_on);
        self.si.reset();
        self.exi.reset();
        self.ai.reset();
        self.vi.si_poll_x_lines = self.si.poll_x_lines();
        self.cycle = 0;
        self.field_ready = false;
        self.last_field_even = false;
    }

    /// Returns the active Joybus rumble command for controller `port` (`0..4`).
    #[inline]
    #[must_use]
    pub const fn rumble(&self, port: usize) -> RumbleCommand {
        self.si.rumble(port)
    }

    /// Clears and returns the pending field-ready flag.
    pub fn take_field_ready(&mut self) -> Option<bool> {
        if self.field_ready {
            self.field_ready = false;
            Some(self.last_field_even)
        } else {
            None
        }
    }
}

impl Stateful for BusState {
    fn state(&mut self, io: &mut StateIo) {
        io.section(*b"BUS0", 1, |io, _| {
            self.mem.mem1.resize(MEM1_SIZE, 0);
            self.mem.aram.resize(ARAM_SIZE, 0);
            io.bytes(&mut self.mem.mem1);
            io.bytes(&mut self.mem.aram);
            self.scheduler.state(io);
            self.pi.state(io);
            self.mi.state(io);
            self.vi.state(io);
            self.si.state(io);
            self.exi.state(io);
            self.ai.state(io);
            self.pads.state(io);
            self.video_standard.state(io);
            self.cycle.state(io);
            self.field_ready.state(io);
            self.last_field_even.state(io);
        });
    }
}

/// Lightweight adapter supplying the live Gekko cycle timestamp to
/// [`ExiIplDevice`] when EXI Channel 0 Device 1 transfers occur.
struct IplExiAdapter<'a> {
    dev: &'a mut ExiIplDevice,
    now: Cycle,
}

impl ExiDevice for IplExiAdapter<'_> {
    fn set_cs(&mut self, selected: bool) {
        self.dev.set_cs(selected);
    }

    fn transfer_byte(&mut self, byte: &mut u8) {
        *byte = self.dev.transfer_byte(*byte, self.now);
    }
}

/// Concrete zero-allocation [`Bus`] bridge wiring `Gekko` to `BusState`,
/// `DvdInterface` + `DiscImage`, `Dsp`, `ActiveGx` (plus an optional external
/// [`GxEventSink`]), and `ExiIplDevice`.
pub struct CoreBus<'a, 's> {
    /// Unified Flipper bus (MEM1, ARAM, scheduler, PI, MI, VI, SI, EXI/MemCards).
    pub bus: &'a mut BusState,
    /// Optical Drive Interface (`0x0C00_6000`).
    pub di: &'a mut DvdInterface,
    /// Currently mounted disc image (if any).
    pub disc: &'a mut Option<DiscImage>,
    /// Macronix DSP + ARAM/Audio DMA + Audio Interface (`0x0C00_5000` / `0x0C00_6C00`).
    pub dsp: &'a mut Dsp,
    /// Flipper GX frontend (CP/XF/BP/PE/TEV) + active renderer (Software or Vulkan).
    pub gx: &'a mut ActiveGx,
    /// EXI Channel 0 Device 1 (HLE IPL MaskROM, SRAM, RTC, UART `OSReport`).
    pub ipl: &'a mut ExiIplDevice,
    /// Optional external GX event sink overriding `ActiveGx`'s built-in rasterizer.
    pub gx_sink: Option<&'s mut (dyn GxEventSink + 's)>,
    /// Physical MEM1 `(addr, len)` ranges dirtied by DMA writes during this slice
    /// so `GekkoJit` can invalidate any overlapping compiled code blocks.
    pub dma_dirty: &'a mut Vec<(u32, u32)>,
    /// True once VI completes a video field during the current step.
    pub field_ready: bool,
    /// Parity of the most recently completed VI field (`true` = even/bottom).
    pub last_field_even: bool,
}

struct SinkRef<'b>(&'b mut (dyn GxEventSink + 'b));

impl GxEventSink for SinkRef<'_> {
    fn on_draw(
        &mut self,
        packet: DrawPacket<'_>,
        cp: &CpState,
        xf: &XfState,
        bp: &BpState,
        pe: &mut PeState,
        mem1: &[u8],
    ) {
        self.0.on_draw(packet, cp, xf, bp, pe, mem1);
    }

    fn on_efb_copy(
        &mut self,
        req: &EfbCopyRequest,
        bp: &BpState,
        pe: &mut PeState,
        mem1: &mut [u8],
    ) {
        self.0.on_efb_copy(req, bp, pe, mem1);
    }

    fn on_tlut_load(&mut self, bp: &BpState) {
        self.0.on_tlut_load(bp);
    }

    fn on_tmem_preload(&mut self, bp: &BpState) {
        self.0.on_tmem_preload(bp);
    }

    fn on_tex_invalidate(&mut self, bp: &BpState) {
        self.0.on_tex_invalidate(bp);
    }

    fn on_pe_token(&mut self, token: u16, raise_irq: bool) {
        self.0.on_pe_token(token, raise_irq);
    }

    fn on_draw_done(&mut self) {
        self.0.on_draw_done();
    }
}

impl CoreBus<'_, '_> {
    /// Resolves a physical or BAT-aliased MEM1 address into `0..MEM1_SIZE`.
    #[inline(always)]
    fn mem1_offset(addr: u32, size: usize) -> Option<usize> {
        let off = if addr < MEM1_SIZE as u32 {
            addr as usize
        } else if (MEM1_CACHED_BASE..MEM1_CACHED_BASE + MEM1_SIZE as u32).contains(&addr) {
            (addr - MEM1_CACHED_BASE) as usize
        } else if (MEM1_UNCACHED_BASE..MEM1_UNCACHED_BASE + MEM1_SIZE as u32).contains(&addr) {
            (addr - MEM1_UNCACHED_BASE) as usize
        } else {
            return None;
        };
        if off + size <= MEM1_SIZE { Some(off) } else { None }
    }

    /// Normalizes a physical or uncached virtual Flipper MMIO address into
    /// `0x0C00_0000..0x0C01_0000`.
    #[inline(always)]
    fn mmio_addr(addr: u32) -> Option<u32> {
        if (CP_BASE..CP_BASE + 0x1_0000).contains(&addr) {
            Some(addr)
        } else if (MMIO_UNCACHED_BASE..MMIO_UNCACHED_BASE + 0x1_0000).contains(&addr) {
            Some(addr - MMIO_UNCACHED_BASE + CP_BASE)
        } else {
            None
        }
    }

    /// Normalizes a physical or uncached virtual EFB address into `0x0800_0000..0x0C00_0000`.
    #[inline(always)]
    fn efb_addr(addr: u32) -> Option<u32> {
        if (EFB_PHYSICAL_BASE..CP_BASE).contains(&addr) {
            Some(addr)
        } else if (EFB_UNCACHED_BASE..MMIO_UNCACHED_BASE).contains(&addr) {
            Some(addr - EFB_UNCACHED_BASE + EFB_PHYSICAL_BASE)
        } else {
            None
        }
    }

    /// Synchronizes all peripheral interrupt lines onto `PI_INTERRUPT_CAUSE`.
    #[inline]
    pub fn sync_irqs(&mut self) {
        self.bus.pi.set_irq(PiIrq::VI, self.bus.vi.irq_pending());
        self.bus.pi.set_irq(PiIrq::SI, self.bus.si.irq_pending());
        self.bus.pi.set_irq(PiIrq::EXI, self.bus.exi.irq_pending(None));
        self.bus.pi.set_irq(PiIrq::MI, self.bus.mi.irq_pending());
        self.bus.pi.set_irq(PiIrq::DI, self.di.irq_pending());
        self.bus.pi.set_irq(PiIrq::DSP, self.dsp.irq_pending());
        self.bus.pi.set_irq(PiIrq::AI, self.dsp.ai_irq_pending());
        let gx_mask = self.gx.irq_mask();
        self.bus.pi.set_irq(PiIrq::CP, (gx_mask & PiIrq::CP) != 0);
        self.bus.pi.set_irq(PiIrq::PE_TOKEN, (gx_mask & PiIrq::PE_TOKEN) != 0);
        self.bus.pi.set_irq(PiIrq::PE_FINISH, (gx_mask & PiIrq::PE_FINISH) != 0);
    }

    /// Refreshes the unified scheduler deadline from all attached subsystems.
    #[inline]
    pub fn refresh_deadline(&mut self) {
        self.bus.scheduler.schedule_at(EventKind::ViHalfLine, self.bus.vi.next_event());
        self.bus
            .scheduler
            .schedule_at(EventKind::ExiMemcardACmd, self.bus.exi.memcards[0].cmd_done_at);
        self.bus
            .scheduler
            .schedule_at(EventKind::ExiMemcardADma, self.bus.exi.memcards[0].dma_done_at);
        self.bus
            .scheduler
            .schedule_at(EventKind::ExiMemcardBCmd, self.bus.exi.memcards[1].cmd_done_at);
        self.bus
            .scheduler
            .schedule_at(EventKind::ExiMemcardBDma, self.bus.exi.memcards[1].dma_done_at);
        self.bus.scheduler.schedule_at(EventKind::AiStream, NEVER);
        let ext = self.di.next_event().min(self.dsp.next_event());
        self.bus.scheduler.schedule_at(EventKind::External, ext);
    }

    /// Earliest upcoming hardware event across VI, EXI, DI, and DSP.
    #[inline]
    #[must_use]
    pub fn next_event(&self) -> Cycle {
        self.bus.scheduler.next_event()
    }

    /// Drains pending GP FIFO commands from MEM1 into either the attached
    /// external [`GxEventSink`] or the built-in 1x [`SoftwareGx`] renderer.
    fn drain_gp_fifo(&mut self) {
        if (self.gx.gx_state().cp.ctrl & cp_ctrl::GP_READ_ENABLE) == 0
            || self.gx.gx_state().cp.fifo_rw_distance < 32
        {
            return;
        }
        if let Some(sink) = &mut self.gx_sink {
            let mut wrapper = SinkRef(&mut **sink);
            self.gx.frontend_mut().process_gp_fifo_to(&mut self.bus.mem.mem1, &mut wrapper);
        } else {
            self.gx.process_gp_fifo(&mut self.bus.mem.mem1);
        }
        self.sync_gx_irqs();
    }

    /// Feeds raw FIFO bytes directly into the GX frontend and active sink.
    fn submit_direct_fifo(&mut self, bytes: &[u8]) {
        if let Some(sink) = &mut self.gx_sink {
            let mut wrapper = SinkRef(&mut **sink);
            self.gx.frontend_mut().submit_fifo_to(bytes, &mut self.bus.mem.mem1, &mut wrapper);
        } else {
            self.gx.submit_fifo_with_mem(bytes, &mut self.bus.mem.mem1);
        }
        self.sync_gx_irqs();
    }

    #[inline]
    fn sync_gx_irqs(&mut self) {
        let gx_mask = self.gx.irq_mask();
        self.bus.pi.set_irq(PiIrq::CP, (gx_mask & PiIrq::CP) != 0);
        self.bus.pi.set_irq(PiIrq::PE_TOKEN, (gx_mask & PiIrq::PE_TOKEN) != 0);
        self.bus.pi.set_irq(PiIrq::PE_FINISH, (gx_mask & PiIrq::PE_FINISH) != 0);
    }

    /// Advances all Flipper peripherals lazily up to Gekko cycle `to`.
    pub fn catch_up(&mut self, to: Cycle) {
        if to <= self.bus.cycle {
            return;
        }
        while let Some((kind, at)) = self.bus.scheduler.pop_due(to) {
            match kind {
                EventKind::ViHalfLine => {
                    let ev = self.bus.vi.catch_up_events(at);
                    for _ in 0..ev.si_polls {
                        self.bus.si.poll_devices(&self.bus.pads);
                    }
                    if ev.field_finished {
                        self.field_ready = true;
                        self.last_field_even = ev.finished_even_field;
                    }
                    self.bus.scheduler.schedule_at(EventKind::ViHalfLine, self.bus.vi.next_event());
                }
                EventKind::ExiMemcardACmd
                | EventKind::ExiMemcardADma
                | EventKind::ExiMemcardBCmd
                | EventKind::ExiMemcardBDma => {
                    self.bus.exi.catch_up(at);
                    self.bus.scheduler.schedule_at(
                        EventKind::ExiMemcardACmd,
                        self.bus.exi.memcards[0].cmd_done_at,
                    );
                    self.bus.scheduler.schedule_at(
                        EventKind::ExiMemcardADma,
                        self.bus.exi.memcards[0].dma_done_at,
                    );
                    self.bus.scheduler.schedule_at(
                        EventKind::ExiMemcardBCmd,
                        self.bus.exi.memcards[1].cmd_done_at,
                    );
                    self.bus.scheduler.schedule_at(
                        EventKind::ExiMemcardBDma,
                        self.bus.exi.memcards[1].dma_done_at,
                    );
                }
                EventKind::External => {
                    self.di.catch_up(at);
                    self.dsp.catch_up(at, &mut self.bus.mem);
                    let ext = self.di.next_event().min(self.dsp.next_event());
                    self.bus.scheduler.schedule_at(EventKind::External, ext);
                }
                EventKind::AiStream | EventKind::SiTransfer => {}
            }
            self.sync_irqs();
        }
        self.bus.scheduler.advance_now(to);
        self.bus.cycle = to;
    }

    #[cold]
    fn read_mmio8(&mut self, phys: u32, now: Cycle) -> u8 {
        if (VI_BASE..VI_BASE + 0x1000).contains(&phys) {
            return self.bus.vi.read8(phys - VI_BASE, now);
        }
        let word = self.read_mmio32(phys & !3, now);
        let shift = (3 - (phys & 3)) * 8;
        (word >> shift) as u8
    }

    #[cold]
    fn read_mmio16(&mut self, phys: u32, now: Cycle) -> u16 {
        match phys & 0xFFFF_FC00 {
            CP_BASE => self.gx.read_cp_mmio16((phys - CP_BASE) as u16),
            PE_BASE => self.gx.read_pe_mmio16((phys - PE_BASE) as u16),
            VI_BASE => self.bus.vi.read16(phys - VI_BASE, now),
            PI_BASE => self.bus.pi.read16(phys - PI_BASE),
            MI_BASE => self.bus.mi.read16(phys - MI_BASE),
            DSP_BASE => {
                // Step LLE/HLE DSP up to `now` on mailbox/control reads so CPU
                // polling loops immediately observe DSP replies without stalling.
                if now > self.dsp.at {
                    self.dsp.catch_up(now, &mut self.bus.mem);
                    self.bus.pi.set_irq(PiIrq::DSP, self.dsp.irq_pending());
                    self.bus.pi.set_irq(PiIrq::AI, self.dsp.ai_irq_pending());
                }
                let val = self.dsp.read_mmio16((phys - DSP_BASE) as u16, now);
                self.bus.pi.set_irq(PiIrq::DSP, self.dsp.irq_pending());
                self.refresh_external_deadline();
                val
            }
            SI_BASE => {
                let v = self.bus.si.read16(phys - SI_BASE);
                self.bus.pi.set_irq(PiIrq::SI, self.bus.si.irq_pending());
                v
            }
            _ => {
                let word = self.read_mmio32(phys & !3, now);
                if (phys & 2) == 0 { (word >> 16) as u16 } else { word as u16 }
            }
        }
    }

    #[cold]
    fn read_mmio32(&mut self, phys: u32, now: Cycle) -> u32 {
        match phys & 0xFFFF_FC00 {
            CP_BASE | PE_BASE | DSP_BASE => {
                let hi = u32::from(self.read_mmio16(phys, now));
                let lo = u32::from(self.read_mmio16(phys + 2, now));
                (hi << 16) | lo
            }
            VI_BASE => self.bus.vi.read32(phys - VI_BASE, now),
            PI_BASE => self.bus.pi.read32(phys - PI_BASE),
            MI_BASE => self.bus.mi.read32(phys - MI_BASE),
            DI_BASE => {
                let v = self.di.read_reg32(phys - DI_BASE, now);
                self.bus.pi.set_irq(PiIrq::DI, self.di.irq_pending());
                self.refresh_external_deadline();
                v
            }
            SI_BASE => {
                let v = self.bus.si.read32(phys - SI_BASE);
                self.bus.pi.set_irq(PiIrq::SI, self.bus.si.irq_pending());
                v
            }
            EXI_BASE => {
                self.bus.exi.catch_up(now);
                let v = self.bus.exi.read32(phys - EXI_BASE);
                self.bus.pi.set_irq(PiIrq::EXI, self.bus.exi.irq_pending(None));
                v
            }
            AI_BASE => {
                let v = self.dsp.read_ai_mmio32((phys - AI_BASE) as u16, now);
                self.bus.pi.set_irq(PiIrq::AI, self.dsp.ai_irq_pending());
                self.refresh_external_deadline();
                v
            }
            _ => 0,
        }
    }

    #[cold]
    fn write_mmio16(&mut self, phys: u32, value: u16, now: Cycle) {
        match phys & 0xFFFF_FC00 {
            CP_BASE => {
                let off = (phys - CP_BASE) as u16;
                self.gx.write_cp_mmio16(off, value);
                if matches!(
                    off & 0x7E,
                    cp_reg::CTRL
                        | cp_reg::FIFO_RW_DIST_HI
                        | cp_reg::FIFO_WRITE_PTR_HI
                        | cp_reg::FIFO_BP_HI
                        | cp_reg::FIFO_READ_PTR_HI
                ) {
                    self.drain_gp_fifo();
                } else {
                    self.sync_gx_irqs();
                }
            }
            PE_BASE => {
                self.gx.write_pe_mmio16((phys - PE_BASE) as u16, value);
                self.sync_gx_irqs();
            }
            VI_BASE => {
                self.bus.vi.write16(phys - VI_BASE, value, now);
                self.bus.pi.set_irq(PiIrq::VI, self.bus.vi.irq_pending());
                self.bus.scheduler.schedule_at(EventKind::ViHalfLine, self.bus.vi.next_event());
            }
            MI_BASE => {
                self.bus.mi.write16(phys - MI_BASE, value);
                self.bus.pi.set_irq(PiIrq::MI, self.bus.mi.irq_pending());
            }
            DSP_BASE => {
                let off = (phys - DSP_BASE) as u16;
                let pre_mm_addr = self.dsp.aram_dma.mm_addr & 0x01FF_FFFF;
                let is_aram_to_mram_start = (off & 0x0FFF) == gc_dsp::AR_DMA_CNT_L
                    && (self.dsp.aram_dma.cnt & 0x8000_0000) != 0;
                let dma_len = if is_aram_to_mram_start {
                    ((self.dsp.aram_dma.cnt & 0x7FFF_0000) | u32::from(value & 0xFFE0))
                        & 0x7FFF_FFFF
                } else {
                    0
                };
                self.dsp.write_mmio16(off, value, now, &mut self.bus.mem);
                if dma_len > 0 {
                    self.dma_dirty.push((pre_mm_addr, dma_len));
                }
                self.bus.pi.set_irq(PiIrq::DSP, self.dsp.irq_pending());
                self.bus.pi.set_irq(PiIrq::AI, self.dsp.ai_irq_pending());
                self.refresh_external_deadline();
            }
            SI_BASE => {
                self.bus.si.write16(phys - SI_BASE, value);
            }
            _ => {}
        }
    }

    #[cold]
    fn write_mmio32(&mut self, phys: u32, value: u32, now: Cycle) {
        match phys & 0xFFFF_FC00 {
            CP_BASE | PE_BASE | DSP_BASE => {
                self.write_mmio16(phys, (value >> 16) as u16, now);
                self.write_mmio16(phys + 2, value as u16, now);
            }
            VI_BASE => {
                self.bus.vi.write32(phys - VI_BASE, value, now);
                self.bus.pi.set_irq(PiIrq::VI, self.bus.vi.irq_pending());
                self.bus.scheduler.schedule_at(EventKind::ViHalfLine, self.bus.vi.next_event());
            }
            PI_BASE => match self.bus.pi.write32(phys - PI_BASE, value) {
                PiAction::None => {}
                PiAction::ResetFifo => {
                    self.gx.gx_state_mut().cp.reset();
                    self.gx.gx_state_mut().fifo.clear();
                    self.sync_gx_irqs();
                }
                PiAction::ResetDvdDrive => {
                    self.di.reset();
                    if let Some(drive) = self.disc.as_mut().and_then(DiscImage::as_drive_mut) {
                        self.di.mount_disc(drive.disc_size());
                    }
                    self.bus.pi.set_irq(PiIrq::DI, self.di.irq_pending());
                    self.refresh_external_deadline();
                }
            },
            MI_BASE => {
                self.bus.mi.write32(phys - MI_BASE, value);
                self.bus.pi.set_irq(PiIrq::MI, self.bus.mi.irq_pending());
            }
            DI_BASE => {
                let off = phys - DI_BASE;
                let is_di_dma_start = (off & 0x3C) == gc_dvd::reg::CR
                    && (value & gc_dvd::cr_bits::TSTART) != 0
                    && (value & gc_dvd::cr_bits::DMA) != 0
                    && (value & gc_dvd::cr_bits::RW) == 0;
                let di_mar = if is_di_dma_start {
                    self.di.read_reg32(gc_dvd::reg::MAR, now) & 0x01FF_FFFF
                } else {
                    0
                };
                let di_len =
                    if is_di_dma_start { self.di.read_reg32(gc_dvd::reg::LENGTH, now) } else { 0 };
                let drive = self.disc.as_mut().and_then(DiscImage::as_drive_mut);
                self.di.write_reg32(off, value, now, &mut self.bus.mem, drive);
                if is_di_dma_start && di_len > 0 {
                    self.dma_dirty.push((di_mar, di_len));
                }
                self.bus.pi.set_irq(PiIrq::DI, self.di.irq_pending());
                self.refresh_external_deadline();
            }
            SI_BASE => {
                self.bus.si.write32(phys - SI_BASE, value, &self.bus.pads);
                self.bus.vi.si_poll_x_lines = self.bus.si.poll_x_lines();
                self.bus.pi.set_irq(PiIrq::SI, self.bus.si.irq_pending());
            }
            EXI_BASE => {
                let off = phys - EXI_BASE;
                let ch_idx = (off / 0x14) as usize;
                let reg_off = off % 0x14;
                let is_exi_dma_read = ch_idx < 3
                    && reg_off == 0x0C
                    && (value & 1) != 0
                    && (value & 2) != 0
                    && ((value >> 2) & 3) != 1;
                let exi_mar = if is_exi_dma_read {
                    self.bus.exi.channels[ch_idx].mar & 0x01FF_FFFF
                } else {
                    0
                };
                let exi_len =
                    if is_exi_dma_read { self.bus.exi.channels[ch_idx].length } else { 0 };
                self.bus.exi.catch_up(now);
                let mut ipl_adapter = IplExiAdapter { dev: self.ipl, now };
                self.bus.exi.write32(off, value, now, &mut self.bus.mem, Some(&mut ipl_adapter));
                if is_exi_dma_read && exi_len > 0 {
                    self.dma_dirty.push((exi_mar, exi_len));
                }
                self.bus.pi.set_irq(PiIrq::EXI, self.bus.exi.irq_pending(None));
                self.bus
                    .scheduler
                    .schedule_at(EventKind::ExiMemcardACmd, self.bus.exi.memcards[0].cmd_done_at);
                self.bus
                    .scheduler
                    .schedule_at(EventKind::ExiMemcardADma, self.bus.exi.memcards[0].dma_done_at);
                self.bus
                    .scheduler
                    .schedule_at(EventKind::ExiMemcardBCmd, self.bus.exi.memcards[1].cmd_done_at);
                self.bus
                    .scheduler
                    .schedule_at(EventKind::ExiMemcardBDma, self.bus.exi.memcards[1].dma_done_at);
            }
            AI_BASE => {
                self.dsp.write_ai_mmio32((phys - AI_BASE) as u16, value, now);
                self.bus.pi.set_irq(PiIrq::AI, self.dsp.ai_irq_pending());
                self.refresh_external_deadline();
            }
            GX_FIFO_PHYSICAL_BASE => {
                self.submit_direct_fifo(&value.to_be_bytes());
            }
            _ => {}
        }
    }

    #[inline]
    fn refresh_external_deadline(&mut self) {
        let ext = self.di.next_event().min(self.dsp.next_event());
        self.bus.scheduler.schedule_at(EventKind::External, ext);
    }
}

impl Bus for CoreBus<'_, '_> {
    #[inline]
    fn read8(&mut self, addr: u32, now: Cycle) -> (u8, Cost) {
        if let Some(off) = Self::mem1_offset(addr, 1) {
            return (self.bus.mem.read_mem1_u8(off), 0);
        }
        if let Some(phys) = Self::mmio_addr(addr) {
            return (self.read_mmio8(phys, now), 0);
        }
        if let Some(efb) = Self::efb_addr(addr) {
            let word = self.gx.read_efb32(efb & !3);
            let shift = (3 - (efb & 3)) * 8;
            return ((word >> shift) as u8, 0);
        }
        (0, 0)
    }

    #[inline]
    fn read16(&mut self, addr: u32, now: Cycle) -> (u16, Cost) {
        if let Some(off) = Self::mem1_offset(addr, 2) {
            return (self.bus.mem.read_mem1_u16(off), 0);
        }
        if let Some(phys) = Self::mmio_addr(addr) {
            return (self.read_mmio16(phys, now), 0);
        }
        if let Some(efb) = Self::efb_addr(addr) {
            let word = self.gx.read_efb32(efb & !3);
            let val = if (efb & 2) == 0 { (word >> 16) as u16 } else { word as u16 };
            return (val, 0);
        }
        (0, 0)
    }

    #[inline]
    fn read32(&mut self, addr: u32, now: Cycle) -> (u32, Cost) {
        if let Some(off) = Self::mem1_offset(addr, 4) {
            return (self.bus.mem.read_mem1_u32(off), 0);
        }
        if let Some(phys) = Self::mmio_addr(addr) {
            return (self.read_mmio32(phys, now), 0);
        }
        if let Some(efb) = Self::efb_addr(addr) {
            return (self.gx.read_efb32(efb), 0);
        }
        (0, 0)
    }

    #[inline]
    fn read64(&mut self, addr: u32, now: Cycle) -> (u64, Cost) {
        if let Some(off) = Self::mem1_offset(addr, 8) {
            return (self.bus.mem.read_mem1_u64(off), 0);
        }
        let (hi, c1) = self.read32(addr, now);
        let (lo, c2) = self.read32(addr.wrapping_add(4), now);
        ((u64::from(hi) << 32) | u64::from(lo), c1 + c2)
    }

    #[inline]
    fn write8(&mut self, addr: u32, value: u8, _now: Cycle) -> Cost {
        if let Some(off) = Self::mem1_offset(addr, 1) {
            self.bus.mem.write_mem1_u8(off, value);
            return 0;
        }
        if let Some(phys) = Self::mmio_addr(addr)
            && (GX_FIFO_PHYSICAL_BASE..GX_FIFO_PHYSICAL_BASE + 0x100).contains(&phys)
        {
            self.submit_direct_fifo(&[value]);
        }
        0
    }

    #[inline]
    fn write16(&mut self, addr: u32, value: u16, now: Cycle) -> Cost {
        if let Some(off) = Self::mem1_offset(addr, 2) {
            self.bus.mem.write_mem1_u16(off, value);
            return 0;
        }
        if let Some(phys) = Self::mmio_addr(addr) {
            if (GX_FIFO_PHYSICAL_BASE..GX_FIFO_PHYSICAL_BASE + 0x100).contains(&phys) {
                self.submit_direct_fifo(&value.to_be_bytes());
                return 0;
            }
            self.write_mmio16(phys, value, now);
            return 0;
        }
        if let Some(efb) = Self::efb_addr(addr) {
            let cur = self.gx.read_efb32(efb & !3);
            let next = if (efb & 2) == 0 {
                (cur & 0x0000_FFFF) | (u32::from(value) << 16)
            } else {
                (cur & 0xFFFF_0000) | u32::from(value)
            };
            self.gx.write_efb32(efb & !3, next);
        }
        0
    }

    #[inline]
    fn write32(&mut self, addr: u32, value: u32, now: Cycle) -> Cost {
        if let Some(off) = Self::mem1_offset(addr, 4) {
            self.bus.mem.write_mem1_u32(off, value);
            return 0;
        }
        if let Some(phys) = Self::mmio_addr(addr) {
            self.write_mmio32(phys, value, now);
            return 0;
        }
        if let Some(efb) = Self::efb_addr(addr) {
            self.gx.write_efb32(efb, value);
        }
        0
    }

    #[inline]
    fn write64(&mut self, addr: u32, value: u64, now: Cycle) -> Cost {
        if let Some(off) = Self::mem1_offset(addr, 8) {
            self.bus.mem.write_mem1_u64(off, value);
            return 0;
        }
        let c1 = self.write32(addr, (value >> 32) as u32, now);
        let c2 = self.write32(addr.wrapping_add(4), value as u32, now);
        c1 + c2
    }

    #[inline]
    fn write_gather_pipe(&mut self, burst: &[u8; 32], _now: Cycle) {
        if self.bus.pi.fifo_base == 0 && self.bus.pi.fifo_end == 0 {
            self.submit_direct_fifo(burst);
            return;
        }
        let wptr = self.bus.pi.advance_fifo_wptr();
        self.bus.mem.write_mem1(wptr, burst);
        self.gx.gx_state_mut().cp.notify_wgp_burst();
        self.drain_gp_fifo();
    }

    #[inline]
    fn external_irq_pending(&self) -> bool {
        self.bus.pi.irq_pending()
    }

    #[inline]
    fn mem1(&self) -> &[u8] {
        &self.bus.mem.mem1
    }

    #[inline]
    fn mem1_mut(&mut self) -> &mut [u8] {
        &mut self.bus.mem.mem1
    }
}
