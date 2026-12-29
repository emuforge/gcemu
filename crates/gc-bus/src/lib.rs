//! Nintendo GameCube unified single-clock bus, memory map, and Flipper
//! peripherals (`PI`, `MI`, `VI`, `SI`, `EXI`, `AI`, 4-port GameCube
//! controllers, and 16 MiB Slot A/B Memory Cards).
//!
//! `gc-bus` depends only on `gc-types` and `forge-state` so it builds and tests
//! cleanly in isolation from subordinate hardware crates (`gc-dvd`, `gc-dsp`,
//! `gc-gx`, `gc-ipl`), which plug in via [`DspInterface`], [`GxBackend`],
//! [`DiMmio`], [`GxMmio`], and [`ExiDevice`].
#![forbid(unsafe_code)]

pub mod ai;
pub mod exi;
pub mod memcard;
pub mod mi;
pub mod pi;
pub mod scheduler;
pub mod si;
pub mod vi;

use std::fmt;
use std::ops::{Deref, DerefMut};

use forge_jit_memory::{AliasProt, ArenaAlias, FastmemArena, FastmemControl, FastmemRegion};
use forge_state::{StateIo, Stateful};
use gc_types::map::{
    AI_BASE, ARAM_SIZE, CP_BASE, DI_BASE, DSP_BASE, EXI_BASE, GX_FIFO_PHYSICAL_BASE,
    LOCKED_L1_BASE, LOCKED_L1_SIZE, MEM1_CACHED_BASE, MEM1_SIZE, MEM1_UNCACHED_BASE, MI_BASE,
    MMIO_UNCACHED_BASE, PE_BASE, PI_BASE, SI_BASE, VI_BASE,
};
use gc_types::{
    Bus, Cost, Cycle, Deadline, DeinterlaceMode, DmaMemory, DspInterface, GxBackend, IrqLine,
    NEVER, PadInput, PiIrq, PowerOn, RumbleCommand, Timed, VideoStandard,
};

pub use ai::AudioInterface;
pub use exi::{ExiChannel, ExiDevice, ExpansionInterface};
pub use memcard::{MEMCARD_16MB_EXI_ID, MEMCARD_BLOCK_SIZE, MemoryCard, format_16mb_image};
pub use mi::MemoryInterface;
pub use pi::{FLIPPER_REV_C, PiAction, ProcessorInterface, RETAIL_CONSOLE_TYPE};
pub use scheduler::{EventKind, EventScheduler};
pub use si::{ControllerOrigin, GcControllerChannel, SI_GC_CONTROLLER_ID, SerialInterface};
pub use vi::{
    ViStepEvents, VideoInterface, convert_yuv422_plane_to_rgba, convert_yuv422_row_to_rgba,
    yuyv_pair_to_rgba,
};

/// External DVD Drive Interface (`DI`, `0x0C00_6000`) MMIO hook wired by `gc-core`.
pub trait DiMmio: Send {
    /// Reads a 32-bit DI register at byte offset `offset` from `0x0C00_6000`.
    fn read_mmio32(&mut self, offset: u32, now: Cycle) -> u32;

    /// Writes a 32-bit DI register at byte offset `offset` from `0x0C00_6000`.
    fn write_mmio32(&mut self, offset: u32, value: u32, now: Cycle, dma: &mut dyn DmaMemory);

    /// Advances DI lazily up to Gekko cycle `to`.
    fn catch_up(&mut self, to: Cycle, dma: &mut dyn DmaMemory);

    /// Earliest Gekko cycle at which DI needs service (`NEVER` when idle).
    fn next_event(&self) -> Cycle;

    /// Returns true if DI is currently asserting `PiIrq::DI`.
    fn irq_pending(&self) -> bool;

    /// Resets the DVD drive interface (triggered by `PI_RESET_CODE` bit 2 = 0).
    fn reset_drive(&mut self);
}

/// External Command Processor (`CP`, `0x0C00_0000`) and Pixel Engine (`PE`,
/// `0x0C00_1000`) MMIO hook wired by `gc-core`.
pub trait GxMmio: Send {
    /// Reads a 16-bit CP register at byte offset `offset` from `0x0C00_0000`.
    fn read_cp16(&mut self, offset: u16, now: Cycle) -> u16;

    /// Writes a 16-bit CP register at byte offset `offset` from `0x0C00_0000`.
    fn write_cp16(&mut self, offset: u16, value: u16, now: Cycle);

    /// Reads a 16-bit PE register at byte offset `offset` from `0x0C00_1000`.
    fn read_pe16(&mut self, offset: u16, now: Cycle) -> u16;

    /// Writes a 16-bit PE register at byte offset `offset` from `0x0C00_1000`.
    fn write_pe16(&mut self, offset: u16, value: u16, now: Cycle);

    /// Resets the CP FIFO state (triggered by `PI_FIFO_RESET` bit 0).
    fn reset_fifo(&mut self) {}

    /// Returns true if CP is asserting `PiIrq::CP`.
    fn cp_irq_pending(&self) -> bool {
        false
    }

    /// Returns true if PE is asserting `PiIrq::PE_TOKEN`.
    fn pe_token_irq_pending(&self) -> bool {
        false
    }

    /// Returns true if PE is asserting `PiIrq::PE_FINISH`.
    fn pe_finish_irq_pending(&self) -> bool {
        false
    }
}

/// Backing storage for 24 MiB MEM1: starts as a plain heap `Vec<u8>` and
/// promotes seamlessly into a canonical RW [`FastmemRegion`] inside a 4 GiB
/// hardware fastmem arena when the Gekko JIT requests hardware fastmem.
pub enum BusMem {
    /// Standard heap byte buffer.
    Heap(Vec<u8>),
    /// Canonical read/write view of a hardware fastmem backing region.
    Arena(FastmemRegion),
}

impl Default for BusMem {
    #[inline]
    fn default() -> Self {
        Self::Heap(Vec::new())
    }
}

impl BusMem {
    /// Returns the underlying byte slice.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        match self {
            Self::Heap(v) => v.as_slice(),
            Self::Arena(r) => r,
        }
    }

    /// Returns the underlying mutable byte slice.
    #[inline]
    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        match self {
            Self::Heap(v) => v.as_mut_slice(),
            Self::Arena(r) => r,
        }
    }

    /// Ensures the buffer has length `len` (no-op when already backed by a
    /// matching [`FastmemRegion`], preserving the active arena).
    pub fn resize(&mut self, len: usize, value: u8) {
        match self {
            Self::Heap(v) => v.resize(len, value),
            Self::Arena(r) => {
                if r.len() != len {
                    let mut v = r.to_vec();
                    v.resize(len, value);
                    *self = Self::Heap(v);
                }
            }
        }
    }
}

impl Deref for BusMem {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl DerefMut for BusMem {
    #[inline]
    fn deref_mut(&mut self) -> &mut [u8] {
        self.as_mut_slice()
    }
}

impl AsRef<[u8]> for BusMem {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl AsMut<[u8]> for BusMem {
    #[inline]
    fn as_mut(&mut self) -> &mut [u8] {
        self.as_mut_slice()
    }
}

impl Clone for BusMem {
    fn clone(&self) -> Self {
        Self::Heap(self.as_slice().to_vec())
    }
}

impl fmt::Debug for BusMem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BusMem").field("len", &self.len()).finish()
    }
}

impl PartialEq for BusMem {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl Eq for BusMem {}

/// Pre-allocated 24 MiB MEM1 and 16 MiB ARAM backing store implementing
/// [`DmaMemory`] independently from peripheral registers so DMA borrows cleanly
/// without `unsafe`.
pub struct MemoryBacking {
    /// 24 MiB 1T-SRAM main memory (`MEM1`).
    pub mem1: BusMem,
    /// 16 MiB Auxiliary RAM (`ARAM`).
    pub aram: Vec<u8>,
    /// Canonical RW view of the 16 KiB Locked L1 Data Cache inside the active fastmem arena.
    locked_l1: Option<FastmemRegion>,
    /// Shared control handle for the active 4 GiB hardware fastmem arena (non-serialized).
    fastmem: Option<FastmemControl>,
}

impl Clone for MemoryBacking {
    fn clone(&self) -> Self {
        Self { mem1: self.mem1.clone(), aram: self.aram.clone(), locked_l1: None, fastmem: None }
    }
}

impl fmt::Debug for MemoryBacking {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MemoryBacking")
            .field("mem1_len", &self.mem1.len())
            .field("aram_len", &self.aram.len())
            .field("fastmem_active", &self.fastmem.is_some())
            .finish()
    }
}

impl Default for MemoryBacking {
    fn default() -> Self {
        Self::new()
    }
}

impl MemoryBacking {
    /// Allocates zeroed 24 MiB MEM1 and 16 MiB ARAM buffers once at power-on.
    #[must_use]
    pub fn new() -> Self {
        Self {
            mem1: BusMem::Heap(vec![0; MEM1_SIZE]),
            aram: vec![0; ARAM_SIZE],
            locked_l1: None,
            fastmem: None,
        }
    }

    /// Promotes 24 MiB `mem1` into a 4 GiB hardware fastmem arena aliasing
    /// MEM1 at physical `0x0000_0000`, cached `0x8000_0000`, and uncached
    /// `0xC000_0000`, plus the 16 KiB Locked L1 Data Cache at `0xE000_0000`
    /// (initially `AliasProt::None` until `HID2.LCE == 1` and DBAT-mapped).
    /// Returns the arena base pointer (or `None` on unsupported hosts).
    pub fn ensure_fastmem(&mut self) -> Option<*mut u8> {
        if let Some(ctrl) = &self.fastmem {
            return Some(ctrl.arena_base());
        }
        if self.mem1.len() != MEM1_SIZE {
            return None;
        }
        let aliases = [
            ArenaAlias { guest_offset: 0x0000_0000, region_index: 0 },
            ArenaAlias { guest_offset: MEM1_CACHED_BASE, region_index: 0 },
            ArenaAlias { guest_offset: MEM1_UNCACHED_BASE, region_index: 0 },
            ArenaAlias { guest_offset: LOCKED_L1_BASE, region_index: 1 },
        ];
        let arena = FastmemArena::new(&[MEM1_SIZE, LOCKED_L1_SIZE], &aliases).ok()?;
        let (ctrl, mut regions) = arena.into_parts();
        let locked_l1_reg = regions.pop()?;
        let mut mem1_reg = regions.pop()?;
        mem1_reg.copy_from_slice(self.mem1.as_slice());
        // Keep Locked L1 faulted until the JIT confirms `HID2.LCE == 1` and a matching DBAT.
        let _ = ctrl.protect_region_aliases(1, 0, LOCKED_L1_SIZE, AliasProt::None);
        let base = ctrl.arena_base();
        self.mem1 = BusMem::Arena(mem1_reg);
        self.locked_l1 = Some(locked_l1_reg);
        self.fastmem = Some(ctrl);
        Some(base)
    }

    /// Canonical read-only view of the fastmem-backed Locked L1 Data Cache, if active.
    #[inline]
    #[must_use]
    pub fn fastmem_locked_l1(&self) -> Option<&[u8]> {
        self.locked_l1.as_deref()
    }

    /// Canonical mutable view of the fastmem-backed Locked L1 Data Cache, if active.
    #[inline]
    pub fn fastmem_locked_l1_mut(&mut self) -> Option<&mut [u8]> {
        self.locked_l1.as_deref_mut()
    }

    /// Sets access protection on the `0xE000_0000..=0xE000_3FFF` arena alias
    /// for the 16 KiB Locked L1 Data Cache.
    #[inline]
    pub fn fastmem_protect_locked_l1(&self, read_write: bool) {
        if let Some(ctrl) = &self.fastmem {
            let prot = if read_write { AliasProt::ReadWrite } else { AliasProt::None };
            let _ = ctrl.protect_region_aliases(1, 0, LOCKED_L1_SIZE, prot);
        }
    }

    /// Host virtual memory page size of the active fastmem arena (`4096` if inactive).
    #[inline]
    #[must_use]
    pub fn fastmem_page_size(&self) -> usize {
        self.fastmem.as_ref().map_or(4096, FastmemControl::page_size)
    }

    /// Sets write protection on every arena alias overlapping the 4 KiB
    /// physical MEM1 page `phys_page_4k`.
    #[inline]
    pub fn fastmem_protect_mem1_page(&self, phys_page_4k: usize, read_only: bool) {
        if let Some(ctrl) = &self.fastmem {
            let prot = if read_only { AliasProt::ReadOnly } else { AliasProt::ReadWrite };
            let _ = ctrl.protect_region_aliases(0, phys_page_4k.saturating_mul(4096), 4096, prot);
        }
    }

    /// Zeroes MEM1, ARAM, and any active fastmem-backed Locked L1 buffer in place.
    pub fn clear(&mut self) {
        self.mem1.fill(0);
        self.aram.fill(0);
        if let Some(l1) = &mut self.locked_l1 {
            l1.fill(0);
        }
    }

    /// Fast big-endian 8-bit MEM1 read.
    #[inline(always)]
    #[must_use]
    pub fn read_mem1_u8(&self, offset: usize) -> u8 {
        self.mem1[offset]
    }

    /// Fast big-endian 16-bit MEM1 read.
    #[inline(always)]
    #[must_use]
    pub fn read_mem1_u16(&self, offset: usize) -> u16 {
        u16::from_be_bytes([self.mem1[offset], self.mem1[offset + 1]])
    }

    /// Fast big-endian 32-bit MEM1 read.
    #[inline(always)]
    #[must_use]
    pub fn read_mem1_u32(&self, offset: usize) -> u32 {
        u32::from_be_bytes([
            self.mem1[offset],
            self.mem1[offset + 1],
            self.mem1[offset + 2],
            self.mem1[offset + 3],
        ])
    }

    /// Fast big-endian 64-bit MEM1 read.
    #[inline(always)]
    #[must_use]
    pub fn read_mem1_u64(&self, offset: usize) -> u64 {
        u64::from_be_bytes([
            self.mem1[offset],
            self.mem1[offset + 1],
            self.mem1[offset + 2],
            self.mem1[offset + 3],
            self.mem1[offset + 4],
            self.mem1[offset + 5],
            self.mem1[offset + 6],
            self.mem1[offset + 7],
        ])
    }

    /// Fast big-endian 8-bit MEM1 write.
    #[inline(always)]
    pub fn write_mem1_u8(&mut self, offset: usize, value: u8) {
        self.mem1[offset] = value;
    }

    /// Fast big-endian 16-bit MEM1 write.
    #[inline(always)]
    pub fn write_mem1_u16(&mut self, offset: usize, value: u16) {
        self.mem1[offset..offset + 2].copy_from_slice(&value.to_be_bytes());
    }

    /// Fast big-endian 32-bit MEM1 write.
    #[inline(always)]
    pub fn write_mem1_u32(&mut self, offset: usize, value: u32) {
        self.mem1[offset..offset + 4].copy_from_slice(&value.to_be_bytes());
    }

    /// Fast big-endian 64-bit MEM1 write.
    #[inline(always)]
    pub fn write_mem1_u64(&mut self, offset: usize, value: u64) {
        self.mem1[offset..offset + 8].copy_from_slice(&value.to_be_bytes());
    }
}

impl DmaMemory for MemoryBacking {
    fn read_mem1(&self, addr: u32, dst: &mut [u8]) {
        // Flipper physical RAM address mask is 25 bits (NextPowerOf2(24 MiB) - 1 = 0x01FF_FFFF),
        // matching Dolphin `Memmap.cpp`. Using modulo 24 MiB would misalign virtual `0x8000_0000`
        // DMA addresses by 8 MiB (`0x8000_0000 % 0x0180_0000 == 0x0080_0000`).
        let start = (addr & 0x01FF_FFFF) as usize;
        if start >= MEM1_SIZE {
            dst.fill(0);
            return;
        }
        let first = dst.len().min(MEM1_SIZE - start);
        dst[..first].copy_from_slice(&self.mem1[start..start + first]);
        if first < dst.len() {
            dst[first..].fill(0);
        }
    }

    fn write_mem1(&mut self, addr: u32, src: &[u8]) {
        let start = (addr & 0x01FF_FFFF) as usize;
        if start >= MEM1_SIZE {
            return;
        }
        let first = src.len().min(MEM1_SIZE - start);
        self.mem1[start..start + first].copy_from_slice(&src[..first]);
    }

    fn read_aram(&self, addr: u32, dst: &mut [u8]) {
        let start = (addr as usize) % ARAM_SIZE;
        let first = dst.len().min(ARAM_SIZE - start);
        dst[..first].copy_from_slice(&self.aram[start..start + first]);
        if first < dst.len() {
            let rem = (dst.len() - first).min(ARAM_SIZE);
            dst[first..first + rem].copy_from_slice(&self.aram[..rem]);
        }
    }

    fn write_aram(&mut self, addr: u32, src: &[u8]) {
        let start = (addr as usize) % ARAM_SIZE;
        let first = src.len().min(ARAM_SIZE - start);
        self.aram[start..start + first].copy_from_slice(&src[..first]);
        if first < src.len() {
            let rem = (src.len() - first).min(ARAM_SIZE);
            self.aram[..rem].copy_from_slice(&src[first..first + rem]);
        }
    }

    #[inline]
    fn aram_slice(&self) -> Option<&[u8]> {
        Some(self.aram.as_slice())
    }
}

/// Unified Nintendo GameCube system bus owning MEM1, ARAM, the 486 MHz event
/// scheduler, PI, MI, VI, SI (4-port GC controllers), EXI (Slot A/B 16 MiB
/// Memory Cards), and AI, plus clean plug-in hooks for DI, DSP, GX, and IPL.
pub struct SystemBus {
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
    /// Audio Interface (`0x0C00_6C00`).
    pub ai: AudioInterface,
    /// Active controller input state for ports 0..3.
    pub pads: [PadInput; 4],
    /// Active video standard (`Ntsc`, `Pal`, or `Pal60`).
    pub video_standard: VideoStandard,
    /// Last cycle timestamp reached by `SystemBus::catch_up`.
    pub cycle: Cycle,
    /// True once a video field finished since the last call to `take_field_ready`.
    field_ready: bool,
    /// Whether the most recently completed field was even (bottom).
    last_field_even: bool,

    /// Optional attached DVD Drive Interface (`0x0C00_6000`).
    pub di: Option<Box<dyn DiMmio>>,
    /// Optional attached Macronix DSP (`0x0C00_5000`).
    pub dsp: Option<Box<dyn DspInterface>>,
    /// Optional attached Flipper GX CP/PE MMIO (`0x0C00_0000` / `0x0C00_1000`).
    pub gx_mmio: Option<Box<dyn GxMmio>>,
    /// Optional attached Flipper GX rendering backend (1x software or Vulkan).
    pub gx: Option<Box<dyn GxBackend>>,
    /// Optional attached EXI Ch0 Dev1 device (`gc-ipl` MaskROM/SRAM/RTC).
    pub ipl_exi: Option<Box<dyn ExiDevice>>,
}

impl SystemBus {
    /// Allocates and initializes a retail GameCube system bus with 24 MiB MEM1,
    /// 16 MiB ARAM, and powered-on Flipper peripherals.
    #[must_use]
    pub fn new(power_on: PowerOn, video_standard: VideoStandard) -> Self {
        let mut bus = Self {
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
            di: None,
            dsp: None,
            gx_mmio: None,
            gx: None,
            ipl_exi: None,
        };
        bus.vi.si_poll_x_lines = bus.si.poll_x_lines();
        bus.refresh_deadline();
        bus
    }

    /// Resets RAM, scheduler, and Flipper peripherals cleanly while preserving
    /// attached Memory Card flash images and external device attachments.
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
        if let Some(di) = &mut self.di {
            di.reset_drive();
        }
        if let Some(gx) = &mut self.gx {
            gx.reset();
        }
        self.sync_irqs();
        self.refresh_deadline();
    }

    /// Attaches a Flipper GX rendering backend (`gc-gx` or `gc-gx-vk`).
    pub fn set_gx_backend(&mut self, backend: Box<dyn GxBackend>) {
        self.gx = Some(backend);
    }

    /// Attaches a CP/PE MMIO handler (`gc-gx`).
    pub fn set_gx_mmio(&mut self, mmio: Box<dyn GxMmio>) {
        self.gx_mmio = Some(mmio);
    }

    /// Attaches a Macronix DSP implementation (`gc-dsp`).
    pub fn set_dsp(&mut self, dsp: Box<dyn DspInterface>) {
        self.dsp = Some(dsp);
        self.refresh_deadline();
    }

    /// Attaches a DVD Drive Interface (`gc-dvd`).
    pub fn set_di(&mut self, di: Box<dyn DiMmio>) {
        self.di = Some(di);
        self.refresh_deadline();
    }

    /// Attaches an EXI Channel 0 Device 1 handler (`gc-ipl` MaskROM/SRAM/RTC).
    pub fn set_ipl_exi(&mut self, ipl: Box<dyn ExiDevice>) {
        self.ipl_exi = Some(ipl);
    }

    /// Returns the cached earliest upcoming [`Deadline`] across all timed peripherals.
    #[inline]
    #[must_use]
    pub const fn deadline(&self) -> Deadline {
        self.scheduler.deadline()
    }

    /// Recomputes scheduler slots and cached [`Deadline`] across VI, EXI, AI, DI, and DSP.
    pub fn refresh_deadline(&mut self) {
        self.scheduler.schedule_at(EventKind::ViHalfLine, self.vi.next_event());
        self.scheduler.schedule_at(EventKind::AiStream, self.ai.next_event());

        self.scheduler.schedule_at(EventKind::ExiMemcardACmd, self.exi.memcards[0].cmd_done_at);
        self.scheduler.schedule_at(EventKind::ExiMemcardADma, self.exi.memcards[0].dma_done_at);
        self.scheduler.schedule_at(EventKind::ExiMemcardBCmd, self.exi.memcards[1].cmd_done_at);
        self.scheduler.schedule_at(EventKind::ExiMemcardBDma, self.exi.memcards[1].dma_done_at);

        let mut ext = NEVER;
        if let Some(di) = &self.di {
            ext = ext.min(di.next_event());
        }
        if let Some(dsp) = &self.dsp {
            ext = ext.min(dsp.next_event());
        }
        self.scheduler.schedule_at(EventKind::External, ext);
    }

    /// Synchronizes all subordinate peripheral interrupt outputs into `PI_INTERRUPT_CAUSE`.
    pub fn sync_irqs(&mut self) {
        self.pi.set_irq(PiIrq::VI, self.vi.irq_pending());
        self.pi.set_irq(PiIrq::SI, self.si.irq_pending());
        self.pi.set_irq(PiIrq::EXI, self.exi.irq_pending(self.ipl_exi.as_deref()));
        self.pi.set_irq(PiIrq::AI, self.ai.irq_pending());
        self.pi.set_irq(PiIrq::MI, self.mi.irq_pending());

        if let Some(di) = &self.di {
            self.pi.set_irq(PiIrq::DI, di.irq_pending());
        }
        if let Some(dsp) = &self.dsp {
            self.pi.set_irq(PiIrq::DSP, dsp.irq_pending());
        }
        if let Some(gx_mmio) = &self.gx_mmio {
            self.pi.set_irq(PiIrq::CP, gx_mmio.cp_irq_pending());
            self.pi.set_irq(PiIrq::PE_TOKEN, gx_mmio.pe_token_irq_pending());
            self.pi.set_irq(PiIrq::PE_FINISH, gx_mmio.pe_finish_irq_pending());
        }
    }

    /// Returns `Some(even_field)` once if a video field finished scanning out
    /// since the last check, clearing the flag.
    pub fn take_field_ready(&mut self) -> Option<bool> {
        if self.field_ready {
            self.field_ready = false;
            Some(self.last_field_even)
        } else {
            None
        }
    }

    /// Scans out the current VI XFB from MEM1 into `out_rgba` using BT.601
    /// YUV422->RGBA8 conversion.
    pub fn scanout_xfb_rgba(
        &mut self,
        deinterlace: DeinterlaceMode,
        out_rgba: &mut Vec<u8>,
    ) -> (u32, u32) {
        self.vi.scanout_xfb_rgba(&self.mem.mem1, self.last_field_even, deinterlace, out_rgba)
    }

    /// Returns the active Joybus rumble motor command for controller port `port` (`0..4`).
    #[inline]
    #[must_use]
    pub const fn rumble(&self, port: usize) -> RumbleCommand {
        self.si.rumble(port)
    }

    /// Immutable view of 16 MiB ARAM.
    #[must_use]
    pub fn aram(&self) -> &[u8] {
        &self.mem.aram
    }

    /// Mutable view of 16 MiB ARAM.
    pub fn aram_mut(&mut self) -> &mut [u8] {
        &mut self.mem.aram
    }

    /// Resolves a physical (or standard BAT-aliased) MEM1 address to an offset
    /// in `0..MEM1_SIZE`, returning `None` if not inside MEM1.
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

    /// Normalizes a Flipper MMIO physical or uncached virtual address into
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

    #[cold]
    fn read_mmio8(&mut self, phys: u32, now: Cycle) -> u8 {
        if (VI_BASE..VI_BASE + 0x1000).contains(&phys) {
            return self.vi.read8(phys - VI_BASE, now);
        }
        let word = self.read_mmio32(phys & !3, now);
        let shift = (3 - (phys & 3)) * 8;
        (word >> shift) as u8
    }

    #[cold]
    fn read_mmio16(&mut self, phys: u32, now: Cycle) -> u16 {
        match phys & 0xFFFF_FC00 {
            CP_BASE => self
                .gx_mmio
                .as_deref_mut()
                .map_or(0, |gx| gx.read_cp16((phys - CP_BASE) as u16, now)),
            PE_BASE => self
                .gx_mmio
                .as_deref_mut()
                .map_or(0, |gx| gx.read_pe16((phys - PE_BASE) as u16, now)),
            VI_BASE => self.vi.read16(phys - VI_BASE, now),
            PI_BASE => self.pi.read16(phys - PI_BASE),
            MI_BASE => self.mi.read16(phys - MI_BASE),
            DSP_BASE => self
                .dsp
                .as_deref_mut()
                .map_or(0, |dsp| dsp.read_mmio16((phys - DSP_BASE) as u16, now)),
            SI_BASE => {
                let v = self.si.read16(phys - SI_BASE);
                self.pi.set_irq(PiIrq::SI, self.si.irq_pending());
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
            CP_BASE => {
                let hi = u32::from(self.read_mmio16(phys, now));
                let lo = u32::from(self.read_mmio16(phys + 2, now));
                (hi << 16) | lo
            }
            PE_BASE => {
                let hi = u32::from(self.read_mmio16(phys, now));
                let lo = u32::from(self.read_mmio16(phys + 2, now));
                (hi << 16) | lo
            }
            VI_BASE => self.vi.read32(phys - VI_BASE, now),
            PI_BASE => self.pi.read32(phys - PI_BASE),
            MI_BASE => self.mi.read32(phys - MI_BASE),
            DSP_BASE => {
                let hi = u32::from(self.read_mmio16(phys, now));
                let lo = u32::from(self.read_mmio16(phys + 2, now));
                (hi << 16) | lo
            }
            DI_BASE => {
                let v = self.di.as_deref_mut().map_or(0, |di| di.read_mmio32(phys - DI_BASE, now));
                if let Some(di) = &self.di {
                    self.pi.set_irq(PiIrq::DI, di.irq_pending());
                }
                v
            }
            SI_BASE => {
                let v = self.si.read32(phys - SI_BASE);
                self.pi.set_irq(PiIrq::SI, self.si.irq_pending());
                v
            }
            EXI_BASE => {
                self.exi.catch_up(now);
                self.exi.read32(phys - EXI_BASE)
            }
            AI_BASE => {
                let v = self.ai.read32(phys - AI_BASE, now);
                self.pi.set_irq(PiIrq::AI, self.ai.irq_pending());
                v
            }
            _ => 0,
        }
    }

    #[cold]
    fn write_mmio16(&mut self, phys: u32, value: u16, now: Cycle) {
        match phys & 0xFFFF_FC00 {
            CP_BASE => {
                if let Some(gx) = &mut self.gx_mmio {
                    gx.write_cp16((phys - CP_BASE) as u16, value, now);
                    self.pi.set_irq(PiIrq::CP, gx.cp_irq_pending());
                }
            }
            PE_BASE => {
                if let Some(gx) = &mut self.gx_mmio {
                    gx.write_pe16((phys - PE_BASE) as u16, value, now);
                    self.pi.set_irq(PiIrq::PE_TOKEN, gx.pe_token_irq_pending());
                    self.pi.set_irq(PiIrq::PE_FINISH, gx.pe_finish_irq_pending());
                }
            }
            VI_BASE => {
                self.vi.write16(phys - VI_BASE, value, now);
                self.pi.set_irq(PiIrq::VI, self.vi.irq_pending());
                self.scheduler.schedule_at(EventKind::ViHalfLine, self.vi.next_event());
            }
            MI_BASE => {
                self.mi.write16(phys - MI_BASE, value);
                self.pi.set_irq(PiIrq::MI, self.mi.irq_pending());
            }
            DSP_BASE => {
                if let Some(dsp) = &mut self.dsp {
                    dsp.write_mmio16((phys - DSP_BASE) as u16, value, now, &mut self.mem);
                    self.pi.set_irq(PiIrq::DSP, dsp.irq_pending());
                    self.refresh_deadline();
                }
            }
            SI_BASE => {
                self.si.write16_with_pads(phys - SI_BASE, value, &self.pads);
                self.vi.si_poll_x_lines = self.si.poll_x_lines();
                self.pi.set_irq(PiIrq::SI, self.si.irq_pending());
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
                self.vi.write32(phys - VI_BASE, value, now);
                self.pi.set_irq(PiIrq::VI, self.vi.irq_pending());
                self.scheduler.schedule_at(EventKind::ViHalfLine, self.vi.next_event());
            }
            PI_BASE => match self.pi.write32(phys - PI_BASE, value) {
                PiAction::None => {}
                PiAction::ResetFifo => {
                    if let Some(gx) = &mut self.gx_mmio {
                        gx.reset_fifo();
                    }
                }
                PiAction::ResetDvdDrive => {
                    if let Some(di) = &mut self.di {
                        di.reset_drive();
                    }
                }
            },
            MI_BASE => {
                self.mi.write32(phys - MI_BASE, value);
                self.pi.set_irq(PiIrq::MI, self.mi.irq_pending());
            }
            DI_BASE => {
                if let Some(di) = &mut self.di {
                    di.write_mmio32(phys - DI_BASE, value, now, &mut self.mem);
                    self.pi.set_irq(PiIrq::DI, di.irq_pending());
                    self.refresh_deadline();
                }
            }
            SI_BASE => {
                self.si.write32(phys - SI_BASE, value, &self.pads);
                self.vi.si_poll_x_lines = self.si.poll_x_lines();
                self.pi.set_irq(PiIrq::SI, self.si.irq_pending());
            }
            EXI_BASE => {
                self.exi.catch_up(now);
                let ipl = self.ipl_exi.as_mut().map(|b| &mut **b as &mut dyn ExiDevice);
                self.exi.write32(phys - EXI_BASE, value, now, &mut self.mem, ipl);
                let exi_irq =
                    self.exi.irq_pending(self.ipl_exi.as_ref().map(|b| &**b as &dyn ExiDevice));
                self.pi.set_irq(PiIrq::EXI, exi_irq);
                self.scheduler
                    .schedule_at(EventKind::ExiMemcardACmd, self.exi.memcards[0].cmd_done_at);
                self.scheduler
                    .schedule_at(EventKind::ExiMemcardADma, self.exi.memcards[0].dma_done_at);
                self.scheduler
                    .schedule_at(EventKind::ExiMemcardBCmd, self.exi.memcards[1].cmd_done_at);
                self.scheduler
                    .schedule_at(EventKind::ExiMemcardBDma, self.exi.memcards[1].dma_done_at);
            }
            AI_BASE => {
                self.ai.write32(phys - AI_BASE, value, now);
                self.pi.set_irq(PiIrq::AI, self.ai.irq_pending());
                self.scheduler.schedule_at(EventKind::AiStream, self.ai.next_event());
            }
            GX_FIFO_PHYSICAL_BASE => {
                if let Some(gx) = &mut self.gx {
                    gx.submit_fifo(&value.to_be_bytes());
                }
            }
            _ => {}
        }
    }
}

impl Timed for SystemBus {
    #[inline]
    fn next_event(&self) -> Cycle {
        self.scheduler.next_event()
    }

    fn catch_up(&mut self, to: Cycle) {
        if to <= self.cycle {
            return;
        }
        while let Some((kind, at)) = self.scheduler.pop_due(to) {
            match kind {
                EventKind::ViHalfLine => {
                    let ev = self.vi.catch_up_events(at);
                    for _ in 0..ev.si_polls {
                        self.si.poll_devices(&self.pads);
                    }
                    if ev.field_finished {
                        self.field_ready = true;
                        self.last_field_even = ev.finished_even_field;
                    }
                    self.scheduler.schedule_at(EventKind::ViHalfLine, self.vi.next_event());
                }
                EventKind::ExiMemcardACmd
                | EventKind::ExiMemcardADma
                | EventKind::ExiMemcardBCmd
                | EventKind::ExiMemcardBDma => {
                    self.exi.catch_up(at);
                    self.scheduler
                        .schedule_at(EventKind::ExiMemcardACmd, self.exi.memcards[0].cmd_done_at);
                    self.scheduler
                        .schedule_at(EventKind::ExiMemcardADma, self.exi.memcards[0].dma_done_at);
                    self.scheduler
                        .schedule_at(EventKind::ExiMemcardBCmd, self.exi.memcards[1].cmd_done_at);
                    self.scheduler
                        .schedule_at(EventKind::ExiMemcardBDma, self.exi.memcards[1].dma_done_at);
                }
                EventKind::AiStream => {
                    self.ai.catch_up(at);
                    self.scheduler.schedule_at(EventKind::AiStream, self.ai.next_event());
                }
                EventKind::SiTransfer => {}
                EventKind::External => {
                    if let Some(di) = &mut self.di {
                        di.catch_up(at, &mut self.mem);
                    }
                    if let Some(dsp) = &mut self.dsp {
                        dsp.catch_up(at, &mut self.mem);
                    }
                    let mut ext = NEVER;
                    if let Some(di) = &self.di {
                        ext = ext.min(di.next_event());
                    }
                    if let Some(dsp) = &self.dsp {
                        ext = ext.min(dsp.next_event());
                    }
                    self.scheduler.schedule_at(EventKind::External, ext);
                }
            }
            self.sync_irqs();
        }
        self.scheduler.advance_now(to);
        self.cycle = to;
    }
}

impl IrqLine for SystemBus {
    #[inline]
    fn set_irq(&mut self, mask: u32, asserted: bool) {
        self.pi.set_irq(mask, asserted);
    }

    #[inline]
    fn irq_pending(&self) -> bool {
        self.pi.irq_pending()
    }
}

impl DmaMemory for SystemBus {
    #[inline]
    fn read_mem1(&self, addr: u32, dst: &mut [u8]) {
        self.mem.read_mem1(addr, dst);
    }

    #[inline]
    fn write_mem1(&mut self, addr: u32, src: &[u8]) {
        self.mem.write_mem1(addr, src);
    }

    #[inline]
    fn read_aram(&self, addr: u32, dst: &mut [u8]) {
        self.mem.read_aram(addr, dst);
    }

    #[inline]
    fn write_aram(&mut self, addr: u32, src: &[u8]) {
        self.mem.write_aram(addr, src);
    }

    #[inline]
    fn aram_slice(&self) -> Option<&[u8]> {
        self.mem.aram_slice()
    }
}

impl Bus for SystemBus {
    #[inline]
    fn read8(&mut self, addr: u32, now: Cycle) -> (u8, Cost) {
        if let Some(off) = Self::mem1_offset(addr, 1) {
            return (self.mem.read_mem1_u8(off), 0);
        }
        if let Some(phys) = Self::mmio_addr(addr) {
            return (self.read_mmio8(phys, now), 0);
        }
        (0, 0)
    }

    #[inline]
    fn read16(&mut self, addr: u32, now: Cycle) -> (u16, Cost) {
        if let Some(off) = Self::mem1_offset(addr, 2) {
            return (self.mem.read_mem1_u16(off), 0);
        }
        if let Some(phys) = Self::mmio_addr(addr) {
            return (self.read_mmio16(phys, now), 0);
        }
        (0, 0)
    }

    #[inline]
    fn read32(&mut self, addr: u32, now: Cycle) -> (u32, Cost) {
        if let Some(off) = Self::mem1_offset(addr, 4) {
            return (self.mem.read_mem1_u32(off), 0);
        }
        if let Some(phys) = Self::mmio_addr(addr) {
            return (self.read_mmio32(phys, now), 0);
        }
        (0, 0)
    }

    #[inline]
    fn read64(&mut self, addr: u32, now: Cycle) -> (u64, Cost) {
        if let Some(off) = Self::mem1_offset(addr, 8) {
            return (self.mem.read_mem1_u64(off), 0);
        }
        let (hi, c1) = self.read32(addr, now);
        let (lo, c2) = self.read32(addr.wrapping_add(4), now);
        ((u64::from(hi) << 32) | u64::from(lo), c1 + c2)
    }

    #[inline]
    fn write8(&mut self, addr: u32, value: u8, now: Cycle) -> Cost {
        if let Some(off) = Self::mem1_offset(addr, 1) {
            self.mem.write_mem1_u8(off, value);
            return 0;
        }
        if let Some(phys) = Self::mmio_addr(addr)
            && (GX_FIFO_PHYSICAL_BASE..GX_FIFO_PHYSICAL_BASE + 0x100).contains(&phys)
        {
            if let Some(gx) = &mut self.gx {
                gx.submit_fifo(&[value]);
            }
            return 0;
        }
        let _ = now;
        0
    }

    #[inline]
    fn write16(&mut self, addr: u32, value: u16, now: Cycle) -> Cost {
        if let Some(off) = Self::mem1_offset(addr, 2) {
            self.mem.write_mem1_u16(off, value);
            return 0;
        }
        if let Some(phys) = Self::mmio_addr(addr) {
            if (GX_FIFO_PHYSICAL_BASE..GX_FIFO_PHYSICAL_BASE + 0x100).contains(&phys) {
                if let Some(gx) = &mut self.gx {
                    gx.submit_fifo(&value.to_be_bytes());
                }
                return 0;
            }
            self.write_mmio16(phys, value, now);
        }
        0
    }

    #[inline]
    fn write32(&mut self, addr: u32, value: u32, now: Cycle) -> Cost {
        if let Some(off) = Self::mem1_offset(addr, 4) {
            self.mem.write_mem1_u32(off, value);
            return 0;
        }
        if let Some(phys) = Self::mmio_addr(addr) {
            self.write_mmio32(phys, value, now);
        }
        0
    }

    #[inline]
    fn write64(&mut self, addr: u32, value: u64, now: Cycle) -> Cost {
        if let Some(off) = Self::mem1_offset(addr, 8) {
            self.mem.write_mem1_u64(off, value);
            return 0;
        }
        let c1 = self.write32(addr, (value >> 32) as u32, now);
        let c2 = self.write32(addr.wrapping_add(4), value as u32, now);
        c1 + c2
    }

    fn write_gather_pipe(&mut self, burst: &[u8; 32], _now: Cycle) {
        let addr = self.pi.advance_fifo_wptr();
        if (addr as usize) + 32 <= MEM1_SIZE {
            self.mem.write_mem1(addr, burst);
        }
        if let Some(gx) = &mut self.gx {
            gx.submit_fifo(burst);
        }
    }

    #[inline]
    fn mem1(&self) -> &[u8] {
        &self.mem.mem1
    }

    #[inline]
    fn mem1_mut(&mut self) -> &mut [u8] {
        &mut self.mem.mem1
    }

    #[inline]
    fn external_irq_pending(&self) -> bool {
        self.pi.irq_pending()
    }

    #[inline]
    fn fastmem_arena_base(&mut self) -> Option<*mut u8> {
        self.mem.ensure_fastmem()
    }

    #[inline]
    fn fastmem_page_size(&self) -> usize {
        self.mem.fastmem_page_size()
    }

    #[inline]
    fn fastmem_protect_mem1_page(&self, phys_page_4k: usize, read_only: bool) {
        self.mem.fastmem_protect_mem1_page(phys_page_4k, read_only);
    }

    #[inline]
    fn fastmem_locked_l1(&self) -> Option<&[u8]> {
        self.mem.fastmem_locked_l1()
    }

    #[inline]
    fn fastmem_locked_l1_mut(&mut self) -> Option<&mut [u8]> {
        self.mem.fastmem_locked_l1_mut()
    }

    #[inline]
    fn fastmem_protect_locked_l1(&self, read_write: bool) {
        self.mem.fastmem_protect_locked_l1(read_write);
    }
}

impl Stateful for SystemBus {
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
            if io.loading() {
                self.sync_irqs();
                self.refresh_deadline();
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use gc_types::pad_buttons;

    use super::*;

    /// Pinned savestate layout hash for `BUS0` v1 (excluding 16 MiB Memory Card flash bytes).
    const BUS0_V1_SHAPE_HASH: u64 = 0x3039_B676_164D_1E45;

    #[test]
    fn bus_mem1_aliases_and_pi_vi_si_exi_mmio_routing() {
        let mut bus = SystemBus::new(PowerOn::default(), VideoStandard::Ntsc);

        // MEM1 physical, cached, and uncached aliases share the same 24 MiB RAM.
        bus.write32(0x0000_1000, 0xCAFE_BABE, 0);
        assert_eq!(bus.read32(0x8000_1000, 0).0, 0xCAFE_BABE);
        assert_eq!(bus.read32(0xC000_1000, 0).0, 0xCAFE_BABE);

        // PI Flipper Rev C reads cleanly through both physical and uncached MMIO bases.
        assert_eq!(bus.read32(PI_BASE + pi::reg::FLIPPER_REV, 0).0, FLIPPER_REV_C);
        assert_eq!(bus.read32(0xCC00_3000 + pi::reg::FLIPPER_REV, 0).0, FLIPPER_REV_C);

        // Unmask VI interrupt and clear initial VI cause, then let VI fire DI1 at (1, 1).
        bus.write32(PI_BASE + pi::reg::INTERRUPT_MASK, PiIrq::VI, 0);
        bus.write32(PI_BASE + pi::reg::INTERRUPT_CAUSE, PiIrq::VI, 0);
        assert!(!bus.external_irq_pending());

        // Enable SI polling on port 0 (EN0 = bit 7) and step one full NTSC frame
        // (8,108,100 cycles) -> field ready & DI0/DI1 IRQ.
        bus.write32(SI_BASE + si::reg::POLL, (492 << 16) | (1 << 8) | 0x80, 0);
        bus.pads[0] = PadInput {
            connected: true,
            buttons: pad_buttons::START | pad_buttons::A,
            trigger_l: 80,
            trigger_r: 255,
            ..PadInput::connected()
        };
        let target = VideoStandard::Ntsc.gekko_cycles_per_frame();
        bus.catch_up(target);
        assert!(bus.external_irq_pending());
        assert_eq!(bus.take_field_ready(), Some(false));
        assert!(bus.vi.field_count >= 1);

        // SI polled automatically during VI frame and populated port 0 IN_HI / IN_LO.
        let hi = bus.read32(SI_BASE + si::reg::CH0_IN_HI, target).0;
        let lo = bus.read32(SI_BASE + si::reg::CH0_IN_LO, target).0;
        assert_ne!((hi >> 16) as u16 & pad_buttons::START, 0);
        assert_eq!(lo & 0xFFFF, (80 << 8) | 255);
    }

    #[test]
    fn bus_savestate_round_trip_excludes_memcard_flash_and_pins_shape() {
        let mut bus = SystemBus::new(PowerOn::default(), VideoStandard::Ntsc);
        bus.exi.insert_memcard(0, MemoryCard::new_formatted_16mb(false, 0, 0, 126_230_400));
        bus.write32(0x0000_2000, 0x1122_3344, 0);
        bus.write32(PI_BASE + pi::reg::INTERRUPT_MASK, PiIrq::VI | PiIrq::EXI, 0);
        bus.catch_up(50_000);

        let mut save_io = StateIo::save();
        bus.state(&mut save_io);
        let bytes = save_io.into_bytes();

        // Savestate must be ~40 MiB (MEM1 + ARAM + registers), NOT +16 MiB flash!
        assert!(
            bytes.len() < MEM1_SIZE + ARAM_SIZE + 65_536,
            "savestate unexpectedly included 16 MiB memory card flash: {} bytes",
            bytes.len()
        );

        let mut restored = SystemBus::new(PowerOn::default(), VideoStandard::Pal);
        let mut load_io = StateIo::load(bytes);
        restored.state(&mut load_io);
        assert_eq!(load_io.failed(), None);
        assert_eq!(restored.read32(0x0000_2000, 50_000).0, 0x1122_3344);
        assert_eq!(restored.pi.mask, PiIrq::VI | PiIrq::EXI);
        assert_eq!(restored.cycle, 50_000);
        assert_eq!(restored.video_standard, VideoStandard::Ntsc);

        let mut probe = StateIo::probe();
        bus.state(&mut probe);
        assert_eq!(probe.shape_hash(), BUS0_V1_SHAPE_HASH);
    }

    struct StubIplExi {
        selected: bool,
        rx_log: Vec<u8>,
    }

    impl ExiDevice for StubIplExi {
        fn set_cs(&mut self, selected: bool) {
            self.selected = selected;
        }

        fn transfer_byte(&mut self, byte: &mut u8) {
            self.rx_log.push(*byte);
            *byte = 0x5A;
        }
    }

    struct RecordingGx {
        fifo_bytes: Vec<u8>,
    }

    impl GxBackend for RecordingGx {
        fn set_config(&mut self, _config: gc_types::GxRenderConfig) {}
        fn submit_fifo(&mut self, bytes: &[u8]) {
            self.fifo_bytes.extend_from_slice(bytes);
        }
        fn copy_efb_to_xfb(&mut self, _xfb_addr: u32, _width: u16, _height: u16) {}
        fn readout_rgba(&mut self, _out_rgba: &mut Vec<u8>) -> (u32, u32) {
            (0, 0)
        }
        fn reset(&mut self) {
            self.fifo_bytes.clear();
        }
    }

    #[test]
    fn exi_ch0_dev1_delegates_to_ipl_device_and_wgp_streams_to_gx() {
        let mut bus = SystemBus::new(PowerOn::default(), VideoStandard::Ntsc);
        bus.set_ipl_exi(Box::new(StubIplExi { selected: false, rx_log: Vec::new() }));
        bus.set_gx_backend(Box::new(RecordingGx { fifo_bytes: Vec::new() }));

        // Select Ch0 Dev1 (CS = 2), perform 4-byte immediate read -> 0x5A5A_5A5A.
        bus.write32(EXI_BASE + exi::reg::CSR, 2 << exi::csr::CS_SHIFT, 0);
        bus.write32(EXI_BASE + exi::reg::CR, 1 | (3 << 4), 10); // TSTART, IMM, READ, 4 bytes
        assert_eq!(bus.read32(EXI_BASE + exi::reg::DATA, 20).0, 0x5A5A_5A5A);

        // Configure PI FIFO and send a 32-byte WGP burst.
        bus.write32(PI_BASE + pi::reg::FIFO_BASE, 0x0010_0000, 30);
        bus.write32(PI_BASE + pi::reg::FIFO_END, 0x0010_0040, 30);
        bus.write32(PI_BASE + pi::reg::FIFO_WPTR, 0x0010_0000, 30);
        let burst = [0xABu8; 32];
        bus.write_gather_pipe(&burst, 40);
        assert_eq!(bus.read32(PI_BASE + pi::reg::FIFO_WPTR, 50).0, 0x0010_0020);
        assert_eq!(&bus.mem1()[0x0010_0000..0x0010_0020], &burst);
    }

    #[test]
    fn fastmem_promotion_preserves_mem1_data_and_bus0_savestate_shape() {
        let mut bus = SystemBus::new(PowerOn::default(), VideoStandard::Ntsc);
        bus.write32(0x8000_2000, 0xDEAD_BEEF, 0);
        let base = bus.fastmem_arena_base();
        #[cfg(all(
            any(target_os = "linux", target_os = "android"),
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        assert!(base.is_some(), "Linux x86_64/aarch64 must allocate FastmemArena");
        if base.is_some() {
            assert_eq!(bus.fastmem_arena_base(), base, "subsequent calls return cached base");
            assert!(bus.fastmem_page_size().is_power_of_two());
            assert_eq!(bus.read32(0x0000_2000, 0).0, 0xDEAD_BEEF);
            assert_eq!(bus.read32(0xC000_2000, 0).0, 0xDEAD_BEEF);
            // Protect and unprotect a code page without disturbing canonical RW access.
            bus.fastmem_protect_mem1_page(2, true);
            bus.write32(0x8000_2004, 0x1234_5678, 0);
            assert_eq!(bus.read32(0x8000_2004, 0).0, 0x1234_5678);
            bus.fastmem_protect_mem1_page(2, false);
        }

        let mut save_io = StateIo::save();
        bus.state(&mut save_io);
        let bytes = save_io.into_bytes();

        let mut restored = SystemBus::new(PowerOn::default(), VideoStandard::Ntsc);
        let _ = restored.fastmem_arena_base();
        let mut load_io = StateIo::load(bytes);
        restored.state(&mut load_io);
        assert_eq!(load_io.failed(), None);
        assert_eq!(restored.read32(0x8000_2000, 0).0, 0xDEAD_BEEF);

        let mut probe = StateIo::probe();
        bus.state(&mut probe);
        assert_eq!(probe.shape_hash(), BUS0_V1_SHAPE_HASH);
    }
}
