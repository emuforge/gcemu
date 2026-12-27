//! Top-level Nintendo GameCube [`Machine`] coordinator (M6/M7/M8/M9).
//!
//! `gc-core` is a pure Rust emulation library with zero windowing, audio-device,
//! gamepad-driver, or front-end dependencies (`#![forbid(unsafe_code)]`).
//!
//! It wires together:
//! - [`gc_cpu::Gekko`] (IBM Gekko PowerPC 750CXe interpreter)
//! - [`gc_jit::GekkoJit`] (native `x86_64` and `AArch64` dynamic recompiler)
//! - [`gc_bus::SystemBus`] (486 MHz `Deadline` scheduler, 24 MiB MEM1, 16 MiB
//!   ARAM, PI, MI, VI, SI + 4-port GC controllers, EXI + Slot A/B 16 MiB Memory Cards)
//! - [`gc_dvd::DvdInterface`] + [`gc_dvd::DiscImage`] (RVZ/WIA/ISO/CISO/GCZ/DOL/ELF)
//! - [`gc_dsp::Dsp`] (Macronix DSP LLE with `free_dsp_rom` default + optional HLE,
//!   ARAM/Audio DMA, Audio Interface)
//! - [`ActiveGx`] wrapping [`gc_gx::SoftwareGx`] (1x reference software renderer)
//!   and [`gc_gx_vk::VulkanGxBackend`] (dedicated-thread Vulkan 1.1+ renderer)
//! - [`gc_ipl::ExiIplDevice`] + HLE BS2 / Apploader boot
#![forbid(unsafe_code)]

pub mod boot;
pub mod bridge;
pub mod gx;

use std::path::{Path, PathBuf};
use std::time::Instant;

use forge_state::{StateIo, Stateful};
use gc_bus::MemoryCard;
use gc_cpu::Gekko;
use gc_dsp::Dsp;
use gc_dsp_jit::{DspJit, DspJitStats};
use gc_dvd::{DiscIdentity, DiscImage, DvdInterface};
use gc_gx::GxEventSink;
use gc_ipl::ExiIplDevice;
use gc_jit::{GekkoJit, JitDiff, JitStats};
use gc_types::map::{ARAM_SIZE, MEM1_SIZE};
use gc_types::{
    Bus, Cost, CpuMode, Cycle, DeinterlaceMode, DiscError, DiscSpeed, DspInterface, DspMode,
    GpuMode, GxRenderConfig, PadInput, PowerOn, RumbleCommand, VideoStandard,
};

pub use boot::{BootError, BootSummary};
pub use bridge::{BusState, CoreBus, FrameProfile};
pub use gc_dvd::{DiscFormat, identify_bytes, identify_path};
#[cfg(unix)]
pub use gc_gx_vk::{DmabufFrame, SharedBufferExport, SharedFrame, SharedPresent};
pub use gx::ActiveGx;

/// Result metadata produced by [`Machine::step_frame`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FrameResult {
    /// Width of the scanned-out RGBA8 framebuffer in pixels (`0` if blank/disabled).
    pub width: u32,
    /// Height of the scanned-out RGBA8 framebuffer in pixels (`0` if blank/disabled).
    pub height: u32,
    /// Number of interleaved stereo PCM `i16` samples drained into `audio_out` (`L, R, ...`).
    pub audio_samples: usize,
    /// Active audio sample rate in Hz (`32_000` or `48_000`).
    pub sample_rate: u32,
    /// Total 486 MHz Gekko cycles executed during this frame.
    pub cycles: Cycle,
    /// True if VI completed a video field/frame during this step.
    pub field_completed: bool,
}

/// Complete Nintendo GameCube console instance.
pub struct Machine {
    /// Power-on deterministic configuration.
    pub power_on: PowerOn,
    /// Gekko PowerPC 750CXe CPU state.
    pub cpu: Gekko,
    /// Native `x86_64` / `AArch64` Gekko dynamic recompiler (`gc-jit`).
    pub jit: GekkoJit,
    /// Unified Flipper bus (MEM1, ARAM, scheduler, PI, MI, VI, SI, EXI, Memory Cards).
    pub bus: BusState,
    /// Flipper Drive Interface (`0x0C00_6000`).
    pub di: DvdInterface,
    /// Mounted optical disc or standalone executable (excluded from savestates).
    pub disc: Option<DiscImage>,
    /// Canonical identity of the currently loaded game/executable.
    pub identity: Option<DiscIdentity>,
    /// Macronix DSP + ARAM/Audio DMA + Audio Interface (`0x0C00_5000` / `0x0C00_6C00`).
    pub dsp: Dsp,
    /// Native `x86_64` Macronix DSP JIT accelerating `DspMode::Lle` (non-serialized).
    pub dsp_jit: DspJit,
    /// Active Flipper GX backend (`SoftwareGx` 1x or `VulkanGxBackend`).
    pub gx: ActiveGx,
    /// EXI Channel 0 Device 1 (HLE IPL MaskROM, SRAM, RTC, UART `OSReport`).
    pub ipl: ExiIplDevice,
    /// Active CPU execution mode (`Automatic`, `Jit`, or `Interpreter`).
    pub cpu_mode: CpuMode,
    /// Active GPU execution mode (`Automatic`, `Vulkan`, or `Software`).
    pub gpu_mode: GpuMode,
    /// Active video standard (`Ntsc`, `Pal`, or `Pal60`).
    pub video: VideoStandard,
    /// Active deinterlacing mode for interlaced 480i/576i XFB scanout.
    pub deinterlace: DeinterlaceMode,
    /// Summary of the most recent HLE BS2 boot sequence.
    pub boot_summary: Option<BootSummary>,
    /// Apploader `OSReport` lines captured during boot.
    apploader_reports: Vec<String>,
    /// Reusable DMA dirty-range staging list for JIT SMC invalidation.
    dma_dirty: Vec<(u32, u32)>,
    /// Earliest Gekko cycle at which a latched `PE_TOKEN` IRQ may assert onto PI.
    pe_token_ready_at: Cycle,
    /// Earliest Gekko cycle at which a latched `PE_FINISH` IRQ may assert onto PI.
    pe_finish_ready_at: Cycle,
    /// Reusable RGBA8 framebuffer populated on every [`Self::step_frame`].
    framebuffer_rgba: Vec<u8>,
    /// Framebuffer width in pixels from the most recent frame.
    fb_width: u32,
    /// Framebuffer height in pixels from the most recent frame.
    fb_height: u32,
    /// Reusable interleaved stereo PCM buffer drained on every [`Self::step_frame`].
    audio_samples: Vec<i16>,
    /// Parity of the most recently completed VI field (`true` = even/bottom).
    last_field_even: bool,
    /// Total frames completed since power-on or last load/reset.
    pub frame_count: u64,
    /// When `true`, `step_frame` records per-subsystem wall-clock timings into `last_profile`.
    profiling: bool,
    /// Wall-clock breakdown from the most recent `step_frame` (non-savestate).
    last_profile: FrameProfile,
}

impl Machine {
    /// Savestate outer section tag (`GCEM`).
    pub const STATE_TAG: [u8; 4] = *b"GCEM";
    /// Savestate format version.
    pub const STATE_VERSION: u32 = 1;

    /// Powers on a fresh GameCube machine with deterministic settings.
    #[must_use]
    pub fn new(power_on: PowerOn, video: VideoStandard, dsp_mode: DspMode) -> Self {
        let mut cpu = Gekko::new();
        cpu.reset();
        let jit = GekkoJit::new();
        let bus = BusState::new(power_on, video);
        let di = DvdInterface::new(DiscSpeed::Console);
        let dsp = Dsp::new(dsp_mode);
        let dsp_jit = DspJit::new();
        let gx = ActiveGx::software(GxRenderConfig::default());
        let ipl = ExiIplDevice::new(power_on, video);
        let mut machine = Self {
            power_on,
            cpu,
            jit,
            bus,
            di,
            disc: None,
            identity: None,
            dsp,
            dsp_jit,
            gx,
            ipl,
            cpu_mode: CpuMode::Automatic,
            gpu_mode: GpuMode::Automatic,
            video,
            deinterlace: DeinterlaceMode::default(),
            boot_summary: None,
            apploader_reports: Vec::new(),
            dma_dirty: Vec::with_capacity(16),
            pe_token_ready_at: 0,
            pe_finish_ready_at: 0,
            framebuffer_rgba: Vec::with_capacity(640 * 528 * 4),
            fb_width: 0,
            fb_height: 0,
            audio_samples: Vec::with_capacity(2048),
            last_field_even: false,
            frame_count: 0,
            profiling: false,
            last_profile: FrameProfile::default(),
        };
        let now = machine.cpu.cycles;
        machine.with_bridge(|b| {
            b.sync_irqs(now);
            b.refresh_deadline();
        });
        machine
    }

    /// Borrows all hardware subsystems as a concrete monomorphized [`CoreBus`].
    #[inline]
    fn with_bridge<R>(&mut self, f: impl FnOnce(&mut CoreBus<'_, '_>) -> R) -> R {
        let mut bridge = CoreBus {
            bus: &mut self.bus,
            di: &mut self.di,
            disc: &mut self.disc,
            dsp: &mut self.dsp,
            dsp_jit: None,
            gx: &mut self.gx,
            ipl: &mut self.ipl,
            gx_sink: None,
            dma_dirty: &mut self.dma_dirty,
            pe_token_ready_at: &mut self.pe_token_ready_at,
            pe_finish_ready_at: &mut self.pe_finish_ready_at,
            wgp_reset_requested: false,
            profile: None,
            field_ready: false,
            last_field_even: self.last_field_even,
        };
        let res = f(&mut bridge);
        if bridge.wgp_reset_requested {
            self.cpu.wgp_reset();
        }
        res
    }

    /// Initializes or switches the Flipper GX rendering backend (`Automatic`,
    /// `Vulkan`, or `Software`) with `config` and optional disk pipeline cache dir.
    ///
    /// - `GpuMode::Vulkan`: fails if Vulkan 1.1+ initialization fails.
    /// - `GpuMode::Automatic`: tries Vulkan and transparently falls back to
    ///   `SoftwareGx` when headless or when no compatible Vulkan GPU is present.
    /// - `GpuMode::Software`: uses the exact 1x software renderer.
    ///
    /// # Errors
    /// Returns an error string only when `mode == GpuMode::Vulkan` and Vulkan
    /// initialization fails.
    pub fn init_gpu(
        &mut self,
        mode: GpuMode,
        config: GxRenderConfig,
        cache_dir: Option<PathBuf>,
    ) -> Result<(), String> {
        self.gpu_mode = mode;
        self.deinterlace = config.deinterlace;
        let prev_frontend = self.gx.frontend().clone();
        match mode {
            GpuMode::Software => {
                let mut next = ActiveGx::software(config);
                *next.frontend_mut() = prev_frontend;
                self.gx = next;
                Ok(())
            }
            GpuMode::Vulkan => {
                let mut next = ActiveGx::vulkan(config, cache_dir)?;
                *next.frontend_mut() = prev_frontend;
                self.gx = next;
                Ok(())
            }
            GpuMode::Automatic => {
                if let Ok(mut next) = ActiveGx::vulkan(config, cache_dir) {
                    *next.frontend_mut() = prev_frontend;
                    self.gx = next;
                } else {
                    let mut next = ActiveGx::software(config);
                    *next.frontend_mut() = prev_frontend;
                    self.gx = next;
                }
                Ok(())
            }
        }
    }

    /// Selects the active CPU execution mode (`Automatic`, `Jit`, or `Interpreter`).
    pub fn set_cpu_mode(&mut self, mode: CpuMode) {
        self.cpu_mode = mode;
    }

    /// Returns true if the native Gekko JIT will execute guest instructions on
    /// the next [`Self::step_frame`].
    #[must_use]
    pub const fn using_jit(&self) -> bool {
        matches!(self.cpu_mode, CpuMode::Automatic | CpuMode::Jit)
            && GekkoJit::is_supported()
            && self.jit.is_active()
    }

    /// Returns current [`JitStats`] telemetry from [`Self::jit`].
    #[must_use]
    pub const fn jit_stats(&self) -> JitStats {
        self.jit.stats()
    }

    /// Returns current [`DspJitStats`] telemetry from [`Self::dsp_jit`].
    #[must_use]
    pub fn dsp_jit_stats(&self) -> DspJitStats {
        self.dsp_jit.stats()
    }

    /// Selects the active GPU execution mode tag (use [`Self::init_gpu`] to
    /// actually instantiate or switch Vulkan vs Software).
    pub fn set_gpu_mode(&mut self, mode: GpuMode) {
        self.gpu_mode = mode;
    }

    /// Returns true when the Vulkan 1.1+ backend (`gc-gx-vk`) is active.
    #[must_use]
    pub const fn using_vulkan(&self) -> bool {
        self.gx.is_vulkan()
    }

    /// Updates the DSP execution mode (`DspMode::Lle` default or `DspMode::Hle`).
    pub fn set_dsp_mode(&mut self, mode: DspMode) {
        self.dsp.set_mode(mode);
    }

    /// Configures optical drive timing (`DiscSpeed::Console` or `DiscSpeed::Fast`).
    pub fn set_disc_speed(&mut self, speed: DiscSpeed) {
        self.di.speed = speed;
    }

    /// Enables or disables per-frame wall-clock profiling (zero overhead when off).
    pub const fn set_profiling(&mut self, enabled: bool) {
        self.profiling = enabled;
    }

    /// Returns the wall-clock micro-profile recorded on the most recent `step_frame`.
    #[must_use]
    pub const fn last_frame_profile(&self) -> FrameProfile {
        self.last_profile
    }

    /// Updates GX renderer settings live (scale, anisotropy, filter, FXAA, deinterlace).
    pub fn set_gx_config(&mut self, config: GxRenderConfig) {
        self.deinterlace = config.deinterlace;
        self.gx.set_config(config);
    }

    /// Updates controller inputs for all four GameCube controller ports.
    pub fn set_pads(&mut self, pads: [PadInput; 4]) {
        self.bus.pads = pads;
    }

    /// Returns the active Joybus rumble motor state for controller `port` (`0..4`).
    #[must_use]
    pub const fn rumble(&self, port: usize) -> RumbleCommand {
        self.bus.rumble(port)
    }

    /// Returns the most recently scanned-out RGBA8 framebuffer bytes and dimensions.
    #[must_use]
    pub fn framebuffer(&self) -> (&[u8], u32, u32) {
        (&self.framebuffer_rgba, self.fb_width, self.fb_height)
    }

    /// Computes the active VI XFB dimensions (`width, height`) clamped to EFB
    /// bounds (`1..=640`, `1..=528`) for zero-copy Vulkan presentation.
    #[must_use]
    pub fn active_display_dims(&self) -> (u16, u16) {
        let w = if self.fb_width > 0 {
            let scale = self.gx.config().render_scale.max(1);
            (self.fb_width / scale).clamp(1, 640) as u16
        } else {
            640
        };
        let h = if self.fb_height > 0 {
            let scale = self.gx.config().render_scale.max(1);
            (self.fb_height / scale).clamp(1, 528) as u16
        } else if self.video.is_pal50() {
            528
        } else {
            480
        };
        (w, h)
    }

    /// Presents the latest Vulkan frame into an exported Unix opaque-FD ring slot
    /// for zero-copy `forge_app::Screen::share` / `Screen::shared` presentation.
    ///
    /// # Errors
    /// Returns an error if Vulkan external-memory export fails.
    #[cfg(unix)]
    pub fn present_shared_vulkan(
        &mut self,
        released_ids: Vec<u32>,
    ) -> Result<Option<SharedPresent>, String> {
        let (w, h) = self.active_display_dims();
        if let Some(vk) = self.gx.as_vulkan_mut() {
            vk.present_shared(w, h, released_ids)
        } else {
            Ok(None)
        }
    }

    /// Presents the latest Vulkan frame into an exported Linux DRM PRIME DMA-BUF slot.
    ///
    /// # Errors
    /// Returns an error if DMA-BUF export fails.
    #[cfg(unix)]
    pub fn present_dmabuf_vulkan(
        &mut self,
        released_ids: Vec<u32>,
    ) -> Result<Option<DmabufFrame>, String> {
        let (w, h) = self.active_display_dims();
        if let Some(vk) = self.gx.as_vulkan_mut() {
            vk.present_dmabuf(w, h, released_ids)
        } else {
            Ok(None)
        }
    }

    /// Returns the interleaved stereo PCM audio samples produced on the last frame.
    #[must_use]
    pub fn last_audio_samples(&self) -> &[i16] {
        &self.audio_samples
    }

    /// Drains all audio samples produced on the last frame into `dst`.
    pub fn drain_audio(&mut self, dst: &mut Vec<i16>) {
        dst.extend_from_slice(&self.audio_samples);
        self.audio_samples.clear();
    }

    /// Returns all captured `OSReport` lines from both the Apploader and EXI UART.
    #[must_use]
    pub fn osreport_lines(&self) -> Vec<String> {
        let mut lines = self.apploader_reports.clone();
        lines.extend(self.ipl.uart_log().iter().cloned());
        lines
    }

    /// Drains all captured `OSReport` lines from both the Apploader and EXI UART into `out`.
    pub fn drain_osreport_lines(&mut self, out: &mut Vec<String>) {
        out.append(&mut self.apploader_reports);
        self.ipl.drain_uart_log(out);
    }

    /// Immutable access to Slot A (`0`) or Slot B (`1`) 16 MiB GameCube Memory Card.
    #[must_use]
    pub fn memcard(&self, slot: usize) -> &MemoryCard {
        &self.bus.exi.memcards[slot.min(1)]
    }

    /// Mutable access to Slot A (`0`) or Slot B (`1`) 16 MiB GameCube Memory Card.
    #[must_use]
    pub fn memcard_mut(&mut self, slot: usize) -> &mut MemoryCard {
        &mut self.bus.exi.memcards[slot.min(1)]
    }

    /// Synchronizes the 12-byte Memory Card flash ID and checksum in IPL SRAM
    /// for `slot` (`0` = Slot A, `1` = Slot B) from the mounted card header
    /// (matching Dolphin `EXI_DeviceMemoryCard.cpp:129-133`).
    fn sync_memcard_flash_id(&mut self, slot: usize) {
        let idx = slot.min(1);
        if let Some(data) = self.bus.exi.memcards[idx].data()
            && data.len() >= 20
            && let Ok(hdr) = <[u8; 20]>::try_from(&data[..20])
        {
            self.ipl.sram.set_card_flash_id(idx, &hdr);
        }
    }

    /// Formats a fresh 16 MiB GameCube Memory Card image for `power_on` without
    /// allocating a full console [`Machine`].
    #[must_use]
    pub fn format_memcard_bytes(power_on: PowerOn) -> Vec<u8> {
        let shift_jis = power_on.region == gc_types::Region::NtscJ;
        let lang = u32::from(power_on.language.to_sram_byte());
        let card =
            MemoryCard::new_formatted_16mb(shift_jis, 0, lang, u64::from(power_on.rtc_gc_secs));
        card.data()
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| vec![0xFF; gc_types::map::MEMCARD_16MB_BYTES])
    }

    /// Inserts a freshly formatted 16 MiB GameCube Memory Card into Slot A (`0`) or Slot B (`1`).
    pub fn insert_formatted_memcard(&mut self, slot: usize) {
        let idx = slot.min(1);
        let shift_jis = self.power_on.region == gc_types::Region::NtscJ;
        let lang = u32::from(self.power_on.language.to_sram_byte());
        self.bus.exi.memcards[idx] = MemoryCard::new_formatted_16mb(
            shift_jis,
            0,
            lang,
            u64::from(self.power_on.rtc_gc_secs),
        );
        self.sync_memcard_flash_id(idx);
    }

    /// Loads an existing 16 MiB raw memory card image into Slot A (`0`) or Slot B (`1`).
    ///
    /// # Errors
    /// Returns an error if `bytes.len() != MEMCARD_16MB_BYTES`.
    pub fn load_memcard_image(&mut self, slot: usize, bytes: Vec<u8>) -> Result<(), String> {
        let idx = slot.min(1);
        self.bus.exi.memcards[idx].load_image(bytes)?;
        self.sync_memcard_flash_id(idx);
        Ok(())
    }

    /// Ejects the memory card in Slot A (`0`) or Slot B (`1`).
    pub fn eject_memcard(&mut self, slot: usize) {
        self.bus.exi.memcards[slot.min(1)] = MemoryCard::empty_unplugged();
    }

    /// Returns the monotonic write generation counter for Slot A (`0`) or Slot B (`1`)
    /// so frontends know when to flush the raw 16 MiB `.raw` file to disk.
    #[must_use]
    pub const fn card_generation(&self, slot: usize) -> u64 {
        let idx = if slot == 0 { 0 } else { 1 };
        self.bus.exi.memcards[idx].dirty_generation()
    }

    /// Reads bytes from 24 MiB MEM1 at physical or virtual `0x8000_0000`/`0xC000_0000` address.
    pub fn read_mem1(&self, addr: u32, dst: &mut [u8]) {
        let phys = (addr & 0x3FFF_FFFF) as usize;
        if phys >= MEM1_SIZE {
            dst.fill(0);
            return;
        }
        let avail = (MEM1_SIZE - phys).min(dst.len());
        dst[..avail].copy_from_slice(&self.bus.mem.mem1[phys..phys + avail]);
        if avail < dst.len() {
            dst[avail..].fill(0);
        }
    }

    /// Writes bytes into 24 MiB MEM1 at physical or virtual `0x8000_0000`/`0xC000_0000` address,
    /// invalidating any overlapping JIT blocks.
    pub fn write_mem1(&mut self, addr: u32, src: &[u8]) {
        let phys = (addr & 0x3FFF_FFFF) as usize;
        if phys >= MEM1_SIZE {
            return;
        }
        let avail = (MEM1_SIZE - phys).min(src.len());
        self.bus.mem.mem1[phys..phys + avail].copy_from_slice(&src[..avail]);
        if avail > 0 {
            self.jit.invalidate_range(phys as u32, avail as u32);
        }
    }

    /// Reads bytes from 16 MiB ARAM.
    pub fn read_aram(&self, addr: u32, dst: &mut [u8]) {
        let phys = (addr as usize) % ARAM_SIZE;
        let avail = (ARAM_SIZE - phys).min(dst.len());
        dst[..avail].copy_from_slice(&self.bus.mem.aram[phys..phys + avail]);
        if avail < dst.len() {
            dst[avail..].fill(0);
        }
    }

    /// Writes bytes into 16 MiB ARAM.
    pub fn write_aram(&mut self, addr: u32, src: &[u8]) {
        let phys = (addr as usize) % ARAM_SIZE;
        let avail = (ARAM_SIZE - phys).min(src.len());
        self.bus.mem.aram[phys..phys + avail].copy_from_slice(&src[..avail]);
    }

    /// Opens and boots a GameCube disc image (`.rvz`, `.wia`, `.iso`, `.gcm`,
    /// `.ciso`, `.gcz`) or executable (`.dol`, `.elf`) from `path` (strictly read-only).
    ///
    /// # Errors
    /// Returns [`BootError`] if opening, parsing, or booting the image fails.
    pub fn load_path(&mut self, path: &Path) -> Result<BootSummary, BootError> {
        let identity = identify_path(path)?;
        let image = DiscImage::open(path)?;
        self.load_image(image, identity)
    }

    /// Opens and boots a GameCube disc image or executable from an in-memory buffer.
    ///
    /// # Errors
    /// Returns [`BootError`] if parsing or booting the image fails.
    pub fn load_bytes(&mut self, bytes: Vec<u8>) -> Result<BootSummary, BootError> {
        let identity = identify_bytes(&bytes)?;
        let image = DiscImage::from_bytes(bytes)?;
        self.load_image(image, identity)
    }

    /// Performs a hot multi-disc swap while the console is powered on, asserting
    /// DI lid cover interrupt (`CVRINT`) and requiring `ReadDiscID` matching hardware.
    ///
    /// # Errors
    /// Returns [`BootError`] if `path` cannot be opened or is not an optical disc image.
    pub fn swap_disc_path(&mut self, path: &Path) -> Result<DiscIdentity, BootError> {
        let identity = identify_path(path)?;
        let mut image = DiscImage::open(path)?;
        let disc_size = image
            .as_drive_mut()
            .ok_or_else(|| {
                BootError::Disc(DiscError::UnsupportedFormat("not a disc image".into()))
            })?
            .disc_size();
        self.disc = Some(image);
        self.identity = Some(identity.clone());
        self.di.swap_disc(disc_size);
        let now = self.cpu.cycles;
        self.with_bridge(|b| {
            b.sync_irqs(now);
            b.refresh_deadline();
        });
        Ok(identity)
    }

    fn load_image(
        &mut self,
        image: DiscImage,
        identity: DiscIdentity,
    ) -> Result<BootSummary, BootError> {
        self.video = boot::video_for_region(identity.region, self.power_on);
        self.disc = Some(image);
        self.identity = Some(identity);
        self.boot_loaded_media()
    }

    /// Unloads the current disc or executable and resets all hardware to power-on.
    pub fn unload(&mut self) {
        self.disc = None;
        self.identity = None;
        self.boot_summary = None;
        self.reset_hardware(self.power_on);
    }

    /// Resets the console with `power_on` and re-boots any currently loaded media.
    ///
    /// # Errors
    /// Returns [`BootError`] if re-booting the mounted disc/executable fails.
    pub fn reset(&mut self, power_on: PowerOn) -> Result<Option<BootSummary>, BootError> {
        self.power_on = power_on;
        if let Some(id) = &self.identity {
            self.video = boot::video_for_region(id.region, self.power_on);
        }
        if self.disc.is_some() {
            let summary = self.boot_loaded_media()?;
            Ok(Some(summary))
        } else {
            self.reset_hardware(power_on);
            self.boot_summary = None;
            Ok(None)
        }
    }

    fn reset_hardware(&mut self, power_on: PowerOn) {
        self.cpu.reset();
        self.jit.clear();
        self.bus.video_standard = self.video;
        self.bus.reset(power_on);
        self.di.reset();
        self.dsp.reset();
        self.dsp_jit.clear();
        self.gx.reset();
        self.ipl.reset(power_on, self.video);
        self.sync_memcard_flash_id(0);
        self.sync_memcard_flash_id(1);
        self.apploader_reports.clear();
        self.dma_dirty.clear();
        self.pe_token_ready_at = 0;
        self.pe_finish_ready_at = 0;
        self.framebuffer_rgba.clear();
        self.fb_width = 0;
        self.fb_height = 0;
        self.audio_samples.clear();
        self.last_field_even = false;
        self.frame_count = 0;
        let now = self.cpu.cycles;
        self.with_bridge(|b| {
            b.sync_irqs(now);
            b.refresh_deadline();
        });
    }

    fn boot_loaded_media(&mut self) -> Result<BootSummary, BootError> {
        let power_on = self.power_on;
        let video = self.video;
        self.reset_hardware(power_on);

        let mut reports = Vec::new();
        let summary = match self.disc.take() {
            Some(DiscImage::Dol(dol)) => {
                let mut bridge = CoreBus {
                    bus: &mut self.bus,
                    di: &mut self.di,
                    disc: &mut self.disc,
                    dsp: &mut self.dsp,
                    dsp_jit: None,
                    gx: &mut self.gx,
                    ipl: &mut self.ipl,
                    gx_sink: None,
                    dma_dirty: &mut self.dma_dirty,
                    pe_token_ready_at: &mut self.pe_token_ready_at,
                    pe_finish_ready_at: &mut self.pe_finish_ready_at,
                    wgp_reset_requested: false,
                    profile: None,
                    field_ready: false,
                    last_field_even: self.last_field_even,
                };
                let res =
                    boot::boot_standalone_dol(&mut self.cpu, &mut bridge, &dol, power_on, video);
                self.disc = Some(DiscImage::Dol(dol));
                res?
            }
            Some(DiscImage::Elf(elf)) => {
                let mut bridge = CoreBus {
                    bus: &mut self.bus,
                    di: &mut self.di,
                    disc: &mut self.disc,
                    dsp: &mut self.dsp,
                    dsp_jit: None,
                    gx: &mut self.gx,
                    ipl: &mut self.ipl,
                    gx_sink: None,
                    dma_dirty: &mut self.dma_dirty,
                    pe_token_ready_at: &mut self.pe_token_ready_at,
                    pe_finish_ready_at: &mut self.pe_finish_ready_at,
                    wgp_reset_requested: false,
                    profile: None,
                    field_ready: false,
                    last_field_even: self.last_field_even,
                };
                let res =
                    boot::boot_standalone_elf(&mut self.cpu, &mut bridge, &elf, power_on, video);
                self.disc = Some(DiscImage::Elf(elf));
                res?
            }
            Some(other_disc) => {
                self.disc = Some(other_disc);
                let mut bridge = CoreBus {
                    bus: &mut self.bus,
                    di: &mut self.di,
                    disc: &mut self.disc,
                    dsp: &mut self.dsp,
                    dsp_jit: None,
                    gx: &mut self.gx,
                    ipl: &mut self.ipl,
                    gx_sink: None,
                    dma_dirty: &mut self.dma_dirty,
                    pe_token_ready_at: &mut self.pe_token_ready_at,
                    pe_finish_ready_at: &mut self.pe_finish_ready_at,
                    wgp_reset_requested: false,
                    profile: None,
                    field_ready: false,
                    last_field_even: self.last_field_even,
                };
                boot::boot_disc_image(&mut self.cpu, &mut bridge, power_on, video, &mut reports)?
            }
            None => return Err(BootError::Disc(DiscError::UnsupportedFormat("no media".into()))),
        };

        self.jit.clear();
        self.dma_dirty.clear();
        self.apploader_reports = reports;
        self.boot_summary = Some(summary.clone());
        Ok(summary)
    }

    /// Advances the console by one complete video field/frame using the active
    /// CPU (`GekkoJit` or `Gekko`) and GX (`VulkanGxBackend` or `SoftwareGx`)
    /// backends, populating [`Self::framebuffer`] and [`Self::last_audio_samples`].
    pub fn step_frame(&mut self, pads: &[PadInput; 4]) -> FrameResult {
        self.step_frame_inner(pads, None, false)
    }

    /// Advances the console by one complete video field/frame, optionally
    /// skipping CPU XFB scanout and synchronous GPU readback when the caller
    /// presents directly through zero-copy Vulkan external memory or DMA-BUF.
    pub fn step_frame_for_present(
        &mut self,
        pads: &[PadInput; 4],
        skip_cpu_scanout: bool,
    ) -> FrameResult {
        self.step_frame_inner(pads, None, skip_cpu_scanout)
    }

    /// Advances the console by one complete video field/frame while routing GX
    /// draw and EFB-copy packets to an external [`GxEventSink`].
    pub fn step_frame_with_sink<'s>(
        &mut self,
        pads: &[PadInput; 4],
        sink: &'s mut (dyn GxEventSink + 's),
    ) -> FrameResult {
        self.step_frame_inner(pads, Some(sink), false)
    }

    /// Computes active display dimensions directly from VI registers without
    /// touching MEM1 or stalling the GPU queue.
    #[must_use]
    fn vi_active_dims(&self) -> (u32, u32) {
        if self.bus.vi.xfb_top == 0 {
            return (0, 0);
        }
        let wpl = u32::from((self.bus.vi.picture_config >> 8) & 0x7F);
        let width = (wpl * 16).min(640);
        let field_height = u32::from((self.bus.vi.vertical_timing >> 4) & 0x3FF);
        let height = if self.bus.vi.is_non_interlaced() {
            field_height
        } else {
            field_height.saturating_mul(2)
        }
        .min(528);
        if width == 0 || height == 0 {
            return (0, 0);
        }
        let scale = if self.gx.is_vulkan() { self.gx.config().render_scale.max(1) } else { 1 };
        (width * scale, height * scale)
    }

    fn step_frame_inner<'s>(
        &mut self,
        pads: &[PadInput; 4],
        gx_sink: Option<&'s mut (dyn GxEventSink + 's)>,
        skip_cpu_scanout: bool,
    ) -> FrameResult {
        self.bus.pads = *pads;
        let _ = self.bus.take_field_ready();

        let prof_on = self.profiling;
        let frame_t0 = if prof_on { Some(Instant::now()) } else { None };
        let mut frame_prof = FrameProfile::default();

        let use_jit = self.using_jit();
        let start_cycles = self.cpu.cycles;
        let nominal_frame = self.video.gekko_cycles_per_frame();
        let hard_limit = start_cycles.saturating_add(nominal_frame);

        let mut field_completed = false;
        let last_field_even = {
            let mut bridge = CoreBus {
                bus: &mut self.bus,
                di: &mut self.di,
                disc: &mut self.disc,
                dsp: &mut self.dsp,
                dsp_jit: use_jit.then_some(&mut self.dsp_jit),
                gx: &mut self.gx,
                ipl: &mut self.ipl,
                gx_sink,
                dma_dirty: &mut self.dma_dirty,
                pe_token_ready_at: &mut self.pe_token_ready_at,
                pe_finish_ready_at: &mut self.pe_finish_ready_at,
                wgp_reset_requested: false,
                profile: if prof_on { Some(&mut frame_prof) } else { None },
                field_ready: false,
                last_field_even: self.last_field_even,
            };
            bridge.refresh_deadline();

            while self.cpu.cycles < hard_limit {
                let next_evt = bridge.next_event().min(hard_limit);
                let slice_end = next_evt.max(self.cpu.cycles.saturating_add(1));
                let cpu_t0 = if prof_on { Some(Instant::now()) } else { None };
                let (pre_gx, pre_dsp) = if let Some(p) = bridge.profile.as_deref() {
                    (p.gx_fifo_ns, p.dsp_ns)
                } else {
                    (0, 0)
                };
                if use_jit {
                    let _ = self.jit.run_slice(&mut self.cpu, &mut bridge, slice_end);
                } else {
                    let _ = self.cpu.run_slice(&mut bridge, slice_end);
                }
                if let (Some(t0), Some(p)) = (cpu_t0, bridge.profile.as_deref_mut()) {
                    let wall = t0.elapsed().as_nanos() as u64;
                    let nested = p
                        .gx_fifo_ns
                        .saturating_sub(pre_gx)
                        .saturating_add(p.dsp_ns.saturating_sub(pre_dsp));
                    p.cpu_ns = p.cpu_ns.saturating_add(wall.saturating_sub(nested));
                }
                if bridge.wgp_reset_requested {
                    bridge.wgp_reset_requested = false;
                    self.cpu.wgp_reset();
                }
                bridge.catch_up(self.cpu.cycles);

                if use_jit && !bridge.dma_dirty.is_empty() {
                    for (phys, len) in bridge.dma_dirty.drain(..) {
                        self.jit.invalidate_range(phys, len);
                    }
                } else if !bridge.dma_dirty.is_empty() {
                    bridge.dma_dirty.clear();
                }

                if bridge.field_ready {
                    bridge.field_ready = false;
                    field_completed = true;
                    break;
                }
            }
            bridge.catch_up(self.cpu.cycles);
            bridge.last_field_even
        };
        self.last_field_even = last_field_even;

        // Produce the RGBA8 framebuffer unless zero-copy GPU presentation is active:
        // - When `skip_cpu_scanout` is true, compute active dimensions in O(1) from VI
        //   without blocking the Vulkan worker thread or running CPU YUV422 scanout.
        // - When Vulkan is active with internal scaling (>1x) or FXAA and VI has an XFB,
        //   read out the upscaled / post-processed GPU RGBA framebuffer directly.
        // - Otherwise scan out the VI XFB from MEM1 (which Vulkan's `on_efb_copy` also
        //   mirrors at 1x, giving exact 1x parity and supporting CPU-written XFBs).
        let scan_t0 = if prof_on { Some(Instant::now()) } else { None };
        let (w, h) = if skip_cpu_scanout {
            self.vi_active_dims()
        } else {
            self.refresh_active_framebuffer()
        };
        if let Some(t0) = scan_t0 {
            frame_prof.scanout_ns = t0.elapsed().as_nanos() as u64;
        }
        if let Some(t0) = frame_t0 {
            frame_prof.total_ns = t0.elapsed().as_nanos() as u64;
            self.last_profile = frame_prof;
        }
        self.fb_width = w;
        self.fb_height = h;

        // Drain interleaved stereo PCM samples from DSP/AI.
        self.audio_samples.clear();
        self.dsp.drain_audio(&mut self.audio_samples);
        let sample_rate = self.dsp.sample_rate();

        self.frame_count = self.frame_count.wrapping_add(1);
        FrameResult {
            width: w,
            height: h,
            audio_samples: self.audio_samples.len(),
            sample_rate,
            cycles: self.cpu.cycles.saturating_sub(start_cycles),
            field_completed,
        }
    }

    /// Populates [`Self::framebuffer`] from the active backend (Vulkan GPU readback
    /// when `render_scale > 1 || fxaa`, or VI MEM1 YUV422 scanout otherwise).
    pub fn refresh_active_framebuffer(&mut self) -> (u32, u32) {
        let cfg = self.gx.config();
        let (w, h) = if self.gx.is_vulkan()
            && self.bus.vi.xfb_top != 0
            && (cfg.render_scale > 1 || cfg.fxaa)
        {
            self.gx.readout_rgba(&mut self.framebuffer_rgba)
        } else {
            self.bus.vi.scanout_xfb_rgba(
                &self.bus.mem.mem1,
                self.last_field_even,
                self.deinterlace,
                &mut self.framebuffer_rgba,
            )
        };
        self.fb_width = w;
        self.fb_height = h;
        (w, h)
    }

    /// Re-scans the current framebuffer synchronously without advancing emulation
    /// (used after `reset` or `load_state_bytes` so the restored image is immediately visible).
    pub fn refresh_framebuffer(&mut self) -> (u32, u32) {
        let (w, h) = self.bus.vi.scanout_xfb_rgba(
            &self.bus.mem.mem1,
            self.last_field_even,
            self.deinterlace,
            &mut self.framebuffer_rgba,
        );
        self.fb_width = w;
        self.fb_height = h;
        (w, h)
    }

    /// Compares architectural CPU state (`PC`, `GPR`, `FPR`, `CR`, `XER`, `FPSCR`,
    /// `LR`, `CTR`, `cycles`) and 24 MiB `MEM1` against a reference [`Machine`]
    /// (typically running `CpuMode::Interpreter`) for differential JIT validation.
    ///
    /// # Errors
    /// Returns [`JitDiff`] identifying the first divergent register or MEM1 byte.
    pub fn compare_against(&self, reference: &Self) -> Result<(), JitDiff> {
        struct Mem1View<'a>(&'a [u8]);
        impl Bus for Mem1View<'_> {
            fn read8(&mut self, _: u32, _: Cycle) -> (u8, Cost) {
                (0, 0)
            }
            fn read16(&mut self, _: u32, _: Cycle) -> (u16, Cost) {
                (0, 0)
            }
            fn read32(&mut self, _: u32, _: Cycle) -> (u32, Cost) {
                (0, 0)
            }
            fn read64(&mut self, _: u32, _: Cycle) -> (u64, Cost) {
                (0, 0)
            }
            fn write8(&mut self, _: u32, _: u8, _: Cycle) -> Cost {
                0
            }
            fn write16(&mut self, _: u32, _: u16, _: Cycle) -> Cost {
                0
            }
            fn write32(&mut self, _: u32, _: u32, _: Cycle) -> Cost {
                0
            }
            fn write64(&mut self, _: u32, _: u64, _: Cycle) -> Cost {
                0
            }
            fn write_gather_pipe(&mut self, _: &[u8; 32], _: Cycle) {}
            fn external_irq_pending(&self) -> bool {
                false
            }
            fn mem1(&self) -> &[u8] {
                self.0
            }
            fn mem1_mut(&mut self) -> &mut [u8] {
                &mut []
            }
        }
        let lhs = Mem1View(&self.bus.mem.mem1);
        let rhs = Mem1View(&reference.bus.mem.mem1);
        gc_jit::compare_cpu_state(&self.cpu, &reference.cpu, &lhs, &rhs)
    }

    /// Serializes the complete console state into a versioned `forge-state` blob
    /// (excluding 16 MiB memory card flash arrays and mounted disc image bytes).
    #[must_use]
    pub fn save_state_bytes(&mut self) -> Vec<u8> {
        let mut io = StateIo::save();
        self.state(&mut io);
        io.into_bytes()
    }

    /// Restores the complete console state from `bytes` produced by [`Self::save_state_bytes`].
    ///
    /// # Errors
    /// Returns a human-readable error string if the savestate header, version,
    /// or payload fails validation.
    pub fn load_state_bytes(&mut self, bytes: Vec<u8>) -> Result<(), String> {
        let mut io = StateIo::load(bytes);
        self.state(&mut io);
        if let Some(err) = io.failed() { Err(err.to_string()) } else { Ok(()) }
    }

    /// Loads either a `forge-app` packed slot `.state` file (`forge_state::pack`)
    /// or a raw [`Self::save_state_bytes`] blob from `path` (strictly read-only).
    ///
    /// # Errors
    /// Returns an error string if the file cannot be read, unpacked, or loaded.
    pub fn load_state_file(&mut self, path: &Path) -> Result<(), String> {
        let raw = std::fs::read(path)
            .map_err(|e| format!("failed to read savestate {}: {e}", path.display()))?;
        let payload = if raw.starts_with(&Self::STATE_TAG) {
            raw
        } else {
            let game_id = self.identity.as_ref().map_or("", |id| id.id.as_str());
            forge_state::unpack(&raw, "gcemu", game_id)
                .map(<[u8]>::to_vec)
                .map_err(|e| format!("failed to unpack slot savestate {}: {e}", path.display()))?
        };
        self.load_state_bytes(payload)
    }
}

impl Stateful for Machine {
    fn state(&mut self, io: &mut StateIo) {
        io.section(Self::STATE_TAG, Self::STATE_VERSION, |io, _| {
            self.power_on.state(io);
            self.video.state(io);
            self.deinterlace.state(io);
            self.last_field_even.state(io);
            self.frame_count.state(io);
            self.cpu.state(io);
            self.bus.state(io);
            self.di.state(io);
            self.dsp.state_section(io);
            self.gx.state(io);
            self.ipl.state(io);
            if io.loading() {
                self.jit.clear();
                self.dsp_jit.clear();
                self.dma_dirty.clear();
                self.pe_token_ready_at = 0;
                self.pe_finish_ready_at = 0;
                self.audio_samples.clear();
                let now = self.cpu.cycles;
                self.with_bridge(|b| {
                    b.sync_irqs(now);
                    b.refresh_deadline();
                });
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use forge_state::{StateIo, Stateful};
    use gc_dvd::DOL_HEADER_SIZE;
    use gc_types::{CpuMode, DspMode, GpuMode, PadInput, PowerOn, VideoStandard};

    use super::*;

    /// Pinned savestate layout hash for `GCEM` v1 (excluding 16 MiB memory card flash
    /// and optical disc image bytes).
    const GCEM_V1_SHAPE_HASH: u64 = 0x26B2_2B35_7C58_1396;

    fn build_mini_dol() -> Vec<u8> {
        // Minimal valid GameCube DOL:
        //   0x8000_3100: addi r3, r3, 1   (0x3863_0001)
        //   0x8000_3104: b -4             (0x4BFF_FFFC)
        let mut dol = vec![0u8; DOL_HEADER_SIZE + 0x20];
        dol[0x00..0x04].copy_from_slice(&0x0000_0100u32.to_be_bytes()); // text0 file offset
        dol[0x48..0x4C].copy_from_slice(&0x8000_3100u32.to_be_bytes()); // text0 load addr
        dol[0x90..0x94].copy_from_slice(&0x0000_0020u32.to_be_bytes()); // text0 size
        dol[0xE0..0xE4].copy_from_slice(&0x8000_3100u32.to_be_bytes()); // entry point
        dol[0x100..0x104].copy_from_slice(&0x3863_0001u32.to_be_bytes());
        dol[0x104..0x108].copy_from_slice(&0x4BFF_FFFCu32.to_be_bytes());
        dol
    }

    #[test]
    fn machine_boots_and_steps_one_ntsc_frame() {
        let mut machine = Machine::new(PowerOn::default(), VideoStandard::Ntsc, DspMode::default());
        assert_eq!(machine.dsp.mode, DspMode::Lle);
        let pads = [PadInput::connected(); 4];
        let res = machine.step_frame(&pads);
        assert_eq!(machine.frame_count, 1);
        assert!(res.field_completed);
        assert!(res.cycles >= VideoStandard::Ntsc.gekko_cycles_per_frame() / 2);
    }

    #[test]
    fn machine_loads_standalone_dol_and_jit_matches_interpreter() {
        let dol = build_mini_dol();
        let pads = [PadInput::connected(); 4];

        let mut jit_m = Machine::new(PowerOn::default(), VideoStandard::Ntsc, DspMode::Hle);
        jit_m.set_cpu_mode(CpuMode::Jit);
        let summary = jit_m.load_bytes(dol.clone()).expect("DOL boot (JIT)");
        assert_eq!(summary.entry_pc, 0x8000_3100);

        let mut ref_m = Machine::new(PowerOn::default(), VideoStandard::Ntsc, DspMode::Hle);
        ref_m.set_cpu_mode(CpuMode::Interpreter);
        let _ = ref_m.load_bytes(dol).expect("DOL boot (Interpreter)");

        let res_jit = jit_m.step_frame(&pads);
        let res_ref = ref_m.step_frame(&pads);
        assert!(res_jit.field_completed);
        assert!(res_ref.field_completed);
        assert!(jit_m.cpu.gpr[3] > 0, "DOL loop should increment r3");
        if jit_m.using_jit() {
            assert!(jit_m.jit_stats().blocks_compiled > 0);
        }
        jit_m.compare_against(&ref_m).expect("JIT and interpreter must match bit-for-bit");
    }

    #[test]
    fn machine_savestate_round_trip_excludes_memcard_and_pins_shape() {
        let mut machine = Machine::new(PowerOn::default(), VideoStandard::Ntsc, DspMode::Lle);
        machine.set_cpu_mode(CpuMode::Interpreter);
        let _ = machine.load_bytes(build_mini_dol()).expect("DOL boot");
        let pads = [PadInput::connected(); 4];
        let _ = machine.step_frame(&pads);

        let bytes = machine.save_state_bytes();
        // Must include MEM1 + ARAM + EFB + TMEM + state, NOT 16 MiB memory card flash.
        assert!(
            bytes.len() < MEM1_SIZE + ARAM_SIZE + 8 * 1024 * 1024,
            "savestate unexpectedly bloated: {} bytes",
            bytes.len()
        );

        let mut restored = Machine::new(PowerOn::default(), VideoStandard::Pal, DspMode::Hle);
        restored.load_state_bytes(bytes).expect("savestate load");
        assert_eq!(restored.frame_count, machine.frame_count);
        assert_eq!(restored.cpu.pc, machine.cpu.pc);
        assert_eq!(restored.cpu.gpr, machine.cpu.gpr);
        assert_eq!(restored.dsp.mode, DspMode::Lle);
        assert_eq!(restored.video, VideoStandard::Ntsc);

        let mut probe = StateIo::probe();
        machine.state(&mut probe);
        assert_eq!(probe.shape_hash(), GCEM_V1_SHAPE_HASH);
    }

    #[test]
    fn machine_exi_ch0_dev1_reaches_ipl_fonts_and_uart_osreport() {
        let mut machine = Machine::new(PowerOn::default(), VideoStandard::Ntsc, DspMode::Lle);
        let cmd_read_font =
            gc_ipl::ExiIplDevice::encode_command(false, gc_ipl::FONT_ANSI_OFFSET as u32);
        let mut got_magic = [0u8; 4];

        machine.with_bridge(|b| {
            use gc_types::Bus;
            b.write32(0xCC00_6800, 0x0000_0100, 0);
            b.write32(0xCC00_6810, cmd_read_font, 0);
            b.write32(0xCC00_680C, 0x35, 0);
            b.write32(0xCC00_680C, 0x31, 0);
            got_magic = b.read32(0xCC00_6810, 0).0.to_be_bytes();
            b.write32(0xCC00_6800, 0, 0);

            let cmd_uart = gc_ipl::ExiIplDevice::encode_command(true, gc_ipl::exi::UART_BASE);
            b.write32(0xCC00_6800, 0x0000_0100, 0);
            b.write32(0xCC00_6810, cmd_uart, 0);
            b.write32(0xCC00_680C, 0x35, 0);
            b.write32(0xCC00_6810, u32::from_be_bytes(*b"OK!\n"), 0);
            b.write32(0xCC00_680C, 0x35, 0);
            b.write32(0xCC00_6800, 0, 0);
        });

        assert_eq!(&got_magic, b"Yay0");
        assert_eq!(machine.osreport_lines(), vec!["OK!".to_owned()]);
    }

    #[test]
    fn machine_routes_wgp_draws_to_external_gx_event_sink() {
        let mut machine = Machine::new(PowerOn::default(), VideoStandard::Ntsc, DspMode::Hle);
        let _ = machine.load_bytes(build_mini_dol()).expect("DOL boot");
        let mut sink = gc_gx::RecordingSink::default();

        {
            use gc_types::Bus;
            let mut bridge = CoreBus {
                bus: &mut machine.bus,
                di: &mut machine.di,
                disc: &mut machine.disc,
                dsp: &mut machine.dsp,
                dsp_jit: None,
                gx: &mut machine.gx,
                ipl: &mut machine.ipl,
                gx_sink: Some(&mut sink),
                dma_dirty: &mut machine.dma_dirty,
                pe_token_ready_at: &mut machine.pe_token_ready_at,
                pe_finish_ready_at: &mut machine.pe_finish_ready_at,
                wgp_reset_requested: false,
                profile: None,
                field_ready: false,
                last_field_even: false,
            };
            let mut burst = [0u8; 32];
            burst[0] = gc_gx::opcode::LOAD_CP_REG;
            burst[1] = 0x50;
            burst[2..6].copy_from_slice(&0x0000_0200u32.to_be_bytes());
            burst[6] = gc_gx::opcode::LOAD_CP_REG;
            burst[7] = 0x70;
            burst[8..12].copy_from_slice(&0x0000_0009u32.to_be_bytes());
            burst[12] = 0xB8;
            burst[13..15].copy_from_slice(&1u16.to_be_bytes());
            burst[15..19].copy_from_slice(&1.0f32.to_be_bytes());
            burst[19..23].copy_from_slice(&2.0f32.to_be_bytes());
            burst[23..27].copy_from_slice(&3.0f32.to_be_bytes());
            bridge.write_gather_pipe(&burst, 0);
        }

        assert_eq!(sink.draws.len(), 1);
        assert_eq!(sink.draws[0].primitive, gc_gx::Primitive::Points);
        assert_eq!(sink.draws[0].vertices.len(), 1);
        assert_eq!(sink.draws[0].vertices[0].position, [1.0, 2.0, 3.0]);

        let pads = [PadInput::connected(); 4];
        let res = machine.step_frame_with_sink(&pads, &mut sink);
        assert!(res.field_completed);
    }

    #[test]
    fn machine_memory_accessors_memcard_gpu_auto_and_reset_unload() {
        let mut machine = Machine::new(PowerOn::default(), VideoStandard::Ntsc, DspMode::Lle);
        machine.init_gpu(GpuMode::Automatic, GxRenderConfig::default(), None).expect("auto GPU");
        machine.init_gpu(GpuMode::Software, GxRenderConfig::default(), None).expect("sw GPU");
        assert!(!machine.using_vulkan());

        machine.write_mem1(0x8000_4000, &[0xDE, 0xAD, 0xBE, 0xEF]);
        let mut out = [0u8; 4];
        machine.read_mem1(0x0000_4000, &mut out);
        assert_eq!(out, [0xDE, 0xAD, 0xBE, 0xEF]);

        machine.write_aram(0x100, &[1, 2, 3, 4]);
        machine.read_aram(0x100, &mut out);
        assert_eq!(out, [1, 2, 3, 4]);

        assert_eq!(machine.card_generation(0), 0);
        assert!(machine.memcard(0).data().is_none());
        machine.insert_formatted_memcard(0);
        assert_eq!(
            machine.memcard(0).data().expect("slot A card inserted").len(),
            gc_types::map::MEMCARD_16MB_BYTES
        );

        let _ = machine.load_bytes(build_mini_dol()).expect("load DOL");
        assert!(machine.identity.is_some());
        assert!(machine.reset(PowerOn::default()).expect("reset").is_some());
        machine.unload();
        assert!(machine.identity.is_none());
        assert!(machine.disc.is_none());
    }

    #[test]
    fn memcard_mount_syncs_sram_flash_id_and_survives_reset() {
        let mut machine = Machine::new(PowerOn::default(), VideoStandard::Ntsc, DspMode::Hle);
        let default_sram = machine.ipl.sram.raw;
        machine.insert_formatted_memcard(0);
        let after_mount = machine.ipl.sram.raw;
        assert_ne!(after_mount, default_sram, "mounting Slot A must sync SRAM flash_id");

        // Resetting hardware rebuilds IPL SRAM and must re-sync the mounted Slot A flash_id.
        let _ = machine.reset(PowerOn::default()).expect("reset");
        assert_eq!(machine.ipl.sram.raw, after_mount);
    }

    #[test]
    fn pi_fifo_reset_preserves_cp_vcd_resets_wgp_and_pe_irqs_are_deferred() {
        let mut machine = Machine::new(PowerOn::default(), VideoStandard::Ntsc, DspMode::Hle);
        let _ = machine.load_bytes(build_mini_dol()).expect("DOL boot");

        // Seed CP VCD/array state and partial WGP buffer, then write PI_FIFO_RESET.
        machine.gx.gx_state_mut().cp.vcd_lo = 0x0000_0200;
        machine.gx.gx_state_mut().cp.array_bases[0] = 0x0012_3400;
        machine.cpu.write8(
            &mut CoreBus {
                bus: &mut machine.bus,
                di: &mut machine.di,
                disc: &mut machine.disc,
                dsp: &mut machine.dsp,
                dsp_jit: None,
                gx: &mut machine.gx,
                ipl: &mut machine.ipl,
                gx_sink: None,
                dma_dirty: &mut machine.dma_dirty,
                pe_token_ready_at: &mut machine.pe_token_ready_at,
                pe_finish_ready_at: &mut machine.pe_finish_ready_at,
                wgp_reset_requested: false,
                profile: None,
                field_ready: false,
                last_field_even: false,
            },
            0xCC00_8000,
            0x00,
        );
        assert_eq!(machine.cpu.wgp_buffered_bytes(), 1);

        machine.with_bridge(|b| {
            b.write32(0xCC00_3018, 1, 100);
        });
        assert_eq!(machine.gx.gx_state().cp.vcd_lo, 0x0000_0200);
        assert_eq!(machine.gx.gx_state().cp.array_bases[0], 0x0012_3400);
        assert_eq!(machine.gx.gx_state().cp.ctrl, gc_gx::cp::ctrl_bits::GP_LINK_ENABLE);
        assert_eq!(machine.cpu.wgp_buffered_bytes(), 0);

        // Enable PE_FINISH IRQ and submit BP SETDRAWDONE (0x45) via WGP at cycle 1_000.
        machine.with_bridge(|b| {
            b.write32(0xCC00_3004, gc_types::PiIrq::PE_FINISH, 1_000);
            b.write16(0xCC00_100A, gc_gx::pe::pe_ctrl_bits::FINISH_ENABLE, 1_000);
            let mut burst = [0u8; 32];
            burst[0] = gc_gx::opcode::LOAD_BP_REG;
            burst[1] = 0x45; // BPMEM_SETDRAWDONE (low byte 0x02 triggers PE_FINISH)
            burst[4] = 0x02;
            b.write_gather_pipe(&burst, 1_000);
            // Must NOT assert synchronously at 0-cycle delay!
            assert!(!b.external_irq_pending());
            assert!(b.next_event() <= 1_000 + bridge::PE_IRQ_DELAY_CYCLES);
            // Advancing past PE_IRQ_DELAY_CYCLES delivers PE_FINISH cleanly.
            b.catch_up(1_000 + bridge::PE_IRQ_DELAY_CYCLES);
            assert!(b.external_irq_pending());
        });
    }

    #[test]
    fn pe_bbox_read_clears_bbox_active_and_write8_updates_efb_and_vi() {
        let mut machine = Machine::new(PowerOn::default(), VideoStandard::Ntsc, DspMode::Hle);
        machine.gx.gx_state_mut().pe.bbox_active = true;
        machine.gx.gx_state_mut().pe.bbox = [10, 200, 20, 300];

        machine.with_bridge(|b| {
            assert_eq!(b.read16(0xCC00_1010, 0).0, 10);
            assert!(!b.gx.gx_state().pe.bbox_active);

            // 8-bit EFB write updates the targeted byte of pixel (0, 0).
            b.write32(0xC800_0000, 0x0011_2233, 0);
            b.write8(0xC800_0001, 0xAA, 0);
            assert_eq!(b.read32(0xC800_0000, 0).0 & 0x00FF_FFFF, 0x00AA_2233);

            // 8-bit SI_IO_BUFFER write updates byte cleanly.
            b.write8(0xCC00_6481, 0x7E, 0);
            assert_eq!(b.bus.si.io_buffer[1], 0x7E);
        });
    }

    #[test]
    fn write_gather_pipe_bulk_wraps_mem1_fifo_and_drains_once() {
        let mut machine = Machine::new(PowerOn::default(), VideoStandard::Ntsc, DspMode::Hle);
        let _ = machine.load_bytes(build_mini_dol()).expect("DOL boot");
        let mut sink = gc_gx::RecordingSink::default();

        // Configure a 128-byte MEM1 GP FIFO ring (0x0010_0000..=0x0010_0060) starting at 0x0010_0040
        // so a 96-byte (3-burst) bulk write wraps cleanly across fifo_end back to fifo_base.
        let mut prof = FrameProfile::default();
        {
            use gc_types::Bus;
            let mut bridge = CoreBus {
                bus: &mut machine.bus,
                di: &mut machine.di,
                disc: &mut machine.disc,
                dsp: &mut machine.dsp,
                dsp_jit: None,
                gx: &mut machine.gx,
                ipl: &mut machine.ipl,
                gx_sink: Some(&mut sink),
                dma_dirty: &mut machine.dma_dirty,
                pe_token_ready_at: &mut machine.pe_token_ready_at,
                pe_finish_ready_at: &mut machine.pe_finish_ready_at,
                wgp_reset_requested: false,
                profile: Some(&mut prof),
                field_ready: false,
                last_field_even: false,
            };
            bridge.bus.pi.fifo_base = 0x0010_0000;
            bridge.bus.pi.fifo_end = 0x0010_0060;
            bridge.bus.pi.fifo_wptr = 0x0010_0040;
            {
                let cp = &mut bridge.gx.gx_state_mut().cp;
                cp.fifo_base = 0x0010_0000;
                cp.fifo_end = 0x0010_0060;
                cp.fifo_read_ptr = 0x0010_0040;
                cp.fifo_write_ptr = 0x0010_0040;
                cp.fifo_rw_distance = 0;
                cp.ctrl =
                    gc_gx::cp::ctrl_bits::GP_READ_ENABLE | gc_gx::cp::ctrl_bits::GP_LINK_ENABLE;
            }

            let mut bulk = [0u8; 96];
            bulk[0] = gc_gx::opcode::LOAD_CP_REG;
            bulk[1] = 0x50;
            bulk[2..6].copy_from_slice(&0x0000_0200u32.to_be_bytes());
            bulk[6] = gc_gx::opcode::LOAD_CP_REG;
            bulk[7] = 0x70;
            bulk[8..12].copy_from_slice(&0x0000_0009u32.to_be_bytes());
            bulk[12] = 0xB8;
            bulk[13..15].copy_from_slice(&1u16.to_be_bytes());
            bulk[15..19].copy_from_slice(&4.0f32.to_be_bytes());
            bulk[19..23].copy_from_slice(&5.0f32.to_be_bytes());
            bulk[23..27].copy_from_slice(&6.0f32.to_be_bytes());
            bridge.write_gather_pipe_bulk(&bulk, 100);
        }

        assert_eq!(prof.wgp_bursts, 3);
        assert_eq!(prof.gx_fifo_drains, 1, "bulk WGP should drain GP FIFO once");
        assert_eq!(machine.bus.pi.fifo_wptr, 0x2010_0020);
        assert_eq!(sink.draws.len(), 1);
        assert_eq!(sink.draws[0].vertices[0].position, [4.0, 5.0, 6.0]);
    }

    #[test]
    fn machine_dsp_jit_matches_lle_interpreter_and_preserves_gcem_shape() {
        let dol = build_mini_dol();
        let pads = [PadInput::connected(); 4];

        let mut jit_m = Machine::new(PowerOn::default(), VideoStandard::Ntsc, DspMode::Lle);
        jit_m.set_cpu_mode(CpuMode::Jit);
        let _ = jit_m.load_bytes(dol.clone()).expect("DOL boot (JIT + DSP JIT)");

        let mut ref_m = Machine::new(PowerOn::default(), VideoStandard::Ntsc, DspMode::Lle);
        ref_m.set_cpu_mode(CpuMode::Interpreter);
        let _ = ref_m.load_bytes(dol).expect("DOL boot (Interp + DSP LLE)");

        // Unhalt DSP LLE via DSP_CONTROL write (clear halt bit 2, keep reset clear) on both.
        jit_m.with_bridge(|b| {
            use gc_types::Bus;
            b.write16(0xCC00_500A, 0x0000, 0);
        });
        ref_m.with_bridge(|b| {
            use gc_types::Bus;
            b.write16(0xCC00_500A, 0x0000, 0);
        });

        let _ = jit_m.step_frame(&pads);
        let _ = ref_m.step_frame(&pads);

        if jit_m.dsp_jit.is_native() {
            assert!(
                jit_m.dsp_jit_stats().compiled_blocks > 0,
                "DSP JIT should compile free_dsp_rom blocks on x86_64"
            );
        }
        assert_eq!(jit_m.dsp.lle.pc, ref_m.dsp.lle.pc);
        assert_eq!(jit_m.dsp.lle.step_counter, ref_m.dsp.lle.step_counter);
        assert_eq!(jit_m.dsp.lle.ac, ref_m.dsp.lle.ac);
        assert_eq!(jit_m.dsp.lle.sr, ref_m.dsp.lle.sr);
        jit_m.compare_against(&ref_m).expect("JIT + DSP JIT must match interpreter bit-for-bit");

        let mut probe = StateIo::probe();
        jit_m.state(&mut probe);
        assert_eq!(probe.shape_hash(), GCEM_V1_SHAPE_HASH);
    }
}
