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
use std::sync::Arc;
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
pub use gc_dvd::{DiscFormat, ReadAt, identify_bytes, identify_path, identify_stream};
#[cfg(target_os = "android")]
pub use gc_gx_vk::AhbFrame;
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

    /// Computes active VI scanout target `(xfb_addr, width, height, line_stride)`
    /// for multi-band / partial Vulkan XFB stitching (Dolphin `StitchXFBCopy`).
    #[must_use]
    fn vi_xfb_target(&self) -> (u32, u32, u32, u32) {
        let addr = self.bus.vi.xfb_address_top();
        if addr == 0 {
            return (0, 0, 0, 0);
        }
        let wpl = u32::from((self.bus.vi.picture_config >> 8) & 0x7F);
        let width = (wpl * 16).min(640);
        let field_height = u32::from((self.bus.vi.vertical_timing >> 4) & 0x3FF);
        let non_interlaced = self.bus.vi.is_non_interlaced();
        let height =
            if non_interlaced { field_height } else { field_height.saturating_mul(2) }.min(528);
        if width == 0 || height == 0 {
            return (0, 0, 0, 0);
        }
        let raw_stride = u32::from(self.bus.vi.picture_config & 0xFF) * 32;
        let line_stride = if !non_interlaced && raw_stride >= width * 4 {
            raw_stride / 2
        } else if raw_stride > 0 {
            raw_stride
        } else {
            width * 2
        };
        (addr, width, height, line_stride)
    }

    fn sync_vulkan_vi_target(&mut self) {
        let (addr, width, height, stride) = self.vi_xfb_target();
        let odd_field = !self.last_field_even;
        if let Some(vk) = self.gx.as_vulkan_mut() {
            vk.set_vi_xfb_target(addr, width, height, stride);
            vk.set_odd_field(odd_field);
        }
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
        self.sync_vulkan_vi_target();
        let (w, h) = self.active_display_dims();
        if let Some(vk) = self.gx.as_vulkan_mut() {
            vk.present_shared(w, h, released_ids)
        } else {
            Ok(None)
        }
    }

    /// Reclaims unpresented Unix `Screen::share` slots dropped before OpenGL presented them
    /// (preventing Vulkan semaphore deadlocks when discarding pending frames on savestate load).
    #[cfg(unix)]
    pub fn discard_shared_vulkan(&mut self, ids: Vec<u32>) {
        if let Some(vk) = self.gx.as_vulkan_mut() {
            vk.discard_shared_slots(ids);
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
        self.sync_vulkan_vi_target();
        let (w, h) = self.active_display_dims();
        if let Some(vk) = self.gx.as_vulkan_mut() {
            vk.present_dmabuf(w, h, released_ids)
        } else {
            Ok(None)
        }
    }

    /// Returns true when the active Vulkan backend supports zero-copy Android
    /// `AHardwareBuffer` + `SYNC_FD` presentation (`AhbRing`).
    #[must_use]
    pub fn supports_android_ahb_vulkan(&self) -> bool {
        self.gx.as_vulkan().is_some_and(gc_gx_vk::VulkanGxBackend::supports_android_ahb)
    }

    /// Presents the latest Vulkan frame into an exported Android `AHardwareBuffer` ring slot
    /// with explicit `SYNC_FD` ready/release fencing for zero-copy `HardwarePicture` display.
    ///
    /// # Errors
    /// Returns an error if AHB export or `SYNC_FD` synchronization fails.
    #[cfg(target_os = "android")]
    pub fn present_android_ahb_vulkan(
        &mut self,
        released: Vec<(u32, Option<std::os::fd::OwnedFd>)>,
    ) -> Result<Option<AhbFrame>, String> {
        self.sync_vulkan_vi_target();
        let (w, h) = self.active_display_dims();
        if let Some(vk) = self.gx.as_vulkan_mut() {
            vk.present_android_ahb(w, h, released)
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
        self.bus.exi.insert_memcard(
            idx,
            MemoryCard::new_formatted_16mb(
                shift_jis,
                0,
                lang,
                u64::from(self.power_on.rtc_gc_secs),
            ),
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
        self.bus.exi.channels[idx].csr |= gc_bus::exi::csr::EXTINT;
        self.sync_memcard_flash_id(idx);
        Ok(())
    }

    /// Ejects the memory card in Slot A (`0`) or Slot B (`1`).
    pub fn eject_memcard(&mut self, slot: usize) {
        self.bus.exi.remove_memcard(slot.min(1));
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
    /// Routes through `forge_disc::opened::open_at`, so local files, Android
    /// Storage Access Framework descriptors, and remote / `forge-c` streaming
    /// sources all open once with bounded LRU block caching and read-ahead.
    ///
    /// # Errors
    /// Returns [`BootError`] if opening, parsing, or booting the image fails.
    pub fn load_path(&mut self, path: &Path) -> Result<BootSummary, BootError> {
        let mut image = DiscImage::open(path)?;
        let fallback_title = path.file_stem().and_then(|s| s.to_str());
        let identity = image.identify(fallback_title)?;
        self.load_image(image, identity)
    }

    /// Opens and boots a GameCube disc image or executable from a random-access
    /// streaming [`ReadAt`] source without buffering the full disc in memory.
    ///
    /// # Errors
    /// Returns [`BootError`] if opening, parsing, or booting the stream fails.
    pub fn load_stream(&mut self, source: Arc<dyn ReadAt>) -> Result<BootSummary, BootError> {
        let mut image = DiscImage::open_stream(source)?;
        let identity = image.identify(None)?;
        self.load_image(image, identity)
    }

    /// Opens and boots a GameCube disc image or executable from an in-memory buffer.
    ///
    /// # Errors
    /// Returns [`BootError`] if parsing or booting the image fails.
    pub fn load_bytes(&mut self, bytes: Vec<u8>) -> Result<BootSummary, BootError> {
        let mut image = DiscImage::from_bytes(bytes)?;
        let identity = image.identify(None)?;
        self.load_image(image, identity)
    }

    /// Performs a hot multi-disc swap while the console is powered on, asserting
    /// DI lid cover interrupt (`CVRINT`) and requiring `ReadDiscID` matching hardware.
    ///
    /// # Errors
    /// Returns [`BootError`] if `path` cannot be opened or is not an optical disc image.
    pub fn swap_disc_path(&mut self, path: &Path) -> Result<DiscIdentity, BootError> {
        let mut image = DiscImage::open(path)?;
        let fallback_title = path.file_stem().and_then(|s| s.to_str());
        let identity = image.identify(fallback_title)?;
        self.swap_disc_image(image, identity)
    }

    /// Performs a hot multi-disc swap from a random-access streaming [`ReadAt`]
    /// source while the console is powered on.
    ///
    /// # Errors
    /// Returns [`BootError`] if `source` cannot be opened or is not an optical disc image.
    pub fn swap_disc_stream(&mut self, source: Arc<dyn ReadAt>) -> Result<DiscIdentity, BootError> {
        let mut image = DiscImage::open_stream(source)?;
        let identity = image.identify(None)?;
        self.swap_disc_image(image, identity)
    }

    fn swap_disc_image(
        &mut self,
        mut image: DiscImage,
        identity: DiscIdentity,
    ) -> Result<DiscIdentity, BootError> {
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
        self.sync_vulkan_vi_target();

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

                if !bridge.dma_dirty.is_empty() {
                    for (phys, len) in bridge.dma_dirty.drain(..) {
                        self.cpu.invalidate_icache_range(phys, len);
                        if use_jit {
                            self.jit.invalidate_range(phys, len);
                        }
                    }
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
        // - When Vulkan is active and has presented an XFB via GX, read out the async GPU
        //   RGBA framebuffer directly at all scales (1x..=8x) without YUV422 round-trips.
        // - Otherwise scan out the VI XFB from MEM1 (SoftwareGx or CPU-written MEM1 XFBs).
        let scan_t0 = if prof_on { Some(Instant::now()) } else { None };
        let (w, h) = if skip_cpu_scanout {
            self.sync_vulkan_vi_target();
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

    /// Populates [`Self::framebuffer`] from the active backend (async Vulkan GPU readback
    /// at all scales `1x..=8x` once GX has presented an XFB, or VI MEM1 YUV422 scanout).
    pub fn refresh_active_framebuffer(&mut self) -> (u32, u32) {
        self.sync_vulkan_vi_target();
        let (w, h) =
            if self.gx.is_vulkan() && self.bus.vi.xfb_top != 0 && self.gx.has_presented_xfb() {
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
            // Keep `cpu.locked_l1` and the fastmem arena's Region 1 view in sync without
            // changing the `CPU0` or `BUS0` savestate shape hashes.
            if !io.loading()
                && let Some(l1) = self.bus.mem.fastmem_locked_l1()
            {
                self.cpu.locked_l1.copy_from_slice(l1);
            }
            self.cpu.state(io);
            if io.loading()
                && let Some(l1) = self.bus.mem.fastmem_locked_l1_mut()
            {
                l1.copy_from_slice(&*self.cpu.locked_l1);
            }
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
        assert_eq!(machine.dsp.mode, DspMode::Hle);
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

    struct SliceReadAt(Vec<u8>);

    impl ReadAt for SliceReadAt {
        fn size(&self) -> u64 {
            self.0.len() as u64
        }

        fn read_at(&self, offset: u64, bytes: &mut [u8]) -> std::io::Result<()> {
            let start = usize::try_from(offset).map_err(std::io::Error::other)?;
            let end = start.checked_add(bytes.len()).ok_or(std::io::ErrorKind::UnexpectedEof)?;
            let slice = self.0.get(start..end).ok_or(std::io::ErrorKind::UnexpectedEof)?;
            bytes.copy_from_slice(slice);
            Ok(())
        }
    }

    /// Builds a self-contained bootable GameCube ISO containing a real 32-bit BE PPC
    /// Apploader at `0x2440` that loads our `build_mini_dol()` text section via `app_main`
    /// into MEM1 `0x8000_3100` and returns `0x8000_3100` from `app_close`.
    fn build_bootable_synthetic_iso(game_id: &[u8; 6]) -> Vec<u8> {
        let mut iso = vec![0u8; 0x20000];
        iso[0x00..0x06].copy_from_slice(game_id);
        iso[0x1C..0x20].copy_from_slice(&gc_dvd::GC_DISC_MAGIC.to_be_bytes());
        let title = b"Stream Boot Test\0";
        iso[0x20..0x20 + title.len()].copy_from_slice(title);
        iso[0x420..0x424].copy_from_slice(&0x0000_4000u32.to_be_bytes());
        iso[0x444..0x448].copy_from_slice(&0x0180_0000u32.to_be_bytes()); // 24 MiB
        iso[0x458..0x45C].copy_from_slice(&1u32.to_be_bytes()); // NTSC-U

        // Apploader header at 0x2440 -> loaded at 0x8120_0000, entry 0x8120_0000.
        iso[0x2440..0x244A].copy_from_slice(b"2003/04/17");
        iso[0x2450..0x2454].copy_from_slice(&0x8120_0000u32.to_be_bytes());
        iso[0x2454..0x2458].copy_from_slice(&0x0000_0100u32.to_be_bytes()); // code size
        iso[0x2458..0x245C].copy_from_slice(&0x0000_0000u32.to_be_bytes());

        // Apploader PPC code loaded at 0x8120_0000 (file offset 0x2460):
        //   0x00..0x24: app_entry(r3=&init, r4=&main, r5=&close)
        //   0x28:       app_init()
        //   0x2C..0x74: app_main(r3=&dst, r4=&len, r5=&off)
        //   0x78..0x80: app_close() -> 0x8000_3100
        //   0x88:       static u32 done_flag (initially 0)
        let app: &[(usize, u32)] = &[
            // app_entry @ 0x00:
            (0x00, 0x3CC0_8120),
            (0x04, 0x60C6_0028), // app_init = 0x8120_0028
            (0x08, 0x90C3_0000),
            (0x0C, 0x3CC0_8120),
            (0x10, 0x60C6_002C), // app_main = 0x8120_002C
            (0x14, 0x90C4_0000),
            (0x18, 0x3CC0_8120),
            (0x1C, 0x60C6_0078), // app_close = 0x8120_0078
            (0x20, 0x90C5_0000),
            (0x24, 0x4E80_0020),
            // app_init @ 0x28:
            (0x28, 0x4E80_0020),
            // app_main @ 0x2C:
            (0x2C, 0x3CE0_8120), // lis r7, 0x8120
            (0x30, 0x80C7_0088), // lwz r6, 0x88(r7)
            (0x34, 0x2C06_0000), // cmpwi r6, 0
            (0x38, 0x4082_0030), // bne +0x30 (-> 0x68)
            (0x3C, 0x38C0_0001), // li r6, 1
            (0x40, 0x90C7_0088), // stw r6, 0x88(r7)
            (0x44, 0x3CC0_8000), // lis r6, 0x8000
            (0x48, 0x60C6_3100), // ori r6, r6, 0x3100 (dst)
            (0x4C, 0x90C3_0000), // stw r6, 0(r3)
            (0x50, 0x38C0_0020), // li r6, 0x20 (len)
            (0x54, 0x90C4_0000), // stw r6, 0(r4)
            (0x58, 0x38C0_4100), // li r6, 0x4100 (dvd_offset)
            (0x5C, 0x90C5_0000), // stw r6, 0(r5)
            (0x60, 0x3860_0001), // li r3, 1 (more)
            (0x64, 0x4E80_0020), // blr
            // done branch @ 0x68:
            (0x68, 0x38C0_0000), // li r6, 0
            (0x6C, 0x90C4_0000), // stw r6, 0(r4)
            (0x70, 0x3860_0000), // li r3, 0 (finished)
            (0x74, 0x4E80_0020), // blr
            // app_close @ 0x78:
            (0x78, 0x3C60_8000), // lis r3, 0x8000
            (0x7C, 0x6063_3100), // ori r3, r3, 0x3100
            (0x80, 0x4E80_0020), // blr
        ];
        for &(off, word) in app {
            iso[0x2460 + off..0x2460 + off + 4].copy_from_slice(&word.to_be_bytes());
        }

        // Put `build_mini_dol()` at 0x4000 (code payload sits at 0x4100) + marker at 0x10000.
        let dol = build_mini_dol();
        iso[0x4000..0x4000 + dol.len()].copy_from_slice(&dol);
        iso[0x10000..0x10020].copy_from_slice(b"GCEMU-STREAMING-DISC-DMA-OK!0123");
        iso
    }

    fn compress_iso_to_rvz(iso: &[u8]) -> Vec<u8> {
        use sha1::{Digest, Sha1};
        let sha1 = |d: &[u8]| -> [u8; 20] {
            let mut h = Sha1::new();
            h.update(d);
            h.finalize().into()
        };
        let chunk_size: u32 = 0x8000;
        let num_groups = iso.len().div_ceil(chunk_size as usize) as u32;

        let mut raw_table = Vec::new();
        raw_table.extend_from_slice(&0x80u64.to_be_bytes());
        raw_table.extend_from_slice(&((iso.len() as u64) - 0x80).to_be_bytes());
        raw_table.extend_from_slice(&0u32.to_be_bytes());
        raw_table.extend_from_slice(&num_groups.to_be_bytes());
        let raw_comp = ruzstd::encoding::compress_to_vec(
            raw_table.as_slice(),
            ruzstd::encoding::CompressionLevel::Fastest,
        );

        let mut out = vec![0u8; 0x48 + 0xDC];
        let raw_off = out.len() as u64;
        out.extend_from_slice(&raw_comp);
        while !out.len().is_multiple_of(4) {
            out.push(0);
        }

        let mut group_table = Vec::new();
        for g in 0..num_groups as usize {
            while !out.len().is_multiple_of(4) {
                out.push(0);
            }
            let start = g * chunk_size as usize;
            let end = (start + chunk_size as usize).min(iso.len());
            let comp = ruzstd::encoding::compress_to_vec(
                &iso[start..end],
                ruzstd::encoding::CompressionLevel::Fastest,
            );
            let off_div4 = (out.len() as u32) >> 2;
            let size_field = (comp.len() as u32) | 0x8000_0000;
            group_table.extend_from_slice(&off_div4.to_be_bytes());
            group_table.extend_from_slice(&size_field.to_be_bytes());
            group_table.extend_from_slice(&0u32.to_be_bytes());
            out.extend_from_slice(&comp);
        }
        while !out.len().is_multiple_of(4) {
            out.push(0);
        }
        let group_off = out.len() as u64;
        let group_comp = ruzstd::encoding::compress_to_vec(
            group_table.as_slice(),
            ruzstd::encoding::CompressionLevel::Fastest,
        );
        out.extend_from_slice(&group_comp);
        let total_size = out.len() as u64;

        let mut h2 = [0u8; 0xDC];
        h2[0x00..0x04].copy_from_slice(&1u32.to_be_bytes());
        h2[0x04..0x08].copy_from_slice(&5u32.to_be_bytes()); // Zstd
        h2[0x08..0x0C].copy_from_slice(&3i32.to_be_bytes());
        h2[0x0C..0x10].copy_from_slice(&chunk_size.to_be_bytes());
        h2[0x10..0x90].copy_from_slice(&iso[0..0x80]);
        h2[0x90..0x94].copy_from_slice(&0u32.to_be_bytes());
        h2[0x94..0x98].copy_from_slice(&48u32.to_be_bytes());
        h2[0x98..0xA0].copy_from_slice(&0x124u64.to_be_bytes());
        h2[0xA0..0xB4].copy_from_slice(&sha1(&[]));
        h2[0xB4..0xB8].copy_from_slice(&1u32.to_be_bytes());
        h2[0xB8..0xC0].copy_from_slice(&raw_off.to_be_bytes());
        h2[0xC0..0xC4].copy_from_slice(&(raw_comp.len() as u32).to_be_bytes());
        h2[0xC4..0xC8].copy_from_slice(&num_groups.to_be_bytes());
        h2[0xC8..0xD0].copy_from_slice(&group_off.to_be_bytes());
        h2[0xD0..0xD4].copy_from_slice(&(group_comp.len() as u32).to_be_bytes());
        h2[0xD4] = 0;

        let mut h1 = [0u8; 0x48];
        h1[0x00..0x04].copy_from_slice(&gc_dvd::RVZ_MAGIC);
        h1[0x04..0x08].copy_from_slice(&0x0100_0000u32.to_be_bytes());
        h1[0x08..0x0C].copy_from_slice(&0x0003_0000u32.to_be_bytes());
        h1[0x0C..0x10].copy_from_slice(&(0xDCu32).to_be_bytes());
        h1[0x10..0x24].copy_from_slice(&sha1(&h2));
        h1[0x24..0x2C].copy_from_slice(&(iso.len() as u64).to_be_bytes());
        h1[0x2C..0x34].copy_from_slice(&total_size.to_be_bytes());
        let h1_hash = sha1(&h1[0..0x34]);
        h1[0x34..0x48].copy_from_slice(&h1_hash);

        out[0..0x48].copy_from_slice(&h1);
        out[0x48..0x48 + 0xDC].copy_from_slice(&h2);
        out
    }

    #[test]
    fn machine_load_stream_and_provide_sources_boot_dol_iso_rvz_and_swap() {
        let pads = [PadInput::connected(); 4];

        // 1. Boot standalone `.dol` via `Machine::load_stream`.
        let mut dol_m = Machine::new(PowerOn::default(), VideoStandard::Ntsc, DspMode::Hle);
        dol_m.set_cpu_mode(CpuMode::Interpreter);
        let dol_src: Arc<dyn ReadAt> = Arc::new(SliceReadAt(build_mini_dol()));
        let dol_boot = dol_m.load_stream(dol_src).expect("boot streamed DOL");
        assert_eq!(dol_boot.entry_pc, 0x8000_3100);
        let _ = dol_m.step_frame(&pads);
        assert!(dol_m.cpu.gpr[3] > 0);

        // 2. Boot a real synthetic GameCube Zstd-compressed RVZ disc via `Machine::load_stream`
        //    (runs the PPC Apploader, loads code from the streamed RVZ into MEM1, steps frame,
        //    performs DI DVD DMA read from the streamed RVZ, and hot-swaps to disc 2 via stream).
        let iso_disc1 = build_bootable_synthetic_iso(b"GSTR01");
        let rvz_disc1 = compress_iso_to_rvz(&iso_disc1);
        let iso_disc2 = build_bootable_synthetic_iso(b"GSTR02");

        let mut rvz_m = Machine::new(PowerOn::default(), VideoStandard::Ntsc, DspMode::Hle);
        rvz_m.set_cpu_mode(CpuMode::Interpreter);
        rvz_m.set_disc_speed(DiscSpeed::Fast);
        let rvz_boot =
            rvz_m.load_stream(Arc::new(SliceReadAt(rvz_disc1.clone()))).expect("boot streamed RVZ");
        assert_eq!(rvz_boot.entry_pc, 0x8000_3100);
        assert_eq!(rvz_boot.apploader_reads, 1);
        assert_eq!(rvz_boot.apploader_bytes, 0x20);
        assert_eq!(rvz_m.identity.as_ref().unwrap().id, "GSTR01");
        assert_eq!(rvz_m.identity.as_ref().unwrap().format, DiscFormat::Rvz);

        let frame = rvz_m.step_frame(&pads);
        assert!(frame.field_completed);
        assert!(rvz_m.cpu.gpr[3] > 0, "Apploader-loaded streamed game code must execute");

        // Issue DI ReadDiscID (0xA800_0040) then DI Read (0xA800_0000) of 0x20 bytes at 0x10000.
        let now = rvz_m.cpu.cycles;
        rvz_m.with_bridge(|b| {
            use gc_types::Bus;
            // ReadDiscID -> MEM1 0x0001_0000
            b.write32(0xCC00_6008, 0xA800_0040, now);
            b.write32(0xCC00_600C, 0, now);
            b.write32(0xCC00_6010, 0x20, now);
            b.write32(0xCC00_6014, 0x0001_0000, now);
            b.write32(0xCC00_6018, 0x20, now);
            b.write32(0xCC00_601C, 0x03, now);
            // Fast DI speed mode enforces a 300 us (145,800-cycle) minimum command latency.
            b.catch_up(now + 200_000);

            // Read 0x20 bytes from disc offset 0x10000 -> MEM1 0x0002_0000
            let t2 = now + 201_000;
            b.write32(0xCC00_6008, 0xA800_0000, t2);
            b.write32(0xCC00_600C, 0x10000 >> 2, t2);
            b.write32(0xCC00_6010, 0x20, t2);
            b.write32(0xCC00_6014, 0x0002_0000, t2);
            b.write32(0xCC00_6018, 0x20, t2);
            b.write32(0xCC00_601C, 0x03, t2);
            b.catch_up(t2 + 200_000);
        });
        let mut dma_out = [0u8; 32];
        rvz_m.read_mem1(0x8002_0000, &mut dma_out);
        assert_eq!(&dma_out, b"GCEMU-STREAMING-DISC-DMA-OK!0123");

        // Hot multi-disc swap via `Machine::swap_disc_stream`.
        let swapped =
            rvz_m.swap_disc_stream(Arc::new(SliceReadAt(iso_disc2))).expect("swap_disc_stream");
        assert_eq!(swapped.id, "GSTR02");
        assert_eq!(swapped.format, DiscFormat::Iso);

        // 3. Boot the compressed RVZ via `Machine::load_path` backed by
        //    `forge_disc::opened::provide_sources` (exactly how `forge-c` `FilesC` works!).
        let root = Path::new("/virtual/gc-core-stream-test");
        let rvz_arc: Arc<dyn ReadAt> = Arc::new(SliceReadAt(rvz_disc1));
        let rvz_cb = Arc::clone(&rvz_arc);
        let opener: forge_disc::opened::SourceOpener = Arc::new(move |p| {
            if p.file_name().and_then(|n| n.to_str()) == Some("streamed.rvz") {
                Ok(rvz_cb.clone())
            } else {
                Err(std::io::ErrorKind::NotFound.into())
            }
        });
        forge_disc::opened::provide_sources(root, opener.clone());

        let mut path_m = Machine::new(PowerOn::default(), VideoStandard::Ntsc, DspMode::Hle);
        path_m.set_cpu_mode(CpuMode::Interpreter);
        let summary =
            path_m.load_path(&root.join("streamed.rvz")).expect("load_path via provide_sources");
        assert_eq!(summary.entry_pc, 0x8000_3100);
        assert_eq!(path_m.identity.as_ref().unwrap().id, "GSTR01");
        let _ = path_m.step_frame(&pads);
        assert!(path_m.cpu.gpr[3] > 0);

        forge_disc::opened::withdraw_sources(root, &opener);
    }

    #[test]
    fn gx_redirect_write_gather_pipe_streams_to_mem1_without_corrupting_gp_fifo() {
        let mut machine = Machine::new(PowerOn::default(), VideoStandard::Ntsc, DspMode::Hle);
        let payload: Vec<u8> = (0..64u8).map(|i| 0xA0u8.wrapping_add(i)).collect();
        let target_phys = 0x0012_3400u32;

        machine.with_bridge(|b| {
            use gc_types::Bus;
            // Match Nintendo SDK `GXRedirectWriteGatherPipe(ptr)`:
            // unlink CP, set PI_FIFO_BASE=0, PI_FIFO_END=0x0400_0000 (masks to 0), PI_FIFO_WPTR=ptr.
            b.write16(0xCC00_0002, 0x0001, 0); // GP_READ_ENABLE=1, GP_LINK_ENABLE=0
            b.write32(0xCC00_300C, 0x0000_0000, 0); // PI_FIFO_BASE
            b.write32(0xCC00_3010, 0x0400_0000, 0); // PI_FIFO_END (masks to 0)
            b.write32(0xCC00_3014, target_phys, 0); // PI_FIFO_WPTR

            let burst0: [u8; 32] = payload[0..32].try_into().unwrap();
            b.write_gather_pipe(&burst0, 10);
            b.write_gather_pipe_bulk(&payload[32..64], 20);
        });

        let mut got = [0u8; 64];
        machine.read_mem1(target_phys, &mut got);
        assert_eq!(&got[..], &payload[..], "redirected WGP bursts must land in MEM1");
        assert_eq!(machine.bus.pi.fifo_wptr & 0x03FF_FFE0, target_phys + 64);
        assert!(
            machine.gx.gx_state().fifo.unread().is_empty(),
            "redirected WGP bursts must not pollute GX FifoBuffer"
        );
    }
}
