//! Top-level Nintendo GameCube [`Machine`] coordinator (M6/M7).
//!
//! `gc-core` is a pure Rust emulation library with zero windowing, audio-device,
//! gamepad-driver, or front-end dependencies (`#![forbid(unsafe_code)]`).
//!
//! It wires together:
//! - [`gc_cpu::Gekko`] (IBM Gekko PowerPC 750CXe interpreter)
//! - [`gc_bus::SystemBus`] (486 MHz `Deadline` scheduler, 24 MiB MEM1, 16 MiB
//!   ARAM, PI, MI, VI, SI + 4-port GC controllers, EXI + Slot A/B 16 MiB Memory Cards)
//! - [`gc_dvd::DvdInterface`] + [`gc_dvd::DiscImage`] (RVZ/WIA/ISO/CISO/GCZ/DOL/ELF)
//! - [`gc_dsp::Dsp`] (Macronix DSP LLE with `free_dsp_rom` default + optional HLE,
//!   ARAM/Audio DMA, Audio Interface)
//! - [`gc_gx::SoftwareGx`] (CP/XF/BP/TEV/PE frontend + 1x software renderer, with
//!   an optional external [`GxEventSink`] hook for `gc-gx-vk`)
//! - [`gc_ipl::ExiIplDevice`] + HLE BS2 / Apploader boot
#![forbid(unsafe_code)]

pub mod boot;
pub mod bridge;

use std::path::Path;

use forge_state::{StateIo, Stateful};
use gc_bus::{MemoryCard, SystemBus};
use gc_cpu::Gekko;
use gc_dsp::Dsp;
use gc_dvd::{DiscIdentity, DiscImage, DvdInterface};
use gc_gx::{GxEventSink, SoftwareGx};
use gc_ipl::ExiIplDevice;
use gc_types::map::{ARAM_SIZE, MEM1_SIZE};
use gc_types::{
    CpuMode, Cycle, DeinterlaceMode, DiscError, DiscSpeed, DspInterface, DspMode, GpuMode,
    GxBackend, GxRenderConfig, PadInput, PowerOn, RumbleCommand, VideoStandard,
};

pub use boot::{BootError, BootSummary};
pub use bridge::CoreBus;
pub use gc_dvd::{DiscFormat, identify_bytes, identify_path};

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
    /// Unified Flipper bus (MEM1, ARAM, scheduler, PI, MI, VI, SI, EXI, Memory Cards).
    pub bus: SystemBus,
    /// Flipper Drive Interface (`0x0C00_6000`).
    pub di: DvdInterface,
    /// Mounted optical disc or standalone executable (excluded from savestates).
    pub disc: Option<DiscImage>,
    /// Canonical identity of the currently loaded game/executable.
    pub identity: Option<DiscIdentity>,
    /// Macronix DSP + ARAM/Audio DMA + Audio Interface (`0x0C00_5000` / `0x0C00_6C00`).
    pub dsp: Dsp,
    /// Flipper GX frontend (CP/XF/BP/TEV/PE) and 1x reference software renderer.
    pub gx: SoftwareGx,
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
        let bus = SystemBus::new(power_on, video);
        let di = DvdInterface::new(DiscSpeed::Console);
        let dsp = Dsp::new(dsp_mode);
        let gx = SoftwareGx::new(GxRenderConfig::default());
        let ipl = ExiIplDevice::new(power_on, video);
        let mut machine = Self {
            power_on,
            cpu,
            bus,
            di,
            disc: None,
            identity: None,
            dsp,
            gx,
            ipl,
            cpu_mode: CpuMode::Automatic,
            gpu_mode: GpuMode::Automatic,
            video,
            deinterlace: DeinterlaceMode::default(),
            boot_summary: None,
            apploader_reports: Vec::new(),
            framebuffer_rgba: Vec::with_capacity(640 * 528 * 4),
            fb_width: 0,
            fb_height: 0,
            audio_samples: Vec::with_capacity(2048),
            last_field_even: false,
            frame_count: 0,
        };
        machine.with_bridge(|b| {
            b.sync_irqs();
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
            gx: &mut self.gx,
            ipl: &mut self.ipl,
            gx_sink: None,
            field_ready: false,
            last_field_even: self.last_field_even,
        };
        f(&mut bridge)
    }

    /// Selects the active CPU execution mode.
    pub fn set_cpu_mode(&mut self, mode: CpuMode) {
        self.cpu_mode = mode;
    }

    /// Selects the active GPU execution mode.
    pub fn set_gpu_mode(&mut self, mode: GpuMode) {
        self.gpu_mode = mode;
    }

    /// Updates the DSP execution mode (`DspMode::Lle` default or `DspMode::Hle`).
    pub fn set_dsp_mode(&mut self, mode: DspMode) {
        self.dsp.set_mode(mode);
    }

    /// Configures optical drive timing (`DiscSpeed::Console` or `DiscSpeed::Fast`).
    pub fn set_disc_speed(&mut self, speed: DiscSpeed) {
        self.di.speed = speed;
    }

    /// Updates GX renderer settings (scale, anisotropy, filter, FXAA, deinterlace).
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
    }

    /// Loads an existing 16 MiB raw memory card image into Slot A (`0`) or Slot B (`1`).
    ///
    /// # Errors
    /// Returns an error if `bytes.len() != MEMCARD_16MB_BYTES`.
    pub fn load_memcard_image(&mut self, slot: usize, bytes: Vec<u8>) -> Result<(), String> {
        self.bus.exi.memcards[slot.min(1)].load_image(bytes)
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

    /// Writes bytes into 24 MiB MEM1 at physical or virtual `0x8000_0000`/`0xC000_0000` address.
    pub fn write_mem1(&mut self, addr: u32, src: &[u8]) {
        let phys = (addr & 0x3FFF_FFFF) as usize;
        if phys >= MEM1_SIZE {
            return;
        }
        let avail = (MEM1_SIZE - phys).min(src.len());
        self.bus.mem.mem1[phys..phys + avail].copy_from_slice(&src[..avail]);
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
        self.bus.video_standard = self.video;
        self.bus.reset(power_on);
        self.di.reset();
        self.dsp.reset();
        self.gx.reset();
        self.ipl.reset(power_on, self.video);
        self.apploader_reports.clear();
        self.framebuffer_rgba.clear();
        self.fb_width = 0;
        self.fb_height = 0;
        self.audio_samples.clear();
        self.last_field_even = false;
        self.frame_count = 0;
        self.with_bridge(|b| {
            b.sync_irqs();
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
                    gx: &mut self.gx,
                    ipl: &mut self.ipl,
                    gx_sink: None,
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
                    gx: &mut self.gx,
                    ipl: &mut self.ipl,
                    gx_sink: None,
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
                    gx: &mut self.gx,
                    ipl: &mut self.ipl,
                    gx_sink: None,
                    field_ready: false,
                    last_field_even: self.last_field_even,
                };
                boot::boot_disc_image(&mut self.cpu, &mut bridge, power_on, video, &mut reports)?
            }
            None => return Err(BootError::Disc(DiscError::UnsupportedFormat("no media".into()))),
        };

        self.apploader_reports = reports;
        self.boot_summary = Some(summary.clone());
        Ok(summary)
    }

    /// Advances the console by one complete video field/frame using the built-in
    /// 1x [`SoftwareGx`] renderer, scanning out the VI XFB into [`Self::framebuffer`]
    /// and draining stereo audio into [`Self::last_audio_samples`].
    pub fn step_frame(&mut self, pads: &[PadInput; 4]) -> FrameResult {
        self.step_frame_inner(pads, None)
    }

    /// Advances the console by one complete video field/frame while routing GX
    /// draw and EFB-copy packets to an external [`GxEventSink`] (such as `gc-gx-vk`).
    pub fn step_frame_with_sink<'s>(
        &mut self,
        pads: &[PadInput; 4],
        sink: &'s mut (dyn GxEventSink + 's),
    ) -> FrameResult {
        self.step_frame_inner(pads, Some(sink))
    }

    fn step_frame_inner<'s>(
        &mut self,
        pads: &[PadInput; 4],
        gx_sink: Option<&'s mut (dyn GxEventSink + 's)>,
    ) -> FrameResult {
        self.bus.pads = *pads;
        let _ = self.bus.take_field_ready();

        let start_cycles = self.cpu.cycles;
        let nominal_frame = self.video.gekko_cycles_per_frame();
        // Safety cap slightly above one full frame so an uninitialized VI still advances deterministically.
        let hard_limit = start_cycles.saturating_add(nominal_frame);

        let mut field_completed = false;
        let last_field_even = {
            let mut bridge = CoreBus {
                bus: &mut self.bus,
                di: &mut self.di,
                disc: &mut self.disc,
                dsp: &mut self.dsp,
                gx: &mut self.gx,
                ipl: &mut self.ipl,
                gx_sink,
                field_ready: false,
                last_field_even: self.last_field_even,
            };
            bridge.refresh_deadline();

            while self.cpu.cycles < hard_limit {
                let next_evt = bridge.next_event().min(hard_limit);
                let slice_end = next_evt.max(self.cpu.cycles.saturating_add(1));
                let _ = self.cpu.run_slice(&mut bridge, slice_end);
                bridge.catch_up(self.cpu.cycles);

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

        // Scan out the VI XFB (BT.601 YUV422 -> RGBA8 with active deinterlacing).
        let (w, h) = self.bus.vi.scanout_xfb_rgba(
            &self.bus.mem.mem1,
            self.last_field_even,
            self.deinterlace,
            &mut self.framebuffer_rgba,
        );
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
                self.audio_samples.clear();
                self.with_bridge(|b| {
                    b.sync_irqs();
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
    use gc_types::{DspMode, PadInput, PowerOn, VideoStandard};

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
    fn machine_loads_standalone_dol_and_executes_instructions() {
        let mut machine = Machine::new(PowerOn::default(), VideoStandard::Ntsc, DspMode::Lle);
        let summary = machine.load_bytes(build_mini_dol()).expect("DOL boot");
        assert_eq!(summary.entry_pc, 0x8000_3100);
        assert_eq!(machine.cpu.pc, 0x8000_3100);

        let pads = [PadInput::connected(); 4];
        let res = machine.step_frame(&pads);
        assert!(res.field_completed);
        assert!(machine.cpu.gpr[3] > 0, "DOL loop should increment r3");
    }

    #[test]
    fn machine_savestate_round_trip_excludes_memcard_and_pins_shape() {
        let mut machine = Machine::new(PowerOn::default(), VideoStandard::Ntsc, DspMode::Lle);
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
            // Select EXI0 Dev1 (CS = 0b010 << 7 = 0x100)
            b.write32(0xCC00_6800, 0x0000_0100, 0);
            // Write 4-byte command
            b.write32(0xCC00_6810, cmd_read_font, 0);
            // Start 4-byte immediate write transfer (TLEN=3<<4, RW=1<<2, TSTART=1)
            b.write32(0xCC00_680C, 0x35, 0);
            // Start 4-byte immediate read transfer (TLEN=3<<4, RW=0<<2, TSTART=1)
            b.write32(0xCC00_680C, 0x31, 0);
            got_magic = b.read32(0xCC00_6810, 0).0.to_be_bytes();
            // Deselect CS
            b.write32(0xCC00_6800, 0, 0);

            // Also send an OSReport line via UART (0x0080_0400)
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
        // Build a tiny DOL that writes a 32-byte WGP burst containing a 1-vertex Points draw.
        // Setup VCD_LO = direct pos (bit 9 = 1 -> 0x0000_0200), VAT0 g0 = F32 XYZ (posfmt=4<<1, poscnt=1 -> 0x0000_0009).
        // Instead, submit directly via bridge + step_frame_with_sink by placing a simple loop DOL
        // and issuing a direct WGP write through CoreBus with RecordingSink attached.
        let _ = machine.load_bytes(build_mini_dol()).expect("DOL boot");
        let mut sink = gc_gx::RecordingSink::default();

        // Issue a 32-byte GX FIFO command stream through CoreBus with `sink` attached.
        {
            use gc_types::Bus;
            let mut bridge = CoreBus {
                bus: &mut machine.bus,
                di: &mut machine.di,
                disc: &mut machine.disc,
                dsp: &mut machine.dsp,
                gx: &mut machine.gx,
                ipl: &mut machine.ipl,
                gx_sink: Some(&mut sink),
                field_ready: false,
                last_field_even: false,
            };
            let mut burst = [0u8; 32];
            // LOAD_CP_REG VCD_LO (0x50) = 0x0000_0200 (Direct Position)
            burst[0] = gc_gx::opcode::LOAD_CP_REG;
            burst[1] = 0x50;
            burst[2..6].copy_from_slice(&0x0000_0200u32.to_be_bytes());
            // LOAD_CP_REG VAT0_A (0x70) = 0x0000_0009 (XYZ, F32)
            burst[6] = gc_gx::opcode::LOAD_CP_REG;
            burst[7] = 0x70;
            burst[8..12].copy_from_slice(&0x0000_0009u32.to_be_bytes());
            // DRAW_POINTS (0xB8), 1 vertex, (1.0, 2.0, 3.0)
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

        // Also exercise `step_frame_with_sink` cleanly.
        let pads = [PadInput::connected(); 4];
        let res = machine.step_frame_with_sink(&pads, &mut sink);
        assert!(res.field_completed);
    }

    #[test]
    fn machine_memory_accessors_memcard_and_reset_unload() {
        let mut machine = Machine::new(PowerOn::default(), VideoStandard::Ntsc, DspMode::Lle);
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
}
