//! Headless Nintendo GameCube session driver over `gc-core`.
//!
//! Opens optical discs (`.rvz`, `.wia`, `.iso`, `.gcm`, `.ciso`, `.gcz`) and
//! standalone `.dol`/`.elf` binaries strictly read-only, runs hardware-accurate
//! software GX (`SoftwareGx`, 1x native scale, zero extras) + default DSP LLE
//! (`free_dsp_rom`), attaches a GameCube controller on port 0 and a 16 MiB
//! Memory Card in Slot A, computes 32x24 [`Print`] fingerprints, encodes JPEGs
//! with `jpeg-encoder`, tracks DSP/AI `audio_peak`, and supports savestate
//! round-trips and control proving.

use std::path::Path;

#[cfg(any(unix, test))]
use forge_lab::picture::Control;
use forge_lab::picture::Print;
use gc_core::Machine;
#[cfg(any(unix, test))]
use gc_types::map::MEMCARD_16MB_BYTES;
use gc_types::{
    CpuMode, DiscSpeed, DspMode, GpuMode, GxRenderConfig, PadInput, PowerOn, VideoStandard,
    pad_buttons,
};
use jpeg_encoder::{ColorType, Encoder, SamplingFactor};

use crate::identify::TitleIdentity;

/// Downsampled fingerprint dimensions matching `forge-lab` / `ps2emu-lab`.
const PRINT_WIDTH: usize = 32;
const PRINT_HEIGHT: usize = 24;

/// Default JPEG quality for saved sweep and interactive screens.
pub(crate) const JPEG_QUALITY: u8 = 80;

/// Builds a connected port 0 GameCube [`PadInput`] with the named buttons or
/// stick directions engaged.
pub(crate) fn pad_input_for_buttons(names: &[String]) -> Result<PadInput, String> {
    let mut input = PadInput::connected();
    for name in names {
        match name.to_ascii_lowercase().as_str() {
            "left" => input.buttons |= pad_buttons::LEFT,
            "right" => input.buttons |= pad_buttons::RIGHT,
            "down" => input.buttons |= pad_buttons::DOWN,
            "up" => input.buttons |= pad_buttons::UP,
            "z" => input.buttons |= pad_buttons::Z,
            "r" => {
                input.buttons |= pad_buttons::R;
                input.trigger_r = 255;
            }
            "l" => {
                input.buttons |= pad_buttons::L;
                input.trigger_l = 255;
            }
            "a" => input.buttons |= pad_buttons::A,
            "b" => input.buttons |= pad_buttons::B,
            "x" => input.buttons |= pad_buttons::X,
            "y" => input.buttons |= pad_buttons::Y,
            "start" => input.buttons |= pad_buttons::START,
            "stick_left" => input.stick_x = 0x00,
            "stick_right" => input.stick_x = 0xFF,
            "stick_down" => input.stick_y = 0x00,
            "stick_up" => input.stick_y = 0xFF,
            "c_stick_left" => input.c_stick_x = 0x00,
            "c_stick_right" => input.c_stick_x = 0xFF,
            "c_stick_down" => input.c_stick_y = 0x00,
            "c_stick_up" => input.c_stick_y = 0xFF,
            other => return Err(format!("unknown GameCube button '{other}'")),
        }
    }
    Ok(input)
}

/// Converts milliseconds into a whole frame count at `rate` Hz (minimum 1 when `ms > 0`).
#[cfg(any(unix, test))]
pub(crate) fn ms_to_frames(ms: u64, rate: f64) -> u32 {
    if ms == 0 {
        return 0;
    }
    ((ms as f64 * rate / 1000.0).round() as u32).max(1)
}

/// Fast non-cryptographic 64-bit hash for frame determinism comparisons.
pub(crate) fn hash_bytes(mut h: u64, data: &[u8]) -> u64 {
    let (words, rest) = data.as_chunks::<8>();
    for word in words {
        h = (h ^ u64::from_le_bytes(*word)).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29);
    }
    rest.iter().fold(h, |acc, &byte| (acc ^ u64::from(byte)).wrapping_mul(0x0100_0000_01B3))
}

/// Downsamples an RGBA8888 picture into a 32x24 [`Print`].
pub(crate) fn print_of_rgba(width: usize, height: usize, rgba: &[u8]) -> Option<Print> {
    if width < PRINT_WIDTH || height < PRINT_HEIGHT || rgba.len() != width * height * 4 {
        return None;
    }
    let mut small = Vec::with_capacity(PRINT_WIDTH * PRINT_HEIGHT * 4);
    for cell in 0..PRINT_WIDTH * PRINT_HEIGHT {
        let (col, row) = (cell % PRINT_WIDTH, cell / PRINT_WIDTH);
        let x_range = col * width / PRINT_WIDTH..(col + 1) * width / PRINT_WIDTH;
        let y_range = row * height / PRINT_HEIGHT..(row + 1) * height / PRINT_HEIGHT;
        let count = x_range.len() * y_range.len();
        let mut sum = [0usize; 3];
        for y in y_range {
            for x in x_range.clone() {
                let off = (y * width + x) * 4;
                sum[0] += usize::from(rgba[off]);
                sum[1] += usize::from(rgba[off + 1]);
                sum[2] += usize::from(rgba[off + 2]);
            }
        }
        small.push((sum[0] / count) as u8);
        small.push((sum[1] / count) as u8);
        small.push((sum[2] / count) as u8);
        small.push(0xFF);
    }
    Print::from_rgba(PRINT_WIDTH as u32, PRINT_HEIGHT as u32, &small)
}

/// Encodes an RGBA8888 framebuffer as a baseline RGB JPEG.
pub(crate) fn encode_jpeg_rgba(
    width: usize,
    height: usize,
    rgba: &[u8],
    quality: u8,
) -> Result<Vec<u8>, String> {
    let expected = width.saturating_mul(height).saturating_mul(4);
    if expected == 0 || rgba.len() != expected {
        return Err("picture dimensions do not match RGBA buffer".into());
    }
    let w = u16::try_from(width).map_err(|e| e.to_string())?;
    let h = u16::try_from(height).map_err(|e| e.to_string())?;
    let mut rgb = Vec::with_capacity(width * height * 3);
    for px in rgba.as_chunks::<4>().0 {
        rgb.extend_from_slice(&px[..3]);
    }
    let mut data = Vec::new();
    let mut encoder = Encoder::new(&mut data, quality);
    encoder.set_sampling_factor(SamplingFactor::R_4_4_4);
    encoder.encode(&rgb, w, h, ColorType::Rgb).map_err(|e| e.to_string())?;
    Ok(data)
}

/// Backend configuration for a [`GcSession`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SessionConfig {
    /// CPU execution engine (`Automatic`, `Jit`, or `Interpreter`).
    pub cpu: CpuMode,
    /// GX rendering backend (`Automatic`, `Vulkan`, or `Software`).
    pub gpu: GpuMode,
    /// DSP execution mode (`Lle` default or `Hle`).
    pub dsp: DspMode,
}

impl Default for SessionConfig {
    fn default() -> Self {
        Self { cpu: CpuMode::Automatic, gpu: GpuMode::Automatic, dsp: DspMode::Hle }
    }
}

impl SessionConfig {
    /// Deterministic reference configuration (`Interpreter` + `Software` + `Lle`)
    /// used for savestate reload verification.
    pub(crate) const fn deterministic() -> Self {
        Self { cpu: CpuMode::Interpreter, gpu: GpuMode::Software, dsp: DspMode::Lle }
    }

    /// CLI token for `--cpu`.
    pub(crate) const fn cpu_arg(self) -> &'static str {
        match self.cpu {
            CpuMode::Automatic => "auto",
            CpuMode::Jit => "jit",
            CpuMode::Interpreter => "interpreter",
        }
    }

    /// CLI token for `--gpu`.
    pub(crate) const fn gpu_arg(self) -> &'static str {
        match self.gpu {
            GpuMode::Automatic => "auto",
            GpuMode::Vulkan => "vulkan",
            GpuMode::Software => "software",
        }
    }

    /// CLI token for `--dsp`.
    pub(crate) const fn dsp_arg(self) -> &'static str {
        match self.dsp {
            DspMode::Lle => "lle",
            DspMode::Hle => "hle",
        }
    }
}

/// A live headless GameCube console running one title with zero extras enabled.
pub(crate) struct GcSession {
    machine: Machine,
    /// Canonical identity of the loaded title.
    #[cfg(any(unix, test))]
    pub identity: TitleIdentity,
    pads: [PadInput; 4],
    #[cfg(any(unix, test))]
    frames: u64,
    audio_peak: u16,
    last_audio_hash: u64,
}

impl GcSession {
    /// Opens a GameCube disc image or executable strictly read-only and boots
    /// it in a headless [`Machine`] with base hardware settings (no extras).
    pub(crate) fn open(
        path: &Path,
        identity: TitleIdentity,
        config: SessionConfig,
    ) -> Result<Self, String> {
        let mut machine = Self::new_base_machine(&identity, config)?;
        machine.load_path(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(Self::finish(machine, identity))
    }

    /// Creates a headless session directly from an in-memory disc/DOL/ELF image.
    #[cfg(test)]
    pub(crate) fn from_bytes(bytes: Vec<u8>, identity: TitleIdentity) -> Result<Self, String> {
        let mut machine = Self::new_base_machine(&identity, SessionConfig::deterministic())?;
        machine.load_bytes(bytes).map_err(|e| e.to_string())?;
        Ok(Self::finish(machine, identity))
    }

    fn new_base_machine(
        identity: &TitleIdentity,
        config: SessionConfig,
    ) -> Result<Machine, String> {
        let power_on = PowerOn { region: identity.gc_region, ..PowerOn::default() };
        let video = if identity.gc_region == gc_types::Region::Pal && !power_on.pal60 {
            VideoStandard::Pal
        } else {
            VideoStandard::Ntsc
        };
        let mut machine = Machine::new(power_on, video, config.dsp);
        machine.set_cpu_mode(config.cpu);
        machine.init_gpu(config.gpu, GxRenderConfig::default(), None)?;
        machine.set_disc_speed(DiscSpeed::Console);
        machine.insert_formatted_memcard(0);
        Ok(machine)
    }

    fn finish(
        machine: Machine,
        #[cfg(any(unix, test))] identity: TitleIdentity,
        #[cfg(not(any(unix, test)))] _identity: TitleIdentity,
    ) -> Self {
        let mut pads = [PadInput::default(); 4];
        pads[0] = PadInput::connected();
        Self {
            machine,
            #[cfg(any(unix, test))]
            identity,
            pads,
            #[cfg(any(unix, test))]
            frames: 0,
            audio_peak: 0,
            last_audio_hash: 1,
        }
    }

    /// Loads an existing 16 MiB raw memory card image into Slot A if valid.
    #[cfg(any(unix, test))]
    pub(crate) fn load_memcard_a(&mut self, bytes: Vec<u8>) {
        if bytes.len() == MEMCARD_16MB_BYTES {
            let _ = self.machine.load_memcard_image(0, bytes);
        }
    }

    /// Returns the raw 16 MiB Slot A memory card flash bytes, if inserted.
    #[cfg(any(unix, test))]
    pub(crate) fn memcard_a_bytes(&self) -> Option<&[u8]> {
        self.machine.memcard(0).data()
    }

    /// Active video frame rate in Hz (~59.94 NTSC/PAL60, 50.0 PAL50).
    #[must_use]
    pub(crate) const fn rate(&self) -> f64 {
        if self.machine.video.is_pal50() { 50.0 } else { 60.0 }
    }

    /// Total frames stepped in this session.
    #[cfg(any(unix, test))]
    #[must_use]
    pub(crate) const fn frames(&self) -> u64 {
        self.frames
    }

    /// Peak DSP/AI audio sample amplitude observed across the session so far.
    #[must_use]
    pub(crate) const fn audio_peak(&self) -> u16 {
        self.audio_peak
    }

    /// Short backend descriptor string for `sweep.json` and `forge-lab` runs.
    #[must_use]
    pub(crate) fn backend_label(&self) -> String {
        let cpu = if self.machine.using_jit() { "jit" } else { "interpreter" };
        let gpu = if self.machine.using_vulkan() { "vulkan" } else { "software" };
        format!("{cpu}-{gpu}")
    }

    /// Current Gekko virtual PC (`0x8000_0000+`).
    #[must_use]
    pub(crate) const fn pc(&self) -> u32 {
        self.machine.cpu.pc
    }

    /// Gekko JIT execution telemetry (`blocks`, `entries`, `interp_steps`).
    #[must_use]
    pub(crate) const fn jit_counts(&self) -> (u64, u64, u64) {
        let s = self.machine.jit_stats();
        (s.blocks_compiled, s.entries, s.interp_steps)
    }

    /// Captured Apploader + EXI UART `OSReport` lines.
    #[must_use]
    pub(crate) fn osreport_lines(&self) -> Vec<String> {
        self.machine.osreport_lines()
    }

    /// Fast 64-bit hash of the current RGBA framebuffer bytes.
    #[must_use]
    pub(crate) fn picture_hash(&self) -> u64 {
        let (_, _, rgba) = self.readout();
        hash_bytes(1, rgba)
    }

    /// Applies GameCube controller button state on port 0.
    pub(crate) fn set_buttons(&mut self, names: &[String]) -> Result<(), String> {
        self.pads[0] = pad_input_for_buttons(names)?;
        Ok(())
    }

    /// Releases all buttons and centers sticks on port 0.
    pub(crate) fn clear_buttons(&mut self) {
        self.pads[0] = PadInput::connected();
    }

    /// Runs one video frame and records DSP/AI audio peak and hash.
    pub(crate) fn step_frame(&mut self) {
        let _ = self.machine.step_frame(&self.pads);
        #[cfg(any(unix, test))]
        {
            self.frames += 1;
        }
        let mut h = 1u64;
        for &sample in self.machine.last_audio_samples() {
            self.audio_peak = self.audio_peak.max(sample.unsigned_abs());
            h = hash_bytes(h, &sample.to_le_bytes());
        }
        self.last_audio_hash = h;
    }

    /// Returns the current 1x RGBA8888 frame buffer and dimensions.
    pub(crate) fn readout(&self) -> (usize, usize, &[u8]) {
        let (rgba, w, h) = self.machine.framebuffer();
        (w as usize, h as usize, rgba)
    }

    /// Computes a 32x24 [`Print`] of the current video frame.
    pub(crate) fn print(&self) -> Option<Print> {
        let (w, h, rgba) = self.readout();
        print_of_rgba(w, h, rgba)
    }

    /// Encodes the current video frame as JPEG bytes (or a 640x480 black JPEG
    /// when VI scanout has not yet produced an active frame).
    pub(crate) fn encode_jpeg(&self, quality: u8) -> Result<Vec<u8>, String> {
        let (w, h, rgba) = self.readout();
        if w == 0 || h == 0 || rgba.is_empty() {
            let blank = vec![0u8; 640 * 480 * 4];
            return encode_jpeg_rgba(640, 480, &blank, quality);
        }
        encode_jpeg_rgba(w, h, rgba, quality)
    }

    /// Captures a complete versioned `forge-state` blob.
    pub(crate) fn save_state(&mut self) -> Vec<u8> {
        self.machine.save_state_bytes()
    }

    /// Restores console state from `bytes` produced by [`Self::save_state`].
    pub(crate) fn load_state(&mut self, bytes: &[u8]) -> Result<(), String> {
        self.machine.load_state_bytes(bytes.to_vec())
    }

    /// Computes a 5-component determinism digest for `reload`: 24 MiB MEM1,
    /// 16 MiB ARAM, 1x picture readout, DSP/AI audio stream, and full savestate.
    pub(crate) fn frame_digest(&mut self) -> [u64; 5] {
        let mem1 = hash_bytes(1, &self.machine.bus.mem.mem1);
        let aram = hash_bytes(1, &self.machine.bus.mem.aram);
        let (_, _, rgba) = self.readout();
        let pic = hash_bytes(1, rgba);
        let audio = self.last_audio_hash;
        let state_bytes = self.machine.save_state_bytes();
        let state = hash_bytes(1, &state_bytes);
        [mem1, aram, pic, audio, state]
    }

    #[cfg(any(unix, test))]
    fn run_prove_branch(
        &mut self,
        saved: &[u8],
        held: &[String],
        frames: u32,
    ) -> Result<Option<Print>, String> {
        self.load_state(saved)?;
        if held.is_empty() {
            self.clear_buttons();
        } else {
            self.set_buttons(held)?;
        }
        for _ in 0..frames {
            self.step_frame();
        }
        Ok(self.print())
    }

    /// Measures whether controller input changes the picture from the current
    /// state using [`Control::measure`], then restores the original state.
    #[cfg(any(unix, test))]
    pub(crate) fn prove(&mut self, ms: u64) -> Result<Option<Control>, String> {
        let frames = ms_to_frames(ms, self.rate()).max(1);
        let saved = self.save_state();
        let saved_frames = self.frames;
        let saved_peak = self.audio_peak;

        let left = ["left".to_owned(), "stick_left".to_owned()];
        let right = ["right".to_owned(), "stick_right".to_owned()];
        let result = (|| -> Result<Option<Control>, String> {
            let idle1 = self.run_prove_branch(&saved, &[], frames)?;
            let idle2 = self.run_prove_branch(&saved, &[], frames)?;
            let left1 = self.run_prove_branch(&saved, &left, frames)?;
            let left2 = self.run_prove_branch(&saved, &left, frames)?;
            let right1 = self.run_prove_branch(&saved, &right, frames)?;
            let right2 = self.run_prove_branch(&saved, &right, frames)?;
            match (idle1, idle2, left1, left2, right1, right2) {
                (Some(i1), Some(i2), Some(l1), Some(l2), Some(r1), Some(r2)) => {
                    Ok(Control::measure(&[i1, i2], &[l1, l2], &[r1, r2]))
                }
                _ => Ok(None),
            }
        })();

        // Always restore the session to its pre-measurement state.
        let restore = self.load_state(&saved);
        self.clear_buttons();
        self.frames = saved_frames;
        self.audio_peak = saved_peak;
        restore?;
        result
    }
}
