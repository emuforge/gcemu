//! Nintendo GameCube standalone app and `forge-app` live core (`Pace::Own`)
//! adapter.
//!
//! Exposes [`EMULATOR`], [`CORE`], [`ASSETS`], [`DESKTOP`], [`load_path`], and
//! [`identify_for_c`] so the standalone binary (`src/main.rs`), the `forge-c`
//! shared library (`apps/gcemu-core`), and multi-core front ends share one
//! implementation.
#![cfg_attr(not(target_os = "android"), forbid(unsafe_code))]
#![deny(unsafe_code)]

#[cfg(unix)]
use std::collections::VecDeque;
#[cfg(unix)]
use std::os::fd::{AsRawFd, OwnedFd};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use forge_app::desktop;
#[cfg(target_os = "android")]
use forge_app::screen::HardwarePicture;
use forge_app::screen::Screen;
#[cfg(unix)]
use forge_app::screen::{
    DRM_FORMAT_ABGR8888, DRM_FORMAT_MOD_LINEAR, DmabufPicture, SharedBuffer, SharedPicture,
};
#[cfg(target_os = "macos")]
use forge_app::screen::{IOSURFACE_FORMAT_RGBA8, IosurfacePicture};
use forge_app::standalone::{
    Axis, Button, Console, Core, Emulator, Input, Memory, Opens, PLAYERS, Pace, Setting, SoundFeed,
    Start, Values, Waker,
};
use gc_core::{DiscFormat, Machine, identify_path};
use gc_types::map::{ARAM_SIZE, LOCKED_L1_SIZE, MEM1_SIZE, MEMCARD_16MB_BYTES};
use gc_types::{
    CpuMode, DeinterlaceMode, DiscSpeed, DspMode, GEKKO_HZ, GpuMode, GxRenderConfig, Language,
    PadInput, PowerOn, Region, RumbleCommand, TextureFilter, VideoStandard, pad_buttons,
};

/// Embedded brand-free indigo GameCube controller diagram SVG.
const CONTROLLER_SVG: &str = include_str!("../../../assets/controller/gcemu-controller.svg");
/// Embedded GameCube controller hotspot and octagonal stick layout TOML.
const CONTROLLER_LAYOUT: &str = include_str!("../../../assets/controller/gcemu-layout.toml");
/// Embedded emulator icon PNG bytes.
const ICON_PNG: &[u8] = include_bytes!("../../../packaging/linux/gcemu.png");
/// Embedded Linux Freedesktop `.desktop` entry.
const DESKTOP_ENTRY: &str = include_str!("../../../packaging/linux/gcemu.desktop");

/// Setting index: graphics renderer (`Automatic`, `Vulkan`, `Software`).
pub const SETTING_GPU: usize = 0;
/// Setting index: internal resolution scale (`1x`, `2x`, `3x`, `4x`, `6x`, `8x`).
pub const SETTING_RENDER_SCALE: usize = 1;
/// Setting index: FXAA post-process anti-aliasing (`Off`, `On`).
pub const SETTING_FXAA: usize = 2;
/// Setting index: anisotropic texture filtering (`Off`, `2x`, `4x`, `8x`, `16x`).
pub const SETTING_ANISOTROPY: usize = 3;
/// Setting index: texture filtering override (`Native`, `Bilinear`, `Nearest`).
pub const SETTING_TEXTURE_FILTER: usize = 4;
/// Setting index: interlaced deinterlacing mode (`Bob`, `Blend`, `Weave`).
pub const SETTING_DEINTERLACE: usize = 5;
/// Setting index: overscan crop (`Off`, `On`).
pub const SETTING_OVERSCAN: usize = 6;
/// Setting index: progressive scan 480p (`Off`, `On`, default `On`).
pub const SETTING_PROGRESSIVE_SCAN: usize = 7;
/// Setting index: PAL60 60 Hz (`Off`, `On`, default `On`).
pub const SETTING_PAL60: usize = 8;
/// Setting index: console region (`Auto`, `NTSC-U`, `NTSC-J`, `PAL`).
pub const SETTING_REGION: usize = 9;
/// Setting index: system language (`English`..`Dutch`).
pub const SETTING_LANGUAGE: usize = 10;
/// Setting index: optical disc speed (`Console`, `Fast`).
pub const SETTING_DISC_SPEED: usize = 11;
/// Setting index: CPU execution engine (`Automatic`, `JIT`, `Interpreter`).
pub const SETTING_CPU: usize = 12;
/// Setting index: Audio DSP mode (`HLE` default, `LLE`).
pub const SETTING_DSP: usize = 13;
/// Setting index: Memory Card Slot A presence (`Off`, `On`, default `On`).
pub const SETTING_SLOT_A_CARD: usize = 14;
/// Setting index: Memory Card Slot B presence (`Off`, `On`, default `Off`).
pub const SETTING_SLOT_B_CARD: usize = 15;

/// Default display dimensions before the first XFB frame.
const DEFAULT_WIDTH: u32 = 640;
const DEFAULT_HEIGHT_NTSC: u32 = 480;
const DEFAULT_HEIGHT_PAL: u32 = 528;
/// Maximum overrun debt carried across frames (`frame_duration / 4`) on wall-clock fallback.
const MAX_PACE_DEBT_DIVISOR: u32 = 4;
/// Minimum stereo-frame watermark cushion when pacing against `SoundFeed` (48 kHz).
/// Android AAudio negotiates larger burst periods and mobile scheduling jitter, so it
/// uses a deeper cushion (~75 ms) to avoid hard-mute underruns.
#[cfg(target_os = "android")]
const AUDIO_PACE_MIN_TARGET: usize = 3600;
#[cfg(not(target_os = "android"))]
const AUDIO_PACE_MIN_TARGET: usize = 2000;
/// Stale `SoundFeed::on_drained` timeout before falling back to wall-clock pacing.
const AUDIO_DRAIN_STALE_TIMEOUT: Duration = Duration::from_millis(250);
/// Quiet frames after the last Memory Card flash write before publishing a snapshot (~0.5 s).
const CARD_SYNC_QUIET_FRAMES: u32 = 30;
/// Maximum frames a dirty Memory Card waits during continuous write bursts (~3 s).
const CARD_SYNC_MAX_AGE_FRAMES: u32 = 180;
/// Analog trigger threshold (`0..=255`) at which the GameCube full-pull digital click engages.
const TRIGGER_DIGITAL_CLICK_THRESHOLD: u8 = 240;

/// GameCube controller buttons in canonical bit order (12 digital controls).
pub static BUTTONS: [Button; 12] = [
    Button { name: "left", pad: "left" },
    Button { name: "right", pad: "right" },
    Button { name: "down", pad: "down" },
    Button { name: "up", pad: "up" },
    Button { name: "z", pad: "r1" },
    Button { name: "r", pad: "r2" },
    Button { name: "l", pad: "l2" },
    Button { name: "a", pad: "south" },
    Button { name: "b", pad: "west" },
    Button { name: "x", pad: "east" },
    Button { name: "y", pad: "north" },
    Button { name: "start", pad: "start" },
];

/// GameCube Main Stick and C-Stick axes (4 axes).
pub static AXES: [Axis; 4] = [
    Axis { names: ["stick_left", "stick_right"], pad: "left_x", keys: i16::MAX },
    Axis { names: ["stick_down", "stick_up"], pad: "left_y", keys: i16::MAX },
    Axis { names: ["c_stick_left", "c_stick_right"], pad: "right_x", keys: i16::MAX },
    Axis { names: ["c_stick_down", "c_stick_up"], pad: "right_y", keys: i16::MAX },
];

/// Indices into [`BUTTONS`] for the analog L and R triggers (`l` = 6, `r` = 5).
pub static ANALOG: [usize; 2] = [6, 5];

/// Flat core settings list ordered most-used to least-used (Commandment 5).
pub static SETTINGS: [Setting; 16] = [
    Setting {
        name: "gpu",
        label: "Renderer",
        values: Values::Choice(&["Automatic", "Vulkan", "Software"]),
        default: 0,
        at_reset: true,
        on_controls: false,
        excludes: "",
        per_game: false,
    },
    Setting {
        name: "render_scale",
        label: "Internal resolution",
        values: Values::Choice(&["1x", "2x", "3x", "4x", "6x", "8x"]),
        default: 0,
        at_reset: false,
        on_controls: false,
        excludes: "",
        per_game: true,
    },
    Setting {
        name: "fxaa",
        label: "FXAA anti-aliasing",
        values: Values::Toggle,
        default: 0,
        at_reset: false,
        on_controls: false,
        excludes: "",
        per_game: true,
    },
    Setting {
        name: "anisotropy",
        label: "Anisotropic filtering",
        values: Values::Choice(&["Off", "2x", "4x", "8x", "16x"]),
        default: 0,
        at_reset: false,
        on_controls: false,
        excludes: "",
        per_game: true,
    },
    Setting {
        name: "texture_filter",
        label: "Texture filtering",
        values: Values::Choice(&["Native", "Bilinear", "Nearest"]),
        default: 0,
        at_reset: false,
        on_controls: false,
        excludes: "",
        per_game: true,
    },
    Setting {
        name: "deinterlace",
        label: "Deinterlacing",
        values: Values::Choice(&["Bob", "Blend", "Weave"]),
        default: 0,
        at_reset: false,
        on_controls: false,
        excludes: "",
        per_game: true,
    },
    Setting {
        name: "overscan",
        label: "Overscan crop",
        values: Values::Toggle,
        default: 0,
        at_reset: false,
        on_controls: false,
        excludes: "",
        per_game: true,
    },
    Setting {
        name: "progressive_scan",
        label: "Progressive scan (480p)",
        values: Values::Toggle,
        default: 1,
        at_reset: true,
        on_controls: false,
        excludes: "",
        per_game: true,
    },
    Setting {
        name: "pal60",
        label: "PAL60 (60 Hz)",
        values: Values::Toggle,
        default: 1,
        at_reset: true,
        on_controls: false,
        excludes: "",
        per_game: true,
    },
    Setting {
        name: "region",
        label: "Region",
        values: Values::Choice(&["Auto", "NTSC-U", "NTSC-J", "PAL"]),
        default: 0,
        at_reset: true,
        on_controls: false,
        excludes: "",
        per_game: false,
    },
    Setting {
        name: "language",
        label: "System language",
        values: Values::Choice(&["English", "German", "French", "Spanish", "Italian", "Dutch"]),
        default: 0,
        at_reset: true,
        on_controls: false,
        excludes: "",
        per_game: false,
    },
    Setting {
        name: "disc_speed",
        label: "Disc speed",
        values: Values::Choice(&["Console", "Fast"]),
        default: 0,
        at_reset: false,
        on_controls: false,
        excludes: "",
        per_game: false,
    },
    Setting {
        name: "cpu",
        label: "CPU",
        values: Values::Choice(&["Automatic", "JIT", "Interpreter"]),
        default: 0,
        at_reset: true,
        on_controls: false,
        excludes: "",
        per_game: false,
    },
    Setting {
        name: "dsp",
        label: "Audio DSP",
        values: Values::Choice(&["HLE", "LLE"]),
        default: 0,
        at_reset: true,
        on_controls: false,
        excludes: "",
        per_game: false,
    },
    Setting {
        name: "slot_a_card",
        label: "Memory card A",
        values: Values::Toggle,
        default: 1,
        at_reset: true,
        on_controls: true,
        excludes: "",
        per_game: false,
    },
    Setting {
        name: "slot_b_card",
        label: "Memory card B",
        values: Values::Toggle,
        default: 0,
        at_reset: true,
        on_controls: true,
        excludes: "",
        per_game: false,
    },
];

/// GameCube memory regions exposed to tools and scripts.
pub static MEMORY: [Memory; 3] = [
    Memory { name: "mem1", size: MEM1_SIZE as u64, about: "1T-SRAM main memory (24 MiB)" },
    Memory { name: "aram", size: ARAM_SIZE as u64, about: "Auxiliary RAM (16 MiB)" },
    Memory {
        name: "locked_l1",
        size: LOCKED_L1_SIZE as u64,
        about: "Locked L1 data cache (16 KiB)",
    },
];

/// Emulator descriptor for `forge-app`.
pub static EMULATOR: Emulator = Emulator {
    name: "gcemu",
    version: env!("CARGO_PKG_VERSION"),
    commit: option_env!("EMUFORGE_BUILD_COMMIT"),
    files: &["rvz", "wia", "iso", "gcm", "ciso", "gcz", "dol", "elf"],
    buttons: &BUTTONS,
    own_screen: false,
    settings: &SETTINGS,
    help: "Nintendo GameCube emulator (.rvz, .wia, .iso, .gcm, .ciso, .gcz, .dol, .elf). Built-in HLE IPL; no ROM needed.\n",
    load: load_bytes,
};

/// Core descriptor combining [`EMULATOR`] with path-based disc/executable loading.
pub static CORE: Core = Core { emulator: &EMULATOR, opens: Opens::Paths(load_path) };

/// Desktop integration metadata (app id, icon PNG, `.desktop` entry).
pub static DESKTOP: desktop::App =
    desktop::App { id: "gcemu", icon: Some(ICON_PNG), entry: Some(DESKTOP_ENTRY) };

/// Integrator assets and canonical identifier exported through `forge-c` v0.2.
pub static ASSETS: forge_c::Assets = forge_c::Assets {
    system_id: "gc",
    system_name: "GameCube",
    controller_svg: Some(CONTROLLER_SVG),
    controller_layout: Some(CONTROLLER_LAYOUT),
    icon_png: Some(ICON_PNG),
    license: "GPL-3.0-or-later",
    repository: "emuforge/gcemu",
    identify: Some(identify_for_c),
};

/// Canonical game identification callback for `forge-c`'s `emuforge_identify`.
///
/// # Errors
/// Returns an error if `path` cannot be identified as a valid GameCube disc
/// image or standalone DOL/ELF executable.
pub fn identify_for_c(path: &Path) -> Result<forge_c::Identity, String> {
    let id = identify_path(path).map_err(|e| e.to_string())?;
    let region_code = match id.region {
        Region::NtscU => Some("US".to_owned()),
        Region::NtscJ => Some("JP".to_owned()),
        Region::Pal => Some("EU".to_owned()),
        Region::Auto => None,
    };
    let serial = if matches!(id.format, DiscFormat::Dol | DiscFormat::Elf) {
        None
    } else {
        Some(id.id.clone())
    };
    let version = if id.revision > 0 { Some(format!("rev {}", id.revision)) } else { None };
    Ok(forge_c::Identity {
        id: id.id,
        label: if id.title.is_empty() { None } else { Some(id.title) },
        serial,
        region: region_code,
        version,
        header_skip: 0,
    })
}

/// Android NativeActivity entry point.
#[cfg(all(target_os = "android", feature = "activity"))]
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub fn android_main(app: forge_app::standalone::AndroidApp) {
    forge_app::standalone::android_main_with_paths(&EMULATOR, load_path, app);
}

/// Scales a signed stick axis (`-32767..=32767`, up/right positive) to the
/// GameCube controller's Cartesian `0x00..=0xFF` range (`0x80` centered,
/// `0xFF` = up/right, `0x00` = down/left).
#[must_use]
pub fn scale_gc_axis(v: i16) -> u8 {
    if v == 0 { 0x80 } else { (((i32::from(v) + 32_768) * 255) / 65_535).clamp(0, 255) as u8 }
}

/// Converts a `forge-app` [`Input`] into a GameCube [`PadInput`] with
/// independent analog L/R triggers (`0..=255`) and distinct full-pull digital
/// clicks (`pad_buttons::L` / `pad_buttons::R`).
#[must_use]
pub fn input_to_gc_pad(input: &Input, connected: bool) -> PadInput {
    if !connected {
        return PadInput::default();
    }
    let b = input.buttons;
    let mut buttons = 0u16;
    if (b & (1 << 0)) != 0 {
        buttons |= pad_buttons::LEFT;
    }
    if (b & (1 << 1)) != 0 {
        buttons |= pad_buttons::RIGHT;
    }
    if (b & (1 << 2)) != 0 {
        buttons |= pad_buttons::DOWN;
    }
    if (b & (1 << 3)) != 0 {
        buttons |= pad_buttons::UP;
    }
    if (b & (1 << 4)) != 0 {
        buttons |= pad_buttons::Z;
    }
    if (b & (1 << 7)) != 0 {
        buttons |= pad_buttons::A;
    }
    if (b & (1 << 8)) != 0 {
        buttons |= pad_buttons::B;
    }
    if (b & (1 << 9)) != 0 {
        buttons |= pad_buttons::X;
    }
    if (b & (1 << 10)) != 0 {
        buttons |= pad_buttons::Y;
    }
    if (b & (1 << 11)) != 0 {
        buttons |= pad_buttons::START;
    }

    // Analog L (ANALOG[0] -> button 6) and R (ANALOG[1] -> button 5) triggers.
    // Partial analog presses (1..239) report smooth trigger travel without
    // engaging the full-pull digital click; full pulls (>= 240) or digital-only
    // bindings (pressure == 0 with button bit set) engage both.
    let l_btn = (b & (1 << 6)) != 0;
    let r_btn = (b & (1 << 5)) != 0;
    let l_press = input.pressure[0];
    let r_press = input.pressure[1];

    let trigger_l = if l_press != 0 {
        l_press
    } else if l_btn {
        255
    } else {
        0
    };
    let trigger_r = if r_press != 0 {
        r_press
    } else if r_btn {
        255
    } else {
        0
    };

    if trigger_l >= TRIGGER_DIGITAL_CLICK_THRESHOLD || (l_btn && l_press == 0) {
        buttons |= pad_buttons::L;
    }
    if trigger_r >= TRIGGER_DIGITAL_CLICK_THRESHOLD || (r_btn && r_press == 0) {
        buttons |= pad_buttons::R;
    }

    PadInput {
        connected: true,
        buttons,
        stick_x: scale_gc_axis(input.axes[0]),
        stick_y: scale_gc_axis(input.axes[1]),
        c_stick_x: scale_gc_axis(input.axes[2]),
        c_stick_y: scale_gc_axis(input.axes[3]),
        trigger_l,
        trigger_r,
        analog_a: 0,
        analog_b: 0,
    }
}

/// Continuous exact 2:3 linear resampler from `32 kHz` to `48 kHz` stereo PCM
/// that preserves fractional sample phase across arbitrary (including odd) frame
/// lengths so audio output stays drift-free and click-free.
#[derive(Clone, Copy, Debug, Default)]
struct AudioResampler32To48 {
    prev: [i16; 2],
    has_prev: bool,
    /// Fixed-point phase in thirds (`0`, `1`, or `2` representing `0`, `1/3`, `2/3`
    /// along the segment from `prev` to the next input sample; each 48 kHz output
    /// sample advances input position by `2/3`).
    phase_thirds: u8,
}

impl AudioResampler32To48 {
    fn reset(&mut self) {
        self.prev = [0, 0];
        self.has_prev = false;
        self.phase_thirds = 0;
    }

    fn process(&mut self, src: &[i16], dst: &mut Vec<i16>) {
        dst.clear();
        let pairs = src.as_chunks::<2>().0;
        if pairs.is_empty() {
            return;
        }
        dst.reserve((pairs.len() * 3 / 2 + 2) * 2);
        for &cur in pairs {
            let prev = if self.has_prev { self.prev } else { cur };
            self.has_prev = true;
            // Emit all output samples falling in `[prev, cur)` as phase steps by `2/3`.
            let mut p = self.phase_thirds;
            while p < 3 {
                let (l, r) = match p {
                    0 => (prev[0], prev[1]),
                    1 => (
                        ((2 * i32::from(prev[0]) + i32::from(cur[0])) / 3) as i16,
                        ((2 * i32::from(prev[1]) + i32::from(cur[1])) / 3) as i16,
                    ),
                    _ => (
                        ((i32::from(prev[0]) + 2 * i32::from(cur[0])) / 3) as i16,
                        ((i32::from(prev[1]) + 2 * i32::from(cur[1])) / 3) as i16,
                    ),
                };
                dst.extend_from_slice(&[l, r]);
                p += 2;
            }
            self.phase_thirds = p - 3;
            self.prev = cur;
        }
    }
}

/// Resamples interleaved stereo `i16` PCM from `32 kHz` to `48 kHz` (exact 2:3
/// ratio with linear interpolation) into `dst`, keeping a 1-frame tail history
/// in `prev_lr` so frame boundaries stay click-free.
pub fn resample_32k_to_48k(src: &[i16], prev_lr: &mut [i16; 2], dst: &mut Vec<i16>) {
    dst.clear();
    let pairs = src.as_chunks::<2>().0;
    if pairs.is_empty() {
        return;
    }
    dst.reserve((pairs.len() * 3 / 2 + 2) * 2);
    let mut i = 0usize;
    while i < pairs.len() {
        let p0 = pairs[i];
        let prev = *prev_lr;
        if i + 1 < pairs.len() {
            let p1 = pairs[i + 1];
            // 2 input stereo frames [p0, p1] -> 3 output stereo frames at t = 0, 2/3, 4/3
            // Relative to [prev, p0, p1]: emit p0, lerp(p0, p1, 2/3), lerp(p1, p1_next?)
            // Exact phase positions across [prev -> p0 -> p1]:
            //   y0 = (prev + 2*p0) / 3
            //   y1 = p0
            //   y2 = (p0 + 2*p1) / 3  -- wait: clean 2->3 linear interpolation:
            //   x(0) = p0, x(2/3) = (p0 + 2*p1) / 3, x(4/3) = (2*p1 + next) / 3
            let l0 = p0[0];
            let r0 = p0[1];
            let l1 = ((i32::from(p0[0]) + 2 * i32::from(p1[0])) / 3) as i16;
            let r1 = ((i32::from(p0[1]) + 2 * i32::from(p1[1])) / 3) as i16;
            let next = if i + 2 < pairs.len() { pairs[i + 2] } else { p1 };
            let l2 = ((2 * i32::from(p1[0]) + i32::from(next[0])) / 3) as i16;
            let r2 = ((2 * i32::from(p1[1]) + i32::from(next[1])) / 3) as i16;
            dst.extend_from_slice(&[l0, r0, l1, r1, l2, r2]);
            *prev_lr = p1;
            i += 2;
        } else {
            let l0 = ((i32::from(prev[0]) + i32::from(p0[0])) / 2) as i16;
            let r0 = ((i32::from(prev[1]) + i32::from(p0[1])) / 2) as i16;
            dst.extend_from_slice(&[l0, r0, p0[0], p0[1]]);
            *prev_lr = p0;
            i += 1;
        }
    }
}

fn decode_render_scale(choice: i32) -> u32 {
    match choice {
        1 => 2,
        2 => 3,
        3 => 4,
        4 => 6,
        5 => 8,
        _ => 1,
    }
}

fn decode_anisotropy(choice: i32) -> u32 {
    match choice {
        1 => 2,
        2 => 4,
        3 => 8,
        4 => 16,
        _ => 1,
    }
}

fn decode_texture_filter(choice: i32) -> TextureFilter {
    match choice {
        1 => TextureFilter::Bilinear,
        2 => TextureFilter::Nearest,
        _ => TextureFilter::Native,
    }
}

fn decode_deinterlace(choice: i32) -> DeinterlaceMode {
    match choice {
        1 => DeinterlaceMode::Blend,
        2 => DeinterlaceMode::Weave,
        _ => DeinterlaceMode::Bob,
    }
}

fn decode_region(choice: i32) -> Region {
    match choice {
        1 => Region::NtscU,
        2 => Region::NtscJ,
        3 => Region::Pal,
        _ => Region::Auto,
    }
}

fn decode_language(choice: i32) -> Language {
    match choice {
        1 => Language::German,
        2 => Language::French,
        3 => Language::Spanish,
        4 => Language::Italian,
        5 => Language::Dutch,
        _ => Language::English,
    }
}

fn decode_gpu_mode(choice: i32) -> GpuMode {
    match choice {
        1 => GpuMode::Vulkan,
        2 => GpuMode::Software,
        _ => GpuMode::Automatic,
    }
}

fn decode_cpu_mode(choice: i32) -> CpuMode {
    match choice {
        1 => CpuMode::Jit,
        2 => CpuMode::Interpreter,
        _ => CpuMode::Automatic,
    }
}

fn decode_dsp_mode(choice: i32) -> DspMode {
    match choice {
        1 => DspMode::Lle,
        _ => DspMode::Hle,
    }
}

/// Turns on a Nintendo GameCube console from a disc image (`.rvz`, `.wia`,
/// `.iso`, `.gcm`, `.ciso`, `.gcz`) or standalone executable (`.dol`, `.elf`).
///
/// # Errors
/// Returns a player-facing error string if the file cannot be read, identified,
/// or booted, or if an existing memory card save has an invalid size.
pub fn load_path(path: &Path, start: &Start) -> Result<Box<dyn Console>, String> {
    GcConsole::start_path(path, start)
}

/// Fallback [`Emulator::load`] handler supporting in-memory standalone `.dol` /
/// `.elf` bytes while directing disc images to path-based loading.
fn load_bytes(bytes: &[u8], start: &Start) -> Result<Box<dyn Console>, String> {
    GcConsole::start_bytes(bytes.to_vec(), start)
}

/// Worker thread synchronization gate (lock order: `gate` is never held while
/// locking `machine`).
#[derive(Debug)]
struct Gate {
    running: bool,
    shutdown: bool,
    host_wants_machine: bool,
    worker_in_frame: bool,
    worker_exited: bool,
}

/// Live host-to-worker inputs and runtime-mutable settings.
#[derive(Debug)]
struct LiveInput {
    inputs: [Input; PLAYERS],
    plugged: [bool; 4],
    disc_speed: DiscSpeed,
    rumble_enabled: bool,
    motors: [[f32; 2]; 4],
    render_config: GxRenderConfig,
    render_config_dirty: bool,
    overscan_crop: bool,
}

/// Pending zero-copy macOS `IOSurface` frame handed from worker to host.
#[cfg(target_os = "macos")]
#[derive(Clone, Copy, Debug)]
struct PendingIosurface {
    id: u32,
    iosurface: usize,
    iosurface_id: u32,
    size: (u32, u32),
    bytes_per_row: u32,
}

/// Triple-buffered RGBA8888 mailbox plus Unix/macOS zero-copy GPU sharing handoff.
#[derive(Debug)]
struct SharedFrame {
    rgba: Vec<u8>,
    width: u32,
    height: u32,
    ready: bool,
    #[cfg(unix)]
    new_buffers: Vec<gc_core::SharedBufferExport>,
    #[cfg(unix)]
    pending_shared: VecDeque<gc_core::SharedFrame>,
    #[cfg(unix)]
    released_ids: Vec<u32>,
    #[cfg(unix)]
    pending_dmabuf: VecDeque<gc_core::DmabufFrame>,
    #[cfg(unix)]
    dmabuf_released_ids: Vec<u32>,
    #[cfg(target_os = "macos")]
    pending_iosurface: VecDeque<PendingIosurface>,
    #[cfg(target_os = "macos")]
    iosurface_released_ids: Vec<u32>,
    #[cfg(target_os = "android")]
    pending_ahb: VecDeque<gc_core::AhbFrame>,
}

/// Debounced 16 MiB Memory Card snapshot mailbox passed from worker to host via
/// O(1) `Vec<u8>` buffer swap.
#[derive(Debug)]
struct SharedCards {
    snapshots: [Option<Vec<u8>>; 2],
    dirty: [bool; 2],
}

#[cfg(target_os = "android")]
type AhbReleaseQueue = Arc<Mutex<Vec<(u32, Option<OwnedFd>)>>>;

struct Shared {
    gate: Mutex<Gate>,
    cvar: Condvar,
    machine: Mutex<Machine>,
    live: Mutex<LiveInput>,
    frame: Mutex<SharedFrame>,
    cards: Mutex<SharedCards>,
    card_snapshot_ready: AtomicBool,
    sound_feed: Mutex<Option<SoundFeed>>,
    sound_feed_dirty: AtomicBool,
    audio_drained_at: Arc<AtomicU64>,
    #[cfg(unix)]
    sharing_enabled: AtomicBool,
    #[cfg(unix)]
    dmabuf_enabled: AtomicBool,
    #[cfg(target_os = "macos")]
    iosurface_enabled: AtomicBool,
    #[cfg(target_os = "android")]
    ahb_enabled: AtomicBool,
    #[cfg(target_os = "android")]
    ahb_released: AhbReleaseQueue,
    waker: Waker,
}

fn with_machine<R>(shared: &Shared, f: impl FnOnce(&mut Machine) -> R) -> R {
    {
        let mut gate = shared.gate.lock().unwrap_or_else(PoisonError::into_inner);
        gate.host_wants_machine = true;
        shared.cvar.notify_all();
        while gate.worker_in_frame && !gate.worker_exited {
            gate = shared.cvar.wait(gate).unwrap_or_else(PoisonError::into_inner);
        }
    }
    let result = {
        let mut machine = shared.machine.lock().unwrap_or_else(PoisonError::into_inner);
        f(&mut machine)
    };
    {
        let mut gate = shared.gate.lock().unwrap_or_else(PoisonError::into_inner);
        gate.host_wants_machine = false;
        shared.cvar.notify_all();
    }
    result
}

/// Live (`Pace::Own`) Nintendo GameCube console adapter for `forge-app` and `forge-c`.
pub struct GcConsole {
    game_id: String,
    title: String,
    is_disc: bool,
    video: VideoStandard,
    shared: Arc<Shared>,
    worker: Option<JoinHandle<()>>,
    last_size: (u32, u32),
    present_rgba: Vec<u8>,
    #[cfg(unix)]
    vk_sharing_ids: Option<([u8; 16], [u8; 16])>,
    #[cfg(unix)]
    sharing_probed: bool,
    #[cfg(unix)]
    held_shared_id: Option<u32>,
    #[cfg(unix)]
    dmabuf_supported: bool,
    #[cfg(unix)]
    dmabuf_probed: bool,
    #[cfg(unix)]
    dmabuf_in_flight: VecDeque<(u32, Arc<OwnedFd>)>,
    #[cfg(target_os = "macos")]
    iosurface_supported: bool,
    #[cfg(target_os = "macos")]
    iosurface_probed: bool,
    #[cfg(target_os = "macos")]
    iosurface_in_flight: VecDeque<u32>,
    card_snapshots: [Option<Vec<u8>>; 2],
    card_generations: [u64; 2],
}

impl GcConsole {
    fn start_path(path: &Path, start: &Start) -> Result<Box<dyn Console>, String> {
        Ok(Box::new(Self::start_inner(Some(path), None, start)?))
    }

    fn start_bytes(bytes: Vec<u8>, start: &Start) -> Result<Box<dyn Console>, String> {
        Ok(Box::new(Self::start_inner(None, Some(bytes), start)?))
    }

    fn start_inner(
        path: Option<&Path>,
        bytes: Option<Vec<u8>>,
        start: &Start,
    ) -> Result<Self, String> {
        let gpu_mode = decode_gpu_mode(start.get(SETTING_GPU).copied().unwrap_or(0));
        let render_config = GxRenderConfig {
            render_scale: decode_render_scale(
                start.get(SETTING_RENDER_SCALE).copied().unwrap_or(0),
            ),
            fxaa: start.get(SETTING_FXAA).copied().unwrap_or(0) != 0,
            anisotropy: decode_anisotropy(start.get(SETTING_ANISOTROPY).copied().unwrap_or(0)),
            texture_filter: decode_texture_filter(
                start.get(SETTING_TEXTURE_FILTER).copied().unwrap_or(0),
            ),
            deinterlace: decode_deinterlace(start.get(SETTING_DEINTERLACE).copied().unwrap_or(0)),
        };
        let overscan_crop = start.get(SETTING_OVERSCAN).copied().unwrap_or(0) != 0;
        let power_on = PowerOn {
            region: decode_region(start.get(SETTING_REGION).copied().unwrap_or(0)),
            language: decode_language(start.get(SETTING_LANGUAGE).copied().unwrap_or(0)),
            progressive_scan: start.get(SETTING_PROGRESSIVE_SCAN).copied().unwrap_or(1) != 0,
            pal60: start.get(SETTING_PAL60).copied().unwrap_or(1) != 0,
            ..PowerOn::default()
        };
        let disc_speed = if start.get(SETTING_DISC_SPEED).copied().unwrap_or(0) != 0 {
            DiscSpeed::Fast
        } else {
            DiscSpeed::Console
        };
        let cpu_mode = decode_cpu_mode(start.get(SETTING_CPU).copied().unwrap_or(0));
        let dsp_mode = decode_dsp_mode(start.get(SETTING_DSP).copied().unwrap_or(0));
        let card_enabled = [
            start.get(SETTING_SLOT_A_CARD).copied().unwrap_or(1) != 0,
            start.get(SETTING_SLOT_B_CARD).copied().unwrap_or(0) != 0,
        ];

        // Load and validate external 16 MiB raw GameCube Memory Cards.
        let mut card_snapshots: [Option<Vec<u8>>; 2] = [None, None];
        for (slot, &enabled) in card_enabled.iter().enumerate() {
            if !enabled {
                continue;
            }
            let image = match start.card(slot)? {
                Some(existing) => {
                    if existing.len() != MEMCARD_16MB_BYTES {
                        return Err(start.wrong_card(
                            slot,
                            &format!(
                                "expected a {MEMCARD_16MB_BYTES}-byte GameCube memory card, got {} bytes",
                                existing.len()
                            ),
                        ));
                    }
                    existing
                }
                None => Machine::format_memcard_bytes(power_on),
            };
            card_snapshots[slot] = Some(image);
        }

        let cache_dir = start.folder("shaders").ok();
        let mut machine = Machine::new(power_on, VideoStandard::Ntsc, dsp_mode);
        machine.set_cpu_mode(cpu_mode);
        machine.set_disc_speed(disc_speed);
        machine.init_gpu(gpu_mode, render_config, cache_dir)?;

        #[cfg(unix)]
        let (vk_sharing_ids, dmabuf_supported) = if let Some(vk) = machine.gx.as_vulkan() {
            let ids =
                vk.info.supports_sharing.then_some((vk.info.device_uuid, vk.info.driver_uuid));
            (ids, vk.info.supports_dmabuf)
        } else {
            (None, false)
        };
        #[cfg(target_os = "macos")]
        let iosurface_supported =
            machine.gx.as_vulkan().is_some_and(|vk| vk.info.supports_iosurface);
        #[cfg(target_os = "android")]
        let ahb_supported = machine.supports_android_ahb_vulkan();

        for (slot, snap) in card_snapshots.iter().enumerate() {
            if let Some(data) = snap {
                machine.load_memcard_image(slot, data.clone())?;
            } else {
                machine.eject_memcard(slot);
            }
        }

        if let Some(p) = path {
            machine.load_path(p).map_err(|e| format!("failed to load {}: {e}", p.display()))?;
        } else if let Some(buf) = bytes {
            machine.load_bytes(buf).map_err(|e| format!("failed to load image: {e}"))?;
        } else {
            return Err("no GameCube media supplied".to_owned());
        }

        let video = machine.video;
        let (game_id, title, is_disc) = if let Some(id) = &machine.identity {
            (
                id.id.clone(),
                id.title.clone(),
                !matches!(id.format, DiscFormat::Dol | DiscFormat::Elf),
            )
        } else {
            ("GCEMU".to_owned(), "GameCube".to_owned(), false)
        };

        let default_h = if video.is_pal50() { DEFAULT_HEIGHT_PAL } else { DEFAULT_HEIGHT_NTSC };
        let frame_rate = GEKKO_HZ as f64 / video.gekko_cycles_per_frame() as f64;
        let frame_duration = Duration::from_secs_f64(1.0 / frame_rate);
        let samples_per_frame = (48_000.0 / frame_rate).round() as usize;

        let shared = Arc::new(Shared {
            gate: Mutex::new(Gate {
                running: true,
                shutdown: false,
                host_wants_machine: false,
                worker_in_frame: false,
                worker_exited: false,
            }),
            cvar: Condvar::new(),
            machine: Mutex::new(machine),
            live: Mutex::new(LiveInput {
                inputs: [Input::default(); PLAYERS],
                plugged: [true, false, false, false],
                disc_speed,
                rumble_enabled: true,
                motors: [[0.0, 0.0]; 4],
                render_config,
                render_config_dirty: false,
                overscan_crop,
            }),
            frame: Mutex::new(SharedFrame {
                rgba: Vec::with_capacity((DEFAULT_WIDTH * default_h * 4) as usize),
                width: DEFAULT_WIDTH,
                height: default_h,
                ready: false,
                #[cfg(unix)]
                new_buffers: Vec::new(),
                #[cfg(unix)]
                pending_shared: VecDeque::new(),
                #[cfg(unix)]
                released_ids: Vec::new(),
                #[cfg(unix)]
                pending_dmabuf: VecDeque::new(),
                #[cfg(unix)]
                dmabuf_released_ids: Vec::new(),
                #[cfg(target_os = "macos")]
                pending_iosurface: VecDeque::new(),
                #[cfg(target_os = "macos")]
                iosurface_released_ids: Vec::new(),
                #[cfg(target_os = "android")]
                pending_ahb: VecDeque::new(),
            }),
            cards: Mutex::new(SharedCards { snapshots: [None, None], dirty: [false, false] }),
            card_snapshot_ready: AtomicBool::new(false),
            sound_feed: Mutex::new(None),
            sound_feed_dirty: AtomicBool::new(false),
            audio_drained_at: Arc::new(AtomicU64::new(0)),
            #[cfg(unix)]
            sharing_enabled: AtomicBool::new(false),
            #[cfg(unix)]
            dmabuf_enabled: AtomicBool::new(false),
            #[cfg(target_os = "macos")]
            iosurface_enabled: AtomicBool::new(false),
            #[cfg(target_os = "android")]
            ahb_enabled: AtomicBool::new(ahb_supported),
            #[cfg(target_os = "android")]
            ahb_released: Arc::new(Mutex::new(Vec::new())),
            waker: start.waker(),
        });

        let worker_shared = Arc::clone(&shared);
        let worker = thread::Builder::new()
            .name("gcemu-worker".into())
            .spawn(move || worker_loop(worker_shared, frame_duration, samples_per_frame))
            .map_err(|e| format!("cannot start GameCube worker thread: {e}"))?;

        Ok(Self {
            game_id,
            title,
            is_disc,
            video,
            shared,
            worker: Some(worker),
            last_size: (DEFAULT_WIDTH, default_h),
            present_rgba: Vec::with_capacity((DEFAULT_WIDTH * default_h * 4) as usize),
            #[cfg(unix)]
            vk_sharing_ids,
            #[cfg(unix)]
            sharing_probed: false,
            #[cfg(unix)]
            held_shared_id: None,
            #[cfg(unix)]
            dmabuf_supported,
            #[cfg(unix)]
            dmabuf_probed: false,
            #[cfg(unix)]
            dmabuf_in_flight: VecDeque::with_capacity(4),
            #[cfg(target_os = "macos")]
            iosurface_supported,
            #[cfg(target_os = "macos")]
            iosurface_probed: false,
            #[cfg(target_os = "macos")]
            iosurface_in_flight: VecDeque::with_capacity(4),
            card_snapshots,
            card_generations: [0, 0],
        })
    }

    fn sync_cards_from_machine(&mut self) {
        let snapshots = &mut self.card_snapshots;
        let generations = &mut self.card_generations;
        let shared_cards = &self.shared.cards;
        let ready_flag = &self.shared.card_snapshot_ready;
        with_machine(&self.shared, |machine| {
            ready_flag.store(false, Ordering::Release);
            {
                let mut cards = shared_cards.lock().unwrap_or_else(PoisonError::into_inner);
                cards.dirty = [false, false];
            }
            for slot in 0..2 {
                if let (Some(snap), Some(src)) =
                    (snapshots[slot].as_mut(), machine.memcard(slot).data())
                    && src.len() == snap.len()
                    && snap.as_slice() != src
                {
                    snap.copy_from_slice(src);
                    generations[slot] = generations[slot].wrapping_add(1);
                }
            }
        });
    }

    fn sync_cards_if_dirty(&mut self) {
        if !self.shared.card_snapshot_ready.swap(false, Ordering::AcqRel) {
            return;
        }
        let mut cards = self.shared.cards.lock().unwrap_or_else(PoisonError::into_inner);
        for slot in 0..2 {
            if cards.dirty[slot] {
                if let (Some(dst), Some(src)) =
                    (self.card_snapshots[slot].as_mut(), cards.snapshots[slot].as_mut())
                    && dst.len() == src.len()
                {
                    std::mem::swap(dst, src);
                    self.card_generations[slot] = self.card_generations[slot].wrapping_add(1);
                }
                cards.dirty[slot] = false;
            }
        }
    }

    fn stop_worker(&mut self) {
        {
            let mut gate = self.shared.gate.lock().unwrap_or_else(PoisonError::into_inner);
            gate.shutdown = true;
            gate.running = false;
            self.shared.cvar.notify_all();
        }
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
        *self.shared.sound_feed.lock().unwrap_or_else(PoisonError::into_inner) = None;
        self.sync_cards_from_machine();
        // Drop the active Vulkan backend immediately on shutdown/turn_off so
        // `vk-pipeline-cache.bin` is persisted and GPU memory is freed before
        // any restart opens a new `VkDevice`.
        let mut machine = self.shared.machine.lock().unwrap_or_else(PoisonError::into_inner);
        machine.gx = gc_core::ActiveGx::default();
    }
}

impl Drop for GcConsole {
    fn drop(&mut self) {
        self.stop_worker();
    }
}

fn audio_pace_target(period: usize, capacity: usize, samples_per_frame: usize) -> usize {
    if capacity == 0 {
        return 0;
    }
    #[cfg(target_os = "android")]
    let frame_cushion = samples_per_frame.saturating_mul(3);
    #[cfg(not(target_os = "android"))]
    let frame_cushion = samples_per_frame.saturating_mul(2);
    let desired = period.saturating_add(frame_cushion).max(AUDIO_PACE_MIN_TARGET);
    let ceiling = capacity.saturating_sub(samples_per_frame).max(period).min(capacity);
    desired.min(ceiling)
}

struct FrameClock {
    next: Instant,
    over: f64,
    primed: bool,
    show_after: Duration,
}

impl FrameClock {
    const MOST: f64 = 0.005;
    const SMOOTH: f64 = 0.05;
    /// Maximum catch-up speedup when refilling a drained ring after initial startup
    /// (prevents visible multi-frame unpaced burst jumps).
    const REFILL_FACTOR: f64 = 0.90;
    /// Gentle startup priming spacing before the ring first reaches target.
    const PRIME_FACTOR: f64 = 0.50;

    const fn new(now: Instant) -> Self {
        Self { next: now, over: 0.0, primed: false, show_after: Duration::ZERO }
    }

    /// How long after frame start to publish a completed picture so alternating heavy
    /// 3D fields and light/duplicate fields present on an even cadence.
    fn show_after(&mut self, work: Duration, frame: Duration) -> Duration {
        if !self.primed {
            self.show_after = Duration::ZERO;
            return work;
        }
        self.show_after = self.show_after.mul_f64(0.99).max(work).min(frame.mul_f64(0.9));
        self.show_after
    }

    fn after_frame(
        &mut self,
        now: Instant,
        frame: Duration,
        queued: usize,
        since_drain: Duration,
        [period, target, samples_per_frame]: [usize; 3],
    ) -> Instant {
        let a_second = samples_per_frame as f64 / frame.as_secs_f64();
        let played = (since_drain.as_secs_f64() * a_second).min(period as f64);
        let over = queued as f64 - played + period as f64 / 2.0 - target as f64;
        if !self.primed {
            if over >= 0.0 {
                self.primed = true;
                self.over = 0.0;
                self.next += frame;
                if self.next < now {
                    self.next = now;
                }
                return self.next;
            }
            // Space frame *starts* by `PRIME_FACTOR * frame` (not `now + ...`) so
            // hardware whose frame work exceeds half a frame period never sleeps
            // past 16.67 ms and permanently starves the audio ring from priming.
            self.next += frame.mul_f64(Self::PRIME_FACTOR);
            if self.next < now {
                self.next = now;
            }
            return self.next;
        }
        if over < -(samples_per_frame as f64 * 1.25) {
            // Audio cushion dipped below target: gently close the gap without sprinting
            // unpaced frames back-to-back.
            self.over = 0.0;
            self.show_after = Duration::ZERO;
            self.next += frame.mul_f64(Self::REFILL_FACTOR);
            if now.saturating_duration_since(self.next) > frame {
                self.next = now;
            }
            return self.next;
        }
        self.over += (over - self.over) * Self::SMOOTH;
        let change = (self.over / target.max(1) as f64 * 0.05).clamp(-Self::MOST, Self::MOST);
        self.next += frame.mul_f64(1.0 + change);
        if now.saturating_duration_since(self.next) > frame {
            self.next = now;
        }
        self.next
    }
}

fn advance_frame_deadline(
    next_deadline: &mut Instant,
    now: Instant,
    frame_duration: Duration,
) -> Option<Duration> {
    *next_deadline += frame_duration;
    if let Some(remaining) = next_deadline.checked_duration_since(now) {
        Some(remaining)
    } else {
        if now.saturating_duration_since(*next_deadline) > frame_duration / MAX_PACE_DEBT_DIVISOR {
            *next_deadline = now;
        }
        None
    }
}

fn wait_until(shared: &Shared, at: Instant) -> bool {
    if at <= Instant::now() {
        let gate = shared.gate.lock().unwrap_or_else(PoisonError::into_inner);
        return gate.running && !gate.shutdown && !gate.host_wants_machine;
    }
    let mut gate = shared.gate.lock().unwrap_or_else(PoisonError::into_inner);
    while let Some(remaining) = at.checked_duration_since(Instant::now()) {
        if !gate.running || gate.shutdown || gate.host_wants_machine {
            return false;
        }
        gate = shared.cvar.wait_timeout(gate, remaining).unwrap_or_else(PoisonError::into_inner).0;
    }
    gate.running && !gate.shutdown && !gate.host_wants_machine
}

fn worker_loop(shared: Arc<Shared>, frame_duration: Duration, samples_per_frame: usize) {
    let mut local_rgba: Vec<u8> =
        Vec::with_capacity((DEFAULT_WIDTH * DEFAULT_HEIGHT_NTSC * 4) as usize);
    let mut resampled_pcm: Vec<i16> = Vec::with_capacity(4096);
    let mut resampler = AudioResampler32To48::default();
    let mut cached_feed: Option<SoundFeed> = None;
    let started = Instant::now();
    let mut prev_motors = [[0.0f32; 2]; 4];
    let mut next_deadline = Instant::now();
    let mut clock = FrameClock::new(next_deadline);
    let mut card_pending = [false; 2];
    let mut card_quiet_frames = [0u32; 2];
    let mut card_dirty_age = [0u32; 2];
    let mut card_staging: [Option<Vec<u8>>; 2] = [None, None];
    // Made with the first frame after a pause: the settings can replace the renderer meanwhile.
    #[cfg(target_os = "android")]
    let mut hints: Option<Option<forge_app::android_perf::PerfHints>> = None;

    loop {
        {
            let mut gate = shared.gate.lock().unwrap_or_else(PoisonError::into_inner);
            let mut waited = false;
            while (!gate.running || gate.host_wants_machine) && !gate.shutdown {
                waited = true;
                gate = shared.cvar.wait(gate).unwrap_or_else(PoisonError::into_inner);
            }
            if gate.shutdown {
                gate.worker_exited = true;
                shared.cvar.notify_all();
                return;
            }
            if waited {
                #[cfg(target_os = "android")]
                {
                    hints = None;
                }
                next_deadline = Instant::now();
                let at = started.elapsed().as_micros() as u64;
                shared.audio_drained_at.store(at, Ordering::Release);
                clock = FrameClock::new(next_deadline);
                resampler.reset();
            }
            gate.worker_in_frame = true;
        }
        let frame_work_start = Instant::now();

        if shared.sound_feed_dirty.swap(false, Ordering::AcqRel) {
            cached_feed = shared.sound_feed.lock().unwrap_or_else(PoisonError::into_inner).clone();
            if let Some(ref feed) = cached_feed {
                // Capture only the standalone `Arc<AtomicU64>` (never `Arc<Shared>`)
                // so `SoundFeed::on_drained` cannot form a reference cycle with `Shared`.
                let drained_atom = Arc::clone(&shared.audio_drained_at);
                let drained_at = move || {
                    let at = started.elapsed().as_micros() as u64;
                    drained_atom.store(at, Ordering::Release);
                };
                drained_at();
                feed.on_drained(Arc::new(drained_at));
            }
        }

        let (published_cpu, published_shared, width, height, pushed_stereo_frames) = {
            let (inputs, plugged, disc_speed, rumble_enabled, new_render_cfg) = {
                let mut live = shared.live.lock().unwrap_or_else(PoisonError::into_inner);
                let cfg = if live.render_config_dirty {
                    live.render_config_dirty = false;
                    Some(live.render_config)
                } else {
                    None
                };
                (live.inputs, live.plugged, live.disc_speed, live.rumble_enabled, cfg)
            };

            let mut machine = shared.machine.lock().unwrap_or_else(PoisonError::into_inner);
            machine.set_disc_speed(disc_speed);
            if let Some(cfg) = new_render_cfg {
                machine.set_gx_config(cfg);
            }
            let pads = [
                input_to_gc_pad(&inputs[0], plugged[0]),
                input_to_gc_pad(&inputs[1], plugged[1]),
                input_to_gc_pad(&inputs[2], plugged[2]),
                input_to_gc_pad(&inputs[3], plugged[3]),
            ];

            let mc_before = [machine.card_generation(0), machine.card_generation(1)];

            #[cfg(target_os = "macos")]
            let iosurface_active = shared.iosurface_enabled.load(Ordering::Acquire);
            #[cfg(all(unix, not(target_os = "macos")))]
            let iosurface_active = false;
            #[cfg(target_os = "android")]
            let ahb_active = shared.ahb_enabled.load(Ordering::Acquire);
            #[cfg(all(unix, not(target_os = "android")))]
            let ahb_active = false;
            #[cfg(unix)]
            let skip_cpu_scanout = machine.using_vulkan()
                && (ahb_active
                    || iosurface_active
                    || shared.dmabuf_enabled.load(Ordering::Acquire)
                    || shared.sharing_enabled.load(Ordering::Acquire));
            #[cfg(not(unix))]
            let skip_cpu_scanout = false;

            let res = machine.step_frame_for_present(&pads, skip_cpu_scanout);

            // Push stereo PCM (continuous exact 2:3 32 kHz -> 48 kHz resampling when needed)
            // immediately after `step_frame` before any GPU present wait.
            let mut pushed_stereo_frames = 0usize;
            let raw_audio = machine.last_audio_samples();
            if !raw_audio.is_empty() {
                if res.sample_rate == 32_000 {
                    resampler.process(raw_audio, &mut resampled_pcm);
                    if let Some(ref feed) = cached_feed {
                        feed.push(&resampled_pcm);
                    }
                    pushed_stereo_frames = resampled_pcm.len() / 2;
                } else {
                    if let Some(ref feed) = cached_feed {
                        feed.push(raw_audio);
                    }
                    pushed_stereo_frames = raw_audio.len() / 2;
                }
            }

            let mut motors = [[0.0f32; 2]; 4];
            if rumble_enabled {
                for (port, m) in motors.iter_mut().enumerate() {
                    let level = match machine.rumble(port) {
                        RumbleCommand::Rumble => 1.0,
                        RumbleCommand::Stop | RumbleCommand::StopHard => 0.0,
                    };
                    *m = [level, level];
                }
            }
            if motors != prev_motors {
                prev_motors = motors;
                let mut live = shared.live.lock().unwrap_or_else(PoisonError::into_inner);
                live.motors = motors;
            }

            #[cfg(unix)]
            let mut used_shared = false;
            #[cfg(not(unix))]
            let used_shared = false;
            #[cfg(unix)]
            let mut shared_present: Option<gc_core::SharedPresent> = None;
            #[cfg(unix)]
            let mut dmabuf_present: Option<gc_core::DmabufFrame> = None;
            #[cfg(target_os = "macos")]
            let mut iosurface_present: Option<PendingIosurface> = None;
            #[cfg(target_os = "android")]
            let mut ahb_present: Option<gc_core::AhbFrame> = None;

            #[cfg(unix)]
            if machine.using_vulkan() {
                if ahb_active {
                    #[cfg(target_os = "android")]
                    {
                        let released = {
                            let mut rel =
                                shared.ahb_released.lock().unwrap_or_else(PoisonError::into_inner);
                            std::mem::take(&mut *rel)
                        };
                        match machine.present_android_ahb_vulkan(released) {
                            Ok(present) => {
                                used_shared = true;
                                ahb_present = present;
                            }
                            Err(e) => {
                                log::warn!(
                                    "Android AHardwareBuffer zero-copy unavailable ({e}), falling back to copy"
                                );
                                shared.ahb_enabled.store(false, Ordering::Release);
                            }
                        }
                    }
                } else if iosurface_active {
                    #[cfg(target_os = "macos")]
                    {
                        let released = {
                            let mut frame =
                                shared.frame.lock().unwrap_or_else(PoisonError::into_inner);
                            std::mem::take(&mut frame.iosurface_released_ids)
                        };
                        let (dw, dh) = machine.active_display_dims();
                        let res = if let Some(vk) = machine.gx.as_vulkan_mut() {
                            vk.present_iosurface(dw, dh, released)
                        } else {
                            Ok(None)
                        };
                        match res {
                            Ok(present) => {
                                used_shared = true;
                                iosurface_present = present.map(|f| PendingIosurface {
                                    id: f.id,
                                    iosurface: f.iosurface as usize,
                                    iosurface_id: f.iosurface_id,
                                    size: f.size,
                                    bytes_per_row: f.bytes_per_row,
                                });
                            }
                            Err(e) => {
                                log::warn!(
                                    "macOS IOSurface zero-copy unavailable ({e}), falling back to copy"
                                );
                                shared.iosurface_enabled.store(false, Ordering::Release);
                            }
                        }
                    }
                } else if shared.dmabuf_enabled.load(Ordering::Acquire) {
                    let released = {
                        let mut frame = shared.frame.lock().unwrap_or_else(PoisonError::into_inner);
                        std::mem::take(&mut frame.dmabuf_released_ids)
                    };
                    match machine.present_dmabuf_vulkan(released) {
                        Ok(present) => {
                            used_shared = true;
                            dmabuf_present = present;
                        }
                        Err(e) => {
                            log::warn!("DMA-BUF zero-copy unavailable ({e}), falling back to copy");
                            shared.dmabuf_enabled.store(false, Ordering::Release);
                        }
                    }
                } else if shared.sharing_enabled.load(Ordering::Acquire) {
                    let released = {
                        let mut frame = shared.frame.lock().unwrap_or_else(PoisonError::into_inner);
                        std::mem::take(&mut frame.released_ids)
                    };
                    match machine.present_shared_vulkan(released) {
                        Ok(present) => {
                            used_shared = true;
                            shared_present = present;
                        }
                        Err(e) => {
                            log::warn!("GPU frame sharing unavailable ({e}), falling back to copy");
                            shared.sharing_enabled.store(false, Ordering::Release);
                        }
                    }
                }
            }
            #[cfg(not(unix))]
            let shared_present: Option<()> = None;
            #[cfg(not(unix))]
            let dmabuf_present: Option<()> = None;
            #[cfg(not(target_os = "macos"))]
            let iosurface_present: Option<()> = None;
            #[cfg(not(target_os = "android"))]
            let ahb_present: Option<()> = None;

            let (w, h, has_cpu) = if used_shared {
                (0, 0, false)
            } else {
                if skip_cpu_scanout {
                    let _ = machine.refresh_active_framebuffer();
                }
                let (fb, fw, fh) = machine.framebuffer();
                if fw > 0 && fh > 0 && !fb.is_empty() {
                    local_rgba.resize(fb.len(), 0);
                    local_rgba.copy_from_slice(fb);
                    (fw, fh, true)
                } else {
                    (0, 0, false)
                }
            };

            // Debounce 16 MiB Memory Card snapshot publication off the UI thread.
            let mut published_any_card = false;
            for slot in 0..2 {
                let Some(src) = machine.memcard(slot).data() else {
                    card_pending[slot] = false;
                    card_quiet_frames[slot] = 0;
                    card_dirty_age[slot] = 0;
                    continue;
                };
                let touched = machine.card_generation(slot) != mc_before[slot];
                if touched {
                    card_pending[slot] = true;
                    card_quiet_frames[slot] = 0;
                }
                if card_pending[slot] {
                    card_dirty_age[slot] = card_dirty_age[slot].saturating_add(1);
                    if !touched {
                        card_quiet_frames[slot] = card_quiet_frames[slot].saturating_add(1);
                    }
                    if card_quiet_frames[slot] >= CARD_SYNC_QUIET_FRAMES
                        || card_dirty_age[slot] >= CARD_SYNC_MAX_AGE_FRAMES
                    {
                        if src.len() == MEMCARD_16MB_BYTES {
                            let buf = card_staging[slot]
                                .get_or_insert_with(|| vec![0u8; MEMCARD_16MB_BYTES]);
                            buf.copy_from_slice(src);
                            let mut cards =
                                shared.cards.lock().unwrap_or_else(PoisonError::into_inner);
                            let dst = cards.snapshots[slot]
                                .get_or_insert_with(|| vec![0u8; MEMCARD_16MB_BYTES]);
                            std::mem::swap(buf, dst);
                            cards.dirty[slot] = true;
                            published_any_card = true;
                        }
                        card_pending[slot] = false;
                        card_quiet_frames[slot] = 0;
                        card_dirty_age[slot] = 0;
                    }
                }
            }
            if published_any_card {
                shared.card_snapshot_ready.store(true, Ordering::Release);
            }

            (
                has_cpu,
                (used_shared, shared_present, dmabuf_present, iosurface_present, ahb_present),
                w,
                h,
                pushed_stereo_frames,
            )
        };

        let (_used_shared, shared_present, dmabuf_present, iosurface_present, ahb_present) =
            published_shared;

        {
            let mut gate = shared.gate.lock().unwrap_or_else(PoisonError::into_inner);
            gate.worker_in_frame = false;
            if gate.host_wants_machine || !gate.running || gate.shutdown {
                shared.cvar.notify_all();
            }
        }

        // Hold publication until the smoothed `show_after` deadline so alternating heavy
        // 3D fields and light/duplicate fields present evenly rather than swinging 4 ms / 29 ms.
        let mut publish = true;
        if !cfg!(target_os = "android") && cached_feed.is_some() {
            let show =
                frame_work_start + clock.show_after(frame_work_start.elapsed(), frame_duration);
            publish = wait_until(&shared, show);
        }

        if !publish {
            #[cfg(target_os = "android")]
            if let Some(present) = ahb_present {
                shared
                    .ahb_released
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .push((present.id, None));
            }
            #[cfg(target_os = "macos")]
            if let Some(present) = iosurface_present {
                shared
                    .frame
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .iosurface_released_ids
                    .push(present.id);
            }
            #[cfg(unix)]
            if let Some(present) = dmabuf_present {
                shared
                    .frame
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .dmabuf_released_ids
                    .push(present.id);
            }
            #[cfg(unix)]
            if let Some(present) = shared_present {
                shared
                    .frame
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .released_ids
                    .push(present.frame.id);
            }
            continue;
        }

        #[cfg(unix)]
        let mut produced_shared = false;
        #[cfg(not(unix))]
        let produced_shared = false;
        #[cfg(target_os = "android")]
        if let Some(present) = ahb_present {
            let mut frame = shared.frame.lock().unwrap_or_else(PoisonError::into_inner);
            frame.pending_ahb.push_back(present);
            produced_shared = true;
        }
        #[cfg(not(target_os = "android"))]
        let _ = ahb_present;
        #[cfg(target_os = "macos")]
        if let Some(present) = iosurface_present {
            let mut frame = shared.frame.lock().unwrap_or_else(PoisonError::into_inner);
            frame.pending_iosurface.push_back(present);
            produced_shared = true;
        }
        #[cfg(not(target_os = "macos"))]
        let _ = iosurface_present;
        #[cfg(unix)]
        if let Some(present) = dmabuf_present {
            let mut frame = shared.frame.lock().unwrap_or_else(PoisonError::into_inner);
            frame.pending_dmabuf.push_back(present);
            produced_shared = true;
        }
        #[cfg(not(unix))]
        let _ = dmabuf_present;
        #[cfg(unix)]
        if let Some(present) = shared_present {
            let mut frame = shared.frame.lock().unwrap_or_else(PoisonError::into_inner);
            if !present.new_buffers.is_empty() {
                frame.new_buffers = present.new_buffers;
                frame.pending_shared.clear();
                frame.released_ids.clear();
            }
            frame.pending_shared.push_back(present.frame);
            produced_shared = true;
        }
        #[cfg(not(unix))]
        let _ = shared_present;

        if published_cpu {
            let mut frame = shared.frame.lock().unwrap_or_else(PoisonError::into_inner);
            std::mem::swap(&mut frame.rgba, &mut local_rgba);
            frame.width = width;
            frame.height = height;
            frame.ready = true;
        }

        // Wake the UI/host thread once the smoothed presentation time arrives.
        if produced_shared || published_cpu {
            shared.waker.wake();
        }
        #[cfg(target_os = "android")]
        {
            use forge_app::android_perf::{PerfHints, current_thread, threads_named};
            let hints = hints.get_or_insert_with(|| {
                let mut threads = threads_named(&["gc-gx-vk"]);
                threads.push(current_thread());
                PerfHints::new(frame_duration, &threads)
            });
            if let Some(hints) = hints {
                hints.frame(frame_work_start.elapsed(), frame_duration);
            }
        }

        // Audio-clock pacing against `SoundFeed`, falling back cleanly to wall-clock
        // (`frame_duration / 4` debt cap) when headless or audio is silent/stalled.
        let audio_paced = if let Some(ref feed) = cached_feed
            && pushed_stereo_frames > 0
            && feed.capacity() > 0
        {
            let target = audio_pace_target(feed.period(), feed.capacity(), samples_per_frame);
            let now = Instant::now();
            let drained_at = shared.audio_drained_at.load(Ordering::Acquire);
            let since_drain =
                now.saturating_duration_since(started + Duration::from_micros(drained_at));
            if feed.queued() >= target && since_drain >= AUDIO_DRAIN_STALE_TIMEOUT {
                false
            } else {
                let sizes = [feed.period(), target, samples_per_frame];
                let start =
                    clock.after_frame(now, frame_duration, feed.queued(), since_drain, sizes);
                wait_until(&shared, start);
                next_deadline = Instant::now();
                true
            }
        } else {
            false
        };

        if !audio_paced {
            let now = Instant::now();
            if advance_frame_deadline(&mut next_deadline, now, frame_duration).is_some() {
                let mut gate = shared.gate.lock().unwrap_or_else(PoisonError::into_inner);
                while let Some(remaining) = next_deadline.checked_duration_since(Instant::now()) {
                    if !gate.running || gate.shutdown || gate.host_wants_machine {
                        next_deadline = Instant::now();
                        break;
                    }
                    let (g, _) = shared
                        .cvar
                        .wait_timeout(gate, remaining)
                        .unwrap_or_else(PoisonError::into_inner);
                    gate = g;
                }
            }
        }
    }
}

fn clear_pending_shared_frames(shared: &Shared, frame: &mut SharedFrame) -> Vec<u32> {
    #[cfg(unix)]
    let discarded_shared: Vec<u32> = frame.pending_shared.drain(..).map(|pic| pic.id).collect();
    #[cfg(not(unix))]
    let discarded_shared: Vec<u32> = Vec::new();
    #[cfg(unix)]
    {
        for pic in frame.pending_dmabuf.drain(..) {
            frame.dmabuf_released_ids.push(pic.id);
        }
    }
    #[cfg(target_os = "macos")]
    for pic in frame.pending_iosurface.drain(..) {
        frame.iosurface_released_ids.push(pic.id);
    }
    #[cfg(target_os = "android")]
    if !frame.pending_ahb.is_empty() {
        let mut rel = shared.ahb_released.lock().unwrap_or_else(PoisonError::into_inner);
        for pic in frame.pending_ahb.drain(..) {
            rel.push((pic.id, None));
        }
    }
    #[cfg(not(target_os = "android"))]
    let _ = shared;
    #[cfg(not(unix))]
    let _ = frame;
    discarded_shared
}

impl Console for GcConsole {
    fn data(&self) -> Vec<u8> {
        self.game_id.as_bytes().to_vec()
    }

    fn game_id(&self) -> Option<String> {
        Some(self.game_id.clone())
    }

    fn title(&self) -> Option<String> {
        if self.title.is_empty() { None } else { Some(self.title.clone()) }
    }

    fn about(&self) -> (&'static str, String) {
        if self.is_disc {
            ("Game ID", self.game_id.clone())
        } else {
            let prefix = self.game_id.len().min(12);
            ("Binary", self.game_id[..prefix].to_owned())
        }
    }

    fn pace(&self) -> Pace {
        Pace::Own
    }

    fn run(&mut self, running: bool) {
        {
            let mut gate = self.shared.gate.lock().unwrap_or_else(PoisonError::into_inner);
            gate.running = running;
            self.shared.cvar.notify_all();
            if !running {
                while gate.worker_in_frame && !gate.worker_exited {
                    gate = self.shared.cvar.wait(gate).unwrap_or_else(PoisonError::into_inner);
                }
            }
        }
        if !running {
            self.sync_cards_from_machine();
        }
    }

    fn sound_feed(&mut self, feed: SoundFeed) {
        let mut slot = self.shared.sound_feed.lock().unwrap_or_else(PoisonError::into_inner);
        *slot = Some(feed);
        self.shared.sound_feed_dirty.store(true, Ordering::Release);
    }

    fn step(&mut self, input: &[Input; PLAYERS]) -> Result<(), String> {
        {
            let mut live = self.shared.live.lock().unwrap_or_else(PoisonError::into_inner);
            live.inputs = *input;
        }
        self.sync_cards_if_dirty();
        Ok(())
    }

    fn axes(&self) -> &'static [Axis] {
        &AXES
    }

    fn analog(&self) -> &'static [usize] {
        &ANALOG
    }

    fn rumbles(&self) -> bool {
        true
    }

    fn set_rumble(&mut self, on: bool) {
        let mut live = self.shared.live.lock().unwrap_or_else(PoisonError::into_inner);
        live.rumble_enabled = on;
    }

    fn motors(&self, player: usize) -> [f32; 2] {
        let live = self.shared.live.lock().unwrap_or_else(PoisonError::into_inner);
        if !live.rumble_enabled || player >= 4 {
            return [0.0, 0.0];
        }
        live.motors[player]
    }

    fn plug(&mut self, player: usize, plugged: bool) {
        if player < 4 {
            let mut live = self.shared.live.lock().unwrap_or_else(PoisonError::into_inner);
            live.plugged[player] = plugged;
        }
    }

    fn changes_discs(&self) -> bool {
        self.is_disc
    }

    fn insert_disc_at(&mut self, path: &Path) -> Result<(), String> {
        if !self.is_disc {
            return Err("standalone executables do not support disc swapping".to_owned());
        }
        let id = with_machine(&self.shared, |machine| {
            machine.swap_disc_path(path).map_err(|e| format!("failed to swap disc: {e}"))
        })?;
        self.game_id = id.id;
        self.title = id.title;
        Ok(())
    }

    fn turn_off(&mut self) {
        self.stop_worker();
    }

    fn reset(&mut self) -> bool {
        let res = with_machine(&self.shared, |machine| {
            let po = machine.power_on;
            let boot = machine.reset(po);
            if boot.is_ok() {
                let (w, h) = machine.refresh_framebuffer();
                let (fb, _, _) = machine.framebuffer();
                let discarded = {
                    let mut frame =
                        self.shared.frame.lock().unwrap_or_else(PoisonError::into_inner);
                    let discarded = clear_pending_shared_frames(&self.shared, &mut frame);
                    if w > 0 && h > 0 && !fb.is_empty() {
                        frame.rgba.resize(fb.len(), 0);
                        frame.rgba.copy_from_slice(fb);
                        frame.width = w;
                        frame.height = h;
                        frame.ready = true;
                    }
                    discarded
                };
                #[cfg(unix)]
                if !discarded.is_empty() {
                    machine.discard_shared_vulkan(discarded);
                }
                #[cfg(not(unix))]
                let _ = discarded;
            }
            boot
        });
        self.sync_cards_from_machine();
        if res.is_ok() {
            self.shared.waker.wake();
            true
        } else {
            false
        }
    }

    fn present(&mut self, screen: &mut Screen<'_>) -> Result<(), String> {
        #[cfg(target_os = "macos")]
        if screen.accepts_iosurface() {
            if !self.iosurface_probed {
                self.iosurface_probed = true;
                if self.iosurface_supported {
                    self.shared.iosurface_enabled.store(true, Ordering::Release);
                }
            }
        } else if self.shared.iosurface_enabled.load(Ordering::Acquire) {
            self.iosurface_probed = false;
            self.shared.iosurface_enabled.store(false, Ordering::Release);
            self.iosurface_in_flight.clear();
        }

        #[cfg(unix)]
        if screen.accepts_dmabuf() {
            if !self.dmabuf_probed {
                self.dmabuf_probed = true;
                if self.dmabuf_supported {
                    self.shared.dmabuf_enabled.store(true, Ordering::Release);
                }
            }
        } else if self.shared.dmabuf_enabled.load(Ordering::Acquire) {
            self.dmabuf_probed = false;
            self.shared.dmabuf_enabled.store(false, Ordering::Release);
            self.dmabuf_in_flight.clear();
        }

        #[cfg(unix)]
        {
            #[cfg(target_os = "android")]
            let ahb_on = self.shared.ahb_enabled.load(Ordering::Acquire);
            #[cfg(all(unix, not(target_os = "android")))]
            let ahb_on = false;
            match screen.sharing() {
                None if self.shared.sharing_enabled.load(Ordering::Acquire) => {
                    self.sharing_probed = false;
                    self.shared.sharing_enabled.store(false, Ordering::Release);
                    self.held_shared_id = None;
                }
                Some(app)
                    if !self.sharing_probed
                        && !ahb_on
                        && !self.shared.dmabuf_enabled.load(Ordering::Acquire) =>
                {
                    self.sharing_probed = true;
                    if self
                        .vk_sharing_ids
                        .is_some_and(|(device, driver)| app.accepts(device, driver))
                    {
                        self.shared.sharing_enabled.store(true, Ordering::Release);
                    }
                }
                _ => {}
            }
        }

        #[cfg(unix)]
        let (new_bufs, shared_q, dmabuf_q, iosurface_q, ahb_q, shown_cpu) = {
            let mut frame = self.shared.frame.lock().unwrap_or_else(PoisonError::into_inner);
            let new_bufs = std::mem::take(&mut frame.new_buffers);
            let shared_q = std::mem::take(&mut frame.pending_shared);
            let dmabuf_q = std::mem::take(&mut frame.pending_dmabuf);
            #[cfg(target_os = "macos")]
            let iosurface_q = std::mem::take(&mut frame.pending_iosurface);
            #[cfg(not(target_os = "macos"))]
            let iosurface_q: VecDeque<()> = VecDeque::new();
            #[cfg(target_os = "android")]
            let ahb_q = std::mem::take(&mut frame.pending_ahb);
            #[cfg(not(target_os = "android"))]
            let ahb_q: VecDeque<()> = VecDeque::new();
            let shown_cpu = if !frame.ready {
                None
            } else {
                let size = (frame.width, frame.height);
                std::mem::swap(&mut frame.rgba, &mut self.present_rgba);
                frame.ready = false;
                Some(size)
            };
            (new_bufs, shared_q, dmabuf_q, iosurface_q, ahb_q, shown_cpu)
        };
        #[cfg(all(unix, not(target_os = "macos")))]
        let _ = iosurface_q;
        #[cfg(all(unix, not(target_os = "android")))]
        let _ = ahb_q;

        #[cfg(target_os = "android")]
        if !ahb_q.is_empty() {
            let mut iter = ahb_q.into_iter();
            let mut latest = iter.next_back();
            // Return any superseded frames immediately so the 4-slot AHB ring never stalls.
            let mut superseded = Vec::new();
            for stale in iter {
                superseded.push((stale.id, None));
            }
            if !superseded.is_empty() {
                self.shared
                    .ahb_released
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .extend(superseded);
            }
            if let Some(pic) = latest.take() {
                let slot_id = pic.id;
                let released_sink = Arc::clone(&self.shared.ahb_released);
                if let Some(raw_ahb) = std::ptr::NonNull::new(pic.ahb) {
                    let give_back = Box::new(move |release_fd: Option<OwnedFd>| {
                        released_sink
                            .lock()
                            .unwrap_or_else(PoisonError::into_inner)
                            .push((slot_id, release_fd));
                    });
                    // SAFETY: `gc-gx-vk`'s `AhbRing` keeps the underlying `AHardwareBuffer*`
                    // alive until `give_back` pushes `slot_id` back to `ahb_released` (or
                    // `VulkanGxBackend` drops after `HardwarePicture` releases its NDK ref).
                    #[allow(unsafe_code)]
                    let hw_pic = unsafe {
                        HardwarePicture::rgba_from_raw(raw_ahb, pic.size, pic.ready_fd, give_back)
                    };
                    match screen.hardware(hw_pic) {
                        Ok(()) => {
                            self.last_size = pic.size;
                        }
                        // The picture was given back, and the next one is tried.
                        Err(_) if screen.awaits_window() => {}
                        Err(e) => {
                            log::warn!(
                                "Android HardwarePicture present failed ({e}), falling back to copy"
                            );
                            self.shared.ahb_enabled.store(false, Ordering::Release);
                        }
                    }
                } else {
                    released_sink
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .push((slot_id, None));
                    self.shared.ahb_enabled.store(false, Ordering::Release);
                }
            }
        }
        #[cfg(not(unix))]
        let shown_cpu = {
            let mut frame = self.shared.frame.lock().unwrap_or_else(PoisonError::into_inner);
            if !frame.ready {
                None
            } else {
                let size = (frame.width, frame.height);
                std::mem::swap(&mut frame.rgba, &mut self.present_rgba);
                frame.ready = false;
                Some(size)
            }
        };

        #[cfg(target_os = "macos")]
        if !iosurface_q.is_empty() {
            if !screen.accepts_iosurface() {
                let released: Vec<u32> = iosurface_q.into_iter().map(|p| p.id).collect();
                let mut frame = self.shared.frame.lock().unwrap_or_else(PoisonError::into_inner);
                frame.iosurface_released_ids.extend(released);
            } else {
                let async_ring = screen.accepts_iosurface_ring();
                let mut newly_released = Vec::new();
                let mut ok = Ok(());
                for pic in iosurface_q {
                    let surface_pic = IosurfacePicture {
                        iosurface: pic.iosurface as *mut std::ffi::c_void,
                        iosurface_id: pic.iosurface_id,
                        size: pic.size,
                        bytes_per_row: pic.bytes_per_row,
                        pixel_format: IOSURFACE_FORMAT_RGBA8,
                    };
                    if async_ring {
                        ok = screen.iosurface_push(u64::from(pic.id), surface_pic);
                        if ok.is_ok() {
                            self.last_size = pic.size;
                            self.iosurface_in_flight.push_back(pic.id);
                            while self.iosurface_in_flight.len() > 2 {
                                if let Some(old_id) = self.iosurface_in_flight.pop_front() {
                                    screen.iosurface_wait(u64::from(old_id));
                                    newly_released.push(old_id);
                                }
                            }
                        } else {
                            newly_released.push(pic.id);
                            break;
                        }
                    } else {
                        ok = screen.iosurface(surface_pic);
                        if ok.is_ok() {
                            self.last_size = pic.size;
                        }
                        newly_released.push(pic.id);
                        if ok.is_err() {
                            break;
                        }
                    }
                }
                if !newly_released.is_empty() {
                    let mut frame =
                        self.shared.frame.lock().unwrap_or_else(PoisonError::into_inner);
                    frame.iosurface_released_ids.extend(newly_released);
                }
                if ok.is_err() {
                    if async_ring {
                        screen.iosurface_wait(0);
                    }
                    self.iosurface_in_flight.clear();
                    self.shared.iosurface_enabled.store(false, Ordering::Release);
                }
            }
        }

        #[cfg(unix)]
        if !dmabuf_q.is_empty() {
            if !screen.accepts_dmabuf() {
                let released: Vec<u32> = dmabuf_q.into_iter().map(|p| p.id).collect();
                let mut frame = self.shared.frame.lock().unwrap_or_else(PoisonError::into_inner);
                frame.dmabuf_released_ids.extend(released);
            } else {
                let async_ring = screen.accepts_dmabuf_ring();
                let mut newly_released = Vec::new();
                let mut ok = Ok(());
                for pic in dmabuf_q {
                    let dmabuf_pic = DmabufPicture {
                        fd: pic.fd.as_raw_fd(),
                        size: pic.size,
                        offset: pic.offset,
                        stride: pic.stride,
                        drm_format: DRM_FORMAT_ABGR8888,
                        modifier: DRM_FORMAT_MOD_LINEAR,
                    };
                    if async_ring {
                        ok = screen.dmabuf_push(u64::from(pic.id), dmabuf_pic);
                        if ok.is_ok() {
                            self.last_size = pic.size;
                            self.dmabuf_in_flight.push_back((pic.id, pic.fd));
                            while self.dmabuf_in_flight.len() > 2 {
                                if let Some((old_id, _)) = self.dmabuf_in_flight.pop_front() {
                                    screen.dmabuf_wait(u64::from(old_id));
                                    newly_released.push(old_id);
                                }
                            }
                        } else {
                            newly_released.push(pic.id);
                            break;
                        }
                    } else {
                        ok = screen.dmabuf(dmabuf_pic);
                        if ok.is_ok() {
                            self.last_size = pic.size;
                        }
                        newly_released.push(pic.id);
                        if ok.is_err() {
                            break;
                        }
                    }
                }
                if !newly_released.is_empty() {
                    let mut frame =
                        self.shared.frame.lock().unwrap_or_else(PoisonError::into_inner);
                    frame.dmabuf_released_ids.extend(newly_released);
                }
                if ok.is_err() {
                    if async_ring {
                        screen.dmabuf_wait(0);
                    }
                    self.dmabuf_in_flight.clear();
                    self.shared.dmabuf_enabled.store(false, Ordering::Release);
                }
            }
        }

        #[cfg(unix)]
        if !new_bufs.is_empty() || !shared_q.is_empty() {
            if screen.sharing().is_none() {
                self.shared.sharing_enabled.store(false, Ordering::Release);
                self.held_shared_id = None;
            } else {
                let mut ok = Ok(());
                if !new_bufs.is_empty() {
                    let exported: Vec<SharedBuffer> = new_bufs
                        .into_iter()
                        .map(|b| SharedBuffer {
                            id: b.id,
                            memory: b.memory,
                            allocation: b.allocation,
                            size: b.size,
                            dedicated: b.dedicated,
                            ready: b.ready,
                            released: b.released,
                        })
                        .collect();
                    self.held_shared_id = None;
                    ok = screen.share(exported);
                }
                if ok.is_ok() {
                    let mut newly_released = Vec::new();
                    for pic in shared_q {
                        let shared_pic = SharedPicture {
                            id: pic.id,
                            size: pic.size,
                            offset: pic.offset,
                            stride: pic.stride,
                        };
                        ok = screen.shared(shared_pic);
                        if ok.is_ok() {
                            if let Some(old_id) = self.held_shared_id.replace(pic.id)
                                && old_id != pic.id
                            {
                                newly_released.push(old_id);
                            }
                            self.last_size = pic.size;
                        } else {
                            break;
                        }
                    }
                    if !newly_released.is_empty() {
                        let mut frame =
                            self.shared.frame.lock().unwrap_or_else(PoisonError::into_inner);
                        frame.released_ids.extend(newly_released);
                    }
                }
                if let Err(e) = ok {
                    log::warn!("GPU Screen::share presentation failed ({e}), falling back to copy");
                    self.shared.sharing_enabled.store(false, Ordering::Release);
                    self.held_shared_id = None;
                }
            }
        }

        if let Some((w, h)) = shown_cpu {
            let needed = (w as usize) * (h as usize) * 4;
            if needed > 0 && self.present_rgba.len() >= needed {
                let dst = screen.pixels(w, h);
                if dst.len() == needed {
                    dst.copy_from_slice(&self.present_rgba[..needed]);
                }
                #[cfg(unix)]
                if let Some(old_id) = self.held_shared_id.take() {
                    let mut frame =
                        self.shared.frame.lock().unwrap_or_else(PoisonError::into_inner);
                    frame.released_ids.push(old_id);
                }
            }
            self.last_size = (w, h);
        }
        self.sync_cards_if_dirty();
        Ok(())
    }

    fn square(&self) -> f64 {
        let (w, h) = self.last_size;
        if h == 0 { 4.0 / 3.0 } else { f64::from(w) / f64::from(h) }
    }

    fn sound(&self) -> &[i16] {
        &[]
    }

    fn sound_rate(&self) -> f64 {
        48_000.0
    }

    fn frame_rate(&self) -> f64 {
        GEKKO_HZ as f64 / self.video.gekko_cycles_per_frame() as f64
    }

    fn set(&mut self, setting: usize, value: i32) {
        let mut live = self.shared.live.lock().unwrap_or_else(PoisonError::into_inner);
        match setting {
            SETTING_DISC_SPEED => {
                live.disc_speed = if value != 0 { DiscSpeed::Fast } else { DiscSpeed::Console };
            }
            SETTING_RENDER_SCALE => {
                live.render_config.render_scale = decode_render_scale(value);
                live.render_config_dirty = true;
            }
            SETTING_FXAA => {
                live.render_config.fxaa = value != 0;
                live.render_config_dirty = true;
            }
            SETTING_ANISOTROPY => {
                live.render_config.anisotropy = decode_anisotropy(value);
                live.render_config_dirty = true;
            }
            SETTING_TEXTURE_FILTER => {
                live.render_config.texture_filter = decode_texture_filter(value);
                live.render_config_dirty = true;
            }
            SETTING_DEINTERLACE => {
                live.render_config.deinterlace = decode_deinterlace(value);
                live.render_config_dirty = true;
            }
            SETTING_OVERSCAN => {
                live.overscan_crop = value != 0;
            }
            _ => {}
        }
    }

    fn save(&mut self) -> Result<Vec<u8>, String> {
        let bytes = with_machine(&self.shared, Machine::save_state_bytes);
        self.sync_cards_from_machine();
        Ok(bytes)
    }

    fn load_state(&mut self, state: &[u8]) -> Result<(), String> {
        let result = with_machine(&self.shared, |machine| {
            machine.load_state_bytes(state.to_vec())?;
            let (w, h) = machine.refresh_framebuffer();
            let (fb, _, _) = machine.framebuffer();
            let discarded = {
                let mut frame = self.shared.frame.lock().unwrap_or_else(PoisonError::into_inner);
                let discarded = clear_pending_shared_frames(&self.shared, &mut frame);
                if w > 0 && h > 0 && !fb.is_empty() {
                    frame.rgba.resize(fb.len(), 0);
                    frame.rgba.copy_from_slice(fb);
                    frame.width = w;
                    frame.height = h;
                    frame.ready = true;
                }
                discarded
            };
            #[cfg(unix)]
            if !discarded.is_empty() {
                machine.discard_shared_vulkan(discarded);
            }
            #[cfg(not(unix))]
            let _ = discarded;
            Ok::<(), String>(())
        });
        self.sync_cards_from_machine();
        if result.is_ok() {
            self.shared.waker.wake();
        }
        result
    }

    fn battery(&self) -> Option<&[u8]> {
        None
    }

    fn card(&self, port: usize) -> Option<&[u8]> {
        self.card_snapshots.get(port)?.as_deref()
    }

    fn card_generation(&self, port: usize) -> Option<u64> {
        self.card_snapshots.get(port)?.as_ref()?;
        self.card_generations.get(port).copied()
    }

    fn memory(&self) -> &'static [Memory] {
        &MEMORY
    }

    fn read_memory(&mut self, region: usize, at: u64, into: &mut [u8]) -> Result<(), String> {
        with_machine(&self.shared, |machine| {
            let slice: &[u8] = match region {
                0 => &machine.bus.mem.mem1,
                1 => &machine.bus.mem.aram,
                2 => &*machine.cpu.locked_l1,
                _ => return Err(format!("unknown memory region {region}")),
            };
            let start = usize::try_from(at).map_err(|_| "memory offset out of range".to_owned())?;
            let end = start
                .checked_add(into.len())
                .filter(|&end| end <= slice.len())
                .ok_or_else(|| format!("read out of range for region {region}"))?;
            into.copy_from_slice(&slice[start..end]);
            Ok(())
        })
    }

    fn write_memory(&mut self, region: usize, at: u64, from: &[u8]) -> Result<(), String> {
        with_machine(&self.shared, |machine| match region {
            0 => {
                let start =
                    usize::try_from(at).map_err(|_| "memory offset out of range".to_owned())?;
                if start.checked_add(from.len()).is_none_or(|end| end > MEM1_SIZE) {
                    return Err("write out of range for MEM1".to_owned());
                }
                machine.write_mem1(start as u32, from);
                Ok(())
            }
            1 => {
                let start =
                    usize::try_from(at).map_err(|_| "memory offset out of range".to_owned())?;
                if start.checked_add(from.len()).is_none_or(|end| end > ARAM_SIZE) {
                    return Err("write out of range for ARAM".to_owned());
                }
                machine.write_aram(start as u32, from);
                Ok(())
            }
            2 => {
                let start =
                    usize::try_from(at).map_err(|_| "memory offset out of range".to_owned())?;
                let end = start
                    .checked_add(from.len())
                    .filter(|&e| e <= LOCKED_L1_SIZE)
                    .ok_or_else(|| "write out of range for Locked L1".to_owned())?;
                machine.cpu.locked_l1[start..end].copy_from_slice(from);
                Ok(())
            }
            _ => Err(format!("unknown memory region {region}")),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_mini_dol() -> Vec<u8> {
        let mut dol = vec![0u8; 0x100 + 0x20];
        dol[0x00..0x04].copy_from_slice(&0x0000_0100u32.to_be_bytes());
        dol[0x48..0x4C].copy_from_slice(&0x8000_3100u32.to_be_bytes());
        dol[0x90..0x94].copy_from_slice(&0x0000_0020u32.to_be_bytes());
        dol[0xE0..0xE4].copy_from_slice(&0x8000_3100u32.to_be_bytes());
        dol[0x100..0x104].copy_from_slice(&0x3863_0001u32.to_be_bytes());
        dol[0x104..0x108].copy_from_slice(&0x4BFF_FFFCu32.to_be_bytes());
        dol
    }

    #[test]
    fn gc_input_distinguishes_analog_trigger_travel_from_digital_click() {
        // Soft analog pull on L (120) without full-pull click, full pull on R (250) with click.
        let mut input = Input {
            buttons: (1 << 7) | (1 << 11),            // A + Start
            axes: [i16::MAX, i16::MAX, -i16::MAX, 0], // Main right+up, C-stick left+center
            ..Input::default()
        };
        input.pressure[0] = 120; // L analog
        input.pressure[1] = 250; // R analog >= 240 -> digital click too

        let pad = input_to_gc_pad(&input, true);
        assert!(pad.connected);
        assert_ne!(pad.buttons & pad_buttons::A, 0);
        assert_ne!(pad.buttons & pad_buttons::START, 0);
        assert_eq!(pad.trigger_l, 120);
        assert_eq!(pad.buttons & pad_buttons::L, 0, "half-pull must not assert digital L click");
        assert_eq!(pad.trigger_r, 250);
        assert_ne!(pad.buttons & pad_buttons::R, 0, "full pull must assert digital R click");
        assert_eq!(pad.stick_x, 255);
        assert_eq!(pad.stick_y, 255);
        assert_eq!(pad.c_stick_x, 0);
        assert_eq!(pad.c_stick_y, 128);
    }

    #[test]
    fn resampler_32k_to_48k_preserves_exact_three_halves_length() {
        let src: Vec<i16> = (0..100).flat_map(|i| [i * 100, -i * 100]).collect();
        let mut tail = [0i16; 2];
        let mut dst = Vec::new();
        resample_32k_to_48k(&src, &mut tail, &mut dst);
        // 100 stereo frames at 32 kHz -> 150 stereo frames (300 i16 samples) at 48 kHz.
        assert_eq!(dst.len(), 300);

        // Stateful resampler stays exact across repeated odd-length chunks (no drift).
        let mut resampler = AudioResampler32To48::default();
        let mut total_out_frames = 0usize;
        let odd_chunk: Vec<i16> = (0..533).flat_map(|i| [i * 10, -i * 10]).collect();
        for _ in 0..60 {
            resampler.process(&odd_chunk, &mut dst);
            total_out_frames += dst.len() / 2;
        }
        // 60 * 533 = 31_980 input frames at 32 kHz -> exact 47_970 output frames at 48 kHz.
        assert_eq!(total_out_frames, 60 * 533 * 3 / 2);
    }

    #[test]
    fn frame_clock_sleeps_when_ahead_and_caps_overrun_debt() {
        let t0 = Instant::now();
        let frame = Duration::from_micros(16_683);
        let target = audio_pace_target(512, 8192, 801);
        assert!(target >= AUDIO_PACE_MIN_TARGET);

        let mut clock = FrameClock::new(t0);
        // Once audio buffer reaches target, FrameClock schedules the next frame ahead of `now`.
        let next = clock.after_frame(
            t0 + Duration::from_millis(4),
            frame,
            target + 400,
            Duration::from_millis(2),
            [512, target, 801],
        );
        assert!(next > t0 + Duration::from_millis(15));
        // A transient audio dip after priming paces smoothly (~0.9x) instead of returning `now`
        // (no unpaced multi-frame burst jumps).
        let dip_now = next + Duration::from_millis(4);
        let refill =
            clock.after_frame(dip_now, frame, 200, Duration::from_millis(2), [512, target, 801]);
        assert!(refill > dip_now + Duration::from_millis(8));

        // Priming on slower hardware (> 8.34 ms work/frame) must never add an extra
        // post-frame sleep that traps the audio ring below target forever.
        let mut slow_clock = FrameClock::new(t0);
        let slow_now = t0 + Duration::from_millis(12);
        let slow_next = slow_clock.after_frame(
            slow_now,
            frame,
            0,
            Duration::from_millis(0),
            [512, target, 801],
        );
        assert_eq!(slow_next, slow_now);

        // Wall-clock fallback sleeps when ahead and resets debt after a long stall.
        let mut deadline = t0;
        let rem = advance_frame_deadline(&mut deadline, t0 + Duration::from_millis(5), frame);
        assert!(rem.is_some_and(|d| d >= Duration::from_millis(10)));
        let stall = t0 + Duration::from_millis(200);
        assert!(advance_frame_deadline(&mut deadline, stall, frame).is_none());
        assert_eq!(deadline, stall);
    }

    #[test]
    fn embedded_assets_and_default_settings_are_valid() {
        assert_eq!(ASSETS.system_id, "gc");
        assert!(ASSETS.controller_svg.is_some_and(|s| s.contains("<svg")));
        assert!(ASSETS.controller_layout.is_some_and(|s| s.contains("[[stick]]")));
        assert!(ASSETS.icon_png.is_some_and(|b| b.starts_with(b"\x89PNG")));
        assert!(DESKTOP.entry.is_some_and(|e| e.contains("Exec=gcemu")));
        // DSP defaults to HLE (index 0); LLE remains selectable at index 1.
        assert_eq!(SETTINGS[SETTING_DSP].name, "dsp");
        assert_eq!(SETTINGS[SETTING_DSP].default, 0);
    }

    #[test]
    fn live_console_boots_dol_roundtrips_savestate_and_shuts_down_cleanly() {
        use std::sync::atomic::AtomicUsize;

        use forge_app::session::Session;

        let dir = std::env::temp_dir().join(format!("gcemu-live-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let data_dir = dir.join("data");
        std::fs::create_dir_all(&data_dir).expect("create temp data dir");
        let dol_path = dir.join("loop.dol");
        std::fs::write(&dol_path, build_mini_dol()).expect("write mini dol");

        let wakes = Arc::new(AtomicUsize::new(0));
        let wakes_cb = Arc::clone(&wakes);
        let waker = Waker::from_fn(move || {
            wakes_cb.fetch_add(1, Ordering::AcqRel);
        });

        // Force Software GPU for deterministic headless unit testing.
        let overrides = [(SETTING_GPU, 2i32)];
        let mut session =
            Session::open(CORE, &dol_path, &data_dir, false, &overrides, waker).expect("open");
        assert_eq!(session.pace(), Pace::Own);
        assert_eq!(session.console().sound_rate(), 48_000.0);
        assert!(session.console().rumbles());
        assert_eq!(session.console().card(0).map(<[u8]>::len), Some(MEMCARD_16MB_BYTES));
        assert!(session.console().card(1).is_none());

        let inputs = [Input::default(); PLAYERS];
        session.console().step(&inputs).expect("step");
        session.console().run(false);
        let snap = session.console().save().expect("save");
        session.console().load_state(&snap).expect("load_state");
        assert!(session.console().reset());
        session.console().turn_off();
        drop(session);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sound_feed_drain_callback_does_not_leak_shared_state() {
        use forge_app::audio::SoundSink;

        struct StubSink {
            cb: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
        }
        impl SoundSink for StubSink {
            fn push(&self, _samples: &[i16]) {}
            fn queued(&self) -> usize {
                2048
            }
            fn period(&self) -> usize {
                512
            }
            fn capacity(&self) -> usize {
                8192
            }
            fn on_drained(&self, drained: Arc<dyn Fn() + Send + Sync>) {
                *self.cb.lock().unwrap_or_else(PoisonError::into_inner) = Some(drained);
            }
        }

        let mut machine = Machine::new(PowerOn::default(), VideoStandard::Ntsc, DspMode::Hle);
        machine.set_cpu_mode(CpuMode::Interpreter);
        let _ = machine.load_bytes(build_mini_dol()).expect("load dol");

        let shared = Arc::new(Shared {
            gate: Mutex::new(Gate {
                running: true,
                shutdown: false,
                host_wants_machine: false,
                worker_in_frame: false,
                worker_exited: false,
            }),
            cvar: Condvar::new(),
            machine: Mutex::new(machine),
            live: Mutex::new(LiveInput {
                inputs: [Input::default(); PLAYERS],
                plugged: [true, false, false, false],
                disc_speed: DiscSpeed::Console,
                rumble_enabled: false,
                motors: [[0.0, 0.0]; 4],
                render_config: GxRenderConfig::default(),
                render_config_dirty: false,
                overscan_crop: false,
            }),
            frame: Mutex::new(SharedFrame {
                rgba: Vec::new(),
                width: DEFAULT_WIDTH,
                height: DEFAULT_HEIGHT_NTSC,
                ready: false,
                #[cfg(unix)]
                new_buffers: Vec::new(),
                #[cfg(unix)]
                pending_shared: VecDeque::new(),
                #[cfg(unix)]
                released_ids: Vec::new(),
                #[cfg(unix)]
                pending_dmabuf: VecDeque::new(),
                #[cfg(unix)]
                dmabuf_released_ids: Vec::new(),
                #[cfg(target_os = "macos")]
                pending_iosurface: VecDeque::new(),
                #[cfg(target_os = "macos")]
                iosurface_released_ids: Vec::new(),
                #[cfg(target_os = "android")]
                pending_ahb: VecDeque::new(),
            }),
            cards: Mutex::new(SharedCards { snapshots: [None, None], dirty: [false, false] }),
            card_snapshot_ready: AtomicBool::new(false),
            sound_feed: Mutex::new(None),
            sound_feed_dirty: AtomicBool::new(false),
            audio_drained_at: Arc::new(AtomicU64::new(0)),
            #[cfg(unix)]
            sharing_enabled: AtomicBool::new(false),
            #[cfg(unix)]
            dmabuf_enabled: AtomicBool::new(false),
            #[cfg(target_os = "macos")]
            iosurface_enabled: AtomicBool::new(false),
            #[cfg(target_os = "android")]
            ahb_enabled: AtomicBool::new(false),
            #[cfg(target_os = "android")]
            ahb_released: Arc::new(Mutex::new(Vec::new())),
            waker: Waker::none(),
        });
        let weak_shared = Arc::downgrade(&shared);
        let worker_shared = Arc::clone(&shared);
        let worker = thread::spawn(move || {
            worker_loop(worker_shared, Duration::from_millis(16), 801);
        });

        let sink = Arc::new(StubSink { cb: Mutex::new(None) });
        {
            let mut slot = shared.sound_feed.lock().unwrap_or_else(PoisonError::into_inner);
            *slot = Some(SoundFeed::from_sink(Arc::clone(&sink) as Arc<dyn SoundSink>));
            shared.sound_feed_dirty.store(true, Ordering::Release);
        }

        let deadline = Instant::now() + Duration::from_secs(2);
        while sink.cb.lock().unwrap_or_else(PoisonError::into_inner).is_none()
            && Instant::now() < deadline
        {
            thread::sleep(Duration::from_millis(5));
        }
        assert!(
            sink.cb.lock().unwrap_or_else(PoisonError::into_inner).is_some(),
            "worker should register on_drained callback"
        );

        {
            let mut gate = shared.gate.lock().unwrap_or_else(PoisonError::into_inner);
            gate.shutdown = true;
            gate.running = false;
            shared.cvar.notify_all();
        }
        worker.join().expect("join worker");
        *shared.sound_feed.lock().unwrap_or_else(PoisonError::into_inner) = None;
        drop(shared);

        assert!(
            weak_shared.upgrade().is_none(),
            "Shared must drop cleanly with zero Arc<Shared> reference cycle"
        );
        // Calling the retained callback after shutdown remains safe and lock-free.
        if let Some(cb) = sink.cb.lock().unwrap_or_else(PoisonError::into_inner).as_ref() {
            cb();
        }
    }
}
