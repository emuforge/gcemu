//! Nintendo GameCube standalone app and `forge-app` live core (`Pace::Own`)
//! adapter (stub in M1; full worker/present/audio/card wiring in M7).
#![forbid(unsafe_code)]

use std::path::Path;

use forge_app::standalone::{Axis, Button, Console, Core, Emulator, Opens, Setting, Start, Values};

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
        values: Values::Choice(&["LLE", "HLE"]),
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

/// Emulator descriptor for `forge-app`.
pub static EMULATOR: Emulator = Emulator {
    name: "gcemu",
    version: env!("CARGO_PKG_VERSION"),
    commit: option_env!("EMUFORGE_BUILD_COMMIT"),
    files: &["rvz", "wia", "iso", "gcm", "ciso", "gcz", "dol", "elf"],
    buttons: &BUTTONS,
    own_screen: false,
    settings: &SETTINGS,
    help: "Nintendo GameCube emulator (.rvz, .wia, .iso, .gcm, .ciso, .gcz, .dol, .elf).\n",
    load: load_bytes,
};

/// Core descriptor combining [`EMULATOR`] with path-based disc loading.
pub static CORE: Core = Core { emulator: &EMULATOR, opens: Opens::Paths(load_path) };

/// Integrator assets exported through `forge-c` v0.2 (controller SVG and icon
/// added in M7).
pub static ASSETS: forge_c::Assets = forge_c::Assets {
    system_id: "gc",
    system_name: "GameCube",
    controller_svg: None,
    controller_layout: None,
    icon_png: None,
    license: "GPL-3.0-or-later",
    repository: "emuforge/gcemu",
    identify: None,
};

/// Loads a GameCube disc image or executable from `path` (implemented in M7).
///
/// # Errors
/// Returns an error until M7 core wiring is implemented.
pub fn load_path(path: &Path, _start: &Start) -> Result<Box<dyn Console>, String> {
    Err(format!("gcemu M1 stub: loading {} is implemented in M7", path.display()))
}

fn load_bytes(_bytes: &[u8], _start: &Start) -> Result<Box<dyn Console>, String> {
    Err("GameCube disc images must be opened by path".to_owned())
}
