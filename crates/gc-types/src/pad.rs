//! Nintendo GameCube controller input state and Joybus bitmasks.
//!
//! Distinguishes smooth analog L/R trigger travel (`0..=255`) from the full-pull
//! digital click bits (`pad_buttons::L` and `pad_buttons::R`), matching real
//! GameCube hardware.

use forge_state::{state_enum, state_struct};

/// GameCube controller digital button bitmasks (hardware Joybus layout).
pub mod pad_buttons {
    /// D-Pad Left (`0x0001`).
    pub const LEFT: u16 = 0x0001;
    /// D-Pad Right (`0x0002`).
    pub const RIGHT: u16 = 0x0002;
    /// D-Pad Down (`0x0004`).
    pub const DOWN: u16 = 0x0004;
    /// D-Pad Up (`0x0008`).
    pub const UP: u16 = 0x0008;
    /// Z digital shoulder button (`0x0010`).
    pub const Z: u16 = 0x0010;
    /// R trigger full-pull digital click (`0x0020`).
    pub const R: u16 = 0x0020;
    /// L trigger full-pull digital click (`0x0040`).
    pub const L: u16 = 0x0040;
    /// Origin valid status flag (`0x0080`).
    pub const USE_ORIGIN: u16 = 0x0080;
    /// A button (`0x0100`).
    pub const A: u16 = 0x0100;
    /// B button (`0x0200`).
    pub const B: u16 = 0x0200;
    /// X button (`0x0400`).
    pub const X: u16 = 0x0400;
    /// Y button (`0x0800`).
    pub const Y: u16 = 0x0800;
    /// Start / Pause button (`0x1000`).
    pub const START: u16 = 0x1000;
    /// Request origin re-calibration flag (`0x2000`).
    pub const GET_ORIGIN: u16 = 0x2000;
    /// Error status flag (`0x8000`).
    pub const ERR_STATUS: u16 = 0x8000;
}

/// Center value for GameCube Main Stick and C-Stick axes (`0x80`).
pub const STICK_CENTER: u8 = 0x80;

/// Hardware Joybus rumble motor command for one GameCube controller port.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum RumbleCommand {
    /// Coast motor to a stop (`0`).
    #[default]
    Stop = 0,
    /// Engage rumble motor (`1`).
    Rumble = 1,
    /// Actively brake motor (`2`).
    StopHard = 2,
}

/// Instantaneous input state for one GameCube controller port (`0..4`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PadInput {
    /// Whether a controller is physically plugged into this port.
    pub connected: bool,
    /// Active-high digital button bitmask (`pad_buttons::*`), including full-pull
    /// digital L/R clicks (`pad_buttons::L`, `pad_buttons::R`).
    pub buttons: u16,
    /// Main Stick X axis (`0` = full left, `0x80` = center, `0xFF` = full right).
    pub stick_x: u8,
    /// Main Stick Y axis (`0` = full down, `0x80` = center, `0xFF` = full up).
    pub stick_y: u8,
    /// C-Stick X axis (`0` = full left, `0x80` = center, `0xFF` = full right).
    pub c_stick_x: u8,
    /// C-Stick Y axis (`0` = full down, `0x80` = center, `0xFF` = full up).
    pub c_stick_y: u8,
    /// Left analog trigger travel (`0` = released, `255` = fully depressed).
    pub trigger_l: u8,
    /// Right analog trigger travel (`0` = released, `255` = fully depressed).
    pub trigger_r: u8,
    /// Analog A pressure (0 on standard retail controllers, preserved for Joybus modes).
    pub analog_a: u8,
    /// Analog B pressure (0 on standard retail controllers, preserved for Joybus modes).
    pub analog_b: u8,
}

impl Default for PadInput {
    fn default() -> Self {
        Self {
            connected: false,
            buttons: 0,
            stick_x: STICK_CENTER,
            stick_y: STICK_CENTER,
            c_stick_x: STICK_CENTER,
            c_stick_y: STICK_CENTER,
            trigger_l: 0,
            trigger_r: 0,
            analog_a: 0,
            analog_b: 0,
        }
    }
}

impl PadInput {
    /// Creates a centered, connected controller with no buttons or triggers pressed.
    #[must_use]
    pub const fn connected() -> Self {
        Self {
            connected: true,
            buttons: 0,
            stick_x: STICK_CENTER,
            stick_y: STICK_CENTER,
            c_stick_x: STICK_CENTER,
            c_stick_y: STICK_CENTER,
            trigger_l: 0,
            trigger_r: 0,
            analog_a: 0,
            analog_b: 0,
        }
    }
}

state_enum!(RumbleCommand { Stop, Rumble, StopHard });
state_struct!(PadInput {
    connected,
    buttons,
    stick_x,
    stick_y,
    c_stick_x,
    c_stick_y,
    trigger_l,
    trigger_r,
    analog_a,
    analog_b,
});

#[cfg(test)]
mod tests {
    use forge_state::{StateIo, Stateful};

    use super::*;

    #[test]
    fn pad_input_defaults_centered_and_round_trips() {
        let pad = PadInput {
            connected: true,
            buttons: pad_buttons::A | pad_buttons::R,
            stick_x: 0xE0,
            stick_y: 0x20,
            c_stick_x: STICK_CENTER,
            c_stick_y: 0xFF,
            trigger_l: 120,
            trigger_r: 255,
            analog_a: 0,
            analog_b: 0,
        };
        let mut save = StateIo::save();
        let mut copy = pad;
        copy.state(&mut save);
        let mut load = StateIo::load(save.into_bytes());
        let mut back = PadInput::default();
        back.state(&mut load);
        assert_eq!(load.failed(), None);
        assert_eq!(back, pad);
    }
}
