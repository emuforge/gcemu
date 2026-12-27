//! Built-in HLE Nintendo GameCube IPL boot sequence and replacement fonts (M4).
#![forbid(unsafe_code)]

use gc_types::PowerOn;

/// Built-in HLE IPL boot configuration and SRAM initializer.
#[derive(Clone, Debug, Default)]
pub struct HleIpl {
    /// Active power-on settings applied to SRAM and `OSLowMem`.
    pub power_on: PowerOn,
}

impl HleIpl {
    /// Creates an HLE IPL helper with the given power-on settings.
    #[must_use]
    pub const fn new(power_on: PowerOn) -> Self {
        Self { power_on }
    }
}
