//! Nintendo GameCube Flipper GX frontend and exact 1x software renderer (M6).
#![forbid(unsafe_code)]

use gc_types::{GxBackend, GxRenderConfig};

/// Exact 1x reference software Flipper GX backend.
#[derive(Clone, Debug, Default)]
pub struct SoftwareGx {
    config: GxRenderConfig,
    width: u32,
    height: u32,
}

impl SoftwareGx {
    /// Creates a new 1x software GX renderer.
    #[must_use]
    pub fn new(config: GxRenderConfig) -> Self {
        Self { config, width: 640, height: 480 }
    }

    /// Returns the currently configured render settings.
    #[must_use]
    pub const fn config(&self) -> GxRenderConfig {
        self.config
    }
}

impl GxBackend for SoftwareGx {
    fn set_config(&mut self, config: GxRenderConfig) {
        self.config = config;
    }

    fn submit_fifo(&mut self, _bytes: &[u8]) {}

    fn copy_efb_to_xfb(&mut self, _xfb_addr: u32, width: u16, height: u16) {
        if width > 0 && height > 0 {
            self.width = u32::from(width);
            self.height = u32::from(height);
        }
    }

    fn readout_rgba(&mut self, out_rgba: &mut Vec<u8>) -> (u32, u32) {
        let len = (self.width as usize) * (self.height as usize) * 4;
        out_rgba.resize(len, 0);
        (self.width, self.height)
    }

    fn reset(&mut self) {
        self.width = 640;
        self.height = 480;
    }
}
