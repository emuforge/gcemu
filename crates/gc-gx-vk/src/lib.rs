//! Dedicated-thread Vulkan 1.1+ Flipper GX hardware renderer (M8).
//!
//! This is one of the two named crates permitted to contain `unsafe` code
//! (Vulkan FFI via `ash`). Every `unsafe` block must carry a `// SAFETY:`
//! justification.

use gc_types::{GxBackend, GxRenderConfig};

/// Vulkan 1.1+ Flipper GX backend (stub in M1; implemented in M8).
#[derive(Debug)]
pub struct VulkanGxBackend {
    config: GxRenderConfig,
    width: u32,
    height: u32,
}

impl VulkanGxBackend {
    /// Initializes a Vulkan 1.1+ Flipper GX backend.
    ///
    /// # Errors
    /// Returns a player-facing error when Vulkan hardware rendering is not yet
    /// initialized or unavailable on this host.
    pub fn new(config: GxRenderConfig) -> Result<Self, String> {
        let _min_api = ash::vk::API_VERSION_1_1;
        let _ref_sw = gc_gx::SoftwareGx::new(config);
        Ok(Self { config, width: 640, height: 480 })
    }

    /// Returns the active render configuration.
    #[must_use]
    pub const fn config(&self) -> GxRenderConfig {
        self.config
    }
}

impl GxBackend for VulkanGxBackend {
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
