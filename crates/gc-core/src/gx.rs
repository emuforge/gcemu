//! Active Flipper GX backend selector wrapping [`SoftwareGx`] (1x reference
//! software renderer) and [`VulkanGxBackend`] (dedicated-thread Vulkan 1.1+
//! hardware renderer) behind a single zero-overhead interface.

use std::path::PathBuf;

use forge_state::{StateIo, Stateful};
use gc_gx::{GxFrontend, GxState, SoftwareGx};
use gc_gx_vk::VulkanGxBackend;
use gc_types::{GxBackend, GxRenderConfig};

/// Active Flipper GX backend owned by [`crate::Machine`].
#[derive(Debug)]
pub enum ActiveGx {
    /// Exact 1x pure-Rust software renderer (`gc-gx`).
    Software(Box<SoftwareGx>),
    /// Dedicated-thread Vulkan 1.1+ hardware renderer (`gc-gx-vk`).
    Vulkan(Box<VulkanGxBackend>),
}

impl Default for ActiveGx {
    fn default() -> Self {
        Self::Software(Box::new(SoftwareGx::new(GxRenderConfig::default())))
    }
}

impl ActiveGx {
    /// Creates a 1x software GX backend with `config`.
    #[must_use]
    pub fn software(config: GxRenderConfig) -> Self {
        Self::Software(Box::new(SoftwareGx::new(config)))
    }

    /// Initializes a Vulkan 1.1+ hardware GX backend with optional disk
    /// `vk-pipeline-cache.bin` directory.
    ///
    /// # Errors
    /// Returns an error string if no compatible Vulkan 1.1+ adapter is available.
    pub fn vulkan(config: GxRenderConfig, cache_dir: Option<PathBuf>) -> Result<Self, String> {
        let vk = VulkanGxBackend::new_with_cache_dir(config, cache_dir)?;
        Ok(Self::Vulkan(Box::new(vk)))
    }

    /// Returns true if the active renderer is Vulkan (`gc-gx-vk`).
    #[must_use]
    pub const fn is_vulkan(&self) -> bool {
        matches!(self, Self::Vulkan(_))
    }

    /// Returns true if Vulkan is active and has performed at least one EFB-to-XFB copy
    /// since reset (false for CPU-only MEM1 XFB homebrew before any GX presentation).
    #[must_use]
    pub const fn has_presented_xfb(&self) -> bool {
        match self {
            Self::Vulkan(vk) => vk.has_presented_xfb(),
            Self::Software(_) => false,
        }
    }

    /// Returns a human-readable description of the active GX renderer.
    #[must_use]
    pub fn renderer_name(&self) -> String {
        match self {
            Self::Software(_) => "Software (1x)".to_owned(),
            Self::Vulkan(vk) => format!("Vulkan ({})", vk.device_info().name),
        }
    }

    /// Immutable reference to the active [`VulkanGxBackend`] when Vulkan is enabled.
    #[must_use]
    pub fn as_vulkan(&self) -> Option<&VulkanGxBackend> {
        match self {
            Self::Vulkan(vk) => Some(vk),
            Self::Software(_) => None,
        }
    }

    /// Mutable reference to the active [`VulkanGxBackend`] when Vulkan is enabled.
    #[must_use]
    pub fn as_vulkan_mut(&mut self) -> Option<&mut VulkanGxBackend> {
        match self {
            Self::Vulkan(vk) => Some(vk),
            Self::Software(_) => None,
        }
    }

    /// Returns the active [`GxRenderConfig`].
    #[must_use]
    pub const fn config(&self) -> GxRenderConfig {
        match self {
            Self::Software(sw) => sw.config(),
            Self::Vulkan(vk) => vk.config(),
        }
    }

    /// Applies live render settings (`render_scale`, `fxaa`, `anisotropy`,
    /// `texture_filter`, `deinterlace`).
    pub fn set_config(&mut self, config: GxRenderConfig) {
        match self {
            Self::Software(sw) => sw.set_config(config),
            Self::Vulkan(vk) => vk.set_config(config),
        }
    }

    /// Immutable reference to the shared [`GxFrontend`].
    #[must_use]
    pub const fn frontend(&self) -> &GxFrontend {
        match self {
            Self::Software(sw) => &sw.frontend,
            Self::Vulkan(vk) => &vk.frontend,
        }
    }

    /// Mutable reference to the shared [`GxFrontend`].
    #[must_use]
    pub const fn frontend_mut(&mut self) -> &mut GxFrontend {
        match self {
            Self::Software(sw) => &mut sw.frontend,
            Self::Vulkan(vk) => &mut vk.frontend,
        }
    }

    /// Immutable reference to the underlying Flipper [`GxState`].
    #[must_use]
    pub const fn gx_state(&self) -> &GxState {
        &self.frontend().state
    }

    /// Mutable reference to the underlying Flipper [`GxState`].
    #[must_use]
    pub const fn gx_state_mut(&mut self) -> &mut GxState {
        &mut self.frontend_mut().state
    }

    /// Submits raw GX FIFO bytes with full 24 MiB MEM1 access.
    pub fn submit_fifo_with_mem(&mut self, bytes: &[u8], mem1: &mut [u8]) {
        match self {
            Self::Software(sw) => sw.submit_fifo_with_mem(bytes, mem1),
            Self::Vulkan(vk) => vk.submit_fifo_with_mem(bytes, mem1),
        }
    }

    /// Drains the MEM1 GP FIFO ring buffer into the active renderer.
    pub fn process_gp_fifo(&mut self, mem1: &mut [u8]) {
        match self {
            Self::Software(sw) => sw.process_gp_fifo(mem1),
            Self::Vulkan(vk) => vk.process_gp_fifo(mem1),
        }
    }

    /// Reads a 16-bit CP MMIO register (`0x0C00_0000`).
    #[must_use]
    pub fn read_cp_mmio16(&self, offset: u16) -> u16 {
        self.gx_state().cp.read_mmio16(offset)
    }

    /// Writes a 16-bit CP MMIO register (`0x0C00_0000`).
    pub fn write_cp_mmio16(&mut self, offset: u16, value: u16) {
        self.gx_state_mut().cp.write_mmio16(offset, value);
    }

    /// Reads a 16-bit PE MMIO register (`0x0C00_1000`, side-effect-free).
    #[must_use]
    pub fn read_pe_mmio16(&self, offset: u16) -> u16 {
        self.gx_state().pe.read_mmio16(offset)
    }

    /// Reads a 16-bit PE MMIO register (`0x0C00_1000`), clearing `bbox_active`
    /// on `PE_BBOX_*` reads to match Flipper hardware.
    #[must_use]
    pub fn read_pe_mmio16_mut(&mut self, offset: u16) -> u16 {
        self.gx_state_mut().pe.read_mmio16_mut(offset)
    }

    /// Writes a 16-bit PE MMIO register (`0x0C00_1000`).
    pub fn write_pe_mmio16(&mut self, offset: u16, value: u16) {
        self.gx_state_mut().pe.write_mmio16(offset, value);
    }

    /// Performs a 32-bit EFB CPU peek (`0x0800_0000` / `0xC800_0000`), syncing
    /// dirty Vulkan EFB color/depth attachments on demand when Vulkan is active.
    #[must_use]
    pub fn read_efb32(&mut self, addr: u32) -> u32 {
        match self {
            Self::Software(sw) => sw.frontend.state.pe.read_efb32(addr, &sw.frontend.state.bp),
            Self::Vulkan(vk) => vk.read_efb32(addr),
        }
    }

    /// Performs a 32-bit EFB CPU poke (`0x0800_0000` / `0xC800_0000`), forwarding
    /// directly to Vulkan EFB state when Vulkan is active.
    pub fn write_efb32(&mut self, addr: u32, value: u32) {
        match self {
            Self::Software(sw) => {
                let state = &mut sw.frontend.state;
                state.pe.write_efb32(addr, value, &state.bp);
            }
            Self::Vulkan(vk) => vk.write_efb32(addr, value),
        }
    }

    /// Returns currently asserted PI interrupt mask (`CP`, `PE_TOKEN`, `PE_FINISH`).
    #[must_use]
    pub const fn irq_mask(&self) -> u32 {
        self.gx_state().irq_mask()
    }

    /// Resets frontend state and backend resources cleanly.
    pub fn reset(&mut self) {
        match self {
            Self::Software(sw) => sw.reset(),
            Self::Vulkan(vk) => vk.reset(),
        }
    }

    /// Reads out the latest RGBA8888 frame produced by the backend.
    pub fn readout_rgba(&mut self, out_rgba: &mut Vec<u8>) -> (u32, u32) {
        match self {
            Self::Software(sw) => sw.readout_rgba(out_rgba),
            Self::Vulkan(vk) => vk.readout_rgba(out_rgba),
        }
    }
}

impl Stateful for ActiveGx {
    fn state(&mut self, io: &mut StateIo) {
        // Keep the exact same wire layout (`GXCP`/`GXXF`/`GXBP`/`GXPE`/`GXFF`/`GXXB`)
        // across both Software and Vulkan backends so savestates are 100% portable.
        match self {
            Self::Software(sw) => sw.state(io),
            Self::Vulkan(vk) => {
                vk.frontend.state(io);
                let mut w = 0u32;
                let mut h = 0u32;
                let mut buf = Vec::new();
                if !io.loading() {
                    let (rw, rh) = vk.readout_rgba(&mut buf);
                    w = rw;
                    h = rh;
                }
                io.section(*b"GXXB", 1, |io, _| {
                    w.state(io);
                    h.state(io);
                    io.blob(&mut buf);
                });
                if io.loading() {
                    vk.tex_cache.invalidate_all();
                }
            }
        }
    }
}
