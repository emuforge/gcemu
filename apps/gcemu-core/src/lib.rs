//! Nintendo GameCube dual-export core library: `forge-c` (`emuforge_*`, v0.7
//! with zero-copy DMA-BUF and macOS `IOSurface` streaming) and `forge-libretro`
//! (`retro_*`).
//!
//! All emulation logic and assets live in [`gcemu`].

forge_c::export!(gcemu::CORE, gcemu::ASSETS);
forge_libretro::export!(gcemu::CORE);

#[cfg(test)]
mod tests;
