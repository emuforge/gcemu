//! Nintendo GameCube physical and standard virtual address map constants.
//!
//! Covers retail GameCube hardware only (24 MiB 1T-SRAM MEM1, 16 MiB ARAM,
//! 2 MiB EFB, locked L1 data cache window, and Flipper MMIO ranges at
//! `0x0C00_0000` / `0xCC00_0000`). Wii-only MEM2 and Hollywood registers are
//! excluded.

/// Retail GameCube main memory (1T-SRAM MEM1) size: 24 MiB (`0x0180_0000`).
pub const MEM1_SIZE: usize = 24 * 1024 * 1024;

/// Physical base address of MEM1.
pub const MEM1_PHYSICAL_BASE: u32 = 0x0000_0000;

/// Standard BAT-mapped cached virtual base address of MEM1.
pub const MEM1_CACHED_BASE: u32 = 0x8000_0000;

/// Standard BAT-mapped uncached virtual base address of MEM1.
pub const MEM1_UNCACHED_BASE: u32 = 0xC000_0000;

/// Auxiliary RAM (ARAM) size accessed via DSP DMA: 16 MiB (`0x0100_0000`).
pub const ARAM_SIZE: usize = 16 * 1024 * 1024;

/// Locked L1 data cache base virtual address (`HID2.LCE = 1`).
pub const LOCKED_L1_BASE: u32 = 0xE000_0000;

/// Locked L1 data cache size: 16 KiB (`0x0000_4000`).
pub const LOCKED_L1_SIZE: usize = 16 * 1024;

/// Locked L1 fastmem alias window size (256 KiB).
pub const LOCKED_L1_WINDOW_SIZE: usize = 0x0004_0000;

/// Embedded Framebuffer (EFB) physical base address.
pub const EFB_PHYSICAL_BASE: u32 = 0x0800_0000;

/// Embedded Framebuffer (EFB) standard uncached virtual base address.
pub const EFB_UNCACHED_BASE: u32 = 0xC800_0000;

/// Embedded Framebuffer (EFB) address window size (4 MiB).
pub const EFB_WINDOW_SIZE: u32 = 0x0040_0000;

/// Embedded Framebuffer width in pixels (`640`).
pub const EFB_WIDTH: u16 = 640;

/// Embedded Framebuffer height in pixels (`528`).
pub const EFB_HEIGHT: u16 = 528;

/// Flipper MMIO physical base address (`0x0C00_0000`).
pub const MMIO_PHYSICAL_BASE: u32 = 0x0C00_0000;

/// Flipper MMIO standard uncached virtual base address (`0xCC00_0000`).
pub const MMIO_UNCACHED_BASE: u32 = 0xCC00_0000;

/// Command Processor (CP) MMIO physical base (`0x0C00_0000`).
pub const CP_BASE: u32 = 0x0C00_0000;

/// Pixel Engine (PE) MMIO physical base (`0x0C00_1000`).
pub const PE_BASE: u32 = 0x0C00_1000;

/// Video Interface (VI) MMIO physical base (`0x0C00_2000`).
pub const VI_BASE: u32 = 0x0C00_2000;

/// Processor Interface (PI) MMIO physical base (`0x0C00_3000`).
pub const PI_BASE: u32 = 0x0C00_3000;

/// Memory Interface (MI) MMIO physical base (`0x0C00_4000`).
pub const MI_BASE: u32 = 0x0C00_4000;

/// Digital Signal Processor (DSP) MMIO physical base (`0x0C00_5000`).
pub const DSP_BASE: u32 = 0x0C00_5000;

/// DVD Drive Interface (DI) MMIO physical base (`0x0C00_6000`).
pub const DI_BASE: u32 = 0x0C00_6000;

/// Serial Interface (SI) MMIO physical base (`0x0C00_6400`).
pub const SI_BASE: u32 = 0x0C00_6400;

/// Expansion Interface (EXI) MMIO physical base (`0x0C00_6800`).
pub const EXI_BASE: u32 = 0x0C00_6800;

/// Audio Interface (AI) MMIO physical base (`0x0C00_6C00`).
pub const AI_BASE: u32 = 0x0C00_6C00;

/// GX Write Gather Pipe (WGP) FIFO physical base (`0x0C00_8000`).
pub const GX_FIFO_PHYSICAL_BASE: u32 = 0x0C00_8000;

/// GX Write Gather Pipe (WGP) FIFO standard uncached virtual address (`0xCC00_8000`).
pub const GX_FIFO_UNCACHED_BASE: u32 = 0xCC00_8000;

/// Standard GameCube 16 MiB (128 Mbit, 2043 usable blocks) Memory Card image size.
pub const MEMCARD_16MB_BYTES: usize = 16 * 1024 * 1024;
