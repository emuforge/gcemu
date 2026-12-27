//! Built-in HLE Nintendo GameCube IPL replacement, EXI IPL/SRAM/RTC device,
//! DOL/ELF loaders, and legal Apache-2.0 Droid Sans replacement fonts.
//!
//! No proprietary Nintendo IPL ROM is shipped or required (Commandment 3).
//! Games boot directly through HLE BS1/BS2 (`OSLowMem` setup + native
//! Apploader execution or direct DOL/ELF sideloading) and read legal
//! replacement Shift-JIS / Windows-1252 fonts from EXI Channel 0 Device 1.
#![forbid(unsafe_code)]

pub mod boot;
pub mod exec;
pub mod exi;
pub mod fonts;
pub mod lowmem;
pub mod sram;

pub use boot::{
    APPLOADER_DISC_OFFSET, APPLOADER_LOAD_ADDR, APPLOADER_STUB_ADDR, ApploaderHeader,
    ApploaderPhase, ApploaderReadRequest, ApploaderSession, InitialCpuState, OSREPORT_STUB_ADDR,
    build_apploader_boot_stub, prepare_apploader_boot,
};
pub use exec::{DolImage, ElfImage, ExecError};
pub use exi::{ExiIplDevice, ExiIplRange};
pub use fonts::{
    FONT_ANSI_OFFSET, FONT_JAPANESE, FONT_JAPANESE_CRC32, FONT_JAPANESE_SIZE, FONT_SJIS_OFFSET,
    FONT_WESTERN, FONT_WESTERN_CRC32, FONT_WESTERN_SIZE, IPL_ROM_SIZE, crc32, descramble,
};
pub use lowmem::{
    BOOT_MAGIC, CONSOLE_TYPE_DEVKIT, CONSOLE_TYPE_RETAIL, DiscBootInfo, LowMemConfig,
    populate_lowmem, write_default_exception_handlers,
};
pub use sram::{
    GC_EPOCH_UNIX, SRAM_DATA_SIZE, SRAM_FLAGS_BOOT_TO_MENU, SRAM_FLAGS_OOBE_DONE,
    SRAM_FLAGS_PROGRESSIVE_SCAN, SRAM_FLAGS_STEREO, SRAM_NTD_EURGB60, SRAM_TOTAL_SIZE, Sram,
};

use gc_types::{PowerOn, VideoStandard};

/// Convenience facade bundling the built-in HLE IPL configuration and its
/// EXI Channel 0 Device 1 state.
#[derive(Clone, Debug)]
pub struct HleIpl {
    /// Active power-on configuration applied to SRAM, RTC, and `OSLowMem`.
    pub power_on: PowerOn,
    /// EXI Channel 0 Device 1 (IPL ROM, SRAM, RTC, UART).
    pub exi: ExiIplDevice,
}

impl Default for HleIpl {
    fn default() -> Self {
        Self::new(PowerOn::default())
    }
}

impl HleIpl {
    /// Creates a new HLE IPL instance for the given [`PowerOn`] configuration.
    #[must_use]
    pub fn new(power_on: PowerOn) -> Self {
        let video = match power_on.region {
            gc_types::Region::Pal => {
                if power_on.pal60 {
                    VideoStandard::Pal60
                } else {
                    VideoStandard::Pal
                }
            }
            _ => VideoStandard::Ntsc,
        };
        Self { power_on, exi: ExiIplDevice::new(power_on, video) }
    }

    /// Re-initializes the HLE IPL and EXI device for a fresh boot.
    pub fn reset(&mut self, power_on: PowerOn, video: VideoStandard) {
        self.power_on = power_on;
        self.exi.reset(power_on, video);
    }
}
