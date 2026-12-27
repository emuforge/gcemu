//! GameCube `OSLowMem` (`0x8000_0000..0x8000_3100`) initialization.
//!
//! Populates the low-memory boot structures that retail Nintendo GameCube SDK
//! titles and homebrew expect BS1/BS2 to establish before jumping to the
//! Apploader or main executable.

use gc_types::clock::{FLIPPER_BUS_HZ, GEKKO_HZ, TIMEBASE_HZ};
use gc_types::map::{ARAM_SIZE, MEM1_SIZE};
use gc_types::{PowerOn, VideoStandard};

/// Boot-from-IPL magic written at `0x8000_0020` (`0x0D15_EA5E`).
pub const BOOT_MAGIC: u32 = 0x0D15_EA5E;

/// Retail GameCube console type written at `0x8000_002C` (`0x0000_0001`).
pub const CONSOLE_TYPE_RETAIL: u32 = 0x0000_0001;

/// Latest GameCube DevKit console type (`0x1000_0006`).
pub const CONSOLE_TYPE_DEVKIT: u32 = 0x1000_0006;

/// PowerPC `rfi` instruction (`0x4C00_0064`) installed at default exception
/// vectors before the game installs its own OS handlers.
pub const PPC_RFI: u32 = 0x4C00_0064;

/// Default `OSLowMem` physical/virtual offset constants (relative to `0x8000_0000`).
pub mod offsets {
    /// Disc ID / `boot.bin` header copy (`0x0000..0x0020`).
    pub const DISC_ID: usize = 0x0000;
    /// Boot magic (`0x0D15_EA5E`).
    pub const BOOT_MAGIC: usize = 0x0020;
    /// Version (`1`).
    pub const VERSION: usize = 0x0024;
    /// Physical MEM1 size (`0x0180_0000` = 24 MiB).
    pub const PHYSICAL_MEM_SIZE: usize = 0x0028;
    /// Console type (`0x0000_0001` retail).
    pub const CONSOLE_TYPE: usize = 0x002C;
    /// Arena low watermark.
    pub const ARENA_LO: usize = 0x0030;
    /// Arena high watermark.
    pub const ARENA_HI: usize = 0x0034;
    /// FST address in virtual MEM1 (`0x8000_0000+`).
    pub const FST_LOCATION: usize = 0x0038;
    /// FST max length in bytes.
    pub const FST_MAX_LENGTH: usize = 0x003C;
    /// VI TV format (`0` = NTSC, `1` = PAL, `2` = MPAL, `5` = EURGB60).
    pub const TV_FORMAT: usize = 0x00CC;
    /// ARAM size (`0x0100_0000` = 16 MiB).
    pub const ARAM_SIZE: usize = 0x00D0;
    /// Simulated memory size (`0x0180_0000` = 24 MiB).
    pub const SIMULATED_MEM_SIZE: usize = 0x00F0;
    /// Pointer to `bi2.bin` in virtual MEM1 (`0x817F_E000`).
    pub const BI2_ADDR: usize = 0x00F4;
    /// Flipper bus clock in Hz (`162_000_000`).
    pub const BUS_CLOCK: usize = 0x00F8;
    /// Gekko CPU clock in Hz (`486_000_000`).
    pub const CPU_CLOCK: usize = 0x00FC;
    /// 64-bit boot Timebase ticks (`rtc_gc_secs * 40_500_000`).
    pub const BOOT_TIMEBASE: usize = 0x30D8;
    /// Progressive scan / console flags word (`0x30E4`).
    pub const PROGRESSIVE_FLAG: usize = 0x30E4;
}

/// Default virtual address where `bi2.bin` (8 KiB) is placed in MEM1.
pub const DEFAULT_BI2_ADDR: u32 = 0x817F_E000;

/// Default virtual Arena High address (just below `bi2.bin`).
pub const DEFAULT_ARENA_HI: u32 = 0x817F_E000;

/// Default virtual Arena Low address for standalone executables.
pub const DEFAULT_ARENA_LO: u32 = 0x8000_3100;

/// Standard GameCube PowerPC exception vector physical addresses initialized to `rfi`.
pub const EXCEPTION_VECTORS: [usize; 15] = [
    0x0100, 0x0200, 0x0300, 0x0400, 0x0500, 0x0600, 0x0700, 0x0800, 0x0900, 0x0C00, 0x0D00, 0x0F00,
    0x1300, 0x1400, 0x1700,
];

/// Parsed disc header metadata needed to populate `OSLowMem`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DiscBootInfo {
    /// First 32 bytes of `boot.bin` (Game ID, Maker, Disc#, Ver, streaming flags, GC magic).
    pub disc_id_header: [u8; 0x20],
    /// Optional full `bi2.bin` payload (up to 8 KiB) copied into MEM1 at `bi2_addr`.
    pub bi2: Option<Vec<u8>>,
    /// Virtual FST address (`0` if Apploader will load FST).
    pub fst_addr: u32,
    /// FST maximum size in bytes (`0` if Apploader will load FST).
    pub fst_max_size: u32,
}

/// Parameters controlling `OSLowMem` population.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LowMemConfig {
    /// Console power-on configuration.
    pub power_on: PowerOn,
    /// Active video scanout standard (`Ntsc`, `Pal`, or `Pal60`).
    pub video: VideoStandard,
    /// Console type ID written to `0x8000_002C` (defaults to [`CONSOLE_TYPE_RETAIL`]).
    pub console_type: u32,
    /// Optional disc header / `bi2.bin` metadata (`None` for standalone DOL/ELF).
    pub disc: Option<DiscBootInfo>,
}

impl Default for LowMemConfig {
    fn default() -> Self {
        Self {
            power_on: PowerOn::default(),
            video: VideoStandard::Ntsc,
            console_type: CONSOLE_TYPE_RETAIL,
            disc: None,
        }
    }
}

/// Converts a [`VideoStandard`] to the GameCube `OSLowMem` TV format code
/// written at `0x8000_00CC`.
#[must_use]
pub const fn tv_format_code(video: VideoStandard) -> u32 {
    match video {
        VideoStandard::Ntsc => 0,
        VideoStandard::Pal => 1,
        VideoStandard::Pal60 => 5,
    }
}

fn write_be32(mem1: &mut [u8], offset: usize, value: u32) {
    if offset + 4 <= mem1.len() {
        mem1[offset..offset + 4].copy_from_slice(&value.to_be_bytes());
    }
}

fn write_be64(mem1: &mut [u8], offset: usize, value: u64) {
    if offset + 8 <= mem1.len() {
        mem1[offset..offset + 8].copy_from_slice(&value.to_be_bytes());
    }
}

/// Installs default `rfi` (`0x4C00_0064`) instructions at all 15 GameCube
/// PowerPC exception vector offsets in `mem1`.
pub fn write_default_exception_handlers(mem1: &mut [u8]) {
    for addr in EXCEPTION_VECTORS {
        write_be32(mem1, addr, PPC_RFI);
    }
}

/// Populates `OSLowMem` (`0x8000_0000..0x8000_3100`) and optional `bi2.bin` in
/// physical 24 MiB `mem1`.
pub fn populate_lowmem(mem1: &mut [u8], cfg: &LowMemConfig) {
    let mem_size = mem1.len().min(MEM1_SIZE) as u32;

    if let Some(disc) = &cfg.disc {
        if mem1.len() >= 0x20 {
            mem1[offsets::DISC_ID..offsets::DISC_ID + 0x20].copy_from_slice(&disc.disc_id_header);
        }
        if let Some(bi2) = &disc.bi2 {
            let bi2_phys = (DEFAULT_BI2_ADDR & 0x3FFF_FFFF) as usize;
            let len = bi2.len().min(0x2000);
            if bi2_phys + len <= mem1.len() {
                mem1[bi2_phys..bi2_phys + len].copy_from_slice(&bi2[..len]);
                write_be32(mem1, offsets::BI2_ADDR, DEFAULT_BI2_ADDR);
            }
        }
        write_be32(mem1, offsets::FST_LOCATION, disc.fst_addr);
        write_be32(mem1, offsets::FST_MAX_LENGTH, disc.fst_max_size);
    }

    write_be32(mem1, offsets::BOOT_MAGIC, BOOT_MAGIC);
    write_be32(mem1, offsets::VERSION, 1);
    write_be32(mem1, offsets::PHYSICAL_MEM_SIZE, mem_size);
    write_be32(mem1, offsets::CONSOLE_TYPE, cfg.console_type);
    write_be32(mem1, offsets::ARENA_LO, DEFAULT_ARENA_LO);

    let arena_hi = match &cfg.disc {
        Some(disc) if disc.fst_addr != 0 => disc.fst_addr,
        _ => DEFAULT_ARENA_HI,
    };
    write_be32(mem1, offsets::ARENA_HI, arena_hi);

    write_be32(mem1, offsets::TV_FORMAT, tv_format_code(cfg.video));
    write_be32(mem1, offsets::ARAM_SIZE, ARAM_SIZE as u32);
    write_be32(mem1, offsets::SIMULATED_MEM_SIZE, mem_size);
    write_be32(mem1, offsets::BUS_CLOCK, FLIPPER_BUS_HZ as u32);
    write_be32(mem1, offsets::CPU_CLOCK, GEKKO_HZ as u32);

    let boot_tb = u64::from(cfg.power_on.rtc_gc_secs).wrapping_mul(TIMEBASE_HZ);
    write_be64(mem1, offsets::BOOT_TIMEBASE, boot_tb);
    // Match Dolphin `Boot_BS2Emu.cpp`: leave progressive flag zeroed at boot so
    // Nintendo SDK titles do not force the Progressive Scan prompt on launch.
    write_be32(mem1, offsets::PROGRESSIVE_FLAG, 0);

    write_default_exception_handlers(mem1);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read_be32(mem: &[u8], off: usize) -> u32 {
        u32::from_be_bytes([mem[off], mem[off + 1], mem[off + 2], mem[off + 3]])
    }

    fn read_be64(mem: &[u8], off: usize) -> u64 {
        let mut b = [0u8; 8];
        b.copy_from_slice(&mem[off..off + 8]);
        u64::from_be_bytes(b)
    }

    #[test]
    fn populate_lowmem_writes_expected_retail_gc_fields_and_vectors() {
        let mut mem1 = vec![0u8; MEM1_SIZE];
        let mut disc_hdr = [0u8; 0x20];
        disc_hdr[..6].copy_from_slice(b"GM4E01");
        disc_hdr[0x1C..0x20].copy_from_slice(&0xC233_9F3Du32.to_be_bytes());
        let bi2 = vec![0xA5u8; 0x2000];

        let cfg = LowMemConfig {
            power_on: PowerOn { rtc_gc_secs: 100, progressive_scan: true, ..PowerOn::default() },
            video: VideoStandard::Ntsc,
            console_type: CONSOLE_TYPE_RETAIL,
            disc: Some(DiscBootInfo {
                disc_id_header: disc_hdr,
                bi2: Some(bi2),
                fst_addr: 0x8170_0000,
                fst_max_size: 0x0002_0000,
            }),
        };

        populate_lowmem(&mut mem1, &cfg);

        assert_eq!(&mem1[0..6], b"GM4E01");
        assert_eq!(read_be32(&mem1, offsets::BOOT_MAGIC), BOOT_MAGIC);
        assert_eq!(read_be32(&mem1, offsets::PHYSICAL_MEM_SIZE), MEM1_SIZE as u32);
        assert_eq!(read_be32(&mem1, offsets::SIMULATED_MEM_SIZE), MEM1_SIZE as u32);
        assert_eq!(read_be32(&mem1, offsets::CONSOLE_TYPE), CONSOLE_TYPE_RETAIL);
        assert_eq!(read_be32(&mem1, offsets::TV_FORMAT), 0);
        assert_eq!(read_be32(&mem1, offsets::ARAM_SIZE), ARAM_SIZE as u32);
        assert_eq!(read_be32(&mem1, offsets::BUS_CLOCK), 162_000_000);
        assert_eq!(read_be32(&mem1, offsets::CPU_CLOCK), 486_000_000);
        assert_eq!(read_be32(&mem1, offsets::FST_LOCATION), 0x8170_0000);
        assert_eq!(read_be32(&mem1, offsets::FST_MAX_LENGTH), 0x0002_0000);
        assert_eq!(read_be32(&mem1, offsets::ARENA_HI), 0x8170_0000);
        assert_eq!(read_be32(&mem1, offsets::BI2_ADDR), DEFAULT_BI2_ADDR);
        assert_eq!(mem1[(DEFAULT_BI2_ADDR & 0x3FFF_FFFF) as usize], 0xA5);
        assert_eq!(read_be64(&mem1, offsets::BOOT_TIMEBASE), 100 * TIMEBASE_HZ);
        assert_eq!(read_be32(&mem1, offsets::PROGRESSIVE_FLAG), 0);

        for vec_addr in EXCEPTION_VECTORS {
            assert_eq!(read_be32(&mem1, vec_addr), PPC_RFI);
        }
    }
}
