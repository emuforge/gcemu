//! Hardware configuration, power-on parameters, and render settings.
//!
//! All state-bearing enums and structs implement [`forge_state::Stateful`] so
//! savestate sections are deterministic and version-checked from M1 onward.

use forge_state::{state_enum, state_struct};

use crate::clock::GEKKO_HZ;

/// Gekko CPU execution backend selection (`--cpu` / `cpu` setting).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CpuMode {
    /// Select native JIT when available on the host, falling back to interpreter.
    #[default]
    Automatic,
    /// Native `x86_64` or `AArch64` dynamic recompiler (`gc-jit`).
    Jit,
    /// Portable exact PowerPC 750CXe interpreter (`gc-cpu`).
    Interpreter,
}

/// Macronix DSP execution backend selection (`dsp` setting).
///
/// Defaults to high-level ucode emulation ([`DspMode::Hle`], matching Dolphin's default),
/// with hardware-accurate [`DspMode::Lle`] (`free_dsp_rom` v0.4) selectable as an option.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DspMode {
    /// Low-level Macronix DSP emulation with legal `free_dsp_rom` v0.4.
    Lle,
    /// High-level GameCube DSP ucode emulation (AX, Zelda, Card, Init, GBA; default).
    #[default]
    Hle,
}

/// Flipper GX renderer selection (`gpu` setting).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GpuMode {
    /// Prefer Vulkan 1.1+ hardware renderer, falling back to 1x software.
    #[default]
    Automatic,
    /// Vulkan 1.1+ threaded hardware renderer (`gc-gx-vk`).
    Vulkan,
    /// Exact 1x reference software renderer (`gc-gx`).
    Software,
}

/// Console hardware region override (`region` setting).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Region {
    /// Infer region from the disc header Game ID.
    #[default]
    Auto,
    /// North America (NTSC-U).
    NtscU,
    /// Japan (NTSC-J).
    NtscJ,
    /// Europe / Australia (PAL).
    Pal,
}

/// GameCube SRAM system language byte (`language` setting).
///
/// Numeric discriminants match `SramSettings::language` in hardware SRAM.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum Language {
    /// English (`0`).
    #[default]
    English = 0,
    /// German (`1`).
    German = 1,
    /// French (`2`).
    French = 2,
    /// Spanish (`3`).
    Spanish = 3,
    /// Italian (`4`).
    Italian = 4,
    /// Dutch (`5`).
    Dutch = 5,
}

impl Language {
    /// Converts this language to its hardware SRAM byte value.
    #[must_use]
    pub const fn to_sram_byte(self) -> u8 {
        self as u8
    }
}

/// Optical disc drive read/seek timing mode (`disc_speed` setting).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DiscSpeed {
    /// Authentic GameCube CAV optical drive speed and seek timing.
    #[default]
    Console,
    /// Instantaneous disc reads for faster loading.
    Fast,
}

/// Active Video Interface (VI) scanout standard.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VideoStandard {
    /// NTSC 59.94 Hz (`60_000 / 1_001` Hz, 480i or 480p).
    #[default]
    Ntsc,
    /// PAL 50 Hz (576i).
    Pal,
    /// PAL60 / EuRGB60 59.94 Hz (480i or 480p).
    Pal60,
}

impl VideoStandard {
    /// Exact frame rate as a `(numerator, denominator)` rational in Hz.
    #[must_use]
    pub const fn frame_rate_ratio(self) -> (u32, u32) {
        match self {
            Self::Ntsc | Self::Pal60 => (60_000, 1_001),
            Self::Pal => (50, 1),
        }
    }

    /// Nominal Gekko CPU cycles per video frame.
    #[must_use]
    pub const fn gekko_cycles_per_frame(self) -> u64 {
        let (num, den) = self.frame_rate_ratio();
        (GEKKO_HZ * den as u64) / num as u64
    }

    /// Returns true when running in 50 Hz PAL mode.
    #[must_use]
    pub const fn is_pal50(self) -> bool {
        matches!(self, Self::Pal)
    }
}

/// Texture filtering override (default-built extra; `Native` is zero-cost).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TextureFilter {
    /// Honor each GX texture unit's programmed filter mode.
    #[default]
    Native,
    /// Force linear texture filtering.
    Bilinear,
    /// Force nearest-neighbor texture filtering.
    Nearest,
}

/// Interlaced XFB deinterlacing mode (default-built extra; unused in 480p).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DeinterlaceMode {
    /// Line-doubling bob deinterlacing.
    #[default]
    Bob,
    /// Vertical field blending.
    Blend,
    /// Raw two-field weave.
    Weave,
}

/// Live-mutable rendering parameters passed to [`crate::GxBackend`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GxRenderConfig {
    /// Internal EFB resolution multiplier (`1`, `2`, `3`, `4`, `6`, or `8`).
    pub render_scale: u32,
    /// Enable FXAA post-process anti-aliasing.
    pub fxaa: bool,
    /// Maximum anisotropic filtering level (`1` = off, `2`, `4`, `8`, or `16`).
    pub anisotropy: u32,
    /// Texture filtering override (`Native` by default).
    pub texture_filter: TextureFilter,
    /// Interlaced deinterlacing mode (`Bob` by default).
    pub deinterlace: DeinterlaceMode,
}

impl Default for GxRenderConfig {
    fn default() -> Self {
        Self {
            render_scale: 1,
            fxaa: false,
            anisotropy: 1,
            texture_filter: TextureFilter::Native,
            deinterlace: DeinterlaceMode::Bob,
        }
    }
}

/// Deterministic power-on configuration for a GameCube machine instance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PowerOn {
    /// Console region (`Auto` resolves from loaded media).
    pub region: Region,
    /// Hardware SRAM system language.
    pub language: Language,
    /// Whether the Digital AV cable progressive-scan (480p) flag is set.
    pub progressive_scan: bool,
    /// Whether PAL titles enable EuRGB60 (60 Hz) in SRAM.
    pub pal60: bool,
    /// Initial GameCube RTC timestamp in seconds since 2000-01-01 00:00:00 UTC.
    pub rtc_gc_secs: u32,
    /// Deterministic seed for power-on RAM fill (`0` = zeroed).
    pub ram_seed: u64,
}

impl Default for PowerOn {
    fn default() -> Self {
        Self {
            region: Region::Auto,
            language: Language::English,
            progressive_scan: true,
            pal60: true,
            // Default fixed deterministic timestamp: 2004-01-01 00:00:00 UTC.
            rtc_gc_secs: 126_230_400,
            ram_seed: 0,
        }
    }
}

state_enum!(CpuMode { Automatic, Jit, Interpreter });
state_enum!(DspMode { Lle, Hle });
state_enum!(GpuMode { Automatic, Vulkan, Software });
state_enum!(Region { Auto, NtscU, NtscJ, Pal });
state_enum!(Language { English, German, French, Spanish, Italian, Dutch });
state_enum!(DiscSpeed { Console, Fast });
state_enum!(VideoStandard { Ntsc, Pal, Pal60 });
state_enum!(TextureFilter { Native, Bilinear, Nearest });
state_enum!(DeinterlaceMode { Bob, Blend, Weave });
state_struct!(PowerOn { region, language, progressive_scan, pal60, rtc_gc_secs, ram_seed });

#[cfg(test)]
mod tests {
    use forge_state::{StateIo, Stateful};

    use super::*;

    #[test]
    fn dsp_mode_defaults_to_lle() {
        assert_eq!(DspMode::default(), DspMode::Hle);
    }

    #[test]
    fn video_standard_cycle_counts_match_ntsc_and_pal() {
        assert_eq!(VideoStandard::Ntsc.gekko_cycles_per_frame(), 8_108_100);
        assert_eq!(VideoStandard::Pal60.gekko_cycles_per_frame(), 8_108_100);
        assert_eq!(VideoStandard::Pal.gekko_cycles_per_frame(), 9_720_000);
    }

    #[test]
    fn power_on_state_round_trip_and_pinned_shape() {
        let orig = PowerOn {
            region: Region::Pal,
            language: Language::French,
            progressive_scan: false,
            pal60: true,
            rtc_gc_secs: 0x1234_5678,
            ram_seed: 0xDEAD_BEEF,
        };
        let mut save_io = StateIo::save();
        let mut copy = orig;
        copy.state(&mut save_io);
        let bytes = save_io.into_bytes();

        let mut loaded = PowerOn::default();
        let mut load_io = StateIo::load(bytes);
        loaded.state(&mut load_io);
        assert_eq!(load_io.failed(), None);
        assert_eq!(loaded, orig);

        let mut probe = StateIo::probe();
        probe.section(*b"PWR0", 1, |io, _| PowerOn::default().state(io));
        assert_eq!(probe.shape(), "PWR0v1{1,1,1,1,4,8,}");
        assert_eq!(probe.shape_hash(), 0xB1AA_DD1F_71EB_41B7);
    }
}
