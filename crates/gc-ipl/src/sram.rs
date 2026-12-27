//! Nintendo GameCube 64-byte SRAM and 32-bit RTC state.
//!
//! Matches the exact 68-byte (`0x44`) EXI Channel 0 Device 1 RTC + SRAM block
//! layout (libogc / Dolphin `Sram.h` and `Sram.cpp`):
//! - Bytes `0x00..0x04`: 32-bit big-endian RTC (seconds since 2000-01-01).
//! - Bytes `0x04..0x18`: `SramSettings` (checksums, EAD, RTC bias, VI offset,
//!   NTD/EuRGB60, language, flags).
//! - Bytes `0x18..0x44`: `SramSettingsEx` (Memory Card Slot A/B unlock flash
//!   IDs, wireless IDs, DI error code, flash ID checksums, GBS mode).

use forge_state::{StateIo, Stateful};
use gc_types::{Language, PowerOn, VideoStandard};

/// Unix timestamp of the GameCube RTC epoch (`2000-01-01 00:00:00 UTC`).
pub const GC_EPOCH_UNIX: u32 = 0x386D_4380;

/// Total size of the combined EXI RTC (4 B) + SRAM (64 B) register block.
pub const SRAM_TOTAL_SIZE: usize = 0x44;

/// Size of the 64-byte battery-backed SRAM portion (`bytes[0x04..0x44]`).
pub const SRAM_DATA_SIZE: usize = 0x40;

/// SRAM `flags` bit 2: stereo audio enabled (`0` = mono, `1` = stereo).
pub const SRAM_FLAGS_STEREO: u8 = 1 << 2;

/// SRAM `flags` bit 3: initial out-of-box setup completed.
pub const SRAM_FLAGS_OOBE_DONE: u8 = 1 << 3;

/// SRAM `flags` bit 6: always boot to IPL menu even with disc inserted.
pub const SRAM_FLAGS_BOOT_TO_MENU: u8 = 1 << 6;

/// SRAM `flags` bit 7: progressive scan (480p) prompt/flag enabled.
pub const SRAM_FLAGS_PROGRESSIVE_SCAN: u8 = 1 << 7;

/// SRAM `ntd` byte (`0x15`) bit 6: PAL60 / EuRGB60 mode enabled.
pub const SRAM_NTD_EURGB60: u8 = 1 << 6;

/// Byte offsets within the 68-byte RTC + SRAM blob.
mod off {
    pub const RTC: usize = 0x00;
    pub const CHECKSUM: usize = 0x04;
    pub const CHECKSUM_INV: usize = 0x06;
    pub const RTC_BIAS: usize = 0x10;
    pub const VI_HOFFSET: usize = 0x14;
    pub const NTD: usize = 0x15;
    pub const LANGUAGE: usize = 0x16;
    pub const FLAGS: usize = 0x17;
    pub const FLASH_ID_A: usize = 0x18;
    pub const FLASH_ID_B: usize = 0x24;
    pub const FLASH_ID_CSUM: usize = 0x3E;
}

/// 68-byte GameCube RTC + SRAM state accessed over EXI Channel 0 Device 1.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sram {
    /// Raw 68-byte RTC (`0x00..0x04`) + SRAM (`0x04..0x44`) memory image.
    pub raw: [u8; SRAM_TOTAL_SIZE],
}

impl Default for Sram {
    fn default() -> Self {
        Self::from_power_on(PowerOn::default(), VideoStandard::Ntsc)
    }
}

impl Sram {
    /// Constructs a valid GameCube RTC + SRAM image from [`PowerOn`] settings.
    #[must_use]
    pub fn from_power_on(power_on: PowerOn, video: VideoStandard) -> Self {
        let mut sram = Self { raw: [0u8; SRAM_TOTAL_SIZE] };

        // Default flash IDs and checksums matching Dolphin's clean template.
        sram.raw[off::FLASH_ID_A..off::FLASH_ID_A + 12].copy_from_slice(b"GCEMUSLOT__A");
        sram.raw[off::FLASH_ID_B..off::FLASH_ID_B + 12].copy_from_slice(b"GCEMUSLOT__B");
        sram.raw[off::FLASH_ID_CSUM] = 0x6E;
        sram.raw[off::FLASH_ID_CSUM + 1] = 0x6D;

        sram.set_rtc(power_on.rtc_gc_secs);
        sram.set_rtc_bias(0);
        sram.set_vi_horizontal_offset(0);
        sram.set_language(power_on.language);

        // Match Dolphin `Sram.cpp`: initial SRAM sets `0x20 | OOBE_DONE | STEREO`
        // with `SRAM_FLAGS_PROGRESSIVE_SCAN` (bit 7) cleared so Nintendo SDK titles
        // do not pop up the Progressive Scan prompt on every launch. Holding B at
        // boot still works whenever `VI_DTV_STATUS` reports a component cable.
        let flags = 0x20 | SRAM_FLAGS_OOBE_DONE | SRAM_FLAGS_STEREO;
        sram.raw[off::FLAGS] = flags;

        let eurgb60 = power_on.pal60 && matches!(video, VideoStandard::Pal60);
        sram.set_eurgb60(eurgb60);

        sram.fix_checksums();
        sram
    }

    /// Reads the 32-bit big-endian RTC value (seconds since 2000-01-01).
    #[must_use]
    pub fn rtc(&self) -> u32 {
        u32::from_be_bytes([
            self.raw[off::RTC],
            self.raw[off::RTC + 1],
            self.raw[off::RTC + 2],
            self.raw[off::RTC + 3],
        ])
    }

    /// Writes the 32-bit big-endian RTC value (seconds since 2000-01-01).
    pub fn set_rtc(&mut self, secs_since_2000: u32) {
        self.raw[off::RTC..off::RTC + 4].copy_from_slice(&secs_since_2000.to_be_bytes());
    }

    /// Reads the 32-bit big-endian RTC counter bias.
    #[must_use]
    pub fn rtc_bias(&self) -> u32 {
        u32::from_be_bytes([
            self.raw[off::RTC_BIAS],
            self.raw[off::RTC_BIAS + 1],
            self.raw[off::RTC_BIAS + 2],
            self.raw[off::RTC_BIAS + 3],
        ])
    }

    /// Sets the 32-bit big-endian RTC counter bias (call [`Self::fix_checksums`]
    /// after editing settings fields).
    pub fn set_rtc_bias(&mut self, bias: u32) {
        self.raw[off::RTC_BIAS..off::RTC_BIAS + 4].copy_from_slice(&bias.to_be_bytes());
    }

    /// Reads the signed VI horizontal display offset byte.
    #[must_use]
    pub const fn vi_horizontal_offset(&self) -> i8 {
        self.raw[off::VI_HOFFSET] as i8
    }

    /// Sets the signed VI horizontal display offset byte.
    pub fn set_vi_horizontal_offset(&mut self, offset: i8) {
        self.raw[off::VI_HOFFSET] = offset as u8;
    }

    /// Returns whether the PAL60 / EuRGB60 bit is set in `ntd`.
    #[must_use]
    pub const fn eurgb60(&self) -> bool {
        (self.raw[off::NTD] & SRAM_NTD_EURGB60) != 0
    }

    /// Sets or clears the PAL60 / EuRGB60 bit in `ntd`.
    pub fn set_eurgb60(&mut self, enabled: bool) {
        if enabled {
            self.raw[off::NTD] |= SRAM_NTD_EURGB60;
        } else {
            self.raw[off::NTD] &= !SRAM_NTD_EURGB60;
        }
    }

    /// Returns the raw hardware SRAM language byte (`0..=5`).
    #[must_use]
    pub const fn language_byte(&self) -> u8 {
        self.raw[off::LANGUAGE]
    }

    /// Sets the hardware SRAM language byte from [`Language`].
    pub fn set_language(&mut self, language: Language) {
        self.raw[off::LANGUAGE] = language.to_sram_byte();
    }

    /// Returns the SRAM `flags` byte (`0x17`).
    #[must_use]
    pub const fn flags(&self) -> u8 {
        self.raw[off::FLAGS]
    }

    /// Returns whether progressive scan (`SRAM_FLAGS_PROGRESSIVE_SCAN`) is set.
    #[must_use]
    pub const fn progressive_scan(&self) -> bool {
        (self.raw[off::FLAGS] & SRAM_FLAGS_PROGRESSIVE_SCAN) != 0
    }

    /// Sets or clears the progressive scan flag (`SRAM_FLAGS_PROGRESSIVE_SCAN`).
    /// Call [`Self::fix_checksums`] after editing settings fields.
    pub fn set_progressive_scan(&mut self, enabled: bool) {
        if enabled {
            self.raw[off::FLAGS] |= SRAM_FLAGS_PROGRESSIVE_SCAN;
        } else {
            self.raw[off::FLAGS] &= !SRAM_FLAGS_PROGRESSIVE_SCAN;
        }
    }

    /// Returns whether stereo output (`SRAM_FLAGS_STEREO`) is set.
    #[must_use]
    pub const fn stereo(&self) -> bool {
        (self.raw[off::FLAGS] & SRAM_FLAGS_STEREO) != 0
    }

    /// Reads the stored big-endian `(checksum, checksum_inv)` pair.
    #[must_use]
    pub fn checksums(&self) -> (u16, u16) {
        let csum = u16::from_be_bytes([self.raw[off::CHECKSUM], self.raw[off::CHECKSUM + 1]]);
        let inv =
            u16::from_be_bytes([self.raw[off::CHECKSUM_INV], self.raw[off::CHECKSUM_INV + 1]]);
        (csum, inv)
    }

    /// Computes the hardware 16-bit big-endian additive `(checksum, checksum_inv)`
    /// over `rtc_bias..settings_ex` (`raw[0x10..0x18]`).
    #[must_use]
    pub fn compute_checksums(&self) -> (u16, u16) {
        let mut checksum: u16 = 0;
        let mut checksum_inv: u16 = 0;
        for &[hi, lo] in self.raw[off::RTC_BIAS..off::FLASH_ID_A].as_chunks::<2>().0 {
            let word = u16::from_be_bytes([hi, lo]);
            checksum = checksum.wrapping_add(word);
            checksum_inv = checksum_inv.wrapping_add(!word);
        }
        (checksum, checksum_inv)
    }

    /// Updates `checksum` and `checksum_inv` in place.
    pub fn fix_checksums(&mut self) {
        let (csum, inv) = self.compute_checksums();
        self.raw[off::CHECKSUM..off::CHECKSUM + 2].copy_from_slice(&csum.to_be_bytes());
        self.raw[off::CHECKSUM_INV..off::CHECKSUM_INV + 2].copy_from_slice(&inv.to_be_bytes());
    }

    /// Returns true when the stored SRAM checksums match [`Self::compute_checksums`].
    #[must_use]
    pub fn checksums_valid(&self) -> bool {
        self.checksums() == self.compute_checksums()
    }

    /// Computes and stores the Memory Card unlock flash ID and its checksum in
    /// `SramSettingsEx` for `slot` (`0` = Slot A, `1` = Slot B) from the card's
    /// first 20 header bytes (matching Dolphin `SetCardFlashID`).
    pub fn set_card_flash_id(&mut self, slot: usize, header_20b: &[u8; 20]) {
        if slot > 1 {
            return;
        }
        let mut rand = u64::from_be_bytes([
            header_20b[12],
            header_20b[13],
            header_20b[14],
            header_20b[15],
            header_20b[16],
            header_20b[17],
            header_20b[18],
            header_20b[19],
        ]);
        let base = if slot == 0 { off::FLASH_ID_A } else { off::FLASH_ID_B };
        let mut csum: u8 = 0;
        for i in 0..12 {
            rand = (rand.wrapping_mul(0x41C6_4E6D).wrapping_add(0x3039)) >> 16;
            let val = header_20b[i].wrapping_sub((rand & 0xFF) as u8);
            self.raw[base + i] = val;
            csum = csum.wrapping_add(val);
            rand = (rand.wrapping_mul(0x41C6_4E6D).wrapping_add(0x3039)) >> 16;
            rand &= 0x7FFF;
        }
        self.raw[off::FLASH_ID_CSUM + slot] = csum ^ 0xFF;
    }
}

impl Stateful for Sram {
    fn state(&mut self, io: &mut StateIo) {
        io.section(*b"SRAM", 1, |io, _| {
            for b in &mut self.raw {
                io.io(b);
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_sram_checksum_matches_dolphin_template_math() {
        let power = PowerOn {
            language: Language::English,
            progressive_scan: false,
            pal60: false,
            rtc_gc_secs: 0,
            ..PowerOn::default()
        };
        let sram = Sram::from_power_on(power, VideoStandard::Ntsc);
        assert!(sram.checksums_valid());
        // With flags = 0x2C (0x20 | OOBE | Stereo) and all other settings zero:
        assert_eq!(sram.flags(), 0x2C);
        assert_eq!(sram.checksums(), (0x002C, 0xFFD0));
    }

    #[test]
    fn sram_encodes_progressive_pal60_language_and_rtc() {
        let power = PowerOn {
            region: gc_types::Region::Pal,
            language: Language::German,
            progressive_scan: true,
            pal60: true,
            rtc_gc_secs: 0x0789_ABCD,
            ram_seed: 0,
        };
        let mut sram = Sram::from_power_on(power, VideoStandard::Pal60);
        assert!(sram.checksums_valid());
        assert_eq!(sram.rtc(), 0x0789_ABCD);
        assert_eq!(sram.language_byte(), Language::German.to_sram_byte());
        assert!(
            !sram.progressive_scan(),
            "initial SRAM leaves bit 7 cleared to avoid boot progressive-scan prompts"
        );
        assert!(sram.stereo());
        assert!(sram.eurgb60());

        sram.set_progressive_scan(true);
        sram.fix_checksums();
        assert!(sram.progressive_scan());
        assert!(sram.checksums_valid());
    }

    #[test]
    fn sram_state_round_trips_with_pinned_shape() {
        let orig = Sram::from_power_on(PowerOn::default(), VideoStandard::Ntsc);
        let mut save = StateIo::save();
        let mut copy = orig.clone();
        copy.state(&mut save);

        let mut loaded = Sram { raw: [0; SRAM_TOTAL_SIZE] };
        let mut load = StateIo::load(save.into_bytes());
        loaded.state(&mut load);
        assert_eq!(load.failed(), None);
        assert_eq!(loaded, orig);

        let mut probe = StateIo::probe();
        Sram::default().state(&mut probe);
        assert_eq!(probe.shape_hash(), 0x34C3_8558_49A3_2613);
    }

    #[test]
    fn set_card_flash_id_derives_deterministic_id_and_checksum() {
        let mut sram = Sram::default();
        let header = [
            0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x11, 0x22,
            0x33, 0x44, 0x55, 0x66, 0x77, 0x88,
        ];
        sram.set_card_flash_id(0, &header);
        let sum: u8 = sram.raw[off::FLASH_ID_A..off::FLASH_ID_A + 12]
            .iter()
            .fold(0u8, |acc, &b| acc.wrapping_add(b));
        assert_eq!(sram.raw[off::FLASH_ID_CSUM], sum ^ 0xFF);
        assert_ne!(&sram.raw[off::FLASH_ID_A..off::FLASH_ID_A + 12], b"GCEMUSLOT__A");
    }
}
