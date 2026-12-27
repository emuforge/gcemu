//! Embedded legal free DSP ROMs (v0.4) and checksum utilities.
//!
//! Uses Dolphin's clean-room legal replacement DSP IROM (`dsp_rom.bin`, 8 KiB)
//! and resampling coefficient DROM (`dsp_coef.bin`, 4 KiB) v0.4 (GPL-2.0-or-later,
//! authored by LM, delroth, stgn, ligfx, Tilka, and Pokechu22). No proprietary
//! Nintendo DSP ROM data is embedded or required.

/// Raw big-endian bytes of Dolphin's legal free DSP IROM v0.4 (8,192 bytes).
pub const DSP_IROM_BYTES: &[u8; 8192] = include_bytes!("../data/dsp_rom.bin");

/// Raw big-endian bytes of Dolphin's legal free DSP DROM / coefficient table v0.4 (4,096 bytes).
pub const DSP_COEF_BYTES: &[u8; 4096] = include_bytes!("../data/dsp_coef.bin");

/// Number of 16-bit words in DSP IROM (`0x1000` = 4,096 words = 8 KiB).
pub const DSP_IROM_WORDS: usize = 0x1000;

/// Number of 16-bit words in DSP IRAM (`0x1000` = 4,096 words = 8 KiB).
pub const DSP_IRAM_WORDS: usize = 0x1000;

/// Number of 16-bit words in DSP DRAM (`0x1000` = 4,096 words = 8 KiB).
pub const DSP_DRAM_WORDS: usize = 0x1000;

/// Number of 16-bit words in DSP DROM / coefficient ROM (`0x0800` = 2,048 words = 4 KiB).
pub const DSP_COEF_WORDS: usize = 0x0800;

/// Expected Adler-32 checksum of byte-swapped (`u16` LE) free DSP IROM v0.4.
pub const FREE_DSP_IROM_V04_ADLER32: u32 = 0xe789_b5a5;

/// Expected Adler-32 checksum of byte-swapped (`u16` LE) free DSP DROM v0.4.
pub const FREE_DSP_COEF_V04_ADLER32: u32 = 0xa4a5_75f5;

/// Computes the standard Adler-32 checksum of `data`.
#[must_use]
pub fn adler32(data: &[u8]) -> u32 {
    const MOD_ADLER: u32 = 65_521;
    let mut s1: u32 = 1;
    let mut s2: u32 = 0;
    for &byte in data {
        s1 = (s1 + u32::from(byte)) % MOD_ADLER;
        s2 = (s2 + s1) % MOD_ADLER;
    }
    (s2 << 16) | s1
}

/// Computes the Adler-32 checksum over 16-bit big-endian words after swapping
/// each word to little-endian (matching Dolphin's `DSPCore::VerifyRoms` hash).
#[must_use]
pub fn adler32_swapped_u16(data: &[u8]) -> u32 {
    const MOD_ADLER: u32 = 65_521;
    let mut s1: u32 = 1;
    let mut s2: u32 = 0;
    for &[hi, lo] in data.as_chunks::<2>().0 {
        s1 = (s1 + u32::from(lo)) % MOD_ADLER;
        s2 = (s2 + s1) % MOD_ADLER;
        s1 = (s1 + u32::from(hi)) % MOD_ADLER;
        s2 = (s2 + s1) % MOD_ADLER;
    }
    (s2 << 16) | s1
}

/// Computes the Adler-32 checksum of a slice of host `u16` words in little-endian
/// byte order (matching Dolphin's `VerifyRoms` on `dsp.irom` / `dsp.coef`).
#[must_use]
pub fn adler32_u16_le(words: &[u16]) -> u32 {
    const MOD_ADLER: u32 = 65_521;
    let mut s1: u32 = 1;
    let mut s2: u32 = 0;
    for &w in words {
        let [lo, hi] = w.to_le_bytes();
        s1 = (s1 + u32::from(lo)) % MOD_ADLER;
        s2 = (s2 + s1) % MOD_ADLER;
        s1 = (s1 + u32::from(hi)) % MOD_ADLER;
        s2 = (s2 + s1) % MOD_ADLER;
    }
    (s2 << 16) | s1
}

/// Computes Dolphin's `HashEctor` 32-bit digest used to identify GameCube DSP
/// microcode images in HLE mode.
#[must_use]
pub fn hash_ector(data: &[u8]) -> u32 {
    let mut crc: u32 = 0;
    for &b in data {
        crc ^= u32::from(b);
        crc = crc.rotate_left(3);
    }
    crc
}

/// Loads the embedded legal free DSP IROM v0.4 into a 4,096-word instruction ROM.
#[must_use]
pub fn load_irom() -> Box<[u16; DSP_IROM_WORDS]> {
    let mut out = Box::new([0u16; DSP_IROM_WORDS]);
    for (dst, &[hi, lo]) in out.iter_mut().zip(DSP_IROM_BYTES.as_chunks::<2>().0) {
        *dst = u16::from_be_bytes([hi, lo]);
    }
    out
}

/// Loads the embedded legal free DSP DROM v0.4 into a 2,048-word coefficient table.
#[must_use]
pub fn load_coef() -> Box<[u16; DSP_COEF_WORDS]> {
    let mut out = Box::new([0u16; DSP_COEF_WORDS]);
    for (dst, &[hi, lo]) in out.iter_mut().zip(DSP_COEF_BYTES.as_chunks::<2>().0) {
        *dst = u16::from_be_bytes([hi, lo]);
    }
    out
}

/// Loads the embedded legal free DSP DROM v0.4 as signed `i16` coefficients for
/// HLE polyphase resampling.
#[must_use]
pub fn load_coef_i16() -> Box<[i16; DSP_COEF_WORDS]> {
    let mut out = Box::new([0i16; DSP_COEF_WORDS]);
    for (dst, &[hi, lo]) in out.iter_mut().zip(DSP_COEF_BYTES.as_chunks::<2>().0) {
        *dst = i16::from_be_bytes([hi, lo]);
    }
    out
}
