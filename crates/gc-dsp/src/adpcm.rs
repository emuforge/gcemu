//! GameCube DVD streaming audio (DTK / AIS) ADPCM decoder (`StreamADPCM`).
//!
//! Reference: Dolphin `Core/HW/StreamADPCM.{cpp,h}` (GPL-2.0-or-later, originally
//! adapted from `in_cube` by hcs & destop).

use forge_state::state_struct;

/// Byte size of one DTK ADPCM encoded block (2 header bytes + 28 data bytes + 2 unused).
pub const ONE_BLOCK_SIZE: usize = 32;

/// Number of stereo sample frames decoded from one 32-byte DTK ADPCM block.
pub const SAMPLES_PER_BLOCK: usize = 28;

/// Stereo GameCube DTK streaming ADPCM decoder.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StreamAdpcmDecoder {
    hist_l1: i32,
    hist_l2: i32,
    hist_r1: i32,
    hist_r2: i32,
}

state_struct!(StreamAdpcmDecoder { hist_l1, hist_l2, hist_r1, hist_r2 });

impl StreamAdpcmDecoder {
    /// Creates a new decoder with zeroed predictor history.
    #[must_use]
    pub const fn new() -> Self {
        Self { hist_l1: 0, hist_l2: 0, hist_r1: 0, hist_r2: 0 }
    }

    /// Resets the stereo ADPCM filter history to zero.
    pub fn reset(&mut self) {
        self.hist_l1 = 0;
        self.hist_l2 = 0;
        self.hist_r1 = 0;
        self.hist_r2 = 0;
    }

    /// Decodes a single 32-byte DTK ADPCM block into 28 interleaved stereo
    /// sample pairs (`[ch0, ch1, ...]`, 56 signed 16-bit samples total).
    pub fn decode_block(
        &mut self,
        adpcm: &[u8; ONE_BLOCK_SIZE],
        pcm_out: &mut [i16; SAMPLES_PER_BLOCK * 2],
    ) {
        let q_l = i32::from(adpcm[0]);
        let q_r = i32::from(adpcm[1]);
        let data_offset = ONE_BLOCK_SIZE - SAMPLES_PER_BLOCK;

        for i in 0..SAMPLES_PER_BLOCK {
            let byte = adpcm[i + data_offset];
            pcm_out[i * 2] =
                decode_sample(i32::from(byte & 0x0f), q_l, &mut self.hist_l1, &mut self.hist_l2);
            pcm_out[i * 2 + 1] =
                decode_sample(i32::from(byte >> 4), q_r, &mut self.hist_r1, &mut self.hist_r2);
        }
    }
}

#[inline]
fn decode_sample(bits: i32, q: i32, hist1: &mut i32, hist2: &mut i32) -> i16 {
    let hist = match q >> 4 {
        1 => hist1.wrapping_mul(0x3c),
        2 => hist1.wrapping_mul(0x73).wrapping_sub(hist2.wrapping_mul(0x34)),
        3 => hist1.wrapping_mul(0x62).wrapping_sub(hist2.wrapping_mul(0x37)),
        _ => 0,
    };
    let hist = ((hist.wrapping_add(0x20)) >> 6).clamp(-0x20_0000, 0x1f_ffff);

    let nibble_signed = ((bits << 12) as i16) >> (q & 0x0f);
    let cur = (i32::from(nibble_signed) << 6).wrapping_add(hist);

    *hist2 = *hist1;
    *hist1 = cur;

    (cur >> 6).clamp(-0x8000, 0x7fff) as i16
}
