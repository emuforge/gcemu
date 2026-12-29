//! RVZ and WIA GameCube optical disc container reader.
//!
//! Reference: Dolphin `DiscIO/WIABlob.{h,cpp}`, `DiscIO/WIACompression.cpp`,
//! and `docs/WiaAndRvz.md`. Supports GameCube discs only (rejecting Wii
//! partition images cleanly).

use std::collections::VecDeque;
use std::io::{Cursor, Read};
use std::path::Path;
use std::sync::Arc;

use bzip2_rs::DecoderReader as Bzip2Decoder;
use forge_disc::opened::ReadAt;
use gc_types::{DiscDrive, DiscError};
use lzma_rust2::{Lzma2Reader, LzmaReader};
use ruzstd::decoding::StreamingDecoder as ZstdDecoder;
use sha1::{Digest, Sha1};

use crate::lfg::rvz_unpack;
use crate::source::{DataSource, MemSource, ReadAtSource};

/// Magic bytes at offset `0` of an RVZ file (`"RVZ\x01"`).
pub const RVZ_MAGIC: [u8; 4] = *b"RVZ\x01";

/// Magic bytes at offset `0` of a WIA file (`"WIA\x01"`).
pub const WIA_MAGIC: [u8; 4] = *b"WIA\x01";

const WIA_HEADER_1_SIZE: usize = 0x48;
const WIA_HEADER_2_MIN_SIZE: usize = 0xD5;
const WIA_HEADER_2_SIZE: usize = 0xDC;
const DISC_HEADER_COPY_LEN: usize = 0x80;
const RAW_DATA_ENTRY_SIZE: usize = 0x18;
const WIA_GROUP_ENTRY_SIZE: usize = 0x08;
const RVZ_GROUP_ENTRY_SIZE: usize = 0x0C;

const RVZ_VERSION: u32 = 0x0100_0000;
const RVZ_VERSION_READ_COMPATIBLE: u32 = 0x0003_0000;
const WIA_VERSION: u32 = 0x0100_0000;
const WIA_VERSION_READ_COMPATIBLE: u32 = 0x0008_0000;

const GC_SECTOR_ALIGN: u64 = 0x8000;
const WIA_GROUP_ALIGN: u32 = 0x0020_0000; // 2 MiB
const CHUNK_CACHE_SLOTS: usize = 16;

/// Compression algorithm stored in a WIA or RVZ header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum RvzCompression {
    /// Uncompressed chunks (`0`).
    None = 0,
    /// WIA sparse zero-skipping format (`1`, WIA only).
    Purge = 1,
    /// Bzip2 (`2`).
    Bzip2 = 2,
    /// Raw LZMA1 (`3`).
    Lzma = 3,
    /// Raw LZMA2 (`4`).
    Lzma2 = 4,
    /// Zstandard (`5`, RVZ only).
    Zstd = 5,
}

impl RvzCompression {
    fn from_u32(val: u32, is_rvz: bool) -> Result<Self, DiscError> {
        match val {
            0 => Ok(Self::None),
            1 if !is_rvz => Ok(Self::Purge),
            2 => Ok(Self::Bzip2),
            3 => Ok(Self::Lzma),
            4 => Ok(Self::Lzma2),
            5 if is_rvz => Ok(Self::Zstd),
            other => Err(DiscError::UnsupportedFormat(format!(
                "unsupported {} compression type {other}",
                if is_rvz { "RVZ" } else { "WIA" }
            ))),
        }
    }
}

/// Decoded RVZ/WIA container metadata for inspection and tests.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RvzHeaderInfo {
    /// True for RVZ (`RVZ\x01`), false for WIA (`WIA\x01`).
    pub is_rvz: bool,
    /// Format version (`0x0100_0000` = 1.0).
    pub version: u32,
    /// Minimum compatible reader version.
    pub version_compatible: u32,
    /// Disc type field (`1` = GameCube).
    pub disc_type: u32,
    /// Chunk compression method.
    pub compression: RvzCompression,
    /// Informative compression level.
    pub compression_level: i32,
    /// Logical chunk size in bytes (e.g. `131_072` for 128 KiB).
    pub chunk_size: u32,
    /// Logical uncompressed ISO size in bytes.
    pub iso_size: u64,
    /// Physical container file size in bytes.
    pub file_size: u64,
    /// Number of raw data entries.
    pub raw_data_entries: u32,
    /// Number of group entries.
    pub group_entries: u32,
}

#[derive(Clone, Copy, Debug)]
struct RawDataEntry {
    data_offset: u64,
    data_size: u64,
    group_index: u32,
    num_groups: u32,
}

#[derive(Clone, Copy, Debug)]
struct GroupEntry {
    data_offset_div4: u32,
    data_size_raw: u32,
    rvz_packed_size: u32,
}

struct CachedChunk {
    key: u64,
    data: Vec<u8>,
}

/// Random-access reader for GameCube RVZ and WIA disc images.
pub struct RvzReader {
    source: Box<dyn DataSource>,
    info: RvzHeaderInfo,
    disc_header: [u8; DISC_HEADER_COPY_LEN],
    compressor_data: [u8; 7],
    compressor_data_len: usize,
    raw_entries: Vec<RawDataEntry>,
    group_entries: Vec<GroupEntry>,
    cache: VecDeque<CachedChunk>,
}

impl RvzReader {
    /// Opens an RVZ or WIA file from disk or a registered streaming source (read-only).
    ///
    /// # Errors
    /// Returns [`DiscError`] on I/O errors, invalid headers/hashes, or non-GameCube discs.
    pub fn open(path: &Path) -> Result<Self, DiscError> {
        let source = ReadAtSource::open_path(path)?;
        Self::from_source(Box::new(source))
    }

    /// Opens an RVZ or WIA image from a random-access streaming source.
    ///
    /// # Errors
    /// Returns [`DiscError`] on I/O errors, invalid headers/hashes, or non-GameCube discs.
    pub fn open_stream(source: Arc<dyn ReadAt>) -> Result<Self, DiscError> {
        Self::from_source(Box::new(ReadAtSource::from_read_at(source)))
    }

    /// Opens an RVZ or WIA image from an in-memory byte vector.
    ///
    /// # Errors
    /// Returns [`DiscError`] on invalid headers/hashes or non-GameCube discs.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, DiscError> {
        Self::from_source(Box::new(MemSource::new(bytes)))
    }

    /// Returns parsed RVZ/WIA container header details.
    #[must_use]
    pub fn header_info(&self) -> &RvzHeaderInfo {
        &self.info
    }

    pub(crate) fn from_source(mut source: Box<dyn DataSource>) -> Result<Self, DiscError> {
        let file_len = source.len();
        if file_len < (WIA_HEADER_1_SIZE + WIA_HEADER_2_MIN_SIZE) as u64 {
            return Err(DiscError::Corrupt("file too small for RVZ/WIA header".into()));
        }

        let mut h1 = [0u8; WIA_HEADER_1_SIZE];
        source.read_exact_at(0, &mut h1)?;

        let is_rvz = if h1[0..4] == RVZ_MAGIC {
            true
        } else if h1[0..4] == WIA_MAGIC {
            false
        } else {
            return Err(DiscError::UnsupportedFormat("not an RVZ or WIA file".into()));
        };

        let version = be_u32(&h1[0x04..0x08]);
        let version_compat = be_u32(&h1[0x08..0x0C]);
        let max_ver = if is_rvz { RVZ_VERSION } else { WIA_VERSION };
        let min_ver =
            if is_rvz { RVZ_VERSION_READ_COMPATIBLE } else { WIA_VERSION_READ_COMPATIBLE };
        if max_ver < version_compat || min_ver > version {
            return Err(DiscError::UnsupportedFormat(format!(
                "unsupported RVZ/WIA version {version:#010x} (compat {version_compat:#010x})"
            )));
        }

        // Validate Header 1 SHA-1 (bytes 0x00..0x34).
        let h1_expected = &h1[0x34..0x48];
        let h1_actual = sha1_digest(&h1[0x00..0x34]);
        if h1_actual.as_slice() != h1_expected {
            return Err(DiscError::Corrupt("RVZ/WIA Header1 SHA-1 mismatch".into()));
        }

        let h2_size = be_u32(&h1[0x0C..0x10]) as usize;
        if !(WIA_HEADER_2_MIN_SIZE..=0x1000).contains(&h2_size) {
            return Err(DiscError::Corrupt(format!("invalid Header2 size {h2_size}")));
        }
        let h2_expected = &h1[0x10..0x24];
        let iso_size = be_u64(&h1[0x24..0x2C]);
        let wia_file_size = be_u64(&h1[0x2C..0x34]);
        if wia_file_size != file_len {
            return Err(DiscError::Corrupt(format!(
                "RVZ/WIA file size mismatch: header={wia_file_size}, actual={file_len}"
            )));
        }

        let mut h2_raw = vec![0u8; h2_size];
        source.read_exact_at(WIA_HEADER_1_SIZE as u64, &mut h2_raw)?;
        let h2_actual = sha1_digest(&h2_raw);
        if h2_actual.as_slice() != h2_expected {
            return Err(DiscError::Corrupt("RVZ/WIA Header2 SHA-1 mismatch".into()));
        }

        let mut h2 = [0u8; WIA_HEADER_2_SIZE];
        let copy_len = h2_raw.len().min(WIA_HEADER_2_SIZE);
        h2[..copy_len].copy_from_slice(&h2_raw[..copy_len]);

        let disc_type = be_u32(&h2[0x00..0x04]);
        if disc_type != 1 {
            return Err(DiscError::UnsupportedFormat(format!(
                "only GameCube discs (disc_type=1) are supported, found disc_type={disc_type}"
            )));
        }
        let compression = RvzCompression::from_u32(be_u32(&h2[0x04..0x08]), is_rvz)?;
        let compression_level = be_i32(&h2[0x08..0x0C]);
        let chunk_size = be_u32(&h2[0x0C..0x10]);

        let valid_chunk = if is_rvz {
            (chunk_size >= GC_SECTOR_ALIGN as u32 && chunk_size.is_power_of_two())
                || (chunk_size > 0 && chunk_size.is_multiple_of(WIA_GROUP_ALIGN))
        } else {
            chunk_size > 0 && chunk_size.is_multiple_of(WIA_GROUP_ALIGN)
        };
        if !valid_chunk {
            return Err(DiscError::Corrupt(format!("invalid RVZ/WIA chunk_size {chunk_size}")));
        }

        let mut disc_header = [0u8; DISC_HEADER_COPY_LEN];
        disc_header.copy_from_slice(&h2[0x10..0x90]);

        let num_part = be_u32(&h2[0x90..0x94]);
        let part_entry_size = be_u32(&h2[0x94..0x98]);
        let part_off = be_u64(&h2[0x98..0xA0]);
        let part_hash = &h2[0xA0..0xB4];

        if num_part != 0 {
            return Err(DiscError::UnsupportedFormat(
                "Wii partitioned discs are not supported in gcemu".into(),
            ));
        }
        // Verify partition table hash (empty slice SHA-1 when num_part == 0).
        let part_len = (num_part as usize)
            .checked_mul(part_entry_size as usize)
            .ok_or_else(|| DiscError::Corrupt("partition table size overflow".into()))?;
        let mut part_buf = vec![0u8; part_len];
        if !part_buf.is_empty() {
            source.read_exact_at(part_off, &mut part_buf)?;
        }
        if sha1_digest(&part_buf).as_slice() != part_hash {
            return Err(DiscError::Corrupt("RVZ/WIA partition entries SHA-1 mismatch".into()));
        }

        let num_raw = be_u32(&h2[0xB4..0xB8]);
        let raw_off = be_u64(&h2[0xB8..0xC0]);
        let raw_comp_size = be_u32(&h2[0xC0..0xC4]) as usize;

        let num_groups = be_u32(&h2[0xC4..0xC8]);
        let group_off = be_u64(&h2[0xC8..0xD0]);
        let group_comp_size = be_u32(&h2[0xD0..0xD4]) as usize;

        let compressor_data_len = usize::from(h2[0xD4]);
        if compressor_data_len > 7 || h2_size < WIA_HEADER_2_MIN_SIZE + compressor_data_len {
            return Err(DiscError::Corrupt("invalid compressor_data_size".into()));
        }
        let mut compressor_data = [0u8; 7];
        compressor_data[..compressor_data_len]
            .copy_from_slice(&h2[0xD5..0xD5 + compressor_data_len]);

        // Decompress raw data entry table.
        let raw_uncomp_size = (num_raw as usize)
            .checked_mul(RAW_DATA_ENTRY_SIZE)
            .ok_or_else(|| DiscError::Corrupt("raw_data_entries overflow".into()))?;
        let raw_bytes = read_and_decompress(
            source.as_mut(),
            raw_off,
            raw_comp_size,
            raw_uncomp_size,
            compression,
            &compressor_data[..compressor_data_len],
        )?;
        let mut raw_entries = Vec::with_capacity(num_raw as usize);
        for chunk in raw_bytes.as_chunks::<RAW_DATA_ENTRY_SIZE>().0 {
            raw_entries.push(RawDataEntry {
                data_offset: be_u64(&chunk[0x00..0x08]),
                data_size: be_u64(&chunk[0x08..0x10]),
                group_index: be_u32(&chunk[0x10..0x14]),
                num_groups: be_u32(&chunk[0x14..0x18]),
            });
        }
        // Sort by data_offset and check for overlaps.
        raw_entries.sort_by_key(|e| e.data_offset);
        for pair in raw_entries.windows(2) {
            let prev_end = pair[0]
                .data_offset
                .checked_add(pair[0].data_size)
                .ok_or_else(|| DiscError::Corrupt("raw entry overflow".into()))?;
            if prev_end > pair[1].data_offset {
                return Err(DiscError::Corrupt("overlapping RVZ/WIA raw data entries".into()));
            }
        }

        // Decompress group entry table.
        let entry_size = if is_rvz { RVZ_GROUP_ENTRY_SIZE } else { WIA_GROUP_ENTRY_SIZE };
        let group_uncomp_size = (num_groups as usize)
            .checked_mul(entry_size)
            .ok_or_else(|| DiscError::Corrupt("group_entries overflow".into()))?;
        let group_bytes = read_and_decompress(
            source.as_mut(),
            group_off,
            group_comp_size,
            group_uncomp_size,
            compression,
            &compressor_data[..compressor_data_len],
        )?;
        let mut group_entries = Vec::with_capacity(num_groups as usize);
        for chunk in group_bytes.chunks_exact(entry_size) {
            let rvz_packed_size = if is_rvz { be_u32(&chunk[0x08..0x0C]) } else { 0 };
            group_entries.push(GroupEntry {
                data_offset_div4: be_u32(&chunk[0x00..0x04]),
                data_size_raw: be_u32(&chunk[0x04..0x08]),
                rvz_packed_size,
            });
        }

        let info = RvzHeaderInfo {
            is_rvz,
            version,
            version_compatible: version_compat,
            disc_type,
            compression,
            compression_level,
            chunk_size,
            iso_size,
            file_size: wia_file_size,
            raw_data_entries: num_raw,
            group_entries: num_groups,
        };

        Ok(Self {
            source,
            info,
            disc_header,
            compressor_data,
            compressor_data_len,
            raw_entries,
            group_entries,
            cache: VecDeque::with_capacity(CHUNK_CACHE_SLOTS),
        })
    }

    fn load_group_chunk(
        &mut self,
        group_idx: usize,
        group_offset_in_data: u64,
        expected_chunk_len: usize,
    ) -> Result<&[u8], DiscError> {
        let group = *self
            .group_entries
            .get(group_idx)
            .ok_or_else(|| DiscError::Corrupt(format!("group index {group_idx} out of range")))?;

        let (compression, comp_size) = if self.info.is_rvz {
            let compressed_flag = (group.data_size_raw & 0x8000_0000) != 0;
            let comp = if compressed_flag { self.info.compression } else { RvzCompression::None };
            (comp, (group.data_size_raw & 0x7FFF_FFFF) as usize)
        } else {
            (self.info.compression, group.data_size_raw as usize)
        };

        let cache_key = ((group_idx as u64) << 32) ^ (group_offset_in_data & 0xFFFF_FFFF);
        if let Some(pos) = self.cache.iter().position(|c| c.key == cache_key) {
            if pos + 1 != self.cache.len()
                && let Some(entry) = self.cache.remove(pos)
            {
                self.cache.push_back(entry);
            }
            return Ok(&self.cache.back().expect("just moved").data);
        }

        let data = if comp_size == 0 {
            vec![0u8; expected_chunk_len]
        } else {
            let file_off = u64::from(group.data_offset_div4) << 2;
            let decomp_target = if group.rvz_packed_size != 0 {
                group.rvz_packed_size as usize
            } else {
                expected_chunk_len
            };
            let decompressed = read_and_decompress(
                self.source.as_mut(),
                file_off,
                comp_size,
                decomp_target,
                compression,
                &self.compressor_data[..self.compressor_data_len],
            )?;
            if group.rvz_packed_size != 0 {
                rvz_unpack(&decompressed, expected_chunk_len, group_offset_in_data)?
            } else {
                decompressed
            }
        };

        if self.cache.len() == CHUNK_CACHE_SLOTS {
            self.cache.pop_front();
        }
        self.cache.push_back(CachedChunk { key: cache_key, data });
        Ok(&self.cache.back().expect("just pushed").data)
    }
}

impl DiscDrive for RvzReader {
    fn read_bytes(&mut self, mut offset: u64, mut dst: &mut [u8]) -> Result<(), DiscError> {
        let end = offset.checked_add(dst.len() as u64).ok_or(DiscError::OutOfBounds)?;
        if end > self.info.iso_size {
            return Err(DiscError::OutOfBounds);
        }

        // First 0x80 bytes always come from Header2::disc_header per WiaAndRvz.md.
        if offset < DISC_HEADER_COPY_LEN as u64 && !dst.is_empty() {
            let avail = DISC_HEADER_COPY_LEN - offset as usize;
            let take = avail.min(dst.len());
            dst[..take].copy_from_slice(&self.disc_header[offset as usize..offset as usize + take]);
            offset += take as u64;
            dst = &mut dst[take..];
        }

        let base_chunk_size = u64::from(self.info.chunk_size);
        while !dst.is_empty() {
            let idx = self.raw_entries.partition_point(|e| e.data_offset <= offset);
            let covered = idx
                .checked_sub(1)
                .map(|i| self.raw_entries[i])
                .filter(|e| e.data_size != 0 && offset < e.data_offset + e.data_size);

            let Some(raw) = covered else {
                // Sparse/unmapped gap inside iso_size: zero-fill up to next entry or iso_size.
                let next_start =
                    self.raw_entries.get(idx).map_or(self.info.iso_size, |e| e.data_offset);
                let gap = next_start.saturating_sub(offset).min(dst.len() as u64) as usize;
                let take = gap.max(1).min(dst.len());
                dst[..take].fill(0);
                offset += take as u64;
                dst = &mut dst[take..];
                continue;
            };

            // Per WiaAndRvz.md, round raw_data_offset down to 0x8000 boundary
            // and grow raw_data_size by the same skipped amount.
            let skipped = raw.data_offset % GC_SECTOR_ALIGN;
            let aligned_offset = raw.data_offset - skipped;
            let aligned_size = raw.data_size + skipped;

            let rel = offset - aligned_offset;
            let group_rel_idx = rel / base_chunk_size;
            if group_rel_idx >= u64::from(raw.num_groups) {
                return Err(DiscError::Corrupt("RVZ/WIA group index exceeds raw entry".into()));
            }
            let group_offset_in_data = group_rel_idx * base_chunk_size;
            let chunk_len = base_chunk_size.min(aligned_size - group_offset_in_data) as usize;
            let offset_in_group = (rel - group_offset_in_data) as usize;
            let raw_remaining = (raw.data_offset + raw.data_size - offset) as usize;
            let take = (chunk_len - offset_in_group).min(raw_remaining).min(dst.len());

            let total_group_idx = raw.group_index as usize + group_rel_idx as usize;
            let chunk = self.load_group_chunk(
                total_group_idx,
                aligned_offset + group_offset_in_data,
                chunk_len,
            )?;
            dst[..take].copy_from_slice(&chunk[offset_in_group..offset_in_group + take]);

            offset += take as u64;
            dst = &mut dst[take..];
        }

        Ok(())
    }

    fn disc_size(&self) -> u64 {
        self.info.iso_size
    }

    fn game_id(&self) -> [u8; 6] {
        let mut id = [0u8; 6];
        id.copy_from_slice(&self.disc_header[0..6]);
        id
    }

    fn disc_number(&self) -> u8 {
        self.disc_header[6]
    }

    fn revision(&self) -> u8 {
        self.disc_header[7]
    }
}

fn read_and_decompress(
    source: &mut dyn DataSource,
    offset: u64,
    comp_size: usize,
    expected_len: usize,
    compression: RvzCompression,
    comp_data: &[u8],
) -> Result<Vec<u8>, DiscError> {
    if expected_len == 0 {
        return Ok(Vec::new());
    }
    let mut compressed = vec![0u8; comp_size];
    source.read_exact_at(offset, &mut compressed)?;

    match compression {
        RvzCompression::None => {
            if compressed.len() < expected_len {
                return Err(DiscError::Corrupt("uncompressed RVZ/WIA chunk too short".into()));
            }
            compressed.truncate(expected_len);
            Ok(compressed)
        }
        RvzCompression::Purge => decompress_purge(&compressed, expected_len),
        RvzCompression::Zstd => {
            let mut decoder = ZstdDecoder::new(Cursor::new(&compressed))
                .map_err(|e| DiscError::Corrupt(format!("Zstd init failed: {e}")))?;
            let mut out = Vec::with_capacity(expected_len);
            decoder
                .read_to_end(&mut out)
                .map_err(|e| DiscError::Corrupt(format!("Zstd decode failed: {e}")))?;
            if out.len() != expected_len {
                return Err(DiscError::Corrupt(format!(
                    "Zstd chunk length mismatch: got {}, expected {expected_len}",
                    out.len()
                )));
            }
            Ok(out)
        }
        RvzCompression::Bzip2 => {
            let mut decoder = Bzip2Decoder::new(Cursor::new(&compressed));
            let mut out = Vec::with_capacity(expected_len);
            decoder
                .read_to_end(&mut out)
                .map_err(|e| DiscError::Corrupt(format!("bzip2 decode failed: {e}")))?;
            if out.len() != expected_len {
                return Err(DiscError::Corrupt(format!(
                    "bzip2 chunk length mismatch: got {}, expected {expected_len}",
                    out.len()
                )));
            }
            Ok(out)
        }
        RvzCompression::Lzma => {
            if comp_data.len() != 5 {
                return Err(DiscError::Corrupt("invalid LZMA compressor_data length".into()));
            }
            let props = comp_data[0];
            if props >= 9 * 5 * 5 {
                return Err(DiscError::Corrupt("invalid LZMA properties byte".into()));
            }
            let dict_size =
                u32::from_le_bytes([comp_data[1], comp_data[2], comp_data[3], comp_data[4]]);
            let mut decoder = LzmaReader::new_with_props(
                Cursor::new(&compressed),
                expected_len as u64,
                props,
                dict_size,
                None,
            )
            .map_err(|e| DiscError::Corrupt(format!("LZMA init failed: {e}")))?;
            let mut out = vec![0u8; expected_len];
            decoder
                .read_exact(&mut out)
                .map_err(|e| DiscError::Corrupt(format!("LZMA decode failed: {e}")))?;
            Ok(out)
        }
        RvzCompression::Lzma2 => {
            if comp_data.len() != 1 || comp_data[0] > 40 {
                return Err(DiscError::Corrupt("invalid LZMA2 compressor_data".into()));
            }
            let prop = u32::from(comp_data[0]);
            let dict_size =
                if prop == 40 { u32::MAX } else { (2u32 | (prop & 1)) << (prop / 2 + 11) };
            let mut decoder = Lzma2Reader::new(Cursor::new(&compressed), dict_size, None);
            let mut out = vec![0u8; expected_len];
            decoder
                .read_exact(&mut out)
                .map_err(|e| DiscError::Corrupt(format!("LZMA2 decode failed: {e}")))?;
            Ok(out)
        }
    }
}

fn decompress_purge(compressed: &[u8], expected_len: usize) -> Result<Vec<u8>, DiscError> {
    if compressed.len() < 20 {
        return Err(DiscError::Corrupt("PURGE chunk missing SHA-1 trailer".into()));
    }
    let payload = &compressed[..compressed.len() - 20];
    let expected_hash = &compressed[compressed.len() - 20..];
    if sha1_digest(payload).as_slice() != expected_hash {
        return Err(DiscError::Corrupt("PURGE chunk SHA-1 mismatch".into()));
    }
    let mut out = vec![0u8; expected_len];
    let mut pos = 0usize;
    while pos < payload.len() {
        if pos + 8 > payload.len() {
            return Err(DiscError::Corrupt("truncated PURGE segment header".into()));
        }
        let seg_off = be_u32(&payload[pos..pos + 4]) as usize;
        let seg_len = be_u32(&payload[pos + 4..pos + 8]) as usize;
        pos += 8;
        if pos + seg_len > payload.len()
            || seg_off.checked_add(seg_len).is_none_or(|e| e > expected_len)
        {
            return Err(DiscError::Corrupt("PURGE segment out of bounds".into()));
        }
        out[seg_off..seg_off + seg_len].copy_from_slice(&payload[pos..pos + seg_len]);
        pos += seg_len;
    }
    Ok(out)
}

#[inline]
fn sha1_digest(data: &[u8]) -> [u8; 20] {
    let mut hasher = Sha1::new();
    hasher.update(data);
    hasher.finalize().into()
}

#[inline]
fn be_u32(b: &[u8]) -> u32 {
    u32::from_be_bytes([b[0], b[1], b[2], b[3]])
}

#[inline]
fn be_i32(b: &[u8]) -> i32 {
    i32::from_be_bytes([b[0], b[1], b[2], b[3]])
}

#[inline]
fn be_u64(b: &[u8]) -> u64 {
    u64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
}
