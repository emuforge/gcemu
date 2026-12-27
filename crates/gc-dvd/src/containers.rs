//! Raw ISO/GCM, CISO, and GCZ GameCube disc container readers.

use std::collections::VecDeque;
use std::io::{Cursor, Read};
use std::path::Path;
use std::sync::Arc;

use flate2::read::ZlibDecoder;
use forge_disc::opened::ReadAt;
use gc_types::{DiscDrive, DiscError};

use crate::metadata::GC_DISC_MAGIC;
use crate::source::{DataSource, MemSource, ReadAtSource};

/// Magic bytes at offset `0` of a CISO file (`"CISO"`).
pub const CISO_MAGIC: [u8; 4] = *b"CISO";
const CISO_HEADER_SIZE: usize = 0x8000;
const CISO_MAP_SIZE: usize = CISO_HEADER_SIZE - 8;
const CISO_UNUSED_BLOCK: u16 = u16::MAX;

/// Little-endian magic cookie at offset `0` of a GCZ file (`0xB10BC001`).
pub const GCZ_MAGIC: u32 = 0xB10B_C001;
const GCZ_HEADER_SIZE: usize = 32;
const GCZ_UNCOMPRESSED_FLAG: u64 = 1 << 63;
const GCZ_BLOCK_CACHE_SLOTS: usize = 8;

/// Raw uncompressed GameCube `.iso` / `.gcm` disc image reader.
pub struct IsoReader {
    source: Box<dyn DataSource>,
    size: u64,
    game_id: [u8; 6],
    disc_number: u8,
    revision: u8,
}

impl IsoReader {
    /// Opens a raw `.iso` or `.gcm` file from disk or a registered streaming source.
    ///
    /// # Errors
    /// Returns [`DiscError`] if the file cannot be opened or lacks the GC disc magic.
    pub fn open(path: &Path) -> Result<Self, DiscError> {
        Self::from_source(Box::new(ReadAtSource::open_path(path)?))
    }

    /// Opens a raw `.iso` or `.gcm` image from a random-access streaming source.
    ///
    /// # Errors
    /// Returns [`DiscError`] if the stream is too small or lacks the GC disc magic.
    pub fn open_stream(source: Arc<dyn ReadAt>) -> Result<Self, DiscError> {
        Self::from_source(Box::new(ReadAtSource::from_read_at(source)))
    }

    /// Opens a raw `.iso` or `.gcm` image from memory.
    ///
    /// # Errors
    /// Returns [`DiscError`] if the image is too small or lacks the GC disc magic.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, DiscError> {
        Self::from_source(Box::new(MemSource::new(bytes)))
    }

    pub(crate) fn from_source(mut source: Box<dyn DataSource>) -> Result<Self, DiscError> {
        let size = source.len();
        if size < 0x20 {
            return Err(DiscError::Corrupt("ISO image smaller than 32-byte header".into()));
        }
        let mut header = [0u8; 0x20];
        source.read_exact_at(0, &mut header)?;
        let magic = u32::from_be_bytes([header[0x1C], header[0x1D], header[0x1E], header[0x1F]]);
        if magic != GC_DISC_MAGIC {
            return Err(DiscError::UnsupportedFormat(format!(
                "missing GameCube disc magic 0xC2339F3D (found {magic:#010x})"
            )));
        }
        let mut game_id = [0u8; 6];
        game_id.copy_from_slice(&header[0..6]);
        Ok(Self { source, size, game_id, disc_number: header[6], revision: header[7] })
    }
}

impl DiscDrive for IsoReader {
    fn read_bytes(&mut self, offset: u64, dst: &mut [u8]) -> Result<(), DiscError> {
        self.source.read_exact_at(offset, dst)
    }

    fn disc_size(&self) -> u64 {
        self.size
    }

    fn game_id(&self) -> [u8; 6] {
        self.game_id
    }

    fn disc_number(&self) -> u8 {
        self.disc_number
    }

    fn revision(&self) -> u8 {
        self.revision
    }
}

/// Compact ISO (`.ciso`) sparse-block GameCube disc reader.
pub struct CisoReader {
    source: Box<dyn DataSource>,
    block_size: u32,
    logical_size: u64,
    block_map: Vec<u16>,
    game_id: [u8; 6],
    disc_number: u8,
    revision: u8,
}

impl CisoReader {
    /// Opens a `.ciso` file from disk or a registered streaming source.
    ///
    /// # Errors
    /// Returns [`DiscError`] on invalid magic, block size, or I/O errors.
    pub fn open(path: &Path) -> Result<Self, DiscError> {
        Self::from_source(Box::new(ReadAtSource::open_path(path)?))
    }

    /// Opens a `.ciso` image from a random-access streaming source.
    ///
    /// # Errors
    /// Returns [`DiscError`] on invalid magic, block size, or I/O errors.
    pub fn open_stream(source: Arc<dyn ReadAt>) -> Result<Self, DiscError> {
        Self::from_source(Box::new(ReadAtSource::from_read_at(source)))
    }

    /// Opens a `.ciso` image from memory.
    ///
    /// # Errors
    /// Returns [`DiscError`] on invalid magic or truncated headers.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, DiscError> {
        Self::from_source(Box::new(MemSource::new(bytes)))
    }

    pub(crate) fn from_source(mut source: Box<dyn DataSource>) -> Result<Self, DiscError> {
        if source.len() < CISO_HEADER_SIZE as u64 {
            return Err(DiscError::Corrupt("CISO file smaller than 32 KiB header".into()));
        }
        let mut hdr = vec![0u8; CISO_HEADER_SIZE];
        source.read_exact_at(0, &mut hdr)?;
        if hdr[0..4] != CISO_MAGIC {
            return Err(DiscError::UnsupportedFormat("not a CISO file".into()));
        }
        let block_size = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
        if block_size == 0 {
            return Err(DiscError::Corrupt("CISO block_size cannot be zero".into()));
        }

        let mut block_map = vec![CISO_UNUSED_BLOCK; CISO_MAP_SIZE];
        let mut next_phys: u16 = 0;
        for (idx, &flag) in hdr[8..].iter().enumerate() {
            match flag {
                0 => {}
                1 => {
                    block_map[idx] = next_phys;
                    next_phys = next_phys
                        .checked_add(1)
                        .ok_or_else(|| DiscError::Corrupt("CISO block map overflow".into()))?;
                }
                other => {
                    return Err(DiscError::Corrupt(format!(
                        "invalid CISO map entry {other} at index {idx}"
                    )));
                }
            }
        }

        let logical_size = (CISO_MAP_SIZE as u64) * u64::from(block_size);
        let mut reader = Self {
            source,
            block_size,
            logical_size,
            block_map,
            game_id: [0; 6],
            disc_number: 0,
            revision: 0,
        };

        let mut disc_hdr = [0u8; 0x20];
        reader.read_bytes(0, &mut disc_hdr)?;
        let magic =
            u32::from_be_bytes([disc_hdr[0x1C], disc_hdr[0x1D], disc_hdr[0x1E], disc_hdr[0x1F]]);
        if magic != GC_DISC_MAGIC {
            return Err(DiscError::UnsupportedFormat(format!(
                "CISO does not contain a GameCube disc (magic {magic:#010x})"
            )));
        }
        reader.game_id.copy_from_slice(&disc_hdr[0..6]);
        reader.disc_number = disc_hdr[6];
        reader.revision = disc_hdr[7];
        Ok(reader)
    }
}

impl DiscDrive for CisoReader {
    fn read_bytes(&mut self, mut offset: u64, mut dst: &mut [u8]) -> Result<(), DiscError> {
        let end = offset.checked_add(dst.len() as u64).ok_or(DiscError::OutOfBounds)?;
        if end > self.logical_size {
            return Err(DiscError::OutOfBounds);
        }
        let bsize = u64::from(self.block_size);
        while !dst.is_empty() {
            let block = (offset / bsize) as usize;
            let in_block = offset % bsize;
            let take = (bsize - in_block).min(dst.len() as u64) as usize;
            let phys = self.block_map[block];
            if phys == CISO_UNUSED_BLOCK {
                dst[..take].fill(0);
            } else {
                let file_off = CISO_HEADER_SIZE as u64 + u64::from(phys) * bsize + in_block;
                self.source.read_exact_at(file_off, &mut dst[..take])?;
            }
            offset += take as u64;
            dst = &mut dst[take..];
        }
        Ok(())
    }

    fn disc_size(&self) -> u64 {
        self.logical_size
    }

    fn game_id(&self) -> [u8; 6] {
        self.game_id
    }

    fn disc_number(&self) -> u8 {
        self.disc_number
    }

    fn revision(&self) -> u8 {
        self.revision
    }
}

/// Dolphin zlib-block-compressed `.gcz` GameCube disc reader.
pub struct GczReader {
    source: Box<dyn DataSource>,
    disc_size: u64,
    compressed_data_size: u64,
    block_size: u32,
    data_offset: u64,
    block_pointers: Vec<u64>,
    block_cache: VecDeque<(u64, Vec<u8>)>,
    game_id: [u8; 6],
    disc_number: u8,
    revision: u8,
}

impl GczReader {
    /// Opens a `.gcz` file from disk or a registered streaming source.
    ///
    /// # Errors
    /// Returns [`DiscError`] on invalid magic, corrupt headers, or I/O errors.
    pub fn open(path: &Path) -> Result<Self, DiscError> {
        Self::from_source(Box::new(ReadAtSource::open_path(path)?))
    }

    /// Opens a `.gcz` image from a random-access streaming source.
    ///
    /// # Errors
    /// Returns [`DiscError`] on invalid magic, corrupt headers, or I/O errors.
    pub fn open_stream(source: Arc<dyn ReadAt>) -> Result<Self, DiscError> {
        Self::from_source(Box::new(ReadAtSource::from_read_at(source)))
    }

    /// Opens a `.gcz` image from memory.
    ///
    /// # Errors
    /// Returns [`DiscError`] on invalid magic or corrupt headers.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, DiscError> {
        Self::from_source(Box::new(MemSource::new(bytes)))
    }

    pub(crate) fn from_source(mut source: Box<dyn DataSource>) -> Result<Self, DiscError> {
        let file_len = source.len();
        if file_len < GCZ_HEADER_SIZE as u64 {
            return Err(DiscError::Corrupt("GCZ file too small".into()));
        }
        let mut hdr = [0u8; GCZ_HEADER_SIZE];
        source.read_exact_at(0, &mut hdr)?;
        let magic = u32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
        if magic != GCZ_MAGIC {
            return Err(DiscError::UnsupportedFormat("not a GCZ file".into()));
        }
        let sub_type = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
        if sub_type != 0 {
            return Err(DiscError::UnsupportedFormat(format!(
                "only GameCube GCZ (sub_type=0) is supported, found {sub_type}"
            )));
        }
        let compressed_data_size = u64::from_le_bytes([
            hdr[8], hdr[9], hdr[10], hdr[11], hdr[12], hdr[13], hdr[14], hdr[15],
        ]);
        let disc_size = u64::from_le_bytes([
            hdr[16], hdr[17], hdr[18], hdr[19], hdr[20], hdr[21], hdr[22], hdr[23],
        ]);
        let block_size = u32::from_le_bytes([hdr[24], hdr[25], hdr[26], hdr[27]]);
        let num_blocks = u32::from_le_bytes([hdr[28], hdr[29], hdr[30], hdr[31]]);

        if block_size == 0 || num_blocks == 0 {
            return Err(DiscError::Corrupt("GCZ zero block_size or num_blocks".into()));
        }

        let ptrs_bytes = u64::from(num_blocks) * 8;
        let hashes_bytes = u64::from(num_blocks) * 4;
        let data_offset = GCZ_HEADER_SIZE as u64 + ptrs_bytes + hashes_bytes;
        if data_offset.checked_add(compressed_data_size).is_none_or(|end| end > file_len) {
            return Err(DiscError::Corrupt("GCZ header/data exceeds file size".into()));
        }

        let mut ptr_buf = vec![0u8; ptrs_bytes as usize];
        source.read_exact_at(GCZ_HEADER_SIZE as u64, &mut ptr_buf)?;
        let mut block_pointers = Vec::with_capacity(num_blocks as usize);
        for chunk in ptr_buf.as_chunks::<8>().0 {
            block_pointers.push(u64::from_le_bytes(*chunk));
        }

        // Validate monotonic offsets.
        let mut prev = 0u64;
        for &ptr in &block_pointers {
            let off = ptr & !GCZ_UNCOMPRESSED_FLAG;
            if off < prev || off > compressed_data_size {
                return Err(DiscError::Corrupt("non-monotonic GCZ block pointers".into()));
            }
            prev = off;
        }

        let mut reader = Self {
            source,
            disc_size,
            compressed_data_size,
            block_size,
            data_offset,
            block_pointers,
            block_cache: VecDeque::with_capacity(GCZ_BLOCK_CACHE_SLOTS),
            game_id: [0; 6],
            disc_number: 0,
            revision: 0,
        };

        let mut disc_hdr = [0u8; 0x20];
        reader.read_bytes(0, &mut disc_hdr)?;
        let gc_magic =
            u32::from_be_bytes([disc_hdr[0x1C], disc_hdr[0x1D], disc_hdr[0x1E], disc_hdr[0x1F]]);
        if gc_magic != GC_DISC_MAGIC {
            return Err(DiscError::UnsupportedFormat(format!(
                "GCZ does not contain a GameCube disc (magic {gc_magic:#010x})"
            )));
        }
        reader.game_id.copy_from_slice(&disc_hdr[0..6]);
        reader.disc_number = disc_hdr[6];
        reader.revision = disc_hdr[7];
        Ok(reader)
    }

    fn load_block(&mut self, block_idx: u64) -> Result<&[u8], DiscError> {
        if let Some(pos) = self.block_cache.iter().position(|(idx, _)| *idx == block_idx) {
            if pos + 1 != self.block_cache.len()
                && let Some(entry) = self.block_cache.remove(pos)
            {
                self.block_cache.push_back(entry);
            }
            return Ok(&self.block_cache.back().expect("just moved").1);
        }

        let idx = usize::try_from(block_idx).map_err(|_| DiscError::OutOfBounds)?;
        if idx >= self.block_pointers.len() {
            return Err(DiscError::OutOfBounds);
        }
        let raw_ptr = self.block_pointers[idx];
        let uncompressed = (raw_ptr & GCZ_UNCOMPRESSED_FLAG) != 0;
        let start = raw_ptr & !GCZ_UNCOMPRESSED_FLAG;
        let end = if idx + 1 < self.block_pointers.len() {
            self.block_pointers[idx + 1] & !GCZ_UNCOMPRESSED_FLAG
        } else {
            self.compressed_data_size
        };
        let comp_len = usize::try_from(
            end.checked_sub(start)
                .ok_or_else(|| DiscError::Corrupt("GCZ negative block length".into()))?,
        )
        .map_err(|_| DiscError::Corrupt("GCZ block length overflow".into()))?;

        let mut raw = vec![0u8; comp_len];
        self.source.read_exact_at(self.data_offset + start, &mut raw)?;

        let expected = self.block_size as usize;
        let decoded = if uncompressed {
            if raw.len() != expected {
                return Err(DiscError::Corrupt("GCZ uncompressed block size mismatch".into()));
            }
            raw
        } else {
            let mut decoder = ZlibDecoder::new(Cursor::new(&raw));
            let mut out = Vec::with_capacity(expected);
            decoder
                .read_to_end(&mut out)
                .map_err(|e| DiscError::Corrupt(format!("GCZ zlib decode failed: {e}")))?;
            if out.len() > expected {
                return Err(DiscError::Corrupt("GCZ decompressed block exceeds block_size".into()));
            }
            out.resize(expected, 0);
            out
        };

        if self.block_cache.len() >= GCZ_BLOCK_CACHE_SLOTS {
            self.block_cache.pop_front();
        }
        self.block_cache.push_back((block_idx, decoded));
        Ok(&self.block_cache.back().expect("just pushed").1)
    }
}

impl DiscDrive for GczReader {
    fn read_bytes(&mut self, mut offset: u64, mut dst: &mut [u8]) -> Result<(), DiscError> {
        let end = offset.checked_add(dst.len() as u64).ok_or(DiscError::OutOfBounds)?;
        if end > self.disc_size {
            return Err(DiscError::OutOfBounds);
        }
        let bsize = u64::from(self.block_size);
        while !dst.is_empty() {
            let block_idx = offset / bsize;
            let in_block = (offset % bsize) as usize;
            let take = (self.block_size as usize - in_block).min(dst.len());
            let block = self.load_block(block_idx)?;
            dst[..take].copy_from_slice(&block[in_block..in_block + take]);
            offset += take as u64;
            dst = &mut dst[take..];
        }
        Ok(())
    }

    fn disc_size(&self) -> u64 {
        self.disc_size
    }

    fn game_id(&self) -> [u8; 6] {
        self.game_id
    }

    fn disc_number(&self) -> u8 {
        self.disc_number
    }

    fn revision(&self) -> u8 {
        self.revision
    }
}
