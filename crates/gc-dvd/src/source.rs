//! Random-access and streaming byte sources backing disc container readers.
//!
//! All path-based opens go through [`forge_disc::opened::open_at`], which
//! transparently supports local files, Android Storage Access Framework (SAF)
//! descriptors (`provide` / `provide_folder`), and remote/callback streams
//! (`provide_sources` / `forge-c` `FilesC`).
//!
//! [`ReadAtSource`] wraps any [`Arc<dyn ReadAt>`] in a strictly bounded 4 MiB
//! LRU block cache (64 x 64 KiB blocks) with adaptive sequential read-ahead
//! coalescing (64 KiB -> 128 KiB -> 256 KiB) so small unaligned reads (header
//! probes, FST lookups, DTK audio, THP movies, and RVZ chunk reads) never stall
//! on tiny per-sector RPCs while never buffering an entire 1.4 GiB disc in RAM.

use std::collections::VecDeque;
use std::path::Path;
use std::sync::Arc;

use forge_disc::opened::{self, ReadAt};
use gc_types::DiscError;

/// Alignment and granularity of cached stream blocks (64 KiB).
pub(crate) const STREAM_BLOCK_SIZE: usize = 64 * 1024;

/// Maximum number of cached 64 KiB blocks per open disc (`64 * 64 KiB = 4 MiB`).
pub(crate) const STREAM_MAX_CACHED_BLOCKS: usize = 64;

/// Maximum sequential read-ahead window in blocks (`4 * 64 KiB = 256 KiB`).
const MAX_READAHEAD_BLOCKS: usize = 4;

/// Reads larger than this threshold bypass the 4 MiB block cache and issue one
/// direct [`ReadAt::read_at`] request so monolithic reads neither thrash hot
/// metadata blocks nor fragment into multiple RPCs.
const LARGE_READ_BYPASS_THRESHOLD: usize = MAX_READAHEAD_BLOCKS * STREAM_BLOCK_SIZE;

/// Maximum standalone executable (`.dol` / `.elf`) size read into memory from a
/// streaming source (32 MiB, safely above GameCube's 24 MiB MEM1).
pub(crate) const MAX_EXEC_STREAM_BYTES: usize = 32 * 1024 * 1024;

/// Random-access read-only byte source used by disc container readers.
pub(crate) trait DataSource: Send {
    /// Total byte length of the underlying file, stream, or memory buffer.
    fn len(&self) -> u64;

    /// Reads exactly `dst.len()` bytes starting at `offset`.
    fn read_exact_at(&mut self, offset: u64, dst: &mut [u8]) -> Result<(), DiscError>;
}

struct CachedBlock {
    block_idx: u64,
    data: Vec<u8>,
}

/// Bounded LRU + adaptive sequential read-ahead [`DataSource`] over any
/// [`forge_disc::opened::ReadAt`] (local file, Android SAF, HTTP Range, or
/// `forge-c` `FilesC` host stream).
pub(crate) struct ReadAtSource {
    inner: Arc<dyn ReadAt>,
    len: u64,
    cache: VecDeque<CachedBlock>,
    last_miss_block: Option<u64>,
    seq_streak: usize,
}

impl ReadAtSource {
    /// Opens `path` via [`forge_disc::opened::open_at`] so local files, Android
    /// SAF openers, and `forge-c` / remote `provide_sources` streams all work
    /// through one code path.
    pub(crate) fn open_path(path: &Path) -> Result<Self, DiscError> {
        let inner = opened::open_at(path).map_err(|e| DiscError::Io(e.to_string()))?;
        Ok(Self::from_read_at(inner))
    }

    /// Wraps an already-opened [`ReadAt`] streaming source with a bounded LRU
    /// block cache and sequential read-ahead.
    pub(crate) fn from_read_at(inner: Arc<dyn ReadAt>) -> Self {
        let len = inner.size();
        Self {
            inner,
            len,
            cache: VecDeque::with_capacity(STREAM_MAX_CACHED_BLOCKS),
            last_miss_block: None,
            seq_streak: 0,
        }
    }

    /// Reads the entire underlying stream into a byte vector if its length is
    /// within `max_bytes` (used for standalone `.dol` / `.elf` binaries).
    pub(crate) fn read_all_bounded(&mut self, max_bytes: usize) -> Result<Vec<u8>, DiscError> {
        let total = usize::try_from(self.len).map_err(|_| {
            DiscError::UnsupportedFormat("stream too large for standalone executable".into())
        })?;
        if total > max_bytes {
            return Err(DiscError::UnsupportedFormat(format!(
                "standalone executable ({total} bytes) exceeds {max_bytes}-byte limit"
            )));
        }
        let mut buf = vec![0u8; total];
        if total > 0 {
            self.read_exact_at(0, &mut buf)?;
        }
        Ok(buf)
    }

    /// Returns the number of blocks currently held in the LRU cache (for tests).
    #[cfg(test)]
    pub(crate) fn cached_blocks(&self) -> usize {
        self.cache.len()
    }

    fn contains_block(&self, block_idx: u64) -> bool {
        self.cache.iter().any(|b| b.block_idx == block_idx)
    }

    fn insert_block(&mut self, block_idx: u64, data: Vec<u8>) {
        if let Some(pos) = self.cache.iter().position(|b| b.block_idx == block_idx) {
            self.cache.remove(pos);
        } else if self.cache.len() >= STREAM_MAX_CACHED_BLOCKS {
            self.cache.pop_front();
        }
        self.cache.push_back(CachedBlock { block_idx, data });
    }

    fn fetch_block(&mut self, block_idx: u64) -> Result<usize, DiscError> {
        if let Some(pos) = self.cache.iter().position(|b| b.block_idx == block_idx) {
            if pos + 1 != self.cache.len()
                && let Some(entry) = self.cache.remove(pos)
            {
                self.cache.push_back(entry);
            }
            return Ok(self.cache.len() - 1);
        }

        let bsize = STREAM_BLOCK_SIZE as u64;
        let total_blocks = self.len.div_ceil(bsize);
        if block_idx >= total_blocks {
            return Err(DiscError::OutOfBounds);
        }

        // Detect sequential block misses and ramp read-ahead: 1 -> 2 -> 4 blocks.
        let desired_blocks = if self.last_miss_block.is_some_and(|prev| block_idx == prev + 1) {
            self.seq_streak = self.seq_streak.saturating_add(1);
            if self.seq_streak >= 2 { MAX_READAHEAD_BLOCKS } else { 2 }
        } else {
            self.seq_streak = 0;
            1
        };

        // Coalesce contiguous uncached blocks up to `desired_blocks` and EOF.
        let mut run = 1usize;
        while run < desired_blocks {
            let next_idx = block_idx + run as u64;
            if next_idx >= total_blocks || self.contains_block(next_idx) {
                break;
            }
            run += 1;
        }

        let start_off = block_idx * bsize;
        let end_off = ((block_idx + run as u64) * bsize).min(self.len);
        let total_len = (end_off - start_off) as usize;

        let mut staging = vec![0u8; total_len];
        self.inner.read_at(start_off, &mut staging).map_err(|e| DiscError::Io(e.to_string()))?;

        // Insert read-ahead tail blocks first, then the requested block last so
        // it sits at the MRU back of the queue.
        for step in (1..run).rev() {
            let slice_start = step * STREAM_BLOCK_SIZE;
            let slice_end = (slice_start + STREAM_BLOCK_SIZE).min(total_len);
            self.insert_block(block_idx + step as u64, staging[slice_start..slice_end].to_vec());
        }
        let first_end = STREAM_BLOCK_SIZE.min(total_len);
        let first_data = if run == 1 { staging } else { staging[..first_end].to_vec() };
        self.insert_block(block_idx, first_data);

        // Advance `last_miss_block` to the end of the coalesced run so the next
        // sequential miss right after the prefetched window continues the streak.
        self.last_miss_block = Some(block_idx + (run as u64) - 1);
        Ok(self.cache.len() - 1)
    }
}

impl DataSource for ReadAtSource {
    fn len(&self) -> u64 {
        self.len
    }

    fn read_exact_at(&mut self, mut offset: u64, mut dst: &mut [u8]) -> Result<(), DiscError> {
        if dst.is_empty() {
            return Ok(());
        }
        let end = offset.checked_add(dst.len() as u64).ok_or(DiscError::OutOfBounds)?;
        if end > self.len {
            return Err(DiscError::OutOfBounds);
        }

        // Bypass the bounded block cache for monolithic large reads (> 256 KiB)
        // to avoid evicting hot header/FST blocks and splitting one RPC into many.
        if dst.len() > LARGE_READ_BYPASS_THRESHOLD {
            return self.inner.read_at(offset, dst).map_err(|e| DiscError::Io(e.to_string()));
        }

        let bsize = STREAM_BLOCK_SIZE as u64;
        while !dst.is_empty() {
            let block_idx = offset / bsize;
            let in_block = (offset % bsize) as usize;
            let slot = self.fetch_block(block_idx)?;
            let block = &self.cache[slot].data;
            let avail = block.len().checked_sub(in_block).ok_or(DiscError::OutOfBounds)?;
            let take = avail.min(dst.len());
            dst[..take].copy_from_slice(&block[in_block..in_block + take]);
            offset += take as u64;
            dst = &mut dst[take..];
        }
        Ok(())
    }
}

/// In-memory [`DataSource`] backed by a byte vector.
pub(crate) struct MemSource {
    data: Vec<u8>,
}

impl MemSource {
    /// Wraps an owned byte buffer as a random-access source.
    pub(crate) fn new(data: Vec<u8>) -> Self {
        Self { data }
    }
}

impl DataSource for MemSource {
    fn len(&self) -> u64 {
        self.data.len() as u64
    }

    fn read_exact_at(&mut self, offset: u64, dst: &mut [u8]) -> Result<(), DiscError> {
        if dst.is_empty() {
            return Ok(());
        }
        let start = usize::try_from(offset).map_err(|_| DiscError::OutOfBounds)?;
        let end = start.checked_add(dst.len()).ok_or(DiscError::OutOfBounds)?;
        let slice = self.data.get(start..end).ok_or(DiscError::OutOfBounds)?;
        dst.copy_from_slice(slice);
        Ok(())
    }
}
