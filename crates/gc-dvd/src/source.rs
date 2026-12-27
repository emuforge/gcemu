//! Random-access byte sources backing disc container readers.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use gc_types::DiscError;

/// Random-access read-only byte source used by disc container readers.
pub(crate) trait DataSource: Send {
    /// Total byte length of the underlying file or memory buffer.
    fn len(&self) -> u64;

    /// Reads exactly `dst.len()` bytes starting at `offset`.
    fn read_exact_at(&mut self, offset: u64, dst: &mut [u8]) -> Result<(), DiscError>;
}

/// File-backed [`DataSource`].
pub(crate) struct FileSource {
    file: File,
    len: u64,
}

impl FileSource {
    /// Opens an existing host file read-only.
    pub(crate) fn open(path: &Path) -> Result<Self, DiscError> {
        let file = File::open(path).map_err(|e| DiscError::Io(e.to_string()))?;
        let len = file.metadata().map_err(|e| DiscError::Io(e.to_string()))?.len();
        Ok(Self { file, len })
    }
}

impl DataSource for FileSource {
    fn len(&self) -> u64 {
        self.len
    }

    fn read_exact_at(&mut self, offset: u64, dst: &mut [u8]) -> Result<(), DiscError> {
        if dst.is_empty() {
            return Ok(());
        }
        let end = offset.checked_add(dst.len() as u64).ok_or(DiscError::OutOfBounds)?;
        if end > self.len {
            return Err(DiscError::OutOfBounds);
        }
        self.file.seek(SeekFrom::Start(offset)).map_err(|e| DiscError::Io(e.to_string()))?;
        self.file.read_exact(dst).map_err(|e| DiscError::Io(e.to_string()))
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
