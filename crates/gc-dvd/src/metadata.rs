//! GameCube disc header (`boot.bin`, `bi2.bin`), Apploader, FST, and title identification.

use std::fs;
use std::path::Path;

use gc_types::{DiscDrive, DiscError, Region};
use sha1::{Digest, Sha1};

use crate::containers::{CISO_MAGIC, CisoReader, GCZ_MAGIC, GczReader, IsoReader};
use crate::exec::{DOL_HEADER_SIZE, DolImage, ELF_MAGIC, ElfImage};
use crate::rvz::{RVZ_MAGIC, RvzReader, WIA_MAGIC};

/// Magic word at offset `0x1C` in every retail GameCube disc header.
pub const GC_DISC_MAGIC: u32 = 0xC233_9F3D;

/// Standard logical byte size of a GameCube miniDVD (`0x5705_8000` = 1,459,978,240 bytes).
pub const GC_DISC_SIZE: u64 = 0x5705_8000;

/// Offset of `boot.bin` on disc (`0x0000`).
pub const BOOT_HEADER_OFFSET: u64 = 0x0000;

/// Size of `boot.bin` (`0x0440` bytes).
pub const BOOT_HEADER_SIZE: usize = 0x0440;

/// Offset of `bi2.bin` on disc (`0x0440`).
pub const BI2_OFFSET: u64 = 0x0440;

/// Size of `bi2.bin` (`0x2000` bytes).
pub const BI2_SIZE: usize = 0x2000;

/// Offset of the Apploader header on disc (`0x2440`).
pub const APPLOADER_OFFSET: u64 = 0x2440;

/// Size of the Apploader header (`0x20` bytes).
pub const APPLOADER_HEADER_SIZE: usize = 0x20;

const FST_ENTRY_SIZE: usize = 12;

/// Detected GameCube media container or executable format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiscFormat {
    /// Dolphin RVZ compressed disc image.
    Rvz,
    /// WIA compressed disc image.
    Wia,
    /// Raw GameCube `.iso` or `.gcm` disc image.
    Iso,
    /// Sparse Compact ISO (`.ciso`).
    Ciso,
    /// Dolphin zlib-compressed `.gcz`.
    Gcz,
    /// Standalone GameCube `.dol` executable.
    Dol,
    /// Standalone 32-bit big-endian PowerPC `.elf` executable.
    Elf,
}

/// Parsed GameCube `boot.bin` header (`0x0000..0x0440`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BootHeader {
    /// Six-byte Game ID (4-byte game code + 2-byte maker code, e.g. `GM4E01`).
    pub game_id: [u8; 6],
    /// Zero-based disc number (`0` for disc 1).
    pub disc_number: u8,
    /// Disc revision number.
    pub revision: u8,
    /// Non-zero when DTK audio streaming is enabled for this disc.
    pub audio_streaming: u8,
    /// DTK streaming buffer size selector (`0` = default 10 sectors).
    pub stream_buf_size: u8,
    /// GameCube disc magic word (`0xC233_9F3D`).
    pub gc_magic: u32,
    /// Internal NUL-terminated game title (`0x0020..0x0400`).
    pub title: String,
    /// Offset of the debug monitor on disc (`0x0400`).
    pub debug_monitor_offset: u32,
    /// Load address of the debug monitor (`0x0404`).
    pub debug_monitor_addr: u32,
    /// Disc offset of the main executable DOL (`0x0420`).
    pub dol_offset: u32,
    /// Disc offset of the File System Table (`0x0424`).
    pub fst_offset: u32,
    /// Byte length of the FST (`0x0428`).
    pub fst_size: u32,
    /// Maximum FST size across multi-disc sets (`0x042C`).
    pub fst_max_size: u32,
    /// User position offset (`0x0430`).
    pub user_position: u32,
    /// User length (`0x0434`).
    pub user_length: u32,
}

impl BootHeader {
    /// Parses `boot.bin` from a 0x440-byte slice.
    ///
    /// # Errors
    /// Returns [`DiscError::Corrupt`] if the slice is short or lacks [`GC_DISC_MAGIC`].
    pub fn parse(bytes: &[u8]) -> Result<Self, DiscError> {
        if bytes.len() < BOOT_HEADER_SIZE {
            return Err(DiscError::Corrupt("boot.bin smaller than 0x440 bytes".into()));
        }
        let gc_magic = be_u32(bytes, 0x1C);
        if gc_magic != GC_DISC_MAGIC {
            return Err(DiscError::Corrupt(format!(
                "invalid GC boot.bin magic {gc_magic:#010x} (expected {GC_DISC_MAGIC:#010x})"
            )));
        }
        let mut game_id = [0u8; 6];
        game_id.copy_from_slice(&bytes[0..6]);
        let title_raw = &bytes[0x20..0x400];
        let title_end = title_raw.iter().position(|&b| b == 0).unwrap_or(title_raw.len());
        let title = String::from_utf8_lossy(&title_raw[..title_end]).trim().to_string();

        Ok(Self {
            game_id,
            disc_number: bytes[6],
            revision: bytes[7],
            audio_streaming: bytes[8],
            stream_buf_size: bytes[9],
            gc_magic,
            title,
            debug_monitor_offset: be_u32(bytes, 0x400),
            debug_monitor_addr: be_u32(bytes, 0x404),
            dol_offset: be_u32(bytes, 0x420),
            fst_offset: be_u32(bytes, 0x424),
            fst_size: be_u32(bytes, 0x428),
            fst_max_size: be_u32(bytes, 0x42C),
            user_position: be_u32(bytes, 0x430),
            user_length: be_u32(bytes, 0x434),
        })
    }

    /// Reads and parses `boot.bin` from an open [`DiscDrive`].
    ///
    /// # Errors
    /// Returns [`DiscError`] if reading fails or `boot.bin` is invalid.
    pub fn read_from(drive: &mut dyn DiscDrive) -> Result<Self, DiscError> {
        let mut buf = vec![0u8; BOOT_HEADER_SIZE];
        drive.read_bytes(BOOT_HEADER_OFFSET, &mut buf)?;
        Self::parse(&buf)
    }

    /// Returns the 6-character ASCII Game ID (e.g. `"GM4E01"`).
    #[must_use]
    pub fn game_id_str(&self) -> String {
        String::from_utf8_lossy(&self.game_id).into_owned()
    }

    /// Returns the 2-character ASCII maker code (bytes 4..6 of Game ID).
    #[must_use]
    pub fn maker_code(&self) -> String {
        String::from_utf8_lossy(&self.game_id[4..6]).into_owned()
    }

    /// Infers the console [`Region`] from the 4th byte of the Game ID.
    #[must_use]
    pub fn region_from_game_id(&self) -> Region {
        match self.game_id[3] {
            b'J' | b'K' => Region::NtscJ,
            b'P' | b'D' | b'F' | b'I' | b'S' | b'U' | b'X' | b'Y' => Region::Pal,
            _ => Region::NtscU,
        }
    }
}

/// Parsed GameCube `bi2.bin` disc information block (`0x0440..0x2440`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Bi2Header {
    /// Debug monitor size (`0x00`).
    pub debug_monitor_size: u32,
    /// Simulated memory size (`0x04`, typically `0x0180_0000` = 24 MiB).
    pub simulated_mem_size: u32,
    /// Argument offset (`0x08`).
    pub argument_offset: u32,
    /// Debug flag (`0x0C`).
    pub debug_flag: u32,
    /// Track location (`0x10`).
    pub track_location: u32,
    /// Track size (`0x14`).
    pub track_size: u32,
    /// Region/country code (`0x18`: `0` = NTSC-J, `1` = NTSC-U, `2` = PAL, `4` = NTSC-K).
    pub country_code: u32,
    /// Total disc count (`0x1C`).
    pub total_disc: u32,
}

impl Bi2Header {
    /// Parses `bi2.bin` from a slice of at least 0x20 bytes (typically 0x2000).
    ///
    /// # Errors
    /// Returns [`DiscError::Corrupt`] if the slice is smaller than 0x20 bytes.
    pub fn parse(bytes: &[u8]) -> Result<Self, DiscError> {
        if bytes.len() < 0x20 {
            return Err(DiscError::Corrupt("bi2.bin smaller than 0x20 bytes".into()));
        }
        Ok(Self {
            debug_monitor_size: be_u32(bytes, 0x00),
            simulated_mem_size: be_u32(bytes, 0x04),
            argument_offset: be_u32(bytes, 0x08),
            debug_flag: be_u32(bytes, 0x0C),
            track_location: be_u32(bytes, 0x10),
            track_size: be_u32(bytes, 0x14),
            country_code: be_u32(bytes, 0x18),
            total_disc: be_u32(bytes, 0x1C),
        })
    }

    /// Reads and parses `bi2.bin` from an open [`DiscDrive`].
    ///
    /// # Errors
    /// Returns [`DiscError`] if reading fails.
    pub fn read_from(drive: &mut dyn DiscDrive) -> Result<Self, DiscError> {
        let mut buf = [0u8; 0x20];
        drive.read_bytes(BI2_OFFSET, &mut buf)?;
        Self::parse(&buf)
    }

    /// Converts the BI2 `country_code` field to a [`Region`], returning `None`
    /// for unrecognized codes.
    #[must_use]
    pub const fn region(&self) -> Option<Region> {
        match self.country_code {
            0 | 4 => Some(Region::NtscJ),
            1 => Some(Region::NtscU),
            2 => Some(Region::Pal),
            _ => None,
        }
    }
}

/// Parsed GameCube Apploader header located at disc offset `0x2440`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ApploaderHeader {
    /// ASCII revision date string (e.g. `"2003/04/17"`).
    pub date: String,
    /// Entry point virtual address (typically `0x8120_0000`..`0x8120_1000`).
    pub entry_point: u32,
    /// Apploader main code/data size in bytes (`0x14`).
    pub size: u32,
    /// Apploader trailer size in bytes (`0x18`).
    pub trailer_size: u32,
}

impl ApploaderHeader {
    /// Parses the 32-byte Apploader header from `bytes`.
    ///
    /// # Errors
    /// Returns [`DiscError::Corrupt`] if `bytes` is shorter than 32 bytes.
    pub fn parse(bytes: &[u8]) -> Result<Self, DiscError> {
        if bytes.len() < APPLOADER_HEADER_SIZE {
            return Err(DiscError::Corrupt("apploader header shorter than 0x20 bytes".into()));
        }
        let date_raw = &bytes[0..16];
        let date_end = date_raw.iter().position(|&b| b == 0).unwrap_or(date_raw.len());
        let date = String::from_utf8_lossy(&date_raw[..date_end]).trim().to_string();
        Ok(Self {
            date,
            entry_point: be_u32(bytes, 0x10),
            size: be_u32(bytes, 0x14),
            trailer_size: be_u32(bytes, 0x18),
        })
    }

    /// Reads and parses the Apploader header from disc offset `0x2440`.
    ///
    /// # Errors
    /// Returns [`DiscError`] if reading fails.
    pub fn read_from(drive: &mut dyn DiscDrive) -> Result<Self, DiscError> {
        let mut buf = [0u8; APPLOADER_HEADER_SIZE];
        drive.read_bytes(APPLOADER_OFFSET, &mut buf)?;
        Self::parse(&buf)
    }

    /// Total Apploader payload size including the 32-byte header and trailer.
    #[must_use]
    pub const fn total_size(&self) -> u64 {
        APPLOADER_HEADER_SIZE as u64 + self.size as u64 + self.trailer_size as u64
    }
}

/// A single file or directory node in a GameCube File System Table (FST).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FstEntry {
    /// Zero-based FST entry index (`0` is the root directory).
    pub index: u32,
    /// True if this node is a directory, false if it is a regular file.
    pub is_dir: bool,
    /// Entry base name (empty for root).
    pub name: String,
    /// Normalized slash-separated path from root (e.g. `"opening.bnr"` or `"AudioRes/GCKart.baa"`).
    pub path: String,
    /// Disc byte offset for files, or parent entry index for directories.
    pub offset_or_parent: u64,
    /// Byte length for files, or exclusive end entry index (`next_index`) for directories.
    pub size_or_next: u32,
}

/// Parsed GameCube File System Table (FST).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fst {
    entries: Vec<FstEntry>,
}

impl Fst {
    /// Parses a GameCube FST from raw table bytes (`offset_shift = 0`).
    ///
    /// # Errors
    /// Returns [`DiscError::Corrupt`] if the root entry or string table is truncated or invalid.
    pub fn parse(raw: &[u8]) -> Result<Self, DiscError> {
        if raw.len() < FST_ENTRY_SIZE {
            return Err(DiscError::Corrupt("FST smaller than 12-byte root entry".into()));
        }
        let total_entries = be_u32(raw, 8) as usize;
        if total_entries == 0 {
            return Err(DiscError::Corrupt("FST root reports zero entries".into()));
        }
        let table_bytes = total_entries
            .checked_mul(FST_ENTRY_SIZE)
            .ok_or_else(|| DiscError::Corrupt("FST entry table size overflow".into()))?;
        if table_bytes > raw.len() {
            return Err(DiscError::Corrupt(format!(
                "FST entry table ({table_bytes} B) exceeds FST size ({} B)",
                raw.len()
            )));
        }
        let string_table = &raw[table_bytes..];

        let mut entries = Vec::with_capacity(total_entries);
        // Track directory stack of `(end_index, prefix_path)`.
        let mut dir_stack: Vec<(usize, String)> = Vec::new();

        for idx in 0..total_entries {
            while let Some((end_idx, _)) = dir_stack.last() {
                if idx >= *end_idx {
                    dir_stack.pop();
                } else {
                    break;
                }
            }

            let base = idx * FST_ENTRY_SIZE;
            let flags_and_name = be_u32(raw, base);
            let is_dir = (flags_and_name & 0xFF00_0000) != 0;
            let name_off = (flags_and_name & 0x00FF_FFFF) as usize;
            let offset_or_parent = u64::from(be_u32(raw, base + 4));
            let size_or_next = be_u32(raw, base + 8);

            let name =
                if idx == 0 { String::new() } else { read_c_string(string_table, name_off)? };

            let path = if idx == 0 {
                String::new()
            } else if let Some((_, prefix)) = dir_stack.last()
                && !prefix.is_empty()
            {
                format!("{prefix}/{name}")
            } else {
                name.clone()
            };

            if is_dir {
                let end_idx = (size_or_next as usize).min(total_entries);
                dir_stack.push((end_idx, path.clone()));
            }

            entries.push(FstEntry {
                index: idx as u32,
                is_dir,
                name,
                path,
                offset_or_parent,
                size_or_next,
            });
        }

        Ok(Self { entries })
    }

    /// Reads and parses the FST from `drive` using `boot.fst_offset` and `boot.fst_size`.
    ///
    /// # Errors
    /// Returns [`DiscError`] if FST bounds are invalid or reading fails.
    pub fn read_from(drive: &mut dyn DiscDrive, boot: &BootHeader) -> Result<Self, DiscError> {
        if boot.fst_offset == 0 || boot.fst_size < FST_ENTRY_SIZE as u32 {
            return Err(DiscError::Corrupt("missing or empty FST in boot.bin".into()));
        }
        let mut buf = vec![0u8; boot.fst_size as usize];
        drive.read_bytes(u64::from(boot.fst_offset), &mut buf)?;
        Self::parse(&buf)
    }

    /// Total number of FST entries including the root directory.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns true if the FST has no entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// All parsed FST entries in index order.
    #[must_use]
    pub fn entries(&self) -> &[FstEntry] {
        &self.entries
    }

    /// Looks up a file or directory by path (case-insensitive, optional leading `/`).
    #[must_use]
    pub fn find(&self, path: &str) -> Option<&FstEntry> {
        let normalized = path.trim_start_matches('/');
        self.entries.iter().skip(1).find(|e| e.path.eq_ignore_ascii_case(normalized))
    }

    /// Reads the entire contents of a file entry located at `path` from `drive`.
    ///
    /// # Errors
    /// Returns [`DiscError`] if the path does not exist, refers to a directory, or reading fails.
    pub fn read_file(&self, drive: &mut dyn DiscDrive, path: &str) -> Result<Vec<u8>, DiscError> {
        let entry = self
            .find(path)
            .ok_or_else(|| DiscError::Corrupt(format!("FST file not found: {path}")))?;
        if entry.is_dir {
            return Err(DiscError::Corrupt(format!("FST path is a directory: {path}")));
        }
        let mut out = vec![0u8; entry.size_or_next as usize];
        drive.read_bytes(entry.offset_or_parent, &mut out)?;
        Ok(out)
    }
}

/// Canonical title identity returned by [`identify_path`] and [`identify_bytes`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiscIdentity {
    /// Canonical identifier: 6-char Game ID (e.g. `"GM4E01"`) for discs, or
    /// 40-char lowercase SHA-1 hex digest for standalone DOL/ELF binaries.
    pub id: String,
    /// Disc number (`0` for disc 1 or executables).
    pub disc_number: u8,
    /// Disc revision (`0` for executables).
    pub revision: u8,
    /// Detected console region.
    pub region: Region,
    /// Human-readable title from `boot.bin` or fallback filename.
    pub title: String,
    /// Detected container or executable format.
    pub format: DiscFormat,
}

/// Identifies a GameCube disc image or standalone DOL/ELF file on disk.
///
/// # Errors
/// Returns [`DiscError`] if the file cannot be read or is not a supported format.
pub fn identify_path(path: &Path) -> Result<DiscIdentity, DiscError> {
    let mut head = [0u8; 32];
    {
        use std::io::Read;
        let mut f = fs::File::open(path).map_err(|e| DiscError::Io(e.to_string()))?;
        let n = f.read(&mut head).map_err(|e| DiscError::Io(e.to_string()))?;
        if n < 4 {
            return Err(DiscError::UnsupportedFormat("file too small to identify".into()));
        }
    }

    if head[0..4] == RVZ_MAGIC || head[0..4] == WIA_MAGIC {
        let mut reader = RvzReader::open(path)?;
        let fmt = if reader.header_info().is_rvz { DiscFormat::Rvz } else { DiscFormat::Wia };
        return identify_drive(&mut reader, fmt);
    }
    if head[0..4] == CISO_MAGIC {
        let mut reader = CisoReader::open(path)?;
        return identify_drive(&mut reader, DiscFormat::Ciso);
    }
    if u32::from_le_bytes([head[0], head[1], head[2], head[3]]) == GCZ_MAGIC {
        let mut reader = GczReader::open(path)?;
        return identify_drive(&mut reader, DiscFormat::Gcz);
    }
    if head[0..4] == ELF_MAGIC {
        let bytes = fs::read(path).map_err(|e| DiscError::Io(e.to_string()))?;
        let fallback_title =
            path.file_stem().and_then(|s| s.to_str()).unwrap_or("Homebrew ELF").to_string();
        return identify_elf(&bytes, fallback_title);
    }
    if be_u32(&head, 0x1C) == GC_DISC_MAGIC {
        let mut reader = IsoReader::open(path)?;
        return identify_drive(&mut reader, DiscFormat::Iso);
    }

    // Fallback: attempt standalone DOL executable parsing.
    let bytes = fs::read(path).map_err(|e| DiscError::Io(e.to_string()))?;
    let fallback_title =
        path.file_stem().and_then(|s| s.to_str()).unwrap_or("Homebrew DOL").to_string();
    identify_dol(&bytes, fallback_title)
}

/// Identifies a GameCube disc image or standalone DOL/ELF from an in-memory buffer.
///
/// # Errors
/// Returns [`DiscError`] if `bytes` is not a recognized GameCube format.
pub fn identify_bytes(bytes: &[u8]) -> Result<DiscIdentity, DiscError> {
    if bytes.len() < 4 {
        return Err(DiscError::UnsupportedFormat("buffer too small to identify".into()));
    }
    if bytes[0..4] == RVZ_MAGIC || bytes[0..4] == WIA_MAGIC {
        let mut reader = RvzReader::from_bytes(bytes.to_vec())?;
        let fmt = if reader.header_info().is_rvz { DiscFormat::Rvz } else { DiscFormat::Wia };
        return identify_drive(&mut reader, fmt);
    }
    if bytes[0..4] == CISO_MAGIC {
        let mut reader = CisoReader::from_bytes(bytes.to_vec())?;
        return identify_drive(&mut reader, DiscFormat::Ciso);
    }
    if u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) == GCZ_MAGIC {
        let mut reader = GczReader::from_bytes(bytes.to_vec())?;
        return identify_drive(&mut reader, DiscFormat::Gcz);
    }
    if bytes[0..4] == ELF_MAGIC {
        return identify_elf(bytes, "Homebrew ELF".into());
    }
    if bytes.len() >= 0x20 && be_u32(bytes, 0x1C) == GC_DISC_MAGIC {
        let mut reader = IsoReader::from_bytes(bytes.to_vec())?;
        return identify_drive(&mut reader, DiscFormat::Iso);
    }
    if bytes.len() >= DOL_HEADER_SIZE {
        return identify_dol(bytes, "Homebrew DOL".into());
    }
    Err(DiscError::UnsupportedFormat("unrecognized GameCube media format".into()))
}

pub(crate) fn identify_drive(
    drive: &mut dyn DiscDrive,
    format: DiscFormat,
) -> Result<DiscIdentity, DiscError> {
    let boot = BootHeader::read_from(drive)?;
    let region = Bi2Header::read_from(drive)
        .ok()
        .and_then(|bi2| bi2.region())
        .unwrap_or_else(|| boot.region_from_game_id());
    Ok(DiscIdentity {
        id: boot.game_id_str(),
        disc_number: boot.disc_number,
        revision: boot.revision,
        region,
        title: boot.title,
        format,
    })
}

fn identify_dol(bytes: &[u8], title: String) -> Result<DiscIdentity, DiscError> {
    let _dol = DolImage::parse(bytes)?;
    Ok(DiscIdentity {
        id: sha1_hex(bytes),
        disc_number: 0,
        revision: 0,
        region: Region::NtscU,
        title,
        format: DiscFormat::Dol,
    })
}

fn identify_elf(bytes: &[u8], title: String) -> Result<DiscIdentity, DiscError> {
    let _elf = ElfImage::parse(bytes)?;
    Ok(DiscIdentity {
        id: sha1_hex(bytes),
        disc_number: 0,
        revision: 0,
        region: Region::NtscU,
        title,
        format: DiscFormat::Elf,
    })
}

fn sha1_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha1::new();
    hasher.update(bytes);
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(40);
    for byte in digest {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{byte:02x}");
    }
    hex
}

fn read_c_string(table: &[u8], offset: usize) -> Result<String, DiscError> {
    let tail = table
        .get(offset..)
        .ok_or_else(|| DiscError::Corrupt(format!("FST string offset {offset:#x} out of range")))?;
    let end = tail.iter().position(|&b| b == 0).unwrap_or(tail.len());
    Ok(String::from_utf8_lossy(&tail[..end]).into_owned())
}

#[inline]
fn be_u32(bytes: &[u8], off: usize) -> u32 {
    u32::from_be_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}
