//! Standalone GameCube DOL and big-endian 32-bit PowerPC ELF executable loaders.

use gc_types::DiscError;
use sha1::{Digest, Sha1};

/// Size of the fixed GameCube DOL header (`0x100` bytes).
pub const DOL_HEADER_SIZE: usize = 0x100;

/// Number of text (code) section slots in a DOL header.
pub const DOL_NUM_TEXT: usize = 7;

/// Number of data section slots in a DOL header.
pub const DOL_NUM_DATA: usize = 11;

/// ELF magic bytes (`0x7F, 'E', 'L', 'F'`).
pub const ELF_MAGIC: [u8; 4] = [0x7F, b'E', b'L', b'F'];

const ELFCLASS32: u8 = 1;
const ELFDATA2MSB: u8 = 2;
const EM_PPC: u16 = 20;
const PT_LOAD: u32 = 1;

/// A single loadable section inside a GameCube DOL executable.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DolSection {
    /// True for a text (code) section, false for a data section.
    pub is_text: bool,
    /// Virtual/MEM1 load address.
    pub load_address: u32,
    /// Raw file offset in the DOL image.
    pub file_offset: u32,
    /// Unaligned section length declared in the DOL header.
    pub declared_size: u32,
    /// Section payload bytes (padded up to 32-byte alignment when present).
    pub data: Vec<u8>,
}

/// Parsed GameCube DOL executable image.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DolImage {
    /// Loadable text and data sections.
    pub sections: Vec<DolSection>,
    /// BSS start virtual address.
    pub bss_address: u32,
    /// BSS length in bytes to zero-fill on load.
    pub bss_size: u32,
    /// Entry point virtual address.
    pub entry_point: u32,
    /// Lowercase 40-character SHA-1 hex digest of the raw DOL bytes.
    pub sha1_hex: String,
}

impl DolImage {
    /// Parses a GameCube DOL binary from `bytes`.
    ///
    /// # Errors
    /// Returns [`DiscError::Corrupt`] if the header is truncated or any section
    /// extends past the end of `bytes`.
    pub fn parse(bytes: &[u8]) -> Result<Self, DiscError> {
        if bytes.len() < DOL_HEADER_SIZE {
            return Err(DiscError::Corrupt("DOL binary smaller than 0x100 header".into()));
        }

        let mut sections = Vec::new();
        for i in 0..DOL_NUM_TEXT {
            let file_offset = be_u32(bytes, i * 4);
            let load_address = be_u32(bytes, 0x48 + i * 4);
            let declared_size = be_u32(bytes, 0x90 + i * 4);
            if declared_size == 0 {
                continue;
            }
            let data = extract_dol_section(bytes, file_offset, declared_size)?;
            sections.push(DolSection {
                is_text: true,
                load_address,
                file_offset,
                declared_size,
                data,
            });
        }

        for i in 0..DOL_NUM_DATA {
            let file_offset = be_u32(bytes, 0x1C + i * 4);
            let load_address = be_u32(bytes, 0x64 + i * 4);
            let declared_size = be_u32(bytes, 0xAC + i * 4);
            if declared_size == 0 {
                continue;
            }
            let data = extract_dol_section(bytes, file_offset, declared_size)?;
            sections.push(DolSection {
                is_text: false,
                load_address,
                file_offset,
                declared_size,
                data,
            });
        }

        let bss_address = be_u32(bytes, 0xD8);
        let bss_size = be_u32(bytes, 0xDC);
        let entry_point = be_u32(bytes, 0xE0);

        if sections.is_empty() || entry_point == 0 {
            return Err(DiscError::Corrupt("DOL has no sections or zero entry point".into()));
        }

        Ok(Self { sections, bss_address, bss_size, entry_point, sha1_hex: sha1_hex(bytes) })
    }

    /// Computes the total byte length of a DOL embedded in a disc image by
    /// inspecting its 256-byte header.
    #[must_use]
    pub fn total_size_from_header(header: &[u8; DOL_HEADER_SIZE]) -> u32 {
        let mut end = DOL_HEADER_SIZE as u32;
        for i in 0..DOL_NUM_TEXT {
            let off = be_u32(header, i * 4);
            let size = be_u32(header, 0x90 + i * 4);
            if size != 0 {
                end = end.max(off.saturating_add(size));
            }
        }
        for i in 0..DOL_NUM_DATA {
            let off = be_u32(header, 0x1C + i * 4);
            let size = be_u32(header, 0xAC + i * 4);
            if size != 0 {
                end = end.max(off.saturating_add(size));
            }
        }
        end
    }
}

fn extract_dol_section(
    bytes: &[u8],
    file_offset: u32,
    declared_size: u32,
) -> Result<Vec<u8>, DiscError> {
    let start = file_offset as usize;
    let decl_end = start
        .checked_add(declared_size as usize)
        .ok_or_else(|| DiscError::Corrupt("DOL section size overflow".into()))?;
    if decl_end > bytes.len() {
        return Err(DiscError::Corrupt(format!(
            "DOL section [{start:#x}..{decl_end:#x}] exceeds binary length {:#x}",
            bytes.len()
        )));
    }
    let aligned_size = ((declared_size as usize) + 31) & !31;
    let mut data = vec![0u8; aligned_size];
    let avail = (bytes.len() - start).min(aligned_size);
    data[..avail].copy_from_slice(&bytes[start..start + avail]);
    Ok(data)
}

/// A single `PT_LOAD` segment from a 32-bit big-endian PowerPC ELF binary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ElfSegment {
    /// Virtual address (`p_vaddr`).
    pub vaddr: u32,
    /// Physical address (`p_paddr`).
    pub paddr: u32,
    /// Total memory footprint (`p_memsz`; tail beyond `data.len()` is zero-filled).
    pub mem_size: u32,
    /// ELF segment flags (`PF_X = 1`, `PF_W = 2`, `PF_R = 4`).
    pub flags: u32,
    /// Initialized segment bytes (`p_filesz`).
    pub data: Vec<u8>,
}

/// Parsed 32-bit big-endian PowerPC ELF executable (devkitPPC / `gc-hwtests`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ElfImage {
    /// Entry point virtual address (`e_entry`).
    pub entry_point: u32,
    /// Loadable `PT_LOAD` program segments.
    pub segments: Vec<ElfSegment>,
    /// Lowercase 40-character SHA-1 hex digest of the raw ELF bytes.
    pub sha1_hex: String,
}

impl ElfImage {
    /// Parses a 32-bit big-endian PowerPC ELF binary from `bytes`.
    ///
    /// # Errors
    /// Returns [`DiscError`] if the ELF header is invalid, not 32-bit BE PPC, or truncated.
    pub fn parse(bytes: &[u8]) -> Result<Self, DiscError> {
        const EHDR_SIZE: usize = 52;
        const PHDR_SIZE: usize = 32;

        if bytes.len() < EHDR_SIZE {
            return Err(DiscError::Corrupt("ELF file smaller than 52-byte header".into()));
        }
        if bytes[0..4] != ELF_MAGIC {
            return Err(DiscError::UnsupportedFormat("not an ELF file".into()));
        }
        if bytes[4] != ELFCLASS32 || bytes[5] != ELFDATA2MSB {
            return Err(DiscError::UnsupportedFormat(
                "only 32-bit big-endian ELF files are supported".into(),
            ));
        }

        let machine = be_u16(bytes, 18);
        if machine != EM_PPC {
            return Err(DiscError::UnsupportedFormat(format!(
                "expected PowerPC ELF (EM_PPC=20), found machine={machine}"
            )));
        }

        let entry_point = be_u32(bytes, 24);
        let phoff = be_u32(bytes, 28) as usize;
        let ehsize = be_u16(bytes, 40) as usize;
        let phentsize = be_u16(bytes, 42) as usize;
        let phnum = be_u16(bytes, 44) as usize;

        if ehsize != EHDR_SIZE || (phnum != 0 && phentsize != PHDR_SIZE) {
            return Err(DiscError::Corrupt("invalid ELF header or program header size".into()));
        }
        let ph_end = phoff
            .checked_add(phnum * PHDR_SIZE)
            .ok_or_else(|| DiscError::Corrupt("ELF program header table overflow".into()))?;
        if ph_end > bytes.len() {
            return Err(DiscError::Corrupt("ELF program header table out of bounds".into()));
        }

        let mut segments = Vec::new();
        for i in 0..phnum {
            let off = phoff + i * PHDR_SIZE;
            let p_type = be_u32(bytes, off);
            if p_type != PT_LOAD {
                continue;
            }
            let p_offset = be_u32(bytes, off + 4) as usize;
            let p_vaddr = be_u32(bytes, off + 8);
            let p_paddr = be_u32(bytes, off + 12);
            let p_filesz = be_u32(bytes, off + 16) as usize;
            let p_memsz = be_u32(bytes, off + 20);
            let p_flags = be_u32(bytes, off + 24);

            if p_filesz > p_memsz as usize {
                return Err(DiscError::Corrupt("ELF segment p_filesz > p_memsz".into()));
            }
            let seg_end = p_offset
                .checked_add(p_filesz)
                .ok_or_else(|| DiscError::Corrupt("ELF segment offset overflow".into()))?;
            if seg_end > bytes.len() {
                return Err(DiscError::Corrupt("ELF segment data out of bounds".into()));
            }
            segments.push(ElfSegment {
                vaddr: p_vaddr,
                paddr: p_paddr,
                mem_size: p_memsz,
                flags: p_flags,
                data: bytes[p_offset..seg_end].to_vec(),
            });
        }

        Ok(Self { entry_point, segments, sha1_hex: sha1_hex(bytes) })
    }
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

#[inline]
fn be_u16(bytes: &[u8], off: usize) -> u16 {
    u16::from_be_bytes([bytes[off], bytes[off + 1]])
}

#[inline]
fn be_u32(bytes: &[u8], off: usize) -> u32 {
    u32::from_be_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}
