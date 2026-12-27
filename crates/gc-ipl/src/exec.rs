//! Pure-Rust GameCube `.dol` and big-endian PowerPC `.elf` executable loaders.
//!
//! Used for direct sideloading of homebrew, test suites (`gc-hwtests`), and
//! extracted GameCube DOL executables into 24 MiB MEM1 without requiring any
//! IPL ROM. Wii Ancast and MEM2 loading are excluded.

use std::fmt;

use gc_types::map::MEM1_SIZE;

/// Number of text sections in a standard GameCube `.dol` header.
pub const DOL_NUM_TEXT: usize = 7;

/// Number of data sections in a standard GameCube `.dol` header.
pub const DOL_NUM_DATA: usize = 11;

/// Byte size of a `.dol` file header (`0x100` bytes).
pub const DOL_HEADER_SIZE: usize = 0x100;

/// ELF32 big-endian PowerPC constants.
const ELF_MAGIC: [u8; 4] = [0x7F, b'E', b'L', b'F'];
const ELFCLASS32: u8 = 1;
const ELFDATA2MSB: u8 = 2;
const ET_EXEC: u16 = 2;
const EM_PPC: u16 = 20;
const PT_LOAD: u32 = 1;
const ELF32_EHDR_SIZE: usize = 52;
const ELF32_PHDR_SIZE: usize = 32;

/// Error returned while parsing or loading a `.dol` or `.elf` binary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExecError {
    /// Input buffer is too short or malformed.
    InvalidHeader(&'static str),
    /// A section or segment lies outside the executable bytes.
    SectionOutOfFileBounds,
    /// A section or segment target address lies outside retail 24 MiB MEM1.
    AddressOutOfMem1 {
        /// Virtual or physical address requested by the executable.
        address: u32,
        /// Byte length of the section.
        size: u32,
    },
    /// ELF is relocatable or targets a non-PowerPC architecture.
    UnsupportedElf(&'static str),
}

impl fmt::Display for ExecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidHeader(msg) => write!(f, "invalid executable header: {msg}"),
            Self::SectionOutOfFileBounds => f.write_str("executable section extends past EOF"),
            Self::AddressOutOfMem1 { address, size } => {
                write!(f, "section 0x{address:08X} (+0x{size:X}) lies outside 24 MiB MEM1")
            }
            Self::UnsupportedElf(msg) => write!(f, "unsupported ELF binary: {msg}"),
        }
    }
}

impl std::error::Error for ExecError {}

/// One loadable code or data section inside a parsed [`DolImage`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DolSection<'a> {
    /// Target virtual load address (typically `0x8000_3100..0x8180_0000`).
    pub address: u32,
    /// Section payload slice (32-byte aligned when available in the file).
    pub data: &'a [u8],
}

/// Parsed GameCube `.dol` executable.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DolImage<'a> {
    /// Loadable text and data sections.
    pub sections: Vec<DolSection<'a>>,
    /// BSS start virtual address (`0` if unused).
    pub bss_address: u32,
    /// BSS byte length (`0` if unused).
    pub bss_size: u32,
    /// Entry point virtual PC (`0x8000_0000+`).
    pub entry_point: u32,
}

fn read_be32(bytes: &[u8], off: usize) -> u32 {
    u32::from_be_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

fn read_be16(bytes: &[u8], off: usize) -> u16 {
    u16::from_be_bytes([bytes[off], bytes[off + 1]])
}

fn map_to_mem1(address: u32, size: u32, mem1_len: usize) -> Result<usize, ExecError> {
    let phys = (address & 0x3FFF_FFFF) as usize;
    let end =
        phys.checked_add(size as usize).ok_or(ExecError::AddressOutOfMem1 { address, size })?;
    if end > mem1_len.min(MEM1_SIZE) {
        return Err(ExecError::AddressOutOfMem1 { address, size });
    }
    Ok(phys)
}

impl<'a> DolImage<'a> {
    /// Parses a GameCube `.dol` executable from raw bytes.
    ///
    /// # Errors
    /// Returns [`ExecError`] if the header is truncated or a text section lies
    /// outside `bytes`.
    pub fn parse(bytes: &'a [u8]) -> Result<Self, ExecError> {
        if bytes.len() < DOL_HEADER_SIZE {
            return Err(ExecError::InvalidHeader("DOL shorter than 256-byte header"));
        }

        let mut text_off = [0u32; DOL_NUM_TEXT];
        let mut data_off = [0u32; DOL_NUM_DATA];
        let mut text_addr = [0u32; DOL_NUM_TEXT];
        let mut data_addr = [0u32; DOL_NUM_DATA];
        let mut text_size = [0u32; DOL_NUM_TEXT];
        let mut data_size = [0u32; DOL_NUM_DATA];

        for i in 0..DOL_NUM_TEXT {
            text_off[i] = read_be32(bytes, i * 4);
            text_addr[i] = read_be32(bytes, 0x48 + i * 4);
            text_size[i] = read_be32(bytes, 0x90 + i * 4);
        }
        for i in 0..DOL_NUM_DATA {
            data_off[i] = read_be32(bytes, 0x1C + i * 4);
            data_addr[i] = read_be32(bytes, 0x64 + i * 4);
            data_size[i] = read_be32(bytes, 0xAC + i * 4);
        }

        let bss_address = read_be32(bytes, 0xD8);
        let bss_size = read_be32(bytes, 0xDC);
        let entry_point = read_be32(bytes, 0xE0);

        let mut sections = Vec::with_capacity(DOL_NUM_TEXT + DOL_NUM_DATA);

        for i in 0..DOL_NUM_TEXT {
            if text_size[i] == 0 {
                continue;
            }
            let aligned = ((u64::from(text_size[i]) + 31) & !31) as usize;
            let start = text_off[i] as usize;
            let end = start.checked_add(aligned).ok_or(ExecError::SectionOutOfFileBounds)?;
            if end > bytes.len() {
                return Err(ExecError::SectionOutOfFileBounds);
            }
            sections.push(DolSection { address: text_addr[i], data: &bytes[start..end] });
        }

        for i in 0..DOL_NUM_DATA {
            if data_size[i] == 0 {
                continue;
            }
            let start = data_off[i] as usize;
            if start > bytes.len() {
                return Err(ExecError::SectionOutOfFileBounds);
            }
            // Match Dolphin DolReader: allow a data section whose trailing
            // padding or appended payload extends past EOF by clamping to EOF.
            let aligned = ((u64::from(data_size[i]) + 31) & !31) as usize;
            let avail = bytes.len() - start;
            let len = aligned.min(avail);
            sections.push(DolSection { address: data_addr[i], data: &bytes[start..start + len] });
        }

        Ok(Self { sections, bss_address, bss_size, entry_point })
    }

    /// Loads all sections into `mem1`, zeroes BSS, and returns the entry point PC.
    ///
    /// # Errors
    /// Returns [`ExecError::AddressOutOfMem1`] if any section or BSS lies
    /// outside `mem1`.
    pub fn load_into_mem1(&self, mem1: &mut [u8]) -> Result<u32, ExecError> {
        for sec in &self.sections {
            let phys = map_to_mem1(sec.address, sec.data.len() as u32, mem1.len())?;
            mem1[phys..phys + sec.data.len()].copy_from_slice(sec.data);
        }
        if self.bss_size > 0 {
            let phys = map_to_mem1(self.bss_address, self.bss_size, mem1.len())?;
            mem1[phys..phys + self.bss_size as usize].fill(0);
        }
        Ok(self.entry_point)
    }
}

/// One loadable `PT_LOAD` segment inside a parsed [`ElfImage`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ElfSegment<'a> {
    /// Target virtual load address (`0x8000_0000+`).
    pub load_addr: u32,
    /// Initialized segment bytes from the file.
    pub data: &'a [u8],
    /// Total in-memory size (`>= data.len()`; trailing bytes are zeroed).
    pub mem_size: u32,
}

/// Parsed big-endian 32-bit PowerPC ELF executable.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ElfImage<'a> {
    /// Loadable `PT_LOAD` segments.
    pub segments: Vec<ElfSegment<'a>>,
    /// Entry point virtual PC.
    pub entry_point: u32,
}

impl<'a> ElfImage<'a> {
    /// Parses a big-endian 32-bit PowerPC executable ELF from raw bytes.
    ///
    /// # Errors
    /// Returns [`ExecError`] if the ELF magic, class, endianness, machine type,
    /// or program header table is invalid.
    pub fn parse(bytes: &'a [u8]) -> Result<Self, ExecError> {
        if bytes.len() < ELF32_EHDR_SIZE {
            return Err(ExecError::InvalidHeader("ELF shorter than 52-byte header"));
        }
        if bytes[0..4] != ELF_MAGIC {
            return Err(ExecError::InvalidHeader("missing ELF magic"));
        }
        if bytes[4] != ELFCLASS32 || bytes[5] != ELFDATA2MSB {
            return Err(ExecError::UnsupportedElf("expected 32-bit big-endian ELF"));
        }

        let e_type = read_be16(bytes, 16);
        let e_machine = read_be16(bytes, 18);
        let entry_point = read_be32(bytes, 24);
        let e_phoff = read_be32(bytes, 28) as usize;
        let e_ehsize = read_be16(bytes, 40) as usize;
        let e_phentsize = read_be16(bytes, 42) as usize;
        let e_phnum = read_be16(bytes, 44) as usize;

        if e_type != ET_EXEC {
            return Err(ExecError::UnsupportedElf("relocatable ELF is not supported"));
        }
        if e_machine != EM_PPC {
            return Err(ExecError::UnsupportedElf("expected PowerPC (EM_PPC) ELF"));
        }
        if e_ehsize != ELF32_EHDR_SIZE || (e_phnum != 0 && e_phentsize != ELF32_PHDR_SIZE) {
            return Err(ExecError::InvalidHeader("unexpected ELF header or phdr size"));
        }

        let ph_bytes =
            e_phnum.checked_mul(ELF32_PHDR_SIZE).ok_or(ExecError::SectionOutOfFileBounds)?;
        let ph_end = e_phoff.checked_add(ph_bytes).ok_or(ExecError::SectionOutOfFileBounds)?;
        if ph_end > bytes.len() {
            return Err(ExecError::SectionOutOfFileBounds);
        }

        let mut segments = Vec::with_capacity(e_phnum);
        for i in 0..e_phnum {
            let base = e_phoff + i * ELF32_PHDR_SIZE;
            let p_type = read_be32(bytes, base);
            if p_type != PT_LOAD {
                continue;
            }
            let p_offset = read_be32(bytes, base + 4) as usize;
            let p_vaddr = read_be32(bytes, base + 8);
            let p_paddr = read_be32(bytes, base + 12);
            let p_filesz = read_be32(bytes, base + 16);
            let p_memsz = read_be32(bytes, base + 20);

            if p_filesz > p_memsz {
                return Err(ExecError::InvalidHeader("ELF segment filesz > memsz"));
            }
            let seg_end =
                p_offset.checked_add(p_filesz as usize).ok_or(ExecError::SectionOutOfFileBounds)?;
            if seg_end > bytes.len() {
                return Err(ExecError::SectionOutOfFileBounds);
            }

            // Match Dolphin ElfReader: prefer LMA (`p_paddr | 0x8000_0000`) when set,
            // falling back to VMA (`p_vaddr`).
            let load_addr = if p_paddr != 0 { p_paddr | 0x8000_0000 } else { p_vaddr };
            segments.push(ElfSegment {
                load_addr,
                data: &bytes[p_offset..seg_end],
                mem_size: p_memsz,
            });
        }

        Ok(Self { segments, entry_point })
    }

    /// Loads all `PT_LOAD` segments into `mem1`, zeroes trailing BSS, and
    /// returns the entry point PC.
    ///
    /// # Errors
    /// Returns [`ExecError::AddressOutOfMem1`] if any segment lies outside `mem1`.
    pub fn load_into_mem1(&self, mem1: &mut [u8]) -> Result<u32, ExecError> {
        for seg in &self.segments {
            let phys = map_to_mem1(seg.load_addr, seg.mem_size, mem1.len())?;
            let filesz = seg.data.len();
            mem1[phys..phys + filesz].copy_from_slice(seg.data);
            let memsz = seg.mem_size as usize;
            if filesz < memsz {
                mem1[phys + filesz..phys + memsz].fill(0);
            }
        }
        Ok(self.entry_point)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_test_dol(code: &[u8], entry: u32, bss_addr: u32, bss_size: u32) -> Vec<u8> {
        let mut dol = vec![0u8; DOL_HEADER_SIZE + code.len()];
        // Text 0 offset = 0x100, address = entry, size = code.len()
        dol[0x00..0x04].copy_from_slice(&(DOL_HEADER_SIZE as u32).to_be_bytes());
        dol[0x48..0x4C].copy_from_slice(&entry.to_be_bytes());
        dol[0x90..0x94].copy_from_slice(&(code.len() as u32).to_be_bytes());
        dol[0xD8..0xDC].copy_from_slice(&bss_addr.to_be_bytes());
        dol[0xDC..0xE0].copy_from_slice(&bss_size.to_be_bytes());
        dol[0xE0..0xE4].copy_from_slice(&entry.to_be_bytes());
        dol[DOL_HEADER_SIZE..].copy_from_slice(code);
        dol
    }

    fn make_test_elf(code: &[u8], entry: u32, memsz: u32) -> Vec<u8> {
        let phoff = ELF32_EHDR_SIZE as u32;
        let data_off = (ELF32_EHDR_SIZE + ELF32_PHDR_SIZE) as u32;
        let mut elf = vec![0u8; data_off as usize + code.len()];
        elf[0..4].copy_from_slice(&ELF_MAGIC);
        elf[4] = ELFCLASS32;
        elf[5] = ELFDATA2MSB;
        elf[6] = 1;
        elf[16..18].copy_from_slice(&ET_EXEC.to_be_bytes());
        elf[18..20].copy_from_slice(&EM_PPC.to_be_bytes());
        elf[20..24].copy_from_slice(&1u32.to_be_bytes());
        elf[24..28].copy_from_slice(&entry.to_be_bytes());
        elf[28..32].copy_from_slice(&phoff.to_be_bytes());
        elf[40..42].copy_from_slice(&(ELF32_EHDR_SIZE as u16).to_be_bytes());
        elf[42..44].copy_from_slice(&(ELF32_PHDR_SIZE as u16).to_be_bytes());
        elf[44..46].copy_from_slice(&1u16.to_be_bytes());

        // Single PT_LOAD segment
        let ph = ELF32_EHDR_SIZE;
        elf[ph..ph + 4].copy_from_slice(&PT_LOAD.to_be_bytes());
        elf[ph + 4..ph + 8].copy_from_slice(&data_off.to_be_bytes());
        elf[ph + 8..ph + 12].copy_from_slice(&entry.to_be_bytes());
        elf[ph + 12..ph + 16].copy_from_slice(&(entry & 0x3FFF_FFFF).to_be_bytes());
        elf[ph + 16..ph + 20].copy_from_slice(&(code.len() as u32).to_be_bytes());
        elf[ph + 20..ph + 24].copy_from_slice(&memsz.to_be_bytes());
        elf[data_off as usize..].copy_from_slice(code);
        elf
    }

    #[test]
    fn dol_parser_loads_sections_and_zeroes_bss_in_mem1() {
        let mut code = [0u8; 32];
        code[0..4].copy_from_slice(&0x3860_002Au32.to_be_bytes()); // li r3, 42
        code[4..8].copy_from_slice(&0x4E80_0020u32.to_be_bytes()); // blr
        let dol_bytes = make_test_dol(&code, 0x8000_3100, 0x8000_4000, 64);

        let dol = DolImage::parse(&dol_bytes).expect("valid DOL");
        let mut mem1 = vec![0xCCu8; 0x10_000];
        let entry = dol.load_into_mem1(&mut mem1).expect("load into MEM1");
        assert_eq!(entry, 0x8000_3100);
        assert_eq!(&mem1[0x3100..0x3120], &code);
        assert!(mem1[0x4000..0x4040].iter().all(|&b| b == 0));
    }

    #[test]
    fn elf_parser_loads_pt_load_segments_and_zeroes_trailing_bss() {
        let code = [0x60u8, 0x00, 0x00, 0x00, 0x4E, 0x80, 0x00, 0x20];
        let elf_bytes = make_test_elf(&code, 0x8000_4000, 32);

        let elf = ElfImage::parse(&elf_bytes).expect("valid PowerPC ELF");
        let mut mem1 = vec![0xFFu8; 0x10_000];
        let entry = elf.load_into_mem1(&mut mem1).expect("load ELF into MEM1");
        assert_eq!(entry, 0x8000_4000);
        assert_eq!(&mem1[0x4000..0x4008], &code);
        assert!(mem1[0x4008..0x4020].iter().all(|&b| b == 0));
    }

    #[test]
    fn elf_parser_rejects_little_endian_or_wrong_arch() {
        let mut bad = make_test_elf(&[0; 4], 0x8000_4000, 4);
        bad[5] = 1; // ELFDATA2LSB
        assert!(matches!(ElfImage::parse(&bad), Err(ExecError::UnsupportedElf(_))));
    }
}
