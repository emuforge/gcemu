//! Nintendo GameCube disc container readers and Drive Interface (DI) (M3).
//!
//! Supports RVZ, WIA, ISO/GCM, CISO, GCZ disc images as well as standalone
//! DOL and big-endian 32-bit PowerPC ELF executables, plus the Flipper Drive
//! Interface (`0x0C00_6000`) register and CAV timing state machine.
#![forbid(unsafe_code)]

use std::path::Path;
use std::sync::Arc;

pub use forge_disc::opened::ReadAt;
use gc_types::{DiscDrive, DiscError, Region};

pub mod containers;
pub mod di;
pub mod exec;
pub mod lfg;
pub mod metadata;
pub mod rvz;
mod source;
pub mod timing;

pub use containers::{CISO_MAGIC, CisoReader, GCZ_MAGIC, GczReader, IsoReader};
pub use di::{
    DTK_BLOCK_CYCLES_32KHZ, DTK_BLOCK_CYCLES_48KHZ, DTK_BLOCK_SIZE, DTK_SAMPLES_PER_BLOCK,
    DiCatchUpResult, DiCommand, DiInterrupt, DriveError, DriveState, DvdInterface, cr_bits,
    cvr_bits, reg, sr_bits,
};
pub use exec::{DOL_HEADER_SIZE, DolImage, DolSection, ELF_MAGIC, ElfImage, ElfSegment};
pub use lfg::{LaggedFibonacciGenerator, rvz_unpack};
pub use metadata::{
    APPLOADER_HEADER_SIZE, APPLOADER_OFFSET, ApploaderHeader, BI2_OFFSET, BI2_SIZE,
    BOOT_HEADER_OFFSET, BOOT_HEADER_SIZE, Bi2Header, BootHeader, DiscFormat, DiscIdentity, Fst,
    FstEntry, GC_DISC_MAGIC, GC_DISC_SIZE, identify_bytes, identify_path, identify_stream,
};
pub use rvz::{RVZ_MAGIC, RvzCompression, RvzHeaderInfo, RvzReader, WIA_MAGIC};
use source::{DataSource, MAX_EXEC_STREAM_BYTES, ReadAtSource};

/// Opened GameCube media: either an optical disc container implementing
/// [`DiscDrive`] or a standalone DOL/ELF executable.
pub enum DiscImage {
    /// RVZ or WIA compressed GameCube disc image.
    Rvz(RvzReader),
    /// Uncompressed `.iso` or `.gcm` GameCube disc image.
    Iso(IsoReader),
    /// Sparse Compact ISO (`.ciso`) GameCube disc image.
    Ciso(CisoReader),
    /// Zlib block-compressed `.gcz` GameCube disc image.
    Gcz(GczReader),
    /// Standalone GameCube `.dol` executable.
    Dol(DolImage),
    /// Standalone 32-bit big-endian PowerPC `.elf` executable.
    Elf(ElfImage),
}

impl DiscImage {
    /// Opens a GameCube disc image or executable from `path` using magic detection.
    ///
    /// Routes through [`forge_disc::opened::open_at`], transparently supporting
    /// local files, Android Storage Access Framework descriptors, and remote /
    /// `forge-c` streaming sources with a bounded 4 MiB LRU block cache and
    /// adaptive sequential read-ahead.
    ///
    /// # Errors
    /// Returns [`DiscError`] on I/O failures, corrupt headers, or unsupported formats.
    pub fn open(path: &Path) -> Result<Self, DiscError> {
        let source = ReadAtSource::open_path(path)?;
        Self::open_read_at_source(source)
    }

    /// Opens a GameCube disc image or executable from any random-access
    /// streaming [`ReadAt`] source without buffering the entire disc in memory.
    ///
    /// # Errors
    /// Returns [`DiscError`] on I/O failures, corrupt headers, or unsupported formats.
    pub fn open_stream(source: Arc<dyn ReadAt>) -> Result<Self, DiscError> {
        Self::open_read_at_source(ReadAtSource::from_read_at(source))
    }

    fn open_read_at_source(mut source: ReadAtSource) -> Result<Self, DiscError> {
        let len = source.len();
        if len < 4 {
            return Err(DiscError::UnsupportedFormat("file too small".into()));
        }
        let probe_len = usize::try_from(len.min(32)).unwrap_or(32);
        let mut head = [0u8; 32];
        source.read_exact_at(0, &mut head[..probe_len])?;

        if head[0..4] == RVZ_MAGIC || head[0..4] == WIA_MAGIC {
            return Ok(Self::Rvz(RvzReader::from_source(Box::new(source))?));
        }
        if head[0..4] == CISO_MAGIC {
            return Ok(Self::Ciso(CisoReader::from_source(Box::new(source))?));
        }
        if u32::from_le_bytes([head[0], head[1], head[2], head[3]]) == GCZ_MAGIC {
            return Ok(Self::Gcz(GczReader::from_source(Box::new(source))?));
        }
        if head[0..4] == ELF_MAGIC {
            let bytes = source.read_all_bounded(MAX_EXEC_STREAM_BYTES)?;
            return Ok(Self::Elf(ElfImage::parse(&bytes)?));
        }
        if probe_len >= 0x20
            && u32::from_be_bytes([head[0x1C], head[0x1D], head[0x1E], head[0x1F]]) == GC_DISC_MAGIC
        {
            return Ok(Self::Iso(IsoReader::from_source(Box::new(source))?));
        }

        let bytes = source.read_all_bounded(MAX_EXEC_STREAM_BYTES)?;
        Ok(Self::Dol(DolImage::parse(&bytes)?))
    }

    /// Identifies this already-opened disc image or executable without re-opening
    /// the backing file or stream.
    ///
    /// # Errors
    /// Returns [`DiscError`] if reading `boot.bin` fails.
    pub fn identify(&mut self, fallback_title: Option<&str>) -> Result<DiscIdentity, DiscError> {
        let fmt = self.format();
        match self {
            Self::Rvz(r) => metadata::identify_drive(r, fmt),
            Self::Iso(r) => metadata::identify_drive(r, fmt),
            Self::Ciso(r) => metadata::identify_drive(r, fmt),
            Self::Gcz(r) => metadata::identify_drive(r, fmt),
            Self::Dol(dol) => Ok(DiscIdentity {
                id: dol.sha1_hex.clone(),
                disc_number: 0,
                revision: 0,
                region: Region::NtscU,
                title: fallback_title.unwrap_or("Homebrew DOL").to_string(),
                format: DiscFormat::Dol,
            }),
            Self::Elf(elf) => Ok(DiscIdentity {
                id: elf.sha1_hex.clone(),
                disc_number: 0,
                revision: 0,
                region: Region::NtscU,
                title: fallback_title.unwrap_or("Homebrew ELF").to_string(),
                format: DiscFormat::Elf,
            }),
        }
    }

    /// Opens a GameCube disc image or executable from an owned byte buffer.
    ///
    /// # Errors
    /// Returns [`DiscError`] on corrupt headers or unsupported formats.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, DiscError> {
        if bytes.len() < 4 {
            return Err(DiscError::UnsupportedFormat("buffer too small".into()));
        }
        if bytes[0..4] == RVZ_MAGIC || bytes[0..4] == WIA_MAGIC {
            return Ok(Self::Rvz(RvzReader::from_bytes(bytes)?));
        }
        if bytes[0..4] == CISO_MAGIC {
            return Ok(Self::Ciso(CisoReader::from_bytes(bytes)?));
        }
        if u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) == GCZ_MAGIC {
            return Ok(Self::Gcz(GczReader::from_bytes(bytes)?));
        }
        if bytes[0..4] == ELF_MAGIC {
            return Ok(Self::Elf(ElfImage::parse(&bytes)?));
        }
        if bytes.len() >= 0x20
            && u32::from_be_bytes([bytes[0x1C], bytes[0x1D], bytes[0x1E], bytes[0x1F]])
                == GC_DISC_MAGIC
        {
            return Ok(Self::Iso(IsoReader::from_bytes(bytes)?));
        }
        Ok(Self::Dol(DolImage::parse(&bytes)?))
    }

    /// Returns the detected [`DiscFormat`].
    #[must_use]
    pub fn format(&self) -> DiscFormat {
        match self {
            Self::Rvz(r) => {
                if r.header_info().is_rvz {
                    DiscFormat::Rvz
                } else {
                    DiscFormat::Wia
                }
            }
            Self::Iso(_) => DiscFormat::Iso,
            Self::Ciso(_) => DiscFormat::Ciso,
            Self::Gcz(_) => DiscFormat::Gcz,
            Self::Dol(_) => DiscFormat::Dol,
            Self::Elf(_) => DiscFormat::Elf,
        }
    }

    /// Returns a mutable [`DiscDrive`] trait object if this image is a disc container.
    #[must_use]
    pub fn as_drive_mut(&mut self) -> Option<&mut dyn DiscDrive> {
        match self {
            Self::Rvz(r) => Some(r),
            Self::Iso(r) => Some(r),
            Self::Ciso(r) => Some(r),
            Self::Gcz(r) => Some(r),
            Self::Dol(_) | Self::Elf(_) => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write;
    use std::path::Path;

    use flate2::Compression;
    use flate2::write::ZlibEncoder;
    use forge_state::{StateIo, Stateful};
    use gc_types::{DiscDrive, DiscSpeed, DmaMemory, Region, Timed, lazy_matches_stepped};
    use sha1::{Digest, Sha1};

    use super::*;

    struct TestMemory {
        mem1: Vec<u8>,
    }

    impl TestMemory {
        fn new(size: usize) -> Self {
            Self { mem1: vec![0u8; size] }
        }
    }

    impl DmaMemory for TestMemory {
        fn read_mem1(&self, addr: u32, dst: &mut [u8]) {
            let start = addr as usize;
            dst.copy_from_slice(&self.mem1[start..start + dst.len()]);
        }

        fn write_mem1(&mut self, addr: u32, src: &[u8]) {
            let start = addr as usize;
            self.mem1[start..start + src.len()].copy_from_slice(src);
        }

        fn read_aram(&self, _addr: u32, dst: &mut [u8]) {
            dst.fill(0);
        }

        fn write_aram(&mut self, _addr: u32, _src: &[u8]) {}
    }

    /// Builds a valid synthetic GameCube ISO containing boot.bin, bi2.bin,
    /// an Apploader header, a tiny DOL, and a 3-entry FST (root + subdir + file).
    fn build_synthetic_iso() -> Vec<u8> {
        let mut iso = vec![0u8; 0x20000];
        // boot.bin
        iso[0x00..0x06].copy_from_slice(b"GTST01");
        iso[0x06] = 0; // disc 0
        iso[0x07] = 1; // rev 1
        iso[0x1C..0x20].copy_from_slice(&GC_DISC_MAGIC.to_be_bytes());
        let title = b"Synthetic Test Disc\0";
        iso[0x20..0x20 + title.len()].copy_from_slice(title);
        iso[0x420..0x424].copy_from_slice(&0x0000_4000u32.to_be_bytes()); // DOL offset
        iso[0x424..0x428].copy_from_slice(&0x0000_8000u32.to_be_bytes()); // FST offset
        iso[0x428..0x42C].copy_from_slice(&0x0000_0080u32.to_be_bytes()); // FST size
        iso[0x42C..0x430].copy_from_slice(&0x0000_0080u32.to_be_bytes());

        // bi2.bin
        iso[0x444..0x448].copy_from_slice(&0x0180_0000u32.to_be_bytes()); // 24 MiB
        iso[0x458..0x45C].copy_from_slice(&1u32.to_be_bytes()); // NTSC-U

        // Apploader header at 0x2440
        iso[0x2440..0x244A].copy_from_slice(b"2003/04/17");
        iso[0x2450..0x2454].copy_from_slice(&0x8120_0000u32.to_be_bytes());
        iso[0x2454..0x2458].copy_from_slice(&0x0000_0400u32.to_be_bytes());
        iso[0x2458..0x245C].copy_from_slice(&0x0000_0020u32.to_be_bytes());

        // Synthetic DOL at 0x4000
        let dol = build_synthetic_dol();
        iso[0x4000..0x4000 + dol.len()].copy_from_slice(&dol);

        // Synthetic FST at 0x8000:
        // entry 0: root dir (next = 3)
        // entry 1: dir "data" (parent = 0, next = 3)
        // entry 2: file "hello.txt" at 0x10000, size 12
        let fst_off = 0x8000;
        // entry 0
        iso[fst_off..fst_off + 4].copy_from_slice(&0x0100_0000u32.to_be_bytes());
        iso[fst_off + 8..fst_off + 12].copy_from_slice(&3u32.to_be_bytes());
        // entry 1: dir "data" (name offset 0)
        iso[fst_off + 12..fst_off + 16].copy_from_slice(&0x0100_0000u32.to_be_bytes());
        iso[fst_off + 16..fst_off + 20].copy_from_slice(&0u32.to_be_bytes());
        iso[fst_off + 20..fst_off + 24].copy_from_slice(&3u32.to_be_bytes());
        // entry 2: file "hello.txt" (name offset 5)
        iso[fst_off + 24..fst_off + 28].copy_from_slice(&0x0000_0005u32.to_be_bytes());
        iso[fst_off + 28..fst_off + 32].copy_from_slice(&0x0001_0000u32.to_be_bytes());
        iso[fst_off + 32..fst_off + 36].copy_from_slice(&12u32.to_be_bytes());
        // string table at fst_off + 36
        iso[fst_off + 36..fst_off + 51].copy_from_slice(b"data\0hello.txt\0");

        // File payload at 0x10000
        iso[0x10000..0x1000C].copy_from_slice(b"GC-FST-TEST!");
        iso
    }

    fn build_synthetic_dol() -> Vec<u8> {
        let mut dol = vec![0u8; DOL_HEADER_SIZE + 0x40];
        // text0: offset 0x100, addr 0x8000_3100, size 0x20
        dol[0x00..0x04].copy_from_slice(&0x0000_0100u32.to_be_bytes());
        dol[0x48..0x4C].copy_from_slice(&0x8000_3100u32.to_be_bytes());
        dol[0x90..0x94].copy_from_slice(&0x0000_0020u32.to_be_bytes());
        // data0: offset 0x120, addr 0x8000_4000, size 0x20
        dol[0x1C..0x20].copy_from_slice(&0x0000_0120u32.to_be_bytes());
        dol[0x64..0x68].copy_from_slice(&0x8000_4000u32.to_be_bytes());
        dol[0xAC..0xB0].copy_from_slice(&0x0000_0020u32.to_be_bytes());
        // bss & entry
        dol[0xD8..0xDC].copy_from_slice(&0x8000_5000u32.to_be_bytes());
        dol[0xDC..0xE0].copy_from_slice(&0x0000_0100u32.to_be_bytes());
        dol[0xE0..0xE4].copy_from_slice(&0x8000_3100u32.to_be_bytes());
        // PPC `blr` (0x4E800020)
        dol[0x100..0x104].copy_from_slice(&0x4E80_0020u32.to_be_bytes());
        dol[0x120..0x124].copy_from_slice(&0xCAFE_BABEu32.to_be_bytes());
        dol
    }

    fn build_synthetic_elf() -> Vec<u8> {
        let mut elf = vec![0u8; 52 + 32 + 16];
        elf[0..4].copy_from_slice(&ELF_MAGIC);
        elf[4] = 1; // ELFCLASS32
        elf[5] = 2; // ELFDATA2MSB
        elf[6] = 1; // EV_CURRENT
        elf[16..18].copy_from_slice(&2u16.to_be_bytes()); // ET_EXEC
        elf[18..20].copy_from_slice(&20u16.to_be_bytes()); // EM_PPC
        elf[20..24].copy_from_slice(&1u32.to_be_bytes());
        elf[24..28].copy_from_slice(&0x8000_4000u32.to_be_bytes()); // e_entry
        elf[28..32].copy_from_slice(&52u32.to_be_bytes()); // e_phoff
        elf[40..42].copy_from_slice(&52u16.to_be_bytes()); // e_ehsize
        elf[42..44].copy_from_slice(&32u16.to_be_bytes()); // e_phentsize
        elf[44..46].copy_from_slice(&1u16.to_be_bytes()); // e_phnum

        // PT_LOAD at offset 52
        elf[52..56].copy_from_slice(&1u32.to_be_bytes()); // PT_LOAD
        elf[56..60].copy_from_slice(&84u32.to_be_bytes()); // p_offset
        elf[60..64].copy_from_slice(&0x8000_4000u32.to_be_bytes()); // p_vaddr
        elf[64..68].copy_from_slice(&0x0000_4000u32.to_be_bytes()); // p_paddr
        elf[68..72].copy_from_slice(&16u32.to_be_bytes()); // p_filesz
        elf[72..76].copy_from_slice(&32u32.to_be_bytes()); // p_memsz
        elf[76..80].copy_from_slice(&5u32.to_be_bytes()); // PF_R | PF_X
        elf[84..88].copy_from_slice(&0x4E80_0020u32.to_be_bytes());
        elf
    }

    fn sha1_vec(data: &[u8]) -> [u8; 20] {
        let mut h = Sha1::new();
        h.update(data);
        h.finalize().into()
    }

    /// Builds a valid synthetic Zstd-compressed RVZ file with 32 KiB chunks,
    /// including one RVZ-packed chunk containing an LFG PRNG junk run.
    fn build_synthetic_rvz(iso: &[u8]) -> Vec<u8> {
        let chunk_size: u32 = 0x8000; // 32 KiB
        let num_groups = iso.len().div_ceil(chunk_size as usize) as u32;

        // Build raw_data_entry (1 entry covering 0x80..iso.len(), mirroring real RVZ).
        let mut raw_table = Vec::new();
        raw_table.extend_from_slice(&0x80u64.to_be_bytes());
        raw_table.extend_from_slice(&((iso.len() as u64) - 0x80).to_be_bytes());
        raw_table.extend_from_slice(&0u32.to_be_bytes());
        raw_table.extend_from_slice(&num_groups.to_be_bytes());
        let raw_comp = ruzstd::encoding::compress_to_vec(
            raw_table.as_slice(),
            ruzstd::encoding::CompressionLevel::Fastest,
        );

        // Compress chunks; make the last chunk RVZ-packed (literal + LFG junk run).
        let mut chunk_blobs: Vec<(Vec<u8>, u32, bool)> = Vec::new();
        for g in 0..num_groups as usize {
            let start = g * chunk_size as usize;
            let end = (start + chunk_size as usize).min(iso.len());
            let slice = &iso[start..end];
            if g == (num_groups as usize - 1) {
                // Pack first 64 bytes as literal, remaining as LFG junk with a deterministic seed.
                let seed = [0x5Au8; 68];
                let mut packed = Vec::new();
                packed.extend_from_slice(&64u32.to_be_bytes());
                packed.extend_from_slice(&slice[..64]);
                let junk_len = (slice.len() - 64) as u32;
                packed.extend_from_slice(&(0x8000_0000u32 | junk_len).to_be_bytes());
                packed.extend_from_slice(&seed);
                let comp = ruzstd::encoding::compress_to_vec(
                    packed.as_slice(),
                    ruzstd::encoding::CompressionLevel::Fastest,
                );
                chunk_blobs.push((comp, packed.len() as u32, true));
            } else {
                let comp = ruzstd::encoding::compress_to_vec(
                    slice,
                    ruzstd::encoding::CompressionLevel::Fastest,
                );
                chunk_blobs.push((comp, 0, true));
            }
        }

        // Lay out file: H1 (0x48) + H2 (0xDC) = 0x124, pad to 4-byte aligned offsets.
        let mut out = vec![0u8; 0x48 + 0xDC];
        let raw_off = out.len() as u64;
        out.extend_from_slice(&raw_comp);
        while !out.len().is_multiple_of(4) {
            out.push(0);
        }

        let mut group_table = Vec::new();
        let mut chunk_offsets = Vec::new();
        // Reserve space after group_table; compute group_table first with placeholder offsets?
        // Easier: place chunks right after raw_table, then write group_table at end!
        for (blob, rvz_packed, compressed) in &chunk_blobs {
            while !out.len().is_multiple_of(4) {
                out.push(0);
            }
            let off_div4 = (out.len() as u32) >> 2;
            chunk_offsets.push(off_div4);
            let mut size_field = blob.len() as u32;
            if *compressed {
                size_field |= 0x8000_0000;
            }
            group_table.extend_from_slice(&off_div4.to_be_bytes());
            group_table.extend_from_slice(&size_field.to_be_bytes());
            group_table.extend_from_slice(&rvz_packed.to_be_bytes());
            out.extend_from_slice(blob);
        }
        while !out.len().is_multiple_of(4) {
            out.push(0);
        }
        let group_off = out.len() as u64;
        let group_comp = ruzstd::encoding::compress_to_vec(
            group_table.as_slice(),
            ruzstd::encoding::CompressionLevel::Fastest,
        );
        out.extend_from_slice(&group_comp);
        let total_size = out.len() as u64;

        // Build Header 2 (0xDC bytes)
        let mut h2 = [0u8; 0xDC];
        h2[0x00..0x04].copy_from_slice(&1u32.to_be_bytes()); // disc_type = GC
        h2[0x04..0x08].copy_from_slice(&5u32.to_be_bytes()); // Zstd
        h2[0x08..0x0C].copy_from_slice(&3i32.to_be_bytes()); // level 3
        h2[0x0C..0x10].copy_from_slice(&chunk_size.to_be_bytes());
        h2[0x10..0x90].copy_from_slice(&iso[0..0x80]);
        h2[0x90..0x94].copy_from_slice(&0u32.to_be_bytes()); // 0 partitions
        h2[0x94..0x98].copy_from_slice(&48u32.to_be_bytes());
        h2[0x98..0xA0].copy_from_slice(&0x124u64.to_be_bytes());
        h2[0xA0..0xB4].copy_from_slice(&sha1_vec(&[]));
        h2[0xB4..0xB8].copy_from_slice(&1u32.to_be_bytes());
        h2[0xB8..0xC0].copy_from_slice(&raw_off.to_be_bytes());
        h2[0xC0..0xC4].copy_from_slice(&(raw_comp.len() as u32).to_be_bytes());
        h2[0xC4..0xC8].copy_from_slice(&num_groups.to_be_bytes());
        h2[0xC8..0xD0].copy_from_slice(&group_off.to_be_bytes());
        h2[0xD0..0xD4].copy_from_slice(&(group_comp.len() as u32).to_be_bytes());
        h2[0xD4] = 0; // compressor_data_size = 0

        // Build Header 1 (0x48 bytes)
        let mut h1 = [0u8; 0x48];
        h1[0x00..0x04].copy_from_slice(&RVZ_MAGIC);
        h1[0x04..0x08].copy_from_slice(&0x0100_0000u32.to_be_bytes());
        h1[0x08..0x0C].copy_from_slice(&0x0003_0000u32.to_be_bytes());
        h1[0x0C..0x10].copy_from_slice(&(0xDCu32).to_be_bytes());
        h1[0x10..0x24].copy_from_slice(&sha1_vec(&h2));
        h1[0x24..0x2C].copy_from_slice(&(iso.len() as u64).to_be_bytes());
        h1[0x2C..0x34].copy_from_slice(&total_size.to_be_bytes());
        let h1_hash = sha1_vec(&h1[0..0x34]);
        h1[0x34..0x48].copy_from_slice(&h1_hash);

        out[0..0x48].copy_from_slice(&h1);
        out[0x48..0x48 + 0xDC].copy_from_slice(&h2);
        out
    }

    #[test]
    fn iso_metadata_fst_and_identify_round_trip() {
        let iso = build_synthetic_iso();
        let ident = identify_bytes(&iso).expect("identify synthetic ISO");
        assert_eq!(ident.id, "GTST01");
        assert_eq!(ident.revision, 1);
        assert_eq!(ident.region, Region::NtscU);
        assert_eq!(ident.title, "Synthetic Test Disc");
        assert_eq!(ident.format, DiscFormat::Iso);

        let mut reader = IsoReader::from_bytes(iso).expect("open ISO");
        let boot = BootHeader::read_from(&mut reader).expect("boot.bin");
        let bi2 = Bi2Header::read_from(&mut reader).expect("bi2.bin");
        let app = ApploaderHeader::read_from(&mut reader).expect("apploader");
        assert_eq!(bi2.simulated_mem_size, 0x0180_0000);
        assert_eq!(app.date, "2003/04/17");
        assert_eq!(app.entry_point, 0x8120_0000);
        assert_eq!(app.total_size(), 0x440);

        let fst = Fst::read_from(&mut reader, &boot).expect("FST");
        assert_eq!(fst.len(), 3);
        let file = fst.read_file(&mut reader, "/DATA/HELLO.TXT").expect("read FST file");
        assert_eq!(file, b"GC-FST-TEST!");
    }

    #[test]
    fn rvz_zstd_and_lfg_packing_round_trip() {
        let iso = build_synthetic_iso();
        let rvz_bytes = build_synthetic_rvz(&iso);

        let mut reader = RvzReader::from_bytes(rvz_bytes).expect("open synthetic RVZ");
        assert_eq!(reader.header_info().compression, RvzCompression::Zstd);
        assert_eq!(reader.header_info().chunk_size, 0x8000);

        // Verify boot.bin, FST, and file contents match the ISO identically.
        let boot = BootHeader::read_from(&mut reader).expect("boot.bin");
        assert_eq!(boot.game_id_str(), "GTST01");
        let fst = Fst::read_from(&mut reader, &boot).expect("FST");
        assert_eq!(fst.read_file(&mut reader, "data/hello.txt").unwrap(), b"GC-FST-TEST!");

        // Verify the RVZ-packed chunk (chunk 3 at 0x18000) unpacked with exact LFG bytes.
        let mut unpacked = vec![0u8; 0x8000];
        reader.read_bytes(0x18000, &mut unpacked).expect("read packed chunk");
        assert_eq!(&unpacked[..64], &iso[0x18000..0x18040]);

        let mut expected_lfg = LaggedFibonacciGenerator::from_seed_bytes(&[0x5Au8; 68]);
        expected_lfg.advance_bytes(64);
        let mut expected_junk = vec![0u8; 0x8000 - 64];
        expected_lfg.fill_bytes(&mut expected_junk);
        assert_eq!(&unpacked[64..], &expected_junk[..]);
    }

    #[test]
    fn ciso_and_gcz_containers_round_trip() {
        let iso = build_synthetic_iso();

        // Build CISO with 32 KiB blocks (blocks 0 and 2 used, block 1 sparse zero).
        let mut ciso = vec![0u8; 0x8000];
        ciso[0..4].copy_from_slice(&CISO_MAGIC);
        ciso[4..8].copy_from_slice(&0x8000u32.to_le_bytes());
        ciso[8] = 1; // block 0 (0x0000..0x8000)
        ciso[9] = 1; // block 1 (0x8000..0x10000)
        ciso[10] = 1; // block 2 (0x10000..0x18000)
        ciso.extend_from_slice(&iso[0..0x18000]);

        let mut ciso_reader = CisoReader::from_bytes(ciso).expect("open CISO");
        let mut got = vec![0u8; 12];
        ciso_reader.read_bytes(0x10000, &mut got).unwrap();
        assert_eq!(&got, b"GC-FST-TEST!");
        // Unmapped block 3 reads back as zero.
        let mut zeros = [0xFFu8; 16];
        ciso_reader.read_bytes(0x18000, &mut zeros).unwrap();
        assert_eq!(zeros, [0u8; 16]);

        // Build GCZ with 32 KiB zlib blocks.
        let block_size = 0x8000usize;
        let num_blocks = iso.len() / block_size;
        let mut ptrs = Vec::new();
        let mut hashes = Vec::new();
        let mut data = Vec::new();
        for b in 0..num_blocks {
            let chunk = &iso[b * block_size..(b + 1) * block_size];
            let mut enc = ZlibEncoder::new(Vec::new(), Compression::fast());
            enc.write_all(chunk).unwrap();
            let comp = enc.finish().unwrap();
            ptrs.push(data.len() as u64);
            hashes.push(0u32);
            data.extend_from_slice(&comp);
        }
        let mut gcz = Vec::new();
        gcz.extend_from_slice(&GCZ_MAGIC.to_le_bytes());
        gcz.extend_from_slice(&0u32.to_le_bytes()); // GC subtype
        gcz.extend_from_slice(&(data.len() as u64).to_le_bytes());
        gcz.extend_from_slice(&(iso.len() as u64).to_le_bytes());
        gcz.extend_from_slice(&(block_size as u32).to_le_bytes());
        gcz.extend_from_slice(&(num_blocks as u32).to_le_bytes());
        for p in ptrs {
            gcz.extend_from_slice(&p.to_le_bytes());
        }
        for h in hashes {
            gcz.extend_from_slice(&h.to_le_bytes());
        }
        gcz.extend_from_slice(&data);

        let mut gcz_reader = GczReader::from_bytes(gcz).expect("open GCZ");
        let boot = BootHeader::read_from(&mut gcz_reader).unwrap();
        let fst = Fst::read_from(&mut gcz_reader, &boot).unwrap();
        assert_eq!(fst.read_file(&mut gcz_reader, "data/hello.txt").unwrap(), b"GC-FST-TEST!");
    }

    #[test]
    fn dol_and_elf_loaders_and_identification() {
        let dol_bytes = build_synthetic_dol();
        let dol = DolImage::parse(&dol_bytes).expect("parse DOL");
        assert_eq!(dol.entry_point, 0x8000_3100);
        assert_eq!(dol.sections.len(), 2);
        assert_eq!(dol.bss_address, 0x8000_5000);
        assert_eq!(dol.bss_size, 0x100);
        let dol_id = identify_bytes(&dol_bytes).expect("identify DOL");
        assert_eq!(dol_id.format, DiscFormat::Dol);
        assert_eq!(dol_id.id.len(), 40);

        let elf_bytes = build_synthetic_elf();
        let elf = ElfImage::parse(&elf_bytes).expect("parse ELF");
        assert_eq!(elf.entry_point, 0x8000_4000);
        assert_eq!(elf.segments.len(), 1);
        assert_eq!(elf.segments[0].mem_size, 32);
        let elf_id = identify_bytes(&elf_bytes).expect("identify ELF");
        assert_eq!(elf_id.format, DiscFormat::Elf);
        assert_eq!(elf_id.id.len(), 40);
    }

    #[test]
    fn di_dma_read_inquiry_error_and_timing_state_machine() {
        let iso = build_synthetic_iso();
        let mut drive = IsoReader::from_bytes(iso).unwrap();
        let mut mem = TestMemory::new(0x10000);
        let mut di = DvdInterface::new(DiscSpeed::Console);
        di.mount_disc(drive.disc_size());

        // Enable TCINT and DEINT masks.
        di.write_reg32(
            reg::SR,
            sr_bits::TCINTMASK | sr_bits::DEINTMASK,
            0,
            &mut mem,
            Some(&mut drive),
        );
        assert!(!di.irq_pending());

        // Issue Inquiry (0x12) into MEM1 0x0100.
        di.write_reg32(reg::CMDBUF0, 0x1200_0000, 10, &mut mem, Some(&mut drive));
        di.write_reg32(reg::MAR, 0x0000_0100, 10, &mut mem, Some(&mut drive));
        di.write_reg32(reg::LENGTH, 0x20, 10, &mut mem, Some(&mut drive));
        di.write_reg32(reg::CR, cr_bits::TSTART | cr_bits::DMA, 10, &mut mem, Some(&mut drive));
        let done_at = di.next_event();
        assert!(done_at > 10 && done_at != gc_types::NEVER);
        assert!(lazy_matches_stepped(&di, 10, done_at + 10));
        // Deferred DMA: MEM1 must not be written before completion.
        assert_eq!(&mem.mem1[0x100..0x104], &[0, 0, 0, 0]);

        let inq_res = di.catch_up_with_dma(done_at, &mut mem, Some(&mut drive));
        assert_eq!(inq_res.completed_dma, Some((0x100, 0x20)));
        assert_eq!(di.take_completed_dma(), Some((0x100, 0x20)));
        assert!(di.irq_pending());
        assert_eq!(di.read_reg32(reg::CR, done_at) & cr_bits::TSTART, 0);
        assert_eq!(di.read_reg32(reg::LENGTH, done_at), 0);
        assert_eq!(&mem.mem1[0x100..0x104], &0x0000_0002u32.to_be_bytes());

        // Clear TCINT (W1C).
        di.write_reg32(
            reg::SR,
            sr_bits::TCINT | sr_bits::TCINTMASK | sr_bits::DEINTMASK,
            done_at,
            &mut mem,
            Some(&mut drive),
        );
        assert!(!di.irq_pending());

        // Issue DMA Read (0xA8) of "GC-FST-TEST!" block from disc 0x10000 into MEM1 0x2000.
        let t1 = done_at + 100;
        di.write_reg32(reg::CMDBUF0, 0xA800_0000, t1, &mut mem, Some(&mut drive));
        di.write_reg32(reg::CMDBUF1, 0x10000 >> 2, t1, &mut mem, Some(&mut drive));
        di.write_reg32(reg::CMDBUF2, 0x20, t1, &mut mem, Some(&mut drive));
        di.write_reg32(reg::MAR, 0x0000_2000, t1, &mut mem, Some(&mut drive));
        di.write_reg32(reg::LENGTH, 0x20, t1, &mut mem, Some(&mut drive));
        di.write_reg32(reg::CR, cr_bits::TSTART | cr_bits::DMA, t1, &mut mem, Some(&mut drive));
        let read_done = di.next_event();
        // Authentic console seek+read should take multiple milliseconds (> 1_000_000 cycles).
        assert!(read_done - t1 > 1_000_000);
        assert_eq!(&mem.mem1[0x2000..0x200C], &[0u8; 12]);
        let read_res = di.catch_up_with_dma(read_done, &mut mem, Some(&mut drive));
        assert_eq!(read_res.completed_dma, Some((0x2000, 0x20)));
        assert!(di.irq_pending());
        assert_eq!(&mem.mem1[0x2000..0x200C], b"GC-FST-TEST!");

        // StopMotor + RequestError verification.
        let t2 = read_done + 100;
        di.write_reg32(
            reg::SR,
            sr_bits::TCINT | sr_bits::TCINTMASK | sr_bits::DEINTMASK,
            t2,
            &mut mem,
            Some(&mut drive),
        );
        di.write_reg32(reg::CMDBUF0, 0xE300_0000, t2, &mut mem, Some(&mut drive));
        di.write_reg32(reg::CR, cr_bits::TSTART, t2, &mut mem, Some(&mut drive));
        let stop_done = di.next_event();
        di.catch_up(stop_done);
        assert_eq!(di.drive_state(), DriveState::MotorStopped);

        // Reading while motor stopped must fail with DEINT + MotorStopped error.
        let t3 = stop_done + 100;
        di.write_reg32(
            reg::SR,
            sr_bits::TCINT | sr_bits::TCINTMASK | sr_bits::DEINTMASK,
            t3,
            &mut mem,
            Some(&mut drive),
        );
        di.write_reg32(reg::CMDBUF0, 0xA800_0000, t3, &mut mem, Some(&mut drive));
        di.write_reg32(reg::CMDBUF1, 0, t3, &mut mem, Some(&mut drive));
        di.write_reg32(reg::CMDBUF2, 0x20, t3, &mut mem, Some(&mut drive));
        di.write_reg32(reg::LENGTH, 0x20, t3, &mut mem, Some(&mut drive));
        di.write_reg32(reg::CR, cr_bits::TSTART | cr_bits::DMA, t3, &mut mem, Some(&mut drive));
        let err_done = di.next_event();
        di.catch_up(err_done);
        assert_ne!(di.read_reg32(reg::SR, err_done) & sr_bits::DEINT, 0);

        // RequestError (0xE0) returns state byte 4 + 0x20400 in DI_IMMBUF.
        let t4 = err_done + 100;
        di.write_reg32(reg::CMDBUF0, 0xE000_0000, t4, &mut mem, Some(&mut drive));
        di.write_reg32(reg::CR, cr_bits::TSTART, t4, &mut mem, Some(&mut drive));
        let req_done = di.next_event();
        di.catch_up(req_done);
        assert_eq!(di.read_reg32(reg::IMMBUF, req_done), 0x0402_0400);
    }

    #[test]
    fn di_state_round_trip_and_pinned_shape_hash() {
        let mut orig = DvdInterface::new(DiscSpeed::Fast);
        orig.mount_disc(GC_DISC_SIZE);
        orig.set_audio_buffer_config(true, 10);
        orig.catch_up(123_456);

        let mut save_io = StateIo::save();
        let mut copy = orig.clone();
        copy.state(&mut save_io);
        let bytes = save_io.into_bytes();

        let mut loaded = DvdInterface::default();
        let mut load_io = StateIo::load(bytes);
        loaded.state(&mut load_io);
        assert_eq!(load_io.failed(), None);
        assert_eq!(loaded, orig);

        let shape_hash = di::state_shape_hash();
        assert_eq!(shape_hash, 0xD3D7_AAC9_31AE_360F);
    }

    #[test]
    fn lfg_advance_matches_sequential_bytes_across_block_boundary() {
        let seed: [u8; 68] = core::array::from_fn(|i| (i as u8).wrapping_mul(37).wrapping_add(11));
        let mut seq = LaggedFibonacciGenerator::from_seed_bytes(&seed);
        let mut expected = Vec::with_capacity(5_000);
        for _ in 0..5_000 {
            expected.push(seq.next_byte());
        }

        // Advance past multiple 2084-byte blocks and compare fill_bytes output.
        let skip = 2_503usize;
        let mut jumped = LaggedFibonacciGenerator::from_seed_bytes(&seed);
        jumped.advance_bytes(skip);
        let mut actual = vec![0u8; 5_000 - skip];
        jumped.fill_bytes(&mut actual);
        assert_eq!(actual, expected[skip..]);
    }

    #[test]
    fn di_disc_id_dtk_audio_seek_break_and_fast_speed() {
        let iso = build_synthetic_iso();
        let mut drive = IsoReader::from_bytes(iso).unwrap();
        let mut mem = TestMemory::new(0x10000);
        let mut di = DvdInterface::new(DiscSpeed::Fast);

        // Swap disc -> DiscIdNotRead state; normal read must fail with NoDiscId.
        di.swap_disc(drive.disc_size());
        assert_eq!(di.drive_state(), DriveState::DiscIdNotRead);
        di.write_reg32(
            reg::SR,
            sr_bits::TCINTMASK | sr_bits::DEINTMASK | sr_bits::BRKINTMASK,
            0,
            &mut mem,
            Some(&mut drive),
        );
        di.write_reg32(reg::CMDBUF0, 0xA800_0000, 10, &mut mem, Some(&mut drive));
        di.write_reg32(reg::CMDBUF1, 0, 10, &mut mem, Some(&mut drive));
        di.write_reg32(reg::CMDBUF2, 0x20, 10, &mut mem, Some(&mut drive));
        di.write_reg32(reg::LENGTH, 0x20, 10, &mut mem, Some(&mut drive));
        di.write_reg32(reg::CR, cr_bits::TSTART | cr_bits::DMA, 10, &mut mem, Some(&mut drive));
        let t = di.next_event();
        di.catch_up(t);
        assert_eq!(di.error_code(), DriveError::NoDiscId);

        // Read DiscID (0xA8 sub 0x40) transitions to ReadyNoReadsMade and loads 0x20 header bytes.
        let t1 = t + 10;
        di.write_reg32(
            reg::SR,
            sr_bits::DEINT | sr_bits::TCINTMASK | sr_bits::DEINTMASK | sr_bits::BRKINTMASK,
            t1,
            &mut mem,
            Some(&mut drive),
        );
        di.write_reg32(reg::CMDBUF0, 0xA800_0040, t1, &mut mem, Some(&mut drive));
        di.write_reg32(reg::MAR, 0x0000_0000, t1, &mut mem, Some(&mut drive));
        di.write_reg32(reg::LENGTH, 0x20, t1, &mut mem, Some(&mut drive));
        di.write_reg32(reg::CR, cr_bits::TSTART | cr_bits::DMA, t1, &mut mem, Some(&mut drive));
        let t2 = di.next_event();
        assert_eq!(t2 - t1, 145_800); // Fast speed = 300 us minimum command latency
        let id_res = di.catch_up_with_dma(t2, &mut mem, Some(&mut drive));
        assert_eq!(id_res.completed_dma, Some((0x0000, 0x20)));
        assert_eq!(di.drive_state(), DriveState::ReadyNoReadsMade);
        assert_eq!(&mem.mem1[0..6], b"GTST01");

        // AudioBufferConfig (0xE4) succeeds in ReadyNoReadsMade.
        let t3 = t2 + 10;
        di.write_reg32(reg::CMDBUF0, 0xE401_000A, t3, &mut mem, Some(&mut drive));
        di.write_reg32(reg::CR, cr_bits::TSTART, t3, &mut mem, Some(&mut drive));
        let t4 = di.next_event();
        di.catch_up(t4);
        assert_eq!(di.error_code(), DriveError::None);

        // Start DTK AudioStream (0xE1 sub 0x00) and query RequestAudioStatus (0xE2).
        let t5 = t4 + 10;
        di.write_reg32(reg::CMDBUF0, 0xE100_0000, t5, &mut mem, Some(&mut drive));
        di.write_reg32(reg::CMDBUF1, 0x0001_0000 >> 2, t5, &mut mem, Some(&mut drive));
        di.write_reg32(reg::CMDBUF2, 0x8000, t5, &mut mem, Some(&mut drive));
        di.write_reg32(reg::CR, cr_bits::TSTART, t5, &mut mem, Some(&mut drive));
        let t6 = di.next_event();
        di.catch_up(t6);
        assert_eq!(di.drive_state(), DriveState::Ready);

        let t7 = t6 + 10;
        di.write_reg32(reg::CMDBUF0, 0xE200_0000, t7, &mut mem, Some(&mut drive));
        di.write_reg32(reg::CR, cr_bits::TSTART, t7, &mut mem, Some(&mut drive));
        let t8 = di.next_event();
        di.catch_up(t8);
        assert_eq!(di.read_reg32(reg::IMMBUF, t8), 1);

        // AudioBufferConfig after Ready must fail with InvalidPeriod.
        let t9 = t8 + 10;
        di.write_reg32(reg::CMDBUF0, 0xE401_000A, t9, &mut mem, Some(&mut drive));
        di.write_reg32(reg::CR, cr_bits::TSTART, t9, &mut mem, Some(&mut drive));
        let t10 = di.next_event();
        di.catch_up(t10);
        assert_eq!(di.error_code(), DriveError::InvalidPeriod);

        // Seek + BREAK abort sets BRKINT and clears TSTART.
        let t11 = t10 + 10;
        di.write_reg32(reg::CMDBUF0, 0xAB00_0000, t11, &mut mem, Some(&mut drive));
        di.write_reg32(reg::CMDBUF1, 0x8000 >> 2, t11, &mut mem, Some(&mut drive));
        di.write_reg32(reg::CR, cr_bits::TSTART, t11, &mut mem, Some(&mut drive));
        di.write_reg32(
            reg::SR,
            sr_bits::BREAK | sr_bits::BRKINTMASK,
            t11 + 1,
            &mut mem,
            Some(&mut drive),
        );
        assert_eq!(di.read_reg32(reg::CR, t11 + 1) & cr_bits::TSTART, 0);
        assert_ne!(di.read_reg32(reg::SR, t11 + 1) & sr_bits::BRKINT, 0);
        assert!(di.irq_pending());
    }

    #[test]
    fn di_reset_enters_disc_id_not_read_when_disc_mounted() {
        let iso = build_synthetic_iso();
        let mut drive = IsoReader::from_bytes(iso).unwrap();
        let mut mem = TestMemory::new(0x10000);
        let mut di = DvdInterface::new(DiscSpeed::Fast);
        di.mount_disc(drive.disc_size());
        assert_eq!(di.drive_state(), DriveState::Ready);

        // Resetting the drive while a disc is inserted requires ReadDiscID before normal reads.
        di.reset();
        assert_eq!(di.drive_state(), DriveState::DiscIdNotRead);

        di.write_reg32(reg::CMDBUF0, 0xA800_0000, 0, &mut mem, Some(&mut drive));
        di.write_reg32(reg::CMDBUF1, 0, 0, &mut mem, Some(&mut drive));
        di.write_reg32(reg::CMDBUF2, 0x20, 0, &mut mem, Some(&mut drive));
        di.write_reg32(reg::LENGTH, 0x20, 0, &mut mem, Some(&mut drive));
        di.write_reg32(reg::CR, cr_bits::TSTART | cr_bits::DMA, 0, &mut mem, Some(&mut drive));
        let t = di.next_event();
        let res = di.catch_up_with_dma(t, &mut mem, Some(&mut drive));
        assert_eq!(res.completed_dma, None);
        assert_eq!(di.error_code(), DriveError::NoDiscId);
        assert_ne!(di.read_reg32(reg::SR, t) & sr_bits::DEINT, 0);
    }

    #[test]
    fn di_deferred_dma_break_preserves_mem1_and_completion_zeroes_dilength() {
        let iso = build_synthetic_iso();
        let mut drive = IsoReader::from_bytes(iso).unwrap();
        let mut mem = TestMemory::new(0x10000);
        mem.mem1[0x3000..0x3040].fill(0xAA);

        let mut di = DvdInterface::new(DiscSpeed::Fast);
        di.mount_disc(drive.disc_size());
        di.write_reg32(
            reg::SR,
            sr_bits::TCINTMASK | sr_bits::BRKINTMASK,
            0,
            &mut mem,
            Some(&mut drive),
        );

        // Start a DMA read where cmdbuf[2] (0x20) < DI_LENGTH (0x40), then abort via BREAK.
        di.write_reg32(reg::CMDBUF0, 0xA800_0000, 10, &mut mem, Some(&mut drive));
        di.write_reg32(reg::CMDBUF1, 0x10000 >> 2, 10, &mut mem, Some(&mut drive));
        di.write_reg32(reg::CMDBUF2, 0x20, 10, &mut mem, Some(&mut drive));
        di.write_reg32(reg::MAR, 0x0000_3000, 10, &mut mem, Some(&mut drive));
        di.write_reg32(reg::LENGTH, 0x40, 10, &mut mem, Some(&mut drive));
        di.write_reg32(reg::CR, cr_bits::TSTART | cr_bits::DMA, 10, &mut mem, Some(&mut drive));

        // MEM1 must still hold the untouched sentinel before completion.
        assert!(mem.mem1[0x3000..0x3040].iter().all(|&b| b == 0xAA));
        assert_eq!(di.take_completed_dma(), None);

        // Abort mid-transfer with DI_SR.BREAK: MEM1 must remain untouched.
        di.write_reg32(
            reg::SR,
            sr_bits::BREAK | sr_bits::TCINTMASK | sr_bits::BRKINTMASK,
            20,
            &mut mem,
            Some(&mut drive),
        );
        assert!(mem.mem1[0x3000..0x3040].iter().all(|&b| b == 0xAA));
        assert_eq!(di.take_completed_dma(), None);
        assert_ne!(di.read_reg32(reg::SR, 20) & sr_bits::BRKINT, 0);
        assert_eq!(di.read_reg32(reg::LENGTH, 20), 0x40);

        // Re-issue the same transfer and let it complete.
        di.write_reg32(
            reg::SR,
            sr_bits::BRKINT | sr_bits::TCINTMASK | sr_bits::BRKINTMASK,
            30,
            &mut mem,
            Some(&mut drive),
        );
        di.write_reg32(reg::CR, cr_bits::TSTART | cr_bits::DMA, 30, &mut mem, Some(&mut drive));
        let done_at = di.next_event();
        assert!(mem.mem1[0x3000..0x3040].iter().all(|&b| b == 0xAA));

        let res = di.catch_up_with_dma(done_at, &mut mem, Some(&mut drive));
        assert_eq!(res.completed_dma, Some((0x3000, 0x20)));
        assert_eq!(di.take_completed_dma(), Some((0x3000, 0x20)));
        assert_eq!(di.take_completed_dma(), None);
        assert_eq!(&mem.mem1[0x3000..0x300C], b"GC-FST-TEST!");
        assert!(mem.mem1[0x3020..0x3040].iter().all(|&b| b == 0xAA));
        // Completion zeroes DI_LENGTH and advances DI_MAR by DI_LENGTH (matching Dolphin).
        assert_eq!(di.read_reg32(reg::LENGTH, done_at), 0);
        assert_eq!(di.read_reg32(reg::MAR, done_at), 0x3040);
    }

    #[test]
    fn di_dtk_audio_stream_advances_reads_blocks_loops_and_stops() {
        let iso = build_synthetic_iso();
        let mut drive = IsoReader::from_bytes(iso).unwrap();
        let mut mem = TestMemory::new(0x10000);
        let mut di = DvdInterface::new(DiscSpeed::Fast);
        di.swap_disc(drive.disc_size());

        // ReadDiscID -> ReadyNoReadsMade -> AudioBufferConfig(enable=true).
        di.write_reg32(reg::CMDBUF0, 0xA800_0040, 0, &mut mem, Some(&mut drive));
        di.write_reg32(reg::LENGTH, 0x20, 0, &mut mem, Some(&mut drive));
        di.write_reg32(reg::CR, cr_bits::TSTART | cr_bits::DMA, 0, &mut mem, Some(&mut drive));
        let t1 = di.next_event();
        let _ = di.catch_up_with_dma(t1, &mut mem, Some(&mut drive));

        di.write_reg32(reg::CMDBUF0, 0xE401_000A, t1 + 10, &mut mem, Some(&mut drive));
        di.write_reg32(reg::CR, cr_bits::TSTART, t1 + 10, &mut mem, Some(&mut drive));
        let t2 = di.next_event();
        let _ = di.catch_up_with_dma(t2, &mut mem, Some(&mut drive));

        // Start a 64-byte (2 ADPCM block) DTK stream at disc offset 0x10000.
        let t_start = t2 + 10;
        di.write_reg32(reg::CMDBUF0, 0xE100_0000, t_start, &mut mem, Some(&mut drive));
        di.write_reg32(reg::CMDBUF1, 0x0001_0000 >> 2, t_start, &mut mem, Some(&mut drive));
        di.write_reg32(reg::CMDBUF2, 0x40, t_start, &mut mem, Some(&mut drive));
        di.write_reg32(reg::CR, cr_bits::TSTART, t_start, &mut mem, Some(&mut drive));
        let t_cmd_done = di.next_event();
        let _ = di.catch_up_with_dma(t_cmd_done, &mut mem, Some(&mut drive));
        assert!(di.is_dtk_streaming());
        assert_eq!(di.dtk_audio_pos(), 0x10000);

        // Verify lazy == stepped across 3 DTK block intervals.
        assert!(lazy_matches_stepped(&di, t_cmd_done, t_start + 3 * DTK_BLOCK_CYCLES_48KHZ + 50));

        // Advance across 2 DTK blocks (full track) and confirm block contents + position.
        let t_two = t_start + 2 * DTK_BLOCK_CYCLES_48KHZ;
        let res2 = di.catch_up_with_dma(t_two, &mut mem, Some(&mut drive));
        assert!(res2.dtk_filter_reset);
        assert_eq!(res2.dtk_blocks.len(), 2);
        assert_eq!(&res2.dtk_blocks[0][0..12], b"GC-FST-TEST!");
        assert_eq!(di.dtk_audio_pos(), 0x10040);

        // Third block wraps to start and resets ADPCM filter.
        let t_three = t_start + 3 * DTK_BLOCK_CYCLES_48KHZ;
        let res3 = di.catch_up_with_dma(t_three, &mut mem, Some(&mut drive));
        assert!(res3.dtk_filter_reset);
        assert_eq!(res3.dtk_blocks.len(), 1);
        assert_eq!(&res3.dtk_blocks[0][0..12], b"GC-FST-TEST!");
        assert_eq!(di.dtk_audio_pos(), 0x10020);

        // Queue stop-at-track-end (offset=0, length=0), advance past the remaining block and end.
        let t_stop_cmd = t_three + 10;
        di.write_reg32(reg::CMDBUF0, 0xE100_0000, t_stop_cmd, &mut mem, Some(&mut drive));
        di.write_reg32(reg::CMDBUF1, 0, t_stop_cmd, &mut mem, Some(&mut drive));
        di.write_reg32(reg::CMDBUF2, 0, t_stop_cmd, &mut mem, Some(&mut drive));
        di.write_reg32(reg::CR, cr_bits::TSTART, t_stop_cmd, &mut mem, Some(&mut drive));
        let t_end = t_start + 5 * DTK_BLOCK_CYCLES_48KHZ;
        let _ = di.catch_up_with_dma(t_end, &mut mem, Some(&mut drive));
        assert!(!di.is_dtk_streaming());

        // RequestAudioStatus sub 0x00 now reports 0 (stopped).
        di.write_reg32(reg::CMDBUF0, 0xE200_0000, t_end + 10, &mut mem, Some(&mut drive));
        di.write_reg32(reg::CR, cr_bits::TSTART, t_end + 10, &mut mem, Some(&mut drive));
        let t_stat = di.next_event();
        let _ = di.catch_up_with_dma(t_stat, &mut mem, Some(&mut drive));
        assert_eq!(di.read_reg32(reg::IMMBUF, t_stat), 0);
    }

    #[test]
    fn wia_purge_container_round_trip() {
        let iso = build_synthetic_iso();
        let chunk_size: u32 = 0x0020_0000; // 2 MiB (WIA requirement)

        let encode_purge = |payload: &[u8]| -> Vec<u8> {
            let mut seg = Vec::new();
            seg.extend_from_slice(&0u32.to_be_bytes());
            seg.extend_from_slice(&(payload.len() as u32).to_be_bytes());
            seg.extend_from_slice(payload);
            let hash = sha1_vec(&seg);
            seg.extend_from_slice(&hash);
            seg
        };

        let mut raw_table = Vec::new();
        raw_table.extend_from_slice(&0x80u64.to_be_bytes());
        raw_table.extend_from_slice(&((iso.len() as u64) - 0x80).to_be_bytes());
        raw_table.extend_from_slice(&0u32.to_be_bytes());
        raw_table.extend_from_slice(&1u32.to_be_bytes());
        let raw_purge = encode_purge(&raw_table);

        let chunk_purge = encode_purge(&iso);

        let mut out = vec![0u8; 0x48 + 0xDC];
        let raw_off = out.len() as u64;
        out.extend_from_slice(&raw_purge);
        while !out.len().is_multiple_of(4) {
            out.push(0);
        }
        let chunk_off_div4 = (out.len() as u32) >> 2;
        out.extend_from_slice(&chunk_purge);
        while !out.len().is_multiple_of(4) {
            out.push(0);
        }
        let mut group_table = Vec::new();
        group_table.extend_from_slice(&chunk_off_div4.to_be_bytes());
        group_table.extend_from_slice(&(chunk_purge.len() as u32).to_be_bytes());
        let group_purge = encode_purge(&group_table);
        let group_off = out.len() as u64;
        out.extend_from_slice(&group_purge);
        let total_size = out.len() as u64;

        let mut h2 = [0u8; 0xDC];
        h2[0x00..0x04].copy_from_slice(&1u32.to_be_bytes());
        h2[0x04..0x08].copy_from_slice(&1u32.to_be_bytes()); // Purge
        h2[0x08..0x0C].copy_from_slice(&0i32.to_be_bytes());
        h2[0x0C..0x10].copy_from_slice(&chunk_size.to_be_bytes());
        h2[0x10..0x90].copy_from_slice(&iso[0..0x80]);
        h2[0x90..0x94].copy_from_slice(&0u32.to_be_bytes());
        h2[0x94..0x98].copy_from_slice(&48u32.to_be_bytes());
        h2[0x98..0xA0].copy_from_slice(&0x124u64.to_be_bytes());
        h2[0xA0..0xB4].copy_from_slice(&sha1_vec(&[]));
        h2[0xB4..0xB8].copy_from_slice(&1u32.to_be_bytes());
        h2[0xB8..0xC0].copy_from_slice(&raw_off.to_be_bytes());
        h2[0xC0..0xC4].copy_from_slice(&(raw_purge.len() as u32).to_be_bytes());
        h2[0xC4..0xC8].copy_from_slice(&1u32.to_be_bytes());
        h2[0xC8..0xD0].copy_from_slice(&group_off.to_be_bytes());
        h2[0xD0..0xD4].copy_from_slice(&(group_purge.len() as u32).to_be_bytes());
        h2[0xD4] = 0;

        let mut h1 = [0u8; 0x48];
        h1[0x00..0x04].copy_from_slice(&WIA_MAGIC);
        h1[0x04..0x08].copy_from_slice(&0x0100_0000u32.to_be_bytes());
        h1[0x08..0x0C].copy_from_slice(&0x0009_0000u32.to_be_bytes());
        h1[0x0C..0x10].copy_from_slice(&(0xDCu32).to_be_bytes());
        h1[0x10..0x24].copy_from_slice(&sha1_vec(&h2));
        h1[0x24..0x2C].copy_from_slice(&(iso.len() as u64).to_be_bytes());
        h1[0x2C..0x34].copy_from_slice(&total_size.to_be_bytes());
        let h1_hash = sha1_vec(&h1[0..0x34]);
        h1[0x34..0x48].copy_from_slice(&h1_hash);

        out[0..0x48].copy_from_slice(&h1);
        out[0x48..0x48 + 0xDC].copy_from_slice(&h2);

        let mut reader = RvzReader::from_bytes(out).expect("open WIA Purge");
        assert!(!reader.header_info().is_rvz);
        assert_eq!(reader.header_info().compression, RvzCompression::Purge);
        let boot = BootHeader::read_from(&mut reader).unwrap();
        let fst = Fst::read_from(&mut reader, &boot).unwrap();
        assert_eq!(fst.read_file(&mut reader, "data/hello.txt").unwrap(), b"GC-FST-TEST!");
    }

    #[test]
    fn rvz_sparse_raw_entry_gaps_read_as_zeros() {
        let iso = build_synthetic_iso();
        let chunk_size: u32 = 0x8000;
        // Two raw entries covering [0x80..0x8000] (group 0) and [0x10000..0x18000] (group 1),
        // leaving an unmapped 32 KiB hole at [0x8000..0x10000].
        let mut raw_table = Vec::new();
        raw_table.extend_from_slice(&0x80u64.to_be_bytes());
        raw_table.extend_from_slice(&(0x8000u64 - 0x80).to_be_bytes());
        raw_table.extend_from_slice(&0u32.to_be_bytes());
        raw_table.extend_from_slice(&1u32.to_be_bytes());
        raw_table.extend_from_slice(&0x10000u64.to_be_bytes());
        raw_table.extend_from_slice(&0x8000u64.to_be_bytes());
        raw_table.extend_from_slice(&1u32.to_be_bytes());
        raw_table.extend_from_slice(&1u32.to_be_bytes());

        let mut out = vec![0u8; 0x48 + 0xDC];
        let raw_off = out.len() as u64;
        out.extend_from_slice(&raw_table);

        let mut group_table = Vec::new();
        for slice in [&iso[0x0000..0x8000], &iso[0x10000..0x18000]] {
            let off_div4 = (out.len() as u32) >> 2;
            group_table.extend_from_slice(&off_div4.to_be_bytes());
            group_table.extend_from_slice(&(slice.len() as u32).to_be_bytes());
            group_table.extend_from_slice(&0u32.to_be_bytes());
            out.extend_from_slice(slice);
        }
        let group_off = out.len() as u64;
        out.extend_from_slice(&group_table);
        let total = out.len() as u64;

        let mut h2 = [0u8; 0xDC];
        h2[0x00..0x04].copy_from_slice(&1u32.to_be_bytes());
        h2[0x04..0x08].copy_from_slice(&0u32.to_be_bytes()); // None
        h2[0x0C..0x10].copy_from_slice(&chunk_size.to_be_bytes());
        h2[0x10..0x90].copy_from_slice(&iso[0..0x80]);
        h2[0x94..0x98].copy_from_slice(&48u32.to_be_bytes());
        h2[0x98..0xA0].copy_from_slice(&0x124u64.to_be_bytes());
        h2[0xA0..0xB4].copy_from_slice(&sha1_vec(&[]));
        h2[0xB4..0xB8].copy_from_slice(&2u32.to_be_bytes());
        h2[0xB8..0xC0].copy_from_slice(&raw_off.to_be_bytes());
        h2[0xC0..0xC4].copy_from_slice(&(raw_table.len() as u32).to_be_bytes());
        h2[0xC4..0xC8].copy_from_slice(&2u32.to_be_bytes());
        h2[0xC8..0xD0].copy_from_slice(&group_off.to_be_bytes());
        h2[0xD0..0xD4].copy_from_slice(&(group_table.len() as u32).to_be_bytes());

        let mut h1 = [0u8; 0x48];
        h1[0x00..0x04].copy_from_slice(&RVZ_MAGIC);
        h1[0x04..0x08].copy_from_slice(&0x0100_0000u32.to_be_bytes());
        h1[0x08..0x0C].copy_from_slice(&0x0003_0000u32.to_be_bytes());
        h1[0x0C..0x10].copy_from_slice(&0xDCu32.to_be_bytes());
        h1[0x10..0x24].copy_from_slice(&sha1_vec(&h2));
        h1[0x24..0x2C].copy_from_slice(&0x18000u64.to_be_bytes());
        h1[0x2C..0x34].copy_from_slice(&total.to_be_bytes());
        let h1_hash = sha1_vec(&h1[0..0x34]);
        h1[0x34..0x48].copy_from_slice(&h1_hash);
        out[0..0x48].copy_from_slice(&h1);
        out[0x48..0x48 + 0xDC].copy_from_slice(&h2);

        let mut reader = RvzReader::from_bytes(out).expect("open sparse RVZ");
        let mut got = vec![0xFFu8; 0x18000];
        reader.read_bytes(0, &mut got).expect("read across sparse gap");
        assert_eq!(&got[..0x8000], &iso[..0x8000]);
        assert!(got[0x8000..0x10000].iter().all(|&b| b == 0), "gap must zero-fill");
        assert_eq!(&got[0x10000..0x18000], &iso[0x10000..0x18000]);
    }

    /// Opt-in read-only integration smoke test against a local Mario Kart: Double Dash!! RVZ.
    /// Set `EMUFORGE_GC_DOUBLE_DASH_RVZ` (exact file) or `EMUFORGE_GC_RVZ_DIR` (folder containing
    /// `Mario Kart - Double Dash!! (USA).rvz` or `Double-Dash.rvz`); skips when unset.
    #[test]
    fn double_dash_rvz_readonly_smoke_test() {
        let candidate = std::env::var_os("EMUFORGE_GC_DOUBLE_DASH_RVZ")
            .map(std::path::PathBuf::from)
            .filter(|p| p.exists())
            .or_else(|| {
                let dir = std::path::PathBuf::from(std::env::var_os("EMUFORGE_GC_RVZ_DIR")?);
                ["Mario Kart - Double Dash!! (USA).rvz", "Double-Dash.rvz"]
                    .into_iter()
                    .map(|name| dir.join(name))
                    .find(|p| p.exists())
            });
        let Some(path) = candidate else {
            return;
        };
        let path = path.as_path();

        let ident = identify_path(path).expect("identify Double-Dash.rvz");
        assert_eq!(ident.id, "GM4E01");
        assert_eq!(ident.disc_number, 0);
        assert_eq!(ident.revision, 0);
        assert_eq!(ident.region, Region::NtscU);
        assert_eq!(ident.title, "Mario Kart Double Dash!");
        assert_eq!(ident.format, DiscFormat::Rvz);

        let mut reader = RvzReader::open(path).expect("open Double-Dash.rvz");
        let hdr = reader.header_info();
        assert!(hdr.is_rvz);
        assert_eq!(hdr.compression, RvzCompression::Zstd);
        assert_eq!(hdr.chunk_size, 131_072);
        assert_eq!(hdr.iso_size, GC_DISC_SIZE);

        let boot = BootHeader::read_from(&mut reader).expect("read boot.bin");
        assert_eq!(boot.gc_magic, GC_DISC_MAGIC);
        assert!(boot.dol_offset > 0);
        assert!(boot.fst_offset > 0 && boot.fst_size > 0);

        let bi2 = Bi2Header::read_from(&mut reader).expect("read bi2.bin");
        assert_eq!(bi2.country_code, 1); // NTSC-U

        let app = ApploaderHeader::read_from(&mut reader).expect("read apploader header");
        assert!(!app.date.is_empty());
        assert!(app.entry_point >= 0x8120_0000);
        assert!(app.size > 0);
        // Verify full Apploader bytes decompress cleanly.
        let mut app_bytes = vec![0u8; app.total_size() as usize];
        reader.read_bytes(APPLOADER_OFFSET, &mut app_bytes).expect("decompress full Apploader");

        // Verify FST parses cleanly with valid entries and extracts opening.bnr.
        let fst = Fst::read_from(&mut reader, &boot).expect("read FST");
        assert!(fst.len() > 10);
        let bnr = fst.read_file(&mut reader, "opening.bnr").expect("extract opening.bnr from FST");
        assert!(bnr.len() >= 0x1960);
        assert_eq!(&bnr[0..4], b"BNR1");

        // Verify main DOL header and full DOL payload decompress and parse cleanly.
        let mut dol_hdr = [0u8; DOL_HEADER_SIZE];
        reader.read_bytes(u64::from(boot.dol_offset), &mut dol_hdr).expect("read main DOL header");
        let dol_size = DolImage::total_size_from_header(&dol_hdr) as usize;
        assert!(dol_size > DOL_HEADER_SIZE);
        let mut dol_bytes = vec![0u8; dol_size];
        reader
            .read_bytes(u64::from(boot.dol_offset), &mut dol_bytes)
            .expect("decompress full main DOL");
        let dol = DolImage::parse(&dol_bytes).expect("parse main DOL");
        assert!(!dol.sections.is_empty());
        assert!(dol.entry_point >= 0x8000_3100);
    }

    /// Opt-in read-only smoke test across all `.rvz` files in `EMUFORGE_GC_RVZ_DIR`.
    /// Verifies streaming open, `boot.bin`/`bi2.bin` identification, and FST root lookup
    /// without buffering full multi-GB discs; skips when unset.
    #[test]
    fn all_gamecube_rvz_dir_readonly_smoke_test() {
        let Some(dir) = std::env::var_os("EMUFORGE_GC_RVZ_DIR") else {
            return;
        };
        let dir = Path::new(&dir);
        if !dir.is_dir() {
            return;
        }
        let mut checked = 0usize;
        for entry in std::fs::read_dir(dir).expect("read EMUFORGE_GC_RVZ_DIR").flatten() {
            let path = entry.path();
            if !path.extension().is_some_and(|e| e.eq_ignore_ascii_case("rvz")) {
                continue;
            }
            let mut img =
                DiscImage::open(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            let ident = img.identify(None).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            assert_eq!(ident.format, DiscFormat::Rvz, "{}", path.display());
            assert_eq!(ident.id.len(), 6, "{}", path.display());
            let drive = img.as_drive_mut().expect("RVZ drive");
            assert_eq!(drive.disc_size(), GC_DISC_SIZE, "{}", path.display());
            let boot =
                BootHeader::read_from(drive).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            assert_eq!(boot.gc_magic, GC_DISC_MAGIC, "{}", path.display());
            let fst =
                Fst::read_from(drive, &boot).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            assert!(!fst.is_empty(), "{}", path.display());
            checked += 1;
        }
        assert!(checked > 0, "expected at least one .rvz in {}", dir.display());
    }

    struct CountingReadAt {
        data: Vec<u8>,
        reads: std::sync::atomic::AtomicUsize,
        bytes_read: std::sync::atomic::AtomicU64,
    }

    impl CountingReadAt {
        fn new(data: Vec<u8>) -> Arc<Self> {
            Arc::new(Self {
                data,
                reads: std::sync::atomic::AtomicUsize::new(0),
                bytes_read: std::sync::atomic::AtomicU64::new(0),
            })
        }

        fn read_calls(&self) -> usize {
            self.reads.load(std::sync::atomic::Ordering::SeqCst)
        }
    }

    impl ReadAt for CountingReadAt {
        fn size(&self) -> u64 {
            self.data.len() as u64
        }

        fn read_at(&self, offset: u64, bytes: &mut [u8]) -> std::io::Result<()> {
            let start = usize::try_from(offset).map_err(std::io::Error::other)?;
            let end = start.checked_add(bytes.len()).ok_or(std::io::ErrorKind::UnexpectedEof)?;
            let slice = self.data.get(start..end).ok_or(std::io::ErrorKind::UnexpectedEof)?;
            bytes.copy_from_slice(slice);
            self.reads.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            self.bytes_read.fetch_add(bytes.len() as u64, std::sync::atomic::Ordering::SeqCst);
            Ok(())
        }
    }

    /// Deterministic virtual 6 MiB source (larger than the 4 MiB cache cap) that
    /// synthesizes bytes on demand without allocating the full image in RAM.
    struct VirtualPatternReadAt {
        len: u64,
        reads: std::sync::atomic::AtomicUsize,
    }

    impl VirtualPatternReadAt {
        fn byte_at(offset: u64) -> u8 {
            ((offset.wrapping_mul(131) ^ (offset >> 7)).wrapping_add(0x5A)) as u8
        }

        fn read_calls(&self) -> usize {
            self.reads.load(std::sync::atomic::Ordering::SeqCst)
        }
    }

    impl ReadAt for VirtualPatternReadAt {
        fn size(&self) -> u64 {
            self.len
        }

        fn read_at(&self, offset: u64, bytes: &mut [u8]) -> std::io::Result<()> {
            let end =
                offset.checked_add(bytes.len() as u64).ok_or(std::io::ErrorKind::UnexpectedEof)?;
            if end > self.len {
                return Err(std::io::ErrorKind::UnexpectedEof.into());
            }
            for (i, b) in bytes.iter_mut().enumerate() {
                *b = Self::byte_at(offset + i as u64);
            }
            self.reads.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(())
        }
    }

    #[test]
    fn streaming_cache_lru_readahead_and_bounded_memory() {
        let len = 6 * 1024 * 1024u64; // 6 MiB (> 4 MiB cache ceiling)
        let backend =
            Arc::new(VirtualPatternReadAt { len, reads: std::sync::atomic::AtomicUsize::new(0) });
        let mut src = ReadAtSource::from_read_at(backend.clone());

        // 1. Multiple small unaligned reads inside block 0 coalesce to 1 backend RPC.
        let mut small = [0u8; 256];
        for off in [0u64, 32, 0x440, 0x2440, 0x8000, 0xFE00] {
            src.read_exact_at(off, &mut small).expect("cached read");
            for (i, &b) in small.iter().enumerate() {
                assert_eq!(b, VirtualPatternReadAt::byte_at(off + i as u64));
            }
        }
        assert_eq!(backend.read_calls(), 1, "same 64 KiB block must serve all hits from cache");
        assert_eq!(src.cached_blocks(), 1);

        // 2. Sequential 4 KiB reads across 2 MiB (512 reads, 32 blocks) must trigger
        //    adaptive 64 -> 128 -> 256 KiB read-ahead coalescing (< 12 RPCs vs 512 uncached).
        let mut page = [0u8; 4096];
        for i in 0..512u64 {
            let off = i * 4096;
            src.read_exact_at(off, &mut page).expect("sequential stream read");
            assert_eq!(page[0], VirtualPatternReadAt::byte_at(off));
            assert_eq!(page[4095], VirtualPatternReadAt::byte_at(off + 4095));
        }
        let seq_calls = backend.read_calls();
        assert!(
            seq_calls <= 12,
            "sequential 2 MiB stream should coalesce into <= 12 RPCs, saw {seq_calls}"
        );

        // 3. Scanning the remaining 4 MiB must keep cache strictly bounded to <= 64 blocks (4 MiB).
        for block in 32..96u64 {
            let off = block * (source::STREAM_BLOCK_SIZE as u64);
            src.read_exact_at(off, &mut small).expect("full-disc scan");
            assert!(
                src.cached_blocks() <= source::STREAM_MAX_CACHED_BLOCKS,
                "cache exceeded bounded limit"
            );
        }
        assert_eq!(src.cached_blocks(), source::STREAM_MAX_CACHED_BLOCKS);

        // 4. Monolithic large reads (> 256 KiB) bypass the cache in 1 single RPC without
        //    evicting the hot MRU block (`block 95`).
        let calls_before = backend.read_calls();
        let mut big = vec![0u8; 384 * 1024];
        src.read_exact_at(128 * 1024, &mut big).expect("large bypass read");
        assert_eq!(backend.read_calls(), calls_before + 1);
        assert_eq!(big[0], VirtualPatternReadAt::byte_at(128 * 1024));
        assert_eq!(
            big[big.len() - 1],
            VirtualPatternReadAt::byte_at(128 * 1024 + big.len() as u64 - 1)
        );

        // Hot block 95 must still be cached (0 additional RPCs).
        let calls_after_big = backend.read_calls();
        src.read_exact_at(95 * (source::STREAM_BLOCK_SIZE as u64), &mut small)
            .expect("hot block retained");
        assert_eq!(backend.read_calls(), calls_after_big);
    }

    #[test]
    fn provide_sources_streams_iso_ciso_gcz_rvz_dol_and_elf_without_disk_files() {
        let iso = build_synthetic_iso();
        let rvz = build_synthetic_rvz(&iso);
        let dol = build_synthetic_dol();
        let elf = build_synthetic_elf();

        // Build CISO from synthetic ISO (block_size = 0x8000, 4 mapped blocks).
        let mut ciso = vec![0u8; 0x8000];
        ciso[0..4].copy_from_slice(&CISO_MAGIC);
        ciso[4..8].copy_from_slice(&0x8000u32.to_le_bytes());
        for i in 0..4usize {
            ciso[8 + i] = 1;
        }
        ciso.extend_from_slice(&iso);

        // Build GCZ from synthetic ISO (block_size = 0x8000, 4 zlib blocks).
        let block_size = 0x8000u32;
        let num_blocks = 4u32;
        let mut ptrs = Vec::new();
        let mut hashes = Vec::new();
        let mut data_blob = Vec::new();
        for b in 0..num_blocks as usize {
            ptrs.push(data_blob.len() as u64);
            let slice = &iso[b * 0x8000..(b + 1) * 0x8000];
            let mut enc = ZlibEncoder::new(Vec::new(), Compression::fast());
            enc.write_all(slice).unwrap();
            let comp = enc.finish().unwrap();
            hashes.push(0u32);
            data_blob.extend_from_slice(&comp);
        }
        let mut gcz = Vec::new();
        gcz.extend_from_slice(&GCZ_MAGIC.to_le_bytes());
        gcz.extend_from_slice(&0u32.to_le_bytes());
        gcz.extend_from_slice(&(data_blob.len() as u64).to_le_bytes());
        gcz.extend_from_slice(&(iso.len() as u64).to_le_bytes());
        gcz.extend_from_slice(&block_size.to_le_bytes());
        gcz.extend_from_slice(&num_blocks.to_le_bytes());
        for p in &ptrs {
            gcz.extend_from_slice(&p.to_le_bytes());
        }
        for h in &hashes {
            gcz.extend_from_slice(&h.to_le_bytes());
        }
        gcz.extend_from_slice(&data_blob);

        let root = Path::new("/virtual/gcemu-stream-test-all");
        let open_count = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let open_count_cb = Arc::clone(&open_count);
        let iso_s = CountingReadAt::new(iso.clone());
        let rvz_s = CountingReadAt::new(rvz);
        let ciso_s = CountingReadAt::new(ciso);
        let gcz_s = CountingReadAt::new(gcz);
        let dol_s = CountingReadAt::new(dol);
        let elf_s = CountingReadAt::new(elf);

        let iso_cb = Arc::clone(&iso_s);
        let rvz_cb = Arc::clone(&rvz_s);
        let ciso_cb = Arc::clone(&ciso_s);
        let gcz_cb = Arc::clone(&gcz_s);
        let dol_cb = Arc::clone(&dol_s);
        let elf_cb = Arc::clone(&elf_s);

        let opener: forge_disc::opened::SourceOpener = Arc::new(move |path| {
            open_count_cb.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            match path.file_name().and_then(|n| n.to_str()) {
                Some("game.iso") => Ok(iso_cb.clone()),
                Some("game.rvz") => Ok(rvz_cb.clone()),
                Some("game.ciso") => Ok(ciso_cb.clone()),
                Some("game.gcz") => Ok(gcz_cb.clone()),
                Some("brew.dol") => Ok(dol_cb.clone()),
                Some("brew.elf") => Ok(elf_cb.clone()),
                _ => Err(std::io::ErrorKind::NotFound.into()),
            }
        });
        forge_disc::opened::provide_sources(root, opener.clone());

        for (name, expected_fmt) in [
            ("game.iso", DiscFormat::Iso),
            ("game.rvz", DiscFormat::Rvz),
            ("game.ciso", DiscFormat::Ciso),
            ("game.gcz", DiscFormat::Gcz),
        ] {
            let p = root.join(name);
            let opens_before = open_count.load(std::sync::atomic::Ordering::SeqCst);
            let mut img = DiscImage::open(&p).expect("open streamed disc");
            assert_eq!(
                open_count.load(std::sync::atomic::Ordering::SeqCst),
                opens_before + 1,
                "{name} must open virtual source exactly once"
            );
            let id = img.identify(None).expect("identify open streamed disc");
            assert_eq!(id.id, "GTST01");
            assert_eq!(id.format, expected_fmt);
            assert_eq!(id.region, Region::NtscU);
            let drive = img.as_drive_mut().expect("disc drive");
            let boot = BootHeader::read_from(drive).expect("boot.bin");
            let fst = Fst::read_from(drive, &boot).expect("FST");
            assert_eq!(fst.read_file(drive, "data/hello.txt").unwrap(), b"GC-FST-TEST!");
            // Also verify `identify_path` works directly over `provide_sources`.
            let id2 = identify_path(&p).expect("identify_path over provide_sources");
            assert_eq!(id2, id);
        }

        // Verify standalone DOL & ELF over `provide_sources`.
        let dol_id = identify_path(&root.join("brew.dol")).expect("identify streamed DOL");
        assert_eq!(dol_id.format, DiscFormat::Dol);
        assert_eq!(dol_id.id.len(), 40);
        assert_eq!(dol_id.title, "brew");
        let elf_id = identify_path(&root.join("brew.elf")).expect("identify streamed ELF");
        assert_eq!(elf_id.format, DiscFormat::Elf);
        assert_eq!(elf_id.id.len(), 40);
        assert_eq!(elf_id.title, "brew");

        assert!(iso_s.read_calls() > 0 && rvz_s.read_calls() > 0);
        assert!(ciso_s.read_calls() > 0 && gcz_s.read_calls() > 0);
        assert!(dol_s.read_calls() > 0 && elf_s.read_calls() > 0);
        forge_disc::opened::withdraw_sources(root, &opener);
    }

    #[test]
    fn http_range_stream_iso_and_compressed_rvz() {
        use std::io::{BufRead, BufReader, Read, Write};
        use std::net::{TcpListener, TcpStream};
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        let iso = build_synthetic_iso();
        let rvz = build_synthetic_rvz(&iso);

        let listener = match TcpListener::bind("127.0.0.1:0") {
            Ok(l) => l,
            Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => return,
            Err(e) => panic!("failed to bind localhost test listener: {e}"),
        };
        let addr = listener.local_addr().expect("local addr");
        listener.set_nonblocking(true).expect("nonblocking");

        let stop = Arc::new(AtomicBool::new(false));
        let req_count = Arc::new(AtomicUsize::new(0));
        let stop_srv = Arc::clone(&stop);
        let req_srv = Arc::clone(&req_count);
        let iso_srv = iso.clone();
        let rvz_srv = rvz.clone();

        let server = std::thread::spawn(move || {
            while !stop_srv.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let mut reader = BufReader::new(stream.try_clone().unwrap());
                        let mut req_line = String::new();
                        if reader.read_line(&mut req_line).is_err() {
                            continue;
                        }
                        let path = req_line.split_whitespace().nth(1).unwrap_or("");
                        let mut range_hdr: Option<(usize, usize)> = None;
                        loop {
                            let mut line = String::new();
                            if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                                break;
                            }
                            if let Some(rest) = line.strip_prefix("Range: bytes=")
                                && let Some((a, b)) = rest.trim().split_once('-')
                                && let (Ok(s), Ok(e)) = (a.parse::<usize>(), b.parse::<usize>())
                            {
                                range_hdr = Some((s, e));
                            }
                        }
                        let blob = match path {
                            "/disc.iso" => &iso_srv,
                            "/disc.rvz" => &rvz_srv,
                            _ => {
                                let _ = stream.write_all(b"HTTP/1.1 404 Not Found\r\n\r\n");
                                continue;
                            }
                        };
                        req_srv.fetch_add(1, Ordering::SeqCst);
                        if let Some((start, end)) = range_hdr {
                            let end = end.min(blob.len().saturating_sub(1));
                            let slice = &blob[start..=end];
                            let resp = format!(
                                "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\n\r\n",
                                slice.len()
                            );
                            let _ = stream.write_all(resp.as_bytes());
                            let _ = stream.write_all(slice);
                        } else {
                            let resp = format!(
                                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n",
                                blob.len()
                            );
                            let _ = stream.write_all(resp.as_bytes());
                            let _ = stream.write_all(blob);
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(std::time::Duration::from_millis(1));
                    }
                    Err(_) => break,
                }
            }
        });

        struct HttpRangeReadAt {
            addr: std::net::SocketAddr,
            path: &'static str,
            len: u64,
        }

        impl ReadAt for HttpRangeReadAt {
            fn size(&self) -> u64 {
                self.len
            }

            fn read_at(&self, offset: u64, bytes: &mut [u8]) -> std::io::Result<()> {
                if bytes.is_empty() {
                    return Ok(());
                }
                let end = offset + bytes.len() as u64 - 1;
                let mut stream = TcpStream::connect(self.addr)?;
                let req = format!(
                    "GET {} HTTP/1.1\r\nHost: localhost\r\nRange: bytes={}-{}\r\nConnection: close\r\n\r\n",
                    self.path, offset, end
                );
                stream.write_all(req.as_bytes())?;
                let mut reader = BufReader::new(stream);
                let mut status = String::new();
                reader.read_line(&mut status)?;
                if !status.contains("206") {
                    return Err(std::io::Error::other(format!("unexpected HTTP status: {status}")));
                }
                loop {
                    let mut hdr = String::new();
                    reader.read_line(&mut hdr)?;
                    if hdr == "\r\n" || hdr.is_empty() {
                        break;
                    }
                }
                reader.read_exact(bytes)
            }
        }

        // 1. Stream raw ISO over HTTP Range requests.
        let iso_http: Arc<dyn ReadAt> =
            Arc::new(HttpRangeReadAt { addr, path: "/disc.iso", len: iso.len() as u64 });
        let mut iso_img = DiscImage::open_stream(iso_http).expect("open HTTP ISO");
        assert_eq!(iso_img.identify(None).unwrap().id, "GTST01");
        let mut full_iso = vec![0u8; iso.len()];
        iso_img.as_drive_mut().unwrap().read_bytes(0, &mut full_iso).expect("read HTTP ISO");
        assert_eq!(full_iso, iso);

        // 2. Stream Zstd-compressed RVZ (including LFG junk chunk) over HTTP Range requests.
        let rvz_http: Arc<dyn ReadAt> =
            Arc::new(HttpRangeReadAt { addr, path: "/disc.rvz", len: rvz.len() as u64 });
        let mut rvz_img = DiscImage::open_stream(Arc::clone(&rvz_http)).expect("open HTTP RVZ");
        let rvz_id = rvz_img.identify(None).expect("identify HTTP RVZ");
        assert_eq!(rvz_id.format, DiscFormat::Rvz);
        assert_eq!(rvz_id.id, "GTST01");
        let drive = rvz_img.as_drive_mut().unwrap();
        let boot = BootHeader::read_from(drive).unwrap();
        let fst = Fst::read_from(drive, &boot).unwrap();
        assert_eq!(fst.read_file(drive, "data/hello.txt").unwrap(), b"GC-FST-TEST!");
        // Read the LFG-packed final chunk (0x18000..0x20000) and confirm literal prefix + deterministic LFG bytes!
        let mut tail = vec![0u8; 0x8000];
        drive.read_bytes(0x18000, &mut tail).expect("read LFG-packed RVZ chunk over HTTP");
        assert_eq!(&tail[..64], &iso[0x18000..0x18040]);

        let id_direct = identify_stream(rvz_http).expect("identify_stream over HTTP");
        assert_eq!(id_direct, rvz_id);

        assert!(req_count.load(Ordering::SeqCst) > 0);
        stop.store(true, Ordering::Relaxed);
        let _ = server.join();
    }

    #[test]
    fn di_console_1mb_buffer_retains_blocks_for_sequential_sub_32k_reads() {
        use gc_types::GEKKO_HZ;

        // Build a 256 KiB synthetic ISO so we can issue consecutive 8 KiB & 16 KiB reads
        // across multiple 32 KiB ECC blocks in `DiscSpeed::Console` mode.
        let mut iso = build_synthetic_iso();
        iso.resize(0x4_0000, 0xA5);
        let mut drive = IsoReader::from_bytes(iso).expect("open 256 KiB ISO");
        let mut di = DvdInterface::new(DiscSpeed::Console);
        di.mount_disc(drive.disc_size());
        let mut mem = TestMemory::new(0x10_0000);

        // ReadDiscID first so the drive enters Ready state.
        let mut now = 0u64;
        di.write_reg32(reg::CMDBUF0, 0xA800_0040, now, &mut mem, Some(&mut drive));
        di.write_reg32(reg::CMDBUF1, 0, now, &mut mem, Some(&mut drive));
        di.write_reg32(reg::CMDBUF2, 0x20, now, &mut mem, Some(&mut drive));
        di.write_reg32(reg::MAR, 0x0000_0000, now, &mut mem, Some(&mut drive));
        di.write_reg32(reg::LENGTH, 0x20, now, &mut mem, Some(&mut drive));
        di.write_reg32(reg::CR, cr_bits::TSTART | cr_bits::DMA, now, &mut mem, Some(&mut drive));
        now = di.next_event();
        let _ = di.catch_up_with_dma(now, &mut mem, Some(&mut drive));

        let issue_read = |di: &mut DvdInterface,
                          mem: &mut TestMemory,
                          drive: &mut IsoReader,
                          t: u64,
                          off: u32,
                          len: u32|
         -> (u64, u64) {
            di.write_reg32(reg::CMDBUF0, 0xA800_0000, t, mem, Some(drive));
            di.write_reg32(reg::CMDBUF1, off >> 2, t, mem, Some(drive));
            di.write_reg32(reg::CMDBUF2, len, t, mem, Some(drive));
            di.write_reg32(reg::MAR, 0x0001_0000, t, mem, Some(drive));
            di.write_reg32(reg::LENGTH, len, t, mem, Some(drive));
            di.write_reg32(reg::CR, cr_bits::TSTART | cr_bits::DMA, t, mem, Some(drive));
            let done = di.next_event();
            let _ = di.catch_up_with_dma(done, mem, Some(drive));
            (done, done - t)
        };

        // 1. Cold seek + read of 8 KiB at 0x10000 (triggers seek + rotational latency > 30 ms).
        let (t1, cold_lat) = issue_read(&mut di, &mut mem, &mut drive, now, 0x10000, 0x2000);
        assert!(
            cold_lat > (GEKKO_HZ / 1000) * 30,
            "cold seek should take >30 ms, got {cold_lat} cycles"
        );

        // Expected buffered 32 MiB/s transfer latency: 600 us + len * GEKKO_HZ / 32 MiB/s.
        let expected_buf_cycles = |len: u64| -> u64 {
            (GEKKO_HZ / 1_000_000) * 600 + (len * GEKKO_HZ) / (32 * 1024 * 1024)
        };

        // 2. Three consecutive 8 KiB reads within the same 32 KiB ECC block (0x12000, 0x14000,
        //    0x16000) must all hit the retained 1 MiB drive buffer at 32 MiB/s with ZERO seeks!
        let mut t = t1;
        for off in [0x12000u32, 0x14000, 0x16000] {
            let (next_t, lat) = issue_read(&mut di, &mut mem, &mut drive, t, off, 0x2000);
            assert_eq!(
                lat,
                expected_buf_cycles(0x2000),
                "sub-32 KiB read at {off:#x} must hit 1 MiB buffer at 32 MiB/s without seeking"
            );
            t = next_t;
        }

        // 3. Let the drive finish filling the 1 MiB read-ahead buffer (600 ms), then issue
        //    consecutive 16 KiB reads across 0x18000..0x38000 (4 ECC blocks) -> all hit 32 MiB/s!
        t += (GEKKO_HZ / 1000) * 600;
        let _ = di.catch_up_with_dma(t, &mut mem, Some(&mut drive));
        for step in 0..8u32 {
            let off = 0x18000 + step * 0x4000;
            let (next_t, lat) = issue_read(&mut di, &mut mem, &mut drive, t, off, 0x4000);
            assert_eq!(
                lat,
                expected_buf_cycles(0x4000),
                "16 KiB sequential read at {off:#x} must hit 1 MiB buffer at 32 MiB/s"
            );
            t = next_t;
        }

        // 4. Backward re-read of the immediately preceding ECC block (`0x28000` after finishing
        //    `0x34000..0x38000` -> `last_block = 0x38000`, retained back to `0x28000`) must ALSO
        //    hit the buffer with zero seek (`BUFFER_BACKWARD_SEEK_LIMIT = 2 * 32 KiB`)!
        let (_t_back, back_lat) = issue_read(&mut di, &mut mem, &mut drive, t, 0x28000, 0x4000);
        assert_eq!(
            back_lat,
            expected_buf_cycles(0x4000),
            "1-block backward re-read within BUFFER_BACKWARD_SEEK_LIMIT must hit buffer"
        );
    }
}
