//! Nintendo GameCube disc container readers and Drive Interface (DI) (M3).
//!
//! Supports RVZ, WIA, ISO/GCM, CISO, GCZ disc images as well as standalone
//! DOL and big-endian 32-bit PowerPC ELF executables, plus the Flipper Drive
//! Interface (`0x0C00_6000`) register and CAV timing state machine.
#![forbid(unsafe_code)]

use std::fs;
use std::path::Path;

use gc_types::{DiscDrive, DiscError};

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
    FstEntry, GC_DISC_MAGIC, GC_DISC_SIZE, identify_bytes, identify_path,
};
pub use rvz::{RVZ_MAGIC, RvzCompression, RvzHeaderInfo, RvzReader, WIA_MAGIC};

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
    /// # Errors
    /// Returns [`DiscError`] on I/O failures, corrupt headers, or unsupported formats.
    pub fn open(path: &Path) -> Result<Self, DiscError> {
        let mut head = [0u8; 32];
        {
            use std::io::Read;
            let mut f = fs::File::open(path).map_err(|e| DiscError::Io(e.to_string()))?;
            let n = f.read(&mut head).map_err(|e| DiscError::Io(e.to_string()))?;
            if n < 4 {
                return Err(DiscError::UnsupportedFormat("file too small".into()));
            }
        }

        if head[0..4] == RVZ_MAGIC || head[0..4] == WIA_MAGIC {
            return Ok(Self::Rvz(RvzReader::open(path)?));
        }
        if head[0..4] == CISO_MAGIC {
            return Ok(Self::Ciso(CisoReader::open(path)?));
        }
        if u32::from_le_bytes([head[0], head[1], head[2], head[3]]) == GCZ_MAGIC {
            return Ok(Self::Gcz(GczReader::open(path)?));
        }
        if head[0..4] == ELF_MAGIC {
            let bytes = fs::read(path).map_err(|e| DiscError::Io(e.to_string()))?;
            return Ok(Self::Elf(ElfImage::parse(&bytes)?));
        }
        let gc_magic = u32::from_be_bytes([head[0x1C], head[0x1D], head[0x1E], head[0x1F]]);
        if gc_magic == GC_DISC_MAGIC {
            return Ok(Self::Iso(IsoReader::open(path)?));
        }

        let bytes = fs::read(path).map_err(|e| DiscError::Io(e.to_string()))?;
        Ok(Self::Dol(DolImage::parse(&bytes)?))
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
        assert_eq!(t2 - t1, 486); // Fast speed = 1 us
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

    /// Read-only integration smoke test against the user's Mario Kart: Double Dash!! RVZ.
    /// Gracefully skips when the host path is not accessible (e.g. sandboxed CI).
    #[test]
    fn double_dash_rvz_readonly_smoke_test() {
        let path = Path::new(
            "/media/thelamer/37c93c43-9c2f-469b-b059-5c86ef46fa93/Roms/gamecube/Double-Dash.rvz",
        );
        if !path.exists() {
            return;
        }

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
}
