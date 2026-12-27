//! HLE BS1/BS2 boot state, Apploader driver, and native PowerPC boot stub.
//!
//! Establishes exact retail GameCube Gekko CPU register/BAT/HID/MSR state and
//! prepares either:
//! 1. **Retail disc Apploader execution**: loads the disc's Apploader at
//!    `0x8120_0000`, installs an `OSReport` `blr` stub at `0x8130_0000` and a
//!    compact PowerPC boot stub at `0x8130_0020`, and drives the
//!    `entry -> init -> main (DVD reads) -> close` handoff via
//!    [`ApploaderSession`].
//! 2. **Direct DOL / ELF sideloading**: sets up `OSLowMem`, loads the binary
//!    into MEM1, and returns [`InitialCpuState`] pointed at the executable's
//!    entry point.

use forge_state::{state_enum, state_struct};
use gc_types::map::MEM1_SIZE;
use gc_types::{DiscDrive, DiscError, VideoStandard};

use crate::lowmem::{DiscBootInfo, LowMemConfig, populate_lowmem};

/// Fixed disc byte offset of the GameCube Apploader header (`0x2440`).
pub const APPLOADER_DISC_OFFSET: u64 = 0x2440;

/// Byte length of the Apploader header (`0x20`).
pub const APPLOADER_HEADER_SIZE: usize = 0x20;

/// Virtual MEM1 address where the Apploader body is loaded (`0x8120_0000`).
pub const APPLOADER_LOAD_ADDR: u32 = 0x8120_0000;

/// Virtual MEM1 address where `app_entry` writes `[init, main, close]` pointers.
pub const APPLOADER_FUNC_TABLE_ADDR: u32 = 0x8000_3100;

/// Virtual MEM1 address of the HLE `OSReport` (`blr`) stub passed to `app_init`.
pub const OSREPORT_STUB_ADDR: u32 = 0x8130_0000;

/// Virtual MEM1 addresses for the three output pointers passed to `app_main`
/// (`&ram_addr`, `&length`, `&dvd_offset`).
pub const APPLOADER_OUT_RAM_ADDR: u32 = 0x8130_0004;
/// Output slot for requested read byte length.
pub const APPLOADER_OUT_LENGTH: u32 = 0x8130_0008;
/// Output slot for requested disc byte offset.
pub const APPLOADER_OUT_DVD_OFFSET: u32 = 0x8130_000C;

/// Virtual MEM1 address where the optional native PowerPC HLE boot stub lives.
pub const APPLOADER_STUB_ADDR: u32 = 0x8130_0020;

/// PowerPC `blr` instruction (`0x4E80_0020`).
pub const PPC_BLR: u32 = 0x4E80_0020;

/// Initial Gekko CPU register, SPR, MSR, HID, and BAT configuration established
/// by GameCube BS1/BS2 before handing control to the Apploader or executable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InitialCpuState {
    /// Starting program counter (`PC` / `NIA`).
    pub pc: u32,
    /// Link Register (`LR`).
    pub lr: u32,
    /// Stack pointer (`r1`).
    pub sp: u32,
    /// Small Data Area 2 base (`r2`).
    pub sda2: u32,
    /// Small Data Area base (`r13`).
    pub sda: u32,
    /// Initial `r3` argument register.
    pub r3: u32,
    /// Initial `r4` argument register.
    pub r4: u32,
    /// Initial `r5` argument register.
    pub r5: u32,
    /// Machine State Register (`MSR = 0x0000_2032`: `FP | IR | DR | RI`).
    pub msr: u32,
    /// `HID0` (`0x0011_C464`: `BHT | BTIC | DCFA | DCFI | DCE | ICE | NHR | DPM`).
    pub hid0: u32,
    /// `HID1` (`0x8000_0000`).
    pub hid1: u32,
    /// `HID2` (`0xE000_0000`: `LSQE | WPE | PSE`).
    pub hid2: u32,
    /// `IBAT0U` (`0x8000_1FFF`: 256 MiB cached MEM1 at `0x8000_0000`).
    pub ibat0u: u32,
    /// `IBAT0L` (`0x0000_0002`: physical `0x0000_0000`, R/W).
    pub ibat0l: u32,
    /// `DBAT0U` (`0x8000_1FFF`: 256 MiB cached MEM1 at `0x8000_0000`).
    pub dbat0u: u32,
    /// `DBAT0L` (`0x0000_0002`: physical `0x0000_0000`, R/W).
    pub dbat0l: u32,
    /// `DBAT1U` (`0xC000_1FFF`: 256 MiB uncached MEM1/EFB/MMIO at `0xC000_0000`).
    pub dbat1u: u32,
    /// `DBAT1L` (`0x0000_002A`: physical `0x0000_0000`, cache-inhibited, guarded, R/W).
    pub dbat1l: u32,
}

impl InitialCpuState {
    /// Builds the standard GameCube BS2 CPU register, HID, MSR, and BAT state
    /// for `video` and starting `pc` (matching Dolphin `Boot_BS2Emu.cpp`).
    #[must_use]
    pub const fn for_gc(video: VideoStandard, pc: u32) -> Self {
        let is_ntsc = !video.is_pal50();
        Self {
            pc,
            lr: 0,
            sp: if is_ntsc { 0x8156_6550 } else { 0x815E_DCA8 },
            sda2: if is_ntsc { 0x8146_5CC0 } else { 0x814B_5B20 },
            sda: if is_ntsc { 0x8146_5320 } else { 0x814B_4FC0 },
            r3: 0,
            r4: 0,
            r5: 0,
            msr: 0x0000_2032,
            hid0: 0x0011_C464,
            hid1: 0x8000_0000,
            hid2: 0xE000_0000,
            ibat0u: 0x8000_1FFF,
            ibat0l: 0x0000_0002,
            dbat0u: 0x8000_1FFF,
            dbat0l: 0x0000_0002,
            dbat1u: 0xC000_1FFF,
            dbat1l: 0x0000_002A,
        }
    }
}

/// Parsed 32-byte GameCube Apploader header located at disc offset `0x2440`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ApploaderHeader {
    /// ASCII build date string (e.g. `"2003/07/23"`), NUL-padded.
    pub date: [u8; 16],
    /// Virtual entry point address of `app_entry(init_out, main_out, close_out)`.
    pub entry: u32,
    /// Size of the Apploader code section in bytes.
    pub size: u32,
    /// Size of the Apploader trailer in bytes.
    pub trailer_size: u32,
}

impl ApploaderHeader {
    /// Parses the 32-byte Apploader header from `bytes`.
    ///
    /// # Errors
    /// Returns [`DiscError::Corrupt`] if `bytes` is malformed or sizes overflow.
    pub fn parse(bytes: &[u8; APPLOADER_HEADER_SIZE]) -> Result<Self, DiscError> {
        let mut date = [0u8; 16];
        date.copy_from_slice(&bytes[0..16]);
        let entry = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        let size = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
        let trailer_size = u32::from_be_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]);

        if entry == 0 || entry == u32::MAX {
            return Err(DiscError::Corrupt("invalid Apploader entry point".to_owned()));
        }
        let total = size
            .checked_add(trailer_size)
            .ok_or_else(|| DiscError::Corrupt("Apploader size + trailer overflow".to_owned()))?;
        if total == 0 || total == u32::MAX || total as usize > 0x0040_0000 {
            return Err(DiscError::Corrupt("invalid Apploader body length".to_owned()));
        }

        Ok(Self { date, entry, size, trailer_size })
    }

    /// Total Apploader payload bytes (`size + trailer_size`) located at disc
    /// offset `0x2460`.
    #[must_use]
    pub const fn total_size(self) -> u32 {
        self.size.saturating_add(self.trailer_size)
    }
}

/// Current execution stage of [`ApploaderSession`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ApploaderPhase {
    /// Ready to invoke `app_entry(0x80003100, 0x80003104, 0x80003108)`.
    #[default]
    CallEntry,
    /// Ready to invoke `app_init(0x81300000)`.
    CallInit,
    /// Invoking `app_main(0x81300004, 0x81300008, 0x8130000C)` iteratively.
    CallMain,
    /// Ready to invoke `app_close()` which returns the game's DOL entry point in `r3`.
    CallClose,
    /// Apploader completed; `game_entry` holds the main executable entry point.
    Finished,
}

/// Disc-to-MEM1 transfer requested by `app_main` when it returns non-zero in `r3`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ApploaderReadRequest {
    /// Destination MEM1 address (`0x8000_0000+` or physical).
    pub ram_address: u32,
    /// Number of bytes to copy from the disc.
    pub length: u32,
    /// Logical byte offset on the GameCube disc.
    pub dvd_offset: u32,
}

/// Host-stepped GameCube BS2 Apploader state machine (`gc-core` drives each
/// PowerPC call until `PC == 0` via `LR = 0`, matching Dolphin `RunApploader`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ApploaderSession {
    /// Current phase of the Apploader handshake.
    pub phase: ApploaderPhase,
    /// Apploader `entry` virtual PC.
    pub entry_pc: u32,
    /// Returned `app_init` function pointer.
    pub init_pc: u32,
    /// Returned `app_main` function pointer.
    pub main_pc: u32,
    /// Returned `app_close` function pointer.
    pub close_pc: u32,
    /// Final main executable entry point returned by `app_close`.
    pub game_entry: u32,
}

/// Function call specification returned by [`ApploaderSession::next_call`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ApploaderCall {
    /// Function address to jump to (`LR = 0`).
    pub pc: u32,
    /// Argument register `r3`.
    pub r3: u32,
    /// Argument register `r4`.
    pub r4: u32,
    /// Argument register `r5`.
    pub r5: u32,
}

impl ApploaderSession {
    /// Starts a new Apploader session for the parsed [`ApploaderHeader`].
    #[must_use]
    pub const fn new(header: ApploaderHeader) -> Self {
        Self {
            phase: ApploaderPhase::CallEntry,
            entry_pc: header.entry,
            init_pc: 0,
            main_pc: 0,
            close_pc: 0,
            game_entry: 0,
        }
    }

    /// Returns the next Apploader PowerPC call to execute (`LR = 0`), or `None`
    /// once [`ApploaderPhase::Finished`] is reached.
    #[must_use]
    pub const fn next_call(&self) -> Option<ApploaderCall> {
        match self.phase {
            ApploaderPhase::CallEntry => Some(ApploaderCall {
                pc: self.entry_pc,
                r3: APPLOADER_FUNC_TABLE_ADDR,
                r4: APPLOADER_FUNC_TABLE_ADDR + 4,
                r5: APPLOADER_FUNC_TABLE_ADDR + 8,
            }),
            ApploaderPhase::CallInit => {
                Some(ApploaderCall { pc: self.init_pc, r3: OSREPORT_STUB_ADDR, r4: 0, r5: 0 })
            }
            ApploaderPhase::CallMain => Some(ApploaderCall {
                pc: self.main_pc,
                r3: APPLOADER_OUT_RAM_ADDR,
                r4: APPLOADER_OUT_LENGTH,
                r5: APPLOADER_OUT_DVD_OFFSET,
            }),
            ApploaderPhase::CallClose => {
                Some(ApploaderCall { pc: self.close_pc, r3: 0, r4: 0, r5: 0 })
            }
            ApploaderPhase::Finished => None,
        }
    }

    /// Advances the Apploader session after the current PowerPC call returned
    /// (`PC == 0`) with return value `r3_ret`.
    ///
    /// When `app_main` requests a disc copy (`r3_ret != 0`), returns
    /// `Some(ApploaderReadRequest)` so the caller copies from [`DiscDrive`] into
    /// MEM1 before calling [`Self::next_call`] again.
    pub fn on_call_return(&mut self, mem1: &[u8], r3_ret: u32) -> Option<ApploaderReadRequest> {
        match self.phase {
            ApploaderPhase::CallEntry => {
                let base = (APPLOADER_FUNC_TABLE_ADDR & 0x3FFF_FFFF) as usize;
                self.init_pc = read_be32(mem1, base);
                self.main_pc = read_be32(mem1, base + 4);
                self.close_pc = read_be32(mem1, base + 8);
                self.phase = ApploaderPhase::CallInit;
                None
            }
            ApploaderPhase::CallInit => {
                self.phase = ApploaderPhase::CallMain;
                None
            }
            ApploaderPhase::CallMain => {
                if r3_ret != 0 {
                    let ram_address =
                        read_be32(mem1, (APPLOADER_OUT_RAM_ADDR & 0x3FFF_FFFF) as usize);
                    let length = read_be32(mem1, (APPLOADER_OUT_LENGTH & 0x3FFF_FFFF) as usize);
                    let dvd_offset =
                        read_be32(mem1, (APPLOADER_OUT_DVD_OFFSET & 0x3FFF_FFFF) as usize);
                    Some(ApploaderReadRequest { ram_address, length, dvd_offset })
                } else {
                    self.phase = ApploaderPhase::CallClose;
                    None
                }
            }
            ApploaderPhase::CallClose => {
                self.game_entry = r3_ret;
                self.phase = ApploaderPhase::Finished;
                None
            }
            ApploaderPhase::Finished => None,
        }
    }
}

/// Emits a minimal big-endian PowerPC instruction stub that calls `app_entry`,
/// `app_init`, and `app_close` via `mtlr`/`blrl` when a caller wants an
/// in-MEM1 trampoline at [`APPLOADER_STUB_ADDR`].
///
/// Specifically:
/// - Writes `blr` (`0x4E80_0020`) at [`OSREPORT_STUB_ADDR`] (`0x8130_0000`).
/// - Writes a clean PowerPC trampoline at [`APPLOADER_STUB_ADDR`] (`0x8130_0020`)
///   that sets `r3 = 0x8000_3100`, `r4 = 0x8000_3104`, `r5 = 0x8000_3108`,
///   branches via `blrl` to `entry_pc`, and halts on `sc` (`0x4400_0002`) so a
///   CPU loop or [`ApploaderSession`] can service `app_main` disc reads.
pub fn build_apploader_boot_stub(mem1: &mut [u8], entry_pc: u32) {
    let report_phys = (OSREPORT_STUB_ADDR & 0x3FFF_FFFF) as usize;
    if report_phys + 4 <= mem1.len() {
        mem1[report_phys..report_phys + 4].copy_from_slice(&PPC_BLR.to_be_bytes());
    }

    let entry_hi = (entry_pc >> 16) as u16;
    let entry_lo = (entry_pc & 0xFFFF) as u16;

    // Minimal PowerPC entry trampoline at 0x8130_0020:
    //   lis   r3, 0x8000
    //   ori   r3, r3, 0x3100
    //   addi  r4, r3, 4
    //   addi  r5, r3, 8
    //   lis   r12, entry_hi
    //   ori   r12, r12, entry_lo
    //   mtctr r12
    //   bctrl
    //   sc
    let words: [u32; 9] = [
        0x3C60_8000,
        0x6063_3100,
        0x3883_0004,
        0x38A3_0008,
        0x3D80_0000 | u32::from(entry_hi),
        0x618C_0000 | u32::from(entry_lo),
        0x7D89_03A6,
        0x4E80_0421,
        0x4400_0002,
    ];

    let stub_phys = (APPLOADER_STUB_ADDR & 0x3FFF_FFFF) as usize;
    for (i, word) in words.iter().enumerate() {
        let off = stub_phys + i * 4;
        if off + 4 <= mem1.len() {
            mem1[off..off + 4].copy_from_slice(&word.to_be_bytes());
        }
    }
}

/// Complete retail-disc HLE BS2 preparation helper:
/// 1. Reads `boot.bin` (`0x0000..0x0020`), `bi2.bin` (`0x0440..0x2440`), and
///    the Apploader header (`0x2440..0x2460`) + body (`0x2460..`) from `disc`.
/// 2. Populates `OSLowMem` in `mem1` (`0x8000_0000..0x8000_3100`).
/// 3. Loads the Apploader body into MEM1 at `0x8120_0000` and installs the
///    `OSReport` `blr` stub and boot trampoline.
/// 4. Returns `(InitialCpuState, ApploaderSession)`.
///
/// # Errors
/// Returns [`DiscError`] if disc reads fail or the Apploader header is invalid.
pub fn prepare_apploader_boot<D: DiscDrive + ?Sized>(
    disc: &mut D,
    mem1: &mut [u8],
    mut lowmem_cfg: LowMemConfig,
) -> Result<(InitialCpuState, ApploaderSession), DiscError> {
    let mut disc_id_header = [0u8; 0x20];
    disc.read_bytes(0x0000, &mut disc_id_header)?;

    let mut bi2 = vec![0u8; 0x2000];
    disc.read_bytes(0x0440, &mut bi2)?;

    let mut hdr_bytes = [0u8; APPLOADER_HEADER_SIZE];
    disc.read_bytes(APPLOADER_DISC_OFFSET, &mut hdr_bytes)?;
    let header = ApploaderHeader::parse(&hdr_bytes)?;

    lowmem_cfg.disc =
        Some(DiscBootInfo { disc_id_header, bi2: Some(bi2), fst_addr: 0, fst_max_size: 0 });
    populate_lowmem(mem1, &lowmem_cfg);

    let body_len = header.total_size() as usize;
    let load_phys = (APPLOADER_LOAD_ADDR & 0x3FFF_FFFF) as usize;
    if load_phys + body_len > mem1.len().min(MEM1_SIZE) {
        return Err(DiscError::Corrupt("Apploader body exceeds MEM1 bounds".to_owned()));
    }
    disc.read_bytes(
        APPLOADER_DISC_OFFSET + APPLOADER_HEADER_SIZE as u64,
        &mut mem1[load_phys..load_phys + body_len],
    )?;

    build_apploader_boot_stub(mem1, header.entry);

    let session = ApploaderSession::new(header);
    let mut cpu = InitialCpuState::for_gc(lowmem_cfg.video, header.entry);
    if let Some(call) = session.next_call() {
        cpu.pc = call.pc;
        cpu.r3 = call.r3;
        cpu.r4 = call.r4;
        cpu.r5 = call.r5;
    }
    Ok((cpu, session))
}

fn read_be32(mem: &[u8], off: usize) -> u32 {
    if off + 4 <= mem.len() {
        u32::from_be_bytes([mem[off], mem[off + 1], mem[off + 2], mem[off + 3]])
    } else {
        0
    }
}

state_enum!(ApploaderPhase { CallEntry, CallInit, CallMain, CallClose, Finished });
state_struct!(ApploaderSession { phase, entry_pc, init_pc, main_pc, close_pc, game_entry });

#[cfg(test)]
mod tests {
    use forge_state::{StateIo, Stateful};

    use super::*;

    struct MockDisc(Vec<u8>);

    impl DiscDrive for MockDisc {
        fn read_bytes(&mut self, offset: u64, dst: &mut [u8]) -> Result<(), DiscError> {
            let start = offset as usize;
            let end = start.checked_add(dst.len()).ok_or(DiscError::OutOfBounds)?;
            if end > self.0.len() {
                return Err(DiscError::OutOfBounds);
            }
            dst.copy_from_slice(&self.0[start..end]);
            Ok(())
        }

        fn disc_size(&self) -> u64 {
            self.0.len() as u64
        }

        fn game_id(&self) -> [u8; 6] {
            *b"GM4E01"
        }

        fn disc_number(&self) -> u8 {
            0
        }

        fn revision(&self) -> u8 {
            0
        }
    }

    #[test]
    fn prepare_apploader_boot_loads_apploader_stub_and_drives_full_handoff() {
        let mut image = vec![0u8; 0x4000];
        image[0..6].copy_from_slice(b"GM4E01");
        image[0x1C..0x20].copy_from_slice(&0xC233_9F3Du32.to_be_bytes());
        image[0x0440..0x0444].copy_from_slice(&0x0180_0000u32.to_be_bytes());

        // Apploader header at 0x2440
        let off = APPLOADER_DISC_OFFSET as usize;
        image[off..off + 10].copy_from_slice(b"2003/07/23");
        image[off + 16..off + 20].copy_from_slice(&0x8120_0040u32.to_be_bytes());
        image[off + 20..off + 24].copy_from_slice(&0x0100u32.to_be_bytes());
        image[off + 24..off + 28].copy_from_slice(&0x0040u32.to_be_bytes());
        // Apploader body marker at 0x2460
        image[off + 32..off + 36].copy_from_slice(&0x4E80_0020u32.to_be_bytes());

        let mut disc = MockDisc(image);
        let mut mem1 = vec![0u8; MEM1_SIZE];

        let (cpu, mut session) =
            prepare_apploader_boot(&mut disc, &mut mem1, LowMemConfig::default())
                .expect("prepare apploader boot");

        assert_eq!(cpu.pc, 0x8120_0040);
        assert_eq!(cpu.msr, 0x0000_2032);
        assert_eq!(cpu.hid0, 0x0011_C464);
        assert_eq!(cpu.hid2, 0xE000_0000);
        assert_eq!(cpu.ibat0u, 0x8000_1FFF);
        assert_eq!(cpu.dbat1l, 0x0000_002A);
        assert_eq!(read_be32(&mem1, (APPLOADER_LOAD_ADDR & 0x3FFF_FFFF) as usize), PPC_BLR);
        assert_eq!(read_be32(&mem1, (OSREPORT_STUB_ADDR & 0x3FFF_FFFF) as usize), PPC_BLR);

        // Simulate app_entry writing [init, main, close] at 0x8000_3100.
        let ft = (APPLOADER_FUNC_TABLE_ADDR & 0x3FFF_FFFF) as usize;
        mem1[ft..ft + 4].copy_from_slice(&0x8120_0100u32.to_be_bytes());
        mem1[ft + 4..ft + 8].copy_from_slice(&0x8120_0200u32.to_be_bytes());
        mem1[ft + 8..ft + 12].copy_from_slice(&0x8120_0300u32.to_be_bytes());
        assert_eq!(session.on_call_return(&mem1, 0), None);
        assert_eq!(session.next_call().unwrap().pc, 0x8120_0100);

        // Simulate app_init returning.
        assert_eq!(session.on_call_return(&mem1, 0), None);
        assert_eq!(session.next_call().unwrap().pc, 0x8120_0200);

        // Simulate app_main requesting one DOL read.
        mem1[0x0130_0004..0x0130_0008].copy_from_slice(&0x8000_3100u32.to_be_bytes());
        mem1[0x0130_0008..0x0130_000C].copy_from_slice(&0x0000_1000u32.to_be_bytes());
        mem1[0x0130_000C..0x0130_0010].copy_from_slice(&0x0000_8000u32.to_be_bytes());
        let req = session.on_call_return(&mem1, 1).expect("read request");
        assert_eq!(
            req,
            ApploaderReadRequest { ram_address: 0x8000_3100, length: 0x1000, dvd_offset: 0x8000 }
        );

        // Simulate app_main finishing (r3 == 0).
        assert_eq!(session.on_call_return(&mem1, 0), None);
        assert_eq!(session.next_call().unwrap().pc, 0x8120_0300);

        // Simulate app_close returning main DOL entry point.
        assert_eq!(session.on_call_return(&mem1, 0x8000_3100), None);
        assert_eq!(session.phase, ApploaderPhase::Finished);
        assert_eq!(session.game_entry, 0x8000_3100);
        assert_eq!(session.next_call(), None);
    }

    #[test]
    fn apploader_session_state_round_trips() {
        let orig = ApploaderSession {
            phase: ApploaderPhase::CallMain,
            entry_pc: 0x8120_0040,
            init_pc: 0x8120_0100,
            main_pc: 0x8120_0200,
            close_pc: 0x8120_0300,
            game_entry: 0x8000_3100,
        };
        let mut save = StateIo::save();
        let mut copy = orig;
        copy.state(&mut save);

        let mut loaded = ApploaderSession::default();
        let mut load = StateIo::load(save.into_bytes());
        loaded.state(&mut load);
        assert_eq!(load.failed(), None);
        assert_eq!(loaded, orig);

        let mut probe = StateIo::probe();
        probe.section(*b"APLD", 1, |io, _| ApploaderSession::default().state(io));
        assert_eq!(probe.shape_hash(), 0xDAF9_722E_EE17_0EE6);
    }
}
