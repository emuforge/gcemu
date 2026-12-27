//! HLE BS1/BS2 disc Apploader execution and direct DOL/ELF boot helpers.

use std::fmt;

use gc_cpu::Gekko;
use gc_cpu::regs::spr;
use gc_dvd::{BootHeader, DiscImage};
use gc_ipl::boot::{InitialCpuState, OSREPORT_STUB_ADDR, prepare_apploader_boot};
use gc_ipl::lowmem::{CONSOLE_TYPE_RETAIL, LowMemConfig, populate_lowmem};
use gc_types::map::MEM1_SIZE;
use gc_types::{DiscError, PowerOn, Region, VideoStandard};

use crate::bridge::CoreBus;
use crate::gx::ActiveGx;

/// SPR index of the PowerPC Link Register (`LR = 8`), re-exported for tracers.
pub const LR_SPR_INDEX: usize = spr::LR;

/// Maximum Gekko instructions permitted per Apploader function call before
/// treating the Apploader as hung.
const APPLOADER_MAX_STEPS_PER_CALL: u64 = 25_000_000;

/// Maximum `app_main` DVD read iterations allowed during a single disc boot.
const APPLOADER_MAX_MAIN_ITERATIONS: u32 = 4_096;

/// Error returned when loading or booting a GameCube disc image or executable.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BootError {
    /// Disc container / I/O / format error.
    Disc(DiscError),
    /// Standalone DOL/ELF load error.
    Exec(String),
    /// Apploader failed to return a valid entry point or exceeded step budget.
    Apploader(String),
}

impl fmt::Display for BootError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Disc(e) => write!(f, "disc error: {e}"),
            Self::Exec(msg) => write!(f, "executable boot error: {msg}"),
            Self::Apploader(msg) => write!(f, "apploader boot error: {msg}"),
        }
    }
}

impl std::error::Error for BootError {}

impl From<DiscError> for BootError {
    fn from(value: DiscError) -> Self {
        Self::Disc(value)
    }
}

/// Summary of the completed HLE BS2 boot sequence.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BootSummary {
    /// Entry point virtual PC handed to the game (`0x8000_0000+`).
    pub entry_pc: u32,
    /// Number of `app_main` DVD-to-MEM1 copies performed by the Apploader (`0` for DOL/ELF).
    pub apploader_reads: u32,
    /// Total bytes copied from disc into MEM1 by the Apploader.
    pub apploader_bytes: u64,
    /// Total Gekko instructions executed during the Apploader phase.
    pub apploader_steps: u64,
    /// Active video standard selected for this title.
    pub video_standard: VideoStandard,
}

/// Applies [`InitialCpuState`] (GPRs, PC, LR, MSR, HID0/1/2, IBAT0, DBAT0/1)
/// to `cpu` and rebuilds the 128 KiB BAT lookup tables.
pub fn apply_initial_cpu_state(cpu: &mut Gekko, init: InitialCpuState) {
    cpu.reset();
    cpu.pc = init.pc;
    cpu.npc = init.pc;
    cpu.spr[spr::LR] = init.lr;
    cpu.gpr[1] = init.sp;
    cpu.gpr[2] = init.sda2;
    cpu.gpr[13] = init.sda;
    cpu.gpr[3] = init.r3;
    cpu.gpr[4] = init.r4;
    cpu.gpr[5] = init.r5;
    cpu.msr = init.msr;
    cpu.spr[spr::HID0] = init.hid0;
    cpu.spr[spr::HID1] = init.hid1;
    cpu.spr[spr::HID2] = init.hid2;
    cpu.spr[spr::IBAT0U] = init.ibat0u;
    cpu.spr[spr::IBAT0L] = init.ibat0l;
    cpu.spr[spr::DBAT0U] = init.dbat0u;
    cpu.spr[spr::DBAT0L] = init.dbat0l;
    cpu.spr[spr::DBAT1U] = init.dbat1u;
    cpu.spr[spr::DBAT1L] = init.dbat1l;
    cpu.rebuild_bats();
}

/// Initializes the default XF post-transform identity matrix slot (`0x3D..0x3F`)
/// that retail GameCube IPL establishes before BS2 handoff.
pub fn init_bs2_xf_defaults(gx: &mut ActiveGx) {
    let post = &mut gx.gx_state_mut().xf.post_matrices;
    if post.len() >= 0x40 * 4 {
        post[0x3D * 4] = 1.0;
        post[0x3E * 4 + 1] = 1.0;
        post[0x3F * 4 + 2] = 1.0;
    }
}

/// Selects the appropriate [`VideoStandard`] for a disc's detected [`Region`]
/// and console [`PowerOn`] flags.
#[must_use]
pub const fn video_for_region(region: Region, power_on: PowerOn) -> VideoStandard {
    match region {
        Region::Pal => {
            if power_on.pal60 {
                VideoStandard::Pal60
            } else {
                VideoStandard::Pal
            }
        }
        Region::Auto | Region::NtscU | Region::NtscJ => VideoStandard::Ntsc,
    }
}

/// Reads a NUL-terminated ASCII/Latin-1 string from MEM1 for HLE `OSReport` logging.
fn read_mem1_cstr(mem1: &[u8], addr: u32, max_len: usize) -> Option<String> {
    let phys = (addr & 0x3FFF_FFFF) as usize;
    if phys >= mem1.len() {
        return None;
    }
    let slice = &mem1[phys..mem1.len().min(phys + max_len)];
    let end = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
    if end == 0 {
        return None;
    }
    let text = String::from_utf8_lossy(&slice[..end]).trim_end_matches(['\r', '\n']).to_owned();
    if text.is_empty() { None } else { Some(text) }
}

/// Executes one Apploader PowerPC function (`pc`, `r3..r5`, `LR = 0`) until it
/// returns to `PC == 0`.
fn run_apploader_call(
    cpu: &mut Gekko,
    bridge: &mut CoreBus<'_, '_>,
    pc: u32,
    r3: u32,
    r4: u32,
    r5: u32,
    osreport_out: &mut Vec<String>,
) -> Result<u64, BootError> {
    cpu.pc = pc;
    cpu.npc = pc;
    cpu.spr[spr::LR] = 0;
    cpu.gpr[3] = r3;
    cpu.gpr[4] = r4;
    cpu.gpr[5] = r5;

    let mut steps = 0u64;
    while cpu.pc != 0 {
        if cpu.pc == OSREPORT_STUB_ADDR
            && let Some(line) = read_mem1_cstr(&bridge.bus.mem.mem1, cpu.gpr[3], 512)
        {
            osreport_out.push(line);
        }
        let _ = cpu.step(bridge);
        steps += 1;
        if steps >= APPLOADER_MAX_STEPS_PER_CALL {
            return Err(BootError::Apploader(format!(
                "apploader call 0x{pc:08X} exceeded {APPLOADER_MAX_STEPS_PER_CALL} steps at PC=0x{:08X}",
                cpu.pc
            )));
        }
    }
    Ok(steps)
}

/// Performs full HLE BS2 disc boot: populates `OSLowMem`, mounts the disc in DI,
/// runs the disc's native PowerPC Apploader (`entry -> init -> main -> close`),
/// and positions `cpu` at the game's main DOL entry point.
///
/// # Errors
/// Returns [`BootError`] if disc reads fail or the Apploader aborts/hangs.
pub fn boot_disc_image(
    cpu: &mut Gekko,
    bridge: &mut CoreBus<'_, '_>,
    power_on: PowerOn,
    video: VideoStandard,
    osreport_out: &mut Vec<String>,
) -> Result<BootSummary, BootError> {
    let disc_size = {
        let drive = bridge
            .disc
            .as_mut()
            .and_then(DiscImage::as_drive_mut)
            .ok_or_else(|| BootError::Apploader("no optical disc mounted".to_owned()))?;
        drive.disc_size()
    };

    // Configure DI and DTK audio streaming settings from `boot.bin` bytes 0x08..0x0A.
    bridge.di.reset();
    bridge.di.mount_disc(disc_size);
    {
        let drive = bridge
            .disc
            .as_mut()
            .and_then(DiscImage::as_drive_mut)
            .ok_or_else(|| BootError::Apploader("no optical disc mounted".to_owned()))?;
        let mut boot_head = [0u8; 0x440];
        drive.read_bytes(0, &mut boot_head)?;
        if let Ok(hdr) = BootHeader::parse(&boot_head) {
            if hdr.audio_streaming != 0 {
                let buf_size = if hdr.stream_buf_size == 0 { 10 } else { hdr.stream_buf_size };
                bridge.di.set_audio_buffer_config(true, buf_size);
            } else {
                bridge.di.set_audio_buffer_config(false, 0);
            }
        }
    }

    let lowmem_cfg =
        LowMemConfig { power_on, video, console_type: CONSOLE_TYPE_RETAIL, disc: None };

    let (init_cpu, mut session) = {
        let drive = bridge
            .disc
            .as_mut()
            .and_then(DiscImage::as_drive_mut)
            .ok_or_else(|| BootError::Apploader("no optical disc mounted".to_owned()))?;
        prepare_apploader_boot(drive, &mut bridge.bus.mem.mem1, lowmem_cfg)?
    };

    apply_initial_cpu_state(cpu, init_cpu);
    init_bs2_xf_defaults(bridge.gx);

    let mut summary = BootSummary { video_standard: video, ..BootSummary::default() };
    let mut main_iters = 0u32;

    while let Some(call) = session.next_call() {
        if call.pc == 0 {
            return Err(BootError::Apploader(format!(
                "apploader phase {:?} yielded null function pointer",
                session.phase
            )));
        }
        summary.apploader_steps +=
            run_apploader_call(cpu, bridge, call.pc, call.r3, call.r4, call.r5, osreport_out)?;
        let ret = cpu.gpr[3];
        if let Some(req) = session.on_call_return(&bridge.bus.mem.mem1, ret) {
            main_iters += 1;
            if main_iters > APPLOADER_MAX_MAIN_ITERATIONS {
                return Err(BootError::Apploader(
                    "apploader exceeded maximum app_main read iterations".to_owned(),
                ));
            }
            if req.length > 0 {
                let dst = (req.ram_address & 0x3FFF_FFFF) as usize;
                let len = req.length as usize;
                if dst.checked_add(len).is_none_or(|end| end > MEM1_SIZE) {
                    return Err(BootError::Apploader(format!(
                        "apploader DVD copy 0x{:08X} (+0x{:X}) outside 24 MiB MEM1",
                        req.ram_address, req.length
                    )));
                }
                let drive =
                    bridge.disc.as_mut().and_then(DiscImage::as_drive_mut).ok_or_else(|| {
                        BootError::Apploader("disc disappeared during boot".to_owned())
                    })?;
                drive.read_bytes(
                    u64::from(req.dvd_offset),
                    &mut bridge.bus.mem.mem1[dst..dst + len],
                )?;
                summary.apploader_reads += 1;
                summary.apploader_bytes += u64::from(req.length);
            }
        }
    }

    if session.game_entry == 0 {
        return Err(BootError::Apploader("apploader close returned null entry point".to_owned()));
    }

    // Hand control cleanly to the game's main executable entry point while preserving
    // Apploader-initialized CPU/timebase/PI state (matching Dolphin `Boot_BS2Emu.cpp`).
    cpu.pc = session.game_entry;
    cpu.npc = session.game_entry;
    cpu.spr[spr::LR] = 0;
    bridge.catch_up(cpu.cycles);
    bridge.field_ready = false;
    bridge.sync_irqs(cpu.cycles);
    bridge.refresh_deadline();

    summary.entry_pc = session.game_entry;
    Ok(summary)
}

/// Boots a standalone `.dol` executable directly into MEM1 via HLE BS2.
///
/// # Errors
/// Returns [`BootError::Exec`] if any DOL section lies outside 24 MiB MEM1.
pub fn boot_standalone_dol(
    cpu: &mut Gekko,
    bridge: &mut CoreBus<'_, '_>,
    dol: &gc_dvd::DolImage,
    power_on: PowerOn,
    video: VideoStandard,
) -> Result<BootSummary, BootError> {
    let lowmem_cfg =
        LowMemConfig { power_on, video, console_type: CONSOLE_TYPE_RETAIL, disc: None };
    populate_lowmem(&mut bridge.bus.mem.mem1, &lowmem_cfg);

    for sec in &dol.sections {
        let phys = (sec.load_address & 0x3FFF_FFFF) as usize;
        let end = phys.checked_add(sec.data.len()).ok_or_else(|| {
            BootError::Exec(format!("DOL section 0x{:08X} overflow", sec.load_address))
        })?;
        if end > MEM1_SIZE {
            return Err(BootError::Exec(format!(
                "DOL section 0x{:08X} (+0x{:X}) exceeds 24 MiB MEM1",
                sec.load_address,
                sec.data.len()
            )));
        }
        bridge.bus.mem.mem1[phys..end].copy_from_slice(&sec.data);
    }
    if dol.bss_size > 0 {
        let phys = (dol.bss_address & 0x3FFF_FFFF) as usize;
        let end = phys.checked_add(dol.bss_size as usize).ok_or_else(|| {
            BootError::Exec(format!("DOL BSS 0x{:08X} overflow", dol.bss_address))
        })?;
        if end > MEM1_SIZE {
            return Err(BootError::Exec(format!(
                "DOL BSS 0x{:08X} (+0x{:X}) exceeds 24 MiB MEM1",
                dol.bss_address, dol.bss_size
            )));
        }
        bridge.bus.mem.mem1[phys..end].fill(0);
    }

    let init_cpu = InitialCpuState::for_gc(video, dol.entry_point);
    apply_initial_cpu_state(cpu, init_cpu);
    init_bs2_xf_defaults(bridge.gx);
    bridge.bus.pi.mask = 0;
    bridge.bus.pi.cause = gc_types::PiIrq::RST_BUTTON;
    bridge.sync_irqs(cpu.cycles);
    bridge.refresh_deadline();

    Ok(BootSummary {
        entry_pc: dol.entry_point,
        apploader_reads: 0,
        apploader_bytes: 0,
        apploader_steps: 0,
        video_standard: video,
    })
}

/// Boots a standalone 32-bit big-endian PowerPC `.elf` executable into MEM1.
///
/// # Errors
/// Returns [`BootError::Exec`] if any ELF `PT_LOAD` segment lies outside MEM1.
pub fn boot_standalone_elf(
    cpu: &mut Gekko,
    bridge: &mut CoreBus<'_, '_>,
    elf: &gc_dvd::ElfImage,
    power_on: PowerOn,
    video: VideoStandard,
) -> Result<BootSummary, BootError> {
    let lowmem_cfg =
        LowMemConfig { power_on, video, console_type: CONSOLE_TYPE_RETAIL, disc: None };
    populate_lowmem(&mut bridge.bus.mem.mem1, &lowmem_cfg);

    for seg in &elf.segments {
        let phys = (seg.vaddr & 0x3FFF_FFFF) as usize;
        let mem_len = (seg.mem_size as usize).max(seg.data.len());
        let end = phys
            .checked_add(mem_len)
            .ok_or_else(|| BootError::Exec(format!("ELF segment 0x{:08X} overflow", seg.vaddr)))?;
        if end > MEM1_SIZE {
            return Err(BootError::Exec(format!(
                "ELF segment 0x{:08X} (+0x{:X}) exceeds 24 MiB MEM1",
                seg.vaddr, mem_len
            )));
        }
        bridge.bus.mem.mem1[phys..phys + seg.data.len()].copy_from_slice(&seg.data);
        if mem_len > seg.data.len() {
            bridge.bus.mem.mem1[phys + seg.data.len()..end].fill(0);
        }
    }

    let init_cpu = InitialCpuState::for_gc(video, elf.entry_point);
    apply_initial_cpu_state(cpu, init_cpu);
    init_bs2_xf_defaults(bridge.gx);
    bridge.bus.pi.mask = 0;
    bridge.bus.pi.cause = gc_types::PiIrq::RST_BUTTON;
    bridge.sync_irqs(cpu.cycles);
    bridge.refresh_deadline();

    Ok(BootSummary {
        entry_pc: elf.entry_point,
        apploader_reads: 0,
        apploader_bytes: 0,
        apploader_steps: 0,
        video_standard: video,
    })
}
