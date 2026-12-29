//! Frozen cross-crate bus, DMA, audio, DSP, DVD, and GX backend traits.
//!
//! Hot-path CPU execution monomorphizes over [`Bus`] (`B: Bus`) rather than
//! dynamic dispatch so memory and MMIO reads stay inlineable.

use std::fmt;

use crate::Cycle;
use crate::config::GxRenderConfig;

/// Additional cycle latency incurred by a bus access beyond instruction issue.
pub type Cost = u32;

/// Physical address bus seen by the Gekko CPU (`gc-cpu` and `gc-jit`).
///
/// Addresses passed to `Bus` are translated 32-bit physical addresses (in
/// big-endian GameCube byte order). Implementations catch up timed peripherals
/// lazily before answering MMIO accesses.
pub trait Bus {
    /// Reads an 8-bit value from physical address `addr`.
    fn read8(&mut self, addr: u32, now: Cycle) -> (u8, Cost);
    /// Reads a big-endian 16-bit value from physical address `addr`.
    fn read16(&mut self, addr: u32, now: Cycle) -> (u16, Cost);
    /// Reads a big-endian 32-bit value from physical address `addr`.
    fn read32(&mut self, addr: u32, now: Cycle) -> (u32, Cost);
    /// Reads a big-endian 64-bit value from physical address `addr`.
    fn read64(&mut self, addr: u32, now: Cycle) -> (u64, Cost);

    /// Writes an 8-bit value to physical address `addr`.
    fn write8(&mut self, addr: u32, value: u8, now: Cycle) -> Cost;
    /// Writes a big-endian 16-bit value to physical address `addr`.
    fn write16(&mut self, addr: u32, value: u16, now: Cycle) -> Cost;
    /// Writes a big-endian 32-bit value to physical address `addr`.
    fn write32(&mut self, addr: u32, value: u32, now: Cycle) -> Cost;
    /// Writes a big-endian 64-bit value to physical address `addr`.
    fn write64(&mut self, addr: u32, value: u64, now: Cycle) -> Cost;

    /// Flushes a 32-byte burst from the Gekko Write Gather Pipe (`0xCC00_8000`)
    /// directly into the PI/CP GX command FIFO.
    fn write_gather_pipe(&mut self, burst: &[u8; 32], now: Cycle);

    /// Flushes one or more 32-byte bursts (`bytes.len()` is a multiple of 32)
    /// from the Gekko Write Gather Pipe (`0xCC00_8000`) into the PI/CP GX
    /// command FIFO in a single batch.
    #[inline]
    fn write_gather_pipe_bulk(&mut self, bytes: &[u8], now: Cycle) {
        for burst in bytes.as_chunks::<32>().0 {
            self.write_gather_pipe(burst, now);
        }
    }

    /// Immutable view of 24 MiB MEM1 main RAM.
    fn mem1(&self) -> &[u8];

    /// Mutable view of 24 MiB MEM1 main RAM.
    fn mem1_mut(&mut self) -> &mut [u8];

    /// Returns true when the Processor Interface has an active unmasked
    /// external interrupt line for the Gekko CPU (`MSR.EE`).
    fn external_irq_pending(&self) -> bool;

    /// Returns the Gekko cycle of the earliest scheduled peripheral event on this
    /// bus (`Cycle::MAX` when no earlier dynamic deadline applies).
    #[inline]
    fn next_event_cycle(&self) -> Cycle {
        Cycle::MAX
    }

    /// Promotes MEM1 into a 4 GiB hardware fastmem virtual address arena
    /// (aliasing 24 MiB MEM1 at `0x0000_0000`, `0x8000_0000`, and `0xC000_0000`)
    /// and returns its base pointer when supported on the current host.
    #[inline]
    fn fastmem_arena_base(&mut self) -> Option<*mut u8> {
        None
    }

    /// Host virtual memory page size of the active fastmem arena (`4096` if inactive).
    #[inline]
    fn fastmem_page_size(&self) -> usize {
        4096
    }

    /// Sets write protection on every fastmem arena alias overlapping the 4 KiB
    /// physical MEM1 page `phys_page_4k` (no-op when hardware fastmem is inactive).
    #[inline]
    fn fastmem_protect_mem1_page(&self, _phys_page_4k: usize, _read_only: bool) {}

    /// Immutable view of the 16 KiB Locked L1 Data Cache backing store when
    /// mapped into the active hardware fastmem arena (`None` when stored in `Gekko`).
    #[inline]
    fn fastmem_locked_l1(&self) -> Option<&[u8]> {
        None
    }

    /// Mutable view of the 16 KiB Locked L1 Data Cache backing store when
    /// mapped into the active hardware fastmem arena (`None` when stored in `Gekko`).
    #[inline]
    fn fastmem_locked_l1_mut(&mut self) -> Option<&mut [u8]> {
        None
    }

    /// Sets access permission on the `0xE000_0000` Locked L1 Data Cache arena
    /// alias (`read_write = true` when `HID2.LCE == 1` and DBAT maps `0xE000_0000`
    /// 1:1; `false` marks the alias inaccessible so accesses trap).
    #[inline]
    fn fastmem_protect_locked_l1(&self, _read_write: bool) {}
}

/// Memory DMA interface used by DI, DSP, EXI, SI, and GX to transfer blocks
/// between MEM1 and ARAM.
pub trait DmaMemory {
    /// Reads bytes from physical MEM1 offset `addr` into `dst`.
    fn read_mem1(&self, addr: u32, dst: &mut [u8]);
    /// Writes bytes from `src` to physical MEM1 offset `addr`.
    fn write_mem1(&mut self, addr: u32, src: &[u8]);
    /// Reads bytes from ARAM offset `addr` into `dst`.
    fn read_aram(&self, addr: u32, dst: &mut [u8]);
    /// Writes bytes from `src` to ARAM offset `addr`.
    fn write_aram(&mut self, addr: u32, src: &[u8]);

    /// Optional direct read-only slice of 16 MiB ARAM for zero-vtable DSP
    /// accelerator sample fetches (`None` falls back to [`Self::read_aram`]).
    #[inline]
    fn aram_slice(&self) -> Option<&[u8]> {
        None
    }
}

/// Stereo PCM audio sample sink (interleaved signed 16-bit left/right frames).
pub trait AudioSink {
    /// Pushes one stereo sample pair `(left, right)`.
    fn push_stereo_frame(&mut self, left: i16, right: i16);

    /// Returns the active output sample rate in Hz (`32_000` or `48_000`).
    fn sample_rate(&self) -> u32;
}

/// Interface exposed by the Macronix DSP subsystem (`gc-dsp`) to `gc-bus`.
pub trait DspInterface {
    /// Reads a 16-bit DSP MMIO register at offset `offset` from `0x0C00_5000`.
    fn read_mmio16(&mut self, offset: u16, now: Cycle) -> u16;
    /// Writes a 16-bit DSP MMIO register at offset `offset` from `0x0C00_5000`.
    fn write_mmio16(&mut self, offset: u16, value: u16, now: Cycle, dma: &mut dyn DmaMemory);
    /// Advances the DSP subsystem lazily up to Gekko cycle `to`.
    fn catch_up(&mut self, to: Cycle, dma: &mut dyn DmaMemory);
    /// Returns the earliest Gekko cycle at which the DSP needs service.
    fn next_event(&self) -> Cycle;
    /// Returns true if the DSP is currently asserting `PiIrq::DSP`.
    fn irq_pending(&self) -> bool;
    /// Drains interleaved stereo PCM samples produced by DSP/AI DMA into `out`.
    fn drain_audio(&mut self, out: &mut Vec<i16>);
}

/// Error returned when reading or parsing a GameCube disc image or executable.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DiscError {
    /// Underlying host file or stream I/O failure.
    Io(String),
    /// Requested logical disc byte range exceeds disc length.
    OutOfBounds,
    /// Disc container header, checksum, or compressed block is invalid.
    Corrupt(String),
    /// File is not a supported GameCube disc or executable format.
    UnsupportedFormat(String),
}

impl fmt::Display for DiscError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(msg) => write!(f, "disc I/O error: {msg}"),
            Self::OutOfBounds => f.write_str("disc read out of bounds"),
            Self::Corrupt(msg) => write!(f, "corrupt disc image: {msg}"),
            Self::UnsupportedFormat(msg) => write!(f, "unsupported disc format: {msg}"),
        }
    }
}

impl std::error::Error for DiscError {}

/// Random-access logical GameCube miniDVD reader exposed by `gc-dvd`.
pub trait DiscDrive: Send {
    /// Reads `dst.len()` logical bytes starting at disc byte `offset`.
    ///
    /// # Errors
    /// Returns [`DiscError`] on out-of-bounds, corrupt compressed chunks, or I/O errors.
    fn read_bytes(&mut self, offset: u64, dst: &mut [u8]) -> Result<(), DiscError>;

    /// Total logical disc size in bytes (typically `0x5705_8000` for GC miniDVD).
    fn disc_size(&self) -> u64;

    /// Six-byte GameCube disc Game ID (e.g. `b"GM4E01"`).
    fn game_id(&self) -> [u8; 6];

    /// Disc index (`0` for disc 1, `1` for disc 2).
    fn disc_number(&self) -> u8;

    /// Disc revision byte.
    fn revision(&self) -> u8;
}

/// Rendering backend plug-in trait implemented by `gc-gx` (1x software) and
/// `gc-gx-vk` (threaded Vulkan 1.1+ hardware renderer).
pub trait GxBackend: Send {
    /// Applies updated live render settings (`render_scale`, `fxaa`, `anisotropy`, etc.).
    fn set_config(&mut self, config: GxRenderConfig);

    /// Submits raw GX Command Processor FIFO bytes for parsing and draw emission.
    fn submit_fifo(&mut self, bytes: &[u8]);

    /// Executes an EFB-to-XFB copy to physical MEM1 address `xfb_addr`.
    fn copy_efb_to_xfb(&mut self, xfb_addr: u32, width: u16, height: u16);

    /// Reads the latest presented RGBA8888 frame into `out_rgba`, returning
    /// `(width, height)` in pixels.
    fn readout_rgba(&mut self, out_rgba: &mut Vec<u8>) -> (u32, u32);

    /// Resets renderer state on console reset.
    fn reset(&mut self);
}
