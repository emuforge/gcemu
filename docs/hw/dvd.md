# Optical Disc Containers and Drive Interface (DI)

`crates/gc-dvd` implements read-only GameCube optical disc container readers,
standalone executable loaders, disc filesystem parsing, and the Flipper Drive
Interface (`DI`) hardware controller. The crate enforces `#![forbid(unsafe_code)]`
and targets GameCube hardware exclusively (Wii encrypted partitions and Triforce
arcade mediaboard commands are intentionally omitted).

## Supported Media Formats

| Format | Magic / Detection | Notes |
|---|---|---|
| **RVZ** | `RVZ\x01` at `0x00` | Header 1 & Header 2 SHA-1 verification, Zstd/Bzip2/LZMA/LZMA2/None chunks, 16-slot LRU chunk cache, cached raw/group tables, and lossless Lagged Fibonacci Generator (`j=32, k=521`) RVZ junk-data unpacking (`rvz_packed_size`). |
| **WIA** | `WIA\x01` at `0x00` | Header SHA-1 verification, Purge/Bzip2/LZMA/LZMA2/None chunks (GameCube `disc_type = 1`, zero partitions). |
| **ISO / GCM** | `0xC2339F3D` at `0x1C` | Raw uncompressed GameCube miniDVD images (standard logical size `0x5705_8000` / 1,459,978,240 bytes). |
| **CISO** | `CISO` at `0x00` | 32 KiB header (`0x8000`) with little-endian block size and sparse zero-filled unmapped blocks. |
| **GCZ** | `0xB10BC001` (LE) at `0x00` | Dolphin zlib block-compressed GameCube images (`sub_type = 0`), 8-slot LRU block cache, supporting per-block uncompressed flags (bit 63). |
| **DOL** | Valid 256-byte header | Standalone GameCube executables (7 text sections, 11 data sections, BSS range, entry point, 32-byte alignment). |
| **ELF** | `\x7FELF` (32-bit BE PPC) | Standalone `EM_PPC` executables (devkitPPC homebrew and `gc-hwtests`). |

## Random-Access Disc Streaming and Block Caching

All container readers (`IsoReader`, `CisoReader`, `GczReader`, `RvzReader`),
`DiscImage::open`, and `identify_path` route through
`forge_disc::opened::open_at(path)`, transparently supporting local files,
Android Storage Access Framework (SAF) file/folder descriptors, and remote /
`forge-c` `FilesC` streaming sources (`provide_sources`) without buffering a
1.4 GiB disc image in memory. Direct streaming entry points are also exposed as
`DiscImage::open_stream`, `identify_stream`, `Machine::load_stream`, and
`Machine::swap_disc_stream` for any `Arc<dyn forge_disc::opened::ReadAt>`.

- **Single-open identification:** `DiscImage::open` and `Machine::load_path`
  open the backing source once, probe the 32-byte magic header through the same
  cached stream, and identify via `DiscImage::identify` without re-opening or
  re-decompressing RVZ group tables.
- **Bounded 4 MiB LRU block cache:** `ReadAtSource` caches up to `64` aligned
  `64 KiB` blocks (`4 MiB` ceiling) with LRU eviction.
- **Adaptive sequential read-ahead:** Consecutive block misses ramp coalesced
  `ReadAt::read_at` fetches from `64 KiB` to `128 KiB` to `256 KiB` (clamped to
  EOF and uncached blocks) so sequential DVD DMA reads (Apploader loads, THP
  movies, DTK audio, and RVZ chunk scans) minimize round-trips. Monolithic reads
  larger than `256 KiB` bypass the block cache in one request so they never
  evict hot metadata blocks.
- **Container-level LRU caches:** `RvzReader` keeps parsed raw/group tables in
  memory with a 16-slot LRU decompressed chunk cache, and `GczReader` maintains
  an 8-slot LRU decompressed block cache.

## Disc Layout and Metadata

- **`boot.bin` (`0x0000..0x0440`)**: 6-byte Game ID (4-byte game code + 2-byte maker code), disc number, revision, DTK audio streaming flags, GC magic (`0xC2339F3D`), internal title, main DOL offset (`0x0420`), and FST offset/size (`0x0424`/`0x0428`).
- **`bi2.bin` (`0x0440..0x2440`)**: Simulated memory size (`24 MiB`), region/country code (`0` = NTSC-J, `1` = NTSC-U, `2` = PAL, `4` = NTSC-K), and disc count.
- **Apploader (`0x2440`)**: 32-byte header containing ASCII build date, entry point (`~0x8120_0000`), code size, and trailer size, followed by the executable payload and trailer.
- **FST**: 12-byte big-endian entries (`offset_shift = 0` on GameCube) with root directory count in `entry[0].size`, followed by a NUL-terminated string table.

Canonical identification (`identify_path` / `identify_bytes`) returns the 6-character Game ID, disc number, revision, region, and title for disc images, or the 40-character lowercase SHA-1 hex digest for standalone DOL/ELF binaries.

## Drive Interface (`DI`, `0x0C00_6000` / `0xCC00_6000`)

| Offset | Register | Behavior |
|---|---|---|
| `0x00` | `DI_SR` | `BREAK` (bit 0), `DEINTMASK`/`DEINT` (bits 1..2), `TCINTMASK`/`TCINT` (bits 3..4), `BRKINTMASK`/`BRKINT` (bits 5..6). Status bits are write-1-to-clear. |
| `0x04` | `DI_CVR` | `CVR` lid state (bit 0, read-only), `CVRINTMASK`/`CVRINT` (bits 1..2, W1C). |
| `0x08..0x10` | `DI_CMDBUF0..2` | 12-byte command packet (opcode in `CMDBUF0 >> 24`). |
| `0x14` | `DI_MAR` | Physical MEM1 DMA address masked with `!0xFC00_001F` (32-byte aligned, 24 MiB range). |
| `0x18` | `DI_LENGTH` | DMA transfer length masked with `!0x1F`. |
| `0x1C` | `DI_CR` | `TSTART` (bit 0), `DMA` (bit 1), `RW` (bit 2). Writing `TSTART = 1` dispatches the command. |
| `0x20` | `DI_IMMBUF` | 32-bit immediate result register (used by `RequestError` and `RequestAudioStatus`). |
| `0x24` | `DI_CFG` | Read-only configuration register. |

Supported GameCube DI commands:
- `0x12` Inquiry
- `0xA8` / `0xA9` Read (`sub 0x00` sector DMA read, `sub 0x40` Read Disc ID)
- `0xAB` Seek
- `0xE0` Request Error
- `0xE1` Audio Stream (DTK start/stop)
- `0xE2` Request Audio Status
- `0xE3` Stop Motor (with optional software eject)
- `0xE4` Audio Buffer Config (permitted only in `ReadyNoReadsMade`)
- `0xFF` Debug Unlock

## Timing and Savestates

- **`DiscSpeed::Console`**: Models GameCube 8 cm CAV miniDVD physics (24 mm inner radius to 38 mm outer radius, 0.74 um track pitch, 28.5 rev/s constant angular velocity, 2.10 to 3.325 MiB/s read rate, short/long head seek, rotational latency, and a 1 MiB drive read-ahead buffer transferring at 32 MiB/s).
- **`DiscSpeed::Fast`**: Completes commands after a fixed 1 us (486-cycle) latency so software still observes `TSTART` and interrupt handshakes deterministically.
- **Deferred DMA completion and SMC tracking**: DMA reads (`Inquiry`, `Read`, `ReadDiscID`) stage payload bytes on `TSTART = 1` and commit them to MEM1 only at completion (`catch_up_with_dma`), zeroing `DI_LENGTH` and advancing `DI_MAR` by `DI_LENGTH` (matching Dolphin `DVDInterface::FinishExecutingCommand`). Aborting via `DI_SR.BREAK` discards the staged buffer without modifying MEM1. Completed writes expose the exact `(mar, len)` range via `DiCatchUpResult::completed_dma` and `DvdInterface::take_completed_dma()` so `gc-core` can invalidate JIT code after async DMA lands.
- **Drive reset state**: `DvdInterface::reset()` transitions a mounted disc into `DriveState::DiscIdNotRead` (matching Dolphin `DVDInterface::ResetDrive(spinup=true)`), requiring `ReadDiscID` before normal reads or `AudioBufferConfig`.
- **DTK audio streaming**: `AudioStream` (`0xE1`) schedules deterministic 32-byte ADPCM block callbacks (`283,500` Gekko cycles at 48 kHz or `425,250` cycles at 32 kHz), advancing `dtk_audio_pos`, looping to `next_start`/`next_len` (or stopping on `stop_at_end`), and returning ready 32-byte blocks in `DiCatchUpResult::dtk_blocks` for `Dsp::push_dtk_adpcm_block`.
- **Scheduling**: `DvdInterface` implements `gc_types::Timed` (`next_event` / `catch_up`) on the 486 MHz master clock, verified with `lazy_matches_stepped` for both command completions and DTK streaming.
- **Savestates**: `DvdInterface` implements `forge_state::Stateful` (section `DI00` v1) with a pinned `shape_hash()` test (`0xD3D7_AAC9_31AE_360F`); disc image bytes are never stored inside savestates.
