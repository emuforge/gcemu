# Flipper GX Graphics Pipeline (`gc-gx`)

The Nintendo GameCube's Flipper ASIC integrates the full fixed-function 3D graphics pipeline
(`GX`): Command Processor (`CP`), Transform Unit (`XF`), Blitting Processor (`BP` / `SU` / `RAS` /
`TX` / `TEV`), 1 MiB Texture Memory (`TMEM`), and Pixel Engine (`PE`) with a 2 MiB on-die
`640x528` Embedded Framebuffer (`EFB`).

`crates/gc-gx` (`#![forbid(unsafe_code)]`) implements both:
1. The shared Flipper GX state machine, CP/PE MMIO registers, GP FIFO opcode parser, display-list
   executor, VCD/VAT vertex decoder, and backend-neutral [`GxEventSink`] hook (`GxFrontend`).
2. The exact 1x reference software renderer (`SoftwareGx` / `SoftwareRenderer`) implementing
   `gc_types::GxBackend` and `forge_state::Stateful`.

## Hardware Subsystems Emulated

### 1. Command Processor (`CP`, `0xCC00_0000`) and GP FIFO

- **MMIO registers (`cp.rs`):** `CP_STATUS`, `CP_CTRL`, `CP_CLEAR`, `PERF_SELECT`, `UNK_0A`,
  `FIFO_BASE`, `FIFO_END`, `FIFO_HI_WATERMARK`, `FIFO_LO_WATERMARK`, `FIFO_RW_DISTANCE`,
  `FIFO_WRITE_POINTER`, `FIFO_READ_POINTER`, `FIFO_BP`, and `CLKS_PER_VTX_OUT` (`4`).
  GameCube physical address masking (`0x03FF_FFFF`) and 32-byte alignment masking (`0xFFE0`) are
  enforced on writes. High/low watermarks and breakpoint status bits are recomputed as live
  booleans regardless of `GP_LINK_ENABLE`, `READ_IDLE` (`rw_distance == 0 || read_ptr == write_ptr`)
  and `CMD_IDLE` (`rw_distance == 0 || breakpoint || !GP_READ_ENABLE`) are tracked independently,
  and `PiIrq::CP` is gated on `GP_READ_ENABLE` in `CP_CTRL`. `CpState::reset_fifo` implements
  `PI_FIFO_RESET` (`GXAbortFrame`) by resetting `CP_CTRL` to `GP_LINK_ENABLE`, metrics, and
  watermarks (`lo = 0`, `hi = 0x03FF_FFE0`) while preserving `VCD`, `VAT 0..7`, array bases/strides,
  matrix indices, and FIFO pointer registers.
- **GP FIFO opcodes (`fifo.rs`):** Streaming byte reassembly across arbitrary 32-byte Write Gather
  Pipe bursts (`FifoBuffer`) plus MEM1 ring-buffer draining (`process_gp_fifo_to`, batching
  contiguous ring spans up to wrap, breakpoint, or 4 KiB per push):
  - `NOP` (`0x00`), `LOAD_CP_REG` (`0x08`), `LOAD_XF_REG` (`0x10`)
  - `LOAD_INDX_A/B/C/D` (`0x20`, `0x28`, `0x30`, `0x38`) indexed XF loads from MEM1
  - `CALL_DL` (`0x40`) 32-byte aligned display lists from MEM1 (non-nesting per hardware)
  - `UNKNOWN_METRICS` (`0x44`), `INVAL_VERTEX_CACHE` (`0x48`), `LOAD_BP_REG` (`0x61`)
  - `DRAW_*` (`0x80..=0xBF`): `Quads`, `Quads2`, `Triangles`, `TriangleStrip`, `TriangleFan`,
    `Lines`, `LineStrip`, and `Points` across all 8 VATs (`0..=7`).
- **Vertex Attribute Decoding (`VCD` / `VAT 0..7`):** Supports per-vertex matrix indices
  (`PosMatIdx`, `Tex0..7MatIdx`), direct and 8/16-bit indexed positions (`XY`/`XYZ`,
  `U8`/`S8`/`U16`/`S16`/`F32` with `PosFrac` and `ByteDequant`), normals and NTB frames
  (including `NormalIndex3` triple-indexed NTB), color channels 0 and 1 (`RGB565`, `RGB888`,
  `RGB888x`, `RGBA4444`, `RGBA6666`, `RGBA8888`), and up to 8 texture coordinates (`S`/`ST`).
  `CpState` precompiles each `VAT` (`0..7`) into a compact descriptor on `VCD`/`VAT` updates and
  savestate loads so `vertex_size()` is O(1) and `decode_vertices_into()` decodes whole draw
  batches without per-vertex bitfield re-parsing or float divisions.

### 2. Transform Unit (`XF`)

- **Matrix and Light RAM (`xf.rs`):** 256-float position/texture matrix RAM (`0x0000..0x0100`),
  96-float normal matrix RAM (`0x0400..0x0460`), 256-float dual-texgen post-matrix RAM
  (`0x0500..0x0600`), and 8 hardware light objects (`0x0600..0x0680`). `XfState` maintains a
  derived active-path cache (active color/alpha channels, pre-decoded light masks, and texgen
  descriptors including identity dual-texgen post-matrix skipping, rebuilt on register writes and
  savestate loads) so `transform_vertex` skips normal and NTB transforms when neither lighting nor
  Emboss bump mapping requires them and iterates only enabled light bits.
- **Vertex Lighting:** Two independent color and alpha channels supporting vertex vs register
  material/ambient sources, 8-light masks, `DiffuseFunc` (`None`, `Sign`, `Clamp`),
  `AttenuationFunc` (`None`, `Spec`, `Dir`, `Spot`), and Flipper integer scaling
  `(mat * (light + (light >> 7))) >> 8`.
- **Texture Coordinate Generation:** Up to 8 texgens (`Regular` ST/STQ with `AB11`/`ABC1` input
  forms and optional dual-texgen post-matrix with normalization, `EmbossMap`, `Color0`, `Color1`),
  `q == 0` hardware handling, and BP `SU_SSIZE`/`SU_TSIZE` scaling.
- **Clipping and Culling:** Perspective and orthographic projection into Flipper clip space
  (`-w <= x, y <= w`, `-w <= z <= 0`), 6-plane Sutherland-Hodgman triangle and line clipping
  (honoring `CLIP_DISABLE`), viewport transform, and face culling (`None`, `Front`, `Back`, `All`)
  accounting for viewport height sign.

### 3. Blitting Processor (`BP`), Texture Decoding, and 16-Stage `TEV`

- **BP state and `TMEM` (`bp.rs`):** Full 256-register BP bank with `BPMEM_BP_MASK` (`0xFE`)
  one-shot bit masking, 8 texture units, 1 MiB `TMEM`, `BPMEM_LOADTLUT0/1` palette DMA, and
  `BPMEM_PRELOAD_MODE` even/odd tile preloading.
- **Block-tiled Texture Formats (`texture.rs`):** Decodes all GameCube formats (`decode_texture`
  decodes block-by-block with per-sub-block `CMPR` palettes and per-texture `C4`/`C8` TLUT tables):
  `I4` (8x8), `I8` (8x4), `IA4` (8x4), `IA8` (4x4), `RGB565` (4x4), `RGB5A3` (4x4), `RGBA8` (4x4
  split AR+GB), paletted `C4` (8x8), `C8` (8x4), `C14X2` (4x4) with `IA8`/`RGB565`/`RGB5A3` TLUTs
  in TMEM, and `CMPR` (GameCube DXT1 variant with 3/8-5/8 blend and midpoint alpha-0 texels).
  Supports `Clamp`, `Repeat`, and `Mirror` wrap modes, nearest/bilinear filtering, and mipmap LOD
  selection.
- **16-Stage `TEV` (`tev.rs`):** Exact Flipper integer color and alpha combiners (regular and
  compare modes `R8`/`GR16`/`BGR24`/`RGB8`/`A8`, `GT`/`EQ`, bias `0`/`+0.5`/`-0.5`, scale
  `1`/`2`/`4`/`0.5`, 8-bit or signed 11-bit clamping), 4 RGBA swap tables, `TEV_REGISTER 0..3`
  and `KONST 0..3`, 4-stage indirect texturing (`IND_MTX 0..2`, `IND_CMD 0..15`, `AlphaBump`),
  two-clause alpha test, Z-texture (`U8`/`U16`/`U24`, `Add`/`Replace` + bias), and perspective /
  orthographic fog with range adjustment.

### 4. Pixel Engine (`PE`, `0xCC00_1000`) and `640x528` `EFB`

- **EFB storage (`pe.rs`):** Pre-allocated 24-bit color + 24-bit depth planes (`640x528`,
  ~2 MiB) supporting `RGB8_Z24`, `RGBA6_Z24` (with 2x2 Bayer dithering), `RGB565_Z16` (with
  `ZLINEAR`/`ZNEAR`/`ZMID`/`ZFAR` 16-bit depth compression), and `Z24`.
- **Blending and Z-Compare:** Early-Z and late-Z depth compare, alpha blending (`SrcFactor`,
  `DstFactor`, subtract), all 16 bitwise `LogicOp`s, constant destination alpha, bounding-box
  tracking in 2x2 pixel quads (with `PE_BBOX_*` MMIO reads via `read_mmio16_mut` clearing
  `bbox_active` as on hardware), and EFB CPU peek/poke (`0x0800_0000` / `0xC800_0000`, honoring
  `PE_ALPHAREAD`).
- **EFB Copies (`texture.rs`):**
  - **EFB-to-XFB:** 7-tap vertical copy filter, gamma correction (`1.0`/`1.7`/`2.2`), BT.601 RGB to
    YUV444 conversion, 1/4-1/2-1/4 chroma downsampling to `YUYV` (YUV422) written into MEM1 with
    optional vertical Y-scaling and post-copy EFB clear.
  - **EFB-to-Texture:** Block-tiled encoding for color and depth formats (`R4`, `R8`, `RA4`, `RA8`,
    `RGB565`, `RGB5A3`, `RGBA8`, `A8`, `G8`, `B8`, `RG8`, `GB8`), YUV intensity conversion, and
    2x2 box-filter `half_scale` mip downsampling.
- **Interrupts:** `PE_TOKEN` (`BPMEM_PE_TOKEN_INT_ID`) and `PE_FINISH` (`BPMEM_SETDRAWDONE`
  `0x02`) assert `PiIrq::PE_TOKEN` and `PiIrq::PE_FINISH` when enabled in `PE_CTRL`, cleared via
  write-1-to-clear bits in `PE_CTRL`.

## Backend Hook for `gc-gx-vk`

`GxFrontend::submit_fifo_to` and `GxFrontend::process_gp_fifo_to` decode all CP/XF/BP/PE state and
emit zero-allocation [`DrawPacket`], raw vertex streams, [`EfbCopyRequest`], TMEM/TLUT, and PE
synchronization events to any `impl GxEventSink`:

- `GxEventSink::needs_cpu_xf_transform` defaults to `true` (`SoftwareRenderer`), running CPU
  `XfState::transform_vertex` and delivering transformed vertices via `on_draw`. Hardware backends
  such as `gc-gx-vk` override it to `false` so `GxFrontend` skips CPU XF transformation and
  `InputVertex` staging completely, executing `CALL_DL` display lists zero-copy directly from MEM1
  and forwarding raw vertex slices to `on_draw_raw`, where `CpState::decode_vertices_raw_slice`
  decodes directly into pre-allocated slices of compact 64-byte (1-cache-line) `RawGpuVertex`
  records via precomputed fixed-offset specialized decoders (`Index16` and `Index8` positions,
  spilling optional `NBT` tangent/binormal and `tex2..7` attributes into an external `uvec4` pool
  only when `vat_needs_ext` is true) in a single zero-allocation pass.
- `GxEventSink::needs_cpu_efb_clear` defaults to `false` so hardware backends skip redundant
  CPU-side `640x528` EFB clears while `SoftwareRenderer` overrides it to `true`.
- `BpState` and `XfState` maintain non-serialized monotonic generation counters (`generation`,
  `tex_coord_gen`, `pos_mtx_gen`, `norm_mtx_gen`, `post_mtx_gen`, `lights_gen`, `regs_gen`,
  `viewport_gen`) so hardware backends can detect dirty state blocks and coalesce consecutive draw
  calls in O(1) time without affecting the `forge_state` layout.

## Savestate Layout

`SoftwareGx` implements `forge_state::Stateful` across six versioned sections (`GXCPv1`, `GXXFv1`,
`GXBPv1`, `GXPEv1`, `GXFFv1`, `GXXBv1`), saving CP, XF, BP + 1 MiB TMEM, PE + `640x528` EFB
color/depth planes, partial FIFO staging bytes, and the latest XFB RGBA readout. The section layout
is pinned by `gx_state_forge_state_roundtrip_and_pinned_shape_hash` (`0x087F_185A_F64F_6B7B`).

## References and Attribution

Hardware register layouts, TEV/indirect math, texture tile formats, BT.601 XFB conversion, and
rasterization behavior are derived from Dolphin Emulator Project's GameCube-only `VideoCommon` and
`VideoBackends/Software` (`GPL-2.0-or-later`, pinned commit `53f2f92c`), including Markus
Trenkwalder's `BSD-3-Clause` frustum clipper reference (see `ATTRIBUTION.md`). Zero Wii/Triforce
extensions, per-game hacks, or custom texture paths are included.
