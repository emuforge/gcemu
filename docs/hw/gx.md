# Flipper GX Graphics Pipeline (`gc-gx`)

The Nintendo GameCube's Flipper ASIC integrates a 162 MHz fixed-function 3D graphics pipeline
(`GX`) composed of five tightly coupled units:

1. **Command Processor (`CP`, `0xCC00_0000`):** Drains the GP FIFO from MEM1 (linked directly to
   the Gekko Write Gather Pipe or decoupled in multi-buffer mode), executes display lists, and
   decodes per-vertex attributes via `VCD` and `VAT 0..7`.
2. **Transform Unit (`XF`):** Skins positions and normals, evaluates up to 8 hardware lights across
   2 color and 2 alpha channels, generates up to 8 texture coordinates (including dual-texgen
   post-transform matrices and Emboss bump mapping), projects to clip space, clips to the 6-plane
   frustum, and culls faces.
3. **Blitting Processor (`BP` / `SU` / `RAS` / `TX` / `TEV`):** Holds 256 24-bit registers,
   1 MiB of on-die Texture Memory (`TMEM`), 8 texture sampling units, 4 indirect texture stages,
   16 TEV color/alpha combiner stages, fog, two-clause alpha testing, and Z-texture depth
   modification.
4. **Pixel Engine (`PE`, `0xCC00_1000`):** Owns the 2 MiB on-die `640x528` Embedded Framebuffer
   (`EFB`), executes early/late Z-compare, blending, logic ops, dithering, 2x2 bounding-box
   tracking, CPU EFB peeks/pokes (`0x0800_0000` / `0xC800_0000`), and `PE_TOKEN` / `PE_FINISH`
   interrupts.
5. **EFB Copy Engine:** Transfers EFB rectangles either to MEM1 External Framebuffers (`XFB` in
   YUV422 `YUYV` with 7-tap vertical filter and gamma) or to block-tiled MEM1 textures (with
   optional 2x2 half-scale downsampling and post-copy EFB clear).

`crates/gc-gx` (`#![forbid(unsafe_code)]`) provides both:
- The shared Flipper GX state machine, CP/PE MMIO handlers, FIFO/display-list parser, vertex
  decoders, and backend-neutral `GxEventSink` frontend (`GxFrontend`).
- The exact 1x reference software renderer (`SoftwareGx` / `SoftwareRenderer`) implementing
  `gc_types::GxBackend` and `forge_state::Stateful`.

## End-to-End Frame Walkthrough

A typical GameCube frame flows through Flipper in the following order:

1. **CPU submission:** Gekko writes GX opcodes and vertex payloads to the 32-byte Write Gather Pipe
   (`0xCC00_8000`). The Processor Interface (`PI`) flushes 32-byte bursts into the MEM1 FIFO ring
   and advances `CP_FIFO_WRITE_POINTER` / `CP_FIFO_RW_DISTANCE` when `GP_LINK_ENABLE` is set.
2. **GP FIFO draining:** When `CP_CTRL.GP_READ_ENABLE` is set, `GxFrontend::process_gp_fifo_to`
   reads contiguous spans from `CP_FIFO_READ_POINTER` up to `CP_FIFO_WRITE_POINTER`,
   `CP_FIFO_BP` (if `BP_ENABLE`), wrap at `CP_FIFO_END`, or 4 KiB per chunk into `FifoBuffer`.
3. **Register and draw dispatch:** `LOAD_CP_REG`, `LOAD_XF_REG`, `LOAD_INDX_A..D`, and
   `LOAD_BP_REG` update `CpState`, `XfState`, and `BpState` (honoring one-shot `BPMEM_BP_MASK`).
   `CALL_DL` executes a 32-byte aligned display list directly from MEM1 (non-nesting per hardware).
   `DRAW_*` (`0x80..=0xBF`) decodes `count` vertices using the selected `VAT` (`opcode & 7`) and
   emits them to the active `GxEventSink`.
4. **Rasterization and shading:** `SoftwareRenderer` transforms each vertex in `XfState`, clips
   primitives against the 6 frustum planes, rasterizes edge equations inside the BP scissor
   rectangle, samples block-tiled textures from MEM1 or TMEM, evaluates 0..4 indirect stages and
   1..16 TEV stages in Flipper integer arithmetic, applies fog, Z-texture, alpha test, Z-compare,
   and blend/logic-op, and writes the `640x528` EFB.
5. **Copy and synchronization:** Writing `BP 0x52` (`TRIGGER_EFB_COPY`) copies the EFB rectangle
   to MEM1 XFB (`copy_to_xfb = 1`) or a block-tiled texture (`copy_to_xfb = 0`) and optionally
   clears the source EFB rectangle. Writing `BP 0x48` (`PE_TOKEN_INT_ID`) or `BP 0x45`
   (`SET_DRAW_DONE` with low byte `0x02`) asserts `PiIrq::PE_TOKEN` / `PiIrq::PE_FINISH` via `PE`
   (deferred slightly in `gc-core` to model Flipper pipeline drain latency).

## 1. Command Processor (`CP`, `0xCC00_0000`) and GP FIFO

### CP MMIO Register Map

GameCube CP physical addresses are masked with `0x03FF_FFFF`, and FIFO pointer/bound low halfwords
enforce 32-byte alignment (`0xFFE0`).

| Offset | Register | Access | Description |
|---|---|---|---|
| `0x00` | `CP_STATUS` | R | Bit 0 `OVERFLOW_HI`, Bit 1 `UNDERFLOW_LO`, Bit 2 `READ_IDLE`, Bit 3 `CMD_IDLE`, Bit 4 `BREAKPOINT` |
| `0x02` | `CP_CTRL` | R/W | Bit 0 `GP_READ_ENABLE`, Bit 1 `BP_ENABLE`, Bit 2 `OVERFLOW_INT_ENABLE`, Bit 3 `UNDERFLOW_INT_ENABLE`, Bit 4 `GP_LINK_ENABLE`, Bit 5 `BP_INT_ENABLE` |
| `0x04` | `CP_CLEAR` | W | Bit 0 `CLEAR_OVERFLOW`, Bit 1 `CLEAR_UNDERFLOW`, Bit 2 `CLEAR_METRICS` |
| `0x06` | `PERF_SELECT` | R/W | CP performance metric selector |
| `0x0A` | `UNK_0A` | R/W | Preserved undocumented register |
| `0x20` / `0x22` | `FIFO_BASE_LO/HI` | R/W | 32-byte aligned MEM1 GP FIFO base address |
| `0x24` / `0x26` | `FIFO_END_LO/HI` | R/W | 32-byte aligned MEM1 GP FIFO inclusive end address |
| `0x28` / `0x2A` | `FIFO_HI_WATERMARK_LO/HI` | R/W | High watermark byte distance threshold |
| `0x2C` / `0x2E` | `FIFO_LO_WATERMARK_LO/HI` | R/W | Low watermark byte distance threshold |
| `0x30` / `0x32` | `FIFO_RW_DIST_LO/HI` | R/W | Unread bytes currently queued in the GP FIFO |
| `0x34` / `0x36` | `FIFO_WRITE_PTR_LO/HI` | R/W | Current GP FIFO write pointer |
| `0x38` / `0x3A` | `FIFO_READ_PTR_LO/HI` | R/W | Current GP FIFO read pointer |
| `0x3C` / `0x3E` | `FIFO_BP_LO/HI` | R/W | GP FIFO breakpoint address |
| `0x64` | `CLKS_PER_VTX_OUT` | R | Hardware metric returning `4` |

- **Live status and IRQ rules:** High/low watermark and breakpoint flags are recomputed as live
  booleans regardless of `GP_LINK_ENABLE`. `READ_IDLE` is `rw_distance == 0 || read_ptr == write_ptr`,
  `CMD_IDLE` is `rw_distance == 0 || breakpoint || !GP_READ_ENABLE`, and `PiIrq::CP` is gated on
  `GP_READ_ENABLE` in `CP_CTRL`.
- **`PI_FIFO_RESET` (`GXAbortFrame`):** `CpState::reset_fifo` resets `CP_CTRL` to `GP_LINK_ENABLE`,
  clears metrics, and resets watermarks (`lo = 0`, `hi = 0x03FF_FFE0`) while preserving `VCD`,
  `VAT 0..7`, array bases/strides, matrix indices, and FIFO pointer registers.

### GP FIFO Opcode Table

| Opcode | Name | Payload | Behavior |
|---|---|---|---|
| `0x00` | `NOP` | 0 bytes | No operation |
| `0x08` | `LOAD_CP_REG` | `u8 addr`, `u32 val` | Writes internal CP register (`0x30`..`0xBF`: matrix index, `VCD_LO/HI`, `VAT_A/B/C 0..7`, array bases `0xA0..0xAF`, array strides `0xB0..0xBF`) |
| `0x10` | `LOAD_XF_REG` | `u16 count_minus_1`, `u16 addr`, `(count) * u32` | Writes contiguous 32-bit words into XF RAM or XF control registers |
| `0x20` | `LOAD_INDX_A` | `u16 idx`, `u16 len_addr` | Loads `((len_addr >> 12) + 1)` words from CP array 12 (`XfA`) into XF `len_addr & 0xFFF` (position matrices) |
| `0x28` | `LOAD_INDX_B` | `u16 idx`, `u16 len_addr` | Loads from CP array 13 (`XfB`) into XF (normal matrices) |
| `0x30` | `LOAD_INDX_C` | `u16 idx`, `u16 len_addr` | Loads from CP array 14 (`XfC`) into XF (post-transform texture matrices) |
| `0x38` | `LOAD_INDX_D` | `u16 idx`, `u16 len_addr` | Loads from CP array 15 (`XfD`) into XF (light objects) |
| `0x40` | `CALL_DL` | `u32 addr`, `u32 size` | Executes a 32-byte aligned display list in MEM1 (`addr & 0x03FF_FFFF`) |
| `0x44` | `UNKNOWN_METRICS` | 0 bytes | 1-byte hardware NOP |
| `0x48` | `INVAL_VERTEX_CACHE` | 0 bytes | Invalidates vertex cache (1-byte command) |
| `0x61` | `LOAD_BP_REG` | `u32 word` | `reg = word >> 24`, `data = word & 0x00FF_FFFF` (masked by one-shot `BP_MASK`) |
| `0x80..=0xBF` | `DRAW_*` | `u16 count`, `count` vertices | Primitive `(opcode >> 3) & 7`, VAT `opcode & 7` |

**Primitive encodings (`(opcode >> 3) & 7`):** `0` `Quads` (`0x80`), `1` `Quads2` (`0x88`),
`2` `Triangles` (`0x90`), `3` `TriangleStrip` (`0x98`), `4` `TriangleFan` (`0xA0`),
`5` `Lines` (`0xA8`), `6` `LineStrip` (`0xB0`), `7` `Points` (`0xB8`).

### Internal CP Registers (`VCD`, `VAT 0..7`, Arrays)

- **`MATIDX_REG_A` (`0x30`) / `MATIDX_REG_B` (`0x31`):** Default per-draw position matrix index
  (bits `5:0` of A) and texture matrix indices `0..7` (6 bits each across A and B).
- **`VCD_LO` (`0x50`) / `VCD_HI` (`0x60`):** Selects each vertex attribute's input mode:
  - Per-vertex matrix indices (`PosMatIdx`, `Tex0..7MatIdx`): 1-bit present (`u8` direct).
  - Position, Normal/NBT, Color0, Color1, TexCoord0..7: 2-bit mode (`0` None, `1` Direct,
    `2` 8-bit Index, `3` 16-bit Index into CP arrays `0..=11`).
- **`VAT_A` (`0x70..0x77`), `VAT_B` (`0x80..0x87`), `VAT_C` (`0x90..0x97`):** Eight vertex format
  tables specifying component counts (`XY`/`XYZ`, `N`/`NBT`, `RGB`/`RGBA`, `S`/`ST`), data types
  (`U8`, `S8`, `U16`, `S16`, `F32`; color formats `RGB565`, `RGB888`, `RGB888x`, `RGBA4444`,
  `RGBA6666`, `RGBA8888`), fixed-point fractional shift (`PosFrac`, `TexFrac` dividing by
  `2^frac`), `ByteDequant`, and `NormalIndex3` (triple-indexed N/B/T lookup).
- **`ARRAY_BASE` (`0xA0..0xAF`) and `ARRAY_STRIDE` (`0xB0..0xBF`):** 16 MEM1 base addresses and
  byte strides (`0..11` vertex attributes, `12..15` `LOAD_INDX_A..D`).
- `CpState` precompiles each `VAT` (`0..7`) into a compact descriptor whenever `VCD`/`VAT`
  registers change or a savestate loads, making `vertex_size()` O(1) and decoding whole batches
  without per-vertex bitfield parsing or float divisions.

## 2. Transform Unit (`XF`)

### XF Memory and Control Register Map

| XF Address | Name | Size / Format | Description |
|---|---|---|---|
| `0x0000..0x00FF` | `POS_MATRICES` | 256 `f32` (64 rows of 4) | Position and regular texture transform matrices (`4x3` / `4x4` indexed by `mat_idx * 4`) |
| `0x0400..0x045F` | `NORMAL_MATRICES` | 96 `f32` (32 rows of 3) | Normal transform matrices (`3x3` indexed by `(pos_mat_idx & 31) * 3`) |
| `0x0500..0x05FF` | `POST_MATRICES` | 256 `f32` (64 rows of 4) | Dual-texgen post-transform matrices (`4x3`) |
| `0x0600..0x067F` | `LIGHTS` | 8 x 16 words | 8 hardware lights: `reserved[3]`, `color (RRGGBBAA)`, `cos_att[3]`, `dist_att[3]`, `pos[3]`, `dir[3]` |
| `0x1005` | `CLIP_DISABLE` | `u32` | Bit 0 disables frustum clipping |
| `0x1008` | `INVTXSPEC` | `u32` | Host input vertex summary (colors, normals, texcoords) |
| `0x1009` | `NUM_CHAN` | `u32` | Number of output color channels (`0..=2`) |
| `0x100A..0x100B` | `AMB_COLOR_0/1` | `u32` (`RRGGBBAA`) | Register ambient color for channels 0 and 1 |
| `0x100C..0x100D` | `MAT_COLOR_0/1` | `u32` (`RRGGBBAA`) | Register material color for channels 0 and 1 |
| `0x100E..0x100F` | `COLOR_CHAN_0/1` | `u32` | RGB lighting control (mat/amb source, enable, light mask bits `[5:2]` + `[14:11]`, diffuse, attn) |
| `0x1010..0x1011` | `ALPHA_CHAN_0/1` | `u32` | Alpha lighting control (identical bit layout to `COLOR_CHAN`) |
| `0x1012` | `DUAL_TEX` | `u32` | Bit 0 enables dual-texgen post-transform stage |
| `0x1018..0x1019` | `MATRIX_INDEX_A/B` | `u32` | Mirror of CP matrix index registers |
| `0x101A..0x101F` | `VIEWPORT` | 6 `f32` | `wd`, `ht` (normally negative on GC), `z_range`, `x_orig` (+342 bias), `y_orig` (+342 bias), `far_z` |
| `0x1020..0x1026` | `PROJECTION` | 6 `f32` + `u32 ortho` | Perspective (`w = -mv_z`) or orthographic (`w = 1.0`) 6-parameter projection |
| `0x103F` | `NUM_TEX_GENS` | `u32` | Active texture coordinate outputs (`0..=8`) |
| `0x1040..0x1047` | `TEX_MTX_INFO 0..7` | `u32` | Texgen projection (`ST`/`STQ`), input form (`AB11`/`ABC1`), type (`Regular`/`EmbossMap`/`Color0`/`Color1`), source row, emboss source/light |
| `0x1050..0x1057` | `POST_MTX_INFO 0..7` | `u32` | Post-matrix index `[5:0]` and normalize bit `[8]` |

### Hardware Lighting and Texgen Math

- **2-Channel 8-Light Evaluation:** Each color/alpha channel independently picks material and
  ambient colors from either vertex attributes or XF registers. When lighting is enabled, each
  enabled light in the 8-bit mask contributes according to:
  - `DiffuseFunc`: `None` (`1.0`), `Sign` (`dot(N, L)`), or `Clamp` (`max(0.0, dot(N, L))`).
  - `AttenuationFunc`: `None`, `Spec` (specular half-angle cosine + distance attenuation), `Dir`
    (directional cosine + distance), or `Spot` (positional spotlight with `cos_att` and `dist_att`
    polynomials).
  - Final modulation uses Flipper's exact integer formula `(mat * (light + (light >> 7))) >> 8`
    (clamped to `0..=255`).
- **Texture Coordinate Generation:**
  - `Regular`: Transforms selected input (`Pos`, `Normal`, `Colors`, `BinormalT`, `BinormalB`, or
    `Tex0..7`, padded via `AB11` or `ABC1`) by the `TexMatIdx` `4x2` or `4x3` matrix. When
    `DUAL_TEX` is enabled, optionally normalizes and multiplies by the `POST_MTX_INFO` `4x3`
    post-matrix (identity post-matrices are detected and skipped).
  - `EmbossMap`: Offsets the source texcoord by projecting the selected light vector onto the
    transformed tangent and binormal vectors.
  - `Color0` / `Color1`: Routes lit vertex color channel 0 or 1 directly into `(s, t, 1.0)`.
  - Preserves Flipper `q == 0` handling and applies BP `SU_SSIZE` / `SU_TSIZE` scale factors.
- **Projection, Clipping, and Culling:**
  - Flipper clip space uses `-w <= x, y <= w` and `-w <= z <= 0`.
  - When `CLIP_DISABLE[0] == 0`, triangles and lines are clipped against all 6 frustum planes using
    Sutherland-Hodgman clipping.
  - Face culling (`GENMODE[15:14]`: `0` None, `1` Front, `2` Back, `3` All) accounts for the sign
    of `viewport.ht` (which is normally negative on GameCube).

## 3. Blitting Processor (`BP`), `TMEM`, Textures, and 16-Stage `TEV`

### Key BP Register Map (`0x00..=0xFE`)

Every BP register is 24 bits wide. Writing `BP 0xFE` (`BP_MASK`) sets a one-shot 24-bit write mask
applied to the immediately following BP write and automatically reset to `0x00FF_FFFF` afterward.

| BP Reg | Name | Key Fields |
|---|---|---|
| `0x00` | `GENMODE` | `[3:0]` `num_tex_gens`, `[6:4]` `num_col_chans`, `[13:10]` `num_tev_stages - 1`, `[15:14]` `cull_mode`, `[18:16]` `num_ind_stages`, `[19]` `zfreeze` |
| `0x06..0x0E` | `IND_MTXA/B/C 0..2` | 3 indirect `2x3` signed 11-bit matrices + shared scale exponent `2^(scale - 17)` |
| `0x0F` | `IND_IMASK` | Indirect texture unit mask |
| `0x10..0x1F` | `IND_CMD 0..15` | Per-TEV-stage indirect stage select, format (`8`/`5`/`4`/`3`-bit), bias (`S`/`T`/`U`), bump alpha channel, matrix ID, S/T wrap, `add_prev`, `utc_lod` |
| `0x20..0x21` | `SCISSOR_TL/BR` | Clipping scissor box (hardware offset by `342`) |
| `0x22` | `LINE_PT_WIDTH` | Line width `[7:0]` and point size `[15:8]` in 1/6-pixel units |
| `0x25..0x26` | `RAS1_SS0/1` | Indirect texture coordinate S/T shift dividers (`1 / 2^shift`) for indirect stages `0..3` |
| `0x27` | `IREF` | `(texmap, texcoord)` bindings for indirect stages `0..3` |
| `0x28..0x2F` | `TREF 0..7` | Two TEV stages per register: `texmap[2:0]`, `texcoord[5:3]`, `tex_enable[6]`, `color_chan[9:7]` |
| `0x30..0x3F` | `SU_SSIZE/TSIZE 0..7` | Texcoord scale, cylindrical wrap, and line/point coordinate flags |
| `0x40` | `ZMODE` | `[0]` `test_enable`, `[3:1]` compare func (`Never..Always`), `[4]` `update_enable` |
| `0x41` | `BLENDMODE` | `[0]` `blend_enable`, `[1]` `logic_op_enable`, `[2]` `dither`, `[3]` `color_update`, `[4]` `alpha_update`, `[7:5]` `dst_factor`, `[10:8]` `src_factor`, `[11]` `subtract`, `[15:12]` `logic_mode` |
| `0x42` | `CONSTANT_ALPHA` | `[7:0]` constant destination alpha byte, `[8]` enable |
| `0x43` | `ZCONTROL` | `[2:0]` pixel format (`0` `RGB8_Z24`, `1` `RGBA6_Z24`, `2` `RGB565_Z16`, `3` `Z24`), `[5:3]` Z-compression format, `[6]` `early_z` (`zcomp_before_tex`) |
| `0x44` | `FIELDMASK` | Odd/even scanline write masks |
| `0x45` | `SET_DRAW_DONE` | Low byte `0x02` signals `PE_FINISH` |
| `0x47` / `0x48` | `PE_TOKEN_ID` / `PE_TOKEN_INT_ID` | Updates `PE_TOKEN`; `0x48` also asserts `PiIrq::PE_TOKEN` |
| `0x49..0x54` | `EFB_TL..COPY_FILTER_1` | EFB copy source rect, MEM1 dest address/stride (`>> 5`), Y-scale, clear AR/GB/Z, trigger (`0x52`), 7-tap vertical filter |
| `0x55..0x56` | `CLEAR_BBOX_1/2` | Resets `PE_BBOX` left/right and top/bottom and arms `bbox_active` |
| `0x59` | `SCISSOR_OFFSET` | Subtracted from viewport and scissor coordinates (`x*2`, `y*2`) |
| `0x60..0x66` | `PRELOAD_*`, `LOAD_TLUT_*`, `TEX_INVALIDATE` | Direct TMEM even/odd bank preload, TLUT DMA into TMEM, and texture cache invalidation |
| `0x80..0xBF` | `TX_SETMODE0/1`, `TX_SETIMAGE0..3`, `TX_SETTLUT` | Per-unit (0..3 at `0x80..0x9F`, 4..7 at `0xA0..0xBF`) wrap, filter, LOD, dimensions, format, MEM1/TMEM address, and TLUT binding |
| `0xC0..0xDF` | `TEV_COLOR_ENV` / `TEV_ALPHA_ENV 0..15` | Per-stage combiner inputs `(a, b, c, d)`, `bias`, `op`, `clamp`, `scale`, `dest`, and swap table indices |
| `0xE0..0xE7` | `TEV_COLOR_RA/BG 0..3` | Signed 11-bit `TEV_REGISTER 0..3` (bit 23 = `0`) or 8-bit `KONST 0..3` (bit 23 = `1`) |
| `0xE8..0xF2` | `FOG_RANGE..FOG_COLOR` | 10-entry range adjustment table, `FOG_A`, `FOG_B_MAG`, `FOG_B_EXP`, `FOG_C`, projection (`ortho`/`persp`), curve (`Lin`/`Exp`/`Exp2`/`BackExp`/`BackExp2`), RGB color |
| `0xF3` | `ALPHA_COMPARE` | `ref0[7:0]`, `ref1[15:8]`, `comp0[18:16]`, `comp1[21:19]`, `logic[23:22]` (`AND`/`OR`/`XOR`/`XNOR`) |
| `0xF4..0xF5` | `ZTEX_1/2` | 24-bit Z-texture bias (`0xF4`); format (`U8`/`U16`/`U24`) and op (`Disable`/`Add`/`Replace`) (`0xF5`) |
| `0xF6..0xFD` | `TEV_KSEL 0..7` | 4 RGBA channel swap tables (bits `[3:0]`) and per-stage color/alpha `KONST` selectors (`kc`, `ka`) |

### `TMEM` and Block-Tiled Texture Formats

Flipper's 1 MiB on-die `TMEM` is organized in 32-byte cache lines split into even and odd banks
(used by `RGBA8` split AR/GB preloads and TLUT palette tables loaded via `LOAD_TLUT_0/1`). All
GameCube texture formats are decoded block-by-block in `texture.rs`:

| Code | Format | Block Size | Bytes/Block | Layout / Notes |
|---|---|---|---|---|
| `0x0` | `I4` | `8x8` | 32 | 4-bit intensity expanded to 8-bit (`(v << 4) \| v`), `R=G=B=A=I` |
| `0x1` | `I8` | `8x4` | 32 | 8-bit intensity, `R=G=B=A=I` |
| `0x2` | `IA4` | `8x4` | 32 | High nibble alpha, low nibble intensity (4->8 bit expansion) |
| `0x3` | `IA8` | `4x4` | 32 | `[A8, I8]` big-endian pair |
| `0x4` | `RGB565` | `4x4` | 32 | 16-bit big-endian `5:6:5`, alpha `0xFF` |
| `0x5` | `RGB5A3` | `4x4` | 32 | Bit 15 = `1`: opaque `RGB555`; Bit 15 = `0`: `A3RGB444` |
| `0x6` | `RGBA8` | `4x4` | 64 | Split 32-byte `AR` cache line + 32-byte `GB` cache line (supports separate TMEM even/odd preloads) |
| `0x8` | `C4` | `8x8` | 32 | 4-bit index into `IA8` / `RGB565` / `RGB5A3` TLUT in TMEM |
| `0x9` | `C8` | `8x4` | 32 | 8-bit index into TMEM TLUT |
| `0xA` | `C14X2` | `4x4` | 32 | 14-bit index (`word & 0x3FFF`) into TMEM TLUT |
| `0xE` | `CMPR` | `8x8` | 32 | Four `4x4` GameCube DXT1 sub-blocks using exact `3/8`-`5/8` RGB565 interpolation (`c0 > c1`) or midpoint + transparent `0` (`c0 <= c1`) |

Texture sampling supports `Clamp`, `Repeat`, and `Mirror` wrap modes independently on S and T,
nearest/bilinear filtering, and mipmap LOD selection.

### 16-Stage `TEV`, Indirect Texturing, Alpha Test, Z-Texture, and Fog

- **4 Indirect Texture Stages (`IREF`, `RAS1_SS0/1`, `IND_MTX 0..2`, `IND_CMD 0..15`):** Samples
  up to 4 indirect maps, unpacks `8`/`5`/`4`/`3`-bit `(S, T, U)` offsets with optional bias and
  `AlphaBump` extraction (channels 5/6), multiplies by the selected signed 11-bit `2x3` matrix
  scaled by `2^(scale - 17)`, wraps base coordinates (`256`, `128`, `64`, `32`, `16`, `0`), and
  accumulates into the regular TEV stage coordinates (`add_prev`).
- **TEV Combiner Equation (per stage `0..num_tev_stages`):**
  - Regular mode (`bias != 3`):
    `out = scale * (d + op_sign * (a * (256 - c) + b * c + rounding) >> 8 + bias_val)`
    where `a, b, c` are masked to unsigned 8-bit (`& 0xFF`) matching Flipper hardware, `d` retains
    signed 11-bit (`-1024..=1023`) precision, `bias_val` is `0`, `+128`, or `-128`, `scale` is
    `1`, `2`, `4`, or `0.5`, and output is clamped to `[0, 255]` (`clamp = 1`) or `[-1024, 1023]`
    (`clamp = 0`).
  - Compare mode (`bias == 3`): Compares `a` and `b` using `R8`, `GR16`, `BGR24`, or per-channel
    `RGB8`/`A8` (`>` or `==`), selecting `d + c` on true or `d` on false.
  - `KONST` selectors `0..7` evaluate exact Flipper fractions (`1`, `7/8`, `6/8`, `5/8`, `4/8`,
    `3/8`, `2/8`, `1/8`, i.e., `255, 223, 191, 159, 128, 96, 64, 32` in 8-bit); `12..31` select
    `KONST 0..3` RGB/RRR/GGG/BBB/AAA channels.
  - Rasterized color and texture samples pass through the stage's selected 4-channel swap tables
    (`TEV_KSEL 0..7`).
- **Alpha Test (`ALPHA_COMPARE`), Z-Texture (`ZTEX_1/2`), and Fog (`FOG_*`):**
  - Two-clause alpha comparison (`comp0`, `comp1` combined by `AND`/`OR`/`XOR`/`XNOR`) discards
    failing fragments before color/depth writes.
  - Z-texture unpacks the final stage's texture sample (`U8`/`U16`/`U24`) + `ZTEX_1` bias to
    replace or add to fragment 24-bit Z (forcing late-Z evaluation).
  - Fog computes perspective (`A / (B_mag / 2^B_exp - z) - C`) or orthographic (`A * z - C`)
    distance with optional 10-entry horizontal range table adjustment across all 5 Flipper curves
    (`Lin`, `Exp`, `Exp2`, `BackExp`, `BackExp2`) and blends the final TEV output toward
    `FOG_COLOR`.

## 4. Pixel Engine (`PE`, `0xCC00_1000`) and `640x528` `EFB`

### PE MMIO Register Map

| Offset | Register | Access | Description |
|---|---|---|---|
| `0x00` | `PE_ZCONF` | R/W | Mirror of BP `ZMODE` |
| `0x02` | `PE_ALPHACONF` | R/W | Mirror of BP `BLENDMODE` |
| `0x04` | `PE_DSTALPHACONF` | R/W | Mirror of BP `CONSTANT_ALPHA` |
| `0x06` | `PE_ALPHAMODE` | R/W | Mirror of BP `ALPHA_COMPARE` |
| `0x08` | `PE_ALPHAREAD` | R/W | EFB CPU peek alpha mode: `0` -> `0x00`, `1` -> `0xFF`, `2/3` -> real EFB alpha |
| `0x0A` | `PE_CTRL` | R/W | Bit 0 `TOKEN_ENABLE`, Bit 1 `FINISH_ENABLE`, Bit 2 W1C `TOKEN_CLEAR`, Bit 3 W1C `FINISH_CLEAR` |
| `0x0E` | `PE_TOKEN` | R | Last token value written via `BP 0x47`/`0x48` |
| `0x10..0x16` | `PE_BBOX_LEFT/RIGHT/TOP/BOTTOM` | R | 2x2 quad bounding box (reading clears `bbox_active` as on hardware) |
| `0x18..0x2E` | `PE_PERF_*` | R | Early-Z in/out, late-Z in/out, blend in, and EFB copy clock counters |

### EFB Storage, Blending, CPU Peeks, and Copies

- **EFB Formats (`ZCONTROL[2:0]`):** Pre-allocated `640x528` (`337,920` pixels) color and 24-bit
  depth planes supporting:
  - `RGB8_Z24` (`0`): 8-bit RGB, no stored alpha (reads as `0xFF`), 24-bit Z.
  - `RGBA6_Z24` (`1`): 6-bit RGBA with 2x2 Bayer dithering when `BLENDMODE.dither` is set, 24-bit Z.
  - `RGB565_Z16` (`2`): 5:6:5 RGB with `ZLINEAR`/`ZNEAR`/`ZMID`/`ZFAR` 16-bit floating-point Z
    compression.
  - `Z24` (`3`): Depth-only mode.
- **CPU EFB Access (`0x0800_0000` / `0xC800_0000`):** Color plane (`addr & 0x0040_0000 == 0`) and
  Z24 depth plane (`addr & 0x0040_0000 != 0`) direct pixel reads/writes honoring `PE_ALPHAREAD`
  and the active EFB pixel format.
- **EFB-to-XFB Copy (`BP 0x52`, bit 14 = `1`):** Applies the 7-tap vertical copy filter
  (`COPY_FILTER_0/1`), hardware gamma (`1.0`/`1.7`/`2.2`), BT.601 RGB-to-YUV444 conversion,
  1/4-1/2-1/4 horizontal chroma downsampling into `YUYV` (YUV422) written to MEM1 at `EFB_ADDR << 5`
  with stride `EFB_STRIDE << 5`, optional vertical `COPY_Y_SCALE` scaling, and optional post-copy
  EFB clear (`bit 11 = 1`) using `CLEAR_AR`/`CLEAR_GB`/`CLEAR_Z`.
- **EFB-to-Texture Copy (`BP 0x52`, bit 14 = `0`):** Encodes color or depth rectangles into
  block-tiled MEM1 formats (`R4`, `R8`, `RA4`, `RA8`, `RGB565`, `RGB5A3`, `RGBA8`, `A8`, `G8`,
  `B8`, `RG8`, `GB8`), optional BT.601 `intensity_yuv` conversion, and 2x2 box-filter `half_scale`
  downsampling.

## 5. Backend Hook for Hardware Renderers (`GxEventSink`)

`GxFrontend::submit_fifo_to` and `GxFrontend::process_gp_fifo_to` emit zero-allocation draw,
copy, TMEM/TLUT, and PE sync events to any `impl GxEventSink`:

- `needs_cpu_xf_transform()` defaults to `true` (`SoftwareRenderer`), transforming vertices on CPU
  via `XfState::transform_vertex` and calling `on_draw`. Hardware backends (`gc-gx-vk`) override
  this to `false`, skipping CPU XF transform and `InputVertex` staging completely and receiving
  zero-copy raw byte slices in `on_draw_raw`, where `CpState::decode_vertices_raw_slice` decodes
  directly into 64-byte `RawGpuVertex` records via precompiled fixed-offset decoders (spilling
  optional `NBT` tangent/binormal and `tex2..7` attributes into a side `uvec4` pool only when
  `vat_needs_ext` is true).
- `needs_cpu_efb_clear()` defaults to `false` so GPU backends skip redundant CPU `640x528` EFB
  buffer clears while `SoftwareRenderer` overrides it to `true`.
- `BpState` and `XfState` maintain non-serialized monotonic generation counters (`generation`,
  `tex_coord_gen`, `pos_mtx_gen`, `norm_mtx_gen`, `post_mtx_gen`, `lights_gen`, `regs_gen`,
  `viewport_gen`) so GPU backends detect dirty blocks and coalesce consecutive draws in O(1) time
  without altering savestate layout.

## 6. Savestate Layout

`SoftwareGx` implements `forge_state::Stateful` across six versioned sections (also shared
identically by `ActiveGx::Vulkan` so savestates are 100% portable between Software and Vulkan):

| Section | Version | Contents |
|---|---|---|
| `GXCP` | 1 | CP MMIO registers, FIFO pointers/watermarks, `VCD`, `VAT 0..7`, array bases/strides, matrix indices |
| `GXXF` | 1 | Position/normal/post matrix RAM, 8 lights, color/alpha channels, viewport, projection, texgens |
| `GXBP` | 1 | 256 BP registers, `BP_MASK`, 1 MiB `TMEM` |
| `GXPE` | 1 | PE MMIO registers, IRQ latches, `PE_BBOX`, `640x528` EFB color and depth planes |
| `GXFF` | 1 | Partial GP FIFO byte staging buffer |
| `GXXB` | 1 | Latest XFB RGBA readout dimensions and pixel buffer |

The exact layout is pinned by `gx_state_forge_state_roundtrip_and_pinned_shape_hash`
(`0x087F_185A_F64F_6B7B`).

## Known Simplifications and Unemulated Details

- `zfreeze` (`GENMODE[19]`) and 3-sample MSAA (`RGB8_Z24` subpixel sample patterns) are not
  modeled at subpixel granularity in the 1x software rasterizer.
- `PE_PERF_*` counters increment approximate quad counts rather than cycle-exact Flipper clocks.
- `CALL_DL` caps recursion depth at 2 for defensive safety (hardware forbids nested display lists).

## References and Attribution

Flipper register layouts, TEV/indirect math, texture tile formats, BT.601 XFB conversion, and
rasterization behavior are derived from Dolphin Emulator Project's GameCube-only `VideoCommon` and
`VideoBackends/Software` (`GPL-2.0-or-later`, pinned commit `53f2f92c`), including Markus
Trenkwalder's `BSD-3-Clause` frustum clipper reference (see [ATTRIBUTION.md](../../ATTRIBUTION.md)).
Zero Wii/Triforce extensions, per-game hacks, or custom texture paths are included.
