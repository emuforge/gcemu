//! Nintendo GameCube Flipper GX frontend (CP/XF/BP/PE/TEV) and exact 1x
//! software renderer (M6).
//!
//! This crate exposes two layers with zero hot-loop heap allocations:
//! - [`GxFrontend`] and [`GxEventSink`]: full Command Processor (CP), GP FIFO
//!   opcode/display-list parser, VCD/VAT vertex decoder, XF/BP/PE register state,
//!   and parsed draw/EFB-copy packet emission for both software and hardware
//!   (`gc-gx-vk`) backends.
//! - [`SoftwareGx`]: exact 1x reference Flipper GX software renderer
//!   implementing [`gc_types::GxBackend`] and [`forge_state::Stateful`].
#![forbid(unsafe_code)]

pub mod bp;
pub mod cp;
pub mod events;
pub mod fifo;
pub mod pe;
pub mod raster;
pub mod tev;
pub mod texture;
pub mod xf;

use forge_state::{StateIo, Stateful};
use gc_types::{GxBackend, GxRenderConfig, IrqLine, PiIrq};

pub use bp::{
    BpSideEffect, BpState, CompareMode, CullMode, IndMtx, PixelFormat, TMEM_SIZE, TexUnit,
};
pub use cp::{ColorFormat, ComponentFormat, CpArray, CpState, InputVertex, Vat, VertexCompFormat};
pub use events::{
    DrawPacket, EfbCopyRequest, GxEventSink, NoopSink, Primitive, RecordedDraw, RecordingSink,
};
pub use fifo::{FifoBuffer, GxFrontend, GxState, opcode};
pub use pe::{AlphaReadMode, EFB_PIXELS, EFB_PLANE_BYTES, PeState, compress_z16};
pub use raster::SoftwareRenderer;
pub use tev::{TevPixelInput, TevPixelOutput, eval_alpha_test, shade_pixel};
pub use texture::{
    EfbCopyFormat, TextureFormat, TlutFormat, XfbScratch, decode_texel, decode_texture,
    decode_xfb_to_rgba, encode_efb_to_texture, encode_efb_to_xfb, sample_texture,
};
pub use xf::{Light, OutputVertex, Projection, TriangleClipper, Viewport, XfState};

/// Exact 1x reference software Flipper GX backend combining [`GxFrontend`]
/// (CP/FIFO/VCD/VAT/XF/BP/PE state) and [`SoftwareRenderer`].
#[derive(Clone, Debug)]
pub struct SoftwareGx {
    config: GxRenderConfig,
    /// Shared Flipper GX frontend state and FIFO command parser.
    pub frontend: GxFrontend,
    /// Exact 1x software rasterizer and EFB/XFB copy engine.
    pub renderer: SoftwareRenderer,
}

impl Default for SoftwareGx {
    fn default() -> Self {
        Self::new(GxRenderConfig::default())
    }
}

impl SoftwareGx {
    /// Creates a new 1x software GX renderer with all EFB, TMEM, vertex, and
    /// XFB staging buffers pre-allocated.
    #[must_use]
    pub fn new(config: GxRenderConfig) -> Self {
        Self { config, frontend: GxFrontend::default(), renderer: SoftwareRenderer::default() }
    }

    /// Returns the currently configured render settings.
    #[must_use]
    pub const fn config(&self) -> GxRenderConfig {
        self.config
    }

    /// Immutable reference to the underlying [`GxState`].
    #[must_use]
    pub const fn gx_state(&self) -> &GxState {
        &self.frontend.state
    }

    /// Mutable reference to the underlying [`GxState`].
    #[must_use]
    pub const fn gx_state_mut(&mut self) -> &mut GxState {
        &mut self.frontend.state
    }

    /// Submits raw GX FIFO bytes with full access to 24 MiB MEM1 for `CALL_DL`,
    /// indexed vertices, indexed XF loads, TLUT/TMEM loads, texture fetches, and
    /// EFB-to-XFB / EFB-to-Texture writes.
    pub fn submit_fifo_with_mem(&mut self, bytes: &[u8], mem1: &mut [u8]) {
        self.frontend.submit_fifo_to(bytes, mem1, &mut self.renderer);
    }

    /// Drains the MEM1 GP FIFO ring buffer (`CPReadPointer` -> `CPWritePointer` /
    /// `CPBreakpoint`) into the software renderer.
    pub fn process_gp_fifo(&mut self, mem1: &mut [u8]) {
        self.frontend.process_gp_fifo_to(mem1, &mut self.renderer);
    }

    /// Reads a 16-bit CP MMIO register at offset `offset` from `0x0C00_0000`.
    #[must_use]
    pub fn read_cp_mmio16(&self, offset: u16) -> u16 {
        self.frontend.state.cp.read_mmio16(offset)
    }

    /// Writes a 16-bit CP MMIO register at offset `offset` from `0x0C00_0000`.
    pub fn write_cp_mmio16(&mut self, offset: u16, value: u16) {
        self.frontend.state.cp.write_mmio16(offset, value);
    }

    /// Reads a 16-bit PE MMIO register at offset `offset` from `0x0C00_1000` (side-effect-free).
    #[must_use]
    pub fn read_pe_mmio16(&self, offset: u16) -> u16 {
        self.frontend.state.pe.read_mmio16(offset)
    }

    /// Reads a 16-bit PE MMIO register at offset `offset` from `0x0C00_1000`,
    /// clearing `bbox_active` when reading any `PE_BBOX_*` register.
    #[must_use]
    pub fn read_pe_mmio16_mut(&mut self, offset: u16) -> u16 {
        self.frontend.state.pe.read_mmio16_mut(offset)
    }

    /// Writes a 16-bit PE MMIO register at offset `offset` from `0x0C00_1000`.
    pub fn write_pe_mmio16(&mut self, offset: u16, value: u16) {
        self.frontend.state.pe.write_mmio16(offset, value);
    }

    /// Performs a 32-bit EFB CPU peek from physical/uncached address `addr`.
    #[must_use]
    pub fn read_efb32(&self, addr: u32) -> u32 {
        self.frontend.state.pe.read_efb32(addr, &self.frontend.state.bp)
    }

    /// Performs a 32-bit EFB CPU poke to physical/uncached address `addr`.
    pub fn write_efb32(&mut self, addr: u32, value: u32) {
        self.frontend.state.pe.write_efb32(addr, value, &self.frontend.state.bp);
    }

    /// Returns the currently asserted PI interrupt bitmask (`CP`, `PE_TOKEN`, `PE_FINISH`).
    #[must_use]
    pub const fn irq_mask(&self) -> u32 {
        self.frontend.state.irq_mask()
    }

    /// Synchronizes `PiIrq::CP`, `PiIrq::PE_TOKEN`, and `PiIrq::PE_FINISH` onto `irq_line`.
    pub fn sync_irqs(&self, irq_line: &mut dyn IrqLine) {
        let mask = self.irq_mask();
        irq_line.set_irq(PiIrq::CP, (mask & PiIrq::CP) != 0);
        irq_line.set_irq(PiIrq::PE_TOKEN, (mask & PiIrq::PE_TOKEN) != 0);
        irq_line.set_irq(PiIrq::PE_FINISH, (mask & PiIrq::PE_FINISH) != 0);
    }
}

impl Stateful for SoftwareGx {
    fn state(&mut self, io: &mut StateIo) {
        self.frontend.state(io);
        io.section(*b"GXXB", 1, |io, _| {
            self.renderer.last_width.state(io);
            self.renderer.last_height.state(io);
            io.blob(&mut self.renderer.last_xfb_rgba);
        });
    }
}

impl GxBackend for SoftwareGx {
    fn set_config(&mut self, config: GxRenderConfig) {
        self.config = config;
    }

    fn submit_fifo(&mut self, bytes: &[u8]) {
        self.frontend.submit_fifo_to(bytes, &mut [], &mut self.renderer);
    }

    fn copy_efb_to_xfb(&mut self, _xfb_addr: u32, width: u16, height: u16) {
        if width > 0 && height > 0 {
            self.renderer.copy_efb_snapshot(
                &self.frontend.state.pe,
                &self.frontend.state.bp,
                width,
                height,
            );
        }
    }

    fn readout_rgba(&mut self, out_rgba: &mut Vec<u8>) -> (u32, u32) {
        let len = (self.renderer.last_width as usize) * (self.renderer.last_height as usize) * 4;
        out_rgba.resize(len, 0);
        let copy_len = len.min(self.renderer.last_xfb_rgba.len());
        out_rgba[..copy_len].copy_from_slice(&self.renderer.last_xfb_rgba[..copy_len]);
        (self.renderer.last_width, self.renderer.last_height)
    }

    fn reset(&mut self) {
        self.frontend.reset();
        self.renderer.reset();
    }
}

#[cfg(test)]
mod tests {
    use forge_state::{StateIo, Stateful};
    use gc_types::{GxBackend, GxRenderConfig, PiIrq};

    use super::*;

    fn push_cp(buf: &mut Vec<u8>, sub_cmd: u8, val: u32) {
        buf.push(opcode::LOAD_CP_REG);
        buf.push(sub_cmd);
        buf.extend_from_slice(&val.to_be_bytes());
    }

    fn push_bp(buf: &mut Vec<u8>, reg: u8, val24: u32) {
        buf.push(opcode::LOAD_BP_REG);
        buf.push(reg);
        buf.push(((val24 >> 16) & 0xFF) as u8);
        buf.push(((val24 >> 8) & 0xFF) as u8);
        buf.push((val24 & 0xFF) as u8);
    }

    fn push_xf(buf: &mut Vec<u8>, base_addr: u16, words: &[u32]) {
        buf.push(opcode::LOAD_XF_REG);
        let hdr = (((words.len() as u32) - 1) << 16) | u32::from(base_addr);
        buf.extend_from_slice(&hdr.to_be_bytes());
        for &w in words {
            buf.extend_from_slice(&w.to_be_bytes());
        }
    }

    #[test]
    fn cp_mmio_watermarks_breakpoint_and_irq() {
        let mut gx = SoftwareGx::default();
        gx.write_cp_mmio16(cp::reg::FIFO_BASE_LO, 0x1000);
        gx.write_cp_mmio16(cp::reg::FIFO_BASE_HI, 0x0001);
        gx.write_cp_mmio16(cp::reg::FIFO_END_LO, 0x2000);
        gx.write_cp_mmio16(cp::reg::FIFO_END_HI, 0x0001);
        gx.write_cp_mmio16(cp::reg::FIFO_HI_WATERMARK_LO, 0x0040);
        gx.write_cp_mmio16(cp::reg::FIFO_LO_WATERMARK_LO, 0x0020);
        gx.write_cp_mmio16(cp::reg::FIFO_READ_PTR_LO, 0x1000);
        gx.write_cp_mmio16(cp::reg::FIFO_READ_PTR_HI, 0x0001);
        gx.write_cp_mmio16(cp::reg::FIFO_WRITE_PTR_LO, 0x1000);
        gx.write_cp_mmio16(cp::reg::FIFO_WRITE_PTR_HI, 0x0001);
        gx.write_cp_mmio16(cp::reg::FIFO_BP_LO, 0x1020);
        gx.write_cp_mmio16(cp::reg::FIFO_BP_HI, 0x0001);

        // Enable GP link, overflow IRQ, BP enable, BP IRQ
        gx.write_cp_mmio16(
            cp::reg::CTRL,
            cp::ctrl_bits::GP_READ_ENABLE
                | cp::ctrl_bits::GP_LINK_ENABLE
                | cp::ctrl_bits::OVERFLOW_INT_ENABLE
                | cp::ctrl_bits::BP_ENABLE
                | cp::ctrl_bits::BP_INT_ENABLE,
        );
        assert_eq!(gx.read_cp_mmio16(cp::reg::CLKS_PER_VTX_OUT), 4);

        // Push 3 WGP bursts (96 bytes > 64 hi watermark) -> overflow IRQ
        for _ in 0..3 {
            gx.gx_state_mut().cp.notify_wgp_burst();
        }
        assert_ne!(gx.read_cp_mmio16(cp::reg::STATUS) & cp::status_bits::OVERFLOW_HI, 0);
        assert_eq!(gx.irq_mask() & PiIrq::CP, PiIrq::CP);

        // Clear overflow
        gx.write_cp_mmio16(cp::reg::CLEAR, cp::clear_bits::CLEAR_OVERFLOW);
        assert_eq!(gx.read_cp_mmio16(cp::reg::STATUS) & cp::status_bits::OVERFLOW_HI, 0);

        // Process MEM1 GP FIFO until breakpoint at 0x0001_1020 (consumes 1 burst of 32B then stops)
        let mut mem1 = vec![0u8; 0x20000];
        gx.process_gp_fifo(&mut mem1);
        assert_eq!(gx.gx_state().cp.fifo_read_ptr, 0x0001_1020);
        assert_ne!(gx.read_cp_mmio16(cp::reg::STATUS) & cp::status_bits::BREAKPOINT, 0);
        assert_eq!(gx.irq_mask() & PiIrq::CP, PiIrq::CP);
    }

    #[test]
    fn fifo_opcodes_call_dl_and_vcd_vat_direct_and_indexed_decode() {
        let mut frontend = GxFrontend::default();
        let mut sink = RecordingSink::default();
        let mut mem1 = vec![0u8; 0x4000];

        // Put indexed position (S16 XYZ, frac=4) at 0x1000, stride 6
        let pos_addr = 0x1000usize;
        let coords: [i16; 3] = [16, -32, 48]; // -> (1.0, -2.0, 3.0)
        for (i, &c) in coords.iter().enumerate() {
            mem1[pos_addr + i * 2..pos_addr + i * 2 + 2].copy_from_slice(&c.to_be_bytes());
        }
        // Put indexed Color0 (RGBA4444) at 0x1200, stride 2
        let col_addr = 0x1200usize;
        mem1[col_addr] = 0xF8; // R=0xFF, G=0x88
        mem1[col_addr + 1] = 0x4C; // B=0x44, A=0xCC

        // Build a 32-byte aligned Display List at 0x2000 containing a Points draw of 1 vertex
        let dl_addr = 0x2000usize;
        let mut dl = Vec::new();
        dl.push(opcode::INVAL_VERTEX_CACHE);
        dl.push(0xB8); // GX_DRAW_POINTS, VAT 0
        dl.extend_from_slice(&1u16.to_be_bytes()); // 1 vertex
        dl.push(0u8); // Pos Index8 = 0
        dl.extend_from_slice(&0u16.to_be_bytes()); // Color0 Index16 = 0
        // Direct TexCoord0 (2x F32)
        dl.extend_from_slice(&0.25f32.to_be_bytes());
        dl.extend_from_slice(&0.75f32.to_be_bytes());
        while dl.len() % 32 != 0 {
            dl.push(opcode::NOP);
        }
        mem1[dl_addr..dl_addr + dl.len()].copy_from_slice(&dl);

        // Build main FIFO stream setting CP arrays, VCD, VAT0, and calling DL
        let mut fifo = Vec::new();
        push_cp(&mut fifo, 0xA0, pos_addr as u32); // Position base
        push_cp(&mut fifo, 0xB0, 6); // Position stride
        push_cp(&mut fifo, 0xA2, col_addr as u32); // Color0 base
        push_cp(&mut fifo, 0xB2, 2); // Color0 stride
        // VCD_LO: Pos = Index8 (2 << 9), Color0 = Index16 (3 << 13)
        push_cp(&mut fifo, 0x50, (2 << 9) | (3 << 13));
        // VCD_HI: Tex0 = Direct (1 << 0)
        push_cp(&mut fifo, 0x60, 1);
        // VAT0 g0: Pos XYZ (1) | Short (3 << 1) | frac 4 (4 << 4) | Color0 RGBA4444 (3 << 14) | Tex0 ST (1 << 21) | Float (4 << 22)
        let vat0_g0 = 1 | (3 << 1) | (4 << 4) | (3 << 14) | (1 << 21) | (4 << 22);
        push_cp(&mut fifo, 0x70, vat0_g0);
        // CALL_DL
        fifo.push(opcode::CALL_DL);
        fifo.extend_from_slice(&(dl_addr as u32).to_be_bytes());
        fifo.extend_from_slice(&(dl.len() as u32).to_be_bytes());

        // Submit in awkward 5-byte chunks to verify streaming partial-command reassembly
        for chunk in fifo.chunks(5) {
            frontend.submit_fifo_to(chunk, &mut mem1, &mut sink);
        }

        assert_eq!(frontend.state.vcache_invalidations, 1);
        assert_eq!(sink.draws.len(), 1);
        let draw = &sink.draws[0];
        assert_eq!(draw.primitive, Primitive::Points);
        assert_eq!(draw.vertices.len(), 1);
        let v = &draw.vertices[0];
        assert_eq!(v.position, [1.0, -2.0, 3.0]);
        assert_eq!(v.color[0], [0xFF, 0x88, 0x44, 0xCC]);
        assert_eq!(v.tex_coords[0], [0.25, 0.75]);
    }

    #[test]
    fn texture_swizzle_decode_rgba8_rgb5a3_cmpr_and_c8_tlut() {
        // 1. RGBA8 (4x4 tile = 32B AR + 32B GB)
        let mut rgba8_tile = [0u8; 64];
        // texel (2, 1) -> idx = 1*4 + 2 = 6 -> offset 12
        rgba8_tile[12] = 0xAA; // A
        rgba8_tile[13] = 0x11; // R
        rgba8_tile[32 + 12] = 0x22; // G
        rgba8_tile[32 + 13] = 0x33; // B
        assert_eq!(
            decode_texel(&rgba8_tile, 2, 1, 4, TextureFormat::Rgba8, &[], TlutFormat::Rgb565),
            [0x11, 0x22, 0x33, 0xAA]
        );

        // 2. RGB5A3 (opaque bit=1 and translucent bit=0)
        let mut rgb5a3_tile = [0u8; 32];
        // texel (0,0): opaque pure red = 0x8000 | (31 << 10) = 0xFC00
        rgb5a3_tile[0..2].copy_from_slice(&0xFC00u16.to_be_bytes());
        // texel (1,0): translucent A=4 (0b100 -> 0x92), R=0, G=15 (0xFF), B=0 => 0x40F0
        rgb5a3_tile[2..4].copy_from_slice(&0x40F0u16.to_be_bytes());
        assert_eq!(
            decode_texel(&rgb5a3_tile, 0, 0, 4, TextureFormat::Rgb5A3, &[], TlutFormat::Rgb565),
            [255, 0, 0, 255]
        );
        assert_eq!(
            decode_texel(&rgb5a3_tile, 1, 0, 4, TextureFormat::Rgb5A3, &[], TlutFormat::Rgb565),
            [0, 255, 0, texture::convert_3_to_8(4)]
        );

        // 3. CMPR (8x8 = four 4x4 DXT1 sub-blocks, test both opaque c0>c1 and transparent c0<=c1)
        let mut cmpr_tile = [0u8; 32];
        // Sub-block 0 (0..4, 0..4): c0 = 0xF800 (red), c1 = 0x001F (blue), c0 > c1
        cmpr_tile[0..2].copy_from_slice(&0xF800u16.to_be_bytes());
        cmpr_tile[2..4].copy_from_slice(&0x001Fu16.to_be_bytes());
        // Row 0 indices: px0=0, px1=1, px2=2, px3=3 => 0b00_01_10_11 = 0x1B
        cmpr_tile[4] = 0x1B;
        assert_eq!(
            decode_texel(&cmpr_tile, 0, 0, 8, TextureFormat::Cmpr, &[], TlutFormat::Rgb565),
            [255, 0, 0, 255]
        );
        assert_eq!(
            decode_texel(&cmpr_tile, 1, 0, 8, TextureFormat::Cmpr, &[], TlutFormat::Rgb565),
            [0, 0, 255, 255]
        );
        // Sub-block 1 (4..8, 0..4): c0 = 0x001F <= c1 = 0xF800 -> index 3 is GC midpoint with alpha 0
        cmpr_tile[8..10].copy_from_slice(&0x001Fu16.to_be_bytes());
        cmpr_tile[10..12].copy_from_slice(&0xF800u16.to_be_bytes());
        cmpr_tile[12] = 0xFF; // all index 3
        assert_eq!(
            decode_texel(&cmpr_tile, 4, 0, 8, TextureFormat::Cmpr, &[], TlutFormat::Rgb565),
            [127, 0, 127, 0]
        );

        // 4. C8 + RGB565 TLUT
        let mut c8_tile = [0u8; 32];
        c8_tile[8 + 3] = 5; // texel (3, 1) -> palette index 5
        let mut tlut = [0u8; 512];
        // palette[5] = pure green RGB565 (0x07E0)
        tlut[10..12].copy_from_slice(&0x07E0u16.to_be_bytes());
        assert_eq!(
            decode_texel(&c8_tile, 3, 1, 8, TextureFormat::C8, &tlut, TlutFormat::Rgb565),
            [0, 255, 0, 255]
        );
    }

    #[test]
    fn tev_multi_stage_combiner_konst_and_swap_table() {
        let mut bp = BpState::default();
        let xf = XfState::default();

        // 2 TEV stages: GENMODE numtevstages = 1 (2 stages), numcolchans = 1
        bp.write_reg(bp::reg::GENMODE, (1 << 4) | (1 << 10));
        // Stage 0 & 1 order: ras color = Color0 (0)
        bp.write_reg(bp::reg::TREF, 0);
        // Set KONST 0 = (40, 80, 120, 200) (bit 23 = 1 for Konst)
        bp.write_reg(bp::reg::TEV_COLOR_RA, (1 << 23) | (200 << 12) | 40);
        bp.write_reg(bp::reg::TEV_COLOR_BG, (1 << 23) | (80 << 12) | 120);
        // TEV_KSEL[0]: swap0 R=B(2), G=G(1); stage0 kcsel=K0(12), kasel=K0_A(28); stage1 kcsel=1/2(4)
        bp.write_reg(bp::reg::TEV_KSEL, 2 | (1 << 2) | (12 << 4) | (28 << 9) | (4 << 14));
        // TEV_KSEL[1]: swap0 B=R(0), A=A(3)
        bp.write_reg(bp::reg::TEV_KSEL + 1, 3 << 2);

        // Stage 0 color: dest=Prev(0), clamp=1, d=Konst(14), a=Ras(10), b=Zero(15), c=Zero(15) => Prev = Konst + Ras(swapped R<->B)
        bp.write_reg(bp::reg::TEV_COLOR_ENV, 14 | (15 << 4) | (15 << 8) | (10 << 12) | (1 << 19));
        // Stage 0 alpha: dest=Prev(0), clamp=1, d=Konst(6), a=Zero(7), b=Zero(7), c=Zero(7), rswap=0
        bp.write_reg(
            bp::reg::TEV_ALPHA_ENV,
            (6 << 4) | (7 << 7) | (7 << 10) | (7 << 13) | (1 << 19),
        );

        // Stage 1 color: dest=Prev(0), clamp=1, scale=Divide2(3), d=Prev(0), a=Zero(15), b=Zero(15), c=Zero(15)
        bp.write_reg(
            bp::reg::TEV_COLOR_ENV + 2,
            (15 << 4) | (15 << 8) | (15 << 12) | (1 << 19) | (3 << 20),
        );
        // Stage 1 alpha: pass Prev alpha
        bp.write_reg(bp::reg::TEV_ALPHA_ENV + 2, (7 << 7) | (7 << 10) | (7 << 13) | (1 << 19));

        let mut pix = TevPixelInput::default();
        pix.color[0] = [20, 60, 100, 255]; // After swap0 R<->B -> [100, 60, 20, 255]
        let out = shade_pixel(&bp, &xf, &[], &pix).expect("alpha test passes");
        // Stage 0: [40+100, 80+60, 120+20] = [140, 140, 140], A=200
        // Stage 1: >> 1 => [70, 70, 70], A=200
        assert_eq!(out.rgba, [70, 70, 70, 200]);
    }

    #[test]
    fn xf_directional_lighting_and_ortho_transform() {
        let mut xf = XfState::default();
        let bp = BpState::default();

        // Light 0 at (0, 0, 10) with pure white color (255, 255, 255, 255)
        xf.write_reg(xf::addr::LIGHTS + 3, 0xFFFF_FFFF);
        xf.write_reg(xf::addr::LIGHTS + 10, 0.0f32.to_bits());
        xf.write_reg(xf::addr::LIGHTS + 11, 0.0f32.to_bits());
        xf.write_reg(xf::addr::LIGHTS + 12, 10.0f32.to_bits());

        // Channel 0: mat=reg (0x804020FF), amb=reg (0x10101000), enable lighting, light 0, diffuse=Clamp(2), attn=Dir(2)
        xf.write_reg(xf::addr::NUM_CHAN, 1);
        xf.write_reg(xf::addr::MAT_COLOR_0, 0x8040_20FF);
        xf.write_reg(xf::addr::AMB_COLOR_0, 0x1010_1000);
        xf.write_reg(xf::addr::COLOR_CHAN_0, (1 << 1) | (1 << 2) | (2 << 7) | (2 << 9));
        xf.write_reg(xf::addr::ALPHA_CHAN_0, 0); // mat reg alpha = 255, unlit

        // Normal pointing straight at light (+Z): dot = 1.0 -> light clamped to 255 -> out = mat
        let mut v = InputVertex {
            position: [0.0, 0.0, 0.0],
            normal: [[0.0, 0.0, 1.0], [0.0; 3], [0.0; 3]],
            ..InputVertex::default()
        };
        let out_lit = xf.transform_vertex(&v, &bp);
        assert_eq!(out_lit.color[0], [128.0, 64.0, 32.0, 255.0]);

        // Normal pointing away (-Z): Clamp -> diffuse = 0 -> ambient only (16/255 of mat)
        v.normal[0] = [0.0, 0.0, -1.0];
        let out_amb = xf.transform_vertex(&v, &bp);
        assert_eq!(out_amb.color[0][0], 8.0);
        assert_eq!(out_amb.color[0][1], 4.0);
        assert_eq!(out_amb.color[0][2], 2.0);
        assert_eq!(out_amb.color[0][3], 255.0);
    }

    #[test]
    fn software_triangle_draw_efb_to_xfb_yuv422_and_pe_finish_irq() {
        let mut gx = SoftwareGx::new(GxRenderConfig::default());
        let mut mem1 = vec![0u8; 0x20_0000]; // 2 MiB test MEM1

        // Enable PE_FINISH IRQ in PE_CTRL
        gx.write_pe_mmio16(pe::pe_reg::CTRL, pe::pe_ctrl_bits::FINISH_ENABLE);

        let mut fifo = Vec::new();
        // Configure XF: 1 color channel, vertex color unlit, ortho projection [-1,1]x[-1,1], 640x480 viewport
        push_xf(&mut fifo, xf::addr::NUM_CHAN, &[1]);
        push_xf(&mut fifo, xf::addr::COLOR_CHAN_0, &[1]); // mat=Vertex, unlit
        push_xf(&mut fifo, xf::addr::ALPHA_CHAN_0, &[1]); // mat=Vertex, unlit
        push_xf(
            &mut fifo,
            xf::addr::VIEWPORT,
            &[
                320.0f32.to_bits(),
                (-240.0f32).to_bits(),
                16_777_215.0f32.to_bits(),
                (320.0f32 + 342.0).to_bits(),
                (240.0f32 + 342.0).to_bits(),
                16_777_215.0f32.to_bits(),
            ],
        );
        push_xf(
            &mut fifo,
            xf::addr::PROJECTION,
            &[
                1.0f32.to_bits(),
                0.0f32.to_bits(),
                1.0f32.to_bits(),
                0.0f32.to_bits(),
                1.0f32.to_bits(),
                0.0f32.to_bits(),
                1, // Ortho: clip_z = +1.0 * z + 0.0 -> z = -0.5 is inside Flipper [-1, 0]
            ],
        );

        // Configure BP: 1 color chan, 1 TEV stage, no culling; TEV outputs RasColor directly
        push_bp(&mut fifo, bp::reg::GENMODE, 1 << 4);
        push_bp(&mut fifo, bp::reg::TREF, 0);
        // Color combiner: d=Ras(10), a=Zero(15), b=Zero(15), c=Zero(15), clamp=1
        push_bp(
            &mut fifo,
            bp::reg::TEV_COLOR_ENV,
            10 | (15 << 4) | (15 << 8) | (15 << 12) | (1 << 19),
        );
        // Alpha combiner: d=Ras(5), a=Zero(7), b=Zero(7), c=Zero(7), clamp=1
        push_bp(
            &mut fifo,
            bp::reg::TEV_ALPHA_ENV,
            (5 << 4) | (7 << 7) | (7 << 10) | (7 << 13) | (1 << 19),
        );

        // Configure CP: VCD Pos=Direct, Color0=Direct; VAT0 Pos=XYZ F32, Color0=RGBA8888
        push_cp(&mut fifo, 0x50, (1 << 9) | (1 << 13));
        push_cp(&mut fifo, 0x60, 0);
        push_cp(&mut fifo, 0x70, 1 | (4 << 1) | (5 << 14));

        // Draw a red triangle covering center (320, 240)
        fifo.push(0x90); // GX_DRAW_TRIANGLES, VAT 0
        fifo.extend_from_slice(&3u16.to_be_bytes());
        let verts: [([f32; 3], [u8; 4]); 3] = [
            ([0.0, 0.5, -0.5], [255, 0, 0, 255]),
            ([-0.5, -0.5, -0.5], [255, 0, 0, 255]),
            ([0.5, -0.5, -0.5], [255, 0, 0, 255]),
        ];
        for (p, c) in verts {
            for f in p {
                fifo.extend_from_slice(&f.to_be_bytes());
            }
            fifo.extend_from_slice(&c);
        }

        // Trigger EFB-to-XFB copy of 640x480 to MEM1 0x0001_0000 with clear=1
        push_bp(&mut fifo, bp::reg::EFB_TL, 0);
        push_bp(&mut fifo, bp::reg::EFB_WH, (479 << 10) | 639);
        push_bp(&mut fifo, bp::reg::EFB_ADDR, 0x0001_0000 >> 5);
        push_bp(&mut fifo, bp::reg::EFB_STRIDE, (640 * 2) >> 5);
        push_bp(&mut fifo, bp::reg::COPY_Y_SCALE, 256);
        push_bp(&mut fifo, bp::reg::CLEAR_AR, 0xFF00); // A=255, R=0
        push_bp(&mut fifo, bp::reg::CLEAR_GB, 0x0020); // G=0, B=32
        push_bp(&mut fifo, bp::reg::TRIGGER_EFB_COPY, (1 << 14) | (1 << 11) | 3);

        // Emit PE_FINISH
        push_bp(&mut fifo, bp::reg::SET_DRAW_DONE, 0x02);

        gx.submit_fifo_with_mem(&fifo, &mut mem1);

        // 1. PE_FINISH IRQ asserted
        assert_eq!(gx.irq_mask() & PiIrq::PE_FINISH, PiIrq::PE_FINISH);

        // 2. XFB in MEM1 at center pixel (320, 240) contains BT.601 YUV422 for pure red (Y~82, U~90, V~240)
        let xfb_off = 0x0001_0000 + (240 * 640 + 320) * 2;
        let y0 = mem1[xfb_off];
        let u0 = mem1[xfb_off + 1];
        let v0 = mem1[xfb_off + 3];
        assert!((78..=86).contains(&y0), "unexpected Y for red: {y0}");
        assert!((85..=95).contains(&u0), "unexpected U for red: {u0}");
        assert!((235..=245).contains(&v0), "unexpected V for red: {v0}");

        // 3. Readout RGBA center pixel is strongly red, corner (0,0) is black
        let mut rgba = Vec::new();
        let (w, h) = gx.readout_rgba(&mut rgba);
        assert_eq!((w, h), (640, 480));
        let center_off = (240 * 640 + 320) * 4;
        assert!(rgba[center_off] > 235, "expected red R > 235, got {}", rgba[center_off]);
        assert!(rgba[center_off + 1] < 20, "expected red G < 20, got {}", rgba[center_off + 1]);
        assert!(rgba[center_off + 2] < 20, "expected red B < 20, got {}", rgba[center_off + 2]);
        assert_eq!(&rgba[0..4], &[0, 0, 0, 255]);

        // 4. Because clear=1 was set on EFB copy, EFB pixel (320, 240) was cleared to (0, 0, 32)
        let peeked = gx.read_efb32(0x0800_0000 | (240 << 12) | (320 << 2));
        assert_eq!(peeked & 0x00FF_FFFF, 0x0000_0020);
    }

    #[test]
    fn efb_to_texture_copy_and_half_scale_roundtrip() {
        let mut gx = SoftwareGx::default();
        let mut mem1 = vec![0u8; 0x20000];

        // Poke an 8x8 block in EFB with pure blue (0xFF0000FF)
        for y in 0..8u16 {
            for x in 0..8u16 {
                gx.gx_state_mut().pe.poke_color(x, y, 0xFF00_00FF, PixelFormat::Rgb8Z24);
            }
        }

        // Copy 8x8 EFB to RGBA8 texture at 0x4000 with half_scale=1 -> 4x4 RGBA8 tile (64B)
        let mut fifo = Vec::new();
        push_bp(&mut fifo, bp::reg::EFB_TL, 0);
        push_bp(&mut fifo, bp::reg::EFB_WH, (7 << 10) | 7);
        push_bp(&mut fifo, bp::reg::EFB_ADDR, 0x4000 >> 5);
        push_bp(&mut fifo, bp::reg::EFB_STRIDE, 64 >> 5);
        // RGBA8 format is 0x6 -> rotated raw = 0xC (bits 6:3 = 12) | half_scale (bit 9)
        push_bp(&mut fifo, bp::reg::TRIGGER_EFB_COPY, (12 << 3) | (1 << 9));
        gx.submit_fifo_with_mem(&fifo, &mut mem1);

        let texel = decode_texel(
            &mem1[0x4000..0x4040],
            2,
            2,
            4,
            TextureFormat::Rgba8,
            &[],
            TlutFormat::Rgb565,
        );
        assert_eq!(texel, [0, 0, 255, 255]);
    }

    #[test]
    fn gx_state_forge_state_roundtrip_and_pinned_shape_hash() {
        let mut orig = SoftwareGx::new(GxRenderConfig::default());
        orig.write_cp_mmio16(cp::reg::FIFO_BASE_LO, 0x0400);
        orig.write_pe_mmio16(pe::pe_reg::CTRL, pe::pe_ctrl_bits::TOKEN_ENABLE);
        orig.gx_state_mut().pe.set_token(0xBEEF, true);
        orig.gx_state_mut().pe.poke_color(10, 20, 0xFF12_3456, PixelFormat::Rgb8Z24);
        orig.gx_state_mut().bp.tmem[123] = 0x7A;

        let mut save_io = StateIo::save();
        orig.state(&mut save_io);
        let bytes = save_io.into_bytes();

        let mut loaded = SoftwareGx::new(GxRenderConfig::default());
        let mut load_io = StateIo::load(bytes);
        loaded.state(&mut load_io);
        assert_eq!(load_io.failed(), None);
        assert_eq!(loaded.gx_state().cp, orig.gx_state().cp);
        assert_eq!(loaded.gx_state().xf, orig.gx_state().xf);
        assert_eq!(loaded.gx_state().bp, orig.gx_state().bp);
        assert_eq!(loaded.gx_state().pe, orig.gx_state().pe);
        assert_eq!(loaded.read_pe_mmio16(pe::pe_reg::TOKEN), 0xBEEF);
        assert_eq!(loaded.gx_state().bp.tmem[123], 0x7A);

        let mut probe = StateIo::probe();
        SoftwareGx::default().state(&mut probe);
        assert_eq!(probe.failed(), None);
        // Pin exact section layout hash so accidental savestate drift fails tests.
        assert_eq!(probe.shape_hash(), 0x087F_185A_F64F_6B7B);
    }

    #[test]
    fn all_gc_texture_formats_tlut_load_and_tmem_preload() {
        let mut gx = SoftwareGx::default();
        let mut mem1 = vec![0u8; 0x10000];

        // I4 (8x8 = 32B): pixel (1, 0) = low nibble of byte 0 = 0xA -> 0xAA
        let mut i4 = [0u8; 32];
        i4[0] = 0x5A;
        assert_eq!(
            decode_texel(&i4, 0, 0, 8, TextureFormat::I4, &[], TlutFormat::Ia8),
            [0x55, 0x55, 0x55, 0x55]
        );
        assert_eq!(
            decode_texel(&i4, 1, 0, 8, TextureFormat::I4, &[], TlutFormat::Ia8),
            [0xAA, 0xAA, 0xAA, 0xAA]
        );

        // I8 (8x4 = 32B)
        let mut i8 = [0u8; 32];
        i8[2 * 8 + 5] = 0x77;
        assert_eq!(
            decode_texel(&i8, 5, 2, 8, TextureFormat::I8, &[], TlutFormat::Ia8),
            [0x77, 0x77, 0x77, 0x77]
        );

        // IA4 (8x4 = 32B): high nibble = A, low nibble = I
        let mut ia4 = [0u8; 32];
        ia4[3] = 0xC3;
        assert_eq!(
            decode_texel(&ia4, 3, 0, 8, TextureFormat::Ia4, &[], TlutFormat::Ia8),
            [0x33, 0x33, 0x33, 0xCC]
        );

        // IA8 (4x4 = 32B): [A, I]
        let mut ia8 = [0u8; 32];
        ia8[(4 + 2) * 2] = 0x80;
        ia8[(4 + 2) * 2 + 1] = 0xE1;
        assert_eq!(
            decode_texel(&ia8, 2, 1, 4, TextureFormat::Ia8, &[], TlutFormat::Ia8),
            [0xE1, 0xE1, 0xE1, 0x80]
        );

        // RGB565 (4x4 = 32B): pure blue 0x001F
        let mut rgb565 = [0u8; 32];
        rgb565[0..2].copy_from_slice(&0x001Fu16.to_be_bytes());
        assert_eq!(
            decode_texel(&rgb565, 0, 0, 4, TextureFormat::Rgb565, &[], TlutFormat::Ia8),
            [0, 0, 255, 255]
        );

        // C4 + IA8 TLUT loaded via BPMEM_LOADTLUT0/1 into TMEM
        let tlut_mem_addr = 0x2000usize;
        mem1[tlut_mem_addr + 6] = 0x40; // palette[3] A
        mem1[tlut_mem_addr + 7] = 0x90; // palette[3] I
        let mut fifo = Vec::new();
        push_bp(&mut fifo, bp::reg::LOAD_TLUT_0, (tlut_mem_addr as u32) >> 5);
        // tmem_addr = 2 (byte 0x400), count = 1 line (32B)
        push_bp(&mut fifo, bp::reg::LOAD_TLUT_1, 2 | (1 << 10));
        gx.submit_fifo_with_mem(&fifo, &mut mem1);

        let mut c4 = [0u8; 32];
        c4[0] = 0x30; // pixel (0,0) -> index 3
        let tlut_slice = &gx.gx_state().bp.tmem[0x400..];
        assert_eq!(
            decode_texel(&c4, 0, 0, 8, TextureFormat::C4, tlut_slice, TlutFormat::Ia8),
            [0x90, 0x90, 0x90, 0x40]
        );

        // C14X2 + RGB5A3 TLUT
        let mut c14 = [0u8; 32];
        c14[0..2].copy_from_slice(&0x0102u16.to_be_bytes()); // index 258
        let mut big_tlut = vec![0u8; 1024];
        big_tlut[258 * 2..258 * 2 + 2].copy_from_slice(&0x801Fu16.to_be_bytes()); // opaque blue
        assert_eq!(
            decode_texel(&c14, 0, 0, 4, TextureFormat::C14X2, &big_tlut, TlutFormat::Rgb5A3),
            [0, 0, 255, 255]
        );

        // TMEM manual preload (type 0, 2 lines = 64B from 0x3000 to TMEM line 16)
        mem1[0x3000] = 0xAB;
        mem1[0x303F] = 0xCD;
        fifo.clear();
        push_bp(&mut fifo, bp::reg::PRELOAD_ADDR, 0x3000 >> 5);
        push_bp(&mut fifo, bp::reg::PRELOAD_TMEM_EVEN, 16);
        push_bp(&mut fifo, bp::reg::PRELOAD_MODE, 2);
        gx.submit_fifo_with_mem(&fifo, &mut mem1);
        assert_eq!(gx.gx_state().bp.tmem[16 * 32], 0xAB);
        assert_eq!(gx.gx_state().bp.tmem[16 * 32 + 63], 0xCD);
    }

    #[test]
    fn tev_indirect_texturing_fog_alpha_test_and_ztex() {
        let mut bp = BpState::default();
        let xf = XfState::default();
        let mut mem1 = vec![0u8; 0x4000];

        // Put a 4x4 RGBA8 indirect texture at 0x1000: all texels (R=0, G=0, B=16, A=32)
        for i in 0..16 {
            mem1[0x1000 + i * 2] = 32; // A -> S offset
            mem1[0x1000 + i * 2 + 1] = 0; // R
            mem1[0x1000 + 32 + i * 2] = 0; // G
            mem1[0x1000 + 32 + i * 2 + 1] = 16; // B -> T offset
        }
        // Put a 4x4 RGBA8 regular texture at 0x2000: texel (2, 1) = [10, 20, 30, 200]
        let idx_2_1 = (4 + 2) * 2;
        mem1[0x2000 + idx_2_1] = 200; // A
        mem1[0x2000 + idx_2_1 + 1] = 10; // R
        mem1[0x2000 + 32 + idx_2_1] = 20; // G
        mem1[0x2000 + 32 + idx_2_1 + 1] = 30; // B

        // Configure tex unit 0 (indirect) and tex unit 1 (regular)
        bp.write_reg(0x88, 3 | (3 << 10) | ((TextureFormat::Rgba8 as u32) << 20)); // unit 0 image0 4x4
        bp.write_reg(0x94, 0x1000 >> 5); // unit 0 image3
        bp.write_reg(0x89, 3 | (3 << 10) | ((TextureFormat::Rgba8 as u32) << 20)); // unit 1 image0 4x4
        bp.write_reg(0x95, 0x2000 >> 5); // unit 1 image3

        // GENMODE: 1 texgen, 0 col chans, 1 TEV stage, 1 indirect stage
        bp.write_reg(bp::reg::GENMODE, 1 | (1 << 16));
        // IREF: indirect stage 0 uses texmap 0, texcoord 0
        bp.write_reg(bp::reg::IREF, 0);
        // IND_MTX 0: identity-like scale (ma = 64, md = 64, scale = 17 + 0 => shift = 0):
        // offset_s = (64 * 32) >> 3 = 256 (2.0 texels in S17.7!)
        // offset_t = (64 * 16) >> 3 = 128 (1.0 texel in S17.7!)
        // scale = 17 = 0b10001 -> s0=1 (col0), s1=0 (col1), s2=1 (col2)
        bp.write_reg(bp::reg::IND_MTXA, 64 | (1 << 22));
        bp.write_reg(bp::reg::IND_MTXA + 1, 64 << 11);
        bp.write_reg(bp::reg::IND_MTXA + 2, 1 << 22);
        // IND_CMD[0]: bt=0, fmt=ITF_8(0), matrix_index=Matrix0(1 << 9), matrix_id=Indirect(0)
        bp.write_reg(bp::reg::IND_CMD, 1 << 9);

        // TREF[0]: stage 0 uses texmap=1, texcoord=0, enable=1
        bp.write_reg(bp::reg::TREF, 1 | (1 << 6));
        // TEV stage 0: output TexColor directly
        bp.write_reg(bp::reg::TEV_COLOR_ENV, 8 | (15 << 4) | (15 << 8) | (15 << 12) | (1 << 19));
        bp.write_reg(
            bp::reg::TEV_ALPHA_ENV,
            (4 << 4) | (7 << 7) | (7 << 10) | (7 << 13) | (1 << 19),
        );

        // Z-texture: Replace with U8 (alpha = 200) + bias 0x1000 => Z = 0x10C8
        bp.write_reg(bp::reg::ZTEX_1, 0x1000);
        bp.write_reg(bp::reg::ZTEX_2, 2 << 2); // U8, Replace

        // Alpha test: alpha >= 150 (GEqual = 6) AND Always (7)
        bp.write_reg(bp::reg::ALPHA_COMPARE, 150 | (6 << 16) | (7 << 19));

        let mut pix = TevPixelInput::default();
        pix.uv[0] = [0, 0]; // Indirect shifts (0,0) -> (2.0, 1.0) -> samples texel (2, 1)!
        let out = shade_pixel(&bp, &xf, &mem1, &pix).expect("alpha 200 >= 150 passes");
        assert_eq!(out.rgba, [10, 20, 30, 200]);
        assert_eq!(out.z, 0x10C8);

        // Raise alpha test threshold to 210 -> pixel discarded
        bp.write_reg(bp::reg::ALPHA_COMPARE, 210 | (6 << 16) | (7 << 19));
        assert!(shade_pixel(&bp, &xf, &mem1, &pix).is_none());

        // Restore alpha test and enable Linear Orthographic Fog (A=1.0, C=0.0, fog color = 0xFFFFFF)
        bp.write_reg(bp::reg::ALPHA_COMPARE, (7 << 16) | (7 << 19));
        let f1_20 = (1.0f32.to_bits() >> 12) & 0xF_FFFF;
        bp.write_reg(bp::reg::FOG_PARAM_0, f1_20);
        bp.write_reg(bp::reg::FOG_PARAM_3, (1 << 20) | (2 << 21)); // Ortho + Linear, C = 0
        bp.write_reg(bp::reg::FOG_COLOR, 0x00FF_FFFF);
        // Set Z-tex bias to half depth (0x800000) so fog ~ 0.5
        bp.write_reg(bp::reg::ZTEX_1, 0x0080_0000);
        let fogged = shade_pixel(&bp, &xf, &mem1, &pix).expect("fogged pixel");
        assert!(
            fogged.rgba[0] > 120 && fogged.rgba[0] < 145,
            "expected ~50% fog, got {:?}",
            fogged.rgba
        );
    }

    #[test]
    fn pe_efb_formats_blend_logic_op_bp_mask_and_indexed_xf_load() {
        let mut gx = SoftwareGx::default();
        let mut mem1 = vec![0u8; 0x10000];

        // 1. Test BPMEM_BP_MASK partial update and auto-reset
        let mut fifo = Vec::new();
        push_bp(&mut fifo, bp::reg::CLEAR_Z, 0x12_3456);
        push_bp(&mut fifo, bp::reg::BP_MASK, 0x00_FF00);
        push_bp(&mut fifo, bp::reg::CLEAR_Z, 0xAA_BBCC); // Only middle byte changes -> 0x12_BB56
        push_bp(&mut fifo, bp::reg::CLEAR_GB, 0x00_4455); // Mask auto-reset -> full write
        gx.submit_fifo_with_mem(&fifo, &mut mem1);
        assert_eq!(gx.gx_state().bp.regs[bp::reg::CLEAR_Z as usize], 0x12_BB56);
        assert_eq!(gx.gx_state().bp.regs[bp::reg::CLEAR_GB as usize], 0x00_4455);

        // 2. Test LOAD_INDX_A loading a 4-float row into XF posMatrices[4..8]
        let arr_addr = 0x4000usize;
        let row = [2.0f32, 3.0, 4.0, 5.0];
        for (i, &f) in row.iter().enumerate() {
            mem1[arr_addr + 32 + i * 4..arr_addr + 32 + i * 4 + 4]
                .copy_from_slice(&f.to_be_bytes());
        }
        fifo.clear();
        push_cp(&mut fifo, 0xAC, arr_addr as u32); // CPArray::XfA base
        push_cp(&mut fifo, 0xBC, 32); // CPArray::XfA stride = 32
        fifo.push(opcode::LOAD_INDX_A);
        // index = 1 (bits 31:16), count - 1 = 3 (bits 15:12), xf_addr = 4 (bits 11:0)
        let cmd_word = (1u32 << 16) | (3u32 << 12) | 4u32;
        fifo.extend_from_slice(&cmd_word.to_be_bytes());
        gx.submit_fifo_with_mem(&fifo, &mut mem1);
        assert_eq!(&gx.gx_state().xf.pos_matrices[4..8], &row);

        // 3. Test RGBA6_Z24 alpha blending & RGB565_Z16 Z16 compression
        gx.gx_state_mut().bp.write_reg(bp::reg::ZCONTROL, PixelFormat::Rgba6Z24 as u32);
        gx.gx_state_mut().pe.write_color_rgba(
            5,
            5,
            [100, 0, 0, 255],
            PixelFormat::Rgba6Z24,
            true,
            true,
        );
        // Blend: enable=1, color_update=1, alpha_update=1, src=One(1<<8), dst=One(1<<5)
        gx.gx_state_mut()
            .bp
            .write_reg(bp::reg::BLENDMODE, 1 | (1 << 3) | (1 << 4) | (1 << 5) | (1 << 8));
        let bp_clone = gx.gx_state().bp.clone();
        gx.gx_state_mut().pe.blend_and_write(5, 5, [50, 80, 0, 128], &bp_clone);
        let blended = gx.gx_state().pe.get_color_rgba(5, 5, PixelFormat::Rgba6Z24);
        assert!((145..=155).contains(&blended[0]), "expected ~150 red, got {blended:?}");
        assert!((76..=86).contains(&blended[1]), "expected ~80 green, got {blended:?}");

        // RGB565_Z16 depth peek returns compressed 16-bit Z (ZLINEAR = z24 >> 8)
        gx.gx_state_mut().bp.write_reg(bp::reg::ZCONTROL, PixelFormat::Rgb565Z16 as u32);
        gx.write_efb32(0x0840_0000 | (5 << 12) | (5 << 2), 0x00AB_CD00);
        let z16 = gx.read_efb32(0x0840_0000 | (5 << 12) | (5 << 2));
        assert_eq!(z16, 0xABCD);
    }

    #[test]
    fn pe_token_and_finish_irqs_sync_and_clear() {
        struct MockIrq(u32);
        impl gc_types::IrqLine for MockIrq {
            fn set_irq(&mut self, mask: u32, asserted: bool) {
                if asserted {
                    self.0 |= mask;
                } else {
                    self.0 &= !mask;
                }
            }
            fn irq_pending(&self) -> bool {
                self.0 != 0
            }
        }

        let mut gx = SoftwareGx::default();
        let mut irq = MockIrq(0);
        gx.write_pe_mmio16(
            pe::pe_reg::CTRL,
            pe::pe_ctrl_bits::TOKEN_ENABLE | pe::pe_ctrl_bits::FINISH_ENABLE,
        );

        let mut fifo = Vec::new();
        push_bp(&mut fifo, bp::reg::PE_TOKEN_ID, 0x1111); // no IRQ
        gx.submit_fifo(&fifo);
        gx.sync_irqs(&mut irq);
        assert_eq!(gx.read_pe_mmio16(pe::pe_reg::TOKEN), 0x1111);
        assert_eq!(irq.0, 0);

        fifo.clear();
        push_bp(&mut fifo, bp::reg::PE_TOKEN_INT_ID, 0x2222); // with IRQ
        push_bp(&mut fifo, bp::reg::SET_DRAW_DONE, 0x02);
        gx.submit_fifo(&fifo);
        gx.sync_irqs(&mut irq);
        assert_eq!(gx.read_pe_mmio16(pe::pe_reg::TOKEN), 0x2222);
        assert_eq!(irq.0, PiIrq::PE_TOKEN | PiIrq::PE_FINISH);

        // Acknowledge both via PE_CTRL write-1-to-clear bits
        gx.write_pe_mmio16(
            pe::pe_reg::CTRL,
            pe::pe_ctrl_bits::TOKEN_ENABLE
                | pe::pe_ctrl_bits::FINISH_ENABLE
                | pe::pe_ctrl_bits::TOKEN_CLEAR
                | pe::pe_ctrl_bits::FINISH_CLEAR,
        );
        gx.sync_irqs(&mut irq);
        assert_eq!(irq.0, 0);
    }

    #[test]
    fn primitive_topologies_quads_strip_fan_lines_points_and_culling() {
        let mut gx = SoftwareGx::default();
        let mut fifo = Vec::new();
        push_xf(&mut fifo, xf::addr::NUM_CHAN, &[1]);
        push_xf(&mut fifo, xf::addr::COLOR_CHAN_0, &[1]);
        push_xf(&mut fifo, xf::addr::ALPHA_CHAN_0, &[1]);
        push_xf(
            &mut fifo,
            xf::addr::PROJECTION,
            &[
                1.0f32.to_bits(),
                0.0f32.to_bits(),
                1.0f32.to_bits(),
                0.0f32.to_bits(),
                1.0f32.to_bits(),
                0.0f32.to_bits(),
                1,
            ],
        );
        push_bp(&mut fifo, bp::reg::GENMODE, 1 << 4); // cull = None
        push_bp(&mut fifo, bp::reg::TREF, 0);
        push_bp(
            &mut fifo,
            bp::reg::TEV_COLOR_ENV,
            10 | (15 << 4) | (15 << 8) | (15 << 12) | (1 << 19),
        );
        push_bp(
            &mut fifo,
            bp::reg::TEV_ALPHA_ENV,
            (5 << 4) | (7 << 7) | (7 << 10) | (7 << 13) | (1 << 19),
        );
        push_cp(&mut fifo, 0x50, (1 << 9) | (1 << 13));
        push_cp(&mut fifo, 0x70, 1 | (4 << 1) | (5 << 14));

        // Draw a green Quad covering the center (320, 240)
        fifo.push(0x80); // GX_DRAW_QUADS
        fifo.extend_from_slice(&4u16.to_be_bytes());
        for p in
            [[-0.25f32, 0.25, -0.5], [-0.25, -0.25, -0.5], [0.25, -0.25, -0.5], [0.25, 0.25, -0.5]]
        {
            for f in p {
                fifo.extend_from_slice(&f.to_be_bytes());
            }
            fifo.extend_from_slice(&[0, 255, 0, 255]);
        }

        // Draw a white Point sprite of radius 4px (pointsize = 48 in 1/6px) at NDC (-0.5, 0.5) => (160, 120)
        push_bp(&mut fifo, bp::reg::LINE_PT_WIDTH, (48 << 8) | 12);
        fifo.push(0xB8); // GX_DRAW_POINTS
        fifo.extend_from_slice(&1u16.to_be_bytes());
        for f in [-0.5f32, 0.5, -0.5] {
            fifo.extend_from_slice(&f.to_be_bytes());
        }
        fifo.extend_from_slice(&[255, 255, 255, 255]);

        // Enable CullMode::All (3 << 14) and try drawing a red quad over center -> must be culled
        push_bp(&mut fifo, bp::reg::GENMODE, (1 << 4) | (3 << 14));
        fifo.push(0x88); // GX_DRAW_QUADS_2
        fifo.extend_from_slice(&4u16.to_be_bytes());
        for p in
            [[-0.25f32, 0.25, -0.5], [-0.25, -0.25, -0.5], [0.25, -0.25, -0.5], [0.25, 0.25, -0.5]]
        {
            for f in p {
                fifo.extend_from_slice(&f.to_be_bytes());
            }
            fifo.extend_from_slice(&[255, 0, 0, 255]);
        }

        gx.submit_fifo(&fifo);
        assert_eq!(
            gx.gx_state().pe.get_color_rgba(320, 240, PixelFormat::Rgb8Z24),
            [0, 255, 0, 255]
        );
        assert_eq!(
            gx.gx_state().pe.get_color_rgba(160, 120, PixelFormat::Rgb8Z24),
            [255, 255, 255, 255]
        );
    }

    #[test]
    fn cp_reset_fifo_preserves_vertex_state_and_pointers() {
        let mut gx = SoftwareGx::default();
        let cp = &mut gx.gx_state_mut().cp;

        // Program FIFO pointers, watermarks, metrics, and active CP control/status bits.
        cp.write_mmio16(cp::reg::FIFO_BASE_LO, 0x1000);
        cp.write_mmio16(cp::reg::FIFO_BASE_HI, 0x0001);
        cp.write_mmio16(cp::reg::FIFO_END_LO, 0x4000);
        cp.write_mmio16(cp::reg::FIFO_END_HI, 0x0001);
        cp.write_mmio16(cp::reg::FIFO_READ_PTR_LO, 0x1020);
        cp.write_mmio16(cp::reg::FIFO_READ_PTR_HI, 0x0001);
        cp.write_mmio16(cp::reg::FIFO_WRITE_PTR_LO, 0x1080);
        cp.write_mmio16(cp::reg::FIFO_WRITE_PTR_HI, 0x0001);
        cp.write_mmio16(cp::reg::FIFO_RW_DIST_LO, 0x0060);
        cp.write_mmio16(cp::reg::FIFO_BP_LO, 0x1020);
        cp.write_mmio16(cp::reg::FIFO_BP_HI, 0x0001);
        cp.write_mmio16(cp::reg::FIFO_HI_WATERMARK_LO, 0x0040);
        cp.write_mmio16(cp::reg::FIFO_LO_WATERMARK_LO, 0x0080);
        cp.write_mmio16(cp::reg::PERF_SELECT, 0x0005);
        cp.write_mmio16(cp::reg::UNK_0A, 0x00AB);
        cp.write_mmio16(
            cp::reg::CTRL,
            cp::ctrl_bits::GP_READ_ENABLE
                | cp::ctrl_bits::GP_LINK_ENABLE
                | cp::ctrl_bits::OVERFLOW_INT_ENABLE
                | cp::ctrl_bits::UNDERFLOW_INT_ENABLE
                | cp::ctrl_bits::BP_ENABLE
                | cp::ctrl_bits::BP_INT_ENABLE,
        );

        // Program VCD, VAT, arrays, and matrix indices via LOAD_CP_REG.
        cp.load_cp_reg(0x30, 0x0012_3456);
        cp.load_cp_reg(0x40, 0x0065_4321);
        cp.load_cp_reg(0x50, 0x0000_2601);
        cp.load_cp_reg(0x60, 0x0000_0055);
        cp.load_cp_reg(0x73, 0x1122_3344);
        cp.load_cp_reg(0x83, 0x5566_7788);
        cp.load_cp_reg(0x93, 0x99AA_BBCC);
        cp.load_cp_reg(0xA2, 0x0012_3400);
        cp.load_cp_reg(0xB2, 0x0000_0018);

        assert_eq!(cp.irq_mask(), PiIrq::CP);

        // PI_FIFO_RESET / GXAbortFrame resets CP FIFO control/metrics/watermarks only.
        cp.reset_fifo();

        assert_eq!(cp.ctrl, cp::ctrl_bits::GP_LINK_ENABLE);
        assert_eq!(cp.perf_select, 0);
        assert_eq!(cp.unk_0a, 0);
        assert_eq!(cp.fifo_lo_watermark, 0);
        assert_eq!(cp.fifo_hi_watermark, cp::CP_ADDR_MASK & !31);
        assert_eq!(cp.irq_mask(), 0);
        assert_eq!(cp.status & cp::status_bits::OVERFLOW_HI, 0);
        assert_eq!(cp.status & cp::status_bits::UNDERFLOW_LO, 0);
        assert_eq!(cp.status & cp::status_bits::BREAKPOINT, 0);
        assert_ne!(cp.status & cp::status_bits::CMD_IDLE, 0);
        assert_eq!(cp.status & cp::status_bits::READ_IDLE, 0);

        // FIFO pointers and all vertex/matrix registers must be preserved.
        assert_eq!(cp.fifo_base, 0x0001_1000);
        assert_eq!(cp.fifo_end, 0x0001_4000);
        assert_eq!(cp.fifo_read_ptr, 0x0001_1020);
        assert_eq!(cp.fifo_write_ptr, 0x0001_1080);
        assert_eq!(cp.fifo_rw_distance, 0x0060);
        assert_eq!(cp.fifo_breakpoint, 0x0001_1020);
        assert_eq!(cp.matrix_index_a, 0x0012_3456);
        assert_eq!(cp.matrix_index_b, 0x0065_4321);
        assert_eq!(cp.vcd_lo, 0x0000_2601);
        assert_eq!(cp.vcd_hi, 0x0000_0055);
        assert_eq!(cp.vats[3].g0, 0x1122_3344);
        assert_eq!(cp.vats[3].g1, 0x5566_7788);
        assert_eq!(cp.vats[3].g2, 0x99AA_BBCC);
        assert_eq!(cp.array_bases[2], 0x0012_3400);
        assert_eq!(cp.array_strides[2], 0x18);
    }

    #[test]
    fn cp_irq_gating_watermarks_without_link_and_split_idle_bits() {
        let mut gx = SoftwareGx::default();

        // Setup non-empty FIFO with read_ptr != write_ptr, GP_LINK_ENABLE = 0, GP_READ_ENABLE = 0.
        gx.write_cp_mmio16(cp::reg::FIFO_READ_PTR_LO, 0x1000);
        gx.write_cp_mmio16(cp::reg::FIFO_WRITE_PTR_LO, 0x1080);
        gx.write_cp_mmio16(cp::reg::FIFO_RW_DIST_LO, 0x0080);
        gx.write_cp_mmio16(cp::reg::FIFO_HI_WATERMARK_LO, 0x0040);
        gx.write_cp_mmio16(cp::reg::FIFO_LO_WATERMARK_LO, 0x0020);
        gx.write_cp_mmio16(cp::reg::FIFO_BP_LO, 0x1000);
        gx.write_cp_mmio16(
            cp::reg::CTRL,
            cp::ctrl_bits::OVERFLOW_INT_ENABLE
                | cp::ctrl_bits::UNDERFLOW_INT_ENABLE
                | cp::ctrl_bits::BP_ENABLE
                | cp::ctrl_bits::BP_INT_ENABLE,
        );

        // Status bits track overflow & breakpoint even with GP_LINK_ENABLE == 0,
        // while READ_IDLE == 0 (rw_dist > 0 && read != write) and CMD_IDLE == 1 (GP_READ_ENABLE == 0 / bp).
        let st = gx.read_cp_mmio16(cp::reg::STATUS);
        assert_ne!(st & cp::status_bits::OVERFLOW_HI, 0);
        assert_eq!(st & cp::status_bits::UNDERFLOW_LO, 0);
        assert_ne!(st & cp::status_bits::BREAKPOINT, 0);
        assert_eq!(st & cp::status_bits::READ_IDLE, 0);
        assert_ne!(st & cp::status_bits::CMD_IDLE, 0);

        // PiIrq::CP must be suppressed whenever GP_READ_ENABLE == 0.
        assert_eq!(gx.irq_mask(), 0);

        // Enabling GP_READ_ENABLE immediately asserts PiIrq::CP; CMD_IDLE stays 1 due to breakpoint.
        gx.write_cp_mmio16(
            cp::reg::CTRL,
            cp::ctrl_bits::GP_READ_ENABLE
                | cp::ctrl_bits::OVERFLOW_INT_ENABLE
                | cp::ctrl_bits::BP_ENABLE
                | cp::ctrl_bits::BP_INT_ENABLE,
        );
        assert_eq!(gx.irq_mask(), PiIrq::CP);
        let st = gx.read_cp_mmio16(cp::reg::STATUS);
        assert_eq!(st & cp::status_bits::READ_IDLE, 0);
        assert_ne!(st & cp::status_bits::CMD_IDLE, 0);

        // Moving breakpoint away clears BREAKPOINT and drops CMD_IDLE to 0 while READ_IDLE stays 0.
        gx.write_cp_mmio16(cp::reg::FIFO_BP_LO, 0x1040);
        let st = gx.read_cp_mmio16(cp::reg::STATUS);
        assert_eq!(st & cp::status_bits::BREAKPOINT, 0);
        assert_eq!(st & cp::status_bits::READ_IDLE, 0);
        assert_eq!(st & cp::status_bits::CMD_IDLE, 0);

        // Raising hi watermark above rw_distance clears OVERFLOW_HI (live boolean recompute).
        gx.write_cp_mmio16(cp::reg::FIFO_HI_WATERMARK_LO, 0x0100);
        assert_eq!(gx.read_cp_mmio16(cp::reg::STATUS) & cp::status_bits::OVERFLOW_HI, 0);
        assert_eq!(gx.irq_mask(), 0);

        // Equalizing read_ptr == write_ptr with non-zero rw_distance sets READ_IDLE while CMD_IDLE stays 0.
        gx.write_cp_mmio16(cp::reg::FIFO_READ_PTR_LO, 0x1080);
        let st = gx.read_cp_mmio16(cp::reg::STATUS);
        assert_ne!(st & cp::status_bits::READ_IDLE, 0);
        assert_eq!(st & cp::status_bits::CMD_IDLE, 0);
    }

    #[test]
    fn pe_bbox_mmio_read_mut_clears_bbox_active() {
        let mut gx = SoftwareGx::default();
        for reg in [
            pe::pe_reg::BBOX_LEFT,
            pe::pe_reg::BBOX_RIGHT,
            pe::pe_reg::BBOX_TOP,
            pe::pe_reg::BBOX_BOTTOM,
        ] {
            gx.gx_state_mut().pe.bbox = [10, 200, 20, 180];
            gx.gx_state_mut().pe.bbox_active = true;

            // Non-BBOX reads must leave bbox_active enabled.
            let _ = gx.read_pe_mmio16_mut(pe::pe_reg::TOKEN);
            assert!(gx.gx_state().pe.bbox_active);

            // Reading any PE_BBOX_* register returns its coordinate and disables bbox_active.
            let val = gx.read_pe_mmio16_mut(reg);
            assert_ne!(val, 0);
            assert!(!gx.gx_state().pe.bbox_active);
        }
    }

    #[test]
    fn compiled_vat_decode_vertices_into_and_savestate_reload() {
        let mut gx = SoftwareGx::default();
        let mut mem1 = vec![0u8; 0x2000];

        // Put indexed positions (S16 XYZ frac=4) at 0x0400, stride 6
        let pos_base = 0x0400usize;
        let pts: [[i16; 3]; 2] = [[16, -32, 48], [64, 80, -16]];
        for (idx, p) in pts.iter().enumerate() {
            let off = pos_base + idx * 6;
            for (c, &val) in p.iter().enumerate() {
                mem1[off + c * 2..off + c * 2 + 2].copy_from_slice(&val.to_be_bytes());
            }
        }
        // Put indexed tex0 (U16 ST frac=8) at 0x0800, stride 4
        let tex_base = 0x0800usize;
        let uvs: [[u16; 2]; 2] = [[256, 512], [128, 384]];
        for (idx, uv) in uvs.iter().enumerate() {
            let off = tex_base + idx * 4;
            mem1[off..off + 2].copy_from_slice(&uv[0].to_be_bytes());
            mem1[off + 2..off + 4].copy_from_slice(&uv[1].to_be_bytes());
        }

        let cp = &mut gx.gx_state_mut().cp;
        cp.load_cp_reg(0xA0, pos_base as u32);
        cp.load_cp_reg(0xB0, 6);
        cp.load_cp_reg(0xA4, tex_base as u32);
        cp.load_cp_reg(0xB4, 4);
        // PosMatIdx (bit 0) + Pos Index16 (3 << 9) + Color0 Direct (1 << 13)
        cp.load_cp_reg(0x50, 1 | (3 << 9) | (1 << 13));
        // Tex0 Index8 (2 << 0) + Tex2 Direct (1 << 4)
        cp.load_cp_reg(0x60, 2 | (1 << 4));
        // VAT 2: Pos XYZ S16 frac=4, Color0 RGBA8888, Tex0 ST U16 frac=8
        cp.load_cp_reg(
            0x72,
            1 | (3 << 1) | (4 << 4) | (5 << 14) | (1 << 21) | (2 << 22) | (8 << 25),
        );
        // Tex2 ST Float
        cp.load_cp_reg(0x82, (1 << 9) | (4 << 10));

        // Expected vertex size: 1 (PosMatIdx) + 2 (Pos idx16) + 4 (RGBA8) + 1 (Tex0 idx8) + 8 (Tex2 F32 ST) = 16
        assert_eq!(gx.gx_state().cp.vertex_size(2), 16);

        let mut stream = Vec::new();
        for i in 0u16..2 {
            stream.push((i as u8 + 1) * 3); // PosMatIdx
            stream.extend_from_slice(&i.to_be_bytes()); // Pos idx16
            stream.extend_from_slice(&[10 + i as u8, 20, 30, 255]); // Color0
            stream.push(i as u8); // Tex0 idx8
            stream.extend_from_slice(&(0.25f32 + i as f32).to_be_bytes());
            stream.extend_from_slice(&(0.75f32 + i as f32).to_be_bytes());
        }

        let mut batch = Vec::new();
        gx.gx_state().cp.decode_vertices_into(&stream, 2, 2, &mem1, &mut batch);
        assert_eq!(batch.len(), 2);
        assert_eq!(batch[0], gx.gx_state().cp.decode_vertex(&stream[0..16], 2, &mem1));
        assert_eq!(batch[1], gx.gx_state().cp.decode_vertex(&stream[16..32], 2, &mem1));
        assert_eq!(batch[0].pos_mtx, 3);
        assert_eq!(batch[0].position, [1.0, -2.0, 3.0]);
        assert_eq!(batch[1].position, [4.0, 5.0, -1.0]);
        assert_eq!(batch[0].tex_coords[0], [1.0, 2.0]);
        assert_eq!(batch[1].tex_coords[2], [1.25, 1.75]);

        // Savestate roundtrip must rebuild compiled_vats cleanly on load.
        let mut save_io = StateIo::save();
        gx.state(&mut save_io);
        let mut restored = SoftwareGx::default();
        let mut load_io = StateIo::load(save_io.into_bytes());
        restored.state(&mut load_io);
        assert!(load_io.failed().is_none());
        assert_eq!(restored.gx_state().cp.vertex_size(2), 16);

        let mut restored_batch = Vec::new();
        restored.gx_state().cp.decode_vertices_into(&stream, 2, 2, &mem1, &mut restored_batch);
        assert_eq!(restored_batch, batch);
    }

    #[test]
    fn xf_compiled_cache_lighting_emboss_and_savestate_reload() {
        let mut gx = SoftwareGx::default();
        let xf = &mut gx.gx_state_mut().xf;
        xf.write_reg(xf::addr::NUM_CHAN, 1);
        xf.write_reg(xf::addr::MAT_COLOR_0, 0x8040_20FF);
        xf.write_reg(xf::addr::AMB_COLOR_0, 0x0000_00FF);
        // Enable lighting with light 0, diffuse=Clamp(2), attn=Dir(2)
        xf.write_reg(xf::addr::COLOR_CHAN_0, (1 << 1) | (1 << 2) | (2 << 7) | (2 << 9));
        xf.write_reg(xf::addr::ALPHA_CHAN_0, 0);
        // Light 0 at (0, 0, 10) with white color
        xf.write_reg(xf::addr::LIGHTS + 3, 0xFFFF_FFFF);
        xf.write_reg(xf::addr::LIGHTS + 10, 0.0f32.to_bits());
        xf.write_reg(xf::addr::LIGHTS + 11, 0.0f32.to_bits());
        xf.write_reg(xf::addr::LIGHTS + 12, 10.0f32.to_bits());
        // Texgen 0: regular ST from Tex0; Texgen 1: Emboss from Tex0 with light 0
        xf.write_reg(xf::addr::NUM_TEX_GENS, 2);
        xf.write_reg(0x1040, 5 << 7);
        xf.write_reg(0x1041, 1 << 4); // texgen_type = 1 (Emboss), src = 0, light = 0

        let mut v = InputVertex::default();
        v.normal[0] = [0.0, 0.0, 1.0];
        v.normal[1] = [0.0, 0.0, 1.0];
        v.normal[2] = [0.0, 1.0, 0.0];
        v.tex_coords[0] = [0.25, 0.5];

        let before = gx.gx_state().xf.transform_vertex(&v, &gx.gx_state().bp);
        assert_eq!(before.color[0][0] as u8, 0x80);
        assert!((before.tex_coords[1][0] - (before.tex_coords[0][0] + 1.0)).abs() < 1e-4);

        // Save and restore; derived XF cache must be rebuilt identically.
        let mut save_io = StateIo::save();
        gx.state(&mut save_io);
        let mut restored = SoftwareGx::default();
        let mut load_io = StateIo::load(save_io.into_bytes());
        restored.state(&mut load_io);
        assert!(load_io.failed().is_none());

        let after = restored.gx_state().xf.transform_vertex(&v, &restored.gx_state().bp);
        assert_eq!(after.color, before.color);
        assert_eq!(after.tex_coords, before.tex_coords);
    }

    #[test]
    fn efb_copy_clear_respects_sink_needs_cpu_efb_clear() {
        let mut frontend = GxFrontend::default();
        let mut mem1 = vec![0u8; 0x20_0000];

        // Paint pixel (2, 2) bright green in CPU EFB, set clear color to red.
        frontend.state.pe.write_color_rgba(
            2,
            2,
            [0, 255, 0, 255],
            PixelFormat::Rgb8Z24,
            true,
            true,
        );
        let mut fifo = Vec::new();
        push_bp(&mut fifo, bp::reg::CLEAR_AR, 0x00FF_00FF); // A=255, R=255
        push_bp(&mut fifo, bp::reg::CLEAR_GB, 0x0000_0000); // G=0, B=0
        push_bp(&mut fifo, bp::reg::EFB_TL, 0);
        push_bp(&mut fifo, bp::reg::EFB_WH, (7 << 10) | 7);
        push_bp(&mut fifo, bp::reg::EFB_ADDR, 0x0010_0000 >> 5);
        push_bp(&mut fifo, bp::reg::EFB_STRIDE, 1);
        // Trigger EFB-to-XFB copy with clear=1 (bit 11) and to_xfb=1 (bit 14).
        push_bp(&mut fifo, bp::reg::TRIGGER_EFB_COPY, (1 << 11) | (1 << 14));

        // External GPU-style sink (default needs_cpu_efb_clear() == false) skips CPU EFB clear.
        let mut noop = NoopSink;
        frontend.submit_fifo_to(&fifo, &mut mem1, &mut noop);
        assert_eq!(frontend.state.pe.get_color_rgba(2, 2, PixelFormat::Rgb8Z24), [0, 255, 0, 255]);

        // SoftwareRenderer (needs_cpu_efb_clear() == true) clears CPU EFB to red.
        let mut sw = SoftwareRenderer::default();
        frontend.submit_fifo_to(&fifo, &mut mem1, &mut sw);
        assert_eq!(frontend.state.pe.get_color_rgba(2, 2, PixelFormat::Rgb8Z24), [255, 0, 0, 255]);
    }

    #[test]
    fn decode_vertices_raw_and_on_draw_raw_sink_path() {
        struct RawSpySink {
            raw_calls: usize,
            cpu_calls: usize,
            last_prim: Option<Primitive>,
            last_raw: Vec<cp::RawGpuVertex>,
            last_ext: Vec<[u32; 4]>,
        }
        impl GxEventSink for RawSpySink {
            fn needs_cpu_xf_transform(&self) -> bool {
                false
            }
            fn on_draw(
                &mut self,
                _packet: DrawPacket<'_>,
                _cp: &CpState,
                _xf: &XfState,
                _bp: &BpState,
                _pe: &mut PeState,
                _mem1: &[u8],
            ) {
                self.cpu_calls += 1;
            }
            fn on_efb_copy(
                &mut self,
                _req: &EfbCopyRequest,
                _bp: &BpState,
                _pe: &mut PeState,
                _mem1: &mut [u8],
            ) {
            }
            fn on_draw_raw(
                &mut self,
                primitive: Primitive,
                vat: u8,
                num_verts: usize,
                vtx_bytes: &[u8],
                cp: &CpState,
                _xf: &XfState,
                _bp: &BpState,
                _pe: &mut PeState,
                mem1: &[u8],
            ) {
                self.raw_calls += 1;
                self.last_prim = Some(primitive);
                self.last_raw.clear();
                self.last_ext.clear();
                cp.decode_vertices_raw(
                    vtx_bytes,
                    num_verts,
                    vat,
                    42,
                    mem1,
                    &mut self.last_raw,
                    &mut self.last_ext,
                );
            }
        }

        let mut frontend = GxFrontend::default();
        let mut mem1 = vec![0u8; 0x10000];

        // Program CP: PosMatIdx + Pos Direct XYZ F32 + Normal Direct F32 + Color0 Direct RGBA8 + Tex0 Direct ST F32
        let mut fifo = Vec::new();
        push_cp(&mut fifo, 0x50, 1 | (1 << 9) | (1 << 11) | (1 << 13));
        push_cp(&mut fifo, 0x60, 1);
        push_cp(&mut fifo, 0x70, 1 | (4 << 1) | (4 << 10) | (5 << 14) | (1 << 21) | (4 << 22));

        // Build a 3-vertex triangle inside a 32-byte aligned display list at 0x2000 as well.
        let mut draw_cmd = Vec::new();
        draw_cmd.push(0x90); // GX_DRAW_TRIANGLES, VAT 0
        draw_cmd.extend_from_slice(&3u16.to_be_bytes());
        let verts = [
            (3u8, [-0.5f32, -0.5, -1.0], [0.0f32, 0.0, 1.0], [255u8, 128, 64, 255], [0.25f32, 0.5]),
            (6u8, [0.5f32, -0.5, -1.0], [0.0f32, 1.0, 0.0], [10u8, 20, 30, 200], [0.75f32, 0.5]),
            (9u8, [0.0f32, 0.5, -1.0], [1.0f32, 0.0, 0.0], [0u8, 255, 0, 255], [0.5f32, 0.0]),
        ];
        for (mtx, pos, nrm, col, uv) in verts {
            draw_cmd.push(mtx);
            for f in pos {
                draw_cmd.extend_from_slice(&f.to_be_bytes());
            }
            for f in nrm {
                draw_cmd.extend_from_slice(&f.to_be_bytes());
            }
            draw_cmd.extend_from_slice(&col);
            for f in uv {
                draw_cmd.extend_from_slice(&f.to_be_bytes());
            }
        }
        let dl_len = (draw_cmd.len() + 31) & !31;
        mem1[0x2000..0x2000 + draw_cmd.len()].copy_from_slice(&draw_cmd);

        // Submit one direct draw + one CALL_DL draw.
        fifo.extend_from_slice(&draw_cmd);
        fifo.push(opcode::CALL_DL);
        fifo.extend_from_slice(&0x0000_2000u32.to_be_bytes());
        fifo.extend_from_slice(&(dl_len as u32).to_be_bytes());

        let mut spy = RawSpySink {
            raw_calls: 0,
            cpu_calls: 0,
            last_prim: None,
            last_raw: Vec::new(),
            last_ext: Vec::new(),
        };
        frontend.submit_fifo_to(&fifo, &mut mem1, &mut spy);

        assert_eq!(spy.cpu_calls, 0);
        assert_eq!(spy.raw_calls, 2);
        assert_eq!(spy.last_prim, Some(Primitive::Triangles));
        assert_eq!(spy.last_raw.len(), 3);
        assert!(spy.last_ext.is_empty());

        // Compare RawGpuVertex output against InputVertex decoding.
        let mut ref_verts = Vec::new();
        frontend.state.cp.decode_vertices_into(&draw_cmd[3..], 3, 0, &mem1, &mut ref_verts);
        for (raw, iv) in spy.last_raw.iter().zip(ref_verts.iter()) {
            assert_eq!(raw.pos, iv.position);
            assert_eq!(raw.nrm0, iv.normal[0]);
            assert_eq!(raw.color0, u32::from_le_bytes(iv.color[0]));
            assert_eq!(raw.mtx_a & 0x3F, u32::from(iv.pos_mtx));
            assert_eq!([raw.uv01[0], raw.uv01[1]], iv.tex_coords[0]);
            assert_eq!(raw.xf_hdr_off, 42);
            assert_eq!(raw.ext_off, 0);
        }
    }

    #[test]
    fn raw_gpu_vertex_64b_index8_and_ext_pool_ntb_tex2() {
        assert_eq!(std::mem::size_of::<cp::RawGpuVertex>(), 64);

        let mut cp = CpState::default();
        let mut mem1 = vec![0u8; 0x1000];
        // Position array at 0x100, stride 12 (2 F32 XYZ positions)
        cp.load_cp_reg(0xA0, 0x100);
        cp.load_cp_reg(0xB0, 12);
        let p0 = [1.5f32, -2.25, 3.0];
        let p1 = [-4.0f32, 0.5, 8.75];
        for (i, p) in [p0, p1].iter().enumerate() {
            for (j, f) in p.iter().enumerate() {
                let off = 0x100 + i * 12 + j * 4;
                mem1[off..off + 4].copy_from_slice(&f.to_be_bytes());
            }
        }
        // VCD: Pos Index8 (mode=2 at bits 9..10), VAT0: Pos XYZ F32
        cp.load_cp_reg(0x50, 2 << 9);
        cp.load_cp_reg(0x60, 0);
        cp.load_cp_reg(0x70, 1 | (4 << 1));
        assert!(!cp.vat_needs_ext(0));

        let mut out = [cp::RawGpuVertex::default(); 2];
        let mut ext = [[0u32; 4]; 16];
        let mut ext_written = 0usize;
        let n = cp.decode_vertices_raw_slice(
            &[0, 1],
            2,
            0,
            7,
            &mem1,
            &mut out,
            &mut ext,
            100,
            &mut ext_written,
        );
        assert_eq!(n, 2);
        assert_eq!(ext_written, 0);
        assert_eq!(out[0].pos, p0);
        assert_eq!(out[1].pos, p1);
        assert_eq!(out[0].xf_hdr_off, 7);
        assert_eq!(out[0].ext_off, 0);

        // Now enable Direct NBT normal + Direct Tex2 ST F32 -> triggers ext_pool spill!
        // VCD_LO: Pos Direct (1<<9) | Norm Direct (1<<11)
        // VCD_HI: Tex2 Direct (1<<4)
        // VAT0_A: Pos XYZ F32 | Norm NBT (1<<9) F32 (4<<10)
        // VAT0_B: Tex2 ST (1<<9) F32 (4<<10)
        cp.load_cp_reg(0x50, (1 << 9) | (1 << 11));
        cp.load_cp_reg(0x60, 1 << 4);
        cp.load_cp_reg(0x70, 1 | (4 << 1) | (1 << 9) | (4 << 10));
        cp.load_cp_reg(0x80, (1 << 9) | (4 << 10));
        assert!(cp.vat_needs_ext(0));

        let mut stream = Vec::new();
        for f in [
            1.0f32, 2.0, 3.0, // pos
            0.0, 0.0, 1.0, // nrm0
            1.0, 0.0, 0.0, // nrm1 (tangent)
            0.0, 1.0, 0.0, // nrm2 (binormal)
            0.25, 0.75, // tex2 (s2, t2)
        ] {
            stream.extend_from_slice(&f.to_be_bytes());
        }
        let mut ext_out = [cp::RawGpuVertex::default(); 1];
        let mut ext_buf = [[0u32; 4]; 10];
        let mut ext_w = 0usize;
        let written = cp.decode_vertices_raw_slice(
            &stream,
            1,
            0,
            99,
            &mem1,
            &mut ext_out,
            &mut ext_buf,
            50,
            &mut ext_w,
        );
        assert_eq!(written, 1);
        assert_eq!(ext_w, 5);
        assert_eq!(ext_out[0].pos, [1.0, 2.0, 3.0]);
        assert_eq!(ext_out[0].nrm0, [0.0, 0.0, 1.0]);
        assert_eq!(ext_out[0].ext_off, 51 | cp::EXT_OFF_HAS_UV_HI); // (50 + 0 + 1) | has_uv_hi
        assert_eq!(ext_buf[0], [1.0f32.to_bits(), 0.0f32.to_bits(), 0.0f32.to_bits(), 0]);
        assert_eq!(ext_buf[1], [0.0f32.to_bits(), 1.0f32.to_bits(), 0.0f32.to_bits(), 0]);
        assert_eq!(
            ext_buf[2],
            [0.25f32.to_bits(), 0.75f32.to_bits(), 0.0f32.to_bits(), 0.0f32.to_bits()]
        );
    }

    #[test]
    fn raw_gpu_vertex_fast_direct_and_fast_ntb_match_reference() {
        let mut cp = CpState::default();
        let mut mem1 = vec![0u8; 0x2000];

        // Direct XYZ F32 + Direct Color0 RGBA8 + Direct Tex0 ST F32 (`decode_raw_fast_direct`).
        cp.load_cp_reg(0x50, (1 << 9) | (1 << 13));
        cp.load_cp_reg(0x60, 1);
        cp.load_cp_reg(0x70, 1 | (4 << 1) | (1 << 13) | (5 << 14) | (1 << 21) | (4 << 22));
        let mut direct_stream = Vec::new();
        for f in [1.25f32, -3.5, 4.75] {
            direct_stream.extend_from_slice(&f.to_be_bytes());
        }
        direct_stream.extend_from_slice(&[0x12, 0x34, 0x56, 0x78]);
        for f in [0.125f32, 0.875] {
            direct_stream.extend_from_slice(&f.to_be_bytes());
        }
        let mut ref_verts = Vec::new();
        cp.decode_vertices_into(&direct_stream, 1, 0, &mem1, &mut ref_verts);
        let mut out = [cp::RawGpuVertex::default(); 1];
        let mut ext = [[0u32; 4]; 8];
        let mut ext_w = 0usize;
        let written = cp.decode_vertices_raw_slice(
            &direct_stream,
            1,
            0,
            11,
            &mem1,
            &mut out,
            &mut ext,
            0,
            &mut ext_w,
        );
        assert_eq!(written, 1);
        assert_eq!(ext_w, 0);
        assert_eq!(out[0].pos, ref_verts[0].position);
        assert_eq!(out[0].color0.to_le_bytes(), ref_verts[0].color[0]);
        assert_eq!([out[0].uv01[0], out[0].uv01[1]], ref_verts[0].tex_coords[0]);

        // Indexed XYZ S16 + Indexed NTB S8 + Indexed Tex0 ST S16 (`decode_raw_fast_ntb`).
        cp.load_cp_reg(0xA0, 0x100); // Position
        cp.load_cp_reg(0xB0, 6);
        cp.load_cp_reg(0xA1, 0x200); // Normal (9 x i8)
        cp.load_cp_reg(0xB1, 9);
        cp.load_cp_reg(0xA4, 0x300); // Tex0 (2 x i16)
        cp.load_cp_reg(0xB4, 4);
        // Position[0] = [16, -32, 48] with frac=4 -> [1.0, -2.0, 3.0]
        for (j, v) in [16i16, -32, 48].iter().enumerate() {
            mem1[0x100 + j * 2..0x100 + j * 2 + 2].copy_from_slice(&v.to_be_bytes());
        }
        // Normal[0] = N(0, 64, 0), B(64, 0, 0), T(0, 0, -64) in S8 (scale 1/64)
        let ntb_bytes: [i8; 9] = [0, 64, 0, 64, 0, 0, 0, 0, -64];
        for (j, &v) in ntb_bytes.iter().enumerate() {
            mem1[0x200 + j] = v as u8;
        }
        // Tex0[0] = [128, 256] with frac=8 -> [0.5, 1.0]
        for (j, v) in [128i16, 256].iter().enumerate() {
            mem1[0x300 + j * 2..0x300 + j * 2 + 2].copy_from_slice(&v.to_be_bytes());
        }
        // VCD_LO: Pos Index16 (3<<9) | Norm Index16 (3<<11)
        // VCD_HI: Tex0 Index16 (3<<0)
        // VAT0_A: Pos XYZ(1) Short(3<<1) frac=4(4<<4) | Norm NBT(1<<9) Byte(1<<10) | Tex0 ST(1<<21) Short(3<<22) frac=8(8<<25)
        cp.load_cp_reg(0x50, (3 << 9) | (3 << 11));
        cp.load_cp_reg(0x60, 3);
        cp.load_cp_reg(
            0x70,
            1 | (3 << 1) | (4 << 4) | (1 << 9) | (1 << 10) | (1 << 21) | (3 << 22) | (8 << 25),
        );
        let ntb_stream = [0u8, 0, 0, 0, 0, 0];
        cp.decode_vertices_into(&ntb_stream, 1, 0, &mem1, &mut ref_verts);
        let mut ntb_out = [cp::RawGpuVertex::default(); 1];
        let mut ntb_ext = [[0u32; 4]; 10];
        let mut ntb_ext_w = 0usize;
        let written_ntb = cp.decode_vertices_raw_slice(
            &ntb_stream,
            1,
            0,
            23,
            &mem1,
            &mut ntb_out,
            &mut ntb_ext,
            40,
            &mut ntb_ext_w,
        );
        assert_eq!(written_ntb, 1);
        assert_eq!(ntb_ext_w, 2);
        assert_eq!(ntb_out[0].ext_off, 41); // ext_base_word (40) + local_word (0) + 1 (2-word NTB)
        assert_eq!(ntb_out[0].pos, ref_verts[0].position);
        assert_eq!(ntb_out[0].nrm0, ref_verts[0].normal[0]);
        assert_eq!(
            ntb_ext[0],
            [
                ref_verts[0].normal[1][0].to_bits(),
                ref_verts[0].normal[1][1].to_bits(),
                ref_verts[0].normal[1][2].to_bits(),
                0
            ]
        );
        assert_eq!(
            ntb_ext[1],
            [
                ref_verts[0].normal[2][0].to_bits(),
                ref_verts[0].normal[2][1].to_bits(),
                ref_verts[0].normal[2][2].to_bits(),
                0
            ]
        );
        assert_eq!([ntb_out[0].uv01[0], ntb_out[0].uv01[1]], ref_verts[0].tex_coords[0]);
    }
}
