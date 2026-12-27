//! Exact 1x reference Flipper GX software rasterizer (`SoftwareRenderer`).
//!
//! Pre-allocates all transformed-vertex, clipper, and XFB encoding buffers so
//! draw calls and EFB copies perform zero heap allocations in the hot loop.

use gc_types::map::{EFB_HEIGHT, EFB_WIDTH};

use crate::bp::{BpState, CullMode, reg};
use crate::cp::{CpState, InputVertex};
use crate::events::{DrawPacket, EfbCopyRequest, GxEventSink, Primitive};
use crate::pe::PeState;
use crate::tev::{TevPixelInput, shade_pixel};
use crate::texture::{XfbScratch, encode_efb_to_texture, encode_efb_to_xfb};
use crate::xf::{OutputVertex, TriangleClipper, XfState};

/// Linear attribute plane slope across screen coordinates `(x, y)`.
#[derive(Clone, Copy, Debug)]
struct Slope {
    dfdx: f32,
    dfdy: f32,
    f0: f32,
    x0: i32,
    y0: i32,
    x_off: f32,
    y_off: f32,
}

impl Default for Slope {
    fn default() -> Self {
        Self { dfdx: 0.0, dfdy: 0.0, f0: 1.0, x0: 0, y0: 0, x_off: 0.0, y_off: 0.0 }
    }
}

#[derive(Clone, Copy, Debug)]
struct SlopeContext {
    x0: i32,
    y0: i32,
    x_off: f32,
    y_off: f32,
    dx10: f32,
    dx20: f32,
    dy10: f32,
    dy20: f32,
    inv_det: f32,
}

impl SlopeContext {
    fn new(
        v0: &OutputVertex,
        v1: &OutputVertex,
        v2: &OutputVertex,
        x0: i32,
        y0: i32,
        x_off_sc: i32,
        y_off_sc: i32,
    ) -> Self {
        let adjust = 0.495f32;
        let x_off = (x0 as f32 - (v0.screen_pos[0] - x_off_sc as f32)) + adjust;
        let y_off = (y0 as f32 - (v0.screen_pos[1] - y_off_sc as f32)) + adjust;
        let dx10 = v1.screen_pos[0] - v0.screen_pos[0];
        let dx20 = v2.screen_pos[0] - v0.screen_pos[0];
        let dy10 = v1.screen_pos[1] - v0.screen_pos[1];
        let dy20 = v2.screen_pos[1] - v0.screen_pos[1];
        let det = dx20 * dy10 - dx10 * dy20;
        let inv_det = if det.abs() > 1e-12 { 1.0 / det } else { 0.0 };
        Self { x0, y0, x_off, y_off, dx10, dx20, dy10, dy20, inv_det }
    }
}

impl Slope {
    fn from_tri(f0: f32, f1: f32, f2: f32, ctx: &SlopeContext) -> Self {
        let d20 = f2 - f0;
        let d10 = f1 - f0;
        let a = d20 * ctx.dy10 - d10 * ctx.dy20;
        let b = ctx.dx20 * d10 - ctx.dx10 * d20;
        Self {
            dfdx: a * ctx.inv_det,
            dfdy: b * ctx.inv_det,
            f0,
            x0: ctx.x0,
            y0: ctx.y0,
            x_off: ctx.x_off,
            y_off: ctx.y_off,
        }
    }

    #[inline]
    fn eval(&self, x: i32, y: i32) -> f32 {
        let dx = self.x_off + (x - self.x0) as f32;
        let dy = self.y_off + (y - self.y0) as f32;
        self.f0 + self.dfdx * dx + self.dfdy * dy
    }
}

/// Exact 1x reference software Flipper GX renderer implementing [`GxEventSink`].
#[derive(Clone, Debug)]
pub struct SoftwareRenderer {
    /// Pre-allocated transformed vertex scratch buffer.
    transformed: Vec<OutputVertex>,
    /// Pre-allocated triangle clipper.
    clipper: TriangleClipper,
    /// Persistent Z slope retained across draws when `GENMODE.zfreeze` is set.
    z_slope: Slope,
    /// Pre-allocated EFB-to-XFB YUV422 encoding scratch buffer.
    xfb_scratch: XfbScratch,
    /// Latest presented RGBA8888 framebuffer (`width * height * 4`).
    pub last_xfb_rgba: Vec<u8>,
    /// Latest presented frame width in pixels.
    pub last_width: u32,
    /// Latest presented frame height in pixels.
    pub last_height: u32,
}

impl Default for SoftwareRenderer {
    fn default() -> Self {
        Self {
            transformed: Vec::with_capacity(4096),
            clipper: TriangleClipper::default(),
            z_slope: Slope::default(),
            xfb_scratch: XfbScratch::default(),
            last_xfb_rgba: vec![0u8; (EFB_WIDTH as usize) * 480 * 4],
            last_width: u32::from(EFB_WIDTH),
            last_height: 480,
        }
    }
}

impl SoftwareRenderer {
    /// Resets renderer scratch state and clears the presentation framebuffer.
    pub fn reset(&mut self) {
        self.transformed.clear();
        self.z_slope = Slope::default();
        self.last_width = u32::from(EFB_WIDTH);
        self.last_height = 480;
        self.last_xfb_rgba.resize((self.last_width * self.last_height * 4) as usize, 0);
        self.last_xfb_rgba.fill(0);
    }

    /// Performs an explicit EFB-to-XFB readout into `last_xfb_rgba` (used by `GxBackend::copy_efb_to_xfb`).
    pub fn copy_efb_snapshot(&mut self, pe: &PeState, bp: &BpState, width: u16, height: u16) {
        let w = width.clamp(1, EFB_WIDTH);
        let h = height.clamp(1, EFB_HEIGHT);
        let (out_w, out_h) = encode_efb_to_xfb(
            pe,
            bp,
            &mut self.xfb_scratch,
            &mut [],
            &mut self.last_xfb_rgba,
            0,
            u32::from(w) * 2,
            0,
            0,
            w,
            h,
            1.0,
            1.0,
            true,
            true,
        );
        if out_w > 0 && out_h > 0 {
            self.last_width = out_w;
            self.last_height = out_h;
        }
    }

    fn transform_all(&mut self, vertices: &[InputVertex], xf: &XfState, bp: &BpState) {
        self.transformed.clear();
        for v in vertices {
            self.transformed.push(xf.transform_vertex(v, bp));
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn process_triangle(
        &mut self,
        v0: OutputVertex,
        v1: OutputVertex,
        v2: OutputVertex,
        xf: &XfState,
        bp: &BpState,
        pe: &mut PeState,
        mem1: &[u8],
    ) {
        let backface = xf.is_backface(&v0, &v1, &v2);
        let cull = bp.cull_mode();
        let culled = match cull {
            CullMode::None => false,
            CullMode::Front => !backface,
            CullMode::Back => backface,
            CullMode::All => true,
        };

        let (a, b, c) = if backface { (v0, v2, v1) } else { (v0, v1, v2) };

        if culled {
            let mut ta = a;
            let mut tb = b;
            let mut tc = c;
            xf.perspective_divide(&mut ta);
            xf.perspective_divide(&mut tb);
            xf.perspective_divide(&mut tc);
            let (x_off, y_off) = bp.scissor_offset();
            self.update_z_slope(&ta, &tb, &tc, x_off, y_off, bp);
            return;
        }

        let mut clipped_tris =
            [(OutputVertex::default(), OutputVertex::default(), OutputVertex::default()); 12];
        let disable_clip = (xf.clip_disable & 1) != 0;
        let count = self.clipper.clip_triangle(a, b, c, disable_clip, &mut clipped_tris);
        for (mut ta, mut tb, mut tc) in clipped_tris.into_iter().take(count) {
            xf.perspective_divide(&mut ta);
            xf.perspective_divide(&mut tb);
            xf.perspective_divide(&mut tc);
            self.rasterize_triangle(&ta, &tb, &tc, xf, bp, pe, mem1);
        }
    }

    fn process_line(
        &mut self,
        v0: OutputVertex,
        v1: OutputVertex,
        xf: &XfState,
        bp: &BpState,
        pe: &mut PeState,
        mem1: &[u8],
    ) {
        let Some((mut a, mut b)) = TriangleClipper::clip_line(v0, v1) else {
            return;
        };
        xf.perspective_divide(&mut a);
        xf.perspective_divide(&mut b);

        let lp = bp.regs[reg::LINE_PT_WIDTH as usize];
        let half_w = ((lp & 0xFF).max(6) as f32) / 12.0;
        let dx = b.screen_pos[0] - a.screen_pos[0];
        let dy = b.screen_pos[1] - a.screen_pos[1];
        let (px, py) = if dx.abs() > dy.abs() {
            (0.0f32, if dx > 0.0 { -half_w } else { half_w })
        } else {
            (if dy > 0.0 { half_w } else { -half_w }, 0.0f32)
        };

        let mut t0 = a;
        t0.screen_pos[0] += px;
        t0.screen_pos[1] += py;
        let mut t1 = b;
        t1.screen_pos[0] += px;
        t1.screen_pos[1] += py;
        let mut t2 = b;
        t2.screen_pos[0] -= px;
        t2.screen_pos[1] -= py;
        let mut t3 = a;
        t3.screen_pos[0] -= px;
        t3.screen_pos[1] -= py;

        self.rasterize_triangle(&t2, &t1, &t0, xf, bp, pe, mem1);
        self.rasterize_triangle(&t0, &t3, &t2, xf, bp, pe, mem1);
    }

    fn process_point(
        &mut self,
        mut center: OutputVertex,
        xf: &XfState,
        bp: &BpState,
        pe: &mut PeState,
        mem1: &[u8],
    ) {
        xf.perspective_divide(&mut center);
        let lp = bp.regs[reg::LINE_PT_WIDTH as usize];
        let radius = (((lp >> 8) & 0xFF).max(6) as f32) / 12.0;

        let mut ll = center;
        ll.screen_pos[0] -= radius;
        ll.screen_pos[1] -= radius;
        let mut lr = center;
        lr.screen_pos[0] += radius;
        lr.screen_pos[1] -= radius;
        let mut ur = center;
        ur.screen_pos[0] += radius;
        ur.screen_pos[1] += radius;
        let mut ul = center;
        ul.screen_pos[0] -= radius;
        ul.screen_pos[1] += radius;

        self.rasterize_triangle(&ll, &ul, &lr, xf, bp, pe, mem1);
        self.rasterize_triangle(&ur, &lr, &ul, xf, bp, pe, mem1);
    }

    fn update_z_slope(
        &mut self,
        v0: &OutputVertex,
        v1: &OutputVertex,
        v2: &OutputVertex,
        x_off: i32,
        y_off: i32,
        bp: &BpState,
    ) {
        if !bp.zfreeze() {
            let x1 = iround(16.0 * (v0.screen_pos[0] - x_off as f32)) - 9;
            let y1 = iround(16.0 * (v0.screen_pos[1] - y_off as f32)) - 9;
            let ctx = SlopeContext::new(v0, v1, v2, (x1 + 0xF) >> 4, (y1 + 0xF) >> 4, x_off, y_off);
            self.z_slope =
                Slope::from_tri(v0.screen_pos[2], v1.screen_pos[2], v2.screen_pos[2], &ctx);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn rasterize_triangle(
        &mut self,
        v0: &OutputVertex,
        v1: &OutputVertex,
        v2: &OutputVertex,
        xf: &XfState,
        bp: &BpState,
        pe: &mut PeState,
        mem1: &[u8],
    ) {
        let (x_off, y_off) = bp.scissor_offset();
        let (sc_left, sc_top, sc_right, sc_bottom) = bp.scissor_rect();
        self.update_z_slope(v0, v1, v2, x_off, y_off, bp);

        let x1 = iround(16.0 * (v0.screen_pos[0] - x_off as f32)) - 9;
        let x2 = iround(16.0 * (v1.screen_pos[0] - x_off as f32)) - 9;
        let x3 = iround(16.0 * (v2.screen_pos[0] - x_off as f32)) - 9;
        let y1 = iround(16.0 * (v0.screen_pos[1] - y_off as f32)) - 9;
        let y2 = iround(16.0 * (v1.screen_pos[1] - y_off as f32)) - 9;
        let y3 = iround(16.0 * (v2.screen_pos[1] - y_off as f32)) - 9;

        let min_x = (((x1.min(x2).min(x3)) + 0xF) >> 4).max(sc_left);
        let max_x = (((x1.max(x2).max(x3)) + 0xF) >> 4).min(sc_right);
        let min_y = (((y1.min(y2).min(y3)) + 0xF) >> 4).max(sc_top);
        let max_y = (((y1.max(y2).max(y3)) + 0xF) >> 4).min(sc_bottom);
        if min_x >= max_x || min_y >= max_y {
            return;
        }

        let dx12 = i64::from(x1 - x2);
        let dx23 = i64::from(x2 - x3);
        let dx31 = i64::from(x3 - x1);
        let dy12 = i64::from(y1 - y2);
        let dy23 = i64::from(y2 - y3);
        let dy31 = i64::from(y3 - y1);

        let mut c1 = dy12 * i64::from(x1) - dx12 * i64::from(y1);
        let mut c2 = dy23 * i64::from(x2) - dx23 * i64::from(y2);
        let mut c3 = dy31 * i64::from(x3) - dx31 * i64::from(y3);
        if dy12 < 0 || (dy12 == 0 && dx12 > 0) {
            c1 += 1;
        }
        if dy23 < 0 || (dy23 == 0 && dx23 > 0) {
            c2 += 1;
        }
        if dy31 < 0 || (dy31 == 0 && dx31 > 0) {
            c3 += 1;
        }

        let ctx = SlopeContext::new(v0, v1, v2, (x1 + 0xF) >> 4, (y1 + 0xF) >> 4, x_off, y_off);
        let w = [
            if v0.clip_pos[3] != 0.0 { 1.0 / v0.clip_pos[3] } else { 1.0 },
            if v1.clip_pos[3] != 0.0 { 1.0 / v1.clip_pos[3] } else { 1.0 },
            if v2.clip_pos[3] != 0.0 { 1.0 / v2.clip_pos[3] } else { 1.0 },
        ];
        let w_slope = Slope::from_tri(w[0], w[1], w[2], &ctx);

        let num_cols = bp.num_col_chans().min(2);
        let mut col_slopes = [[Slope::default(); 4]; 2];
        for ch in 0..num_cols {
            for comp in 0..4 {
                col_slopes[ch][comp] = Slope::from_tri(
                    v0.color[ch][comp],
                    v1.color[ch][comp],
                    v2.color[ch][comp],
                    &ctx,
                );
            }
        }

        let num_tex = bp.num_tex_gens().min(8);
        let mut tex_slopes = [[Slope::default(); 3]; 8];
        for i in 0..num_tex {
            for comp in 0..3 {
                tex_slopes[i][comp] = Slope::from_tri(
                    v0.tex_coords[i][comp] * w[0],
                    v1.tex_coords[i][comp] * w[1],
                    v2.tex_coords[i][comp] * w[2],
                    &ctx,
                );
            }
        }

        let num_ind = bp.num_ind_stages();
        let num_tev = bp.num_tev_stages();
        let early_z = bp.z_test_enable() && bp.early_z();
        let late_z = bp.z_test_enable() && !bp.early_z();

        let block_min_x = min_x & !1;
        let block_min_y = min_y & !1;

        let mut by = block_min_y;
        while by < max_y {
            let mut bx = block_min_x;
            while bx < max_x {
                let x0_fp = i64::from(bx) << 4;
                let x1_fp = i64::from(bx + 1) << 4;
                let y0_fp = i64::from(by) << 4;
                let y1_fp = i64::from(by + 1) << 4;

                let e1_00 = c1 + dx12 * y0_fp - dy12 * x0_fp > 0;
                let e1_10 = c1 + dx12 * y0_fp - dy12 * x1_fp > 0;
                let e1_01 = c1 + dx12 * y1_fp - dy12 * x0_fp > 0;
                let e1_11 = c1 + dx12 * y1_fp - dy12 * x1_fp > 0;
                if !(e1_00 || e1_10 || e1_01 || e1_11) {
                    bx += 2;
                    continue;
                }

                let e2_00 = c2 + dx23 * y0_fp - dy23 * x0_fp > 0;
                let e2_10 = c2 + dx23 * y0_fp - dy23 * x1_fp > 0;
                let e2_01 = c2 + dx23 * y1_fp - dy23 * x0_fp > 0;
                let e2_11 = c2 + dx23 * y1_fp - dy23 * x1_fp > 0;
                if !(e2_00 || e2_10 || e2_01 || e2_11) {
                    bx += 2;
                    continue;
                }

                let e3_00 = c3 + dx31 * y0_fp - dy31 * x0_fp > 0;
                let e3_10 = c3 + dx31 * y0_fp - dy31 * x1_fp > 0;
                let e3_01 = c3 + dx31 * y1_fp - dy31 * x0_fp > 0;
                let e3_11 = c3 + dx31 * y1_fp - dy31 * x1_fp > 0;
                if !(e3_00 || e3_10 || e3_01 || e3_11) {
                    bx += 2;
                    continue;
                }

                let cov = [
                    [e1_00 && e2_00 && e3_00, e1_10 && e2_10 && e3_10],
                    [e1_01 && e2_01 && e3_01, e1_11 && e2_11 && e3_11],
                ];

                // Compute 2x2 block perspective-correct UVs and LODs
                let mut quad_uv = [[[[0.0f32; 2]; 8]; 2]; 2];
                for (yi, row) in quad_uv.iter_mut().enumerate() {
                    for (xi, pixel_uv) in row.iter_mut().enumerate() {
                        let px = bx + xi as i32;
                        let py = by + yi as i32;
                        let ws = w_slope.eval(px, py);
                        let inv_w = if ws != 0.0 { 1.0 / ws } else { 1.0 };
                        for (i, uv) in pixel_uv.iter_mut().enumerate().take(num_tex) {
                            let q = tex_slopes[i][2].eval(px, py) * inv_w;
                            let proj = if q != 0.0 { inv_w / q } else { inv_w };
                            uv[0] = tex_slopes[i][0].eval(px, py) * proj;
                            uv[1] = tex_slopes[i][1].eval(px, py) * proj;
                        }
                    }
                }

                let mut ind_lod = [0i32; 4];
                let mut ind_linear = [false; 4];
                let iref = bp.regs[reg::IREF as usize];
                for s in 0..num_ind {
                    let texmap = ((iref >> (s * 6)) & 7) as usize;
                    let mut tc = ((iref >> (s * 6 + 3)) & 7) as usize;
                    if tc >= num_tex {
                        tc = 0;
                    }
                    let (lod, lin) = calculate_lod(bp, &quad_uv, texmap, tc);
                    ind_lod[s] = lod;
                    ind_linear[s] = lin;
                }

                let mut tex_lod = [0i32; 16];
                let mut tex_linear = [false; 16];
                for s in 0..num_tev {
                    let tref = bp.regs[reg::TREF as usize + (s >> 1)];
                    let odd = (s & 1) * 12;
                    if ((tref >> (odd + 6)) & 1) != 0 {
                        let texmap = ((tref >> odd) & 7) as usize;
                        let mut tc = ((tref >> (odd + 3)) & 7) as usize;
                        if tc >= num_tex {
                            tc = 0;
                        }
                        let (lod, lin) = calculate_lod(bp, &quad_uv, texmap, tc);
                        tex_lod[s] = lod;
                        tex_linear[s] = lin;
                    }
                }

                for yi in 0..2 {
                    let py = by + yi as i32;
                    if py < min_y || py >= max_y {
                        continue;
                    }
                    for xi in 0..2 {
                        let px = bx + xi as i32;
                        if !cov[yi][xi] || px < min_x || px >= max_x {
                            continue;
                        }
                        let z = self.z_slope.eval(px, py).clamp(0.0, 16_777_215.0) as u32;
                        let ux = px as u16;
                        let uy = py as u16;

                        if early_z && !pe.z_compare(ux, uy, z, bp) {
                            continue;
                        }

                        let mut tev_in = TevPixelInput {
                            x: px,
                            y: py,
                            z,
                            color: [[0; 4]; 2],
                            uv: [[0; 2]; 8],
                            ind_lod,
                            ind_linear,
                            tex_lod,
                            tex_linear,
                        };
                        for ch in 0..num_cols {
                            for comp in 0..4 {
                                tev_in.color[ch][comp] =
                                    col_slopes[ch][comp].eval(px, py).clamp(0.0, 255.0) as u8;
                            }
                        }
                        for i in 0..num_tex {
                            tev_in.uv[i][0] = (quad_uv[yi][xi][i][0] * 128.0) as i32;
                            tev_in.uv[i][1] = (quad_uv[yi][xi][i][1] * 128.0) as i32;
                        }

                        let Some(shaded) = shade_pixel(bp, xf, mem1, &tev_in) else {
                            continue;
                        };
                        if late_z && !pe.z_compare(ux, uy, shaded.z, bp) {
                            continue;
                        }
                        pe.update_bbox(ux, uy);
                        pe.blend_and_write(ux, uy, shaded.rgba, bp);
                    }
                }
                bx += 2;
            }
            by += 2;
        }
    }
}

impl GxEventSink for SoftwareRenderer {
    fn needs_cpu_efb_clear(&self) -> bool {
        true
    }

    fn on_draw(
        &mut self,
        packet: DrawPacket<'_>,
        _cp: &CpState,
        xf: &XfState,
        bp: &BpState,
        pe: &mut PeState,
        mem1: &[u8],
    ) {
        self.transform_all(packet.vertices, xf, bp);
        let n = self.transformed.len();

        match packet.primitive {
            Primitive::Quads | Primitive::Quads2 => {
                let mut i = 0;
                while i + 3 < n {
                    let v0 = self.transformed[i];
                    let v1 = self.transformed[i + 1];
                    let v2 = self.transformed[i + 2];
                    let v3 = self.transformed[i + 3];
                    self.process_triangle(v0, v1, v2, xf, bp, pe, mem1);
                    self.process_triangle(v0, v2, v3, xf, bp, pe, mem1);
                    i += 4;
                }
            }
            Primitive::Triangles => {
                let mut i = 0;
                while i + 2 < n {
                    let v0 = self.transformed[i];
                    let v1 = self.transformed[i + 1];
                    let v2 = self.transformed[i + 2];
                    self.process_triangle(v0, v1, v2, xf, bp, pe, mem1);
                    i += 3;
                }
            }
            Primitive::TriangleStrip => {
                for i in 2..n {
                    let (v0, v1, v2) = if (i & 1) == 0 {
                        (self.transformed[i - 2], self.transformed[i - 1], self.transformed[i])
                    } else {
                        (self.transformed[i - 1], self.transformed[i - 2], self.transformed[i])
                    };
                    self.process_triangle(v0, v1, v2, xf, bp, pe, mem1);
                }
            }
            Primitive::TriangleFan => {
                if n >= 3 {
                    let root = self.transformed[0];
                    for i in 2..n {
                        let v1 = self.transformed[i - 1];
                        let v2 = self.transformed[i];
                        self.process_triangle(root, v1, v2, xf, bp, pe, mem1);
                    }
                }
            }
            Primitive::Lines => {
                let mut i = 0;
                while i + 1 < n {
                    let v0 = self.transformed[i];
                    let v1 = self.transformed[i + 1];
                    self.process_line(v0, v1, xf, bp, pe, mem1);
                    i += 2;
                }
            }
            Primitive::LineStrip => {
                for i in 1..n {
                    let v0 = self.transformed[i - 1];
                    let v1 = self.transformed[i];
                    self.process_line(v0, v1, xf, bp, pe, mem1);
                }
            }
            Primitive::Points => {
                for i in 0..n {
                    let v = self.transformed[i];
                    self.process_point(v, xf, bp, pe, mem1);
                }
            }
        }
    }

    fn on_efb_copy(
        &mut self,
        req: &EfbCopyRequest,
        bp: &BpState,
        pe: &mut PeState,
        mem1: &mut [u8],
    ) {
        if req.copy_to_xfb {
            let (out_w, out_h) = encode_efb_to_xfb(
                pe,
                bp,
                &mut self.xfb_scratch,
                mem1,
                &mut self.last_xfb_rgba,
                req.dest_addr,
                req.dest_stride,
                req.src_left,
                req.src_top,
                req.src_width,
                req.src_height,
                req.y_scale,
                req.gamma,
                req.clamp_top,
                req.clamp_bottom,
            );
            if out_w > 0 && out_h > 0 {
                self.last_width = out_w;
                self.last_height = out_h;
            }
        } else {
            encode_efb_to_texture(
                pe,
                bp,
                mem1,
                req.dest_addr,
                req.dest_stride,
                req.src_left,
                req.src_top,
                req.src_width,
                req.src_height,
                req.format,
                req.half_scale,
                req.intensity_yuv,
                req.is_depth,
            );
        }
    }
}

#[inline]
fn iround(x: f32) -> i32 {
    let t = x as i32;
    if (x - t as f32) >= 0.5 { t + 1 } else { t }
}

#[inline]
fn fixed_log2(f: f32) -> i32 {
    if f <= 0.0 {
        return -2032;
    }
    let bits = f.to_bits();
    let log_int = (((bits & 0x7F80_0000) >> 19) as i32) - 2032;
    let log_frac = ((bits & 0x007F_FFFF) >> 19) as i32;
    log_int + log_frac
}

fn calculate_lod(
    bp: &BpState,
    quad_uv: &[[[[f32; 2]; 8]; 2]; 2],
    texmap: usize,
    tc: usize,
) -> (i32, bool) {
    let unit = &bp.tex_units[texmap & 7];
    let tm0 = unit.mode0;
    let tm1 = unit.mode1;

    let uv00 = quad_uv[0][0][tc];
    let uv10 = quad_uv[0][1][tc];
    let uv01 = quad_uv[1][0][tc];

    let dudx = (uv00[0] - uv10[0]).abs();
    let dvdx = (uv00[1] - uv10[1]).abs();
    let dudy = (uv00[0] - uv01[0]).abs();
    let dvdy = (uv00[1] - uv01[1]).abs();

    let (s_delta, t_delta) = if ((tm0 >> 8) & 1) != 0 {
        (dudx + dudy, dvdx + dvdy)
    } else {
        (dudx.max(dudy), dvdx.max(dvdy))
    };

    let mut lod = fixed_log2(s_delta.max(t_delta));
    let raw_bias = ((tm0 >> 9) & 0xFF) as i8 as i32;
    lod += raw_bias >> 1;

    let min_linear = ((tm0 >> 7) & 1) != 0;
    let mag_linear = ((tm0 >> 4) & 1) != 0;
    let linear = (lod > 0 && min_linear) || (lod <= 0 && mag_linear);

    let min_lod = (tm1 & 0xFF) as i32;
    let max_lod = ((tm1 >> 8) & 0xFF) as i32;
    if lod > max_lod {
        lod = max_lod;
    } else if lod < min_lod {
        lod = min_lod;
    }

    (lod, linear)
}
