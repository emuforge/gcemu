//! Flipper Pixel Engine (PE) MMIO registers, 640x528 Embedded Framebuffer (EFB),
//! blending/logic-op/dithering, Z-compare, EFB CPU peek/poke, and `PE_TOKEN`/`PE_FINISH` IRQs.

use forge_state::{StateIo, Stateful};
use gc_types::PiIrq;
use gc_types::map::{EFB_HEIGHT, EFB_WIDTH};

use crate::bp::{BpState, PixelFormat, reg};
use crate::cp::{convert_5_to_8, convert_6_to_8};

/// Total pixels in Flipper's 640x528 Embedded Framebuffer (`337,920`).
pub const EFB_PIXELS: usize = (EFB_WIDTH as usize) * (EFB_HEIGHT as usize);

/// Packed 24-bit color buffer size in bytes (`640 * 528 * 3`).
pub const EFB_PLANE_BYTES: usize = EFB_PIXELS * 3;

/// PE MMIO register offsets from `0x0C00_1000` / `0xCC00_1000`.
pub mod pe_reg {
    /// Z configuration mirror (`0x00`).
    pub const ZCONF: u16 = 0x00;
    /// Alpha/blend configuration mirror (`0x02`).
    pub const ALPHACONF: u16 = 0x02;
    /// Constant destination alpha mirror (`0x04`).
    pub const DSTALPHACONF: u16 = 0x04;
    /// Alpha mode/test configuration (`0x06`).
    pub const ALPHAMODE: u16 = 0x06;
    /// EFB CPU peek alpha read mode (`0x08`).
    pub const ALPHAREAD: u16 = 0x08;
    /// PE control & IRQ enable/clear register (`0x0A`).
    pub const CTRL: u16 = 0x0A;
    /// Current PE token register (read-only, `0x0E`).
    pub const TOKEN: u16 = 0x0E;
    /// Bounding box left (`0x10`).
    pub const BBOX_LEFT: u16 = 0x10;
    /// Bounding box right (`0x12`).
    pub const BBOX_RIGHT: u16 = 0x12;
    /// Bounding box top (`0x14`).
    pub const BBOX_TOP: u16 = 0x14;
    /// Bounding box bottom (`0x16`).
    pub const BBOX_BOTTOM: u16 = 0x16;
    /// Perf counter: early-Z input quads low/high (`0x18`/`0x1A`).
    pub const PERF_ZCOMP_IN_EARLY_L: u16 = 0x18;
    /// Perf counter: early-Z output quads low/high (`0x1C`/`0x1E`).
    pub const PERF_ZCOMP_OUT_EARLY_L: u16 = 0x1C;
    /// Perf counter: late-Z input quads low/high (`0x20`/`0x22`).
    pub const PERF_ZCOMP_IN_L: u16 = 0x20;
    /// Perf counter: late-Z output quads low/high (`0x24`/`0x26`).
    pub const PERF_ZCOMP_OUT_L: u16 = 0x24;
    /// Perf counter: blend input quads low/high (`0x28`/`0x2A`).
    pub const PERF_BLEND_IN_L: u16 = 0x28;
    /// Perf counter: EFB copy clocks low/high (`0x2C`/`0x2E`).
    pub const PERF_EFB_COPY_CLOCKS_L: u16 = 0x2C;
}

/// PE `CTRL` register bitmasks.
pub mod pe_ctrl_bits {
    /// Enable `PiIrq::PE_TOKEN` interrupt.
    pub const TOKEN_ENABLE: u16 = 1 << 0;
    /// Enable `PiIrq::PE_FINISH` interrupt.
    pub const FINISH_ENABLE: u16 = 1 << 1;
    /// Write-1-to-clear `PE_TOKEN` interrupt latch.
    pub const TOKEN_CLEAR: u16 = 1 << 2;
    /// Write-1-to-clear `PE_FINISH` interrupt latch.
    pub const FINISH_CLEAR: u16 = 1 << 3;
}

/// EFB CPU peek alpha read override (`PE_ALPHAREAD[1:0]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum AlphaReadMode {
    /// Always return `0x00` in alpha byte (`0`).
    Read00 = 0,
    /// Always return `0xFF` in alpha byte (`1`).
    ReadFF = 1,
    /// Return real EFB alpha (`2` or `3`).
    ReadNone = 2,
}

impl AlphaReadMode {
    /// Decodes a 2-bit `PE_ALPHAREAD` field.
    #[must_use]
    pub const fn from_bits(bits: u16) -> Self {
        match bits & 3 {
            0 => Self::Read00,
            1 => Self::ReadFF,
            _ => Self::ReadNone,
        }
    }
}

/// Pixel Engine (PE) hardware registers and pre-allocated 640x528 EFB storage.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PeState {
    /// `PE_ZCONF` register (`0x00`).
    pub z_conf: u16,
    /// `PE_ALPHACONF` register (`0x02`).
    pub alpha_conf: u16,
    /// `PE_DSTALPHACONF` register (`0x04`).
    pub dst_alpha_conf: u16,
    /// `PE_ALPHAMODE` register (`0x06`).
    pub alpha_mode: u16,
    /// `PE_ALPHAREAD` register (`0x08`).
    pub alpha_read: u16,
    /// `PE_CTRL` register (`0x0A`, bits 0..1 enable flags).
    pub ctrl: u16,
    /// Latest token written by `BPMEM_PE_TOKEN_ID` / `BPMEM_PE_TOKEN_INT_ID`.
    pub token: u16,
    /// Latched `PE_TOKEN` interrupt flag.
    pub token_irq: bool,
    /// Latched `PE_FINISH` interrupt flag.
    pub finish_irq: bool,
    /// Bounding box `[left, right, top, bottom]`.
    pub bbox: [u16; 4],
    /// Whether bounding box tracking is currently active.
    pub bbox_active: bool,
    /// Six PE performance query counters.
    pub perf_counters: [u32; 6],
    /// Packed 24-bit per-pixel EFB color plane (`640 * 528 * 3` bytes).
    pub efb_color: Box<[u8; EFB_PLANE_BYTES]>,
    /// Packed 24-bit per-pixel EFB depth plane (`640 * 528 * 3` bytes).
    pub efb_depth: Box<[u8; EFB_PLANE_BYTES]>,
}

impl Default for PeState {
    fn default() -> Self {
        let mut depth = Box::new([0xFFu8; EFB_PLANE_BYTES]);
        depth.fill(0xFF);
        Self {
            z_conf: 0,
            alpha_conf: 0,
            dst_alpha_conf: 0,
            alpha_mode: 0,
            alpha_read: 0,
            ctrl: 0,
            token: 0,
            token_irq: false,
            finish_irq: false,
            bbox: [0; 4],
            bbox_active: false,
            perf_counters: [0; 6],
            efb_color: Box::new([0u8; EFB_PLANE_BYTES]),
            efb_depth: depth,
        }
    }
}

impl Stateful for PeState {
    fn state(&mut self, io: &mut StateIo) {
        self.z_conf.state(io);
        self.alpha_conf.state(io);
        self.dst_alpha_conf.state(io);
        self.alpha_mode.state(io);
        self.alpha_read.state(io);
        self.ctrl.state(io);
        self.token.state(io);
        self.token_irq.state(io);
        self.finish_irq.state(io);
        self.bbox.state(io);
        self.bbox_active.state(io);
        self.perf_counters.state(io);
        io.bytes(&mut self.efb_color[..]);
        io.bytes(&mut self.efb_depth[..]);
    }
}

impl PeState {
    /// Resets PE registers and clears the 640x528 EFB color/depth buffers.
    pub fn reset(&mut self) {
        self.z_conf = 0;
        self.alpha_conf = 0;
        self.dst_alpha_conf = 0;
        self.alpha_mode = 0;
        self.alpha_read = 0;
        self.ctrl = 0;
        self.token = 0;
        self.token_irq = false;
        self.finish_irq = false;
        self.bbox = [0; 4];
        self.bbox_active = false;
        self.perf_counters = [0; 6];
        self.efb_color.fill(0);
        self.efb_depth.fill(0xFF);
    }

    /// Reads a 16-bit PE MMIO register at `offset` from `0x0C00_1000` (side-effect-free).
    #[must_use]
    pub fn read_mmio16(&self, offset: u16) -> u16 {
        match offset & 0x3E {
            pe_reg::ZCONF => self.z_conf,
            pe_reg::ALPHACONF => self.alpha_conf,
            pe_reg::DSTALPHACONF => self.dst_alpha_conf,
            pe_reg::ALPHAMODE => self.alpha_mode,
            pe_reg::ALPHAREAD => self.alpha_read,
            pe_reg::CTRL => self.ctrl,
            pe_reg::TOKEN => self.token,
            pe_reg::BBOX_LEFT => self.bbox[0],
            pe_reg::BBOX_RIGHT => self.bbox[1],
            pe_reg::BBOX_TOP => self.bbox[2],
            pe_reg::BBOX_BOTTOM => self.bbox[3],
            0x18..=0x2E => {
                let idx = ((offset & 0x3E) - 0x18) as usize / 4;
                let hi = ((offset & 0x3E) - 0x18) & 2 != 0;
                if hi {
                    (self.perf_counters[idx] >> 16) as u16
                } else {
                    self.perf_counters[idx] as u16
                }
            }
            _ => 0,
        }
    }

    /// Reads a 16-bit PE MMIO register at `offset` from `0x0C00_1000`, clearing
    /// `bbox_active` when any `PE_BBOX_*` register is read (matching hardware).
    #[must_use]
    pub fn read_mmio16_mut(&mut self, offset: u16) -> u16 {
        if matches!(
            offset & 0x3E,
            pe_reg::BBOX_LEFT | pe_reg::BBOX_RIGHT | pe_reg::BBOX_TOP | pe_reg::BBOX_BOTTOM
        ) {
            self.bbox_active = false;
        }
        self.read_mmio16(offset)
    }

    /// Writes a 16-bit PE MMIO register at `offset` from `0x0C00_1000`.
    pub fn write_mmio16(&mut self, offset: u16, value: u16) {
        match offset & 0x3E {
            pe_reg::ZCONF => self.z_conf = value,
            pe_reg::ALPHACONF => self.alpha_conf = value,
            pe_reg::DSTALPHACONF => self.dst_alpha_conf = value,
            pe_reg::ALPHAMODE => self.alpha_mode = value,
            pe_reg::ALPHAREAD => self.alpha_read = value,
            pe_reg::CTRL => {
                if (value & pe_ctrl_bits::TOKEN_CLEAR) != 0 {
                    self.token_irq = false;
                }
                if (value & pe_ctrl_bits::FINISH_CLEAR) != 0 {
                    self.finish_irq = false;
                }
                self.ctrl = value & (pe_ctrl_bits::TOKEN_ENABLE | pe_ctrl_bits::FINISH_ENABLE);
            }
            _ => {}
        }
    }

    /// Signals a PE token write from the BP pipeline.
    pub fn set_token(&mut self, token: u16, raise_irq: bool) {
        self.token = token;
        if raise_irq {
            self.token_irq = true;
        }
    }

    /// Signals `PE_FINISH` (`GXSetDrawDone`) from the BP pipeline.
    pub fn set_finish(&mut self) {
        self.finish_irq = true;
    }

    /// Returns the active PI interrupt bitmask (`PiIrq::PE_TOKEN` and/or `PiIrq::PE_FINISH`).
    #[must_use]
    pub const fn irq_mask(&self) -> u32 {
        let mut mask = 0;
        if self.token_irq && (self.ctrl & pe_ctrl_bits::TOKEN_ENABLE) != 0 {
            mask |= PiIrq::PE_TOKEN;
        }
        if self.finish_irq && (self.ctrl & pe_ctrl_bits::FINISH_ENABLE) != 0 {
            mask |= PiIrq::PE_FINISH;
        }
        mask
    }

    /// Updates bounding box extents for a rendered pixel `(x, y)` (rounded to 2x2 quads).
    pub fn update_bbox(&mut self, x: u16, y: u16) {
        if !self.bbox_active {
            return;
        }
        let x0 = x & !1;
        let x1 = x | 1;
        let y0 = y & !1;
        let y1 = y | 1;
        if x0 < self.bbox[0] {
            self.bbox[0] = x0;
        }
        if x1 > self.bbox[1] {
            self.bbox[1] = x1;
        }
        if y0 < self.bbox[2] {
            self.bbox[2] = y0;
        }
        if y1 > self.bbox[3] {
            self.bbox[3] = y1;
        }
    }

    /// Reads EFB pixel `(x, y)` as `[R, G, B, A]` according to `pixel_format`.
    #[inline]
    #[must_use]
    pub fn get_color_rgba(&self, x: u16, y: u16, pixel_format: PixelFormat) -> [u8; 4] {
        let off = pixel_offset(x, y);
        let b0 = self.efb_color[off];
        let b1 = self.efb_color[off + 1];
        let b2 = self.efb_color[off + 2];
        match pixel_format {
            PixelFormat::Rgba6Z24 => {
                let packed = u32::from(b0) | (u32::from(b1) << 8) | (u32::from(b2) << 16);
                let a = convert_6_to_8((packed & 0x3F) as u8);
                let b = convert_6_to_8(((packed >> 6) & 0x3F) as u8);
                let g = convert_6_to_8(((packed >> 12) & 0x3F) as u8);
                let r = convert_6_to_8(((packed >> 18) & 0x3F) as u8);
                [r, g, b, a]
            }
            PixelFormat::Rgb565Z16 => {
                let raw = u16::from_le_bytes([b0, b1]);
                let r = convert_5_to_8(((raw >> 11) & 0x1F) as u8);
                let g = convert_6_to_8(((raw >> 5) & 0x3F) as u8);
                let b = convert_5_to_8((raw & 0x1F) as u8);
                [r, g, b, 255]
            }
            _ => [b2, b1, b0, 255],
        }
    }

    /// Writes `[R, G, B, A]` to EFB pixel `(x, y)` respecting `color_update` and `alpha_update`.
    #[inline]
    pub fn write_color_rgba(
        &mut self,
        x: u16,
        y: u16,
        rgba: [u8; 4],
        pixel_format: PixelFormat,
        color_update: bool,
        alpha_update: bool,
    ) {
        let off = pixel_offset(x, y);
        match pixel_format {
            PixelFormat::Rgba6Z24 => {
                let mut packed = u32::from(self.efb_color[off])
                    | (u32::from(self.efb_color[off + 1]) << 8)
                    | (u32::from(self.efb_color[off + 2]) << 16);
                if color_update {
                    packed = (packed & 0x0000_003F)
                        | ((u32::from(rgba[2]) >> 2) << 6)
                        | ((u32::from(rgba[1]) >> 2) << 12)
                        | ((u32::from(rgba[0]) >> 2) << 18);
                }
                if alpha_update {
                    packed = (packed & 0x00FF_FFC0) | (u32::from(rgba[3]) >> 2);
                }
                self.efb_color[off] = packed as u8;
                self.efb_color[off + 1] = (packed >> 8) as u8;
                self.efb_color[off + 2] = (packed >> 16) as u8;
            }
            PixelFormat::Rgb565Z16 => {
                if color_update {
                    let r5 = u16::from(rgba[0] >> 3);
                    let g6 = u16::from(rgba[1] >> 2);
                    let b5 = u16::from(rgba[2] >> 3);
                    let packed = (r5 << 11) | (g6 << 5) | b5;
                    let bytes = packed.to_le_bytes();
                    self.efb_color[off] = bytes[0];
                    self.efb_color[off + 1] = bytes[1];
                    self.efb_color[off + 2] = 0;
                }
            }
            _ => {
                if color_update {
                    self.efb_color[off] = rgba[2];
                    self.efb_color[off + 1] = rgba[1];
                    self.efb_color[off + 2] = rgba[0];
                }
            }
        }
    }

    /// Reads 24-bit EFB depth at `(x, y)`.
    #[inline]
    #[must_use]
    pub fn get_depth(&self, x: u16, y: u16) -> u32 {
        let off = pixel_offset(x, y);
        u32::from(self.efb_depth[off])
            | (u32::from(self.efb_depth[off + 1]) << 8)
            | (u32::from(self.efb_depth[off + 2]) << 16)
    }

    /// Writes 24-bit EFB depth at `(x, y)` (quantizing to 16-bit Z when in `RGB565_Z16`).
    #[inline]
    pub fn set_depth(&mut self, x: u16, y: u16, depth: u32, pixel_format: PixelFormat) {
        let off = pixel_offset(x, y);
        let stored = match pixel_format {
            PixelFormat::Rgb565Z16 => (depth & 0xFFFF00) | ((depth >> 16) & 0xFF),
            _ => depth & 0x00FF_FFFF,
        };
        self.efb_depth[off] = stored as u8;
        self.efb_depth[off + 1] = (stored >> 8) as u8;
        self.efb_depth[off + 2] = (stored >> 16) as u8;
    }

    /// Performs Z-compare at `(x, y)` against `z` (`0..=0xFFFFFF`) and optionally updates Z.
    #[inline]
    pub fn z_compare(&mut self, x: u16, y: u16, z: u32, bp: &BpState) -> bool {
        let dst_z = self.get_depth(x, y);
        let pass = bp.z_compare_mode().eval_u32(z, dst_z);
        if pass && bp.z_update_enable() {
            self.set_depth(x, y, z, bp.pixel_format());
        }
        pass
    }

    /// Blends a TEV output pixel `[R, G, B, A]` into EFB `(x, y)` per `BPMEM_BLENDMODE` & `DSTALPHA`.
    pub fn blend_and_write(&mut self, x: u16, y: u16, src: [u8; 4], bp: &BpState) {
        let fmt = bp.pixel_format();
        let blend_reg = bp.regs[reg::BLENDMODE as usize];
        let blend_enable = (blend_reg & 1) != 0;
        let logic_enable = ((blend_reg >> 1) & 1) != 0;
        let dither = ((blend_reg >> 2) & 1) != 0;
        let color_update = ((blend_reg >> 3) & 1) != 0;
        let alpha_update = ((blend_reg >> 4) & 1) != 0;
        let dst_factor_id = ((blend_reg >> 5) & 7) as u8;
        let src_factor_id = ((blend_reg >> 8) & 7) as u8;
        let subtract = ((blend_reg >> 11) & 1) != 0;
        let logic_op = ((blend_reg >> 12) & 0x0F) as u8;

        let dst = self.get_color_rgba(x, y, fmt);
        let mut out = if blend_enable {
            if subtract {
                [
                    dst[0].saturating_sub(src[0]),
                    dst[1].saturating_sub(src[1]),
                    dst[2].saturating_sub(src[2]),
                    dst[3].saturating_sub(src[3]),
                ]
            } else {
                let sf = src_blend_factor(src, dst, src_factor_id);
                let df = dst_blend_factor(src, dst, dst_factor_id);
                let mut blended = [0u8; 4];
                for i in 0..4 {
                    let s = u32::from(sf[i]) + u32::from(sf[i] >> 7);
                    let d = u32::from(df[i]) + u32::from(df[i] >> 7);
                    let val = (u32::from(src[i]) * s + u32::from(dst[i]) * d) >> 8;
                    blended[i] = val.min(255) as u8;
                }
                blended
            }
        } else if logic_enable {
            apply_logic_op(src, dst, logic_op)
        } else {
            src
        };

        let dst_alpha = bp.regs[reg::CONSTANT_ALPHA as usize];
        if ((dst_alpha >> 8) & 1) != 0 {
            out[3] = (dst_alpha & 0xFF) as u8;
        }

        if color_update && dither && fmt == PixelFormat::Rgba6Z24 {
            const BAYER: [[u8; 2]; 2] = [[0, 2], [3, 1]];
            let d = BAYER[(y & 1) as usize][(x & 1) as usize];
            for c in &mut out[..3] {
                *c = c.wrapping_sub(*c >> 6).wrapping_add(d) & 0xFC;
            }
        }

        self.write_color_rgba(x, y, out, fmt, color_update, alpha_update);
    }

    /// Clears the EFB rectangle `(left..right, top..bottom)` using BP clear color/depth registers.
    pub fn clear_rect(&mut self, left: u16, top: u16, right: u16, bottom: u16, bp: &BpState) {
        let ar = bp.regs[reg::CLEAR_AR as usize];
        let gb = bp.regs[reg::CLEAR_GB as usize];
        let clear_z = bp.regs[reg::CLEAR_Z as usize] & 0x00FF_FFFF;
        let rgba = [
            (ar & 0xFF) as u8,
            ((gb >> 8) & 0xFF) as u8,
            (gb & 0xFF) as u8,
            ((ar >> 8) & 0xFF) as u8,
        ];
        let blend_reg = bp.regs[reg::BLENDMODE as usize];
        let color_update = ((blend_reg >> 3) & 1) != 0;
        let alpha_update = ((blend_reg >> 4) & 1) != 0;
        let z_update = bp.z_update_enable();
        let fmt = bp.pixel_format();

        let x_end = right.min(EFB_WIDTH);
        let y_end = bottom.min(EFB_HEIGHT);
        for y in top..y_end {
            for x in left..x_end {
                if color_update || alpha_update {
                    self.write_color_rgba(x, y, rgba, fmt, color_update, alpha_update);
                }
                if z_update {
                    self.set_depth(x, y, clear_z, fmt);
                }
            }
        }
    }

    /// CPU EFB color peek at `(x, y)` returning `0xAARRGGBB` (honoring `PE_ALPHAREAD`).
    #[must_use]
    pub fn peek_color(&self, x: u16, y: u16, pixel_format: PixelFormat) -> u32 {
        if x >= EFB_WIDTH || y >= EFB_HEIGHT {
            return 0;
        }
        let [r, g, b, mut a] = self.get_color_rgba(x, y, pixel_format);
        match AlphaReadMode::from_bits(self.alpha_read) {
            AlphaReadMode::Read00 => a = 0x00,
            AlphaReadMode::ReadFF => a = 0xFF,
            AlphaReadMode::ReadNone => {}
        }
        (u32::from(a) << 24) | (u32::from(r) << 16) | (u32::from(g) << 8) | u32::from(b)
    }

    /// CPU EFB color poke at `(x, y)` from `0xAARRGGBB` (honoring `PE_ALPHACONF` / `PE_DSTALPHACONF`).
    pub fn poke_color(&mut self, x: u16, y: u16, argb: u32, pixel_format: PixelFormat) {
        if x >= EFB_WIDTH || y >= EFB_HEIGHT {
            return;
        }
        let mut a = ((argb >> 24) & 0xFF) as u8;
        let r = ((argb >> 16) & 0xFF) as u8;
        let g = ((argb >> 8) & 0xFF) as u8;
        let b = (argb & 0xFF) as u8;
        if ((self.dst_alpha_conf >> 8) & 1) != 0 {
            a = (self.dst_alpha_conf & 0xFF) as u8;
        }
        let color_upd = ((self.alpha_conf >> 3) & 1) != 0 || self.alpha_conf == 0;
        let alpha_upd = ((self.alpha_conf >> 4) & 1) != 0 || self.alpha_conf == 0;
        self.write_color_rgba(x, y, [r, g, b, a], pixel_format, color_upd, alpha_upd);
    }

    /// CPU EFB depth peek at `(x, y)` (24-bit Z, or compressed 16-bit Z in `RGB565_Z16`).
    #[must_use]
    pub fn peek_depth(&self, x: u16, y: u16, pixel_format: PixelFormat, z_format: u8) -> u32 {
        if x >= EFB_WIDTH || y >= EFB_HEIGHT {
            return 0;
        }
        let z24 = self.get_depth(x, y);
        if pixel_format == PixelFormat::Rgb565Z16 { compress_z16(z24, z_format) } else { z24 }
    }

    /// CPU EFB depth poke at `(x, y)`.
    pub fn poke_depth(&mut self, x: u16, y: u16, depth: u32, pixel_format: PixelFormat) {
        if x >= EFB_WIDTH || y >= EFB_HEIGHT {
            return;
        }
        self.set_depth(x, y, depth & 0x00FF_FFFF, pixel_format);
    }

    /// Reads a 32-bit EFB CPU peek from an address in `0x0800_0000..0x08C0_0000`.
    #[must_use]
    pub fn read_efb32(&self, addr: u32, bp: &BpState) -> u32 {
        let x = ((addr & 0x0FFF) >> 2) as u16;
        let y = ((addr >> 12) & 0x03FF) as u16;
        if (addr & 0x0080_0000) != 0 {
            0
        } else if (addr & 0x0040_0000) != 0 {
            self.peek_depth(x, y, bp.pixel_format(), bp.z_format())
        } else {
            self.peek_color(x, y, bp.pixel_format())
        }
    }

    /// Writes a 32-bit EFB CPU poke to an address in `0x0800_0000..0x08C0_0000`.
    pub fn write_efb32(&mut self, addr: u32, value: u32, bp: &BpState) {
        let x = ((addr & 0x0FFF) >> 2) as u16;
        let y = ((addr >> 12) & 0x03FF) as u16;
        if (addr & 0x0080_0000) != 0 {
            // Combined Z+Color access is not used by retail GameCube titles.
        } else if (addr & 0x0040_0000) != 0 {
            self.poke_depth(x, y, value, bp.pixel_format());
        } else {
            self.poke_color(x, y, value, bp.pixel_format());
        }
    }
}

/// Compresses a 24-bit Z value into Flipper's 16-bit depth format (`ZLINEAR`/`ZNEAR`/`ZMID`/`ZFAR`).
#[must_use]
pub const fn compress_z16(z24: u32, z_format: u8) -> u32 {
    let z24 = z24 & 0x00FF_FFFF;
    if z_format == 0 {
        return z24 >> 8;
    }
    let raw_ones = (z24 << 8).leading_ones();
    let (exp_bits, max_ones) = match z_format & 3 {
        1 => (2u32, 3u32),
        2 => (3u32, 7u32),
        3 => (4u32, 12u32),
        _ => return z24 >> 8,
    };
    let (leading_ones, clamped) =
        if raw_ones >= max_ones { (max_ones, true) } else { (raw_ones, false) };
    let mantissa_bits = 16 - exp_bits;
    let mut top = if 24 - leading_ones > mantissa_bits { 24 - leading_ones } else { mantissa_bits };
    if !clamped {
        top -= 1;
    }
    let bottom = top - mantissa_bits;
    let exponent = leading_ones << mantissa_bits;
    let mantissa = (z24 >> bottom) & ((1u32 << mantissa_bits) - 1);
    exponent | mantissa
}

#[inline]
const fn pixel_offset(x: u16, y: u16) -> usize {
    ((y as usize) * (EFB_WIDTH as usize) + (x as usize)) * 3
}

#[inline]
const fn src_blend_factor(src: [u8; 4], dst: [u8; 4], mode: u8) -> [u8; 4] {
    match mode & 7 {
        0 => [0, 0, 0, 0],
        1 => [255, 255, 255, 255],
        2 => dst,
        3 => [255 - dst[0], 255 - dst[1], 255 - dst[2], 255 - dst[3]],
        4 => [src[3]; 4],
        5 => [255 - src[3]; 4],
        6 => [dst[3]; 4],
        _ => [255 - dst[3]; 4],
    }
}

#[inline]
const fn dst_blend_factor(src: [u8; 4], dst: [u8; 4], mode: u8) -> [u8; 4] {
    match mode & 7 {
        0 => [0, 0, 0, 0],
        1 => [255, 255, 255, 255],
        2 => src,
        3 => [255 - src[0], 255 - src[1], 255 - src[2], 255 - src[3]],
        4 => [src[3]; 4],
        5 => [255 - src[3]; 4],
        6 => [dst[3]; 4],
        _ => [255 - dst[3]; 4],
    }
}

#[inline]
const fn apply_logic_op(src: [u8; 4], dst: [u8; 4], op: u8) -> [u8; 4] {
    let mut out = [0u8; 4];
    let mut i = 0;
    while i < 4 {
        let s = src[i];
        let d = dst[i];
        out[i] = match op & 0x0F {
            0 => 0,
            1 => s & d,
            2 => s & !d,
            3 => s,
            4 => !s & d,
            5 => d,
            6 => s ^ d,
            7 => s | d,
            8 => !(s | d),
            9 => !(s ^ d),
            10 => !d,
            11 => s | !d,
            12 => !s,
            13 => !s | d,
            14 => !(s & d),
            _ => 0xFF,
        };
        i += 1;
    }
    out
}
