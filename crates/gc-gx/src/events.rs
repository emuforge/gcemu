//! Backend-neutral parsed GX draw packets, EFB copy requests, and [`GxEventSink`]
//! hook so `gc-gx-vk` (Layer 2) and the 1x software renderer consume Flipper GX
//! state without duplicating FIFO/VCD/VAT/CP/XF/BP/PE parsing.

use crate::bp::BpState;
use crate::cp::{CpState, InputVertex};
use crate::pe::PeState;
use crate::texture::EfbCopyFormat;
use crate::xf::XfState;

/// Flipper GX draw primitive topology (`opcode[6:3]` for `0x80..=0xBF`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Primitive {
    /// Quads (`0x80..=0x87`, 4 vertices per quad).
    Quads = 0,
    /// Quads2 (`0x88..=0x8F`, nonstandard alias behaving like `Quads`).
    Quads2 = 1,
    /// Independent triangles (`0x90..=0x97`, 3 vertices per triangle).
    Triangles = 2,
    /// Triangle strip (`0x98..=0x9F`).
    TriangleStrip = 3,
    /// Triangle fan (`0xA0..=0xA7`).
    TriangleFan = 4,
    /// Independent line segments (`0xA8..=0xAF`, 2 vertices per line).
    Lines = 5,
    /// Connected line strip (`0xB0..=0xB7`).
    LineStrip = 6,
    /// Point sprites (`0xB8..=0xBF`, 1 vertex per point).
    Points = 7,
}

impl Primitive {
    /// Decodes a primitive topology from a `0x80..=0xBF` draw opcode byte.
    #[must_use]
    pub const fn from_opcode(op: u8) -> Self {
        match (op & 0x78) >> 3 {
            0 => Self::Quads,
            1 => Self::Quads2,
            2 => Self::Triangles,
            3 => Self::TriangleStrip,
            4 => Self::TriangleFan,
            5 => Self::Lines,
            6 => Self::LineStrip,
            _ => Self::Points,
        }
    }
}

/// Zero-allocation parsed draw call emitted by the GX command processor.
pub struct DrawPacket<'a> {
    /// Primitive topology.
    pub primitive: Primitive,
    /// Vertex Attribute Table index (`0..=7`).
    pub vat: u8,
    /// Decoded vertices in submission order (borrowed from pre-allocated staging buffer).
    pub vertices: &'a [InputVertex],
}

/// Parsed EFB copy command emitted on `BPMEM_TRIGGER_EFB_COPY` (`0x52`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EfbCopyRequest {
    /// Destination physical MEM1 address (`copyTexDest << 5`).
    pub dest_addr: u32,
    /// Destination row stride in bytes (`copyDestStride << 5`).
    pub dest_stride: u32,
    /// Source EFB top-left X coordinate.
    pub src_left: u16,
    /// Source EFB top-left Y coordinate.
    pub src_top: u16,
    /// Source EFB rectangle width in pixels (`copyTexSrcWH.x + 1`, clamped to EFB).
    pub src_width: u16,
    /// Source EFB rectangle height in pixels (`copyTexSrcWH.y + 1`, clamped to EFB).
    pub src_height: u16,
    /// True for EFB-to-XFB display copy (`YUYV`), false for EFB-to-Texture copy.
    pub copy_to_xfb: bool,
    /// Tile encoding format for EFB-to-Texture copies.
    pub format: EfbCopyFormat,
    /// True to clear the source EFB rectangle after copying.
    pub clear: bool,
    /// True for 2x2 box-filter half-scale texture copies.
    pub half_scale: bool,
    /// True when intensity YUV conversion applies (`intensity_fmt && auto_conv`).
    pub intensity_yuv: bool,
    /// True when copying from depth buffer (`PixelFormat::Z24`).
    pub is_depth: bool,
    /// Vertical display scale factor (`1.0` for texture copies).
    pub y_scale: f32,
    /// Gamma exponent (`1.0`, `1.7`, or `2.2`).
    pub gamma: f32,
    /// Clamp top edge during vertical copy filter.
    pub clamp_top: bool,
    /// Clamp bottom edge during vertical copy filter.
    pub clamp_bottom: bool,
}

/// Sink trait receiving parsed Flipper GX draw calls, EFB copies, TMEM updates,
/// and PE synchronization events.
///
/// Both [`crate::SoftwareGx`] (exact 1x software renderer) and `gc-gx-vk`
/// (dedicated-thread Vulkan 1.1+ renderer) plug into this hook so neither
/// duplicates CP/FIFO/VCD/VAT/XF/BP/PE parsing.
pub trait GxEventSink {
    /// Invoked for each parsed `DRAW_*` primitive batch.
    fn on_draw(
        &mut self,
        packet: DrawPacket<'_>,
        cp: &CpState,
        xf: &XfState,
        bp: &BpState,
        pe: &mut PeState,
        mem1: &[u8],
    );

    /// Invoked when `BPMEM_TRIGGER_EFB_COPY` triggers an EFB-to-XFB or EFB-to-Texture copy.
    fn on_efb_copy(
        &mut self,
        req: &EfbCopyRequest,
        bp: &BpState,
        pe: &mut PeState,
        mem1: &mut [u8],
    );

    /// Invoked after `BPMEM_LOADTLUT1` loads TLUT entries into `bp.tmem`.
    fn on_tlut_load(&mut self, _bp: &BpState) {}

    /// Invoked after `BPMEM_PRELOAD_MODE` preloads tiles into `bp.tmem`.
    fn on_tmem_preload(&mut self, _bp: &BpState) {}

    /// Invoked on `BPMEM_TEXINVALIDATE` (`0x66`).
    fn on_tex_invalidate(&mut self, _bp: &BpState) {}

    /// Invoked on `BPMEM_PE_TOKEN_ID` / `BPMEM_PE_TOKEN_INT_ID`.
    fn on_pe_token(&mut self, _token: u16, _raise_irq: bool) {}

    /// Invoked on `BPMEM_SETDRAWDONE` (`0x45`, low byte `0x02`).
    fn on_draw_done(&mut self) {}

    /// Returns `true` if this sink renders into `PeState`'s CPU EFB buffers and
    /// requires `GxFrontend` to run `PeState::clear_rect` when an EFB copy has
    /// `clear = 1`. Hardware backends (such as `gc-gx-vk`) clear their own GPU
    /// EFB attachments and skip the 640x528 CPU EFB clear automatically.
    fn needs_cpu_efb_clear(&self) -> bool {
        false
    }

    /// Returns `true` if this sink expects CPU-decoded [`InputVertex`] slices for
    /// CPU-side XF transformation (`SoftwareRenderer` returns `true`). Hardware
    /// GPU-XF backends (such as `gc-gx-vk`) override this to `false` and implement
    /// [`Self::on_draw_raw`] to decode FIFO vertices directly into GPU vertex buffers
    /// in a single pass with zero CPU XF work.
    fn needs_cpu_xf_transform(&self) -> bool {
        true
    }

    /// Invoked for `DRAW_*` primitives when [`Self::needs_cpu_xf_transform`] returns
    /// `false`, providing the raw FIFO vertex byte stream directly.
    #[allow(clippy::too_many_arguments)]
    fn on_draw_raw(
        &mut self,
        _primitive: Primitive,
        _vat: u8,
        _num_verts: usize,
        _vtx_bytes: &[u8],
        _cp: &CpState,
        _xf: &XfState,
        _bp: &BpState,
        _pe: &mut PeState,
        _mem1: &[u8],
    ) {
    }
}

/// No-op [`GxEventSink`] useful for pure state parsing or benchmarks.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoopSink;

impl GxEventSink for NoopSink {
    fn on_draw(
        &mut self,
        _packet: DrawPacket<'_>,
        _cp: &CpState,
        _xf: &XfState,
        _bp: &BpState,
        _pe: &mut PeState,
        _mem1: &[u8],
    ) {
    }

    fn on_efb_copy(
        &mut self,
        _req: &EfbCopyRequest,
        _bp: &BpState,
        _pe: &mut PeState,
        _mem1: &mut [u8],
    ) {
    }
}

/// Recorded draw metadata captured by [`RecordingSink`].
#[derive(Clone, Debug, PartialEq)]
pub struct RecordedDraw {
    /// Primitive topology.
    pub primitive: Primitive,
    /// VAT index (`0..=7`).
    pub vat: u8,
    /// Decoded vertices.
    pub vertices: Vec<InputVertex>,
}

/// Event-recording [`GxEventSink`] useful for unit tests and backend verification.
#[derive(Clone, Debug, Default)]
pub struct RecordingSink {
    /// Recorded draw batches.
    pub draws: Vec<RecordedDraw>,
    /// Recorded EFB copy requests.
    pub efb_copies: Vec<EfbCopyRequest>,
    /// Recorded PE tokens `(token, raise_irq)`.
    pub tokens: Vec<(u16, bool)>,
    /// Number of `PE_FINISH` / draw-done signals observed.
    pub draw_done_count: u32,
    /// Number of TLUT loads observed.
    pub tlut_loads: u32,
}

impl GxEventSink for RecordingSink {
    fn on_draw(
        &mut self,
        packet: DrawPacket<'_>,
        _cp: &CpState,
        _xf: &XfState,
        _bp: &BpState,
        _pe: &mut PeState,
        _mem1: &[u8],
    ) {
        self.draws.push(RecordedDraw {
            primitive: packet.primitive,
            vat: packet.vat,
            vertices: packet.vertices.to_vec(),
        });
    }

    fn on_efb_copy(
        &mut self,
        req: &EfbCopyRequest,
        _bp: &BpState,
        _pe: &mut PeState,
        _mem1: &mut [u8],
    ) {
        self.efb_copies.push(*req);
    }

    fn on_tlut_load(&mut self, _bp: &BpState) {
        self.tlut_loads += 1;
    }

    fn on_pe_token(&mut self, token: u16, raise_irq: bool) {
        self.tokens.push((token, raise_irq));
    }

    fn on_draw_done(&mut self) {
        self.draw_done_count += 1;
    }
}
