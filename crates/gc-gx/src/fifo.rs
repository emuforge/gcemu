//! Flipper GP FIFO opcode parser, persistent byte staging buffer, display list
//! (`CALL_DL`) execution, indexed XF loads, and MEM1 ring-buffer FIFO draining.

use forge_state::{StateIo, Stateful};
use gc_types::map::{EFB_HEIGHT, EFB_WIDTH};

use crate::bp::{BP_GC_ADDR_MASK, BpSideEffect, BpState, PixelFormat, reg};
use crate::cp::{CP_ADDR_MASK, CpArray, CpState, InputVertex, ctrl_bits, status_bits};
use crate::events::{DrawPacket, EfbCopyRequest, GxEventSink, Primitive};
use crate::pe::PeState;
use crate::texture::EfbCopyFormat;
use crate::xf::XfState;

/// GX FIFO command opcode constants.
pub mod opcode {
    /// No-operation (`0x00`).
    pub const NOP: u8 = 0x00;
    /// Load CP internal register (`0x08`).
    pub const LOAD_CP_REG: u8 = 0x08;
    /// Load XF register(s) (`0x10`).
    pub const LOAD_XF_REG: u8 = 0x10;
    /// Load XF memory from CP array A (`0x20`).
    pub const LOAD_INDX_A: u8 = 0x20;
    /// Load XF memory from CP array B (`0x28`).
    pub const LOAD_INDX_B: u8 = 0x28;
    /// Load XF memory from CP array C (`0x30`).
    pub const LOAD_INDX_C: u8 = 0x30;
    /// Load XF memory from CP array D (`0x38`).
    pub const LOAD_INDX_D: u8 = 0x38;
    /// Execute a display list stored in MEM1 (`0x40`).
    pub const CALL_DL: u8 = 0x40;
    /// Unknown metrics command (`0x44`, 1-byte NOP on hardware).
    pub const UNKNOWN_METRICS: u8 = 0x44;
    /// Invalidate vertex cache (`0x48`, 1-byte command).
    pub const INVAL_VERTEX_CACHE: u8 = 0x48;
    /// Load Blitting Processor register (`0x61`).
    pub const LOAD_BP_REG: u8 = 0x61;
    /// First primitive draw opcode (`0x80`).
    pub const PRIMITIVE_START: u8 = 0x80;
    /// Last primitive draw opcode (`0xBF`).
    pub const PRIMITIVE_END: u8 = 0xBF;
}

/// Initial pre-allocated staging capacity in bytes (64 KiB).
const INITIAL_FIFO_CAPACITY: usize = 64 * 1024;
/// Initial pre-allocated vertex decode buffer capacity.
const INITIAL_VERTEX_CAPACITY: usize = 4096;
/// Maximum nested `CALL_DL` depth (hardware forbids nesting; cap at 2 for safety).
const MAX_DL_DEPTH: u8 = 2;

/// Pre-allocated FIFO byte staging buffer preserving partial commands across WGP bursts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FifoBuffer {
    bytes: Vec<u8>,
    read_pos: usize,
}

impl Default for FifoBuffer {
    fn default() -> Self {
        Self { bytes: Vec::with_capacity(INITIAL_FIFO_CAPACITY), read_pos: 0 }
    }
}

impl Stateful for FifoBuffer {
    fn state(&mut self, io: &mut StateIo) {
        if !io.loading() {
            self.compact();
        }
        self.bytes.state(io);
        self.read_pos.state(io);
    }
}

impl FifoBuffer {
    /// Clears all buffered unread bytes while preserving allocated capacity.
    pub fn clear(&mut self) {
        self.bytes.clear();
        self.read_pos = 0;
    }

    /// Appends raw FIFO bytes into the staging buffer.
    pub fn push(&mut self, data: &[u8]) {
        if self.read_pos == self.bytes.len() {
            self.bytes.clear();
            self.read_pos = 0;
        }
        self.bytes.extend_from_slice(data);
    }

    /// Returns unread bytes currently buffered.
    #[must_use]
    pub fn unread(&self) -> &[u8] {
        &self.bytes[self.read_pos..]
    }

    /// Advances the read cursor by `n` consumed bytes during a drain loop.
    #[inline]
    pub fn advance(&mut self, n: usize) {
        self.read_pos = (self.read_pos + n).min(self.bytes.len());
    }

    /// Reclaims consumed buffer prefix once a drain loop finishes.
    #[inline]
    pub fn finish_drain(&mut self) {
        if self.read_pos == self.bytes.len() {
            self.bytes.clear();
            self.read_pos = 0;
        } else if self.read_pos >= 4096 && self.read_pos * 2 >= self.bytes.len() {
            self.compact();
        }
    }

    /// Advances the read cursor by `n` consumed bytes and compacts if needed.
    pub fn consume(&mut self, n: usize) {
        self.advance(n);
        self.finish_drain();
    }

    fn compact(&mut self) {
        if self.read_pos > 0 {
            let rem = self.bytes.len() - self.read_pos;
            self.bytes.copy_within(self.read_pos.., 0);
            self.bytes.truncate(rem);
            self.read_pos = 0;
        }
    }
}

/// Complete Flipper GX hardware state (CP + XF + BP + PE + FIFO staging).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GxState {
    /// Command Processor registers & VCD/VAT state.
    pub cp: CpState,
    /// Transform Unit matrices, lights, viewport, and projection state.
    pub xf: XfState,
    /// Blitting Processor registers and 1 MiB TMEM.
    pub bp: BpState,
    /// Pixel Engine registers and 640x528 EFB color/depth buffers.
    pub pe: PeState,
    /// Persistent streaming FIFO staging buffer for partial bursts.
    pub fifo: FifoBuffer,
    /// Count of vertex cache invalidations (`0x48`).
    pub vcache_invalidations: u64,
}

impl Stateful for GxState {
    fn state(&mut self, io: &mut StateIo) {
        io.section(*b"GXCP", 1, |io, _| self.cp.state(io));
        io.section(*b"GXXF", 1, |io, _| self.xf.state(io));
        io.section(*b"GXBP", 1, |io, _| self.bp.state(io));
        io.section(*b"GXPE", 1, |io, _| self.pe.state(io));
        io.section(*b"GXFF", 1, |io, _| {
            self.fifo.state(io);
            self.vcache_invalidations.state(io);
        });
    }
}

impl GxState {
    /// Resets all Flipper GX subsystems to power-on defaults.
    pub fn reset(&mut self) {
        self.cp.reset();
        self.xf.reset();
        self.bp.reset();
        self.pe.reset();
        self.fifo.clear();
        self.vcache_invalidations = 0;
    }

    /// Combined active PI interrupt mask (`PiIrq::CP | PiIrq::PE_TOKEN | PiIrq::PE_FINISH`).
    #[must_use]
    pub const fn irq_mask(&self) -> u32 {
        self.cp.irq_mask() | self.pe.irq_mask()
    }
}

/// Reusable Flipper GX frontend combining [`GxState`] with a pre-allocated
/// decoded-vertex scratch buffer for zero-allocation command dispatch into any
/// [`GxEventSink`].
#[derive(Clone, Debug)]
pub struct GxFrontend {
    /// Full hardware state of CP, XF, BP, PE, TMEM, and EFB.
    pub state: GxState,
    /// Pre-allocated vertex staging buffer shared across draw calls.
    vertex_scratch: Vec<InputVertex>,
}

impl Default for GxFrontend {
    fn default() -> Self {
        Self {
            state: GxState::default(),
            vertex_scratch: Vec::with_capacity(INITIAL_VERTEX_CAPACITY),
        }
    }
}

impl Stateful for GxFrontend {
    fn state(&mut self, io: &mut StateIo) {
        self.state.state(io);
    }
}

impl GxFrontend {
    /// Resets hardware state while preserving pre-allocated scratch capacities.
    pub fn reset(&mut self) {
        self.state.reset();
        self.vertex_scratch.clear();
    }

    /// Feeds raw FIFO bytes (such as a 32-byte WGP burst) and executes all
    /// complete commands into `sink`, retaining any trailing partial command.
    pub fn submit_fifo_to<S: GxEventSink>(&mut self, bytes: &[u8], mem1: &mut [u8], sink: &mut S) {
        self.state.fifo.push(bytes);
        self.drain_fifo(mem1, sink);
    }

    #[inline]
    fn drain_fifo<S: GxEventSink>(&mut self, mem1: &mut [u8], sink: &mut S) {
        loop {
            let consumed = self.step_fifo_slice(mem1, sink);
            if consumed == 0 {
                break;
            }
            self.state.fifo.advance(consumed);
        }
        self.state.fifo.finish_drain();
    }

    /// Drains the CP ring buffer in MEM1 from `fifo_read_ptr` while `GPReadEnable`
    /// is set, stopping at `fifo_breakpoint` (if `BPEnable`) or when `fifo_rw_distance == 0`.
    pub fn process_gp_fifo_to<S: GxEventSink>(&mut self, mem1: &mut [u8], sink: &mut S) {
        if mem1.is_empty() || (self.state.cp.ctrl & ctrl_bits::GP_READ_ENABLE) == 0 {
            self.state.cp.refresh_watermarks();
            return;
        }
        let base = self.state.cp.fifo_base & CP_ADDR_MASK;
        let end = self.state.cp.fifo_end & CP_ADDR_MASK;
        if end < base {
            return;
        }
        let ring_size = (end - base).saturating_add(32);
        let write_ptr = self.state.cp.fifo_write_ptr & CP_ADDR_MASK;
        let unlinked = (self.state.cp.ctrl & ctrl_bits::GP_LINK_ENABLE) == 0;
        // When an unlinked FIFO has wrapped (`wtPtr < rdPtr`), the GameCube SDK can write
        // a wrap-biased distance exceeding `ring_size` (e.g. `(PI_FIFO_WPTR - rdPtr) & mask`,
        // where `PI_FIFO_WPTR` carries wrap bit 29). Recompute the true unread ring distance
        // from `(read_ptr, write_ptr)` so the CP never reads past `write_ptr` into stale RAM.
        if unlinked && self.state.cp.fifo_rw_distance > ring_size {
            let r = self.state.cp.fifo_read_ptr & CP_ADDR_MASK;
            let dist = if write_ptr >= r {
                write_ptr - r
            } else if r >= base && r <= end && write_ptr >= base && write_ptr <= end {
                (end - r).saturating_add(32).saturating_add(write_ptr - base)
            } else {
                0
            };
            self.state.cp.fifo_rw_distance = dist & !31;
        }

        let bp_enabled = (self.state.cp.ctrl & ctrl_bits::BP_ENABLE) != 0;
        let bp_addr = self.state.cp.fifo_breakpoint;
        let mem_len = mem1.len();

        while self.state.cp.fifo_rw_distance >= 32 {
            let read_ptr = self.state.cp.fifo_read_ptr;
            if bp_enabled && read_ptr == bp_addr {
                self.state.cp.status |= status_bits::BREAKPOINT;
                break;
            }

            // Batch contiguous 32-byte MEM1 ring bursts up to ring wrap, breakpoint,
            // MEM1 end, or 4 KiB to avoid per-burst FIFO push/dispatch overhead.
            let rw_aligned = self.state.cp.fifo_rw_distance & !31;
            let to_end = if read_ptr <= end { (end - read_ptr).saturating_add(32) } else { 32 };
            let to_bp = if bp_enabled && bp_addr > read_ptr && bp_addr <= end {
                (bp_addr - read_ptr) & !31
            } else {
                u32::MAX
            };
            let to_write = if unlinked && write_ptr > read_ptr && write_ptr <= end {
                (write_ptr - read_ptr) & !31
            } else {
                u32::MAX
            };
            let rptr = (read_ptr as usize) % mem_len;
            let to_mem_end = mem_len - rptr;

            if to_mem_end < 32 {
                let mut chunk = [0u8; 32];
                chunk[..to_mem_end].copy_from_slice(&mem1[rptr..rptr + to_mem_end]);
                self.state.cp.fifo_read_ptr =
                    if read_ptr == end { base } else { read_ptr.wrapping_add(32) & CP_ADDR_MASK };
                self.state.cp.fifo_rw_distance -= 32;
                self.submit_fifo_to(&chunk, mem1, sink);
                continue;
            }

            let max_span = rw_aligned
                .min(to_end)
                .min(to_bp)
                .min(to_write)
                .min((to_mem_end & !31) as u32)
                .clamp(32, 4096);
            let span = max_span as usize;

            let next_ptr = if read_ptr.saturating_add(max_span) == end.saturating_add(32) {
                base
            } else {
                read_ptr.wrapping_add(max_span) & CP_ADDR_MASK
            };
            self.state.cp.fifo_read_ptr = next_ptr;
            self.state.cp.fifo_rw_distance -= max_span;

            self.state.fifo.push(&mem1[rptr..rptr + span]);
            self.drain_fifo(mem1, sink);
        }
        self.state.cp.refresh_watermarks();
    }

    fn step_fifo_slice<S: GxEventSink>(&mut self, mem1: &mut [u8], sink: &mut S) -> usize {
        // Parse command header without cloning unread data.
        let avail = self.state.fifo.unread().len();
        if avail == 0 {
            return 0;
        }
        let cmd = self.state.fifo.unread()[0];
        self.execute_command_from_fifo(cmd, mem1, sink, 0)
    }

    fn execute_command_from_fifo<S: GxEventSink>(
        &mut self,
        cmd: u8,
        mem1: &mut [u8],
        sink: &mut S,
        dl_depth: u8,
    ) -> usize {
        let data = self.state.fifo.unread();
        let avail = data.len();
        match cmd {
            opcode::NOP => {
                let mut count = 1;
                while count < avail && data[count] == opcode::NOP {
                    count += 1;
                }
                count
            }
            opcode::UNKNOWN_METRICS => 1,
            opcode::INVAL_VERTEX_CACHE => {
                self.state.vcache_invalidations += 1;
                1
            }
            opcode::LOAD_CP_REG => {
                if avail < 6 {
                    return 0;
                }
                let sub_cmd = data[1];
                let val = u32::from_be_bytes([data[2], data[3], data[4], data[5]]);
                self.state.cp.load_cp_reg(sub_cmd, val);
                6
            }
            opcode::LOAD_XF_REG => {
                if avail < 5 {
                    return 0;
                }
                let header = u32::from_be_bytes([data[1], data[2], data[3], data[4]]);
                let base_addr = (header & 0xFFFF) as u16;
                let count = (((header >> 16) & 0x0F) + 1) as u8;
                let total = 5 + usize::from(count) * 4;
                if avail < total {
                    return 0;
                }
                let words = &self.state.fifo.unread()[5..total];
                self.state.xf.load_xf_regs(base_addr, count, words);
                total
            }
            opcode::LOAD_INDX_A
            | opcode::LOAD_INDX_B
            | opcode::LOAD_INDX_C
            | opcode::LOAD_INDX_D => {
                if avail < 5 {
                    return 0;
                }
                let raw = u32::from_be_bytes([data[1], data[2], data[3], data[4]]);
                self.execute_indexed_xf_load(cmd, raw, mem1);
                5
            }
            opcode::CALL_DL => {
                if avail < 9 {
                    return 0;
                }
                let addr = u32::from_be_bytes([data[1], data[2], data[3], data[4]]) & !31;
                let size = u32::from_be_bytes([data[5], data[6], data[7], data[8]]) & !31;
                if dl_depth < MAX_DL_DEPTH && size > 0 && !mem1.is_empty() {
                    self.execute_display_list(addr, size, mem1, sink, dl_depth + 1);
                }
                9
            }
            opcode::LOAD_BP_REG => {
                if avail < 5 {
                    return 0;
                }
                let bp_reg = data[1];
                let val24 =
                    (u32::from(data[2]) << 16) | (u32::from(data[3]) << 8) | u32::from(data[4]);
                self.execute_bp_write(bp_reg, val24, mem1, sink);
                5
            }
            opcode::PRIMITIVE_START..=opcode::PRIMITIVE_END => {
                if avail < 3 {
                    return 0;
                }
                let prim = Primitive::from_opcode(cmd);
                let vat = cmd & 7;
                let num_verts = u16::from_be_bytes([data[1], data[2]]) as usize;
                let vtx_size = self.state.cp.vertex_size(vat) as usize;
                let total = 3 + num_verts * vtx_size;
                if avail < total {
                    return 0;
                }
                let vtx_bytes = &self.state.fifo.unread()[3..total];
                if !sink.needs_cpu_xf_transform() {
                    sink.on_draw_raw(
                        prim,
                        vat,
                        num_verts,
                        vtx_bytes,
                        &self.state.cp,
                        &self.state.xf,
                        &self.state.bp,
                        &mut self.state.pe,
                        mem1,
                    );
                } else {
                    self.state.cp.decode_vertices_into(
                        vtx_bytes,
                        num_verts,
                        vat,
                        mem1,
                        &mut self.vertex_scratch,
                    );
                    sink.on_draw(
                        DrawPacket { primitive: prim, vat, vertices: &self.vertex_scratch },
                        &self.state.cp,
                        &self.state.xf,
                        &self.state.bp,
                        &mut self.state.pe,
                        mem1,
                    );
                }
                total
            }
            _ => 1,
        }
    }

    fn execute_display_list<S: GxEventSink>(
        &mut self,
        addr: u32,
        size: u32,
        mem1: &mut [u8],
        sink: &mut S,
        dl_depth: u8,
    ) {
        let phys = (addr & BP_GC_ADDR_MASK) as usize;
        if mem1.is_empty() {
            return;
        }
        let start = phys % mem1.len();
        let len = (size as usize).min(mem1.len() - start);
        let end = start + len;

        // Zero-copy display-list execution straight from MEM1: only `BPMEM_TRIGGER_EFB_COPY`
        // (virtually never emitted inside a display list) requires `&mut mem1`, so we borrow
        // `mem1` immutably across the entire display list and drop the borrow only if an
        // EFB copy BP write is encountered.
        let mut pos = start;
        while pos < end {
            let mut deferred_efb_copy: Option<(u8, u32)> = None;
            {
                let dl = &mem1[..end];
                while pos < end {
                    let data = &dl[pos..];
                    let avail = data.len();
                    let cmd = data[0];
                    let consumed = match cmd {
                        opcode::NOP => {
                            let mut count = 1;
                            while count < avail && data[count] == opcode::NOP {
                                count += 1;
                            }
                            count
                        }
                        opcode::UNKNOWN_METRICS => 1,
                        opcode::INVAL_VERTEX_CACHE => {
                            self.state.vcache_invalidations += 1;
                            1
                        }
                        opcode::LOAD_CP_REG => {
                            if avail < 6 {
                                break;
                            }
                            let sub_cmd = data[1];
                            let val = u32::from_be_bytes([data[2], data[3], data[4], data[5]]);
                            self.state.cp.load_cp_reg(sub_cmd, val);
                            6
                        }
                        opcode::LOAD_XF_REG => {
                            if avail < 5 {
                                break;
                            }
                            let header = u32::from_be_bytes([data[1], data[2], data[3], data[4]]);
                            let base_addr = (header & 0xFFFF) as u16;
                            let count = (((header >> 16) & 0x0F) + 1) as u8;
                            let total = 5 + usize::from(count) * 4;
                            if avail < total {
                                break;
                            }
                            self.state.xf.load_xf_regs(base_addr, count, &data[5..total]);
                            total
                        }
                        opcode::LOAD_INDX_A
                        | opcode::LOAD_INDX_B
                        | opcode::LOAD_INDX_C
                        | opcode::LOAD_INDX_D => {
                            if avail < 5 {
                                break;
                            }
                            let raw = u32::from_be_bytes([data[1], data[2], data[3], data[4]]);
                            self.execute_indexed_xf_load(cmd, raw, mem1);
                            5
                        }
                        opcode::CALL_DL => {
                            if avail < 9 {
                                break;
                            }
                            let _ = dl_depth;
                            9
                        }
                        opcode::LOAD_BP_REG => {
                            if avail < 5 {
                                break;
                            }
                            let bp_reg = data[1];
                            let val24 = (u32::from(data[2]) << 16)
                                | (u32::from(data[3]) << 8)
                                | u32::from(data[4]);
                            if bp_reg == crate::bp::reg::TRIGGER_EFB_COPY {
                                deferred_efb_copy = Some((bp_reg, val24));
                                pos += 5;
                                break;
                            }
                            self.execute_bp_write_ro(bp_reg, val24, mem1, sink);
                            5
                        }
                        opcode::PRIMITIVE_START..=opcode::PRIMITIVE_END => {
                            if avail < 3 {
                                break;
                            }
                            let prim = Primitive::from_opcode(cmd);
                            let vat = cmd & 7;
                            let num_verts = u16::from_be_bytes([data[1], data[2]]) as usize;
                            let vtx_size = self.state.cp.vertex_size(vat) as usize;
                            let total = 3 + num_verts * vtx_size;
                            if avail < total {
                                break;
                            }
                            let vtx_bytes = &data[3..total];
                            if !sink.needs_cpu_xf_transform() {
                                sink.on_draw_raw(
                                    prim,
                                    vat,
                                    num_verts,
                                    vtx_bytes,
                                    &self.state.cp,
                                    &self.state.xf,
                                    &self.state.bp,
                                    &mut self.state.pe,
                                    mem1,
                                );
                            } else {
                                self.state.cp.decode_vertices_into(
                                    vtx_bytes,
                                    num_verts,
                                    vat,
                                    mem1,
                                    &mut self.vertex_scratch,
                                );
                                sink.on_draw(
                                    DrawPacket {
                                        primitive: prim,
                                        vat,
                                        vertices: &self.vertex_scratch,
                                    },
                                    &self.state.cp,
                                    &self.state.xf,
                                    &self.state.bp,
                                    &mut self.state.pe,
                                    mem1,
                                );
                            }
                            total
                        }
                        _ => 1,
                    };
                    pos += consumed;
                }
            }
            if let Some((bp_reg, val24)) = deferred_efb_copy {
                self.execute_bp_write(bp_reg, val24, mem1, sink);
            } else {
                break;
            }
        }
    }

    fn execute_bp_write_ro<S: GxEventSink>(
        &mut self,
        bp_reg: u8,
        val24: u32,
        mem1: &[u8],
        sink: &mut S,
    ) {
        let effect = self.state.bp.write_reg(bp_reg, val24);
        match effect {
            BpSideEffect::None | BpSideEffect::TriggerEfbCopy => {}
            BpSideEffect::DrawDone => {
                self.state.pe.set_finish();
                sink.on_draw_done();
            }
            BpSideEffect::Token { token, raise_irq } => {
                self.state.pe.set_token(token, raise_irq);
                sink.on_pe_token(token, raise_irq);
            }
            BpSideEffect::ClearBBox { vertical, first, second } => {
                self.state.pe.bbox_active = true;
                if !vertical {
                    self.state.pe.bbox[0] = first;
                    self.state.pe.bbox[1] = second;
                } else {
                    self.state.pe.bbox[2] = first;
                    self.state.pe.bbox[3] = second;
                }
            }
            BpSideEffect::ClearPixelPerf => {
                self.state.pe.perf_counters = [0; 6];
            }
            BpSideEffect::PreloadTmem => {
                self.state.bp.preload_tmem_from_mem1(mem1);
                sink.on_tmem_preload(&self.state.bp);
            }
            BpSideEffect::LoadTlut => {
                self.state.bp.load_tlut_from_mem1(mem1);
                sink.on_tlut_load(&self.state.bp);
            }
            BpSideEffect::InvalidateTex => {
                sink.on_tex_invalidate(&self.state.bp);
            }
        }
    }

    fn execute_indexed_xf_load(&mut self, cmd: u8, raw: u32, mem1: &[u8]) {
        let index = raw >> 16;
        let xf_addr = (raw & 0x0FFF) as u16;
        let count = (((raw >> 12) & 0x0F) + 1) as u8;
        let arr = CpArray::from_index((cmd / 8) + 8);
        let mem_addr = self.state.cp.array_addr(arr, index);
        if mem1.is_empty() {
            return;
        }
        let byte_len = usize::from(count) * 4;
        let start = mem_addr % mem1.len();
        let avail = byte_len.min(mem1.len() - start);
        self.state.xf.load_xf_regs(xf_addr, (avail / 4) as u8, &mem1[start..start + avail]);
    }

    fn execute_bp_write<S: GxEventSink>(
        &mut self,
        bp_reg: u8,
        val24: u32,
        mem1: &mut [u8],
        sink: &mut S,
    ) {
        let effect = self.state.bp.write_reg(bp_reg, val24);
        match effect {
            BpSideEffect::None => {}
            BpSideEffect::DrawDone => {
                self.state.pe.set_finish();
                sink.on_draw_done();
            }
            BpSideEffect::Token { token, raise_irq } => {
                self.state.pe.set_token(token, raise_irq);
                sink.on_pe_token(token, raise_irq);
            }
            BpSideEffect::TriggerEfbCopy => {
                if let Some(req) = build_efb_copy_request(&self.state.bp) {
                    if req.copy_to_xfb {
                        self.state.pe.bbox_active = false;
                    }
                    sink.on_efb_copy(&req, &self.state.bp, &mut self.state.pe, mem1);
                    if req.clear && sink.needs_cpu_efb_clear() {
                        self.state.pe.clear_rect(
                            req.src_left,
                            req.src_top,
                            req.src_left.saturating_add(req.src_width),
                            req.src_top.saturating_add(req.src_height),
                            &self.state.bp,
                        );
                    }
                }
            }
            BpSideEffect::ClearBBox { vertical, first, second } => {
                self.state.pe.bbox_active = true;
                if !vertical {
                    self.state.pe.bbox[0] = first;
                    self.state.pe.bbox[1] = second;
                } else {
                    self.state.pe.bbox[2] = first;
                    self.state.pe.bbox[3] = second;
                }
            }
            BpSideEffect::ClearPixelPerf => {
                self.state.pe.perf_counters = [0; 6];
            }
            BpSideEffect::PreloadTmem => {
                self.state.bp.preload_tmem_from_mem1(mem1);
                sink.on_tmem_preload(&self.state.bp);
            }
            BpSideEffect::LoadTlut => {
                self.state.bp.load_tlut_from_mem1(mem1);
                sink.on_tlut_load(&self.state.bp);
            }
            BpSideEffect::InvalidateTex => {
                sink.on_tex_invalidate(&self.state.bp);
            }
        }
    }
}

fn build_efb_copy_request(bp: &BpState) -> Option<EfbCopyRequest> {
    let tl = bp.regs[reg::EFB_TL as usize];
    let wh = bp.regs[reg::EFB_WH as usize];
    let left = (tl & 0x3FF) as u16;
    let top = ((tl >> 10) & 0x3FF) as u16;
    if left >= EFB_WIDTH || top >= EFB_HEIGHT {
        return None;
    }
    let raw_w = ((wh & 0x3FF) + 1) as u16;
    let raw_h = (((wh >> 10) & 0x3FF) + 1) as u16;
    let width = raw_w.min(EFB_WIDTH - left);
    let height = raw_h.min(EFB_HEIGHT - top);

    let trig = bp.regs[reg::TRIGGER_EFB_COPY as usize];
    let clamp_top = (trig & 1) != 0;
    let clamp_bottom = ((trig >> 1) & 1) != 0;
    let gamma = match (trig >> 7) & 3 {
        0 => 1.0,
        1 => 1.7,
        _ => 2.2,
    };
    let half_scale = ((trig >> 9) & 1) != 0;
    let scale_invert = ((trig >> 10) & 1) != 0;
    let clear = ((trig >> 11) & 1) != 0;
    let copy_to_xfb = ((trig >> 14) & 1) != 0;
    let intensity_fmt = ((trig >> 15) & 1) != 0;
    let auto_conv = ((trig >> 16) & 1) != 0;

    let raw_yscale = (bp.regs[reg::COPY_Y_SCALE as usize] & 0x1FF).max(1) as f32;
    let y_scale = if copy_to_xfb {
        if scale_invert { 256.0 / raw_yscale } else { raw_yscale / 256.0 }
    } else {
        1.0
    };

    Some(EfbCopyRequest {
        dest_addr: (bp.regs[reg::EFB_ADDR as usize] << 5) & BP_GC_ADDR_MASK,
        dest_stride: bp.regs[reg::EFB_STRIDE as usize] << 5,
        src_left: left,
        src_top: top,
        src_width: width,
        src_height: height,
        copy_to_xfb,
        format: EfbCopyFormat::from_copy_reg(trig),
        clear,
        half_scale: !copy_to_xfb && half_scale,
        intensity_yuv: !copy_to_xfb && intensity_fmt && auto_conv,
        is_depth: bp.pixel_format() == PixelFormat::Z24,
        y_scale,
        gamma,
        clamp_top,
        clamp_bottom,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::events::NoopSink;

    #[test]
    fn unlinked_wrapped_fifo_with_wrap_biased_distance_stops_at_write_ptr() {
        let mut fe = GxFrontend::default();
        let mut mem1 = vec![0xFFu8; 0x2000];
        let base = 0x1000u32;
        let end = 0x1060u32; // 128-byte ring: slots at 0x1000, 0x1020, 0x1040, 0x1060
        let rptr = 0x1060u32;
        let wptr = 0x1020u32; // wrapped around past end -> base

        // Fill valid unread region [0x1060, 0x1080) and [0x1000, 0x1020) with NOPs and a
        // DRAW_DONE command; fill stale region [0x1020, 0x1060) with bogus primitive header.
        for b in &mut mem1[0x1060..0x1080] {
            *b = opcode::NOP;
        }
        for b in &mut mem1[0x1000..0x1020] {
            *b = opcode::NOP;
        }
        mem1[0x1000] = opcode::LOAD_BP_REG;
        mem1[0x1001] = reg::SET_DRAW_DONE;
        mem1[0x1002] = 0;
        mem1[0x1003] = 0;
        mem1[0x1004] = 2;
        // Stale RAM right at wptr: would stall the FIFO forever if CP reads past wptr.
        mem1[0x1020] = 0xBD;
        mem1[0x1021] = 0xCC;
        mem1[0x1022] = 0xCC;

        fe.state.cp.fifo_base = base;
        fe.state.cp.fifo_end = end;
        fe.state.cp.fifo_read_ptr = rptr;
        fe.state.cp.fifo_write_ptr = wptr;
        // Simulate wrap-biased distance from `(PI_FIFO_WPTR - rdPtr) & CP_ADDR_MASK`
        // where `PI_FIFO_WPTR` carried bit 29 (matching Super Monkey Ball 2).
        fe.state.cp.fifo_rw_distance = ((0x2000_0000u32 | wptr).wrapping_sub(rptr)) & CP_ADDR_MASK;
        fe.state.cp.ctrl = ctrl_bits::GP_READ_ENABLE; // unlinked (`GP_LINK_ENABLE == 0`)

        let mut sink = NoopSink;
        fe.process_gp_fifo_to(&mut mem1, &mut sink);

        assert_eq!(fe.state.cp.fifo_read_ptr, wptr);
        assert_eq!(fe.state.cp.fifo_rw_distance, 0);
        assert!(fe.state.fifo.unread().is_empty());
        assert!(fe.state.pe.finish_irq);
    }
}
