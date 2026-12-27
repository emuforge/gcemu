//! Flipper Video Interface (VI, `0x0C00_2000`).
//!
//! Implements NTSC (480i/480p 59.94 Hz), PAL (576i 50 Hz), and PAL60 (59.94 Hz)
//! display timing, live beam position counters, four programmable display
//! interrupts (`DI0..3` -> `PiIrq::VI`), SI poll cadence notifications, and
//! zero-allocation BT.601 YUV422 (`YUYV`) -> RGBA8 XFB scanout with progressive
//! and Bob/Blend/Weave deinterlacing.

use forge_state::{StateIo, Stateful};
use gc_types::{Cycle, DeinterlaceMode, GEKKO_HZ, NEVER, PowerOn, Region, Timed, VideoStandard};

/// VI register offsets relative to `0x0C00_2000`.
pub mod reg {
    /// Vertical Timing Register (`0x00`).
    pub const VERTICAL_TIMING: u32 = 0x00;
    /// Display Configuration Register (`0x02`).
    pub const CONTROL: u32 = 0x02;
    /// Horizontal Timing 0 high (`0x04`) and low (`0x06`).
    pub const H_TIMING_0_HI: u32 = 0x04;
    /// Horizontal Timing 0 low (`0x06`).
    pub const H_TIMING_0_LO: u32 = 0x06;
    /// Horizontal Timing 1 high (`0x08`).
    pub const H_TIMING_1_HI: u32 = 0x08;
    /// Horizontal Timing 1 low (`0x0A`).
    pub const H_TIMING_1_LO: u32 = 0x0A;
    /// Odd field VBlank timing high (`0x0C`).
    pub const VBLANK_ODD_HI: u32 = 0x0C;
    /// Odd field VBlank timing low (`0x0E`).
    pub const VBLANK_ODD_LO: u32 = 0x0E;
    /// Even field VBlank timing high (`0x10`).
    pub const VBLANK_EVEN_HI: u32 = 0x10;
    /// Even field VBlank timing low (`0x12`).
    pub const VBLANK_EVEN_LO: u32 = 0x12;
    /// Odd field burst blanking high (`0x14`).
    pub const BURST_ODD_HI: u32 = 0x14;
    /// Odd field burst blanking low (`0x16`).
    pub const BURST_ODD_LO: u32 = 0x16;
    /// Even field burst blanking high (`0x18`).
    pub const BURST_EVEN_HI: u32 = 0x18;
    /// Even field burst blanking low (`0x1A`).
    pub const BURST_EVEN_LO: u32 = 0x1A;
    /// Top Left XFB pointer high (`0x1C`).
    pub const TFBL_HI: u32 = 0x1C;
    /// Top Left XFB pointer low (`0x1E`).
    pub const TFBL_LO: u32 = 0x1E;
    /// Top Right 3D XFB pointer high (`0x20`).
    pub const TFBR_HI: u32 = 0x20;
    /// Top Right 3D XFB pointer low (`0x22`).
    pub const TFBR_LO: u32 = 0x22;
    /// Bottom Left XFB pointer high (`0x24`).
    pub const BFBL_HI: u32 = 0x24;
    /// Bottom Left XFB pointer low (`0x26`).
    pub const BFBL_LO: u32 = 0x26;
    /// Bottom Right 3D XFB pointer high (`0x28`).
    pub const BFBR_HI: u32 = 0x28;
    /// Bottom Right 3D XFB pointer low (`0x2A`).
    pub const BFBR_LO: u32 = 0x2A;
    /// Vertical Beam Position (`0x2C`, 1-based).
    pub const VERTICAL_BEAM: u32 = 0x2C;
    /// Horizontal Beam Position (`0x2E`, 1-based).
    pub const HORIZONTAL_BEAM: u32 = 0x2E;
    /// Display Interrupt 0 (Pre-Retrace) high (`0x30`).
    pub const DI0_HI: u32 = 0x30;
    /// Display Interrupt 0 low (`0x32`).
    pub const DI0_LO: u32 = 0x32;
    /// Display Interrupt 1 (Post-Retrace) high (`0x34`).
    pub const DI1_HI: u32 = 0x34;
    /// Display Interrupt 1 low (`0x36`).
    pub const DI1_LO: u32 = 0x36;
    /// Display Interrupt 2 high (`0x38`).
    pub const DI2_HI: u32 = 0x38;
    /// Display Interrupt 2 low (`0x3A`).
    pub const DI2_LO: u32 = 0x3A;
    /// Display Interrupt 3 high (`0x3C`).
    pub const DI3_HI: u32 = 0x3C;
    /// Display Interrupt 3 low (`0x3E`).
    pub const DI3_LO: u32 = 0x3E;
    /// Display Latch 0 high (`0x40`).
    pub const LATCH0_HI: u32 = 0x40;
    /// Display Latch 0 low (`0x42`).
    pub const LATCH0_LO: u32 = 0x42;
    /// Display Latch 1 high (`0x44`).
    pub const LATCH1_HI: u32 = 0x44;
    /// Display Latch 1 low (`0x46`).
    pub const LATCH1_LO: u32 = 0x46;
    /// Picture configuration: scaling width/stride (`0x48`).
    pub const HSW: u32 = 0x48;
    /// Horizontal scaling register (`0x4A`).
    pub const HSR: u32 = 0x4A;
    /// Filter coefficient 0 high (`0x4C`).
    pub const FCT0_HI: u32 = 0x4C;
    /// Filter coefficient 6 low (`0x66`).
    pub const FCT6_LO: u32 = 0x66;
    /// Unknown anti-aliasing register high (`0x68`).
    pub const UNK_AA_HI: u32 = 0x68;
    /// Unknown anti-aliasing register low (`0x6A`).
    pub const UNK_AA_LO: u32 = 0x6A;
    /// VI clock select (`0x6C`: `0` = 27 MHz, `1` = 54 MHz).
    pub const CLOCK: u32 = 0x6C;
    /// Digital TV / component cable status (`0x6E`).
    pub const DTV_STATUS: u32 = 0x6E;
    /// Horizontal stepping / source framebuffer width (`0x70`).
    pub const FBWIDTH: u32 = 0x70;
    /// Border horizontal blank end (`0x72`).
    pub const BORDER_BLANK_END: u32 = 0x72;
    /// Border horizontal blank start (`0x74`).
    pub const BORDER_BLANK_START: u32 = 0x74;
}

/// Number of half-lines after VSync before the first SI poll completes.
const NUM_HALF_LINES_FOR_SI_POLL: u32 = 15;

/// VI base video clock frequencies (`0` = 27 MHz interlaced, `1` = 54 MHz progressive).
const CLOCK_FREQUENCIES: [u64; 2] = [27_000_000, 54_000_000];

/// Events produced by advancing VI half-lines inside [`VideoInterface::catch_up`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ViStepEvents {
    /// Number of SI poll trigger half-lines crossed during this advance.
    pub si_polls: u32,
    /// True if a video field finished scanning out during this advance.
    pub field_finished: bool,
    /// True if the completed field was the even (bottom) field.
    pub finished_even_field: bool,
}

/// Flipper Video Interface (`0x0C00_2000`) state and scanout converter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VideoInterface {
    /// `VI_VERTICAL_TIMING` (`0x00`: `EQU` bits 0..3, `ACV` bits 4..13).
    pub vertical_timing: u16,
    /// `VI_CONTROL_REGISTER` (`0x02`: `ENB`, `RST`, `NIN`, `DLR`, `LE0`, `LE1`, `FMT`).
    pub control: u16,
    /// `VI_HORIZONTAL_TIMING_0` (`0x04`/`0x06`: `HLW` bits 0..9).
    pub h_timing_0: u32,
    /// `VI_HORIZONTAL_TIMING_1` (`0x08`/`0x0A`).
    pub h_timing_1: u32,
    /// `VI_VBLANK_TIMING_ODD` (`0x0C`/`0x0E`: `PRB` bits 0..9, `PSB` bits 16..25).
    pub vblank_odd: u32,
    /// `VI_VBLANK_TIMING_EVEN` (`0x10`/`0x12`: `PRB` bits 0..9, `PSB` bits 16..25).
    pub vblank_even: u32,
    /// `VI_BURST_BLANKING_ODD` (`0x14`/`0x16`).
    pub burst_odd: u32,
    /// `VI_BURST_BLANKING_EVEN` (`0x18`/`0x1A`).
    pub burst_even: u32,
    /// `VI_FB_LEFT_TOP` (`0x1C`/`0x1E`).
    pub xfb_top: u32,
    /// `VI_FB_LEFT_BOTTOM` (`0x24`/`0x26`).
    pub xfb_bottom: u32,
    /// `VI_FB_RIGHT_TOP` (`0x20`/`0x22`).
    pub xfb_3d_top: u32,
    /// `VI_FB_RIGHT_BOTTOM` (`0x28`/`0x2A`).
    pub xfb_3d_bottom: u32,
    /// Four programmable display interrupt registers (`DI0..3`).
    pub di: [u32; 4],
    /// Two display latch registers (`DL0..1`).
    pub latch: [u32; 2],
    /// `VI_HSCALEW` (`0x48`: `STD` bits 0..7, `WPL` bits 8..14).
    pub picture_config: u16,
    /// `VI_HSCALER` (`0x4A`).
    pub h_scaling: u16,
    /// Seven 32-bit copy filter coefficient registers (`0x4C..0x66`).
    pub filter_coefs: [u32; 7],
    /// Unknown anti-aliasing register (`0x68`/`0x6A`).
    pub unk_aa: u32,
    /// `VI_CLOCK` (`0x6C`: `0` = 27 MHz, `1` = 54 MHz).
    pub clock: u16,
    /// `VI_DTV_STATUS` (`0x6E`: bit 0 = component cable, bit 1 = NTSC-J).
    pub dtv_status: u16,
    /// `VI_FBWIDTH` (`0x70`).
    pub fb_width: u16,
    /// `VI_BORDER_BLANK` (`0x72`/`0x74`).
    pub border_blank: u32,

    /// Current cycle timestamp of the VI half-line state machine.
    pub cycle: Cycle,
    /// Cycle timestamp when the current half-line began.
    pub half_line_start_cycle: Cycle,
    /// Cycle timestamp when the current full scanline began.
    pub line_start_cycle: Cycle,
    /// Current 0-based half-line index within the full two-field frame.
    pub half_line_count: u32,
    /// Half-line index at which the next SI controller poll should trigger.
    pub next_si_poll_half_line: u32,
    /// Total completed video fields since power-on.
    pub field_count: u64,
    /// Cached SI `POLL.X` value (scanlines per SI poll, updated by SI writes).
    pub si_poll_x_lines: u32,

    /// Derived active-region half-line indices (recomputed from timing registers).
    odd_first_hl: u32,
    odd_last_hl: u32,
    even_first_hl: u32,
    even_last_hl: u32,

    /// Non-serialized reusable previous-field RGBA buffer for Blend/Weave deinterlacing.
    prev_field_rgba: Vec<u8>,
    prev_field_dims: (u32, u32),
}

impl Default for VideoInterface {
    fn default() -> Self {
        Self::new(VideoStandard::Ntsc, PowerOn::default())
    }
}

impl VideoInterface {
    /// Creates a powered-on Video Interface configured with the preset for
    /// `standard` and `power_on`.
    #[must_use]
    pub fn new(standard: VideoStandard, power_on: PowerOn) -> Self {
        let mut vi = Self {
            vertical_timing: 0,
            control: 0,
            h_timing_0: 0,
            h_timing_1: 0,
            vblank_odd: 0,
            vblank_even: 0,
            burst_odd: 0,
            burst_even: 0,
            xfb_top: 0,
            xfb_bottom: 0,
            xfb_3d_top: 0,
            xfb_3d_bottom: 0,
            di: [0; 4],
            latch: [0; 2],
            picture_config: 0,
            h_scaling: 0,
            filter_coefs: [0; 7],
            unk_aa: 0,
            clock: 0,
            dtv_status: 0,
            fb_width: 0,
            border_blank: 0,
            cycle: 0,
            half_line_start_cycle: 0,
            line_start_cycle: 0,
            half_line_count: 0,
            next_si_poll_half_line: NUM_HALF_LINES_FOR_SI_POLL,
            field_count: 0,
            si_poll_x_lines: 492,
            odd_first_hl: 0,
            odd_last_hl: 0,
            even_first_hl: 0,
            even_last_hl: 0,
            prev_field_rgba: Vec::new(),
            prev_field_dims: (0, 0),
        };
        vi.apply_preset(standard, power_on);
        vi
    }

    /// Applies authentic GameCube BS2/IPL hardware presets for NTSC, PAL, or PAL60.
    pub fn apply_preset(&mut self, standard: VideoStandard, power_on: PowerOn) {
        let is_pal50 = standard.is_pal50();
        let progressive = !is_pal50 && power_on.progressive_scan;

        // EQU = 6 (NTSC) / 5 (PAL), ACV = 240 (NTSC) / 287 (PAL)
        let equ: u16 = if is_pal50 { 5 } else { 6 };
        let acv: u16 = if is_pal50 { 287 } else { 240 };
        self.vertical_timing = equ | (acv << 4);

        // ENB=1, RST=0, NIN=(progressive), FMT=(0=NTSC, 1=PAL)
        let fmt: u16 = if is_pal50 { 1 } else { 0 };
        let nin: u16 = u16::from(progressive);
        self.control = 1 | (nin << 2) | (fmt << 8);

        // HLW = 429 (NTSC) / 432 (PAL), HCE = 105, HCS = 71
        let hlw: u32 = if is_pal50 { 432 } else { 429 };
        self.h_timing_0 = hlw | (105 << 16) | (71 << 24);
        self.h_timing_1 = 64 | (162 << 7) | (373 << 17);

        if is_pal50 {
            // PAL 576i: 3*5 + 35 + 574 + 1 = 625 half-lines/field (1250/frame)
            self.vblank_odd = 35 | (1 << 16);
            self.vblank_even = 36;
        } else if progressive {
            // NTSC 480p: 3*6 + 48 + 480*2 + 6 = 1050 half-lines/frame at 54 MHz
            self.vertical_timing = 6 | (480u16 << 4);
            self.vblank_odd = 48 | (24 << 16);
            self.vblank_even = 48 | (24 << 16);
        } else {
            // NTSC 480i: 3*6 + 24 + 480 + 3 = 525 half-lines/field (1050/frame)
            self.vblank_odd = 24 | (3 << 16);
            self.vblank_even = 25 | (2 << 16);
        }

        self.burst_odd = 12 | (520 << 5) | (12 << 16) | (520 << 21);
        self.burst_even = 13 | (519 << 5) | (13 << 16) | (519 << 21);

        self.xfb_top = 0;
        self.xfb_bottom = 0;
        self.xfb_3d_top = 0;
        self.xfb_3d_bottom = 0;

        // Pre-retrace (DI0) at (430, 263) masked on; Post-retrace (DI1) at (1, 1) masked on.
        self.di[0] = 430 | (263 << 16) | (1 << 28);
        self.di[1] = 1 | (1 << 16) | (1 << 28);
        self.di[2] = 0;
        self.di[3] = 0;
        self.latch = [0; 2];

        // Default 640-pixel wide XFB (WPL = 40, STD = 40 -> 640 * 2 = 1280 bytes/row).
        self.picture_config = 40 | (40 << 8);
        self.h_scaling = 0;
        self.filter_coefs = [0; 7];
        self.unk_aa = 0;

        // 54 MHz clock for progressive scan, 27 MHz for interlaced.
        self.clock = u16::from(progressive);
        self.dtv_status = u16::from(power_on.progressive_scan)
            | (u16::from(power_on.region == Region::NtscJ) << 1);
        self.fb_width = 0;
        self.border_blank = 0;

        self.cycle = 0;
        self.half_line_start_cycle = 0;
        self.line_start_cycle = 0;
        self.half_line_count = 0;
        self.next_si_poll_half_line = NUM_HALF_LINES_FOR_SI_POLL;
        self.field_count = 0;
        self.prev_field_rgba.clear();
        self.prev_field_dims = (0, 0);
        self.update_parameters();
    }

    /// Returns `true` when any of `DI0..3` has both `IR_INT` (bit 31) and `IR_MASK` (bit 28) set.
    #[inline]
    #[must_use]
    pub const fn irq_pending(&self) -> bool {
        let mut i = 0;
        while i < 4 {
            let reg = self.di[i];
            if (reg & (1 << 31)) != 0 && (reg & (1 << 28)) != 0 {
                return true;
            }
            i += 1;
        }
        false
    }

    /// Returns the decoded top (odd field / progressive) physical XFB address in MEM1.
    #[inline]
    #[must_use]
    pub const fn xfb_address_top(&self) -> u32 {
        let fbb = self.xfb_top & 0x00FF_FFFF;
        if (self.xfb_top & (1 << 28)) != 0 { fbb << 5 } else { fbb }
    }

    /// Returns the decoded bottom (even field) physical XFB address in MEM1.
    #[inline]
    #[must_use]
    pub const fn xfb_address_bottom(&self) -> u32 {
        let fbb = self.xfb_bottom & 0x00FF_FFFF;
        // Hardware connects bottom POFF to top POFF.
        if (self.xfb_top & (1 << 28)) != 0 { fbb << 5 } else { fbb }
    }

    /// Half-line width register (`HLW`, clamped >= 1 to avoid divide-by-zero).
    #[inline]
    #[must_use]
    pub const fn hlw(&self) -> u32 {
        let raw = self.h_timing_0 & 0x3FF;
        if raw == 0 { 429 } else { raw }
    }

    /// Gekko CPU cycles per video sample (`36` at 27 MHz, `18` at 54 MHz).
    #[inline]
    #[must_use]
    pub const fn ticks_per_sample(&self) -> u64 {
        (2 * GEKKO_HZ) / CLOCK_FREQUENCIES[(self.clock & 1) as usize]
    }

    /// Gekko CPU cycles per VI half-line.
    #[inline]
    #[must_use]
    pub const fn ticks_per_half_line(&self) -> u64 {
        self.ticks_per_sample() * self.hlw() as u64
    }

    /// Number of half-lines in the odd field.
    #[inline]
    #[must_use]
    pub const fn half_lines_per_odd_field(&self) -> u32 {
        let equ = (self.vertical_timing & 0xF) as u32;
        let acv = ((self.vertical_timing >> 4) & 0x3FF) as u32;
        let prb = self.vblank_odd & 0x3FF;
        let psb = (self.vblank_odd >> 16) & 0x3FF;
        let total = 3 * equ + prb + 2 * acv + psb;
        if total == 0 { 525 } else { total }
    }

    /// Number of half-lines in the even field.
    #[inline]
    #[must_use]
    pub const fn half_lines_per_even_field(&self) -> u32 {
        let equ = (self.vertical_timing & 0xF) as u32;
        let acv = ((self.vertical_timing >> 4) & 0x3FF) as u32;
        let prb = self.vblank_even & 0x3FF;
        let psb = (self.vblank_even >> 16) & 0x3FF;
        let total = 3 * equ + prb + 2 * acv + psb;
        if total == 0 { 525 } else { total }
    }

    /// Total half-lines across one full two-field VI cycle (odd + even fields).
    ///
    /// Matches Dolphin `VideoInterface.cpp`: `half_line_count` always spans both
    /// fields (e.g. `1050` in 480i, `1250` in 576i, `2100` in 480p at 54 MHz),
    /// firing field completion at both `odd_last_hl` and `even_last_hl`.
    #[inline]
    #[must_use]
    pub const fn total_half_lines(&self) -> u32 {
        self.half_lines_per_odd_field() + self.half_lines_per_even_field()
    }

    /// Returns true if VI XFB scanout is non-interlaced / progressive
    /// (`DCR.NIN == 1` or `CLOCK == 1`).
    #[inline]
    #[must_use]
    pub const fn is_non_interlaced(&self) -> bool {
        (self.control & (1 << 2)) != 0 || (self.clock & 1) != 0
    }

    /// Recomputes derived field active half-line boundaries after timing register writes.
    pub fn update_parameters(&mut self) {
        let equ_hl = 3 * u32::from(self.vertical_timing & 0xF);
        let acv_hl = 2 * u32::from((self.vertical_timing >> 4) & 0x3FF);
        let odd_prb = self.vblank_odd & 0x3FF;
        let odd_psb = (self.vblank_odd >> 16) & 0x3FF;
        let even_prb = self.vblank_even & 0x3FF;
        let even_psb = (self.vblank_even >> 16) & 0x3FF;

        self.odd_first_hl = equ_hl + odd_prb;
        let odd_end = self.odd_first_hl + acv_hl;
        self.odd_last_hl = odd_end.saturating_sub(1);

        let odd_even_psb_diff = odd_psb as i64 - even_psb as i64;
        let even_start =
            (i64::from(odd_end + odd_psb + equ_hl + even_prb) - odd_even_psb_diff).max(0) as u32;
        self.even_first_hl = even_start;
        self.even_last_hl = even_start.saturating_add(acv_hl).saturating_sub(1);
    }

    /// Returns the 1-based vertical beam position (`VI_VERTICAL_BEAM_POSITION`)
    /// at the most recently stepped VI half-line.
    #[inline]
    #[must_use]
    pub const fn vertical_beam_position(&self) -> u16 {
        (1 + self.half_line_count / 2) as u16
    }

    /// Returns the live 1-based vertical beam position (`VI_VERTICAL_BEAM_POSITION`)
    /// at Gekko cycle `now` without advancing or consuming VI half-line events.
    #[inline]
    #[must_use]
    pub fn vertical_beam_position_at(&self, now: Cycle) -> u16 {
        let tphl = self.ticks_per_half_line().max(1);
        let elapsed = now.saturating_sub(self.half_line_start_cycle);
        let delta_hl = elapsed / tphl;
        let total = u64::from(self.total_half_lines().max(1));
        let hl = ((u64::from(self.half_line_count) + delta_hl) % total) as u32;
        (1 + hl / 2) as u16
    }

    /// Returns the live 1-based horizontal beam position (`VI_HORIZONTAL_BEAM_POSITION`)
    /// at Gekko cycle `now` without advancing or consuming VI half-line events.
    #[inline]
    #[must_use]
    pub fn horizontal_beam_position(&self, now: Cycle) -> u16 {
        let hlw = u64::from(self.hlw());
        let tphl = self.ticks_per_half_line().max(1);
        let elapsed_hl = now.saturating_sub(self.half_line_start_cycle);
        let delta_hl = elapsed_hl / tphl;
        let total = u64::from(self.total_half_lines().max(1));
        let hl = ((u64::from(self.half_line_count) + delta_hl) % total) as u32;
        let rem_in_hl = elapsed_hl % tphl;
        let elapsed_in_line =
            if (hl & 1) == 0 { rem_in_hl } else { tphl.saturating_add(rem_in_hl) };
        let val = 1 + (hlw.saturating_mul(elapsed_in_line) / tphl);
        val.clamp(1, hlw * 2) as u16
    }

    /// Advances VI half-lines lazily up to `to` and reports crossed SI poll and
    /// field-completion boundaries.
    pub fn catch_up_events(&mut self, to: Cycle) -> ViStepEvents {
        let mut events = ViStepEvents::default();
        if to <= self.cycle {
            return events;
        }
        let tphl = self.ticks_per_half_line().max(1);
        while self.half_line_start_cycle.saturating_add(tphl) <= to {
            let next_hl_cycle = self.half_line_start_cycle.saturating_add(tphl);
            self.step_one_half_line(next_hl_cycle, &mut events);
        }
        self.cycle = to;
        events
    }

    fn step_one_half_line(&mut self, at: Cycle, events: &mut ViStepEvents) {
        let odd_hl_count = self.half_lines_per_odd_field();
        let is_field_boundary = self.half_line_count == 0 || self.half_line_count == odd_hl_count;

        if self.half_line_count == self.odd_last_hl {
            self.field_count += 1;
            events.field_finished = true;
            events.finished_even_field = false;
        } else if self.half_line_count == self.even_last_hl {
            self.field_count += 1;
            events.field_finished = true;
            events.finished_even_field = true;
        }

        if self.half_line_count == self.next_si_poll_half_line {
            events.si_polls += 1;
            let step = self.si_poll_x_lines.max(7).saturating_mul(2);
            self.next_si_poll_half_line = self.next_si_poll_half_line.saturating_add(step);
        }

        if is_field_boundary {
            self.next_si_poll_half_line = self.half_line_count + NUM_HALF_LINES_FOR_SI_POLL;
        }

        self.half_line_count += 1;
        let total_hl = self.total_half_lines().max(1);
        if self.half_line_count >= total_hl {
            self.half_line_count = 0;
        }

        self.half_line_start_cycle = at;
        if (self.half_line_count & 1) == 0 {
            self.line_start_cycle = at;
        }

        // Check programmable display interrupts DI0..3.
        let cur_vct = 1 + (self.half_line_count / 2);
        let cur_half = self.half_line_count & 1;
        let hlw = self.hlw();
        for reg in &mut self.di {
            let hct = *reg & 0x7FF;
            let vct = (*reg >> 16) & 0x7FF;
            if vct == 0 {
                continue;
            }
            let target_half = u32::from(hct > hlw);
            if cur_vct == vct && cur_half == target_half {
                *reg |= 1 << 31;
            }
        }
    }

    /// Reads a 16-bit VI register at offset `offset`.
    ///
    /// Computes live `VI_VCT`/`VI_HCT` directly from `now - half_line_start_cycle`
    /// without advancing or consuming VI half-line events (`si_polls`, `field_finished`).
    pub fn read16(&mut self, offset: u32, now: Cycle) -> u16 {
        let off = offset & 0xFFFE;
        match off {
            reg::VERTICAL_TIMING => self.vertical_timing,
            reg::CONTROL => self.control,
            reg::H_TIMING_0_HI => (self.h_timing_0 >> 16) as u16,
            reg::H_TIMING_0_LO => self.h_timing_0 as u16,
            reg::H_TIMING_1_HI => (self.h_timing_1 >> 16) as u16,
            reg::H_TIMING_1_LO => self.h_timing_1 as u16,
            reg::VBLANK_ODD_HI => (self.vblank_odd >> 16) as u16,
            reg::VBLANK_ODD_LO => self.vblank_odd as u16,
            reg::VBLANK_EVEN_HI => (self.vblank_even >> 16) as u16,
            reg::VBLANK_EVEN_LO => self.vblank_even as u16,
            reg::BURST_ODD_HI => (self.burst_odd >> 16) as u16,
            reg::BURST_ODD_LO => self.burst_odd as u16,
            reg::BURST_EVEN_HI => (self.burst_even >> 16) as u16,
            reg::BURST_EVEN_LO => self.burst_even as u16,
            reg::TFBL_HI => (self.xfb_top >> 16) as u16,
            reg::TFBL_LO => self.xfb_top as u16,
            reg::TFBR_HI => (self.xfb_3d_top >> 16) as u16,
            reg::TFBR_LO => self.xfb_3d_top as u16,
            reg::BFBL_HI => (self.xfb_bottom >> 16) as u16,
            reg::BFBL_LO => self.xfb_bottom as u16,
            reg::BFBR_HI => (self.xfb_3d_bottom >> 16) as u16,
            reg::BFBR_LO => self.xfb_3d_bottom as u16,
            reg::VERTICAL_BEAM => self.vertical_beam_position_at(now),
            reg::HORIZONTAL_BEAM => self.horizontal_beam_position(now),
            reg::DI0_HI..=reg::DI3_LO => {
                let rel = off - reg::DI0_HI;
                let idx = (rel / 4) as usize;
                if (rel & 2) == 0 { (self.di[idx] >> 16) as u16 } else { self.di[idx] as u16 }
            }
            reg::LATCH0_HI..=reg::LATCH1_LO => {
                let rel = off - reg::LATCH0_HI;
                let idx = (rel / 4) as usize;
                if (rel & 2) == 0 { (self.latch[idx] >> 16) as u16 } else { self.latch[idx] as u16 }
            }
            reg::HSW => self.picture_config,
            reg::HSR => self.h_scaling,
            reg::FCT0_HI..=reg::FCT6_LO => {
                let rel = off - reg::FCT0_HI;
                let idx = (rel / 4) as usize;
                if (rel & 2) == 0 {
                    (self.filter_coefs[idx] >> 16) as u16
                } else {
                    self.filter_coefs[idx] as u16
                }
            }
            reg::UNK_AA_HI => (self.unk_aa >> 16) as u16,
            reg::UNK_AA_LO => self.unk_aa as u16,
            reg::CLOCK => self.clock,
            reg::DTV_STATUS => self.dtv_status,
            reg::FBWIDTH => self.fb_width,
            reg::BORDER_BLANK_END => self.border_blank as u16,
            reg::BORDER_BLANK_START => (self.border_blank >> 16) as u16,
            _ => 0,
        }
    }

    /// Writes a 16-bit VI register at offset `offset` without consuming
    /// scheduled VI half-line events.
    pub fn write16(&mut self, offset: u32, val: u16, _now: Cycle) {
        let off = offset & 0xFFFE;
        match off {
            reg::VERTICAL_TIMING => {
                self.vertical_timing = val;
                self.update_parameters();
            }
            reg::CONTROL => {
                let rst = (val & (1 << 1)) != 0;
                // Preserve writable fields ENB, NIN, DLR, LE0, LE1, FMT; RST self-clears.
                self.control = val & !0x0002;
                if rst {
                    self.di = [0; 4];
                }
                self.update_parameters();
            }
            reg::H_TIMING_0_HI => {
                set_hi(&mut self.h_timing_0, val);
                self.update_parameters();
            }
            reg::H_TIMING_0_LO => {
                set_lo(&mut self.h_timing_0, val);
                self.update_parameters();
            }
            reg::H_TIMING_1_HI => set_hi(&mut self.h_timing_1, val),
            reg::H_TIMING_1_LO => set_lo(&mut self.h_timing_1, val),
            reg::VBLANK_ODD_HI => {
                set_hi(&mut self.vblank_odd, val);
                self.update_parameters();
            }
            reg::VBLANK_ODD_LO => {
                set_lo(&mut self.vblank_odd, val);
                self.update_parameters();
            }
            reg::VBLANK_EVEN_HI => {
                set_hi(&mut self.vblank_even, val);
                self.update_parameters();
            }
            reg::VBLANK_EVEN_LO => {
                set_lo(&mut self.vblank_even, val);
                self.update_parameters();
            }
            reg::BURST_ODD_HI => set_hi(&mut self.burst_odd, val),
            reg::BURST_ODD_LO => set_lo(&mut self.burst_odd, val),
            reg::BURST_EVEN_HI => set_hi(&mut self.burst_even, val),
            reg::BURST_EVEN_LO => set_lo(&mut self.burst_even, val),
            reg::TFBL_HI => write_xfb_hi(&mut self.xfb_top, val),
            reg::TFBL_LO => set_lo(&mut self.xfb_top, val),
            reg::TFBR_HI => write_xfb_hi(&mut self.xfb_3d_top, val),
            reg::TFBR_LO => set_lo(&mut self.xfb_3d_top, val),
            reg::BFBL_HI => write_xfb_hi(&mut self.xfb_bottom, val),
            reg::BFBL_LO => set_lo(&mut self.xfb_bottom, val),
            reg::BFBR_HI => write_xfb_hi(&mut self.xfb_3d_bottom, val),
            reg::BFBR_LO => set_lo(&mut self.xfb_3d_bottom, val),
            reg::DI0_HI..=reg::DI3_LO => {
                let rel = off - reg::DI0_HI;
                let idx = (rel / 4) as usize;
                if (rel & 2) == 0 {
                    set_hi(&mut self.di[idx], val);
                } else {
                    set_lo(&mut self.di[idx], val);
                }
            }
            reg::LATCH0_HI..=reg::LATCH1_LO => {
                let rel = off - reg::LATCH0_HI;
                let idx = (rel / 4) as usize;
                if (rel & 2) == 0 {
                    set_hi(&mut self.latch[idx], val);
                } else {
                    set_lo(&mut self.latch[idx], val);
                }
            }
            reg::HSW => self.picture_config = val,
            reg::HSR => self.h_scaling = val,
            reg::FCT0_HI..=reg::FCT6_LO => {
                let rel = off - reg::FCT0_HI;
                let idx = (rel / 4) as usize;
                if (rel & 2) == 0 {
                    set_hi(&mut self.filter_coefs[idx], val);
                } else {
                    set_lo(&mut self.filter_coefs[idx], val);
                }
            }
            reg::UNK_AA_HI => set_hi(&mut self.unk_aa, val),
            reg::UNK_AA_LO => set_lo(&mut self.unk_aa, val),
            reg::CLOCK => {
                self.clock = val;
                self.update_parameters();
            }
            reg::DTV_STATUS => self.dtv_status = val,
            reg::FBWIDTH => self.fb_width = val,
            reg::BORDER_BLANK_END => set_lo(&mut self.border_blank, val),
            reg::BORDER_BLANK_START => set_hi(&mut self.border_blank, val),
            _ => {}
        }
    }

    /// Reads an 8-bit slice from a 16-bit VI register.
    pub fn read8(&mut self, offset: u32, now: Cycle) -> u8 {
        let half = self.read16(offset & !1, now);
        if (offset & 1) == 0 { (half >> 8) as u8 } else { half as u8 }
    }

    /// Reads a 32-bit VI register as two big-endian 16-bit reads.
    pub fn read32(&mut self, offset: u32, now: Cycle) -> u32 {
        let hi = u32::from(self.read16(offset, now));
        let lo = u32::from(self.read16(offset + 2, now));
        (hi << 16) | lo
    }

    /// Writes a 32-bit VI register as two big-endian 16-bit writes.
    pub fn write32(&mut self, offset: u32, val: u32, now: Cycle) {
        self.write16(offset, (val >> 16) as u16, now);
        self.write16(offset + 2, val as u16, now);
    }

    /// Scans out the current XFB from `mem1` (YUV422 `YUYV`) into `out_rgba`
    /// using integer BT.601 math and the requested `deinterlace` mode.
    ///
    /// Reuses `out_rgba` and `self.prev_field_rgba` without steady-state heap
    /// allocations. Returns `(width, height)` in pixels.
    pub fn scanout_xfb_rgba(
        &mut self,
        mem1: &[u8],
        even_field: bool,
        deinterlace: DeinterlaceMode,
        out_rgba: &mut Vec<u8>,
    ) -> (u32, u32) {
        let wpl = u32::from((self.picture_config >> 8) & 0x7F);
        let std_words = u32::from(self.picture_config & 0xFF);
        let width = wpl * 16;
        let stride_bytes = (std_words * 32) as usize;
        let field_height = u32::from((self.vertical_timing >> 4) & 0x3FF);
        if width == 0 || field_height == 0 || stride_bytes == 0 {
            out_rgba.clear();
            return (0, 0);
        }

        let progressive = self.is_non_interlaced();
        let xfb_addr = if even_field && !progressive {
            self.xfb_address_bottom()
        } else {
            self.xfb_address_top()
        };
        if xfb_addr == 0 {
            out_rgba.clear();
            return (0, 0);
        }

        if progressive {
            let total_bytes = (width as usize) * (field_height as usize) * 4;
            out_rgba.resize(total_bytes, 0);
            convert_yuv422_plane_to_rgba(
                mem1,
                xfb_addr as usize,
                width as usize,
                field_height as usize,
                stride_bytes,
                out_rgba,
                width as usize * 4,
            );
            return (width, field_height);
        }

        // Interlaced scanout: output full frame height = field_height * 2.
        let out_height = field_height * 2;
        let row_bytes = (width as usize) * 4;
        let total_bytes = row_bytes * (out_height as usize);
        out_rgba.resize(total_bytes, 0);

        match deinterlace {
            DeinterlaceMode::Bob => {
                // Convert each field row and duplicate into its paired scanline.
                for y in 0..field_height as usize {
                    let dst_top = (y * 2) * row_bytes;
                    let dst_bot = dst_top + row_bytes;
                    let src_off = (xfb_addr as usize).wrapping_add(y * stride_bytes);
                    convert_yuv422_row_to_rgba(
                        mem1,
                        src_off,
                        width as usize,
                        &mut out_rgba[dst_top..dst_top + row_bytes],
                    );
                    out_rgba.copy_within(dst_top..dst_top + row_bytes, dst_bot);
                }
            }
            DeinterlaceMode::Weave => {
                if self.prev_field_dims != (width, out_height) {
                    self.prev_field_rgba.resize(total_bytes, 0);
                    self.prev_field_rgba.fill(0);
                    self.prev_field_dims = (width, out_height);
                }
                let field_offset = usize::from(even_field);
                for y in 0..field_height as usize {
                    let dst_row = (y * 2 + field_offset) * row_bytes;
                    let src_off = (xfb_addr as usize).wrapping_add(y * stride_bytes);
                    convert_yuv422_row_to_rgba(
                        mem1,
                        src_off,
                        width as usize,
                        &mut self.prev_field_rgba[dst_row..dst_row + row_bytes],
                    );
                }
                out_rgba.copy_from_slice(&self.prev_field_rgba);
            }
            DeinterlaceMode::Blend => {
                if self.prev_field_dims != (width, out_height) {
                    self.prev_field_rgba.resize(total_bytes, 0);
                    self.prev_field_rgba.fill(0);
                    self.prev_field_dims = (width, out_height);
                }
                let field_offset = usize::from(even_field);
                for y in 0..field_height as usize {
                    let dst_row = (y * 2 + field_offset) * row_bytes;
                    let src_off = (xfb_addr as usize).wrapping_add(y * stride_bytes);
                    convert_yuv422_row_to_rgba(
                        mem1,
                        src_off,
                        width as usize,
                        &mut self.prev_field_rgba[dst_row..dst_row + row_bytes],
                    );
                }
                // Vertical 50/50 blend of adjacent odd/even scanlines for flicker-free output.
                for y in 0..out_height as usize {
                    let curr = y * row_bytes;
                    let next = (y + 1).min(out_height as usize - 1) * row_bytes;
                    let dst = &mut out_rgba[curr..curr + row_bytes];
                    let a = &self.prev_field_rgba[curr..curr + row_bytes];
                    let b = &self.prev_field_rgba[next..next + row_bytes];
                    for ((o, &pa), &pb) in dst.iter_mut().zip(a).zip(b) {
                        *o = ((u16::from(pa) + u16::from(pb) + 1) >> 1) as u8;
                    }
                }
            }
        }
        (width, out_height)
    }
}

/// Converts a single BT.601 YUV422 (`Y0, U, Y1, V`) pixel pair to two RGBA8 pixels.
#[inline(always)]
#[must_use]
pub fn yuyv_pair_to_rgba(y0: u8, u: u8, y1: u8, v: u8) -> [u8; 8] {
    let d = i32::from(u) - 128;
    let e = i32::from(v) - 128;

    let r_delta = 409 * e + 128;
    let g_delta = -100 * d - 208 * e + 128;
    let b_delta = 516 * d + 128;

    let c0 = 298 * (i32::from(y0) - 16);
    let c1 = 298 * (i32::from(y1) - 16);

    [
        ((c0 + r_delta) >> 8).clamp(0, 255) as u8,
        ((c0 + g_delta) >> 8).clamp(0, 255) as u8,
        ((c0 + b_delta) >> 8).clamp(0, 255) as u8,
        255,
        ((c1 + r_delta) >> 8).clamp(0, 255) as u8,
        ((c1 + g_delta) >> 8).clamp(0, 255) as u8,
        ((c1 + b_delta) >> 8).clamp(0, 255) as u8,
        255,
    ]
}

/// Converts one YUV422 (`YUYV`) scanline from `mem1` into `dst_rgba` (`width * 4` bytes).
pub fn convert_yuv422_row_to_rgba(
    mem1: &[u8],
    src_offset: usize,
    width: usize,
    dst_rgba: &mut [u8],
) {
    let pairs = width / 2;
    let src_bytes = pairs * 4;
    if src_offset.checked_add(src_bytes).is_none_or(|end| end > mem1.len()) {
        dst_rgba.fill(0);
        return;
    }
    let src = &mem1[src_offset..src_offset + src_bytes];
    for (s, d) in src.as_chunks::<4>().0.iter().zip(dst_rgba.as_chunks_mut::<8>().0.iter_mut()) {
        *d = yuyv_pair_to_rgba(s[0], s[1], s[2], s[3]);
    }
}

/// Converts an entire YUV422 (`YUYV`) XFB plane into RGBA8.
pub fn convert_yuv422_plane_to_rgba(
    mem1: &[u8],
    base_offset: usize,
    width: usize,
    height: usize,
    src_stride: usize,
    dst_rgba: &mut [u8],
    dst_stride: usize,
) {
    for y in 0..height {
        let src_off = base_offset.wrapping_add(y * src_stride);
        let dst_off = y * dst_stride;
        if dst_off + width * 4 <= dst_rgba.len() {
            convert_yuv422_row_to_rgba(
                mem1,
                src_off,
                width,
                &mut dst_rgba[dst_off..dst_off + width * 4],
            );
        }
    }
}

#[inline]
fn set_hi(reg: &mut u32, hi: u16) {
    *reg = (*reg & 0x0000_FFFF) | (u32::from(hi) << 16);
}

#[inline]
fn set_lo(reg: &mut u32, lo: u16) {
    *reg = (*reg & 0xFFFF_0000) | u32::from(lo);
}

#[inline]
fn write_xfb_hi(reg: &mut u32, hi: u16) {
    set_hi(reg, hi);
    // Hardware CLRPOFF bits 29..31 clear POFF (bit 28) when non-zero.
    if (*reg & 0xE000_0000) != 0 {
        *reg &= !(1 << 28);
    }
}

impl Timed for VideoInterface {
    fn next_event(&self) -> Cycle {
        let tphl = self.ticks_per_half_line();
        if tphl == 0 {
            return NEVER;
        }
        self.half_line_start_cycle.saturating_add(tphl)
    }

    fn catch_up(&mut self, to: Cycle) {
        let _ = self.catch_up_events(to);
    }
}

impl Stateful for VideoInterface {
    fn state(&mut self, io: &mut StateIo) {
        self.vertical_timing.state(io);
        self.control.state(io);
        self.h_timing_0.state(io);
        self.h_timing_1.state(io);
        self.vblank_odd.state(io);
        self.vblank_even.state(io);
        self.burst_odd.state(io);
        self.burst_even.state(io);
        self.xfb_top.state(io);
        self.xfb_bottom.state(io);
        self.xfb_3d_top.state(io);
        self.xfb_3d_bottom.state(io);
        self.di.state(io);
        self.latch.state(io);
        self.picture_config.state(io);
        self.h_scaling.state(io);
        self.filter_coefs.state(io);
        self.unk_aa.state(io);
        self.clock.state(io);
        self.dtv_status.state(io);
        self.fb_width.state(io);
        self.border_blank.state(io);
        self.cycle.state(io);
        self.half_line_start_cycle.state(io);
        self.line_start_cycle.state(io);
        self.half_line_count.state(io);
        self.next_si_poll_half_line.state(io);
        self.field_count.state(io);
        self.si_poll_x_lines.state(io);
        if io.loading() {
            self.update_parameters();
            self.prev_field_rgba.clear();
            self.prev_field_dims = (0, 0);
        }
    }
}

#[cfg(test)]
mod tests {
    use gc_types::lazy_matches_stepped;

    use super::*;

    #[test]
    fn vi_ntsc_and_pal_frame_cycle_counts_are_exact() {
        let ntsc_i = VideoInterface::new(
            VideoStandard::Ntsc,
            PowerOn { progressive_scan: false, ..PowerOn::default() },
        );
        assert_eq!(
            ntsc_i.ticks_per_half_line() * u64::from(ntsc_i.half_lines_per_odd_field()),
            VideoStandard::Ntsc.gekko_cycles_per_frame()
        );

        let ntsc_p = VideoInterface::new(
            VideoStandard::Ntsc,
            PowerOn { progressive_scan: true, ..PowerOn::default() },
        );
        assert_eq!(ntsc_p.total_half_lines(), 2100);
        assert_eq!(
            ntsc_p.ticks_per_half_line() * u64::from(ntsc_p.half_lines_per_odd_field()),
            VideoStandard::Ntsc.gekko_cycles_per_frame()
        );
        assert_eq!(
            ntsc_p.ticks_per_half_line() * u64::from(ntsc_p.total_half_lines()),
            VideoStandard::Ntsc.gekko_cycles_per_frame() * 2
        );

        let pal = VideoInterface::new(VideoStandard::Pal, PowerOn::default());
        assert_eq!(
            pal.ticks_per_half_line() * u64::from(pal.half_lines_per_odd_field()),
            VideoStandard::Pal.gekko_cycles_per_frame()
        );
    }

    #[test]
    fn vi_lazy_matches_stepped_and_triggers_display_interrupt() {
        let mut vi = VideoInterface::new(
            VideoStandard::Ntsc,
            PowerOn { progressive_scan: false, ..PowerOn::default() },
        );
        // Trigger DI2 at line 3, first half-line (HCT = 1 <= HLW, VCT = 3, IR_MASK = 1).
        vi.write32(reg::DI2_HI, 1 | (3 << 16) | (1 << 28), 0);
        assert!(!vi.irq_pending());

        // Verify lazy catch-up matches single-cycle stepping across several scanlines.
        assert!(lazy_matches_stepped(&vi, 0, 70_000));

        // Advance to half-line 4 (VCT = 1 + 4/2 = 3, half = 0): 4 * 15,444 = 61,776 cycles.
        vi.catch_up(61_776);
        assert!(vi.irq_pending());
        assert_eq!(vi.vertical_beam_position(), 3);
    }

    #[test]
    fn yuv422_bt601_scanout_converts_black_white_and_color_bars() {
        // Pure limited-range white (Y=235, U=128, V=128) and black (Y=16, U=128, V=128).
        let px = yuyv_pair_to_rgba(235, 128, 16, 128);
        assert_eq!(&px[0..4], &[255, 255, 255, 255]);
        assert_eq!(&px[4..8], &[0, 0, 0, 255]);

        // Test progressive scanout from MEM1.
        let mut vi = VideoInterface::new(
            VideoStandard::Ntsc,
            PowerOn { progressive_scan: true, ..PowerOn::default() },
        );
        // 16x2 XFB at physical 0x0010_0000 (WPL=1, STD=1, ACV=2).
        vi.write16(reg::VERTICAL_TIMING, 6 | (2 << 4), 0);
        vi.write16(reg::HSW, 1 | (1 << 8), 0);
        vi.write32(reg::TFBL_HI, 0x0010_0000, 0);

        let mut mem1 = vec![0u8; 0x0011_0000];
        let base = 0x0010_0000;
        for row in 0..2 {
            for pair in 0..8 {
                let off = base + row * 32 + pair * 4;
                // Row 0 = white, Row 1 = red-ish (Y=81, U=90, V=240).
                if row == 0 {
                    mem1[off..off + 4].copy_from_slice(&[235, 128, 235, 128]);
                } else {
                    mem1[off..off + 4].copy_from_slice(&[81, 90, 81, 90]);
                }
            }
        }
        let mut rgba = Vec::new();
        let (w, h) = vi.scanout_xfb_rgba(&mem1, false, DeinterlaceMode::Bob, &mut rgba);
        assert_eq!((w, h), (16, 2));
        assert_eq!(&rgba[0..4], &[255, 255, 255, 255]);
        let row1 = 16 * 4;
        assert!(rgba[row1] < 30 && rgba[row1 + 2] < 40 && rgba[row1 + 3] == 255);
    }

    #[test]
    fn interlaced_deinterlace_bob_weave_and_blend_produce_full_height() {
        let mut vi = VideoInterface::new(
            VideoStandard::Ntsc,
            PowerOn { progressive_scan: false, ..PowerOn::default() },
        );
        // 16x2 interlaced field -> 16x4 output frame.
        vi.write16(reg::VERTICAL_TIMING, 6 | (2 << 4), 0);
        vi.write16(reg::HSW, 1 | (1 << 8), 0);
        vi.write32(reg::TFBL_HI, 0x0001_0000, 0);
        vi.write32(reg::BFBL_HI, 0x0001_0100, 0);

        let mut mem1 = vec![0u8; 0x0002_0000];
        // Odd field = white (Y=235, U=128, V=128), Even field = black (Y=16, U=128, V=128).
        for pair in 0..16 {
            let off_t = 0x0001_0000 + pair * 4;
            mem1[off_t..off_t + 4].copy_from_slice(&[235, 128, 235, 128]);
            let off_b = 0x0001_0100 + pair * 4;
            mem1[off_b..off_b + 4].copy_from_slice(&[16, 128, 16, 128]);
        }

        let mut rgba = Vec::new();
        // Bob duplicates the odd field rows into both scanlines of each pair.
        assert_eq!(vi.scanout_xfb_rgba(&mem1, false, DeinterlaceMode::Bob, &mut rgba), (16, 4));
        assert_eq!(&rgba[0..4], &[255, 255, 255, 255]);
        assert_eq!(&rgba[16 * 4..16 * 4 + 4], &[255, 255, 255, 255]);

        // Weave interleaves odd field (white on row 0) and even field (black on row 1).
        assert_eq!(vi.scanout_xfb_rgba(&mem1, false, DeinterlaceMode::Weave, &mut rgba), (16, 4));
        assert_eq!(vi.scanout_xfb_rgba(&mem1, true, DeinterlaceMode::Weave, &mut rgba), (16, 4));
        assert_eq!(&rgba[0..4], &[255, 255, 255, 255]);
        assert_eq!(&rgba[16 * 4..16 * 4 + 4], &[0, 0, 0, 255]);

        // Blend averages adjacent odd/even rows -> mid-grey (~128).
        assert_eq!(vi.scanout_xfb_rgba(&mem1, true, DeinterlaceMode::Blend, &mut rgba), (16, 4));
        assert_eq!(rgba[0], 128);
        assert_eq!(rgba[3], 255);
    }

    #[test]
    fn vi_mmio_reads_and_writes_do_not_drop_step_events() {
        let mut vi = VideoInterface::new(
            VideoStandard::Ntsc,
            PowerOn { progressive_scan: false, ..PowerOn::default() },
        );
        let tphl = vi.ticks_per_half_line();

        // Reading beam registers and writing VI regs across the SI poll half-line (15)
        // must compute live beam position without consuming si_polls or field_finished.
        let probe_cycle = tphl * 20 + tphl / 2;
        assert_eq!(vi.read16(reg::VERTICAL_BEAM, probe_cycle), 1 + 20 / 2);
        let hct = vi.read16(reg::HORIZONTAL_BEAM, probe_cycle);
        assert!(hct > 1 && hct <= vi.hlw() as u16);
        vi.write16(reg::FBWIDTH, 640, probe_cycle);
        assert_eq!(vi.half_line_count, 0, "MMIO read/write must not advance half_line_count");

        // Scheduled catch_up_events still sees the SI poll and odd field completion intact.
        let one_field = VideoStandard::Ntsc.gekko_cycles_per_frame();
        let ev = vi.catch_up_events(one_field);
        assert!(ev.si_polls >= 1, "SI poll event must not be dropped by VI MMIO access");
        assert!(ev.field_finished);
        assert!(!ev.finished_even_field);
    }

    #[test]
    fn vi_480p_spans_2100_half_lines_and_fires_both_fields_and_even_vct_di() {
        let mut vi = VideoInterface::new(
            VideoStandard::Ntsc,
            PowerOn { progressive_scan: true, ..PowerOn::default() },
        );
        // Disable preset DI0/DI1 and arm DI2 on an even-field VCT (> 525): VCT = 600, HCT = 1.
        vi.write32(reg::DI0_HI, 0, 0);
        vi.write32(reg::DI1_HI, 0, 0);
        vi.write32(reg::DI2_HI, 1 | (600 << 16) | (1 << 28), 0);
        assert!(!vi.irq_pending());

        let one_frame = VideoStandard::Ntsc.gekko_cycles_per_frame();
        let ev1 = vi.catch_up_events(one_frame);
        assert!(ev1.field_finished);
        assert!(!ev1.finished_even_field);
        assert_eq!(vi.half_line_count, 1050);
        assert!(!vi.irq_pending(), "even-field VCT 600 must not fire during odd field");

        let ev2 = vi.catch_up_events(one_frame * 2);
        assert!(ev2.field_finished);
        assert!(ev2.finished_even_field);
        assert_eq!(vi.half_line_count, 0, "480p must wrap after 2100 half-lines");
        assert_eq!(vi.field_count, 2);
        assert!(vi.irq_pending(), "even-field VCT 600 DI2 must fire in second 480p field");
    }
}
