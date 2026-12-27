//! Flipper Serial Interface (SI, `0x0C00_6400`) and 4-port GameCube Controller
//! Joybus emulation.
//!
//! Supports all four Joybus controller channels, 128-byte `SI_IO_BUFFER`,
//! periodic VI-driven polling, Joybus commands (`0x00` Status / `0xFF` Reset ->
//! ID `0x0900_0000`, `0x40` Direct Poll modes 0..7, `0x41` Origin, `0x42`
//! Recalibrate), distinct analog L/R triggers (`0..=255`) + full-pull digital
//! L/R click bits, Main/C sticks, and rumble motor control.

use forge_state::{StateIo, Stateful};
use gc_types::{PadInput, RumbleCommand, pad_buttons};

/// Standard GameCube controller Joybus device ID (`SI_TYPE_GC | SI_GC_STANDARD`).
pub const SI_GC_CONTROLLER_ID: u32 = 0x0900_0000;

/// Size of the SI communication I/O buffer (`0x0C00_6480..0x0C00_6500`).
pub const SI_BUFFER_SIZE: usize = 128;

/// SI register offsets relative to `0x0C00_6400`.
pub mod reg {
    /// Channel 0 Output buffer (`0x00`).
    pub const CH0_OUT: u32 = 0x00;
    /// Channel 0 Input high (`0x04`).
    pub const CH0_IN_HI: u32 = 0x04;
    /// Channel 0 Input low (`0x08`).
    pub const CH0_IN_LO: u32 = 0x08;
    /// Channel 3 Input low (`0x2C`).
    pub const CH3_IN_LO: u32 = 0x2C;
    /// SI Poll configuration (`0x30`).
    pub const POLL: u32 = 0x30;
    /// SI Communication Control/Status Register (`0x34`).
    pub const COM_CSR: u32 = 0x34;
    /// SI Status Register (`0x38`).
    pub const STATUS: u32 = 0x38;
    /// SI EXI Clock Lock (`0x3C`).
    pub const EXI_CLOCK_LOCK: u32 = 0x3C;
    /// 128-byte Joybus I/O buffer start (`0x80`).
    pub const IO_BUFFER: u32 = 0x80;
}

/// Joybus buffer command opcodes.
mod cmd {
    pub const STATUS: u8 = 0x00;
    pub const SET_GAME_ID: u8 = 0x1D;
    pub const DIRECT: u8 = 0x40;
    pub const ORIGIN: u8 = 0x41;
    pub const RECALIBRATE: u8 = 0x42;
    pub const RESET: u8 = 0xFF;
}

/// Calibration origin packet (10 bytes returned by `0x41` / `0x42`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ControllerOrigin {
    /// Neutral digital button bits (0).
    pub buttons: u16,
    /// Neutral Main Stick X (`0x80`).
    pub stick_x: u8,
    /// Neutral Main Stick Y (`0x80`).
    pub stick_y: u8,
    /// Neutral C-Stick X (`0x80`).
    pub c_stick_x: u8,
    /// Neutral C-Stick Y (`0x80`).
    pub c_stick_y: u8,
    /// Neutral Left analog trigger (`0`).
    pub trigger_l: u8,
    /// Neutral Right analog trigger (`0`).
    pub trigger_r: u8,
    /// Neutral Analog A (`0`).
    pub analog_a: u8,
    /// Neutral Analog B (`0`).
    pub analog_b: u8,
}

impl Default for ControllerOrigin {
    fn default() -> Self {
        Self {
            buttons: 0,
            stick_x: 0x80,
            stick_y: 0x80,
            c_stick_x: 0x80,
            c_stick_y: 0x80,
            trigger_l: 0,
            trigger_r: 0,
            analog_a: 0,
            analog_b: 0,
        }
    }
}

impl ControllerOrigin {
    /// Encodes the 10-byte Joybus origin payload.
    #[must_use]
    pub const fn to_bytes(self) -> [u8; 10] {
        let [b_hi, b_lo] = self.buttons.to_be_bytes();
        [
            b_hi,
            b_lo,
            self.stick_x,
            self.stick_y,
            self.c_stick_x,
            self.c_stick_y,
            self.trigger_l,
            self.trigger_r,
            self.analog_a,
            self.analog_b,
        ]
    }
}

impl Stateful for ControllerOrigin {
    fn state(&mut self, io: &mut StateIo) {
        self.buttons.state(io);
        self.stick_x.state(io);
        self.stick_y.state(io);
        self.c_stick_x.state(io);
        self.c_stick_y.state(io);
        self.trigger_l.state(io);
        self.trigger_r.state(io);
        self.analog_a.state(io);
        self.analog_b.state(io);
    }
}

/// Hardware state for one GameCube controller port (`0..4`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GcControllerChannel {
    /// `SICnOUTBUF` register.
    pub out: u32,
    /// `SICnINBUFH` register.
    pub in_hi: u32,
    /// `SICnINBUFL` register.
    pub in_lo: u32,
    /// Active Joybus analog packing mode (`0..=7`, default `3`).
    pub mode: u8,
    /// Active rumble motor command (`Stop`, `Rumble`, `StopHard`).
    pub rumble: RumbleCommand,
    /// Calibrated neutral origin returned on `0x41` / `0x42`.
    pub origin: ControllerOrigin,
}

impl Default for GcControllerChannel {
    fn default() -> Self {
        Self {
            out: 0,
            in_hi: 0,
            in_lo: 0,
            mode: 3,
            rumble: RumbleCommand::Stop,
            origin: ControllerOrigin::default(),
        }
    }
}

impl GcControllerChannel {
    /// Packs `pad` into `(in_hi, in_lo)` using `self.mode` (`0..=7`), matching
    /// real GameCube Joybus hardware.
    #[must_use]
    pub fn pack_poll(&self, pad: &PadInput) -> (u32, u32) {
        let buttons = u32::from(pad.buttons | pad_buttons::USE_ORIGIN);
        let hi = (buttons << 16) | (u32::from(pad.stick_x) << 8) | u32::from(pad.stick_y);
        let lo = match self.mode {
            1 => {
                u32::from(pad.analog_b >> 4)
                    | (u32::from(pad.analog_a >> 4) << 4)
                    | (u32::from(pad.trigger_r) << 8)
                    | (u32::from(pad.trigger_l) << 16)
                    | (u32::from(pad.c_stick_y >> 4) << 24)
                    | (u32::from(pad.c_stick_x >> 4) << 28)
            }
            2 => {
                u32::from(pad.analog_b)
                    | (u32::from(pad.analog_a) << 8)
                    | (u32::from(pad.trigger_r >> 4) << 16)
                    | (u32::from(pad.trigger_l >> 4) << 20)
                    | (u32::from(pad.c_stick_y >> 4) << 24)
                    | (u32::from(pad.c_stick_x >> 4) << 28)
            }
            3 => {
                u32::from(pad.trigger_r)
                    | (u32::from(pad.trigger_l) << 8)
                    | (u32::from(pad.c_stick_y) << 16)
                    | (u32::from(pad.c_stick_x) << 24)
            }
            4 => {
                u32::from(pad.analog_b)
                    | (u32::from(pad.analog_a) << 8)
                    | (u32::from(pad.c_stick_y) << 16)
                    | (u32::from(pad.c_stick_x) << 24)
            }
            // Modes 0, 5, 6, 7 share identical hardware packing.
            _ => {
                u32::from(pad.analog_b >> 4)
                    | (u32::from(pad.analog_a >> 4) << 4)
                    | (u32::from(pad.trigger_r >> 4) << 8)
                    | (u32::from(pad.trigger_l >> 4) << 12)
                    | (u32::from(pad.c_stick_y) << 16)
                    | (u32::from(pad.c_stick_x) << 24)
            }
        };
        (hi, lo)
    }

    /// Applies a direct SI channel output command (`SI_STATUS_REG.WR = 1`).
    fn apply_direct_command(&mut self, command_word: u32, poll_enabled: bool) {
        let opcode = ((command_word >> 16) & 0xFF) as u8;
        if opcode == cmd::DIRECT {
            let motor = (command_word & 0xFF) as u8;
            let mode = ((command_word >> 8) & 0xFF) as u8;
            self.rumble = decode_rumble(motor);
            if !poll_enabled {
                self.mode = mode & 0x7;
            }
        }
    }

    /// Executes a Joybus buffer transaction on `buf` (`request_len` bytes).
    /// Returns positive response length, `0` for no response needed, or `-1`
    /// if the controller is disconnected.
    fn run_buffer(
        &mut self,
        buf: &mut [u8; SI_BUFFER_SIZE],
        request_len: usize,
        pad: &PadInput,
    ) -> i32 {
        if !pad.connected || request_len == 0 {
            return -1;
        }
        match buf[0] {
            cmd::STATUS | cmd::RESET => {
                let id = SI_GC_CONTROLLER_ID.to_be_bytes();
                buf[0] = id[0];
                buf[1] = id[1];
                buf[2] = id[2];
                3
            }
            cmd::DIRECT => {
                if request_len >= 2 {
                    self.mode = buf[1] & 0x7;
                }
                if request_len >= 3 {
                    self.rumble = decode_rumble(buf[2]);
                }
                let (hi, lo) = self.pack_poll(pad);
                buf[0..4].copy_from_slice(&hi.to_be_bytes());
                buf[4..8].copy_from_slice(&lo.to_be_bytes());
                8
            }
            cmd::ORIGIN | cmd::RECALIBRATE => {
                let bytes = self.origin.to_bytes();
                buf[0..10].copy_from_slice(&bytes);
                10
            }
            cmd::SET_GAME_ID => 0,
            _ => -1,
        }
    }
}

impl Stateful for GcControllerChannel {
    fn state(&mut self, io: &mut StateIo) {
        self.out.state(io);
        self.in_hi.state(io);
        self.in_lo.state(io);
        self.mode.state(io);
        self.rumble.state(io);
        self.origin.state(io);
    }
}

#[inline]
const fn decode_rumble(val: u8) -> RumbleCommand {
    match val & 0x3 {
        1 => RumbleCommand::Rumble,
        2 => RumbleCommand::StopHard,
        _ => RumbleCommand::Stop,
    }
}

/// Flipper Serial Interface (`0x0C00_6400`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SerialInterface {
    /// Four controller channels (ports 0..3).
    pub channels: [GcControllerChannel; 4],
    /// `SI_POLL` (`0x30`).
    pub poll: u32,
    /// `SI_COM_CSR` (`0x34`).
    pub com_csr: u32,
    /// `SI_STATUS_REG` (`0x38`).
    pub status: u32,
    /// `SI_EXI_CLOCK_COUNT` (`0x3C`).
    pub exi_clock_lock: u32,
    /// 128-byte Joybus I/O buffer (`0x80..0xFF`).
    pub io_buffer: [u8; SI_BUFFER_SIZE],
}

impl Default for SerialInterface {
    fn default() -> Self {
        Self::new()
    }
}

impl SerialInterface {
    /// Creates a powered-on Serial Interface with default poll interval `X = 492`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            channels: std::array::from_fn(|_| GcControllerChannel::default()),
            poll: 492 << 16,
            com_csr: 0,
            status: 0,
            exi_clock_lock: 0,
            io_buffer: [0; SI_BUFFER_SIZE],
        }
    }

    /// Resets SI registers and controller channel state.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Returns the configured `SI_POLL.X` scanline count.
    #[inline]
    #[must_use]
    pub const fn poll_x_lines(&self) -> u32 {
        (self.poll >> 16) & 0x3FF
    }

    /// Returns the active rumble command for controller `port` (`0..4`).
    #[inline]
    #[must_use]
    pub const fn rumble(&self, port: usize) -> RumbleCommand {
        if port < 4 { self.channels[port].rumble } else { RumbleCommand::Stop }
    }

    /// Returns true if `PiIrq::SI` should currently be asserted.
    #[inline]
    #[must_use]
    pub const fn irq_pending(&self) -> bool {
        let rdst = (self.com_csr & (1 << 28)) != 0 && (self.com_csr & (1 << 27)) != 0;
        let tc = (self.com_csr & (1 << 31)) != 0 && (self.com_csr & (1 << 30)) != 0;
        rdst || tc
    }

    /// Polls enabled controller ports (`SI_POLL.EN0..3`, bits `7..=4`) against
    /// `pads`, updating `IN_HI`/`IN_LO`, `RDST`/`NOREP`, and `RDSTINT`.
    pub fn poll_devices(&mut self, pads: &[PadInput; 4]) {
        for (i, pad) in pads.iter().enumerate() {
            if ((self.poll >> (7 - i)) & 1) == 0 {
                continue;
            }
            let errlatch = self.channels[i].in_hi & (1 << 30);
            if pad.connected {
                let (hi, lo) = self.channels[i].pack_poll(pad);
                self.channels[i].in_hi = (hi & !(3 << 30)) | errlatch;
                self.channels[i].in_lo = lo;
                self.status |= rdst_bit(i);
            } else {
                self.set_no_response(i);
                self.channels[i].in_hi |= (1 << 31) | (1 << 30);
            }
        }
        self.refresh_rdst_int();
    }

    /// Reads a 32-bit SI register or I/O buffer word at offset `offset`.
    pub fn read32(&mut self, offset: u32) -> u32 {
        let off = offset & 0xFFFC;
        if (reg::IO_BUFFER..reg::IO_BUFFER + SI_BUFFER_SIZE as u32).contains(&off) {
            let idx = (off - reg::IO_BUFFER) as usize;
            return u32::from_be_bytes([
                self.io_buffer[idx],
                self.io_buffer[idx + 1],
                self.io_buffer[idx + 2],
                self.io_buffer[idx + 3],
            ]);
        }
        match off {
            reg::CH0_OUT..=reg::CH3_IN_LO => {
                let ch = (off / 0x0C) as usize;
                match off % 0x0C {
                    0 => self.channels[ch].out,
                    4 => {
                        self.status &= !rdst_bit(ch);
                        self.refresh_rdst_int();
                        self.channels[ch].in_hi
                    }
                    8 => {
                        self.status &= !rdst_bit(ch);
                        self.refresh_rdst_int();
                        self.channels[ch].in_lo
                    }
                    _ => 0,
                }
            }
            reg::POLL => self.poll,
            reg::COM_CSR => self.com_csr,
            reg::STATUS => self.status,
            reg::EXI_CLOCK_LOCK => self.exi_clock_lock,
            _ => 0,
        }
    }

    /// Reads a 16-bit slice from SI registers or `SI_IO_BUFFER`.
    pub fn read16(&mut self, offset: u32) -> u16 {
        let word = self.read32(offset & !3);
        if (offset & 2) == 0 { (word >> 16) as u16 } else { word as u16 }
    }

    /// Writes a 16-bit slice into `SI_IO_BUFFER` (`0x80..0xFF`) or SI registers
    /// (`< 0x80`), using `pads` when a lower-halfword `SI_COM_CSR` write asserts `TSTART`.
    pub fn write16_with_pads(&mut self, offset: u32, val: u16, pads: &[PadInput; 4]) {
        let off = offset & 0xFFFE;
        if (reg::IO_BUFFER..reg::IO_BUFFER + SI_BUFFER_SIZE as u32).contains(&off) {
            let idx = (off - reg::IO_BUFFER) as usize;
            self.io_buffer[idx..idx + 2].copy_from_slice(&val.to_be_bytes());
            return;
        }
        let word_off = off & 0xFFFC;
        let is_hi = (off & 2) == 0;
        let merge = |cur: u32| -> u32 {
            if is_hi {
                (cur & 0x0000_FFFF) | (u32::from(val) << 16)
            } else {
                (cur & 0xFFFF_0000) | u32::from(val)
            }
        };
        match word_off {
            reg::CH0_OUT..=reg::CH3_IN_LO => {
                let ch = (word_off / 0x0C) as usize;
                match word_off % 0x0C {
                    0 => {
                        self.channels[ch].out = merge(self.channels[ch].out);
                        self.status |= wrst_bit(ch);
                    }
                    4 => self.channels[ch].in_hi = merge(self.channels[ch].in_hi),
                    8 => self.channels[ch].in_lo = merge(self.channels[ch].in_lo),
                    _ => {}
                }
            }
            reg::POLL => self.poll = merge(self.poll),
            reg::COM_CSR => {
                // Avoid re-triggering W1C flags (bits 28, 31) or TSTART (bit 0)
                // from the untouched halfword when merging a 16-bit write.
                let merged = if is_hi {
                    (self.com_csr & 0x0000_FFFE) | (u32::from(val) << 16)
                } else {
                    (self.com_csr & !((1 << 28) | (1 << 31)) & 0xFFFF_0000) | u32::from(val)
                };
                self.write_com_csr(merged, pads);
            }
            reg::STATUS => {
                // STATUS error bits are W1C and WR is write-1-to-trigger, so only
                // bits in the addressed halfword take effect.
                let masked = if is_hi { u32::from(val) << 16 } else { u32::from(val) };
                self.write_status(masked);
            }
            reg::EXI_CLOCK_LOCK => self.exi_clock_lock = merge(self.exi_clock_lock),
            _ => {}
        }
    }

    /// Writes a 16-bit slice into `SI_IO_BUFFER` or SI registers (`< 0x80`).
    pub fn write16(&mut self, offset: u32, val: u16) {
        let disconnected = [PadInput::default(); 4];
        self.write16_with_pads(offset, val, &disconnected);
    }

    /// Writes a 32-bit SI register or I/O buffer word at offset `offset`.
    pub fn write32(&mut self, offset: u32, val: u32, pads: &[PadInput; 4]) {
        let off = offset & 0xFFFC;
        if (reg::IO_BUFFER..reg::IO_BUFFER + SI_BUFFER_SIZE as u32).contains(&off) {
            let idx = (off - reg::IO_BUFFER) as usize;
            self.io_buffer[idx..idx + 4].copy_from_slice(&val.to_be_bytes());
            return;
        }
        match off {
            reg::CH0_OUT..=reg::CH3_IN_LO => {
                let ch = (off / 0x0C) as usize;
                match off % 0x0C {
                    0 => {
                        self.channels[ch].out = val;
                        self.status |= wrst_bit(ch);
                    }
                    4 => self.channels[ch].in_hi = val,
                    8 => self.channels[ch].in_lo = val,
                    _ => {}
                }
            }
            reg::POLL => self.poll = val,
            reg::COM_CSR => self.write_com_csr(val, pads),
            reg::STATUS => self.write_status(val),
            reg::EXI_CLOCK_LOCK => self.exi_clock_lock = val,
            _ => {}
        }
    }

    fn write_com_csr(&mut self, val: u32, pads: &[PadInput; 4]) {
        // Writable fields: CHANNEL(1..2), INLNGTH(8..14), OUTLNGTH(16..22),
        // RDSTINTMSK(27), TCINTMSK(30).
        const WRITABLE: u32 = (0x3 << 1) | (0x7F << 8) | (0x7F << 16) | (1 << 27) | (1 << 30);
        let preserved = self.com_csr & !WRITABLE;
        self.com_csr = preserved | (val & WRITABLE);

        // Write-1-to-clear RDSTINT (bit 28) and TCINT (bit 31).
        if (val & (1 << 28)) != 0 {
            self.com_csr &= !(1 << 28);
        }
        if (val & (1 << 31)) != 0 {
            self.com_csr &= !(1 << 31);
        }

        // TSTART (bit 0) executes the Joybus buffer command on the selected channel.
        if (val & 1) != 0 {
            let ch = ((self.com_csr >> 1) & 0x3) as usize;
            let out_len_field = (self.com_csr >> 16) & 0x7F;
            let request_len = (((out_len_field.wrapping_sub(1)) & 0x7F) + 1) as usize;
            let resp = self.channels[ch].run_buffer(&mut self.io_buffer, request_len, &pads[ch]);
            self.com_csr &= !1; // Clear TSTART on completion.
            if resp < 0 {
                self.com_csr |= 1 << 29; // COMERR
                self.set_no_response(ch);
            } else {
                self.com_csr &= !(1 << 29);
            }
            self.com_csr |= 1 << 31; // TCINT
        }

        self.refresh_rdst_int();
    }

    fn write_status(&mut self, val: u32) {
        // Write-1-to-clear error bits (UNRUN, OVRUN, COLL, NOREP) per channel.
        const ERR_MASK: u32 = 0x0F0F_0F0F;
        self.status &= !(val & ERR_MASK);

        // WR (bit 31): send channel output commands to all 4 devices.
        if (val & (1 << 31)) != 0 {
            for ch in 0..4 {
                let poll_en = ((self.poll >> (7 - ch)) & 1) != 0;
                let cmd_word = self.channels[ch].out;
                self.channels[ch].apply_direct_command(cmd_word, poll_en);
            }
            // Clear WR (bit 31) and WRST0..3 (bits 28, 20, 12, 4).
            self.status &= !((1 << 31) | 0x1010_1010);
        }
    }

    #[inline]
    fn set_no_response(&mut self, ch: usize) {
        self.status |= 0x0800_0000 >> (ch * 8);
    }

    #[inline]
    fn refresh_rdst_int(&mut self) {
        const ALL_RDST: u32 = 0x2020_2020;
        if (self.status & ALL_RDST) != 0 {
            self.com_csr |= 1 << 28;
        } else {
            self.com_csr &= !(1 << 28);
        }
    }
}

#[inline]
const fn rdst_bit(ch: usize) -> u32 {
    0x2000_0000 >> (ch * 8)
}

#[inline]
const fn wrst_bit(ch: usize) -> u32 {
    0x1000_0000 >> (ch * 8)
}

impl Stateful for SerialInterface {
    fn state(&mut self, io: &mut StateIo) {
        self.channels.state(io);
        self.poll.state(io);
        self.com_csr.state(io);
        self.status.state(io);
        self.exi_clock_lock.state(io);
        self.io_buffer.state(io);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn si_joybus_id_origin_poll_and_rumble_across_four_ports() {
        let mut si = SerialInterface::new();
        let mut pads = [PadInput::default(); 4];
        pads[0] = PadInput {
            connected: true,
            buttons: pad_buttons::A | pad_buttons::L,
            stick_x: 0xC0,
            stick_y: 0x40,
            c_stick_x: 0x90,
            c_stick_y: 0x70,
            trigger_l: 255,
            trigger_r: 120, // Half-pulled analog R without digital click!
            analog_a: 0,
            analog_b: 0,
        };
        pads[2] = PadInput::connected();

        // 1. Query Joybus ID on port 0 (cmd 0x00, out=1, in=3, TCINTMSK=1, TSTART=1).
        si.write32(reg::IO_BUFFER, 0x0000_0000, &pads);
        si.write32(reg::COM_CSR, 1 | (3 << 8) | (1 << 16) | (1 << 30), &pads);
        assert!(si.irq_pending());
        assert_eq!(si.read32(reg::IO_BUFFER) & 0xFFFF_FF00, SI_GC_CONTROLLER_ID);

        // 2. Query Joybus Origin (0x41) on port 0.
        si.write32(reg::IO_BUFFER, 0x4100_0000, &pads);
        si.write32(reg::COM_CSR, 1 | (10 << 8) | (1 << 16) | (1 << 31), &pads);
        assert_eq!(si.io_buffer[2..6], [0x80, 0x80, 0x80, 0x80]);

        // 3. Enable polling on all 4 ports (EN0..3 = 0xF0), poll via VI trigger,
        // and verify port 0 analog trigger vs digital click.
        si.write32(reg::POLL, (492 << 16) | (1 << 8) | 0xF0, &pads);
        si.poll_devices(&pads);
        let hi = si.read32(reg::CH0_IN_HI);
        let lo = si.read32(reg::CH0_IN_LO);
        let btns = (hi >> 16) as u16;
        assert_ne!(btns & pad_buttons::A, 0);
        assert_ne!(btns & pad_buttons::L, 0);
        assert_eq!(btns & pad_buttons::R, 0, "R at 120/255 has no digital click");
        assert_ne!(btns & pad_buttons::USE_ORIGIN, 0);
        assert_eq!((hi >> 8) as u8, 0xC0);
        assert_eq!(hi as u8, 0x40);
        // Mode 3 default packing: [c_stick_x, c_stick_y, trigger_l, trigger_r].
        assert_eq!(lo.to_be_bytes(), [0x90, 0x70, 255, 120]);

        // Disconnected port 1 sets NOREP1.
        assert_ne!(si.read32(reg::STATUS) & (0x0800_0000 >> 8), 0);

        // 4. Send rumble command to port 0 via CH0_OUT + STATUS.WR.
        si.write32(reg::CH0_OUT, 0x0040_0301, &pads);
        si.write32(reg::STATUS, 1 << 31, &pads);
        assert_eq!(si.rumble(0), RumbleCommand::Rumble);

        // Stop hard rumble command.
        si.write32(reg::CH0_OUT, 0x0040_0302, &pads);
        si.write32(reg::STATUS, 1 << 31, &pads);
        assert_eq!(si.rumble(0), RumbleCommand::StopHard);
    }

    #[test]
    fn si_direct_poll_modes_zero_through_four() {
        let mut ch = GcControllerChannel::default();
        let pad = PadInput {
            connected: true,
            buttons: pad_buttons::B,
            stick_x: 0x80,
            stick_y: 0x80,
            c_stick_x: 0xA0,
            c_stick_y: 0x50,
            trigger_l: 0xF0,
            trigger_r: 0x30,
            analog_a: 0xC0,
            analog_b: 0x40,
        };
        for mode in 0u8..=7 {
            ch.mode = mode;
            let (_hi, lo) = ch.pack_poll(&pad);
            match mode {
                3 => assert_eq!(lo, 0xA050_F030),
                1 => assert_eq!(lo, 0xA5F0_30C4),
                2 => assert_eq!(lo, 0xA5F3_C040),
                4 => assert_eq!(lo, 0xA050_C040),
                _ => assert_eq!(lo, 0xA050_F3C4),
            }
        }
    }

    #[test]
    fn si_poll_devices_honors_en_bits_and_write16_updates_registers() {
        let mut si = SerialInterface::new();
        let mut pads = [PadInput::default(); 4];
        pads[0] = PadInput { connected: true, buttons: pad_buttons::A, ..PadInput::connected() };

        // With EN0..3 all zero, polling must not populate IN_HI or set NOREP/RDST.
        si.poll_devices(&pads);
        assert_eq!(si.read32(reg::STATUS), 0);
        assert_eq!(si.read32(reg::CH0_IN_HI), 0);

        // Enable only port 0 (EN0 = bit 7) via 16-bit write to SI_POLL low halfword.
        si.write16(reg::POLL + 2, 0x0180);
        assert_eq!(si.read32(reg::POLL), (492 << 16) | 0x0180);

        si.poll_devices(&pads);
        assert_ne!(si.read32(reg::STATUS) & rdst_bit(0), 0);
        // Disconnected ports 1..3 remain unpolled and must NOT have NOREP set.
        assert_eq!(si.read32(reg::STATUS) & (0x0800_0000 >> 8), 0);
        assert_eq!(si.read32(reg::STATUS) & (0x0800_0000 >> 16), 0);
        assert_eq!(si.read32(reg::STATUS) & (0x0800_0000 >> 24), 0);
        assert_ne!((si.read32(reg::CH0_IN_HI) >> 16) as u16 & pad_buttons::A, 0);

        // 16-bit writes to CH0_OUT + STATUS high halfword (WR) trigger rumble cleanly.
        si.write16_with_pads(reg::CH0_OUT, 0x0040, &pads);
        si.write16_with_pads(reg::CH0_OUT + 2, 0x0301, &pads);
        si.write16_with_pads(reg::STATUS, 0x8000, &pads);
        assert_eq!(si.rumble(0), RumbleCommand::Rumble);
    }
}
