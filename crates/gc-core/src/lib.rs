//! Top-level Nintendo GameCube [`Machine`] coordinator (M7).
//!
//! `gc-core` is a pure emulation library with no windowing, sound device,
//! gamepad driver, or front-end dependencies.
#![forbid(unsafe_code)]

use gc_bus::SystemBus;
use gc_cpu::Gekko;
use gc_jit::GekkoJit;
use gc_types::{CpuMode, DspMode, PadInput, PowerOn, VideoStandard};

/// Complete Nintendo GameCube console instance.
pub struct Machine {
    /// Gekko PowerPC 750CXe CPU state.
    pub cpu: Gekko,
    /// Native Gekko JIT backend.
    pub jit: GekkoJit,
    /// Active CPU execution mode (`Automatic`, `Jit`, or `Interpreter`).
    pub cpu_mode: CpuMode,
    /// Unified system bus and attached hardware subsystems.
    pub bus: SystemBus,
    /// Active video standard (`Ntsc`, `Pal`, or `Pal60`).
    pub video: VideoStandard,
    /// Total frames completed since power-on.
    pub frame_count: u64,
}

impl Machine {
    /// Powers on a fresh GameCube machine with deterministic settings.
    #[must_use]
    pub fn new(power_on: PowerOn, video: VideoStandard, dsp_mode: DspMode) -> Self {
        let mut cpu = Gekko::new();
        cpu.reset();
        Self {
            cpu,
            jit: GekkoJit::new(),
            cpu_mode: CpuMode::Automatic,
            bus: SystemBus::new(power_on, dsp_mode),
            video,
            frame_count: 0,
        }
    }

    /// Selects the active CPU execution mode.
    pub fn set_cpu_mode(&mut self, mode: CpuMode) {
        self.cpu_mode = mode;
    }

    /// Updates controller inputs for all four GameCube controller ports.
    pub fn set_pads(&mut self, pads: [PadInput; 4]) {
        self.bus.pads = pads;
    }

    /// Resets the console cleanly with new power-on parameters.
    pub fn reset(&mut self, power_on: PowerOn) {
        self.cpu.reset();
        self.jit.clear();
        self.bus.reset(power_on);
        self.frame_count = 0;
    }

    /// Advances the console by one nominal video frame.
    pub fn step_frame(&mut self) {
        let target = self.cpu.cycles + self.video.gekko_cycles_per_frame();
        match self.cpu_mode {
            CpuMode::Interpreter => self.cpu.run_until(&mut self.bus, target),
            CpuMode::Automatic | CpuMode::Jit => {
                if GekkoJit::is_supported() {
                    self.jit.run_until(&mut self.cpu, &mut self.bus, target);
                } else {
                    self.cpu.run_until(&mut self.bus, target);
                }
            }
        }
        self.frame_count += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn machine_boots_and_steps_one_ntsc_frame() {
        let mut machine = Machine::new(PowerOn::default(), VideoStandard::Ntsc, DspMode::default());
        assert_eq!(machine.bus.dsp.mode, DspMode::Lle);
        machine.step_frame();
        assert_eq!(machine.frame_count, 1);
        assert_eq!(machine.cpu.cycles, VideoStandard::Ntsc.gekko_cycles_per_frame());
    }
}
