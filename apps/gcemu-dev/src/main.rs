//! Headless developer CLI for gcemu (stub in M1; expanded in M2-M7).
#![forbid(unsafe_code)]

use std::process::ExitCode;

use gc_core::Machine;
use gc_gx_vk::VulkanGxBackend;
use gc_types::{DspMode, GxRenderConfig, PowerOn, VideoStandard};

fn main() -> ExitCode {
    let mut machine = Machine::new(PowerOn::default(), VideoStandard::Ntsc, DspMode::default());
    if let Ok(vk) = VulkanGxBackend::new(GxRenderConfig::default()) {
        machine.bus.set_gx_backend(Box::new(vk));
    }
    machine.step_frame();
    println!(
        "gcemu-dev stub: stepped {} frame ({} cycles)",
        machine.frame_count, machine.cpu.cycles
    );
    ExitCode::SUCCESS
}
