//! Headless compatibility lab for gcemu on `forge-lab` (stub in M1; wired in M7).
#![forbid(unsafe_code)]

use std::process::ExitCode;

use gc_core::Machine;
use gc_types::{DspMode, PowerOn, VideoStandard};

fn main() -> ExitCode {
    let _machine = Machine::new(PowerOn::default(), VideoStandard::Ntsc, DspMode::default());
    let _schema = forge_lab::data::SCHEMA;
    println!("gcemu-lab stub (M1): sweep/summary/pack/serve/ask implemented in M7");
    ExitCode::SUCCESS
}
