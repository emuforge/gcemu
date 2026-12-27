//! Shared Nintendo GameCube hardware contracts: clocks, scheduling, memory
//! map, interrupts, configuration, controller input, and subsystem traits.
//!
//! Every GameCube subsystem crate (`gc-cpu`, `gc-dvd`, `gc-dsp`, `gc-gx`,
//! `gc-ipl`, `gc-bus`, `gc-jit`, `gc-gx-vk`) communicates through the frozen
//! types in this crate so parallel implementation stays decoupled and acyclic.
#![forbid(unsafe_code)]

pub mod bus;
pub mod clock;
pub mod config;
pub mod irq;
pub mod map;
pub mod pad;
pub mod sched;

pub use bus::{AudioSink, Bus, Cost, DiscDrive, DiscError, DmaMemory, DspInterface, GxBackend};
pub use clock::{
    AUDIO_32KHZ, AUDIO_48KHZ, Cycle, DSP_HZ, Domain, FLIPPER_BUS_HZ, GEKKO_HZ, SRAM_1T_BUS_HZ,
    TIMEBASE_HZ, TIMER_RATIO,
};
pub use config::{
    CpuMode, DeinterlaceMode, DiscSpeed, DspMode, GpuMode, GxRenderConfig, Language, PowerOn,
    Region, TextureFilter, VideoStandard,
};
pub use irq::{IrqLine, PiIrq};
pub use pad::{PadInput, RumbleCommand, pad_buttons};
pub use sched::{Deadline, NEVER, Timed, lazy_matches_stepped};
