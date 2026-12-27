//! Native `x86_64` dynamic recompiler for the Nintendo GameCube Macronix DSP
//! built on `forge-jit-memory`.

#![deny(unsafe_op_in_unsafe_fn)]

/// Native Macronix DSP dynamic recompiler handle.
#[derive(Debug, Default)]
pub struct DspJit;

impl DspJit {
    /// Creates a new Macronix DSP JIT instance.
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}
