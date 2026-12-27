//! Native `x86_64` and `AArch64` (+ NEON) Gekko dynamic recompiler on
//! `forge-jit-memory` (M9).
//!
//! This is one of the two named crates permitted to contain `unsafe` code
//! (executable code buffer emission and W^X / `MAP_JIT` transitions). Every
//! `unsafe` block must carry a `// SAFETY:` justification.

use gc_cpu::Gekko;
use gc_types::{Bus, Cycle};

/// Native Gekko JIT execution state (stub in M1; implemented in M9).
#[derive(Debug, Default)]
pub struct GekkoJit {
    compiled_blocks: usize,
}

impl GekkoJit {
    /// Creates a new Gekko JIT instance.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns whether a native JIT backend and `forge-jit-memory` are
    /// available on this host target.
    #[must_use]
    pub fn is_supported() -> bool {
        let _ = core::mem::size_of::<forge_jit_memory::CodeMemory>();
        cfg!(any(target_arch = "x86_64", target_arch = "aarch64"))
    }

    /// Returns the number of compiled basic blocks currently cached.
    #[must_use]
    pub const fn compiled_blocks(&self) -> usize {
        self.compiled_blocks
    }

    /// Invalidates all cached translated blocks.
    pub fn clear(&mut self) {
        self.compiled_blocks = 0;
    }

    /// Executes guest code until `cpu.cycles >= deadline` (falls back to
    /// [`Gekko::run_until`] during M1 stubbing).
    pub fn run_until<B: Bus>(&mut self, cpu: &mut Gekko, bus: &mut B, deadline: Cycle) {
        cpu.run_until(bus, deadline);
    }
}
