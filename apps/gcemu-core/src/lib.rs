//! Nintendo GameCube shared library exporting emuforge's C API (`forge-c` v0.2).
//!
//! Exports only `emuforge_*` symbols via [`forge_c::export!`] (GameCube is a
//! live core). All emulation logic and assets live in [`gcemu`].

forge_c::export!(gcemu::CORE, gcemu::ASSETS);
