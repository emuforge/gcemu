//! Standalone Nintendo GameCube emulator binary.
//!
//! Registers desktop metadata ([`gcemu::DESKTOP`]) and launches `forge-app`'s
//! standalone mode using [`gcemu::EMULATOR`] and [`gcemu::load_path`].
#![forbid(unsafe_code)]

#[cfg(not(target_os = "android"))]
fn main() -> std::process::ExitCode {
    forge_app::desktop::set(gcemu::DESKTOP);
    forge_app::standalone::main_with_paths(&gcemu::EMULATOR, gcemu::load_path)
}

/// Android starts the library (`android_main`), not a desktop binary.
#[cfg(target_os = "android")]
fn main() {}
