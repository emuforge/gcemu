//! Standalone Nintendo GameCube emulator entry point.
#![forbid(unsafe_code)]

#[cfg(not(target_os = "android"))]
fn main() -> std::process::ExitCode {
    forge_app::standalone::main_with_paths(&gcemu::EMULATOR, gcemu::load_path)
}

/// Android starts the library (`android_main`), not a desktop binary.
#[cfg(target_os = "android")]
fn main() {}
