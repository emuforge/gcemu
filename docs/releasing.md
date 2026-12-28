# Releasing

How gcemu builds and verifies release artifacts locally, and how future CI release workflows will
publish them once the repository launches.

## Local release builds

During initial bring-up (before remote CI launch), release binaries are built and verified locally
from the workspace using the isolated local `forge` copy at `../gcemu-forge`:

```text
# Build standalone app, forge-c live core cdylib, headless dev runner, and lab
cargo build --release -p gcemu -p gcemu-core -p gcemu-dev -p gcemu-lab

# Run all local workspace checks (format, clippy, tests, cargo-deny, forge-docs)
tools/check.sh
```

Produced local release artifacts under `target/release/`:

| Binary / Library | Crate | Purpose |
|---|---|---|
| `gcemu` (`.exe` on Windows) | `apps/gcemu` | Standalone Nintendo GameCube emulator (`--core`, `--control`, `--install-desktop`) |
| `libgcemu_core.so` / `.dylib` / `gcemu_core.dll` | `apps/gcemu-core` | Dual-export `forge-c` v0.6 + `libretro` live core shared library (`emuforge_*` and `retro_*` exports + embedded assets) |
| `gcemu-dev` | `apps/gcemu-dev` | Headless developer CLI (`info`, `run`, `verify`, `--check-jit`, `--dump-frame`) |
| `gcemu-lab` | `apps/gcemu-lab` | Unattended compatibility sweep and interactive lab (`forge-lab`) |

Verify exported `forge-c` symbols on Linux:

```text
nm -D target/release/libgcemu_core.so | grep ' T emuforge_'
```

### Local macOS (`.app`), Windows (`.zip`), and Android (`.apk`) packaging

Packaging assets live under `packaging/` (see `packaging/README.md`):

- `packaging/macos/gcemu.entitlements`: `com.apple.security.cs.allow-jit` for hardened-runtime
  signing of `MAP_JIT` code memory (`forge-jit-memory`) as the native AArch64 JIT backends come
  online.
- `packaging/windows/gcemu.ico`: multi-resolution Windows icon (16, 32, 48, and 256 px PNG-in-ICO
  entries from `assets/logo/gcemu-icon.svg`) embedded by `release/build-windows.sh`.
- `packaging/android/icon.png` and `packaging/android/background`: adaptive indigo launcher icon
  (`#0D0E1B`, generated from `assets/logo/gcemu-icon.svg` via
  `../gcemu-forge/tools/android-icon.sh`).

Build signed local packages with the `../gcemu-forge/release/` scripts:

```text
# On Apple Silicon macOS (bundles Homebrew libMoltenVK.dylib + gcemu-core .dylib zip)
ARCHS=arm64 MOLTENVK=brew ../gcemu-forge/release/build-macos.sh . maclocal

# On Windows Git Bash with MSVC Build Tools + LLVM (links +crt-static, verifies system-only DLL imports)
ARCHS=x86_64 ../gcemu-forge/release/build-windows.sh . winlocal

# On Linux with Android SDK/NDK installed (produces arm64-v8a APK + libgcemu_core.so zip)
ANDROID_HOME=~/Android/Sdk ../gcemu-forge/release/build-android.sh . androidlocal
```

## CI workflows and published targets

`.github/workflows/ci.yml` and `.github/workflows/report.yml` call `emuforge/forge`'s shared
`emulator.yml`, `emulator-release.yml`, and `build-report.yml` workflows (plus a cross-target
`cargo check` matrix for `aarch64-apple-darwin`, `x86_64-pc-windows-msvc`, and
`aarch64-unknown-linux-musl`). Before pushing `gcemu` to GitHub, switch the local `../gcemu-forge`
workspace paths in `Cargo.toml` to upstream `emuforge/forge`:

- **Linux (`x86_64`, `aarch64`; glibc and musl):** standalone AppImage + tarball, `-core.zip`
  (`libgcemu_core.so`), and `-lab.tar.gz`.
- **macOS (`arm64`, Apple Silicon):** `gcemu.app` bundle with bundled `libMoltenVK.dylib` and
  `-core.zip` (`libgcemu_core.dylib`).
- **Windows (`x86_64`):** portable standalone zip (static MSVC CRT) and `-core.zip`
  (`gcemu_core.dll`).
- **Android (`arm64-v8a`):** signed APK (`org.emuforge.gcemu`) and `-core.zip`
  (`libgcemu_core.so`).
- **Not published:** WebAssembly (`gcemu` is a live Vulkan 1.1+ + native JIT core) and dual-export
  libretro (live cores publish `-core.zip` for `forge-c`).

Update [Releases](releases.md) with a `## <version>` section on `main` before cutting any version
tag.
