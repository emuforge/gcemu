# Releasing

How gcemu builds, verifies, attests, and publishes releases through CI and local release scripts.

## CI workflows and published targets

`.github/workflows/ci.yml` and `.github/workflows/report.yml` call `emuforge/forge`'s shared
`emulator.yml`, `emulator-release.yml`, and `build-report.yml` workflows, plus a cross-target
`cargo check` matrix (`aarch64-apple-darwin`, `x86_64-pc-windows-msvc`, and
`aarch64-unknown-linux-musl`) that catches platform regressions before packaging runs.

Every push to `main` publishes a rolling nightly pre-release; pushing a version tag (`0.1.0`,
etc.) publishes a stable release with clean filenames (no commit SHA in artifact names) and
release notes extracted from [Releases](releases.md).

Published release artifacts per platform (matching `.github/workflows/ci.yml`):

| Platform | Architecture | Artifacts |
|---|---|---|
| Linux (glibc and musl) | `x86_64`, `aarch64` | Standalone AppImage and `.tar.gz`, `-core.zip` (`libgcemu_core.so`), `-lab.tar.gz`, and split debug symbols (`.tar.xz`) |
| macOS | `arm64` (Apple Silicon) | `gcemu.app` `.zip` with bundled `libMoltenVK.dylib` and `-core.zip` (`libgcemu_core.dylib`) |
| iOS | `arm64` | Unsigned/ad-hoc `.ipa` (`org.emuforge.gcemu`) with bundled `MoltenVK.framework` for sideloading and `-core.zip` |
| Windows | `x86_64` | Portable standalone `.zip` (static MSVC CRT `+crt-static`), `-core.zip` (`gcemu_core.dll`), and split debug symbols |
| Android | `arm64-v8a` | Signed `.apk` (`org.emuforge.gcemu`) and `-core.zip` (`libgcemu_core.so`) |

- **Core distribution (`-core.zip`):** Every platform's `-core.zip` packages `apps/gcemu-core`,
  which dual-exports `forge-c` v0.7 (`emuforge_*`) and `libretro` (`retro_*`). The
  [emuforge frontend](https://emuforge.org/frontend/) downloads SHA-256-verified `-core.zip`
  builds on demand, and [emuserver](https://emuforge.org/server/) loads `libgcemu_core` for
  browser streaming (with Linux DMA-BUF zero-copy encoding) and on-demand disc streaming.
- **Not published:** WebAssembly (`apps/gcemu-wasm` is intentionally absent because `gcemu` is a
  native Vulkan 1.1+ and JIT live core; browser play is provided through `emuserver` streaming).

## Build provenance attestation

All CI release artifacts carry GitHub Artifact Attestations signed by `emuforge/forge`'s reusable
release workflow. Verify any downloaded archive with the GitHub CLI:

```text
gh attestation verify <downloaded-file> --signer-repo emuforge/forge
```

## Local release builds

Build and verify release binaries directly from the workspace:

```text
# Build standalone app, forge-c live core cdylib, headless dev runner, and lab
cargo build --release -p gcemu -p gcemu-core -p gcemu-dev -p gcemu-lab

# Run all workspace checks (format, clippy, tests, bins, licenses, markdown)
tools/check.sh
```

Produced local release artifacts under `target/release/`:

| Binary / Library | Crate | Purpose |
|---|---|---|
| `gcemu` (`.exe` on Windows) | `apps/gcemu` | Standalone Nintendo GameCube emulator (`--core`, `--control`, `--install-desktop`) |
| `libgcemu_core.so` / `.dylib` / `gcemu_core.dll` | `apps/gcemu-core` | Dual-export `forge-c` v0.7 + `libretro` live core shared library (`emuforge_*` and `retro_*` exports + embedded assets) |
| `gcemu-dev` | `apps/gcemu-dev` | Headless developer CLI (`info`, `run`, `verify`, `hwtest`, `--check-jit`, `--dump-frame`) |
| `gcemu-lab` | `apps/gcemu-lab` | Unattended compatibility sweep and interactive lab (`forge-lab`) |

Verify exported `forge-c` and `libretro` symbols on Linux:

```text
nm -D target/release/libgcemu_core.so | grep ' T emuforge_'
nm -D target/release/libgcemu_core.so | grep ' T retro_'
```

### Local macOS, iOS, Windows, and Android packaging

Packaging assets live under `packaging/` (see `packaging/README.md`):

- `packaging/macos/gcemu.entitlements`: `com.apple.security.cs.allow-jit` for hardened-runtime
  signing of `MAP_JIT` code memory (`forge-jit-memory`) used by the native `AArch64` Gekko and
  Macronix DSP JITs.
- `packaging/windows/gcemu.ico`: multi-resolution Windows icon (16, 32, 48, and 256 px PNG-in-ICO
  entries from `assets/logo/gcemu-icon.svg`) embedded by `release/build-windows.sh`.
- `packaging/android/icon.png` and `packaging/android/background`: adaptive indigo launcher icon
  (`#0D0E1B`, generated from `assets/logo/gcemu-icon.svg` via `../forge/tools/android-icon.sh`).

Build local platform packages with the shared `../forge/release/` scripts (from a harness
checkout where `../forge` sits beside `gcemu`):

```text
# On Apple Silicon macOS (bundles Homebrew libMoltenVK.dylib + gcemu-core .dylib zip)
ARCHS=arm64 MOLTENVK=brew ../forge/release/build-macos.sh . maclocal

# On macOS with Xcode (unsigned/ad-hoc iOS .ipa + gcemu-core zip)
../forge/release/build-ios.sh . ioslocal

# On Windows Git Bash with MSVC Build Tools + LLVM (links +crt-static, verifies system-only DLL imports)
ARCHS=x86_64 ../forge/release/build-windows.sh . winlocal

# On Linux with Android SDK/NDK installed (produces arm64-v8a APK + libgcemu_core.so zip)
ANDROID_HOME=~/Android/Sdk ../forge/release/build-android.sh . androidlocal
```

Update [Releases](releases.md) with a `## <version>` section on `main` before cutting any version
tag.
