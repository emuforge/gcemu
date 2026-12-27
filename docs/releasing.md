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
| `libgcemu_core.so` / `.dylib` / `gcemu_core.dll` | `apps/gcemu-core` | Pure `forge-c` v0.2 live core shared library (`emuforge_*` exports + embedded assets) |
| `gcemu-dev` | `apps/gcemu-dev` | Headless developer CLI (`info`, `run`, `verify`, `--check-jit`, `--dump-frame`) |
| `gcemu-lab` | `apps/gcemu-lab` | Unattended compatibility sweep and interactive lab (`forge-lab`) |

Verify exported `forge-c` symbols on Linux:

```text
nm -D target/release/libgcemu_core.so | grep ' T emuforge_'
```

## Planned CI workflows and published targets

Once `gcemu` moves to upstream `emuforge/forge` and launches on GitHub, `.github/workflows/ci.yml`
and `.github/workflows/report.yml` will call `emuforge/forge`'s shared `emulator.yml`,
`emulator-release.yml`, and `build-report.yml` workflows:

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
