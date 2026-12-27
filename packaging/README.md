# packaging

What a platform's release needs beyond the binary, one folder per platform.

- `android/`: the adaptive app icon foreground (`icon.png`, 432x432 RGBA) and
  background color (`background`, `#0D0E1B`), generated from
  `assets/logo/gcemu-icon.svg`. `forge`'s `tools/android-apk.sh` and
  `release/build-android.sh` package `org.emuforge.gcemu` (`arm64-v8a` APK) and
  the `forge-c` core zip.
- `linux/`: the Freedesktop desktop entry (`gcemu.desktop`) and 256x256 PNG icon
  (`gcemu.png`). `forge`'s `release/build-linux.sh` packages the AppImage,
  tarball, `gcemu-lab`, and `libgcemu_core.so`.
- `macos/`: the hardened-runtime entitlements (`gcemu.entitlements`, granting
  `com.apple.security.cs.allow-jit` for Apple Silicon `MAP_JIT`). `forge`'s
  `release/build-macos.sh` generates `Info.plist` and `.icns`, bundles
  `libMoltenVK.dylib`, and packages `gcemu.app` plus `libgcemu_core.dylib`.
- `windows/`: the multi-resolution Windows icon (`gcemu.ico`: 16, 32, 48, and
  256 px PNG-in-ICO entries). `forge`'s `release/build-windows.sh` embeds it
  into `gcemu.exe` (`/SUBSYSTEM:WINDOWS`, `+crt-static`), verifies system-only
  DLL imports, and packages the portable zip plus `gcemu_core.dll`.
