#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Clean-room bare-metal GameCube .dol builder and runner for gcemu hwtests.

Compiles C/ASM test suites using stock host LLVM (`clang --target=powerpc-none-eabi
-mcpu=750 -mbig-endian` + `ld.lld-19`) and packs each ELF32 executable into a
standard Nintendo GameCube `.dol` image with zero devkitPPC/libogc dependency.
"""

from __future__ import annotations

import argparse
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent.parent
COMMON_DIR = ROOT / "common"
BUILD_DIR = ROOT / "build"

TESTS = [
    "cpu_fpu_fprf",
    "cpu_paired_singles",
    "cpu_int_mmu",
    "gx_tev_efb",
    "gx_lighting_fog_ind",
    "bus_vi_exi_dsp",
]

PT_LOAD = 1
PF_X = 1
SHT_NOBITS = 8
SHF_ALLOC = 2
SHF_EXECINSTR = 4


def find_lld() -> str:
    for cand in ("ld.lld-19", "ld.lld", "ld.lld-18", "ld.lld-20"):
        path = shutil.which(cand)
        if path:
            return path
    raise RuntimeError("No ld.lld linker found in PATH (tried ld.lld-19, ld.lld)")


def elf32_to_dol(elf_path: Path, dol_path: Path) -> None:
    """Convert a 32-bit big-endian PowerPC ELF executable into a GameCube .dol."""
    data = elf_path.read_bytes()
    if len(data) < 52 or data[:4] != b"\x7fELF":
        raise ValueError(f"{elf_path}: invalid ELF magic")
    ei_class, ei_data = data[4], data[5]
    if ei_class != 1 or ei_data != 2:
        raise ValueError(f"{elf_path}: expected 32-bit big-endian ELF")

    (
        _e_type,
        _e_machine,
        _e_version,
        e_entry,
        _e_phoff,
        e_shoff,
        _e_flags,
        _e_ehsize,
        _e_phentsize,
        _e_phnum,
        e_shentsize,
        e_shnum,
        _e_shstrndx,
    ) = struct.unpack_from(">HHIIIIIHHHHHH", data, 16)

    text_secs: list[tuple[int, bytes]] = []
    data_secs: list[tuple[int, bytes]] = []
    bss_start: int | None = None
    bss_end: int = 0

    for idx in range(e_shnum):
        off = e_shoff + idx * e_shentsize
        (
            _sh_name,
            sh_type,
            sh_flags,
            sh_addr,
            sh_offset,
            sh_size,
            _sh_link,
            _sh_info,
            _sh_addralign,
            _sh_entsize,
        ) = struct.unpack_from(">IIIIIIIIII", data, off)

        if (sh_flags & SHF_ALLOC) == 0 or sh_size == 0:
            continue

        if sh_type == SHT_NOBITS:
            if bss_start is None or sh_addr < bss_start:
                bss_start = sh_addr
            if sh_addr + sh_size > bss_end:
                bss_end = sh_addr + sh_size
            continue

        sec_bytes = data[sh_offset : sh_offset + sh_size]
        # Pad each section to 32-byte alignment as required by GameCube DOL loaders.
        pad = (-len(sec_bytes)) & 31
        if pad:
            sec_bytes += b"\x00" * pad

        if sh_flags & SHF_EXECINSTR:
            text_secs.append((sh_addr, sec_bytes))
        else:
            data_secs.append((sh_addr, sec_bytes))

    if len(text_secs) > 7:
        raise ValueError(f"{elf_path}: too many text sections ({len(text_secs)} > 7)")
    if len(data_secs) > 11:
        raise ValueError(f"{elf_path}: too many data sections ({len(data_secs)} > 11)")

    # Build 0x100-byte DOL header.
    offsets = [0] * 18
    addrs = [0] * 18
    sizes = [0] * 18
    payload = bytearray()
    cur_off = 0x100

    for i, (addr, blob) in enumerate(text_secs):
        offsets[i] = cur_off
        addrs[i] = addr
        sizes[i] = len(blob)
        payload.extend(blob)
        cur_off += len(blob)

    for i, (addr, blob) in enumerate(data_secs):
        slot = 7 + i
        offsets[slot] = cur_off
        addrs[slot] = addr
        sizes[slot] = len(blob)
        payload.extend(blob)
        cur_off += len(blob)

    bss_addr = bss_start if bss_start is not None else 0
    bss_size = (bss_end - bss_addr) if bss_start is not None else 0

    header = bytearray(0x100)
    struct.pack_into(">18I", header, 0x00, *offsets)
    struct.pack_into(">18I", header, 0x48, *addrs)
    struct.pack_into(">18I", header, 0x90, *sizes)
    struct.pack_into(">III", header, 0xD8, bss_addr, bss_size, e_entry)

    dol_path.write_bytes(bytes(header) + bytes(payload))


def build_all() -> list[Path]:
    clang = shutil.which("clang")
    if not clang:
        raise RuntimeError("clang not found in PATH")
    lld = find_lld()

    BUILD_DIR.mkdir(parents=True, exist_ok=True)

    cflags = [
        "--target=powerpc-none-eabi",
        "-mcpu=750",
        "-mbig-endian",
        "-mhard-float",
        "-ffreestanding",
        "-nostdlib",
        "-fno-builtin",
        "-fno-stack-protector",
        "-fno-exceptions",
        "-fno-asynchronous-unwind-tables",
        "-Wall",
        "-Wextra",
        "-O2",
        f"-I{COMMON_DIR}",
    ]

    crt0_obj = BUILD_DIR / "crt0.o"
    subprocess.run(
        [clang, *cflags, "-c", str(COMMON_DIR / "crt0.S"), "-o", str(crt0_obj)],
        check=True,
    )

    built: list[Path] = []
    for name in TESTS:
        src = ROOT / f"{name}.c"
        obj = BUILD_DIR / f"{name}.o"
        elf = BUILD_DIR / f"{name}.elf"
        dol = BUILD_DIR / f"{name}.dol"

        subprocess.run([clang, *cflags, "-c", str(src), "-o", str(obj)], check=True)
        subprocess.run(
            [
                lld,
                "-m",
                "elf32ppc",
                "-T",
                str(COMMON_DIR / "gc.ld"),
                "-nostdlib",
                "--gc-sections",
                "-o",
                str(elf),
                str(crt0_obj),
                str(obj),
            ],
            check=True,
        )
        elf32_to_dol(elf, dol)
        built.append(dol)
        print(f"Built {dol.relative_to(REPO_ROOT)} ({dol.stat().st_size} bytes)")

    return built


def run_suite(dols: list[Path], gcemu_dev: Path, frames: int) -> int:
    if not gcemu_dev.exists():
        print(f"error: gcemu-dev binary not found at {gcemu_dev}", file=sys.stderr)
        return 2

    configs = [
        ("interp+sw", ["--cpu", "interpreter", "--gpu", "software"]),
        ("jit+sw", ["--cpu", "jit", "--gpu", "software", "--check-jit"]),
        ("interp+vk", ["--cpu", "interpreter", "--gpu", "vulkan"]),
        ("jit+vk", ["--cpu", "jit", "--gpu", "vulkan"]),
    ]

    failures = 0
    for dol in dols:
        for label, extra in configs:
            cmd = [
                str(gcemu_dev),
                "run",
                str(dol),
                "--frames",
                str(frames),
                "--dsp",
                "lle",
                "--osreport",
                *extra,
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            lines = [
                ln.strip()
                for ln in res.stdout.splitlines()
                if ln.strip().startswith(("[hwtest]", "[PASS]", "[FAIL]", "[SUMMARY]"))
            ]
            summary = next((ln for ln in lines if ln.startswith("[SUMMARY]")), "")
            ok = (res.returncode == 0) and summary.startswith("[SUMMARY] PASS")
            status = "PASS" if ok else "FAIL"
            print(f"{dol.name:26s} [{label:9s}] -> {status}  {summary}")
            if not ok:
                failures += 1
                for ln in lines:
                    print(f"    {ln}")
                if res.stderr.strip():
                    print(f"    stderr: {res.stderr.strip()}")
    return 1 if failures else 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Build and optionally run gcemu bare-metal hwtests")
    ap.add_argument("--run", action="store_true", help="Run built .dol tests on gcemu-dev")
    ap.add_argument(
        "--gcemu-dev",
        type=Path,
        default=REPO_ROOT / "target/release/gcemu-dev",
        help="Path to gcemu-dev executable",
    )
    ap.add_argument("--frames", type=int, default=2, help="Frames to step per test")
    args = ap.parse_args()

    dols = build_all()
    if args.run:
        return run_suite(dols, args.gcemu_dev, args.frames)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
