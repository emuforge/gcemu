# gcemu Clean-Room GameCube Hardware Accuracy Tests

Self-contained, bare-metal PowerPC 750 / Gekko + Flipper GX hardware accuracy tests compiled directly to standalone GameCube `.dol` executables using the host LLVM toolchain (`clang --target=powerpc-none-eabi -mcpu=750` + `ld.lld-19`), with zero dependency on `devkitPPC` or `libogc`.

All source files in this directory are original clean-room implementations licensed under `GPL-3.0-or-later`.

## Tests

1. `cpu_fpu_fprf.dol`: Gekko FPU `FPSCR.FPRF` 5-bit result flags (including `C` bit preservation on `fcmpo`), `FPSCR.NI` output-only denormal FTZ, `frsp`, `fctiw` / `fctiwz` (`-0.0` bit-31 quirk and all 4 rounding modes), `fres` / `frsqrte` hardware estimate tables, NaN propagation priority, and single-precision 2Sum FMA tie-breaking.
2. `cpu_paired_singles.dol`: Gekko Paired Singles arithmetic and lane operations (`ps_add`, `ps_sub`, `ps_mul`, `ps_madd`, `ps_msub`, `ps_nmadd`, `ps_merge00/01/10/11`, `ps_sum0`, `ps_sum1`, `ps_muls0`, `ps_muls1`, `ps_sel`, `ps_res`, `ps_rsqrte`, `ps_neg`, `ps_abs`, `ps_nabs`, `ps_mr`) and quantized loads/stores (`psq_l`, `psq_st`) across all GQR formats (`f32`, `u8`, `u16`, `s8`, `s16`) and positive/negative 6-bit scales.
3. `cpu_int_mmu.dol`: Integer rotate/mask instructions (`rlwimi`, `rlwinm`, `rlwnm` including wrap-around masks where `me < mb`), `srawi` carry (`XER.CA`), `cr*` / `mtxer` / `mtspr` (`XER`, `GQR`), and Gekko `DBAT` / Locked L1 Cache (`0xE000_0000`, `dcbz_l`, `DMA_U` / `DMA_L`) round-trips.
4. `gx_tev_efb.dol`: Flipper GX 11-bit signed TEV combiner math (positive/negative clamping, bias, scale, subtract), TEV compare mode, `Konst` selectors (`0..31`), EFB CPU poke/peek (`0xC800_0000` color + `PE_ALPHAREAD` modes + `0xC840_0000` Z24 depth peek), EFB-to-Texture copy readback, and `PE_BBOX` hardware bounding-box tracking.
5. `gx_lighting_fog_ind.dol`: Flipper XF hardware lighting fixed-point rounding (`(mat * (amb + (amb >> 7))) >> 8`), orthographic and perspective fog curves (`Lin`, `Exp`, `Exp2`, `BackExp`, `BackExp2`), indirect texturing (`IND_MTX` + `IND_CMD` UV perturbation), and `TEV_KSEL` RGBA swap tables (`rswap` and `tswap`).
6. `bus_vi_exi_dsp.dol`: VI beam/interrupt/TFBL registers, EXI Channel 0 Device 1 SRAM checksum + legal ANSI/SJIS `Yay0` font headers + IPL LFSR descrambler round-trip, ARAM DMA (`< 16 MiB` round-trip + `>= 16 MiB` zero-fill), and Macronix DSP LLE `free_dsp_rom` boot mailbox handshake (`0x8071_FEED`).

## Building and Running

```sh
python3 tools/hwtests/build.py
python3 tools/hwtests/build.py --run
```

Each test writes concise `[PASS]` / `[FAIL]` / `[SUMMARY]` lines over EXI Channel 0 Device 1 UART (`0x0080_0400`) and then enters a clean halt loop. Run any `.dol` directly with:

```sh
target/release/gcemu-dev run tools/hwtests/build/cpu_fpu_fprf.dol --frames 2 --osreport --cpu interpreter
target/release/gcemu-dev run tools/hwtests/build/cpu_fpu_fprf.dol --frames 2 --osreport --cpu jit --check-jit
```
