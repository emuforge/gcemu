# The hardware

A page for each major part of the Nintendo GameCube, its disc and executable formats, and our
built-in HLE IPL replacement. Each page records what the hardware does, how gcemu emulates it,
where its facts come from, and any open questions.

- [Gekko CPU](cpu.md): PowerPC 750CXe interpreter, Paired Singles, MMU, Locked L1, and Write Gather Pipe.
- [Gekko JIT](jit.md): native `x86_64` and `AArch64` dynamic recompiler on `forge-jit-memory`.
- [Bus and peripherals](bus.md): 486 MHz `Deadline` scheduler, MEM1/ARAM, PI, MI, VI, EXI, Memory Cards, and AI.
- [Controllers](controllers.md): Serial Interface (SI) Joybus 4-port GameCube controllers, analog triggers, and rumble.
- [Disc drive and formats](dvd.md): RVZ, WIA, ISO/GCM, CISO, GCZ, DOL/ELF, `ReadAt` disc streaming, FST, and the Drive Interface (DI).
- [Macronix DSP and audio](dsp.md): GC-only DSP HLE (default), selectable 16-bit DSP LLE (`free_dsp_rom` v0.4), ARAM/AI DMA, and DTK.
- [Macronix DSP JIT](dsp-jit.md): native `x86_64` and `AArch64` Macronix DSP dynamic recompiler on `forge-jit-memory`.
- [Flipper GX](gx.md): CP FIFO, XF, BP/TEV, PE/EFB, and the exact 1x reference software renderer.
- [Vulkan GX renderer](gx-vk.md): dedicated-thread Vulkan 1.1+ renderer with Dolphin-style specialized SPIR-V 1.3 shaders, hybrid async ubershaders, and zero-copy GPU sharing.
- [Built-in HLE IPL](ipl.md): BS1/BS2 boot, `OSLowMem`, Apploader, EXI RTC/SRAM, and Apache-2.0 Droid Sans fonts.
