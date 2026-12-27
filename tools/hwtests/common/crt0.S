/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Minimal bare-metal GameCube startup for clean-room hardware accuracy tests. */

    .section .text.startup, "ax", @progbits
    .globl _start
    .type _start, @function
_start:
    /* Set up stack in cached MEM1 (top of 23 MiB region). */
    lis     1, 0x8170
    ori     1, 1, 0x0000
    li      0, 0
    stwu    0, -16(1)

    /* Enable FPU in MSR (FP = bit 18 -> 0x2000). */
    mfmsr   3
    ori     3, 3, 0x2000
    mtmsr   3
    isync

    /* Enable Gekko LSQE (bit 31), WPE (bit 30), and PSE (bit 29) in HID2. */
    mfspr   3, 920
    oris    3, 3, 0xE000
    mtspr   920, 3
    isync

    /* Ensure Write Gather Pipe points to 0x0C00_8000. */
    lis     3, 0x0C00
    ori     3, 3, 0x8000
    mtspr   921, 3
    isync

    /* Zero .bss section. */
    lis     3, __bss_start@ha
    addi    3, 3, __bss_start@l
    lis     4, __bss_end@ha
    addi    4, 4, __bss_end@l
    li      5, 0
1:
    cmplw   3, 4
    bge     2f
    stw     5, 0(3)
    addi    3, 3, 4
    b       1b
2:

    /* Run C test suite. */
    bl      main

    /* Clean deterministic halt sentinel loop. */
.globl _hwtest_halt
_hwtest_halt:
    b       _hwtest_halt
    .size _start, . - _start
