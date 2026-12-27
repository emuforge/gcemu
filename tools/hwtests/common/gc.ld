/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Bare-metal Nintendo GameCube MEM1 linker script for gcemu hwtests. */

ENTRY(_start)

SECTIONS
{
    . = 0x80003100;

    .text ALIGN(32) : {
        *(.text.startup)
        *(.text .text.*)
    }

    .rodata ALIGN(32) : {
        *(.rodata .rodata.* .sdata2 .sdata2.*)
    }

    .data ALIGN(32) : {
        *(.data .data.* .sdata .sdata.*)
    }

    .bss ALIGN(32) : {
        __bss_start = .;
        *(.sbss .sbss.*)
        *(.bss .bss.*)
        *(COMMON)
        . = ALIGN(32);
        __bss_end = .;
    }

    /DISCARD/ : {
        *(.comment)
        *(.eh_frame)
        *(.eh_frame_hdr)
        *(.note.*)
        *(.gnu.attributes)
    }
}
