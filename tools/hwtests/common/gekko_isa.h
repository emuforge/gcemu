/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Clean-room PowerPC 750 / Gekko Paired Singles & SPR helpers for bare-metal clang. */

#ifndef GCEMU_HWTESTS_GEKKO_ISA_H
#define GCEMU_HWTESTS_GEKKO_ISA_H

#include <stdint.h>

/* Bitcast helpers without strict-aliasing UB. */
static inline uint64_t f64_to_u64(double x) {
    union { double d; uint64_t u; } v;
    v.d = x;
    return v.u;
}

static inline double u64_to_f64(uint64_t x) {
    union { double d; uint64_t u; } v;
    v.u = x;
    return v.d;
}

static inline uint32_t f32_to_u32(float x) {
    union { float f; uint32_t u; } v;
    v.f = x;
    return v.u;
}

static inline float u32_to_f32(uint32_t x) {
    union { float f; uint32_t u; } v;
    v.u = x;
    return v.f;
}

/* Standard PowerPC 750 SPR / FPSCR helpers. */
static inline uint32_t mfspr_u32(const uint32_t spr_id) {
    uint32_t val = 0u;
    switch (spr_id) {
    case 1:   __asm__ volatile("mfspr %0, 1"   : "=r"(val)); break; /* XER */
    case 912: __asm__ volatile("mfspr %0, 912" : "=r"(val)); break; /* GQR0 */
    case 913: __asm__ volatile("mfspr %0, 913" : "=r"(val)); break; /* GQR1 */
    case 914: __asm__ volatile("mfspr %0, 914" : "=r"(val)); break; /* GQR2 */
    case 915: __asm__ volatile("mfspr %0, 915" : "=r"(val)); break; /* GQR3 */
    case 916: __asm__ volatile("mfspr %0, 916" : "=r"(val)); break; /* GQR4 */
    case 917: __asm__ volatile("mfspr %0, 917" : "=r"(val)); break; /* GQR5 */
    case 918: __asm__ volatile("mfspr %0, 918" : "=r"(val)); break; /* GQR6 */
    case 919: __asm__ volatile("mfspr %0, 919" : "=r"(val)); break; /* GQR7 */
    case 920: __asm__ volatile("mfspr %0, 920" : "=r"(val)); break; /* HID2 */
    case 921: __asm__ volatile("mfspr %0, 921" : "=r"(val)); break; /* WPAR */
    case 922: __asm__ volatile("mfspr %0, 922" : "=r"(val)); break; /* DMA_U */
    case 923: __asm__ volatile("mfspr %0, 923" : "=r"(val)); break; /* DMA_L */
    default: break;
    }
    return val;
}

static inline void mtspr_u32(const uint32_t spr_id, uint32_t val) {
    switch (spr_id) {
    case 1:   __asm__ volatile("mtspr 1, %0"   :: "r"(val)); break;
    case 912: __asm__ volatile("mtspr 912, %0" :: "r"(val)); break;
    case 913: __asm__ volatile("mtspr 913, %0" :: "r"(val)); break;
    case 914: __asm__ volatile("mtspr 914, %0" :: "r"(val)); break;
    case 915: __asm__ volatile("mtspr 915, %0" :: "r"(val)); break;
    case 916: __asm__ volatile("mtspr 916, %0" :: "r"(val)); break;
    case 917: __asm__ volatile("mtspr 917, %0" :: "r"(val)); break;
    case 918: __asm__ volatile("mtspr 918, %0" :: "r"(val)); break;
    case 919: __asm__ volatile("mtspr 919, %0" :: "r"(val)); break;
    case 920: __asm__ volatile("mtspr 920, %0" :: "r"(val)); break;
    case 921: __asm__ volatile("mtspr 921, %0" :: "r"(val)); break;
    case 922: __asm__ volatile("mtspr 922, %0" :: "r"(val)); break;
    case 923: __asm__ volatile("mtspr 923, %0" :: "r"(val)); break;
    default: break;
    }
}

static inline uint32_t read_fpscr(void) {
    double tmp = 0.0;
    __asm__ volatile("mffs %0" : "=f"(tmp));
    return (uint32_t)(f64_to_u64(tmp) & 0xFFFFFFFFu);
}

static inline void write_fpscr(uint32_t fpscr) {
    double tmp = u64_to_f64((uint64_t)fpscr);
    __asm__ volatile("mtfsf 0xFF, %0" :: "f"(tmp));
}

/* Pack GQR value: ld_scale (6-bit signed), ld_type (0=f32,4=u8,5=u16,6=s8,7=s16),
 * st_scale (6-bit signed), st_type. */
static inline uint32_t make_gqr(int ld_scale, uint32_t ld_type, int st_scale, uint32_t st_type) {
    return ((((uint32_t)ld_scale) & 0x3Fu) << 24)
         | ((ld_type & 7u) << 16)
         | ((((uint32_t)st_scale) & 0x3Fu) << 8)
         | (st_type & 7u);
}

/*
 * Gekko Opcode 4 / 56 / 60 raw big-endian instruction encodings for stock clang.
 * Standard LLVM ppc32 assembler accepts all PPC 750 instructions but does not
 * recognize Nintendo's custom Gekko Paired Singles mnemonics, so we emit exact
 * 32-bit instruction words via `.long` with fixed register allocations.
 */
#define GEKKO_A(op, d, a, b, c, xo) \
    (((op) << 26) | ((d) << 21) | ((a) << 16) | ((b) << 11) | ((c) << 6) | ((xo) << 1))

#define GEKKO_X(op, d, a, b, xo) \
    (((op) << 26) | ((d) << 21) | ((a) << 16) | ((b) << 11) | ((xo) << 1))

#define GEKKO_PSQ(op, ds, a, w, gqr, disp12) \
    (((op) << 26) | ((ds) << 21) | ((a) << 16) | (((w) & 1) << 15) | (((gqr) & 7) << 12) | ((disp12) & 0xFFF))

#define STR1(x) #x
#define STR(x)  STR1(x)
#define EMIT_WORD(w) ".long " STR(w) "\n\t"

/* Paired Singles A-form (op=4) */
#define ENC_PS_SUM0(d, a, c, b)   GEKKO_A(4, d, a, b, c, 10)
#define ENC_PS_SUM1(d, a, c, b)   GEKKO_A(4, d, a, b, c, 11)
#define ENC_PS_MULS0(d, a, c)     GEKKO_A(4, d, a, 0, c, 12)
#define ENC_PS_MULS1(d, a, c)     GEKKO_A(4, d, a, 0, c, 13)
#define ENC_PS_MADDS0(d, a, c, b) GEKKO_A(4, d, a, b, c, 14)
#define ENC_PS_MADDS1(d, a, c, b) GEKKO_A(4, d, a, b, c, 15)
#define ENC_PS_DIV(d, a, b)       GEKKO_A(4, d, a, b, 0, 18)
#define ENC_PS_SUB(d, a, b)       GEKKO_A(4, d, a, b, 0, 20)
#define ENC_PS_ADD(d, a, b)       GEKKO_A(4, d, a, b, 0, 21)
#define ENC_PS_SEL(d, a, c, b)    GEKKO_A(4, d, a, b, c, 23)
#define ENC_PS_RES(d, b)          GEKKO_A(4, d, 0, b, 0, 24)
#define ENC_PS_MUL(d, a, c)       GEKKO_A(4, d, a, 0, c, 25)
#define ENC_PS_RSQRTE(d, b)       GEKKO_A(4, d, 0, b, 0, 26)
#define ENC_PS_MSUB(d, a, c, b)   GEKKO_A(4, d, a, b, c, 28)
#define ENC_PS_MADD(d, a, c, b)   GEKKO_A(4, d, a, b, c, 29)
#define ENC_PS_NMSUB(d, a, c, b)  GEKKO_A(4, d, a, b, c, 30)
#define ENC_PS_NMADD(d, a, c, b)  GEKKO_A(4, d, a, b, c, 31)

/* Paired Singles X-form (op=4) */
#define ENC_PS_NEG(d, b)          GEKKO_X(4, d, 0, b, 40)
#define ENC_PS_MR(d, b)           GEKKO_X(4, d, 0, b, 72)
#define ENC_PS_NABS(d, b)         GEKKO_X(4, d, 0, b, 136)
#define ENC_PS_ABS(d, b)          GEKKO_X(4, d, 0, b, 264)
#define ENC_PS_MERGE00(d, a, b)   GEKKO_X(4, d, a, b, 528)
#define ENC_PS_MERGE01(d, a, b)   GEKKO_X(4, d, a, b, 560)
#define ENC_PS_MERGE10(d, a, b)   GEKKO_X(4, d, a, b, 592)
#define ENC_PS_MERGE11(d, a, b)   GEKKO_X(4, d, a, b, 624)
#define ENC_DCBZ_L(a, b)          GEKKO_X(4, 0, a, b, 1014)

/* Quantized Load/Store (op=56, op=60) */
#define ENC_PSQ_L(d, a, w, gqr, disp12)  GEKKO_PSQ(56, d, a, w, gqr, disp12)
#define ENC_PSQ_ST(s, a, w, gqr, disp12) GEKKO_PSQ(60, s, a, w, gqr, disp12)

#endif /* GCEMU_HWTESTS_GEKKO_ISA_H */
