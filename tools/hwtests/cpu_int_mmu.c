/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Clean-room bare-metal Gekko integer rotate/shift, CR/SPR, DBAT, and Locked L1 DMA tests. */

#include "gc_uart.h"
#include "gekko_isa.h"

static uint32_t rotl32(uint32_t v, uint32_t sh) {
    sh &= 31u;
    return sh ? ((v << sh) | (v >> (32u - sh))) : v;
}

static uint32_t ppc_mask(uint32_t mb, uint32_t me) {
    uint32_t lo = 0xFFFFFFFFu >> mb;
    uint32_t hi = (me < 31u) ? (0xFFFFFFFFu >> (me + 1u)) : 0u;
    uint32_t m = lo ^ hi;
    return (mb <= me) ? m : ~m;
}

static void test_rotate_masks(void) {
    test_begin("rotate_masks_rlw");

    static const uint32_t vals[4] = { 0x12345678u, 0xA5A55A5Au, 0xF000000Fu, 0x80000001u };

#define CHECK_RLWINM(sh, mb, me)                                               \
    do {                                                                       \
        uint32_t m = ppc_mask((mb), (me));                                     \
        for (size_t i = 0; i < 4; ++i) {                                       \
            uint32_t r = 0u;                                                   \
            uint32_t s = vals[i];                                              \
            __asm__ volatile("rlwinm %0, %1, " #sh ", " #mb ", " #me           \
                             : "=r"(r) : "r"(s));                              \
            test_check_u32(r, rotl32(s, (sh)) & m);                            \
        }                                                                      \
    } while (0)

#define CHECK_RLWIMI(sh, mb, me)                                               \
    do {                                                                       \
        uint32_t m = ppc_mask((mb), (me));                                     \
        for (size_t i = 0; i < 4; ++i) {                                       \
            uint32_t a = vals[(i + 1) & 3];                                    \
            uint32_t s = vals[i];                                              \
            uint32_t exp = (a & ~m) | (rotl32(s, (sh)) & m);                   \
            __asm__ volatile("rlwimi %0, %1, " #sh ", " #mb ", " #me           \
                             : "+r"(a) : "r"(s));                              \
            test_check_u32(a, exp);                                            \
        }                                                                      \
    } while (0)

    /* Normal masks (mb <= me) and wrap-around masks (me < mb). */
    CHECK_RLWINM(0, 0, 31);
    CHECK_RLWINM(5, 4, 27);
    CHECK_RLWINM(13, 24, 7);   /* wrap-around */
    CHECK_RLWINM(31, 31, 0);   /* wrap-around 2-bit split */
    CHECK_RLWINM(16, 16, 15);  /* full mask via wrap */

    CHECK_RLWIMI(0, 8, 23);
    CHECK_RLWIMI(7, 28, 3);    /* wrap-around insert */
    CHECK_RLWIMI(19, 31, 0);   /* wrap-around edge */
    CHECK_RLWIMI(31, 0, 0);

    /* Variable-shift rlwnm across shifts 0..31 with wrap-around mask (20..11). */
    uint32_t wrap_m = ppc_mask(20u, 11u);
    for (uint32_t sh = 0u; sh < 32u; ++sh) {
        uint32_t s = 0xCAFEBABEu;
        uint32_t r = 0u;
        __asm__ volatile("rlwnm %0, %1, %2, 20, 11" : "=r"(r) : "r"(s), "r"(sh));
        test_check_u32(r, rotl32(s, sh) & wrap_m);
    }

    test_end();
}

static void test_srawi_carry(void) {
    test_begin("srawi_carry");

    static const int32_t inputs[6] = {
        0, 1, -1, (int32_t)0x80000000u, (int32_t)0x80000001u, 0x7FFFFFFF
    };

#define CHECK_SRAWI(sh)                                                        \
    do {                                                                       \
        for (size_t i = 0; i < 6; ++i) {                                       \
            int32_t in = inputs[i];                                            \
            int32_t out = 0;                                                   \
            uint32_t ca = 0u;                                                  \
            __asm__ volatile(                                                  \
                "srawi %0, %2, " #sh "\n\t"                                    \
                "li %1, 0\n\t"                                                 \
                "addze %1, %1\n\t"                                             \
                : "=&r"(out), "=&r"(ca) : "r"(in) : "xer"                      \
            );                                                                 \
            int32_t exp_out = in >> (sh);                                      \
            uint32_t lost = ((sh) == 0) ? 0u : ((uint32_t)in & ((1u << (sh)) - 1u)); \
            uint32_t exp_ca = (in < 0 && lost != 0u) ? 1u : 0u;                \
            test_check_u32((uint32_t)out, (uint32_t)exp_out);                  \
            test_check_u32(ca, exp_ca);                                        \
        }                                                                      \
    } while (0)

    CHECK_SRAWI(0);
    CHECK_SRAWI(1);
    CHECK_SRAWI(7);
    CHECK_SRAWI(15);
    CHECK_SRAWI(30);
    CHECK_SRAWI(31);

    test_end();
}

static void test_cr_and_spr_bits(void) {
    test_begin("cr_and_spr_bits");

    /* CR0 SO propagation from XER[SO] + crset/crclr/crxor. */
    uint32_t cr = 0u;
    uint32_t xer_so = 0x80000000u;
    int32_t zero = 0;
    __asm__ volatile(
        "mtxer %1\n\t"
        "cmpwi 0, %2, 0\n\t"
        "crset 0\n\t"      /* set LT -> CR0 = 0b1011 = 0xB */
        "crclr 2\n\t"      /* clr EQ -> CR0 = 0b1001 = 0x9 */
        "crxor 1, 0, 3\n\t"/* GT = LT ^ SO = 0 -> CR0 = 0x9 */
        "mfcr %0\n\t"
        : "=r"(cr) : "r"(xer_so), "r"(zero) : "cr0", "xer"
    );
    test_check_u32((cr >> 28) & 0xFu, 0x9u);

    /* XER reserved-bit mask on Gekko/Broadway: writing 0xFFFFFFFF reads back 0xE000FF7F. */
    uint32_t saved_xer = mfspr_u32(1);
    mtspr_u32(1, 0xFFFFFFFFu);
    test_check_u32(mfspr_u32(1), 0xE000FF7Fu);
    mtspr_u32(1, saved_xer);

    /* GQR2 reserved-bit retention: all 32 bits read back. */
    uint32_t saved_gqr2 = mfspr_u32(914);
    mtspr_u32(914, 0xFFFFFFFFu);
    test_check_u32(mfspr_u32(914), 0xFFFFFFFFu);
    mtspr_u32(914, saved_gqr2);

    test_end();
}

static volatile uint32_t g_dma_src[16] __attribute__((aligned(32)));
static volatile uint32_t g_dma_dst[16] __attribute__((aligned(32)));

static void test_dbat_and_locked_l1_dma(void) {
    test_begin("dbat_and_locked_l1_dma");

    /* 1. Verify DBAT0 (0x8000_0000 cached) and DBAT1 (0xC000_0000 uncached) alias MEM1. */
    g_dma_src[0] = 0xDEADBEEFu;
    uint32_t phys_src = ((uint32_t)(uintptr_t)g_dma_src) & 0x3FFFFFFFu;
    volatile uint32_t *uncached_src = (volatile uint32_t *)(0xC0000000u | phys_src);
    test_check_u32(uncached_src[0], 0xDEADBEEFu);

    /* 2. Enable HID2.LCE (bit 28) and map DBAT3 to 0xE000_0000 (128 KiB, WIMG=0, PP=RW). */
    uint32_t hid2 = mfspr_u32(920);
    mtspr_u32(920, hid2 | (1u << 28));
    uint32_t dbat3u = 0xE0000002u; /* BEPI=0xE0000000, BL=0 (128 KiB), Vs=1, Vp=0 */
    uint32_t dbat3l = 0xE0000002u; /* BRPN=0xE0000000, PP=10 (RW) */
    __asm__ volatile(
        "mtspr 542, %0\n\t" /* DBAT3U */
        "mtspr 543, %1\n\t" /* DBAT3L */
        "isync\n\t"
        :: "r"(dbat3u), "r"(dbat3l)
    );

    /* Zero two 32-byte blocks at 0xE000_0100 with dcbz_l and write pattern. */
    volatile uint32_t *lc_ptr = (volatile uint32_t *)0xE0000100u;
    register uint32_t r_base __asm__("r5") = 0xE0000100u;
    register uint32_t r_off0 __asm__("r6") = 0u;
    register uint32_t r_off1 __asm__("r7") = 32u;
    __asm__ volatile(
        EMIT_WORD(ENC_DCBZ_L(5, 6))
        EMIT_WORD(ENC_DCBZ_L(5, 7))
        :: "r"(r_base), "r"(r_off0), "r"(r_off1) : "memory"
    );
    test_check_u32(lc_ptr[0], 0u);
    test_check_u32(lc_ptr[15], 0u);

    for (uint32_t i = 0; i < 16u; ++i) {
        g_dma_src[i] = 0x51A00000u | (i * 0x0101u);
        g_dma_dst[i] = 0u;
    }

    /* DMA Load: MEM1 g_dma_src -> Locked L1 0xE000_0100, 2 blocks (64 bytes).
     * DMA_U = mem_addr | (blocks >> 2); DMA_L = lc_addr | (1<<4 load) | ((blocks&3)<<2) | (1<<1 trigger). */
    uint32_t phys_dst = ((uint32_t)(uintptr_t)g_dma_dst) & 0x3FFFFFFFu;
    mtspr_u32(922, (phys_src & 0xFFFFFFE0u) | 0u);
    mtspr_u32(923, 0xE0000100u | (1u << 4) | (2u << 2) | (1u << 1));
    __asm__ volatile("sync" ::: "memory");

    for (uint32_t i = 0; i < 16u; ++i) {
        test_check_u32(lc_ptr[i], 0x51A00000u | (i * 0x0101u));
        lc_ptr[i] ^= 0x00FF00FFu;
    }

    /* DMA Store: Locked L1 0xE000_0100 -> MEM1 g_dma_dst, 2 blocks (64 bytes). */
    mtspr_u32(922, (phys_dst & 0xFFFFFFE0u) | 0u);
    mtspr_u32(923, 0xE0000100u | (0u << 4) | (2u << 2) | (1u << 1));
    __asm__ volatile("sync" ::: "memory");

    for (uint32_t i = 0; i < 16u; ++i) {
        test_check_u32(g_dma_dst[i], (0x51A00000u | (i * 0x0101u)) ^ 0x00FF00FFu);
    }

    /* Restore HID2.LCE = 0. */
    mtspr_u32(920, hid2);
    __asm__ volatile("isync");
    test_end();
}

int main(void) {
    suite_begin("cpu_int_mmu");
    test_rotate_masks();
    test_srawi_carry();
    test_cr_and_spr_bits();
    test_dbat_and_locked_l1_dma();
    return suite_end();
}
