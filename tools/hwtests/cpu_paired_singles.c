/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Clean-room bare-metal Gekko Paired Singles & Quantized Load/Store test suite. */

#include "gc_uart.h"
#include "gekko_isa.h"

/* Helper struct holding both 32-bit float lanes of a Paired Single register. */
typedef struct {
    float ps0;
    float ps1;
} PsPair;

/* Load two floats from memory into f1 (ps0, ps1), apply a single Gekko PS binary
 * opcode using f1, f2, f3 -> f4, and store f4 back to out using GQR0 (f32, scale 0). */
static __attribute__((noinline)) void run_ps_op(
    const PsPair *a, const PsPair *b, const PsPair *c, PsPair *out, uint32_t op_id
) {
    mtspr_u32(912, 0u); /* GQR0 = f32, scale 0 */
    register const PsPair *r_a __asm__("r5") = a;
    register const PsPair *r_b __asm__("r6") = b;
    register const PsPair *r_c __asm__("r7") = c;
    register PsPair *r_o __asm__("r8") = out;

    __asm__ volatile(
        EMIT_WORD(ENC_PSQ_L(1, 5, 0, 0, 0))
        EMIT_WORD(ENC_PSQ_L(2, 6, 0, 0, 0))
        EMIT_WORD(ENC_PSQ_L(3, 7, 0, 0, 0))
        :: "r"(r_a), "r"(r_b), "r"(r_c)
        : "fr1", "fr2", "fr3", "memory"
    );

    switch (op_id) {
    case 0:  __asm__ volatile(EMIT_WORD(ENC_PS_ADD(4, 1, 2))      ::: "fr4"); break;
    case 1:  __asm__ volatile(EMIT_WORD(ENC_PS_SUB(4, 1, 2))      ::: "fr4"); break;
    case 2:  __asm__ volatile(EMIT_WORD(ENC_PS_MUL(4, 1, 3))      ::: "fr4"); break;
    case 3:  __asm__ volatile(EMIT_WORD(ENC_PS_DIV(4, 1, 2))      ::: "fr4"); break;
    case 4:  __asm__ volatile(EMIT_WORD(ENC_PS_MADD(4, 1, 3, 2))  ::: "fr4"); break;
    case 5:  __asm__ volatile(EMIT_WORD(ENC_PS_MSUB(4, 1, 3, 2))  ::: "fr4"); break;
    case 6:  __asm__ volatile(EMIT_WORD(ENC_PS_NMADD(4, 1, 3, 2)) ::: "fr4"); break;
    case 7:  __asm__ volatile(EMIT_WORD(ENC_PS_NMSUB(4, 1, 3, 2)) ::: "fr4"); break;
    case 8:  __asm__ volatile(EMIT_WORD(ENC_PS_MERGE00(4, 1, 2))  ::: "fr4"); break;
    case 9:  __asm__ volatile(EMIT_WORD(ENC_PS_MERGE01(4, 1, 2))  ::: "fr4"); break;
    case 10: __asm__ volatile(EMIT_WORD(ENC_PS_MERGE10(4, 1, 2))  ::: "fr4"); break;
    case 11: __asm__ volatile(EMIT_WORD(ENC_PS_MERGE11(4, 1, 2))  ::: "fr4"); break;
    case 12: __asm__ volatile(EMIT_WORD(ENC_PS_SUM0(4, 1, 3, 2))  ::: "fr4"); break;
    case 13: __asm__ volatile(EMIT_WORD(ENC_PS_SUM1(4, 1, 3, 2))  ::: "fr4"); break;
    case 14: __asm__ volatile(EMIT_WORD(ENC_PS_MULS0(4, 1, 3))    ::: "fr4"); break;
    case 15: __asm__ volatile(EMIT_WORD(ENC_PS_MULS1(4, 1, 3))    ::: "fr4"); break;
    case 16: __asm__ volatile(EMIT_WORD(ENC_PS_MADDS0(4, 1, 3, 2))::: "fr4"); break;
    case 17: __asm__ volatile(EMIT_WORD(ENC_PS_MADDS1(4, 1, 3, 2))::: "fr4"); break;
    case 18: __asm__ volatile(EMIT_WORD(ENC_PS_SEL(4, 1, 3, 2))   ::: "fr4"); break;
    case 19: __asm__ volatile(EMIT_WORD(ENC_PS_NEG(4, 1))         ::: "fr4"); break;
    case 20: __asm__ volatile(EMIT_WORD(ENC_PS_ABS(4, 1))         ::: "fr4"); break;
    case 21: __asm__ volatile(EMIT_WORD(ENC_PS_NABS(4, 1))        ::: "fr4"); break;
    case 22: __asm__ volatile(EMIT_WORD(ENC_PS_MR(4, 1))          ::: "fr4"); break;
    case 23: __asm__ volatile(EMIT_WORD(ENC_PS_RES(4, 1))         ::: "fr4"); break;
    case 24: __asm__ volatile(EMIT_WORD(ENC_PS_RSQRTE(4, 1))      ::: "fr4"); break;
    default: break;
    }

    __asm__ volatile(
        EMIT_WORD(ENC_PSQ_ST(4, 8, 0, 0, 0))
        :: "r"(r_o)
        : "memory"
    );
}

static void check_pair(const PsPair *got, float exp0, float exp1) {
    test_check_u32(f32_to_u32(got->ps0), f32_to_u32(exp0));
    test_check_u32(f32_to_u32(got->ps1), f32_to_u32(exp1));
}

static void test_ps_arith_and_merge(void) {
    test_begin("ps_arith_and_merge");
    write_fpscr(0u);

    PsPair a = { 2.5f, -4.0f };
    PsPair b = { 1.25f, 8.0f };
    PsPair c = { 3.0f, -0.5f };
    PsPair o = { 0.0f, 0.0f };

    run_ps_op(&a, &b, &c, &o, 0);  check_pair(&o, 3.75f, 4.0f);    /* ps_add */
    run_ps_op(&a, &b, &c, &o, 1);  check_pair(&o, 1.25f, -12.0f);  /* ps_sub */
    run_ps_op(&a, &b, &c, &o, 2);  check_pair(&o, 7.5f, 2.0f);     /* ps_mul */
    run_ps_op(&a, &b, &c, &o, 3);  check_pair(&o, 2.0f, -0.5f);    /* ps_div */
    run_ps_op(&a, &b, &c, &o, 4);  check_pair(&o, 8.75f, 10.0f);   /* ps_madd */
    run_ps_op(&a, &b, &c, &o, 5);  check_pair(&o, 6.25f, -6.0f);   /* ps_msub */
    run_ps_op(&a, &b, &c, &o, 6);  check_pair(&o, -8.75f, -10.0f); /* ps_nmadd */
    run_ps_op(&a, &b, &c, &o, 7);  check_pair(&o, -6.25f, 6.0f);   /* ps_nmsub */

    run_ps_op(&a, &b, &c, &o, 8);  check_pair(&o, 2.5f, 1.25f);    /* ps_merge00 */
    run_ps_op(&a, &b, &c, &o, 9);  check_pair(&o, 2.5f, 8.0f);     /* ps_merge01 */
    run_ps_op(&a, &b, &c, &o, 10); check_pair(&o, -4.0f, 1.25f);   /* ps_merge10 */
    run_ps_op(&a, &b, &c, &o, 11); check_pair(&o, -4.0f, 8.0f);    /* ps_merge11 */

    run_ps_op(&a, &b, &c, &o, 12); check_pair(&o, 10.5f, -0.5f);   /* ps_sum0: (a0+b1, c1) */
    run_ps_op(&a, &b, &c, &o, 13); check_pair(&o, 3.0f, 10.5f);    /* ps_sum1: (c0, a0+b1) */
    run_ps_op(&a, &b, &c, &o, 14); check_pair(&o, 7.5f, -12.0f);   /* ps_muls0 */
    run_ps_op(&a, &b, &c, &o, 15); check_pair(&o, -1.25f, 2.0f);   /* ps_muls1 */
    run_ps_op(&a, &b, &c, &o, 16); check_pair(&o, 8.75f, -4.0f);   /* ps_madds0 */
    run_ps_op(&a, &b, &c, &o, 17); check_pair(&o, 0.0f, 10.0f);    /* ps_madds1 */

    run_ps_op(&a, &b, &c, &o, 19); check_pair(&o, -2.5f, 4.0f);    /* ps_neg */
    run_ps_op(&a, &b, &c, &o, 20); check_pair(&o, 2.5f, 4.0f);     /* ps_abs */
    run_ps_op(&a, &b, &c, &o, 21); check_pair(&o, -2.5f, -4.0f);   /* ps_nabs */
    run_ps_op(&a, &b, &c, &o, 22); check_pair(&o, 2.5f, -4.0f);    /* ps_mr */

    test_end();
}

static void test_ps_sel_and_recip(void) {
    test_begin("ps_sel_and_recip");
    write_fpscr(4u); /* NI=1 */

    /* ps_sel: -0.0 >= 0 selects C, NaN selects B. */
    PsPair sel_a = { u32_to_f32(0x80000000u), u32_to_f32(0x7FC00000u) };
    PsPair sel_b = { 10.0f, 20.0f };
    PsPair sel_c = { 30.0f, 40.0f };
    PsPair o = { 0.0f, 0.0f };
    run_ps_op(&sel_a, &sel_b, &sel_c, &o, 18);
    check_pair(&o, 30.0f, 20.0f);

    /* ps_res & ps_rsqrte on (1.0, 4.0) matching Gekko hardware LUTs. */
    PsPair r_in = { 1.0f, 4.0f };
    run_ps_op(&r_in, &sel_b, &sel_c, &o, 23); /* ps_res */
    test_check_u32(f32_to_u32(o.ps0), 0x3F7FF800u);
    test_check_u32(f32_to_u32(o.ps1), 0x3E7FF800u);

    run_ps_op(&r_in, &sel_b, &sel_c, &o, 24); /* ps_rsqrte */
    test_check_u32(f32_to_u32(o.ps0), 0x3F7FF400u);
    test_check_u32(f32_to_u32(o.ps1), 0x3EFFF400u);

    write_fpscr(0u);
    test_end();
}

static __attribute__((noinline)) void do_psq_load_gqr1(const void *src, PsPair *out, int w) {
    mtspr_u32(912, 0u); /* GQR0 = f32 */
    register const void *r_s __asm__("r5") = src;
    register PsPair *r_o __asm__("r6") = out;
    if (w) {
        __asm__ volatile(
            EMIT_WORD(ENC_PSQ_L(1, 5, 1, 1, 0))
            EMIT_WORD(ENC_PSQ_ST(1, 6, 0, 0, 0))
            :: "r"(r_s), "r"(r_o) : "fr1", "memory"
        );
    } else {
        __asm__ volatile(
            EMIT_WORD(ENC_PSQ_L(1, 5, 0, 1, 0))
            EMIT_WORD(ENC_PSQ_ST(1, 6, 0, 0, 0))
            :: "r"(r_s), "r"(r_o) : "fr1", "memory"
        );
    }
}

static __attribute__((noinline)) void do_psq_store_gqr1(const PsPair *src, void *dst, int w) {
    mtspr_u32(912, 0u); /* GQR0 = f32 */
    register const PsPair *r_s __asm__("r5") = src;
    register void *r_d __asm__("r6") = dst;
    if (w) {
        __asm__ volatile(
            EMIT_WORD(ENC_PSQ_L(1, 5, 0, 0, 0))
            EMIT_WORD(ENC_PSQ_ST(1, 6, 1, 1, 0))
            :: "r"(r_s), "r"(r_d) : "fr1", "memory"
        );
    } else {
        __asm__ volatile(
            EMIT_WORD(ENC_PSQ_L(1, 5, 0, 0, 0))
            EMIT_WORD(ENC_PSQ_ST(1, 6, 0, 1, 0))
            :: "r"(r_s), "r"(r_d) : "fr1", "memory"
        );
    }
}

static void test_psq_gqr_all_types_and_scales(void) {
    test_begin("psq_gqr_all_types_and_scales");
    write_fpscr(0u);

    PsPair out = { 0.0f, 0.0f };

    /* 1. f32 (type 0), W=0 and W=1 (ps1 forced to 1.0f). */
    mtspr_u32(913, make_gqr(0, 0, 0, 0));
    float f32_buf[2] = { -7.5f, 12.25f };
    do_psq_load_gqr1(f32_buf, &out, 0);
    check_pair(&out, -7.5f, 12.25f);
    do_psq_load_gqr1(f32_buf, &out, 1);
    check_pair(&out, -7.5f, 1.0f);

    /* 2. u8 (type 4), load scale = +4 (divide by 16), store scale = +4 (mul by 16) + clamp. */
    mtspr_u32(913, make_gqr(4, 4, 4, 4));
    uint8_t u8_in[2] = { 160u, 24u };
    do_psq_load_gqr1(u8_in, &out, 0);
    check_pair(&out, 10.0f, 1.5f);

    uint8_t u8_out[2] = { 0u, 0u };
    PsPair u8_clamp = { -2.0f, 20.0f }; /* -32 -> 0, 320 -> 255 */
    do_psq_store_gqr1(&u8_clamp, u8_out, 0);
    test_check_u32(u8_out[0], 0u);
    test_check_u32(u8_out[1], 255u);

    /* 3. u16 (type 5), negative scale = -2 (load multiplies by 4, store divides by 4). */
    mtspr_u32(913, make_gqr(-2, 5, -2, 5));
    uint16_t u16_in[2] = { 100u, 1000u };
    do_psq_load_gqr1(u16_in, &out, 0);
    check_pair(&out, 400.0f, 4000.0f);

    uint16_t u16_out[2] = { 0u, 0u };
    PsPair u16_src = { 1024.0f, -5.0f }; /* 256, clamped to 0 */
    do_psq_store_gqr1(&u16_src, u16_out, 0);
    test_check_u32(u16_out[0], 256u);
    test_check_u32(u16_out[1], 0u);

    /* 4. s8 (type 6), scale = +2 (load /4, store *4) + signed clamping [-128, 127]. */
    mtspr_u32(913, make_gqr(2, 6, 2, 6));
    int8_t s8_in[2] = { -64, 100 };
    do_psq_load_gqr1(s8_in, &out, 0);
    check_pair(&out, -16.0f, 25.0f);

    int8_t s8_out[2] = { 0, 0 };
    PsPair s8_clamp = { -100.0f, 100.0f }; /* -400 -> -128, +400 -> 127 */
    do_psq_store_gqr1(&s8_clamp, s8_out, 0);
    test_check_u32((uint32_t)(uint8_t)s8_out[0], 0x80u);
    test_check_u32((uint32_t)(uint8_t)s8_out[1], 0x7Fu);

    /* 5. s16 (type 7), scale = +8 (load /256, store *256) + W=1 single store. */
    mtspr_u32(913, make_gqr(8, 7, 8, 7));
    int16_t s16_in[2] = { -512, 1280 };
    do_psq_load_gqr1(s16_in, &out, 0);
    check_pair(&out, -2.0f, 5.0f);

    int16_t s16_out[2] = { 0, 0x1234 };
    PsPair s16_src = { -3.5f, 99.0f };
    do_psq_store_gqr1(&s16_src, s16_out, 1); /* W=1 leaves s16_out[1] untouched */
    test_check_u32((uint32_t)(uint16_t)s16_out[0], (uint32_t)(uint16_t)(-896));
    test_check_u32((uint32_t)(uint16_t)s16_out[1], 0x1234u);

    mtspr_u32(913, 0u);
    test_end();
}

int main(void) {
    suite_begin("cpu_paired_singles");
    test_ps_arith_and_merge();
    test_ps_sel_and_recip();
    test_psq_gqr_all_types_and_scales();
    return suite_end();
}
