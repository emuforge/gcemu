/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Clean-room bare-metal Gekko FPU accuracy test suite (FPRF, NI, frsp, fctiw/z,
 * fres/frsqrte, NaN priority, and single-precision 2Sum FMA rounding). */

#include "gc_uart.h"
#include "gekko_isa.h"

/* Helper: execute fadd and return (result_bits, fprf_5bits). */
static __attribute__((noinline)) uint32_t do_fadd_fprf(double a, double b, uint64_t *out_bits) {
    double res;
    double ftmp;
    __asm__ volatile(
        "fadd %0, %2, %3\n\t"
        "mffs %1\n\t"
        : "=&f"(res), "=&f"(ftmp)
        : "f"(a), "f"(b)
    );
    if (out_bits) {
        *out_bits = f64_to_u64(res);
    }
    return (uint32_t)((f64_to_u64(ftmp) >> 12) & 0x1Fu);
}

static __attribute__((noinline)) uint32_t do_fadds_fprf(float a, float b, uint32_t *out_bits) {
    float res;
    double ftmp;
    __asm__ volatile(
        "fadds %0, %2, %3\n\t"
        "mffs %1\n\t"
        : "=&f"(res), "=&f"(ftmp)
        : "f"(a), "f"(b)
    );
    if (out_bits) {
        *out_bits = f32_to_u32(res);
    }
    return (uint32_t)((f64_to_u64(ftmp) >> 12) & 0x1Fu);
}

static __attribute__((noinline)) void do_fcmpo_check(
    double a, double b, int preset_c, uint32_t *out_cr0, uint32_t *out_fprf
) {
    double seed = preset_c ? u64_to_f64(0x7FF8000000000000ULL) : 0.0;
    double zero = 0.0;
    double tmp;
    double ftmp;
    uint32_t cr;
    __asm__ volatile(
        "fadd %0, %3, %4\n\t"
        "fcmpo 0, %5, %6\n\t"
        "mffs %1\n\t"
        "mfcr %2\n\t"
        : "=&f"(tmp), "=&f"(ftmp), "=r"(cr)
        : "f"(seed), "f"(zero), "f"(a), "f"(b)
        : "cr0"
    );
    *out_cr0 = (cr >> 28) & 0xFu;
    *out_fprf = (uint32_t)((f64_to_u64(ftmp) >> 12) & 0x1Fu);
}

static void test_fprf_arith_and_cmp(void) {
    test_begin("fprf_arith_and_cmp");
    write_fpscr(0u); /* RN=0 (nearest), NI=0 */

    static const struct {
        uint64_t bits;
        uint32_t arith_fprf;
        uint32_t cmp_cr;
    } dcases[] = {
        { 0x7FF8000000000000ULL, 0x11u, 0x1u }, /* QNaN */
        { 0xFFF0000000000000ULL, 0x09u, 0x8u }, /* -Inf */
        { 0xBFF8000000000000ULL, 0x08u, 0x8u }, /* -1.5 */
        { 0x8000000000000001ULL, 0x18u, 0x8u }, /* -min_denorm */
        { 0x8000000000000000ULL, 0x12u, 0x2u }, /* -0.0 */
        { 0x0000000000000000ULL, 0x02u, 0x2u }, /* +0.0 */
        { 0x0000000000000001ULL, 0x14u, 0x4u }, /* +min_denorm */
        { 0x3FF8000000000000ULL, 0x04u, 0x4u }, /* +1.5 */
        { 0x7FF0000000000000ULL, 0x05u, 0x4u }, /* +Inf */
    };

    double neg_zero = u64_to_f64(0x8000000000000000ULL);
    for (size_t i = 0; i < sizeof(dcases) / sizeof(dcases[0]); ++i) {
        double v = u64_to_f64(dcases[i].bits);
        uint32_t fprf = do_fadd_fprf(v, neg_zero, NULL);
        test_check_u32(fprf, dcases[i].arith_fprf);

        for (int c = 0; c < 2; ++c) {
            uint32_t cr0 = 0u, cfprf = 0u;
            do_fcmpo_check(v, neg_zero, c, &cr0, &cfprf);
            test_check_u32(cr0, dcases[i].cmp_cr);
            test_check_u32(cfprf, dcases[i].cmp_cr | (c ? 0x10u : 0u));
        }
    }

    static const struct {
        uint32_t bits;
        uint32_t arith_fprf;
    } scases[] = {
        { 0x7FC00000u, 0x11u }, /* QNaN */
        { 0xFF800000u, 0x09u }, /* -Inf */
        { 0xBFC00000u, 0x08u }, /* -1.5f */
        { 0x80000001u, 0x18u }, /* -min_denorm_f32 */
        { 0x80000000u, 0x12u }, /* -0.0f */
        { 0x00000000u, 0x02u }, /* +0.0f */
        { 0x00000001u, 0x14u }, /* +min_denorm_f32 */
        { 0x3FC00000u, 0x04u }, /* +1.5f */
        { 0x7F800000u, 0x05u }, /* +Inf */
    };
    float neg_zero_f = u32_to_f32(0x80000000u);
    for (size_t i = 0; i < sizeof(scases) / sizeof(scases[0]); ++i) {
        uint32_t fprf = do_fadds_fprf(u32_to_f32(scases[i].bits), neg_zero_f, NULL);
        test_check_u32(fprf, scases[i].arith_fprf);
    }

    test_end();
}

static __attribute__((noinline)) double do_fmul(double a, double b) {
    double res;
    __asm__ volatile("fmul %0, %1, %2" : "=f"(res) : "f"(a), "f"(b));
    return res;
}

static __attribute__((noinline)) double do_fdiv(double a, double b) {
    double res;
    __asm__ volatile("fdiv %0, %1, %2" : "=f"(res) : "f"(a), "f"(b));
    return res;
}

static __attribute__((noinline)) float do_fmuls(float a, float b) {
    float res;
    __asm__ volatile("fmuls %0, %1, %2" : "=f"(res) : "f"(a), "f"(b));
    return res;
}

static void test_ni_output_ftz_only(void) {
    test_begin("ni_output_ftz_only");

    const double zero = 0.0;
    const double min_den = u64_to_f64(0x0000000000000001ULL);
    const double max_fin = u64_to_f64(0x7FEFFFFFFFFFFFFFULL);
    const double exp_prod = u64_to_f64(0x3CCFFFFFFFFFFFFFULL);
    const double min_norm = u64_to_f64(0x0010000000000000ULL);
    const double two_pow_52 = u64_to_f64(0x4330000000000000ULL);
    const float min_norm_f = u32_to_f32(0x00800000u);
    const float one_m_ulp_f = u32_to_f32(0x3F7FFFFFu);

    for (uint32_t ni = 0; ni < 2u; ++ni) {
        write_fpscr(ni << 2);

        /* Input denormals are NOT flushed to zero in Gekko NI=1 mode. */
        uint32_t cr0 = 0u, fprf = 0u;
        do_fcmpo_check(zero, min_den, 0, &cr0, &fprf);
        test_check_u32(cr0, 0x8u); /* 0.0 < min_denorm */

        test_check_u64(f64_to_u64(do_fmul(min_den, max_fin)), f64_to_u64(exp_prod));

        /* Output denormals ARE flushed to zero when NI=1. */
        uint64_t div_exp = ni ? 0x0000000000000000ULL : 0x0000000000000001ULL;
        test_check_u64(f64_to_u64(do_fdiv(min_norm, two_pow_52)), div_exp);

        uint32_t mul_f_exp = ni ? 0x00000000u : 0x00800000u;
        test_check_u32(f32_to_u32(do_fmuls(min_norm_f, one_m_ulp_f)), mul_f_exp);
    }

    write_fpscr(0u);
    test_end();
}

static __attribute__((noinline)) uint64_t do_frsp(uint64_t in_bits) {
    double in = u64_to_f64(in_bits);
    double out;
    __asm__ volatile("frsp %0, %1" : "=f"(out) : "f"(in));
    return f64_to_u64(out);
}

static void test_frsp_modes(void) {
    test_begin("frsp_modes");

    static const struct {
        uint64_t in_bits;
        uint32_t fpscr;
        uint64_t exp_bits;
    } cases[] = {
        { 0x0000000000000000ULL, 0u, 0x0000000000000000ULL }, /* +0 */
        { 0x8000000000000000ULL, 0u, 0x8000000000000000ULL }, /* -0 */
        { 0x0000000000000001ULL, 0u, 0x0000000000000000ULL }, /* f64 min subnorm -> +0 */
        { 0x3690000000000000ULL, 0u, 0x0000000000000000ULL }, /* exact half of f32 min subnorm -> 0 (ties even) */
        { 0x3690000000000001ULL, 0u, 0x36A0000000000000ULL }, /* just above half -> f32 min subnorm */
        { 0x380FFFFFFFFFFFFFULL, 4u, 0x0000000000000000ULL }, /* NI=1 flushes f32 subnorm -> +0 */
        { 0xB80FFFFFFFFFFFFFULL, 4u, 0x8000000000000000ULL }, /* NI=1 flushes -f32 subnorm -> -0 */
        { 0x3810000000000000ULL, 4u, 0x3810000000000000ULL }, /* f32 min normal preserved in NI=1 */
        { 0x7FF0000000000000ULL, 0u, 0x7FF0000000000000ULL }, /* +Inf */
        { 0xFFF0000000000000ULL, 0u, 0xFFF0000000000000ULL }, /* -Inf */
        { 0xFFF7FFFFFFFFFFFFULL, 0u, 0xFFFFFFFFE0000000ULL }, /* SNaN -> quiet + lower 29 bits cleared */
        { 0xFFFFFFFFFFFFFFFFULL, 0u, 0xFFFFFFFFE0000000ULL }, /* QNaN -> lower 29 bits cleared */
        { 0x3FF0000010000000ULL, 0u, 0x3FF0000000000000ULL }, /* 1 + 0.5ulp -> ties even -> 1.0 */
        { 0x3FF0000010000000ULL, 2u, 0x3FF0000020000000ULL }, /* RN=+Inf -> rounds up */
        { 0x3FF0000010000000ULL, 1u, 0x3FF0000000000000ULL }, /* RN=zero -> truncates */
    };

    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        write_fpscr(cases[i].fpscr);
        test_check_u64(do_frsp(cases[i].in_bits), cases[i].exp_bits);
    }

    write_fpscr(0u);
    test_end();
}

static __attribute__((noinline)) uint64_t do_fctiw(uint64_t in_bits) {
    double in = u64_to_f64(in_bits);
    double out;
    __asm__ volatile("fctiw %0, %1" : "=f"(out) : "f"(in));
    return f64_to_u64(out);
}

static __attribute__((noinline)) uint64_t do_fctiwz(uint64_t in_bits) {
    double in = u64_to_f64(in_bits);
    double out;
    __asm__ volatile("fctiwz %0, %1" : "=f"(out) : "f"(in));
    return f64_to_u64(out);
}

static void test_fctiw_and_fctiwz(void) {
    test_begin("fctiw_and_fctiwz");
    write_fpscr(0u);

    /* fctiwz edge cases including Gekko/Broadway -0.0 bit-32 quirk. */
    static const struct { uint64_t in_bits; uint64_t exp; } zcases[] = {
        { 0x0000000000000000ULL, 0xFFF8000000000000ULL }, /* +0.0 */
        { 0x8000000000000000ULL, 0xFFF8000100000000ULL }, /* -0.0 quirk */
        { 0x3FF0000000000000ULL, 0xFFF8000000000001ULL }, /* +1.0 */
        { 0xBFF0000000000000ULL, 0xFFF80000FFFFFFFFULL }, /* -1.0 */
        { 0x3FFE666666666666ULL, 0xFFF8000000000001ULL }, /* +1.9 -> 1 */
        { 0xBFFE666666666666ULL, 0xFFF80000FFFFFFFFULL }, /* -1.9 -> -1 */
        { 0x41DFFFFFFFC00000ULL, 0xFFF800007FFFFFFFULL }, /* 2^31 - 1 */
        { 0x41E0000000000000ULL, 0xFFF800007FFFFFFFULL }, /* +2^31 saturate */
        { 0xC1E0000000000000ULL, 0xFFF8000080000000ULL }, /* -2^31 */
        { 0x7FF0000000000000ULL, 0xFFF800007FFFFFFFULL }, /* +Inf */
        { 0xFFF0000000000000ULL, 0xFFF8000080000000ULL }, /* -Inf */
        { 0x7FF8000000000000ULL, 0xFFF8000080000000ULL }, /* QNaN */
    };
    for (size_t i = 0; i < sizeof(zcases) / sizeof(zcases[0]); ++i) {
        test_check_u64(do_fctiwz(zcases[i].in_bits), zcases[i].exp);
    }

    /* fctiw across all 4 rounding modes on +1.5, +2.5, -1.5, -2.5, +0.25, -0.25. */
    static const struct { uint64_t in_bits; uint32_t rn; uint64_t exp; } rcases[] = {
        { 0x3FF8000000000000ULL, 0u, 0xFFF8000000000002ULL }, /* +1.5 nearest -> 2 */
        { 0x4004000000000000ULL, 0u, 0xFFF8000000000002ULL }, /* +2.5 nearest -> 2 */
        { 0xBFF8000000000000ULL, 0u, 0xFFF80000FFFFFFFEULL }, /* -1.5 nearest -> -2 */
        { 0xC004000000000000ULL, 0u, 0xFFF80000FFFFFFFEULL }, /* -2.5 nearest -> -2 */
        { 0x3FD0000000000000ULL, 1u, 0xFFF8000000000000ULL }, /* +0.25 trunc -> 0 */
        { 0x3FD0000000000000ULL, 2u, 0xFFF8000000000001ULL }, /* +0.25 +Inf -> 1 */
        { 0x3FD0000000000000ULL, 3u, 0xFFF8000000000000ULL }, /* +0.25 -Inf -> 0 */
        { 0xBFD0000000000000ULL, 2u, 0xFFF8000100000000ULL }, /* -0.25 +Inf -> -0 quirk */
        { 0xBFD0000000000000ULL, 3u, 0xFFF80000FFFFFFFFULL }, /* -0.25 -Inf -> -1 */
    };
    for (size_t i = 0; i < sizeof(rcases) / sizeof(rcases[0]); ++i) {
        write_fpscr(rcases[i].rn);
        test_check_u64(do_fctiw(rcases[i].in_bits), rcases[i].exp);
    }

    write_fpscr(0u);
    test_end();
}

static __attribute__((noinline)) uint64_t do_fres(uint64_t in_bits) {
    double in = u64_to_f64(in_bits);
    double out;
    __asm__ volatile("fres %0, %1" : "=f"(out) : "f"(in));
    return f64_to_u64(out);
}

static __attribute__((noinline)) uint64_t do_frsqrte(uint64_t in_bits) {
    double in = u64_to_f64(in_bits);
    double out;
    __asm__ volatile("frsqrte %0, %1" : "=f"(out) : "f"(in));
    return f64_to_u64(out);
}

static void test_fres_and_frsqrte(void) {
    test_begin("fres_and_frsqrte");
    write_fpscr(4u); /* NI=1 */

    /* Special cases for fres. */
    test_check_u64(do_fres(0x0000000000000000ULL), 0x7FF0000000000000ULL); /* +0 -> +Inf */
    test_check_u64(do_fres(0x8000000000000000ULL), 0xFFF0000000000000ULL); /* -0 -> -Inf */
    test_check_u64(do_fres(0x7FF0000000000000ULL), 0x0000000000000000ULL); /* +Inf -> +0 */
    test_check_u64(do_fres(0xFFF0000000000000ULL), 0x8000000000000000ULL); /* -Inf -> -0 */

    /* Hardware LUT exact checks on powers of two / midpoints (Gekko 750CXe table). */
    test_check_u64(do_fres(0x3FF0000000000000ULL), 0x3FEFFF0000000000ULL); /* fres(1.0) */
    test_check_u64(do_fres(0x4000000000000000ULL), 0x3FDFFF0000000000ULL); /* fres(2.0) */
    test_check_u64(do_fres(0xC010000000000000ULL), 0xBFCFFF0000000000ULL); /* fres(-4.0) */

    /* Special cases for frsqrte. */
    test_check_u64(do_frsqrte(0x0000000000000000ULL), 0x7FF0000000000000ULL); /* +0 -> +Inf */
    test_check_u64(do_frsqrte(0x8000000000000000ULL), 0xFFF0000000000000ULL); /* -0 -> -Inf */
    test_check_u64(do_frsqrte(0x7FF0000000000000ULL), 0x0000000000000000ULL); /* +Inf -> +0 */
    test_check_u64(do_frsqrte(0xFFF0000000000000ULL), 0x7FF8000000000000ULL); /* -Inf -> QNaN */
    test_check_u64(do_frsqrte(0xBFF0000000000000ULL), 0x7FF8000000000000ULL); /* -1.0 -> QNaN */

    /* Hardware LUT exact checks for frsqrte (0x3FFA000 << 26 = 0x000FFE80_00000000). */
    test_check_u64(do_frsqrte(0x3FF0000000000000ULL), 0x3FEFFE8000000000ULL); /* frsqrte(1.0) */
    test_check_u64(do_frsqrte(0x4010000000000000ULL), 0x3FDFFE8000000000ULL); /* frsqrte(4.0) */

    write_fpscr(0u);
    test_end();
}

static __attribute__((noinline)) uint64_t do_fmadd(uint64_t a, uint64_t c, uint64_t b) {
    double da = u64_to_f64(a), dc = u64_to_f64(c), db = u64_to_f64(b), dr;
    __asm__ volatile("fmadd %0, %1, %2, %3" : "=f"(dr) : "f"(da), "f"(dc), "f"(db));
    return f64_to_u64(dr);
}

static __attribute__((noinline)) uint64_t do_fnmadd(uint64_t a, uint64_t c, uint64_t b) {
    double da = u64_to_f64(a), dc = u64_to_f64(c), db = u64_to_f64(b), dr;
    __asm__ volatile("fnmadd %0, %1, %2, %3" : "=f"(dr) : "f"(da), "f"(dc), "f"(db));
    return f64_to_u64(dr);
}

static __attribute__((noinline)) uint32_t do_fmadds(uint32_t a, uint32_t c, uint32_t b) {
    float fa = u32_to_f32(a), fc = u32_to_f32(c), fb = u32_to_f32(b), fr;
    __asm__ volatile("fmadds %0, %1, %2, %3" : "=f"(fr) : "f"(fa), "f"(fc), "f"(fb));
    return f32_to_u32(fr);
}

static void test_nan_priority(void) {
    test_begin("nan_priority");
    write_fpscr(0u);

    const uint64_t qn1 = 0x7FF8000100000000ULL;
    const uint64_t qn2 = 0x7FF8000200000000ULL;
    const uint64_t qn3 = 0x7FF8000300000000ULL;
    const uint64_t sn1 = 0x7FF0000100000000ULL;
    const uint64_t qneg = 0xFFF8000500000000ULL;
    const uint64_t def_nan = 0x7FF8000000000000ULL;
    const uint64_t inf = 0x7FF0000000000000ULL;
    const uint64_t zero = 0x0000000000000000ULL;
    const uint64_t one = 0x3FF0000000000000ULL;

    /* fadd / fdiv / fmul NaN propagation & priority (A > B). */
    uint64_t r = 0;
    do_fadd_fprf(u64_to_f64(sn1), u64_to_f64(qn2), &r);
    test_check_u64(r, qn1); /* SNaN A quieted and wins over B */
    do_fadd_fprf(u64_to_f64(zero), u64_to_f64(qneg), &r);
    test_check_u64(r, qneg);
    test_check_u64(f64_to_u64(do_fdiv(0.0, 0.0)), def_nan);
    test_check_u64(f64_to_u64(do_fmul(u64_to_f64(inf), 0.0)), def_nan);

    /* fmadd / fnmadd priority is A > B > C, and fnmadd does NOT negate NaN sign! */
    test_check_u64(do_fmadd(qn1, qn3, qn2), qn1);
    test_check_u64(do_fmadd(one, qn3, qn2), qn2); /* B wins over C */
    test_check_u64(do_fmadd(one, qn3, zero), qn3);
    test_check_u64(do_fmadd(inf, zero, qneg), qneg); /* Inf*0 + QNaN_B -> QNaN_B */
    test_check_u64(do_fnmadd(qn1, one, zero), qn1); /* sign NOT flipped */
    test_check_u64(do_fnmadd(qneg, one, zero), qneg);

    test_end();
}

static void test_fma_2sum_rounding(void) {
    test_begin("fma_2sum_rounding");
    write_fpscr(0u);

    /* Exact cancellation in double fmadd: (1 + 2^-26)*(1 - 2^-26) - 1 = -2^-52. */
    uint64_t a_d = 0x3FF0000004000000ULL; /* 1 + 2^-26 */
    uint64_t c_d = 0x3FEFFFFFF8000000ULL; /* 1 - 2^-26 */
    uint64_t b_d = 0xBFF0000000000000ULL; /* -1.0 */
    test_check_u64(do_fmadd(a_d, c_d, b_d), 0xBCB0000000000000ULL); /* -2^-52 */

    /* Single-precision FMA fused vs non-fused:
     * a = 1 + 2^-23 (0x3F800001), c = 2^-24 (0x33800000), b = 1.0 (0x3F800000).
     * Exact = 1 + 2^-24 + 2^-47 > midpoint(1, 1+2^-23) -> rounds UP to 0x3F800001. */
    test_check_u32(do_fmadds(0x3F800001u, 0x33800000u, 0x3F800000u), 0x3F800001u);

    /* Double-rounding killer requiring 2Sum sticky residual in fmadds:
     * a = 2^-24 * (1 + 2^-23) = 0x33800001
     * c = 1 - 2^-23           = 0x3F7FFFFE
     * b = 1 + 2^-23           = 0x3F800001
     * Exact = (1 + 2^-23) + 2^-24 - 2^-70 < midpoint(1+2^-23, 1+2^-22).
     * Naive (float)fma(a, c, b) double-rounds to 0x3F800002; hardware rounds to 0x3F800001! */
    test_check_u32(do_fmadds(0x33800001u, 0x3F7FFFFEu, 0x3F800001u), 0x3F800001u);

    test_end();
}

int main(void) {
    suite_begin("cpu_fpu_fprf");
    test_fprf_arith_and_cmp();
    test_ni_output_ftz_only();
    test_frsp_modes();
    test_fctiw_and_fctiwz();
    test_fres_and_frsqrte();
    test_nan_priority();
    test_fma_2sum_rounding();
    return suite_end();
}
