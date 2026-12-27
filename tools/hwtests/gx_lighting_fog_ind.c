/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Clean-room bare-metal Flipper GX accuracy test suite:
 * - XF hardware lighting fixed-point rounding: (mat * (amb + (amb >> 7))) >> 8
 * - Orthographic and perspective fog curves (Lin, Exp, Exp2, BackExp, BackExp2)
 * - Indirect texturing (IND_MTX + IND_CMD UV perturbation)
 * - TEV_KSEL RGBA swap tables (rswap and tswap)
 */

#include "gc_uart.h"
#include "gekko_isa.h"

#define WGP_U8  (*(volatile uint8_t *)0xCC008000u)
#define WGP_U16 (*(volatile uint16_t *)0xCC008000u)
#define WGP_U32 (*(volatile uint32_t *)0xCC008000u)
#define WGP_F32 (*(volatile float *)0xCC008000u)

static inline void gx_bp(uint8_t reg, uint32_t val24) {
    WGP_U8 = 0x61u;
    WGP_U32 = (((uint32_t)reg) << 24) | (val24 & 0x00FFFFFFu);
}

static inline void gx_cp(uint8_t reg, uint32_t val) {
    WGP_U8 = 0x08u;
    WGP_U8 = reg;
    WGP_U32 = val;
}

static inline void gx_xf_hdr(uint16_t addr, uint16_t count) {
    WGP_U8 = 0x10u;
    WGP_U32 = (((uint32_t)(count - 1u)) << 16) | (uint32_t)addr;
}

static inline void gx_flush(void) {
    for (int i = 0; i < 8; ++i) {
        WGP_U32 = 0u;
    }
    __asm__ volatile("sync" ::: "memory");
}

static inline uint32_t pack_tev_color(
    uint32_t a, uint32_t b, uint32_t c, uint32_t d,
    uint32_t bias, uint32_t op, uint32_t clamp, uint32_t shift, uint32_t dest
) {
    return (d & 0xFu)
         | ((c & 0xFu) << 4)
         | ((b & 0xFu) << 8)
         | ((a & 0xFu) << 12)
         | ((bias & 3u) << 16)
         | ((op & 1u) << 18)
         | ((clamp & 1u) << 19)
         | ((shift & 3u) << 20)
         | ((dest & 3u) << 22);
}

static inline uint32_t pack_tev_alpha_swap(
    uint32_t rswap, uint32_t tswap,
    uint32_t a, uint32_t b, uint32_t c, uint32_t d,
    uint32_t bias, uint32_t op, uint32_t clamp, uint32_t shift, uint32_t dest
) {
    return (rswap & 3u)
         | ((tswap & 3u) << 2)
         | ((d & 7u) << 4)
         | ((c & 7u) << 7)
         | ((b & 7u) << 10)
         | ((a & 7u) << 13)
         | ((bias & 3u) << 16)
         | ((op & 1u) << 18)
         | ((clamp & 1u) << 19)
         | ((shift & 3u) << 20)
         | ((dest & 3u) << 22);
}

/* 64x64 RGBA8 EFB-to-Texture readback buffer and two 4x4 RGBA8 test textures. */
static uint8_t g_tex_buf[64 * 64 * 4] __attribute__((aligned(32)));
static uint8_t g_ind_tex[64] __attribute__((aligned(32)));
static uint8_t g_reg_tex[64] __attribute__((aligned(32)));

static void set_rgba8_4x4_texel(uint8_t *buf, uint32_t x, uint32_t y, uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
    uint32_t idx = ((y & 3u) << 2) | (x & 3u);
    buf[idx * 2u + 0u] = a;
    buf[idx * 2u + 1u] = r;
    buf[32u + idx * 2u + 0u] = g;
    buf[32u + idx * 2u + 1u] = b;
}

static void gx_init_pipeline(void) {
    /* Identity position matrix 0 (XF 0x0000). */
    gx_xf_hdr(0x0000u, 12u);
    WGP_F32 = 1.0f; WGP_F32 = 0.0f; WGP_F32 = 0.0f; WGP_F32 = 0.0f;
    WGP_F32 = 0.0f; WGP_F32 = 1.0f; WGP_F32 = 0.0f; WGP_F32 = 0.0f;
    WGP_F32 = 0.0f; WGP_F32 = 0.0f; WGP_F32 = 1.0f; WGP_F32 = 0.0f;

    /* Identity texture matrix 0 at XF 0x0000 (shared pos/tex matrix memory). */
    /* Orthographic projection mapping NDC [-1, 1] and z in [0, 1] -> z_clip = -z. */
    gx_xf_hdr(0x1020u, 7u);
    WGP_F32 = 1.0f;  WGP_F32 = 0.0f;
    WGP_F32 = 1.0f;  WGP_F32 = 0.0f;
    WGP_F32 = -1.0f; WGP_F32 = 0.0f;
    WGP_U32 = 1u;

    /* Viewport 64x64 at origin (0, 0). */
    gx_xf_hdr(0x101Au, 6u);
    WGP_F32 = 32.0f;
    WGP_F32 = -32.0f;
    WGP_F32 = 16777215.0f;
    WGP_F32 = 342.0f + 32.0f;
    WGP_F32 = 342.0f + 32.0f;
    WGP_F32 = 16777215.0f;

    gx_xf_hdr(0x1005u, 1u); WGP_U32 = 0u; /* clipping enabled */

    /* Scissor (0..63, 0..63) with +342 bias and SCISSOR_OFFSET = 171 (342). */
    gx_bp(0x20u, (342u << 12) | 342u);
    gx_bp(0x21u, ((342u + 63u) << 12) | (342u + 63u));
    gx_bp(0x59u, (171u << 10) | 171u);
    gx_bp(0x43u, 0u); /* RGB8_Z24, ZLINEAR */
    gx_bp(0x40u, 1u | (7u << 1) | (1u << 4)); /* ZMODE: always, update */
    gx_bp(0x41u, (1u << 3) | (1u << 4));      /* BLENDMODE: color+alpha update, no blend */
    gx_bp(0x42u, 0u);
    gx_bp(0xF3u, (7u << 16) | (7u << 19) | (1u << 22)); /* ALPHA_COMPARE: Always */
    gx_bp(0x53u, (21u << 12) | (22u << 18));  /* identity copy filter */
    gx_bp(0x54u, 21u);
    gx_bp(0xF1u, 0u); /* fog off */
    gx_bp(0xE8u, 0u); /* fog range off */
    gx_flush();
}

static void gx_set_vtx_pos_color(void) {
    gx_xf_hdr(0x1008u, 1u); WGP_U32 = 1u; /* 1 color, 0 tex */
    gx_xf_hdr(0x1009u, 1u); WGP_U32 = 1u; /* 1 chan */
    gx_xf_hdr(0x103Fu, 1u); WGP_U32 = 0u; /* 0 texgens */
    gx_cp(0x50u, (1u << 9) | (1u << 13)); /* VCD_LO: pos=direct, clr0=direct */
    gx_cp(0x60u, 0u);
    gx_cp(0x70u, 1u | (4u << 1) | (1u << 13) | (5u << 14) | (1u << 30));
    gx_cp(0x80u, 0x80000000u);
    gx_cp(0x90u, 0u);
    gx_flush();
}

static void gx_set_vtx_pos_color_tex0(void) {
    gx_xf_hdr(0x1008u, 1u); WGP_U32 = 1u | (1u << 4); /* 1 color, 1 tex */
    gx_xf_hdr(0x1009u, 1u); WGP_U32 = 1u;             /* 1 chan */
    gx_xf_hdr(0x103Fu, 1u); WGP_U32 = 1u;             /* 1 texgen */
    /* TEXMTXINFO[0]: regular (type=0), ST (inputform=0), src=tex0 (4<<7 = 0x200), 2x4 (proj=0) */
    gx_xf_hdr(0x1040u, 1u); WGP_U32 = (4u << 7);
    gx_xf_hdr(0x1050u, 1u); WGP_U32 = 61u; /* DUALTEXMTX0: identity */
    gx_cp(0x50u, (1u << 9) | (1u << 13));  /* VCD_LO: pos=direct, clr0=direct */
    gx_cp(0x60u, 1u);                      /* VCD_HI: tex0=direct */
    /* VAT0_A: pos XYZ f32, clr0 RGBA8, tex0 ST f32 (bit21=1, fmt=4<<22), ByteDequant=1 */
    gx_cp(0x70u, 1u | (4u << 1) | (1u << 13) | (5u << 14) | (1u << 21) | (4u << 22) | (1u << 30));
    gx_cp(0x80u, 0x80000000u);
    gx_cp(0x90u, 0u);
    gx_flush();
}

static void gx_draw_quad_color(float z, uint32_t rgba) {
    WGP_U8 = 0x80u;
    WGP_U16 = 4u;
    WGP_F32 = -1.0f; WGP_F32 =  1.0f; WGP_F32 = z; WGP_U32 = rgba;
    WGP_F32 =  1.0f; WGP_F32 =  1.0f; WGP_F32 = z; WGP_U32 = rgba;
    WGP_F32 =  1.0f; WGP_F32 = -1.0f; WGP_F32 = z; WGP_U32 = rgba;
    WGP_F32 = -1.0f; WGP_F32 = -1.0f; WGP_F32 = z; WGP_U32 = rgba;
    gx_flush();
}

static void gx_draw_quad_tex0(float z, uint32_t rgba, float u, float v) {
    WGP_U8 = 0x80u;
    WGP_U16 = 4u;
    WGP_F32 = -1.0f; WGP_F32 =  1.0f; WGP_F32 = z; WGP_U32 = rgba; WGP_F32 = u; WGP_F32 = v;
    WGP_F32 =  1.0f; WGP_F32 =  1.0f; WGP_F32 = z; WGP_U32 = rgba; WGP_F32 = u; WGP_F32 = v;
    WGP_F32 =  1.0f; WGP_F32 = -1.0f; WGP_F32 = z; WGP_U32 = rgba; WGP_F32 = u; WGP_F32 = v;
    WGP_F32 = -1.0f; WGP_F32 = -1.0f; WGP_F32 = z; WGP_U32 = rgba; WGP_F32 = u; WGP_F32 = v;
    gx_flush();
}

static uint32_t gx_copy_and_read_rgba8(uint32_t x, uint32_t y) {
    uint32_t phys = ((uint32_t)(uintptr_t)g_tex_buf) & 0x01FFFFFFu;
    gx_bp(0x49u, 0u);
    gx_bp(0x4Au, (63u << 10) | 63u);
    gx_bp(0x4Du, (64u / 4u) * 2u);
    gx_bp(0x4Bu, phys >> 5);
    gx_bp(0x52u, (6u << 4)); /* RGBA8 EFB-to-Tex */
    gx_flush();

    uint32_t bx = x >> 2;
    uint32_t by = y >> 2;
    uint32_t tile_base = (by * 16u + bx) * 64u;
    uint32_t idx = ((y & 3u) << 2) | (x & 3u);
    uint8_t a = g_tex_buf[tile_base + idx * 2u + 0u];
    uint8_t r = g_tex_buf[tile_base + idx * 2u + 1u];
    uint8_t g = g_tex_buf[tile_base + 32u + idx * 2u + 0u];
    uint8_t b = g_tex_buf[tile_base + 32u + idx * 2u + 1u];
    return ((uint32_t)r << 24) | ((uint32_t)g << 16) | ((uint32_t)b << 8) | (uint32_t)a;
}

static uint32_t encode_fog_f20(float v) {
    uint32_t bits = f32_to_u32(v);
    uint32_t sign = (bits >> 31) & 1u;
    uint32_t exp  = (bits >> 23) & 0xFFu;
    uint32_t mant = (bits >> 12) & 0x7FFu;
    return (sign << 19) | (exp << 11) | mant;
}

static void test_xf_lighting_rounding(void) {
    test_begin("xf_lighting_rounding");
    gx_set_vtx_pos_color();

    /* Enable lighting on chan0 color+alpha: matsource=reg(0), enable=1, ambsource=reg(0). */
    gx_xf_hdr(0x100Eu, 1u); WGP_U32 = (1u << 1);
    gx_xf_hdr(0x1010u, 1u); WGP_U32 = (1u << 1);

    gx_bp(0x00u, (1u << 4)); /* 1 chan, 1 TEV stage, 0 texgens, 0 ind */
    gx_bp(0x28u, 0u);        /* TREF0: chan0 = COLOR0A0 */
    gx_bp(0xF6u, 0u);        /* KSEL0: identity swap */
    gx_bp(0xF7u, (2u) | (3u << 2)); /* KSEL1: BA = (2, 3) */
    gx_bp(0xC0u, pack_tev_color(15, 15, 15, 10, 0, 0, 1, 0, 0)); /* RasColor */
    gx_bp(0xC1u, pack_tev_alpha_swap(0, 0, 7, 7, 7, 5, 0, 0, 1, 0, 0));
    gx_bp(0xF1u, 0u); /* fog off */

    static const struct { uint32_t amb; uint32_t mat; } pairs[] = {
        {   0u, 255u },
        {   1u, 255u },
        {  64u, 255u },
        { 127u, 255u },
        { 128u, 255u },
        { 255u, 255u },
        { 127u, 127u },
        { 128u, 128u },
        { 200u, 150u },
        { 192u, 170u },
        {  99u, 211u },
        { 254u, 254u },
    };

    for (size_t i = 0; i < sizeof(pairs) / sizeof(pairs[0]); ++i) {
        uint32_t amb = pairs[i].amb;
        uint32_t mat = pairs[i].mat;
        /* XF AMBIENT0 (0x100A) and MATERIAL0 (0x100C): R in bits [31:24]. */
        gx_xf_hdr(0x100Au, 1u); WGP_U32 = (amb << 24) | 0x000000FFu;
        gx_xf_hdr(0x100Cu, 1u); WGP_U32 = (mat << 24) | 0x000000FFu;
        gx_draw_quad_color(0.5f, 0x000000FFu);

        uint32_t px = gx_copy_and_read_rgba8(32u, 32u);
        uint32_t got_r = (px >> 24) & 0xFFu;
        /* Exact Flipper XF fixed-point rounding formula: (mat * (amb + (amb >> 7))) >> 8. */
        uint32_t exp_r = (mat * (amb + (amb >> 7))) >> 8;
        test_check_u32(got_r, exp_r);
    }

    test_end();
}

static void check_fog_range(uint32_t got, uint32_t lo, uint32_t hi) {
    test_check_u32((got >= lo && got <= hi) ? 1u : 0u, 1u);
}

static void test_fog_ortho_and_persp_curves(void) {
    test_begin("fog_ortho_and_persp_curves");
    gx_set_vtx_pos_color();

    /* Lighting off, vertex color direct. */
    gx_xf_hdr(0x100Eu, 1u); WGP_U32 = 1u;
    gx_xf_hdr(0x1010u, 1u); WGP_U32 = 1u;

    gx_bp(0x00u, (1u << 4));
    gx_bp(0x28u, 0u);
    gx_bp(0xF6u, (0u) | (1u << 2));
    gx_bp(0xF7u, (2u) | (3u << 2));
    gx_bp(0xC0u, pack_tev_color(15, 15, 15, 10, 0, 0, 1, 0, 0)); /* RasColor */
    gx_bp(0xC1u, pack_tev_alpha_swap(0, 0, 7, 7, 7, 5, 0, 0, 1, 0, 0));

    /* White fog color over black quad: output R directly measures fog factor * 255. */
    gx_bp(0xF2u, 0x00FFFFFFu);
    gx_bp(0xE8u, 0u); /* range adjust off */

    /* 1. Orthographic fog at z = 0.5 (z_screen = 0x800000), A = 1.0, C = 0.0 -> ze = 0.5. */
    gx_bp(0xEEu, encode_fog_f20(1.0f));
    gx_bp(0xEFu, 0u);
    gx_bp(0xF0u, 0u);

    static const struct { uint32_t fsel; uint32_t lo; uint32_t hi; } ortho_cases[] = {
        { 2u, 125u, 130u }, /* Lin:      0.5     -> ~127 */
        { 4u, 236u, 242u }, /* Exp:      15/16   -> ~239 */
        { 5u, 188u, 194u }, /* Exp2:     3/4     -> ~191 */
        { 6u,  13u,  18u }, /* BackExp:  1/16    -> ~15  */
        { 7u,  61u,  66u }, /* BackExp2: 1/4     -> ~63  */
    };

    for (size_t i = 0; i < sizeof(ortho_cases) / sizeof(ortho_cases[0]); ++i) {
        gx_bp(0xF1u, (ortho_cases[i].fsel << 21) | (1u << 20)); /* ortho=1, C=0 */
        gx_draw_quad_color(0.5f, 0x000000FFu);
        uint32_t px = gx_copy_and_read_rgba8(32u, 32u);
        check_fog_range((px >> 24) & 0xFFu, ortho_cases[i].lo, ortho_cases[i].hi);
    }

    /* 2. Perspective fog at z = 0.5 (z_screen = 0x800000):
     * A = 0.25, b_mag = 0xC00000, b_shift = 1 -> denom = 0xC00000 - 0x400000 = 0x800000
     * ze = (0.25 * 16777215) / 0x800000 = 0.5. */
    gx_bp(0xEEu, encode_fog_f20(0.25f));
    gx_bp(0xEFu, 0x00C00000u);
    gx_bp(0xF0u, 1u);

    gx_bp(0xF1u, (2u << 21)); /* Persp Lin -> ~127 */
    gx_draw_quad_color(0.5f, 0x000000FFu);
    check_fog_range((gx_copy_and_read_rgba8(32u, 32u) >> 24) & 0xFFu, 125u, 130u);

    gx_bp(0xF1u, (5u << 21)); /* Persp Exp2 -> ~191 */
    gx_draw_quad_color(0.5f, 0x000000FFu);
    check_fog_range((gx_copy_and_read_rgba8(32u, 32u) >> 24) & 0xFFu, 188u, 194u);

    gx_bp(0xF1u, 0u); /* Disable fog for subsequent tests */
    test_end();
}

static void test_indirect_texturing_uv(void) {
    test_begin("indirect_texturing_uv");
    gx_set_vtx_pos_color_tex0();

    /* Populate 4x4 indirect texture (A=32 -> +2.0 S, B=16 -> +1.0 T) and regular texture. */
    for (uint32_t y = 0; y < 4u; ++y) {
        for (uint32_t x = 0; x < 4u; ++x) {
            set_rgba8_4x4_texel(g_ind_tex, x, y, 0u, 0u, 16u, 32u);
            set_rgba8_4x4_texel(g_reg_tex, x, y, 10u, 20u, 30u, 40u);
        }
    }
    set_rgba8_4x4_texel(g_reg_tex, 2u, 1u, 42u, 123u, 210u, 255u);

    /* Configure texture unit 0 (indirect) and texture unit 1 (regular): 4x4 RGBA8 nearest. */
    uint32_t phys_ind = ((uint32_t)(uintptr_t)g_ind_tex) & 0x01FFFFFFu;
    uint32_t phys_reg = ((uint32_t)(uintptr_t)g_reg_tex) & 0x01FFFFFFu;
    uint32_t img0 = 3u | (3u << 10) | (6u << 20); /* 4x4, RGBA8 (6) */

    gx_bp(0x80u, 0u); /* tex0 mode0: clamp, nearest */
    gx_bp(0x84u, 0u); /* tex0 mode1 */
    gx_bp(0x88u, img0);
    gx_bp(0x94u, phys_ind >> 5);

    gx_bp(0x81u, 0u); /* tex1 mode0: clamp, nearest */
    gx_bp(0x85u, 0u); /* tex1 mode1 */
    gx_bp(0x89u, img0);
    gx_bp(0x95u, phys_reg >> 5);
    gx_bp(0x66u, 0u); /* TEX_INVALIDATE */

    /* SU_SSIZE0 / SU_TSIZE0 = 4 - 1 = 3. */
    gx_bp(0x30u, 3u);
    gx_bp(0x31u, 3u);

    /* IND_MTX0: ma=64, md=64, scale=17 (s0=1, s1=0, s2=1 -> shift=0):
     * offset_s = (64 * 32) >> 3 = 256 (+2.0 texels in S17.7)
     * offset_t = (64 * 16) >> 3 = 128 (+1.0 texel in S17.7) */
    gx_bp(0x06u, 64u | (1u << 22));
    gx_bp(0x07u, 64u << 11);
    gx_bp(0x08u, 1u << 22);
    gx_bp(0x25u, 0u); /* RAS1_SS0: scale 1x */
    gx_bp(0x27u, 0u); /* IREF: ind0 -> texmap 0, tc 0 */
    gx_bp(0x10u, 1u << 9); /* IND_CMD[0]: bt=0, fmt=ITF_8, matrix=M0 */

    /* GENMODE: 1 texgen, 1 chan, 1 TEV stage, 1 indirect stage (bit 16). */
    gx_bp(0x00u, 1u | (1u << 4) | (1u << 16));
    gx_bp(0x28u, 1u | (1u << 6)); /* TREF0: texmap=1, tc=0, enable=1 */
    gx_bp(0xF6u, (0u) | (1u << 2));
    gx_bp(0xF7u, (2u) | (3u << 2));
    gx_bp(0xC0u, pack_tev_color(15, 15, 15, 8, 0, 0, 1, 0, 0)); /* TexColor */
    gx_bp(0xC1u, pack_tev_alpha_swap(0, 0, 7, 7, 7, 4, 0, 0, 1, 0, 0));

    /* Draw with UV (0, 0): indirect offset must sample texel (2, 1) = (42, 123, 210)! */
    gx_draw_quad_tex0(0.5f, 0xFFFFFFFFu, 0.0f, 0.0f);
    uint32_t px = gx_copy_and_read_rgba8(32u, 32u);
    test_check_u32((px >> 24) & 0xFFu, 42u);
    test_check_u32((px >> 16) & 0xFFu, 123u);
    test_check_u32((px >> 8) & 0xFFu, 210u);

    /* Disable indirect stage: same UV (0, 0) must sample texel (0, 0) = (10, 20, 30). */
    gx_bp(0x00u, 1u | (1u << 4));
    gx_bp(0x10u, 0u);
    gx_draw_quad_tex0(0.5f, 0xFFFFFFFFu, 0.0f, 0.0f);
    px = gx_copy_and_read_rgba8(32u, 32u);
    test_check_u32((px >> 24) & 0xFFu, 10u);
    test_check_u32((px >> 16) & 0xFFu, 20u);
    test_check_u32((px >> 8) & 0xFFu, 30u);

    test_end();
}

static void test_tev_ksel_swap_tables(void) {
    test_begin("tev_ksel_swap_tables");
    gx_set_vtx_pos_color_tex0();

    /* Lighting off, vertex color direct. */
    gx_xf_hdr(0x100Eu, 1u); WGP_U32 = 1u;
    gx_xf_hdr(0x1010u, 1u); WGP_U32 = 1u;

    /* Swap table 1 (KSEL2=0xF8 RG, KSEL3=0xF9 BA): (B=2, R=0, A=3, G=1). */
    gx_bp(0xF8u, 2u | (0u << 2));
    gx_bp(0xF9u, 3u | (1u << 2));
    /* Swap table 2 (KSEL4=0xFA RG, KSEL5=0xFB BA): (B=2, A=3, R=0, G=1). */
    gx_bp(0xFAu, 2u | (3u << 2));
    gx_bp(0xFBu, 0u | (1u << 2));

    /* 1. Test rswap = 1 on RasColor = (0x11, 0x44, 0x88, 0xCC) -> (0x88, 0x11, 0xCC). */
    gx_bp(0x00u, 1u | (1u << 4));
    gx_bp(0x28u, 1u | (1u << 6)); /* texmap=1, chan0=COLOR0A0 */
    gx_bp(0xC0u, pack_tev_color(15, 15, 15, 10, 0, 0, 1, 0, 0)); /* RasColor */
    gx_bp(0xC1u, pack_tev_alpha_swap(1, 0, 7, 7, 7, 5, 0, 0, 1, 0, 0)); /* rswap=1 */

    gx_draw_quad_tex0(0.5f, 0x114488CCu, 0.0f, 0.0f);
    uint32_t px = gx_copy_and_read_rgba8(32u, 32u);
    test_check_u32((px >> 24) & 0xFFu, 0x88u);
    test_check_u32((px >> 16) & 0xFFu, 0x11u);
    test_check_u32((px >> 8) & 0xFFu, 0xCCu);

    /* 2. Test tswap = 2 on TexColor(0, 0) = (10, 20, 30, 40) -> (30, 40, 10). */
    gx_bp(0xC0u, pack_tev_color(15, 15, 15, 8, 0, 0, 1, 0, 0)); /* TexColor */
    gx_bp(0xC1u, pack_tev_alpha_swap(0, 2, 7, 7, 7, 4, 0, 0, 1, 0, 0)); /* tswap=2 */

    gx_draw_quad_tex0(0.5f, 0xFFFFFFFFu, 0.0f, 0.0f);
    px = gx_copy_and_read_rgba8(32u, 32u);
    test_check_u32((px >> 24) & 0xFFu, 30u);
    test_check_u32((px >> 16) & 0xFFu, 40u);
    test_check_u32((px >> 8) & 0xFFu, 10u);

    test_end();
}

int main(void) {
    suite_begin("gx_lighting_fog_ind");
    gx_init_pipeline();
    test_xf_lighting_rounding();
    test_fog_ortho_and_persp_curves();
    test_indirect_texturing_uv();
    test_tev_ksel_swap_tables();
    return suite_end();
}
