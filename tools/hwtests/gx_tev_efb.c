/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Clean-room bare-metal Flipper GX accuracy test suite:
 * - 11-bit signed TEV combiner math (lerp, scale, bias, sub, clamp, compare)
 * - TEV Konst selectors (0..31)
 * - EFB CPU poke/peek (PE_ALPHAREAD modes + Z24 depth peek: Mario Kart lens flare path)
 * - EFB-to-Texture RGBA8 tiled copy readback
 * - PE_BBOX hardware bounding-box tracking (Paper Mario TTYD path)
 */

#include "gc_uart.h"
#include "gekko_isa.h"

/* Uncached Flipper MMIO & Write Gather Pipe addresses. */
#define WGP_U8  (*(volatile uint8_t *)0xCC008000u)
#define WGP_U16 (*(volatile uint16_t *)0xCC008000u)
#define WGP_U32 (*(volatile uint32_t *)0xCC008000u)
#define WGP_F32 (*(volatile float *)0xCC008000u)

#define PE_REG(off) (*(volatile uint16_t *)(0xCC001000u + (off)))
#define PE_ALPHACONF    0x02u
#define PE_DSTALPHACONF 0x04u
#define PE_ALPHAREAD    0x08u
#define PE_BBOX_LEFT    0x10u
#define PE_BBOX_RIGHT   0x12u
#define PE_BBOX_TOP     0x14u
#define PE_BBOX_BOTTOM  0x16u

/* Direct CPU EFB access window: color at 0xC800_0000, depth at 0xC840_0000. */
static inline volatile uint32_t *efb_color_ptr(uint32_t x, uint32_t y) {
    return (volatile uint32_t *)(0xC8000000u | ((y & 0x3FFu) << 12) | ((x & 0x3FFu) << 2));
}

static inline volatile uint32_t *efb_depth_ptr(uint32_t x, uint32_t y) {
    return (volatile uint32_t *)(0xC8400000u | ((y & 0x3FFu) << 12) | ((x & 0x3FFu) << 2));
}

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
    /* Write 32 bytes of GX NOPs to push the WGP staging buffer into GP FIFO. */
    for (int i = 0; i < 8; ++i) {
        WGP_U32 = 0u;
    }
    __asm__ volatile("sync" ::: "memory");
}

static inline void gx_set_tev_reg(uint32_t idx, int is_konst, int16_t r, int16_t g, int16_t b, int16_t a) {
    uint32_t kbit = is_konst ? (1u << 23) : 0u;
    uint32_t ra = kbit | (((uint32_t)(a & 0x7FF)) << 12) | ((uint32_t)(r & 0x7FF));
    uint32_t bg = kbit | (((uint32_t)(g & 0x7FF)) << 12) | ((uint32_t)(b & 0x7FF));
    gx_bp((uint8_t)(0xE0u + idx * 2u), ra);
    gx_bp((uint8_t)(0xE1u + idx * 2u), bg);
}

/* Pack BPMEM_TEV_COLOR_ENV (0xC0 + 2*stage).
 * bits: d[3:0], c[7:4], b[11:8], a[15:12], bias[17:16], op[18], clamp[19], shift[21:20], dest[23:22] */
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

/* Pack BPMEM_TEV_ALPHA_ENV (0xC1 + 2*stage).
 * bits: rswap[1:0], tswap[3:2], d[6:4], c[9:7], b[12:10], a[15:13], bias[17:16], op[18], clamp[19], shift[21:20], dest[23:22] */
static inline uint32_t pack_tev_alpha(
    uint32_t a, uint32_t b, uint32_t c, uint32_t d,
    uint32_t bias, uint32_t op, uint32_t clamp, uint32_t shift, uint32_t dest
) {
    return ((d & 7u) << 4)
         | ((c & 7u) << 7)
         | ((b & 7u) << 10)
         | ((a & 7u) << 13)
         | ((bias & 3u) << 16)
         | ((op & 1u) << 18)
         | ((clamp & 1u) << 19)
         | ((shift & 3u) << 20)
         | ((dest & 3u) << 22);
}

/* 64x64 RGBA8 EFB-to-Texture copy target buffer (32-byte aligned in MEM1). */
static uint8_t g_tex_buf[64 * 64 * 4] __attribute__((aligned(32)));

static void gx_init_basic_pipeline(void) {
    /* 1. Identity position matrix 0 (3x4 floats at XF 0x0000). */
    gx_xf_hdr(0x0000u, 12u);
    WGP_F32 = 1.0f; WGP_F32 = 0.0f; WGP_F32 = 0.0f; WGP_F32 = 0.0f;
    WGP_F32 = 0.0f; WGP_F32 = 1.0f; WGP_F32 = 0.0f; WGP_F32 = 0.0f;
    WGP_F32 = 0.0f; WGP_F32 = 0.0f; WGP_F32 = 1.0f; WGP_F32 = 0.0f;

    /* 2. Orthographic projection matrix mapping NDC [-1,1] directly (XF 0x1020, 7 words).
     * Ortho: x' = p0*x + p1, y' = p2*y + p3, z' = p4*z + p5, type = 1. */
    gx_xf_hdr(0x1020u, 7u);
    WGP_F32 = 1.0f;  /* p0 */
    WGP_F32 = 0.0f;  /* p1 */
    WGP_F32 = 1.0f;  /* p2 */
    WGP_F32 = 0.0f;  /* p3 */
    WGP_F32 = -1.0f; /* p4 (so z=0.5 -> z_ndc=-0.5 -> z_screen = far + z_range*(-0.5)) */
    WGP_F32 = 0.0f;  /* p5 */
    WGP_U32 = 1u;    /* orthographic */

    /* 3. Viewport: 64x64 at origin (0, 0), depth [0, 1]. */
    gx_xf_hdr(0x101Au, 6u);
    WGP_F32 = 32.0f;        /* wd = width/2 */
    WGP_F32 = -32.0f;       /* ht = -height/2 */
    WGP_F32 = 16777215.0f;  /* z_range */
    WGP_F32 = 342.0f + 32.0f; /* xorig */
    WGP_F32 = 342.0f + 32.0f; /* yorig */
    WGP_F32 = 16777215.0f;  /* farz */

    /* 4. XF clipping enabled (0), 1 color channel, 0 texgens, vertex specs (1 color). */
    gx_xf_hdr(0x1005u, 1u); WGP_U32 = 0u;
    gx_xf_hdr(0x1008u, 1u); WGP_U32 = 1u; /* 1 color */
    gx_xf_hdr(0x1009u, 1u); WGP_U32 = 1u; /* 1 chan */
    gx_xf_hdr(0x103Fu, 1u); WGP_U32 = 0u; /* 0 texgens */
    gx_xf_hdr(0x100Eu, 1u); WGP_U32 = 1u; /* chan0 color: matsource=vertex */
    gx_xf_hdr(0x1010u, 1u); WGP_U32 = 1u; /* chan0 alpha: matsource=vertex */

    /* 5. CP VCD/VAT0: direct XYZ f32 position + RGBA8 color0. */
    gx_cp(0x50u, (1u << 9) | (1u << 13)); /* VCD_LO: pos=direct, clr0=direct */
    gx_cp(0x60u, 0u);                     /* VCD_HI: no texcoords */
    /* VAT0_A: PosElements=1(XYZ), PosFormat=4(F32), Color0Elements=1(RGBA), Color0Comp=5(RGBA8), ByteDequant=1 */
    gx_cp(0x70u, 1u | (4u << 1) | (1u << 13) | (5u << 14) | (1u << 30));
    gx_cp(0x80u, 0x80000000u);
    gx_cp(0x90u, 0u);

    /* 6. BP scissor (0..63, 0..63 with +342 hardware bias and SCISSOR_OFFSET = 342/2 = 171). */
    gx_bp(0x20u, (342u << 12) | 342u);             /* SCISSOR_TL */
    gx_bp(0x21u, ((342u + 63u) << 12) | (342u + 63u)); /* SCISSOR_BR */
    gx_bp(0x59u, (171u << 10) | 171u);             /* SCISSOR_OFFSET: (342, 342) */
    gx_bp(0x43u, 0u);                              /* ZCONTROL: RGB8_Z24, ZLINEAR, early_z=0 */
    gx_bp(0x40u, 1u | (7u << 1) | (1u << 4));      /* ZMODE: test=1, func=Always, update=1 */
    gx_bp(0x41u, (1u << 3) | (1u << 4));           /* BLENDMODE: color_upd=1, alpha_upd=1, blend=0 */
    gx_bp(0x42u, 0u);                              /* CONSTANT_ALPHA off */
    gx_bp(0xF3u, (7u << 16) | (7u << 19) | (1u << 22)); /* ALPHA_COMPARE: Always OR Always */
    gx_bp(0x28u, 0u);                              /* TREF0: chan0=COLOR0A0 */
    gx_bp(0xF6u, 0u);                              /* KSEL0: identity swap table */
    gx_bp(0x53u, (21u << 12) | (22u << 18));       /* COPY_FILTER_0: identity (0,0,21,22) */
    gx_bp(0x54u, 21u);                             /* COPY_FILTER_1: (21,0,0) */
    gx_flush();
}

static void gx_draw_quad(float x0, float y0, float x1, float y1, float z, uint32_t rgba) {
    WGP_U8 = 0x80u; /* DRAW_QUADS, VAT 0 */
    WGP_U16 = 4u;
    WGP_F32 = x0; WGP_F32 = y1; WGP_F32 = z; WGP_U32 = rgba;
    WGP_F32 = x1; WGP_F32 = y1; WGP_F32 = z; WGP_U32 = rgba;
    WGP_F32 = x1; WGP_F32 = y0; WGP_F32 = z; WGP_U32 = rgba;
    WGP_F32 = x0; WGP_F32 = y0; WGP_F32 = z; WGP_U32 = rgba;
    gx_flush();
}

/* Trigger 64x64 RGBA8 EFB-to-Texture copy into g_tex_buf and read pixel (x, y). */
static uint32_t gx_copy_and_read_rgba8(uint32_t x, uint32_t y) {
    uint32_t phys = ((uint32_t)(uintptr_t)g_tex_buf) & 0x01FFFFFFu;
    gx_bp(0x49u, 0u);                        /* EFB_TL: (0, 0) */
    gx_bp(0x4Au, (63u << 10) | 63u);         /* EFB_WH: (64-1, 64-1) */
    gx_bp(0x4Du, (64u / 4u) * 2u);           /* EFB_STRIDE: 16 tiles * 64B / 32 */
    gx_bp(0x4Bu, phys >> 5);                 /* EFB_ADDR */
    /* TRIGGER_EFB_COPY: format=RGBA8 (6 -> bits [6:4]=6, [3]=0), copy_to_xfb=0, clear=0. */
    gx_bp(0x52u, (6u << 4));
    gx_flush();

    /* Decode RGBA8 4x4 block-tiled pixel from g_tex_buf. */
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

static void test_efb_cpu_peek_poke_and_z24(void) {
    test_begin("efb_cpu_peek_poke_and_z24");

    /* Set RGB8_Z24 and write color + depth via CPU EFB poke. */
    gx_bp(0x43u, 0u); /* RGB8_Z24 */
    gx_flush();

    PE_REG(PE_ALPHACONF) = (1u << 3) | (1u << 4); /* color_upd=1, alpha_upd=1 */
    PE_REG(PE_DSTALPHACONF) = 0u;

    *efb_color_ptr(10u, 12u) = 0x55123456u;
    *efb_depth_ptr(10u, 12u) = 0x00ABCDE0u;

    /* Test PE_ALPHAREAD modes: 0=Read00, 1=ReadFF, 2=ReadNone (RGB8 has implicit 0xFF). */
    PE_REG(PE_ALPHAREAD) = 0u;
    test_check_u32(*efb_color_ptr(10u, 12u), 0x00123456u);
    PE_REG(PE_ALPHAREAD) = 1u;
    test_check_u32(*efb_color_ptr(10u, 12u), 0xFF123456u);

    /* Test RGBA6_Z24 6-bit channel truncation & expansion on EFB poke/peek. */
    gx_bp(0x43u, 1u); /* RGBA6_Z24 */
    gx_flush();
    *efb_color_ptr(11u, 12u) = 0x80C040FCu;
    PE_REG(PE_ALPHAREAD) = 2u; /* real alpha */
    uint32_t rgba6 = *efb_color_ptr(11u, 12u);
    /* 6-bit expansion: (v & 0xFC) | ((v & 0xC0) >> 6):
     * 0x80->0x82, 0xC0->0xC3, 0x40->0x41, 0xFC->0xFF */
    test_check_u32(rgba6, 0x82C341FFu);

    /* Test Z24 CPU depth peek (exact mechanism for Mario Kart sun lens flare occlusion). */
    gx_bp(0x43u, 0u); /* RGB8_Z24 */
    gx_flush();
    test_check_u32(*efb_depth_ptr(10u, 12u), 0x00ABCDE0u);

    /* Now draw a quad at z=0.25 (z_ndc = -0.25 -> z_screen = 16777215 * 0.75 = 0xBFFFFF)
     * and verify CPU depth peek sees the rasterized Z24 depth! */
    gx_bp(0x00u, (1u << 4) | (0u << 10)); /* GENMODE: 1 chan, 1 TEV stage */
    gx_bp(0xC0u, pack_tev_color(15, 15, 15, 10, 0, 0, 1, 0, 0)); /* d = RasColor */
    gx_bp(0xC1u, pack_tev_alpha(7, 7, 7, 5, 0, 0, 1, 0, 0));     /* d = RasAlpha */
    gx_draw_quad(-1.0f, -1.0f, 1.0f, 1.0f, 0.25f, 0x336699FFu);

    uint32_t z_drawn = *efb_depth_ptr(32u, 32u);
    /* Allow +/- 1 LSB for float viewport transform rounding around 0xBFFFFF. */
    uint32_t z_ok = (z_drawn >= 0xBFFFFEu && z_drawn <= 0xC00000u) ? 1u : 0u;
    test_check_u32(z_ok, 1u);

    test_end();
}

static void test_tev_11bit_and_compare(void) {
    test_begin("tev_11bit_and_compare");
    gx_bp(0x43u, 0u); /* RGB8_Z24 */

    /* Stage 0 computes unclamped negative 11-bit value into REG0:
     * d = C0 (-200), op = Add, clamp = 0 -> REG0 = -200.
     * Stage 1 adds C1 (+350) + REG0 (-200) -> +150, clamp=1 -> PREV = 150!
     * If stage 0 wrongly clamped to [0, 255], result would be 255 instead of 150! */
    gx_set_tev_reg(1, 0, -200, 100, -50, 0);  /* C0 */
    gx_set_tev_reg(2, 0, 350, -60, 200, 255); /* C1 */

    gx_bp(0x00u, (1u << 4) | (1u << 10)); /* GENMODE: 1 chan, 2 TEV stages (num-1 = 1) */
    /* Stage 0: 0 + C0 -> dest=C0(1) unclamped (bias=0, op=0, clamp=0, shift=0) */
    gx_bp(0xC0u, pack_tev_color(15, 15, 15, 2, 0, 0, 0, 0, 1)); /* d=C0(2), dest=1 */
    gx_bp(0xC1u, pack_tev_alpha(7, 7, 7, 7, 0, 0, 1, 0, 1));
    /* Stage 1: a=C0(2) * (1-0) + d=C1(4)? Better: use a=C1(4)? No, a/b/c are masked & 0xFF!
     * Use d=C0(-200) + lerp(C1_low=200, 0, 0) = -200 + 200? Let's test exact signed 11-bit D:
     * Stage 0: d=C0(-200) + a=150 (from C2=150) -> -50 (unclamped!) stored in PREV(0).
     * Stage 1: d=PREV(-50) + a=180 (from C1=180) -> +130 (clamped) stored in PREV(0)! */
    gx_set_tev_reg(1, 0, -200, -100, -50, 0); /* C0 = (-200, -100, -50) */
    gx_set_tev_reg(2, 0, 180, 140, 90, 255);  /* C1 = (180, 140, 90) */
    gx_set_tev_reg(3, 0, 150, 120, 60, 255);  /* C2 = (150, 120, 60) */
    /* Stage 0: lerp(a=C2(6), b=Zero(15), c=Zero(15)) + d=C0(2) -> (-50, +20, +10), clamp=0, dest=PREV(0) */
    gx_bp(0xC0u, pack_tev_color(6, 15, 15, 2, 0, 0, 0, 0, 0));
    gx_bp(0xC1u, pack_tev_alpha(7, 7, 7, 7, 0, 0, 1, 0, 0));
    /* Stage 1: lerp(a=C1(4), b=Zero(15), c=Zero(15)) + d=PREV(0) -> (130, 160, 100), clamp=1, dest=PREV(0) */
    gx_bp(0xC2u, pack_tev_color(4, 15, 15, 0, 0, 0, 1, 0, 0));
    gx_bp(0xC3u, pack_tev_alpha(7, 7, 7, 7, 0, 0, 1, 0, 0));

    gx_draw_quad(-1.0f, -1.0f, 1.0f, 1.0f, 0.5f, 0xFFFFFFFFu);
    uint32_t px = gx_copy_and_read_rgba8(32u, 32u);
    /* Expect R=130 (0x82), G=160 (0xA0), B=100 (0x64). */
    test_check_u32((px >> 24) & 0xFFu, 130u);
    test_check_u32((px >> 16) & 0xFFu, 160u);
    test_check_u32((px >> 8) & 0xFFu, 100u);

    /* Test TEV Compare mode: R8_GT (bias=3, shift=0, op=0): (a.r > b.r) ? c : 0.
     * C0.r = 120, C1.r = 100, C2 = (77, 88, 99) -> 120 > 100 is true -> output (77, 88, 99). */
    gx_set_tev_reg(1, 0, 120, 0, 0, 0);
    gx_set_tev_reg(2, 0, 100, 0, 0, 0);
    gx_set_tev_reg(3, 0, 77, 88, 99, 255);
    gx_bp(0x00u, (1u << 4) | (0u << 10)); /* 1 stage */
    gx_bp(0xC0u, pack_tev_color(2, 4, 6, 15, 3, 0, 1, 0, 0)); /* bias=3 compare R8_GT */
    gx_bp(0xC1u, pack_tev_alpha(7, 7, 7, 7, 0, 0, 1, 0, 0));
    gx_draw_quad(-1.0f, -1.0f, 1.0f, 1.0f, 0.5f, 0xFFFFFFFFu);
    px = gx_copy_and_read_rgba8(32u, 32u);
    test_check_u32((px >> 24) & 0xFFu, 77u);
    test_check_u32((px >> 16) & 0xFFu, 88u);
    test_check_u32((px >> 8) & 0xFFu, 99u);

    /* Flip comparison: 100 > 120 is false -> output (0, 0, 0). */
    gx_bp(0xC0u, pack_tev_color(4, 2, 6, 15, 3, 0, 1, 0, 0));
    gx_draw_quad(-1.0f, -1.0f, 1.0f, 1.0f, 0.5f, 0xFFFFFFFFu);
    px = gx_copy_and_read_rgba8(32u, 32u);
    test_check_u32((px >> 24) & 0xFFu, 0u);
    test_check_u32((px >> 16) & 0xFFu, 0u);
    test_check_u32((px >> 8) & 0xFFu, 0u);

    test_end();
}

static void test_tev_konst_selectors(void) {
    test_begin("tev_konst_selectors");
    gx_bp(0x43u, 0u); /* RGB8_Z24 */
    gx_bp(0x00u, (1u << 4) | (0u << 10)); /* 1 stage */

    /* Load K0..K3 with distinct recognizable channels. */
    gx_set_tev_reg(0, 1, 11, 22, 33, 44);
    gx_set_tev_reg(1, 1, 55, 66, 77, 88);
    gx_set_tev_reg(2, 1, 99, 110, 121, 132);
    gx_set_tev_reg(3, 1, 143, 154, 165, 176);

    /* Stage 0: d = Konst(14). */
    gx_bp(0xC0u, pack_tev_color(15, 15, 15, 14, 0, 0, 1, 0, 0));
    gx_bp(0xC1u, pack_tev_alpha(7, 7, 7, 7, 0, 0, 1, 0, 0));

    static const struct { uint32_t kcsel; uint32_t exp_r; uint32_t exp_g; uint32_t exp_b; } cases[] = {
        { 0u,  255u, 255u, 255u }, /* 8/8 */
        { 4u,  128u, 128u, 128u }, /* 4/8 */
        { 7u,  32u,  32u,  32u  }, /* 1/8 */
        { 12u, 11u,  22u,  33u  }, /* K0.rgb */
        { 13u, 55u,  66u,  77u  }, /* K1.rgb */
        { 19u, 143u, 143u, 143u }, /* K3.rrr */
        { 22u, 110u, 110u, 110u }, /* K2.ggg */
        { 25u, 77u,  77u,  77u  }, /* K1.bbb */
        { 28u, 44u,  44u,  44u  }, /* K0.aaa */
    };

    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        gx_bp(0xF6u, (cases[i].kcsel << 4)); /* KSEL0: kcsel0 at bits [8:4] */
        gx_draw_quad(-1.0f, -1.0f, 1.0f, 1.0f, 0.5f, 0xFFFFFFFFu);
        uint32_t px = gx_copy_and_read_rgba8(32u, 32u);
        test_check_u32((px >> 24) & 0xFFu, cases[i].exp_r);
        test_check_u32((px >> 16) & 0xFFu, cases[i].exp_g);
        test_check_u32((px >> 8) & 0xFFu, cases[i].exp_b);
    }

    test_end();
}

static void test_pe_bounding_box(void) {
    test_begin("pe_bounding_box");
    gx_bp(0x43u, 0u); /* RGB8_Z24 */
    gx_bp(0x00u, (1u << 4) | (0u << 10));
    gx_bp(0xC0u, pack_tev_color(15, 15, 15, 10, 0, 0, 1, 0, 0)); /* RasColor */
    gx_bp(0xC1u, pack_tev_alpha(7, 7, 7, 5, 0, 0, 1, 0, 0));

    /* Clear BBox via BPMEM_CLEARBBOX1 (0x55: left=639, right=0) and CLEARBBOX2 (0x56: top=527, bottom=0). */
    gx_bp(0x55u, (0u << 10) | 639u);
    gx_bp(0x56u, (0u << 10) | 527u);

    /* Draw a centered quad spanning NDC [-0.5, +0.5] in 64x64 viewport -> pixels [16..47, 16..47]. */
    gx_draw_quad(-0.5f, -0.5f, 0.5f, 0.5f, 0.5f, 0xFF0000FFu);

    uint16_t left   = PE_REG(PE_BBOX_LEFT);
    uint16_t right  = PE_REG(PE_BBOX_RIGHT);
    uint16_t top    = PE_REG(PE_BBOX_TOP);
    uint16_t bottom = PE_REG(PE_BBOX_BOTTOM);

    /* Hardware BBox updates in 2-pixel X / 2-pixel Y granularity around [16..47]. */
    test_check_u32((left >= 14u && left <= 18u) ? 1u : 0u, 1u);
    test_check_u32((right >= 45u && right <= 49u) ? 1u : 0u, 1u);
    test_check_u32((top >= 14u && top <= 18u) ? 1u : 0u, 1u);
    test_check_u32((bottom >= 45u && bottom <= 49u) ? 1u : 0u, 1u);

    test_end();
}

int main(void) {
    suite_begin("gx_tev_efb");
    gx_init_basic_pipeline();
    test_efb_cpu_peek_poke_and_z24();
    test_tev_11bit_and_compare();
    test_tev_konst_selectors();
    test_pe_bounding_box();
    return suite_end();
}
