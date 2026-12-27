/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Clean-room bare-metal GameCube VI, EXI SRAM/IPL, ARAM DMA, and DSP LLE handshake tests. */

#include "gc_uart.h"
#include "gekko_isa.h"

/* VI MMIO registers (0xCC00_2000). */
#define VI_REG16(off) (*(volatile uint16_t *)(0xCC002000u + (off)))
#define VI_REG32(off) (*(volatile uint32_t *)(0xCC002000u + (off)))
#define VI_CONTROL       0x02u
#define VI_TFBL_HI       0x1Cu
#define VI_VERTICAL_BEAM 0x2Cu
#define VI_HORIZ_BEAM    0x2Eu
#define VI_DI2_HI        0x38u

/* DSP / ARAM MMIO registers (0xCC00_5000). */
#define DSP_REG16(off) (*(volatile uint16_t *)(0xCC005000u + (off)))
#define DSP_MAIL_TO_HI   0x00u
#define DSP_MAIL_TO_LO   0x02u
#define DSP_MAIL_FROM_HI 0x04u
#define DSP_MAIL_FROM_LO 0x06u
#define DSP_CSR          0x0Au
#define DSP_AR_MODE      0x16u
#define DSP_AR_MM_H      0x20u
#define DSP_AR_MM_L      0x22u
#define DSP_AR_AR_H      0x24u
#define DSP_AR_AR_L      0x26u
#define DSP_AR_CNT_H     0x28u
#define DSP_AR_CNT_L     0x2Au

#define DSP_CR_RESET     0x0001u
#define DSP_CR_HALT      0x0004u
#define DSP_INT_ARAM     0x0020u
#define DSP_INT_DSP      0x0080u
#define DSP_INT_DSP_MASK 0x0100u
#define DSP_DMA_STATE    0x0200u
#define DSP_CR_INIT      0x0800u

/* EXI0 immediate read helper for Device 1 (IPL ROM / RTC / SRAM). */
#define EXI_CR_IMM_R(len) (1u | (0u << 2) | ((((uint32_t)(len) - 1u) & 3u) << 4))

static void exi0_dev1_read(uint32_t dev_addr, uint8_t *dst, size_t len) {
    uint32_t cmd = (dev_addr & 0x01FFFFFFu) << 6; /* bit 31 = 0 (read) */
    EXI0_CSR = EXI0_DEV1_CS;
    EXI0_DATA = cmd;
    EXI0_CR = EXI_CR_IMM_W(4);
    exi0_wait();

    size_t i = 0;
    while (i < len) {
        size_t chunk = len - i;
        if (chunk > 4u) {
            chunk = 4u;
        }
        EXI0_CR = EXI_CR_IMM_R(chunk);
        exi0_wait();
        uint32_t word = EXI0_DATA;
        for (size_t k = 0; k < chunk; ++k) {
            dst[i + k] = (uint8_t)((word >> (24u - (uint32_t)k * 8u)) & 0xFFu);
        }
        i += chunk;
    }

    EXI0_CSR = 0u;
}

/* GameCube IPL LFSR XOR descrambler (symmetric: applying twice is identity). */
static void ipl_lfsr_xor(uint8_t *data, size_t size) {
    uint8_t acc = 0u;
    uint8_t nacc = 0u;
    uint16_t t = 0x2953u;
    uint16_t u = 0xD9C2u;
    uint16_t v = 0x3FF1u;
    uint8_t x = 1u;

    for (size_t it = 0; it < size;) {
        uint32_t t0 = t & 1u;
        uint32_t t1 = (t >> 1) & 1u;
        uint32_t u0 = u & 1u;
        uint32_t u1 = (u >> 1) & 1u;
        uint32_t v0 = v & 1u;

        x ^= (uint8_t)(t1 ^ v0);
        x ^= (uint8_t)(u0 | u1);
        x ^= (uint8_t)((t0 ^ u1 ^ v0) & (t0 ^ u0));

        if (t0 == u0) {
            v >>= 1;
            if (v0) {
                v ^= 0xB3D0u;
            }
        }
        if (t0 == 0u) {
            u >>= 1;
            if (u0) {
                u ^= 0xFB10u;
            }
        }
        t >>= 1;
        if (t0) {
            t ^= 0xA740u;
        }

        nacc++;
        acc = (uint8_t)((acc << 1) | (x & 1u));
        if (nacc == 8u) {
            data[it++] ^= acc;
            nacc = 0u;
        }
    }
}

static void test_vi_beam_and_di_regs(void) {
    test_begin("vi_beam_and_di_regs");

    /* 1. Verify TFBL address write/readback (24-bit MEM1 physical address). */
    uint32_t saved_tfbl = VI_REG32(VI_TFBL_HI);
    VI_REG32(VI_TFBL_HI) = 0x00123400u;
    test_check_u32(VI_REG32(VI_TFBL_HI) & 0x00FFFFE0u, 0x00123400u);
    VI_REG32(VI_TFBL_HI) = saved_tfbl;

    /* 2. Verify programmable display interrupt DI2 latch write/readback. */
    uint32_t saved_di2 = VI_REG32(VI_DI2_HI);
    uint32_t di2_cfg = (1u << 28) | (200u << 16) | 100u; /* enable=1, VCT=200, HCT=100 */
    VI_REG32(VI_DI2_HI) = di2_cfg;
    test_check_u32(VI_REG32(VI_DI2_HI) & 0x13FF03FFu, di2_cfg);
    VI_REG32(VI_DI2_HI) = saved_di2;

    /* 3. Verify VI vertical/horizontal beam counters are 1-based and advance over time. */
    uint16_t v0 = VI_REG16(VI_VERTICAL_BEAM);
    uint16_t h0 = VI_REG16(VI_HORIZ_BEAM);
    test_check_u32((v0 >= 1u && v0 <= 626u) ? 1u : 0u, 1u);
    test_check_u32((h0 >= 1u && h0 <= 1024u) ? 1u : 0u, 1u);

    volatile uint32_t spin = 0u;
    for (uint32_t i = 0; i < 4000u; ++i) {
        spin += i;
    }
    uint16_t v1 = VI_REG16(VI_VERTICAL_BEAM);
    uint16_t h1 = VI_REG16(VI_HORIZ_BEAM);
    test_check_u32(((v1 != v0) || (h1 != h0)) ? 1u : 0u, 1u);

    test_end();
}

static void test_exi_sram_and_ipl_fonts(void) {
    test_begin("exi_sram_and_ipl_fonts");

    /* 1. Read 68-byte RTC + SRAM block from EXI0 Dev1 at 0x0080_0000. */
    uint8_t sram[68];
    exi0_dev1_read(0x00800000u, sram, sizeof(sram));

    uint16_t stored_sum = (uint16_t)(((uint16_t)sram[4] << 8) | sram[5]);
    uint16_t stored_inv = (uint16_t)(((uint16_t)sram[6] << 8) | sram[7]);
    uint16_t calc_sum = 0u;
    uint16_t calc_inv = 0u;
    for (size_t off = 0x10u; off < 0x18u; off += 2u) {
        uint16_t w = (uint16_t)(((uint16_t)sram[off] << 8) | sram[off + 1u]);
        calc_sum = (uint16_t)(calc_sum + w);
        calc_inv = (uint16_t)(calc_inv + (uint16_t)(~w));
    }
    test_check_u32(stored_sum, calc_sum);
    test_check_u32(stored_inv, calc_inv);

    /* Verify SRAM flags: OOBE_DONE (bit 3) and STEREO (bit 2) set, PROGRESSIVE_SCAN (bit 7) clear. */
    uint8_t flags = sram[0x17];
    test_check_u32((flags & (1u << 2)) != 0u ? 1u : 0u, 1u);
    test_check_u32((flags & (1u << 3)) != 0u ? 1u : 0u, 1u);
    test_check_u32((flags & (1u << 7)) == 0u ? 1u : 0u, 1u);

    /* 2. Read legal Shift-JIS (0x001A_FF00) and Windows-1252 ANSI (0x001F_CF00) Yay0 font headers. */
    uint8_t sjis_hdr[16];
    uint8_t ansi_hdr[16];
    exi0_dev1_read(0x001AFF00u, sjis_hdr, sizeof(sjis_hdr));
    exi0_dev1_read(0x001FCF00u, ansi_hdr, sizeof(ansi_hdr));

    uint32_t sjis_magic = ((uint32_t)sjis_hdr[0] << 24) | ((uint32_t)sjis_hdr[1] << 16)
                        | ((uint32_t)sjis_hdr[2] << 8)  | (uint32_t)sjis_hdr[3];
    uint32_t ansi_magic = ((uint32_t)ansi_hdr[0] << 24) | ((uint32_t)ansi_hdr[1] << 16)
                        | ((uint32_t)ansi_hdr[2] << 8)  | (uint32_t)ansi_hdr[3];
    test_check_u32(sjis_magic, 0x59617930u); /* "Yay0" */
    test_check_u32(ansi_magic, 0x59617930u); /* "Yay0" */

    /* 3. Verify IPL LFSR descrambler round-trip symmetry on the read font header. */
    uint8_t buf[16];
    for (size_t i = 0; i < 16u; ++i) {
        buf[i] = ansi_hdr[i];
    }
    ipl_lfsr_xor(buf, 16u);
    test_check_u32((buf[0] != ansi_hdr[0] || buf[1] != ansi_hdr[1]) ? 1u : 0u, 1u);
    ipl_lfsr_xor(buf, 16u);
    uint32_t roundtrip_ok = 1u;
    for (size_t i = 0; i < 16u; ++i) {
        if (buf[i] != ansi_hdr[i]) {
            roundtrip_ok = 0u;
        }
    }
    test_check_u32(roundtrip_ok, 1u);

    test_end();
}

static volatile uint32_t g_ar_src[16] __attribute__((aligned(32)));
static volatile uint32_t g_ar_dst[16] __attribute__((aligned(32)));

static void aram_dma_transfer(uint32_t mem1_phys, uint32_t aram_addr, uint32_t len, int aram_to_mem1) {
    uint32_t cnt = (len & 0x01FFFFE0u) | (aram_to_mem1 ? 0x80000000u : 0u);
    DSP_REG16(DSP_AR_MM_H) = (uint16_t)(mem1_phys >> 16);
    DSP_REG16(DSP_AR_MM_L) = (uint16_t)(mem1_phys & 0xFFFFu);
    DSP_REG16(DSP_AR_AR_H) = (uint16_t)(aram_addr >> 16);
    DSP_REG16(DSP_AR_AR_L) = (uint16_t)(aram_addr & 0xFFFFu);
    DSP_REG16(DSP_AR_CNT_H) = (uint16_t)(cnt >> 16);
    DSP_REG16(DSP_AR_CNT_L) = (uint16_t)(cnt & 0xFFFFu);

    for (uint32_t spin = 0; spin < 200000u; ++spin) {
        if ((DSP_REG16(DSP_CSR) & DSP_DMA_STATE) == 0u) {
            break;
        }
    }
    __asm__ volatile("sync" ::: "memory");
}

static void test_aram_dma_inbounds_and_oob(void) {
    test_begin("aram_dma_inbounds_and_oob");

    /* AR_MODE bit 0 must report ARAM initialized. */
    test_check_u32(DSP_REG16(DSP_AR_MODE) & 1u, 1u);

    uint32_t src_phys = ((uint32_t)(uintptr_t)g_ar_src) & 0x01FFFFFFu;
    uint32_t dst_phys = ((uint32_t)(uintptr_t)g_ar_dst) & 0x01FFFFFFu;

    for (uint32_t i = 0; i < 16u; ++i) {
        g_ar_src[i] = 0xCAFE0000u | (i * 0x111u);
        g_ar_dst[i] = 0x55555555u;
    }

    /* 1. In-bounds (< 16 MiB) MEM1 -> ARAM -> MEM1 round-trip at ARAM 0x0001_0000. */
    aram_dma_transfer(src_phys, 0x00010000u, 64u, 0);
    aram_dma_transfer(dst_phys, 0x00010000u, 64u, 1);

    for (uint32_t i = 0; i < 16u; ++i) {
        test_check_u32(g_ar_dst[i], 0xCAFE0000u | (i * 0x111u));
    }

    /* Verify INT_ARAM latched and clears via W1C. */
    uint16_t csr = DSP_REG16(DSP_CSR);
    test_check_u32((csr & DSP_INT_ARAM) != 0u ? 1u : 0u, 1u);
    DSP_REG16(DSP_CSR) = (uint16_t)((csr & ~(DSP_INT_DSP | 0x0008u)) | DSP_INT_ARAM);
    test_check_u32((DSP_REG16(DSP_CSR) & DSP_INT_ARAM) == 0u ? 1u : 0u, 1u);

    /* 2. Out-of-bounds (>= 16 MiB) ARAM read at 0x0100_0000 must zero-fill MEM1! */
    for (uint32_t i = 0; i < 16u; ++i) {
        g_ar_dst[i] = 0xAAAAAAAAu;
    }
    aram_dma_transfer(dst_phys, 0x01000000u, 64u, 1);
    for (uint32_t i = 0; i < 16u; ++i) {
        test_check_u32(g_ar_dst[i], 0u);
    }

    test_end();
}

static void test_dsp_lle_boot_handshake(void) {
    test_begin("dsp_lle_boot_handshake");

    /* Reset DSP halted with CR_INIT=1, then release halt/reset to boot free_dsp_rom IROM. */
    DSP_REG16(DSP_CSR) = DSP_CR_RESET | DSP_CR_HALT | DSP_CR_INIT | DSP_INT_DSP | DSP_INT_ARAM;
    DSP_REG16(DSP_CSR) = DSP_CR_INIT | DSP_INT_DSP_MASK;

    /* Poll DSP-to-CPU mailbox for the standard GameCube IROM ready signature (0x8071_FEED). */
    uint16_t hi = 0u;
    uint16_t lo = 0u;
    for (uint32_t spin = 0; spin < 200000u; ++spin) {
        hi = DSP_REG16(DSP_MAIL_FROM_HI);
        if ((hi & 0x8000u) != 0u) {
            lo = DSP_REG16(DSP_MAIL_FROM_LO);
            break;
        }
    }
    uint32_t mail = ((uint32_t)hi << 16) | (uint32_t)lo;
    test_check_u32(mail, 0x8071FEEDu);

    /* Reading the low mailbox word clears the top ready bit on the next poll. */
    test_check_u32((DSP_REG16(DSP_MAIL_FROM_HI) & 0x8000u) == 0u ? 1u : 0u, 1u);

    /* Cleanly re-halt DSP and verify CR_HALT reads back set. */
    DSP_REG16(DSP_CSR) = DSP_CR_HALT | DSP_CR_INIT | DSP_INT_DSP;
    test_check_u32((DSP_REG16(DSP_CSR) & DSP_CR_HALT) != 0u ? 1u : 0u, 1u);

    test_end();
}

int main(void) {
    suite_begin("bus_vi_exi_dsp");
    test_vi_beam_and_di_regs();
    test_exi_sram_and_ipl_fonts();
    test_aram_dma_inbounds_and_oob();
    test_dsp_lle_boot_handshake();
    return suite_end();
}
