/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Clean-room bare-metal GameCube EXI Ch0 Dev1 UART (0x0080_0400) & test harness. */

#ifndef GCEMU_HWTESTS_GC_UART_H
#define GCEMU_HWTESTS_GC_UART_H

#include <stdint.h>
#include <stddef.h>

/* Uncached EXI Channel 0 MMIO registers (0xCC00_6800). */
#define EXI0_CSR  (*(volatile uint32_t *)0xCC006800u)
#define EXI0_CR   (*(volatile uint32_t *)0xCC00680Cu)
#define EXI0_DATA (*(volatile uint32_t *)0xCC006810u)

/* EXI0 Device 1 (IPL/RTC/SRAM/UART) select: CS = 2 << 7, CLK = 4 << 4 (16 MHz). */
#define EXI0_DEV1_CS   ((2u << 7) | (4u << 4))
/* EXI_CR: TSTART=1, DMA=0 (imm), RW=1 (write), TLEN=(len-1)<<4. */
#define EXI_CR_IMM_W(len) (1u | (1u << 2) | ((((uint32_t)(len) - 1u) & 3u) << 4))
/* EXI IPL UART write command: is_write=1 (bit 31) | (0x0080_0400 << 6). */
#define EXI_CMD_UART_WRITE 0xA0010000u

static inline void exi0_wait(void) {
    while (EXI0_CR & 1u) {
    }
}

static inline void uart_write_bytes(const char *s, size_t n) {
    EXI0_CSR = EXI0_DEV1_CS;
    EXI0_DATA = EXI_CMD_UART_WRITE;
    EXI0_CR = EXI_CR_IMM_W(4);
    exi0_wait();

    size_t i = 0;
    while (i < n) {
        size_t chunk = n - i;
        if (chunk > 4u) {
            chunk = 4u;
        }
        uint32_t word = 0u;
        for (size_t k = 0; k < chunk; ++k) {
            word |= ((uint32_t)(uint8_t)s[i + k]) << (24u - (uint32_t)k * 8u);
        }
        EXI0_DATA = word;
        EXI0_CR = EXI_CR_IMM_W(chunk);
        exi0_wait();
        i += chunk;
    }

    EXI0_CSR = 0u;
}

static inline void uart_puts(const char *s) {
    size_t n = 0;
    while (s[n] != '\0') {
        ++n;
    }
    if (n > 0u) {
        uart_write_bytes(s, n);
    }
}

static inline void uart_putc(char c) {
    uart_write_bytes(&c, 1u);
}

static inline void uart_put_hex32(uint32_t v) {
    static const char hex[] = "0123456789ABCDEF";
    char buf[10];
    buf[0] = '0';
    buf[1] = 'x';
    for (int i = 0; i < 8; ++i) {
        buf[2 + i] = hex[(v >> (28 - i * 4)) & 0xFu];
    }
    uart_write_bytes(buf, 10u);
}

static inline void uart_put_hex64(uint64_t v) {
    static const char hex[] = "0123456789ABCDEF";
    char buf[18];
    buf[0] = '0';
    buf[1] = 'x';
    for (int i = 0; i < 16; ++i) {
        buf[2 + i] = hex[(v >> (60 - i * 4)) & 0xFu];
    }
    uart_write_bytes(buf, 18u);
}

static inline void uart_put_u32(uint32_t v) {
    char buf[12];
    size_t pos = 0u;
    if (v == 0u) {
        uart_putc('0');
        return;
    }
    while (v > 0u) {
        buf[pos++] = (char)('0' + (v % 10u));
        v /= 10u;
    }
    for (size_t i = 0; i < pos / 2u; ++i) {
        char tmp = buf[i];
        buf[i] = buf[pos - 1u - i];
        buf[pos - 1u - i] = tmp;
    }
    uart_write_bytes(buf, pos);
}

static inline void uart_put_s32(int32_t v) {
    if (v < 0) {
        uart_putc('-');
        uart_put_u32((uint32_t)(-(int64_t)v));
    } else {
        uart_put_u32((uint32_t)v);
    }
}

/* Compact test framework keeping total UART lines well under EXI 64-line cap. */
typedef struct {
    const char *suite_name;
    const char *test_name;
    uint32_t tests_total;
    uint32_t tests_passed;
    uint32_t cur_checks;
    uint32_t cur_failures;
    uint32_t first_fail_case;
    uint64_t first_fail_got;
    uint64_t first_fail_exp;
    uint8_t first_fail_is64;
} HwTestSuite;

static HwTestSuite g_suite;

static inline void suite_begin(const char *name) {
    g_suite.suite_name = name;
    g_suite.test_name = "";
    g_suite.tests_total = 0u;
    g_suite.tests_passed = 0u;
    uart_puts("[hwtest] ");
    uart_puts(name);
    uart_putc('\n');
}

static inline void test_begin(const char *name) {
    g_suite.test_name = name;
    g_suite.cur_checks = 0u;
    g_suite.cur_failures = 0u;
    g_suite.first_fail_case = 0u;
    g_suite.first_fail_got = 0u;
    g_suite.first_fail_exp = 0u;
    g_suite.first_fail_is64 = 0u;
    g_suite.tests_total++;
}

static inline void test_check_u32(uint32_t got, uint32_t exp) {
    uint32_t idx = g_suite.cur_checks++;
    if (got != exp) {
        if (g_suite.cur_failures == 0u) {
            g_suite.first_fail_case = idx;
            g_suite.first_fail_got = got;
            g_suite.first_fail_exp = exp;
            g_suite.first_fail_is64 = 0u;
        }
        g_suite.cur_failures++;
    }
}

static inline void test_check_u64(uint64_t got, uint64_t exp) {
    uint32_t idx = g_suite.cur_checks++;
    if (got != exp) {
        if (g_suite.cur_failures == 0u) {
            g_suite.first_fail_case = idx;
            g_suite.first_fail_got = got;
            g_suite.first_fail_exp = exp;
            g_suite.first_fail_is64 = 1u;
        }
        g_suite.cur_failures++;
    }
}

static inline void test_end(void) {
    if (g_suite.cur_failures == 0u) {
        g_suite.tests_passed++;
        uart_puts("[PASS] ");
        uart_puts(g_suite.test_name);
        uart_puts(" (");
        uart_put_u32(g_suite.cur_checks);
        uart_puts(" checks)\n");
    } else {
        uart_puts("[FAIL] ");
        uart_puts(g_suite.test_name);
        uart_puts(" (");
        uart_put_u32(g_suite.cur_failures);
        uart_puts("/");
        uart_put_u32(g_suite.cur_checks);
        uart_puts(" failed; first #");
        uart_put_u32(g_suite.first_fail_case);
        uart_puts(" got=");
        if (g_suite.first_fail_is64) {
            uart_put_hex64(g_suite.first_fail_got);
            uart_puts(" exp=");
            uart_put_hex64(g_suite.first_fail_exp);
        } else {
            uart_put_hex32((uint32_t)g_suite.first_fail_got);
            uart_puts(" exp=");
            uart_put_hex32((uint32_t)g_suite.first_fail_exp);
        }
        uart_puts(")\n");
    }
}

static inline int suite_end(void) {
    uart_puts("[SUMMARY] ");
    if (g_suite.tests_passed == g_suite.tests_total) {
        uart_puts("PASS ");
    } else {
        uart_puts("FAIL ");
    }
    uart_put_u32(g_suite.tests_passed);
    uart_putc('/');
    uart_put_u32(g_suite.tests_total);
    uart_puts(" (");
    uart_puts(g_suite.suite_name);
    uart_puts(")\n");
    return (g_suite.tests_passed == g_suite.tests_total) ? 0 : 1;
}

#endif /* GCEMU_HWTESTS_GC_UART_H */
