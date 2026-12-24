#include "amx.h"

// ANCHOR: group
void amx_group(int8_t *dst, const int8_t *b, size_t rs, size_t k,
               size_t n)
{
    for (size_t p = 0; p < k; p += 4)
        for (size_t j = 0; j < 16; j++)
            for (size_t q = 0; q < 4; q++)
                *dst++ = j < n ? b[(p + q) * rs + j] : 0;
}
// ANCHOR_END: group

#if defined(__x86_64__) && defined(__linux__)
#include <cpuid.h>
#include <immintrin.h>
#include <sys/syscall.h>
#include <unistd.h>

#define AMX __attribute__((target("amx-tile,amx-int8")))

// ANCHOR: start
AMX static void configure(void)
{
    struct {
        uint8_t palette, start_row, reserved[14];
        uint16_t bytes[16]; /* in a row of each tile */
        uint8_t rows[16];
    } config = { .palette = 1 };
    for (int t = 0; t < 8; t++) {
        config.bytes[t] = 64;
        config.rows[t] = 16;
    }
    _tile_loadconfig(&config);
}

int amx_start(void)
{
    unsigned a, b, c, d;
    if (!__get_cpuid_count(7, 0, &a, &b, &c, &d))
        return 0;
    if (!(d >> 24 & 1) || !(d >> 25 & 1)) /* AMX-TILE, AMX-INT8 */
        return 0;
    /* ARCH_REQ_XCOMP_PERM for the tile registers, number 18 */
    if (syscall(SYS_arch_prctl, 0x1023, 18) != 0)
        return 0;
    configure();
    return 1;
}
// ANCHOR_END: start

AMX void amx_stop(void)
{
    _tile_release();
}

// ANCHOR: kernel
AMX void amx_kernel(size_t k, const int8_t *a, size_t row,
                    const int8_t *b, int32_t *c)
{
    const int8_t *a2 = a + 16 * row, *b2 = b + 16 * k;
    _tile_loadd(0, c, 128);
    _tile_loadd(1, c + 16, 128);
    _tile_loadd(2, c + 16 * 32, 128);
    _tile_loadd(3, c + 16 * 32 + 16, 128);
    for (size_t p = 0; p < k; p += 64) {
        _tile_loadd(4, a + p, row);  /* 16 rows of 64 columns */
        _tile_loadd(5, a2 + p, row);
        _tile_loadd(6, b + 16 * p, 64);
        _tile_loadd(7, b2 + 16 * p, 64);
        _tile_dpbssd(0, 4, 6);
        _tile_dpbssd(1, 4, 7);
        _tile_dpbssd(2, 5, 6);
        _tile_dpbssd(3, 5, 7);
    }
    _tile_stored(0, c, 128);
    _tile_stored(1, c + 16, 128);
    _tile_stored(2, c + 16 * 32, 128);
    _tile_stored(3, c + 16 * 32 + 16, 128);
}
// ANCHOR_END: kernel

AMX void amx_peak(size_t steps)
{
    _tile_zero(0); _tile_zero(1); _tile_zero(2); _tile_zero(3);
    _tile_zero(4); _tile_zero(5); _tile_zero(6); _tile_zero(7);
    for (size_t i = 0; i < steps; i++) {
        _tile_dpbssd(0, 4, 6);
        _tile_dpbssd(1, 4, 7);
        _tile_dpbssd(2, 5, 6);
        _tile_dpbssd(3, 5, 7);
    }
}
#else
int amx_start(void) { return 0; }
void amx_stop(void) { }
void amx_peak(size_t steps) { (void)steps; }
void amx_kernel(size_t k, const int8_t *a, size_t row, const int8_t *b,
                int32_t *c)
{
    (void)k, (void)a, (void)row, (void)b, (void)c;
}
#endif
