/* Solution 7.2.
 *
 * ROWS(M) writes a kernel whose number of rows is a constant, and a
 * switch picks one. The compiler can then keep all sums in registers.
 * In a loop with a variable bound it cannot, because registers have no
 * index: the sums would go through memory in every step.
 *
 * The slivers of A keep their width of MR. Only the first M floats of
 * each group are read.
 *
 * Why does one row take almost as long as four on x86-64? One row has 2
 * sums, and each of them gets one FMA per step. The next step has to
 * wait for the latency of 4 cycles. Four rows have 8 sums, and two FMA
 * units need 4 cycles for those. The three extra rows fit into the time
 * in which one row would wait.
 *
 * The common wrong answer steps through A by M. That is right for a
 * sliver that was packed for M rows, and this one was not.
 */
#include "../../ch06/lanes.h"
#include "pack.h"

#if defined(__x86_64__)
enum { MR = 6, V = 2 };
#else
enum { MR = 8, V = 3 };
#endif

void kernel_rows(size_t m, size_t k, const float *a, const float *b,
                 float *c, ptrdiff_t rs);

#define ROWS(M)                                                        \
    TARGET static void rows_##M(size_t k, const float *a,              \
                                const float *b, float *c,              \
                                ptrdiff_t rs)                          \
    {                                                                  \
        vec s[M][V];                                                   \
        for (int y = 0; y < M; y++)                                    \
            for (int x = 0; x < V; x++)                                \
                s[y][x] = SET1(0.0f);                                  \
        for (size_t p = 0; p < k; p++, a += MR, b += V * LANES)        \
            for (int y = 0; y < M; y++)                                \
                for (int x = 0; x < V; x++)                            \
                    s[y][x] = FMA(s[y][x], SET1(a[y]),                 \
                                  LOAD(b + x * LANES));                \
        for (int y = 0; y < M; y++, c += rs)                           \
            for (int x = 0; x < V; x++)                                \
                STORE(c + x * LANES,                                   \
                      ADD(LOAD(c + x * LANES), s[y][x]));              \
    }
ROWS(1)
ROWS(2)
ROWS(3)
ROWS(4)
ROWS(5)
#if defined(__aarch64__)
ROWS(6)
ROWS(7)
#endif

void kernel_rows(size_t m, size_t k, const float *a, const float *b,
                 float *c, ptrdiff_t rs)
{
    switch (m) {
    case 1: rows_1(k, a, b, c, rs); break;
    case 2: rows_2(k, a, b, c, rs); break;
    case 3: rows_3(k, a, b, c, rs); break;
    case 4: rows_4(k, a, b, c, rs); break;
    case 5: rows_5(k, a, b, c, rs); break;
#if defined(__aarch64__)
    case 6: rows_6(k, a, b, c, rs); break;
    case 7: rows_7(k, a, b, c, rs); break;
#endif
    default: tn_current_kernel()->run(k, a, b, c, rs);
    }
}
