/* Test for exercise 5.3. The matrix ends exactly where a page without
   read permission begins, so one float too many stops the program. */
#include <signal.h>
#include <sys/mman.h>
#include <unistd.h>

#include "check.h"
#include "pack.h"

void pack_b_fast(float *dst, const float *b, ptrdiff_t rs, size_t k,
                 size_t n);

static void on_fault(int sig)
{
    static const char text[] = "FAIL read past the end of B\n";
    (void)sig;
    /* printf is not allowed in a signal handler */
    _exit(write(1, text, sizeof text - 1) > 0 ? 1 : 2);
}

int main(void)
{
    enum { K = 3, MAX = 24 };
    size_t page = (size_t)sysconf(_SC_PAGESIZE);
    char *map = mmap(NULL, 2 * page, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANON, -1, 0);
    if (map == MAP_FAILED || mprotect(map + page, page, PROT_NONE) != 0) {
        puts("cannot set up the guard page");
        return 2;
    }
    signal(SIGSEGV, on_fault);
    signal(SIGBUS, on_fault);
    int failures = 0;
    for (size_t n = 1; n <= MAX; n++) {
        float *b = (float *)(void *)(map + page) - K * n;
        float want[K * MAX], got[K * MAX];
        for (size_t i = 0; i < K * n; i++)
            b[i] = (float)(i + 1);
        printf("n = %zu\n", n);
        fflush(stdout);
        tn_pack_b(want, b, (ptrdiff_t)n, K, n, TN_NR);
        pack_b_fast(got, b, (ptrdiff_t)n, K, n);
        size_t size = K * ((n + TN_NR - 1) / TN_NR * TN_NR);
        if (memcmp(want, got, size * sizeof(float)) != 0) {
            puts("FAIL wrong values");
            failures++;
        }
    }
    munmap(map, 2 * page);
    printf("exercise 5.3: %d failures\n", failures);
    return failures != 0;
}
