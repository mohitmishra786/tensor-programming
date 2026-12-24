/* Two loops that must not change places. */
#include <stdio.h>

enum { M = 3, N = 5 };

static void show(const char *name, int x[M][N])
{
    puts(name);
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++)
            printf("%3d", x[i][j]);
        puts("");
    }
}

int main(void)
{
    int x[M][N], y[M][N];
    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++)
            x[i][j] = y[i][j] = 1;
    // ANCHOR: no_swap
    for (int i = 1; i < M; i++)
        for (int j = 0; j < N - 1; j++)
            x[i][j] += x[i - 1][j + 1];
    // ANCHOR_END: no_swap
    for (int j = 0; j < N - 1; j++)
        for (int i = 1; i < M; i++)
            y[i][j] += y[i - 1][j + 1];
    show("rows first", x);
    puts("");
    show("columns first", y);
    return 0;
}
