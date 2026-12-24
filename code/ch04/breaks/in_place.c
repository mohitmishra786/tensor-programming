/* The result goes into the matrix that is still being read. */
#include <stdio.h>

// ANCHOR: in_place
static void add_product_ijk(float c[2][2], float a[2][2], float b[2][2])
{
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++)
            for (int p = 0; p < 2; p++)
                c[i][j] += a[i][p] * b[p][j];
}
// ANCHOR_END: in_place

static void add_product_ikj(float c[2][2], float a[2][2], float b[2][2])
{
    for (int i = 0; i < 2; i++)
        for (int p = 0; p < 2; p++)
            for (int j = 0; j < 2; j++)
                c[i][j] += a[i][p] * b[p][j];
}

static void show(const char *name, float c[2][2])
{
    printf("%-14s %2g %2g   %2g %2g\n", name, c[0][0], c[0][1], c[1][0],
           c[1][1]);
}

int main(void)
{
    float b[2][2] = { { 0, 1 }, { 1, 0 } };
    float a[2][2] = { { 1, 2 }, { 3, 4 } };
    float c[2][2] = { { 1, 2 }, { 3, 4 } };
    add_product_ijk(c, a, b);
    show("A and C apart", c);
    float x[2][2] = { { 1, 2 }, { 3, 4 } };
    add_product_ijk(x, x, b);
    show("C is A, ijk", x);
    float y[2][2] = { { 1, 2 }, { 3, 4 } };
    add_product_ikj(y, y, b);
    show("C is A, ikj", y);
    return 0;
}
