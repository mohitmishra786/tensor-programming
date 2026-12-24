/* A matrix type with two sizes and no strides, and what it cannot do. */
#include <stdio.h>

// ANCHOR: type
struct matrix {
    float *data;
    int rows, cols;
};

/* Element (i, j) is number i * cols + j in the buffer. */
static float get(struct matrix m, int i, int j)
{
    return m.data[i * m.cols + j];
}
// ANCHOR_END: type

static void print(const char *name, struct matrix m)
{
    printf("%s:\n", name);
    for (int i = 0; i < m.rows; i++) {
        for (int j = 0; j < m.cols; j++)
            printf("%5g", get(m, i, j));
        putchar('\n');
    }
}

int main(void)
{
    float buffer[12];
    for (int i = 0; i < 12; i++)
        buffer[i] = (float)i;
    // ANCHOR: use
    struct matrix a = { buffer, 3, 4 };
    struct matrix rows = { buffer + 4, 2, 4 };   /* rows 1 and 2 */
    struct matrix corner = { buffer + 5, 2, 2 }; /* 5 6 over 9 10 */
    // ANCHOR_END: use
    print("a", a);
    putchar('\n');
    print("rows 1 and 2", rows);
    putchar('\n');
    print("a corner", corner);
    return 0;
}
