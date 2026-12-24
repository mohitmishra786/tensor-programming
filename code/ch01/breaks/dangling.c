/* Three ways to misuse a view. Usage: dangling view | copy | write */
#include "check.h"

// ANCHOR: view
/* Returns a view of a matrix that it has already released. */
static tn_tensor first_row(void)
{
    tn_tensor m, row;
    MUST(tn_create(&m, TN_F32, 2, (size_t[]){ 3, 4 }));
    MUST(tn_fill(&m, 1.0f));
    MUST(tn_slice(&row, &m, 0, 0, 1, 1));
    tn_free(&m);
    return row;
}
// ANCHOR_END: view

// ANCHOR: copy
/* Assigns one struct to another. Both now claim to own the buffer. */
static void free_twice(void)
{
    tn_tensor a;
    MUST(tn_create(&a, TN_F32, 2, (size_t[]){ 3, 4 }));
    tn_tensor b = a;
    tn_free(&a);
    tn_free(&b);
}
// ANCHOR_END: copy

int main(int argc, char **argv)
{
    const char *mode = argc > 1 ? argv[1] : "write";
    if (strcmp(mode, "view") == 0) {
        tn_tensor row = first_row();
        tn_print(&row);
    } else if (strcmp(mode, "copy") == 0) {
        free_twice();
    } else {
        // ANCHOR: write
        tn_tensor a, column;
        MUST(tn_create(&a, TN_F32, 2, (size_t[]){ 3, 4 }));
        MUST(tn_fill(&a, 1.0f));
        MUST(tn_slice(&column, &a, 1, 2, 1, 1));
        MUST(tn_fill(&column, 7.0f)); /* changes a */
        tn_print(&a);
        tn_free(&a);
        // ANCHOR_END: write
    }
    return 0;
}
