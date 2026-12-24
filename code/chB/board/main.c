/* The network on the board. It fails if one bit differs from the
   result on the computer that built it. */
#include "../arena.h"
#include "../small.h"
#include "board.h"
#include "weights.h"

// ANCHOR: main
static _Alignas(8) unsigned char memory[80];

int main(void)
{
    arena a = { memory, sizeof memory, 0, 0 };
    int16_t *h = arena_take(&a, SMALL_HIDDEN * sizeof *h);
    int32_t *y = arena_take(&a, SMALL_CLASSES * sizeof *y);
    if (!h || !y)
        return 1;
    uint32_t right = 0, sum = 2166136261u;
    for (int i = 0; i < POINTS; i++) {
        right += small_run(&network, points[i], h, y) == labels[i];
        sum = small_sum(sum, y);
    }
    // ANCHOR_END: main
    put("points       ");
    put_number(POINTS);
    put("\nright        ");
    put_number(right);
    put("\nchecksum     ");
    put_hex(sum);
    put("\non the host  ");
    put_hex(host_sum);
    put("\narena        ");
    put_number((uint32_t)a.most);
    put(" bytes\nstack        ");
    put_number(stack_used());
    put(" bytes\n");
    return sum != host_sum || right != HOST_RIGHT;
}
