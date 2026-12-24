/* The score of a turned query and a turned key depends only on how far
   apart the two positions are. */
#include "random_layer.h"
#include "vec.h"

int main(void)
{
    enum { SIZE = 48 };
    static const size_t pair[][2] = { { 3, 3 },     { 200, 200 },
                                      { 5, 3 },     { 102, 100 },
                                      { 250, 248 }, { 40, 3 },
                                      { 240, 203 } };
    tn_state s;
    MUST(tn_state_create(&s, &stories));
    tn_tensor r = random_matrix(2, SIZE, 1.0f, 1);
    puts("query at   key at   distance    score");
    for (size_t i = 0; i < sizeof pair / sizeof pair[0]; i++) {
        float q[SIZE], k[SIZE];
        memcpy(q, tn_at(&r, 0, 0), sizeof q);
        memcpy(k, tn_at(&r, 1, 0), sizeof k);
        tn_rotate(q, tn_at(&s.turns, pair[i][0], 0), SIZE);
        tn_rotate(k, tn_at(&s.turns, pair[i][1], 0), SIZE);
        printf("%8zu %8zu %10zu %8.3f\n", pair[i][0], pair[i][1],
               pair[i][0] - pair[i][1],
               (double)tn_dot(q, k, SIZE));
    }
    tn_free(&r);
    tn_state_free(&s);
    return 0;
}
