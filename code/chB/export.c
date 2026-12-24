/* Print the weights and 300 points as C source for the board. */
#include "check.h"
#include "trained.h"

#define LIST(format, type, array)                                     \
    do {                                                              \
        const type *p_ = (const type *)(array);                       \
        for (size_t i_ = 0; i_ < sizeof(array) / sizeof *p_; i_++)    \
            printf(format ",%s", p_[i_], i_ % 8 == 7 ? "\n" : " ");   \
    } while (0)

int main(void)
{
    static small_net s;
    static int label[POINTS];
    static int16_t point[POINTS][SMALL_IN];
    int16_t h[SMALL_HIDDEN];
    int32_t y[SMALL_CLASSES];
    uint32_t sum = 2166136261u;
    int right = 0;
    tn_tensor x;
    net n = trained_net();
    small_from(&s, &n);
    MUST(tn_create(&x, TN_F32, 2, (size_t[]){ POINTS, SMALL_IN }));
    new_points(&x, label);
    for (size_t i = 0; i < POINTS; i++) {
        for (size_t k = 0; k < SMALL_IN; k++)
            point[i][k] = to_q11((double)*tn_at(&x, i, k));
        right += small_run(&s, point[i], h, y) == label[i];
        sum = small_sum(sum, y);
    }
    puts("/* Written by code/chB/export.c */");
    puts("static const small_net network = {\n.w1 = {");
    for (int i = 0; i < SMALL_HIDDEN; i++)
        printf("{ %d, %d },\n", s.w1[i][0], s.w1[i][1]);
    puts("},\n.w2 = {");
    for (int c = 0; c < SMALL_CLASSES; c++) {
        puts("{");
        LIST("%d", int8_t, s.w2[c]);
        puts("},");
    }
    puts("},\n.b1 = {");
    LIST("%d", int32_t, s.b1);
    puts("},\n.b2 = {");
    LIST("%d", int32_t, s.b2);
    puts("},\n.silu = {");
    LIST("%d", int16_t, s.silu);
    printf("},\n.to_z = { %d, %d }\n};\n", s.to_z.m, s.to_z.shift);
    puts("static const float float_w1[] = {");
    for (size_t i = 0; i < tn_count(&n.w1); i++)
        printf("%af,\n", (double)tn_f32(&n.w1)[i]);
    puts("};\nstatic const float float_b1[] = {");
    for (size_t i = 0; i < tn_count(&n.b1); i++)
        printf("%af,\n", (double)tn_f32(&n.b1)[i]);
    puts("};\nstatic const float float_w2[] = {");
    for (size_t i = 0; i < tn_count(&n.w2); i++)
        printf("%af,\n", (double)tn_f32(&n.w2)[i]);
    puts("};\nstatic const float float_b2[] = {");
    for (size_t i = 0; i < tn_count(&n.b2); i++)
        printf("%af,\n", (double)tn_f32(&n.b2)[i]);
    puts("};\nstatic const int16_t points[][SMALL_IN] = {");
    for (size_t i = 0; i < POINTS; i++)
        printf("{ %d, %d },\n", point[i][0], point[i][1]);
    puts("};\nstatic const int8_t labels[] = {");
    LIST("%d", int, label);
    printf("};\nenum { POINTS = %d, HOST_RIGHT = %d };\n", POINTS,
           right);
    printf("static const uint32_t host_sum = 0x%08xu;\n",
           (unsigned)sum);
    tn_free(&x);
    net_free(&n);
    return 0;
}
