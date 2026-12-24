/* One product of the library with four threads, for ThreadSanitizer. */
#include "../team.h"
#include "check.h"
#include "matmul.h"

int main(void)
{
    tn_tensor a, b, c;
    tn_workspace work = { .threads = 4 };
    MUST(tn_create(&a, TN_F32, 2, (size_t[]){ 200, 200 }));
    MUST(tn_create(&b, TN_F32, 2, (size_t[]){ 200, 200 }));
    MUST(tn_create(&c, TN_F32, 2, (size_t[]){ 200, 200 }));
    MUST(tn_random(&a, 1));
    MUST(tn_random(&b, 2));
    MUST(tn_fill(&c, 0.0f));
    MUST(tn_matmul(&c, &a, &b, &work));
    printf("%.3f\n", (double)*tn_at(&c, 0, 0));
    tn_workspace_free(&work);
    tn_free(&a);
    tn_free(&b);
    tn_free(&c);
    return 0;
}
