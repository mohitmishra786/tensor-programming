/* Test for exercise 12.1. */
#include "transformer.h"

#include <stdio.h>

size_t cache_bytes(const tn_config *c, size_t number_size);

int main(void)
{
    /* dim, hidden, layers, heads, kv_heads, vocab, context */
    static const struct {
        const char *name;
        tn_config c;
        size_t number, bytes;
    } model[] = {
        { "stories15M, f32", { 288, 768, 6, 6, 6, 32000, 256 }, 4,
          3538944 },
        { "Llama 2 7B, f16", { 4096, 11008, 32, 32, 32, 32000, 4096 },
          2, 2147483648u },
        { "Llama 3 8B, f16", { 4096, 14336, 32, 32, 8, 128256, 8192 },
          2, 1073741824 },
        { "too large", { 1024, 1, 1024, 1, 1, 1, SIZE_MAX / 1024 }, 4,
          0 },
    };
    int failures = 0;
    for (size_t i = 0; i < sizeof model / sizeof model[0]; i++) {
        size_t got = cache_bytes(&model[i].c, model[i].number);
        if (got != model[i].bytes) {
            printf("FAIL %s: got %zu, expected %zu\n", model[i].name,
                   got, model[i].bytes);
            failures++;
        }
    }
    printf("exercise 12.1: %d failures\n", failures);
    return failures != 0;
}
