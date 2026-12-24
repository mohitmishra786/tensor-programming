/* The tokenizer with a vocabulary that is small enough to check by
   hand. compare.c uses the real one. */
#include "check.h"
#include "tokenizer.h"

#include <unistd.h>

enum { SPACE = 259, A, B, SPACE_A, AB, E_ACUTE, COUNT };

static void put(FILE *f, float score, const char *piece)
{
    uint32_t length = (uint32_t)strlen(piece);
    fwrite(&score, 4, 1, f);
    fwrite(&length, 4, 1, f);
    fwrite(piece, 1, length, f);
}

/* Write the vocabulary, without the last cut bytes. */
static void write_file(char *path, long cut)
{
    int32_t longest = 7;
    strcpy(path, "/tmp/tn_words_XXXXXX");
    int fd = mkstemp(path);
    FILE *f = fd < 0 ? NULL : fdopen(fd, "wb");
    if (f == NULL) {
        perror(path);
        exit(1);
    }
    fwrite(&longest, 4, 1, f);
    put(f, 0.0f, "<unk>");
    put(f, 0.0f, "\n<s>\n");
    put(f, 0.0f, "\n</s>\n");
    for (int i = 0; i < 256; i++) {
        char piece[8];
        snprintf(piece, sizeof piece, "<0x%02X>", (unsigned)i & 0xff);
        put(f, 0.0f, piece);
    }
    put(f, -9.0f, " ");
    put(f, -9.0f, "a");
    put(f, -9.0f, "b");
    put(f, -1.0f, " a");
    put(f, -2.0f, "ab");
    put(f, -9.0f, "\xc3\xa9");
    fflush(f);
    long size = ftell(f);
    if (ftruncate(fd, size - cut) != 0 || fclose(f) != 0) {
        perror(path);
        exit(1);
    }
}

static int expect(const tn_tokenizer *t, const char *text,
                  const int *want, size_t count)
{
    int token[32];
    size_t n;
    MUST(tn_encode(t, text, token, 32, &n));
    if (n == count && memcmp(token, want, n * sizeof *want) == 0)
        return 0;
    printf("FAIL \"%s\" gives", text);
    for (size_t i = 0; i < n; i++)
        printf(" %d", token[i]);
    puts("");
    return 1;
}

static int expect_piece(const tn_tokenizer *t, int before, int token,
                        const char *want)
{
    char byte[2];
    const char *got = tn_piece(t, before, token, byte);
    if (strcmp(got, want) == 0)
        return 0;
    printf("FAIL token %d after %d is \"%s\"\n", token, before, got);
    return 1;
}

int main(void)
{
    char path[32];
    tn_tokenizer t;
    write_file(path, 0);
    MUST(tn_tokenizer_load(&t, path, COUNT));
    int bad = 0;
    bad += expect(&t, "", (int[]){ 1 }, 1);
    /* " a" has a larger score than "ab" and is joined first */
    bad += expect(&t, "ab", (int[]){ 1, SPACE_A, B }, 3);
    bad += expect(&t, "bab", (int[]){ 1, SPACE, B, AB }, 4);
    /* a character of two bytes, and one that has no token */
    bad += expect(&t, "\xc3\xa9", (int[]){ 1, SPACE, E_ACUTE }, 3);
    bad += expect(&t, "\xc3\xb1",
                  (int[]){ 1, SPACE, 0xc3 + 3, 0xb1 + 3 }, 4);
    bad += expect_piece(&t, B, SPACE_A, " a");
    bad += expect_piece(&t, TN_BEGIN, SPACE_A, "a");
    bad += expect_piece(&t, B, '\n' + TN_FIRST_BYTE, "\n");
    bad += expect_piece(&t, B, COUNT, "");
    int token[4];
    size_t n;
    if (tn_encode(&t, "aaa", token, 4, &n) != TN_ERR_ARG) {
        puts("FAIL no error when the tokens may not fit");
        bad++;
    }
    tn_tokenizer_free(&t);
    if (tn_tokenizer_load(&t, path, COUNT + 1) != TN_ERR_FILE
        || tn_tokenizer_load(&t, path, COUNT - 1) != TN_ERR_FILE) {
        puts("FAIL no error for the wrong number of tokens");
        bad++;
    }
    unlink(path);
    for (long cut = 1; cut < 30; cut++) {
        write_file(path, cut);
        if (tn_tokenizer_load(&t, path, COUNT) != TN_ERR_FILE) {
            printf("FAIL no error without the last %ld bytes\n", cut);
            bad++;
        }
        unlink(path);
    }
    printf("tokenizer: %d failures\n", bad);
    return bad != 0;
}
