#include "tokenizer.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* The whole file, with one more byte behind it */
static char *read_all(const char *path, size_t *size)
{
    FILE *f = fopen(path, "rb");
    long end = -1;
    char *data = NULL;
    if (f != NULL && fseek(f, 0, SEEK_END) == 0)
        end = ftell(f);
    if (end >= 0 && fseek(f, 0, SEEK_SET) == 0)
        data = malloc((size_t)end + 1);
    if (data != NULL && fread(data, 1, (size_t)end, f) != (size_t)end) {
        free(data);
        data = NULL;
    }
    if (f != NULL)
        fclose(f);
    *size = data == NULL ? 0 : (size_t)end;
    return data;
}

// ANCHOR: split
/* Each token is stored as a score, a length and its bytes. The first
   byte of a score becomes the 0 that ends the piece before it. */
static tn_status split(tn_tokenizer *t, size_t size)
{
    size_t at = 4; /* the file starts with the longest length */
    for (size_t i = 0; i < t->count; i++) {
        uint32_t length;
        if (size - at < 8)
            return TN_ERR_FILE;
        memcpy(&t->score[i], t->file + at, 4);
        memcpy(&length, t->file + at + 4, 4);
        t->file[at] = '\0';
        at += 8;
        if (length > size - at)
            return TN_ERR_FILE;
        t->piece[i] = t->file + at;
        t->longest = length > t->longest ? length : t->longest;
        at += length;
    }
    t->file[at] = '\0';
    return at == size ? TN_OK : TN_ERR_FILE;
}
// ANCHOR_END: split

/* qsort has no argument for the pieces, so sort pairs. */
typedef struct {
    const char *text;
    int token;
} entry;

static int compare(const void *x, const void *y)
{
    return strcmp(((const entry *)x)->text, ((const entry *)y)->text);
}

static tn_status sort_pieces(tn_tokenizer *t)
{
    entry *all = malloc(t->count * sizeof *all);
    if (all == NULL)
        return TN_ERR_MEMORY;
    for (size_t i = 0; i < t->count; i++)
        all[i] = (entry){ t->piece[i], (int)i };
    qsort(all, t->count, sizeof *all, compare);
    for (size_t i = 0; i < t->count; i++)
        t->sorted[i] = all[i].token;
    free(all);
    return TN_OK;
}

/* The token with this text, or -1 */
static int find(const tn_tokenizer *t, const char *text)
{
    size_t low = 0, high = t->count;
    while (low < high) {
        size_t middle = low + (high - low) / 2;
        int token = t->sorted[middle];
        int order = strcmp(text, t->piece[token]);
        if (order == 0)
            return token;
        if (order < 0)
            high = middle;
        else
            low = middle + 1;
    }
    return -1;
}

tn_status tn_tokenizer_load(tn_tokenizer *t, const char *path,
                            size_t count)
{
    size_t size;
    if (t == NULL || path == NULL || count < TN_FIRST_BYTE + 256
        || count > INT32_MAX)
        return TN_ERR_ARG;
    tn_tokenizer r = { .count = count };
    r.file = read_all(path, &size);
    if (r.file == NULL)
        return TN_ERR_FILE;
    r.piece = malloc(count * sizeof *r.piece);
    r.score = malloc(count * sizeof *r.score);
    r.sorted = malloc(count * sizeof *r.sorted);
    tn_status e = TN_ERR_MEMORY;
    if (r.piece != NULL && r.score != NULL && r.sorted != NULL)
        e = size < 4 ? TN_ERR_FILE : split(&r, size);
    if (e == TN_OK)
        e = sort_pieces(&r);
    if (e == TN_OK && find(&r, " ") < 0)
        e = TN_ERR_FILE;
    if (e != TN_OK) {
        tn_tokenizer_free(&r);
        return e;
    }
    *t = r;
    return TN_OK;
}

void tn_tokenizer_free(tn_tokenizer *t)
{
    free(t->file);
    free(t->piece);
    free(t->score);
    free(t->sorted);
    memset(t, 0, sizeof *t);
}

// ANCHOR: pair
/* Find the two neighbours whose joined piece has the largest score.
   Return its token, or -1 if no pair forms a piece. */
static int best_pair(const tn_tokenizer *t, const int *token, size_t n,
                     char *both, size_t room, size_t *at)
{
    int best = -1;
    for (size_t i = 0; i + 1 < n; i++) {
        snprintf(both, room, "%s%s", t->piece[token[i]],
                 t->piece[token[i + 1]]);
        int found = find(t, both);
        if (found >= 0
            && (best < 0 || t->score[found] > t->score[best])) {
            best = found;
            *at = i;
        }
    }
    return best;
}
// ANCHOR_END: pair

// ANCHOR: merge
static tn_status merge(const tn_tokenizer *t, int *token, size_t *n)
{
    size_t room = 2 * t->longest + 1, at = 0;
    char *both = malloc(room);
    if (both == NULL)
        return TN_ERR_MEMORY;
    int best;
    while ((best = best_pair(t, token, *n, both, room, &at)) >= 0) {
        token[at] = best;
        *n -= 1;
        memmove(token + at + 1, token + at + 2,
                (*n - at - 1) * sizeof *token);
    }
    free(both);
    return TN_OK;
}
// ANCHOR_END: merge

// ANCHOR: encode
tn_status tn_encode(const tn_tokenizer *t, const char *text, int *token,
                    size_t max, size_t *n)
{
    if (t == NULL || text == NULL || token == NULL || n == NULL
        || max < 2 || strlen(text) > max - 2)
        return TN_ERR_ARG;
    size_t count = 0;
    token[count++] = TN_BEGIN;
    if (*text != '\0')
        token[count++] = find(t, " ");
    while (*text != '\0') {
        char letter[5] = { 0 }; /* one character of UTF-8 */
        size_t bytes = 0;
        do
            letter[bytes++] = *text++;
        while (bytes < 4 && ((unsigned char)*text & 0xc0) == 0x80);
        int found = find(t, letter);
        if (found >= 0)
            token[count++] = found;
        for (size_t i = 0; found < 0 && i < bytes; i++)
            token[count++] = (unsigned char)letter[i] + TN_FIRST_BYTE;
    }
    *n = count;
    return merge(t, token, n);
}
// ANCHOR_END: encode

const char *tn_piece(const tn_tokenizer *t, int before, int token,
                     char byte[2])
{
    if (token < 0 || (size_t)token >= t->count)
        return "";
    if (token >= TN_FIRST_BYTE && token < TN_FIRST_BYTE + 256) {
        byte[0] = (char)(token - TN_FIRST_BYTE);
        byte[1] = '\0';
        return byte;
    }
    const char *text = t->piece[token];
    return before == TN_BEGIN && text[0] == ' ' ? text + 1 : text;
}
