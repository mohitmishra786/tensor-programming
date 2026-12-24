/* Exercise 13.2. Open a large file without reading it.
 *
 * Return the address of the contents of a file and store the size in
 * *bytes, or return NULL. Nobody will write to this memory.
 *     make exercise CH=13 N=2
 * The starter reads the whole file into memory. Use mmap, so that a
 * page is only read when someone looks at it.
 */
#include <stdio.h>
#include <stdlib.h>

const void *open_file(const char *path, size_t *bytes);
void close_file(const void *data, size_t bytes);

const void *open_file(const char *path, size_t *bytes)
{
    FILE *f = fopen(path, "rb");
    if (f == NULL)
        return NULL;
    void *data = NULL;
    if (fseek(f, 0, SEEK_END) == 0 && ftell(f) > 0) {
        *bytes = (size_t)ftell(f);
        rewind(f);
        data = malloc(*bytes);
        if (data != NULL && fread(data, 1, *bytes, f) != *bytes) {
            free(data);
            data = NULL;
        }
    }
    fclose(f);
    return data;
}

void close_file(const void *data, size_t bytes)
{
    (void)bytes;
    free((void *)data);
}
