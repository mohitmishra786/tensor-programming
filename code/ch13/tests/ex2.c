/* Test for exercise 13.2. A file of 256 MiB that needs no space on the
   disk, because it is empty except for three bytes. */
#include <stdio.h>
#include <stdlib.h>
#include <sys/resource.h>
#include <unistd.h>

const void *open_file(const char *path, size_t *bytes);
void close_file(const void *data, size_t bytes);

/* The most memory that this program has used, in MiB */
static long used(void)
{
    struct rusage u;
    getrusage(RUSAGE_SELF, &u);
#ifdef __APPLE__
    return u.ru_maxrss >> 20; /* bytes */
#else
    return u.ru_maxrss >> 10; /* KiB */
#endif
}

int main(void)
{
    enum { SIZE = 256 << 20 };
    static const off_t place[] = { 0, SIZE / 3, SIZE - 1 };
    char path[] = "/tmp/tn_map_XXXXXX";
    int fd = mkstemp(path), failures = 0;
    if (fd < 0 || ftruncate(fd, SIZE) != 0) {
        perror(path);
        return 1;
    }
    for (int i = 0; i < 3; i++)
        if (pwrite(fd, &"abc"[i], 1, place[i]) != 1)
            return 1;
    close(fd);
    size_t bytes = 0;
    long before = used();
    const char *data = open_file(path, &bytes);
    if (data == NULL || bytes != SIZE) {
        puts("FAIL cannot open the file");
        failures++;
    } else {
        for (int i = 0; i < 3; i++)
            if (data[place[i]] != "abc"[i]) {
                printf("FAIL wrong byte at %lld\n",
                       (long long)place[i]);
                failures++;
            }
        long more = used() - before;
        if (more > 64) {
            printf("FAIL reading three bytes took %ld MiB\n", more);
            failures++;
        }
        close_file(data, bytes);
    }
    if (open_file("/nowhere/file", &bytes) != NULL) {
        puts("FAIL no error for a missing file");
        failures++;
    }
    unlink(path);
    printf("exercise 13.2: %d failures\n", failures);
    return failures != 0;
}
