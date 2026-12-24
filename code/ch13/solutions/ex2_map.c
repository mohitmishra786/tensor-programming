/* Solution 13.2.
 *
 * mmap puts the file into the address space of the program. The kernel
 * reads a page when the program touches it for the first time. The
 * pages stay in the cache of the kernel, so a second program that opens
 * the same file shares them, and starts without waiting for the disk.
 *
 * The mapping survives close, so the descriptor is not needed later.
 * The common wrong answer compares the result with NULL. mmap reports
 * an error with MAP_FAILED, which is (void *)-1.
 */
#include <fcntl.h>
#include <stddef.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

const void *open_file(const char *path, size_t *bytes);
void close_file(const void *data, size_t bytes);

// ANCHOR: solution
const void *open_file(const char *path, size_t *bytes)
{
    struct stat info;
    void *data = MAP_FAILED;
    int fd = open(path, O_RDONLY);
    if (fd < 0)
        return NULL;
    if (fstat(fd, &info) == 0 && info.st_size > 0) {
        *bytes = (size_t)info.st_size;
        data = mmap(NULL, *bytes, PROT_READ, MAP_PRIVATE, fd, 0);
    }
    close(fd);
    return data == MAP_FAILED ? NULL : data;
}

void close_file(const void *data, size_t bytes)
{
    munmap((void *)data, bytes);
}
// ANCHOR_END: solution
