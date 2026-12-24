/* Arrays that end exactly where readable memory ends. */
#ifndef CH06_GUARD_H
#define CH06_GUARD_H

#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <unistd.h>

#ifndef MAP_ANONYMOUS
#define MAP_ANONYMOUS MAP_ANON
#endif

// ANCHOR: guard
/* Room for `most` floats, and right behind it a page that nobody may
   touch. Returns the end. An array of n floats starts at end - n. */
static inline float *guarded_end(size_t most)
{
    size_t page = (size_t)sysconf(_SC_PAGESIZE);
    size_t room = (most * sizeof(float) + page - 1) / page * page;
    char *p = mmap(NULL, room + page, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED || mprotect(p + room, page, PROT_NONE) != 0) {
        perror("guarded_end");
        exit(1);
    }
    return (float *)(void *)(p + room);
}
// ANCHOR_END: guard

#endif
