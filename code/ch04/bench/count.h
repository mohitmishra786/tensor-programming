/* The macros that start and stop Cachegrind. */
#ifndef CH04_COUNT_H
#define CH04_COUNT_H

#if defined(__has_include)
#if __has_include(<valgrind/cachegrind.h>)
#include <valgrind/cachegrind.h>
#endif
#endif
#ifndef CACHEGRIND_START_INSTRUMENTATION
#ifdef NEED_CACHEGRIND
#error "valgrind/cachegrind.h is missing or older than Valgrind 3.22"
#endif
#define CACHEGRIND_START_INSTRUMENTATION ((void)0)
#define CACHEGRIND_STOP_INSTRUMENTATION ((void)0)
#endif

#endif
