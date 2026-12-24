/* Intel AMX: eight tile registers with 16 rows of 64 bytes */
#ifndef CHA_AMX_H
#define CHA_AMX_H

#include <stddef.h>
#include <stdint.h>

/* Returns 1 if this machine has the instructions and Linux lets this
   program use them. Every thread has to call it. */
int amx_start(void);
void amx_stop(void);

/* Copy k x n numbers, n at most 16, into groups of four from the same
   column. k is a multiple of 4. */
void amx_group(int8_t *dst, const int8_t *b, size_t rs, size_t k,
               size_t n);

/* c += a * b for 32 rows and 32 columns of int32. k is a multiple of
   64. a has rows of `row` bytes. b has two groups of 16 columns, each from
   amx_group. */
void amx_kernel(size_t k, const int8_t *a, size_t row, const int8_t *b,
                int32_t *c);

/* Four products of tiles, `steps` times, without any memory */
void amx_peak(size_t steps);

#endif
