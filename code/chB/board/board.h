/* The little that a program without an operating system needs */
#ifndef CHB_BOARD_H
#define CHB_BOARD_H

#include <stdint.h>

/* Text goes to the debugger, or to QEMU. */
void put(const char *text);
void put_number(uint32_t x);
void put_hex(uint32_t x);
_Noreturn void stop(int status);
/* The most stack that was in use until now, in bytes */
uint32_t stack_used(void);

#endif
