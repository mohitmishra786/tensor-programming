/* What happens before main on a Cortex-M3, and how it prints */
#include "board.h"

/* Addresses from board.ld */
extern uint32_t data_from[], data_start[], data_end[];
extern uint32_t bss_start[], bss_end[], stack_low[], stack_top[];

int main(void);

/* Semihosting: the program stops, and the debugger does the work. */
static int32_t ask_host(uint32_t what, const void *with)
{
    register uint32_t r0 __asm__("r0") = what;
    register const void *r1 __asm__("r1") = with;
    __asm__ volatile("bkpt 0xab" : "+r"(r0) : "r"(r1) : "memory");
    return (int32_t)r0;
}

void put(const char *text)
{
    ask_host(0x04, text); /* SYS_WRITE0 */
}

_Noreturn void stop(int status)
{
    /* ADP_Stopped_ApplicationExit */
    const uint32_t why[2] = { 0x20026, (uint32_t)status };
    ask_host(0x20, why); /* SYS_EXIT_EXTENDED */
    for (;;)
        ;
}

void put_number(uint32_t x)
{
    char text[11];
    int i = 10;
    text[i] = 0;
    do {
        text[--i] = (char)('0' + x % 10);
        x /= 10;
    } while (x);
    put(text + i);
}

void put_hex(uint32_t x)
{
    char text[9];
    for (int i = 0; i < 8; i++)
        text[i] = "0123456789abcdef"[x >> (28 - 4 * i) & 15];
    text[8] = 0;
    put(text);
}

#define PAINT 0x5ca1ab1eu

uint32_t stack_used(void)
{
    const uint32_t *p = stack_low;
    while (p < stack_top && *p == PAINT)
        p++;
    return (uint32_t)(stack_top - p) * 4;
}

// ANCHOR: reset
_Noreturn void reset(void)
{
    const uint32_t *from = data_from;
    for (uint32_t *p = data_start; p < data_end; p++)
        *p = *from++;
    for (uint32_t *p = bss_start; p < bss_end; p++)
        *p = 0;
    /* Paint the free part of the stack, to see later how far it came */
    uint32_t *here = __builtin_frame_address(0);
    for (uint32_t *p = stack_low; p < here - 16; p++)
        *p = PAINT;
    stop(main());
}
// ANCHOR_END: reset

static void fault(void)
{
    put("fault\n");
    stop(3);
}

// ANCHOR: vectors
/* The processor reads this table at address 0. */
struct vectors {
    void *stack;
    void (*handler[15])(void);
};

__attribute__((section(".vectors"), used))
static const struct vectors table = {
    stack_top, { reset, fault, fault, fault, fault, fault }
};
// ANCHOR_END: vectors
