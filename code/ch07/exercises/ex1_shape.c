/* Exercise 7.1. What a shape can reach.
 *
 * A kernel updates a tile of mr rows and v vectors. In each step it
 * loads the v vectors of B, loads and broadcasts one element of A for
 * each row, and does one FMA for each vector of C.
 *
 * registers(mr, v) returns how many vector registers that takes, with
 * one register for the broadcast value.
 * fraction(...) returns the largest possible fraction of the peak, from
 * 0 to 1. It returns 0 if the kernel does not fit into `available`
 * registers.
 *     make exercise CH=07 N=1
 * The starter only looks at the registers of C.
 */
int registers(int mr, int v);
double fraction(int mr, int v, int available, int latency,
                int fma_per_cycle, int loads_per_cycle);

int registers(int mr, int v)
{
    return mr * v;
}

double fraction(int mr, int v, int available, int latency,
                int fma_per_cycle, int loads_per_cycle)
{
    (void)latency, (void)fma_per_cycle, (void)loads_per_cycle;
    return registers(mr, v) <= available ? 1.0 : 0.0;
}
