/* Solution 7.1.
 *
 * One step has mr * v FMAs. Three things can take longer than the FMA
 * units themselves:
 *   the loads   (mr + v) / loads_per_cycle
 *   the chain   latency, because each sum gets one FMA in every step
 * and the longest of the three decides.
 *
 * With AVX2, a latency of 4, two FMAs and two loads per cycle:
 *   4 x 16   8 FMAs, 4 cycles, 6 loads in 3 cycles     100%
 *   8 x 8    8 FMAs, 4 cycles, 9 loads in 4.5 cycles    89%
 * Both have just 8 sums, as many as the latency needs. Nothing may be
 * late then, and in practice something always is. The 6 x 16 kernel has
 * 12 sums and so 2 cycles in reserve.
 *
 * The common wrong answer forgets the chain. A 4 x 8 kernel with AVX2
 * has room for all its registers, and it cannot pass 50%.
 */
int registers(int mr, int v);
double fraction(int mr, int v, int available, int latency,
                int fma_per_cycle, int loads_per_cycle);

int registers(int mr, int v)
{
    return mr * v + v + 1;
}

double fraction(int mr, int v, int available, int latency,
                int fma_per_cycle, int loads_per_cycle)
{
    if (registers(mr, v) > available)
        return 0.0;
    double units = (double)(mr * v) / fma_per_cycle;
    double cycles = units;
    double loads = (double)(mr + v) / loads_per_cycle;
    if (loads > cycles)
        cycles = loads;
    if (latency > cycles)
        cycles = latency;
    return units / cycles;
}
