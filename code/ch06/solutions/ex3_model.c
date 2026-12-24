/* Solution 6.3.
 *
 * Three things limit the loop, and the slowest one decides:
 *   the chain   latency / accumulators
 *   the FMAs    1 / fma_per_cycle
 *   the loads   2 / loads_per_cycle
 * More accumulators only help the first one. The best time is the larger
 * of the other two, and the chain reaches it when
 *   latency / accumulators <= best.
 *
 * The common wrong answer is latency * fma_per_cycle. That is right for
 * the loop of chapter 3, which loads nothing.
 */
double cycles_per_fma(int accumulators, int latency, int fma_per_cycle,
                      int loads_per_cycle);
int fewest_accumulators(int latency, int fma_per_cycle,
                        int loads_per_cycle);

static double larger(double a, double b)
{
    return a > b ? a : b;
}

double cycles_per_fma(int accumulators, int latency, int fma_per_cycle,
                      int loads_per_cycle)
{
    double best = larger(1.0 / fma_per_cycle, 2.0 / loads_per_cycle);
    return larger((double)latency / accumulators, best);
}

int fewest_accumulators(int latency, int fma_per_cycle,
                        int loads_per_cycle)
{
    int n = 1;
    double best = larger(1.0 / fma_per_cycle, 2.0 / loads_per_cycle);
    while ((double)latency / n > best)
        n++;
    return n;
}
