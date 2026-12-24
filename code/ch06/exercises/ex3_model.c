/* Exercise 6.3. How many accumulators?
 *
 * A dot product needs two loads and one FMA for each vector. The core
 * can start `fma_per_cycle` FMAs and `loads_per_cycle` loads in a cycle.
 * An FMA passes its sum on after `latency` cycles.
 *
 * cycles_per_fma returns the time per vector, in cycles, for a given
 * number of accumulators, when all data is in L1.
 * fewest_accumulators returns the smallest number that reaches the best
 * time.
 *     make exercise CH=06 N=3
 * The starter forgets that data has to be loaded.
 */
double cycles_per_fma(int accumulators, int latency, int fma_per_cycle,
                      int loads_per_cycle);
int fewest_accumulators(int latency, int fma_per_cycle,
                        int loads_per_cycle);

double cycles_per_fma(int accumulators, int latency, int fma_per_cycle,
                      int loads_per_cycle)
{
    (void)loads_per_cycle;
    double chain = (double)latency / accumulators;
    double units = 1.0 / fma_per_cycle;
    return chain > units ? chain : units;
}

int fewest_accumulators(int latency, int fma_per_cycle,
                        int loads_per_cycle)
{
    (void)loads_per_cycle;
    return latency * fma_per_cycle;
}
