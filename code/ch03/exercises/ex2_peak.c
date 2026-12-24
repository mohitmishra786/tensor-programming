/* Exercise 3.2. The peak of a processor.
 *
 * peak_gflops returns the largest number of float operations that one
 * core can do, in billions per second. The core runs at `ghz`, it can
 * start `fma_units` fused multiply-adds per cycle, and each works on
 * `lanes` floats. A fused multiply-add counts as two operations.
 *
 * chains_needed returns how many independent accumulators a loop needs
 * to reach the peak, if the result of an FMA is ready after `latency`
 * cycles.
 *     make exercise CH=03 N=2
 * Then look up your own CPU, compute its peak, and compare it with
 *     make ch03 && build/ch03/bench/peak
 * Both functions below forget something.
 */
double peak_gflops(double ghz, int fma_units, int lanes);
int chains_needed(int latency, int fma_units);

double peak_gflops(double ghz, int fma_units, int lanes)
{
    return ghz * fma_units * lanes;
}

int chains_needed(int latency, int fma_units)
{
    (void)fma_units;
    return latency;
}
