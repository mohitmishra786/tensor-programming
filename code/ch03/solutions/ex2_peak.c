/* Solution 3.2.
 *
 * Every cycle starts `fma_units` instructions, each with `lanes`
 * multiplications and as many additions.
 *
 * An accumulator is busy for `latency` cycles after each FMA. In that
 * time the units could start latency * fma_units others, and each one
 * needs an accumulator of its own.
 *
 * The common wrong answer to the second question is `latency`. That
 * fills one unit and leaves the others idle.
 */
double peak_gflops(double ghz, int fma_units, int lanes);
int chains_needed(int latency, int fma_units);

double peak_gflops(double ghz, int fma_units, int lanes)
{
    return ghz * fma_units * lanes * 2;
}

int chains_needed(int latency, int fma_units)
{
    return latency * fma_units;
}
