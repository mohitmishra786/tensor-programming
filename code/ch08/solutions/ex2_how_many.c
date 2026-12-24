/* Solution 8.2.
 *
 * With t threads the product takes work / t + region[t]. One thread needs
 * no region. The function computes the time for every t and keeps the
 * shortest. The comparison is <, so the smaller t wins a tie.
 *
 * The common wrong answer compares one thread only with all of them. Then
 * it misses the products in the middle, for which two or three are best.
 */
int best_threads(double multiply_adds, double ns, const double *region,
                 int most);

// ANCHOR: best
int best_threads(double multiply_adds, double ns, const double *region,
                 int most)
{
    int best = 1;
    double shortest = multiply_adds * ns;
    for (int t = 2; t <= most; t++) {
        double time = multiply_adds * ns / t + region[t];
        if (time < shortest) {
            shortest = time;
            best = t;
        }
    }
    return best;
}
// ANCHOR_END: best
