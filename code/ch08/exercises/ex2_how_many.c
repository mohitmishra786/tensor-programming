/* Exercise 8.2. How many threads for this product?
 *
 * A product needs `multiply_adds` of them, and one thread does one in
 * `ns` nanoseconds. With t threads the work takes 1/t of the time, and
 * starting the threads and waiting for them costs region[t]
 * nanoseconds. region[1] is 0. Return the t from 1 to `most` with the
 * shortest time, and the smallest such t if several are equal.
 *     make exercise CH=08 N=2
 * Then measure region[t] and ns on your machine and compare the answer
 * with the table that build/ch08/bench/small prints.
 * The starter always takes all threads.
 */
int best_threads(double multiply_adds, double ns, const double *region,
                 int most);

int best_threads(double multiply_adds, double ns, const double *region,
                 int most)
{
    (void)multiply_adds;
    (void)ns;
    (void)region;
    return most;
}
