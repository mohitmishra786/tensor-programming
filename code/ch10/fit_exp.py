"""Find the coefficients of the polynomial in code/common/vexp.h.

exp(r) is close to 1 + r + r^2 * (c2 + c3 r + ... ) for |r| <= ln(2)/2. The
exchange algorithm of Remez finds the c with the smallest largest relative
error. Prints the error next to that of the Taylor series.
"""
import math
import struct

HALF = math.log(2) / 2


def solve(rows):
    """Gauss elimination. Each row is a list of coefficients and the right side."""
    n = len(rows)
    for i in range(n):
        p = max(range(i, n), key=lambda k: abs(rows[k][i]))
        rows[i], rows[p] = rows[p], rows[i]
        for k in range(n):
            if k != i:
                f = rows[k][i] / rows[i][i]
                rows[k] = [x - f * y for x, y in zip(rows[k], rows[i])]
    return [rows[i][n] / rows[i][i] for i in range(n)]


def error(c, r):
    """Relative error of 1 + r + r^2 * (c[0] + c[1] r + ...)."""
    q = 0.0
    for x in reversed(c):
        q = q * r + x
    return (1 + r + r * r * q) / math.exp(r) - 1


def largest(c, steps=4000):
    return max(abs(error(c, HALF * (2 * i / steps - 1))) for i in range(steps + 1))


def remez(count):
    """`count` coefficients, for a polynomial of degree count + 1."""
    # r = 0 is exact by construction, so half of the points lie on each side
    points = [HALF * -math.cos(math.pi * i / count) for i in range(count + 1)]
    grid = [HALF * (2 * i / 20000 - 1) for i in range(20001)]
    c = []
    for _ in range(30):
        rows = []
        for i, r in enumerate(points):
            e = math.exp(r)
            rows.append([r ** (2 + k) / e for k in range(count)] + [(-1.0) ** i, 1 - (1 + r) / e])
        c = solve(rows)[:count]
        # the new points: the largest error between two changes of its sign
        best, picks = None, []
        for r in grid:
            v = error(c, r)
            if best is None or (v > 0) != (best[1] > 0):
                if best is not None:
                    picks.append(best)
                best = (r, v)
            elif abs(v) > abs(best[1]):
                best = (r, v)
        picks.append(best)
        picks = sorted(sorted(picks, key=lambda p: -abs(p[1]))[:count + 1])
        if len(picks) < count + 1:
            break
        points = [r for r, _ in picks]
    return c


def as_float(x):
    return struct.unpack("f", struct.pack("f", x))[0]


if __name__ == "__main__":
    print("degree  Taylor    fitted")
    for degree in (4, 5, 6, 7):
        taylor = [1 / math.factorial(k) for k in range(2, degree + 1)]
        print(f"{degree:<8}{largest(taylor):.1e}   {largest([as_float(x) for x in remez(degree - 1)]):.1e}")
    print()
    for k, x in enumerate(remez(5), 2):
        print(f"c{k} = {as_float(x).hex()} = {as_float(x):.9g}")
