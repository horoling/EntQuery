"""A 2D, uniform-preference counterexample to accuracy monotonicity.

Only the two wrong-return events needed for the lower bound are enumerated.
All line intersections, uniform-prior integrals, scores, and posteriors use
exact arithmetic. Run this script directly; it takes no input and writes no files.
"""

from bisect import bisect_right
from fractions import Fraction as F
from itertools import accumulate, combinations


# u=(t/UNIT,1-t/UNIT), with t uniform on [0,UNIT].
UNIT = 1_000_000
LEFT = 0
PROXIES = tuple(range(1, 30))
A = 30
RIGHT = tuple(range(31, 651))
K1, K2 = 651, 652
width = (131, *(161 for _ in PROXIES), 896000, *(159 for _ in RIGHT), 330, 290)
boundary = (0, *accumulate(width))
count = len(width)
assert count == 653 and boundary[-1] == UNIT


def database():
    # Cell i wins on [boundary[i], boundary[i+1]]. Consecutive utility
    # lines cross at those boundaries, with strictly increasing slopes.
    # Set two slope increments so LEFT vs K1 crosses at A's right boundary.
    target = boundary[A + 1]
    edge = boundary[1:-1]
    jump = [F(1)] * (count - 1)
    jump[K1 - 1] = 10**9
    jump[0] = F(sum(jump[i] * (edge[i] - target) for i in range(1, K1)),
                target - edge[0])
    assert min(jump) > 0
    slope = (0, *accumulate(jump))
    intercept = (0, *accumulate(-d*x for d, x in zip(jump, edge)))
    # An item's two attributes are the two endpoint values of its line.
    points = [(b + UNIT*m, b) for m, b in zip(slope, intercept)]
    lo = min(min(p) for p in points)
    hi = max(max(p) for p in points)
    return [(F(x-lo, hi-lo), F(y-lo, hi-lo)) for x, y in points]


points = database()


def crossing(i, j):
    x0, y0 = points[i]
    x1, y1 = points[j]
    # Earlier winner has the lower slope and wins to the left.
    return UNIT * (y0-y1) / ((x1-y1)-(x0-y0))


def score(pair, weights, prefix):
    # Inside a winner interval, integrate its two pieces exactly. History
    # splits on boundaries in the two states checked, so density is constant
    # inside each cell. For theta=.05, the mass score is .90 sum p_i|s_i-s|.
    cut = crossing(*pair)
    cell = bisect_right(boundary, cut) - 1
    total = prefix[-1]
    p = F(weights[cell], total)
    fraction = (cut-boundary[cell]) / width[cell]
    left = F(prefix[cell], total)
    right = 1 - left - p
    s = left + p*fraction
    return F(9, 10) * (left*(1-s) + right*s + p*abs(fraction-s))


def select(weights, asked=()):
    total = sum(weights)
    top = sorted(range(count), key=lambda i: (-weights[i], i))[:32]
    pool = sorted(set(combinations(sorted(top), 2)).union(asked))
    prefix = (0, *accumulate(weights))
    scores = {q: score(q, weights, prefix) for q in pool}
    best = max(scores.values())
    q = next(q for q in pool if best-scores[q] <= F(1, 10**10))
    assert best - max(v for k, v in scores.items() if k != q) > F(1, 10**10)
    # Check even guard scale 1, which also covers scales .01 and .1.
    assert F(min(weights[i] for i in q), total) >= F(1, 10*(count-1))
    return q


def update(weights, pair, left):
    cut = crossing(*pair)
    assert cut in boundary
    return [w*(19 if (boundary[i+1] <= cut) == left else 1)
            for i, w in enumerate(weights)]


def best(weights):
    i = max(range(count), key=weights.__getitem__)
    return i, F(weights[i], sum(weights))


def audit():
    assert all(crossing(i, i+1) == boundary[i+1] for i in range(count-1))
    q1 = select(width)
    left = update(width, q1, True)
    right = update(width, q1, False)
    q2 = select(left, (q1,))
    left_left = update(left, q2, True)
    assert q1 == (PROXIES[-1], A) and crossing(*q1) == 4800
    assert q2 == (LEFT, K1) and crossing(*q2) == 900800
    assert best(width) == (A, F(112, 125)) and best(left) == (A, F(80, 97))
    assert best(right) == (A, F(10640, 11821))
    assert best(left_left) == (A, F(2128, 2357))
    assert best(right)[1] > F(9, 10) and best(left_left)[1] > F(9, 10)

    error = F(1, 50)
    left_mass = F(boundary[A], UNIT)
    right_mass = 1 - F(boundary[A+1], UNIT)
    # On either terminal history, returning A is wrong for every user
    # to its left or right. Integrate the two disjoint response sequences.
    wrong_right = error*left_mass + (1-error)*right_mass
    wrong_left_left = (1-error)**2*left_mass + error**2*right_mass
    lower = wrong_right + wrong_left_left
    assert lower == F(31863, 312500) and lower > F(1, 10)
    print("2 dimensions, 653 points, continuous uniform u, top-32, fixed 90% stop")
    print("First and second cuts:", crossing(*q1)/UNIT, crossing(*q2)/UNIT)
    print("Matched and mismatched working model: always theta=0.05")
    print(f"At true error 2%, accuracy <= {float(1-lower):.6%}")

    # At matched iid 5%, the working posterior is exact. Before stopping,
    # the guard gives both endpoints mass >= g=c*.1/(count-1) for any
    # fixed 0<c<=1 (including fallback to the top two). Given either
    # endpoint wins, its probability of voting left is .95 or .05. At
    # least one differs from the marginal by >=.45. Pinsker thus gives
    # >=2*g*.45^2/ln(2) bits per vote about top-1. Finite initial entropy
    # bounds mean stopping time; every return has true accuracy >=.90.
    print("At true error 5%, accuracy >= 90% with no interaction cap")


if __name__ == "__main__":
    audit()
