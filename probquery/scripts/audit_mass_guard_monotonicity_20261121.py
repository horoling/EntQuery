"""Proof certificate for the uncapped top-32 mass guard, with exact region masses.

Only the adverse, fully truthful paths needed for the lower bound are enumerated.
Other answer histories have nonnegative error probability. This is not a benchmark.
"""
from fractions import Fraction as F
from itertools import combinations
from pathlib import Path
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/EntQuery/unified"))
from entquery_unified import choose, mass_guard_choice, pool_pairs

N = 80
COUNT = [94605] + [34]*N + [35] + [33]*N
D, K = len(COUNT), N+1
PROXIES = list(range(1, K))
RARE = list(range(K+1, D))
SCALES = (F(1), F(1, 10), F(1, 100))
assert sum(COUNT) == 100000


def ranking(z):
    if z == 0:
        return [0] + RARE + [K] + PROXIES
    if z == K:
        return [K, 0] + RARE + PROXIES
    if z < K:
        return [z, 0, K] + RARE + [p for p in PROXIES if p != z]
    proxy = z-K
    return ([z, proxy, 0, K] + [b for b in RARE if b != z]
            + [p for p in PROXIES if p != proxy])


def audit():
    positions = np.argsort([ranking(z) for z in range(D)], axis=1)
    assert all(sorted(ranking(z)) == list(range(D)) and ranking(z)[0] == z for z in range(D))
    first_side = {pair: tuple(np.flatnonzero(positions[:, pair[0]] < positions[:, pair[1]]).tolist())
                  for pair in combinations(range(D), 2)}
    pending = [(COUNT, frozenset(), RARE[:52], 0)]
    wrong_depths = {}
    witness_min = F(1)
    first_error = None
    while pending:
        weights, asked, active, depth = pending.pop()
        total = sum(weights)
        order = sorted(range(D), key=lambda i: (-weights[i], i))
        best = order[0]
        if 100*weights[best] >= 99*total:
            assert best == 0
            for z in active:
                wrong_depths[z] = depth
            if RARE[0] in active:
                first_error = F(weights[0], total)
            continue
        top = order[:32]
        pairs = sorted({tuple(sorted(q)) for q in combinations(top, 2)} | asked)
        masses = np.array([w/total for w in weights])
        assert pairs == pool_pairs(masses, np.arange(D), asked, 32)
        side_mass = [sum(weights[z] for z in first_side[q]) for q in pairs]
        # For a single ranking per label the native mass score is 1.8*s*(1-s).
        products = [s*(total-s) for s in side_mass]
        maximum = max(products)
        ix = next(j for j, v in enumerate(products)
                  if 9*10**10*(maximum-v) <= 5*total**2)
        proposal = pairs[ix]
        rows = [dict(pa=a, pb=b, mass=float(F(9*v, 5*total**2)),
                     information=0., expected_exits=0.)
                for (a, b), v in zip(pairs, products)]
        actual = choose(rows, 0., tie="pool_order", score="mass")
        assert (actual["pa"], actual["pb"]) == proposal
        a, b = proposal
        smaller = F(min(weights[a], weights[b]), total)
        witness_min = min(witness_min, smaller)
        for c in SCALES:
            threshold = c/(100*(D-1))
            assert smaller >= threshold
            decision = mass_guard_choice(actual, masses[a], masses[b], float(threshold),
                                         lambda: dict(pa=order[0], pb=order[1], score=0.))
            assert not decision["guard_triggered"] and (decision["pa"], decision["pb"]) == proposal
        positive = set(first_side[proposal])
        for answer in (True, False):
            child = [z for z in active if (z in positive) == answer]
            if child:
                updated = [w*(19 if (z in positive) == answer else 1) for z, w in enumerate(weights)]
                pending.append((updated, asked | {proposal}, child, depth+1))
    depths = [wrong_depths[z] for z in RARE[:52]]
    assert depths == list(range(2, 53))+[52]
    assert first_error == F(1797495, 1815382)
    wrong_lower = F(33, 100000)*sum(F(49, 50)**q for q in depths)
    assert wrong_lower > F(1, 100)
    return dict(working_error="1/20", true_iid_error="1/50", threshold="99/100",
                cap=None, n=D, pool=32, guard_scales=list(map(str, SCALES)),
                prior_counts=COUNT, true_types=list(range(1, 53)), true_type_group="B",
                truthful_wrong_path_lengths=depths, min_proposal_endpoint_mass=str(witness_min),
                first_wrong_posterior=str(first_error), wrong_probability_lower=str(wrong_lower),
                wrong_lower_decimal=float(wrong_lower), largest_possible_accuracy=float(1-wrong_lower))


if __name__ == "__main__":
    result = audit()
    dest = ROOT/"results/mass_guard_monotonicity_20261121/certificate.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(result, indent=2)+"\n")
    print(result["first_wrong_posterior"], result["min_proposal_endpoint_mass"], result["wrong_lower_decimal"])
