"""Reproduce the 130-ranking example with integer likelihoods. Python 3."""
from fractions import Fraction
from itertools import combinations

A, K = 0, 65
P = list(range(1, 65))
B = list(range(66, 130))
ids = range(130)
prior = [95548] + [35]*64 + [36] + [34]*64
assert sum(prior) == 100000


def ranking(i):
    if i == A:
        return [A, *B, K, *P]
    if i == K:
        return [K, A, *B, *P]
    if i in P:
        return [i, A, K, *B, *(j for j in P if j != i)]
    return [i, i-65, A, K, *(j for j in B if j != i),
            *(j for j in P if j != i-65)]


positions = [{x: j for j, x in enumerate(ranking(i))} for i in ids]
left = {(x, y): [i for i, pos in enumerate(positions) if pos[x] < pos[y]]
        for x, y in combinations(ids, 2)}


def select(weights, history):
    pool = sorted(ids, key=lambda i: (-weights[i], i))[:32]
    pairs = set(combinations(sorted(pool), 2)) | history
    total = sum(weights)
    scores = {}
    for q in sorted(pairs):
        mass = sum(weights[i] for i in left[q])
        # Score = 1.8 * mass * (total - mass) / total**2.
        scores[q] = mass * (total - mass)
    best = max(scores.values())
    return next(q for q in scores if 18 * 10**9 * (best-scores[q]) <= total**2)


def truthful_path(user):
    weights = prior.copy()
    history, path = set(), []
    for t in range(121):
        best = max(ids, key=weights.__getitem__)
        if 100*weights[best] >= 99*sum(weights):
            return best, path, Fraction(weights[best], sum(weights))
        if t == 120:
            raise RuntimeError("No return within 120 rounds")
        q = select(weights, history)
        history.add(q)
        path.append(q)
        agree_left = set(left[q])
        for i in ids:
            if (i in agree_left) == (user in agree_left):
                weights[i] *= 19


paths = [truthful_path(i) for i in ids]
assert paths[B[0]] == (A, [(A, P[0]), (K, B[0])], Fraction(907706, 916367))
wrong = [i for i in ids if paths[i][0] != i]
assert wrong == B[:36] and all(paths[i][0] == A for i in wrong)
lengths = [len(paths[i][1]) for i in wrong]
assert lengths == list(range(2, 37)) + [36]
print("Posterior for A after two answers:", paths[B[0]][2])
for rate in [0, 1]:
    mass = sum(Fraction(prior[i], 100000) * Fraction(100-rate, 100)**t
               for i, t in zip(wrong, lengths))
    assert mass > Fraction(1, 100)
    print(f"True error rate {rate}%: wrong returns on truthful paths {float(100*mass):.9f}%")
