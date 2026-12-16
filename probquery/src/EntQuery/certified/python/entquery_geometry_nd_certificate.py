"""Dimension-aware adapter for the existing rational simplex certifier."""
from fractions import Fraction
from functools import reduce
import json
from math import gcd
from operator import index
from pathlib import Path
import subprocess
import time

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import HalfspaceIntersection


# Pure geometry uses the full posterior error budget; no Monte Carlo fallback.


def unique_float32_rows(raw):
    """Convert to backend coordinates, returning rows in first-seen order and both maps."""
    rows = np.asarray(raw, dtype=np.float32)
    if rows.ndim != 2 or not len(rows) or not np.isfinite(rows).all():
        raise ValueError("Expected a nonempty finite matrix")
    _, first, inverse = np.unique(rows, axis=0, return_index=True, return_inverse=True)
    order = np.argsort(first)
    return rows[first[order]], first[order], np.argsort(order)[inverse.ravel()]


def verify_truth(raw, candidates, user):
    """Verify a fixed simulated user's top-1 coordinate against the entire float32 input."""
    raw = np.asarray(raw, dtype=np.float32).astype(float)
    candidates = np.asarray(candidates, dtype=np.float32).astype(float)
    user = np.asarray(user, dtype=float)
    scores = raw @ user
    chosen = int(np.argmax(candidates @ user))
    if not np.any(np.all(raw[scores == scores.max()] == candidates[chosen], axis=1)):
        raise ArithmeticError("Candidate winner missing from full-data maximizers")
    return chosen


class GeometryAuditorND:
    def __init__(self, C, binary):
        points = np.asarray(C, dtype=float)
        if points.ndim != 2 or not len(points) or not 3 <= points.shape[1] <= 7:
            raise ValueError("Expected 3 through 7 attributes")
        if not np.isfinite(points).all() or not np.array_equal(points, points.astype(np.float32)):
            raise ValueError("Geometry must receive the exact float32 coordinates seen by scoring")
        if len(np.unique(points, axis=0)) != len(points):
            raise ValueError("Deduplicate stored float32 coordinates before assigning any candidate IDs")
        self.C = points.copy()
        self.d = points.shape[1] - 1
        self.binary = Path(binary).resolve()
        self.cache = {}
        ratios = [[float(x).as_integer_ratio() for x in row] for row in points]
        den = max(q for row in ratios for _, q in row)
        self.Cint = [[n * (den // q) for n, q in row] for row in ratios]

    def candidate_id(self, value):
        i = index(value)
        if not 0 <= i < len(self.C):
            raise ValueError(f"Out-of-range candidate ID {i}")
        return i

    def plane(self, a, b):
        difference = [x - y for x, y in zip(self.Cint[a], self.Cint[b])]
        plane = [x - difference[-1] for x in difference[:-1]] + [difference[-1]]
        common = reduce(gcd, plane)
        return [x // common for x in plane] if common else plane

    def territory(self, c):
        if c in self.cache:
            return self.cache[c]
        d = self.d
        differences = self.C - self.C[c]
        A = differences[:, :-1] - differences[:, -1, None]
        lengths = np.linalg.norm(A, axis=1)
        ids = np.flatnonzero(lengths > 0)
        A0 = np.vstack([A[ids] / lengths[ids, None], -np.eye(d), np.ones((1, d))])
        b0 = np.r_[differences[ids, -1] / lengths[ids], np.zeros(d), -1.]
        fit = linprog(np.r_[np.zeros(d), -1.], A_ub=np.c_[A0, np.linalg.norm(A0, axis=1)],
                      b_ub=-b0, bounds=[(None, None)] * d + [(0, None)], method="highs",
                      options={"time_limit": 2.})
        if not fit.success or fit.x[-1] <= 0:
            raise ArithmeticError("No full-dimensional territory hint")
        hull = HalfspaceIntersection(np.c_[A0, b0], fit.x[:d])
        hints = sorted({int(ids[i]) for facet in hull.dual_facets for i in facet if i < len(ids)})
        # Include even constant inequalities here; hints alone never authorize a return.
        allplanes = [self.plane(c, i) for i in range(len(self.C)) if i != c]
        self.cache[c] = hints, [self.plane(c, i) for i in hints], allplanes
        return self.cache[c]

    def certify(self, candidate, groups, theta, delta, directory, budget_s=60.):
        start = time.perf_counter()
        error = Fraction(str(delta))
        if not 0 < error < 1:
            raise ValueError("Expected 0 < delta < 1")
        threshold = 1 - error
        noise = Fraction(float(theta))
        if not 0 < noise < Fraction(1, 2) or not np.isfinite(budget_s) or budget_s <= 0:
            raise ValueError("Expected 0 < theta < .5 and a finite, positive budget")
        c = self.candidate_id(candidate)
        hints, targets, allplanes = self.territory(c)
        history = []
        votes = 0
        for a, b, p, m in groups:
            a, b = self.candidate_id(a), self.candidate_id(b)
            p, m = index(p), index(m)
            if a == b or min(p, m) < 0:
                raise ValueError("Invalid pair or vote count")
            votes += p + m
            if p != m:
                history.append((abs(p - m), self.plane(a, b) if p > m else self.plane(b, a)))
        if self.d + 1 + len(history) + len(targets) > 128:
            raise RuntimeError("Native geometry plane budget exceeded")
        lines = [f"{self.d} {len(history)} {len(targets)} {len(allplanes)} {noise}"]
        lines += [" ".join(map(str, [m] + plane)) for m, plane in history]
        lines += [" ".join(map(str, plane)) for plane in targets + allplanes]
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "geometry_input.txt"
        path.write_text("\n".join(lines) + "\n")
        metadata = dict(dimension=self.d, candidate=c, hints=hints, all_constraints=len(allplanes),
                        groups=len(history), budget_s=budget_s, threshold=str(threshold))
        (directory / "geometry_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        with (directory / "geometry_stderr.log").open("w") as err:
            proc = subprocess.run([str(self.binary), str(path), str(budget_s), "1000", "certify", str(threshold)],
                                  stdout=subprocess.PIPE, stderr=err, text=True, timeout=budget_s + 15)
        result = json.loads(proc.stdout)
        (directory / "geometry_native.json").write_text(json.dumps(result, indent=2) + "\n")
        common = dict(method="exact_geometry", dimension=self.d, candidate=c, Q=votes,
                      seconds=time.perf_counter() - start)
        if proc.returncode or result.get("status") == "failed":
            return dict(common, status="geometry_fallback", certified=False,
                        reason=result.get("reason", "native_failure"), native=result)
        lo, hi = Fraction(result["posterior_lower"]), Fraction(result["posterior_upper"])
        if not (0 <= lo <= hi <= 1) or result["all_constraints"] != len(self.C) - 1:
            raise ArithmeticError("Invalid geometric certificate")
        if lo >= threshold:
            status = "certified_geometry"
        elif hi < threshold:
            status = "posterior_below_threshold"
        else:
            status = "unresolved_geometry"
        return {**result, **common, "status": status, "certified": lo >= threshold,
                "threshold": str(threshold), "native_seconds": result["seconds"]}
