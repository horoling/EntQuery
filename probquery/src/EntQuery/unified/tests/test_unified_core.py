"""Tests of the shared rules. numpy only; run from the repository root:

    python3 src/EntQuery/unified/tests/test_unified_core.py
"""
import itertools
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import entquery_unified as eu


def native_kept(joint, delta, ids):
    """Line-by-line port of coverage() + kept_list() from the native exit count."""
    positive = sorted(x for x in joint if x > 0)
    if not positive:
        return []
    total = 0.
    for x in positive:
        total += x
    budget, excluded, drops = total * delta, 0., 0
    while drops + 1 < len(positive) and excluded + positive[drops] <= budget:
        excluded += positive[drops]
        drops += 1
    kept = len(positive) - drops
    order = sorted(range(len(joint)), key=lambda i: (-joint[i], ids[i]))[:kept]
    return sorted(ids[i] for i in order)


def toy(seed, points=40, dims=3, atoms=4000):
    rng = np.random.default_rng(seed)
    C = rng.random((points, dims))
    U = rng.dirichlet(np.ones(dims), size=atoms)
    return C, U


def direct_clean(C, U, user, weight=2 / 3, top_k=0):
    """Independent clean loop: hard elimination, I + 2K, first maximum."""
    alive = np.ones(len(U), dtype=bool)
    labels = (U @ C.T).argmax(axis=1)
    path = []
    while True:
        cand = np.unique(labels[alive])
        if len(cand) == 1:
            return int(cand[0]), path
        counts = {int(c): int(np.sum(labels[alive] == c)) for c in cand}
        order = sorted(cand, key=lambda c: (-counts[int(c)], int(c)))
        top = order if top_k == 0 else order[:top_k]
        best, pick = -np.inf, None
        for a, b in sorted((min(x, y), max(x, y)) for x, y in itertools.combinations(top, 2)):
            side = (U[alive] @ C[a]) >= (U[alive] @ C[b])
            py = side.mean()
            lab = labels[alive]
            kp = len(cand) - len(np.unique(lab[side]))
            km = len(cand) - len(np.unique(lab[~side]))
            def H(x):
                x = x[x > 0]
                return -float(np.dot(x, np.log2(x)))
            n = alive.sum()
            m = np.array([np.sum(lab == c) for c in cand]) / n
            mp = np.array([np.sum(lab[side] == c) for c in cand]) / n
            info = H(m) - H(mp) - H(m - mp) + H(np.array([py, 1 - py]))
            score = (1 - weight) * info + weight * (py * kp + (1 - py) * km)
            if score > best + 1e-10:
                best, pick = score, (int(a), int(b))
        a, b = pick
        plus = bool(C[a] @ user >= C[b] @ user)
        alive &= ((U @ C[a]) >= (U @ C[b])) == plus
        path.append((a, b, int(plus)))


class Rules(unittest.TestCase):
    def test_flip_threshold_matches_archived_streams(self):
        self.assertTrue(1 - 0.05 == 0.95)
        seed = [20261104, 123, 7, 0x4d415353]
        archived = np.random.default_rng(seed).random(120) >= .95
        self.assertTrue(np.array_equal(eu.flip_stream(seed, 120, .05), archived))
        self.assertFalse(eu.flip_stream(seed, 120, 0.).any())

    def test_config_rejects_impossible_tasks(self):
        with self.assertRaises(ValueError):
            eu.UnifiedConfig(theta=.05, delta=0.)
        with self.assertRaises(ValueError):
            eu.UnifiedConfig(theta=.5, delta=.01)
        with self.assertRaises(ValueError):
            eu.UnifiedConfig(theta=0., delta=0., top_k=1)
        self.assertEqual(eu.UnifiedConfig(theta=0., delta=0.).coverage, 1.)

    def test_list_equals_native_rule_when_theta_positive(self):
        rng = np.random.default_rng(0)
        for _ in range(3000):
            n = int(rng.integers(1, 12))
            joint = rng.random(n) * (rng.random(n) < .8)
            if rng.random() < .3:
                joint = np.round(joint, 1)            # exercise ties
            ids = rng.permutation(100)[:n]
            theta = float(rng.choice([.02, .05, .1, .3]))
            got = eu.credible_list(joint, theta, ids=ids).tolist()
            self.assertEqual(got, native_kept(joint.tolist(), theta, ids.tolist()))

    def test_theta_zero_list_is_the_support(self):
        mass = np.array([.7, .3, 0., 0.])
        self.assertEqual(eu.credible_list(mass, 0.).tolist(), [0, 1])
        feasible = np.array([True, True, True, False])
        # A feasible candidate that no sample hit stays in the list at theta = 0 ...
        self.assertEqual(eu.credible_list(mass, 0., feasible).tolist(), [0, 1, 2])
        # ... and is the first to leave once any tail may be ignored.
        self.assertEqual(eu.credible_list(mass, .05, feasible).tolist(), [0, 1])

    def test_exits_at_theta_zero_are_eliminations(self):
        rng = np.random.default_rng(1)
        for _ in range(500):
            n = int(rng.integers(2, 10))
            mass = rng.random(n) * (rng.random(n) < .7)
            if mass.sum() == 0:
                mass[0] = 1.
            mass /= mass.sum()
            split = rng.random(n)
            split = np.where(rng.random(n) < .5, rng.integers(0, 2, n), split)
            plus, minus = eu.joint_answer_masses(mass, mass * split, 0.)
            survive_plus = rng.random(n) < .6
            survive_minus = ~survive_plus | (rng.random(n) < .3)
            out = eu.expected_exits(mass, plus, minus, 0., np.ones(n, bool), survive_plus, survive_minus)
            py = plus.sum()
            self.assertEqual(out['exit_plus'], int((~survive_plus).sum()))
            self.assertEqual(out['exit_minus'], int((~survive_minus).sum()))
            self.assertAlmostEqual(out['expected_exits'],
                                   py * (~survive_plus).sum() + (1 - py) * (~survive_minus).sum(), places=12)

    def test_pool_rule(self):
        ids = np.array([10, 11, 12, 13, 14])
        mass = np.array([.4, .3, .15, .1, .05])
        self.assertEqual(eu.pool_pairs(mass, ids, [], 0),
                         sorted(itertools.combinations([10, 11, 12, 13, 14], 2)))
        self.assertEqual(eu.pool_pairs(mass, ids, [], 32), eu.pool_pairs(mass, ids, [], 0))
        self.assertEqual(eu.pool_pairs(mass, ids, [(14, 3)], 2), [(3, 14), (10, 11)])
        # ties are broken toward the smaller id
        self.assertEqual(eu.pool_pairs(np.array([.2, .2, .2, .2, .2]), ids, [], 2), [(10, 11)])

    def test_choose_tie_rules_and_determined_rows(self):
        rows = [dict(pa=0, pb=1, information=0., expected_exits=1.),
                dict(pa=0, pb=2, information=.5, expected_exits=1.),
                dict(pa=1, pb=2, information=.9, expected_exits=0., determined=True)]
        self.assertEqual(eu.choose(rows, 1., 'pool_order')['pb'], 1)
        self.assertEqual(eu.choose(rows, 1., 'entropy')['pb'], 2)
        self.assertEqual(eu.choose(rows, 0., 'pool_order')['pb'], 2)   # determined row never wins
        mass_rows = [dict(pa=0, pb=1, information=.9, expected_exits=5., mass=.1),
                     dict(pa=0, pb=2, information=.1, expected_exits=0., mass=.3),
                     dict(pa=0, pb=3, information=.2, expected_exits=0., mass=.3)]
        self.assertEqual(eu.choose(mass_rows, 2 / 3, 'pool_order', 'mass')['pb'], 2)
        self.assertEqual(eu.choose(mass_rows, 2 / 3, 'entropy', 'mass')['pb'], 3)
        self.assertEqual(eu.choose(mass_rows, 2 / 3, 'pool_order')['pb'], 1)
        self.assertNotIn('score', eu.UnifiedConfig(theta=.05, delta=.01).as_dict())
        self.assertEqual(eu.UnifiedConfig(theta=.05, delta=.01, score='mass').as_dict()['score'], 'mass')
        forced = eu.choose([dict(pa=3, pb=4, information=None, expected_exits=1.)], 2 / 3)
        self.assertTrue(forced['forced'])
        with self.assertRaises(RuntimeError):
            eu.choose([dict(pa=0, pb=1, information=0., expected_exits=0., determined=True)], .5)

    def test_tiebreak_matches_certified_implementation(self):
        certified = Path(__file__).resolve().parents[2] / 'certified/python'
        sys.path.insert(0, str(certified))
        try:
            from entquery_score_selection import entropy_tiebreak
        except ImportError:
            self.skipTest('certified selection module not importable')
        rng = np.random.default_rng(2)
        for _ in range(2000):
            n = int(rng.integers(1, 9))
            scores = np.round(rng.random(n), int(rng.integers(0, 3)))
            info = np.round(rng.random(n), int(rng.integers(0, 3)))
            self.assertEqual(eu._entropy_tiebreak(scores, info), entropy_tiebreak(scores, info))

    def test_guard_choice(self):
        proposal = dict(pa=1, pb=2, information=.3, score=1.)
        reference = dict(pa=0, pb=1, information=.6, score=.2)
        row, balance = eu.guard_choice(proposal, None, .2, 0.)
        self.assertFalse(row['guard_triggered'])
        self.assertAlmostEqual(balance, .1)
        row, balance = eu.guard_choice(proposal, reference, .5, .1)
        self.assertTrue(row['guard_triggered'] and row['actual_pair_changed'])
        self.assertEqual((row['pa'], row['pb']), (0, 1))
        self.assertAlmostEqual(balance, .7)


class OneProcedure(unittest.TestCase):
    """The same loop and rules; only the numbers theta and delta change."""

    def test_theta_zero_reproduces_an_independent_clean_loop(self):
        for seed in range(6):
            C, U = toy(seed)
            rng = np.random.default_rng(100 + seed)
            for top_k in (0, 4):
                config = eu.UnifiedConfig(theta=0., delta=0., top_k=top_k, M=len(U))
                for _ in range(4):
                    user = U[int(rng.integers(len(U)))]
                    backend = eu.ReferenceBackend(C, U, config)
                    answer = eu.simulated_user(C @ user, np.zeros(config.qmax, bool))
                    result = eu.run_session(backend, config, answer)
                    truth, path = direct_clean(C, U, user, top_k=top_k)
                    self.assertEqual(result['status'], 'certified_exact_posterior')
                    self.assertEqual(result['returned'], truth)
                    self.assertEqual(result['returned'], int((C @ user).argmax()))
                    self.assertEqual([(r['pa'], r['pb'], r['plus']) for r in result['trace']], path)

    def test_theta_zero_exits_are_whole_number_eliminations(self):
        C, U = toy(11)
        config = eu.UnifiedConfig(theta=0., delta=0., M=len(U))
        backend = eu.ReferenceBackend(C, U, config)
        for row in backend.pool([]):
            self.assertGreaterEqual(row['exit_plus'] + row['exit_minus'], 1)
            self.assertEqual(row['K0'], backend.represented)
            self.assertEqual(row['Kplus'], row['K0'] - row['exit_plus'])   # no entrants when clean

    def test_noise_returns_at_one_minus_delta(self):
        wrong = total = 0
        for seed in range(4):
            C, U = toy(20 + seed, points=25, atoms=3000)
            config = eu.UnifiedConfig(theta=.05, delta=.01, guard=True, tie='entropy', M=len(U))
            rng = np.random.default_rng(seed)
            for trial in range(15):
                user = U[int(rng.integers(len(U)))]
                flips = eu.flip_stream([seed, trial], config.qmax, config.theta)
                backend = eu.ReferenceBackend(C, U, config)
                result = eu.run_session(backend, config, eu.simulated_user(C @ user, flips))
                self.assertEqual(result['status'], 'certified_exact_posterior')
                self.assertGreaterEqual(result['audits'][-1]['posterior'], .99 - 1e-12)
                total += 1
                wrong += result['returned'] != int((C @ user).argmax())
        self.assertLessEqual(wrong, 4)   # exact posterior, delta = .01: errors must be rare

    def test_noise_list_can_be_reentered_but_clean_cannot(self):
        C, U = toy(31)
        noisy = eu.ReferenceBackend(C, U, eu.UnifiedConfig(theta=.05, delta=.01, M=len(U)))
        self.assertTrue(all(not row['determined'] for row in noisy.pool([])))
        self.assertTrue(all(.05 - 1e-12 <= row['p_plus'] <= .95 + 1e-12 for row in noisy.pool([])))

    def test_summary_counts_unreturned_runs_at_the_cap(self):
        s = eu.summarize([dict(Q=10, returned=3, status='certified', wrong_return=0, trial=0, wall_s=2.),
                          dict(Q=19, returned=None, status='abstained_compute_budget', trial=1, wall_s=3.8)], 120)
        self.assertEqual(s['mean_questions_cap_truncated'], 65.)
        self.assertEqual(s['not_returned'][0]['asked'], 19)
        self.assertAlmostEqual(s['seconds_per_question'], .2)


class AtMostNoise(unittest.TestCase):
    """theta as an upper bound on every flip probability (noise_model='at_most')."""

    def test_budget(self):
        from fractions import Fraction as F
        exact = eu.UnifiedConfig(theta=.05, delta=.01)
        bound = eu.UnifiedConfig(theta=.05, delta=.01, noise_model='at_most')
        groups = [(0, 1, 3, 1), (2, 5, 0, 1), (1, 4, 2, 2)]      # larger sides: 3 + 1 + 2
        self.assertEqual(eu.majority_votes(groups), 6)
        self.assertEqual(eu.return_error_budget(exact, groups), F(1, 100))
        self.assertEqual(eu.return_error_budget(bound, groups), F(1, 100) * (1 - F(.05)) ** 6)
        self.assertEqual(eu.return_error_budget(bound, []), F(1, 100))
        clean = eu.UnifiedConfig(theta=0., delta=0., noise_model='at_most')
        self.assertEqual(eu.return_error_budget(clean, groups), 0)   # theta = 0: the clean stop, unchanged
        with self.assertRaises(ValueError):
            eu.UnifiedConfig(theta=.05, delta=.01, noise_model='unknown')
        rng = np.random.default_rng(5)
        for _ in range(500):
            budget = F(int(rng.integers(1, 10**6)), int(rng.integers(10**6, 10**12)))
            budget *= (1 - F(.05)) ** int(rng.integers(0, 120))
            x = eu.budget_as_float(budget)
            self.assertGreater(x, 0)
            self.assertLessEqual(F(str(x)), budget)                 # what the certifier parses
            self.assertGreater(F(str(x)), budget * F(999999, 1000000))

    def test_vote_groups(self):
        trace = [dict(pa=3, pb=1, plus=1), dict(pa=1, pb=3, plus=1), dict(pa=1, pb=3, plus=0),
                 dict(pa=0, pb=2, plus=0)]
        self.assertEqual(sorted(eu.vote_groups(trace)), [(0, 2, 0, 1), (1, 3, 1, 2)])
        C, U = toy(3, points=6, atoms=50)
        backend = eu.ReferenceBackend(C, U, eu.UnifiedConfig(theta=.05, delta=.01, M=len(U)))
        for row in trace:
            backend.observe(row['pa'], row['pb'], row['plus'])
        self.assertEqual(sorted((a, b, p, m) for (a, b), (p, m) in backend.votes.items()),
                         sorted(eu.vote_groups(trace)))

    def test_certified_history_bounds_the_largest_possible_likelihood(self):
        """The inequality the guarantee rests on, in exact arithmetic.

        Whenever the at_most test passes for candidate A, the prior mass outside
        A weighted by the LARGEST likelihood any flip probabilities <= theta can
        give (theta^k) is at most delta times the working probability of the
        history. Summed over the stopping histories this bounds the error by delta.
        """
        from fractions import Fraction as F
        rng = np.random.default_rng(8)
        theta, delta = F(.05), F(1, 100)
        config = eu.UnifiedConfig(theta=.05, delta=.01, noise_model='at_most')
        passed = 0
        for _ in range(300):
            atoms = int(rng.integers(3, 9))
            labels = rng.integers(0, 3, atoms)
            prior = [F(int(x)) for x in rng.integers(1, 2000, atoms)]
            prior[int(rng.integers(atoms))] *= 10**6
            questions = int(rng.integers(1, 5))
            sides = rng.integers(0, 2, (questions, atoms))          # atom's true answer per question
            groups, contradicted, answers = [], [0] * atoms, 0
            for q in range(questions):
                p, m = int(rng.integers(0, 4)), int(rng.integers(0, 4))
                groups.append((q, q + 100, p, m))
                answers += p + m
                for u in range(atoms):
                    contradicted[u] += m if sides[q, u] else p
            working = [prior[u] * theta ** contradicted[u] * (1 - theta) ** (answers - contradicted[u])
                       for u in range(atoms)]
            evidence = sum(working)
            for candidate in range(3):
                outside = [u for u in range(atoms) if labels[u] != candidate]
                if sum(working[u] for u in outside) <= eu.return_error_budget(config, groups) * evidence:
                    passed += 1
                    worst = sum(prior[u] * theta ** contradicted[u] for u in outside)
                    self.assertLessEqual(worst, delta * evidence)
        self.assertGreater(passed, 20)

    def counterexample(self, noise_model):
        """A has prior .98; B_1..B_50 have .0004 each; question j separates A from B_j."""
        C = np.eye(51)
        users = np.full((51, 51), .1)
        users[:, 0] = .5                      # everyone ranks A above every B ...
        users[0, 0] = 1.
        for j in range(1, 51):
            users[j, j] = 1.                  # ... except that a B_j user ranks B_j first
        atoms = np.vstack([np.repeat(users[:1], 2450, axis=0), users[1:]])
        config = eu.UnifiedConfig(theta=.05, delta=.009, M=len(atoms), noise_model=noise_model)
        wrong = 0
        for truth in range(51):
            backend = eu.ReferenceBackend(C, atoms, config)
            priorities = C @ users[truth]
            for j in range(1, 51):            # fixed question order; the user never errs
                if backend.certify([])['decision'] == 'return':
                    break
                backend.observe(0, j, int(priorities[0] >= priorities[j]))
            event = backend.certify([])
            if event['decision'] == 'return' and event['candidate'] != truth:
                wrong += 2450 if truth == 0 else 1
        return wrong / 2500

    def test_fewer_errors_than_theta_break_the_exact_test_but_not_the_bound_test(self):
        # Users that never err satisfy "at most 5%". The exact-5% test returns A for every
        # B user: 2% wrong returns against an allowance of 0.9%.
        self.assertAlmostEqual(self.counterexample('exact'), .02)
        self.assertEqual(self.counterexample('at_most'), 0.)

    def test_loop_with_error_free_and_uneven_users(self):
        wrong = total = 0
        for seed in range(3):
            C, U = toy(40 + seed, points=25, atoms=3000)
            config = eu.UnifiedConfig(theta=.05, delta=.01, guard=True, tie='entropy', M=len(U),
                                      noise_model='at_most')
            rng = np.random.default_rng(seed)
            for trial in range(12):
                user = U[int(rng.integers(len(U)))]
                flips = eu.flip_stream([seed, trial], config.qmax, config.theta)
                flips[::2] = False            # every other answer is error-free: still "at most theta"
                if trial % 2:
                    flips[:] = False          # and half of the users never err
                backend = eu.ReferenceBackend(C, U, config)
                result = eu.run_session(backend, config, eu.simulated_user(C @ user, flips))
                self.assertEqual(result['status'], 'certified_exact_posterior')
                last = result['audits'][-1]
                n = eu.majority_votes(eu.vote_groups(result['trace']))
                self.assertLessEqual(1 - last['posterior'], .01 * .95 ** n * (1 + 1e-9) + 1e-15)
                total += 1
                wrong += result['returned'] != int((C @ user).argmax())
        self.assertLessEqual(wrong, 2)


if __name__ == '__main__':
    unittest.main()
