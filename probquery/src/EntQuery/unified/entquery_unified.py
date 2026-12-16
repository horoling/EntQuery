"""One EntQuery procedure for clean and noisy answers.

Every rule in this file is a function of two task parameters only:

  theta   known probability that a single answer is flipped (0 = clean)
  delta   posterior error allowed at return (0 = exact identification)

Clean is (theta, delta) = (0, 0). Nothing here branches on "clean" or
"noise"; the code only ever looks at the numbers theta and delta.

  update       a sampled u is weighted by 1-theta if it agrees with the
               answer and by theta if it does not (theta=0: weight 0)
  pool         all pairs among the top_k most probable candidates, every
               question already asked, and the top-two pair
  score        (1-weight) * information + weight * expected exits from the
               1-theta credible list
  stop         return a candidate once its certified posterior is >= 1-delta
               (noise_model 'exact'), or >= 1-delta*(1-theta)^n when theta
               is only an upper bound on each flip probability ('at_most';
               n = answers on the larger side of their question)

What is NOT shared is how a backend represents the posterior (see README):
exact feasible cells with IID samples at theta=0, weighted samples at
theta>0. Backends supply masses; the rules below consume them.

This module needs numpy only, so its tests run anywhere.
"""
from dataclasses import dataclass, asdict
from fractions import Fraction
import math

import numpy as np

try:  # identical arithmetic to the archived clean scripts when scipy exists
    from scipy.special import entr as _entr
except ImportError:  # numpy-only environments
    def _entr(x):
        x = np.asarray(x, dtype=float)
        out = np.zeros_like(x)
        positive = x > 0
        out[positive] = -x[positive] * np.log(x[positive])
        return out

TOL = 1e-10
TIE_RULES = ('pool_order', 'entropy')
# What theta means for the return guarantee (selection always works with theta itself):
#   exact    every answer is flipped with probability exactly theta
#   at_most  every answer is flipped with a probability of at most theta, which may differ
#            between answers, users and histories (ICDE'23 Section II)
NOISE_MODELS = ('exact', 'at_most')
SCORES = ('mixture', 'mass', 'mixture_norm')
GUARD_RULES = ('information', 'mass')


@dataclass(frozen=True)
class UnifiedConfig:
    theta: float
    delta: float
    weight: float = 2 / 3      # lambda in (1-lambda) I + lambda X; 2/3 ranks like I + 2X
    top_k: int = 32            # 0 means no cap (every remaining candidate)
    guard: bool = False        # cumulative-information progress guard
    tie: str = 'pool_order'    # or 'entropy'
    qmax: int = 120
    M: int = 100000
    noise_model: str = 'exact'
    score: str = 'mixture'     # or 'mass': expected posterior mass drop only (theta > 0 rows)
    guard_rule: str = 'information'   # or 'mass': both candidates of the question have top-1 mass >= delta/(n-1)
    guard_scale: float = 1.0          # mass guard threshold = guard_scale * delta/(n-1), in (0, 1]

    def __post_init__(self):
        if not (0 <= self.theta < .5):
            raise ValueError('theta must be in [0, 0.5)')
        if not (0 <= self.delta < 1):
            raise ValueError('delta must be in [0, 1)')
        if self.theta > 0 and self.delta == 0:
            raise ValueError('theta > 0 with delta = 0 can never return: no finite '
                             'history makes a posterior exactly 1')
        if not (0 <= self.weight <= 1):
            raise ValueError('weight (lambda) must be in [0, 1]')
        if self.top_k != 0 and self.top_k < 2:
            raise ValueError('top_k must be 0 (no cap) or at least 2')
        if self.tie not in TIE_RULES:
            raise ValueError(f'tie must be one of {TIE_RULES}')
        if self.qmax < 1 or self.M < 1:
            raise ValueError('qmax and M must be positive')
        if self.noise_model not in NOISE_MODELS:
            raise ValueError(f'noise_model must be one of {NOISE_MODELS}')
        if self.score not in SCORES:
            raise ValueError(f'score must be one of {SCORES}')
        if self.guard_rule not in GUARD_RULES:
            raise ValueError(f'guard_rule must be one of {GUARD_RULES}')
        if not (0 < self.guard_scale <= 1):
            raise ValueError('guard_scale must be in (0, 1]')
        if self.guard_rule == 'mass' and not (self.theta > 0 and self.delta > 0):
            raise ValueError('the mass guard needs theta > 0 and delta > 0')

    @property
    def coverage(self):
        """Coverage of the credible list used by the exit count."""
        return 1 - self.theta

    @property
    def return_posterior(self):
        return 1 - self.delta

    def as_dict(self):
        out = dict(asdict(self), coverage=self.coverage, return_posterior=self.return_posterior)
        if self.score == 'mixture':     # keep archived plans and summaries byte-identical
            del out['score']
        if self.guard_rule == 'information':
            del out['guard_rule']
        if self.guard_scale == 1.0:
            del out['guard_scale']
        return out


# --------------------------------------------------------------------------
# Answers and likelihood
# --------------------------------------------------------------------------

def flip_stream(seed, qmax, theta):
    """Per-answer flips. theta=0 gives no flips from the SAME random stream.

    1-0.05 == 0.95 exactly in binary64, so theta=.05 reproduces the archived
    `random(qmax) >= .95` streams bit for bit.
    """
    return np.random.default_rng(seed).random(qmax) >= 1 - theta


def simulated_user(priorities, flips):
    """answer(a, b, t) -> (plus, flip) for a fixed utility vector."""
    def answer(a, b, t):
        flip = bool(flips[t])
        plus = int(bool(priorities[a] >= priorities[b]) != flip)
        return plus, flip
    return answer


def likelihood_weights(agree, theta):
    """Multiplicative weight of each sampled u after one answer."""
    return np.where(np.asarray(agree, dtype=bool), 1 - theta, theta)


def joint_answer_masses(mass, clean_plus, theta):
    """P(Z=i, Y=+) and P(Z=i, Y=-) from the clean split of each candidate's mass."""
    mass = np.asarray(mass, dtype=float)
    plus = theta * mass + (1 - 2 * theta) * np.asarray(clean_plus, dtype=float)
    return plus, np.maximum(0., mass - plus)


# --------------------------------------------------------------------------
# Return threshold
# --------------------------------------------------------------------------

def vote_groups(trace):
    """Answers grouped by question: [(a, b, votes for a, votes for b)] with a < b."""
    counts = {}
    for row in trace:
        a, b, plus = int(row['pa']), int(row['pb']), int(row['plus'])
        if a > b:
            a, b, plus = b, a, 1 - plus
        votes = counts.setdefault((a, b), [0, 0])
        votes[0 if plus else 1] += 1
    return [(a, b, p, m) for (a, b), (p, m) in counts.items()]


def majority_votes(groups):
    """Number of answers on the larger side of their own question.

    Every u contradicts at least the smaller side of each question, so no u
    agrees with more answers than this. Without repeated questions it is the
    number of answers.
    """
    total = 0
    for _, _, p, m in groups:
        p, m = int(p), int(m)
        if min(p, m) < 0:
            raise ValueError('vote counts cannot be negative')
        total += max(p, m)
    return total


def return_error_budget(config, groups):
    """Error allowed on the working posterior (flip probability theta) at return.

    exact    delta: under flips of probability exactly theta the working
             posterior is the true one.
    at_most  delta * (1-theta)^n, n = majority_votes(groups). The working
             likelihood of a u that contradicts k of the t answers is
             theta^k (1-theta)^(t-k); if u may err with any probability up to
             theta its likelihood can be as large as theta^k. The two differ by
             at most (1-theta)^-n, so asking the working posterior for this
             smaller error keeps the probability of a wrong return, averaged
             over the prior, at delta or less for every such noise process.

    Exact rational arithmetic on the binary64 value of theta, as in the
    geometric certifier. theta = 0 gives delta under both models.
    """
    delta = Fraction(str(config.delta))
    if config.noise_model == 'exact':
        return delta
    return delta * (1 - Fraction(config.theta)) ** majority_votes(groups)


def budget_as_float(budget):
    """Largest convenient float x with Fraction(str(x)) <= budget (never rounds up)."""
    budget = Fraction(budget)
    if budget < 0:
        raise ValueError('negative error budget')
    x = float(budget)
    while x > 0 and Fraction(str(x)) > budget:
        x = math.nextafter(x, 0.)
    return x


# --------------------------------------------------------------------------
# Score terms
# --------------------------------------------------------------------------

def information_bits(mass, p_plus, plus, minus):
    """Mutual information I(Z;Y) in bits from normalized joint masses.

    `plus`/`minus` may be one row or a batch of rows (last axis = candidates).
    The expression and its order of operations match the archived clean code.
    """
    p_plus = np.asarray(p_plus, dtype=float)
    return (_entr(mass).sum() + _entr(p_plus) + _entr(1 - p_plus)
            - _entr(plus).sum(axis=-1) - _entr(minus).sum(axis=-1)) / np.log(2.)


def credible_list(mass, theta, support=None, ids=None):
    """Candidates in the 1-theta credible list, as sorted candidate ids.

    Start from every POSSIBLE candidate and remove the lowest-probability
    tail while the removed probability stays <= theta * total. A possible
    candidate whose estimated mass is zero counts as infinitesimally
    positive: it is removed first when theta > 0 and never when theta = 0.

    support   boolean mask of possible candidates. None means "estimated
              mass > 0", which is the native noisy rule. At theta = 0 pass
              the geometric feasibility mask: an unsampled candidate is not
              an impossible one.
    Ties are kept by smaller id; the last possible candidate is never removed.
    """
    mass = np.asarray(mass, dtype=float)
    if mass.ndim != 1 or not np.isfinite(mass).all() or (mass < 0).any():
        raise ValueError('mass must be a finite nonnegative vector')
    if not (0 <= theta < 1):
        raise ValueError('bad coverage budget')
    ids = np.arange(len(mass)) if ids is None else np.asarray(ids)
    possible = mass > 0 if support is None else np.asarray(support, dtype=bool)
    if possible.shape != mass.shape or ids.shape != mass.shape:
        raise ValueError('mass, support and ids must have one entry per candidate')
    members = [int(i) for i in np.flatnonzero(possible)]
    if not members:
        return np.empty(0, dtype=ids.dtype)
    if theta == 0:
        # Nothing may be ignored: the loop below would remove no one.
        return np.sort(ids[members])
    # Smallest mass first; among equal masses the larger id leaves first.
    members.sort(key=lambda i: (mass[i], -int(ids[i])))
    total = 0.
    for i in members:              # ascending sequential sum, as in coverage.hpp
        total += mass[i]
    budget = total * theta
    drops, excluded = 0, 0.
    while drops + 1 < len(members) and mass[members[drops]] == 0 and budget > 0:
        drops += 1
    while (drops + 1 < len(members) and mass[members[drops]] > 0
           and excluded + mass[members[drops]] <= budget):
        excluded += mass[members[drops]]
        drops += 1
    return np.sort(ids[members[drops:]])


def expected_exits(mass, plus, minus, theta, support=None, support_plus=None,
                   support_minus=None, ids=None, p_plus=None):
    """Expected number of current list members that leave the list.

    X = P(+) |L(p) \\ L(p|+)| + P(-) |L(p) \\ L(p|-)|, with L the 1-theta list.
    Entrants are not subtracted. With theta = 0 and geometric supports this is
    exactly the expected number of eliminated candidates.
    """
    plus = np.asarray(plus, dtype=float)
    minus = np.asarray(minus, dtype=float)
    before = credible_list(mass, theta, support, ids)
    after_plus = credible_list(plus, theta, support_plus, ids)
    after_minus = credible_list(minus, theta, support_minus, ids)
    if p_plus is None:
        total = plus.sum() + minus.sum()
        if not total > 0:
            raise ValueError('empty posterior')
        p_plus = float(plus.sum() / total)
    exit_plus = int(np.setdiff1d(before, after_plus, assume_unique=True).size)
    exit_minus = int(np.setdiff1d(before, after_minus, assume_unique=True).size)
    return dict(expected_exits=float(p_plus * exit_plus + (1 - p_plus) * exit_minus),
                exit_plus=exit_plus, exit_minus=exit_minus, p_plus=float(p_plus),
                K0=int(before.size), Kplus=int(after_plus.size), Kminus=int(after_minus.size))


# --------------------------------------------------------------------------
# Question pool
# --------------------------------------------------------------------------

def rank_candidates(mass, ids, active=None):
    """Positions of active candidates, most probable first, ties by smaller id."""
    mass = np.asarray(mass, dtype=float)
    ids = np.asarray(ids)
    positions = np.arange(len(ids)) if active is None else np.flatnonzero(np.asarray(active, dtype=bool))
    return sorted((int(i) for i in positions), key=lambda i: (-mass[i], int(ids[i])))


def pool_pairs(mass, ids, asked, top_k, active=None):
    """The unified question pool, as sorted unique (a, b) with a < b.

    All pairs among the top_k most probable active candidates, plus every
    question already asked, plus the top-two pair. top_k = 0 removes the cap.
    """
    ids = np.asarray(ids)
    order = rank_candidates(mass, ids, active)
    top = order if top_k == 0 else order[:top_k]
    pairs = set()
    for x in range(len(top)):
        for y in range(x + 1, len(top)):
            a, b = int(ids[top[x]]), int(ids[top[y]])
            pairs.add((min(a, b), max(a, b)))
    if len(order) >= 2:
        a, b = int(ids[order[0]]), int(ids[order[1]])
        pairs.add((min(a, b), max(a, b)))
    for a, b in asked:
        a, b = int(a), int(b)
        if a == b:
            raise ValueError('a question compares two different candidates')
        pairs.add((min(a, b), max(a, b)))
    return sorted(pairs)


# --------------------------------------------------------------------------
# Selection
# --------------------------------------------------------------------------

def _first_best(values, tolerance=TOL):
    return int(np.flatnonzero(values >= values.max() - tolerance)[0])


def _entropy_tiebreak(scores, information, tolerance=TOL):
    """Same rule as certified/python/entquery_score_selection.entropy_tiebreak."""
    tied = np.flatnonzero(scores >= scores.max() - tolerance)
    best = information[tied].max()
    return int(tied[np.flatnonzero(information[tied] >= best - tolerance)[0]])


def choose(rows, weight, tie='pool_order', score='mixture'):
    """Pick the row maximizing (1-weight) * information + weight * expected_exits.

    score='mass' ranks by the row's `mass` instead (expected sum of positive
    candidate posterior decreases, as in results/noisy_mass_delta99_4d100k_100_20261112);
    weight is then unused.

    A row marked `determined` (its answer is already known, which can only
    happen at theta = 0) is never selected. A single remaining row may carry
    information=None: it is the only legal question and is asked unscored.
    """
    if not 0 <= weight <= 1:
        raise ValueError('lambda must be in [0,1]')
    if tie not in TIE_RULES:
        raise ValueError(f'tie must be one of {TIE_RULES}')
    live = [i for i, row in enumerate(rows) if not row.get('determined')]
    if not live:
        raise RuntimeError('no question in the pool can make progress')
    if len(live) == 1 and rows[live[0]].get('information') is None:
        return dict(rows[live[0]], score=None, score_max=None, pool_size=len(rows),
                    tie_count=1, all_equal_exits=True, forced=True)
    information = np.array([rows[i]['information'] for i in live], dtype=float)
    exits = np.array([rows[i]['expected_exits'] for i in live], dtype=float)
    if not (np.isfinite(information).all() and np.isfinite(exits).all()):
        raise ValueError('scores must be finite')
    if score == 'mass':
        scores = np.array([rows[i]['mass'] for i in live], dtype=float)
        if not np.isfinite(scores).all():
            raise ValueError('scores must be finite')
    elif score == 'mixture':
        scores = (1 - weight) * information + weight * exits
    elif score == 'mixture_norm':
        # each term min-max normalized to [0, 1] over the live pool (constant term -> 0)
        def _mm(v):
            r = np.ptp(v)
            return (v - v.min()) / r if r > TOL else np.zeros_like(v)
        scores = (1 - weight) * _mm(information) + weight * _mm(exits)
    else:
        raise ValueError(f'score must be one of {SCORES}')
    k = _entropy_tiebreak(scores, information) if tie == 'entropy' else _first_best(scores)
    return dict(rows[live[k]], score=float(scores[k]), score_max=float(scores.max()),
                pool_size=len(rows), tie_count=int(np.sum(scores >= scores.max() - TOL)),
                all_equal_exits=bool(np.ptp(exits) <= TOL), forced=False)


# --------------------------------------------------------------------------
# Progress guard (unchanged rule from results/noisy_entropy_guard_50_20261107)
# --------------------------------------------------------------------------

def guard_fee(initial_entropy_bits, represented):
    return initial_entropy_bits / (represented - 1) if represented >= 2 else None


def guard_choice(proposal, reference, fee, balance):
    triggered = fee is None or balance + proposal['information'] < fee
    if triggered:
        if reference is None:
            raise RuntimeError('guard triggered without a top-two reference question')
        chosen = dict(reference)
        after = balance + chosen['information']
    else:
        chosen = dict(proposal)
        after = balance + chosen['information'] - fee
    if after < 0:
        raise ArithmeticError('negative information balance')
    changed = (chosen['pa'], chosen['pb']) != (proposal['pa'], proposal['pb'])
    chosen.update(balance_before=balance, balance_after=after, guard_triggered=triggered,
                  actual_pair_changed=changed, proposal_pa=proposal['pa'], proposal_pb=proposal['pb'],
                  proposal_information=proposal['information'], proposal_score=proposal['score'],
                  reference_pa=None if reference is None else reference['pa'],
                  reference_pb=None if reference is None else reference['pb'],
                  reference_information=None if reference is None else reference['information'])
    return chosen, after


def mass_guard_threshold(delta, represented, scale=1.0):
    """delta/(n-1): before the stop the runner-up always has more top-1 mass than this."""
    return scale * delta / (represented - 1) if represented >= 2 else None


def mass_guard_choice(proposal, mass_a, mass_b, threshold, reference_of):
    """Entropy-free guard: ask the proposal iff both of its candidates have top-1
    posterior mass >= threshold; otherwise ask the posterior top-two question.
    reference_of() is called only when the guard triggers."""
    triggered = threshold is None or min(mass_a, mass_b) < threshold
    reference = reference_of() if triggered else None
    chosen = dict(reference if triggered else proposal)
    changed = (chosen['pa'], chosen['pb']) != (proposal['pa'], proposal['pb'])
    chosen.update(guard_triggered=triggered, actual_pair_changed=changed, guard_rule='mass',
                  guard_threshold=threshold, proposal_pa=proposal['pa'], proposal_pb=proposal['pb'],
                  proposal_mass_a=float(mass_a), proposal_mass_b=float(mass_b),
                  proposal_score=proposal['score'],
                  reference_pa=None if reference is None else reference['pa'],
                  reference_pb=None if reference is None else reference['pb'])
    return chosen


# --------------------------------------------------------------------------
# The single loop
# --------------------------------------------------------------------------

def run_session(backend, config, answer, on_step=None):
    """Certify -> build pool -> choose -> ask -> update, for any (theta, delta).

    backend.certify(trace)            -> dict(decision='return'|'continue'|'abstain',
                                              candidate=..., status=...)
    backend.pool(trace, need_information) -> list of row dicts with pa, pb,
                                              information, expected_exits
    backend.reference_row(trace)      -> row of the posterior top-two question
    backend.guard_fee()               -> information fee per question, or None
    backend.observe(a, b, plus)       -> apply the likelihood update
    answer(a, b, t)                   -> (plus, flip)
    """
    trace, audits = [], []
    balance, returned = 0., None
    mass_rule = config.guard and config.guard_rule == 'mass'
    fee = backend.guard_fee() if config.guard and not mass_rule else None
    while True:
        event = backend.certify(trace)
        audits.append(event)
        decision = event['decision']
        if decision == 'return':
            returned, status = int(event['candidate']), event['status']
            break
        if decision == 'abstain':
            status = event['status']
            break
        if decision != 'continue':
            raise RuntimeError(f'unknown certification decision {decision!r}')
        if len(trace) >= config.qmax:
            status = 'abstained_qmax'
            break
        rows = backend.pool(trace, need_information=config.guard)
        proposal = choose(rows, config.weight, config.tie, config.score)
        if mass_rule:
            mass_a, mass_b = backend.candidate_masses(proposal['pa'], proposal['pb'])
            row = mass_guard_choice(proposal, mass_a, mass_b, backend.mass_guard_threshold(),
                                    lambda: choose([backend.reference_row(trace)], config.weight, config.tie))
        elif config.guard:
            if proposal['information'] is None:
                raise RuntimeError('the guard needs the information of every proposal')
            reference = None
            if fee is None or balance + proposal['information'] < fee:
                reference = choose([backend.reference_row(trace)], config.weight, config.tie)
            row, balance = guard_choice(proposal, reference, fee, balance)
        else:
            row = dict(proposal, guard_triggered=False, actual_pair_changed=False)
        plus, flip = answer(row['pa'], row['pb'], len(trace))
        backend.observe(row['pa'], row['pb'], plus)
        trace.append(dict(t=len(trace) + 1, plus=int(plus), flip=bool(flip), **row))
        if on_step is not None:
            on_step(trace[-1])
    return dict(Q=len(trace), returned=returned, status=status, trace=trace, audits=audits,
                guard_triggers=sum(bool(r['guard_triggered']) for r in trace))


def summarize(results, qmax):
    """Cap-truncated mean: every run that did not return counts as qmax questions."""
    n = len(results)
    returned = [r for r in results if r['returned'] is not None]
    counted = [r['Q'] if r['returned'] is not None else qmax for r in results]
    statuses = {}
    for r in results:
        statuses[r['status']] = statuses.get(r['status'], 0) + 1
    return dict(runs=n, returned=len(returned),
                mean_questions_cap_truncated=float(np.mean(counted)) if n else None,
                seconds_per_question=(sum(r.get('wall_s', 0.) for r in results) /
                                      sum(r['Q'] for r in results)) if sum(r['Q'] for r in results) else None,
                timing_note='Sum of measured online wall times divided by actual questions, not cap penalties. '
                            'Clean includes state-cache reuse and excludes initial engine/geometry construction. '
                            'Noise includes server startup, updates, scoring and certification; excludes prior-cache generation.',
                cap=qmax, wrong_returns=sum(int(r.get('wrong_return', 0)) for r in results),
                not_returned=[dict(trial=r.get('trial'), status=r['status'], asked=r['Q'])
                              for r in results if r['returned'] is None],
                statuses=statuses, max_asked=max((r['Q'] for r in results), default=None),
                guard_triggers=sum(int(r.get('guard_triggers', 0)) for r in results),
                note='Mean counts every unreturned run as `cap` questions; it is not the '
                     'mean number of questions needed for a successful return.')


# --------------------------------------------------------------------------
# Exact-posterior reference backend
# --------------------------------------------------------------------------

class ReferenceBackend:
    """Finite prior of equally likely atoms u; the posterior is exact.

    This backend has NO theta-specific code path. It exists to show, and to
    test, that the rules above reduce to the clean procedure at theta = 0:
    weights become 0/1, the list becomes the surviving candidates, expected
    exits become expected eliminations, and the stop becomes "one candidate
    left". It is a specification aid, not the production sampler.
    """

    def __init__(self, C, atoms, config):
        self.C = np.asarray(C, dtype=float)
        self.U = np.asarray(atoms, dtype=float)
        self.config = config
        labels = np.empty(len(self.U), dtype=int)
        for start in range(0, len(self.U), 4096):
            labels[start:start + 4096] = (self.U[start:start + 4096] @ self.C.T).argmax(axis=1)
        self.ids = np.unique(labels)
        self.local = np.searchsorted(self.ids, labels)
        self.weights = np.full(len(self.U), 1. / len(self.U))
        self.asked = []
        self.votes = {}
        self._utility = {}
        initial = self.mass()
        positive = initial[initial > 0]
        self.initial_entropy = -float(np.dot(positive, np.log2(positive)))
        self.represented = int(positive.size)

    def utility(self, point):
        if point not in self._utility:
            self._utility[point] = self.U @ self.C[point]
        return self._utility[point]

    def mass(self):
        return np.bincount(self.local, weights=self.weights, minlength=len(self.ids))

    def guard_fee(self):
        return guard_fee(self.initial_entropy, self.represented)

    def certify(self, trace):
        mass = self.mass()
        best = rank_candidates(mass, self.ids)[0]
        others = float(np.delete(mass, best).sum())   # exactly 0 once all rivals are excluded
        allowed = self.config.delta
        if self.config.noise_model != 'exact':
            groups = [(a, b, p, m) for (a, b), (p, m) in self.votes.items()]
            allowed = budget_as_float(return_error_budget(self.config, groups))
        good = others <= allowed * float(mass.sum())
        return dict(decision='return' if good else 'continue', candidate=int(self.ids[best]),
                    status='certified_exact_posterior' if good else 'posterior_below_threshold',
                    posterior=float(mass[best] / mass.sum()), allowed_error=float(allowed), Q=len(trace))

    def _row(self, a, b):
        theta, mass = self.config.theta, self.mass()
        prefers_a = self.utility(a) >= self.utility(b)
        clean_plus = np.bincount(self.local, weights=self.weights * prefers_a, minlength=len(self.ids))
        plus, minus = joint_answer_masses(mass, clean_plus, theta)
        p_plus = float(plus.sum() / (plus.sum() + minus.sum()))
        info = max(0., float(information_bits(mass, p_plus, plus, minus)))
        row = dict(pa=int(a), pb=int(b), information=info,
                   **expected_exits(mass, plus, minus, theta, ids=self.ids))
        # At theta = 0 an answer of probability 0 or 1 is already known.
        row['determined'] = bool(theta == 0 and min(p_plus, 1 - p_plus) == 0)
        return row

    def pool(self, trace, need_information=False):
        mass = self.mass()
        pairs = pool_pairs(mass, self.ids, self.asked, self.config.top_k, active=mass > 0)
        return [self._row(a, b) for a, b in pairs]

    def reference_row(self, trace):
        mass = self.mass()
        order = rank_candidates(mass, self.ids, active=mass > 0)
        return self._row(*sorted((int(self.ids[order[0]]), int(self.ids[order[1]]))))

    def observe(self, a, b, plus):
        agree = (self.utility(a) >= self.utility(b)) == bool(plus)
        self.weights = self.weights * likelihood_weights(agree, self.config.theta)
        total = self.weights.sum()
        if not total > 0:
            raise RuntimeError('the answer contradicts every atom of the prior')
        self.weights /= total
        self.asked.append((min(a, b), max(a, b)))
        votes = self.votes.setdefault((min(a, b), max(a, b)), [0, 0])
        votes[0 if bool(plus) == (a < b) else 1] += 1
