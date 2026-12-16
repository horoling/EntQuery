"""Exact certificate for Appendix C. Python 3, no inputs, no simulation.

Adapted from audit_fixed90_mass_guard_2d_20261124.py. A common third
attribute makes the relevant ratio u1/(u1+u2) uniform under the simplex
prior while applying the report's d>2 question pool. The two histories
suffice even if every other user/answer history returns correctly.
"""
from fractions import Fraction as F
from itertools import accumulate, combinations
from bisect import bisect_right

UNIT = 10_000_000
A = 30
widths = (131, *([161]*29), 9896000, *([159]*620), 330, 290)
n = len(widths)
edges = (0, *accumulate(widths))
assert n == 653 and edges[-1] == UNIT
theta, delta = F(1,20), F(1,100)
guard = F(1,100)*delta/(n-1)


def construct():
    # Line i has slope m[i] and intercept b[i] in x = UNIT*u1/(u1+u2).
    h = [F(0)] + [F(1)]*(n-1)
    h[651] = F(10**9)
    h[1] = sum(h[j]*(edges[j]-edges[31]) for j in range(2,652))/(edges[31]-edges[1])
    assert min(h[1:]) > 0
    m = list(accumulate(h))
    b = list(accumulate(-h[i]*edges[i] for i in range(n)))
    points = [(b[i]+UNIT*m[i], b[i], F(0)) for i in range(n)]
    lo = min(map(min,points))
    hi = max(map(max,points))
    return [tuple((x-lo)/(hi-lo) for x in p) for p in points]


points = construct()


def cut(pair):
    i,j = pair
    a,b,z = points[i]
    c,d,v = points[j]
    assert i < j and z == v and c-d > a-b
    return UNIT*(b-d)/((c-d)-(a-b))


def select(weights, history=()):
    # The two states have constant density on each winner interval.
    prefix = (0,*accumulate(weights))
    total = prefix[-1]
    order = sorted(range(n), key=lambda i:(-weights[i],i))
    assert weights[order[0]] < (1-delta)*total
    eligible = [i for i in order if 100*UNIT*weights[i] > widths[i]*total]
    assert len(eligible) == n
    pool = set(combinations(sorted(eligible[:32]),2)) | set(history) | {tuple(sorted(order[:2]))}
    scores = {}
    for pair in pool:
        x = cut(pair)
        j = bisect_right(edges,x)-1
        left,mid,right = prefix[j],weights[j],total-prefix[j+1]
        f = (x-edges[j])/widths[j]
        s = (left+mid*f)/total
        # Eq. (1), with probability of a truthful left vote 1, f, 0
        # for intervals before, containing, and after the crossing.
        scores[pair] = (1-2*theta)*(left*(1-s)+mid*abs(f-s)+right*s)/total
    q,second = sorted(pool,key=scores.get,reverse=True)[:2]
    gap = scores[q]-scores[second]
    assert gap > F(1,10**10)
    assert min(weights[i] for i in q) >= guard*total
    print('pairs',len(pool),'winner',q,'cut',cut(q),'score',float(scores[q]),'gap',float(gap))
    return q


def update(weights,q,left):
    x = cut(q)
    assert x in edges
    return tuple(w*(19 if (edges[i+1]<=x)==left else 1) for i,w in enumerate(weights))


def audit():
    assert all(cut((i-1,i))==edges[i] for i in range(1,n))
    q = select(widths)
    assert q == (29,30) and cut(q)==4800
    left,right = (update(widths,q,a) for a in (True,False))
    q2 = select(left,(q,))
    assert q2 == (0,651) and cut(q2)==9900800
    both = update(left,q2,True)
    for name,w in [('R',right),('L',left),('LL',both)]:
        p = F(w[A],sum(w))
        assert (p >= 1-delta) == (name!='L')
        print(name,p,float(p))
    nu = F(1,50)
    left_mass,right_mass = F(edges[A],UNIT),1-F(edges[A+1],UNIT)
    wrong_R = nu*left_mass+(1-nu)*right_mass
    wrong_LL = (1-nu)**2*left_mass+nu**2*right_mass
    bound = wrong_R+wrong_LL
    assert bound == F(1019616,100000000) and bound > delta
    print('wrong R, wrong LL, total lower bound',wrong_R,wrong_LL,bound)
    print('accuracy at 2% <=',float(1-bound),'vs >= 99% at 5% by calibrated stopping')


if __name__ == '__main__':
    audit()
