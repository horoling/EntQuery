"""Focused arithmetic/geometry checks; no synthetic user experiments."""
from fractions import Fraction
import random
import entquery_rational_geometry as g


def main():
    base=g.simplex()
    g.validate_polytope(base)
    assert g.exact_volume(base)==Fraction(1,6)
    assert g.split(base,(0,0,0,0))==(None,base)
    assert g.split(base,(0,0,0,-1))==(base,None)
    assert g.split(base,(0,0,0,1))==(None,base)
    rng=random.Random(20261031)
    cases=0
    for _ in range(100):
        cell=base
        for __ in range(8):
            plane=tuple(rng.randrange(-10,11) for j in range(4))
            if not any(plane[:3]):
                continue
            neg,pos=g.split(cell,plane)
            children=[x for x in (neg,pos) if x is not None]
            assert sum((g.exact_volume(x) for x in children),Fraction())==g.exact_volume(cell)
            for child in children:
                g.validate_polytope(child)
                vol=g.exact_volume(child)
                lo,hi=g.volume_bounds(child,128)
                assert Fraction(lo,2**128)<=vol<=Fraction(hi,2**128)
            cell=rng.choice(children)
            cases+=1
    for exponent in (5,50,150):
        neg,pos=g.split(base,(2**exponent,0,0,-1))
        for part in (neg,pos):
            g.validate_polytope(part)
        assert g.exact_volume(pos)==Fraction((2**exponent-1)**3,6*2**(3*exponent))
        assert g.exact_volume(neg)+g.exact_volume(pos)==Fraction(1,6)
    theta=Fraction(1,20)
    result=g.integrate(base,[((2,0,0,-1),1)],theta,validate=True,exact_cross_check=True)
    target=Fraction(1,48)+Fraction(7,48)/19
    assert Fraction(result['lower'],2**128)<=target<=Fraction(result['upper'],2**128)
    print(dict(passed=True,random_exact_conservation_checks=cases,
               thin_cut_exponents=[5,50,150],analytic_likelihood_check=True))


if __name__=='__main__':main()
