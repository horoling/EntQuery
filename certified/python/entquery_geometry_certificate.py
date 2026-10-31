"""Bounded exact-geometric posterior certification for four-attribute data.

Only floating facet hints are untrusted; all geometry and acceptance comparisons
are exact. The caller must fall back or keep asking if this calculation fails.
"""
from fractions import Fraction
import hashlib
import json
import time

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import HalfspaceIntersection
import entquery_rational_geometry as g


def comparison(a,b):
    w=[x-y for x,y in zip(a,b)]
    return g.primitive((w[0]-w[3],w[1]-w[3],w[2]-w[3],w[3]))


class GeometryAuditor:
    def __init__(self,C):
        data=np.asarray(C,dtype=float)
        if data.ndim!=2 or data.shape[1]!=4 or len(data)<2:
            raise NotImplementedError('exact geometry currently supports four attributes')
        if not np.all(np.isfinite(data)) or not np.array_equal(data,data.astype(np.float32).astype(float)):
            raise ValueError('geometry requires the same finite float32 database as the SMC backend')
        self.C=data.copy()
        ratios=[[float(v).as_integer_ratio() for v in row] for row in data]
        scale=max(d for row in ratios for n,d in row)
        self.integers=[tuple(n*(scale//d) for n,d in row) for row in ratios]
        self.data_digest=hashlib.sha256(data.astype('<f4').tobytes()).hexdigest()

    def _hints(self,candidate):
        """Optional ordering hints. A missed or incorrect hint affects only speed."""
        difference=self.C-self.C[candidate]
        A=difference[:,:3]-difference[:,3,None];b=difference[:,3]
        lengths=np.linalg.norm(A,axis=1);keep=lengths>0
        A0,b0=A[keep]/lengths[keep,None],b[keep]/lengths[keep]
        A0=np.vstack([A0,-np.eye(3),np.ones((1,3))]);b0=np.r_[b0,np.zeros(3),-1.]
        fit=linprog([0.,0.,0.,-1.],A_ub=np.c_[A0,np.linalg.norm(A0,axis=1)],
            b_ub=-b0,bounds=[(None,None)]*3+[(0,None)],method='highs',options={'time_limit':.5})
        if not fit.success or fit.x[3]<=0:return []
        vertices=HalfspaceIntersection(np.c_[A0,b0],fit.x[:3]).intersections
        residual=vertices@A.T+b
        return list(map(int,np.flatnonzero(np.any(np.abs(residual)<1e-9,axis=0))))

    def _territory(self,candidate,check):
        check()
        planes=[comparison(p,self.integers[candidate]) for p in self.integers]
        if any(not any(p) and i!=candidate for i,p in enumerate(planes)):
            raise NotImplementedError('duplicate proposed point requires explicit tie handling')
        try:hints=self._hints(candidate)
        except Exception:hints=[]
        check();hints=[i for i in hints if i!=candidate];hint_set=set(hints)
        order=hints+[i for i in range(len(planes)) if i not in hint_set and i!=candidate]
        cell=g.simplex();pts=g.vertices(cell);clips=0
        for j,i in enumerate(order):
            if j%32==0:check()
            if all(g.dot(planes[i],p)<=0 for p in pts):continue
            cell,_=g.split(cell,planes[i]);clips+=1
            if cell is None:return None,dict(empty=True,exact_clips=clips)
            pts=g.vertices(cell)
        g.validate_polytope(cell)
        for j,plane in enumerate(planes):
            if j%32==0:check()
            if any(g.dot(plane,p)>0 for p in pts):
                raise ArithmeticError('territory violates a database constraint')
        return cell,dict(vertices=len(pts),faces=len(cell),exact_clips=clips,
                         all_database_constraints_checked=len(planes))

    def certify(self,candidate,groups,theta,delta=.01,bits=128,budget_s=5.,max_cells=20000):
        started=time.perf_counter()
        if not 0<=candidate<len(self.C):raise ValueError('invalid candidate')
        theta=Fraction.from_float(float(theta));delta=Fraction(str(delta))
        if not 0<theta<Fraction(1,2) or not 0<delta<1:raise ValueError('invalid risk parameters')
        if bits<64 or budget_s<0 or max_cells<1:raise ValueError('invalid compute parameters')
        def check():
            if time.perf_counter()-started>budget_s:raise TimeoutError('geometric time budget exceeded')
        planes=[];votes=0;canonical=[]
        for a,b,p,m in groups:
            if not (0<=a<len(self.C) and 0<=b<len(self.C) and a!=b and p>=0 and m>=0):
                raise ValueError('invalid history group')
            canonical.append([int(a),int(b),int(p),int(m)]);votes+=p+m
            if p==m:continue
            plane=comparison(self.integers[a],self.integers[b])
            if not any(plane):raise NotImplementedError('duplicate comparison needs tie-aware likelihood')
            if p<m:plane=tuple(-v for v in plane)
            planes.append((plane,abs(p-m)))
        cell,territory=self._territory(candidate,check)
        numerator=denominator=None
        if cell is None:lo=hi=Fraction()
        else:
            denominator=g.integrate(g.simplex(),planes,theta,bits,validate=True,
                                    check_budget=check,max_cells=max_cells)
            numerator=g.integrate(cell,planes,theta,bits,validate=True,
                                  check_budget=check,max_cells=max_cells)
            lo=Fraction(numerator['lower'],denominator['upper'])
            hi=min(Fraction(1),Fraction(numerator['upper'],denominator['lower']))
            if not 0<=lo<=hi<=1:raise ArithmeticError('invalid posterior interval')
        threshold=1-Fraction(9,10)*delta
        status='certified_geometry' if lo>=threshold else 'posterior_below_threshold' if hi<threshold else 'unresolved_geometry'
        return dict(method='exact_geometry',status=status,certified=lo>=threshold,
                    candidate=int(candidate),Q=int(votes),theta_exact=str(theta),bits=bits,
                    posterior_lower=str(lo),posterior_upper=str(hi),threshold=str(threshold),
                    probability_display=float((lo+hi)/2),numerator=numerator,denominator=denominator,
                    territory=territory,data_float32_sha256=self.data_digest,
                    grouped_history_sha256=hashlib.sha256(json.dumps(canonical,separators=(',',':')).encode()).hexdigest(),
                    seconds=time.perf_counter()-started,
                    scope='Uniform simplex prior, known independent flip noise; exact stored float32 data.')
