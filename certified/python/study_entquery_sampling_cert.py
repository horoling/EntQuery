"""Grouped likelihood and rationally verified rejection-envelope helpers."""
from collections import defaultdict
from fractions import Fraction
import numpy as np
from scipy.optimize import linprog

def groups_from_rows(rows):
    counts=defaultdict(lambda:[0,0])
    for row in rows:
        a,b,y=row['pa'],row['pb'],row['plus']
        if a>b:a,b,y=b,a,1-y
        counts[a,b][y]+=1
    return [(a,b,x[1],x[0]) for (a,b),x in counts.items()]

def lower_bound(C,groups):
    """Integer lower bound on majority errors using verified rational cores."""
    weights=np.array([abs(p-m) for a,b,p,m in groups],dtype=int)
    W=np.array([(C[a]-C[b])*(1 if p>m else -1) for a,b,p,m in groups])
    for g,(a,b,p,m) in enumerate(groups):
        sign=1 if p>m else -1
        assert all(Fraction(float(W[g,j]))==sign*(Fraction(float(C[a,j]))-Fraction(float(C[b,j]))) for j in range(C.shape[1]))
    cores=[];total=0
    while np.any(weights>0):
        ids=np.flatnonzero(weights>0);A=W[ids];scale=np.max(abs(A),axis=1);A=A/scale[:,None];size=len(ids)
        fit=linprog(np.r_[np.zeros(size),-1.],A_ub=np.c_[A.T,np.ones(C.shape[1])],b_ub=np.zeros(C.shape[1]),
            A_eq=[np.r_[np.ones(size),0.]],b_eq=[1.],bounds=[(0,None)]*size+[(None,None)],method='highs')
        if not fit.success or fit.x[-1]<=0:break
        coefficients=[Fraction(float(v/scale[i])).limit_denominator(10**12) for i,v in enumerate(fit.x[:-1])]
        if not any(x>0 for x in coefficients):break
        sums=[sum((coefficient*Fraction(float(W[index,j])) for index,coefficient in zip(ids,coefficients)),Fraction(0)) for j in range(C.shape[1])]
        if not all(x<=0 for x in sums):break
        core=[int(ids[i]) for i,x in enumerate(coefficients) if x>0];capacity=int(min(weights[core]));weights[core]-=capacity;total+=capacity
        cores.append(dict(indices=core,capacity=capacity,
            rational_coefficients={int(ids[i]):str(x) for i,x in enumerate(coefficients) if x>0},
            exact_coordinate_sums=[str(x) for x in sums]))
    return total,cores
