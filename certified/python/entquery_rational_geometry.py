"""Experimental certified 3D integration for uniform-simplex utility priors.

Topology, signs and intersections use arbitrary-precision integers. A vertex
(X,Y,Z,W), W>0, represents (X/W,Y/W,Z/W). Each polygon is ordered outwards.
Volume and likelihood sums use outward-rounded fixed-point rational intervals.
There are no numerical tolerances in the trusted geometric operations.
"""
from fractions import Fraction
from functools import reduce
from math import gcd
from hashlib import sha256


def fraction_digest(value):
    """Canonical digest without decimal conversion of very large integers."""
    digest=sha256()
    for number in (value.numerator,value.denominator):
        payload=number.to_bytes(max(1,(number.bit_length()+7)//8),'big')
        digest.update(len(payload).to_bytes(8,'big'));digest.update(payload)
    return digest.hexdigest()


def primitive(values):
    values = tuple(int(x) for x in values)
    divisor = reduce(gcd, values)
    return tuple(x//divisor for x in values) if divisor else values


def vertex(values):
    p = primitive(values)
    if p[3] < 0:
        p = tuple(-x for x in p)
    if p[3] == 0:
        raise ArithmeticError('intersection at infinity')
    return p


def dot(plane, p):
    return sum(a*b for a,b in zip(plane,p))


def det(a,b,c):
    return (a[0]*(b[1]*c[2]-b[2]*c[1])
            -a[1]*(b[0]*c[2]-b[2]*c[0])
            +a[2]*(b[0]*c[1]-b[1]*c[0]))


def vertices(faces):
    return set(p for face in faces for p in face)


def simplex():
    o,x,y,z = (0,0,0,1),(1,0,0,1),(0,1,0,1),(0,0,1,1)
    return ((o,y,x),(o,x,z),(o,z,y),(x,y,z))


def projected_hull(points, normal):
    """Exact planar convex hull, retaining collinear boundary vertices."""
    drop = next(i for i in range(3) if normal[i])
    a,b = (drop+1)%3,(drop+2)%3
    points = sorted(set(points),key=lambda p:(Fraction(p[a],p[3]),Fraction(p[b],p[3])))
    def turn(p,q,r):
        return det((p[a],p[b],p[3]),(q[a],q[b],q[3]),(r[a],r[b],r[3]))
    def half(seq):
        hull = []
        for p in seq:
            while len(hull)>=2 and turn(hull[-2],hull[-1],p)<0:
                hull.pop()
            hull.append(p)
        return hull
    hull = half(points)[:-1]+half(list(reversed(points)))[:-1]
    if len(set(hull)) != len(hull) or len(hull)<3:
        raise ArithmeticError('non-polygon cap in full-dimensional cut')
    return tuple(hull if normal[drop]>0 else reversed(hull))


def split(faces, plane):
    """Return (plane<=0 part, plane>=0 part); zero-volume sides are None."""
    values = {p:dot(plane,p) for p in vertices(faces)}
    lo,hi = min(values.values()),max(values.values())
    if lo>=0:
        return None,faces
    if hi<=0:
        return faces,None
    neg,pos,cap = [],[],set(p for p,v in values.items() if v==0)
    intersections = {}
    for face in faces:
        left,right = [],[]
        for i,p in enumerate(face):
            q = face[(i+1)%len(face)]
            fp,fq = values[p],values[q]
            if fp<=0:
                left.append(p)
            if fp>=0:
                right.append(p)
            if (fp<0<fq) or (fq<0<fp):
                key = tuple(sorted((p,q)))
                v = intersections.get(key)
                if v is None:
                    v = vertex(tuple(fp*qj-fq*pj for pj,qj in zip(p,q)))
                    if dot(plane,v)!=0:
                        raise ArithmeticError('intersection not on cutting plane')
                    intersections[key] = v
                left.append(v);right.append(v);cap.add(v)
        if len(left)>=3:
            neg.append(tuple(left))
        if len(right)>=3:
            pos.append(tuple(right))
    polygon = projected_hull(cap,plane[:3])
    neg.append(polygon);pos.append(tuple(reversed(polygon)))
    return tuple(neg),tuple(pos)


def volume_bounds(faces,bits=128):
    """Integers L,U such that L/2**bits <= volume <= U/2**bits.

    Outward faces give signed volume sum det(a,b,c)/6. Floor and ceil EVERY
    signed triangle term, including negative terms, before summation.
    """
    lower = upper = 0
    for face in faces:
        a = face[0]
        for i in range(1,len(face)-1):
            b,c = face[i:i+2]
            numerator = det(a,b,c)<<bits
            denominator = 6*a[3]*b[3]*c[3]
            lower += numerator//denominator
            upper += -((-numerator)//denominator)
    if upper<=0:
        raise ArithmeticError('nonpositive volume')
    return max(0,lower),upper


def exact_volume(faces):
    """Independent unrounded aggregation for small validation cases."""
    return sum((Fraction(det(face[0],face[i],face[i+1]),
                         6*face[0][3]*face[i][3]*face[i+1][3])
                for face in faces for i in range(1,len(face)-1)),Fraction())


def validate_polytope(faces):
    """Check closed oriented boundary, coplanarity, and supporting faces."""
    pts = vertices(faces)
    edges = {}
    for face in faces:
        for p,q in zip(face,face[1:]+face[:1]):
            if p==q:
                raise ArithmeticError('zero length edge')
            edges[p,q] = edges.get((p,q),0)+1
        a = face[0]
        normal = None
        for i in range(1,len(face)-1):
            b,c = face[i:i+2]
            ab = tuple(b[j]*a[3]-a[j]*b[3] for j in range(3))
            ac = tuple(c[j]*a[3]-a[j]*c[3] for j in range(3))
            n = (ab[1]*ac[2]-ab[2]*ac[1],ab[2]*ac[0]-ab[0]*ac[2],ab[0]*ac[1]-ab[1]*ac[0])
            if any(n):
                normal = primitive(tuple(x*a[3] for x in n)+(-sum(n[j]*a[j] for j in range(3)),))
                break
        if normal is None:
            raise ArithmeticError('degenerate face')
        if any(dot(normal,p)!=0 for p in face):
            raise ArithmeticError('nonplanar face')
        if any(dot(normal,p)>0 for p in pts):
            raise ArithmeticError('nonconvex or inward face')
    if any(count!=1 or edges.get((q,p))!=1 for (p,q),count in edges.items()):
        raise ArithmeticError('boundary is not a closed oriented manifold')
    if len(pts)-len(edges)//2+len(faces)!=2:
        raise ArithmeticError('Euler characteristic mismatch')


def integrate(initial, groups, theta, bits=128, validate=False, exact_cross_check=False,
              check_budget=None, max_cells=20000):
    """groups = [(integer majority-side plane, vote margin), ...]."""
    cells = [(initial,0)]
    for plane,margin in groups:
        if check_budget:check_budget()
        children = []
        for index,(faces,errors) in enumerate(cells):
            if check_budget and index%32==0:check_budget()
            neg,pos = split(faces,plane)
            if neg is not None:
                children.append((neg,errors+margin))
            if pos is not None:
                children.append((pos,errors))
            if len(children)>max_cells:
                raise TimeoutError('geometric cell budget exceeded')
        cells = children
    ratio = theta/(1-theta)
    powers = {e:ratio**e for _,e in cells}
    lower=upper=volume_lower=volume_upper=0
    exact_integral=exact_partition_volume=Fraction()
    for index,(faces,errors) in enumerate(cells):
        if check_budget and index%32==0:check_budget()
        if validate:
            validate_polytope(faces)
        lo,hi = volume_bounds(faces,bits)
        volume_lower+=lo;volume_upper+=hi
        weight = powers[errors]
        lower += lo*weight.numerator//weight.denominator
        upper += -((-hi*weight.numerator)//weight.denominator)
        if exact_cross_check:
            pts=vertices(faces)
            reconstructed_errors=0
            for plane,margin in groups:
                signs=[dot(plane,p) for p in pts]
                if min(signs)<0:
                    if max(signs)>0:
                        raise ArithmeticError('leaf crosses history plane')
                    reconstructed_errors+=margin
            if reconstructed_errors!=errors:
                raise ArithmeticError('incorrect leaf likelihood')
            vol=exact_volume(faces)
            if not Fraction(lo,1<<bits)<=vol<=Fraction(hi,1<<bits):
                raise ArithmeticError('outward volume bound failure')
            exact_partition_volume+=vol
            exact_integral+=vol*weight
    original_lo,original_hi = volume_bounds(initial,bits)
    if max(original_lo,volume_lower)>min(original_hi,volume_upper):
        raise ArithmeticError('volume conservation interval mismatch')
    if lower<=0 or upper<lower:
        raise ArithmeticError('unresolved integral')
    if exact_cross_check:
        if exact_partition_volume!=exact_volume(initial):
            raise ArithmeticError('EXACT volume conservation failure')
        if not Fraction(lower,1<<bits)<=exact_integral<=Fraction(upper,1<<bits):
            raise ArithmeticError('EXACT integral outside enclosure')
    return dict(lower=lower,upper=upper,bits=bits,cells=len(cells),
                exact_cross_check_passed=exact_cross_check,
                exact_integral_sha256=fraction_digest(exact_integral) if exact_cross_check else None,
                partition_volume_lower=volume_lower,partition_volume_upper=volume_upper,
                initial_volume_lower=original_lo,initial_volume_upper=original_hi)
