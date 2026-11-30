"""Robust projected-facet intersections on fragmented residual supports beyond 50% melt."""
from fractions import Fraction
import numpy as np

# Reuse the existing projected contact finder for well-conditioned pairs.
import support as base
original_overlap=base.overlap_points
repaired_pairs=0


def exact_intersection(p,q):
    """Convex triangle intersection, including closed line and vertex contacts."""
    def exact(x):
        return [(Fraction(float(a)),Fraction(float(b))) for a,b in x[:,:2]]
    def det(a,b):return a[0]*b[1]-a[1]*b[0]
    def minus(a,b):return a[0]-b[0],a[1]-b[1]
    def orient(a,b,c):return det(minus(b,a),minus(c,a))
    def edges(P):return list(zip(P,P[1:]+P[:1]))
    def inside(pt,P):
        o=[orient(a,b,pt) for a,b in edges(P)]
        return min(o)>=0 or max(o)<=0
    P,Q=exact(p),exact(q)
    out={v for v in P if inside(v,Q)}|{v for v in Q if inside(v,P)}
    for a,b in edges(P):
        ab=minus(b,a)
        for c,d in edges(Q):
            cd=minus(d,c);den=det(ab,cd)
            if not den:continue
            ac=minus(c,a);t=det(ac,cd)/den;u=det(ac,ab)/den
            if 0<=t<=1 and 0<=u<=1:out.add((a[0]+t*ab[0],a[1]+t*ab[1]))
    return np.asarray(sorted(out),dtype=float).reshape(-1,2)


def overlap_points(p,q):
    global repaired_pairs
    out=original_overlap(p,q)
    if not len(out):return out
    if min(base.bary(out,p).min(),base.bary(out,q).min())>=-3e-9:return out
    repaired_pairs+=1
    return exact_intersection(p,q)


def install():
    base.overlap_points=overlap_points
