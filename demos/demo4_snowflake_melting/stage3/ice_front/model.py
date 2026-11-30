"""Directional P1 ice-front reconstruction on material edges, with exact nodal ice mass."""
import csv
import ctypes as ct
from functools import lru_cache
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

@lru_cache(maxsize=1)
def kernel():
    src=Path(__file__).with_name("connected_front.cpp")
    suffix=".dylib" if sys.platform=="darwin" else ".so"
    dll=Path(tempfile.gettempdir())/("snowform_s3_front_"+hashlib.sha256(src.read_bytes()).hexdigest()[:14]+suffix)
    if not dll.exists():
        subprocess.run(["c++","-std=c++17","-O3","-fPIC","-dynamiclib" if sys.platform=="darwin" else "-shared",
                        str(src),"-o",str(dll)],check=True)
    fn=ct.CDLL(str(dll)).connected_front
    arr=lambda t:np.ctypeslib.ndpointer(dtype=t,flags="C_CONTIGUOUS")
    i=ct.c_int
    fn.argtypes=[i,i,arr("i4"),arr("f8"),arr("f8"),i,i,arr("i4"),arr("f8"),arr("i4"),arr("i4"),arr("i4")]
    fn.restype=i
    return fn


def exposure_start(integration_ledger,reported_end):
    """The reference fraction is measured at the start of the accepted native step.
    Place extra within-step sunrise observations on that same continuous front.
    """
    with Path(integration_ledger).open() as fp:times=np.array([float(r["t_phys_s"]) for r in csv.DictReader(fp)])
    start=np.full_like(reported_end,np.inf)
    finite=np.isfinite(reported_end)
    j=np.searchsorted(times,reported_end[finite])
    assert np.allclose(times[j],reported_end[finite],rtol=0,atol=1e-8)
    start[finite]=times[np.maximum(0,j-1)]
    return start


def prepare_material_directions(crystal,rows,root):
    """Use the first observed extinction time as an offline melt-front normal.
    Ties, including ice still present in the final state, retain tangential support.
    Weights are fixed over the replay; geometry cannot grow as neighbors recede.
    """
    end=rows[-1]["t_phys_s"];t=np.full(crystal.n,np.inf)
    for row in rows:
        with np.load(root/row["thermal_file"]) as data:
            exhausted=data["ice_fraction"]<=0
        t[exhausted & np.isinf(t)]=row["t_phys_s"]
    # Right-censored arrival time. At the sampling limit all unexhausted neighbours tie.
    t[np.isinf(t)]=end+max(1.,end-rows[-2]["t_phys_s"])
    tri=crystal.tri
    diff=np.maximum(t[tri][:,:,None]-t[tri][:,None,:],0.)
    maximum=np.zeros(crystal.n)
    np.maximum.at(maximum,tri.ravel(),diff.max(axis=2).ravel())
    direction=np.divide(diff,maximum[tri][:,:,None],out=np.zeros_like(diff),where=maximum[tri][:,:,None]>0)
    # A smooth tangential-to-normal transition on the one-ring. The fastest
    # outward direction has weight zero, the entire inward half-space has one.
    crystal.edge_inward_weight=1-direction**2*(3-2*direction)
    return crystal.edge_inward_weight


def footprint(crystal,fraction,exposure):
    tri=crystal.tri;n=crystal.n;nt=len(tri)
    onset=np.where(np.isnan(exposure),fraction,np.maximum(exposure,fraction))
    radius=np.cbrt(np.divide(fraction,onset,out=np.zeros(n),where=onset>0))
    r=radius[tri]
    # The edge towards a fully depleted neighbour recedes as the original free front.
    # Connected live neighbours share a positive thickness between their nodes.
    # As the neighbour vanishes the directional reach approaches the dry-edge limit.
    reach=r[:,:,None]+(1-r[:,:,None])*crystal.edge_inward_weight
    for k in range(3):reach[:,k,k]=1.
    # Each positive affine tent has a triangular base of area A*reach_ij*reach_ik.
    # One amplitude per material node makes adjacent triangles agree exactly on their edge.
    integrated=np.prod(reach,axis=2)*crystal.area[:,None]/3
    support=np.bincount(tri.ravel(),weights=integrated.ravel(),minlength=n)
    node_area=np.bincount(tri.ravel(),weights=np.repeat(crystal.area/3,3),minlength=n)
    target=crystal.h0*fraction*node_area
    amp=np.divide(target,support,out=np.zeros(n),where=support>0)
    assert np.max(abs(amp*support-target))<1e-25
    slope=np.divide(1.,reach,out=np.ones_like(reach),where=reach>0)-1.
    touched=np.any((np.max(slope,axis=2)>1e-11)&(amp[tri]>0),axis=1);ctri=int(touched.sum())
    maxnew=max(12*ctri,1);maxface=nt+15*ctri
    newown=np.empty(maxnew,'i4');bary=np.empty((maxnew,3))
    faces=np.empty((maxface,3),'i4');owner=np.empty(maxface,'i4');counts=np.zeros(2,'i4')
    flag=kernel()(n,nt,np.ascontiguousarray(tri,"i4"),slope,amp,maxnew,maxface,newown,bary,faces,owner,counts)
    if flag:raise ValueError(f"front arrangement allocation {flag}")
    nv,nf=counts
    rows_tri=newown[:nv];source=tri[rows_tri];b=bary[:nv]
    material_xy=crystal.xy
    used,inv=np.unique(faces[:nf],return_inverse=True)
    ff=inv.reshape(-1,3).astype("i4")
    rows=np.vstack([crystal.base,np.einsum('nki,nk->ni',crystal.base[source],b)])
    if getattr(crystal,"fair_rim",False):
        from rim_fairing import smooth_boundary,signed_area
        mid=(rows[used,2]+rows[used,5])/2
        surface=np.column_stack([rows[used,:2],mid])
        disp,info=smooth_boundary(crystal,surface,ff,used,source,b,fraction)
        moved=crystal.xy+disp[:,:2]
        actual_area=signed_area(moved[tri])
        norm=np.bincount(tri.ravel(),weights=(np.prod(reach,axis=2)*actual_area[:,None]/3).ravel(),minlength=n)
        amp=np.divide(target,norm,out=np.zeros(n),where=norm>0)
        assert np.max(abs(amp*norm-target))<1e-25
        # Translate an entire material column by the same vertical correction.
        # All internal ice and cavity thicknesses remain exactly the solved ones.
        rows[:n,2:]+=disp[:,2,None]
        rows[n:,2:]+=np.einsum("ni,ni->n",disp[source,2],b)[:,None]
        rows[:n,:2]=moved
        rows[n:,:2]=np.einsum('nki,nk->ni',moved[source],b)
        crystal.fairing_metrics=info
    phi=b-np.einsum('nij,nj->ni',slope[rows_tri],b)
    znew=np.sum(amp[source]*np.where(phi>1e-11,phi,0),axis=1)
    h=np.r_[amp,znew];h[h<2e-13]=0
    maxabove=float(np.max(h[used]-(rows[used,5]-rows[used,2]-rows[used,4]+rows[used,3]),initial=0))
    cutvol=(crystal.area[touched]*(fraction*crystal.h0)[tri[touched]].mean(1)).sum()
    return rows[used],h[used],inv.reshape(-1,3).astype('i4'),owner[:nf],ctri,float(cutvol),maxabove,used
