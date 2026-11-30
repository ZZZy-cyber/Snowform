"""Analytic moving positive-part basis and its exact planar surface triangulation."""
import ctypes
from functools import lru_cache
from pathlib import Path
import subprocess
import sys
import tempfile
import hashlib
import numpy as np


@lru_cache(maxsize=1)
def kernel():
    src=Path(__file__).with_name('front.cpp')
    digest=hashlib.sha256(src.read_bytes()).hexdigest()[:12]
    lib=Path(tempfile.gettempdir())/('snowform_d4_front_'+digest+('.dylib' if sys.platform=='darwin' else '.so'))
    if not lib.exists():
        flag='-dynamiclib' if sys.platform=='darwin' else '-shared'
        subprocess.run(['c++','-std=c++17','-O2','-fPIC',flag,str(src),'-o',str(lib)],check=True)
    fun=ctypes.CDLL(str(lib)).build_front
    ip=np.ctypeslib.ndpointer(dtype='i4',flags='C_CONTIGUOUS')
    fp=np.ctypeslib.ndpointer(dtype='f8',flags='C_CONTIGUOUS')
    I=ctypes.c_int
    fun.argtypes=[I,I,ip,fp,fp,I,I,ip,fp,ip,ip,ip]
    fun.restype=I
    return fun


def reconstruct_footprint(crystal, fraction, exposure):
    tri,n=crystal.tri,crystal.n
    # At exposure, s = f*, the nodal mass fraction immediately before its
    # neighborhood opened. Unexposed nodes use the ordinary P1 basis.
    s=np.where(np.isnan(exposure),fraction,exposure)
    s=np.maximum(s,fraction)
    q=np.divide(fraction,s,out=np.zeros(n),where=s>0)
    cut=1.-np.cbrt(q)
    coeff=crystal.h0*s
    cut[fraction==0]=1
    touched=np.any(((cut>1e-11)&(cut<1)&(coeff>0))[tri],axis=1)
    ncut=int(touched.sum())
    maxnew=max(12*ncut,1)
    maxface=len(tri)+15*ncut
    extra_owner=np.empty(maxnew,dtype='i4')
    bary=np.empty((maxnew,3))
    tris=np.empty((maxface,3),dtype='i4')
    own=np.empty(maxface,dtype='i4')
    counts=np.zeros(2,dtype='i4')
    code=kernel()(n,len(tri),np.ascontiguousarray(tri,dtype='i4'),cut,coeff,maxnew,maxface,
                  extra_owner,bary,tris,own,counts)
    if code:
        raise RuntimeError(f'front arrangement allocation ({code})')
    nnew,nface=counts
    tris,own=tris[:nface],own[:nface]
    source=tri[extra_owner[:nnew]]
    w=bary[:nnew]
    rows=np.vstack([crystal.base,np.einsum('tvi,tv->ti',crystal.base[source],w)])
    delta=w-cut[source]
    delta=np.where(delta>2e-11,delta,0.)
    height=np.r_[coeff*(1-cut),np.sum(coeff[source]*delta,axis=1)]
    # Numerical snap only, under 0.2 picometres for the frozen specimen.
    height=np.where(height>2e-13,height,0)
    used,inv=np.unique(tris,return_inverse=True)
    h0=rows[:,5]-rows[:,2]-(rows[:,4]-rows[:,3])
    above=float(max(0,np.max(height[used]-h0[used])))
    cutvol=(crystal.area[touched]*(fraction*crystal.h0)[tri[touched]].mean(1)).sum()
    return rows[used],height[used],inv.reshape(-1,3).astype('i4'),own,ncut,float(cutvol),above,used


class ExposureHistory:
    def __init__(self,crystal):
        self.edges=crystal.unique_edges
        self.onset=np.full(crystal.n,np.nan)
        self.previous=np.ones(crystal.n)
        self.n=crystal.n

    def step(self, fraction):
        a,b=self.edges.T
        dry=fraction<=0
        exposed=np.zeros(self.n,bool)
        exposed[a[dry[b]]]=True
        exposed[b[dry[a]]]=True
        first=exposed & np.isnan(self.onset)
        self.onset[first]=self.previous[first]
        self.previous=fraction.copy()
        return self.onset
