"""Conservative finite-area capillary relaxation near a coarse-to-fine film deposit."""
import ctypes
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import dijkstra,connected_components

GAMMA=.0756
RHO=999.84
_LIB=None

def _kernel():
    global _LIB
    if _LIB is not None:return _LIB
    src=Path(__file__).with_suffix('.cpp')
    import hashlib
    suffix=hashlib.sha256(src.read_bytes()).hexdigest()[:12]
    cache=Path(tempfile.gettempdir())/'snowform-film-relax'
    cache.mkdir(exist_ok=True)
    lib=cache/(f'capillary_{suffix}'+('.dylib' if sys.platform=='darwin' else '.so'))
    if not lib.exists():
        tmp=lib.with_suffix(f'.{os.getpid()}.tmp')
        subprocess.run(['c++','-O3','-std=c++11','-fPIC','-dynamiclib' if sys.platform=='darwin' else '-shared',str(src),'-o',str(tmp)],check=True)
        tmp.replace(lib)
    dll=ctypes.CDLL(str(lib));fn=dll.relax_sheet
    F=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS');I=np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS')
    B=np.ctypeslib.ndpointer(np.uint8,flags='C_CONTIGUOUS')
    fn.argtypes=[ctypes.c_int]*3+[F,F,F,I,I,I,F,B,F,F,F,ctypes.c_int,ctypes.c_double,ctypes.c_double,F]
    fn.restype=ctypes.c_int;_LIB=fn;return fn

def _prominence(z,i,j):
    neighbors=np.full(len(z),-np.inf)
    np.maximum.at(neighbors,i,z[j]);np.maximum.at(neighbors,j,z[i])
    return np.where(np.isfinite(neighbors),z-neighbors,0.)

def pressure_jumps(layer,face_height=None):
    """Substrate plus water are a P1 height graph. Pressure is d(sigma*A)/dV,
    then compared across each actual wet edge to distinguish constant curvature
    from grid-scale curvature noise. Broad equilibrium caps have nearly uniform p.
    """
    h=layer.h if face_height is None else face_height
    t=layer.tri;n=len(h);xy=layer.p[:,:2];u=layer.z+h
    a,b,c=t.T
    du=xy[b]-xy[a];dv=xy[c]-xy[a];z1=u[b]-u[a];z2=u[c]-u[a]
    nx=du[:,1]*z2-dv[:,1]*z1
    ny=dv[:,0]*z1-du[:,0]*z2
    nz=du[:,0]*dv[:,1]-dv[:,0]*du[:,1]
    mag=np.sqrt(nx*nx+ny*ny+nz*nz)
    nx=np.divide(nx,mag,out=np.zeros_like(nx),where=mag>0)
    ny=np.divide(ny,mag,out=np.zeros_like(ny),where=mag>0)
    # Exact variation of true water-air triangle area for a vertical dislocation.
    ga=.5*((dv[:,1]-du[:,1])*nx+(du[:,0]-dv[:,0])*ny)
    gb=.5*(-dv[:,1]*nx+dv[:,0]*ny)
    grad=(np.bincount(a,ga,minlength=n)+np.bincount(b,gb,minlength=n)-
          np.bincount(c,ga+gb,minlength=n))
    pressure=GAMMA*np.divide(grad,layer.area,out=np.zeros(n),where=layer.area>0)
    ed=sparse.triu(layer.graph,k=1,format='coo');i,j=ed.row,ed.col
    wet=(h>3e-6)&(layer.area>0)
    good=wet[i]&wet[j]
    weight=(layer.area[i]*layer.area[j])/np.maximum(layer.area[i]+layer.area[j],1e-50)
    weight*=good
    diff=np.abs(pressure[i]-pressure[j])
    num=np.bincount(i,weight*diff,minlength=n)+np.bincount(j,weight*diff,minlength=n)
    den=np.bincount(i,weight,minlength=n)+np.bincount(j,weight,minlength=n)
    return pressure,np.divide(num,den,out=np.zeros(n),where=den>0)

def relax_layer(layer,iterations=200,reach_m=36e-6,rim_on=True,pressure_relaxation=True):
    """Mutate Layer's h, film_depth and pool_depth, and return SI diagnostics.

    The quadratic fidelity cost protects wavelengths beyond half a 64 µm upstream CV.
    Flux is exchanged only on actual edges with wet endpoints inside the geodesic band.
    Wet topology, solid shape and volume on each connected patch are preserved.
    """
    h=np.asarray(layer.h);z=np.asarray(layer.z);tri=layer.tri;n=len(z);A=layer.area
    wet=h>1.e-12
    upper=sparse.triu(layer.graph,k=1,format='coo');i,j=upper.row,upper.col
    pre=_prominence(z+h,i,j);icepeak=_prominence(z,i,j)
    peak=wet&(pre>2.5e-6)&(pre>np.maximum(icepeak,0.)+.75e-6)
    rim=np.asarray(layer.rim).reshape(-1,2)
    riml=np.zeros(n)
    if rim_on and len(rim):
        length=np.linalg.norm(layer.p[rim[:,1],:2]-layer.p[rim[:,0],:2],axis=1)
        riml=sum(np.bincount(k,length/2,minlength=n) for k in rim.T)
    unbalanced=np.zeros(n,bool)
    if pressure_relaxation:
        _,imbalance=pressure_jumps(layer)
        # A 12-degree Young contact line over the upstream half-cell fixes a pressure
        # comparison scale. Uniform CMC caps are left alone even at high absolute pressure.
        unbalanced=(h>3e-6)&(imbalance>GAMMA*np.sin(np.deg2rad(12.))/reach_m)
    seed=peak|(wet&(riml>0)&(h>1.5e-6))|unbalanced
    stats=dict(peak_before_um=float(np.max(pre[wet],initial=0)*1e6),
        peak_after_um=float(np.max(pre[wet],initial=0)*1e6),triggered_spikes=int(peak.sum()),
        wet_rim_seeds=int((wet&(riml>0)&(h>1.5e-6)).sum()),pressure_seeds=int(unbalanced.sum()),mass_residual_m3=0.,pool_residual_m3=0.,max_patch_residual_m3=0.,
        energy_change_J=0.,edge_transfer_m3=0.,iterations=0,moving_nodes=0)
    if not seed.any():return stats
    dist=dijkstra(layer.graph,indices=np.flatnonzero(seed),min_only=True,limit=reach_m,directed=False)
    movable=np.isfinite(dist)&wet&(A>0)
    edge=movable[i]&movable[j];ii,jj=i[edge],j[edge]
    if not len(ii):return stats
    # Include all incident triangles (also the fixed halo) in the exact area/gravity change.
    f=tri[movable[tri].any(axis=1)]
    ids,inv=np.unique(f,return_inverse=True)
    local=np.full(n,-1,'i4');local[ids]=np.arange(len(ids))
    ii=np.ascontiguousarray(local[ii],'i4');jj=np.ascontiguousarray(local[jj],'i4')
    ft=np.ascontiguousarray(inv.reshape(-1,3),'i4')
    # Micrometre units keep tiny cut-cell dot products numerically well-conditioned.
    pos=np.ascontiguousarray(layer.p[ids,:2]*1e6);zz=np.ascontiguousarray(z[ids]*1e6)
    area=np.ascontiguousarray(A[ids]*1e12);height0=np.ascontiguousarray(h[ids]*1e6);height=height0.copy()
    pool0=np.ascontiguousarray(layer.pool_depth[ids]*1e6);pool=pool0.copy()
    active=np.ascontiguousarray(movable[ids],'u1');perim=np.ascontiguousarray(riml[ids]*1e6)
    output=np.zeros(3)
    steps=_kernel()(len(ids),len(ft),len(ii),pos,zz,area,ft,ii,jj,perim,active,height0,height,pool,iterations,
                    reach_m*1e6,layer.sign*RHO*9.80665/GAMMA*1e-12,output)
    delta=A[ids]*(height-height0)*1e-6
    graph=sparse.coo_matrix((np.ones(len(ii),bool),(ii,jj)),shape=(len(ids),len(ids)))
    _,parts=connected_components(graph,directed=False)
    by_patch=np.bincount(parts,delta);err=float(np.max(abs(by_patch),initial=0))
    if err>max(1e-23,float((A*h).sum())*1e-11) or output[1]>output[0]+1e-5:
        raise ValueError(f'local capillary budget failed, dV={err}, dE={output[1]-output[0]}')
    if height.min(initial=0)<-1e-9 or pool.min(initial=0)<-1e-9 or np.max(pool-height)>1e-8:
        raise ValueError('negative liquid phase allocation')
    layer.h[ids]=height*1e-6
    layer.pool_depth[ids]=np.clip(pool,0,height)*1e-6
    layer.film_depth[ids]=layer.h[ids]-layer.pool_depth[ids]
    after=_prominence(z+layer.h,i,j)
    stats.update(peak_after_um=float(np.max(after[wet],initial=0)*1e6),mass_residual_m3=float(delta.sum()),
           pool_residual_m3=float((A[ids]*(pool-pool0)*1e-6).sum()),max_patch_residual_m3=err,
           energy_change_J=float((output[1]-output[0])*GAMMA*1e-12),edge_transfer_m3=float(output[2]*1e-18),
           iterations=steps,moving_nodes=int(movable.sum()))
    return stats
