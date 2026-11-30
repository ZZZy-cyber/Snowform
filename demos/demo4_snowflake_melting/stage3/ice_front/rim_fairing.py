"""Fit a curved, connected melt perimeter on the original material chart."""
import numpy as np
from scipy import sparse
from scipy.ndimage import gaussian_filter1d
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree


def boundary_edges(f,n):
    edges=np.vstack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]])
    key=np.min(edges,axis=1).astype("i8")*n+np.max(edges,axis=1)
    _,first,num=np.unique(key,return_index=True,return_counts=True)
    return edges[first[num==1]]


def curves(edges,n):
    count=np.bincount(edges.ravel(),minlength=n)
    to=np.full(n,-1,'i4');to[edges[:,0]]=edges[:,1]
    visited=np.zeros(n,bool)
    for seed in np.unique(edges):
        if visited[seed] or count[seed]!=2:continue
        path=[];u=seed
        while u>=0 and not visited[u] and count[u]==2:
            visited[u]=True;path.append(u);u=to[u]
        if u==seed and len(path)>=6:yield np.array(path)


def signed_area(p):
    x=p[:,1]-p[:,0];y=p[:,2]-p[:,0]
    return (x[:,0]*y[:,1]-x[:,1]*y[:,0])*.5


def smooth_boundary(crystal,xyz,f,used,source,bary,local_fraction):
    n=crystal.n;orig=crystal.xy;nv=len(xyz);width=getattr(crystal,"smoothing_um",24.)*1e-6
    edge=boundary_edges(f,nv);m=len(edge)
    if not m:return np.zeros((n,xyz.shape[1])),{}
    # Every boundary point is carried by its original material triangle, even if the
    # heat front split that triangle into more than one polygon.
    fullsrc=np.vstack([np.repeat(np.arange(n)[:,None],3,axis=1),source])
    init_weights=np.zeros((n,3));init_weights[:,0]=1.
    weights=np.vstack([init_weights,bary])[used];ids=fullsrc[used]
    loss=1-local_fraction[ids].min(axis=1)
    rows=[];values=[];importance=[]
    for path in curves(edge,nv):
        p=xyz[path];loops=np.vstack([p,p[:1]])
        ds=np.linalg.norm(np.diff(loops,axis=0),axis=1);s=np.r_[0,np.cumsum(ds)]
        if s[-1]<6*width or loss[path].max()<1e-4:continue
        num=max(12,int(np.ceil(s[-1]/1.5e-6)))
        u=np.arange(num)*s[-1]/num
        grid=np.column_stack([np.interp(u,s,loops[:,k]) for k in range(p.shape[1])])
        target=gaussian_filter1d(grid,width*num/s[-1],axis=0,mode="wrap")
        extended=np.r_[u,s[-1]];closed=np.vstack([target,target[:1]])
        target=np.column_stack([np.interp(s[:-1],extended,closed[:,k]) for k in range(p.shape[1])])
        wet=np.clip(loss[path],0,1);amplitude=wet*wet*(3-2*wet)
        rows.extend(path);values.extend((target-p)*amplitude[:,None]);importance.extend((ds+np.roll(ds,1))*.5/8e-6)
    if not rows:return np.zeros((n,xyz.shape[1])),{}
    rows=np.asarray(rows);dx=np.array(values);importance=np.array(importance)
    # Least-squares extension of the measured boundary correction onto the
    # neighbouring material nodes. Close opposing branches are never coupled.
    P=sparse.coo_matrix((weights[rows].ravel(),(np.repeat(np.arange(len(rows)),3),ids[rows].ravel())),
                         shape=(len(rows),n)).tocsr();P.eliminate_zeros()
    active=np.zeros(n,bool);active[P.indices]=True
    e=crystal.unique_edges
    for _ in range(5):
        touches=active[e].any(axis=1);active[e[touches].ravel()]=True
    interior=np.flatnonzero(active)
    short=e[active[e].any(axis=1)]
    L=sparse.coo_matrix((np.repeat([1.,1.,-1.,-1.],len(short)),(np.r_[short[:,0],short[:,1],short[:,0],short[:,1]],
                np.r_[short[:,0],short[:,1],short[:,1],short[:,0]])),shape=(n,n)).tocsr()[interior][:,interior]
    Q=P[:,interior]
    B=Q.T@sparse.diags(importance)
    M=(B@Q+.048*L+.001*sparse.eye(len(interior))).tocsc()
    disp=np.zeros((n,xyz.shape[1]));disp[interior]=spsolve(M,B@dx)
    # Constrain local Jacobians, including skinny clipped Stage 1 boundary cells.
    # A common smooth deformation of all three material nodes also transports
    # every finer front triangle inside it, so no tiny subtriangle can invert.
    q=crystal.tri;base=signed_area(orig[q]);rat=np.ones(len(q))
    for it in range(32):
        new=signed_area((orig+disp[:,:2])[q]);rat=new/base
        bad=(rat<.32)|(rat>2.6)
        if not bad.any():break
        vert=np.unique(q[bad])
        disp[vert,:2]*=.69
    if (rat<=0).any():
        # Fix only the incident failing patch; expand once if it shares a constrained vertex.
        for _ in range(20):
            rat=signed_area((orig+disp[:,:2])[q])/base;fail=rat<=.05
            if not fail.any():break
            disp[np.unique(q[fail]),:2]=0
    rat=signed_area((orig+disp[:,:2])[q])/base
    assert rat.min()>0
    return disp,dict(sigma_um=width*1e6,max_xy_motion_um=float(np.linalg.norm(disp,axis=1).max()*1e6),
                     min_area_ratio=float(rat.min()),max_area_ratio=float(rat.max()))
