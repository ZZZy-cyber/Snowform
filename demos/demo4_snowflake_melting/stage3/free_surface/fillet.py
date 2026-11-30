"""Resolve a true junction using a quadratic cross-sectional capillary trial."""
import numpy as np
from scipy.spatial import cKDTree


def ramp(mesh,vs,f,selection,init,fresh,w=8.):
    from junction import packed_edges
    e,ix,be,n=packed_edges(f,len(vs))
    two=be[n==2];l=ix[two]//3;r=ix[two+1]//3
    seam=fresh[selection[l]]!=fresh[selection[r]]
    l,r=l[seam],r[seam];edges=e[ix[two[seam]]]
    ab=init[edges];v0=ab[:,0];vec=ab[:,1]-v0;L=np.linalg.norm(vec,axis=1)
    valid=L>1.e-5;l,r,edges,ab,v0,vec,L=[q[valid] for q in [l,r,edges,ab,v0,vec,L]]
    axis=vec/L[:,None];center=ab.mean(1)
    nrm=[]
    for t in (l,r):
        pc=init[f[t].sum(1)-edges.sum(1)]-center
        pc=pc-axis*(pc*axis).sum(1)[:,None]
        nrm.append(pc/np.maximum(np.linalg.norm(pc,axis=1),1e-22)[:,None])
    crease=nrm[0]+nrm[1]
    # A local continuous seam direction suppresses perturbations from nearly
    # coincident cut vertices while allowing distinct wet branches to differ.
    tree=cKDTree(center);dd,nn=tree.query(center,k=min(9,len(center)))
    weight=L[nn]*np.exp(-(dd/3.2)**2)*np.maximum(0,np.sum(crease[nn]*crease[:,None],axis=2))
    crease=np.sum(crease[nn]*weight[:,:,None],axis=1)/np.maximum(weight.sum(1),1e-24)[:,None]
    _,nb=tree.query(init,k=min(5,len(center)))
    offset=init[:,None]-v0[nb];t=np.clip(np.sum(offset*axis[nb],axis=2),0,L[nb])
    diff=offset-t[:,:,None]*axis[nb];dist=np.linalg.norm(diff,axis=2)
    j=np.argmin(dist,axis=1);k=nb[np.arange(len(init)),j];d=dist[np.arange(len(init)),j]
    return np.square(np.maximum(w-d,0))[:,None]/(4*w)*crease[k]
