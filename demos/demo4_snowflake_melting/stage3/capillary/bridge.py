"""Verify inter-support water paths against the intact three-dimensional residual ice."""
import numpy as np
from scipy.spatial import cKDTree


def bridge_test(shape, ice, ice_id):
    from wrap import unpack
    pieces=[p for p in (shape^ice).decompose() if p.volume()>0]
    threshold=max(1e-9,.001*sum(p.volume() for p in pieces))
    pieces=[p for p in pieces if p.volume()>threshold]
    if len(pieces)<2:return len(pieces),None
    supports=[]
    for part in pieces:
        v,f,owner,parent=unpack(part);q=v[f[owner==ice_id]];parent=parent[owner==ice_id]
        if not len(q):continue
        normal=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]);size=np.linalg.norm(normal,axis=1)
        keep=size>2e-15
        if not keep.any():continue
        supports.append((q.mean(1)[keep],normal[keep]/size[keep,None],parent[keep],size[keep].sum()/2))
    # At each pair of distinct volumetric supports locate opposing substrate
    # facets. A segment between their centroids lies inside the convex trial.
    for i,(a,na,pa,A) in enumerate(supports):
        for b,nb,pb,B in supports[i+1:]:
            dist,jx=cKDTree(b).query(a,k=min(5,len(b)))
            dist=dist.reshape(len(a),-1);jx=jx.reshape(len(a),-1)
            ix=np.broadcast_to(np.arange(len(a))[:,None],jx.shape)
            for pair in np.argsort(dist.ravel()):
                ia=int(ix.ravel()[pair]);ib=int(jx.ravel()[pair]);gap=float(dist.ravel()[pair])
                if gap<2e-6:continue
                axis=(b[ib]-a[ia])/gap
                if na[ia]@axis<.18 or nb[ib]@axis>-.18 or na[ia]@nb[ib]>-.16:continue
                if ice.ray_cast((a[ia]+axis*1e-10)*1e3,(b[ib]-axis*1e-10)*1e3):continue
                mid=(a[ia]+b[ib])*0.5e3
                rays=np.array([[0,0,1],[0,0,-1],[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[1,1,1],[-1,1,1],[1,-1,1],[-1,-1,1]])
                clear=[d.tolist() for d in rays if not ice.ray_cast(mid,mid+d*6)]
                if not clear:continue
                right=np.cross(axis,[0,0,1] if abs(axis[2])<.9 else [0,1,0])
                right=right/np.linalg.norm(right)
                up=np.cross(axis,right)
                radii=[]
                for ang in np.arange(24)*2*np.pi/24:
                    direct=np.cos(ang)*right+np.sin(ang)*up
                    hits=shape.ray_cast(mid,mid+direct*.9)+ice.ray_cast(mid,mid+direct*.9)
                    if hits:radii.append(min(np.linalg.norm(np.asarray(h.position)-mid) for h in hits)*1e-3)
                neck=min(radii,default=0.)
                if neck<2e-6:continue
                return len(pieces),dict(parent_ice_faces=[int(pa[ia]),int(pb[ib])],
                          contact_points_m=[a[ia].tolist(),b[ib].tolist()],contact_areas_m2=[float(A),float(B)],
                          clear_ice_to_ice_gap_m=gap,neck_midpoint_m=(mid*1e-3).tolist(),
                          minimum_of_24_radial_clearances_m=neck,open_air_test_directions=clear)
    return len(pieces),None
