"""Re-triangulate inverted coplanar subfacets without moving boundary vertices."""
import numpy as np
from collections import Counter,defaultdict


class ContactPartitionError(ValueError):
    def __init__(self,parent):
        self.parent=int(parent)
        super().__init__(f'no consistently oriented wet subpartition on native ice face {parent}')


def fix_winding(water,iv,it):
    from wrap import mf
    pts=water['water_vertices_m'];faces=water['water_triangles_ice'];par=water['contact_ice_face']
    if not len(faces):return []
    p=iv[it[par]]
    n=np.cross(p[:,2]-p[:,0],p[:,1]-p[:,0])
    n/=np.linalg.norm(n,axis=1)[:,None]
    q=pts[faces];av=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0])
    bad=np.unique(par[np.einsum('ij,ij->i',n,av)<-1e-26])
    if not len(bad):return []
    result=[faces[~np.isin(par,bad)]];parent=[par[~np.isin(par,bad)]]
    for k in bad:
        ix=np.flatnonzero(par==k);tri=faces[ix];normal=n[ix[0]]
        edges=Counter((int(i),int(j)) for a,b,c in tri for i,j in ((a,b),(b,c),(c,a)))
        boundary={(i,j) for i,j in edges if edges[i,j]>edges[j,i]}
        nxt=defaultdict(list)
        for i,j in boundary:nxt[i].append(j)
        rings=[]
        while boundary:
            a,b=next(iter(boundary));ring=[a]
            while True:
                boundary.remove((a,b));ring.append(b)
                if ring[-1]==ring[0]:break
                valid=[j for j in nxt[b] if (b,j) in boundary]
                if len(valid)!=1:raise ContactPartitionError(k)
                a,b=b,valid[0]
            rings.append(np.array(ring[:-1]))
        e=iv[it[k,1]]-iv[it[k,0]];e/=np.linalg.norm(e)
        M=np.stack((e,np.cross(normal,e)),axis=1)
        polygons=[(pts[r]-iv[it[k,0]])@M*1e6 for r in rings]
        idx=np.array(mf.triangulate(polygons,epsilon=1e-10,allow_convex=False),dtype='i4')
        ids=np.concatenate(rings)
        sub=ids[idx]
        pp=pts[sub];av=np.cross(pp[:,1]-pp[:,0],pp[:,2]-pp[:,0])
        if np.min(av@normal,initial=0)<-1e-26:
            raise ContactPartitionError(k)
        result.append(sub);parent.append(np.full(len(sub),k,'i4'))
    water['water_triangles_ice']=np.vstack(result)
    water['contact_ice_face']=np.concatenate(parent)
    return bad.tolist()
