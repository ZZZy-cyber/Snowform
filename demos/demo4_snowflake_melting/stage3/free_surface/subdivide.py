"""Local conforming free-surface refinement at actual liquid junctions."""
import numpy as np


def refine(mesh):
    from junction import packed_edges
    v=mesh['water_vertices_m'];f=mesh['water_triangles_air'];fresh=mesh['air_source_cell']<0
    ee,ix,start,cnt=packed_edges(f,len(v))
    uid=np.empty(len(ee),'i4')
    uid[ix]=np.repeat(np.arange(len(start),dtype='i4'),cnt)
    edge=ee[ix[start]]
    two=np.flatnonzero(cnt==2)
    left=ix[start[two]]//3;right=ix[start[two]+1]//3
    same=fresh[left]!=fresh[right]
    if not same.any():return mesh,False
    seam=np.unique(edge[two[same]])
    selected=np.zeros(len(v),bool);selected[seam]=True
    near=np.any(selected[f],axis=1)
    mark=np.zeros(len(edge),bool);mark[uid.reshape(-1,3)[near]]=True;mark&=cnt==2
    ids=np.flatnonzero(mark);en=edge[ids]
    mid=(v[en[:,0]]+v[en[:,1]])/2
    newid=np.full(len(edge),-1,'i4');newid[ids]=len(v)+np.arange(len(ids))
    m=newid[uid].reshape(-1,3);finite=m>=0
    code=finite@np.array([1,2,4])
    tris=[];parents=[]
    def add(idx,*pieces):
        if not len(idx):return
        for piece in pieces:
            tris.append(np.column_stack(piece));parents.append(idx)
    idx=np.flatnonzero(code==0);tris.append(f[idx]);parents.append(idx)
    for j in range(3):
        i=np.flatnonzero(code==1<<j);a,b,c=f[i][:,np.roll([0,1,2],-j)].T;h=m[i,j]
        add(i,[a,h,c],[h,b,c])
        i=np.flatnonzero(code==((1<<j)|(1<<((j+1)%3))))
        a,b,c=f[i][:,np.roll([0,1,2],-j)].T;h=m[i,j];k=m[i,(j+1)%3]
        add(i,[h,b,k],[a,h,c],[h,k,c])
    i=np.flatnonzero(code==7);a,b,c=f[i].T;x,y,z=m[i].T
    add(i,[a,x,z],[x,b,y],[y,c,z],[x,y,z])
    parent=np.concatenate(parents)
    new=dict(mesh);new['water_triangles_air']=np.vstack(tris).astype('i4')
    new['water_vertices_m']=np.vstack([v,mid])
    for key in ['air_source_cell','air_kind','air_component']:
        if key in mesh:new[key]=mesh[key][parent]
    return new,True
