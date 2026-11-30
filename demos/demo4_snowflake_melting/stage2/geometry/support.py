"""Resolve detached roof fragments against residual ice and the fixed snow support."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def cross(a,b):
    return a[...,0]*b[...,1]-a[...,1]*b[...,0]


def bary(x,p):
    a,b,c=p[:,:2]
    u=cross(x-a,c-a)/cross(b-a,c-a)
    v=cross(b-a,x-a)/cross(b-a,c-a)
    return np.column_stack([1-u-v,u,v])


def overlap_points(p,q):
    """Vertices of intersection of projected convex facets, including contacts."""
    a,b=p[:,:2],q[:,:2]
    points=[*a[np.min(bary(a,q),axis=1)>=-2e-10],
            *b[np.min(bary(b,p),axis=1)>=-2e-10]]
    for start,end in zip(a,np.roll(a,-1,axis=0)):
        s=end-start
        d=np.roll(b,-1,axis=0)-b
        k=cross(s,d)
        take=np.flatnonzero(k!=0)
        alpha=cross(b[take]-start,d[take])/k[take]
        beta=cross(b[take]-start,s)/k[take]
        hit=(alpha>=-2e-10)&(alpha<=1+2e-10)&(beta>=-2e-10)&(beta<=1+2e-10)
        points.extend(start+alpha[hit,None]*s)
    return np.array(points).reshape(-1,2)


def settle_sheets(mesh,crystal,measure_3d=False):
    v=mesh['vertices_m']
    tri=mesh['triangles'];owner=mesh['surface_cell']
    n=len(v)
    e=np.vstack([tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]])
    graph=coo_matrix((np.ones(len(e),bool),(e[:,0],e[:,1])),shape=(n,n))
    ncomp, lab=connected_components(graph,directed=False)
    comp=lab[tri[:,0]]
    vertex_owner=np.empty(n,dtype='i4')
    for i in range(3):
        vertex_owner[tri[:,i]]=owner
    parent=crystal.tri[vertex_owner]
    a,b,c=crystal.xy[parent].transpose(1,0,2)
    delta=v[:,:2]-a
    det=cross(b-a,c-a)
    w1=cross(delta,c-a)/det;w2=cross(b-a,delta)/det
    bed0=crystal.base[:,2]
    bed=bed0[parent[:,0]]*(1-w1-w2)+bed0[parent[:,1]]*w1+bed0[parent[:,2]]*w2
    gaps=np.full(ncomp,np.inf)
    np.minimum.at(gaps,lab,v[:,2]-bed)
    p=v[tri]
    av=np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0])
    volume=np.bincount(comp,weights=np.einsum('ij,ij->i',p[:,0],av)/6,minlength=ncomp)
    free=np.flatnonzero((volume>0)&(gaps>1e-10))
    support=[]
    for group in free[np.argsort(gaps[free])]:
        bottom=np.flatnonzero((comp==group)&(av[:,2]<0))
        parents=np.unique(owner[bottom])
        candidate=np.flatnonzero((comp!=group)&(av[:,2]>0)&np.isin(owner,parents))
        distance=float(gaps[group])
        hit='snow'
        for i in bottom:
            bottom_facet=v[tri[i]]
            for j in candidate[owner[candidate]==owner[i]]:
                upper_facet=v[tri[j]]
                points=overlap_points(bottom_facet,upper_facet)
                if not len(points): continue
                separation=bary(points,bottom_facet)@bottom_facet[:,2]-bary(points,upper_facet)@upper_facet[:,2]
                if separation.max() < -2e-13: continue    # blocker entirely above this underside
                if separation.min() < -2e-13 and separation.max() > 2e-13:
                    raise ValueError('Intersecting solid before settling.')
                clearance=max(0.,float(separation.min()))
                if clearance<distance:
                    distance,hit=clearance,'ice'
        support.append(dict(signed_volume_m3=float(volume[group]),triangles=int((comp==group).sum()),
                            initial_bed_gap_um=float(gaps[group]*1e6),support=hit,drop_um=distance*1e6))
        if measure_3d:
            tolerance=max(0.01e-6,min(gaps[group],distance)+2e-9)
            support[-1]['nearest_other_surface_3d_um']=euclidean_clearance(v[tri],comp,group,tolerance)
        if distance>1e-12:
            v[lab==group,2]-=distance
    return support


def closest_segment_point(p,a,b):
    ab=b-a
    t=np.sum((p-a)*ab,axis=-1)/np.sum(ab*ab,axis=-1)
    delta=p-(a+np.clip(t,0,1)[:,None]*ab)
    return np.sum(delta*delta,axis=-1)


def point_triangle_distance2(p,tri):
    """Squared Euclidean distance to closed triangles in three dimensions."""
    a,b,c=tri.transpose(1,0,2)
    ab,ac=b-a,c-a
    normal=np.cross(ab,ac)
    norm2=np.sum(normal*normal,axis=1)
    delta=p-a
    h=np.sum(delta*normal,axis=1)
    w1=np.einsum('ij,ij->i',np.cross(delta,ac),normal)/norm2
    w2=np.einsum('ij,ij->i',np.cross(ab,delta),normal)/norm2
    inside=(w1>=0)&(w2>=0)&(w1+w2<=1)
    return np.minimum.reduce([np.where(inside,h*h/norm2,np.inf),
                              closest_segment_point(p,a,b),closest_segment_point(p,b,c),
                              closest_segment_point(p,c,a)])


def distance_between_facets(p,q):
    """Minimum over vertex/face and edge/edge pairs of disjoint triangles."""
    best=np.full(len(q),np.inf)
    pp=np.broadcast_to(p,q.shape)
    for j in range(3):
        best=np.minimum(best,point_triangle_distance2(pp[:,j],q))
        best=np.minimum(best,point_triangle_distance2(q[:,j],pp))
    for j in range(3):
        a,b=p[j],p[(j+1)%3]
        u=b-a
        for k in range(3):
            c,d=q[:,k],q[:,(k+1)%3]
            v=d-c
            z=np.cross(u,v)
            n2=np.sum(z*z,axis=1)
            take=n2>0
            s=np.zeros(len(q));t=s.copy()
            s[take]=np.einsum('ij,ij->i',np.cross(c[take]-a,v[take]),z[take])/n2[take]
            t[take]=np.einsum('ij,ij->i',np.cross(c[take]-a,u),z[take])/n2[take]
            hit=take&(s>=0)&(s<=1)&(t>=0)&(t<=1)
            delta=a+s[:,None]*u-c-t[:,None]*v
            best=np.minimum(best,np.where(hit,np.sum(delta*delta,axis=1),np.inf))
    return float(np.sqrt(best.min()))


def euclidean_clearance(faces,labels,group,radius):
    own=faces[labels==group]
    lo,hi=own.min(axis=(0,1))-radius,own.max(axis=(0,1))+radius
    candidates=(labels!=group)&(faces.max(1)>=lo).all(1)&(faces.min(1)<=hi).all(1)
    other=faces[candidates]
    if not len(other):
        return None
    return min(distance_between_facets(p,other) for p in own)*1e6
