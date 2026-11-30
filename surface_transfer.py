"""Read-only transfer from a recorded snow state to display geometry (SI)."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

FIELDS = ('density_kg_m3', 'J', 'collapse', 'damage', 'opening_m')
NEUTRAL = (0., 1., 0., 0., 0.)

def support_labels(x, dx, origin):
    """Components linked by overlapping bounding stencils of the quadratic MPM basis."""
    cells, inverse = np.unique(np.floor((x.astype(float)-origin)/dx-.5).astype(int),
                               axis=0, return_inverse=True)
    edges = cKDTree(cells).query_pairs(2., p=np.inf, output_type='ndarray')
    graph = coo_matrix((np.ones(len(edges),bool), (edges[:,0],edges[:,1])),
                       shape=(len(cells),len(cells))).tocsr()
    return connected_components(graph,directed=False)[1][inverse]

def clean(vertices,faces):
    """Contract only zero-length edges of collapsed triangles at the serialized precision."""
    v=np.ascontiguousarray(vertices,'f'); f=np.ascontiguousarray(faces,'i')
    tri=v[f].astype(float)
    flat=~np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]).any(axis=1)
    if not flat.any():return v,f
    parent=np.arange(len(v))
    for face in f[flat]:
        contracted=False
        for a,b in zip(face,np.roll(face,-1)):
            if np.array_equal(v[a],v[b]):
                incident_a=f[np.any(f==a,axis=1)];incident_b=f[np.any(f==b,axis=1)]
                side=incident_a[np.any(incident_a==b,axis=1)]
                link=(set(incident_a.ravel()) & set(incident_b.ravel())) - {a,b}
                if len(side)!=2 or link!=(set(side.ravel())-{a,b}):
                    raise ValueError('Edge contraction would change surface topology')
                while parent[a]!=a:a=parent[a]
                while parent[b]!=b:b=parent[b]
                parent[max(a,b)]=min(a,b)
                contracted=True
        if not contracted:raise ValueError('Collinear finite edges require local retriangulation')
    while np.any(parent[parent]!=parent):parent=parent[parent]
    mapped=parent[f]
    good=(mapped[:,0]!=mapped[:,1])&(mapped[:,1]!=mapped[:,2])&(mapped[:,2]!=mapped[:,0])
    used,indices=np.unique(mapped[good],return_inverse=True)
    return v[used],indices.reshape(-1,3).astype('i')

def volume(v,f):
    tri=v.astype(float)[f]-np.mean(v,axis=0,dtype=float)
    return abs(np.einsum('ij,ij->',tri[:,0],np.cross(tri[:,1],tri[:,2])))/6

def weights(tree, vertices, compact=False):
    """Compact Shepard shift; the entering/leaving neighbour has zero limiting weight."""
    count=min(5 if compact else 9,tree.n)
    dist,ids=tree.query(vertices,k=list(range(1,count+1)))
    if count==1:return ids,np.ones_like(dist)
    small=tree.n<(5 if compact else 9)
    radius=np.maximum(dist[:,-1:]*(2. if small else 1.),np.finfo(float).tiny)
    if compact:radius=np.maximum(np.minimum(radius,2*dist[:,:1]),np.finfo(float).tiny)
    d=dist if small else dist[:,:-1]
    w=np.maximum(1-d/radius,0)**2
    total=w.sum(1,keepdims=True)
    # At an exact equidistant tie, use equal weights instead of dividing by zero.
    w=np.divide(w,total,out=np.full_like(w,1/w.shape[1]),where=total>0)
    return (ids if small else ids[:,:-1]),w

def mapped(vertices,particle_ids,x,rest,state,clearance,compact=False):
    ids,w=weights(cKDTree(x[particle_ids]),vertices,compact)
    ids=particle_ids[ids]
    shift=rest[ids].astype(float)-x[ids]
    reference=vertices+np.einsum('ij,ijk->ik',w,shift)
    reference[:,2]-=clearance
    attrs={key:np.einsum('ij,ij->i',w,values[ids]).astype('f') for key,values in state.items()}
    width=(4 if compact else 8)-ids.shape[1]
    attrs['source_ids']=np.pad(ids,((0,0),(0,width)),mode='edge').astype('i')
    attrs['source_weights']=np.pad(w,((0,0),(0,width))).astype('f')
    return reference,attrs

def package(attrs,count,t,i,kind):
    valid=np.array([key in attrs for key in FIELDS],dtype='B')
    for key,neutral in zip(FIELDS,NEUTRAL):
        if key not in attrs:attrs[key]=np.full(count,neutral,'f')
    attrs.update(surface_schema=np.int32(1),field_valid=valid,time_s=np.float64(t),
                 source_frame=np.int32(i),source_kind=np.int32(kind))
    return attrs

def wind_sources(xx,yy,ny,rho,t,i):
    x=xx.ravel();y=yy.ravel();a=x.astype(int);b=y.astype(int)
    nx=int(x.max())+1
    ids=[];ws=[]
    for ix,iy in ((0,0),(1,0),(0,1),(1,1)):
        ids.append(np.minimum(a+ix,nx-1)*ny+np.minimum(b+iy,ny-1))
        ws.append((x-a if ix else 1-x+a)*(y-b if iy else 1-y+b))
    return package(dict(density_kg_m3=np.full(len(x),rho,'f'),source_ids=np.array(ids,'i').T,
                        source_weights=np.array(ws,'f').T),len(x),t,i,2)

