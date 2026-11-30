"""Render boundaries of connected bonded material and the independently moving fines."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial import Voronoi, ConvexHull


def slab_faces(points, slope, rng):
    """A clipped material-space tessellation. Store both possible sides of every interior face."""
    along=np.array([1.,0.,-slope])/np.hypot(1.,slope)
    normal=np.array([slope,0.,1.])/np.hypot(1.,slope)
    basis=np.stack([along,[0.,1.,0.],normal])
    local=points@basis.T
    # Source material points lie at the centres of structured integration cells.
    # Use the nearest initial material point to estimate the boundary-cell thickness.
    from scipy.spatial import cKDTree
    nearest=cKDTree(local).query(local,k=2)[0][:,1]
    h=np.median(nearest)
    lo,hi=local.min(0)-.5*h,local.max(0)+.5*h
    sites=local+rng.uniform(-.19*h,.19*h,local.shape)
    blocks=[sites]
    for dim in range(3):
        for boundary in (lo[dim],hi[dim]):
            mirror=sites[abs(sites[:,dim]-boundary)<2.5*h].copy()
            mirror[:,dim]=2*boundary-mirror[:,dim];blocks.append(mirror)
    vor=Voronoi(np.concatenate(blocks))
    verts=vor.vertices@basis
    owners=[]; others=[]; triangles=[]
    for (i,j), polygon in zip(vor.ridge_points,vor.ridge_vertices):
        if (i>=len(points) and j>=len(points)) or -1 in polygon:continue
        poly=np.asarray(polygon)
        # Orient each face away from its owner.
        for owner,neighbor in ((i,j),(j,i)):
            if owner>=len(points):continue
            corners=verts[poly]
            if np.dot(np.cross(corners[1]-corners[0],corners[2]-corners[0]),corners.mean(0)-points[owner])<0:
                ring=poly[::-1]
            else:ring=poly
            for k in range(1,len(ring)-1):
                triangles.append([ring[0],ring[k],ring[k+1]])
                owners.append(owner);others.append(neighbor if neighbor<len(points) else -1)
    return verts,np.array(triangles,dtype='i'),np.array(owners),np.array(others)


def cluster_rotations(labels,rest,x):
    groups=labels.max()+1
    count=np.bincount(labels,minlength=groups)
    total=lambda a:np.column_stack([np.bincount(labels,weights=col,minlength=groups) for col in a.T])
    a=rest-total(rest)[labels]/count[labels,None]
    b=x-total(x)[labels]/count[labels,None]
    covariance=np.empty((groups,3,3))
    for k in range(3):
        covariance[:,k,:]=total(a[:,k,None]*b)
    rot=np.broadcast_to(np.eye(3),(groups,3,3)).copy()
    ok=count>=4
    u,_,vt=np.linalg.svd(covariance[ok])
    sign=np.linalg.det(u@vt)
    u[:,:,2]*=sign[:,None]
    rot[ok]=u@vt
    return rot,count


def bake_fracture(cache,directory):
    directory=Path(directory)
    with np.load(cache,allow_pickle=False) as d:
        xyz=d['xyz']; clusters=d['component']; rest=d['rest']; radii=d['radius']; slab=d['layer']==0
        meta=json.loads(str(d['meta']))
    if meta['model']!='cohesive_dem_v1':raise ValueError('Expected a bonded snow cache.')
    rng=np.random.default_rng(125)
    corners,tri,owner,other=slab_faces(rest[slab],meta['terrain']['slope'],rng)
    slab_ids=np.flatnonzero(slab)
    # The actual contact envelopes set the sizes of free parcels. A fixed angular shape
    # per parcel prevents flicker. These centimetre parcels represent unresolved finer snow.
    unit=np.array([[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]],dtype=float)
    grain_faces=ConvexHull(unit).simplices.copy()
    for face in grain_faces:
        a,b,c=unit[face]
        if np.dot(np.cross(b-a,c-a),a)<0:face[:]=face[::-1]
    from scipy.spatial.transform import Rotation
    grain_shape=np.einsum('vi,nij->nvj',unit,Rotation.random(len(rest),random_state=rng).as_matrix())
    grain_shape*=radii[:,None,None]*rng.uniform(.86,1.15,(len(rest),6,1))
    bounds=[]
    for f,(x,labels) in enumerate(zip(xyz,clusters)):
        rot,count=cluster_rotations(labels,rest,x)
        ids=labels[slab]
        # Unbonded / tiny aggregates use their contact-envelope grains. Every body is represented once.
        block=count[labels]>=4
        visible=block[slab_ids[owner]] & ((other<0)|(ids[owner]!=ids[np.maximum(other,0)]))
        own=slab_ids[owner[visible]]
        corner_ids=tri[visible].ravel()
        parent=np.repeat(own,3); group=labels[parent]
        # Weld a corner only among cells that still share a mechanical component.
        keys=corner_ids.astype('int64')*(int(labels.max())+1)+group
        _,first,indices=np.unique(keys,return_index=True,return_inverse=True)
        offset=corners[corner_ids]-rest[parent]
        predicted=x[parent]+np.einsum('ni,nij->nj',offset,rot[group])
        hits=np.bincount(indices)
        vertices=np.stack([np.bincount(indices,weights=u)/hits for u in predicted.T],axis=1)
        faces=indices.reshape(-1,3)
        material_xyz=corners[corner_ids[first]]
        grains=np.flatnonzero(~block)
        start=len(vertices)
        faces=np.vstack([faces,(grain_faces+(start+6*np.arange(len(grains)))[:,None,None]).reshape(-1,3)])
        vertices=np.vstack([vertices,(x[grains,None,:]+grain_shape[grains]).reshape(-1,3)])
        material_xyz=np.vstack([material_xyz,(rest[grains,None,:]+grain_shape[grains]).reshape(-1,3)])
        np.savez(directory/f'{f:04d}.npz',vertices=vertices.astype('f'),faces=faces.astype('i'),
                 material_xyz=material_xyz.astype('f'))
        bounds.append([vertices.min(0).tolist(),vertices.max(0).tolist()])
    (directory/'meta.json').write_text(json.dumps(dict(source=Path(cache).name,fps=meta['fps'],terrain=meta['terrain'],
        bounds=bounds,model=meta['model']),ensure_ascii=False))
