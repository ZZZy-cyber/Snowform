"""Convert deforming slab material, loose pore volume and suspended ice to Blender caches."""
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes
from fracture_surface import slab_faces, cluster_rotations


def deformation_gradient(rest,x,edges,prior):
    a,b=edges.T
    dr=rest[b]-rest[a];du=x[b]-x[a]
    def nodal_tensor(products):
        tensor=np.empty_like(prior)
        for i in range(3):
            for j in range(3):
                weights=products[:,i,j]
                tensor[:,i,j]=np.bincount(a,weights,len(x))+np.bincount(b,weights,len(x))
        return tensor
    reg=.00048
    A=nodal_tensor(dr[:,:,None]*dr[:,None,:])+reg*np.eye(3)
    B=nodal_tensor(dr[:,:,None]*du[:,None,:])+reg*prior
    F=np.linalg.solve(A,B)
    u,s,vt=np.linalg.svd(F)
    # Regularize inverted extrapolation on very thin, newly exposed fracture faces.
    u[:,:,2]*=np.where(np.linalg.det(u@vt)<0,-1.,1.)[:,None]
    return (u*np.clip(s,.48,1.55)[:,None,:])@vt


def splat(coords,weights,shape):
    base=np.floor(coords).astype(int);frac=coords-base
    field=np.zeros(shape,'f')
    for i in (0,1):
        for j in (0,1):
            for k in (0,1):
                ijk=base+[i,j,k]
                w=weights*np.prod(np.where([i,j,k],frac,1-frac),axis=1)
                np.add.at(field,tuple(ijk.T),w)
    return field


def loose_mesh(x,vol,rest,terrain,pitch=.023):
    # Use vertical height relative to the local bed as the sampling coordinate so
    # a thin layer of resting grains can spread smoothly over the slope break.
    bed=lambda xx: np.maximum(0.,terrain['slope']*(terrain['toe_x']-xx))
    local=x.copy();local[:,2]-=bed(x[:,0])
    origin=np.floor(local.min(0)/pitch)*pitch-4*pitch
    coords=(local-origin)/pitch
    shape=tuple(np.ceil(coords.max(0)).astype(int)+5)
    concentration=gaussian_filter(splat(coords,vol/pitch**3,shape),(.95,.95,.80))
    # The dilute grounded tails form a veneer. Resolve their height from local volume
    # per area; dense and elevated loose snow retains its full three-dimensional shape.
    near=local[:,2]<.081
    grounded=splat(coords[near],vol[near]/pitch**2,shape).sum(2)
    skin=gaussian_filter(grounded,1.05)
    z=origin[2]+pitch*np.arange(shape[2])
    film=np.minimum(skin,.035)[:,:,None]-np.abs(z[None,None,:]-.004)
    field=np.maximum(concentration-.15,film/pitch)
    vertices,faces,_,_=marching_cubes(field,0,spacing=(pitch,)*3)
    vertices+=origin
    vertices[:,2]+=bed(vertices[:,0])
    a,b,c=vertices[faces].transpose(1,0,2)
    if np.einsum('ij,ij->',a,np.cross(b,c))<0:faces=faces[:,::-1]
    _,ix=cKDTree(x).query(vertices)
    return vertices,faces,vertices+(rest-x)[ix]


def mantle_mesh(x,vol,rest,terrain,pitch=.018):
    """Blend a volume-per-area deposit with the elevated loose material."""
    slope=terrain['slope'];toe=terrain['toe_x']
    bed=lambda xx: np.maximum(0.,slope*(toe-xx))
    local=x.copy();local[:,2]-=bed(x[:,0])
    origin=np.floor(np.minimum(local.min(0),[np.inf,np.inf,0])/pitch)*pitch-6*pitch
    coords=(local-origin)/pitch
    shape=tuple(np.ceil(coords.max(0)).astype(int)+7)
    # A resting parcel is an integration volume containing many grains. Spread its
    # footprint at bed scale; keep material above the first layers volumetric.
    near=np.clip((.085-local[:,2])/.055,0.,1.)
    height=gaussian_filter(splat(coords,vol*near/pitch**2,shape).sum(2),(2.2,1.85))
    grid=np.indices(height.shape).transpose(1,2,0)*pitch+origin[:2]
    ids=np.arange(height.size).reshape(height.shape)
    tiles=np.stack([ids[:-1,:-1],ids[1:,:-1],ids[1:,1:],ids[:-1,1:]],axis=-1).reshape(-1,4)
    tiles=tiles[height.ravel()[tiles].max(1)>.0014]
    unique,lookup=np.unique(tiles,return_inverse=True);quads=lookup.reshape(-1,4)
    xy=grid.reshape(-1,2)[unique]
    vv=np.column_stack((xy,bed(xy[:,0])+np.maximum(.00045,height.ravel()[unique]-.0007)))
    tf=np.vstack([quads[:,[0,1,2]],quads[:,[0,2,3]]])
    vertices,faces=vv,tf
    bulk=gaussian_filter(splat(coords,vol*(1-near)/pitch**3,shape),(1.20,1.16,.99))
    if bulk.max()>.16:
        cloud,tr,_,_=marching_cubes(bulk,.16,spacing=(pitch,)*3,allow_degenerate=False)
        cloud+=origin;cloud[:,2]+=bed(cloud[:,0])
        a,b,c=cloud[tr].transpose(1,0,2)
        if np.einsum('ij,ij->',a,np.cross(b,c))<0:tr=tr[:,::-1]
        faces=np.vstack((tf,tr+len(vv)));vertices=np.vstack((vv,cloud))
    dist,ix=cKDTree(x).query(vertices,k=4)
    w=1/np.maximum(dist,.008)**2;w/=w.sum(1,keepdims=True)
    return vertices,faces,vertices+np.einsum('ni,nij->nj',w,(rest-x)[ix])


def material_uv(material_tri,slope,loose=False):
    """Project freshly exposed planes in rest space at Snow 02's two-metre tile width."""
    from slab_bands import slab_frame
    basis,_,_=slab_frame(np.zeros((1,3)),slope)
    local=material_tri@basis.T
    normal=np.cross(local[:,1]-local[:,0],local[:,2]-local[:,0])
    axis=np.argmax(abs(normal),axis=1)
    if loose:axis.fill(2)
    uv=np.empty((*local.shape[:2],2),'f')
    for i,(a,b) in enumerate(((1,2),(0,2),(0,1))):
        sel=axis==i
        uv[sel]=local[sel][:,:,[a,b]]/2.
    return uv


def bake(solid,powder,directory):
    directory=Path(directory);directory.mkdir(exist_ok=True,parents=True)
    with np.load(solid) as d:
        xyz=d['xyz']; labels=d['component']; slab=d['layer']==0; rest=d['rest']; edges=d['edges']
        directed='plane_normals' in d
        if directed:
            patch=d['material_patch'][slab];normals=d['plane_normals'];offsets=d['plane_offsets']
        broken=d['broken_frame'];mass=d['mass'];vol=d['volume'];meta=json.loads(str(d['meta']))
    with np.load(powder) as d:
        packets=d['xyz'];state=d['state'];pm=d['packet_mass'];donor=d['parent'];diam=d['diameter_m']
        if json.loads(str(d['meta']))['source']!=Path(solid).name:raise ValueError('Powder belongs to a different run')
    terrain=meta['terrain']
    ids=np.flatnonzero(slab)
    index=np.full(len(slab),-1,'i');index[ids]=np.arange(len(ids))
    corners,tri,owner,other=slab_faces(rest[ids],terrain['slope'],np.random.default_rng(125))
    if directed:
        from slab_bands import aligned_corners
        corners=aligned_corners(corners,tri,owner,other,patch,normals,offsets,terrain['slope'])
        # Rest-space topography supplies centimetre-scale raggedness at the open
        # skin. Preserve the underlying particle centres and all contact volumes.
        from snow_relief import relief
        from slab_bands import slab_frame
        outer=np.unique(tri[other<0])
        base,lo,span=slab_frame(corners[outer],terrain['slope'])
        local=corners[outer]@base.T-lo
        for axis,(i,j) in enumerate(((1,2),(0,2),(0,1))):
            for side in (-1,1):
                pos=0 if side<0 else span[axis]
                take=np.abs(local[:,axis]-pos)<1e-6
                if np.any(take):
                    bump=relief(local[take][:,[i,j]]/2,amplitude=.052)
                    corners[outer[take]]+=side*bump[:,None]*base[axis]
        slab_uv=material_uv(corners[tri],terrain['slope'])
    previous=xyz[0,ids];F=np.tile(np.eye(3),(len(ids),1,1))
    bounds=[]
    for f,x in enumerate(xyz):
        group=labels[f,ids];sx=x[ids]
        rotation,_=cluster_rotations(group,previous,sx)
        live=(broken<0)|(broken>f)
        F=deformation_gradient(rest[ids],sx,index[edges[live]],F@rotation[group])
        previous=sx
        exposed=(other<0)|(group[owner]!=group[np.maximum(other,0)])
        loose_mask=~slab
        if directed:
            small=np.bincount(group)[group]<8
            exposed&=~small[owner]
            loose_mask[ids[small]]=True
        corner=tri[exposed].ravel();src=np.repeat(owner[exposed],3)
        keys=corner.astype('int64')*(int(group.max())+1)+group[src]
        _,first,ix=np.unique(keys,return_index=True,return_inverse=True)
        moved=state[f]!=0
        removed=np.bincount(donor[moved],pm[moved],len(x))
        fraction=1-removed/mass
        offset=(corners[corner]-rest[ids[src]])*np.cbrt(fraction[ids[src]])[:,None]
        predicted=sx[src]+np.einsum('ni,nij->nj',offset,F[src])
        hits=np.bincount(ix)
        verts=np.column_stack([np.bincount(ix,weights=u)/hits for u in predicted.T])
        landed=state[f]==2
        lx=np.vstack([x[loose_mask],packets[f,landed]])
        lv=np.r_[vol[loose_mask]*fraction[loose_mask],pm[landed]/185.]
        lr=np.vstack([rest[loose_mask],rest[donor[landed]]])
        rebuild=mantle_mesh if directed else loose_mesh
        loose,lt,uv=rebuild(lx,lv,lr,terrain)
        surface={}
        if directed:
            surface['material_index']=np.r_[(other[exposed]>=0).astype('i'),np.full(len(lt),2,'i')]
            surface['uv']=np.concatenate([slab_uv[exposed],material_uv(uv[lt],terrain['slope'],loose=True)])
        triangles=np.vstack([ix.reshape(-1,3),lt+len(verts)])
        verts=np.vstack([verts,loose])
        np.savez(directory/f'{f:04d}.npz',vertices=verts.astype('f'),faces=triangles.astype('i'),
                 material_xyz=np.vstack([corners[corner[first]],uv]).astype('f'),**surface)
        bounds.append([verts.min(0).tolist(),verts.max(0).tolist()])
        air=state[f]==1; pitch=.04
        if np.any(air):
            px=packets[f,air];origin=(np.floor(px.min(0)/pitch)-5).astype(int)
            coords=px/pitch-origin
            shape=tuple(np.ceil(coords.max(0)).astype(int)+6)
            # Spherical ice extinction for Qext=2, then spatial filtering at parcel resolution.
            density=gaussian_filter(splat(coords,pm[air]/pitch**3,shape),1.15)
            extinction=gaussian_filter(splat(coords,3*pm[air]/(917*diam[air]*pitch**3),shape),1.15)
        else:
            density=np.zeros((1,1,1),'f');extinction=density;origin=np.array([0,0,0])
        np.savez(directory/f'air_{f:04d}.npz',kg_m3=density,extinction=extinction,ijk=origin,pitch=pitch)
        if f%24==0:print('Geometry and air',f,flush=True)
    (directory/'meta.json').write_text(json.dumps(dict(source=Path(solid).name,model=meta['model'],
        terrain=terrain,bounds=bounds,fps=meta['fps'],powder=Path(powder).name,oriented=directed),ensure_ascii=False))
