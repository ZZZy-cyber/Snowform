"""Material-space weakness surfaces in a cohesive slab (all distances in metres)."""
import numpy as np


def slab_frame(points,slope):
    basis=np.array([[1.,0.,-slope],[0.,np.hypot(1.,slope),0.],[slope,0.,1.]])/np.hypot(1.,slope)
    local=points@basis.T
    return basis,local.min(0),np.ptp(local,axis=0)


def planes(points,slope,config):
    basis,origin,span=slab_frame(points,slope)
    directions=np.asarray(config['normals'],float)
    anchors=np.asarray(config['anchors'],float)
    if directions.shape!=anchors.shape or directions.ndim!=2 or directions.shape[1]!=3:
        raise ValueError('Each weak plane needs a local normal and fractional anchor (three coordinates).')
    if len(directions)>16 or np.any(np.linalg.norm(directions,axis=1)<1e-8) or not np.all((anchors>=0)&(anchors<=1)):
        raise ValueError('Invalid plane normal, anchor or count.')
    normals=directions@basis
    normals/=np.linalg.norm(normals,axis=1)[:,None]
    centers=(origin+span*anchors)@basis
    return normals,np.einsum('ij,ij->i',normals,centers)


def domains(points,normals,offsets,parents):
    sides=points@normals.T>offsets
    if len(parents)!=len(offsets):raise ValueError('One parent index per weakness surface is required.')
    for i,previous in enumerate(parents):
        if previous>=i or previous< -1:raise ValueError('Branches must originate at an earlier surface.')
        if previous>=0:sides[:,i]&=sides[:,previous]
    return sides@(1<<np.arange(len(offsets)))


def aligned_corners(corners,tri,owner,other,patch,normals,offsets,slope):
    """Project shared interface vertices onto the material plane, including branch intersections."""
    internal=other>=0
    flags=np.zeros(len(corners),int)
    cross=patch[owner[internal]]^patch[other[internal]]
    for bit in range(len(normals)):
        flag=1<<bit
        selected=(cross&flag)!=0
        # At a branch tip the binary region changes on both sides of a parent.
        # A face belongs to the nearest of the crossed planes, not both planes.
        if selected.any():
            candidates=np.flatnonzero(internal)[selected]
            mask=cross[selected]
            mid=corners[tri[candidates]].mean(1)
            dist=np.abs(mid@normals.T-offsets)
            dist[(mask[:,None]&(1<<np.arange(len(normals))))==0]=np.inf
            faces=candidates[np.argmin(dist,axis=1)==bit]
            flags[np.unique(tri[faces])]|=flag
    # Preserve the outer surfaces at the intersection of a seam with the slab skin.
    basis,lo,span=slab_frame(corners[np.unique(tri[other<0])],slope)
    outer=np.unique(tri[other<0]);local=corners[outer]@basis.T
    all_normals=list(normals);all_offsets=list(offsets)
    for axis in range(3):
        for level in (lo[axis],lo[axis]+span[axis]):
            side=1<<len(all_normals)
            flags[outer[np.abs(local[:,axis]-level)<1e-6]]|=side
            all_normals.append(basis[axis]);all_offsets.append(level)
    Nall=np.array(all_normals);offset=np.array(all_offsets)
    out=corners.copy()
    for mask in np.unique(flags[(flags&((1<<len(normals))-1))!=0]):
        active=(mask&(1<<np.arange(len(offset))))!=0
        N=Nall[active];sel=flags==mask
        out[sel]-=(out[sel]@N.T-offset[active])@np.linalg.pinv(N.T)
    return corners+.60*(out-corners)
