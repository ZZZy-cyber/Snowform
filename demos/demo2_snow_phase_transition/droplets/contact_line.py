"""Subtriangle clipping of conservative external phases on the cached snow surface (SI)."""
from dataclasses import dataclass
import numpy as np
from array_backend import arrays, blur as gaussian_filter
from surfaces import triangles, signed_volume

@dataclass
class Bed:
    xy: np.ndarray
    faces: np.ndarray
    cells: np.ndarray
    height: np.ndarray

def regular_bed(terrain, grid):
    np=arrays(grid)
    axis=terrain['axis'];pitch=grid[1]-grid[0]
    inner=np.abs(axis)<=len(grid)*pitch/2+1e-11
    coords=axis[inner];x,y=np.meshgrid(coords,coords,indexing='ij')
    faces=triangles(len(coords),np);xy=np.c_[x.ravel(),y.ravel()]
    centers=xy[faces].mean(axis=1)
    ij=np.floor((centers-coords[0])/pitch).astype(int)
    cell=ij[:,0]*len(grid)+ij[:,1]
    ids=np.flatnonzero(inner)
    return Bed(xy,faces,cell,terrain['height'][ids[:,None],ids[None,:]].astype(float).ravel()),coords

def area_xy(xy,faces):
    a=xy[faces[:,1]]-xy[faces[:,0]];b=xy[faces[:,2]]-xy[faces[:,0]]
    return (a[:,0]*b[:,1]-a[:,1]*b[:,0])*.5

def split(bed,phi):
    """Insert one shared intersection per crossed edge, keeping both sides as substrate."""
    np=arrays(phi)
    tri=bed.faces;positive=phi>0;flags=positive[tri];count=flags.sum(axis=1)
    mixed=(count>0)&(count<3);mt=tri[mixed];mc=bed.cells[mixed]
    xy=bed.xy;z=bed.height
    faceparts=[tri[~mixed]];cellparts=[bed.cells[~mixed]];wetparts=[count[~mixed]==3]
    if len(mt)==0:return Bed(xy,tri,bed.cells,z),wetparts[0],np.maximum(phi,0)
    # Cyclically rotate each triangle so the isolated-sign vertex comes first.
    single=count[mixed]==1
    pivot=np.argmax(flags[mixed]==single[:,None],axis=1)
    mt=np.take_along_axis(mt,(pivot[:,None]+np.arange(3))%3,axis=1);a,b,c=mt.T
    edges=np.sort(np.concatenate([np.c_[a,b],np.c_[a,c]]),axis=1)
    keys,idx=np.unique(edges[:,0].astype('i8')*len(xy)+edges[:,1],return_inverse=True)
    edges=np.stack(np.divmod(keys,len(xy)),axis=1)
    lo,hi=edges.T;t=phi[lo]/(phi[lo]-phi[hi])
    # If the zero passes through an existing vertex, use that same vertex on all faces.
    endpoint=(t<=1e-10)|(t>=1-1e-10)
    mapped=np.empty(len(edges),int);mapped[endpoint]=np.where(t[endpoint]<.5,lo[endpoint],hi[endpoint])
    insert=~endpoint;mapped[insert]=len(xy)+np.arange(insert.sum())
    p,q=np.split(mapped[idx],2)
    for faces,wet in [(np.c_[a,p,q],single),(np.c_[p,b,c],~single),(np.c_[p,c,q],~single)]:
        valid=(faces[:,0]!=faces[:,1])&(faces[:,1]!=faces[:,2])&(faces[:,0]!=faces[:,2])
        faceparts.append(faces[valid]);cellparts.append(mc[valid]);wetparts.append(wet[valid])
    lo,hi,t=lo[insert],hi[insert],t[insert]
    xy=np.vstack([xy,xy[lo]+t[:,None]*(xy[hi]-xy[lo])])
    z=np.r_[z,z[lo]+t*(z[hi]-z[lo])]
    return Bed(xy,np.vstack(faceparts),np.concatenate(cellparts),z),np.concatenate(wetparts),np.r_[np.maximum(phi,0),np.zeros(len(t))]

def shell(bed,wet,h):
    """Weld the upper and lower sheets at the zero line and close physical domain exits."""
    np=arrays(h)
    upper=bed.height+h;faces=bed.faces[wet]
    if not len(faces):return np.empty((0,3)),np.empty((0,3),dtype='i4')
    used,idx=np.unique(faces.ravel(),return_inverse=True);top=idx.reshape(-1,3)
    high=np.c_[bed.xy[used],upper[used]];low=np.c_[bed.xy[used],bed.height[used]]
    open_height=high[:,2].astype('f4')>low[:,2].astype('f4')
    bot=np.arange(len(used));bot[open_height]=len(used)+np.arange(open_height.sum())
    top=top[open_height[top].any(1)]
    es=np.vstack([top[:,[0,1]],top[:,[1,2]],top[:,[2,0]]])
    keys=np.minimum(es[:,0],es[:,1]).astype('i8')*len(used)+np.maximum(es[:,0],es[:,1])
    _,ix,num=np.unique(keys,return_inverse=True,return_counts=True)
    a,b=es[num[ix]==1].T
    tri=np.vstack([top,bot[top[:,::-1]],np.c_[b,a,bot[a]],np.c_[b,bot[a],bot[b]]])
    good=(tri[:,0]!=tri[:,1])&(tri[:,1]!=tri[:,2])&(tri[:,0]!=tri[:,2])
    return np.vstack([high,low[open_height]]).astype('f4'),tri[good].astype('i4')


def chart_weights(coords, xy):
    np=arrays(xy)
    n=len(coords)
    u=np.clip((xy-coords[0])/(coords[1]-coords[0]),0,n-1)
    i=np.minimum(u.astype(int),n-2)
    x,y=(u-i).T
    k=i[:,0]*n+i[:,1]
    ids=np.stack([k,k+n,k+n+1,k+1],1)
    w=np.stack([1-np.maximum(x,y),np.maximum(x-y,0),np.minimum(x,y),np.maximum(y-x,0)],1)
    return ids,w

def layer(bed,chart,volume,basis):
    # Use the same FV partition-of-unity and valley fill as the validated MDD.
    # Keep the resolved interior profile. Only taper where the sampled film meets dry bed.
    np=arrays(volume)
    rel,area,moment,threshold=basis
    target=volume.ravel()
    if not bool(np.any(target)):
        dry=Bed(bed.xy,bed.faces,bed.cells,bed.height)
        return dry,np.empty((0,3),dtype='f4'),np.empty((0,3),dtype='i4'),dict(
            physical_mm3=0.,mesh_error_mm3=0.,source_cell_error_mm3=0.,
            max_height_mm=0.,unclipped_model_peak_mm=0.)
    row=np.arange(len(target));j=(threshold<=target[:,None]).sum(1)-1
    head=(target+moment[row,j])/np.maximum(area[row,j],1e-30)
    contributions=chart.w*np.maximum(head[:,None]-rel,0)
    contributions[target<=0]=0
    tiny=np.where((target>0)&~contributions.any(1))[0]
    if len(tiny):
        k=np.argmin(np.where(chart.w[tiny]>0,rel[tiny],np.inf),axis=1)
        contributions[tiny,k]=target[tiny]/chart.planar[chart.ids[tiny,k]]
    nreg=chart.n**2
    def gather(v):
        return np.bincount(chart.ids.ravel(),v.ravel(),minlength=nreg)
    orig=gather(contributions)
    depth=orig.reshape(chart.n,chart.n)
    dry=gaussian_filter((depth==0).astype(float),1.35,mode='nearest')
    local=gaussian_filter(depth,1.35,mode='nearest')/np.maximum(1-dry,1e-12)
    ids,w=chart_weights(chart.axis,bed.xy[nreg:])
    def on_bed(a):
        return np.r_[a,(a[ids]*w).sum(1)]
    def reconstruct(strength):
        phi=(depth-strength*dry*local).ravel()
        stranded=(target>0)&~np.any((contributions>0)&(phi[chart.ids]>0),axis=1)
        # Keep a resolvable footprint for tiny numerical inventories, with the
        # original material depth as a hard cap on the optical taper below.
        if bool(np.any(stranded)):
            pick=chart.ids[stranded,np.argmax(contributions[stranded],axis=1)]
            phi[pick]=np.maximum(.5*orig[pick],np.maximum(local.ravel()[pick]*.35,1e-12))
        signed=on_bed(phi)
        surf,wet,_=split(bed,signed)
        f=surf.faces[wet]
        lump=np.bincount(f.ravel(),np.repeat(area_xy(surf.xy,f)/3,3),minlength=len(surf.xy))
        old=on_bed(orig)
        taper=np.where(old>0,np.minimum(1,np.maximum(signed,0)/np.where(old>0,old,1)),0)
        # Pull the exact triangular quadrature back to the control-volume basis.
        q=lump[:len(old)]*taper
        qreg=q[:nreg]+np.bincount(ids.ravel(),(q[nreg:,None]*w).ravel(),minlength=nreg)
        raw=(qreg[chart.ids]*contributions).sum(1)
        if np.any((target>0)&(raw<=0)):raise ValueError(f'unrepresented inventory at contact {target[(target>0)&(raw<=0)].max()*1e9:g} mm3')
        gain=np.where(raw>0,target/np.where(raw>0,raw,1),1)
        corrected=contributions*gain[:,None]
        h=np.zeros(len(surf.xy))
        h[:len(bed.xy)]=taper*on_bed(gather(corrected))
        error=np.max(abs((qreg[chart.ids]*corrected).sum(1)-target))
        v,faces=shell(surf,wet,h)
        residual=(signed_volume(v,faces) if len(faces) else 0)-target.sum()
        stats=dict(physical_mm3=float(target.sum()*1e9),mesh_error_mm3=float(residual*1e9),
                   source_cell_error_mm3=float(error*1e9),max_height_mm=float(h.max()*1000),
                   unclipped_model_peak_mm=float(orig.max()*1000))
        if abs(residual)>5e-13 or error>1e-18:
            raise ValueError(f'contact reconstruction failed volume check: {stats}')
        surf.height=surf.height+h
        return surf,v,faces,stats

    # A narrow footprint can conserve mass by becoming too tall. Enlarge the
    # footprint towards the original wet triangles and reintegrate every FV
    # contribution. Use the strongest taper that passes the existing height bound.
    peak_limit=float(orig.max()*1.08+1e-8)*1000
    def accepted(model):
        return model[3]["max_height_mm"]<=peak_limit
    full=reconstruct(.8)
    if accepted(full):return full
    lower,upper=0.,.8
    best=reconstruct(lower)
    if not accepted(best):raise ValueError(f'untapered layer exceeds height bound: {best[3]}')
    for _ in range(8):
        middle=.5*(lower+upper)
        candidate=reconstruct(middle)
        if accepted(candidate):lower,best=middle,candidate
        else:upper=middle
    return best
