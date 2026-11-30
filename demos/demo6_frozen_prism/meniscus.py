"""Nonlinear Young–Laplace subgrid reconstruction. Lengths in metres unless marked."""
import os
from functools import lru_cache
from pathlib import Path
import numpy as np

SIGMA=.072
DENSITY=998.
GRAVITY=9.81
LC=np.sqrt(SIGMA/(DENSITY*GRAVITY))
HALF=.095

def angle(material):
    default={'glass':20.,'ice':12.}[material]
    value=float(os.getenv('PRISM_'+material.upper()+'_ANGLE_DEG',default))
    if not 0<value<180:raise ValueError('contact angle outside (0,180)')
    return np.deg2rad(value)

def profile(alpha,s):
    """Exact 2D hydrostatic meniscus, parameterized by arc length away from a plane."""
    a=4*np.arctan(np.tan(alpha/4)*np.exp(-s/LC))
    return s+2*LC*(np.cos(alpha/2)-np.cos(a/2)),-2*LC*np.sin(a/2)

def square(theta,spacing=.00024):
    # Full nonlinear surface energy on one quarter of the square. Symmetry at
    # x=y=0. The finite cell width regularises the ideal sharp corner.
    from scipy.sparse import coo_matrix,diags
    from scipy.sparse.linalg import factorized
    dx=spacing/LC
    edges=np.minimum(dx*1.045**np.arange(200),.85)
    dist=np.r_[0,np.cumsum(edges)];dist=dist[dist<HALF/LC-.2*dx]
    axis=HALF/LC-np.r_[dist,HALF/LC][::-1]
    x,y=np.meshgrid(axis,axis,indexing='ij');n=len(axis)
    idx=np.arange(n*n).reshape(n,n);q=np.stack((idx[:-1,:-1],idx[1:,:-1],idx[1:,1:],idx[:-1,1:]),axis=-1).reshape(-1,4)
    f=np.vstack([q[:,[0,1,2]],q[:,[0,2,3]]]);xy=np.stack((x,y),axis=-1).reshape(-1,2)
    a,b,c=xy[f].transpose(1,0,2)
    twice=(b[:,0]-a[:,0])*(c[:,1]-a[:,1])-(b[:,1]-a[:,1])*(c[:,0]-a[:,0])
    dy=np.stack((b[:,1]-c[:,1],c[:,1]-a[:,1],a[:,1]-b[:,1]),1)/twice[:,None]
    dxm=np.stack((c[:,0]-b[:,0],a[:,0]-c[:,0],b[:,0]-a[:,0]),1)/twice[:,None]
    area=twice/2
    mass=np.bincount(f.ravel(),weights=np.repeat(area/3,3),minlength=n*n)
    wall=np.zeros(n*n)
    for border in (idx[-1],idx[:,-1]):
        wall[border[:-1]]+=np.diff(axis)/2;wall[border[1:]]+=np.diff(axis)/2
    linear=wall*np.cos(theta)
    # Damped Newton with the exact area Hessian and a hydrostatic restoring term.
    def eval_energy(h):
        fx=(dy*h[f]).sum(1);fy=(dxm*h[f]).sum(1)
        scale=np.sqrt(1+fx*fx+fy*fy)
        return area@(scale-1)+.5*mass@(h*h)-linear@h,fx,fy,scale
    h=np.zeros(n*n);rows=np.broadcast_to(f[:,:,None],(len(f),3,3)).ravel()
    cols=np.broadcast_to(f[:,None,:],(len(f),3,3)).ravel()
    for _ in range(70):
        e,gx,gy,scale=eval_energy(h)
        dh=gx[:,None]*dy+gy[:,None]*dxm
        grad=mass*h-linear+np.bincount(f.ravel(),weights=((area/scale)[:,None]*dh).ravel(),minlength=n*n)
        if np.max(abs(grad))<2e-8:break
        dot=dy[:,:,None]*dy[:,None,:]+dxm[:,:,None]*dxm[:,None,:]
        local=(area/scale)[:,None,None]*(dot-dh[:,:,None]*dh[:,None,:]/scale[:,None,None]**2)
        H=coo_matrix((local.ravel(),(rows,cols)),shape=(n*n,n*n)).tocsc()+diags(mass)
        delta=factorized(H)(-grad);step=1.
        while eval_energy(h+step*delta)[0]>e+1e-4*step*(grad@delta)+1e-13 and step>1.e-7:step*=.5
        h+=step*delta
    if np.max(abs(grad))>1e-6:raise ValueError('square capillary solve failed')
    mean=(h@mass)/mass.sum()
    return axis*LC,(h.reshape(n,n)-mean)*LC

def wall_data():
    return Path(os.getenv('PRISM_WALL_TABLE',Path(__file__).resolve().parent/'data'/'wetting_glass.txt'))

@lru_cache(None)
def wall_map():
    data=np.loadtxt(wall_data())
    if np.isclose(data[0,0],angle('glass')):return data[0,1:],data[1:,1:]
    return square(angle('glass'))

def wall_height(xy):
    a,z=wall_map();xy=np.minimum(abs(xy),HALF)
    i=np.clip(np.searchsorted(a,xy)-1,0,len(a)-2)
    u=(xy-a[i])/(a[i+1]-a[i]);i,j=i[...,0],i[...,1];u,v=u[...,0],u[...,1]
    return (1-u)*((1-v)*z[i,j]+v*z[i,j+1])+u*((1-v)*z[i+1,j]+v*z[i+1,j+1])

def release_z(model):
    z=model['release_center_m'][2]
    if 'release_water_height_m' not in model:
        # Older scene exports measured clearance against the nominal level.
        z+=float(wall_height(np.zeros((1,2)))[0])
    return z

if __name__=='__main__':
    a,z=square(angle('glass'));table=np.empty((len(a)+1,len(a)+1));table[0,0]=angle('glass')
    table[0,1:]=table[1:,0]=a;table[1:,1:]=z;np.savetxt(wall_data(),table,fmt='%.10g')
    print('wall rise / mm',1000*(z[0,-1]-z[0,0]),'corner / mm',z[-1,-1]*1000)

def boundary_segments(v,f,base):
    """Fit the straight-contact-line Young–Laplace profile on local ice faces."""
    from scipy.spatial import cKDTree
    tri=v[f];face=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    n=np.column_stack([np.bincount(f.ravel(),weights=np.repeat(face[:,j],3),minlength=len(v)) for j in range(3)])
    n/=np.maximum(1e-20,np.linalg.norm(n,axis=1,keepdims=True))
    h0=base(v[:,:2]);rel=v[:,2]-h0
    if rel.min()>=0 or rel.max()<=0:return None
    alpha=np.arcsin(np.clip(n[:,2],-1,1))+angle('ice')-np.pi/2
    value=rel+2*LC*np.sin(alpha/2)
    crossing=f[(value[f].min(1)<=0)&(value[f].max(1)>0)]
    if not len(crossing):return None
    ends=[[],[],[]]
    for i in range(3):
        a,b=crossing[:,i],crossing[:,(i+1)%3]
        ok=(value[a]>0)!=(value[b]>0);a=a[ok];b=b[ok]
        u=value[a]/(value[a]-value[b])
        ends[0].append(v[a]+u[:,None]*(v[b]-v[a]))
        ends[1].append(n[a]+u[:,None]*(n[b]-n[a]))
        ends[2].append(alpha[a]+u*(alpha[b]-alpha[a]))
    pos,ns,alpha=map(np.concatenate,ends)
    _,unique=np.unique(np.round(pos,8),axis=0,return_index=True)
    pos,ns,alpha=pos[unique],ns[unique],alpha[unique]
    ns=ns[:,:2]/np.maximum(1e-12,np.linalg.norm(ns[:,:2],axis=1,keepdims=True))
    return cKDTree(pos[:,:2]),pos,ns,alpha

def local_height(xy,base,contact):
    h=base(xy)
    if contact is None:return h
    tree,pos,ns,alpha=contact
    d,j=tree.query(xy,k=min(4,len(pos)))
    near=d[:,0]<8*LC
    if not near.any():return h
    q=xy[near];d,j=d[near],j[near];n=ns[j]
    gap=((q[:,None,:]-pos[j][...,:2])*n).sum(2)
    # Single-valued surface branch for the oblique face. Re-entrant profiles
    # under an overhang are below the resolution of this graph reconstruction.
    a=np.maximum(alpha[j],-np.pi/2+.015)
    target=np.maximum(gap,0.)
    lo=np.zeros_like(target);hi=target+2*LC
    for _ in range(16):
        s=(lo+hi)/2;x,_=profile(a,s);lo=np.where(x<target,s,lo);hi=np.where(x<target,hi,s)
    _,rise=profile(a,(lo+hi)/2)
    # Match the bulk measured beyond the capillary layer to avoid adding a
    # second meniscus to an already curved MAC surface.
    ref=base((pos[j][...,:2]+4*LC*n).reshape(-1,2)).reshape(j.shape)
    u=np.clip(d/(4*LC),0,1);u=u*u*(3-2*u)
    weights=1/(d*d+(.00009)**2);weights/=weights.sum(1,keepdims=True)
    h[near]=((u*h[near,None]+(1-u)*ref+rise)*weights).sum(1)
    return h

def construction(raw,ice,tank,goal,spacing=.0007):
    """Volume-constrained, single-valued surface, only for late-time waves."""
    from embreex.rtcore_scene import EmbreeScene
    from embreex.mesh_construction import TriangleMesh
    from geometry import solid
    from scipy.interpolate import RegularGridInterpolator
    water=raw.to_mesh();scene=EmbreeScene()
    mesh=TriangleMesh(scene,np.asarray(water.vert_properties,'f')[:,:3].copy(),np.asarray(water.tri_verts,'i'))
    sample=np.linspace(-HALF+.00001,HALF-.00001,145)
    hx=float(os.getenv('PRISM_TANK_INNER_X','.19'))/2
    sx=np.linspace(-hx+.00001,hx-.00001,round(2*hx/.001)+1) if hx!=HALF else sample
    xx,yy=np.meshgrid(sx,sample,indexing='ij')
    orig=np.stack((xx,yy,np.full_like(xx,.32)),axis=-1).reshape(-1,3).astype('f')
    dr=np.zeros_like(orig);dr[:,2]=-1;hit=scene.run(orig,dr,output=1)
    if (hit['primID']<0).any():raise ValueError('open background water mesh')
    table=RegularGridInterpolator((sx,sample),(.32-hit['tfar']).reshape(xx.shape))
    def base(xy):
        # Extend the bulk oscillation into the wall strip from four capillary lengths away.
        half=np.array([hx,HALF]);return table(np.clip(xy,-half+4*LC,half-4*LC))
    obj=ice.to_mesh();v=np.array(obj.vert_properties)[:,:3];f=np.array(obj.tri_verts)
    # Extra edge samples resolve both the steep wall slope and the square corner.
    axis=np.unique(np.r_[np.linspace(-HALF,HALF,round(.19/spacing)+1),
                         [-.098,.098],HALF-np.array([.00013,.00027,.00043]),-HALF+np.array([.00013,.00027,.00043])])
    ax=np.unique(np.r_[np.linspace(-hx,hx,round(2*hx/spacing)+1),-hx-.003,hx+.003,hx-np.array([.00013,.00027,.00043]),-hx+np.array([.00013,.00027,.00043])]) if hx!=HALF else axis
    x,y=np.meshgrid(ax,axis,indexing='ij');xy=np.stack((x,y),axis=-1).reshape(-1,2)
    wall_xy=xy.copy();wall_xy[:,0]=np.sign(xy[:,0])*np.maximum(0,abs(xy[:,0])-(hx-HALF))
    wall=wall_height(wall_xy);idx=np.arange(len(xy)).reshape(x.shape)
    quad=np.stack([idx[:-1,:-1],idx[1:,:-1],idx[1:,1:],idx[:-1,1:]],-1).reshape(-1,4)
    ring=np.r_[idx[:,0],idx[-1,1:],idx[-2::-1,-1],idx[0,-2:0:-1]];other=np.roll(ring,-1)
    nr=len(ring);bottom=np.arange(nr)+len(xy);bn=np.roll(bottom,-1)
    tris=np.vstack([quad[:,[0,1,2]],quad[:,[0,2,3]],np.stack([other,ring,bottom],1),
                    np.stack([other,bottom,bn],1),np.stack([bn,bottom,np.full(nr,len(xy)+nr)],1)])
    shift=0.
    for it in range(6):
        background=lambda q:base(q)+shift
        contact=boundary_segments(v,f,background)
        z=local_height(xy,background,contact)+wall
        points=np.vstack([np.column_stack((xy,z)),np.column_stack((xy[ring],np.full(nr,.002))),[0,0,.002]])
        shape=solid(points,tris)
        measured=((shape-tank)-ice).volume()
        if abs(measured-goal)<2e-8:return shape
        shift+=(goal-measured)/(2*hx*.19-.002)
    raise ValueError(f'capillary volume mismatch {measured-goal:g} m3')
