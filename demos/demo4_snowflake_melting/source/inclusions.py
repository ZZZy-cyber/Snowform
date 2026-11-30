"""Enclosed prismatic air pockets integrated on the same finite-volume footprint as the ice."""
import numpy as np


def axes(a):
    d=np.array([np.cos(a),np.sin(a)])
    return d,np.array([-d[1],d[0]])


def layout(model,seed):
    rng=np.random.default_rng(seed+4)
    pockets=[]
    axes_used=[]
    def fit(center,a,length,width,depth):
        d,n=axes(a)
        s=np.linspace(-.5,.5,17)[:,None]*length
        midline=center+s*d
        side=np.vstack([midline+width*.55*n,midline-width*.55*n])
        if model.sample(side,outline_only=True).min()<.021:
            return
        for old,ow in axes_used:
            if np.linalg.norm(old[8]-center)>length+np.linalg.norm(old[-1]-old[0])+.10:
                continue
            if np.linalg.norm(old[None,:,:]-midline[:,None,:],axis=2).min()<.5*(ow+width)+.035:
                return
        axes_used.append((midline,width))
        pockets.append(dict(center_mm=center.tolist(),angle_rad=a,length_mm=length,
                            width_mm=width,height_um=depth,depth_fraction=float(rng.uniform(.41,.59))))
    for ax in model.axes:
        d,n=axes(ax)
        for station in (.22,.39,.58,.77):
            for lateral in (-.047,.043,.108,-.120):
                center=model.radius*station*d+n*lateral
                a=ax+.26*lateral/(station+.20)
                fit(center,a,rng.uniform(.15,.31),rng.uniform(.028,.044),rng.uniform(5.,10.))
    # Off-axis pockets follow real offshoot corridors of the measured skeleton.
    ys,xs=np.where(model.skeleton&(model.distance>.047))
    order=rng.permutation(len(xs))
    points=(np.column_stack((xs,ys))-model.mid)*model.spacing
    initial=len(pockets)
    for k in order[::6]:
        c=points[k]
        if np.linalg.norm(c)<.39 or len(pockets)-initial>=56:
            continue
        local=points[np.linalg.norm(points-c,axis=1)<.085]
        if len(local)<5:
            continue
        ev,b=np.linalg.eigh(np.cov(local.T))
        if ev[1]<2.6*ev[0]:
            continue
        a=np.arctan2(b[1,1],b[0,1])
        fit(c,a,rng.uniform(.085,.18),rng.uniform(.026,.038),rng.uniform(3.8,7.8))
    return pockets


def cavity_layers(xy,hi,lo,tri,model,seed):
    pores=layout(model,seed)
    mm=xy*1e3
    thick=np.zeros(len(xy))
    height=(lo+hi)*.5
    tag=np.zeros(len(xy),'i4')
    for i,pore in enumerate(pores,1):
        c=np.array(pore['center_mm'])
        d,n=axes(pore['angle_rad'])
        length,width=pore['length_mm'],pore['width_mm']
        bound=(length*abs(d)+width*abs(n))/2
        ids=np.flatnonzero(np.all(abs(mm-c)<bound,axis=1))
        q=mm[ids]-c
        u,v=abs(q@d)*2/length,abs(q@n)*2/width
        relief=np.minimum(1-v,(1-u)*3.1-.48*v)
        ids=ids[relief>.012]
        cavity_h=pore['height_um']*1e-6*relief[relief>.012]
        assert len(ids)>0 and not tag[ids].any()
        thick[ids]=cavity_h
        height[ids]=lo[ids]+pore['depth_fraction']*(hi-lo)[ids]
        tag[ids]=i
    top=height+.54*thick
    bottom=height-.46*thick
    assert np.min(np.minimum(hi-top,bottom-lo)[tag>0])>2e-6
    group=tag[tri]
    owner=np.flatnonzero(group.max(axis=1)>0)
    for row in group[owner].T:
        assert np.all((row==0)|(row==group[owner].max(axis=1)))
    # At a sealed tip the floor and ceiling share a single rim vertex.
    used,idx=np.unique(tri[owner],return_inverse=True)
    face=idx.reshape(-1,3)
    open_mask=thick[used]>0
    bottom_ids=np.arange(len(used))
    bottom_ids[open_mask]=len(used)+np.arange(open_mask.sum())
    xyz=np.vstack([np.column_stack((xy[used],top[used])),
                   np.column_stack((xy[used[open_mask]],bottom[used[open_mask]]))])
    faces=np.vstack((face[:,::-1],bottom_ids[face]))
    labels=np.tile(group[owner].max(axis=1),2)
    return top,bottom,xyz,faces,np.tile(owner,2),labels,pores
