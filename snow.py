"""Breakable snow clumps, ground contact, shape guidance and an animated chunk mesh."""
from pathlib import Path
from dataclasses import asdict
import argparse
from settings import DEFAULT_CONFIG,load_settings
from motion_cache import save_motion
import numpy as np
from scipy.spatial import cKDTree
from character import FPS, FRAMES, ORIGIN, smooth, mix, unit

def accumulate(ids,values,n):
    return np.column_stack([np.bincount(ids,weights=values[:,i],minlength=n) for i in range(3)])

def simulate(model=None, *, settings=None, frames=FRAMES, fps=FPS):
    settings=settings or load_settings()
    snow,sim,ground=settings.snow,settings.simulation,settings.terrain
    rng=np.random.default_rng(sim.seed)
    if model is None:
        radius=rng.uniform(.050,.122,sim.free_particle_count)
    else:
        radius=model.radius
    n=len(radius)
    # Packed overlapping deposits are relaxed before the slab is released.
    nx,ny,nz=23,11,int(np.ceil(n/(23*11)))
    grid=np.stack(np.meshgrid(np.arange(nx),np.arange(ny),np.arange(nz),indexing='ij'),axis=-1).reshape(-1,3)
    rng.shuffle(grid); grid=grid[:n]
    xyz=grid.astype(float)*[.156,.155,.152]+[-5.22,-.81,.10]
    xyz+=rng.uniform(-.027,.027,xyz.shape)
    xyz[:,1]+=.18*np.sin(xyz[:,0]*2)
    xyz[:,2]+=ground.height(xyz[:,0],xyz[:,1])
    v=np.zeros_like(xyz)
    inv_mass=1/np.maximum(radius,.045)**3
    # Bonds inside small slab fragments resist tension until their measured strain exceeds a limit.
    neighbors=cKDTree(xyz).query_pairs(.185,output_type='ndarray')
    labels=np.floor((xyz+[5.2,1.,0])/[.54,.45,.36]).astype(int)
    bonds=neighbors[np.all(labels[neighbors[:,0]]==labels[neighbors[:,1]],axis=1)]
    rest=np.linalg.norm(xyz[bonds[:,0]]-xyz[bonds[:,1]],axis=1)
    reference=model.ref_centers if model is not None else xyz.copy()
    z=reference[:,2]
    order=(z-.1)/2.9
    gather=2.52+1.02*order+rng.normal(0,.095,n)
    duration=rng.uniform(1.04,1.58,n)
    # Shoulders and head shed first. Feet release last and join the settling heap.
    release=9.57+.44*(1-np.clip(order,0,1))+.12*np.sin(reference[:,0]*8)+rng.normal(0,.055,n)
    if model is None:
        gather[:]=release[:]=frames/fps+5
    hit=np.zeros(n,dtype=bool); triggered=np.zeros(n,dtype=bool)
    anchor=xyz.copy(); drift=rng.uniform(-1,1,(n,2))
    results=[]; weights=[]
    dt=1/(fps*sim.substeps)
    old_goal=model.targets(0.) if model is not None else reference
    for frame in range(frames):
        goal=model.targets(frame/fps) if model is not None else reference
        for sub in range(sim.substeps):
            t=(frame-1+(sub+1)/sim.substeps)/fps
            target=mix(old_goal,goal,(sub+1)/sim.substeps)
            collecting=(t>=gather)&(t<release)
            new=collecting&~hit
            anchor[new]=xyz[new]; hit|=new
            onset=(t>=release)&~triggered
            v[onset]+=np.column_stack((1.07*(target[onset,0]-ORIGIN[0]),
                                        .65*target[onset,1]-.16,
                                        .23+.16*target[onset,2]))
            triggered|=onset
            f=smooth(0.,1.,(t-gather)/duration)
            w=np.where(triggered,1-smooth(release,release+.32,t),f)
            previous=xyz.copy()
            free=~collecting
            inv=inv_mass*free
            v[free,2]-=sim.gravity*dt
            xyz[free]+=v[free]*dt
            # A travelling arc keeps the downhill direction visible as the base takes shape.
            arc=np.sin(np.pi*f)
            desired=mix(anchor,target,f[:,None])
            desired[:,0]+=(.54+.20*drift[:,0])*arc
            desired[:,1]+=.27*drift[:,1]*arc
            desired[:,2]+=(.24+.43*np.maximum(order,0))*arc
            xyz[collecting]=desired[collecting]
            v[collecting]=(xyz[collecting]-previous[collecting])/dt
            for iteration in range(sim.contact_iterations):
                movable=np.flatnonzero(free)
                if len(movable):
                    mobile_tree=cKDTree(xyz[movable])
                    pairs=movable[mobile_tree.query_pairs(2*radius.max(),output_type='ndarray')]
                    fixed=np.flatnonzero(~free)
                    if len(fixed) and np.any(triggered):
                        nearby=mobile_tree.sparse_distance_matrix(cKDTree(xyz[fixed]),2*radius.max(),output_type='coo_matrix')
                        pairs=np.vstack((pairs,np.column_stack((movable[nearby.row],fixed[nearby.col]))))
                else:
                    pairs=np.empty((0,2),int)
                a,b=pairs.T
                delta=xyz[a]-xyz[b]; length=np.linalg.norm(delta,axis=1)
                overlap=radius[a]+radius[b]-length
                active=overlap>0
                a,b=a[active],b[active]
                if len(a):
                    axis=delta[active]/np.maximum(1e-9,length[active,None])
                    correction=overlap[active,None]*axis
                    # Coulomb-like tangential correction is bounded by the normal displacement.
                    rel=(xyz[a]-previous[a])-(xyz[b]-previous[b])
                    tang=rel-axis*np.sum(axis*rel,axis=1)[:,None]
                    mag=np.linalg.norm(tang,axis=1)
                    correction-=tang*np.minimum(1.,snow.position_friction*overlap[active]/np.maximum(mag,1e-8))[:,None]
                    ratio=(inv[a]/(inv[a]+inv[b]))[:,None]
                    count=np.bincount(np.r_[a,b],minlength=n)
                    summed=accumulate(a,correction*ratio,n)-accumulate(b,correction*(1-ratio),n)
                    xyz+=summed/np.maximum(1.,.66*count)[:,None]
                    # Split the positional projection from the velocity impulse. A deeply
                    # compressed clump must not launch its neighbours when a bond releases.
                    relative=v[a]-v[b]
                    closing=np.minimum(0.,np.sum(relative*axis,axis=1))
                    sideways=relative-axis*np.sum(relative*axis,axis=1)[:,None]
                    side_speed=np.linalg.norm(sideways,axis=1)
                    impulse=-closing[:,None]*axis-sideways*np.minimum(
                        1.,snow.contact_friction*(-closing)/np.maximum(1.e-8,side_speed))[:,None]
                    dv=accumulate(a,impulse*ratio,n)-accumulate(b,impulse*(1-ratio),n)
                    v+=dv/np.maximum(1.,.69*count)[:,None]
                if len(bonds) and (model is None or t<2.35):
                    a,b=bonds.T; d=xyz[a]-xyz[b]; length=np.linalg.norm(d,axis=1)
                    keep=length<(1+snow.break_strain)*rest
                    bonds=bonds[keep]; rest=rest[keep]
                    a,b=bonds.T
                    pull=snow.bond_relaxation*np.maximum(0,length[keep]-rest)[:,None]*d[keep]/np.maximum(1e-8,length[keep,None])
                    xyz+=accumulate(b,pull,n)-accumulate(a,pull,n)
                x,y=xyz[:,0],xyz[:,1]
                height=ground.height(x,y)
                normal=ground.normal(x,y,height)
                pen=radius-(xyz[:,2]-height)*normal[:,2]
                contact=(pen>0)&free
                xyz[contact]+=pen[contact,None]*normal[contact]
            if np.any(contact):
                vn=np.sum(v[contact]*normal[contact],axis=1)
                v[contact]-=normal[contact]*np.minimum(0.,vn)[:,None]
                tang=v[contact]-normal[contact]*np.sum(v[contact]*normal[contact],axis=1)[:,None]
                speed=np.linalg.norm(tang,axis=1)
                friction=np.where(xyz[contact,0]<ground.toe_x,snow.slope_friction,snow.flat_friction)
                v[contact]-=tang*np.minimum(1.,friction*sim.gravity*dt/np.maximum(speed,1e-8))[:,None]
            v[free]*=np.exp(-dt*snow.velocity_damping)
            v[free]=np.clip(v[free],-8.,8.)
        results.append(xyz.copy()); weights.append(w.copy()); old_goal=goal
    return dict(xyz=np.float32(results),weight=np.float32(weights),radius=radius)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description='Simulate the avalanche and save a renderer-independent cache.')
    parser.add_argument('output',type=Path)
    parser.add_argument('--config',type=Path,default=DEFAULT_CONFIG)
    parser.add_argument('--free-snow',action='store_true',help='Run only snow dynamics without a character target')
    parser.add_argument('--frames',type=int,default=FRAMES)
    args=parser.parse_args()
    if args.frames<1: parser.error('--frames must be positive')
    cfg=load_settings(args.config)
    actor=None
    if not args.free_snow:
        from reference_model import ReferenceModel
        actor=ReferenceModel()
    data=simulate(actor,settings=cfg,frames=args.frames)
    provenance={'solver':'cohesive_clumps_v1','terrain':asdict(cfg.terrain),
                'snow':asdict(cfg.snow),'simulation':asdict(cfg.simulation)}
    save_motion(args.output,**data,fps=FPS,actor=actor is not None,provenance=provenance)
    print('Saved',args.output,data['xyz'].shape)
