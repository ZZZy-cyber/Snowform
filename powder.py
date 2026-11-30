"""Dilute fines carried by a terrain-masked, solid-driven air grid. SI units throughout."""
import argparse
import json
from pathlib import Path
import tomllib

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter
from scipy.spatial import cKDTree


def sample(field, indices):
    return map_coordinates(field, indices, order=1, mode='nearest', prefilter=False)


class Air:
    def __init__(self, xyz, terrain, pitch, padding=((1.5,1.4,.26),(2.,1.4,1.5))):
        self.h=pitch
        self.origin=np.floor((xyz.min((0,1))-padding[0])/pitch)*pitch
        upper=xyz.max((0,1))+padding[1]
        self.shape=tuple(np.ceil((upper-self.origin)/pitch).astype(int))
        self.grid=np.indices(self.shape,dtype='f')
        self.world=self.origin[:,None,None,None]+self.grid*pitch
        self.slope=terrain['slope']
        self.toe=terrain['toe_x']
        self.ground=np.maximum(0,self.slope*(self.toe-self.world[0,:,:,0]))
        self.fluid=self.world[2]>=self.ground[:,:,None]
        self.faces=[]
        for k in range(3):
            face=self.fluid & np.roll(self.fluid,-1,k)
            end=[slice(None)]*3;end[k]=-1;face[tuple(end)]=False
            self.faces.append(face)
        self.degree=np.maximum(1,sum(m.astype('f')+np.roll(m,1,k) for k,m in enumerate(self.faces)))
        self.u=np.zeros((3,)+self.shape,'f')
        self.intensity=np.zeros(self.shape,'f')
        self.pressure=np.zeros(self.shape,'f')

    def indices(self,x):
        return (x-self.origin)/self.h

    def bed(self,x,radius):
        ij=np.rint(self.indices(x)[:,:2]).astype(int).T
        top=self.ground.copy()
        np.maximum.at(top,tuple(ij),x[:,2]+radius)
        # A short footprint closes sub-cell holes in the dense granular surface.
        thickness=top-self.ground
        return self.ground+.72*thickness+.28*maximum_filter(thickness,3)

    def advance(self,x,v,m,volume,dt,box=None):
        index=np.rint(self.indices(x)).astype(int).T
        cell=np.ravel_multi_index(index,self.shape)
        def scatter(w):
            b=np.bincount(cell,weights=w,minlength=self.fluid.size).reshape(self.shape)
            return gaussian_filter(b.astype('f'),.82)
        mass=scatter(m)
        velocity=np.stack([scatter(m*vk)/np.maximum(mass,1e-7) for vk in v.T])
        occupied=np.minimum(1.,scatter(volume)/self.h**3)
        speed=np.sqrt((velocity**2).sum(0))
        # Momentum exchange with the dense front; positive vertical deflection is a
        # closure for flow around moving, unresolved clumps at the upper interface.
        top=np.maximum(0.,occupied-np.roll(occupied,-1,2))
        wake=gaussian_filter(top*speed,(1.,1.,1.))
        departure=self.grid-self.u*(dt/self.h)
        adv=np.stack([sample(uk,departure) for uk in self.u])
        adv*=np.exp(-.82*dt)
        adv+=(velocity-adv)*(1-np.exp(-16*dt*occupied))
        if box is None:
            adv[2]+=dt*19*wake
        # For the plough, prescribe the solid volume flux at the grid faces.
        # Its divergence drives a pressure response even in initially still air.
        # Aperture remains nonzero in porous snow. An impermeable block overrides it.
        opens=self.faces
        faces=[.5*(uk+np.roll(uk,-1,k))*mask for k,(uk,mask) in enumerate(zip(adv,self.faces))]
        if box is not None:
            centre,half,body_v=box
            opens=[]
            for k,mask in enumerate(self.faces):
                face_xyz=self.world.copy()
                face_xyz[k]+=.5*self.h
                # Exact face-area coverage of an axis-aligned cube, with linear
                # blending across one staggered cell in the normal direction.
                cover=np.prod(np.clip((half+.5*self.h-abs(face_xyz-centre[:,None,None,None]))/self.h,0,1),axis=0)
                snow=.72*.5*(occupied+np.roll(occupied,-1,k))*(1-cover)
                aperture=(1-cover-snow)*mask
                solid_speed=.5*(velocity[k]+np.roll(velocity[k],-1,k))
                faces[k]=aperture*faces[k]+mask*(cover*body_v[k]+snow*solid_speed)
                opens.append(aperture)
        degree=self.degree if box is None else np.maximum(1e-7,sum(a+np.roll(a,1,k) for k,a in enumerate(opens)))
        divergence=sum(face-np.roll(face,1,k) for k,face in enumerate(faces))
        p=self.pressure
        for _ in range(24 if box is None else 56):
            neighbors=sum(mask*np.roll(p,-1,k)+np.roll(mask*p,1,k) for k,mask in enumerate(opens))
            p=.2*p+.8*(neighbors-divergence)/degree
        self.pressure=p
        for k,(face,mask) in enumerate(zip(faces,opens)):
            projected=face-(np.roll(p,-1,k)-p)*mask
            self.u[k]=.5*(projected+np.roll(projected,1,k))*self.fluid
        self.intensity=sample(self.intensity,departure)*np.exp(-dt/.48)
        self.intensity+=dt*8*wake
        return wake


def relaxation_time(slip,diameter,loading_density):
    reynolds=1.2*diameter*slip/1.8e-5
    return loading_density*diameter**2/(18*1.8e-5*(1+.15*reynolds**.687))


def grain_step(velocity,flow,diameter,dt,loading_density=917.):
    """Exponential slip update with gravity and Schiller–Naumann sphere drag."""
    tau=relaxation_time(np.linalg.norm(flow-velocity,axis=1),diameter,loading_density)
    target=flow.copy()
    target[:,2]-=9.81*tau
    return velocity+(target-velocity)*(-np.expm1(-dt/tau))[:,None]


def simulate(solid,output,config=Path(__file__).with_suffix('.toml')):
    with open(config,'rb') as handle:
        cfg=tomllib.load(handle)
    seed=cfg['seed'];pitch=cfg['air_pitch_m'];substeps=cfg['air_substeps']
    if type(substeps)!=int or substeps<1 or min(pitch,cfg['min_diameter_m'],cfg['turbulence_memory_s'],cfg['mean_exposure_m'])<=0:
        raise ValueError('Air resolution, time scales and grain diameter must be positive.')
    if not 0<=cfg['available_mass_fraction']<=1 or cfg['max_diameter_m']<cfg['min_diameter_m'] or cfg['entrainment_speed_m_s']<0:
        raise ValueError('Invalid entrainment or size range.')
    with np.load(solid) as d:
        x=d['xyz']; v=d['velocity']; mass=d['mass']; volume=d['volume']; rad=d['radius']
        meta=json.loads(str(d['meta']))
    fps=meta['fps']; dt=1/(fps*substeps); rng=np.random.default_rng(seed)
    air=Air(x,meta['terrain'],pitch)
    # Two packets of surface frost per donor. Each parcel represents many grains.
    parent=np.repeat(np.arange(len(mass)),2)
    pm=mass[parent]*(cfg['available_mass_fraction']/2)
    diameter=np.exp(rng.uniform(np.log(cfg['min_diameter_m']),np.log(cfg['max_diameter_m']),len(parent)))
    threshold=rng.exponential(cfg['mean_exposure_m'],len(parent))
    exposure=np.zeros(len(mass))
    state=np.zeros(len(parent),'B')  # 0 attached, 1 suspended, 2 redeposited
    pos=x[0,parent].astype('d'); vel=np.zeros_like(pos); turbulent=np.zeros_like(pos)
    captured=np.full(len(parent),-1,'i');offset=np.zeros_like(pos)
    pos_history=[]; state_history=[];stats=[]
    for f in range(len(x)):
        if f:
            for substep in range(1,substeps+1):
                t=substep/substeps
                solid_x=(1-t)*x[f-1]+t*x[f];solid_v=(1-t)*v[f-1]+t*v[f]
                top=air.bed(solid_x,rad)
                wake=air.advance(solid_x,solid_v,mass,volume,dt)
                indices=air.indices(solid_x).T
                surface=sample(top,indices[:2])
                exposed=np.clip(1-(surface-solid_x[:,2]-rad)/.085,0,1)
                speed=np.linalg.norm(solid_v,axis=1)
                exposure+=dt*exposed*np.maximum(0.,speed-cfg['entrainment_speed_m_s'])
                born=np.flatnonzero((state==0)&(pm>0)&(exposure[parent]>=threshold))
                if len(born):
                    donors=parent[born]
                    pos[born]=solid_x[donors]
                    pos[born,2]=np.maximum(surface[donors],pos[born,2]+rad[donors])+.004
                    # Shear at the free surface liberates the fine fraction into the wake.
                    local=sample(wake,indices[:,donors])
                    agitation=np.sqrt(np.maximum(local,0.)*speed[donors])
                    vel[born]=solid_v[donors]*.68
                    turbulent[born]=rng.normal(size=(len(born),3))*agitation[:,None]*.48
                    turbulent[born,2]=agitation*(1.9+rng.uniform(0,.9,len(born)))
                    vel[born,2]=np.maximum(0.,solid_v[donors,2])+turbulent[born,2]
                    state[born]=1
                ids=np.flatnonzero(state==1)
                if len(ids):
                    coords=air.indices(pos[ids]).T
                    if np.any(coords<0) or np.any(coords.T>=np.array(air.shape)-1):
                        raise RuntimeError('Airborne snow left the computational domain')
                    flow=np.stack([sample(uk,coords) for uk in air.u],axis=1)
                    intensity=sample(air.intensity,coords)
                    decay=np.exp(-dt/cfg['turbulence_memory_s'])
                    turbulent[ids]=decay*turbulent[ids]+rng.normal(size=(len(ids),3))*(
                        np.sqrt(1-decay**2)*.95*intensity[:,None])
                    vel[ids]=grain_step(vel[ids],flow+turbulent[ids],diameter[ids],dt)
                    prev=pos[ids].copy()
                    pos[ids]+=vel[ids]*dt
                    bed0=sample(top,coords[:2]);bed1=sample(top,air.indices(pos[ids]).T[:2])
                    hit=pos[ids,2]<=bed1
                    stuck=ids[hit]
                    if len(stuck):
                        clearance=prev[hit,2]-bed0[hit]
                        alpha=np.clip(clearance/np.maximum(clearance+bed1[hit]-pos[stuck,2],1e-8),0,1)
                        pos[stuck]=prev[hit]+alpha[:,None]*(pos[stuck]-prev[hit])
                        pos[stuck,2]=sample(top,air.indices(pos[stuck]).T[:2])
                        near,owners=cKDTree(solid_x).query(pos[stuck])
                        attached=near<1.15*pitch
                        captured[stuck[attached]]=owners[attached]
                        offset[stuck[attached]]=pos[stuck[attached]]-solid_x[owners[attached]]
                        state[stuck]=2
                on_snow=(state==2)&(captured>=0)
                pos[on_snow]=solid_x[captured[on_snow]]+offset[on_snow]
                pos[on_snow,2]=np.maximum(pos[on_snow,2],np.maximum(0.,air.slope*(air.toe-pos[on_snow,0])))
        pos[state==0]=x[f,parent[state==0]]
        pos_history.append(pos.astype('f'));state_history.append(state.copy())
        stats.append([pm[state==1].sum(),pm[state==2].sum()])
    np.savez_compressed(output,xyz=pos_history,state=state_history,packet_mass=pm,parent=parent,
        diameter_m=diameter,mass_history=stats,meta=json.dumps(dict(fps=fps,source=Path(solid).name,
        seed=seed,air_pitch_m=pitch,air_step_s=dt,available_mass_fraction=cfg['available_mass_fraction'],settings=cfg)))
    print('Peak suspended mass and final suspended/deposited kg',np.max(stats,axis=0)[0],stats[-1])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('solid');parser.add_argument('output')
    parser.add_argument('--config',type=Path,default=Path(__file__).with_suffix('.toml'))
    args=parser.parse_args();simulate(args.solid,args.output,args.config)
