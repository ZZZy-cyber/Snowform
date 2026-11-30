"""Surface-fines transport for a guided side impact. Use after drop_test.py."""
import argparse
import json
import hashlib
import tomllib
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from deform_surface import splat
from powder import Air, sample, grain_step, relaxation_time
from slider_erosion import SurfaceErosion
from snow_interface import LEVEL, SnowInterface


def scatter_cloud(folder, frame, positions, masses, diameters, pitch=.004, interface=None, box=None, loading_density=917., sigma=1.5):
    if len(masses):
        origin=np.floor(positions.min(axis=0)/pitch).astype(int)-7
        coordinates=positions/pitch-origin
        shape=tuple(np.ceil(coordinates.max(axis=0)).astype(int)+8)
        # Parcel kernel covers its unresolved footprint. Normalized and common to mass and optics.
        if interface is not None:
            # Voxel support never extends into the pile, the slider or the floor.
            # Normalize each parcel's truncated kernel before mass deposition.
            xyz=(np.moveaxis(np.indices(shape),0,-1)+origin)*pitch
            visible=(interface.sample(xyz.reshape(-1,3)).reshape(shape)<LEVEL)&(xyz[:,:,:,2]>0.)
            if box is not None:
                centre,half=box
                visible&=np.max(abs(xyz-centre),axis=-1)>=half
            support=sample(gaussian_filter(visible.astype('f'),sigma,mode='constant'),coordinates.T)
            if np.any(support<1e-7):raise ValueError('An airborne parcel has no exposed voxel support')
        else:
            visible=1.;support=1.
        def smooth(weights):
            field=splat(coordinates,weights/(support*pitch**3),shape)
            return visible*gaussian_filter(field,sigma,mode='constant')
        density=smooth(masses)
        extinction=smooth(3*masses/(loading_density*diameters))
        if not np.isclose(density.sum(dtype=float)*pitch**3,masses.sum(),rtol=1e-5):
            raise ArithmeticError('Voxelization lost fine snow')
    else:
        origin=np.zeros(3,int);density=extinction=np.zeros((1,1,1),'f')
    np.savez_compressed(folder/f'air_{frame:04d}.npz',kg_m3=density,extinction=extinction,ijk=origin,pitch=pitch)


def deposit(ids,pos,state,on_bed,body,half,xs,spacing,owner,offset,bed_height=None):
    """Capture an arrived parcel on the intersected snow surface, floor or moving block."""
    local=pos[ids]-body[:3]
    in_box=(abs(local).max(axis=1)<half)
    landed=ids[on_bed&~in_box]
    if len(landed):
        if bed_height is not None:
            pos[landed,2]=bed_height(pos[landed])
        else:
            pos[landed,2]=np.maximum(0.,pos[landed,2])
        distance,ind=cKDTree(xs).query(pos[landed])
        attach=distance<1.8*spacing
        owner[landed[attach]]=ind[attach]
        offset[landed[attach]]=pos[landed[attach]]-xs[ind[attach]]
        state[landed]=2
    struck=ids[in_box]
    if len(struck):
        disp=local[in_box].copy()
        side=np.argmax(abs(disp),axis=1)
        disp[np.arange(len(struck)),side]=np.where(disp[np.arange(len(struck)),side]>=0,half,-half)
        owner[struck]=-2;offset[struck]=disp;state[struck]=2


def apply_edge_upwash(flow,points,vel,fluctuation,diameter,body,half,pitch,loading,
                      retention=1.,radius_cells=1.,shear_time_s=0.):
    """Sub-grid coupling to positive resolved upwash at the two leading vertical corners.

    Radius is the nominal footprint; the weight tapers to zero at 1.5 radii and at
    the top/bottom faces. The Stokes-number transition is an empirical closure.
    """
    if retention==1.:return
    local=points-body[:3]
    radius=np.hypot(local[:,0]-half,abs(local[:,1])-half)
    radial=np.clip(1.5-radius/(radius_cells*pitch),0.,1.)
    vertical=np.clip((half-abs(local[:,2]))/pitch,0.,1.)
    weight=(radial**2*(3-2*radial))*(vertical**2*(3-2*vertical))
    if shear_time_s:
        slip=np.linalg.norm(flow+fluctuation-vel,axis=1)
        stokes=relaxation_time(slip,diameter,loading)/shear_time_s
        crossing=np.clip(stokes-.5,0.,1.)
        weight*=crossing**2*(3-2*crossing)
    flow[:,2]-=(1-retention)*weight*np.maximum(flow[:,2],0.)


def projected_loading(diameter,fall_speed):
    """Mass per nominal sphere volume for a given projected-diameter settling proxy."""
    re=1.2*diameter*fall_speed/1.8e-5
    return 18*1.8e-5*fall_speed*(1+.15*re**.687)/(9.81*diameter**2)


def record_replay_reference(output,solid,tape):
    """Bind recorded random IDs and air fields to the exact particle trajectories used."""
    with np.load(output) as f:
        hashes={key:hashlib.sha256(f[key].tobytes()).hexdigest() for key in
                ('xyz','state','diameter_m','parent','packet_mass','birth_position','birth_time','birth_velocity')}
        np.savez(tape/'reference.npz',packet_id=f['packet_id'],hashes=json.dumps(hashes),
                 solid_sha256=hashlib.sha256(Path(solid).read_bytes()).hexdigest())


def simulate(source,folder,transport=None,record_air=None):
    folder.mkdir(parents=True,exist_ok=True)
    with np.load(source) as d:
        x,v,vol,mass,block=(d[k] for k in ('xyz','velocity','volume','mass','cube'))
        meta=json.loads(str(d['meta']))
    if record_air is not None:
        if meta['settings']['powder'].get('release')!='material_surface':
            raise ValueError('Paired replay requires recorded snow-surface release events')
        record_air.mkdir(parents=True,exist_ok=True)
    settings=meta['settings']; cfg=settings['powder'];box=settings['cube']
    options={} if transport is None else tomllib.loads(transport.read_text())
    proxy=options.get('settling_proxy')
    loading=917. if proxy is None else projected_loading(proxy['diameter_m'],proxy['fall_speed_m_s'])
    sub=cfg['air_substeps'];dt=1/(meta['fps']*sub);half=box['edge_m']/2
    pitch=cfg['air_pitch_m'];rng=np.random.default_rng(cfg['seed'])
    air=Air(x,dict(slope=0,toe_x=0),pitch,padding=((.34,.24,.08),(.38,.24,.40)))
    steps=int(np.ceil(2*half/(.6*pitch)))
    axis=((np.arange(steps)+.5)/steps*2-1)*half
    samples=np.stack(np.meshgrid(axis,axis,axis,indexing='ij'),-1).reshape(-1,3)
    block_vol=np.full(len(samples),(2*half/steps)**3)
    # Weight by displaced volume at the snow reference density; steel mass never enters the snow budget.
    drive_mass=np.r_[mass,block_vol*settings['pile']['density_kg_m3']]
    npp=cfg['parcels_per_point']
    parent=np.repeat(np.arange(len(mass)),npp)
    pm=mass[parent]*cfg['available_mass_fraction']/npp
    diam=np.exp(rng.uniform(np.log(cfg['min_diameter_m']),np.log(cfg['max_diameter_m']),len(parent)))
    threshold=rng.exponential(cfg['mean_exposure_m'],len(parent))
    exposure=np.zeros(len(mass))
    erosion=SurfaceErosion(parent,threshold,meta['reference_spacing_m'],rng,options.get('side_shedding',False)) if cfg.get('release')=='material_surface' else None
    state=np.zeros(len(parent),'B')
    pos=np.zeros((len(parent),3));vel=np.zeros_like(pos);turb=np.zeros_like(pos)
    # Deposits follow the contacted surface or remain on the floor.
    owner=np.full(len(parent),-1,int);offset=np.zeros_like(pos)
    states=[];positions=[];heights=[];stats=[]
    active_domain=np.array(air.shape)-1
    interface=None
    for frame in range(len(x)):
        for k in range(1,sub+1) if frame else ():
            w=k/sub
            xs=(1-w)*x[frame-1]+w*x[frame];vs=(1-w)*v[frame-1]+w*v[frame]
            volume=(1-w)*vol[frame-1]+w*vol[frame]
            body=(1-w)*block[frame-1]+w*block[frame]
            radius=.45*np.cbrt(volume)
            top=air.bed(xs,radius)
            if erosion is not None:
                interface=SnowInterface(xs,volume)
                air.advance(xs,vs,mass,volume,dt,box=(body[:3],half,body[3:6]))
                load=(block[frame-1,13]-block[frame,13])*meta['fps']
            else:
                air.advance(np.vstack([xs,body[:3]+samples]),np.vstack([vs,np.broadcast_to(body[3:6],samples.shape)]),
                            drive_mass,np.r_[volume,block_vol],dt)
                grid=air.indices(xs).T
                surface=sample(top,grid[:2])
                depth=cfg['exposed_depth_m']
                exposed=np.clip(1-(surface-xs[:,2]-radius)/depth,0,1)
                speed=np.linalg.norm(vs,axis=1)
                # Material excitation must coincide with the advancing face or its two side edges.
                local=xs-body[:3]
                near=(np.abs(local[:,1])<half+2*depth)&(np.abs(local[:,0]-half)<half+2*depth)
                contact=abs(body[13])>1e-5
                exposure+=dt*contact*near*exposed*np.maximum(0,speed-cfg['entrainment_speed_m_s'])
                mobile=contact & near & (exposed>0) & (speed>cfg['entrainment_speed_m_s'])
                born=np.flatnonzero((state==0)&mobile[parent]&(exposure[parent]>=threshold))
                if len(born):
                    src=parent[born]
                    pos[born]=xs[src]
                    pos[born,:2]+=rng.uniform(-.35,.35,(len(born),2))*meta['reference_spacing_m']
                    pos[born,2]=np.maximum(xs[src,2]+radius[src],sample(top,air.indices(pos[born]).T[:2]))+.001
                    rel=pos[born]-body[:3]
                    inside=np.max(abs(rel),axis=1)<=half
                    # Only release through a snow-air interface. A particle covered by the slider stays attached.
                    born=born[~inside];src=src[~inside]
                    # Unresolved shear near the moving face supplies launch agitation. The
                    # turbulent velocity decorrelates and the particles then slip through the air.
                    slip=np.maximum(0.,body[3]-vs[src,0])
                    sigma=np.sqrt(speed[src]*slip)
                    turb[born]=rng.normal(size=(len(src),3))*sigma[:,None]*.45
                    turb[born,2]=abs(turb[born,2])+.80*sigma
                    vel[born]=vs[src]+turb[born]
                    state[born]=1
            ids=np.flatnonzero(state==1)
            noise=rng.normal(size=(len(ids),3))
            if record_air is not None:
                step=(frame-1)*sub+k
                np.savez(record_air/f'step_{step:04d}.npz',u=air.u,intensity=air.intensity,
                         origin=air.origin,pitch=air.h,ids=ids,noise=noise)
            if len(ids):
                coords=air.indices(pos[ids]).T
                if (coords<0).any() or (coords.T>=active_domain).any():
                    raise ValueError('Expand air domain')
                flow=np.stack([sample(u,coords) for u in air.u],axis=1)
                decay=np.exp(-dt/cfg['turbulence_memory_s'])
                intensity=sample(air.intensity,coords)
                turb[ids]=decay*turb[ids]+noise*np.sqrt(1-decay**2)*intensity[:,None]
                if 'edge_flow' in options:
                    apply_edge_upwash(flow,pos[ids],vel[ids],turb[ids],diam[ids],body,half,pitch,loading,**options['edge_flow'])
                vel[ids]=grain_step(vel[ids],flow+turb[ids],diam[ids],dt,loading)
                pos[ids]+=vel[ids]*dt
                if erosion is None:
                    on_bed=pos[ids,2]<=sample(top,air.indices(pos[ids]).T[:2])
                else:
                    # A parcel may skim within half a voxel of the interface.
                    on_bed=(interface.sample(pos[ids])>LEVEL+.025)|(pos[ids,2]<=0.)

                bed_height=None if erosion is not None else lambda points:sample(top,air.indices(points).T[:2])
                deposit(ids,pos,state,on_bed,body,half,xs,meta['reference_spacing_m'],owner,offset,bed_height)
            if erosion is not None:
                # Geometry and contact are sampled at the right endpoint. Existing
                # grains have already integrated dt; new ones start here at age zero.
                erosion.release(xs,vs,volume,body,half,load,dt,(frame-1+w)/meta['fps'],
                                cfg['entrainment_speed_m_s'],state,pos,vel,interface)
            on_snow=(state==2)&(owner>=0)
            pos[on_snow]=xs[owner[on_snow]]+offset[on_snow]
            on_block=owner==-2
            pos[on_block]=body[:3]+offset[on_block]
        floating=state==1;landed=state==2
        scatter_cloud(folder,frame,pos[floating],pm[floating],diam[floating],
                      interface=interface,box=(block[frame,:3],half),loading_density=loading)
        if floating.any():
            bed_height=interface.top(pos[floating]) if interface is not None else sample(top,air.indices(pos[floating]).T[:2])
            height=pos[floating,2]-bed_height
            heights.append([np.quantile(height,.95),height.max()])
        else:heights.append([0.,0.])
        states.append(state.copy());positions.append(pos.astype('f'))
        stats.append([pm[floating].sum(),pm[landed].sum()])
    used=state!=0
    np.savez_compressed(folder/'fines.npz',state=np.asarray(states)[:,used],xyz=np.asarray(positions)[:,used],
        packet_id=np.flatnonzero(used),parent=parent[used],packet_mass=pm[used],diameter_m=diam[used],deposited_owner=owner[used],
        heights_m=heights,mass_history=stats,loading_density=loading,transport=json.dumps(options),**(erosion.records(used) if erosion is not None else {}))
    if record_air is not None:record_replay_reference(folder/'fines.npz',source,record_air)
    print('Released parcels:',used.sum(),'peak suspended kg:',np.max(stats,axis=0)[0],'final kg:',stats[-1],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('solid',type=Path);p.add_argument('folder',type=Path)
    p.add_argument('--transport',type=Path,help='Optional side-impact plume closure')
    p.add_argument('--record-air',type=Path,help='Record air and parcel innovations for paired transport experiments')
    args=p.parse_args();simulate(args.solid,args.folder,args.transport,args.record_air)
