"""Run the finite-volume powder-bed / near-field MPM / detached parcel preview."""
import argparse
import csv
import ctypes as ct
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from scene import PHYSICAL_DURATION, SAMPLES, STATIONS, WIDTHS, pose, terrain

ROOT = Path(__file__).resolve().parent
FIELDS = ['activated_mass_kg','deposited_mass_kg','contact_work_J','contact_kinetic_J',
          'impulse_x_Ns','impulse_y_Ns','impulse_z_Ns','contact_rows','directly_hit',
          'finite_bonds','broken_bonds','fracture_J','pore_work_J','bond_plastic_work_J',
          'peak_height_m','lower_layer_cut_kg','mass_at_domain_boundary_kg','basal_impact_loss_J','repose_mass_distance_kg_m','backing_compaction_work_J','max_backing_settlement_m','postproject_count','max_postproject_m','postproject_mass_distance_kg_m','boot_binding_contact_rows','boot_binding_work_J']

def build():
    src=ROOT/'source'
    binary=src/('cut_solver.dylib' if sys.platform=='darwin' else 'cut_solver.so')
    sources=list(src.glob('*.cpp'))+list(src.glob('*.hpp'))+list(src.glob('*.inc'))
    if not binary.exists() or binary.stat().st_mtime<max(p.stat().st_mtime for p in sources):
        subprocess.run(['c++','-std=c++17','-O3','-shared','-fPIC',str(src/'cut_solver.cpp'),'-o',str(binary)],check=True)
    lib=ct.CDLL(str(binary))
    I,D,P=ct.c_int,ct.c_double,ct.c_void_p
    lib.start.argtypes=[I,I,D,D,D,D,I,D,P,I,P,P,I]
    lib.start.restype=P
    lib.advance.argtypes=[P,P,I,D]
    lib.count.argtypes=[P]
    lib.count.restype=I
    lib.dump.argtypes=[P]*17
    lib.accessory.argtypes=[P,I,I,I,D,P,P]
    lib.read_schedule.argtypes=[P,P,P]
    lib.prescribe_schedule.argtypes=[P,I,P,P]
    lib.finish.argtypes=[P]
    return lib

def run(args):
    out=Path(args.output);frames=out/'frames';frames.mkdir(parents=True,exist_ok=True)
    if (out/'complete.json').exists():
        raise FileExistsError(f'{out} already contains a completed event; choose a fresh --output')
    lib=build()
    h=.030;dz=.024;layers=7;grid=.052
    x=np.arange(-5.55,10.06,h);y=np.arange(-3.63,6.31,h)
    xx,yy=np.meshgrid(x,y)
    initial=np.ascontiguousarray(terrain(xx,yy),dtype=np.float64)
    np.savez_compressed(out/'terrain_grid.npz',x=x,y=y,initial=initial.astype('f'),h=h,dz=dz,layers=layers)
    cfg={'length_units':'metres','time_units':'seconds','layer_thickness_m':dz,
         'backing_initial_thickness_m':.065,'backing_initial_density_kg_m3':260.,'deposited_repose_degrees':34.,'upper_layer_m':5*dz,'lower_resolved_layer_m':2*dz,'upper_rho_kg_m3':'93..126',
         'lower_rho_kg_m3':'242..267','surface_cell_m':h,'mpm_grid_m':grid,
         'dt_s':PHYSICAL_DURATION/(SAMPLES-1)/args.steps,'substeps_per_output':args.steps,
         'duration_s':PHYSICAL_DURATION,'samples':SAMPLES,'accessory_collider':'2.5mm signed distance field, union of actual closed boot and binding pieces','ski_contact':not args.no_contact,'wake_without_contact':args.no_contact,
         'interstitial_air_velocity_m_s':[.24,.10,0.],'air_density_kg_m3':1.18,
         'fine_effective_radius_m':[.00024,.01272],'snow_ice_density_kg_m3':917,'seed':'deterministic source cell/layer hash',
         'compaction_and_fracture':'Snowform snow26 return_volume and terminal Demo 3 bond.inc',
         'backend':'local C++17 CPU, sparse occupied-node updates, trilinear MPM, 92% FLIP'}
    (out/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')
    engine=lib.start(len(x),len(y),x[0],y[0],h,dz,layers,grid,initial.ctypes.data,len(STATIONS),STATIONS.ctypes.data,WIDTHS.ctypes.data,2 if args.no_contact else 1)
    fieldfile=ROOT/'assets'/'accessory_solid.npz'
    if not fieldfile.exists(): subprocess.run([sys.executable,str(ROOT/'source'/'accessory_field.py')],check=True)
    with np.load(fieldfile) as data:
        mask=np.ascontiguousarray(data['solid'],dtype='u1');origin=np.ascontiguousarray(data['origin'],dtype='f8')
        lib.accessory(engine,*mask.shape,float(data['pitch']),origin.ctypes.data,mask.ctypes.data)
    if args.wake_schedule:
        if not args.no_contact: raise ValueError('Prescribed activation is for the no-contact comparison')
        with np.load(args.wake_schedule) as schedule:
            if not np.isclose(float(schedule['dt']),cfg['dt_s']): raise ValueError('Wake schedule step mismatch')
            ids=np.ascontiguousarray(schedule['id'],dtype='i4');birth=np.ascontiguousarray(schedule['step'],dtype='i4')
            lib.prescribe_schedule(engine,len(ids),ids.ctypes.data,birth.ctypes.data)
    dt=cfg['dt_s'];nsteps=(SAMPLES-1)*args.steps
    poses=np.empty((nsteps+1,4,3),dtype=np.float64)
    for k in range(nsteps+1):
        c,A=pose(k*dt);poses[k,0]=c;poses[k,1:]=A.T
    surface=np.empty_like(initial);deposited=np.empty_like(initial);sink,srho,toprho=[np.empty_like(initial) for _ in range(3)]
    rows=[];start_time=time.monotonic()
    for frame in range(SAMPLES):
        t=frame*args.steps*dt
        if frame:lib.advance(engine,poses[(frame-1)*args.steps:].ctypes.data,args.steps,dt)
        n=lib.count(engine);pos=np.empty((n,3));vel=np.empty_like(pos)
        radius,mass,rho,alpha=[np.empty(n) for _ in range(4)]
        ids,state,links,hit=[np.empty(n,np.int32) for _ in range(4)];stats=np.empty(len(FIELDS))
        arrays=surface,deposited,sink,srho,toprho,pos,vel,radius,mass,rho,alpha,ids,state,links,hit,stats
        lib.dump(engine,*(a.ctypes.data for a in arrays))
        if not all(np.all(np.isfinite(a)) for a in (pos,vel,surface,stats)):
            raise ValueError(f'Non-finite state in frame {frame}')
        idx=np.clip(np.rint((pos[:,0]-x[0])/h).astype(int),0,len(x)-1)
        idy=np.clip(np.rint((pos[:,1]-y[0])/h).astype(int),0,len(y)-1)
        air=state==2;above=pos[:,2]-surface[idy,idx]
        entry={'frame':frame,'time_s':t,**dict(zip(FIELDS,stats)),
               'active_mpm':int((state==1).sum()),'airborne_parcels':int(air.sum()),
               'airborne_mass_kg':mass[air].sum(),'deposited_parcels':int((state==3).sum()),
               'airborne_z_p95_m':float(np.percentile(above[air],95)) if air.any() else 0.,
               'maximum_airborne_m':float(above[air].max()) if air.any() else 0.,
               'mass_above_virgin_plus_12cm_kg':float(mass[(state!=3)&(pos[:,2]>initial[idy,idx]+.12)].sum()),
               'max_speed_m_s':float(np.max(np.linalg.norm(vel,axis=1),initial=0.)),
               'lowered_surface_m':float(np.max(initial-surface)),'raised_surface_m':float(np.max(surface-initial))}
        rows.append(entry)
        if not args.schedule_only and ((not args.no_contact and (not args.pilot or frame%5==0)) or frame in (0,SAMPLES-1)):
            framefile=frames/f'frame_{frame:04d}.npz'
            np.savez_compressed(framefile.with_suffix('.part.npz'),t=t,pos=pos.astype('f'),velocity=vel.astype('f'),
                            radius=radius.astype('f'),mass=mass.astype('f'),density=rho.astype('f'),alpha=alpha.astype('f'),
                            id=ids,state=state.astype('u1'),links=links.astype('i2'),hit=hit.astype('u1'),
                            surface=surface.astype('f'),deposit_mass=deposited.astype('f'),support_sink=sink.astype('f'),
                            support_density=srho.astype('f'),surface_density=toprho.astype('f'))
            framefile.with_suffix('.part.npz').replace(framefile)
        if frame%10==0:
            print(f'{frame:3d} / {SAMPLES-1}, t={t:.3f}, activated={n}, air={air.sum()}, p95={entry["airborne_z_p95_m"]:.3f}, max(v)={entry["max_speed_m_s"]:.2f}, {time.monotonic()-start_time:.1f} s wall',flush=True)
    n=lib.count(engine);ids=np.empty(n,np.int32);birth=np.empty_like(ids)
    lib.read_schedule(engine,ids.ctypes.data,birth.ctypes.data)
    np.savez_compressed(out/'wake_schedule.npz',id=ids,step=birth,dt=dt)
    lib.finish(engine)
    with (out/'diagnostics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    (out/'complete.json').write_text(json.dumps({'frames':len(rows),'seconds_wall':time.monotonic()-start_time,'last':rows[-1]},indent=2)+'\n')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--output',default=str(ROOT/'cache_assembly'))
    ap.add_argument('--no-contact',action='store_true')
    ap.add_argument('--schedule-only',action='store_true',help='Save fixed source activation schedule and statistics only')
    ap.add_argument('--wake-schedule',type=Path,help='Source IDs and substeps from loaded run for an exactly matched control')
    ap.add_argument('--pilot',action='store_true',help='Compute full event, store each fifth checkpoint.')
    ap.add_argument('--steps',type=int,default=32,help='Substeps per physical output sample')
    run(ap.parse_args())
