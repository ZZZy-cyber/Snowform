"""Release a bonded cube in still air and retain per-grain velocities and resolved contacts (SI)."""
import argparse
import ctypes
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from grain_material import discrete_population, load_material, read, ROOT
from slider_powder import projected_loading


def pack(diameter, edge, rng, gap_factor):
    """Grow a connected packing towards random points inside the cubic mould."""
    radius = diameter/2
    n = len(radius)
    points = np.zeros((n,3))
    tree = None
    parent = []
    for i in range(1,n):
        if (i-1)%32 == 0:
            tree = cKDTree(points[:i].copy())
            indexed = i
        recent = np.arange(indexed,i,dtype=int)
        r = radius[i]
        def nearby(p, reach):
            ids = tree.query_ball_point(p,reach)
            return np.r_[np.asarray(ids,dtype=int), recent]
        def acceptable(p):
            if max(abs(p)) > edge/2-r+1.e-14:
                return False
            idx = nearby(p, r+radius.max())
            return not np.any(np.linalg.norm(points[idx]-p,axis=1)<r+radius[idx]-1.e-12)
        for attempt in range(2000):
            target = rng.uniform(-edge/2+r,edge/2-r,3)
            _,near = tree.query(target,k=min(12,indexed))
            ids = np.r_[np.atleast_1d(near),recent]
            sep = np.linalg.norm(points[ids]-target,axis=1)
            a = ids[np.argmin(np.abs(sep-radius[ids]-r))]
            ray = target-points[a]
            p = points[a]+ray*((radius[a]+r)/np.linalg.norm(ray))
            if not acceptable(p):
                continue
            # If two load-bearing contacts are accessible, take the closest point
            # on their intersection circle. This avoids a tree of floppy chains.
            around = nearby(p,r+radius.max()+r)
            dist = np.linalg.norm(points[around]-p,axis=1)
            adjacent = around[(around!=a) & (dist<radius[around]+1.85*r)]
            for b in adjacent:
                axis = points[b]-points[a]
                length = np.linalg.norm(axis)
                axis /= length
                ra,rb = radius[a]+r,radius[b]+r
                cut = (length**2+ra**2-rb**2)/(2*length)
                if abs(cut)>=ra:
                    continue
                center = points[a]+axis*cut
                ortho = p-center
                ortho -= axis*(ortho@axis)
                offset=np.linalg.norm(ortho)
                if offset<1e-14:
                    continue
                two=center+ortho*(np.sqrt(ra*ra-cut*cut)/offset)
                if acceptable(two):
                    p=two
                    break
            points[i]=p
            parent.append((a,i))
            break
        else:
            raise RuntimeError(f'Unable to pack grain {i} in mould')
    pairs = cKDTree(points).query_pairs((2+gap_factor)*max(radius),output_type='ndarray')
    a,b=pairs.T
    dist=np.linalg.norm(points[a]-points[b],axis=1)
    gaps=dist-radius[a]-radius[b]
    if min(gaps)<-2.e-12:
        raise ArithmeticError('Overlapping initial grain cores')
    close=pairs[gaps<=gap_factor*np.minimum(radius[a],radius[b])+2.e-12]
    bonds=np.unique(np.sort(np.r_[close,np.asarray(parent)],axis=1),axis=0).astype('i')
    graph=coo_matrix((np.ones(len(bonds)),bonds.T),shape=(n,n))
    assert connected_components(graph,directed=False)[0]==1
    return points,bonds


def initial(cfg, material):
    exp=cfg['experiment']
    rng=np.random.default_rng(exp['seed'])
    rho=material['bulk']['pile']['density_kg_m3']
    edge=exp['edge_m']
    d,fine=discrete_population(material,edge**3*rho)
    order=np.argsort(-d)
    d,fine=d[order],fine[order]
    mass=material['ice_density']*np.pi/6*d**3
    points,bonds=pack(d,edge,rng,cfg['contact']['extra_neck_gap_radii'])
    points[:,2]-=min(points[:,2]-d/2)
    return points,d,fine,mass,bonds


def native():
    source=ROOT/'grain_drop_kernel.cpp'
    lib=ROOT/'__pycache__'/('grain-drop-'+hashlib.sha256(source.read_bytes()).hexdigest()[:16]+'.so')
    lib.parent.mkdir(exist_ok=True)
    if not lib.exists():
        with tempfile.TemporaryDirectory(dir=lib.parent) as tmp:
            built=Path(tmp)/lib.name
            subprocess.run(['c++','-std=c++17','-O3','-shared','-fPIC',str(source),'-o',str(built)],check=True)
            built.replace(lib)
    dll=ctypes.CDLL(str(lib))
    real=np.ctypeslib.ndpointer(dtype='float64',flags='C_CONTIGUOUS')
    ids=np.ctypeslib.ndpointer(dtype='int32',flags='C_CONTIGUOUS')
    ptr=ctypes.c_void_p
    signatures={'create_drop':([ctypes.c_int,real,real,real,real,ctypes.c_int,ids,real,ctypes.c_double],ptr),
                'run_drop':([ptr,ctypes.c_int,ctypes.c_double],None),'state_drop':([ptr,real,real,real,ids,real],ctypes.c_int),
                'count_joints':([ptr],ctypes.c_int),'copy_joints':([ptr,ids,real],None),
                'copy_contacts':([ptr,ids,real],None),'finish_drop':([ptr,real],None)}
    for name,(args,rt) in signatures.items():
        fn=getattr(dll,name);fn.argtypes=args;fn.restype=rt
    return dll


def sample_times(end,dt):
    phases=[(0.,.004,.0001),(.004,.016,.0002),(.016,.046,.0006),(.046,end,.002)]
    t=np.r_[0.,*[np.arange(lo,min(hi,end),stride) for lo,hi,stride in phases if lo<end],end]
    return np.unique(np.rint(t/dt).astype(int))


def solve(cfg, output, material, state=None):
    x0,d,fine,m,edges=initial(cfg,material) if state is None else state
    exp=cfg['experiment'];contact=cfg['contact'];bulk=material['bulk'];g=exp['gravity_m_s2']
    h=exp['clearance_m'];hit=np.sqrt(2*h/g);speed=g*hit;dt=contact['step_s']
    if dt<=0 or h<=0 or exp['postimpact_s']<=0:
        raise ValueError('Drop distance and numerical time scales must be positive')
    proxy=material['settling']
    loading=np.where(fine,projected_loading(proxy['diameter_m'],proxy['fall_speed_m_s']),material['ice_density'])
    E=bulk['pile']['young_pa'];tensile=bulk['pore_collapse']['tensile_strength_pa']
    opts=np.array([E,bulk['pile']['poisson'],tensile,tensile*contact['shear_to_tensile'],bulk['pile']['cap_pa'],
                   contact['damping_ratio'],contact['grain_friction'],contact['floor_friction'],
                   contact.get('floor_rolling_resistance',material['rolling']['rolling_resistance']),
                   g,contact['impulse_iterations'],contact['neck_radius_fraction'],contact.get('floor_adhesion_pa',0.),
                   contact.get('pair_adhesion_pa',0.),contact.get('joint_separation_radii',.13),
                   contact.get('joint_activation_m_s',.025)])
    if opts[8]<0 or min(opts[12:])<0 or (opts[13]>0 and opts[14]<=0):
        raise ValueError('Invalid contact resistance, adhesion or separation range')
    dll=native();n=len(m)
    sim=dll.create_drop(n,x0,d/2,m,loading,len(edges),edges,opts,speed)
    v=np.zeros_like(x0);w=v.copy();x=x0.copy();deg=np.bincount(edges.ravel(),minlength=n).astype('i')
    pos=[];vel=[];omega=[];degree=[];metrics=[];times=[];pairs=[];contacts=[];offsets=[0]
    def record(t,x,v,w,deg,a,values,ids):
        times.append(t);pos.append(x.astype('f'));vel.append(v.astype('f'));omega.append(w.astype('f'))
        degree.append(deg.astype('u2'));metrics.append(a.copy());pairs.append(ids);contacts.append(values.astype('f'))
        offsets.append(offsets[-1]+len(ids))
    for t in np.linspace(0.,hit,33)[:-1]:
        v[:,2]=-g*t
        record(t,x0+[0,0,h-.5*g*t*t],v,w,deg,np.zeros(7),np.empty((0,7)),np.empty((0,2),'i'))
    previous=0
    try:
        for step in sample_times(exp['postimpact_s'],dt):
            dll.run_drop(sim,int(step-previous),dt);previous=step
            audit=np.empty(7)
            count=dll.state_drop(sim,x,v,w,deg,audit)
            ids=np.empty((count,2),'i');values=np.empty((count,7))
            dll.copy_contacts(sim,ids,values)
            record(hit+step*dt,x,v,w,deg,audit,values,ids)
    finally:
        nj=dll.count_joints(sim)
        joint_pairs=np.empty((nj,2),'i');joints=np.empty((nj,5))
        dll.copy_joints(sim,joint_pairs,joints)
        broken=np.empty(len(edges));dll.finish_drop(sim,broken)
    x=np.asarray(pos);v=np.asarray(vel);metrics=np.asarray(metrics)
    times=np.asarray(times);after=np.maximum(times-hit,0)
    # Contact normals and their impulses are sampled on the *last* substep of each output.
    # Accumulated floor and aerodynamic impulses in metrics integrate every substep.
    total=m.sum();p=(m[None,:,None]*v).sum(axis=1)
    external=metrics[:,:3]+metrics[:,3:6]
    external[:,2]-=g*total*times
    error=np.max(np.linalg.norm(p-external,axis=1))/(total*speed)
    assert error<2e-6 and x[:,:,2].min()>=0
    gaps=x[:,:,2]-d[None,:]/2
    assert gaps.min()>-1e-9 and not np.any(np.isfinite(x)==False)
    assert np.array_equal(degree[0],degree[np.searchsorted(times,hit)])
    def footprint(row):
        center=np.average(row[:,:2],axis=0,weights=m)
        radii=np.linalg.norm(row[:,:2]-center,axis=1)
        order=np.argsort(radii)
        return float(2*np.interp(.90*total,np.cumsum(m[order]),radii[order]))
    footprints=np.array([footprint(row) for row in x])
    inset=x[0].copy();inset[:,2]-=h
    extent=(inset+d[:,None]/2).max(0)-(inset-d[:,None]/2).min(0)
    surviving_initial=np.asarray(degree[-1])>0
    surviving_any=surviving_initial.copy()
    surviving_any[joint_pairs[joints[:,1]<0].ravel()]=True
    stats=dict(grains=n,initial_bonds=len(edges),mass_kg=total,initial_extent_m=extent.tolist(),
               initial_bulk_density_kg_m3=total/exp['edge_m']**3,fine_mass_fraction=m[fine].sum()/total,
               first_floor_touch_s=hit,incident_speed_m_s=speed,dt_s=dt,postimpact_s=after[-1],
               momentum_error_fraction=error,peak_overlap_fraction_of_smaller_radius=metrics[-1,6],
               broken_bonds=int((broken>=0).sum()),first_break_after_touch_s=float(broken[broken>=0].min()) if (broken>=0).any() else None,
               footprint90_diameter_initial_m=footprints[0],footprint90_diameter_final_m=footprints[-1],
               unbonded_final_mass_fraction=float(m[~surviving_any].sum()/total),
               final_mass_without_original_bonds=float(m[~surviving_initial].sum()/total),
               collision_bonds_formed=nj,collision_bonds_final=int((joints[:,1]<0).sum()),
               final_kinetic_J=float(.5*(m*np.sum(v[-1]**2,axis=1)).sum()+.2*(m*(d/2)**2*np.sum(np.asarray(omega[-1])**2,axis=1)).sum()))
    output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output,xyz=x,velocity=v,angular_velocity=np.asarray(omega),time_s=times,
        diameter_m=d,mass_kg=m,fine=fine,edges=edges,break_after_touch_s=broken,degree=np.asarray(degree),
        footprint90_m=footprints,pair_offset=np.asarray(offsets),pairs=np.concatenate(pairs),contact=np.concatenate(contacts),
        joint_pairs=joint_pairs,joints=joints,cumulative_impulse=metrics,config=json.dumps(cfg),material=json.dumps(material),stats=json.dumps(stats))
    output.with_suffix('.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(json.dumps(stats,indent=2),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('output',type=Path)
    ap.add_argument('--config',type=Path,default=ROOT/'grain_drop.toml')
    ap.add_argument('--half-step',action='store_true')
    args=ap.parse_args();cfg=read(args.config)
    if args.half_step:cfg['contact']['step_s']/=2
    solve(cfg,args.output,load_material())
