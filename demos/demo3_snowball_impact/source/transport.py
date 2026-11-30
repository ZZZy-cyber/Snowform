"""Continue the same cohesive neck/contact engine through airborne motion, floor impact and rest."""
import argparse
import ctypes as ct
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import subprocess
import time
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
def read(path):
    with np.load(path) as z:return dict(z)
def dump(path,a):
    path.write_text(json.dumps(a,indent=2,allow_nan=False,default=lambda v:np.asarray(v).tolist())+'\n')
def native():
    src=ROOT/'source/transport_kernel.cpp'
    digest=hashlib.sha256(src.read_bytes()+(ROOT/'source/impact_kernel.cpp').read_bytes()).hexdigest()[:16]
    so=Path(tempfile.gettempdir())/('snow-tail-'+digest+'.dylib')
    if not so.exists():subprocess.run(['c++','-std=c++17','-O3','-shared','-fPIC',str(src),'-o',str(so)],check=True)
    l=ct.CDLL(str(so));p=ct.c_void_p
    l.sf_start.argtypes=[ct.c_int,ct.c_int]+[p]*8;l.sf_start.restype=p
    l.sf_dump.argtypes=[p]*6;l.sf_restore.argtypes=[p,p,ct.c_double];l.sf_free.argtypes=[p]
    l.snow_tail_start.argtypes=[p,p];l.snow_tail_start.restype=p
    l.snow_tail_advance.argtypes=[p,p,ct.c_double,ct.c_int]
    l.snow_tail_air.argtypes=[p,p,p,p];l.snow_tail_dump.argtypes=[p]*4;l.snow_tail_free.argtypes=[p]
    return l
def ptr(*a):return [v.ctypes.data for v in a]
def expand(a,f):
    x,v,w=[np.array(f[k],dtype=float) for k in ('x','v','omega')]
    m=a['mass'].copy();r=a['radius'].copy();I=.4*m*r**2;n=len(m);lab=f['component'];count=np.bincount(lab)
    # Release only already-free grains with no interbody contact. Equal masses occupy a tetrahedron;
    # the collision proxies use equivalent ice volume. The quadrature offsets fit the measured open space.
    rc=np.cbrt(3*m/(16*np.pi*917.));offset=1.25*rc;extent=rc+offset
    eligible=(count[lab]==1)&(x[:,0]+extent<0)&(x[:,2]>extent)&(offset**2<.6*r*r)
    pairs=cKDTree(x).query_pairs(2*max(extent.max(),r.max())*1.05,output_type='ndarray')
    i,j=pairs.T;blocked=np.linalg.norm(x[i]-x[j],axis=1)<np.maximum(extent,r)[i]+np.maximum(extent,r)[j]+2e-6
    eligible[np.unique(pairs[blocked])]=False
    parent=np.flatnonzero(eligible);rng=np.random.default_rng(20319)
    tetra=np.array([[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]],float)/np.sqrt(3)
    rot=Rotation.random(len(parent),random_state=rng).as_matrix() if len(parent) else np.empty((0,3,3))
    off=(tetra@rot.transpose(0,2,1))*offset[parent,None,None]
    ix=np.vstack((parent,np.arange(n,n+len(parent)*3).reshape(-1,3).T)).T # k=0 occupies original slot
    physical_owner=np.r_[np.arange(n),np.repeat(parent,3)]
    xx=x[physical_owner].copy();vv=v[physical_owner].copy();ww=w[physical_owner].copy()
    mass=m[physical_owner].copy();radius=r[physical_owner].copy();inertia=I[physical_owner].copy()
    xx[ix]+=off;vv[ix]+=np.cross(w[parent,None,:],off)
    mass[ix]=m[parent,None]/4;radius[ix]=rc[parent,None]
    inertia[ix]=mass[ix]*(.4*r[parent,None]**2-2*offset[parent,None]**2/3)
    # Exact rigid-body quadrature conditions in mass, centroid, momentum, inertia and kinetic energy.
    kinetic=lambda M,i,U,W:.5*np.sum(M*np.sum(U*U,1)+i*np.sum(W*W,1))
    before=kinetic(m,I,v,w);after=kinetic(mass,inertia,vv,ww)
    am0=np.sum(m[:,None]*np.cross(x,v)+I[:,None]*w,axis=0)
    am1=np.sum(mass[:,None]*np.cross(xx,vv)+inertia[:,None]*ww,axis=0)
    err=dict(mass_direct_kg=mass.sum()-m.sum(),momentum_Ns=float(np.linalg.norm(mass@vv-m@v)),
             angular_Nms=float(np.linalg.norm(am1-am0)),kinetic_J=after-before)
    assert max(map(abs,err.values()))<1e-11 and np.all(inertia>0)
    # Declare a mass-quadrature of fine sizes. Each sample represents m_k of dry ice grains.
    # Diameter is material-bound, not a change to any launch or breakup velocity.
    q=rng.permutation(n);d0=.00019*(.00088/.00019)**((q+.5)/n)
    grain=d0[physical_owner].copy()
    if len(parent):
        bins=np.array([.00021,.00034,.00055,.00083]);grain[ix]=bins[None,:]*np.exp(rng.uniform(-.13,.13,(len(parent),1)))
    return (xx,vv,ww,mass,radius,inertia,parent,ix,physical_owner,grain,err)
def components(n,edges,alive):
    e=edges[alive]
    g=csr_matrix((np.ones(len(e)),(e[:,0],e[:,1])),shape=(n,n))
    return connected_components(g,directed=False)[1].astype('i4')
def main(tier,limit=4.):
    target=ROOT/tier;input_dir=target/'impact';a=read(input_dir/'initial.npz');f=read(input_dir/'handoff.npz')
    x,v,w,m,r,I,parents,ix,owner,grain,join=expand(a,f);n=len(a['mass']);npnt=len(x)
    L=native();keep=~f['broken'];edges=np.ascontiguousarray(a['edges'][keep],'i4');props=np.ascontiguousarray(a['bond_props'][keep])
    restored=np.ascontiguousarray(f['bond_state'][keep]);st0=f['ledger'];qp=a['kernel_params'];g=float(qp[10]);t0=float(f['t'])
    s=L.sf_start(npnt,len(edges),*ptr(x,v,w,m,r,edges,props,qp));L.sf_restore(s,restored.ctypes.data,t0)
    tail=L.snow_tail_start(s,I.ctypes.data);b=restored.copy();st=np.zeros(17);ex=np.zeros(13);first=np.full(npnt,-1.)
    quat=np.zeros((npnt,4));quat[:,3]=1.;lab=f['component'].copy();vol=f['volume'].copy()
    unique_ids=np.arange(n);mp=a['mass'];phys_t=[t0];xout=[];vout=[];qout=[];cout=[];fines=[];volumes=[]
    px=[];pv=[];pq=[];pm=[];rows=[]
    total_mass=m.sum();p0=m@v;interval=1/120;wall=time.monotonic();last_p=None;quiet=0.
    # Bound the fastest surviving bond/ground contact frequency. The Verlet neighbour-list parameters
    # are inherited from the impact kernel, and the timestep stays below the impact stability bound.
    sumk=np.bincount(edges.ravel(),weights=np.repeat(props[:,1],2),minlength=npnt)
    kplane=1.8*m*1e6/(220*qp[0]**2)
    hmax=.32*np.min(np.sqrt(m/(sumk+3*kplane)))
    hmax=min(hmax,float(a['dt'])*2.0)
    substeps=int(np.ceil(interval/hmax));dt=interval/substeps
    energy0=.5*np.sum(m*np.sum(v*v,axis=1)+I*np.sum(w*w,axis=1))+g*m@x[:,2]+st0[10]+st0[11]
    def coeff():
        c=np.bincount(lab);sizes=c[lab];vv=np.bincount(lab,weights=vol)
        cm=np.bincount(lab,weights=mp);D=np.cbrt(6*vv/np.pi);ratio=np.pi*D**2/(4*cm)
        free=sizes[owner]==1;d=np.where(free,grain,D[lab[owner]])
        area=np.where(free,1.5/(917*grain),ratio[lab[owner]])
        L.snow_tail_air(tail,s,*ptr(np.ascontiguousarray(area),np.ascontiguousarray(d)))
    def record(t,totalsteps):
        nonlocal last_p
        parent_x=x[:n].copy();parent_v=v[:n].copy()
        parent_x[parents]=x[ix].mean(axis=1);parent_v[parents]=v[ix].mean(axis=1)
        xout.append(parent_x.astype('f4'));vout.append(parent_v.astype('f4'));qout.append(quat[:n].astype('f4'));cout.append(lab.copy())
        if len(ix):
            ids=ix.ravel();px.append(x[ids].astype('f4'));pv.append(v[ids].astype('f4'));pq.append(quat[ids].astype('f4'))
        free=np.bincount(lab)[lab]==1;fines.append(free);volumes.append(vol.astype('f4'))
        mom=m@v;grav=np.array([0,0,-g*total_mass*(t-t0)])
        ke=.5*np.sum(m*np.sum(v*v,1)+I*np.sum(w*w,1));ge=float(g*m@x[:,2])
        contact=(x[:,2]<=r+1e-6);touch=first>=0
        edge_count=int(np.sum(b[:,0]>=1));disp=0 if last_p is None else np.linalg.norm(x-last_p,axis=1).max()
        vv=np.linalg.norm(v,axis=1);sorted_speed=np.argsort(vv);percentile=vv[sorted_speed[np.searchsorted(np.cumsum(m[sorted_speed]),.99*m.sum())]]
        spin_speed=np.sqrt(m@(np.sum(w*w,axis=1)*r*r)/total_mass)
        row=dict(t=t,substeps=totalsteps,kinetic_J=ke,potential_J=ge,
                 strain_J=st[10]+st[11] if totalsteps else st0[10]+st0[11],air_work_J=ex[3],rolling_loss_J=ex[4],
                 wall_loss_J=ex[5],floor_loss_J=ex[6],fracture_loss_J=st[6],plastic_loss_J=st[7],
                 dashpot_loss_J=st[8],sliding_loss_J=st[9],all_momentum_err_Ns=np.linalg.norm(mom-p0-st[:3]-st[3:6]-ex[:3]-grav),
                 touching_kg=m[contact].sum(),ever_floor_kg=m[touch].sum(),airborne_high_kg=m[x[:,2]>r+.035].sum(),
                 first_floor_t=ex[8] if totalsteps else -1.,normal_deflection_m=ex[7],
                 max_wall_deflection_m=st[14],peak_speed=vv.max(),speed_p99=percentile,
                 rms_surface_spin_m_s=spin_speed,max_frame_travel=disp,floor_impulse_x=st[3],floor_impulse_y=st[4],floor_impulse_z=st[5],
                 wall_impulse_x=st[0],wall_impulse_y=st[1],wall_impulse_z=st[2],air_impulse_x=ex[0],air_impulse_y=ex[1],air_impulse_z=ex[2],
                 broken_new=edge_count,broken_this_frame=edge_count-(rows[-1]['broken_new'] if rows else 0),components=int(lab.max()+1),dynamic_components=int(lab.max()+1+3*len(parents)),internal_pair_impulse_Ns=st[13])
        row['energy_residual_J']=ke+ge+row['strain_J']+st[6]+st[7]+st[8]+st[9]+ex[4]-ex[3]-energy0
        assert np.isfinite(ke) and row['all_momentum_err_Ns']<1e-7,row
        last_p=x.copy();rows.append(row)
    coeff();record(t0,0)
    print(f'{tier}: {n} parents, {len(parents)} released tetrahedra, {npnt} dynamic parcels; dt {dt:.3g}, {substeps} steps/output',flush=True)
    nsteps=0
    for frame in range(1,int(limit/interval)+1):
        L.snow_tail_advance(tail,s,dt,substeps);nsteps+=substeps
        L.sf_dump(s,*ptr(x,v,w,b,st));L.snow_tail_dump(tail,*ptr(quat,first,ex))
        lab=components(n,edges,b[:,0]<1)
        if len(edges):
            W=np.bincount(a['edges'].ravel(),weights=np.repeat(a['bond_props'][:,2],2),minlength=n)
            dplastic=np.bincount(edges.ravel(),weights=np.repeat((b[:,1]-restored[:,1])*props[:,2],2),minlength=n)
            vol=f['volume']*np.exp(3*dplastic/W)
        coeff();t=t0+frame*interval;phys_t.append(t);record(t,nsteps)
        row=rows[-1]
        # Count a settled snow bed only once its measured velocities AND displacements are small.
        # Static grains supported on other snow need never touch the rigid ground themselves.
        stable=(row['first_floor_t']>0 and row['airborne_high_kg']<total_mass*.01 and row['speed_p99']<.012 and row['peak_speed']<.05 and row['rms_surface_spin_m_s']<.027)
        quiet=quiet+interval if stable else 0.
        if frame%30==0:print(f"{tier} tail {frame*interval:.2f}s, peak {row['peak_speed']:.3f}m/s, floor {100*row['ever_floor_kg']/total_mass:.1f}%, time {time.monotonic()-wall:.1f}s",flush=True)
        if quiet>=.30:break
    L.sf_free(s);L.snow_tail_free(tail)
    arr=dict(t=np.array(phys_t),x=np.array(xout),v=np.array(vout),quat=np.array(qout),component=np.array(cout),mass=mp,volume=f['volume'],
             volume_final=vol,volume_frames=np.array(volumes),free=np.array(fines),grain_diameter_m=grain[:n],split_parent=parents,gravity=g)
    packet_ids=ix.ravel()
    packet=dict(t=arr['t'],x=np.array(px),v=np.array(pv),quat=np.array(pq),parent_id=owner[packet_ids],fraction=np.full(len(packet_ids),.25),
        mass=m[packet_ids],radius=r[packet_ids],grain_diameter_m=grain[packet_ids],first_floor_s=first[packet_ids])
    for name,data in [('transport',arr),('transport_packets',packet)]:
        tmp=target/(name+'.tmp.npz');np.savez_compressed(tmp,**data);tmp.replace(target/(name+'.npz'))
    with (target/'transport_ledger.csv').open('w') as fp:
        writer=csv.DictWriter(fp,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    floor_start=np.full(n,np.inf);np.minimum.at(floor_start,owner,np.where(first>=0,first,np.inf));floor_start[~np.isfinite(floor_start)]=-1
    np.savez_compressed(target/'transport_ground_history.npz',first_floor_s=floor_start,actual_first_floor_s=first,mass=m,owner=owner,prior_edge_id=np.flatnonzero(keep),final_edge_state=b)
    summary=dict(tier=tier,model='continuous CPU cohesive/contact DEM plus still-air drag and rolling resistance',split_moments_error=join,
       n_material=n,n_integrated=npnt,split_parents=len(parents),packet_mass_kg=m[packet_ids].sum(),first_floor_t=ex[8],end_t=phys_t[-1],
       quiet_duration_s=quiet,substeps=nsteps,dt=dt,frames=len(rows),settled=quiet>=.30,energy_ref_J=energy0,
       max_momentum_residual_Ns=max(r['all_momentum_err_Ns'] for r in rows),peak_floor_deflection_m=ex[7],final=row,
       ground_min_max_z_m=[float(x[:,2].min()),float(x[:,2].max())],physical_bounds_m=[x.min(0),x.max(0)],
       wall_contact_yz_bounds=[[ex[9],ex[10]],[ex[11],ex[12]]],max_wall_deflection_m=max(r['max_wall_deflection_m'] for r in rows),elapsed_s=time.monotonic()-wall)
    dump(target/'transport_report.json',summary);print('complete',tier,summary['settled'],summary['end_t'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tier',help='case directory below full_event with impact/{initial,handoff}.npz');p.add_argument('--limit',type=float,default=4.)
    args=p.parse_args();main(args.tier,args.limit)
