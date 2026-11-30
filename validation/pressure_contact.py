"""Reproducible numerical checks for the mesoscale contact/compaction and dilute phase."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from fracture import kernel
from powder import Air, sample
import tomllib


def settings():
    with (ROOT/'compaction.toml').open('rb') as file:return tomllib.load(file)


def experiment(x,v,mass,radius,edges):
    cfg=settings();mat=cfg['compaction']
    params=np.array([mat[k] for k in ('yield_strain','hardening','cap','compaction_seconds','damage_seconds','axial_damping')])
    edges=np.ascontiguousarray(edges,dtype='i').reshape(-1,2)
    lengths=np.linalg.norm(x[edges[:,1]]-x[edges[:,0]],axis=1)
    strength=np.full(len(edges),cfg['intrapatch_strain'])
    alive=np.ones(len(edges),'B');plastic=np.zeros(len(edges));damage=np.zeros(len(edges))
    inv=1/mass; pin=np.zeros(len(x));fn=kernel(True)
    time=0.
    def advance(steps=1,g=0.,friction=0.,dt=.001):
        nonlocal time
        status=fn(len(x),x,v,inv,radius,pin,len(edges),edges,lengths,strength,alive,time,dt,steps,5,
            cfg['bond_compliance'],g,0.,0.,friction,friction,friction,plastic,damage,params)
        if status or not np.isfinite(x).all():raise ValueError('Unstable test')
        time+=dt*steps
    return advance,inv,plastic,alive


def pair_tests():
    def run(x,v,mass,dt=.001):
        x=np.array(x,dtype=float);v=np.array(v,dtype=float);m=np.array(mass,dtype=float)
        step,*_=experiment(x,v,m,np.full(len(m),.025),[])
        step(dt=dt)
        return x,v
    x,v=run([[0,0,1],[.051,0,1]],[[2,0,0],[-1,0,0]],[1,3])
    np.testing.assert_allclose(v[:,0],[-.25,-.25],atol=1e-10)
    _,overlap=run([[0,0,1],[.045,0,1]],[[0,0,0],[0,0,0]],[1,1])
    np.testing.assert_allclose(overlap,0,atol=1e-10)
    _,pack=run([[0,0,1.],[.042,.001,1.],[.02,.037,1.]],np.zeros((3,3)),[1,2,1])
    np.testing.assert_allclose(pack,0.,atol=1e-10)
    _,floor=run([[0,0,.026]],[[0,0,-2]],[1])
    np.testing.assert_allclose(floor,0,atol=1e-10)
    _,glance=run([[0,0,.026]],[[1,0,-2]],[1])
    np.testing.assert_allclose(glance,[[1,0,0]],atol=1e-10)
    return dict(incoming_relative_normal_m_s=3.,outgoing_relative_normal_m_s=float(abs(np.diff(v[:,0])[0])),
        common_velocity_m_s=float(v[0,0]),overlap_induced_speed_m_s=float(np.linalg.norm(overlap)),
        resting_pack_speed_m_s=float(np.linalg.norm(pack,axis=-1).max()),
        floor_rebound_m_s=float(floor[0,2]),frictionless_tangential_speed_m_s=float(glance[0,0]))


def compression_test():
    # An unconfined 4x4x5 network between parallel platens. Prescribe only
    # the end-layer motion during loading; release the upper platen entirely.
    h=.05
    idx=np.indices((4,4,5)).reshape(3,-1).T
    rest=idx.astype(float)*h+[0,0,1.]
    edges=cKDTree(rest).query_pairs(1.48*h,output_type='ndarray')
    x=rest.copy();v=np.zeros_like(x);mass=np.full(len(x),.03125)
    step,inv,plastic,alive=experiment(x,v,mass,np.full(len(x),.018),edges)
    top=idx[:,2]==4; bottom=idx[:,2]==0
    inv[top|bottom]=0
    for f in range(300):
        x[top,2]=rest[top,2]-.032*(f+1)/300
        step()
    step(150)
    peak=x.copy()
    inv[top]=1/mass[top];step(1200)
    thickness=lambda pts:float(pts[top,2].mean()-pts[bottom,2].mean())
    heights=[thickness(p) for p in [rest,peak,x]]
    assert heights[1]<heights[2]<heights[0]-.001
    assert np.all(alive) and plastic.max()>0
    return dict(initial_height_m=heights[0],loaded_height_m=heights[1],unloaded_height_m=heights[2],
        residual_shortening_pct=100*(1-heights[2]/heights[0]),live_links=int(alive.sum())),(rest,peak,x,edges)


def audit(previous,solid,powder):
    with np.load(previous) as old,np.load(solid) as new,np.load(powder) as air:
        x=new['xyz'];v=new['velocity'];m=new['mass'];fps=json.loads(str(new['meta']))['fps']
        np.testing.assert_array_equal(x[0],old['xyz'][0]);np.testing.assert_array_equal(new['edges'],old['edges'])
        np.testing.assert_array_equal(m,old['mass'])
        assert np.isfinite(v).all() and np.isfinite(x).all()
        live=new['final_live'].astype(bool);strain=new['plastic_strain'][-1,live].astype(float)
        component=new['component'][-1];sizes=np.bincount(component)
        # Follow the same material in the largest surviving fragment. Singular
        # stretches of the mass-weighted best affine fit remove rotation and translation.
        ids=np.flatnonzero(component==sizes.argmax())
        weights=m[ids]
        initial=x[0,ids].astype(float)-np.average(x[0,ids],axis=0,weights=weights)
        gram=initial.T@(weights[:,None]*initial)
        stretches={}
        for t in (0.,1.,2.,6.):
            current=x[round(t*fps),ids].astype(float)
            current-=np.average(current,axis=0,weights=weights)
            F=np.linalg.solve(gram,initial.T@(weights[:,None]*current))
            stretches[str(t)]=np.linalg.svd(F,compute_uv=False).tolist()
        s=air['state'];packets=air['xyz']; pm=air['packet_mass'];donor=air['parent'];q=air['mass_history']
        assert np.all(np.diff(s.astype(int),axis=0)>=0) and np.all(s[0]==0)
        assert np.isfinite(packets).all() and np.all(np.bincount(donor,pm,len(m))<=m)
        error=0.
        for st,(susp,settled) in zip(s,q):
            removed=np.bincount(donor[st>0],pm[st>0],len(m))
            error=max(error,abs((m-removed).sum()+settled+susp-m.sum()))
            np.testing.assert_allclose([pm[st==1].sum(),pm[st==2].sum()],[susp,settled],atol=1e-12)
        assert error<1e-9 and q[:,0].max()>0 and q[-1,1]>q[-1,0]
        peak=int(q[:,0].argmax())
        grid=Air(x,json.loads(str(new['meta']))['terrain'],json.loads(str(air['meta']))['air_pitch_m'])
        flying=s[peak]==1
        surface=grid.bed(x[peak],new['radius'])
        particles=packets[peak,flying]
        clearance=particles[:,2]-sample(surface,grid.indices(particles).T[:2])
        mean_height=np.average(clearance,weights=pm[flying])
        def width(points):
            lo,hi=np.quantile(points[-1,:,1],[.01,.99]);return float(hi-lo)
        def mean_speed(vel):
            return float(np.average(np.linalg.norm(vel[-1],axis=1),weights=m))
        return dict(solid_mass_kg=float(m.sum()),frames=len(x),final_blocks_ge8=int((sizes>=8).sum()),
            surviving_bond_residual_strain_p90=float(np.quantile(strain,.90)),surviving_bond_residual_strain_p99=float(np.quantile(strain,.99)),
            lateral_span_central98_m_old_new=[width(old['xyz']),width(x)],
            first_frame_max_lateral_shift_m_old_new=[float(np.max(abs(q[1,:,1]-q[0,:,1]))) for q in (old['xyz'],x)],
            first_frame_p99_lateral_speed_m_s_old_new=[float(np.quantile(abs(q[1,:,1]),.99)) for q in (old['velocity'],v)],
            final_mean_speed_m_s_old_new=[mean_speed(old['velocity']),mean_speed(v)],
            peak_air_kg=float(q[peak,0]),peak_time_s=peak/fps,peak_mass_weighted_height_above_snow_m=float(mean_height),
            largest_final_fragment=dict(particles=len(ids),original_mass_kg=float(weights.sum()),
                principal_stretches_by_time_s=stretches),final_air_kg=float(q[-1,0]),final_settled_kg=float(q[-1,1]),
            final_deposited_share=float(q[-1,1]/q[-1].sum()),max_mass_error_kg=error)


if __name__=='__main__':
    folder=ROOT/'cache'
    result=dict(contact=pair_tests(),compression=compression_test()[0],
        avalanche=audit(folder/'干雪断裂_雪块碎雪.npz',folder/'干雪_受压变形.npz',folder/'细雪_输运.npz'))
    print(json.dumps(result,indent=2))
    (ROOT/'validation'/'受压与扬雪验证.json').write_text(json.dumps(result,indent=2)+'\n')
