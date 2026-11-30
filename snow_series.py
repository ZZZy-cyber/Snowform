"""Four experiments using a shared porous ice skeleton and an exposed-grain transport phase."""
import argparse
import ctypes
import hashlib
import json
import tomllib
from time import perf_counter
from pathlib import Path

import numpy as np
from avalanche import native_step

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'cache/shared_snow'
CARD = ROOT/'materials/dry_snow_series.toml'
MODEL = tomllib.loads(CARD.read_text())
BULK = tomllib.loads((ROOT/MODEL['compression']).read_text())
MODEL_FILES = [CARD, ROOT/MODEL['compression'], ROOT/MODEL['transport'], ROOT/'mpm_crush.hpp',
               ROOT/'mpm_kernel.cpp', ROOT/'snow_series.py',ROOT/'wind_tunnel.py',
               ROOT/'grain_material.py',ROOT/'materials/dry_snow_grains_v1.toml',
               ROOT/'slider_edge.toml',ROOT/'slider_local.toml']
FINGERPRINT = hashlib.sha256(b''.join(p.read_bytes() for p in MODEL_FILES)).hexdigest()


def coefficients(rho):
    r = rho/MODEL['ice_density']
    E = MODEL['young_prefactor_pa']*r**MODEL['young_exponent']
    ft = MODEL['tensile_prefactor_pa']*r**MODEL['tensile_exponent']
    K = MODEL['toughness_prefactor_pa_sqrt_m']*r**MODEL['toughness_exponent']
    nu = BULK['pile']['poisson']
    gc = K*K*(1-nu**2)/E
    return [rho,E,nu,BULK['pile']['cap_pa'],ft,1.,gc,0.]


class Sample:
    def __init__(self,x,mass,layer,densities,dx,lo,hi,slope=0.,toe=0.):
        self.x = np.ascontiguousarray(x,dtype=float)
        n=len(x)
        self.v=np.zeros_like(self.x)
        self.F=np.tile(np.eye(3),(n,1,1))
        self.S=np.zeros_like(self.F)
        self.C=np.zeros_like(self.F)
        self.J=np.ones(n)
        self.h=np.zeros(n)
        self.open=np.zeros(n)
        self.compacted_tension=False
        self.lost=np.zeros(n,'B')
        self.layer=np.ascontiguousarray(layer,'B')
        self.mat=np.array([coefficients(d) for d in densities])
        self.mass=np.ascontiguousarray(mass,'d')
        self.vol=self.mass/self.mat[self.layer,0]
        self.dx=dx
        self.origin=np.array(lo,'d')
        self.shape=(np.ceil((np.array(hi)-lo)/dx)+1).astype('i')
        xx=self.origin[0]+np.arange(self.shape[0])*dx
        self.toe=toe
        self.floor=np.broadcast_to(np.maximum((toe-xx)*slope,0.)[:,None],tuple(self.shape[:2])).copy()
        self.normal=np.zeros((*self.floor.shape,3))
        self.normal[:,:,0]=np.where(xx<toe,slope,0.)[:,None]
        self.normal[:,:,2]=1.
        self.normal/=np.linalg.norm(self.normal,axis=2)[:,:,None]
        self.body=np.zeros(16);self.body[6]=1.
        self.spec=np.array([.16,2.5,.32])
        c=BULK['pore_collapse']
        self.cap=np.array([c[k] for k in ('locking_density_kg_m3','hardening_ratio','tensile_strength_pa',
                         'residual_ratio','softening_log_strain','dense_tensile_gain_pa','dense_modulus_gain','network_onset_kg_m3')]
                         +[BULK['numerics']['particle_contact_half_extent'],c['relaxation_s'],c['relaxed_cap_fraction']])
        self.observation=None
        self.native=native_step(True,True,True)

    def advance(self,dt,body=0,mu=.64,g=9.81):
        steps=ctypes.c_int()
        observed=() if self.observation is None else (self.observation,)
        e=self.native(len(self.x),self.x,self.v,self.F,self.S,self.C,self.J,self.h,self.lost,self.layer,
                      self.mass,self.vol,self.mat,self.origin,self.shape,self.floor,self.normal,self.dx,
                      .0007,dt,.32,g,mu,mu,self.toe,1.,ctypes.byref(steps),self.body,self.spec,self.cap,
                      (512 if self.compacted_tension else 0)|256|64|32|16|8|4|body,self.open,*observed)
        if e: raise RuntimeError(e.decode())
        return steps.value

    def settle(self):
        for i in range(20):
            self.advance(.014,g=9.81*min(1.,(i+1)/9))
            self.v*=.76; self.C*=.76


def setup(kind):
    if kind=='snow_cube':
        with np.load(ROOT/'cache/grain_drop_adhesion/fracture_diagnosis/density300.npz') as f:
            stats=json.loads(str(f['stats']));x=f['xyz'][32].astype(float)
            m=f['mass_kg']; diameter=f['diameter_m']
        s=Sample(x,m,np.zeros(len(x)),[stats['initial_bulk_density_kg_m3']]*2,.00032,
                 [-.009,-.009,-.0013],[.009,.009,.010])
        return s,dict(edge=.0032,clearance=.04,diameter=diameter)
    if kind=='slope':
        path=ROOT/'cache/雪柱标定_坡面迁移.npz'
        with np.load(path) as f:
            x=f['xyz'][0];m=f['mass'];layer=f['layer']
            c=json.loads(str(f['meta']))['provenance']
        t=c['terrain'];d=[c['slab']['density'],c['weak']['density']]
        s=Sample(x,m,layer,d,.10,[-4,-2.8,-.64],[9,2.8,3.8],t['slope'],t['toe_x'])
        return s,dict(slope=t['slope'],toe=t['toe_x'])
    wind=kind=='wind'
    if kind=='cylinder':
        source='validation/圆锤_体积核算_8mm.npz'
    else:
        source='cache/slider_surface/solid.npz' if wind else 'cache/落块_体积核算.npz'
    with np.load(ROOT/source) as f:
        x=f['xyz'][0];m=f['mass'];c=json.loads(str(f['meta']))['settings']
    p=c['pile'];r=p['radius_m'];dx=c['numerics']['dx_m']
    s=Sample(x,m,np.zeros(len(x)),[p['density_kg_m3']]*2,dx,
             [-r-.16,-r-.16,-4*dx],[r+.16,r+.16,p['height_m']+.2])
    s.settle()
    box=c['cube']
    if kind=='cylinder':
        s.spec=np.array([box['edge_m'],box['mass_kg'],box['friction'],box['height_m']])
        s.body[2]=p['height_m']+box['height_m']/2
    elif not wind:
        s.spec=np.array([box['edge_m'],box['mass_kg'],box['friction']])
        s.body[2]=s.x[np.max(abs(s.x[:,:2]),axis=1)<s.spec[0]/2,2].max()+.38*c['numerics']['point_spacing_m']+box['clearance_m']+s.spec[0]/2
    return s,dict(settings=c)


def run(kind, control=False, out=OUT, diagnostics=False):
    folder=Path(out)/(kind+('_control' if control else ''));folder.mkdir(parents=True,exist_ok=True)
    started=perf_counter()
    s,scene=setup(kind)
    setup_wall=perf_counter()-started
    if kind=='wind':
        # The settled matrix supplies mass AND column volume to the wind bed.
        # On wind timescales its dense phase uses a quasi-static column balance.
        np.savez_compressed(folder/'bed.npz',xyz=s.x[None],mass=s.mass,volume=(s.J*s.vol)[None],
                            meta=json.dumps(scene),material_hash=FINGERPRINT)
        from wind_tunnel import simulate
        cfg=tomllib.loads((ROOT/MODEL['transport']).read_text())
        cfg['series_column_volume']=True
        E, nu = s.mat[0,1:3]
        cfg['series_column_modulus_pa']=E*(1-nu)/((1+nu)*(1-2*nu))
        cfg['material_hash']=FINGERPRINT
        cfg['boundary']=dict(feed_g_m_s=0,feed_height_m=.01,feed_period_s=.1,circulation_ratio=0.,wall_scale_m=.001,duct_height_m=1.)
        simulate(folder/'bed.npz',cfg,folder,diagnostics=diagnostics)
        return
    if kind=='snow_cube':
        hit=np.sqrt(2*scene['clearance']/9.81)
        start=np.sqrt(2*(scene['clearance']-2*s.dx)/9.81)
        time=np.r_[np.linspace(0,start,29),np.linspace(start,hit+.003,42)[1:],np.linspace(hit+.003,hit+.016,38)[1:]]
        initial=s.x.copy()
    elif kind=='slope': time=np.linspace(0,3.2,97)
    elif kind=='cylinder': time=np.linspace(0,.45,109)
    else:time=np.unique(np.r_[np.arange(0,.215,.0125),np.linspace(.215,.48,62),np.linspace(.48,1.5,40)])
    xyz=[];vel=[];vol=[];damage=[];body=[]
    if diagnostics:
        s.observation=np.zeros(6)
        s.native=native_step(True,True,True,observe=True)
        state=folder/'state_v1'
        state.mkdir(exist_ok=True)
        timings=[]
    for i,t in enumerate(time):
        steps=0
        if diagnostics:s.observation.fill(0.)
        if kind=='snow_cube' and t<=start:
            s.x[:]=initial+[0,0,scene['clearance']-.5*9.81*t*t]
            s.v[:,2]=-9.81*t
        elif i:
            mode=0 if control else (1 if kind=='impactor' else 2 if kind=='cylinder' else 0)
            steps=s.advance(t-time[i-1],body=mode,mu=MODEL['chute_friction'] if kind=='slope' else .64)
        if diagnostics:
            snapshot_start=perf_counter()
            np.savez(state/f'{i:04d}.npz',time_s=t,elastic_F=s.F.astype('f'),
                     kirchhoff_tau_pa=s.S.astype('f'),J=s.J.astype('f'),opening_m=s.open.astype('f'),
                     collapse=s.h.astype('f'),particle_mass_kg=s.mass,substeps=steps,observation=s.observation)
            timings.append(perf_counter()-snapshot_start)
        xyz.append(s.x.astype('f'));vel.append(s.v.astype('f'));vol.append((s.vol*s.J).astype('f'))
        damage.append(np.clip(s.open/(2*s.mat[s.layer,6]/s.mat[s.layer,4]),0,1).astype('f'))
        body.append(s.body.copy())
        if i%25==0: print(kind,i,len(time),flush=True)
    extra={'diameter':scene.pop('diameter')} if 'diameter' in scene else {}
    serialize_start=perf_counter()
    np.savez_compressed(folder/'motion.npz',xyz=xyz,velocity=vel,volume=vol,damage=damage,mass=s.mass,layer=s.layer,
                        time=time,body=body,material=s.mat,material_hash=FINGERPRINT,metadata=json.dumps(scene),**extra)
    if diagnostics:
        (state/'schema.json').write_text(json.dumps(dict(version=1,setup_s=setup_wall,dx_m=s.dx,
            grid_origin_m=s.origin.tolist(),grid_shape=s.shape.tolist(),material=s.mat.tolist(),
            pore_parameters=s.cap.tolist(),body_spec=s.spec.tolist(),cache_write_s=perf_counter()-serialize_start,
            state_write_s=timings,observation=['max_ground_normal_overlap_m','ground_point_projections',
            'max_box_projection_length_m','box_point_projections','substep_wall_sum_s','substep_wall_max_s']),indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('kind',choices=['slope','wind','snow_cube','impactor','cylinder'])
    ap.add_argument('--control',action='store_true')
    ap.add_argument('--out',type=Path,default=OUT)
    ap.add_argument('--diagnostics',action='store_true')
    a=ap.parse_args()
    if a.diagnostics and a.out.resolve()==OUT.resolve():ap.error('Use a separate --out for diagnostic replays')
    run(a.kind,a.control,a.out,a.diagnostics)
