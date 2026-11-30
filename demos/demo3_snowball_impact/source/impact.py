"""Full-event cohesive granular impact, positions in metres, all times from launch."""
import argparse,ctypes as ct,hashlib,json,sys,subprocess
from pathlib import Path
import tempfile
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.optimize import brentq
from scipy.stats import qmc
from time import perf_counter
D=Path(__file__).resolve().parents[1]
cfg=json.loads((D/'config/impact.json').read_text())
def configuration(tier):
    settings=json.loads((D/'config/impact.json').read_text())
    family=tier.split('_')[0]
    variation={'cohesive':'handpacked_necks','tough':'handpacked_tough'}
    if family in variation:
        settings.update(json.loads((D/'config'/f'{variation[family]}.json').read_text()))
    settings['sample_spacing_m']=settings['spacing'][tier.split('_')[-1]]
    settings['tier']=tier
    return settings

ROOT = D.parents[1]
sys.path[:0] = [str(ROOT/'materials/spectral'), str(ROOT)]
import stage28_material as material
def lib():
    src=D/'source/impact_kernel.cpp'
    so=Path(tempfile.gettempdir())/('snow-full-impact-'+hashlib.sha256(src.read_bytes()).hexdigest()[:14]+'.so')
    if not so.exists():subprocess.run(['c++','-std=c++17','-O3','-fPIC','-shared',str(src),'-o',str(so)],check=True)
    L=ct.CDLL(str(so));p=ct.c_void_p
    L.sf_start.argtypes=[ct.c_int,ct.c_int]+[p]*8;L.sf_start.restype=p
    L.sf_advance.argtypes=[p,ct.c_double,ct.c_int];L.sf_dump.argtypes=[p]*6;L.sf_restore.argtypes=[p,p,ct.c_double];L.sf_free.argtypes=[p]
    return L

def ptr(*arr):return [a.ctypes.data for a in arr]
class Engine:
    def __init__(self,a,x,v,w,state=None,time=0.):
        self.L=lib();self.a=a
        self.x,self.v,self.w=[np.array(u,dtype='f8',order='C',copy=True) for u in (x,v,w)]
        self.s=self.L.sf_start(len(x),len(a['edges']),*ptr(self.x,self.v,self.w,a['mass'],a['radius'],a['edges'],a['bond_props'],a['kernel_params']))
        self.b=np.zeros((len(a['edges']),5));self.stat=np.zeros(17)
        if state is not None:self.L.sf_restore(self.s,np.ascontiguousarray(state,'f8').ctypes.data,time)
    def advance(self,h):
        n=max(1,int(np.ceil(h/float(self.a['dt']))))
        self.L.sf_advance(self.s,h/n,n)
        self.L.sf_dump(self.s,*ptr(self.x,self.v,self.w,self.b,self.stat))
    def close(self):self.L.sf_free(self.s)

def outline(p):
    r=np.linalg.norm(p,axis=1);u=p/np.maximum(r,1e-20)[:,None]
    return 1+.020*np.sin(3.1*u[:,0]+1.1*u[:,2])*np.cos(2.8*u[:,1]-.4)+.010*np.cos(4.3*u[:,1]+2.2*u[:,2])
def inside(points):return np.linalg.norm(points,axis=1)<cfg['radius']*outline(points)
def prepare(tier,resolution=None,*,quadrature_power=19):
    R,h=cfg['radius'],cfg['spacing'][resolution or tier];seed=cfg['seed'];rng=np.random.default_rng(seed);vol=4*np.pi*R**3/3
    cube=(qmc.Sobol(3,scramble=True,seed=seed).random_base2(quadrature_power)*2-1)*1.04*R
    quad=cube[inside(cube)]
    n=int(round(vol/h**3))
    X=quad[rng.choice(len(quad),n,replace=False)].copy()
    for it in range(11):
        owner=cKDTree(X).query(quad)[1];count=np.bincount(owner,minlength=n)
        center=np.column_stack([np.bincount(owner,weights=quad[:,j],minlength=n)/count for j in range(3)])
        X=.14*X+.86*center
    owner=cKDTree(X).query(quad)[1];V=vol*np.bincount(owner,minlength=n)/len(quad)
    mass=V*cfg['density'];X-=np.average(X,axis=0,weights=mass)
    # Ice-rich mechanical cores are inside the porous material control volumes.
    # Every contact starts stress-free and is integrated continuously across neck failure.
    radii=np.minimum(.48*cKDTree(X).query(X,k=2)[0][:,1],.51*np.cbrt(V))
    pairs=cKDTree(X).query_pairs(1.57*h,output_type='ndarray').astype('i4');pairs.sort(axis=1);pairs=np.ascontiguousarray(pairs[np.lexsort(pairs.T[::-1])])
    ea,eb=pairs.T;length=np.linalg.norm(X[eb]-X[ea],axis=1)
    weights=np.exp(-.5*(length/(1.16*h))**2)
    s0=np.bincount(ea,weights=weights*length,minlength=n)+np.bincount(eb,weights=weights*length,minlength=n)
    s1=np.bincount(ea,weights=weights*length**2,minlength=n)+np.bincount(eb,weights=weights*length**2,minlength=n)
    A=2*weights*(V[ea]/s0[ea]+V[eb]/s0[eb])
    K=cfg['modulus_Pa']/(3*(1-2*cfg['poisson']))
    k=9*K*weights*(V[ea]/s1[ea]+V[eb]/s1[eb])
    rgen=np.random.default_rng(seed+3);freq=rgen.normal(size=(96,3))/cfg['correlation_m'];phase=rgen.uniform(0,2*np.pi,96)
    raw=lambda u:np.cos(u@freq.T+phase).sum(1)*(2/96)**.5
    # Same stationary continuous material field at both resolutions.
    mean=raw(quad[::15]).mean();std=raw(quad[::15]).std()
    scale=lambda u:np.clip(np.exp(cfg['disorder_log_std']*(raw(u)-mean)/std-.5*cfg['disorder_log_std']**2),.18,3.5)
    fstrength=scale((X[ea]+X[eb])/2);ft=cfg['tensile_strength_Pa']*fstrength;gc=cfg['fracture_energy_J_m2']*fstrength
    card=material.material_arrays(1)[0];Fpack=np.eye(3)[None]*(cfg['reference_density']/cfg['density'])**(1/3);props=card[None,:].copy();H=material.init_history(1)
    # Prepare the reference state with the actual spectral pore collapse and unload.
    J=np.linalg.det(Fpack[0]);alpha=-np.log(J);K0=card[1]/(3*(1-2*card[2]));cap=card[10]+card[11]*alpha
    peak=brentq(lambda z:K0*(np.log(z)+alpha)+cap*z,.5*J,J)
    for frac in np.linspace(0,1,49)[1:]:
        result=material.trial(np.eye(3)[None]*peak**(frac/3),props,H);material.apply_damage(result.eq,props,H,result)
    result=material.trial(Fpack,props,H);material.apply_damage(result.eq,props,H,result)
    assert np.max(abs(result.tau))<1e-6 and H[0,14]==0 and abs(H[0,9]-alpha)<1e-11
    I=np.eye(3)*np.sum(mass*(X*X).sum(1))-X.T@(mass[:,None]*X);eig,axes=np.linalg.eigh(I);axis=axes[:,np.argmax(abs(axes.T@np.array(cfg['omega0'])))];spin=axis*np.sign(axis@cfg['omega0'])*np.linalg.norm(cfg['omega0'])
    q=np.array([h,cfg['neck_shear_ratio'],cfg['compressive_offset_Pa'],cfg['compressive_hardening_Pa'],cfg['plastic_limit'],
          cfg['friction_snow'],cfg['friction_wall'],cfg['wall_dashpot_ratio'],cfg['bond_dashpot_ratio'],cfg['free_contact_dashpot_ratio'],cfg['gravity'],alpha])
    Ksum=np.bincount(ea,weights=k,minlength=n)+np.bincount(eb,weights=k,minlength=n)
    dt=.13*np.min(np.sqrt(mass/(Ksum+1.8*mass*1e6/(220*h*h))))
    return dict(X=X,mass=mass,volume=V,radius=radii,edges=pairs,bond_props=np.column_stack((length,k,A,ft,gc)),kernel_params=q,
        start=np.array(cfg['start']),launch=np.array(cfg['launch']),omega0=spin,ft=cfg['tensile_strength_Pa']*scale(X),dt=dt,
        density=np.full(n,cfg['density']),reference_volume=V/J,X_uncompressed=X/J**(1/3),packed_F=Fpack[0],packed_H=H[0],packed_tau=result.tau[0],temperature_C=cfg['temperature_C'])

def flight(a,t):
    Q=Rotation.from_rotvec(a['omega0']*t).as_matrix();r=a['X']@Q.T;u=a['launch'];g=np.array([0,0,-cfg['gravity']]);x=r+a['start']+t*u+.5*t*t*g
    return x,u+t*g+np.cross(a['omega0'],r),np.broadcast_to(a['omega0'],x.shape).copy(),Q
def fields(a,x,b,oldQ):
    e=a['edges'];aa,bb=e.T;n=len(x);alive=b[:,0]<1
    G=csr_matrix((np.ones(alive.sum()),(aa[alive],bb[alive])),shape=(n,n));nc,comp=connected_components(G,directed=False)
    ds=np.bincount(e.ravel(),weights=np.repeat(b[:,0]*a['bond_props'][:,2],2),minlength=n)/np.bincount(e.ravel(),weights=np.repeat(a['bond_props'][:,2],2),minlength=n)
    cap=-3*np.bincount(e.ravel(),weights=np.repeat(b[:,1]*a['bond_props'][:,2],2),minlength=n)/np.bincount(e.ravel(),weights=np.repeat(a['bond_props'][:,2],2),minlength=n)
    V=a['volume']*np.exp(-cap)
    aa,bb=aa[alive],bb[alive];Dx=a['X'][bb]-a['X'][aa];dx=x[bb]-x[aa]
    def moment(A,B):
        arr=np.einsum('ni,nj->nij',A,B);out=np.zeros((n,3,3));np.add.at(out,aa,arr);np.add.at(out,bb,arr);return out
    G=moment(Dx,Dx);C=moment(dx,Dx);Ginv=np.linalg.pinv(G,hermitian=True,rcond=3e-6)
    F=C@Ginv+oldQ@(np.eye(3)-G@Ginv)
    # Rotation is well defined on surviving rank-3 support; degenerate supports retain spin.
    U,S,Vh=np.linalg.svd(F);U[:,:,-1]*=np.sign(np.linalg.det(U@Vh))[:,None];rot=U@Vh
    valid=np.linalg.eigvalsh(G)[:,0]>(.08*a['kernel_params'][0])**2
    rot=np.where(valid[:,None,None],rot,oldQ)
    # Use measured anisotropy for supported parcels, preserve independent compressive volume.
    S=np.where(valid[:,None],np.maximum(S,.3),1.)
    S*=np.cbrt(np.exp(-cap)/np.prod(S,axis=1))[:,None]
    # Unsupported directions are not interpreted as a tensile material stretch.
    F=np.where(valid[:,None,None],(U*S[:,None,:])@Vh,rot*np.cbrt(np.exp(-cap))[:,None,None])
    return comp.astype('i4'),ds,cap+a['kernel_params'][11],F,V,rot

def integrate(tier,resolution=None):
    d=D/tier/'impact';d.mkdir(exist_ok=True,parents=True);tic=perf_counter();(d/'used_config.json').write_text(json.dumps(cfg,indent=2)+'\n');a=prepare(tier,resolution);n=len(a['X']);g=cfg['gravity']
    tc=brentq(lambda t:np.max(flight(a,t)[0][:,0]+a['radius']),0,.75)
    tg=tc-.00025;a['contact_time']=tc;np.savez_compressed(d/'initial.npz',**a)
    idx=0;rows=[]
    def write(t,x,v,w,F,comp,ds,alpha,volume,broken,stage):
        nonlocal idx
        file=f'frame_{idx:04d}.npz'
        np.savez_compressed(d/file,t=t,x=x,v=v,omega=w,F=F,component=comp,damage=ds,alpha=alpha,volume=volume,broken=broken)
        rows.append(dict(frame=idx,file=file,t=float(t),stage=stage));idx+=1
    for t in np.r_[np.linspace(0,tg,47,endpoint=False),tg]:
        x,v,w,Q=flight(a,t);F=np.broadcast_to(Q,(n,3,3))
        write(t,x,v,w,F,np.zeros(n,'i4'),np.zeros(n),np.full(n,a['kernel_params'][11]),a['volume'],np.zeros(len(a['edges']),bool),'flight')
    x,v,w,Q=flight(a,tg);s=Engine(a,x,v,w);oldQ=np.broadcast_to(Q,(n,3,3)).copy();prev=tg
    m=a['mass'];I=.4*m*a['radius']**2
    energy=lambda x,v,w:float(.5*np.sum(m*np.sum(v*v,axis=1)+I*np.sum(w*w,axis=1))+g*m@x[:,2])
    E0=energy(x,v,w);p0=m@v;stats=[]
    for t in np.r_[np.arange(tc,tc+.015,.00025),np.arange(tc+.015,tc+.045,.00075),tc+cfg['impact_duration_s']]:
        if t<=prev+1e-12:continue
        s.advance(t-prev);st=s.stat;x,v,w=s.x,s.v,s.w
        spin=Rotation.from_rotvec(w*(t-prev)).as_matrix()@oldQ
        comp,ds,alpha,F,V,oldQ=fields(a,x,s.b,spin);broken=s.b[:,0]>=1
        old=prev;prev=t;write(t,x,v,w,F,comp,ds,alpha,V,broken,'impact')
        residual=energy(x,v,w)+st[10]+st[11]+st[6]+st[7]+st[8]+st[9]-E0
        per=np.bincount(comp,weights=m);mom=m@v-p0-np.array([0,0,-g*sum(m)*(t-tg)])-st[:3]-st[3:6]
        stats.append(dict(t=float(t),relative_ms=(t-tc)*1000,largest_fraction=float(per.max()/sum(m)),components=int(len(per)),broken=int(broken.sum()),
            sizes_g=sorted((per*1000).tolist(),reverse=True)[:12],kinetic_J=float(.5*np.sum(m*np.sum(v*v,axis=1)+I*np.sum(w*w,axis=1))),
            p_residual_Ns=float(np.linalg.norm(mom)),energy_residual_J=float(residual),mechanical_initial_J=E0,
            wall_J=st[:3].tolist(),floor_J=st[3:6].tolist(),fracture_J=st[6],pore_plastic_J=st[7],damping_J=st[8],friction_J=st[9],elastic_J=st[10]+st[11],
            wall_peak_N=st[12],snow_contact_Ns=st[13],wall_contact_deflection_m=st[14],first_wall_s=tg+st[15] if st[15]>=0 else None,
            first_failure_s=tg+st[16] if st[16]>=0 else None))
        if len(stats) in (2,5,13,25,41,61,81,101):
            # Store the acquired neck histories at representative phases; fracture forces
            # are the single cohesive branch, normal core contacts are accounted separately.
            e=a['edges'];ia,ib=e.T;L,K,A,ft,gc=a['bond_props'].T
            dx=x[ib]-x[ia];leng=np.linalg.norm(dx,axis=1);nn=dx/leng[:,None]
            elong=leng-L*(1+s.b[:,1]);stretch=np.minimum(elong,0.)+(1-s.b[:,0])*np.maximum(elong,0.)
            force=nn*(K*stretch)[:,None]+s.b[:,2:5]*(K*a['kernel_params'][1]*(1-s.b[:,0]))[:,None]
            pair=np.einsum('ei,ej->eij',dx,force)*.5;stress=np.zeros((n,3,3))
            np.add.at(stress,ia,pair);np.add.at(stress,ib,pair);stress/=V[:,None,None]
            np.savez_compressed(d/f'checkpoint_{idx-1:04d}.npz',t=t,x=x,v=v,omega=w,bond_state=s.b,rotation=oldQ,
                                neck_virial_Pa=stress,ledger=s.stat,alpha=alpha,volume=V,component=comp)
        if len(stats)%15==0:print(tier,round((t-tc)*1000,2),len(per),round(per.max()/sum(m),3),round(residual,5),flush=True)
    edges=a['edges'][~broken];C=np.zeros_like(F);C[:,0,1]=-w[:,2];C[:,0,2]=w[:,1];C[:,1,0]=w[:,2];C[:,1,2]=-w[:,0];C[:,2,0]=-w[:,1];C[:,2,1]=w[:,0]
    sh=dict(t=prev,x=x,v=v,F=F,component=comp,damage=ds,alpha=alpha,broken=broken,omega=w,volume=V,mass=m,edges=edges,C=C,bond_state=s.b,rotation=oldQ,step=float(a['dt']),ledger=s.stat)
    np.savez_compressed(d/'handoff.npz',**sh);np.savez_compressed(d.parent/'handoff.npz',**sh)
    (d/'frames.json').write_text(json.dumps(rows,indent=2));(d/'stats.json').write_text(json.dumps(stats,indent=2))
    print(tier,'complete',n,len(a['edges']),a['dt'],len(rows),'time',perf_counter()-tic,flush=True);s.close()
if __name__=='__main__':
    opts=argparse.ArgumentParser()
    opts.add_argument('tier',choices=['preview','final','cohesive_preview','cohesive_final','tough_preview','tough_final'])
    args=opts.parse_args();resolution=args.tier.split('_')[-1]
    cfg.update(configuration(args.tier))
    integrate(args.tier,resolution)
