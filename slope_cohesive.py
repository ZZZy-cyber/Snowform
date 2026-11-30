"""Plane-strain cohesive finite/discrete strip model. Lengths in metres and forces in N."""
import ctypes as ct
import tomllib
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

ROOT=Path(__file__).resolve().parent
STAGE=ROOT/'reports/snow_upgrade/stage2_slope'
BASE=ROOT/'reports/snow_upgrade/stage0/physics/slope'
LEDGER=('ground_Jx_Ns','ground_Jz_Ns','ground_loss_J','bulk_visc_loss_J','compaction_loss_J',
        'fracture_loss_J','pair_loss_J','interface_visc_loss_J','bed_pre_m','pair_pre_m','pair_post_m',
        'contact_normal_Ns','contact_friction_abs_Ns','contact_events','drive_Jx_Ns','drive_Jz_Ns',
        'drive_work_J','bulk_elastic_J','interface_elastic_J','min_J','bed_post_m','gravity_work_J',
        'geometric_projection_stored_delta_J','geometric_projection_gravity_delta_J')

class Vec(ct.Structure):
    _fields_=[('x',ct.c_double),('z',ct.c_double)]

def library(contact_candidate=None):
    if contact_candidate not in (None,'objective','hard_compression'):
        raise ValueError('unknown partial-contact law')
    source=ROOT/('slope_cohesive_objective.cpp' if contact_candidate else 'slope_cohesive.cpp')
    options=[]
    digest=source.read_bytes()
    if contact_candidate:
        options=['-DHARD_COMPRESSION='+str(int(contact_candidate=='hard_compression'))]
        digest+=(ROOT/'slope_cohesive_site.hpp').read_bytes()+options[0].encode()
    libpath=Path(tempfile.gettempdir())/('snowform-cohesive-'+hashlib.sha256(digest).hexdigest()[:16]+'.so')
    if not libpath.exists():
        with tempfile.TemporaryDirectory() as tmp:
            target=Path(tmp)/libpath.name
            subprocess.run(['c++','-std=c++17','-O3','-shared','-fPIC',*options,str(source),'-o',str(target)],check=True)
            target.replace(libpath)
    dll=ct.CDLL(str(libpath));i,d=ct.c_int,ct.c_double
    arr=lambda dtype:np.ctypeslib.ndpointer(dtype=dtype,flags='C_CONTIGUOUS')
    D,I,U=arr('d'),arr('i'),arr('B')
    dll.evolve.argtypes=[i,D,D,D,i,I,D,D,i,I,I,D,D,D,D,i,i,I,d,d,i,Vec,i,d,d,d,U,D,D]
    dll.evolve.restype=i
    dll.cohesive_law.argtypes=[d,d,d,d,d,D];dll.cohesive_law.restype=None
    if contact_candidate:
        dll.objective_station.argtypes=[i,D,D,D,i,i,I,d,i,D,D]
        dll.objective_station.restype=None
    return dll

class Model:
    @classmethod
    def strip(cls,length,height,width,nx,nz,density,young,nu,ft,gc):
        y=np.linspace(0.,height,nz+1)
        mat=np.tile([density,young,nu,ft,gc,1.e30,0.],(nz,1))
        return cls(np.linspace(0.,length,nx+1),y,width,mat)

    def __init__(self,along,up,width,material,rotation=None,strength_ratio=1.,viscosity=.08,diagonal="rising"):
        if diagonal not in ('rising','falling'):
            raise ValueError('unknown triangle diagonal')
        self.nx=len(along)-1;self.nz=len(up)-1;self.width=width;self.along=along;self.up=up
        self.R=np.eye(2) if rotation is None else rotation
        self.strip_nodes=np.arange(self.nx*2*(self.nz+1),dtype='i').reshape(self.nx,2,self.nz+1)
        coords=[];quads=[];tri=[];props=[];mass=np.zeros(self.strip_nodes.size)
        edges=[];ort=[];eprops=[]
        for a,nodes in enumerate(self.strip_nodes):
            coords.extend([[along[a+u],z] for u in [0,1] for z in up])
            for z,(rho,E,nu,ft,gc,cap,hard) in enumerate(material):
                ij=nodes[:,z:z+2]
                face=[ij[0,0],ij[1,0],ij[1,1],ij[0,1]];quads.append(face)
                if diagonal=='rising':
                    split=(face[:3], [face[0],face[2],face[3]])
                else:
                    split=([face[0],face[1],face[3]],face[1:])
                for t in split:
                    tri.append(t)
                    X=np.array([coords[i] for i in t])@self.R.T
                    dm=(X[1:]-X[0]).T;vol=.5*np.linalg.det(dm)*width
                    mu=E/(2*(1+nu));lam=E*nu/((1+nu)*(1-2*nu));K=lam+mu
                    eta=viscosity*np.sqrt(rho*(lam+2*mu))*min(np.diff(along)[a],np.diff(up)[z])
                    props.append([*np.linalg.inv(dm).ravel(),vol,mu,K,eta,cap,hard]);mass[t]+=vol*rho/3
            if a:
                for j in range(self.nz+1):
                    lo=max(0,j-1);hi=min(self.nz,j+1)
                    dz=np.diff(up)[lo:hi];weights=dz/dz.sum()
                    rho,E,nu,ft,gc,*_=weights@material[lo:hi]
                    ft*=strength_ratio;gc*=strength_ratio
                    # Small elastic interface compliance relative to the adjoining cell.
                    k=max(10.*E/np.diff(along)[a],2*ft*ft/gc)
                    edges.append([self.strip_nodes[a-1,1,j],nodes[0,j]])
                    ort.append([self.strip_nodes[a-1,1,lo],self.strip_nodes[a-1,1,hi],nodes[0,lo],nodes[0,hi]])
                    eprops.append([k,ft,gc,width*dz.sum()*.5,0.])
        self.X=np.ascontiguousarray(np.asarray(coords)@self.R.T)
        self.x=self.X.copy();self.v=np.zeros_like(self.x);self.mass=mass
        self.quads=np.asarray(quads,'i');self.triangles=np.asarray(tri,'i');self.prop=np.asarray(props)
        self.seams=np.asarray(edges,'i').reshape(-1,2);self.orient=np.asarray(ort,'i').reshape(-1,4)
        self.ep=np.array(eprops,'d').reshape(-1,5)
        self.triangle_strip=np.repeat(np.arange(self.nx,dtype='i'),2*self.nz)
        self.seam_index=np.repeat(np.arange(self.nx-1,dtype='i'),self.nz+1)
        self.peak=np.zeros(len(edges));self.damage=self.peak.copy();self.broken=np.full(len(edges),-1.)
        self.plastic=np.zeros(len(tri));self.time=0.;self.dll=library()
        self.drive=np.zeros(len(self.x),'B');self.targets=np.zeros_like(self.x)
        self.last=None

    def use_contact_candidate(self,name):
        self.dll=library(name)
        self.contact_candidate=name
        return self

    def probe_objective_station(self,e,mode=0,mu=.4):
        if not getattr(self,'contact_candidate',None):
            raise ValueError('select objective or hard_compression first')
        data=np.zeros(10)
        grad=np.zeros((len(self.x),4))
        a,b=self.seams[e]
        self.dll.objective_station(len(self.x),self.x,self.v,self.mass,a,b,self.orient[e],mu,mode,data,grad)
        return data,grad

    def stable_dt(self):
        # Gershgorin-style local elastic stiffness estimate, including cohesive faces.
        k=np.zeros(len(self.x))
        for tri,p in zip(self.triangles,self.prop):
            grad=p[:4].reshape(2,2)
            B=np.vstack([-grad.sum(0),grad])
            k[tri]+=2*p[4]*(p[5]+p[6])*(B**2).sum(1)
        for pair,p in zip(self.seams,self.ep):k[pair]+=2*p[0]*p[3]
        return .24/np.sqrt(np.max(k/self.mass))

    def advance(self,dt,steps=1,gravity=(0.,0.),bed=False,slope=0.,toe=0.,mu=.4):
        ledger=np.zeros(len(LEDGER));ledger[19]=1.e30
        e=self.dll.evolve(len(self.x),self.x,self.v,self.mass,len(self.triangles),self.triangles,self.prop,self.plastic,
            len(self.seams),self.seams,self.orient,self.ep,self.peak,self.damage,self.broken,self.nx,self.nz,self.quads,
            self.time,dt,steps,Vec(*gravity),int(bed),slope,toe,mu,self.drive,self.targets,ledger)
        if e:raise ArithmeticError('inverted / nonfinite triangle during step')
        self.time+=dt*steps;self.last=dict(zip(LEDGER,map(float,ledger)))
        return self.last

    def face_state(self):
        oo=self.orient;x=self.x
        tang=x[oo[:,1]]-x[oo[:,0]]+x[oo[:,3]]-x[oo[:,2]]
        norm=np.c_[tang[:,1],-tang[:,0]]/np.linalg.norm(tang,axis=1)[:,None]
        ab=self.seams
        return (np.einsum('ij,ij->i',x[ab[:,1]]-x[ab[:,0]],norm),
                np.einsum('ij,ij->i',self.v[ab[:,1]]-self.v[ab[:,0]],norm))

    def triangle_J(self):
        t=self.x[self.triangles];ds=(t[:,1:]-t[:,:1]).transpose(0,2,1)
        return np.linalg.det(ds@self.prop[:,:4].reshape(-1,2,2))

    def strip_ids(self):
        broken=(self.broken>=0).reshape(self.nx-1,self.nz+1).all(1)
        # ID is the upstream-most immutable strip index in the connected component.
        return np.maximum.accumulate(np.r_[0,np.where(broken,np.arange(1,self.nx),0)]).astype('i')

def slope_model(strength_ratio=1.,nx=7,viscosity=.08,weak_band=False,diagonal="rising"):
    if nx<2:
        raise ValueError('At least two sections are needed for a cohesive slope specimen')
    with np.load(BASE/'motion.npz') as q:
        initial=q['xyz'][0].astype(float);mass=q['mass'];layer=q['layer'];vol0=q['volume'][0].astype(float)
        physical=q['material'];meta=json.loads(str(q['metadata']));source_t=q['time'];v0=q['velocity'][0].astype(float)
    with np.load(ROOT/'cache/雪柱标定_坡面迁移.npz') as q:
        spec=json.loads(str(q['meta']))['provenance']['sample']
    slope=meta['slope'];toe=meta['toe']
    R=np.array([[1.,slope],[-slope,1.]])/np.hypot(1.,slope)
    local=initial[:,[0,2]]@R
    z0=toe*slope/np.hypot(1.,slope);length=spec['length']
    center=.5*(local[:,0].min()+local[:,0].max())
    along=np.linspace(center-length/2,center+length/2,nx+1)
    band=np.argmin(abs(along-(along[0]+spec['notch_length'])))
    along[band]=along[0]+spec['notch_length']
    zedge=z0+np.array([0.,spec['weak_depth'],spec['weak_depth']+spec['slab_depth']/2,spec['weak_depth']+spec['slab_depth']])
    card=tomllib.loads((ROOT/'materials/dry_snow_series.toml').read_text())
    cap=tomllib.loads((ROOT/card['compression']).read_text())['pore_collapse']
    soft,slab=physical[1],physical[0]
    mat=np.array([[r[0],r[1],r[2],r[4],r[6],r[3],r[1]*cap['hardening_ratio']] for r in (soft,slab,slab)])
    model=Model(along,zedge,spec['width'],mat,R,strength_ratio,viscosity,diagonal)
    if weak_band:
        # Sensitivity specimen: a still-bonded cross-section above the recorded
        # notch-length station. Its cohesive law uses the original slab strength.
        selected=model.seam_index==band-1
        model.ep[selected,1:3]/=strength_ratio
    ix=np.clip(np.searchsorted(along,local[:,0])-1,0,nx-1)
    iz=np.clip(np.searchsorted(zedge,local[:,1])-1,0,model.nz-1)
    u=(local[:,0]-along[ix])/np.diff(along)[ix];z=(local[:,1]-zedge[iz])/np.diff(zedge)[iz]
    if min(u.min(),z.min())<0 or max(u.max(),z.max())>1:raise ArithmeticError('sample outside FEM domain')
    if diagonal=='rising':
        lower=z<=u
        weight=np.where(lower[:,None],np.stack([1-u,u-z,z],1),np.stack([1-z,u,z-u],1))
    else:
        lower=u+z<=1
        weight=np.where(lower[:,None],np.stack([1-u-z,u,z],1),np.stack([1-z,u+z-1,1-u],1))
    tri=(ix*model.nz+iz)*2+(~lower)
    ids=model.triangles[tri]
    model.mass=np.bincount(ids.ravel(),(mass[:,None]*weight).ravel(),minlength=len(model.x))
    unsupported=np.flatnonzero(model.mass <= 0)
    if len(unsupported):
        raise ValueError(f'{nx} sections leave nodes {unsupported.tolist()} without archived marker mass. Coarsen the mesh or use a consistently integrated mass discretization.')
    for d,k in enumerate([0,2]):
        model.v[:,d]=np.bincount(ids.ravel(),(mass[:,None]*weight*v0[:,k,None]).ravel(),minlength=len(model.x))/model.mass
    reconstructed=np.einsum('ij,ijk->ik',weight,model.X[ids])
    if not np.allclose(reconstructed,initial[:,[0,2]],rtol=0,atol=1.e-13):raise ArithmeticError('inexact material initialization')
    return model,dict(initial=initial,mass=mass,layer=layer,vol0=vol0,material=physical,metadata=meta,time=source_t,
                      tri=tri,weight=weight,ids=ids,strip=ix,sample=spec)

