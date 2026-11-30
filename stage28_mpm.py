"""Three-dimensional quadratic APIC, finite-strain snow, local crack fields and unilateral contact."""
import ctypes as ct
import hashlib
import os
import subprocess
import tempfile
import time
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from stage28_cohesive_drive import supported_drive

ROOT=Path(__file__).resolve().parent
DLL=None
def native():
    global DLL
    if DLL is None:
        source=ROOT/'stage28_grid.cpp';key=hashlib.sha256(source.read_bytes()).hexdigest()[:20]
        dest=Path(tempfile.gettempdir())/('snowform-28-grid-'+key+'.so')
        if not dest.exists():
            with tempfile.TemporaryDirectory() as td:
                tmp=Path(td)/'grid.so'
                subprocess.run(['c++','-O3','-fPIC','-std=c++17','-shared',str(source),'-o',str(tmp)],check=True)
                os.replace(tmp,dest)
        dll=ct.CDLL(str(dest));P=ct.c_void_p;I=ct.c_int;D=ct.c_double
        dll.sf28_create.restype=P;dll.sf28_destroy.argtypes=[P];dll.sf28_destroy.restype=None
        dll.sf28_stencil.argtypes=[P,I,P,D,P,P];dll.sf28_stencil.restype=I
        dll.sf28_push.argtypes=[P,D]+[P]*16+[I]+[P]*3+[D,I,D,I,P];dll.sf28_push.restype=I
        dll.sf28_dump.argtypes=[P,P,P];dll.sf28_dump.restype=I;DLL=dll
    return DLL
def ptr(a):return None if a is None else a.ctypes.data
def row(x):return np.ascontiguousarray(x,dtype=np.float64)
def checkshape(arr,shape):
    if arr.shape!=shape:raise ValueError(f'expected {shape}, got {arr.shape}')
def kinetic(m,v,C,h):
    return .5*(m@(np.einsum('ij,ij->i',v,v)+.25*h*h*np.einsum('ijk,ijk->i',C,C)))
def angular(m,x,v,C,h):
    spin=np.column_stack([C[:,2,1]-C[:,1,2],C[:,0,2]-C[:,2,0],C[:,1,0]-C[:,0,1]])
    return m@(np.cross(x,v)+.25*h*h*spin)
class MPM3D:
    def __init__(self,X,volume0,props=None,dx=.0015,layer=None,phase=(0,0,0),topology=None,half=None,material_id=None,friction=.32,iterations=12,flip=0.,coupled_contact=False,surface_contact=False,damage_neighborhood='reference'):
        import stage28_material as sm
        if damage_neighborhood not in ('reference','support','local_energy','failed_only'):
            raise ValueError('unknown damage neighborhood')
        self.damage_neighborhood=damage_neighborhood
        self.X=row(X);self.x=self.X.copy();n=len(X);checkshape(self.X,(n,3))
        self.volume0=row(np.broadcast_to(volume0,(n,)));self.dx=float(dx);self.phase=row(phase)
        self.layer=np.zeros(n,np.int32) if layer is None else np.ascontiguousarray(layer,dtype=np.int32)
        self.material_id=self.layer.copy() if material_id is None else np.ascontiguousarray(material_id,dtype=np.int32)
        if props is None or isinstance(props,dict):
            self.material=row(sm.material_arrays(n,weak_mask=self.material_id==1))
            keys=('rho0','E','nu','ft','Gc','R','e0','ef','c','mu','cap','hardening')
            for i,k in enumerate(keys):
                if props is not None and k in props:self.material[:,i]=props[k]
        else:self.material=row(props)
        checkshape(self.material,(n,12))
        self.mass=row(self.volume0*self.material[:,0]);self.half=row(np.repeat(np.cbrt(self.volume0)[:,None]*.5,3,axis=1) if half is None else np.broadcast_to(half,(n,3)))
        if np.any(self.mass<=0) or np.any(self.half<=0):raise ValueError('positive particle mass and physical support required')
        self.v=np.zeros_like(self.x);self.C=np.zeros((n,3,3));self.F=np.tile(np.eye(3),(n,1,1));self.H=sm.init_history(n)
        self.kernel=sm.nonlocal_kernel(self.X,self.volume0,self.layer,self.material_id,R=float(self.material[0,5]))
        self.kernel0=self.kernel.copy()
        self.topology=topology;self.component=np.zeros(n,np.int32)
        self.friction=float(friction);self.iterations=int(iterations);self.time=0.;self.steps=0;self.last={};self.ledger={}
        self.flip=float(flip)
        self.coupled_contact=bool(coupled_contact)
        self.surface_contact=bool(surface_contact)
        if not 0.<=self.flip<=1.:raise ValueError('affine FLIP mixing factor must lie in [0,1]')
        self.zero=np.zeros_like(self.x);self.nogrip=np.full_like(self.x,np.nan);self.voidplane=row([0,0,1,np.inf,0])
        self.ids=np.zeros((n,27),np.int32);self.dll=native();self.G=self.dll.sf28_create()
        self.profiling={'stencil_s':0.,'partition_s':0.,'p2g_s':0.,'g2p_s':0.,'contact_s':0.,'material_s':0.,'topology_s':0.,'kernel_update_s':0.}
        self.tau=np.zeros_like(self.F);self.en=np.zeros(n);self.local_eq=np.zeros(n);self.nonlocal_eq=np.zeros(n);self.normal=np.zeros_like(self.x)
        self.last_fields=None;self._origin=None;self._contact_pairs=None;self._known_revision=-1
    @property
    def damage(self):return self.H[:,14]
    def close(self):
        if self.G:self.dll.sf28_destroy(self.G);self.G=None
    def __del__(self):
        if getattr(self,'G',None) is not None:self.close()
    def _rebuild_kernel(self):
        topo=self.topology;base=self.kernel0;mask=topo.block_csr(base.indptr,base.indices)
        weights=base.data.copy();weights[np.asarray(mask,dtype=bool)]=0.
        mat=csr_matrix((weights,base.indices.copy(),base.indptr.copy()),shape=base.shape);mat.eliminate_zeros()
        total=np.asarray(mat.sum(axis=1)).ravel()
        if np.any(total<=0):raise ArithmeticError('cut neighborhood lost its own material point')
        self.kernel=csr_matrix(mat.multiply((1./total)[:,None]))
        self._known_revision=self.topology.revision
    def refresh(self,dt=0.,grow=True):
        import stage28_material as sm
        t=time.perf_counter();trial=sm.trial(self.F,self.material,self.H)
        self.local_eq=trial.eq
        self.nonlocal_eq=supported_drive(self.kernel,trial.eq,self.damage,self.damage_neighborhood)
        sm.apply_damage(self.nonlocal_eq,self.material,self.H,trial)
        self.tau=row(trial.tau);self.en=trial.elastic;self.normal=trial.normal
        self.profiling['material_s']+=time.perf_counter()-t
        if self.topology is not None and grow:
            t=time.perf_counter()
            changed=self.topology.update(self.x,self.F,self.damage,self.H[:,13],self.normal,self.time)
            self.profiling['topology_s']+=time.perf_counter()-t
            if changed:
                t=time.perf_counter();self._rebuild_kernel()
                self.profiling['kernel_update_s']+=time.perf_counter()-t
            self.component=np.ascontiguousarray(self.topology.component,dtype=np.int32)
            if changed or self._contact_pairs is None:self._contact_pairs=self.topology.contact_pairs()
    def mark_origin(self,sphere=None):
        self._origin=dict(kinetic=kinetic(self.mass,self.v,self.C,self.dx),elastic=self.volume0@self.en,
            dp=float(self.volume0@(self.H[:,11]+self.H[:,12])),df=float(self.volume0@self.H[:,15]),
            P=self.mass@self.v,L=angular(self.mass,self.x,self.v,self.C,self.dx),sphere_mass=0.)
        if sphere is not None:
            self._origin.update(sphere_mass=float(sphere[6]),sphere_K=.5*sphere[6]*np.dot(sphere[3:6],sphere[3:6]),sphere_P=sphere[6]*sphere[3:6].copy(),sphere_L=sphere[6]*np.cross(sphere[:3],sphere[3:6]))
        self.ledger={};self.last={}
    def step(self,dt,gravity=(0,0,0),force=None,grip=None,sphere=None,plane=None,refresh=True):
        if not self.G:raise RuntimeError('MPM state has been closed')
        if sphere is not None:
            if not isinstance(sphere,np.ndarray) or sphere.shape!=(8,) or sphere.dtype!=np.float64 or not sphere.flags.c_contiguous or min(sphere[6:])<=0:raise ValueError('sphere requires writable float64 [center xyz, velocity xyz, mass, radius]')
            if not sphere.flags.writeable:raise ValueError('sphere must be writable')
        if self._origin is None:self.mark_origin(sphere)
        if self._origin['sphere_mass']!=(float(sphere[6]) if sphere is not None else 0.):raise ValueError('call mark_origin(sphere) at branch start')
        old_ball=None if sphere is None else sphere[:3].copy()
        t=time.perf_counter();count=self.dll.sf28_stencil(self.G,len(self.X),ptr(self.x),self.dx,ptr(self.phase),ptr(self.ids))
        if count<0:raise ArithmeticError(f'3D stencil error {count}')
        self.profiling['stencil_s']+=time.perf_counter()-t
        labels=None;pp=QQ=NN=None;npair=0
        if self.topology is not None and self.topology.has_cracks:
            t=time.perf_counter()
            if self._known_revision!=self.topology.revision:
                self._rebuild_kernel();self._contact_pairs=self.topology.contact_pairs()
            labels=self.topology.partition(self.ids)[0];labels=np.ascontiguousarray(labels,np.int32)
            self.component=np.ascontiguousarray(self.topology.component,np.int32)
            if self._contact_pairs is None:self._contact_pairs=self.topology.contact_pairs()
            pp,QQ,NN=self._contact_pairs;pp=np.ascontiguousarray(pp,np.int32);QQ=row(QQ);NN=row(NN);npair=len(pp)
            self.profiling['partition_s']+=time.perf_counter()-t
        elif self.component.max()!=self.component.min():
            labels=np.ascontiguousarray(np.broadcast_to(self.component[:,None],self.ids.shape),np.int32)
        self.last_fields=labels
        gf=self.nogrip
        if grip is not None:
            gf=self.nogrip.copy()
            for mask,vel in [grip]:
                arr=np.asarray(vel,float);gf[mask]=arr[mask] if arr.shape==gf.shape else arr
        plane=self.voidplane if plane is None else row([*plane[0],plane[1],plane[2]])
        if np.isfinite(plane[3]) and not np.isclose(np.linalg.norm(plane[:3]),1.):raise ValueError('bed normal must be unit')
        ext=self.zero if force is None else row(np.broadcast_to(force,self.x.shape))
        acc=row(gravity);out=np.zeros(96)
        mode=int(self.coupled_contact)+2*int(self.surface_contact)
        res=self.dll.sf28_push(self.G,float(dt),*[ptr(a) for a in (self.X,self.x,self.v,self.C,self.F,self.tau,self.mass,self.volume0,self.half,labels,self.component,ext,gf,plane,sphere,acc)],npair,ptr(pp),ptr(QQ),ptr(NN),self.friction,self.iterations,self.flip,mode,ptr(out))
        if res:raise ArithmeticError(f'3D MPM returned {res}, step={self.steps}, time={self.time:.9g}')
        self.time+=dt;self.steps+=1
        if refresh:self.refresh(dt)
        for name,index in [('p2g_s',11),('contact_s',19),('g2p_s',20)]:self.profiling[name]+=out[index]
        pairwork=out[15]+out[16];bodywork=out[18]+out[31]
        updates=dict(external_work=out[13]+out[14]+out[33],grip_work=out[14],load_work=out[13],bulk_work=out[12],
            pair_iterate_work=out[68],bed_iterate_work=out[69],sphere_iterate_work=out[70],
            pair_carrier_work=out[71],bed_carrier_work=out[72],sphere_carrier_work=out[73],
            sphere_gravity_work=out[33],sphere_contact_work=bodywork,pair_normal_work=out[15],pair_friction_work=out[16],plane_work=out[17],
            contact_diss=-min(pairwork,0)-min(bodywork,0)-min(out[17],0),contact_positive_work=max(pairwork,0)+max(bodywork,0)+max(out[17],0),
            transfer_loss=out[0]-out[1]+out[2]-out[3],p2g_loss=out[0]-out[1],g2p_loss=out[2]-out[3],projection_position_work=0.,
            grip_impulse=out[40:43].copy(),ground_impulse=out[43:46].copy(),load_impulse=out[46:49].copy(),sphere_impulse=out[76:79].copy(),
            snow_tool_impulse=out[49:52].copy(),snow_external_torque=out[52:55].copy(),snow_tool_torque=out[55:58].copy(),internal_torque=out[58:61].copy(),ball_gravity_impulse=(acc*sphere[6]*dt if sphere is not None else np.zeros(3)),
            ball_gravity_torque=np.cross(old_ball,acc*sphere[6]*dt) if sphere is not None else np.zeros(3),
            pair_Jn=out[24],pair_Jt=out[27],bed_Jn=out[25],tool_Jn=out[26])
        for k,val in updates.items():self.ledger[k]=self.ledger.get(k,0.)+val
        l=self.ledger;o=self._origin;U=self.volume0@self.en;dp=self.volume0@(self.H[:,11]+self.H[:,12])-o['dp'];df=self.volume0@self.H[:,15]-o['df']
        Kb=.5*sphere[6]*np.dot(sphere[3:6],sphere[3:6]) if sphere is not None else 0.
        newP=self.mass@self.v;newL=angular(self.mass,self.x,self.v,self.C,self.dx)
        rp=newP-o['P']-l['grip_impulse']-l['ground_impulse']-l['load_impulse']-l['snow_tool_impulse']
        rb=np.zeros(3) if sphere is None else sphere[6]*sphere[3:6]-o['sphere_P']-l['sphere_impulse']-l['ball_gravity_impulse']
        raw=out[3]-o['kinetic']+Kb-o.get('sphere_K',0)+U-o['elastic']+dp+df+l['contact_diss']-l['external_work']
        self.last=dict(**updates,time_s=self.time,grid_mass_error=out[10],active_fields=int(out[8]),active_nodes=int(out[8]-out[9]),extra_fields=int(out[9]),
            bbox_nodes=count,max_pair_penetration=out[21],max_bed_penetration=out[22],max_sphere_penetration=out[23],
            max_migrated_trace_penetration=out[62],max_parcel_SAT_penetration=out[63],
            max_unrestricted_lip_negative_gap=out[74],
            face_normal_impulse=out[66],parcel_normal_impulse=out[67],active_trace_pairs=int(out[64]),active_parcel_pairs=int(out[65]),
            pair_count=int(out[34]),bed_count=int(out[35]),tool_count=int(out[36]),kinetic_J=out[3],sphere_K_J=Kb,elastic_J=U,
            plastic_J=dp,fracture_J=df,raw_energy_residual_J=raw,transfer_inclusive_residual_J=raw+l['transfer_loss']-l['contact_positive_work'],
            snow_P_error=rp,sphere_P_error=rb,combined_P_error=rp+rb+l['snow_tool_impulse']+l['sphere_impulse'],
            snow_angular_error=newL-o['L']-l['snow_external_torque'],
            combined_L_error=newL-o['L']-l['snow_external_torque']+l['snow_tool_torque']-l['ball_gravity_torque']+
                (np.cross(sphere[:3],sphere[6]*sphere[3:6])-o['sphere_L'] if sphere is not None else 0.),
            combined_L=newL+(np.cross(sphere[:3],sphere[6]*sphere[3:6]) if sphere is not None else 0.),
            split_nodes=int(out[37]),mass_kg=self.mass.sum(),dt_s=dt)
        return self.last
    def grid_snapshot(self):
        n=self.dll.sf28_dump(self.G,None,None);data=np.empty((n,13));lab=np.empty((n,2),np.int32)
        self.dll.sf28_dump(self.G,ptr(data),ptr(lab));return data,lab
    def snapshot(self):
        J=np.linalg.det(self.F)
        return dict(time_s=self.time,X=self.X.copy(),x=self.x.copy(),v=self.v.copy(),F=self.F.copy(),tau=self.tau.copy(),C=self.C.copy(),
            H=self.H.copy(),damage=self.damage.copy(),J=J,rho=self.mass/(self.volume0*J),elastic_energy_J_m3=self.en.copy(),
            local_eq=self.local_eq.copy(),nonlocal_eq=self.nonlocal_eq.copy(),normal=self.normal.copy(),component=self.component.copy(),mass=self.mass.copy(),layer_id=self.layer.copy(),material_id=self.material_id.copy(),
            kappa=self.H[:,13].copy(),last=self.last.copy())

