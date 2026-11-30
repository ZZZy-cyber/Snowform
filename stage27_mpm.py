"""Two-dimensional APIC snow coupon with finite, load-grown cohesive crack segments.

Coordinates are material x,z. Volumes include the physical specimen width.
"""
import ctypes as ct
import hashlib
import os
import subprocess
import tempfile
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from stage27_fixture import field_for

ROOT=Path(__file__).resolve().parent
P=ct.POINTER(ct.c_double)
I=ct.POINTER(ct.c_int)
DLL=None
def native():
    global DLL
    if DLL is not None:return DLL
    files=['stage27_mpm.cpp','stage27_surface_contact.hpp','stage27_material.hpp','slope_q25_shear.hpp','slope_q26_volume.hpp']
    sig=hashlib.sha256(b''.join((ROOT/f).read_bytes() for f in files)).hexdigest()
    lib=Path(tempfile.gettempdir())/f'snow27-apic-{sig[:20]}.so'
    if not lib.exists():
        with tempfile.TemporaryDirectory() as td:
            tmp=Path(td)/'native.so'
            subprocess.run(['c++','-O3','-fPIC','-shared','-std=c++17',str(ROOT/files[0]),'-o',str(tmp)],check=True)
            os.replace(tmp,lib)
    DLL=ct.CDLL(str(lib));DLL.step27.argtypes=[ct.c_int]+[P]*9+[ct.c_double]*3+[P,ct.c_int,P,ct.c_int,ct.c_int,I,I,P,P,P,P,P,P,ct.c_double,P,P,P,ct.c_int,P,I,ct.c_int,P,I,P,P,I]
    DLL.step27.restype=ct.c_int
    return DLL
def ptr(a):
    return a.ctypes.data_as(I if a.dtype==np.dtype('int32') else P)
def row(a):return np.ascontiguousarray(a,dtype=np.float64)
def unit(v):return v/max(np.linalg.norm(v),1.e-30)
def perp(v):return np.array([-v[1],v[0]])
def csr_kernel(X,ell):
    tree=cKDTree(X);a=tree.sparse_distance_matrix(tree,ell,output_type='coo_matrix').tocsr()
    r=a.data/ell;a.data=(1-r)**2*(1+2*r)
    return csr_matrix(a.multiply(1./np.asarray(a.sum(1))).tocsr())

class Sim:
    def __init__(self,X,volume0,fields,dx,ell,grid_angle=0.,phase=(0.,0.),bounds=None,mode='dynamic',
                 thickness=.02,rect=None,anisotropy=0.,fracture_mask=None,friction=.32,contact_iterations=10,tip_guard=True):
        self.X=row(X);self.x=self.X.copy();n=len(X)
        self.dx=float(dx);self.ell=float(ell);self.grid_angle=float(grid_angle);self.phase=row(phase)
        self.volume0=row(np.broadcast_to(volume0,n));self.material=fields
        self.prop=row(np.column_stack([np.broadcast_to(fields[k],n) for k in ('rho0','E','nu','c','mu','cap','H')]+[self.volume0]))
        self.mass=self.prop[:,0]*self.volume0;self.v=np.zeros((n,2));self.C=np.zeros((n,2,2))
        self.F=np.broadcast_to(np.eye(2),(n,2,2)).copy();self.H=np.zeros((n,7));self.H[:,[1,3]]=1.
        self.tau=np.zeros((n,3));self.en=np.zeros(n);self.field_mask=np.zeros(n,'i')
        self.ft=row(np.broadcast_to(fields['ft'],n));self.Gc=row(np.broadcast_to(fields['Gc'],n))
        self.A=row(np.broadcast_to(fields.get('A',np.zeros((2,2))),(n,2,2)));self.anisotropy=anisotropy
        self.intact=np.ones(n,bool) if fracture_mask is None else np.array(fracture_mask,bool)
        self.thickness=thickness
        if rect is None:
            pad=np.sqrt(np.median(self.volume0)/thickness)/2
            self.rect=(self.X[:,0].min()-pad,self.X[:,0].max()+pad,self.X[:,1].min()-pad,self.X[:,1].max()+pad)
        else:self.rect=tuple(rect)
        self.mode=mode;self.friction=friction;self.contact_iterations=int(contact_iterations);self.tip_guard=bool(tip_guard);self.time=0.;self.step_count=0
        self.ell_resolved=ell>=2*dx*(1-1e-9)
        self.tree=cKDTree(self.X);self.kernel=csr_kernel(self.X,self.ell)
        self.seg=np.empty((0,2,2));self.stations=np.empty((0,6));self.support=np.empty((0,8),'i');self.sw=np.empty((0,8))
        self.peak=np.empty(0);self.obs=np.empty((0,9));self.station_velocity=np.empty((0,2));self.side=np.zeros(n,'i');self.through=False
        self.trace_offsets=np.empty((0,2,2));self.birth_raw_gap=[];self.birth_checked_gap=[]
        self.birth_affine=[];self.preexisting_surface_J=0.
        self.lipref=np.empty((0,2));self.lipsupport=np.empty((0,8),'i');self.lipweights=np.empty((0,8))
        self.lipoffset=np.empty((0,2,2));self.lipbins=np.empty(0,'i')
        self.events=[];self.tips=[None,None];self.inc=np.zeros(n);self.tip_integral=np.zeros(2);self.last_growth=0.
        self.tip_block=np.zeros(2,bool);self.nucleation=None;self.damage_display=np.zeros(n)
        self.cwave=float(np.sqrt(np.mean(self.prop[:,1]/(2*(1+self.prop[:,2])*self.prop[:,0]))))
        self.tproc=self.ell/(.85*self.cwave)
        self.ledger=dict(external_impulse=np.zeros(2),momentum_residual=np.zeros(2),external_work=0.,external_split_delta_K=0.,grip_work=0.,grip_split_delta_K=0.,force_work=0.,contact_loss=0.,ground_loss=0.,contact_Jn=0.,contact_Jt_abs=0.,
            projection_work=0.,apic_loss=0.,fracture_diss=0.,cohesive_energy=0.,kinetic=0.,elastic=0.,plastic_diss=0.,
            max_penetration=0.,max_mass_residual=0.,split_nodes=0,max_split_nodes=0,max_ahead_split_nodes=0,residual=0.,peak_contact_gain_J=0.)
        self.initial_energy=0.;self.external0=np.zeros(2);self.initial_momentum=np.zeros(2);self.dt_last=0.
        self.zero_force=np.zeros_like(self.x);self.free_grip=np.full_like(self.x,np.nan)
        self.no_bed=np.zeros((n,4));self.no_bed[:,2]=np.inf
    @property
    def t(self):return self.time
    def _faces(self):
        a=self.support.reshape(-1,2,4)
        dr=self.stations[:,:2]
        pts=self.x[a]+np.einsum('hsbij,hsbj->hsbi',self.F[a],dr[:,None,None,:]+self.trace_offsets[:,:,None,:]-self.X[a])
        return np.sum(pts*self.sw.reshape(-1,2,4,1),axis=2)
    def _clipped(self,a,t,d):
        limits=[]
        for j in range(2):
            if abs(t[j])>1.e-13:
                edge=self.rect[2*j+int(t[j]>0)]
                limits.append((edge-a[j])/t[j])
        cap=max(0.,min(limits,default=d))
        edge=cap<=d
        if not edge:
            end=a+t*d;remaining=cap-d
            # A near-boundary gap is a physical ligament only if resolved. Limit
            # the correction in *arclength*, even for nearly tangent trial rays.
            local=self.tree.query(end,k=1)[1];marker_pitch=np.sqrt(self.volume0[local]/self.thickness)
            if remaining<=.5*marker_pitch:
                delta=self.X-end;along=delta@t;across=delta@perp(t)
                supported=np.any((along>=0)&(along<=remaining)&(abs(across)<=.5*self.ell))
                edge=not supported
        return a+t*(cap if edge else d),edge
    def _add(self,a,b,ft,Gc,initial=False):
        if np.linalg.norm(b-a)<1.e-9: return
        t=unit(b-a);n=perp(t);self.seg=np.concatenate((self.seg,[[a,b]]));self.events.append(self.time)
        self.birth_affine.append((self.x.copy(),self.F.copy()))
        if initial:self.preexisting_surface_J+=Gc*self.thickness*np.linalg.norm(b-a)
        # A one-sided affine trace at two material Gauss stations. Positive normalized
        # weights reconstruct rigid motion, without introducing new material mass.
        data=[];offsets=[]
        for xi in ((1-1/np.sqrt(3))/2,(1+1/np.sqrt(3))/2):
            p=a+xi*(b-a);rel=self.X-p;sg=rel@n
            sels=[];ws=[]
            for flip in (-1,1):
                avail=np.flatnonzero(flip*sg>1e-11)
                if len(avail)<4:raise ValueError('independent material traces require 4 markers on each side')
                dist=(rel[avail]**2).sum(1);take=np.argpartition(dist,3)[:4];j=avail[take];d=dist[take]
                ww=1./np.maximum(d,1e-16);ws.extend(ww/ww.sum());sels.extend(j)
            ids=np.array(sels).reshape(2,4);weights=np.array(ws).reshape(2,4)
            affine=self.F[ids]
            material_trace=self.x[ids]+np.einsum('skij,skj->ski',affine,p-self.X[ids])
            lips=np.einsum('sk,ski->si',weights,material_trace)
            mean_F=np.einsum('sk,skij->sij',weights,affine)
            dx=lips.mean(0)-lips
            # Fix the common material point of the two newly created traces.
            # Offsets are Lagrangian and are convected by each lip afterwards.
            offsets.append(np.linalg.solve(mean_F,dx[...,None])[...,0])
            self.birth_raw_gap.append(float(np.linalg.norm(lips[1]-lips[0])))
            data.append((np.r_[p,t,ft*self.thickness,Gc*self.thickness],sels,ws))
        self.stations=row(np.vstack([self.stations,*[u[0] for u in data]]))
        self.support=np.ascontiguousarray(np.vstack([self.support,*[u[1] for u in data]]),dtype='i')
        self.sw=row(np.vstack([self.sw,*[u[2] for u in data]]))
        self.trace_offsets=row(np.concatenate([self.trace_offsets,np.asarray(offsets)]))
        lips=self._faces()[-2:]
        self.birth_checked_gap.extend(np.linalg.norm(lips[:,1]-lips[:,0],axis=1).tolist())
        self.peak=np.r_[self.peak,[2*Gc/ft if initial else 0.]*2]
        self.obs=row(np.vstack([self.obs,np.zeros((2,9))]))
        self.station_velocity=row(np.vstack([self.station_velocity,np.zeros((2,2))]))
    def _norm(self,n,idx):
        return 1+self.anisotropy*(2*np.einsum('...i,...ij,...j->...',n,self.A[idx],n)-1.)
    def _birth(self,pos,normal,ft,Gc,initial=False,ends=None):
        tangent=perp(normal)
        if tangent[1]<0:tangent=-tangent
        if ends is None:
            a,lo=self._clipped(pos,-tangent,self.ell*.25);b,hi=self._clipped(pos,tangent,self.ell*.25)
        else:
            a,b=map(row,ends);tangent=unit(b-a);lo=self._on_edge(a);hi=self._on_edge(b)
        self._add(a,b,ft,Gc,initial)
        self.tips=[(a,-tangent),(b,tangent)];self.tip_block[:]=[lo,hi];self.nucleation=pos.copy()
        self._complete()
    def _on_edge(self,p):
        return min(abs(p[0]-self.rect[0]),abs(p[0]-self.rect[1]),abs(p[1]-self.rect[2]),abs(p[1]-self.rect[3]))<1e-9
    def notch(self,a,b):
        if len(self.seg):raise ValueError('use a single initial notch')
        mid=(row(a)+row(b))*.5;i=self.tree.query(mid)[1];self._birth(mid,perp(unit(row(b)-row(a))),self.ft[i],self.Gc[i],True,(a,b))
    def _complete(self):
        if not self.through and self.tip_block.all() and len(self.seg):
            # Ray parity for a rect-spanning polyline: close either side along
            # the rectangle perimeter, then use point-in-polygon on material X.
            a=self.tips[0][0];b=self.tips[1][0];r=self.rect
            corners=np.array([[r[0],r[2]],[r[1],r[2]],[r[1],r[3]],[r[0],r[3]]])
            def coord(p):
                d=corners-np.roll(corners,-1,axis=0);sz=np.linalg.norm(d,axis=1);u=np.clip(np.sum((corners-p)*d,axis=1)/sz**2,0,1)
                j=np.argmin(np.linalg.norm(corners-d*u[:,None]-p,axis=1))
                return sz[:j].sum()+u[j]*sz[j]
            A=coord(a);B=coord(b);per=2*(r[1]-r[0]+r[3]-r[2])
            boundary=sorted([((coord(c)-B)%per,c) for c in corners],key=lambda it:it[0])
            vertices=[b]+[v for u,v in boundary if 1e-12<u<(A-B)%per-1e-12]+[a]
            seg=list(self.seg)+list(zip(vertices[:-1],vertices[1:]))
            inside=np.zeros(len(self.X),bool);x,y=self.X.T
            for v,w in seg:
                if v[1]==w[1]:continue
                hit=((v[1]>y)!=(w[1]>y));inside^=hit&(x<(w[0]-v[0])*(y-v[1])/(w[1]-v[1])+v[0])
            self.side[:]=inside;self.through=True;self._build_lips()
    def _build_lips(self):
        # Full separation defines the actual bodies, including markers exactly on a
        # new crack. Recover each surface station at its own birth time, before slip.
        ordered=[];birth={};tol=12
        for k,(a,b) in enumerate(self.seg):
            length=np.linalg.norm(b-a)
            samples=max(12,int(np.ceil(length/(self.dx*.15))))
            keys=[]
            for u in np.linspace(0,1,samples+1):
                q=a+u*(b-a);key=tuple(np.round(q,tol));keys.append(key)
                birth.setdefault(key,(q,k,2*k+int(u>.5)))
            if not ordered:ordered=keys
            elif keys[-1]==ordered[0]:ordered=keys[:-1]+ordered
            elif keys[0]==ordered[-1]:ordered.extend(keys[1:])
            else:raise RuntimeError('noncontiguous single-front contact surface')
        self.lipref=row([birth[key][0] for key in ordered]);self.lipbins=np.array([birth[key][2] for key in ordered],'i')
        created=np.array([birth[key][1] for key in ordered])
        tangent=unit(self.seg[0,1]-self.seg[0,0]);mid=self.seg[0].mean(0);normal=perp(tangent)
        d=self.X-mid;ids=np.flatnonzero((d@normal>1.e-10)&(abs(d@tangent)<np.linalg.norm(self.seg[0,1]-self.seg[0,0])*.55))
        plus=self.side[ids[np.argmin(np.linalg.norm(d[ids],axis=1))]]
        groups=[np.flatnonzero(self.side!=plus),np.flatnonzero(self.side==plus)]
        support=[];weights=[];pos=[];affine=[]
        for group in groups:
            dist,j=cKDTree(self.X[group]).query(self.lipref,k=4)
            idx=group[j];w=1./np.maximum(dist,1.e-13)**2;w/=w.sum(1,keepdims=True)
            pp=np.empty_like(self.lipref);ff=np.empty((len(idx),2,2))
            for k,(xx,F) in enumerate(self.birth_affine):
                s=created==k;f=F[idx[s]]
                traces=xx[idx[s]]+np.einsum('...ij,...j->...i',f,self.lipref[s,None,:]-self.X[idx[s]])
                pp[s]=np.einsum('hk,hki->hi',w[s],traces);ff[s]=np.einsum('hk,hkij->hij',w[s],f)
            support.append(idx);weights.append(w);pos.append(pp);affine.append(ff)
        self.lipsupport=np.ascontiguousarray(np.hstack(support),dtype='i');self.lipweights=row(np.hstack(weights))
        common=np.mean(pos,axis=0)
        self.lipoffset=row(np.stack([np.linalg.solve(f,(common-p)[...,None])[...,0] for p,f in zip(pos,affine)],axis=1))
        self.birth_affine.clear()
    def lip_world(self):
        ids=self.lipsupport.reshape(-1,2,4)
        dr=self.lipref[:,None,None,:]+self.lipoffset[:,:,None,:]-self.X[ids]
        traces=self.x[ids]+np.einsum('...ij,...j->...i',self.F[ids],dr)
        return np.einsum('hsk,hski->hsi',self.lipweights.reshape(-1,2,4),traces)
    def _stress(self):
        F=self.F;J=F[:,0,0]*F[:,1,1]-F[:,0,1]*F[:,1,0]
        return self.kernel@(self.tau/J[:,None])
    def evolve(self,deltat):
        if self.mode=='off' or self.through or not self.ell_resolved:return
        S=self._stress()
        if self.tips[0] is None:
            theta=.5*np.arctan2(2*S[:,1],S[:,0]-S[:,2])
            normal=np.column_stack((np.cos(theta),np.sin(theta)))
            tmax=(S[:,0]+S[:,2])*.5+np.hypot(.5*(S[:,0]-S[:,2]),S[:,1])
            # Pull back the spatial traction normal for the reference crack geometry.
            ref=np.einsum('nji,nj->ni',self.F,normal);ref/=np.linalg.norm(ref,axis=1)[:,None]
            if self.mode=='fixed':
                ref[:]=[1,0]; tmax=S[:,0].copy()
            resistance=self.ft*self._norm(ref,np.arange(len(ref)))
            score=np.maximum(tmax,0.)/resistance
            valid=self.intact.copy()
            if self.mode=='fixed':valid&=abs(self.X[:,0]-(self.rect[0]+self.rect[1])*.5)<=np.sqrt(self.volume0/self.thickness)*.55
            self.inc+=np.where(valid,np.maximum(score**2-1,0.),0.)*deltat/self.tproc
            i=int(np.argmax(self.inc))
            if self.inc[i]>=1. and score[i]>1:
                p=self.X[i].copy()
                if self.mode=='fixed':p[0]=(self.rect[0]+self.rect[1])*.5
                self._birth(p,ref[i],resistance[i],self.Gc[i]*self._norm(ref[i],i))
            return
        for k in (0,1):
            if self.tip_block[k]:continue
            pos,td=self.tips[k]
            if self.mode=='fixed':angles=np.array([0.])
            else:angles=np.deg2rad(np.arange(-60,61,10))
            # Trial directions live in the evolving local material frame. The
            # angular maximum is independent of the background grid axes.
            trial=np.cos(angles)[:,None]*td+np.sin(angles)[:,None]*perp(td)
            q=pos+.4*self.ell*trial
            ds,ix=self.tree.query(q,k=min(8,len(self.X)));w=1/np.maximum(ds,1e-8)**2;w/=w.sum(1)[:,None]
            n=np.stack((-trial[:,1],trial[:,0]),axis=1)
            N=n[:,None,:];orient=self._norm(N,ix)
            strength=(self.ft[ix]*orient*w).sum(1);tough=(self.Gc[ix]*orient*w).sum(1)
            aff=np.einsum('ab,abij->aij',w,self.F[ix])
            nw=np.stack((aff[:,1,1]*n[:,0]-aff[:,1,0]*n[:,1],-aff[:,0,1]*n[:,0]+aff[:,0,0]*n[:,1]),axis=1)
            nw/=np.linalg.norm(nw,axis=1)[:,None]
            stress=np.einsum('ab,abj->aj',w,S[ix]);load=stress[:,0]*nw[:,0]**2+2*stress[:,1]*nw[:,0]*nw[:,1]+stress[:,2]*nw[:,1]**2
            score=np.maximum(load,0)/strength
            # Resistance to advancing a fully cohesive process zone scales with
            # Gc. Use local material energy length E Gc / ft^2 for its time.
            young=(self.prop[ix,1]*w).sum(1)
            delay=(self.ell+young*tough/strength**2)/(.85*self.cwave)
            rate=np.maximum(score**2-1.,0.)/delay
            j=int(np.argmax(rate))
            if rate[j]==0:continue
            self.tip_integral[k]+=min(rate[j],.85*self.cwave/(.5*self.ell))*deltat
            if self.tip_integral[k]<1:continue
            direction=trial[j];end,edge=self._clipped(pos,direction,.5*self.ell)
            if k==0:self._add(end,pos,strength[j],tough[j])
            else:self._add(pos,end,strength[j],tough[j])
            self.tips[k]=(end,direction);self.tip_block[k]=edge;self.tip_integral[k]=0.
        self._complete()
    def kinetic(self):
        return .5*self.mass@((self.v**2).sum(1)+self.dx**2*.25*(self.C**2).sum((1,2)))
    def step(self,dt,gravity=(0,0),force=None,grip=None,terrain=None):
        if dt<=0:raise ValueError('positive time step required')
        if self.step_count==0:
            self.initial_energy=self.kinetic()+self.volume0@self.en;self.initial_momentum=self.mass@self.v
        if self.time-self.last_growth>=.10*self.tproc-1e-15:
            self.evolve(self.time-self.last_growth);self.last_growth=self.time
        force=self.zero_force if force is None else row(force)
        if np.any(gravity):force=row(force+self.mass[:,None]*gravity)
        if grip is None:drive=self.free_grip
        else:
            mask,vals=grip(self.X) if callable(grip) else grip
            drive=self.free_grip.copy();vv=np.broadcast_to(vals,(len(self.X),2)) if np.ndim(vals)<2 or len(vals)==len(self.X) else vals
            drive[mask]=vv[mask] if len(vv)==len(self.X) else vv
        if terrain is None:bed=self.no_bed
        else:
            if callable(terrain):nn,gap,mu=terrain(self.x);nn=np.broadcast_to(nn,self.x.shape)
            else:
                nx,nz,offset,mu=terrain;nn=np.broadcast_to([nx,nz],self.x.shape);gap=self.x@np.array([nx,nz])-offset
            bed=row(np.column_stack((nn,gap,np.broadcast_to(mu,len(self.x)))))
        old=self.kinetic();ns=len(self.seg);log=np.zeros(29)
        inputs=[self.X,self.x,self.v,self.C,self.F,self.H,self.prop,self.tau,self.en]
        # native() declares 9 pointer arguments between n and dx.
        lib=native()
        status=lib.step27(len(self.x),*[ptr(z) for z in inputs],self.dx,dt,self.grid_angle,ptr(self.phase),ns,ptr(self.seg),
            int(self.through),int(self.tip_guard),ptr(self.side),ptr(self.support),ptr(self.sw),ptr(self.stations),ptr(self.trace_offsets),ptr(self.peak),ptr(self.obs),ptr(self.station_velocity),self.friction,
            ptr(force),ptr(drive),ptr(bed),self.contact_iterations,ptr(log),ptr(self.field_mask),
            len(self.lipref),ptr(self.lipref),ptr(self.lipsupport),ptr(self.lipweights),ptr(self.lipoffset),ptr(self.lipbins))
        if status:raise FloatingPointError(f'native material/grid {status} at {self.time}')
        self.time+=dt;self.step_count+=1;self.dt_last=dt;l=self.ledger
        l['external_impulse']+=log[3:5];l['external_work']+=log[14]+log[16]
        l['external_split_delta_K']+=log[5];l['grip_work']+=log[14];l['grip_split_delta_K']+=log[15];l['force_work']+=log[16]
        l['contact_loss']+=log[9];l['ground_loss']+=log[10];l['contact_Jn']+=log[11];l['contact_Jt_abs']+=log[12]
        l['peak_contact_gain_J']=max(l['peak_contact_gain_J'],-log[9]);l['split_nodes']=int(log[2]);l['max_split_nodes']=max(l['max_split_nodes'],int(log[2]));l['max_ahead_split_nodes']=max(l['max_ahead_split_nodes'],int(log[17]))
        l['max_penetration']=max(l['max_penetration'],log[8])
        l['surface_gap_m']=log[19];l['last_Jn_vout_J']=log[20];l['last_Jn_vin_J']=log[21]
        for i,key in enumerate(('bulk','external','cohesive','normal','friction','ground','grip')):
            name='mid_work_'+key;l[name]=l.get(name,0.)+log[22+i]
        l['max_grid_work_identity_error_J']=max(l.get('max_grid_work_identity_error_J',0.),abs(log[13]-log[1]-sum(log[22:29])))
        l['max_mass_residual']=max(l['max_mass_residual'],abs(log[0]-self.mass.sum()))
        l['kinetic']=self.kinetic();l['elastic']=self.volume0@self.en;l['plastic_diss']=self.volume0@(self.H[:,5]+self.H[:,6])
        l['apic_loss']+=old-log[1]+log[13]-l['kinetic'];l['fracture_diss']=log[7]-self.preexisting_surface_J;l['cohesive_energy']=log[6]
        l['momentum_residual']=self.mass@self.v-self.initial_momentum-l['external_impulse']
        l['residual']=l['kinetic']+l['elastic']+l['plastic_diss']+l['apic_loss']+l['fracture_diss']+l['cohesive_energy']+l['contact_loss']+l['ground_loss']-l['external_work']-self.initial_energy
    def snapshot(self):
        seg=self.seg;f=self.F;J=np.linalg.det(f)
        free=self.through and np.all(self.peak>=(2*self.stations[:,5]/self.stations[:,4])*(1-1e-12))
        # Accrued local interface damage is attached to neighboring material
        # for display only. The dynamics use the separate cohesive stations.
        damage=np.zeros(len(self.X))
        if len(seg):
            d=np.minimum(1,self.peak/(2*self.stations[:,5]/self.stations[:,4]))
            for ids,val in zip(self.support,d):np.maximum.at(damage,ids,val)
            faces=self._faces();mid=faces.mean(1);mid=mid.reshape(-1,2,2);avg=mid.mean(1);span=(mid[:,1]-mid[:,0])*np.sqrt(3.)*.5
            segx=np.stack((avg-span,avg+span),axis=1)
        else:segx=seg.copy();faces=np.empty((0,2,2))
        return dict(time_s=self.time,X=self.X.copy(),x=self.x.copy(),v=self.v.copy(),F=f.copy(),tau=self.tau.copy(),J=J,
            alpha=self.H[:,0].copy(),gamma=self.H[:,4].copy(),plastic_history=self.H.copy(),rho=self.prop[:,0]/J,mass=self.mass.copy(),damage=damage,
            component=self.side.copy() if free else np.zeros_like(self.side),kinematic_side=self.side.copy() if self.through else np.zeros_like(self.side),
            through=self.through,free=bool(free),node_field_mask=self.field_mask.copy(),segments_X=seg.copy(),segments_x=segx,
            segment_time_s=np.array(self.events),station_X=self.stations[:,:2].copy(),lip_x=faces,station_state=self.obs.copy(),station_post_relative_velocity=self.station_velocity.copy(),
            contact_trace_X=self.lipref.copy(),contact_trace_x=self.lip_world(),
            station_peak=self.peak.copy(),station_ft_gc=self.stations[:,4:].copy()/self.thickness,inc=self.inc.copy(),
            ledger={k:v.copy() if isinstance(v,np.ndarray) else v for k,v in self.ledger.items()})
def coupon(dx=.00625,ell=.01875,field=None,layer_id=0,mode='dynamic',grid_angle=0.,phase=(0.,0.),**kwargs):
    L,H=.20,.10;m=int(round(2*L/dx));n=int(round(2*H/dx))
    X=np.stack(np.meshgrid((np.arange(m)+.5)*L/m,(np.arange(n)+.5)*H/n,indexing='ij'),axis=-1).reshape(-1,2)
    field=field_for() if field is None else field
    return Sim(X,np.full(len(X),L*H*.02/len(X)),field(X,layer_id=layer_id),dx,ell,grid_angle,phase,mode=mode,
               rect=(0,L,0,H),anisotropy=field.anisotropy,fracture_mask=(X[:,0]>.012)&(X[:,0]<L-.012),**kwargs)
def gripper(sim,t,speed=.04,ramp=.002,mixed=0.):
    X=sim.X;mask=(X[:,0]<.01)|(X[:,0]>.19);sg=np.where(X[:,0]<.1,-1.,1.);z=(X[:,1]-.05)/.05
    vv=speed*min(1.,max(0.,t/ramp));vel=np.column_stack((sg*vv*(1+mixed*z),sg*vv*mixed*np.ones(len(X))))
    return mask,vel
