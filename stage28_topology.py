"""Irreversible three-dimensional crack patches and material connectivity on MPM stencils.

Reference support uses the material-point graph rather than faces of the
background grid. A finite patch breaks only graph edges which intersect it.
No forces or energy are assigned to these geometric edges.
"""
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

ROOT=Path(__file__).resolve().parent
_LIB=None
def _lib():
    global _LIB
    if _LIB is None:
        source=ROOT/'stage28_partition.cpp'
        path=Path(tempfile.gettempdir())/('snow28-partition-'+hashlib.sha256(source.read_bytes()).hexdigest()[:20]+'.so')
        if not path.exists():
            with tempfile.TemporaryDirectory() as td:
                f=Path(td)/'lib.so'
                subprocess.run(['c++','-std=c++17','-O3','-shared','-fPIC',str(source),'-o',str(f)],check=True)
                os.replace(f,path)
        _LIB=ct.CDLL(str(path));_LIB.snow28_partition.argtypes=[ct.c_int]*3+[ct.c_void_p]*9
        _LIB.snow28_partition.restype=ct.c_int
    return _LIB
def unit(v):
    a=np.asarray(v,float);return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-30)
def disk_hits(a,b,c,n,r):
    # Assign exact coplanar markers consistently to the positive half-space.
    # Thus a marker centered on a face is counted once.
    tol=32*np.finfo(float).eps*max(r,abs(c).max(),1.e-12)
    da=(a-c)@n;db=(b-c)@n
    da=np.where(abs(da)<=tol,0.,da);db=np.where(abs(db)<=tol,0.,db)
    cross=(da<0)!=(db<0)
    t=np.divide(da,da-db,out=np.zeros_like(da),where=cross)
    ix=np.flatnonzero(cross);y=a[ix]+t[ix,None]*(b[ix]-a[ix]);ok=((y-c)**2).sum(axis=1)<=(r+tol)**2
    return ix[ok],y[ok]

class Topology:
    def __init__(self,X,spacing,grid_spacing=None,layer_id=None,material_id=None,mass=None,radius=.005,freeze_failure_direction=False):
        self.X=np.ascontiguousarray(X,float);n=len(X);self.spacing=float(spacing);self.grid_spacing=float(grid_spacing or spacing)
        self.freeze_failure_direction=bool(freeze_failure_direction)
        self._first_completion=np.full(n,-1.)
        self._failure_normal_X=np.zeros((n,3))
        self.radius=float(radius);self.mass=np.ones(n) if mass is None else np.asarray(mass,float)
        self.layer=np.zeros(n,int) if layer_id is None else np.broadcast_to(layer_id,(n,)).copy()
        self.material=np.zeros(n,int) if material_id is None else np.broadcast_to(material_id,(n,)).copy()
        # Includes face, edge and corner contacts on a quasi-uniform marker lattice.
        self.tree=cKDTree(self.X);self.edges=np.ascontiguousarray(self.tree.query_pairs(1.81*self.spacing,output_type='ndarray'),dtype=np.int32)
        A=self.X[self.edges[:,0]];B=self.X[self.edges[:,1]];self.dv=B-A;self.edge_tree=cKDTree((A+B)*.5)
        self.maxhalf=float(np.linalg.norm(self.dv,axis=1).max(initial=0)*.5)
        self.broken=np.zeros(len(self.edges),bool);self.face_number=np.full(len(self.edges),-1,np.int32)
        self.edge_face_X=np.zeros_like(self.dv);self.edge_normal_X=np.zeros_like(self.dv);self.edge_time_s=np.full(len(self.edges),-1.)
        self._atlas=[];self._sheet=[];self._p=[];self._n=[];self._r=[];self._t=[];self._src=[];self._bins={};self._consumed=np.zeros(n,bool)
        self.component=np.zeros(n,np.int32);self.next_id=1;self.lineage=[];self.revision=0;self.split_nodes=0
        self.near=np.zeros(n,np.uint8);self.pnormal=np.zeros((n,3));self._csr_cache={};self._saved_kernel_masks={};self._axis=self._basis()
        self._graph(0,initial=True)
    def _basis(self):
        # For section-area measurements use the three shortest independent
        # sampling directions. This is not used to orient cracks.
        if not len(self.dv):return np.eye(3)
        chosen=[]
        for j in np.argsort(np.linalg.norm(self.dv,axis=-1)):
            v=unit(self.dv[j])
            if all(abs(v@u)<.1 for u in chosen):
                chosen.append(v)
                if len(chosen)==3:break
        return np.array(chosen) if len(chosen)==3 else None
    @property
    def has_cracks(self):return bool(self._p) or len(np.unique(self.component))>1
    @property
    def centers_X(self):return np.asarray(self._p).reshape(-1,3)
    @property
    def normals_X(self):return np.asarray(self._n).reshape(-1,3)
    @property
    def radii_m(self):return np.asarray(self._r)
    @property
    def times(self):return np.asarray(self._t)
    @property
    def patch_source(self):return np.asarray(self._src,dtype=np.int32)
    def _graph(self,t,initial=False):
        n=len(self.X);live=self.edges[~self.broken]
        ii=np.r_[live[:,0],live[:,1]];jj=np.r_[live[:,1],live[:,0]]
        g=csr_matrix((np.ones(len(ii),np.uint8),(ii,jj)),shape=(n,n))
        self._row=g.indptr.astype(np.int32,copy=False);self._adj=g.indices.astype(np.int32,copy=False)
        pieces,group=connected_components(g,directed=False)
        if initial:
            self.component=np.ascontiguousarray(group,np.int32);self.next_id=pieces;return
        old=self.component.copy()
        if pieces!=len(np.unique(old)):
            for p in np.unique(old):
                ids=np.flatnonzero(old==p);children,rev=np.unique(group[ids],return_inverse=True)
                if len(children)==1:continue
                mass=np.bincount(rev,weights=self.mass[ids]);keep=np.argmax(mass);new=[]
                for i in range(len(children)):
                    label=int(p) if i==keep else self.next_id
                    if i!=keep:self.next_id+=1
                    self.component[ids[rev==i]]=label;new.append(label)
                self.lineage.append(dict(time_s=float(t),parent=int(p),children=new,masses=mass.tolist()))
        self.near[:]=0;self.pnormal[:]=0;cut=self.edges[self.broken];norm=self.edge_normal_X[self.broken]
        if len(cut):
            self.near[cut.ravel()]=1
            np.add.at(self.pnormal,cut[:,0],norm);np.add.at(self.pnormal,cut[:,1],-norm)
            self.pnormal[:]=unit(self.pnormal)
    def _hits(self,i,j,c,n,r,atlas,record):
        # Give each reference parcel one consistent side of a connected local
        # chart. Overlapping tangent discs alone can remove every edge of a
        # surface marker on a curved crest, creating a spurious one-point piece.
        unique,rev=np.unique(np.r_[i,j],return_inverse=True)
        values=(self.X[unique]-c)@n
        tol=32*np.finfo(float).eps*max(r,abs(c).max(),1.e-12)
        for k,u in enumerate(unique):
            if u in atlas:values[k]=atlas[u]
            elif abs(values[k])<=tol:values[k]=0.
        da,db=np.split(values[rev],2);cross=(da<0)!=(db<0)
        ix=np.flatnonzero(cross);t=da[ix]/(da[ix]-db[ix])
        pts=self.X[i[ix]]+t[:,None]*(self.X[j[ix]]-self.X[i[ix]])
        v=pts-c;v-=((v@n)[:,None])*n
        ok=(v*v).sum(1)<=(r+tol)**2
        if record:
            # Capture the local side for all parcels inside the physical patch
            # footprint. Future neighboring patches use the same reference side.
            d=self.X[unique]-c;d-=((d@n)[:,None])*n
            for k in np.flatnonzero((d*d).sum(axis=1)<=(r+self.maxhalf)**2):
                atlas.setdefault(int(unique[k]),float(values[k]))
        return ix[ok],pts[ok]
    def _insert(self,c,n,r,t,source):
        n=unit(n);j=int(np.argmax(abs(n)));n=n if n[j]>=0 else -n
        linked=[]
        if source>=0:
            for k in self._nearby(c):
                old=self._n[k];v=c-self._p[k]
                if abs(n@old)>.65 and abs(v@old)<1.15*self.spacing and np.linalg.norm(v)<2.9*self.spacing:
                    linked.append(k)
        if linked:
            parent=min(linked,key=lambda k:np.linalg.norm(self._p[k]-c))
            sheet=self._sheet[parent];n=n if n@self._n[parent]>=0 else -n
            # Connect previously disjoint advancing fronts upon overlap. The
            # material-side history of the older chart has priority in the seam.
            for k in linked:
                other=self._sheet[k]
                if other==sheet:continue
                sg=1. if self._n[k]@n>=0 else -1.
                for key,val in self._atlas[other].items():self._atlas[sheet].setdefault(key,sg*val)
                for m in range(len(self._sheet)):
                    if self._sheet[m]==other:
                        self._sheet[m]=sheet;self._n[m]*=sg
        else:sheet=len(self._atlas);self._atlas.append({})
        atlas=self._atlas[sheet]
        cand=np.asarray(self.edge_tree.query_ball_point(c,r+self.maxhalf),np.intp)
        cand=cand[~self.broken[cand]]
        if len(cand):
            ab=self.edges[cand];ix,y=self._hits(ab[:,0],ab[:,1],c,n,r,atlas,True)
            cut=cand[ix];self.broken[cut]=True;self.edge_face_X[cut]=y
            self.edge_normal_X[cut]=np.where((self.dv[cut]@n>=0)[:,None],n,-n)
            self.face_number[cut]=len(self._p);self.edge_time_s[cut]=t
        loc=tuple(np.floor(c/self.radius).astype(int));self._bins.setdefault(loc,[]).append(len(self._p))
        self._sheet.append(sheet);self._p.append(np.array(c));self._n.append(n);self._r.append(float(r));self._t.append(float(t));self._src.append(int(source))
    def precut(self,center,normal,radius,time=0.):
        if np.linalg.norm(normal)==0 or radius<=0:raise ValueError('invalid starter')
        self._insert(np.asarray(center,float),np.asarray(normal,float),radius,time,-1);self.revision+=1;self._graph(time)
    def _nearby(self,c):
        idx=np.floor(c/self.radius).astype(int)
        return [i for a in (-1,0,1) for b in (-1,0,1) for d in (-1,0,1)
                for i in self._bins.get((idx[0]+a,idx[1]+b,idx[2]+d),())]
    def _ridge_normal(self,i,kappa,normal_X):
        c=self.X[i];ids=np.asarray(self.tree.query_ball_point(c,self.radius),int)
        ids=ids[(self.layer[ids]==self.layer[i])&(self.material[ids]==self.material[i])]
        v=self.X[ids]-c;s=np.linalg.norm(v,axis=1);ok=s>1e-10*self.spacing
        d=v[ok];q=kappa[ids[ok]]-kappa[i]
        if len(d)<3:return normal_X,False
        u=unit(d);along=abs(u@normal_X)>.82
        if np.any(along) and q[along].max()>max(1e-12,abs(kappa[i])*1.e-8):return normal_X,False
        if max(abs(q),default=0.)<=max(1.e-13,abs(kappa[i])*1.e-10):return normal_X,False
        # Gradient structure tensor from radial differences in the regularized
        # tensile history; the two flanks of a ridge have opposite gradient signs.
        weight=(1-(s[ok]/self.radius)**2)**2
        gradients=unit(d)*(q/np.maximum(s[ok],1.e-14))[:,None]
        T=(gradients*weight[:,None]).T@gradients
        eig,vec=np.linalg.eigh(T);g=vec[:,-1];reliability=(eig[-1]-eig[-2])/max(eig[-1],1.e-30)
        projection=g@normal_X
        return unit(normal_X+reliability*projection*g),True
    def update(self,x,F,damage,kappa,normal,time,failed=None,eligible=None):
        d=np.asarray(damage);H=np.asarray(kappa).ravel()
        ready=d>=1.-8*np.finfo(float).eps if failed is None else np.asarray(failed,bool)
        if self.freeze_failure_direction:
            # Principal directions at a fully unloaded, already failed point
            # cannot identify the earlier tensile loading axis.
            fresh=np.flatnonzero(ready&(self._first_completion<0.))
            if len(fresh):
                f=np.asarray(F)[fresh].reshape(-1,3,3);nw=np.asarray(normal)[fresh]
                self._failure_normal_X[fresh]=unit(np.einsum('pji,pj->pi',f,nw))
                self._first_completion[fresh]=time
        ready=ready&~self._consumed
        if eligible is not None:ready&=eligible
        candidates=np.flatnonzero(ready);new=0
        for i in candidates[np.argsort(-H[candidates],kind='stable')]:
            c=self.X[i].copy()
            if self.freeze_failure_direction:N=self._failure_normal_X[i]
            else:N=unit(np.asarray(F[i]).reshape(3,3).T@np.asarray(normal[i]))
            if not np.any(N):continue
            N,ridge=self._ridge_normal(i,H,N)
            if not ridge:continue
            neighbors=self._nearby(c);already=False;guide=None;closest=np.inf
            for j in neighbors:
                nc=self._n[j];v=c-self._p[j];zz=v@nc;tan=np.linalg.norm(v-zz*nc)
                if abs(N@nc)<.70 or abs(zz)>.5*self.radius:continue
                if tan<.66*self.spacing:
                    already=True;break
                if tan<=1.7*self.spacing and abs(zz)<=.72*self.spacing and tan<closest:
                    guide=(zz,nc);closest=tan
            self._consumed[i]=True
            if already:continue
            if guide is not None:
                # Project the patch centre within its source parcel, joining
                # neighboring samples of one local failure ridge.
                zz,nc=guide;c-=np.clip(zz,-.5*self.spacing,.5*self.spacing)*nc
            self._insert(c,N,1.10*self.spacing,time,i);new+=1
        if new:self.revision+=1;self._graph(time)
        return bool(new)
    def contact_pairs(self):
        b=self.broken
        return self.edges[b],self.edge_face_X[b],self.edge_normal_X[b]
    def partition(self,node_ids,node_weight=None):
        ids=np.ascontiguousarray(node_ids,np.int32);w=None if node_weight is None else np.ascontiguousarray(node_weight,float)
        if ids.ndim!=2 or len(ids)!=len(self.X):raise ValueError('invalid nodal stencil')
        labels=np.zeros(ids.shape,np.int32);norm=np.zeros((*ids.shape,3))
        if self.has_cracks:
            inputs=(ids,w,self._row,self._adj,self.component,self.near,self.pnormal,labels,norm)
            self.split_nodes=_lib().snow28_partition(len(ids),ids.shape[1],int(ids.max())+1,
                    *[None if a is None else ct.c_void_p(a.ctypes.data) for a in inputs])
        return labels,norm
    def block_csr(self,indptr,indices):
        # Cache only the immutable base neighborhood. Incremental geometry test
        # uses patch centers and a conservative incident-marker radius.
        key=(id(indptr),id(indices));cache=self._csr_cache.get(key)
        if cache is None:
            rr=np.repeat(np.arange(len(self.X)),np.diff(indptr))
            maxlen=np.linalg.norm(self.X[rr]-self.X[indices],axis=1).max(initial=0.)
            signature=self._kernel_signature(indptr,indices)
            saved=self._saved_kernel_masks.pop(signature,None)
            if saved is None:mask=np.zeros(len(indices),bool);start=0
            else:mask,start=saved
            cache=[mask,start,float(maxlen),indptr,indices,rr,signature];self._csr_cache[key]=cache
        out,start,maxlen,_,_,rr,_=cache
        for j in range(start,len(self._p)):
            c,n,r=self._p[j],self._n[j],self._r[j]
            ids=self.tree.query_ball_point(c,r+maxlen)
            if not len(ids):continue
            offsets=np.concatenate([np.arange(indptr[i],indptr[i+1],dtype=np.intp) for i in ids])
            ri=np.repeat(ids,np.diff(indptr)[ids])
            pick,_=self._hits(ri,indices[offsets],c,n,r,self._atlas[self._sheet[j]],False)
            out[offsets[pick]]=True
        # Once the entire ligament is gone, all reference interactions across
        # distinct pieces are inadmissible, even outside a patch's kernel halo.
        if start<len(self._p):out |= (self.component[rr]!=self.component[indices])
        cache[1]=len(self._p);return out
    @staticmethod
    def _kernel_signature(indptr,indices):
        h=hashlib.sha256()
        h.update(np.ascontiguousarray(indptr,dtype=np.int32).tobytes())
        h.update(np.ascontiguousarray(indices,dtype=np.int32).tobytes())
        return h.hexdigest()
    @property
    def area_m2(self):
        if self._axis is None:return float('nan')
        b=self.broken
        if not np.any(b):return 0.
        v=self.dv[b];length=np.linalg.norm(v,axis=1);n=self.edge_normal_X[b]
        align=abs(unit(v)@self._axis.T).max(1)>.99999
        # In a Cartesian sampling lattice, the line-intersection density in
        # direction e equals projected surface area |n.e| / cross-section.
        denom=abs(n@self._axis.T).sum(1)
        return float(np.sum(self.spacing**3/(length[align]*denom[align])))
    def snapshot(self):
        ids,face,norm=self.contact_pairs()
        return dict(component=self.component.copy(),edges=self.edges.copy(),broken=self.broken.copy(),
             edge_patch_id=self.face_number.copy(),edge_face_X=self.edge_face_X.copy(),edge_normal_X=self.edge_normal_X.copy(),edge_time_s=self.edge_time_s.copy(),
             patch_center_X=self.centers_X.copy(),patch_normal_X=self.normals_X.copy(),patch_radius_m=self.radii_m,
             patch_time_s=self.times,patch_source=self.patch_source,patch_chart=np.asarray(self._sheet,np.int32),patch_id=np.arange(len(self._p),dtype=np.int32),
             contact_ids=ids,contact_X=face,contact_normal_X=norm,crack_area_m2=self.area_m2,revision=self.revision)


    def save_state(self,path):
        """Write reference topology, including irreversible atlas and visibility history."""
        offsets=[0];keys=[];vals=[]
        for atlas in self._atlas:
            keys.extend(atlas);vals.extend(atlas.values());offsets.append(len(keys))
        active=dict(self._saved_kernel_masks)
        for mask,start,_,_,_,_,digest in self._csr_cache.values():active[digest]=(mask,start)
        masks={}
        for digest,(mask,start) in active.items():
            masks['mask_'+digest]=mask;masks['start_'+digest]=start
        np.savez_compressed(path,version=1,X=self.X,layer=self.layer,material=self.material,mass=self.mass,
            spacing=self.spacing,grid_spacing=self.grid_spacing,radius=self.radius,consumed=self._consumed,
            offsets=np.asarray(offsets,np.int32),atlas_keys=np.asarray(keys,np.int32),atlas_values=np.asarray(vals),
            freeze_failure_direction=self.freeze_failure_direction,first_completion=self._first_completion,
            failure_normal_X=self._failure_normal_X,next_id=self.next_id,lineage=json.dumps(self.lineage),**self.snapshot(),**masks)

    @classmethod
    def load_state(cls,path):
        """Resume topology without pickle. Rebuild acceleration structures from reference X."""
        with np.load(path,allow_pickle=False) as d:
            if int(d['version'])!=1:raise ValueError('unsupported topology checkpoint')
            t=cls(d['X'],float(d['spacing']),float(d['grid_spacing']),d['layer'],d['material'],d['mass'],float(d['radius']))
            if not np.array_equal(t.edges,d['edges']):
                # Neighbor ordering need not be stable across cKDTree versions.
                t.edges=np.ascontiguousarray(d['edges'],np.int32)
                a,b=t.X[t.edges].transpose(1,0,2);t.dv=b-a;t.edge_tree=cKDTree((a+b)*.5)
            for field in ('broken','edge_face_X','edge_normal_X','edge_time_s','component'):
                setattr(t,field,d[field].copy())
            if 'freeze_failure_direction' in d.files:
                t.freeze_failure_direction=bool(d['freeze_failure_direction'])
                t._first_completion=d['first_completion'];t._failure_normal_X=d['failure_normal_X']
            t.face_number=d['edge_patch_id'].copy();t.revision=int(d['revision']);t._consumed=d['consumed'].copy()
            for attr,key in (('_p','patch_center_X'),('_n','patch_normal_X'),('_r','patch_radius_m'),('_t','patch_time_s'),
                             ('_src','patch_source'),('_sheet','patch_chart')):
                setattr(t,attr,list(d[key]))
            offsets=d['offsets'];keys=d['atlas_keys'];values=d['atlas_values']
            t._atlas=[dict(zip(map(int,keys[a:b]),map(float,values[a:b]))) for a,b in zip(offsets[:-1],offsets[1:])]
            for i,c in enumerate(t._p):t._bins.setdefault(tuple(np.floor(c/t.radius).astype(int)),[]).append(i)
            t.lineage=json.loads(str(d['lineage']));t.next_id=int(d['next_id'])
            for key in d.files:
                if key.startswith('mask_'):
                    digest=key[5:];t._saved_kernel_masks[digest]=(d[key],int(d['start_'+digest]))
            t._graph(0.)
        return t
