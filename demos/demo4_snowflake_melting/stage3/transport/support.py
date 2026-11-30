"""Wettable, external residual ice support. All distances are physical metres."""
import json
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components,dijkstra
from scipy.spatial import cKDTree
from scipy.sparse.linalg import spsolve

D4=Path(__file__).resolve().parents[2]
S2=D4/"stage2"
S3=D4/"stage3"

def read(path):
    return json.loads(Path(path).read_text())

def atomic_json(path,obj):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)

def lap(n,i,j,w):
    diag=np.bincount(i,w,minlength=n)+np.bincount(j,w,minlength=n)
    return sparse.coo_matrix((np.r_[diag,-w,-w],(np.r_[np.arange(n),i,j],np.r_[np.arange(n),j,i])),shape=(n,n)).tocsr()

def aggregate_pairs(i,j,weight,n):
    mask=i!=j
    a,b=np.minimum(i[mask],j[mask]),np.maximum(i[mask],j[mask])
    key,ix=np.unique(a.astype("i8")*n+b,return_inverse=True)
    return key//n,key%n,np.bincount(ix,weights=weight[mask])

class Material:
    def __init__(self,spacing):
        with np.load(D4/"cache/cells.npz") as c:
            self.xy,self.tri=c["xy_m"],c["tri_xy"]
            self.extent0=c["top_m"]-c["bottom_m"]
        self.n=n=len(self.xy)
        self.tree=cKDTree(self.xy)
        ei=np.sort(np.vstack([self.tri[:,[0,1]],self.tri[:,[1,2]],self.tri[:,[2,0]]]),axis=1)
        e,count=np.unique(ei,axis=0,return_counts=True)
        self.initial_edge=e
        lengths=np.linalg.norm(self.xy[e[:,0]]-self.xy[e[:,1]],axis=1)
        G=sparse.coo_matrix((np.r_[lengths,lengths],(np.r_[e[:,0],e[:,1]],np.r_[e[:,1],e[:,0]])),shape=(n,n)).tocsr()
        # Deterministic triangular-lattice sampling followed by graph Voronoi. Every
        # seed is a real material node, and route distance must remain inside ice.
        lo,hi=self.xy.min(axis=0),self.xy.max(axis=0)
        seeds=[]
        for row,y in enumerate(np.arange(lo[1],hi[1]+spacing,spacing*np.sqrt(.75))):
            xx=np.arange(lo[0]-spacing+(row%2)*spacing/2,hi[0]+spacing,spacing)
            pts=np.stack([xx,np.full(len(xx),y)],axis=1)
            dist,ids=self.tree.query(pts)
            seeds.extend(ids[dist<=spacing*.65])
        seeds=np.unique(seeds)
        dist,_,src=dijkstra(G,indices=seeds,min_only=True,return_predecessors=True)
        assert np.all(np.isfinite(dist))
        self.seed=seeds;self.base=np.searchsorted(seeds,src)
        self.nb=len(seeds)
        self.geom_time=read(S2/"run/geometry/timeline.json")["states"]
        self.thermal_time=read(S2/"run/thermal/timeline.json")["states"]

class Support:
    def __init__(self,material,index,cfg):
        self.mat=mat=material
        self.cfg=cfg
        path=(D4/index["geometry_file"] if isinstance(index,dict) else S2/"run/geometry"/mat.geom_time[index]["file"])
        with np.load(path) as x:
            v,tri,src=x['vertices_m'],x['triangles'],x['source_node']
        N=len(v)
        conn=sparse.coo_matrix((np.ones(2*len(tri),dtype=bool),(np.r_[tri[:,0],tri[:,1]],np.r_[tri[:,1],tri[:,2]])),shape=(N,N)).tocsr()
        nc,vertex_component=connected_components(conn,directed=False)
        a,b,c=v[tri].transpose(1,0,2)
        cross=np.cross(b-a,c-a)
        comp=vertex_component[tri[:,0]]
        volumes=np.bincount(comp,weights=np.einsum('ij,ij->i',a-v.mean(axis=0),cross)/6,minlength=nc)
        main=int(np.argmax(volumes))
        self.minor_supported=np.zeros(mat.n,dtype=bool)
        self.minor_supported[src[tri[(volumes[comp]>0)&(comp!=main)].ravel()]]=True
        self.main_material=np.zeros(mat.n,dtype=bool)
        self.main_material[src[tri[comp==main].ravel()]]=True
        self.side_surfaces=[self._side(v,tri[comp==main],cross[comp==main],src,sgn) for sgn in [1,-1]]
        self.extra_seam=None
        if cfg.get('native_seam_ports',False):
            faces=tri[comp==main];av=cross[comp==main]
            cut=1e-10*np.linalg.norm(av,axis=1)
            def keys(ff):
                edges=np.sort(np.vstack([ff[:,[0,1]],ff[:,[1,2]],ff[:,[2,0]]]),axis=1)
                return np.unique(edges[:,0].astype('i8')*N+edges[:,1])
            lip=np.intersect1d(keys(faces[av[:,2]>cut]),keys(faces[av[:,2]<-cut]),assume_unique=True)
            e0,e1=lip//N,lip%N
            width=.5*np.linalg.norm(v[e0]-v[e1],axis=1)
            nd=np.r_[src[e0],src[e1]]
            self.extra_seam=(nd,np.r_[width,width],np.vstack([v[e0],v[e1]]))
        self.external_components=int((volumes>0).sum())
        self.closed_cavities=int((volumes<0).sum())
        self.main_solid_share=float(volumes[main]/volumes[volumes>0].sum())

    def _side(self,v,tri,cross,src,sgn):
        m=self.mat; n=m.n
        norm=np.linalg.norm(cross,axis=1)
        # Vertical perimeter contributes one half to each bank and creates only local side-to-side ports.
        wall=np.abs(cross[:,2])<1e-10*np.maximum(norm,1e-30)
        keep=(sgn*cross[:,2]>1e-10*np.maximum(norm,1e-30))|wall
        faces=tri[keep];normal=cross[keep];iswall=wall[keep]
        surf=.5*norm[keep]*np.where(iswall,.5,1.)
        nodes=src[faces]
        def scatter(val):
            return sum(np.bincount(t,val/3,minlength=n) for t in nodes.T)
        area=scatter(surf)
        projection=scatter(np.abs(normal[:,2])*.5)
        rim=scatter(surf*iswall)
        live=area>0
        # Use actual external boundary sample nearest original node in z-envelope. This is
        # also an explicit incidence for the local capillary solver, never an invented contact.
        ids=np.unique(faces);order=np.argsort(sgn*v[ids,2],kind="stable");ids=ids[order]
        vix=np.full(n,-1,np.int32);vix[src[ids]]=ids
        xyz=np.column_stack([m.xy,np.zeros(n)])
        xyz[live]=v[vix[live]]
        # Original-node neighbors actually joined by an edge of this current exposed sheet.
        native=[nodes[:,[0,1]],nodes[:,[1,2]],nodes[:,[2,0]]]
        starts=np.concatenate([p[:,0] for p in native]);ends=np.concatenate([p[:,1] for p in native])
        # Sum physical dual cross-section lengths for hydraulic ports crossing a patch boundary.
        cent=v[faces].mean(axis=1)
        width=np.concatenate([np.linalg.norm((v[faces[:,i]]+v[faces[:,j]])*.5-cent,axis=1) for i,j in [(0,1),(1,2),(2,0)]])
        ei,ej,w=aggregate_pairs(starts,ends,width,n)
        allowed=live[ei]&live[ej]
        ei,ej,w=ei[allowed],ej[allowed],w[allowed]
        same=m.base[ei]==m.base[ej]
        # Split initial control patches when retreat breaks actual material connectivity.
        graph=sparse.coo_matrix((np.ones(same.sum(),bool),(ei[same],ej[same])),shape=(n,n))
        _,groups=connected_components(graph,directed=False)
        lab=np.full(n,-1,dtype="i4")
        _,lab[live]=np.unique(groups[live],return_inverse=True)
        ng=lab.max()+1
        def agg(val):
            return np.bincount(lab[live],weights=val[live],minlength=ng)
        A=agg(area);Ap=agg(projection); B=np.column_stack([agg(x*area)/A for x in xyz.T])
        pi,pj,pw=aggregate_pairs(lab[ei],lab[ej],w,ng)
        dist=np.maximum(np.linalg.norm(B[pi]-B[pj],axis=1),4e-6)
        # True local footprint distance to the external rim, reduced to patch scale afterward.
        # Use original mesh ports classified by current rim wall or projected graph cutoff.
        deg=np.bincount(ei,minlength=n)+np.bincount(ej,minlength=n)
        outer=live&((rim>0)|(deg<5))
        el=np.linalg.norm(xyz[ei]-xyz[ej],axis=1)
        fine=sparse.coo_matrix((np.r_[el,el],(np.r_[ei,ej],np.r_[ej,ei])),shape=(n,n)).tocsr()
        radius=dijkstra(fine,indices=np.flatnonzero(outer),min_only=True)
        radius[~np.isfinite(radius)]=0.
        half=agg(area*radius)/A
        shp=pw/dist
        L=lap(ng,pi,pj,shp)
        ell=self.cfg['curvature_filter_m']
        # Mean height over the physical size of a wet patch; Helmholtz averaging is
        # geodesic and cannot carry curvature across gaps.
        zsm=spsolve(sparse.diags(A/ell**2)+L,(A/ell**2)*B[:,2]*sgn)
        curv=(L@zsm)/A
        rimA=agg(rim)
        return dict(area=area,projection=projection,rim=rim,live=live,point=xyz,label=lab,
                    source_degree=deg,port_i=ei,port_j=ej,graph=fine,ng=ng,A=A,Ap=Ap,
                    center=B,pi=pi,pj=pj,width=pw,dist=dist,shape=shp,halfwidth=half,
                    curvature=curv,rimA=rimA,smooth_z=zsm,sign=sgn,outer=outer)
