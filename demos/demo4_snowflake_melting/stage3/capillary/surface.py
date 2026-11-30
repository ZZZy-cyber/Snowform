"""Conservative liquid graphs on actual exposed ice triangles and pinned Young-energy banks."""
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import dijkstra,connected_components
from scipy.spatial import cKDTree
from scipy.optimize import minimize_scalar
from axisymmetric import GAMMA,THETA,RHO


def edge_table(f,n):
    e=np.vstack((f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]))
    a,b=e.T.astype('i8')
    return e,np.minimum(a,b)*n+np.maximum(a,b)


def top_and_bottom(v,t):
    # Upper / lower visible material envelopes. An enclosed air cavity never
    # becomes a wettable sheet merely because it has an outward-facing normal.
    _,xi=np.unique(np.ascontiguousarray(v[:,:2]).view('V16').ravel(),return_inverse=True)
    p=v[t]
    twice=np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0])[:,2]
    visible=np.flatnonzero(twice!=0)
    planar=np.sort(xi[t[visible]],axis=1)
    z=p[visible,:,2].mean(axis=1)
    order=np.lexsort((z,planar[:,2],planar[:,1],planar[:,0]))
    keys=planar[order]
    begin=np.r_[0,1+np.flatnonzero(np.any(keys[1:]!=keys[:-1],axis=1))]
    end=np.r_[begin[1:]-1,len(keys)-1]
    lower,upper=visible[order[begin]],visible[order[end]]
    valid=(twice[lower]<0)&(twice[upper]>0)&(end>begin)
    return upper[valid],lower[valid]


class Layer:
    def __init__(self,v,t,source,faces,sign):
        self.faces=faces;self.sign=sign
        ids,inv=np.unique(t[faces],return_inverse=True)
        self.ids=ids;self.p=v[ids];self.tri=inv.reshape(-1,3).astype('i4')
        self.source=source[ids]
        self.tree=cKDTree(self.p)
        self.node_tree=None
        f=self.tri; p=self.p[f]
        self.xy=self.p[:,:2];self.z=self.p[:,2]*sign
        self.A=np.abs(np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0])[:,2])/2
        self.area=np.bincount(f.ravel(),weights=np.repeat(self.A/3,3),minlength=len(ids))
        self.h=np.zeros(len(ids))
        self.pool_depth=np.zeros(len(ids))
        self.pool_label=np.full(len(ids),-1,dtype='i4')
        self.film_depth=np.zeros(len(ids))
        ei,key=edge_table(f,len(ids))
        _,first,count=np.unique(key,return_index=True,return_counts=True)
        ed=ei[first]
        self.rim=ei[first[count==1]]
        self.rim_owner=faces[first[count==1]%len(f)]
        length=np.linalg.norm(self.p[ed[:,1]]-self.p[ed[:,0]],axis=1)
        self.graph=sparse.coo_matrix((np.r_[length,length],(ed.T.flatten(),ed[:,::-1].T.flatten())),
                                     shape=(len(ids),len(ids))).tocsr()
        self.distance_to_rim=dijkstra(self.graph,indices=np.unique(self.rim),min_only=True,directed=False)
        self.distance_to_rim[~np.isfinite(self.distance_to_rim)]=0
        # Incidence for local energy evaluation, independent of tessellation order.
        self.inc=sparse.coo_matrix((np.ones(f.size,bool),(f.ravel(),np.repeat(np.arange(len(f)),3))),
                                    shape=(len(ids),len(f))).tocsr()

    def put_film(self,src,xyz,volume,N):
        mass=np.bincount(src,weights=volume,minlength=N)
        areas=np.bincount(self.source,weights=self.area,minlength=N)
        available=areas>0
        by=np.divide(mass,areas,out=np.zeros_like(mass),where=available)
        nodal=by[self.source]*self.area
        absent=~available[src]
        if np.any(absent):
            recv=self.tree.query(xyz[absent])[1]
            np.add.at(nodal,recv,volume[absent])
        # Positive consistent-P1 redistribution on the native sheet. The
        # column sum is the corresponding lumped area, so no water is lost.
        f=self.tri
        for _ in range(3):
            h=nodal/self.area
            a=self.A[:,None]/12*(h[f]+np.sum(h[f],axis=1)[:,None])
            nodal=np.bincount(f.ravel(),weights=a.ravel(),minlength=len(self.p))
        self.h=nodal/self.area
        self.film_depth=self.h.copy()
        return float(volume[absent].sum())

    def add_bank(self,xyz,V,uid,src_nodes=None,src_vol=None):
        if V<=0:return None
        seed=self.tree.query(xyz)[1]
        th=np.tan(THETA/2)
        a=(6*V/(np.pi*th*(3+th**2)))**(1/3)
        # Contact line can move only within the actual source catchment plus
        # one hydraulically resolved patch width, never to a remote arm.
        rmin=max(a*.38,13e-6);rmax=max(rmin*1.4,1.23*a)
        handle=np.zeros(len(self.p),bool)
        if src_nodes is not None and len(src_nodes):
            handle=np.isin(self.source,src_nodes)
            if np.any(handle):
                to_src=dijkstra(self.graph,directed=False,indices=np.flatnonzero(handle),min_only=True,limit=64e-6)
            else:to_src=None
        else:to_src=None
        full=dijkstra(self.graph,directed=False,indices=seed,limit=rmax*1.01)
        near=np.flatnonzero(np.isfinite(full))
        dist=full[near]
        part=np.unique(self.inc[near].indices)
        nodes,inv=np.unique(self.tri[part],return_inverse=True)
        ft=inv.reshape(-1,3)
        loc=np.searchsorted(nodes,near)
        p=self.p[nodes].copy()
        z=self.z[nodes];base=self.h[nodes]
        d2=full[nodes]**2
        offsets=(self.xy[nodes]-self.xy[seed])/max(a,10e-6)
        fit=np.column_stack([np.ones(len(p)),offsets])
        w=1/(1+np.minimum(full[nodes]/max(a,10e-6),8)**2)
        plane=fit@np.linalg.lstsq(fit*w[:,None],z*w,rcond=None)[0]
        tangent_distance2=np.sum((self.xy[nodes]-self.xy[seed])**2,axis=1)+(plane-plane[loc[np.argmin(dist)]])**2
        d2=np.maximum(tangent_distance2,np.square(full[nodes]/1.31))
        if to_src is not None:d2=np.where(np.isfinite(to_src[nodes]),d2,np.inf)
        free_edge=self.distance_to_rim[nodes]
        edge_window=np.minimum(1,free_edge/max(12e-6,min(a*.27,46e-6)))
        edge_window=edge_window*edge_window*(3-2*edge_window)
        # Zero macroscopic water thickness at a free termination prevents a
        # vertical artificial curtain; the strongly wet precursor is separate.
        A=self.area[nodes]
        def shape(rad):
            reach=np.maximum(0,1-d2/(rad*rad))
            # A pressure paraboloid in the local tangent frame; in its
            # interior the free interface does not inherit basal ice grooves.
            good=(reach>0)&(edge_window>0)
            if not np.any(good):
                nearpoint=np.argmin(d2);good[nearpoint]=True;edge_window[nearpoint]=1.
            profile=np.where(good,edge_window,0.)
            relief=(plane-z-base)-np.where(np.isfinite(d2),d2,0)*np.tan(THETA)/(2*rad)
            # The outer contact line tapers on the resolved footprint. The
            # interior has constant leading-order Laplace pressure.
            w=np.clip(reach*4,0,1);w=w*w*(3-2*w)
            profile*=w
            if not np.any(profile>0):profile[np.argmin(d2)]=1
            value=V/np.dot(A,profile)+np.max(np.abs(relief))+1e-12
            lo,hi=-np.max(np.abs(relief))-1e-12,value
            for _ in range(26):
                amp=(lo+hi)*.5
                if A@np.maximum(0,profile*(amp+relief))<V:lo=amp
                else:hi=amp
            extra=np.maximum(0,profile*((lo+hi)*.5+relief))
            extra*=V/np.dot(A,extra)
            return extra
        def energy(rad,ret=False):
            q=shape(rad); h=base+q
            points=p.copy();points[:,2]=self.sign*(z+h)
            fac=points[ft]; inc=np.linalg.norm(np.cross(fac[:,1]-fac[:,0],fac[:,2]-fac[:,0]),axis=1)/2
            wet=np.any(h[ft]>0,axis=1)
            orig=p[ft]; origA=np.linalg.norm(np.cross(orig[:,1]-orig[:,0],orig[:,2]-orig[:,0]),axis=1)*.5
            E=GAMMA*np.sum(inc[wet]-np.cos(THETA)*origA[wet])+RHO*9.81*np.sum(A*q*(p[:,2]+self.sign*(base+.5*q)))
            if ret:return q,E
            return E/(GAMMA*max(a,1e-6)**2)
        optimum=minimize_scalar(energy,bounds=(rmin,rmax),method='bounded',
                                options={'maxiter':14,'xatol':max(.4e-6,a*.015)})
        q,E=energy(optimum.x,True)
        # The source control puts exactly the same bank volume back on its
        # transported facets. Compare both alternatives on the union of the
        # changed triangles, including lateral free faces and gravitational
        # potential, before moving mass towards a pressure well.
        cf=np.zeros(len(self.p));cf[nodes]=q
        source_cost=None;fit_cost=None;kept=True
        if src_nodes is not None and src_vol is not None and src_vol.sum()>0:
            N=int(max(self.source.max(),src_nodes.max()))+1
            av=np.bincount(self.source,weights=self.area,minlength=N)
            vv=np.bincount(src_nodes,weights=src_vol,minlength=N)
            dens=np.divide(vv,av,out=np.zeros(N),where=av>0)
            competitor=dens[self.source]
            integrated=float(competitor@self.area)
            if integrated>0:
                competitor*=V/integrated
                changed=np.flatnonzero((competitor!=0)|(cf!=0))
                tri_idx=np.unique(self.inc[changed].indices)
                f=self.tri[tri_idx]
                pp=self.p[f]
                xyarea=self.A[tri_idx]
                baseline_A=np.linalg.norm(np.cross(pp[:,1]-pp[:,0],pp[:,2]-pp[:,0]),axis=1)/2
                rim=self.rim[np.any((cf[self.rim]+competitor[self.rim])>0,axis=1)]
                lengths=np.linalg.norm(self.xy[rim[:,1]]-self.xy[rim[:,0]],axis=1)
                def physical_energy(delta):
                    hh=self.h+delta;newp=pp.copy()
                    newp[:,:,2]+=self.sign*hh[f]
                    area=np.linalg.norm(np.cross(newp[:,1]-newp[:,0],newp[:,2]-newp[:,0]),axis=1)/2
                    wet=np.any(hh[f]>0,axis=1)
                    young=GAMMA*((area[wet]-np.cos(THETA)*baseline_A[wet]).sum()+
                                 np.dot(lengths,hh[rim].mean(1)))
                    aa=pp[:,:,2];bb=newp[:,:,2]
                    z2=lambda z:(np.square(z.sum(1))+np.square(z).sum(1))/12
                    grav=RHO*9.80665*.5*self.sign*np.sum(xyarea*(z2(bb)-z2(aa)))
                    return float(young+grav)
                source_cost=physical_energy(competitor);fit_cost=physical_energy(cf)
                if source_cost<fit_cost:
                    self.h+=competitor;self.film_depth+=competitor
                    return dict(bank_id=int(uid),side=self.sign,target_volume_m3=V,mesh_column_volume_m3=float(competitor@self.area),
                                source_retained=True,resolved_attached=False,center_m=self.p[seed].tolist(),
                                original_source_energy_J=source_cost,trial_energy_J=fit_cost,peak_depth_m=float(competitor.max()),
                                fitted_radius_m=float(optimum.x),aspect_ratio=0.,support_vertices=int((competitor>0).sum()))
        self.h[nodes]+=q;self.pool_depth[nodes]+=q
        apex=int(np.argmax(q))
        new=q>0
        aspect=float(q[apex]/max(optimum.x,1e-15))
        above_background=bool(q[apex]>base[apex])
        resolved=bool(above_background and aspect>=.5*np.tan(THETA/2))
        if not resolved:
            self.pool_depth[nodes]-=q
            self.film_depth[nodes]+=q
        self.pool_label[nodes[new]]=uid
        return dict(bank_id=int(uid),side=self.sign,target_volume_m3=V,mesh_column_volume_m3=float(A@q),
            center_m=self.p[seed].tolist(),fitted_radius_m=float(optimum.x),
            equivalent_flat_radius_m=float(a),peak_depth_m=float(q.max()),
            wet_area_m2=float(A[new].sum()),local_young_plus_gravity_J=float(E),
            source_retained=False,original_source_energy_J=source_cost,trial_energy_J=fit_cost,
            resolved_attached=resolved,peak_over_prior_film=float(q[apex]/max(base[apex],1e-10)),
            aspect_ratio=aspect,support_vertices=int(new.sum()),upper_bound_active=bool(optimum.x>rmax*.95))
