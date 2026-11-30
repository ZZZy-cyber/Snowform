"""A local volume-funded wrap on real wetted prism walls between the two film banks."""
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components


def keys(a,b,n):
    return np.minimum(a,b).astype('i8')*n+np.maximum(a,b)


def arch_volume(xy,z_top,z_bottom,edge):
    z=z_top[:,None]*(1+COS)/2+z_bottom[:,None]*(1-COS)/2
    a,b=edge.T
    p=xy[a,:-1];q=xy[a,1:];r=xy[b,:-1];t=xy[b,1:]
    def signed(d,e):
        return .5*(d[:,:,0]*e[:,:,1]-d[:,:,1]*e[:,:,0])
    v1=signed(q-p,r-p)*(z[a,:-1]+z[a,1:]+z[b,:-1])/3
    v2=signed(q-r,t-r)*(z[b,:-1]+z[a,1:]+z[b,1:])/3
    return (v1+v2).sum(axis=1)


COS=np.cos(np.linspace(0,np.pi,7));SIN=np.sin(np.linspace(0,np.pi,7))


class Rim:
    def __init__(self,up,down,v,t,owner):
        self.skip=[None,None];self.count=0;self.volume=0.;self.max_width=0.
        _,xid=np.unique(np.ascontiguousarray(v[:,:2]).view('V16').ravel(),return_inverse=True)
        nx=xid.max()+1
        he=up.rim;le=down.rim
        hu=xid[up.ids[he]];ld=xid[down.ids[le]]
        ku=keys(*hu.T,nx);kd=keys(*ld.T,nx)
        # Keep a unique outer edge on either side; extra coincident folds are
        # left in the two-bank model, not bridged by an invented side wall.
        u,ui,uc=np.unique(ku,return_index=True,return_counts=True)
        l,li,lc=np.unique(kd,return_index=True,return_counts=True)
        K,iu,il=np.intersect1d(u[uc==1],l[lc==1],return_indices=True)
        A=he[ui[uc==1][iu]];B=le[li[lc==1][il]].copy()
        swap=xid[up.ids[A[:,0]]]!=xid[down.ids[B[:,0]]];B[swap]=B[swap,::-1]
        it=xid[t];lo,hi=it.min(1),it.max(1)
        is_wall=((it[:,0]==it[:,1])|(it[:,1]==it[:,2])|(it[:,2]==it[:,0]))&(lo!=hi)
        wallix=np.flatnonzero(is_wall);kw=lo[is_wall].astype('i8')*nx+hi[is_wall]
        p=v[t[is_wall]];wall_area=.5*np.linalg.norm(np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]),axis=1)
        _,ww=np.unique(kw,return_inverse=True);unique=np.unique(kw)
        aw=np.bincount(ww,weights=wall_area)
        lookup=np.searchsorted(unique,K);lookup=np.minimum(lookup,len(unique)-1)
        haswall=unique[lookup]==K
        dxy=up.xy[A[:,1]]-up.xy[A[:,0]]
        length=np.linalg.norm(dxy,axis=1)
        height=up.p[A,2]-down.p[B,2]
        projected=height.mean(1)*length
        # Suppress collars around exact taper tips or enclosed inner walls.
        good=haswall&(height.min(1)>0.2e-6)&(length>1.0e-6)
        good &= abs(aw[lookup]-projected)<2e-5*np.maximum(projected,1e-22)
        good &= np.min(np.minimum(up.h[A],down.h[B]),axis=1)>0.2e-6
        if not good.any():return
        A,B,K,dxy,length,height=A[good],B[good],K[good],dxy[good],length[good],height[good]
        # Remove non-simple projected junctions; this is a two-sided outer rim.
        unique_xy, gids=np.unique(xid[up.ids[A]],return_inverse=True)
        eg=gids.reshape(-1,2)
        degree=np.bincount(eg.ravel(),minlength=len(unique_xy))
        keep=(degree[eg]<=2).all(1)
        A,B,K,dxy,length=A[keep],B[keep],K[keep],dxy[keep],length[keep]
        if not len(A):return
        xyids,gids=np.unique(xid[up.ids[A]],return_inverse=True)
        edge=gids.reshape(-1,2);nv=len(xyids)
        uvid=np.zeros(nv,'i4');dvid=uvid.copy()
        uvid[edge]=A;dvid[edge]=B
        norms=np.zeros((nv,2))
        outward=np.column_stack([dxy[:,1],-dxy[:,0]])/length[:,None]
        np.add.at(norms,edge[:,0],outward);np.add.at(norms,edge[:,1],outward)
        norms/=np.maximum(np.linalg.norm(norms,axis=1),1e-15)[:,None]
        perimeter=np.bincount(edge.ravel(),weights=np.repeat(length/2,2),minlength=nv)
        minedge=np.full(nv,np.inf);np.minimum.at(minedge,edge.ravel(),np.repeat(length,2))
        budget=up.h[uvid]*up.area[uvid]+down.h[dvid]*down.area[dvid]
        zhi=up.p[uvid,2];zlo=down.p[dvid,2]
        H=zhi-zlo+up.h[uvid]+down.h[dvid]
        # Half-ellipse skirt on a strongly wetting rim; stop before a quarter
        # of an adjacent edge and pay from the two adjacent material banks.
        width=np.minimum.reduce([.6*np.minimum(up.h[uvid],down.h[dvid]),.20*minedge,
                                 .22*budget/np.maximum(perimeter*H,1e-30)])
        xy=up.xy[uvid,None,:]+SIN[None,:,None]*width[:,None,None]*norms[:,None,:]
        zhigh=zhi+up.h[uvid];zlow=zlo-down.h[dvid]
        v0=arch_volume(xy,zhi,zlo,edge);v1=arch_volume(xy,zhigh,zlow,edge)
        graph=sparse.coo_matrix((np.ones(len(edge),bool),(edge[:,0],edge[:,1])),shape=(nv,nv))
        ng,grp=connected_components(graph,directed=False)
        zero=np.bincount(grp[edge[:,0]],weights=v0,minlength=ng)
        full=np.bincount(grp[edge[:,0]],weights=v1,minlength=ng)
        spend=np.bincount(grp,weights=budget,minlength=ng)
        k=(spend-zero)/(spend+full-zero)
        if np.any((k<=0)|(k>1.000001)):
            raise ValueError('unfunded/wrongly oriented rim')
        for side,ids in [(up,uvid),(down,dvid)]:
            side.h[ids]*=k[grp];side.pool_depth[ids]*=k[grp];side.film_depth[ids]*=k[grp]
        self.volume=float(np.sum(zero+k*(full-zero)))
        self.max_width=float(width.max());self.count=len(A)
        self.skip=[keys(*A.T,len(up.p)),keys(*B.T,len(down.p))]
        self.edges=edge;self.uvid=uvid;self.dvid=dvid;self.xy=xy;self.xyids=xyids
        self.wall=wallix[np.isin(kw,K)]
        self.xid=xid;self.v=v;self.t=t;self.owner=owner
        self.edge_owner=up.rim_owner[ui[uc==1][iu]][good][keep]
        self.group_count=ng

    def emit(self,out,up,down):
        if not self.count:return
        a,b=self.edges.T;n=len(self.uvid)
        ut=up.outer_id[self.uvid];db=down.outer_id[self.dvid]
        hi=up.p[self.uvid,2]+up.effective_h[self.uvid]
        lo=down.p[self.dvid,2]-down.effective_h[self.dvid]
        z=hi[:,None]*(1+COS)/2+lo[:,None]*(1-COS)/2
        pts=np.dstack([self.xy,z])
        ring=np.column_stack([ut,out.verts(pts[:,1:-1].reshape(-1,3)).reshape(n,-1),db])
        owner=self.owner[self.edge_owner]
        kapp=(up.pool_depth[self.uvid]+down.pool_depth[self.dvid])>(up.film_depth[self.uvid]+down.film_depth[self.dvid])
        kt=np.where(kapp[a]|kapp[b],2,1)
        for i in range(ring.shape[1]-1):
            A,B,C,D=ring[a,i],ring[a,i+1],ring[b,i],ring[b,i+1]
            out.faces(np.column_stack([A,B,C]),owner,kt)
            out.faces(np.column_stack([C,B,D]),owner,kt)
        wf=self.t[self.wall]
        m=np.full(len(self.v),-1,dtype='i4')
        m[up.ids[self.uvid]]=up.inner_id[self.uvid]
        m[down.ids[self.dvid]]=down.inner_id[self.dvid]
        used=np.unique(wf);extra=used[m[used]<0];m[extra]=out.verts(self.v[extra])
        out.faces(m[wf][:,::-1],None,None,self.wall)
        degree=np.bincount(self.edges.ravel(),minlength=n)
        ends=np.flatnonzero(degree==1)
        if not len(ends):return
        edgeid=np.empty(n,'i4');edgeid[a]=np.arange(len(a));edgeid[b]=np.arange(len(b))
        is_start=np.zeros(n,bool);is_start[a]=True
        # Terminal cross-sections include every existing native vertical-wall
        # vertex, so an unwrapped adjacent edge has precisely the same seam.
        xy=self.xid[used]
        order=np.argsort(xy);sorted_xy=xy[order]
        for j in ends:
            ix=order[np.searchsorted(sorted_xy,self.xyids[j],'left'):np.searchsorted(sorted_xy,self.xyids[j],'right')]
            old=used[ix];lo0=down.p[self.dvid[j],2];hi0=up.p[self.uvid[j],2]
            old=old[(self.v[old,2]>=lo0-1e-15)&(self.v[old,2]<=hi0+1e-15)]
            orderz=np.argsort(self.v[old,2]);old=old[orderz]
            loop=np.r_[ring[j],m[old]]
            polypts=np.vstack([pts[j],self.v[old]])
            if is_start[j]:loop=loop[::-1]
            center=out.verts(polypts.mean(0)[None,:])[0]
            out.faces(np.column_stack([loop,np.roll(loop,-1),np.full(len(loop),center)]),
                      owner[edgeid[j]],kt[edgeid[j]])
