"""Transfer contact ownership through a common piecewise-affine, isochoric warp.

A split is (postwarp xyz, oriented triangles, original face index, prewarp xyz).
Overlay is evaluated solely on both meshes' common *original* ice face. Vertices
on an original water edge are identified by its endpoint IDs and parameter. A
geometric position alone is never used to weld different walls or liquid sheets.
"""
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

S3=Path(__file__).resolve().parents[1]
TOL=2e-11

def cross(a,b):return a[...,0]*b[...,1]-a[...,1]*b[...,0]

def oriented_volume(v,f,origin):
    total=np.longdouble(0.)
    for start in range(0,len(f),65536):
        a,b,c=(v[f[start:start+65536]]-origin).transpose(1,0,2)
        total+=np.sum(np.einsum('ij,ij->i',a,np.cross(b-a,c-a)),dtype=np.longdouble)/6
    return float(total)

def areas(v,f):
    p=v[f];return .5*np.linalg.norm(np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]),axis=1)

def merge_disjoint(original_v,original_f,splits):
    """Compose disjoint cuts of the same original closed surface, in source ID order."""
    v=np.asarray(original_v);f=np.asarray(original_f,'i4');n=len(v);nf=len(f)
    if not splits:return v,f,np.arange(nf,dtype='i4'),v
    merged=v.copy();claimed=np.zeros(nf,bool);moved=np.zeros(n,bool)
    first=f.copy();extra_faces=[];extra_parent=[];extra_pos=[];extra_ref=[];offset=n
    for part in splits:
        p,g,parent,ref=validate_split(part,nf)
        if len(p)<n or not np.array_equal(ref[:n],v):raise ValueError('parts must retain base vertex identity')
        motion=(p[:n]!=v).any(1);affected=motion[f].any(1)
        if np.any(moved&motion):raise ValueError('overlapping material displacements')
        moved|=motion;merged[motion]=p[:n][motion]
        counts=np.bincount(parent,minlength=nf)
        if np.any(counts==0):raise ValueError('material face removed by split')
        changed=affected|(counts>1)
        if len(g):changed[parent[np.any(g>=n,axis=1)]]=True
        if np.any(claimed&changed):raise ValueError('overlapping material cut domains')
        claimed |= changed
        chosen=np.flatnonzero(changed[parent]);pg=parent[chosen];gg=g[chosen].copy();gg[gg>=n]+=offset-n
        if len(chosen):
            _,idx=np.unique(pg,return_index=True)
            first[pg[idx]]=gg[idx];rest=np.ones(len(pg),bool);rest[idx]=False
            extra_faces.append(gg[rest]);extra_parent.append(pg[rest])
        if len(p)>n:extra_pos.append(p[n:]);extra_ref.append(ref[n:]);offset+=len(p)-n
    post=np.vstack([merged]+extra_pos);pre=np.vstack([v]+extra_ref)
    return post,np.vstack([first]+extra_faces),np.concatenate([np.arange(nf,dtype='i4')]+extra_parent),pre

def validate_split(s,n):
    v,f,parent,pre=s
    v=np.asarray(v);pre=np.asarray(pre);f=np.asarray(f,'i4');parent=np.asarray(parent,'i4')
    if v.shape!=pre.shape or f.ndim!=2 or f.shape[1]!=3 or parent.shape!=(len(f),):raise ValueError('invalid split array dimensions')
    if len(f) and (f.min()<0 or f.max()>=len(v) or parent.min()<0 or parent.max()>=n):raise ValueError('invalid transformed face provenance')
    return v,f,parent,pre

def bary(points,tri):
    u=tri[1]-tri[0];v=tri[2]-tri[0];d=points-tri[0]
    den=cross(u,v)
    if den==0:raise ValueError('degenerate parent chart')
    b=cross(d,v)/den;c=cross(u,d)/den
    return np.column_stack((1.-b-c,b,c))

def clip(subject,triangle):
    p=subject
    orientation=np.sign(cross(triangle[1]-triangle[0],triangle[2]-triangle[0]))
    if not orientation:return np.empty((0,2))
    for a,b in zip(triangle,np.roll(triangle,-1,axis=0)):
        if not len(p):return p
        q=np.roll(p,-1,axis=0)
        dx=cross(b-a,p-a)*orientation;dy=np.roll(dx,-1);out=[]
        # Relative tolerance is used only for an input already on the clipping line.
        eps=4e-15*np.linalg.norm(b-a)*max(np.ptp(subject,axis=0).max(),np.ptp(triangle,axis=0).max())
        dx[np.abs(dx)<eps]=0;dy[np.abs(dy)<eps]=0
        for x,y,s,t in zip(p,q,dx,dy):
            if s>=0:out.append(x)
            if (s<0 and t>0) or (s>0 and t<0):out.append(x+(s/(s-t))*(y-x))
        p=np.array(out,dtype=float).reshape(-1,2)
    return p

def chart(ice_ref):
    n=np.cross(ice_ref[1]-ice_ref[0],ice_ref[2]-ice_ref[0])
    drop=int(np.argmax(abs(n)));keep=np.delete(np.arange(3),drop)
    return keep,ice_ref[0,keep]

def polygon_area(p):
    q=p-p[0];return .5*abs(np.sum(cross(q,np.roll(q,-1,axis=0))))

class VertexBook:
    def __init__(self,v,pre):
        self.v=v;self.pre=pre;self.extra=[];self.pre_extra=[]
        self.edge=defaultdict(list);self.face=defaultdict(list)
    def add(self,p,v):
        idx=len(self.v)+len(self.extra);self.extra.append(v);self.pre_extra.append(p);return idx
    def point(self,face_id,face,b):
        b[np.abs(b)<TOL]=0.;b[np.abs(b-1)<TOL]=1.;b/=b.sum()
        if np.max(b)>1.-TOL:return int(face[np.argmax(b)])
        v=b@self.v[face];p=b@self.pre[face]
        if np.min(b)<TOL:
            ib=np.flatnonzero(b>TOL)
            if len(ib)!=2:raise ValueError('ambiguous contact boundary coordinate')
            u,w=map(int,face[ib]);fraction=float(b[ib[1]]/(b[ib[0]]+b[ib[1]]))
            if u>w:u,w=w,u;fraction=1.-fraction
            key=(u,w);arr=self.edge[key]
            for at,idx in arr:
                if abs(at-fraction)<TOL:return idx
            idx=self.add(p,v);arr.append((fraction,idx));return idx
        for known,idx in self.face[face_id]:
            if np.max(abs(known-b))<TOL:return idx
        idx=self.add(p,v);self.face[face_id].append((b.copy(),idx));return idx
    def all(self):
        if not self.extra:return self.v,self.pre
        return np.vstack([self.v,self.extra]),np.vstack([self.pre,self.pre_extra])

def refine_inserted_edges(v,pre,f,attributes,book):
    # A subdivision along a contact edge must also appear on its adjacent free
    # face. Keep all original boundary points; fan only about a triangle interior.
    segments={}
    for (a,b),items in book.edge.items():
        line=list(dict.fromkeys([a]+[ix for _,ix in sorted(items) if ix not in (a,b)]+[b]))
        for i in range(len(line)):
            for j in range(i+2,len(line)):
                u,w=line[i],line[j];segments[(u,w)]=line[i+1:j];segments[(w,u)]=line[i+1:j][::-1]
    if not segments:return v,pre,f,attributes,0
    base=max(len(v),1);wanted=np.fromiter((u*base+w for u,w in segments),dtype='i8')
    touched=np.zeros(len(f),bool)
    for i in range(3):
        key=f[:,i].astype('i8')*base+f[:,(i+1)%3]
        touched|=np.isin(key,wanted)
    ix=np.flatnonzero(touched);extra=[];owner=[];cent=[];prec=[]
    for j in ix:
        a=f[j];idx=len(v)+len(cent);cent.append(v[a].mean(0));prec.append(pre[a].mean(0))
        boundary=[]
        for u,w in zip(a,np.roll(a,-1)):
            boundary.append(u);boundary.extend(segments.get((int(u),int(w)),()))
        extra.extend((idx,u,w) for u,w in zip(boundary,boundary[1:]+boundary[:1]));owner.extend([j]*len(boundary))
    if not ix.size:return v,pre,f,attributes,0
    selection=np.r_[np.flatnonzero(~touched),owner]
    return np.vstack([v,cent]),np.vstack([pre,prec]),np.vstack([f[~touched],np.asarray(extra,'i4')]),{k:z[selection] for k,z in attributes.items()},len(ix)

def mesh_edges(f):
    e=f[:,[0,1,1,2,2,0]].reshape(-1,2)
    e=np.sort(e,axis=1);edges,k=np.unique(e,axis=0,return_counts=True)
    return edges,edges[k==1]

def graph_distance_to_affine_mesh(point,post,coord,face):
    t=coord[face];lo=t.min(1);hi=t.max(1);tol=4e-12*max(np.ptp(coord,axis=0).max(),1e-9)
    for k in np.flatnonzero(np.all((lo<=point+tol)&(hi>=point-tol),axis=1)):
        try:b=bary(point.reshape(1,2),t[k])[0]
        except ValueError:continue
        if b.min()>=-2e-8:return b@post[face[k]]
    return None

def same_piecewise_surface(p,z,f,q,w,g):
    # Distinct triangle fans can describe the same warped sheet only if their
    # C0 piecewise-affine maps agree at ALL vertices of their planar overlay.
    # Those are original vertices or actual intersections of two boundary edges.
    worst=0.
    for a,b,c,d,e in [(p,z,q,w,g),(q,w,p,z,f)]:
        for at,goal in zip(a,b):
            nearest=int(np.argmin(np.linalg.norm(c-at,axis=1)))
            if np.linalg.norm(c[nearest]-at)<1e-9:
                found=d[nearest]
            else:found=graph_distance_to_affine_mesh(at,d,c,e)
            if found is None:return np.inf
            worst=max(worst,float(np.linalg.norm(found-goal)))
    ef,_=mesh_edges(f);eg,_=mesh_edges(g)
    a=p[ef[:,0],None,:];u=(p[ef[:,1]]-p[ef[:,0]])[:,None,:]
    b=q[eg[:,0]];v=q[eg[:,1]]-b;delta=b-a;den=cross(u,v)
    lengths=np.linalg.norm(u,axis=2)*np.linalg.norm(v,axis=1)
    use=abs(den)>1e-10*lengths
    ta=np.divide(cross(delta,v),den,out=np.full_like(den,-2.),where=use)
    tb=np.divide(cross(delta,u),den,out=np.full_like(den,-2.),where=use)
    # Near-parallel cross products can give valid-looking parameters separated
    # by a nanometre in real space. Resolve these on the actual stored binary
    # rationals, comparing displacements at the SAME geometric location.
    lo1=np.minimum(a,a+u);hi1=np.maximum(a,a+u);lo2=np.minimum(b,b+v);hi2=np.maximum(b,b+v)
    ambiguous=(~use)&np.all((lo1<=hi2)&(lo2<=hi1),axis=2)&(lengths>0)
    # Even if parallel determinants are ill-conditioned, at a true crossing
    # both stations have identical coordinate along the longest edge axis. Two
    # linear vector fields evaluated on the shared scalar interval differ by
    # no more than their endpoint discrepancies. Certify such pairs in bulk.
    ia,ib=np.where(ambiguous)
    if len(ia):
        along=np.argmax(abs(u[ia,0]),axis=1);au=u[ia,0,along];bv=v[ib,along]
        av=a[ia,0,along];bs=b[ib,along];lo=np.maximum(np.minimum(av,av+au),np.minimum(bs,bs+bv))
        hi=np.minimum(np.maximum(av,av+au),np.maximum(bs,bs+bv));regular=(abs(au)>1e-18)&(abs(bv)>1e-18)
        bound=np.zeros(len(ia))
        for X in (lo,hi):
            sa=np.divide(X-av,au,out=np.zeros_like(au),where=regular)
            sb=np.divide(X-bs,bv,out=np.zeros_like(bv),where=regular)
            qa=z[ef[ia,0]]+sa[:,None]*(z[ef[ia,1]]-z[ef[ia,0]])
            qb=w[eg[ib,0]]+sb[:,None]*(w[eg[ib,1]]-w[eg[ib,0]])
            bound=np.maximum(bound,np.linalg.norm(qa-qb,axis=1))
        cert=regular&(bound<1e-13);worst=max(worst,float(np.max(bound[cert],initial=0.)))
        ambiguous[ia[cert],ib[cert]]=False
    from fractions import Fraction as R
    for ia,ib in zip(*np.where(ambiguous)):
        pp=[tuple(R(float(x)) for x in e) for e in (p[ef[ia,0]],p[ef[ia,1]],q[eg[ib,0]],q[eg[ib,1]])]
        sub=lambda x,y:(x[0]-y[0],x[1]-y[1])
        det=lambda x,y:x[0]*y[1]-x[1]*y[0]
        ea,eb=sub(pp[1],pp[0]),sub(pp[3],pp[2]);d=sub(pp[2],pp[0]);D=det(ea,eb)
        if D:
            aa,bb=det(d,eb)/D,det(d,ea)/D
            if 0<=aa<=1 and 0<=bb<=1:ta[ia,ib],tb[ia,ib]=float(aa),float(bb)
    i,j=np.where((ta>=0)&(ta<=1)&(tb>=0)&(tb<=1))
    if len(i):
        one=z[ef[i,0]]+ta[i,j,None]*(z[ef[i,1]]-z[ef[i,0]])
        two=w[eg[j,0]]+tb[i,j,None]*(w[eg[j,1]]-w[eg[j,0]])
        worst=max(worst,float(np.linalg.norm(one-two,axis=1).max()))
    return worst

def perimeter_knots(points,boundary,triangle):
    ids=np.unique(boundary);weights=bary(points[ids],triangle)
    if np.min(weights)<-3e-9 or np.max(np.min(abs(weights),axis=1))>3e-9:return None
    corners=[]
    for j in range(3):
        k=np.argmax(weights[:,j])
        if weights[k,j]<1.-2e-9:return None
        corners.append(ids[k])
    if len(set(corners))<3:return None
    # Traverse boundary connectivity, not nearest-position ordering, to preserve
    # the original identity of two knots arbitrarily close on the same material edge.
    adjacent=defaultdict(list)
    for a,b in boundary:adjacent[a].append(b);adjacent[b].append(a)
    if any(len(a)!=2 for a in adjacent.values()):return None
    first=corners[0];order=[first];prior=None;u=first
    for _ in range(len(ids)):
        nxt=next(k for k in adjacent[u] if k!=prior);prior,u=u,nxt
        if u==first:break
        order.append(u)
    if len(order)!=len(ids) or u!=first:return None
    if order.index(corners[2])<order.index(corners[1]):order=[order[0]]+order[:0:-1]
    order.append(order[0]);j1=order.index(corners[1]);j2=order.index(corners[2])
    return [order[:j1+1],order[j1:j2+1],order[j2:]]

def register_existing(book,u,w,t,k):
    if u==k or w==k:return
    if u>w:u,w=w,u;t=1.-t
    row=book.edge[(int(u),int(w))]
    for old,idx in row:
        if idx==k:return
    row.append((float(t),int(k)))

def canonical_full(book,v,pre,f,rows,iv,iref,it,child,axes,origin,reftriangle):
    w_ids,wf=np.unique(f[rows],return_inverse=True);wf=wf.reshape(-1,3)
    i_ids,ithe=np.unique(it[child],return_inverse=True);ithe=ithe.reshape(-1,3)
    p=(pre[w_ids][:,axes]-origin)*1e6;q=(iref[i_ids][:,axes]-origin)*1e6
    _,ba=mesh_edges(wf);_,bb=mesh_edges(ithe)
    lhs=perimeter_knots(p,ba,reftriangle);rhs=perimeter_knots(q,bb,reftriangle)
    if lhs is None or rhs is None:return None
    physical=same_piecewise_surface(p,v[w_ids]-pre[w_ids],wf,q,iv[i_ids]-iref[i_ids],ithe)
    if physical>1e-12:return None
    remap=np.full(len(i_ids),-1,int)
    for pair,(wk,ik) in enumerate(zip(lhs,rhs)):
        wk=np.array(wk);ik=np.array(ik)
        # Longest original dimension on the material edge supplies its stable parameter.
        start=reftriangle[pair];d=reftriangle[(pair+1)%3]-start;axis=np.argmax(abs(d))
        wp=(p[wk,axis]-start[axis])/d[axis];ip=(q[ik,axis]-start[axis])/d[axis]
        if (np.diff(wp)<-2e-10).any() or (np.diff(ip)<-2e-10).any():return None
        wp=np.maximum.accumulate(wp);ip=np.maximum.accumulate(ip)
        remap[ik[[0,-1]]]=w_ids[wk[[0,-1]]]
        j=k=1;links={0:0,len(ik)-1:len(wk)-1}
        while j<len(wk)-1 and k<len(ik)-1:
            diff=wp[j]-ip[k]
            if abs(diff)<2e-12:
                remap[ik[k]]=w_ids[wk[j]];links[k]=j;j+=1;k+=1
            elif diff<0:j+=1
            else:k+=1
        for k in range(1,len(ik)-1):
            if k in links:continue
            at=int(np.clip(np.searchsorted(wp,ip[k],side='right')-1,0,len(wk)-2))
            lo,hi=wp[at:at+2];t=np.clip((ip[k]-lo)/(hi-lo),0.,1.)
            a,b=w_ids[wk[at]],w_ids[wk[at+1]];A,B=min(a,b),max(a,b)
            fc=float(t if a==A else 1-t)
            # Shared incident water parents see exactly this same edge ID pair.
            # Reuse only corresponding positions on this identified topological segment.
            lookup=book.edge[(int(A),int(B))];existing=next((idx for pos,idx in lookup if abs(pos-fc)<1e-12),None)
            if existing is None:
                existing=book.add(iref[i_ids[ik[k]]],iv[i_ids[ik[k]]]);lookup.append((fc,existing))
            remap[ik[k]]=existing
        inverse={j:k for k,j in links.items()}
        for j in range(1,len(wk)-1):
            if j in inverse:continue
            at=int(np.clip(np.searchsorted(ip,wp[j],side='right')-1,0,len(ik)-2))
            lo,hi=ip[at:at+2];t=np.clip((wp[j]-lo)/(hi-lo),0.,1.)
            register_existing(book,remap[ik[at]],remap[ik[at+1]],t,w_ids[wk[j]])
    for j in np.flatnonzero(remap<0):remap[j]=book.add(iref[i_ids[j]],iv[i_ids[j]])
    sw=np.sum(cross(p[wf[:,1]]-p[wf[:,0]],p[wf[:,2]]-p[wf[:,0]]))
    si=np.sum(cross(q[ithe[:,1]]-q[ithe[:,0]],q[ithe[:,2]]-q[ithe[:,0]]))
    emit=remap[ithe[:,::-1] if si*sw<0 else ithe]
    return emit,physical

def unify_shared_constructions(v,pre,f,attrs,old_surf,initial_count):
    # Only rectify duplicate constructions exposed by the oriented-edge audit.
    # Require the SAME original topological water simplex, coincident preimage
    # AND coincident physical result. Never identify two existing input vertices.
    if not len(f):return f,attrs,0
    edges=f[:,[0,1,1,2,2,0]].reshape(-1,2);a,b=edges.T;n=len(v)
    key=np.minimum(a,b).astype('i8')*n+np.maximum(a,b);sort=np.argsort(key)
    starts=np.r_[0,1+np.flatnonzero(np.diff(key[sort]))];mult=np.diff(np.r_[starts,len(key)])
    bad=np.unique(edges[sort[np.repeat(mult,mult)!=2]])
    if not len(bad):return f,attrs,0
    bad_mask=np.zeros(n,bool);bad_mask[bad]=True
    candidates=np.flatnonzero(bad_mask[f].any(1));ov,ot=old_surf;domains=defaultdict(set)
    eps=3e-16
    for j in candidates:
        old=int(attrs['source'][j]);tri=ot[old];pos=ov[tri]
        for idx in f[j]:
            if not bad_mask[idx]:continue
            x=pre[idx];ds=np.linalg.norm(pos-x,axis=1);c=int(np.argmin(ds))
            if ds[c]<eps:
                domains[idx].add((0,int(tri[c])));continue
            found=False
            for k in range(3):
                u,z=pos[k],pos[(k+1)%3];e=z-u;den=np.dot(e,e)
                if den:
                    t=np.dot(x-u,e)/den
                    if -1e-12<=t<=1+1e-12 and np.linalg.norm(x-(u+t*e))<eps:
                        pair=sorted((int(tri[k]),int(tri[(k+1)%3])))
                        domains[idx].add((1,*pair));found=True
            if not found:domains[idx].add((2,old))
    replace=np.arange(n,dtype='i4')
    pairs=cKDTree(pre[bad]).query_pairs(eps,output_type='ndarray')
    def leader(i):
        while replace[i]!=i:i=replace[i]
        return i
    for i,j in pairs:
        u,z=map(int,bad[[i,j]])
        if np.linalg.norm(v[u]-v[z])>eps or not (domains[u]&domains[z]):continue
        a=leader(u);b=leader(z)
        if a==b or (a<initial_count and b<initial_count):continue
        replace[max(a,b)]=min(a,b)
    touched=np.flatnonzero(replace!=np.arange(n))
    for i in touched:replace[i]=leader(i)
    result=replace[f]
    keep=(result[:,0]!=result[:,1])&(result[:,0]!=result[:,2])&(result[:,1]!=result[:,2])
    return result[keep],{k:z[keep] for k,z in attrs.items()},len(touched)

def map_surface(old_ice,ice_split,split,face_owner,old_surf=None):
    iv,it,ip,iref=ice_split;v,f,parent,pre=split
    n=len(old_ice['triangles']);order=np.argsort(ip,kind='stable');count=np.bincount(ip,minlength=n);start=np.r_[0,np.cumsum(count)]
    inclosed=np.any(face_owner<0);master=face_owner[parent];anchored=master>=0
    owner=np.full(len(f),-1,'i4')
    direct=np.flatnonzero(anchored&(count[np.maximum(master,0)]==1));owner[direct]=order[start[master[direct]]]
    if np.any(anchored&(count[np.maximum(master,0)]==0)):raise ValueError('missing material parent after transformation')
    test=np.flatnonzero(anchored&(count[np.maximum(master,0)]>1))
    book=VertexBook(v,pre);extra=[];ids=[];worig=[];subdiv=np.zeros(len(f),bool);max_sep=0.;max_gap=0.
    cache={};canonical_count=0;canonical_faces=0
    masters=master[test];perm=np.argsort(masters,kind='stable')
    groups=np.split(test[perm],1+np.flatnonzero(np.diff(masters[perm])))
    for rows in groups:
        if len(rows)==0 or len(np.unique(parent[rows]))!=1:continue
        m=master[rows[0]];child=order[start[m]:start[m+1]]
        basis=old_ice['vertices_m'][old_ice['triangles'][m]];axes,origin=chart(basis)
        result=canonical_full(book,v,pre,f,rows,iv,iref,it,child,axes,origin,(basis[:,axes]-origin)*1e6)
        if result is None:continue
        emit,sep=result;max_sep=max(max_sep,sep)
        subdiv[rows]=True;extra.extend(emit);worig.extend([parent[rows[0]]]*len(emit));ids.extend(child)
        canonical_count+=1;canonical_faces+=len(rows)
    for faceid in test[~subdiv[test]]:
        m=master[faceid]
        if m not in cache:
            child=order[start[m]:start[m+1]]
            basis=old_ice['vertices_m'][old_ice['triangles'][m]]
            axes,origin=chart(basis);t=(iref[it[child]][:,:,axes]-origin)*1e6
            cache[m]=(child,axes,origin,t,t.min(1),t.max(1))
        child,axes,origin,all_t,lo,hi=cache[m]
        subject=(pre[f[faceid]][:,axes]-origin)*1e6;subject_area=polygon_area(subject)
        if not subject_area:raise ValueError('zero preimage contact patch')
        eps=1e-11*max(np.ptp(subject,axis=0).max(),1e-5)
        mask=np.all((lo<=subject.max(0)+eps)&(hi>=subject.min(0)-eps),axis=1)
        ic=child[mask];targets=all_t[mask]
        # The common original chart makes even oppositely oriented water and
        # ice triangles comparable when the physical warp creates a sharp fold.
        whole=-1
        for k,t in enumerate(targets):
            try:b=bary(subject,t)
            except ValueError:continue
            if b.min()>=-TOL:
                sep=float(np.linalg.norm(b@(iv[it[ic[k]]]-iref[it[ic[k]]])-(v[f[faceid]]-pre[f[faceid]]),axis=1).max());max_sep=max(max_sep,sep)
                if sep>1e-12:raise ValueError(f'noncoincident mapped ice-contact child, {sep} m')
                whole=ic[k];break
        if whole>=0:owner[faceid]=whole;continue
        subdiv[faceid]=True;pieces=0.;subject_orientation=np.sign(cross(subject[1]-subject[0],subject[2]-subject[0]))
        for k,t in enumerate(targets):
            poly=clip(subject,t)
            if len(poly)<3:continue
            ar=polygon_area(poly)
            if ar<=subject_area*5e-15:continue
            pieces+=ar
            b=bary(poly,subject);ib=bary(poly,t)
            sep=float(np.linalg.norm(ib@(iv[it[ic[k]]]-iref[it[ic[k]]])-b@(v[f[faceid]]-pre[f[faceid]]),axis=1).max());max_sep=max(max_sep,sep)
            if sep>1e-12:raise ValueError(f'noncoincident subdivision, {sep} m')
            nodes=[book.point(faceid,f[faceid],x.copy()) for x in b]
            nodes=[a for a,z in zip(nodes,np.roll(nodes,1)) if a!=z]
            if len(nodes)<3:
                # Floating projection of a common edge can enclose a vanishing
                # polygon when both neighbouring child fans use a different diagonal.
                if ar<=subject_area*5e-11:continue
                raise ValueError(f'positive area lost, water={faceid}, ice={ic[k]}, ratio={ar/subject_area}, nodes={nodes}')
            if np.sign(np.sum(cross(poly-poly[0],np.roll(poly-poly[0],-1,axis=0))))!=subject_orientation:nodes.reverse()
            if len(nodes)==3:tris=[nodes]
            else:
                center=book.point(faceid,f[faceid],np.mean(b,axis=0))
                tris=[[center,a,z] for a,z in zip(nodes,nodes[1:]+nodes[:1])]
            extra.extend(tris);worig.extend([parent[faceid]]*len(tris));ids.extend([ic[k]]*len(tris))
        error=abs(pieces-subject_area)/subject_area;max_gap=max(max_gap,error)
        if error>2e-8:raise ValueError(f'preimage coverage mismatch {error} on original ice {m} and warped water {faceid}')
    keep=np.flatnonzero(~subdiv)
    result=np.vstack([f[keep],np.asarray(extra,'i4').reshape(-1,3)])
    attr=dict(source=np.r_[parent[keep],np.asarray(worig,'i4')],owner=np.r_[owner[keep],np.asarray(ids,'i4')])
    v,pre=book.all();v,pre,result,attr,nedge=refine_inserted_edges(v,pre,result,attr,book)
    rematched=0
    if old_surf is not None and inclosed and len(test):result,attr,rematched=unify_shared_constructions(v,pre,result,attr,old_surf,len(split[0]))
    return v,result,attr,dict(topologically_coincident_reconstructions=rematched,checked_split_chart_faces=int(len(test)),overlaid_faces=int(subdiv.sum()-canonical_faces),
                canonical_full_parents=canonical_count,canonical_replaced_water_children=canonical_faces,
                water_edge_neighbor_refinements=int(nedge),max_chart_area_fraction_error=max_gap,max_shared_surface_gap_m=max_sep)

def watertight(n,f):
    if not len(f):return dict(nonmanifold_edges=0,unmatched_oriented_edges=0)
    edge=f[:,[0,1,1,2,2,0]].reshape(-1,2);a,b=edge.T
    key=np.minimum(a,b).astype('i8')*n+np.maximum(a,b)
    sort=np.argsort(key);starts=np.r_[0,1+np.flatnonzero(np.diff(key[sort]))]
    total=np.diff(np.r_[starts,len(edge)])
    pairs=starts[total==2];s=a[sort]<b[sort]
    return dict(nonmanifold_edges=int((total!=2).sum()),unmatched_oriented_edges=int((s[pairs]==s[pairs+1]).sum()))

def map_interfaces(original_ice,original_water,ice_split,water_split,dry_split=None,material_xy=None):
    ice_split=validate_split(ice_split,len(original_ice['triangles']));iv,it,ip,iref=ice_split
    air0=original_water['water_triangles_air'];contact0=original_water['water_triangles_ice'];n0=len(air0)
    water_split=validate_split(water_split,n0+len(contact0))
    master=np.r_[np.full(n0,-1,'i4'),original_water['contact_ice_face']]
    v,f,attrs,audit=map_surface(original_ice,ice_split,water_split,master,(original_water['water_vertices_m'],np.vstack([air0,contact0])))
    source,owner=attrs['source'],attrs['owner'];air=(source<n0);aw=f[air];cw=f[~air];owner=owner[~air]
    if np.any(owner<0):raise ValueError('wet contact without a new ice owner')
    out=dict(original_water,water_vertices_m=v,water_triangles_air=aw,water_triangles_ice=cw,contact_ice_face=owner)
    for key in ('air_kind','air_source_cell','air_component'):
        if key in original_water:out[key]=original_water[key][source[air]]
    count=np.bincount(owner,minlength=len(it));out['ice_wet']=count>0
    if dry_split is not None and len(dry_split[1]):
        dry_split=validate_split(dry_split,len(original_water['dry_patch_triangles']))
        dv,df,dat,dinfo=map_surface(original_ice,ice_split,dry_split,original_water['dry_patch_source_face'])
        mask=out['ice_wet'][dat['owner']];out.update(dry_patch_vertices_m=dv,dry_patch_triangles=df[mask],
                                                     dry_patch_source_face=dat['owner'][mask])
        audit['dry_patch']=dinfo
    elif len(original_water.get('dry_patch_triangles',[])):
        old=original_water['dry_patch_vertices_m'];tmp=(old,original_water['dry_patch_triangles'],
                np.arange(len(original_water['dry_patch_triangles'])),old)
        if np.any(np.bincount(ip,minlength=len(original_ice['triangles']))[original_water['dry_patch_source_face']]!=1):
            raise ValueError('split partial-dry ice face requires its actual transformed dry patch')
        # In the unsplit region IDs can still be permuted by the caller.
        out['dry_patch_source_face']=np.argsort(ip,kind='stable')[np.r_[0,np.cumsum(np.bincount(ip,minlength=len(original_ice['triangles'])))][original_water['dry_patch_source_face']]]
    ice=dict(original_ice,vertices_m=iv,triangles=it,surface_cell=original_ice['surface_cell'][ip],air_pocket_id=original_ice['air_pocket_id'][ip])
    orig=original_ice['vertices_m'];src=original_ice['source_node'];nold=len(orig)
    # New material points carry the nearest material-chart source using the
    # same rule as Stage 2 subcell reconstruction. Preserve untouched IDs.
    ice['source_node']=np.empty(len(iv),'i4')
    stable=min(nold,len(iv))
    if not np.array_equal(iref[:stable],orig[:stable]):stable=0
    ice['source_node'][:stable]=src[:stable]
    if len(iref)>stable:
        baseline=S3.parent/'cache/cells.npz'
        if material_xy is None:
            with np.load(baseline) as q:material_xy=q['xy_m']
        ice['source_node'][stable:]=cKDTree(material_xy).query(iref[stable:,:2])[1]
        # If the transformer permuted surviving original vertices, restore their
        # recorded source identity as well (including the tangent-lip duplicates).
        if stable==0:
            dist,nearest=cKDTree(orig).query(iref)
            exact=dist==0;ice['source_node'][exact]=src[nearest[exact]]
    getA=areas(iv,it);act=np.bincount(owner,areas(v,cw),minlength=len(it))
    dry=np.zeros(len(it))
    if 'dry_patch_source_face' in out:dry=np.bincount(out['dry_patch_source_face'],areas(out['dry_patch_vertices_m'],out['dry_patch_triangles']),minlength=len(it))
    wet=out['ice_wet'];err=abs((act+dry-getA)[wet]);max_area_err=float(err.max(initial=0.))
    if max_area_err>max(2e-22,getA.max(initial=0.)*3e-7):raise ValueError(f'incomplete ice/water or dry coverage {max_area_err} m2')
    origin=iv.mean(axis=0) if len(iv) else np.zeros(3);wv0,wf0,_,_=water_split
    before=oriented_volume(wv0,wf0,origin);after=oriented_volume(v,np.vstack([aw,cw]),origin)
    if abs(after-before)>max(1e-23,abs(before)*1e-9):raise ValueError('contact overlay changed water volume')
    boundary=watertight(len(v),np.vstack([aw,cw]))
    if sum(boundary.values()):
        import os
        if os.environ.get('SNOWFORM_CONTACT_DEBUG'):
            allf=np.vstack([aw,cw]);allp=np.r_[source[air],source[~air]];edge=allf[:,[0,1,1,2,2,0]].reshape(-1,2)
            key=np.minimum(edge[:,0],edge[:,1]).astype('i8')*len(v)+np.maximum(edge[:,0],edge[:,1])
            seq=np.argsort(key);beg=np.r_[0,1+np.flatnonzero(np.diff(key[seq]))];cnt=np.diff(np.r_[beg,len(edge)])
            which=np.repeat(cnt,cnt)!=2;at=seq[which]
            np.savez_compressed(os.environ['SNOWFORM_CONTACT_DEBUG'],edges=edge[at],tri=allf[at//3],coords=v[edge[at]],source=allp[at//3],multiplicity=np.repeat(cnt,cnt)[which],audit=str(audit))
        raise ValueError(f'water fan is not closed/consistently oriented: {boundary}')
    audit.update(boundary)
    audit.update(max_wet_and_dry_coverage_error_m2=max_area_err,old_mapped_water_volume_m3=before,
                 new_water_volume_m3=after,overlay_volume_error_m3=after-before,original_wet_faces=len(contact0),result_wet_faces=len(cw))
    return ice,out,audit

if __name__=='__main__':
    import argparse,json
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split-dir',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--index',type=int,default=360)
    a=parser.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    def load(fn):
        with np.load(fn) as f:return dict(f)
    ice=load(S3/f'run/coherent_ice/frames/ice_{a.index:04d}.npz')
    w=load(S3/f'run/coherent_interface/frames/interface_{a.index:04d}.npz')
    parts=[]
    for name in ('ice','water','partial_dry_ice'):
        raw=load(a.split_dir/(name+'.npz'));parts.append(tuple(raw[k] for k in ('v','f','parent','pre')))
    ice,water,report=map_interfaces(ice,w,*parts)
    np.savez_compressed(a.out/f'ice_{a.index:04d}.npz',**ice)
    np.savez_compressed(a.out/f'interface_{a.index:04d}.npz',**water)
    (a.out/'ownership.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)
