"""Device-only load-bearing domains, material geodesics, and one-sided crack witnesses."""
import os
import torch
from resident_fracture import unit,dot,mv,sat

def load_domains(p,done,x):
    root=p.short.roots(done)
    healthy=torch.where(~done)[0]
    size=torch.bincount(root[healthy].long(),minlength=p.n)
    bulk=torch.where(size>=4)[0]
    if len(bulk)<2:return None
    for k in bulk.unbind():
        pts=p.X[healthy[root[healthy]==k]]
        if torch.linalg.matrix_rank(pts-pts[0])<3:size[k]=0
    bulk=torch.where(size>=4)[0]
    if len(bulk)<2:return None
    anchor=size[root.long()]>=4
    anchor&=~done
    # Healthy anchors all have zero distance. Edges between two anchors can
    # never improve a positive-weight shortest path. Retain every other edge.
    a,b=p.e.T
    keep=(p.short.cut==0)&~(anchor[a.long()]&anchor[b.long()])
    a,b=p.e[keep].long().T;length=(x[a]-x[b]).norm(dim=1)
    idx=torch.arange(p.n,device=x.device);dist=torch.where(anchor,0.,torch.inf).to(x.dtype)
    src=torch.where(anchor,idx,p.n)
    for _ in range(p.n):
        da=dist[b]+length;db=dist[a]+length
        ds=dist.clone()
        ds.scatter_reduce_(0,a,da,'amin');ds.scatter_reduce_(0,b,db,'amin')
        dest=torch.where(ds==dist,src,p.n)
        dest.scatter_reduce_(0,a,torch.where(da==ds[a],src[b],p.n),'amin')
        dest.scatter_reduce_(0,b,torch.where(db==ds[b],src[a],p.n),'amin')
        same=torch.equal(ds,dist) and torch.equal(dest,src)
        dist,src=ds,dest
        if same:break
    else:raise ArithmeticError('Material geodesic failed to converge')
    valid=src<p.n;src=src.clamp_max(p.n-1)
    return dist,src,valid,root[src]

def one_sided(p,x,q,n,labs,ends):
    _,nb=p.ball(q[None],p.radius)
    pos=p.X[nb]-q
    estimates=[];errors=[]
    for end in ends:
        use=labs[nb]==labs[end]
        if torch.count_nonzero(use)<4:return q.new_tensor(False,dtype=torch.bool)
        u=pos[use]/p.radius;w=(1-u.square().sum(1)).square()
        M=torch.cat((torch.ones_like(u[:,:1]),u),dim=1);W=w.sqrt()[:,None]
        mw=M*W
        if torch.linalg.matrix_rank(mw)<4:return q.new_tensor(False,dtype=torch.bool)
        A=torch.linalg.lstsq(mw,x[nb[use]]*W,driver='gels').solution
        leverage=torch.linalg.pinv(mw.T@mw)[0,0]
        res=dot(x[nb[use]]-M@A,n)
        errors.append((torch.sum(w*res.square())/max(1,len(w)-4)*leverage).sqrt())
        estimates.append(A[0])
    return dot(estimates[1]-estimates[0],n)>p.w+torch.hypot(*errors)

def surrounded(p,x,F,q,n,labs,ends):
    ids=torch.where(p.short.cut.bool())[0]
    a,b=p.e[ids].long().T
    pair=labs[ends].sort().values
    ok=((labs[a]==pair[0])&(labs[b]==pair[1]))|((labs[a]==pair[1])&(labs[b]==pair[0]))
    ok&=(p.face[ids]-q).square().sum(1)<=p.radius**2
    ok&=dot(p.norm[ids],n).abs()>3**-.5
    ids=ids[ok]
    if len(ids)<3:return False
    gap,_=sat(p.e[ids],x,F,p.half)
    dv=p.face[ids[(p.branch[ids]>=0)|(gap>p.w)]]-q
    dv=dv[dot(dv,n).abs()<=p.hp]
    if len(dv)<3:return False
    basis=torch.eye(3,device=x.device,dtype=x.dtype)[n.abs().argmin()]
    e1=unit(torch.linalg.cross(basis,n));e2=torch.linalg.cross(n,e1)
    phi=torch.atan2(dv@e2,dv@e1).sort().values
    return torch.diff(torch.cat((phi,phi[:1]+2*torch.pi))).max()<torch.pi-1.e-7

def crossings(p,done,x,F,a,b):
    result=torch.zeros_like(a,dtype=torch.bool);point=(p.X[a]+p.X[b])*.5;normal=torch.zeros_like(point)
    domains=load_domains(p,done,x)
    if domains is None:return result,point,normal
    ds,src,ok,labs=domains
    sel=torch.where(ok[a]&ok[b]&(labs[a]!=labs[b]))[0]
    if not len(sel):return result,point,normal
    aa,bb=a[sel],b[sel];sa,sb=src[aa],src[bb]
    length=(x[bb]-x[aa]).norm(dim=1);dv=p.X[bb]-p.X[aa]
    frac=((length+ds[bb]-ds[aa])/(2*length)).clamp(0,1)
    q=p.X[aa]+frac[:,None]*dv
    anchors,inv=torch.unique(torch.cat((sa,sb)),return_inverse=True)
    ix=torch.full((p.n,),-1,device=x.device,dtype=torch.int64)
    ix[anchors]=torch.arange(len(anchors),device=x.device)
    ma,mb=p.e.T
    live=(p.short.cut==0)&~done[ma.long()]&~done[mb.long()]&((ix[ma.long()]>=0)|(ix[mb.long()]>=0))
    ma,mb=p.e[live].long().T;U=p.X[mb]-p.X[ma];V=x[mb]-x[ma]
    def gather(A,B):
        out=x.new_zeros((len(anchors),3,3));prod=A[:,:,None]*B[:,None,:]
        for ends in (ma,mb):
            j=ix[ends];use=j>=0;out.index_add_(0,j[use],prod[use])
        return out
    cov=gather(U,U);inv_cov=torch.linalg.pinv(cov,hermitian=True,rtol=1.e-15)
    tangent=gather(V,U)@inv_cov+F[anchors]@(torch.eye(3,device=x.device,dtype=x.dtype)-cov@inv_cov)
    ia,ib=inv.chunk(2)
    ref=unit(p.X[sb]-p.X[sa])
    def solve(s):return torch.linalg.solve(F[s].transpose(1,2),ref.unsqueeze(-1)).squeeze(-1)
    spatial=unit(solve(sa)+solve(sb))
    ta=x[sa]+mv(tangent[ia],q-p.X[sa]);tb=x[sb]+mv(tangent[ib],q-p.X[sb])
    gap=dot(tb-ta,spatial)
    reach=torch.maximum((q-p.X[sa]).norm(dim=1),(q-p.X[sb]).norm(dim=1))
    jump=x[bb]-x[aa];local=dot(jump,spatial)-dot(dv,ref)
    excess=dot(jump-mv((tangent[ia]+tangent[ib])*.5,dv),spatial)
    take=(excess>torch.finfo(x.dtype).eps*128*p.hp)&(gap>p.w)&((reach<=p.radius+p.hp)|(local>p.w))
    oriented=dot(ref,dv)>0
    if os.getenv('SNOWFORM_BATCH_WITNESSES')=='1':
        from resident_witness import evaluate
        pending=torch.where(~take&oriented)[0]
        if len(pending):
            ends=torch.stack((aa[pending],bb[pending]),dim=1)
            take[pending]=evaluate(p,x,F,q[pending],spatial[pending],ref[pending],labs,ends,one_sided)
    else:
        for j in torch.where(~take)[0].unbind():
            ends=torch.stack((aa[j],bb[j]))
            take[j]=one_sided(p,x,q[j],spatial[j],labs,ends)
            if not take[j]:take[j]=surrounded(p,x,F,q[j],ref[j],labs,ends)
    take&=oriented
    result[sel]=take;point[sel]=q;normal[sel]=ref
    return result,point,normal

