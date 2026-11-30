"""Evaluate the existing crack-opening tests in batches within one frozen update."""
import torch
from resident_fracture import dot, sat, unit

def fit_sides(p,x,q,n,labs,ends,reference):
    # Retain original row order and exact matrix sizes; only batch equal-sized fits.
    row,nb=p.ball(q,p.radius)
    count=len(q)
    estimates=x.new_zeros((2*count,3));errors=x.new_zeros(2*count)
    valid=torch.zeros(2*count,device=x.device,dtype=torch.bool)
    uncertain=valid.clone()
    groups=[];points=[]
    for side in (0,1):
        keep=labs[nb]==labs[ends[row,side]]
        groups.append(row[keep]+side*count);points.append(nb[keep])
    group=torch.cat(groups);points=torch.cat(points)
    sizes=torch.bincount(group,minlength=2*count)
    starts=sizes.cumsum(0)-sizes
    for size in torch.unique(sizes[sizes>=4]).tolist():
        g=torch.where(sizes==size)[0];r=g%count
        ids=points[starts[g,None]+torch.arange(size,device=x.device)]
        u=(p.X[ids]-q[r,None,:])/p.radius
        w=(1.-u.square().sum(-1)).square()
        M=torch.cat((torch.ones_like(u[:,:,:1]),u),dim=2);W=w.sqrt().unsqueeze(2)
        mw=M*W
        sv=torch.linalg.svdvals(mw)
        eps=torch.finfo(x.dtype).eps
        tol=eps*max(size,4)*sv[:,0]
        # Only use well-conditioned fits in the batched decision. Keep the
        # original single-query calculation for rank-deficient and marginal fits.
        use=sv[:,-1]>torch.maximum(tol,sv[:,0]*1e-5)
        uncertain[g[~use]]=True
        g,r,mw,M,W,w,ids=[a[use] for a in (g,r,mw,M,W,w,ids)]
        if not len(g):continue
        A=torch.linalg.lstsq(mw,x[ids]*W,driver='gels').solution
        leverage=torch.linalg.pinv(mw.transpose(1,2)@mw)[:,0,0]
        res=((x[ids]-M@A)*n[r,None,:]).sum(-1)
        err=(torch.sum(w*res.square(),dim=1)/max(1,size-4)*leverage).sqrt()
        estimates[g]=A[:,0,:];errors[g]=err;valid[g]=True
        uncertain[g]|=~torch.isfinite(err)
    jump=dot(estimates[count:]-estimates[:count],n)
    threshold=p.w+torch.hypot(errors[:count],errors[count:])
    ans=valid[:count]&valid[count:]&(jump>threshold)
    # Roundoff guard is used only to dispatch to the unmodified scalar rule.
    scale=x.abs().max().clamp_min(p.radius)
    amb=(uncertain[:count]|uncertain[count:]|((jump-threshold).abs()<=1e-9*scale))
    amb&=(sizes[:count]>=4)&(sizes[count:]>=4)
    for i in torch.where(amb)[0].unbind():
        ans[i]=reference(p,x,q[i],n[i],labs,ends[i])
    return ans

def rings(p,x,F,q,n,labs,ends):
    # Use 2R-wide material-space bins. A face within R must lie in one of
    # the 27 adjacent bins. No estimate of the current displacement is used.
    cut=torch.where(p.short.cut!=0)[0]
    result=torch.zeros(len(q),dtype=torch.bool,device=q.device)
    if not len(cut):return result
    cell=2*p.radius
    xyz=(p.face[cut]/cell).floor().long()
    lower=xyz.amin(0);size=xyz.amax(0)-lower+1
    def key(v):return (v[...,0]*size[1]+v[...,1])*size[2]+v[...,2]
    keys,order=torch.sort(key(xyz-lower))
    cut=cut[order]
    offset=torch.arange(-1,2,device=q.device)
    offsets=torch.cartesian_prod(offset,offset,offset)
    eye=torch.eye(3,device=x.device,dtype=x.dtype)
    for start in range(0,len(q),12):
        point=q[start:start+12];direction=n[start:start+12];lab=labs[ends[start:start+12]]
        boxes=(point/cell).floor().long()[:,None,:]-lower+offsets
        inside=((boxes>=0)&(boxes<size)).all(2)
        queries,off=inside.nonzero(as_tuple=True)
        requested=key(boxes[queries,off])
        left=torch.searchsorted(keys,requested)
        counts=torch.searchsorted(keys,requested,right=True)-left
        bins=torch.repeat_interleave(torch.arange(len(left),device=q.device),counts)
        if not len(bins):continue
        cursor=counts.cumsum(0)-counts
        ids=cut[left[bins]+torch.arange(len(bins),device=q.device)-cursor[bins]]
        row=queries[bins]
        d=p.face[ids]-point[row]
        mask=(d.square().sum(1)<=p.radius**2)&(dot(d,direction[row]).abs()<=p.hp)
        ids,row=ids[mask],row[mask]
        ea,eb=p.e[ids].long().T;la,lb=lab[row].T
        mask=(((labs[ea]==la)&(labs[eb]==lb))|((labs[ea]==lb)&(labs[eb]==la)))
        mask&=dot(p.norm[ids],direction[row]).abs()>3**-.5
        ids,row=ids[mask],row[mask]
        live=p.branch[ids]>=0
        unresolved=~live
        unique,inv=torch.unique(ids[unresolved],return_inverse=True)
        if len(unique):
            gap,_=sat(p.e[unique],x,F,p.half)
            live[unresolved]=gap[inv]>p.w
        ids,row=ids[live],row[live]
        counts=torch.bincount(row,minlength=len(point)).tolist()
        for i,count in enumerate(counts):
            if count<3:continue
            idx=ids[row==i].sort().values
            d=p.face[idx]-point[i]
            ni=direction[i]
            e1=unit(torch.linalg.cross(eye[ni.abs().argmin()],ni))
            e2=torch.linalg.cross(ni,e1)
            phi=torch.atan2(d@e2,d@e1).sort().values
            result[start+i]=torch.diff(torch.cat((phi,phi[:1]+2*torch.pi))).max()<torch.pi-1e-7
    return result

def evaluate(p,x,F,q,spatial,ref,labs,ends,fallback):
    ans=fit_sides(p,x,q,spatial,labs,ends,fallback)
    ii=torch.where(~ans)[0]
    if len(ii):ans[ii]=rings(p,x,F,q[ii],ref[ii],labs,ends[ii])
    return ans

