"""Vectorized visibility tests on measured secondary disks, in reference coordinates."""
import torch
from resident_fracture import pairs_key,dot

def extra_pairs(p,start,end,batch=64):
    centers,normals,radii=p.extra[:3];visible=[];chords=[]
    for lo in range(start,end,batch):
        c=centers[lo:min(end,lo+batch)];n=normals[lo:lo+len(c)];r=radii[lo:lo+len(c)]
        # The same ball and signed-side tolerance as the scalar physical predicate.
        broad=float(r.max())+.005000000001
        row,ids=p.ball(c,broad)
        dx=p.X[ids]-c[row]
        keep=dx.square().sum(1)<=(r[row]+.005000000001).square()
        row=row[keep];ids=ids[keep];dx=dx[keep]
        d=dot(dx,n[row])
        tol=32*torch.finfo(d.dtype).eps*torch.maximum(c.abs().amax(1),r.clamp_min(1.e-12))
        d=torch.where(d.abs()<=tol[row],0.,d)
        neg=torch.where(d<0)[0];pos=torch.where(d>=0)[0]
        l=torch.bincount(row[neg],minlength=len(c));h=torch.bincount(row[pos],minlength=len(c))
        prod=l*h;face=torch.arange(len(c),device=d.device).repeat_interleave(prod)
        offset=torch.arange(len(face),device=d.device)-(prod.cumsum(0)-prod)[face]
        i=neg[(l.cumsum(0)-l)[face]+offset//h[face]]
        j=pos[(h.cumsum(0)-h)[face]+offset%h[face]]
        a,b=ids[i],ids[j];ab=p.X[b]-p.X[a]
        use=(ab.square().sum(1)<=.005**2)&((p.first[a]>=0)|(p.first[b]>=0))
        i,j,a,b,face,ab=i[use],j[use],a[use],b[use],face[use],ab[use]
        # Use the reference registry's endpoint ordering even on near-tangent hits.
        swap=a>b;low=torch.minimum(a,b);high=torch.maximum(a,b)
        dl=torch.where(swap,d[j],d[i]);dh=torch.where(swap,d[i],d[j])
        q=p.X[low]+(dl/(dl-dh))[:,None]*(p.X[high]-p.X[low])
        hit=(q-c[face]).square().sum(1)<=(r[face]+tol[face]).square()
        low=low[hit];high=high[hit];face=face[hit]
        key=pairs_key(low,high,p.n)
        visible.append(key)
        owner=(p.X[low]-c[face]).norm(dim=1)<=r[face]+.003+1.e-15
        chords.append(key[owner])
    empty=p.ids[:0]
    return (torch.unique(torch.cat(visible)),torch.unique(torch.cat(chords))) if visible else (empty,empty)

