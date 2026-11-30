"""Synchronize a short mechanical bond with measured opening across an existing secondary fracture."""
import torch
from device import I,P,D

def remember(p,ids):
    if not len(ids):return
    old=getattr(p,'open_bonds',ids[:0])
    p.open_bonds=torch.cat((old,ids))
    if not hasattr(p,'_open_mask'):
        p._open_mask=torch.zeros_like(p.short.cut,dtype=torch.bool)
        p._open_mask[old]=True
    p._open_mask[ids]=True

def certify_existing(p,done,x,F):
    # Older checkpoints carry the physical facets and irreversible bond state.
    # Re-evaluate unresolved lips whenever materials open, including after a restart.
    if not hasattr(p,'_open_mask'):
        p._open_mask=torch.zeros_like(p.short.cut,dtype=torch.bool)
        if hasattr(p,'open_bonds'):p._open_mask[p.open_bonds]=True
    a,b=p.e.T
    candidates=torch.where((p.short.cut!=0)&~p._open_mask&done[a.long()]&done[b.long()])[0]
    if not len(candidates):return
    valid=torch.zeros(len(candidates),dtype=torch.uint8,device=x.device)
    fn=p.k.dll.certify_lips_gpu;fn.argtypes=[I]+[P]*14+[D,P];fn.restype=I
    p.k.call('certify_lips',len(candidates),p.e,candidates,p.X,x,F,p.begF,p.branch,p.face_no,
             p.extra[0],p.extra[2],p.centers,p.radii,p.norm,p.face,p.w,valid)
    remember(p,candidates[valid.bool()])

def release_crossed(p,done,x,F):
    centers,normals,radii,_,_=p.extra
    if not len(centers):return False
    a,b=p.e.T
    ids=torch.where((p.short.cut==0)&done[a.long()]&done[b.long()])[0]
    if not len(ids):return False
    cached=getattr(p,'_facet_bins',None)
    if cached is None or cached[0]!=len(centers):
        cell=p.maxhalf+float(radii.max())
        bins=(centers/cell).floor().long()
        lo=bins.amin(0);bins-=lo;shape=bins.amax(0)+1
        keys,order=((bins[:,0]*shape[1]+bins[:,1])*shape[2]+bins[:,2]).sort(stable=True)
        cached=p._facet_bins=(len(centers),cell,lo,shape,keys,order)
    nf,cell,lo,shape,keys,order=cached
    fn=p.k.dll.crossed_ligament_gpu
    fn.argtypes=[I]+[P]*11+[I,P,P,D,D,P,P,P];fn.restype=I
    owner=torch.empty_like(ids);pt=x.new_empty((len(ids),3));normal=torch.empty_like(pt)
    p.k.call('crossed_ligament',len(ids),p.e,ids,p.X,x,F,p.begF,centers,normals,radii,keys,order,nf,lo,shape,cell,p.w,owner,pt,normal)
    accepted=torch.where(owner>=0)[0]
    if not len(accepted):return False
    cut=ids[accepted]
    p.short.cut[cut]=1;p.norm[cut]=normal[accepted];p.face[cut]=pt[accepted]
    p.branch[cut]=owner[accepted].to(p.branch);p.cut_time[cut]=p.now
    # This is a kinematically verified pair on an existing patch. Keep it
    # distinct from generic component labels and from instantaneous contact.
    remember(p,cut)
    return True

