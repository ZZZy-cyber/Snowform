"""GPU regression for the direct-bond decision, independent of global component labels."""
from types import SimpleNamespace
import torch
from facet_ligament import release_crossed

def coupon(k):
    dt=torch.float64
    def t(arr):return torch.tensor(arr,device='cuda',dtype=dt)
    eye=torch.eye(3,device='cuda',dtype=dt)
    X=t([[-.00075,0,0],[.00075,0,0]])
    pairs=torch.tensor([[0,1]],device='cuda',dtype=torch.int32)
    rows=[]
    Q=t([[0,-1,0],[1,0,0],[0,0,1]])
    for mode,want in [('open',True),('rotated',True),('closed',False),('sliding',False),('affine',False),
                      ('intact_end',False),('outside_disk',False),('crack_tip',False),('same_side',False)]:
        x=X.clone();x[1,0]+=.0006;F=eye.repeat(2,1,1);done=torch.ones(2,device='cuda',dtype=torch.bool)
        c=t([[0,0,0]]);n=t([[1,0,0]]);r=t([.000825]);owner=torch.tensor([0],device='cuda')
        if mode=='rotated':x=x@Q.T+t([.01,-.02,.003]);F=Q@F
        if mode=='closed':x[1,0]=.0005
        if mode=='sliding':x[1]=X[1]+t([0,.001,0])
        if mode=='affine':F[:,0,0]=1.4
        if mode=='intact_end':done[1]=False
        if mode=='outside_disk':c[0,1]=.001
        if mode=='crack_tip':c[0,1]=r[0]
        if mode=='same_side':c[0,0]=-.001
        cut=torch.zeros(1,device='cuda',dtype=torch.uint8)
        p=SimpleNamespace(k=k,now=.02,e=pairs,short=SimpleNamespace(cut=cut),X=X,begF=eye.repeat(2,1,1),w=.00012,maxhalf=.00075,
              extra=[c,n,r,t([.01]),owner],norm=torch.zeros_like(n),face=torch.zeros_like(n),branch=torch.full_like(owner,-1,dtype=torch.int32),cut_time=t([-1]))
        assert release_crossed(p,done,x,F)==want and bool(cut[0])==want,mode
        if want:
            assert p.branch.item()==0 and p.face.abs().max()==0 and p.cut_time.item()==.02
            assert not release_crossed(p,done,X,eye.repeat(2,1,1)) and cut.item()==1
            assert len(p.extra[0])==1
        rows.append(dict(case=mode,released=bool(cut[0])))
    return rows

