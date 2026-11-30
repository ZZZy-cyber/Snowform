"""GPU-only evolution of the fracture atlas. Host reads scalar launch bounds and writes diagnostics."""
import math
import torch
from device import I,P,Columns,tensor
from resident_layout import build,restore,pack

class ResidentAtlas:
    def __init__(self,k,lay,h,hp,X,half,mass,columns,roof):
        self.k=k;self.h=h;self.hp=hp;self.X=X;self.half=half;self.mass=mass;self.roof=roof
        self.curvature=columns.curvature;self.fullshape=tuple(map(int,lay['counts']))
        self.pitch_value=tuple(map(float,lay['pitch_xy']));self.pitch=tensor(lay['pitch_xy'])
        self.dz_min=float(lay['dz'].min())
        self.halo=math.ceil(max(.005+2*hp,3*h)/min(*self.pitch_value,self.dz_min))+2
        self.known=torch.zeros(len(X),device=X.device,dtype=torch.uint8)
        self.locked=torch.zeros_like(X);self.possible=torch.empty_like(self.known)
        self.resident=None;self.cuts=0;self.changed=False;self.masks=None
        fn=k.dll.ridge_screen_gpu;fn.argtypes=[I,Columns]+[P]*6;fn.restype=I
    def state(self):
        return pack(self.resident)
    def load(self,extra):
        if not extra:return
        self.resident=restore(self,extra);p=self.resident
        done=torch.where(p.first>=0)[0];self.known[p.ids[done]]=1;self.locked[p.ids[done]]=p.locked[done]
        self.masks=p.masks;self.cuts=p.cuts
    def update(self,x,F,H,normal,t,columns):
        done=torch.where(H[:,14]>=1.-8*torch.finfo(x.dtype).eps)[0]
        self.changed=False
        if not len(done):return
        nz=self.fullshape[2];ny=self.fullshape[1]
        xyz=torch.stack((done//(ny*nz),done//nz%ny,done%nz),dim=1)
        lo=xyz.amin(dim=0);hi=xyz.amax(dim=0)+1
        limit=lo.new_tensor(self.fullshape);p=self.resident;halo=self.halo
        if p is None:grow=True
        else:
            start=lo.new_tensor(p.start);end=start+lo.new_tensor(p.shape)
            grow=bool(torch.any(((start!=0)&(lo<start+halo))|((end!=limit)&(hi>end-halo))))
        if grow:
            L=(lo-2*halo).clamp_min(0);R=torch.minimum(hi+2*halo,limit)
            if p is not None:L=torch.minimum(L,start);R=torch.maximum(R,end)
            bounds=[L.tolist(),R.tolist()]
            # The host sees six allocation bounds; all historical IDs, normals,
            # labels, volumes and failed edges are transferred device-to-device.
            self.resident=restore(self,pack(p),bounds) if p is not None else build(self,bounds)
            p=self.resident
        self.k.call('ridge_screen',len(x),columns,F,H,normal.contiguous(),self.known,self.locked,self.possible)
        j=p.ids;changed=p.update(x[j],F[j],H[j,13],H[j,14],normal[j],self.possible[j].bool(),t)
        self.changed=changed or (grow and p.cuts>0)
        if self.changed:self.masks=p.masks;self.cuts=p.cuts

