import ctypes as ct
import numpy as np
import torch
from device import I,D,P,Grid

class Pose(ct.Structure):
    _fields_=[(s,D*3) for s in ('center','velocity','omega')]+[('rotation',D*9)]

def configure(k):
    for name,sig in dict(contacts=[I,Grid]+[P]*8+[D,Pose,P,P],
                         keys=[I,P,P,P],project=[I,Grid,D,D]+[P]*7+[I,P],contact_diag=[I,P,P],wall_stencil=[I,Grid]+[P]*7,wall_sweep=[I,P,D,D]+[P]*9).items():
        f=getattr(k.dll,name+'_gpu');f.argtypes=sig;f.restype=I
    k.dll.row_size.restype=I

class Contacts:
    def __init__(self,k,n,sdf):
        self.k=k;configure(k);self.rows=torch.empty((2*n,k.dll.row_size()),device='cuda',dtype=torch.uint8)
        self.count=torch.zeros(1,device='cuda',dtype=torch.int32)
        self.sdf=torch.from_numpy(sdf['sdf']).cuda().contiguous()
        self.dims=(I*3)(*self.sdf.shape);self.origin=(D*3)(*sdf['origin']);self.pitch=float(sdf['pitch'])

    def solve(self,g,dt,x,F,half,grid,pose,slots=None,iterations=12,pairs=None,cache_stencil=True):
        k=self.k;self.count.zero_()
        c,R,v,w=pose;body=Pose((D*3)(*c),(D*3)(*v),(D*3)(*w),(D*9)(*R.ravel()))
        k.call('contacts',len(x),g,x,F,half,slots,grid,self.sdf,self.dims,self.origin,self.pitch,body,self.rows,self.count)
        num=self.count.item()
        work=torch.zeros(4,dtype=torch.float64,device='cuda')
        diag=torch.empty((num,10),dtype=torch.float64,device='cuda')
        if num:
            keys=torch.empty(num,dtype=torch.int64,device='cuda')
            cells=torch.empty(num,dtype=torch.int32,device='cuda')
            k.call('keys',num,self.rows,keys,cells)
            order=torch.argsort(keys);unique,counts=torch.unique_consecutive(cells[order],return_counts=True)
            ptr=torch.cat([counts.new_zeros(1),counts.cumsum(0)]).int()
            sort=order.int()
            if cache_stencil:
                idx=torch.empty((num,27),device='cuda',dtype=torch.int32)
                coeff=torch.empty((num,27),device='cuda',dtype=torch.float64);inv=torch.empty_like(coeff)
                k.call('wall_stencil',num,g,x,slots,self.rows,grid,idx,coeff,inv)
                ix=unique//(g.dim[1]*g.dim[2]);iy=unique//g.dim[2]%g.dim[1];iz=unique%g.dim[2]
                cc=((ix%3)*3+iy%3)*3+iz%3
                ranks=torch.argsort(cc,stable=True).int()
                count=torch.bincount(cc.long(),minlength=27)
                start=torch.cat((count.new_zeros(1),count.cumsum(0))).int().cpu().numpy()
        def walls(it):
            if not num:return
            timing=pairs is not None and pairs.timings is not None
            if timing:
                a=torch.cuda.Event(enable_timing=True);a.record()
            if cache_stencil:
                k.call('wall_sweep',it,start.ctypes.data,dt,.35,ranks,ptr,sort,idx,coeff,inv,self.rows,grid,work)
            else:k.call('project',len(unique),g,dt,.35,unique,ptr,sort,x,slots,self.rows,grid,it,work)
            if timing:
                b=torch.cuda.Event(enable_timing=True);b.record();pairs.timings.setdefault('wall_projection',[]).append((a,b))
        if pairs is None or not any(pairs.groups):
            walls(iterations)
        else:
            for _ in range(iterations):
                pairs.project(0,dt);walls(1);pairs.project(1,dt)
        if num:k.call('contact_diag',num,self.rows,diag)
        return diag,work

