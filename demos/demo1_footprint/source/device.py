"""Device ABI for the existing double-precision MPM formulas."""
import ctypes as ct
import os
import subprocess
from pathlib import Path
import numpy as np
import torch

SRC=Path(__file__).resolve().parent

class Grid(ct.Structure):
    _fields_=[('lo',ct.c_int*3),('dim',ct.c_int*3),('h',ct.c_double)]

class Columns(ct.Structure):
    _fields_=[('nx',ct.c_int),('ny',ct.c_int),('nz',ct.c_int),
              ('hx',ct.c_double),('hy',ct.c_double),('curvature',ct.c_double)]+[
              (s,ct.c_void_p) for s in ('xy','dz','vol','roof','broken','occluded')]+[
              ('nb',ct.c_int),('no',ct.c_int),('component',ct.c_void_p)]

P=ct.c_void_p
I=ct.c_int
D=ct.c_double
def tensor(a):
    return torch.as_tensor(np.ascontiguousarray(a),device='cuda')

class Kernels:
    def __init__(self,build):
        self.dll=ct.CDLL(str(Path(build).resolve()/'snow_cuda.so'))
        for nm,args in {'trial':[I]+[P]*5,'damage':[I]+[P]*5,'p2g':[I,Grid]+[P]*4+[D]+[P]*5,
                        'grid':[I,D,P],'g2p':[I,Grid,D]+[P]*7,'drive':[I,Columns]+[P]*4,'drive_paths':[I,Columns]+[P]*4+[D],'drive_tile':[I,Columns]+[P]*4+[D]}.items():
            fn=getattr(self.dll,nm+'_gpu');fn.argtypes=args;fn.restype=I
    def call(self,name,*args):
        if torch.cuda.current_stream()!=torch.cuda.default_stream():
            raise ValueError('The ctypes ABI submits work to the default CUDA stream')
        status=getattr(self.dll,name+'_gpu')(*[a.data_ptr() if isinstance(a,torch.Tensor) else a for a in args])
        if status:raise RuntimeError(f'{name} CUDA launch error {status}')
    def first_error(self,n):
        return torch.full((1,),n,dtype=torch.int32,device='cuda')
    def bounds(self,x,h):
        lo=torch.floor(x.amin(dim=0)/h-.5).int().cpu().tolist()
        hi=torch.floor(x.amax(dim=0)/h-.5).int().cpu().tolist()
        dims=[b-a+3 for a,b in zip(lo,hi)]
        return Grid((I*3)(*lo),(I*3)(*dims),h)
    def columns(self,layout,field,broken=(),occluded=(),component=None):
        shape=tuple(map(int,layout['counts']));curv=field.scale*(abs(field.a)@np.sum(field.k**2,axis=1))
        roof=np.concatenate([field(x) for x in np.array_split(layout['xy'],max(1,len(layout['xy'])//4096))])
        arrays=[tensor(layout['xy']),tensor(layout['dz']),tensor(layout['volume']),tensor(roof),
                tensor(np.asarray(broken,dtype='int64')),tensor(np.asarray(occluded,dtype='int64'))]
        if component is not None:component=tensor(np.asarray(component,dtype='int32'))
        col=Columns(*shape,*layout['pitch_xy'],curv,*[a.data_ptr() for a in arrays],len(broken),len(occluded),component.data_ptr() if component is not None else None)
        return col, (arrays,component)


def compile_at(directory):
    from device_sources import generate
    target=Path(directory).resolve();target.mkdir(parents=True,exist_ok=True);generate(target)
    subprocess.run([os.environ.get('NVCC', 'nvcc'),'-std=c++17','-O3','-arch=' + os.environ.get('CUDA_ARCH', 'sm_120'),'-lineinfo',
                    '-Xcompiler=-fPIC','--shared','-I',str(target),str(SRC/'kernels.cu'),'-o',str(target/'snow_cuda.so')],check=True)

