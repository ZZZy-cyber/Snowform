"""Finite-facet clearance to the frozen solid, in metres."""
import ctypes,hashlib,os,subprocess,sys,tempfile
from pathlib import Path
import numpy as np


def library():
    src=Path(__file__).with_name('clearance.cpp')
    trans=src.parents[1]/'feedback/trace.cpp'
    suffix=hashlib.sha256(src.read_bytes()+trans.read_bytes()).hexdigest()[:16]
    lib=Path(tempfile.gettempdir())/('d4-solid-gap-'+suffix+('.dylib' if sys.platform=='darwin' else '.so'))
    if not lib.exists():
        tmp=lib.with_suffix('.'+str(os.getpid())+'.tmp')
        subprocess.run(['c++','-O3','-std=c++17','-fPIC','-dynamiclib' if sys.platform=='darwin' else '-shared',str(src),'-o',str(tmp)],check=True)
        tmp.replace(lib)
    return ctypes.CDLL(str(lib))


def clearance(iv,it,q,cap=12e-6):
    fn=library().fixed_clearance
    F=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS');I=np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS')
    fn.argtypes=[F,I,ctypes.c_int,F,ctypes.c_int,ctypes.c_double,F];fn.restype=None
    out=np.empty(len(q))
    fn(np.ascontiguousarray(iv,'f8'),np.ascontiguousarray(it,'i4'),len(it),np.ascontiguousarray(q,'f8'),len(q),cap,out)
    return out


class Sweep:
    def __init__(self,v,f):
        lib=library();F=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
        I=np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS');B=np.ctypeslib.ndpointer(np.uint8,flags='C_CONTIGUOUS')
        self.v=np.ascontiguousarray(v,'f8');self.f=np.ascontiguousarray(f,'i4')
        make=lib.collider_tree;make.argtypes=[F,I,ctypes.c_int];make.restype=ctypes.c_void_p
        self.ptr=make(self.v,self.f,len(f));self.query=lib.swept_contact
        self.query.argtypes=[ctypes.c_void_p,F,F,ctypes.c_int,B];self.query.restype=None
        self.self_query=lib.swept_liquid
        self.self_query.argtypes=[ctypes.c_void_p,F,I,ctypes.c_int,ctypes.c_double,B];self.self_query.restype=None
        self.drop=lib.collider_drop;self.drop.argtypes=[ctypes.c_void_p];self.drop.restype=None
    def __call__(self,first,last):
        b=np.zeros(len(last),'u1')
        if len(b):self.query(self.ptr,np.ascontiguousarray(first,'f8'),np.ascontiguousarray(last,'f8'),len(b),b)
        return b.astype(bool)
    def liquid_crossings(self,updated,faces,reach):
        hit=np.zeros(len(faces),'u1')
        if len(hit):self.self_query(self.ptr,np.ascontiguousarray(updated,'f8'),np.ascontiguousarray(faces,'i4'),len(faces),reach,hit)
        return hit.astype(bool)
    def __del__(self):
        if hasattr(self,'ptr') and self.ptr:self.drop(self.ptr)
