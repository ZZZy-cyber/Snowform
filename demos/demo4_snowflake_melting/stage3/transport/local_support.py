"""Native acceleration of a local induced connected component. Exact SciPy fallback."""
import ctypes
import os
import subprocess
import sys
from pathlib import Path
import numpy as np
from scipy.sparse.csgraph import connected_components
from support import S3

def _load():
    src=Path(__file__).with_suffix('.cpp')
    out=S3/'run/transport/benchmarks/native'
    out.mkdir(exist_ok=True,parents=True)
    lib=out/('support.dylib' if sys.platform=='darwin' else 'support.so')
    if not lib.exists() or lib.stat().st_mtime<src.stat().st_mtime:
        temporary=lib.with_suffix(f'.{os.getpid()}.tmp')
        try:
            subprocess.run(['c++','-std=c++11','-O3','-fPIC','-dynamiclib' if sys.platform=='darwin' else '-shared',
                            str(src),'-o',str(temporary)],check=True,capture_output=True)
            temporary.replace(lib)
        except (OSError,subprocess.SubprocessError):return None
    try:dll=ctypes.CDLL(str(lib))
    except OSError:return None
    ip=np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS');mask=np.ctypeslib.ndpointer(np.uint8,flags='C_CONTIGUOUS')
    fn=dll.local_component;fn.argtypes=[ctypes.c_int,ip,ip,ctypes.c_int,ip,ctypes.c_int,mask]
    fn.restype=ctypes.c_int
    return fn
_native=None

def component(graph,ids,seed):
    global _native
    if _native is None:_native=_load() or False
    if not len(ids):return ids
    if _native and graph.indptr.dtype==np.int32 and graph.indices.dtype==np.int32:
        local=np.ascontiguousarray(ids,dtype=np.int32)
        mask=np.zeros(len(local),'u1')
        _native(graph.shape[0],graph.indptr,graph.indices,int(seed),local,len(local),mask)
        return ids[mask.astype(bool)]
    if seed not in ids:return ids[:0]
    _,lab=connected_components(graph[ids][:,ids],directed=False)
    return ids[lab==lab[np.flatnonzero(ids==seed)[0]]]
