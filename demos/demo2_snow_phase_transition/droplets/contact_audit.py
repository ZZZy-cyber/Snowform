"""Intersect every lower drop triangle with the uppermost film/ice/bed triangles in XY."""
from surfaces import *
import ctypes,sys,shutil,subprocess
from measure import write_csv
libname='contact.dylib' if sys.platform=='darwin' else 'contact.so'
def kernel():
    dll=OUT/'cache'/libname;source=SRC/'contact.cpp'
    if not dll.exists() or dll.stat().st_mtime<source.stat().st_mtime:
        subprocess.run(['c++','-O3','-std=c++17','-shared','-fPIC',str(source),'-o',str(dll)],check=True)
    fun=ctypes.CDLL(str(dll)).contact_gap;dbl=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS');ints=np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS')
    fun.argtypes=[dbl,ctypes.c_int,ctypes.c_double,ctypes.c_double,dbl,ints,ctypes.c_int];fun.restype=ctypes.c_double;return fun
def mdd(path):
    with path.open('rb') as fp:n,v=struct.unpack('>ii',fp.read(8))
    return np.memmap(path,dtype='>f4',mode='r',offset=8+4*n,shape=(n,v,3))
def main():
    t=np.genfromtxt(OUT/'metrics/geometry_frames.csv',names=True,delimiter=',')
    g=OUT/'geometry';top=dict(np.load(g/'shell_topology.npz'));axis=top['axis'];used=top['used'];surf=Surface(dict(np.load(g/'terrain.npz')))
    a=mdd(g/'drop.mdd');w=mdd(g/'water.mdd');fun=kernel()
    seg=a.shape[1]//2;tr=np.ascontiguousarray(top['drop_faces'][:len(top['drop_faces'])//2],dtype='i4');rows=[]
    for r in t:
        f=int(r['frame']);d=CFG['drops'][int(r['drop_index'])-1];dt=r['physical_s']-d['impact_s']
        if r['drop_kg']<1e-15:continue
        surface=surf.base.copy();surface[used]=w[f-1,:len(used),2]
        lower=np.ascontiguousarray(a[f-1,seg:],dtype=float);gap=fun(surface,len(axis),axis[0],axis[1]-axis[0],lower,tr,len(tr))
        rows.append(dict(frame=f,physical_s=r['physical_s'],drop=int(r['drop_index']),relative_s=dt,exact_triangle_min_gap_m=gap))
    write_csv(OUT/'metrics/exact_drop_clearance.csv',rows)
    at=[x['exact_triangle_min_gap_m'] for x in rows if x['relative_s']>=-1e-9];print('contact gap range, metres',min(at),max(at))
if __name__=='__main__':main()
