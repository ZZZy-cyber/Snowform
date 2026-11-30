"""Physical reference domain and conservative Gauss quadrature for the material carriers."""
from pathlib import Path
import json,sys
import numpy as np
D=Path(__file__).resolve().parents[1]
CFG=json.loads((D/'config/demo1_natural_snowpack.json').read_text())
def save(name, data):
    (D/name).write_text(json.dumps(data,indent=2,allow_nan=False,default=lambda a:a.tolist())+'\n')
class Field:
    def __init__(self,c=CFG):
        rng=np.random.default_rng(c['seed']); widths=c['target_lengths_m']
        self.L=L=c['width_m']; self.H=c['mean_height_m']
        self.k=[]; self.a=[]; self.phase=[]
        for ell,w in zip(widths,c['band_weights']):
            k=rng.normal(0,1/ell,(80,2))
            magnitude=np.linalg.norm(k,axis=1)
            k=k[(magnitude>1/L)&(2*np.pi/magnitude>=4*c['grid_m'])][:28]
            self.k.extend(k); self.a.extend([w/np.sqrt(len(k))]*len(k)); self.phase.extend(rng.uniform(0,2*np.pi,len(k)))
        self.k=np.array(self.k);self.a=np.array(self.a);self.phase=np.array(self.phase)
        self.mean=self.a@(np.cos(self.phase+self.k.sum(1)*L/2)*np.prod(np.sinc(self.k*L/(2*np.pi)),axis=1))
        axis=np.linspace(0,L,151);xy=np.stack(np.meshgrid(axis,axis,indexing='ij'),-1)
        self.scale=c['max_height_deviation_m']/np.abs(self.raw(xy)).max()
    def raw(self,xy):
        return np.cos(np.asarray(xy)@self.k.T+self.phase)@self.a-self.mean
    def __call__(self,xy):
        return self.H+self.scale*self.raw(xy)
def carriers(field,h=None,order=4):
    h=h or CFG['reference_spacing_m']; n=round(field.L/h); nz=round(field.H/h)
    ids=np.indices((n,n,nz)).reshape(3,-1).T
    ii,jj=np.indices((n,n)).reshape(2,-1);base=h*np.stack((ii,jj),-1)
    q,w=np.polynomial.legendre.leggauss(order);q=(q+1)/2;w=w/2
    m0=np.zeros(len(base));m1=np.zeros_like(base);hsq=np.zeros_like(m0)
    for i,s in enumerate(q):
        for j,t in enumerate(q):
            xy=base+h*np.array([s,t]);H=field(xy);wt=w[i]*w[j]
            m0+=wt*H;m1+=wt*H[:,None]*xy;hsq+=wt*H**2
    col=ids[:,0]*n+ids[:,1];k=ids[:,2]
    X=np.column_stack(((m1/m0[:,None])[col],(k+.5)/nz*(hsq/m0)[col]))
    V=h*h*m0[col]/nz
    half=np.broadcast_to(h/2,X.shape).copy();half[:,2]=hsq[col]/m0[col]/(2*nz)
    return X,V,half,ids


def fixture_pose(field):
    radius=CFG['punch_diameter_m']/2;center=np.repeat(field.L/2,2)
    grid=np.linspace(-radius,radius,151);points=np.stack(np.meshgrid(grid,grid),-1).reshape(-1,2)
    spacing=grid[1]-grid[0];points=points[np.linalg.norm(points,axis=1)<=radius+spacing]
    slope_bound=field.scale*(np.abs(field.a)@np.linalg.norm(field.k,axis=1))
    bottom=field(center+points).max()+slope_bound*spacing+CFG['unloaded_punch_clearance_m']
    return np.r_[center,bottom],radius,.011

def register_fixture(s,field,remote=False):
    import ctypes as ct
    origin,radius,height=fixture_pose(field)
    if remote:origin[2]+=.10
    velocity=np.zeros(3)
    fn=s.dll.sf28_set_punch;fn.argtypes=[ct.c_void_p]*3+[ct.c_double]*3;fn.restype=None
    fn(s.G,origin.ctypes.data,velocity.ctypes.data,radius,height,CFG['base_mu'])
    return origin
