"""Conservative material-space enthalpy melt experiment, with a finite mixed bath."""
import argparse,ctypes as ct,json,subprocess
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes
from embreex.rtcore_scene import EmbreeScene
from embreex.mesh_construction import TriangleMesh
from specimen import volume
SRC=Path(__file__).resolve().parent
from configuration import ROOT,OUT
def melt(dx,folder,orientation,water_kg=.19**2*.12*998):
    folder.mkdir(exist_ok=True,parents=True)
    lib=folder/'heat.dylib'
    subprocess.run(['c++','-std=c++17','-O3','-shared','-fPIC',str(SRC/'heat_kernel.cpp'),'-o',str(lib)],check=True)
    op=ct.CDLL(str(lib)).advance
    ptr=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    op.argtypes=[ct.c_int,ct.c_double,ct.c_double,ct.c_int,ct.c_double]+[ptr]*7
    op.restype=None
    sample=np.load(OUT/'specimen.npz')
    scene=EmbreeScene();mesh=TriangleMesh(scene,sample['vertices'].astype('f'),sample['faces'].astype('i'))
    k=int(np.ceil((np.max(abs(sample["vertices"]))+dx)/dx));axis=np.arange(-k,k+1)*dx;n=len(axis)
    X,Y,Z=np.meshgrid(axis,axis,axis,indexing='ij')
    fraction=np.zeros_like(Z)
    for i in range(4):
        for j in range(4):
            x,y=np.meshgrid(axis+(i-1.5)*dx/4,axis+(j-1.5)*dx/4,indexing='ij')
            rays=np.column_stack((x.ravel(),y.ravel(),np.full(x.size,-.04))).astype('f')
            direction=np.zeros_like(rays);direction[:,2]=1
            lo=scene.run(rays,direction,output=1)['tfar'].reshape(x.shape)-.04
            rays[:,2]=.04;direction[:,2]=-1
            hi=.04-scene.run(rays,direction,output=1)['tfar'].reshape(x.shape)
            fraction+=np.maximum(0,np.minimum(Z+dx/2,hi[:,:,None])-np.maximum(Z-dx/2,lo[:,:,None]))/(16*dx)
    void=np.zeros_like(Z)
    # Distribute each ellipsoid over its intersected voxels using deterministic
    # volume samples. A long pore can span several thermal cells.
    from scipy.stats import qmc
    from scipy.spatial.transform import Rotation
    u=qmc.Sobol(3,scramble=True,seed=611).random_base2(8)
    zz=1-2*u[:,0];angle=2*np.pi*u[:,1];rr=np.sqrt(1-zz*zz)
    unit=u[:,2,None]**(1/3)*np.column_stack((rr*np.cos(angle),rr*np.sin(angle),zz))
    for center,rad,direction in zip(sample['centers'],sample['radii'],sample['axes']):
        cross=np.cross([0,0,1.],direction)
        rot=Rotation.from_rotvec(cross*(np.arccos(direction[2])/np.linalg.norm(cross)))
        points=rot.apply(unit*rad)+center
        idx=np.rint(points/dx).astype(int)+k
        np.add.at(void,tuple(idx.T),4*np.pi*np.prod(rad)/(3*len(u)))
    # A pore can fill a fine cell almost completely. Homogenize its thermal
    # heat capacity on a fixed 0.5 mm support, retaining analytic void volume.
    original_void=void.sum()
    void=gaussian_filter(void,.0005/dx,mode='constant')
    void*=original_void/void.sum()
    bulk=917*(dx**3-void)
    if bulk.min()<=0: raise RuntimeError('unresolved cavity volume is larger than a cell')
    target_ice=json.loads((OUT/'specimen.json').read_text())['mass_kg']
    # Correct the subcell quadrature error only in partially occupied surface cells.
    edge=(fraction>0)&(fraction<1);weights=fraction[edge]*(1-fraction[edge])
    interior=(fraction[~edge]*bulk[~edge]).sum()
    from scipy.optimize import brentq
    shift=brentq(lambda s:interior+(np.clip(fraction[edge]+s*weights,0,1)*bulk[edge]).sum()-target_ice,-20.,20.)
    fraction[edge]=np.clip(fraction[edge]+shift*weights,0,1)
    mass=fraction*bulk;H=-5*2100*mass
    water=np.array([water_kg]);temp=np.array([22.]);air=np.zeros(1)
    M0=mass.sum();W0=water.item();E0=W0*4180*22+H.sum()
    coords=np.stack([X,Y,Z],axis=-1).reshape(-1,3)
    from scipy.spatial.transform import Rotation
    from scipy.optimize import least_squares
    ledger=[];dt=.10*(bulk.min()/dx**3)*2100*dx**2/2.2
    steps=max(1,round(.8/dt));t=0;level=0
    z=np.ascontiguousarray((coords@orientation[2]).reshape(X.shape))
    params=np.array([.020,0.,0.])
    reference=orientation.copy()
    def balance():
        active=(mass>0).ravel()
        loc=coords[active];m=mass.ravel()[active];vol=m/bulk.ravel()[active]*dx**3
        com=m@loc/m.sum()
        def residual(p):
            R=Rotation.from_rotvec([p[1],p[2],0]).as_matrix()@reference
            heights=loc@R[2]
            # Continuous voxel submergence regularizes hydrostatic attitude derivatives.
            wet=np.clip((p[0]-heights)/dx+.5,0,1)*vol
            b=R@(wet@loc/max(wet.sum(),1e-20)-com)
            return [wet.sum()*998/m.sum()-1,b[0]/.05,b[1]/.05]
        sol=least_squares(residual,params,xtol=1e-8,ftol=1e-8,gtol=1e-8,max_nfev=35)
        params[:]=sol.x
        R=Rotation.from_rotvec([params[1],params[2],0]).as_matrix()@reference
        return params[0],R,np.linalg.norm(sol.fun)
    while True:
        solid=mass.sum();loss=1-solid/M0;cut,orientation,eq_residual=balance()
        z[:]=(coords@orientation[2]).reshape(X.shape)
        energy=water.item()*4180*temp.item()+H.sum()+(water.item()-W0)*333500
        ledger.append([t,solid,water.item(),temp.item(),air.item(),H.sum(),(M0-solid)*333500,
                       (water.item()-W0)-(M0-solid),energy-E0-air.item(),cut,eq_residual])
        if loss+1e-10>=level*.01:
            frac=mass/bulk
            np.savez_compressed(folder/f'field_{level:02}.npz',fraction=frac.astype('f4'),
                T_c=np.divide(H,2100*mass,where=mass>0,out=np.zeros_like(H)).astype('f4'),
                axis_m=axis,t=t,immersion_plane=cut,rotation=orientation,mass_kg=solid,volume_m3=(mass/bulk).sum()*dx**3)
            # Calibrate the reconstruction isovalue to conserved physical envelope volume.
            smooth=gaussian_filter(frac,.75)
            low,high=.15,.85
            for _ in range(12):
                iso=(low+high)/2
                v,f,_,_=marching_cubes(smooth,iso,spacing=(dx,)*3)
                v+=axis[0]
                if abs(volume(v,f))>frac.sum()*dx**3:low=iso
                else:high=iso
            if volume(v,f)<0:f=f[:,::-1]
            np.savez_compressed(folder/f'front_{level:02}.npz',vertices=v,faces=f,t=t,cut=cut,
                volume_m3=volume(v,f),volume_reference_m3=frac.sum()*dx**3)
            level+=1
        if loss>=.20:break
        op(n,dx,dt,steps,cut,mass,bulk,H,z,water,temp,air)
        t+=steps*dt
        if t>3000 or not np.isfinite(H).all():raise RuntimeError('thermal integration failed')
    np.savetxt(folder/'ledger.csv',ledger,delimiter=',',comments='',header='t_s,ice_kg,water_kg,water_C,from_air_J,ice_sensible_J,latent_J,melt_mass_residual_kg,energy_residual_J,plane_local_m,hydrostatic_residual')
    print(ledger[-1],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dx',type=float,default=.001)
    p.add_argument('--pose',type=Path);p.add_argument('--run',default='thermal_upright_control')
    a=p.parse_args()
    state=dict(np.load(a.pose)) if a.pose else {}
    melt(a.dx,OUT/a.run,state.get('rotation',np.eye(3)),float(state.get('particle_volume_m3',.19**2*.12))*998)
