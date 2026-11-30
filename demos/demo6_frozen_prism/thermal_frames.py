"""Continuous melt geometry from saved material fractions, with hydrostatic pose and pore exposure."""
from pathlib import Path
import argparse
import numpy as np
from scipy.ndimage import gaussian_filter,map_coordinates
from scipy.spatial.transform import Rotation,Slerp
from skimage.measure import marching_cubes
from spectral_caustics import OUT,GLASS
from geometry import solid,case
from specimen import volume

def rebuild(folder,reference):
    output=folder/'geometry';output.mkdir(exist_ok=True)
    stored=[dict(np.load(p)) for p in sorted(folder.glob('field_*.npz'))]
    times=np.array([a['t'] for a in stored]);axis=stored[0]['axis_m'];dx=axis[1]-axis[0]
    orientations=Slerp(times,Rotation.from_matrix([a['rotation'] for a in stored]))
    init=np.load(OUT/'interfaces.npz')
    tank=solid(init['v'],init['f'][init['inside']==GLASS])
    rest=np.load(reference);spec=np.load(OUT/'specimen.npz')
    # A floating specimen exchanges its displaced mass for equal meltwater mass.
    initial=stored[0]['mass_kg'];plane_z=.005+(float(rest["particle_volume_m3"])+float(initial)/998)/.19**2
    import manifold3d as m
    raw=m.Manifold.cube([.196,.196,plane_z-.002]).translate([-.098,-.098,.002]).as_original()
    from scipy.stats import qmc
    u=qmc.Sobol(2,scramble=True,seed=611).random_base2(5)
    zz=1-2*u[:,0];rr=np.sqrt(1-zz*zz);az=2*np.pi*u[:,1]
    shell=np.column_stack([rr*np.cos(az),rr*np.sin(az),zz])
    pores=spec['centers'];rad=spec['radii'];directions=spec['axes']
    cross=np.cross([0,0,1.],directions)
    rot=Rotation.from_rotvec(cross*(np.arccos(directions[:,2])/np.linalg.norm(cross,axis=1))[:,None]).as_matrix()
    shell=pores[:,None,:]+np.einsum('nij,nkj->nki',rot,shell[None,:,:]*rad[:,None,:])
    uv=((shell-axis[0])/dx).reshape(-1,3).T
    sealed=np.ones(len(pores),bool)
    for j,t in enumerate(np.linspace(0,times[-1],150)):
        index=min(np.searchsorted(times,t,side='right'),len(times)-1);a,b=stored[index-1:index+1]
        mix=(t-a['t'])/(b['t']-a['t'])
        def interp(k):return (1-mix)*a[k]+mix*b[k]
        phi=gaussian_filter(interp('fraction'),.75);R=orientations(t).as_matrix()
        goal=interp('volume_m3');low,high=.15,.85
        for _ in range(11):
            iso=(low+high)/2
            v,f,_,_=marching_cubes(phi,iso,spacing=(dx,)*3,allow_degenerate=False)
            v+=axis[0]
            if abs(volume(v,f))>goal:low=iso
            else:high=iso
        if volume(v,f)<0:f=f[:,::-1]
        sealed&=np.min(map_coordinates(phi,uv,order=1,mode='constant').reshape(len(pores),-1),axis=1)>iso
        c=rest['center'].copy();c[2]=plane_z-interp('immersion_plane')
        # Account for slow attitude changes beside a wall by enforcing nonpenetration.
        world=v@R.T+c
        for ax in (0,1):
            c[ax]+=max(0,-.095-world[:,ax].min())-max(0,world[:,ax].max()-.095)
        ice=solid(v@R.T+c,f)
        geom,vol,sub=case(output,ice,raw,tank)
        np.savez_compressed(output/f'{j:03d}.npz',**geom,center=c,rotation=R,bubble_active=sealed,t=t,
                            ice_mass_kg=interp('mass_kg'),water_volume_m3=vol,submerged_fraction=sub,
                            time_s=t,local_ice_vertices=v,local_ice_faces=f)
        print(j,t,int(sum(~sealed)),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('thermal',type=Path);p.add_argument('pose',type=Path)
    a=p.parse_args();rebuild(a.thermal,a.pose)
