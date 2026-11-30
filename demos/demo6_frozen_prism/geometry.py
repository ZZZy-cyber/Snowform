"""Reconstruct the liquid and split shared dielectric boundaries by solid Boolean operations."""
import argparse, sys, json, os
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter,distance_transform_edt,binary_propagation,label
from scipy.spatial.transform import Rotation
from skimage.measure import marching_cubes
from specimen import surface,volume,specimen_distance
from spectral_caustics import OUT,GLASS,WATER,ICE,AIR,STONE
import manifold3d as m

def solid(v,f):
    f=np.ascontiguousarray(f,dtype='I');v=np.ascontiguousarray(v,dtype='f')
    obj=m.Mesh(v,f);obj.merge()
    mesh=m.Manifold(obj)
    if mesh.status()!=m.Error.NoError:raise ValueError(str(mesh.status()))
    return mesh.as_original()

def parts(shape,source):
    mesh=shape.to_mesh()
    faces=np.array(mesh.tri_verts)
    runs=np.array(mesh.run_original_id);offset=np.array(mesh.run_index)//3
    faces=faces[np.repeat(runs==source,np.diff(offset))]
    if not len(faces):return np.zeros((0,3),'f'),np.zeros((0,3),'i')
    vertices=np.asarray(mesh.vert_properties)
    used=np.zeros(len(vertices),dtype=bool)
    used[faces]=True
    compact=np.cumsum(used,dtype=np.intp)-1
    return vertices[used,:3],compact[faces]

def join(parts):
    v,f,mi,mo=[],[],[],[];offset=0
    for points,faces,inside,outside in parts:
        if not len(faces):continue
        v.append(points);f.append(faces+offset);offset+=len(points)
        mi.append(np.broadcast_to(inside,len(faces)));mo.append(np.broadcast_to(outside,len(faces)))
    return dict(v=np.vstack(v).astype('f4'),f=np.vstack(f).astype('i4'),inside=np.concatenate(mi).astype('i1'),outside=np.concatenate(mo).astype('i1'))

def rigid(run,idx):
    if idx==0:
        pos=np.loadtxt(run/'initial_center.txt') if (run/'initial_center.txt').exists() else np.array(json.loads((OUT/'specimen.json').read_text())['release_center_m'])
        return pos,Rotation.from_euler('xyz',[12,8,5],degrees=True).as_matrix()
    with (run/'steps.csv').open() as log:
        rows=log.readlines()
    a=np.genfromtxt([r for r in rows if r.endswith('\n')],delimiter=',',names=True)
    t=idx*.8/90 if idx<=90 else .8+(idx-90)*4.2/90
    j=np.argmin(abs(a['time_s']-t))
    if abs(a['time_s'][j]-t)>.0001:raise ValueError('missing end of frame '+str(idx))
    return np.array([a[k][j] for k in ('cx','cy','cz')]),Rotation.from_quat([a[k][j] for k in ('qx','qy','qz','qw')]).as_matrix()

def reconstruct(p,h,center,rot,n,*,optical_width=0.):
    # Kernel density on a finer lattice using eight marker samples per MAC cell.
    spacing=.19/(2*n);nz=int(np.ceil(max(.216,p[:,2].max()+.01)/spacing))
    hx=float(os.getenv('PRISM_TANK_INNER_X','.19'))/2
    edges=[np.arange(round(2*hx/spacing)+1)*spacing-hx,np.arange(2*n+1)*spacing-.095,np.arange(nz+1)*spacing+.005]
    gpu=os.environ.get("PRISM_GPU_SURFACE")=="1"
    if not gpu:hist=np.histogramdd(p,bins=edges)[0]
    # Fill the mathematical continuation of the interface into ice; remove solid
    # exactly once with CSG below. Only cells in the ice's bounding box are touched.
    slices=tuple(slice(max(0,np.searchsorted(e,c-.046)-1),min(len(e)-1,np.searchsorted(e,c+.046)+1)) for e,c in zip(edges,center))
    axes=[((e[:-1]+e[1:])/2)[s] for e,s in zip(edges,slices)]
    local=(np.stack(np.meshgrid(*axes,indexing='ij'),axis=-1)-center)@rot
    d=abs(local)-.024
    distance=specimen_distance(local)
    ice=distance<1.4*h
    if gpu:
        from resident_surface import density,filled
        field=density(p,edges,slices,ice,h,spacing)
    elif np.any(ice):
        sub=hist[slices];near=distance_transform_edt(ice,return_distances=False,return_indices=True)
        sub[ice]=sub[tuple(near[:,ice])]
    # Extend only into glass. The outer zero halo closes the construction solid.
    pad=max(2,int(np.ceil(.002/spacing)))
    if not gpu:
        field=gaussian_filter(hist,1.3,mode='nearest')
        core=np.zeros_like(hist,dtype=bool)
        core[slices]=distance<0
    origin=np.array([-hx,-.095,.005])+spacing*(.5-pad-1)
    def make(level):
        if gpu:
            clean,make.gas_stats=filled(field,distance<0,slices,level,spacing,pad)
        else:
            air=(field<level)&~core
            seed=np.zeros_like(air);seed[:,:,-1]=air[:,:,-1]
            vented=binary_propagation(seed,mask=air)
            trapped=air&~vented
            islands,count=label(trapped)
            make.gas_stats=dict(rejected_components=count,rejected_void_m3=trapped.sum()*spacing**3,
                                 largest_rejected_m3=np.bincount(islands.ravel())[1:].max(initial=0)*spacing**3,
                                 liquid_air_bubble_primitives=0)
            clean=np.where(trapped,level+.3,field)
            # Near a submerged interface continue the label into the mathematical
            # cutter so interpolation against an unoccupied solid voxel cannot expose
            # sealed air on the surface of the ice.
            if core.any():
                region=clean[slices];inside=core[slices]
                near=distance_transform_edt(inside,return_distances=False,return_indices=True)
                region[inside]=region[tuple(near[:,inside])]
            clean=np.pad(clean,((pad,pad),(pad,pad),(pad,0)),mode='edge')
            clean=np.pad(clean,1)
        if optical_width:
            # Filter the three-dimensional fractional liquid occupancy, extending
            # across the walls before closing the solid. This also moves the
            # contact line consistently with the smoothed free surface.
            u=np.clip((clean[1:-1,1:-1,1:-1]-level)/.40+.5,0.,1.)
            if gpu:
                import cupy as cp
                from cupyx.scipy import ndimage as ndi
                u=cp.asarray(u,dtype=cp.float32);conv=ndi.gaussian_filter;xp=cp
            else:
                u=u.astype('f4');conv=gaussian_filter;xp=np
            bulk=conv(u,optical_width/spacing,mode='nearest',truncate=3.)
            fine=conv(u,1.5,mode='nearest',truncate=3.)
            # Retain detached drops and thin water sheets that the broad kernel
            # would erase, without adding any liquid outside the measured support.
            a=xp.clip((bulk-.16)/.22,0.,1.)
            a=a*a*(3.-2.*a)
            out=(1.-a)*fine+a*bulk
            clean=np.pad(cp.asnumpy(out) if gpu else out,1);level=.5
        v,f,_,_=marching_cubes(clean,level,spacing=(spacing,)*3,allow_degenerate=False)
        v+=origin
        # Keep the construction caps inside the solid wall and bottom thickness.
        v[:,:2]=np.clip(v[:,:2],[-hx-.003,-.098],[hx+.003,.098])
        v[:,2]=np.maximum(v[:,2],.002)
        return solid(v,f[:,::-1] if volume(v,f)<0 else f)
    return make

def case(cache,ice,water,tank):
    # Intersection and difference retain IDs of the input boundary triangles.
    wetIce,dryIce=ice.split(water)
    wetGlass,dryGlass=tank.split(water)
    liquid=(water-tank)-ice
    vi,fi=parts(dryIce,ice.original_id())
    vw,fw=parts(liquid,ice.original_id());fw=fw[:,::-1]
    gg,gf=parts(dryGlass,tank.original_id())
    wg,wf=parts(liquid,tank.original_id());wf=wf[:,::-1]
    vv,ff=parts(liquid,water.original_id())
    if not len(ff): raise RuntimeError('water/air boundary lost its source ID')
    outer=np.where(np.max(abs(gg[gf,2]),axis=1)<1e-7,STONE,AIR)
    geom=join([(vi,fi,ICE,AIR),(vw,fw,ICE,WATER),(gg,gf,GLASS,outer),(wg,wf,GLASS,WATER),(vv,ff,WATER,AIR)])
    # Continuation of the same reconstructed water/air surface inside the ice.
    # Restores just the occluded patch in the matched ice-removal optical control.
    from configuration import CHIPPED
    if CHIPPED:
        capv,capf=parts(wetIce,water.original_id())
        geom.update(control_water_v=capv.astype('f4'),control_water_f=capf.astype('i4'))
    return geom,liquid.volume(),wetIce.volume()/ice.volume()

def process(run,n,first,last):
    folder=run/'geometry';folder.mkdir(exist_ok=True)
    init=np.load(OUT/'interfaces.npz')
    tank=solid(init['v'],init['f'][init['inside']==GLASS])
    v,f=surface(18)
    for idx in range(first,last+1):
        target=folder/f'{idx:03}.npz'
        x=np.fromfile(run/f'particles_{idx}.bin','f4').reshape(-1,6)
        c,R=rigid(run,idx);ice=solid(v@R.T+c,f)
        make=reconstruct(x[:,:3],.19/n,c,R,n)
        # Determine an isovalue from the particle mass and actual clipped volume.
        volume_goal=.19**2*.12*len(x)/((run/'particles_0.bin').stat().st_size//24)
        iso=.50
        for it in range(4):
            obj=make(iso);geom,vol,sub=case(folder,ice,obj,tank)
            if abs(vol/volume_goal-1)<.003:break
            if it==0: slope=-.19**2*.19/n
            elif abs(iso-lastiso)>1e-8:slope=min(-1e-7,(vol-lastvol)/(iso-lastiso))
            lastiso,lastvol=iso,vol
            iso=np.clip(iso-(vol-volume_goal)/slope,.2,.85)
        temporary=target.with_suffix(".partial.npz")
        np.savez_compressed(temporary,**geom,center=c,rotation=R,volume_m3=vol,submerged_fraction=sub,particle_volume_m3=volume_goal,**make.gas_stats)
        temporary.replace(target)
        print(idx,vol/volume_goal-1,sub,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',default='mac38');p.add_argument('--n',type=int,default=38)
    p.add_argument('--first',type=int,default=0);p.add_argument('--last',type=int,default=180)
    a=p.parse_args();process(OUT/a.run,a.n,a.first,a.last)
