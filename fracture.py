"""Post-release bonded-particle dynamics on the calibrated slope cache."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory, NamedTemporaryFile
import tomllib

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from motion_cache import load_motion

ROOT=Path(__file__).resolve().parent


def kernel(deformable=False,crushing=False):
    source=ROOT/'fragment_kernel.cpp'
    out=ROOT/'__pycache__'/('snowfragment-'+hashlib.sha256(source.read_bytes()).hexdigest()[:16]+'.so')
    out.parent.mkdir(exist_ok=True)
    if not out.exists():
        with TemporaryDirectory(dir=out.parent) as build:
            tmp=Path(build)/out.name
            subprocess.run(['c++','-std=c++17','-O3','-shared','-fPIC',str(source),'-o',str(tmp)],check=True)
            os.replace(tmp,out)
    lib=ctypes.CDLL(str(out))
    fn=lib.crushing_step if crushing else lib.deformable_step if deformable else lib.fragment_step
    real=np.ctypeslib.ndpointer(dtype='d',flags='C_CONTIGUOUS')
    integer=np.ctypeslib.ndpointer(dtype='i',flags='C_CONTIGUOUS')
    byte=np.ctypeslib.ndpointer(dtype='B',flags='C_CONTIGUOUS')
    i,d=ctypes.c_int,ctypes.c_double
    fn.argtypes=[i,real,real,real,real,real,i,integer,real,real,byte,d,d,i,i]+[d]*7
    if deformable: fn.argtypes += [real,real,real]
    fn.restype=i
    return fn


def simulate(source,output,config,frames=None):
    data=load_motion(source)
    with open(config,'rb') as file: cfg=tomllib.load(file)
    if data['meta'].get('physics_schema')!='mpm_v1' or data['meta']['actor']:
        raise ValueError('A snow-only MPM release cache is required.')
    if not 0 <= cfg['weak_subdivide_fraction'] <= 1 or not 0 <= cfg.get('friable_fraction',0) <= 1:
        raise ValueError('Material fractions must be between zero and one.')
    if any(type(cfg[k])!=int or cfg[k]<1 for k in (('substeps','iterations') if 'weak_planes' in cfg else ('substeps','iterations','nuclei'))):
        raise ValueError('Positive integer substeps, iterations and material seed count are required.')
    if min(cfg[k] for k in ('bond_compliance','intrapatch_strain','interpatch_strain'))<=0:
        raise ValueError('Bond compliance and fracture strains must be positive.')
    if min(cfg[k] for k in ('slope_friction','flat_friction','grain_friction'))<0:
        raise ValueError('Friction coefficients must be nonnegative.')
    old=data['meta']['provenance']; fps=data['meta']['fps']
    if any(old['terrain'][key] for key in ('toe_wave_m','surface_ripple_m','distant_drift_m')):
        raise ValueError('The discrete contact kernel requires a planar slope and a flat runout.')
    rng=np.random.default_rng(cfg['seed'])
    original=data['xyz'][0].astype('d')
    weak=data['layer']==1
    # Mass-conservative sub-sampling of porous weak-layer parcels. Daughters share
    # the parent's centre of mass, momentum and measured time of support loss.
    subdivisions=np.ones(len(weak),dtype=int)
    subdivide=weak & (rng.random(len(weak))<cfg['weak_subdivide_fraction'])
    subdivisions[subdivide]=rng.integers(2,6,np.sum(subdivide))
    parent=np.repeat(np.arange(len(weak)),subdivisions)
    weight=rng.uniform(.65,1.35,len(parent))
    weight/=np.bincount(parent,weights=weight)[parent]
    local_index=np.arange(len(parent))-np.repeat(np.cumsum(subdivisions)-subdivisions,subdivisions)
    angle=rng.uniform(0,2*np.pi,len(weak))[parent]+local_index*2*np.pi/subdivisions[parent]
    slope=old['terrain']['slope']
    tangent=np.array([1.,0.,-slope])/np.hypot(1.,slope)
    offset=np.cos(angle)[:,None]*tangent+np.sin(angle)[:,None]*[0.,1.,0.]
    offset*=((subdivisions[parent]>1)*.38*np.cbrt(data['volume'][0,parent]))[:,None]
    mean=np.stack([np.bincount(parent,weights=weight*d) for d in offset.T],axis=1)
    rest=original[parent]+offset-mean[parent]
    x=rest.copy();v=np.array(data['velocity'][0,parent],dtype='d')
    vol=data['volume'][0,parent].astype('d')*weight; mass=data['mass'][parent]*weight
    layer=data['layer'][parent]
    slab=layer==0; n=len(x)
    h=np.cbrt(np.median(vol[slab]))
    # Sub-grid variation in load-bearing contact radii. Bulk volume includes pore space.
    radius=np.ascontiguousarray(np.cbrt(vol)*np.where(slab,.46,.415)*rng.uniform(.92,1.08,n))
    edges=cKDTree(x).query_pairs(h*1.53,output_type='ndarray')
    edges=edges[slab[edges].all(axis=1)]
    rng.shuffle(edges); edges=np.ascontiguousarray(edges,dtype='i')
    a,b=edges.T
    lengths=np.linalg.norm(x[a]-x[b],axis=1)
    bands={}
    matrix_strength=cfg['intrapatch_strain']
    if 'weak_planes' in cfg:
        from slab_bands import planes,domains
        setting=cfg['weak_planes']
        normals,offsets=planes(x[slab],slope,setting)
        patch=domains(x,normals,offsets,setting['branch_from'])
        strong=patch[a]==patch[b]
        # Fracture-process zone: links along each side of a flaw can chip locally,
        # while the stronger plate interiors keep carrying tension.
        mid=(x[a]+x[b])*.5
        signed=mid@normals.T-offsets
        distance=np.abs(signed)
        for i,upstream in enumerate(setting['branch_from']):
            if upstream>=0:distance[signed[:,upstream]<0,i]=np.inf
        width=setting['edge_width_m'];edge_strength=setting['edge_strain']
        if width<=0 or not 0<edge_strength<=matrix_strength:raise ValueError('Invalid edge strength profile.')
        t=np.clip(distance.min(1)/width,0,1)
        matrix_strength=edge_strength+(matrix_strength-edge_strength)*t*t*(3-2*t)
        # The exposed perimeter and upper crust abrade further when they hit the
        # runout. This produces a limited supply of chips beside the large plates.
        from slab_bands import slab_frame
        basis,origin,span=slab_frame(x[slab],slope)
        uvw=mid@basis.T-origin
        edge=np.minimum.reduce((uvw[:,0],span[0]-uvw[:,0],uvw[:,1],span[1]-uvw[:,1]))
        skin=np.clip(edge/setting['rim_width_m'],0,1)
        rim_strength=setting['rim_strain']+(cfg['intrapatch_strain']-setting['rim_strain'])*skin*skin*(3-2*skin)
        matrix_strength=np.minimum(matrix_strength,rim_strength)
        if 'matrix_strain' in setting:
            # Lightly bonded powder with discrete, flatter, better sintered lenses.
            # The lenses affect toughness; contacts and stress still determine failure.
            rgen=np.random.default_rng(cfg['seed']+8)
            centres=rgen.uniform([0,0,.15],[1,1,.86],(setting['lenses'],3))*span
            consolidation=np.zeros(len(mid))
            for center in centres:
                axes=np.array([.19,.15,.068])*rgen.uniform(.70,1.30,3)
                distance=np.sum(((uvw-center)/axes)**2,axis=1)
                consolidation=np.maximum(consolidation,np.clip((1.35-distance)/.72,0,1))
            matrix_strength=np.minimum(matrix_strength,setting['matrix_strain']+
                consolidation*(cfg['intrapatch_strain']-setting['matrix_strain']))
        bands=dict(material_patch=patch,plane_normals=normals,plane_offsets=offsets)
    else:
        nuclei=rng.choice(np.flatnonzero(slab),cfg['nuclei'],replace=False)
        _,patch=cKDTree(x[nuclei]).query(x)
        friable=rng.random(len(nuclei))<cfg['friable_fraction']
        strong=(patch[a]==patch[b]) & ~friable[patch[a]]
    strain=np.where(strong,matrix_strength,cfg['interpatch_strain'])*rng.uniform(.65,1.35,len(a))
    # Drive only release of the weak support from the calibrated MPM. Slab fracture is recomputed.
    lost=data['cohesion_lost']
    release=np.where(lost.any(axis=0),np.argmax(lost,axis=0)/fps,np.inf)
    release=release[parent]; release[slab]=0
    deformable='compaction' in cfg
    crushing='crushing_work_ratio' in cfg.get('compaction',{})
    alive=np.ones(len(edges),dtype='B'); step=kernel(deformable,crushing)
    plastic=np.zeros(len(edges));damage=np.zeros(len(edges));history=[];broken=np.full(len(edges),-1,'i')
    material_names=('yield_strain','hardening','cap','compaction_seconds','damage_seconds','axial_damping')
    if crushing: material_names+=('crushing_work_ratio',)
    material=np.array([cfg['compaction'][k] for k in material_names]) if deformable else None
    if deformable and (min(material)<=0 or max(material[2],material[5])>=1): raise ValueError('Invalid compaction parameters')
    extra=(plastic,damage,material) if deformable else ()
    count=len(data['xyz']) if frames is None else frames
    if not 1<=count<=len(data['xyz']):raise ValueError('Frame count outside source cache.')
    ids=[]; positions=[]; speeds=[]; counts=[]
    inv_mass=np.ascontiguousarray(1/mass)
    for f in range(count):
        if f:
            err=step(n,x,v,inv_mass,radius,release,len(edges),edges,lengths,strain,alive,
                (f-1)/fps,1/(fps*cfg['substeps']),cfg['substeps'],cfg['iterations'],
                cfg['bond_compliance'],old['numerics']['gravity'],old['terrain']['slope'],old['terrain']['toe_x'],
                cfg['slope_friction'],cfg['flat_friction'],cfg['grain_friction'],*extra)
            if err or not np.isfinite(x).all():raise RuntimeError('Unstable discrete-particle step')
        if deformable:
            broken[(alive==0)&(broken<0)]=f
            history.append(plastic.astype('float16'))
        live=edges[alive.astype(bool)]
        graph=coo_matrix((np.ones(len(live),bool),live.T),shape=(n,n)).tocsr()
        _,labels=connected_components(graph,directed=False)
        ids.append(labels.astype('i')); positions.append(x.astype('f'));speeds.append(v.astype('f'))
        counts.append(int(alive.sum()))
        if f%24==0:print(f,'bonds',counts[-1],'largest',np.bincount(labels).max(),'extent',x[:,0].max(),flush=True)
    meta=dict(fps=fps,terrain=old['terrain'],source=Path(source).name,settings=cfg,
              model='elastoplastic_dem_v2' if deformable else 'cohesive_dem_v1',coordinates='metres_z_up')
    output=Path(output);output.parent.mkdir(exist_ok=True,parents=True)
    with NamedTemporaryFile(dir=output.parent,suffix='.npz',delete=False) as file:
        try:
            np.savez_compressed(file,xyz=positions,velocity=speeds,component=ids,bonds=counts,edges=edges,
                initial_strength=strain,final_live=alive,rest=rest,layer=layer,parent=parent,mass=mass,volume=vol,
                radius=radius,meta=json.dumps(meta,ensure_ascii=False),**bands,
                **(dict(plastic_strain=history,broken_frame=broken) if deformable else {}))
            file.flush();os.replace(file.name,output)
        finally:Path(file.name).unlink(missing_ok=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path);parser.add_argument('output',type=Path)
    parser.add_argument('--config',type=Path,default=ROOT/'fracture.toml')
    parser.add_argument('--frames',type=int)
    args=parser.parse_args();simulate(args.source,args.output,args.config,args.frames)
