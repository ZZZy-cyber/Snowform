"""Compact reference columns. All samples use the exact Demo 1-S continuous field in its original frame."""
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import binary_dilation

HERE = Path(__file__).resolve().parents[1]
CONFIG = json.loads((HERE / 'config/footstep.json').read_text())
HR = json.loads((HERE / 'config/levels.json').read_text())
from layout import Field, CFG

EXTENT = np.array(CONFIG['counts']) * CONFIG['spacing_m']
RHO = 155.


def frozen_field():
    return Field(dict(CFG, width_m=EXTENT[0], mean_height_m=EXTENT[2],
                      grid_m=.004, target_lengths_m=[.041, .014], max_height_deviation_m=.00135))


def integrate(level):
    hp, dx = HR['levels'][level]
    lo, hi = -EXTENT[:2]/2, EXTENT[:2]/2
    if level == 'local':
        lo, hi = np.asarray(HR['local_patch_bounds_xy_m'])
    size = np.r_[hi-lo, EXTENT[2]]
    # Equal fitted cells avoid thin slivers and preserve both physical endpoints.
    counts = np.maximum(1, np.rint(size/hp).astype(int))
    nx, ny, nz = counts
    pitches = size / counts
    xy = np.stack(np.meshgrid(*[lo[a]+(np.arange(counts[a])+.5)*pitches[a] for a in range(2)],
                              indexing='ij'), axis=-1).reshape(-1, 2)
    field = frozen_field()
    nodes, weights = np.polynomial.legendre.leggauss(3)
    volume = np.zeros(len(xy))
    first = np.zeros((len(xy), 3))
    raw_second = np.zeros((3, 3))
    for begin in range(0, len(xy), 8192):
        part = slice(begin, begin+8192)
        for i, j in itertools.product(range(3), repeat=2):
            p = xy[part]+.5*pitches[:2]*[nodes[i], nodes[j]]
            height = field(p)
            dv = weights[i]*weights[j]*.25*pitches[0]*pitches[1]*height
            middle = np.column_stack((p, height/2))
            volume[part] += dv
            first[part] += dv[:, None]*middle
            raw_second += middle.T @ (dv[:, None]*middle)
            raw_second[2, 2] += np.dot(dv, height**2)/12
    com = first.sum(0)/volume.sum()
    second = RHO*(raw_second-volume.sum()*np.outer(com, com))
    inertia = np.eye(3)*np.trace(second)-second
    field_hash = hashlib.sha256(b''.join(np.ascontiguousarray(v,dtype='<f8').tobytes()
                                   for v in (field.k,field.a,field.phase,field.mean,field.scale,field.H))).hexdigest()
    layout = dict(counts=counts, xy=first[:,:2]/volume[:,None], dz=2*first[:,2]/volume/nz,
                  volume=volume/nz, pitch_xy=pitches[:2])
    return layout, dict(level=level, target_spacing_m=hp, grid_m=dx, fitted_pitch_m=pitches.tolist(),
                        reference_bounds_xy_m=[lo.tolist(),hi.tolist()], counts=counts.tolist(), particles=int(np.prod(counts)),
                        mass_kg=float(volume.sum()*RHO), centroid_m=com.tolist(), continuous_inertia_kg_m2=inertia.tolist(),
                        field_sha256=field_hash, material_density_kg_m3=RHO, initial_porosity=1-RHO/917)


def particles(layout, start=0, stop=None, chunk=131072):
    n = int(np.prod(layout['counts'])); nz=int(layout['counts'][2])
    stop = n if stop is None else stop
    if not 0<=start<=stop<=n or chunk<1:
        raise ValueError("invalid particle range")
    for begin in range(start,stop,chunk):
        ids=np.arange(begin,min(stop,begin+chunk),dtype=np.int64)
        col, k=np.divmod(ids,nz)
        x=np.column_stack((layout['xy'][col], (k+.5)*layout['dz'][col]))
        yield ids, x, layout['volume'][col]


def audit(level, directory, reference_file=None):
    directory.mkdir(parents=True,exist_ok=True)
    layout, row=integrate(level);dx=row['grid_m']
    lo=np.floor(np.r_[layout['xy'].min(0),0]/dx-.5).astype(int)-1
    hi=np.ceil(np.r_[layout['xy'].max(0),layout['dz'].max()*layout['counts'][2]]/dx).astype(int)+3
    dims=tuple(hi-lo+1)
    centers=np.zeros(dims,bool); cells=np.zeros(dims,bool)
    second=np.zeros((3,3));mindv=np.inf; digest=hashlib.sha256()
    reference=None
    if reference_file is not None:
        ref=np.load(reference_file)
        reference=(ref['X'],ref['volume0'])
        ref.close()
    error=np.zeros(2)
    for ids,x,vol in particles(layout):
        idx=np.floor(x/dx-.5).astype(int)-lo+1
        centers[tuple(idx.T)]=True
        cells[tuple((np.floor(x/dx).astype(int)-lo).T)]=True
        relative=x-np.array(row['centroid_m'])
        second+= relative.T @ ((vol*RHO)[:,None]*relative)
        mindv=min(mindv,vol.min())
        state=np.column_stack((x,vol)).astype('<f8')
        digest.update(state.tobytes())
        if reference:
            error=np.maximum(error,[np.max(abs(x-reference[0][ids])),np.max(abs(vol-reference[1][ids]))])
    active=binary_dilation(centers,structure=np.ones((3,3,3),bool))
    row.update(particle_inertia_kg_m2=(np.trace(second)*np.eye(3)-second).tolist(),
               initial_stencil_union_nodes=int(active.sum()),initial_occupied_grid_cells=int(cells.sum()),
               particles_per_occupied_cell=row['particles']/int(cells.sum()),min_volume_m3=float(mindv),
               initial_geometric_ground_nodes=int(active[:,:,:max(0,1-lo[2])].sum()),shape_support=27,
               reference_x_v0_stream_sha256=digest.hexdigest())
    if reference:
        row.update(base_max_position_error_m=error[0],base_max_ref_volume_error_m3=error[1])
        assert error[0]<1e-13 and error[1]<1e-18
    np.savez_compressed(directory/'columns.npz',**layout)
    (directory/'initial.json').write_text(json.dumps(row,indent=2))
    return row

