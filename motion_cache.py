"""Solver-to-renderer contract. Arrays use metres, Z up and constant point IDs."""
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import numpy as np

PHYSICS_FIELDS = frozenset(('particle_id', 'layer', 'mass', 'velocity', 'volume',
                            'density', 'cohesion_lost', 'p0'))


def check_physics(data, frames, count):
    missing = PHYSICS_FIELDS.difference(data)
    if missing:
        raise ValueError(f"Missing physics fields: {', '.join(sorted(missing))}")
    shapes = {'particle_id': (count,), 'layer': (count,), 'mass': (count,),
              'velocity': (frames, count, 3)}
    for name in PHYSICS_FIELDS:
        field = data[name]
        if field.shape != shapes.get(name, (frames, count)):
            raise ValueError(f'Unexpected shape for {name}: {field.shape}')
        if name == 'cohesion_lost':
            if field.dtype != np.dtype(bool) or np.any(field[:-1] & ~field[1:]):
                raise ValueError('cohesion_lost must be boolean and irreversible')
        elif name in ('particle_id', 'layer'):
            if field.dtype.kind not in 'iu':
                raise ValueError(f'{name} must contain integers')
        elif field.dtype.kind not in 'fiu' or not np.isfinite(field).all():
            raise ValueError(f'{name} must contain finite, real numbers')
    if np.unique(data['particle_id']).size != count:
        raise ValueError('particle_id must be unique')
    if not np.isin(data['layer'], (0, 1)).all():
        raise ValueError('layer must be 0 (slab) or 1 (weak layer)')
    for name in ('mass', 'density', 'volume'):
        if np.any(data[name] <= 0):
            raise ValueError(f'{name} must be positive')
    if np.any(data['p0'] < 0):
        raise ValueError('Consolidation pressure p0 must be nonnegative')
    bulk_mass = np.multiply(data['density'], data['volume'], dtype=np.float64)
    if not np.allclose(bulk_mass, data['mass'], rtol=1e-5, atol=0):
        raise ValueError('Mass must agree with current density times volume at every frame')


def check_tracks(xyz, weight):
    if xyz.ndim!=3 or xyz.shape[-1]!=3 or not xyz.shape[0] or not xyz.shape[1]:
        raise ValueError('xyz must have shape (frames, particles, 3)')
    if xyz.shape[:2]!=weight.shape or not np.isfinite(xyz).all():
        raise ValueError('Position and weight arrays must have matching frame/particle axes and finite positions')
    if not np.all((weight>=0)&(weight<=1)):
        raise ValueError('All control weights must lie between zero and one')

def validate(data):
    xyz=data['xyz']
    check_tracks(xyz,data['weight'])
    radius=data['radius']
    if radius.shape!=(xyz.shape[1],) or not np.isfinite(radius).all() or np.any(radius<=0):
        raise ValueError('Provide one positive finite radius per snow particle, in metres')
    if ('guide_xyz' in data)!=('guide_weight' in data):
        raise ValueError('Actor guide_xyz and guide_weight must be supplied together')
    if 'guide_xyz' in data:
        check_tracks(data['guide_xyz'],data['guide_weight'])
        if len(data['guide_xyz'])!=len(xyz):
            raise ValueError('Snow and actor tracks must have the same frame count')
    meta=data['meta']
    if meta.get('version')!=1 or meta.get('coordinates')!='metres_z_up' or not np.isfinite(meta['fps']) or meta['fps']<=0:
        raise ValueError('Expected version 1, metres_z_up coordinates and a positive frame rate')
    schema = meta.get('physics_schema')
    if schema is not None and schema != 'mpm_v1':
        raise ValueError(f'Unknown physics schema: {schema}')
    if schema or PHYSICS_FIELDS.intersection(data):
        check_physics(data, *xyz.shape[:2])

def save_motion(path, xyz, radius, *, fps, weight=None, actor=False,
                guide_xyz=None, guide_weight=None, provenance=None, physics=None):
    xyz=np.asarray(xyz,dtype='f')
    weight=np.zeros(xyz.shape[:2],dtype='f') if weight is None else np.asarray(weight,dtype='f')
    meta={'version':1,'fps':float(fps),'coordinates':'metres_z_up',
          'actor':bool(actor or guide_xyz is not None),'provenance':provenance or {}}
    data=dict(xyz=xyz,weight=weight,radius=np.asarray(radius,dtype='f'),meta=meta)
    if physics is not None:
        unknown = set(physics).difference(PHYSICS_FIELDS)
        if unknown:
            raise ValueError(f"Unknown physics fields: {', '.join(sorted(unknown))}")
        meta['physics_schema'] = 'mpm_v1'
        data.update({name: np.asarray(field) for name, field in physics.items()})
    if guide_xyz is not None: data['guide_xyz']=np.asarray(guide_xyz,dtype='f')
    if guide_weight is not None: data['guide_weight']=np.asarray(guide_weight,dtype='f')
    validate(data)
    data['meta']=np.array(json.dumps(meta,ensure_ascii=False))
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(dir=path.parent,suffix='.npz',delete=False) as tmp:
        try:
            np.savez_compressed(tmp,**data); tmp.flush()
            os.replace(tmp.name,path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)

def load_motion(path, legacy_radius=None):
    with np.load(path,allow_pickle=False) as archive:
        data={key:archive[key] for key in archive.files}
    if 'meta' not in data:
        if legacy_radius is None:
            raise ValueError('Legacy preview needs character radii')
        data['radius']=np.asarray(legacy_radius(),dtype='f')
        data['meta']={'version':1,'coordinates':'metres_z_up','fps':24.,'actor':True,'provenance':{}}
    else:
        data['meta']=json.loads(str(data['meta'].item()))
    validate(data)
    return data
