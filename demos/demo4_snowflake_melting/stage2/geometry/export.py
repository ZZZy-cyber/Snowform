"""Export physics-indexed, variable-topology, signed boundary meshes in metres."""
import argparse
import csv
import io
import json
from pathlib import Path
import os
import zipfile

import numpy as np
from reconstruct import Crystal, inspect_mesh


STAGE = Path(__file__).resolve().parents[1]


def save_npz(path, mesh):
    # Fast lossless compression; exact baseline/evolved double precision is
    # retained before Cycles or other display clients convert to float32.
    tmp = path.with_suffix('.tmp')
    with zipfile.ZipFile(tmp, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for key, array in mesh.items():
            buf=io.BytesIO()
            np.save(buf, array, allow_pickle=False)
            z.writestr(key+'.npy',buf.getvalue())
    os.replace(tmp,path)


def write_json(path,data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    os.replace(tmp,path)


def main(baseline,thermal,out):
    timeline = json.loads((thermal/'timeline.json').read_text())
    crystal = Crystal(baseline)
    rho = json.loads((baseline/'config/crystal.json').read_text())['ice_density_kg_m3']
    arch = out/'frames'
    arch.mkdir(exist_ok=True,parents=True)
    rows, ledger = [], []
    same = None
    with np.load(thermal/'front_history.npz') as history:
        exposure_time=history['exposure_time_s']
        exposure_fraction=history['exposure_fraction']
    if len(exposure_time)!=crystal.n or len(exposure_fraction)!=crystal.n:
        raise ValueError('thermal exposure history does not match the frozen footprint')
    for state in timeline['states']:
        with np.load(thermal/state['file']) as d:
            f = d['ice_fraction']
            target = float(np.sum(d['ice_mass_kg'])/rho)
        onset=np.where(exposure_time<=state['t_phys_s'],exposure_fraction,np.nan)
        idx = int(state['index'])
        rel = Path('frames')/f'ice_{idx:04d}.npz'
        if np.all(f==1) and same is not None:
            rel,metrics = same
        else:
            mesh,metrics = crystal.reconstruct(f,onset)
            metrics.update(inspect_mesh(mesh['vertices_m'],mesh['triangles']))
            v = mesh['vertices_m'].astype('f4').astype('f8')
            tri = mesh['triangles']
            p,q,r = (v[tri[:,j]] for j in range(3))
            norm = np.cross(q-p,r-p)
            vol_display = np.einsum('ij,ij->i',p,norm).sum()/6
            metrics['viewer_float32_zero_area_faces'] = int((norm==0).all(1).sum())
            metrics['viewer_volume_m3'] = float(vol_display)
            metrics['triangles'] = len(tri)
            if (metrics['nonmanifold_edges'] or metrics['zero_area_faces']
                    or metrics['incorrectly_oriented_edges']):
                raise ValueError(f'Frame {idx} failed manifold validation: {metrics}')
            save_npz(out/rel,mesh)
            if np.all(f==1):
                same = rel,metrics
        delta = (metrics['mesh_volume_m3']-target)/target
        if abs(delta)>2e-7:
            raise ValueError(f'Frame {idx} volume error {delta:g}')
        record = dict(state,thermal_file=state['file'],file=rel.as_posix())
        rows.append(record)
        ledger.append(dict(index=idx,t_phys_s=state['t_phys_s'],melt_fraction=state['melt_fraction'],
                           target_volume_m3=target,relative_volume_error=delta,**metrics))
        print(f"{idx:3} {100*state['melt_fraction']:7.3f}% ice mesh {metrics['mesh_volume_m3']*1e9:.8f} mm3",flush=True)
    with (out/'metrics.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=ledger[0].keys())
        writer.writeheader();writer.writerows(ledger)
    write_json(out/'metrics.json',ledger)
    write_json(out/'timeline.json',dict(timeline,states=rows))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline',type=Path,default=STAGE.parent)
    p.add_argument('--thermal',type=Path,default=STAGE/'run/thermal')
    p.add_argument('--out',type=Path,default=STAGE/'run/geometry')
    a=p.parse_args()
    main(a.baseline,a.thermal,a.out)
