"""Re-embed unchanged enthalpy-source masses on a connected subcell front in Stage 3 only."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

S=Path(__file__).resolve().parents[1]
ROOT=S.parent
sys.path.insert(0,str(S/"feedback"))
from extend_melt import S2,Crystal,inspect_mesh,save_npz,write
import late_support
import reconstruct
from model import footprint,prepare_material_directions,exposure_start

def shell_info(mesh):
    f=mesh['triangles'];v=mesh['vertices_m'];n=len(v)
    g=coo_matrix((np.ones(2*len(f),bool),(np.r_[f[:,0],f[:,1]],np.r_[f[:,1],f[:,2]])),shape=(n,n))
    _,cc=connected_components(g,directed=False)
    p=v[f];vol=np.einsum('ij,ij->i',p[:,0],np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]))/6
    m=np.bincount(cc[f[:,0]],weights=vol)
    return dict(positive_ice_shells=int((m>0).sum()),secondary_ice_volume_m3=float(m[m>0].sum()-m.max()))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--indices',type=int,nargs='*');parser.add_argument('--out',type=Path,default=S/'run/coherent_ice')
    parser.add_argument("--fair-rim",action="store_true");parser.add_argument("--smoothing-um",type=float,default=24.);parser.add_argument('--force',action='store_true');a=parser.parse_args();a.out=a.out.resolve()
    for sub in ('frames','metrics'):(a.out/sub).mkdir(parents=True,exist_ok=True)
    late_support.install();reconstruct.reconstruct_footprint=footprint
    c=Crystal(S2.parent);c.fair_rim=a.fair_rim;c.smoothing_um=a.smoothing_um
    hist=np.load(S2/'run/thermal/front_history.npz')
    exp_t=exposure_start(S2/"run/thermal/ledger.csv",hist["exposure_time_s"]);exp_fraction=hist["exposure_fraction"]
    data=json.loads((S/'run/later_inputs/timeline.json').read_text())
    prepare_material_directions(c,data["states"],ROOT)
    base_mass=np.load(S2/'run/thermal/domain.npz')['node_mass0_kg'].sum()
    rows=[]
    for row in data['states']:
        idx=row['index']
        if a.indices and idx not in a.indices:continue
        meta=a.out/f'metrics/front_{idx:04d}.json';path=a.out/f'frames/ice_{idx:04d}.npz'
        if not a.force and meta.exists():
            rows.append(json.loads(meta.read_text()))
            if not a.indices:write(a.out/"timeline.json",dict(data,states=rows))
            continue
        if idx<300:
            history=np.where(exp_t<row['t_phys_s']-1e-10,exp_fraction,np.nan)
        else:history=np.load(S/f'run/later_inputs/front/front_{idx:04d}.npz')['fraction']
        with np.load(ROOT/row['thermal_file']) as th:frac=th['ice_fraction'];mass=th['ice_mass_kg'].sum()
        mesh,rep=c.reconstruct(frac,history)
        check=inspect_mesh(mesh['vertices_m'],mesh['triangles']);signed=check['mesh_volume_m3']
        assert not sum(check[k] for k in ('nonmanifold_edges','incorrectly_oriented_edges','zero_area_faces')),check
        error=abs(signed*917-mass)/base_mass
        assert error<5e-8,(idx,error)
        info=dict(row,geometry_file=path.relative_to(ROOT).as_posix(),original_geometry_file=row['geometry_file'],
                  connected_mass_error_relative=error,actual_ice_mass_kg=mass,**shell_info(mesh),
                  fairing=getattr(c,"fairing_metrics",{}),front_area_m2=rep['projected_area_m2'],max_cell_volume_reassignment_m3=rep['max_local_volume_error_m3'])
        save_npz(path,mesh);write(meta,info);rows.append(info)
        if not a.indices:write(a.out/"timeline.json",dict(data,states=rows))
        print(idx,info['positive_ice_shells'],info['connected_mass_error_relative'],flush=True)
    if len(rows)==len(data['states']):write(a.out/'timeline.json',dict(data,states=rows))
if __name__=='__main__':main()
