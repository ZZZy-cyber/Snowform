"""Additional warm-up observations from the unmodified Stage 2 integrator.

Each non-canonical query independently follows the original time-step decisions
up to its final shortened step. Original endpoint fields and meshes stay the
authority. This is dense physical sampling of an implicit step, with the energy
equation actually solved at the queried time.
"""
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

sys.dont_write_bytecode = True
import numpy as np

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
S2 = ROOT / "stage2"
OUT = HERE / "run/sunrise"
sys.path[:0] = [str(S2 / "thermal"), str(S2 / "geometry")]
from solve import Experiment, sun
from reconstruct import Crystal, inspect_mesh
from export import save_npz

SAMPLES = (6.4, 9.6, 11., 13.6, 15.2, 18.4, 21.75, 23.5, 25.25, 27., 29., 31.5,
           33.09690359984997, 35.5, 37.75)


def endpoint_fields(ex):
    d = ex.d
    water = d.mass - ex.ice
    temp = ex.temp[d.g]
    weight = sun(ex.cfg, ex.t)
    return dict(t_phys_s=np.float64(ex.t), ice_fraction=ex.ice/d.mass,
                ice_mass_kg=ex.ice, water_mass_kg=water, temperature_K=temp+ex.Tm,
                enthalpy_J=ex.ice*d.cp*temp+water*d.L, heat_capacity_J_K=ex.ice*d.cp,
                absorbed_solar_W=ex.rad.effective_area(ex.ice/d.mass)*ex.cfg["dni_peak_W_m2"]*weight,
                melt_source_kg_s=ex.last_dm/ex.last_dt if ex.last_dt else ex.last_dm)


def replay(stop, cfg, scratch):
    # Write a private target directory for the frozen solver's own ledger.
    ex = Experiment(cfg, scratch, write_fields=False)
    ex.run(.50, stop_s=stop)
    return ex, endpoint_fields(ex)


def build():
    source = json.loads((S2/"run/geometry/timeline.json").read_text())
    cfg = json.loads((S2/"thermal/physical_config.json").read_text())
    crystal = Crystal(S2.parent)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/"states").mkdir(exist_ok=True)
    (OUT/"frames").mkdir(exist_ok=True)
    started = time.monotonic()
    canonical = []
    for point in source["states"]:
        canonical.append(dict(index=point['index'], t_phys_s=point['t_phys_s'],
            thermal_file=(Path('stage2/run/thermal')/point['thermal_file']).as_posix(),
            geometry_file=(Path('stage2/run/geometry')/point['file']).as_posix(),
            melt_fraction=point['melt_fraction'], sun_weight=point['sun_weight'],
            origin='Stage2 canonical'))
    sequence = list(canonical)
    checks=[]
    with tempfile.TemporaryDirectory(prefix='solver_',dir=OUT) as tmp:
        scratch = Path(tmp)
        # These three replays validate both the zero-radiation and latent regimes.
        for index in (4,7,8):
            row=canonical[index]
            ex, fields=replay(row['t_phys_s'],cfg,scratch)
            with np.load(ROOT/row['thermal_file']) as authoritative:
                errors={k:float(np.max(np.abs(fields[k]-authoritative[k]))) for k in
                        ('ice_mass_kg','water_mass_kg','temperature_K','enthalpy_J')}
            if errors['ice_mass_kg']>1e-22 or errors['temperature_K']>1e-8:
                raise RuntimeError(f'Canonical warm-up failed to reproduce: {errors}')
            checks.append(dict(index=index, t_phys_s=ex.t, **errors))
        for j,t_phys in enumerate(SAMPLES,100):
            ex, fields = replay(t_phys, cfg, scratch)
            path = OUT/'states'/f'state_{j:04d}.npz'
            np.savez_compressed(path, **fields)
            if np.all(fields['ice_fraction']==1):
                geo=ROOT/canonical[0]['geometry_file']
                vol=fields['ice_mass_kg'].sum()/ex.d.rho
            else:
                front = np.where(ex.exposure_time<=ex.t, ex.exposure_fraction,np.nan)
                data, _ = crystal.reconstruct(fields['ice_fraction'],front)
                report=inspect_mesh(data['vertices_m'], data['triangles'])
                if any(report[k] for k in ('nonmanifold_edges','incorrectly_oriented_edges','zero_area_faces')):
                    raise RuntimeError(f'Invalid mesh at {t_phys}: {report}')
                vol=report['mesh_volume_m3']
                geo=OUT/'frames'/f'ice_{j:04d}.npz'
                save_npz(geo,data)
            row=ex.row()
            err=abs(vol*ex.d.rho-fields['ice_mass_kg'].sum())/ex.M0
            if err>1e-7 or abs(row['energy_residual_J'])>1e-9:
                raise RuntimeError(f'Warm-up sample fails physical balance at {j}: {err} {row}')
            sequence.append(dict(index=j,t_phys_s=ex.t, thermal_file=path.relative_to(ROOT).as_posix(),
                geometry_file=geo.relative_to(ROOT).as_posix(), sun_weight=sun(cfg,ex.t),melt_fraction=ex.f,
                energy_residual_J=row['energy_residual_J'],mesh_mass_relative_error=err,
                origin='Stage3 read-only replay of frozen integrator'))
            print('WARM_SAMPLE',j,t_phys,ex.f,flush=True)
    sequence.sort(key=lambda r:r['t_phys_s'])
    last=None
    min_change=0.
    for row in sequence:
        if row['t_phys_s']>40: break
        with np.load(ROOT/row['thermal_file']) as f: water=f['water_mass_kg']
        if last is not None: min_change=min(min_change,float(np.min(water-last)))
        last=water
    report=dict(endpoint_absolute_errors=checks,minimum_nodal_increment_kg=min_change,
                wall_s=time.monotonic()-started,extra_state_count=len(SAMPLES))
    if min_change < -2e-19:
        raise RuntimeError(f'Additional observations produce nonmonotone liquid inputs: {report}')
    (OUT/'validation.json').write_text(json.dumps(report,indent=2)+'\n')
    meta=dict(states=sequence,key_states=source['key_states'],source_direction_toward_sun=source['source_direction_toward_sun'],
              events=source['events'],relative_to='Demo 4 report root')
    (OUT/'timeline.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(report,flush=True)


if __name__ == '__main__':
    build()
