"""Continuous post-50% enthalpy replay and independently repeatable late-ice reconstruction."""
import argparse
import csv
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

S=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(S/"optics"))
from sunrise_samples import ROOT,S2,Experiment,Crystal,sun,endpoint_fields,inspect_mesh,save_npz

OUT=S/"run/later_inputs"
def js(p):return json.loads(p.read_text())
def write(path,obj):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2)+"\n");tmp.replace(path)


def thermal():
    cfg=js(S2/"thermal/physical_config.json")
    last=js(S/"run/sunrise/timeline.json")["states"][-1];start=time.monotonic()
    with tempfile.TemporaryDirectory(prefix="replay_",dir=OUT) as temp:
        ex=Experiment(cfg,Path(temp),write_fields=False)
        ex.run(.50)
        with np.load(ROOT/last["thermal_file"]) as old:
            err=float(np.max(np.abs(ex.ice-old["ice_mass_kg"])))
        assert err==0 and abs(ex.t-last["t_phys_s"])<1e-10 and ex.all_temperate
        print("Verified 50% restart",ex.t,err,flush=True)
        ext=[]
        for percentage in range(51,81):
            target=percentage/100
            while ex.f<target-1e-8:
                rate=(ex.ledger[-1]["solar_J"]-ex.ledger[-2]["solar_J"])/ex.last_dt
                dt=min(cfg["latent_step_max_s"],cfg["latent_step_fraction"]*ex.M0*ex.d.L/rate,
                       max(.04,(target-ex.f)*ex.M0*ex.d.L/rate*1.00002))
                ex.step(dt)
            idx=300+percentage
            th=OUT/f"states/state_{idx:04d}.npz"
            np.savez_compressed(th,**endpoint_fields(ex))
            history=np.where(ex.exposure_time<=ex.t,ex.exposure_fraction,np.nan)
            np.savez_compressed(OUT/f"front/front_{idx:04d}.npz",fraction=history)
            ext.append(dict(index=idx,t_phys_s=ex.t,melt_fraction=ex.f,sun_weight=sun(cfg,ex.t),
                       thermal_file=th.relative_to(ROOT).as_posix(),energy_residual_J=ex.ledger[-1]["energy_residual_J"]))
            write(OUT/"thermal_states.json",ext)
            print("latent",percentage,round(ex.t,2),float(ex.ice.sum())*1e6,flush=True)
        with (OUT/"thermal_ledger.csv").open("w") as fp:
            writer=csv.DictWriter(fp,fieldnames=ex.ledger[0].keys());writer.writeheader();writer.writerows(ex.ledger)
        write(OUT/"thermal_validation.json",dict(canonical_endpoint_nodal_mass_error_kg=err,
              max_energy_residual_J=max(abs(r["energy_residual_J"]) for r in ext),wall_s=time.monotonic()-start))


def geometry():
    import late_support
    late_support.install()
    base=js(S/"run/sunrise/timeline.json");rows=list(base["states"]);keys=dict(base["key_states"])
    m0=float(np.load(S2/"run/thermal/domain.npz")["node_mass0_kg"].sum())
    c=Crystal(S2.parent);checks=[]
    prior={r["index"]:r for r in js(OUT/"timeline.json")["states"]} if (OUT/"timeline.json").exists() else {}
    for sample in js(OUT/"thermal_states.json"):
        idx=sample["index"];pct=idx-300;geo=OUT/f"frames/ice_{idx:04d}.npz"
        if geo.exists() and idx in prior and abs(prior[idx]["t_phys_s"]-sample["t_phys_s"])<1e-10:
            row=prior[idx]
        else:
            with np.load(ROOT/sample['thermal_file']) as data:
                h=data['ice_fraction']; mass=data['ice_mass_kg'].sum()
            history=np.load(OUT/f"front/front_{idx:04d}.npz")["fraction"]
            mesh,spatial=c.reconstruct(h,history)
            q=inspect_mesh(mesh["vertices_m"],mesh["triangles"])
            if any(q[k] for k in ("nonmanifold_edges","incorrectly_oriented_edges","zero_area_faces")):
                raise ValueError((idx,q))
            err=abs(q["mesh_volume_m3"]*917-mass)/m0
            assert err<1e-7 and abs(sample['energy_residual_J'])<1e-9
            save_npz(geo,mesh)
            row=dict(sample,geometry_file=geo.relative_to(ROOT).as_posix(),mesh_mass_relative_error=err,
                     projected_area_m2=spatial["projected_area_m2"],origin="Continuous Stage2 enthalpy continuation under Stage3")
        rows.append(row);checks.append(row)
        if pct%5==0:keys[f"melt{pct}"]=idx
        if idx not in prior or idx==380:write(OUT/"timeline.json",dict(base,states=rows,key_states=keys))
        print("mesh",idx,flush=True)
    if len(checks)==30:
        write(OUT/"validation.json",dict(js(OUT/"thermal_validation.json"),accepted_states=len(checks),
                exact_intersection_fallbacks_in_this_run=late_support.repaired_pairs,
                max_mesh_mass_relative_error=max(r["mesh_mass_relative_error"] for r in checks)))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--geometry-only",action="store_true");a=p.parse_args()
    for folder in ("states","frames","front"):(OUT/folder).mkdir(exist_ok=True,parents=True)
    if not a.geometry_only:thermal()
    geometry()
