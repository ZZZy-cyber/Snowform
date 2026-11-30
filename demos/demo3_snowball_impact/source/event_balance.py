"""Reconcile both CPU solvers and parcel children using the actual saved states, in SI units."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def data(path):
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


def weighted_q(values, mass, quantiles):
    indices = np.argsort(values)
    return np.interp(quantiles, np.cumsum(mass[indices]) / mass.sum(), values[indices])


def audit(tier):
    case = ROOT / tier
    initial = data(case / 'impact/initial.npz')
    h = data(case / 'impact/handoff.npz')
    fall = data(case / 'transport.npz')
    child = data(case / 'transport_packets.npz')
    history = data(case / 'transport_ground_history.npz')
    tail = json.loads((case / 'transport_report.json').read_text())
    impact = json.loads((case / 'impact/stats.json').read_text())[-1]
    ledger = [{k:float(v) for k,v in row.items()} for row in csv.DictReader((case/'transport_ledger.csv').open())]
    last = ledger[-1]
    mass = initial['mass']
    M = float(mass.sum())
    parents = np.asarray(child['parent_id'],int)
    kept = ~np.isin(np.arange(len(mass)), parents)
    weight = np.r_[mass[kept],child['mass']]
    x = np.concatenate((fall['x'][-1,kept],child['x'][-1]),axis=0).astype(float)
    v = np.concatenate((fall['v'][-1,kept],child['v'][-1]),axis=0).astype(float)
    initial_pos = initial['start']
    first_floor = history['actual_first_floor_s']
    fmass = history['mass']
    assert abs(weight.sum()-M)<1e-12 and abs(fmass.sum()-M)<1e-12
    assert np.allclose(np.bincount(parents,weights=child['mass'],minlength=len(mass))[~kept],mass[~kept],rtol=1e-12)
    assert np.array_equal(fall['t'],child['t'])
    t = float(fall['t'][-1]);g = float(fall['gravity']);p0 = M*initial['launch'];p1 = weight@v
    Jg = np.array([0.,0.,-g*M*t])
    def impulse(kind):
        return np.array([last[f'{kind}_impulse_{key}'] for key in 'xyz'])
    Jwall = np.asarray(impact['wall_J'])+impulse('wall')
    Jfloor = np.asarray(impact['floor_J'])+impulse('floor')
    Jair = impulse('air')
    residual = p1-p0-Jg-Jwall-Jfloor-Jair
    assert np.linalg.norm(residual)<1e-6
    launched = data(case/'impact/frame_0000.npz')
    vz = launched['v'];w = launched['omega']
    E0 = .5*(mass@np.sum(vz*vz,axis=1) + (.4*mass*initial['radius']**2)@np.sum(w*w,axis=1))+g*M*initial_pos[2]
    kinetic = last['kinetic_J'];potential=last['potential_J'];elastic=last['strain_J']
    losses = dict(fracture=impact['fracture_J']+last['fracture_loss_J'],
                  plastic=impact['pore_plastic_J']+last['plastic_loss_J'],
                  viscous=impact['damping_J']+last['dashpot_loss_J'],
                  sliding=impact['friction_J']+last['sliding_loss_J'],
                  rolling=last['rolling_loss_J'],air=-last['air_work_J'])
    err_E = kinetic+potential+elastic+sum(losses.values())-E0
    ok_floor=first_floor>=0
    order = np.argsort(first_floor[ok_floor]);times=first_floor[ok_floor][order];weights=fmass[ok_floor][order]
    cumulative=np.cumsum(weights)/M
    land=lambda frac:float(times[np.searchsorted(cumulative,frac)]) if cumulative[-1]>=frac else None
    # Preserve spatial spread of actual released parcels, rather than their parent centroids.
    planar=np.column_stack([weighted_q(x[:,d],weight,[.01,.05,.50,.95,.99]) for d in range(3)])
    speed=np.linalg.norm(v,axis=1);wfrac = float(weight[x[:,2]<.05].sum()/M)
    changed=int(np.count_nonzero(history['final_edge_state'][:,0]>=1.))
    conclusion=dict(
        tier=tier,physical_duration_s=t,initial_mass_kg=M,final_mass_kg=float(weight.sum()),
        incoming_material_ids=len(mass),independent_dynamic_carriers=len(weight),split_parent_count=int((~kept).sum()),
        mass_in_physically_split_packets_kg=float(child['mass'].sum()),rendered_extra_physical_mass_kg=0.,
        launch_momentum_Ns=p0,final_momentum_Ns=p1,gravity_impulse_Ns=Jg,wall_impulse_Ns=Jwall,
        ground_impulse_Ns=Jfloor,air_impulse_Ns=Jair,momentum_error_norm_Ns=np.linalg.norm(residual),
        initial_mechanical_J=E0,final_kinetic_including_spin_J=kinetic,final_gravity_potential_J=potential,
        final_stored_J=elastic,dissipation_J=losses,energy_residual_J=err_E,
        residual_over_incident_K=float(err_E/json.loads((case/'impact/independent_audit.json').read_text())['incident_kinetic_J']),
        post_handoff_bonds_broken=changed,first_marker_floor_contact_s=float(tail['first_floor_t']),
        first_floor_10pct_s=land(.10),first_floor_50pct_s=land(.50),first_floor_90pct_s=land(.90),
        mass_ever_touched_floor_fraction=float(cumulative[-1]),final_mass_below_5cm_fraction=wfrac,
        final_xyz_quantiles_m={'levels':[.01,.05,.50,.95,.99],'by_level_xyz':planar},
        final_speed_m_s={'p95':float(weighted_q(speed,weight,.95)),'max':float(speed.max())},
        physical_settling_interval_s=float(tail['quiet_duration_s']),settled=bool(tail['settled']),
        packet_split_errors=tail['split_moments_error'])
    (case/'whole_event_balance.json').write_text(json.dumps(conclusion,indent=2,default=lambda v:np.asarray(v).tolist(),allow_nan=False)+'\n')
    return conclusion


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('tier',type=str)
    answer=audit(ap.parse_args().tier)
    print(json.dumps({k:answer[k] for k in ('tier','physical_duration_s','energy_residual_J','momentum_error_norm_Ns','post_handoff_bonds_broken','settled')}))
