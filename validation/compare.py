"""Compare the simulated observables with published snow measurements (SI units, displacement in mm)."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from motion_cache import load_motion
from pst import STATIONS, FIT, CHECK


def field_pst():
    data = np.loadtxt(HERE / 'gaume_fig2a_exp.csv', delimiter=',', skiprows=1)
    t, y = data[:, 0], data[:, 1:]
    y = y - np.median(y[(t >= 6.25) & (t <= 6.45)], axis=0)
    return t, y, np.median(y[(t >= 6.75) & (t <= 6.95)], axis=0)


def propagation(t, signal, level, *, start, reached=True):
    """Fit arrival time as a function of distance, outside the initial 39 cm cut."""
    if not reached:
        return None
    arrival = []
    for series in signal[:, 3:].T:
        crossed = (t >= start) & (series >= level)
        sustained = np.flatnonzero(crossed[:-1] & crossed[1:])
        if not len(sustained) or sustained[0] == 0:
            return None
        j = sustained[0]
        # Interpolate the crossing only if actually bracketed.
        if series[j-1] >= level:
            return None
        arrival.append(np.interp(level, series[j-1:j+1], t[j-1:j+1]))
    slope, _ = np.polyfit(STATIONS[3:], arrival, 1)
    if slope <= 0:
        return None
    return dict(speed_m_s=float(1/slope), arrivals_s=arrival,
                r_squared=float(np.corrcoef(STATIONS[3:], arrival)[0, 1] ** 2))


def errors(a):
    return dict(rmse_mm=float(np.sqrt(np.mean(a*a))), bias_mm=float(np.mean(a)),
                mae_mm=float(np.mean(np.abs(a))))


def benchmark(path, observed):
    with np.load(path) as d:
        t = d['times']
        face = d['face_drop']
        plateau = np.median(face[t >= t[-1] - .04], axis=0)
        damage = d['damaged']
        reaches = bool(np.all(damage[-1, 3:] >= .5))
        return dict(face_plateau_mm=plateau.tolist(), all_y_plateau_mm=np.median(
                        d['drop'][t >= t[-1]-.04], axis=0).tolist(),
                    weak_shortening_mm=np.median(d['weak_collapse'][t >= t[-1]-.04], axis=0).tolist(),
                    fit=errors((plateau-observed)[FIT]), held_out=errors((plateau-observed)[CHECK]),
                    plateau_drift_40ms_mm=float(np.max(abs(face[-1]-face[-25]))),
                    preload_lost=int(d['preload_lost']), end_fraction_failed=float(d['end_damage'][-1]),
                    failed_weak_station_fractions=damage[-1].tolist(),
                    slab_failed_fraction=float(d['slab_broken'][-1]),
                    speeds={str(h): propagation(t, face, h, start=0, reached=reaches)
                            for h in [.35,.5,.75,1.]},
                    at_120hz={str(h): propagation(t[::5], face[::5], h, start=0, reached=reaches)
                              for h in [.35,.5,.75,1.]},
                    damage_front=propagation(t, damage, .5, start=0, reached=reaches))


def weighted_quantiles(values, weights, fractions):
    order = np.argsort(values)
    weights = weights[order]
    centres = (np.cumsum(weights)-.5*weights) / weights.sum()
    return np.interp(fractions, centres, values[order])


def deposit(path):
    return deposit_arrays(load_motion(path))


def deposit_arrays(data):
    meta = data['meta']['provenance']
    toe = meta['terrain']['toe_x']
    dx = meta['numerics']['dx']
    x, y, _ = data['xyz'][-1].T
    flat = x >= toe
    mass = data['mass']
    lost = data['cohesion_lost']
    speed = np.linalg.norm(data['velocity'][-1], axis=1)
    fps = int(data['meta']['fps'])
    mass_fraction = lambda flags: float(mass[flags].sum()/mass.sum())
    result = dict(mass_kg=float(mass.sum()), flat_mass_fraction=mass_fraction(flat),
                  preload_lost=meta['preload']['lost_points'],
                  speed_m_s=float(np.average(speed, weights=mass)), failed_1s=mass_fraction(lost[fps]),
                  failed_final=mass_fraction(lost[-1]))
    profiles = []
    if not flat.any():
        return result, profiles
    xf, yf, mf = x[flat]-toe, y[flat], mass[flat]
    qx = weighted_quantiles(xf, mf, [.25,.5,.75,.99])
    yl, yr = weighted_quantiles(yf, mf, [.01,.99])
    # Volume / footprint area gives an equivalent compacted thickness, even for porous snow.
    # Fixed grid centred on the slope centreline, Gaussian smoothing with a standard deviation of one MPM cell.
    step = dx / 2
    xe = np.arange(-8, np.ceil(xf.max()/step)+10)*step
    ny = int(np.ceil(max(abs(yf))/step))+9
    ye = (np.arange(-ny, ny+2)-.5)*step
    xc, yc = (xe[1:]+xe[:-1])/2, (ye[1:]+ye[:-1])/2
    cells = np.histogram2d(xf, yf, (xe,ye), weights=data['volume'][-1,flat])[0]/step**2
    g = np.exp(-.5*(np.arange(-6,7)/2)**2)
    g /= g.sum()
    for axis in (0,1):
        cells = np.apply_along_axis(lambda v: np.convolve(v, g, mode='same'), axis, cells)
    assert np.isclose(cells.sum()*step**2, data['volume'][-1,flat].sum(), rtol=1e-5)
    result.update(front_q99_m=float(qx[-1]), width_q01_q99_m=float(yr-yl),
                  max_equivalent_thickness_m=float(cells.max()), sections={})
    for label, cut in zip(('q25','q50','q75'), qx):
        h = cells[np.argmin(abs(xc-cut))]
        active = np.flatnonzero(h >= .05*h.max())
        i,j = active[0], active[-1]
        # Linearly interpolate both 5% edges before normalizing the lateral axis.
        threshold = .05*h.max()
        left = float(np.interp(threshold, h[i-1:i+1], yc[i-1:i+1]))
        right = float(np.interp(threshold, h[j:j+2][::-1], yc[j:j+2][::-1]))
        u = np.r_[0., (yc[i:j+1]-left)/(right-left), 1.]
        v = np.r_[threshold, h[i:j+1], threshold]
        # Compare normalized shape only. Location, release mass and underlying ground differ.
        field = np.loadtxt(HERE/'bartelt_fig11c_p3.csv',delimiter=',',skiprows=1)
        uniform = np.linspace(0,1,101)
        course_h = np.interp(uniform, u, v / max(v))
        measured = np.interp(uniform, field[:,0], field[:,1] / max(field[:,1]))
        # Smallest of the two errors permits either orientation of the field transect.
        discrepancy = min(float(np.sqrt(np.mean((curve-measured)**2)))
                          for curve in (course_h, course_h[::-1]))
        result['sections'][label] = dict(distance_from_toe_m=float(cut), width_5pct_m=right-left,
                                         peak_thickness_m=float(max(v)), normalized_profile_rms=discrepancy)
        profiles.extend((label,float(l),float(k),float(k/max(v))) for l,k in zip(u,v))
    return result, profiles


def main():
    t, y, obs = field_pst()
    summary = dict(station_m=STATIONS.tolist(), measured_plateau_mm=obs.tolist(),
                   measured_speeds={str(h): propagation(t,y,h,start=6.48) for h in [.35,.5,.75,1.]})
    for name, file in [('baseline','baseline'),('calibrated','pst_fit'),('fine','pst_fine_4cm'),('intact','pst_control')]:
        summary[name] = benchmark(HERE / (file+'.npz'), obs)
    cache = HERE.parent / 'cache'
    no_cut = load_motion(cache/'坡面无切口对照_1s.npz')
    mass = no_cut['mass']
    meta = no_cut['meta']['provenance']
    assert meta['intact_control'] and abs((len(no_cut['xyz'])-1)/no_cut['meta']['fps'] - 1) < 1e-8
    summary['slope_intact_1s'] = dict(preload_lost=meta['preload']['lost_points'], points=len(mass),
        failed_final=float(mass[no_cut['cohesion_lost'][-1]].sum()/mass.sum()),
        flat_mass_fraction=float(mass[no_cut['xyz'][-1,:,0] >= meta['terrain']['toe_x']].sum()/mass.sum()))
    profiles = []
    for name, file in [('original','干雪雪崩.npz'),('transfer','雪柱标定_坡面迁移.npz')]:
        summary[name], p = deposit(cache / file)
        profiles.extend((name,*row) for row in p)
    with (HERE/'deposit_profiles.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['case','section','normalized_width','equivalent_thickness_m','normalized_thickness'])
        writer.writerows(profiles)
    (HERE/'results.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
