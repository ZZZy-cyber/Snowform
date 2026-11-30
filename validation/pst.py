"""Flat propagation-saw-test benchmark, Gaume et al. 2018, experiment 1."""
import argparse
from dataclasses import replace
from pathlib import Path
import sys
import tomllib

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from avalanche import Avalanche, DEFAULT_CONFIG, Material, Sample, Solver, Terrain

# Row locations rounded from the 40 cm scale in Fig. 2a. Origin at the cut end.
STATIONS = np.array([.12, .24, .37, .50, .65, .89, 1.10])
FIT = np.array([0, 2, 4, 6])
CHECK = np.array([1, 3, 5])


def setup(dx, baseline, xi, p0, alpha, length, friction):
    with DEFAULT_CONFIG.open('rb') as file:
        cfg = tomllib.load(file)
    slab, weak = [Material(**cfg[name]) for name in ('slab', 'weak')]
    # Same measured sample geometry and slab density for all candidate materials.
    slab = replace(slab, density=279.)
    if not baseline:
        slab = replace(slab, young=12e6, p0=93e3)
        weak = replace(weak, young=1e6, xi=xi, p0=p0, alpha=alpha, M=friction)
    sample = Sample(0., length, .30, .70, .075, .39, .10, 110.)
    solver = replace(Solver(**cfg['solver']), dx=dx, reference_dx=.08 if baseline else .05,
                     domain_min=[-.30, -.35, -.20], domain_max=[length+.30, .35, 1.05])
    return Avalanche(Terrain(0., 0., 0., 0., 0.), sample, solver, (slab, weak))


def measure(path, *, dx=.05, baseline=False, xi=.25, p0=11000., alpha=30.,
            length=1.5, friction=.5, intact=False, duration=.22):
    model = setup(dx, baseline, xi, p0, alpha, length, friction)
    distance = length - model.x[:, 0]  # the existing release patch is at the positive-x end
    # Project each vertical column of slab particles onto the experimental field of view.
    slab = model.layer == 0
    weak = ~slab
    rows = [(abs(distance-s) <= max(dx*.52,.026)) & slab for s in STATIONS]
    weak_rows = [(abs(distance-s) <= max(dx*.52,.026)) & weak for s in STATIONS]
    face = model.x[:, 1] <= model.x[:, 1].min() + dx * .26
    face_rows = [row & face for row in rows]
    end = (distance >= length - dx) & weak
    preload = model.preload()
    print('preload', preload, flush=True)
    z0 = model.x[:, 2].copy()
    if not intact:
        model.release()
    times = np.arange(round(duration * 600) + 1) / 600
    # Relative change between the two sides of the layer from its outer particle rows.
    # Include the finite sampling offset by linear extrapolation to both interfaces.
    top, bottom = [], []
    for mask in weak_rows:
        z = z0[mask]
        top.append(np.flatnonzero(mask)[z > z.max() - .25 * dx])
        bottom.append(np.flatnonzero(mask)[z < z.min() + .25 * dx])
    spacing = np.array([z0[t].mean() - z0[b].mean() for t,b in zip(top,bottom)])
    drop, damaged, thickness_change, slab_broken = [], [], [], []
    face_drop, end_damage = [], []
    for i, time in enumerate(times):
        if i:
            model.advance(time-times[i-1])
        delta = (z0 - model.x[:, 2]) * 1000
        drop.append([delta[row].mean() for row in rows])
        face_drop.append([delta[row].mean() for row in face_rows])
        end_damage.append(model.lost[end].mean())
        damaged.append([model.lost[row].mean() for row in weak_rows])
        thickness_change.append(np.array([delta[t].mean()-delta[b].mean() for t,b in zip(top,bottom)])
                                * model.sample.weak_depth / spacing)
        slab_broken.append(model.lost[slab].mean())
    np.savez_compressed(path, times=times, drop=drop, damaged=damaged, stations=STATIONS,
                        face_drop=face_drop, end_damage=end_damage, weak_collapse=thickness_change, slab_broken=slab_broken, friction=model.materials[1].M,
                        dx=dx, xi=model.materials[1].xi, p0=model.materials[1].p0,
                        alpha=model.materials[1].alpha, length=length, baseline=baseline, intact=intact,
                        preload_lost=preload['lost_points'], preload_speed=preload['max_speed_m_s'])
    print(path, 'last mm', np.round(np.mean(drop[-12:],axis=0), 2), 'damage',
          np.round(damaged[-1], 2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path)
    for name, default in [('dx',.05), ('xi',.25), ('p0',11000.), ('alpha',30.), ('length',1.5), ('duration',.22), ('friction',.5)]:
        parser.add_argument('--'+name, type=float, default=default)
    parser.add_argument('--baseline', action='store_true')
    parser.add_argument('--intact', action='store_true')
    measure(**vars(parser.parse_args()))
