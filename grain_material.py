"""Material inputs shared by the wind tunnel and the grain-scale impact experiment."""
from pathlib import Path
import tomllib
import numpy as np

ROOT = Path(__file__).resolve().parent
PROFILE = ROOT/'materials/dry_snow_grains_v1.toml'


def read(path):
    with path.open('rb') as stream:
        return tomllib.load(stream)


def load_material(path=PROFILE):
    profile = read(path)
    transport = read(ROOT/profile['transport'])
    fine = read(ROOT/profile['fine_sizes'])['powder']
    return dict(bed=transport['bed'], rolling=transport['along_bed'], settling=read(ROOT/profile['settling'])['settling_proxy'],
                fine_range_m=(fine['min_diameter_m'], fine['max_diameter_m']),
                bulk=read(ROOT/profile['bulk']), ice_density=profile['ice_density_kg_m3'])


def discrete_population(material, target_mass):
    """Convert the mass-weighted tunnel distributions to counts of equal-density ice grains."""
    bed = material['bed']
    rho = material['ice_density']
    outputs = []
    # Integrate dN proportional to dM / m(d) in log-diameter, then stratify by count.
    for fine, fraction in [(False,1.-bed['fine_fraction']),(True,bed['fine_fraction'])]:
        bounds = material['fine_range_m'] if fine else np.array(bed['coarse_diameter_um'])*1.e-6
        grid = np.linspace(*np.log(bounds), 8193)
        mass_pdf = np.ones_like(grid) if fine else np.exp(-.5*((grid-np.log(bed['coarse_median_um']*1e-6))/bed['coarse_log_sigma'])**2)
        individual = rho*np.pi/6*np.exp(3*grid)
        number_pdf = mass_pdf/individual
        cum = np.r_[0.,np.cumsum(.5*(number_pdf[:-1]+number_pdf[1:])*np.diff(grid))]
        count = round(target_mass*fraction*cum[-1]/np.trapezoid(mass_pdf,grid))
        if count < 1:
            raise ValueError('Cube too small for this two-population sample')
        d = np.exp(np.interp((np.arange(count)+.5)/count,cum/cum[-1],grid))
        outputs.append((d, np.full(count,fine)))
    return tuple(np.concatenate(pair) for pair in zip(*outputs))
