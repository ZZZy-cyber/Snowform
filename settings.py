"""Shared scene geometry and editable controls for the snow experiment."""
from dataclasses import dataclass
from pathlib import Path
import tomllib
import numpy as np
from character import smooth, unit

DEFAULT_CONFIG = Path(__file__).with_name('snowform.toml')

@dataclass(frozen=True)
class Terrain:
    slope: float
    toe_x: float
    surface_ripple_m: float
    distant_drift_m: float
    toe_wave_m: float = .10

    def height(self, x, y):
        ramp = np.maximum(self.toe_x-x+self.toe_wave_m*np.sin(.84*y), 0.)
        drift = np.sin(x*1.2+y*.54)+.62*np.cos(y*1.14-x*.88)+.30*np.sin(x*3.35)
        return (self.slope*ramp + self.surface_ripple_m*np.sin(1.72*x)*np.sin(1.13*y)
                + self.distant_drift_m*smooth(2.,5.,np.abs(y))*drift)

    def normal(self, x, y, height):
        dx = (self.height(x+.001,y)-height)*1000
        dy = (self.height(x,y+.001)-height)*1000
        return unit(np.stack((-dx, -dy, np.ones_like(dx)), axis=-1))

@dataclass(frozen=True)
class Snow:
    slope_friction: float
    flat_friction: float
    contact_friction: float
    position_friction: float
    bond_relaxation: float
    break_strain: float
    velocity_damping: float

@dataclass(frozen=True)
class Simulation:
    seed: int
    gravity: float
    substeps: int
    contact_iterations: int
    free_particle_count: int

@dataclass(frozen=True)
class Rendering:
    width: int
    samples: int
    denoise: bool
    max_bounces: int
    voxel_m: float
    surface_level: float
    ground_color: list
    snow_color: list
    snow_roughness: float
    subsurface: float
    micrograin_scale: float
    sun_energy: float
    sky_energy: float

@dataclass(frozen=True)
class Settings:
    terrain: Terrain
    snow: Snow
    simulation: Simulation
    render: Rendering

def load_settings(path=DEFAULT_CONFIG):
    with Path(path).open('rb') as source:
        cfg=tomllib.load(source)
    s=Settings(Terrain(**cfg['terrain']),Snow(**cfg['snow']),
               Simulation(**cfg['simulation']),Rendering(**cfg['render']))
    counts=(s.simulation.substeps,s.simulation.contact_iterations,
            s.simulation.free_particle_count,s.render.width,s.render.samples)
    if any(type(n) is not int or n<1 for n in counts):
        raise ValueError('Particle count, solver iterations, resolution and samples must be positive integers')
    if min(s.render.voxel_m,s.render.surface_level)<=0 or s.simulation.gravity<0:
        raise ValueError('Surface reconstruction needs positive voxel size and isovalue; gravity must be nonnegative')
    if min(vars(s.snow).values())<0 or s.snow.bond_relaxation>1:
        raise ValueError('Snow coefficients must be nonnegative and bond_relaxation at most one')
    return s
