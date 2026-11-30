"""Three-dimensional dry-snow experiment. Run: python avalanche.py cache/avalanche.npz"""
import argparse
import ctypes
from dataclasses import asdict, dataclass
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import tomllib

import numpy as np

from motion_cache import save_motion
from settings import Terrain


ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / "avalanche.toml"


@dataclass(frozen=True)
class Material:
    density: float
    young: float
    poisson: float
    p0: float
    beta: float
    M: float
    xi: float
    alpha: float

    @property
    def bulk(self):
        return self.young / (3 * (1 - 2 * self.poisson))


@dataclass(frozen=True)
class Sample:
    uphill_x: float
    length: float
    width: float
    slab_depth: float
    weak_depth: float
    notch_length: float
    relax_seconds: float
    relax_rate: float


@dataclass(frozen=True)
class Solver:
    dx: float
    points_per_axis: int
    fps: int
    frames: int
    dt_max: float
    cfl: float
    gravity: float
    mu_slope: float
    mu_flat: float
    reference_dx: float
    domain_min: list
    domain_max: list


def native_step(impact=False, pore_crush=False, audit_geometry=False, observe=False):
    """Build the local kernel atomically; a new source revision gets its own library."""
    if observe and not audit_geometry:raise ValueError("Observations require the audited kernel")
    if audit_geometry and not (impact and pore_crush):
        raise ValueError("Geometry auditing requires the porous contact entry point")
    candidates = [os.environ.get("EIGEN3_INCLUDE_DIR"),
                  "/usr/include/eigen3", "/opt/homebrew/include/eigen3", "/usr/local/include/eigen3"]
    eigen = next((Path(p) for p in candidates if p and (Path(p) / "Eigen/Dense").is_file()), None)
    compiler = shutil.which(os.environ.get("CXX", "c++"))
    if eigen is None or compiler is None:
        raise RuntimeError("Install a C++17 compiler and Eigen 3, or set CXX and EIGEN3_INCLUDE_DIR")
    sources = [ROOT / "mpm_kernel.cpp", ROOT / "mpm_material.hpp", ROOT / "mpm_cube.hpp", ROOT / "mpm_crush.hpp", ROOT / "mpm_punch.hpp"]
    digest = hashlib.sha256()
    for source in sources:
        digest.update(source.read_bytes())
    digest.update(f"{compiler}|{eigen.resolve()}|{sys.platform}|{os.uname().machine}".encode())
    cache = ROOT / "__pycache__"
    cache.mkdir(exist_ok=True)
    library = cache / ("snowmpm-" + digest.hexdigest()[:16] + ".so")
    if not library.is_file():
        with TemporaryDirectory(dir=cache) as build:
            output = Path(build) / library.name
            linking = "-dynamiclib" if sys.platform == "darwin" else "-shared"
            subprocess.run([compiler, "-std=c++17", "-O3", "-DNDEBUG", "-fPIC", linking,
                            "-I", str(eigen), str(sources[0]), "-o", str(output)], check=True)
            os.replace(output, library)
    lib = ctypes.CDLL(str(library))
    step = lib.snow_pore_advance if pore_crush else lib.snow_impact_advance if impact else lib.snow_advance
    if audit_geometry: step = lib.snow_pore_audited_advance
    if observe: step = lib.snow_pore_observed_advance
    doubles = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    bytes_ = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
    ints = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    step.argtypes = ([ctypes.c_int] + [doubles] * 7 + [bytes_] * 2 + [doubles] * 4
                     + [ints, doubles, doubles] + [ctypes.c_double] * 9 + [ctypes.POINTER(ctypes.c_int)])
    if impact or pore_crush: step.argtypes += [doubles,doubles]
    if pore_crush: step.argtypes += [doubles,ctypes.c_int]
    if audit_geometry: step.argtypes += [doubles]
    if observe:
        step.argtypes += [np.ctypeslib.ndpointer(dtype=np.float64, shape=(6,), flags=('C_CONTIGUOUS','WRITEABLE'))]
    step.restype = ctypes.c_char_p
    return step


def centres(length, spacing):
    count = max(1, int(np.ceil(length / spacing - 1.e-10)))
    return (np.arange(count) + 0.5) * length / count


class Avalanche:
    def __init__(self, terrain, sample, solver, materials):
        self.terrain, self.sample, self.solver, self.materials = terrain, sample, solver, materials
        if len(materials) != 2:
            raise ValueError("Provide one slab material and one weak-layer material, in that order")
        for group in (terrain, sample, solver, *materials):
            if not all(np.isfinite(value).all() for value in asdict(group).values()):
                raise ValueError("All simulation inputs must be finite")
        if not all(type(i) is int and i > 0 for i in (solver.points_per_axis, solver.frames, solver.fps)):
            raise ValueError("points_per_axis, frames and fps must be positive integers")
        if min(sample.length, sample.width, sample.slab_depth, sample.weak_depth,
               solver.dx, solver.dt_max, solver.reference_dx) <= 0 or not 0 < solver.cfl <= 0.5:
            raise ValueError("Positive dimensions and time step, and 0 < cfl <= 0.5, are required")
        if not 0 <= sample.notch_length <= sample.length or min(sample.relax_rate, sample.relax_seconds,
                solver.gravity, solver.mu_slope, solver.mu_flat) < 0:
            raise ValueError("Invalid release, gravity, relaxation or contact settings")
        for m in materials:
            if min(m.density, m.young, m.xi, m.M, m.p0) <= 0 or min(m.beta, m.alpha) < 0 or not -1 < m.poisson < 0.5:
                raise ValueError("Invalid material density, elasticity, strength or hardening parameters")

        self.step = native_step()
        self.coefficients = np.array([list(asdict(m).values()) for m in materials], dtype=np.float64)
        self.origin = np.asarray(solver.domain_min, dtype=float)
        upper = np.asarray(solver.domain_max, dtype=float)
        if self.origin.shape != (3,) or upper.shape != (3,) or np.any(upper <= self.origin):
            raise ValueError("Provide two ordered three-dimensional domain corners")
        self.grid_shape = (np.ceil((upper - self.origin) / solver.dx) + 1).astype(np.int32)
        axis_x, axis_y = [self.origin[i] + solver.dx * np.arange(self.grid_shape[i]) for i in range(2)]
        gx, gy = np.meshgrid(axis_x, axis_y, indexing="ij")
        self.height = np.ascontiguousarray(terrain.height(gx, gy))
        self.normal = np.ascontiguousarray(terrain.normal(gx, gy, self.height))

        spacing = solver.dx / solver.points_per_axis
        s = centres(sample.length, spacing)
        lateral = centres(sample.width, spacing) - sample.width / 2
        positions, layers, volumes, longitudinal = [], [], [], []
        for layer, depth, offset in [(0, sample.slab_depth, sample.weak_depth), (1, sample.weak_depth, 0)]:
            along, y, d = np.meshgrid(s, lateral, centres(depth, spacing) + offset, indexing="ij")
            base_x = sample.uphill_x + along / np.hypot(1., terrain.slope)
            z = terrain.height(base_x, y)
            normals = terrain.normal(base_x, y, z)
            xyz = np.stack([base_x, y, z], axis=-1) + normals * d[..., None]
            positions.append(xyz.reshape(-1, 3))
            layers.append(np.full(d.size, layer, dtype=np.uint8))
            volumes.append(np.full(d.size, sample.length * sample.width * depth / d.size))
            longitudinal.append(along.ravel())
        self.x = np.concatenate(positions)
        self.layer = np.concatenate(layers)
        self.vol0 = np.concatenate(volumes)
        self.mass = self.vol0 * self.coefficients[self.layer, 0]
        self.seed = (self.layer == 1) & (np.concatenate(longitudinal) >= sample.length - sample.notch_length)
        if 0 < sample.notch_length and not self.seed.any():
            raise ValueError("The release patch contains no material points at this resolution")
        n = len(self.x)
        self.v = np.zeros_like(self.x)
        self.fe = np.tile(np.eye(3), (n, 1, 1))
        self.tau = np.zeros_like(self.fe)
        self.affine = np.zeros_like(self.fe)
        self.J = np.ones(n)
        h0 = np.array([-np.arcsinh(m.p0 / m.bulk) / m.xi for m in materials])
        self.history = h0[self.layer]
        self.lost = np.zeros(n, dtype=np.uint8)
        self.steps = 0
        self.failed = False

    def advance(self, seconds, *, gravity=None):
        cfg = self.solver
        if self.failed:
            raise RuntimeError("The last native step failed; reinitialize the experiment before continuing")
        count = ctypes.c_int()
        error = self.step(len(self.x), self.x, self.v, self.fe, self.tau, self.affine, self.J,
                          self.history, self.lost, self.layer, self.mass, self.vol0, self.coefficients,
                          self.origin, self.grid_shape, self.height, self.normal, cfg.dx, cfg.dt_max,
                          seconds, cfg.cfl, cfg.gravity if gravity is None else gravity,
                          cfg.mu_slope, cfg.mu_flat, self.terrain.toe_x,
                          cfg.dx / cfg.reference_dx, ctypes.byref(count))
        if error:
            self.failed = True
            raise RuntimeError(error.decode())
        self.steps += count.value

    def preload(self):
        initial = self.x.copy()
        remaining = self.sample.relax_seconds
        while remaining > 1.e-12:
            span = min(remaining, 0.01)
            # Ramp over the first half, then hold the full overburden. No damping after t=0.
            mid = self.sample.relax_seconds - remaining + span * 0.5
            ramp = min(1., 2 * mid / self.sample.relax_seconds)
            self.advance(span, gravity=self.solver.gravity * ramp)
            attenuation = np.exp(-self.sample.relax_rate * span)
            self.v *= attenuation
            self.affine *= attenuation
            remaining -= span
        return dict(duration_s=self.sample.relax_seconds, substeps=self.steps,
                    max_speed_m_s=float(np.linalg.norm(self.v, axis=1).max()),
                    max_displacement_m=float(np.linalg.norm(self.x - initial, axis=1).max()),
                    lost_points=int(self.lost.sum()))

    def release(self):
        # A local, mass-preserving initial defect. Other points can fail only by the constitutive law.
        self.lost[self.seed] = 1
        self.history[self.seed] = 0.
        self.tau[self.seed] = 0.
        u, _, vt = np.linalg.svd(self.fe[self.seed])
        self.fe[self.seed] = u @ vt

    def record(self):
        volume = self.vol0 * self.J
        cap = np.empty_like(volume)
        for i, material in enumerate(self.materials):
            sel = self.layer == i
            cap[sel] = material.bulk * np.sinh(material.xi * np.maximum(0., -self.history[sel]))
        return {"xyz": self.x.astype("f"), "velocity": self.v.astype("f"),
                "volume": volume.astype("f"), "density": (self.mass / volume).astype("f"),
                "cohesion_lost": self.lost.astype(bool), "p0": cap.astype("f")}


def simulate(path=DEFAULT_CONFIG, *, frames=None, dx=None, intact=False, verbose=False):
    with Path(path).open("rb") as source:
        config = tomllib.load(source)
    controls = config["solver"].copy()
    if frames is not None:
        controls["frames"] = frames
    if dx is not None:
        controls["dx"] = dx
    model = Avalanche(Terrain(**config["terrain"]), Sample(**config["sample"]), Solver(**controls),
                      tuple(Material(**config[k]) for k in ("slab", "weak")))
    initial = model.preload()
    if not intact:
        model.release()
    cfg = model.solver
    records = [model.record()]
    if verbose:
        print(f"Preloaded {len(model.x)} points, {initial['lost_points']} debonded before release; "
              f"{cfg.frames} output frames at {cfg.fps} fps.", flush=True)
    for frame in range(1, cfg.frames):
        model.advance(1. / cfg.fps)
        records.append(model.record())
        if verbose and frame % cfg.fps == 0:
            print(f"t = {frame / cfg.fps:.1f} s, {int(model.lost.sum())} debonded points", flush=True)
    fields = {name: np.stack([r[name] for r in records]) for name in records[0]}
    xyz = fields.pop("xyz")
    fields.update(particle_id=np.arange(len(model.x), dtype=np.int64), layer=model.layer, mass=model.mass)
    meta = dict(solver="dry_snow_apic_ccc_v1", terrain=asdict(model.terrain), sample=asdict(model.sample),
                numerics=controls, slab=asdict(model.materials[0]), weak=asdict(model.materials[1]),
                preload=initial, seeded_points=0 if intact else int(model.seed.sum()),
                dynamic_substeps=model.steps - initial["substeps"], intact_control=intact)
    radius = np.cbrt(3 * model.vol0 / (4 * np.pi))
    return dict(xyz=xyz, radius=radius, fps=cfg.fps, physics=fields, provenance=meta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--frames", type=int, help="number of frames, including t=0")
    parser.add_argument("--dx", type=float, help="grid spacing in metres")
    parser.add_argument("--intact", action="store_true", help="control with an uncut weak layer")
    args = parser.parse_args()
    data = simulate(args.config, frames=args.frames, dx=args.dx, intact=args.intact, verbose=True)
    save_motion(args.output, **data)
    physics = data["physics"]
    failed = physics["cohesion_lost"]
    print(f"Saved {args.output}: {len(failed)} frames, {failed.shape[1]} points, "
          f"{physics['mass'].sum():.3f} kg; newly debonded slab / weak =",
          *(int((failed[-1] & ~failed[0] & (physics['layer'] == i)).sum()) for i in (0, 1)))
    preload = data["provenance"]["preload"]
    speed = np.linalg.norm(physics["velocity"][-1], axis=1)
    print(f"Preload: {preload['lost_points']} debonded, max residual speed "
          f"{preload['max_speed_m_s']:.4g} m/s. Final mass-weighted mean speed "
          f"{np.average(speed, weights=physics['mass']):.4g} m/s.")


if __name__ == "__main__":
    main()
