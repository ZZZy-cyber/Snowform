"""Small physical regression cases using the same compiled kernel as avalanche.py."""
from dataclasses import replace
import tomllib
import unittest

import numpy as np

from avalanche import Avalanche, DEFAULT_CONFIG, Material, Sample, Solver, Terrain


def small_sample(**solver_overrides):
    with DEFAULT_CONFIG.open("rb") as source:
        config = tomllib.load(source)
    materials = tuple(Material(**config[name]) for name in ("slab", "weak"))
    sample = replace(Sample(**config["sample"]), uphill_x=-.2, length=.4, width=.1,
                     slab_depth=.08, weak_depth=.075, notch_length=.1,
                     relax_seconds=.004, relax_rate=70.)
    terrain = replace(Terrain(**config["terrain"]), slope=0., surface_ripple_m=0.,
                      toe_wave_m=0., distant_drift_m=0.)
    overrides = dict(dx=.1, dt_max=.0002, points_per_axis=2,
                     domain_min=[-.7, -.6, -.4], domain_max=[.7, .6, 1.4])
    return Avalanche(terrain, sample, replace(Solver(**config["solver"]), **(overrides | solver_overrides)), materials)


class AvalancheDynamicsTest(unittest.TestCase):
    def test_single_apic_transfer_reproduces_affine_velocity_gradient(self):
        snow = small_sample(gravity=0.)
        snow.x[:, 2] += .65
        gradient = np.array([[.1, .8, -.3], [.2, -.05, .05], [.6, -.15, .04]])
        snow.v[:] = snow.x @ gradient.T + [.1, -.07, .02]
        snow.affine[:] = gradient
        velocity = snow.v.copy()
        duration = 1.e-5  # Single substep; calculated elastic stress acts in the next step.
        snow.advance(duration)
        self.assertEqual(snow.steps, 1)
        np.testing.assert_allclose(snow.v, velocity, atol=2e-12, rtol=0.)
        np.testing.assert_allclose(snow.affine, np.broadcast_to(gradient, snow.affine.shape), atol=2e-10)
        expected_fe = np.eye(3) + duration * gradient
        np.testing.assert_allclose(snow.fe, np.broadcast_to(expected_fe, snow.fe.shape), atol=2e-12, rtol=0.)

    def test_uniform_free_fall_conserves_mass_and_advances_exact_requested_interval(self):
        snow = small_sample()
        snow.x[:, 2] += .65
        initial_velocity = np.array([.4, -.3, .1])
        snow.v[:] = initial_velocity
        positions = snow.x.copy()
        masses = snow.mass.copy()
        gravity = np.array([0., 0., -snow.solver.gravity])
        duration = .011713  # Incommensurate with the maximum internal timestep.
        snow.advance(duration)

        np.testing.assert_allclose(snow.v - initial_velocity,
                                   np.broadcast_to(gravity * duration, snow.v.shape), atol=2e-10)
        displacements = snow.x - positions
        target = initial_velocity * duration + .5 * gravity * duration**2
        np.testing.assert_allclose(displacements[:, :2], np.broadcast_to(target[:2], displacements[:, :2].shape),
                                   atol=2e-12)
        # Symplectic Euler in uniform gravity adds -g * sum(dt**2) / 2 to z.
        vertical_error = target[2] - displacements[:, 2]
        self.assertGreaterEqual(vertical_error.min(), -2e-12)
        self.assertLessEqual(vertical_error.max(), .5 * snow.solver.gravity * duration * snow.solver.dt_max + 2e-12)
        self.assertGreaterEqual(snow.steps, int(np.ceil(duration / snow.solver.dt_max)))
        np.testing.assert_allclose(snow.J, 1., atol=2e-12, rtol=0.)
        np.testing.assert_array_equal(snow.mass, masses)
        record = snow.record()
        np.testing.assert_allclose(record["volume"] * record["density"], masses, rtol=2e-7)
        self.assertFalse(record["cohesion_lost"].any())

    def test_release_only_removes_cohesion_in_downhill_weak_layer(self):
        snow = small_sample()
        preload = snow.preload()
        self.assertGreater(preload["substeps"], 0)
        self.assertFalse(snow.lost.any())
        positions, velocity = snow.x.copy(), snow.v.copy()
        history, stress, elastic = snow.history.copy(), snow.tau.copy(), snow.fe.copy()
        mass, volume = snow.mass.copy(), snow.J * snow.vol0
        seed = snow.seed
        self.assertTrue(seed.any() and not seed.all())
        self.assertTrue((snow.layer[seed] == 1).all())
        self.assertGreater(positions[seed, 0].min(), positions[(snow.layer == 1) & ~seed, 0].max())
        snow.release()
        np.testing.assert_array_equal(snow.lost.astype(bool), seed)
        np.testing.assert_array_equal(snow.history[~seed], history[~seed])
        np.testing.assert_array_equal(snow.tau[~seed], stress[~seed])
        np.testing.assert_array_equal(snow.fe[~seed], elastic[~seed])
        np.testing.assert_array_equal(snow.tau[seed], 0.)
        np.testing.assert_array_equal(snow.record()["p0"][seed], 0.)
        np.testing.assert_array_equal(snow.x, positions)
        np.testing.assert_array_equal(snow.v, velocity)
        np.testing.assert_array_equal(snow.mass, mass)
        np.testing.assert_array_equal(snow.J * snow.vol0, volume)

    def test_flat_bed_friction_reduces_horizontal_momentum(self):
        speeds = []
        for friction in (0., .9):
            snow = small_sample(mu_flat=friction, mu_slope=friction)
            snow.v[:] = [1., 0., -.3]
            snow.advance(.015)
            speed = np.average(snow.v[:, 0], weights=snow.mass)
            speeds.append(speed)
            bed = snow.terrain.height(snow.x[:, 0], snow.x[:, 1])
            self.assertGreaterEqual(np.min(snow.x[:, 2] - bed), -1e-9)
        self.assertAlmostEqual(speeds[0], 1., places=7)
        self.assertLess(speeds[1], speeds[0] - 1e-3)


if __name__ == "__main__":
    unittest.main()
