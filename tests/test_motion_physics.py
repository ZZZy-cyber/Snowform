"""Run with python -m unittest discover -s tests from the Snowform directory."""
import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from motion_cache import load_motion, save_motion


class PhysicsCacheTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / 'motion.npz'
        self.xyz = np.zeros((2, 2, 3))
        self.radius = [.02, .03]
        self.physics = {
            'particle_id': np.array([17, 9]), 'layer': np.array([1, 0]),
            'mass': np.array([.05, .1]), 'velocity': np.zeros_like(self.xyz),
            'volume': np.array([[.0005, .0005], [.00025, .0005]]),
            'density': np.array([[100., 200.], [200., 200.]]),
            'cohesion_lost': np.array([[False, False], [True, False]]),
            'p0': np.array([[10., 20.], [0., 20.]])}

    def test_cache_roundtrip_with_and_without_material_history(self):
        save_motion(self.path, self.xyz, self.radius, fps=24, physics=self.physics)
        data = load_motion(self.path)
        for key, value in self.physics.items():
            np.testing.assert_array_equal(data[key], value)
        self.assertFalse(data['meta']['actor'])
        save_motion(self.path, self.xyz, self.radius, fps=24)
        self.assertNotIn('mass', load_motion(self.path))

    def test_reject_invalid_physical_fields_without_replacing_valid_cache(self):
        save_motion(self.path, self.xyz, self.radius, fps=24, physics=self.physics)
        cases = [('density', np.full((2, 2), 99.)), ('volume', np.zeros((2, 2))),
                 ('velocity', np.full_like(self.xyz, np.nan)), ('layer', np.array([0, 2])),
                 ('particle_id', np.ones(2, dtype=int)), ('particle_id', np.array([1., 2.])),
                 ('cohesion_lost', np.array([[True, True], [False, True]])),
                 ('p0', -np.ones((2, 2))), ('mass', np.ones((2, 2)))]
        for key, bad_field in cases:
            with self.subTest(field=key), self.assertRaises(ValueError):
                save_motion(self.path, self.xyz, self.radius, fps=24,
                            physics={**self.physics, key: bad_field})
        np.testing.assert_array_equal(load_motion(self.path)['density'], self.physics['density'])

    def test_loading_rejects_incomplete_fields_including_missing_entire_physics_block(self):
        save_motion(self.path, self.xyz, self.radius, fps=24, physics=self.physics)
        with np.load(self.path) as archive:
            encoded = dict(archive)
        for removed_keys in [{'volume'}, set(self.physics)]:
            with self.subTest(removed_keys=removed_keys), self.assertRaises(ValueError):
                np.savez(self.path, **{k: v for k, v in encoded.items() if k not in removed_keys})
                load_motion(self.path)
        # Plain version-1 files from the earlier preview have no physical schema.
        meta = json.loads(encoded['meta'].item())
        del meta['physics_schema']
        legacy = {k: v for k, v in encoded.items() if k not in self.physics}
        np.savez(self.path, **dict(legacy, meta=np.array(json.dumps(meta))))
        self.assertEqual(load_motion(self.path)['xyz'].shape, self.xyz.shape)


@unittest.skipUnless(all(find_spec(m) for m in ('skimage', 'scipy')),
                     'Surface checks use SciPy and scikit-image')
class MPMSurfaceTest(unittest.TestCase):
    def test_subvoxel_material_points_form_one_volume_conserving_surface(self):
        from render import mpm_volume_field
        from scipy.ndimage import label

        spacing = .02
        points = (np.indices((16, 16, 16)).reshape(3, -1).T + .5) * spacing
        volume = np.full(len(points), spacing**3)
        for pitch in (.025, .05):
            with self.subTest(pitch=pitch):
                field, _ = mpm_volume_field(points, volume, pitch)
                self.assertAlmostEqual(field.sum() * pitch**3, volume.sum(), places=7)
                self.assertEqual(label(field > .47)[1], 1)
                self.assertGreater(field.max(), .9)
                compact = points * [1, 1, .5]
                compact_field, _ = mpm_volume_field(compact, .5 * volume, pitch)
                self.assertAlmostEqual(compact_field.sum()*pitch**3, .5*volume.sum(), places=7)
                self.assertLess((compact_field > .47).sum(), .7*(field > .47).sum())

    def test_stretched_particle_rows_keep_volume_without_longitudinal_stripes(self):
        from render import mpm_volume_field

        spacing, pitch = .04, .02
        points = (np.indices((16, 16, 28)).reshape(3, -1).T + .5) * spacing
        points *= [1., 2.5, .4]  # Transverse stretch, with compaction at constant volume.
        volume = np.full(len(points), spacing**3)
        variation = []
        for row_spacing in (None, .10):
            field, origin = mpm_volume_field(points, volume, pitch, transverse_spacing=row_spacing)
            self.assertAlmostEqual(field.sum(dtype=float) * pitch**3, volume.sum(), places=6)
            xx, _, zz = np.rint(([.32, 0, .22] - origin) / pitch).astype(int)
            y = origin[1] + np.arange(field.shape[1]) * pitch
            interior = field[xx, (y > .35) & (y < 1.25), zz]
            variation.append(np.std(interior) / np.mean(interior))
        self.assertLess(variation[1], variation[0] * .10)
