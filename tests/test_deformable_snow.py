import unittest
import numpy as np
from validation.pressure_contact import pair_tests, compression_test
from deform_surface import deformation_gradient, splat
from powder import Air


class DeformableSnowTest(unittest.TestCase):
    def test_inelastic_pair_overlap_and_bed(self):
        pair_tests()

    def test_loaded_block_retains_strain_after_unloading(self):
        result,_=compression_test()
        self.assertGreater(result['residual_shortening_pct'],0)
        self.assertLess(result['residual_shortening_pct'],16)

    def test_skin_transports_affine_compression(self):
        rest=np.array([[0.,0.,0.],[.2,0.,0.],[0.,.2,0.],[0.,0.,.2]])
        edges=np.column_stack(np.triu_indices(4,1)).astype('i')
        affine=np.array([[0.,1,0.],[-1.,0.,0.],[0.,0.,.8]])
        prior=np.broadcast_to(affine,(len(rest),3,3))
        fitted=deformation_gradient(rest,rest@affine+[2.,3.,4.],edges,prior)
        np.testing.assert_allclose(fitted,prior,atol=1e-12)

    def test_powder_raster_preserves_mass(self):
        points=np.array([[2.,1.,3.],[1.34,3.19,2.98],[1.6,2.7,3.1]])
        masses=np.array([.03,.14,.19])
        self.assertAlmostEqual(float(splat(points,masses,(6,6,6)).sum()),masses.sum(),places=7)

    def test_quiet_snow_does_not_generate_air_motion(self):
        x=np.array([[0.,0.,.1],[.1,0.,.1]])
        air=Air(x[None,:,:],dict(slope=.5,toe_x=0.),.15)
        wake=air.advance(x,np.zeros_like(x),np.ones(2),np.full(2,.002),.02)
        self.assertEqual(np.max(wake),0.)
        self.assertEqual(np.max(abs(air.u)),0.)
