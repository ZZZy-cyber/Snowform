import unittest
from importlib.util import find_spec

import numpy as np


@unittest.skipUnless(find_spec('scipy'), 'Bonded snow requires SciPy')
class BondedSnowTest(unittest.TestCase):
    def advance(self, separation, strain, speed):
        from fracture import kernel
        x=np.array([[0.,0.,2.],[separation,0.,2.]])
        v=np.array([[-speed,0.,0.],[speed,0.,0.]])
        alive=np.ones(1,'B')
        err=kernel()(2,x,v,np.ones(2),np.full(2,.025),np.zeros(2),1,
            np.array([[0,1]],'i'),np.array([.1]),np.array([strain]),alive,0.,.001,8,4,
            .0003,0.,0.,0.,0.,0.,0.)
        self.assertEqual(err,0)
        self.assertLess(np.linalg.norm(v.sum(0)),1e-8)
        return x,v,alive[0]

    def test_zero_load_preserves_connected_slab(self):
        x,v,live=self.advance(.1,.005,0.)
        self.assertEqual(live,1)
        np.testing.assert_allclose(x[:,0],[0.,.1],atol=1e-12)
        np.testing.assert_allclose(v,0.,atol=1e-12)

    def test_tensile_load_breaks_weak_bond_without_erasing_relative_velocity(self):
        separated,_,weak=self.advance(.1,.005,1.)
        held,_,strong=self.advance(.1,.5,1.)
        self.assertEqual((weak,strong),(0,1))
        self.assertGreater(separated[1,0]-separated[0,0],held[1,0]-held[0,0])

    def test_unbonded_grains_exclude_one_another(self):
        from fracture import kernel
        x=np.array([[0.,0.,1.],[.049,0.,1.]])
        v=np.zeros_like(x)
        empty=np.empty(0,dtype='d')
        err=kernel()(2,x,v,np.ones(2),np.full(2,.025),np.zeros(2),0,np.empty((0,2),'i'),
            empty,empty,np.empty(0,'B'),0.,.001,1,3,.0003,0.,0.,0.,0.,0.,.4)
        self.assertEqual(err,0)
        self.assertGreaterEqual(np.linalg.norm(x[1]-x[0]),.05-1e-10)
