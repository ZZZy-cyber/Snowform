import unittest

import numpy as np
from grain_drop import native


class GrainAdhesion(unittest.TestCase):
    def run_column(self,levels,speed,pair_strength=38.,steps=1):
        dll=native();r=np.full(len(levels),.0001)
        m=917.*4*np.pi/3*r**3
        xyz=np.zeros((len(r),3));xyz[:,2]=levels
        args=np.array([105000.,.008,80.,56.,3450.,.25,.38,.68,.28,9.81,5.,.45,22.,pair_strength,.13,.025])
        empty=np.empty((0,2),'i')
        sim=dll.create_drop(len(r),xyz,r,m,np.full(len(r),917.),0,empty,args,speed)
        try:
            dll.run_drop(sim,steps,5.e-6)
            v=xyz.copy();w=xyz.copy();degree=np.zeros(len(r),'i')
            n=dll.state_drop(sim,xyz,v,w,degree,np.empty(7));ids=np.empty((n,2),'i');imp=np.empty((n,7))
            dll.copy_contacts(sim,ids,imp);nj=dll.count_joints(sim)
            pairs=np.empty((nj,2),'i');events=np.empty((nj,5));dll.copy_joints(sim,pairs,events)
            return xyz,v,imp,events
        finally:dll.finish_drop(sim,np.empty(0))

    def test_plate_can_hold_and_release(self):
        # Pull away slowly enough for one step of surface traction to stop the grain.
        _,v,j,_=self.run_column([.0001],-.00025)
        self.assertLess(j[0,0],0.);self.assertAlmostEqual(v[0,2],0.,places=8)
        xyz,v,_,_=self.run_column([.0001],-.15,steps=4)
        self.assertGreater(xyz[0,2],.000102);self.assertGreater(v[0,2],.14)

    def test_particle_requires_collision_to_create_a_joint(self):
        # The upper grain hits the arrested lower grain with substantial approach speed.
        _,_,_,j=self.run_column([.0001,.0005],.32,steps=400)
        self.assertEqual(len(j),1);self.assertLess(j[0,1],0);self.assertLess(j[0,2],-.09)
        _,_,_,off=self.run_column([.0001,.0005],.32,pair_strength=0.,steps=400)
        self.assertEqual(len(off),0)
        _,_,imp,free=self.run_column([.002,.0024],.32,steps=50)
        self.assertEqual(len(imp),0);self.assertEqual(len(free),0)
