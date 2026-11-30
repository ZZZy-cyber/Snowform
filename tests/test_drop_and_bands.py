import ctypes
import unittest
import numpy as np
from avalanche import native_step
from slab_bands import planes,domains


class DropAndBandsTest(unittest.TestCase):
    def test_cube_free_fall_is_independent_of_remote_snow(self):
        # Compare a remote rigid body against constant-gravity kinematics with
        # the same MPM substeps. A one-particle pile is placed far from the cube.
        fn=native_step(impact=True)
        x=np.array([[0.,0.,.1]]);v=np.zeros((1,3));fe=np.eye(3)[None].copy()
        tau=np.zeros_like(fe);affine=np.zeros_like(fe);j=np.ones(1);h=np.array([-.01])
        byte=np.zeros(1,'B');origin=np.array([-.45,-.45,-.15]);shape=np.array([24,24,24],'i')
        z=np.zeros(tuple(shape[:2]));n=np.zeros((*z.shape,3));n[:,:,2]=1
        mat=np.tile([125.,65000.,.23,650.,.015,1.15,.17,0.],(2,1))
        state=np.zeros(16);state[:3]=[.30,0.,.8];state[6]=1
        count=ctypes.c_int();dt=.018
        err=fn(1,x,v,fe,tau,affine,j,h,byte.copy(),byte,np.array([.02]),np.array([.02/125.]),mat,
               origin,shape,z,n,.05,.0005,dt,.3,9.81,.5,.5,0.,1.,ctypes.byref(count),state,np.array([.16,2.5,.32]))
        self.assertIsNone(err)
        self.assertAlmostEqual(state[5],-9.81*dt,places=11)
        self.assertLess(abs(state[2]-(.8-.5*9.81*dt**2)),.0001)
        np.testing.assert_array_equal(state[13:],0.)

    def test_branch_does_not_precut_upstream(self):
        x=np.array([[0.,-.5,0],[0.,.5,0],[1.,-.5,1.],[1.,.5,1.]])
        cfg=dict(anchors=[[.5,.5,.5],[.5,.5,.5]],normals=[[1,0,0],[0,1,0]])
        normal,offset=planes(x,0.,cfg)
        ids=domains(x,normal,offset,[-1,0])
        self.assertEqual(ids[0],ids[1])
        self.assertNotEqual(ids[2],ids[3])
