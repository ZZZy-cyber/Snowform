import unittest
from types import SimpleNamespace

import numpy as np

from wind_boundary import TunnelBoundary, mass_by_origin


def tunnel(feed=0., circulation=0.):
    shape = (4, 4)
    bed = SimpleNamespace(shape=shape, dx=.25, y=np.array([-.375, -.125, .125, .375]),
                          original=np.ones((2, *shape)), cover=np.zeros((2, *shape)),
                          first=np.zeros((2, *shape)), initial_mass=np.array([16., 16.]),
                          thresholds=np.array([.21, .21]))
    config = dict(boundary=dict(feed_g_m_s=feed, circulation_ratio=circulation),
                  time=dict(seed=6221, step_s=.0125))
    return TunnelBoundary(bed, config)


class WindBoundaryTest(unittest.TestCase):
    def test_internal_sensor_counts_mass_without_altering_flight(self):
        from wind_contact import ContactFlight
        bed=SimpleNamespace(shape=(8,4), dx=.125)
        base=dict(bed=dict(x_limits_m=[0.,1.],y_limits_m=[-.25,.25],roof_m=1.),
                  wind=dict(roughness_m=.0001),contacts=dict(mode='midpoint'),
                  time=dict(seed=42,step_s=.0125))
        initial=np.zeros((3,13))
        initial[:,0]=[.495,.495,.40]
        initial[:,1]=.06
        initial[:,2]=[.05,.18,.05]
        initial[:,3]=1.
        initial[:,9:12]=[.0003,917.,.0001]
        final=[]
        for station in ({},{'sensor_x_m':.5}):
            flight=ContactFlight(dict(base,flat_benchmark=station),bed)
            grains=initial.copy()
            flight.advance(grains,np.arange(3,dtype=np.int64),np.zeros(3,dtype=np.int32),
                           np.zeros((3,3)),np.zeros(bed.shape),np.zeros((4,*bed.shape)),
                           0.,0.,np.zeros(8),np.zeros(12))
            final.append(grains)
            if station:
                np.testing.assert_array_equal(flight.sensor_mass_y,[0.,0.,.0001,0.])
        np.testing.assert_array_equal(*final)

    def test_source_tag_does_not_duplicate_mixed_flights_or_cross_cells(self):
        boundary = tunnel(feed=3.55)
        tags = np.array([0, 1, 2, 2, 2])
        x = np.array([0, 1, 0, 1, 2])
        y = np.array([1, 1, 1, 1, 1])
        mass = np.array([1., 2., .25, .5, .125])
        expected = np.bincount(tags, mass, minlength=3)
        i, j, labels, total, inlet = boundary.joint_takeoff((x, y, tags, mass), 4)
        np.testing.assert_array_equal(i, [0, 1, 2])
        np.testing.assert_array_equal(j, [1, 1, 1])
        np.testing.assert_array_equal(total, [1.25, 2.5, .125])
        np.testing.assert_array_equal(inlet, [.25, .5, .125])
        np.testing.assert_array_equal(mass_by_origin(labels, total, 3, inlet), expected)

        # A previous donor in the same cell cannot intercept a later pure inlet parcel.
        second = boundary.joint_takeoff((x[:1], y[:1], tags[2:3], np.array([.75])), 4)
        np.testing.assert_array_equal(second[2], [2])
        np.testing.assert_array_equal(second[-1], [.75])

    def test_secondary_flow_is_closed_and_divergence_free(self):
        boundary=tunnel(circulation=.015)
        y=np.array([-.43,-.21,0.,.27,.38])
        z=np.array([.0004,.005,.02,.06,.12])
        eps=1e-7
        dv=(boundary.cross_velocity(y+eps,z,7)[0]-boundary.cross_velocity(y-eps,z,7)[0])/(2*eps)
        dw=(boundary.cross_velocity(y,z+eps,7)[1]-boundary.cross_velocity(y,z-eps,7)[1])/(2*eps)
        np.testing.assert_allclose(dv+dw,0.,atol=2e-9)
        np.testing.assert_allclose(boundary.cross_velocity(np.array([-.5,.5]),.02,7)[0],0.,atol=1e-15)
        for height in [0.,1.]:
            np.testing.assert_array_equal(boundary.cross_velocity(y,height,7)[1],0.)


if __name__ == '__main__':
    unittest.main()
